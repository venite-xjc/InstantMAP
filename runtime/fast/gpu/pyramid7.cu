// InstantGS training pyramid. Fuse uint8 input, antialiased bilinear
// filtering and uint8 output; no full-frame float conversion or scratch.
#include <cuda_runtime.h>

namespace {
using U8 = unsigned char;
constexpr int outputs = 112;
constexpr int threads = 128;

// Pixel centers are half-integers. The support radius is the actual ratio
// after rounding each target dimension. Renormalize at the image boundary.
struct Triangle {
    int lo, hi;
    float center, radius;
    __device__ Triangle(int i, int size, float scale) {
        center = (i + .5f) * scale;
        radius = scale;
        lo = max(0, int(center - radius + .5f));
        hi = min(size, int(center + radius + .5f));
    }
    __device__ __forceinline__ float weight(int i) const {
        return fmaxf(0.f, radius - fabsf(i + .5f - center));
    }
};

template<int strips, int taps>
__global__ void downscale(const U8 *__restrict__ src, U8 *__restrict__ dst,
                          int w, int h, int ow, int oh, float sx, float sy) {
    // 113 * maximum scale + 1 fits in strips * 128 columns including
    // the two overlapping borders. Warp reads are contiguous in x.
    __shared__ float vertical[threads * strips];
    const int first = blockIdx.x * outputs;
    const int y = blockIdx.y;
    const int left = Triangle(first, w, sx).lo;
    const int k = threadIdx.x;
    const int col = left + k;
    const Triangle rows(y, h, sy);
    src += size_t(blockIdx.z) * w * h;
    float sum[strips] = {};
    float norm = 0.f;
    #pragma unroll
    for (int j=0; j<taps; ++j) {
        int iy = rows.lo + j;
        if (iy < rows.hi) {
            const float weight = rows.weight(iy);
            norm += weight;
            #pragma unroll
            for (int s=0; s<strips; ++s) {
                int ix = col + s * threads;
                if (ix < w) sum[s] += weight * src[iy*w+ix];
            }
        }
    }
    #pragma unroll
    for (int s=0; s<strips; ++s)
        vertical[k + s * threads] = sum[s];
    __syncthreads();

    const int x = first + k;
    if (k >= outputs || x >= ow) return;
    const Triangle cols(x, w, sx);
    float total = 0.f, denom = 0.f;
    #pragma unroll
    for (int i=0; i<taps; ++i) {
        int ix = cols.lo + i;
        if (ix < cols.hi) {
            const float weight = cols.weight(ix);
            total += weight * vertical[ix-left];
            denom += weight;
        }
    }
    dst[(size_t(blockIdx.z)*oh+y)*ow+x] = U8(total/(norm*denom) + .5f);
}
}  // namespace

extern "C" int pyramid7(const U8 *src, U8 *dst, int planes, int w, int h,
                        int ow, int oh, cudaStream_t stream) {
    if (!src || !dst || planes<1 || planes>65535 || w>32767 || h>32767 ||
        ow<1 || oh<1 || ow>w || oh>h || w>9*ow || h>9*oh)
        return int(cudaErrorInvalidValue);
    const dim3 grid((ow+outputs-1)/outputs,oh,planes);
    const float sx = float(w)/ow, sy = float(h)/oh;
    if (sx <= 2.25f && sy <= 2.25f)
        downscale<2,5><<<grid,threads,0,stream>>>(src,dst,w,h,ow,oh,sx,sy);
    else if (sx <= 4.5f && sy <= 4.5f)
        downscale<4,10><<<grid,threads,0,stream>>>(src,dst,w,h,ow,oh,sx,sy);
    else
        downscale<8,19><<<grid,threads,0,stream>>>(src,dst,w,h,ow,oh,sx,sy);
    return int(cudaGetLastError());
}
