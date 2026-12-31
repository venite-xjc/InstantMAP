// InstantGS v6: float32 antialiased bilinear interpolation of RGB8 planes.
// Match the operation order of PyTorch 2.8's CUDA upsample_bilinear2d_aa.
#include <hip/hip_runtime.h>

namespace {
using U8 = unsigned char;
constexpr int tile_w = 32, tile_h = 8;

// Each axis has one column per output sample, with row 0 holding the
// first input index. The two axes share the same tap-major table.
template<int taps>
__global__ void filters(float *__restrict__ table, int w, int h, int ow, int oh) {
    const int k = blockIdx.x * blockDim.x + threadIdx.x;
    const int stride = ow + oh;
    if (k >= stride) return;
    const int input = k < ow ? w : h;
    const int output = k < ow ? ow : oh;
    const int i = k < ow ? k : k - ow;
    const float ratio = __fdiv_rn(float(input), float(output));
    const float inv = __fdiv_rn(1.f, ratio);
    const int first = max(0, int(__fmaf_rn(ratio, i + .5f, -ratio) + .5f));
    const int end = min(input, int(__fmaf_rn(ratio, i + .5f, ratio) + .5f));
    const float offset = __fmaf_rn(-ratio, i + .5f, float(first));
    float weights[taps];
    float sum = 0;
    #pragma unroll
    for (int j = 0; j < taps; ++j) {
        float d = fabsf(__fmul_rn(j + offset + .5f, inv));
        weights[j] = first + j < end ? fmaxf(0.f, 1.f - d) : 0.f;
        sum = __fadd_rn(sum, weights[j]);
    }
    table[k] = first;
    #pragma unroll
    for (int j = 0; j < taps; ++j)
        table[k + (j+1)*stride] = __fdiv_rn(weights[j], sum);
}

template<int taps, int rows_per_thread>
__global__ void resize_tile(const U8 *__restrict__ src, U8 *__restrict__ dst,
                            const float *__restrict__ table, const float *__restrict__ normalized,
                            int w, int h, int ow, int oh) {
    // At most ceil(7 * ratio) + taps source rows per tile.
    __shared__ float lines[rows_per_thread * tile_h][tile_w];
    const int x = blockIdx.x * tile_w + threadIdx.x;
    const int y0 = blockIdx.y * tile_h;
    const int y = y0 + threadIdx.y;
    const int stride = ow + oh;
    const int top = int(table[ow + y0]);
    src += size_t(blockIdx.z) * w * h;
    if (x < ow) {
        const int left = int(table[x]);
        float wx[taps];
        #pragma unroll
        for (int j = 0; j < taps; ++j)
            wx[j] = table[x + (j+1)*stride];
        #pragma unroll
        for (int r = 0; r < rows_per_thread; ++r) {
            const int row = threadIdx.y + r * tile_h;
            const U8 *p = src + min(h-1, top + row) * w;
            float v = 0.f;
            #pragma unroll
            for (int j = 0; j < taps; ++j) {
                const float pixel = normalized[p[min(w-1, left+j)]];
                v = __fmaf_rn(pixel, wx[j], v);
            }
            lines[row][threadIdx.x] = v;
        }
    }
    __syncthreads();
    if (x >= ow || y >= oh) return;
    const int row0 = int(table[ow + y]) - top;
    float v = 0.f;
    #pragma unroll
    for (int j = 0; j < taps; ++j) {
        const float wy = table[ow + y + (j+1)*stride];
        v = __fmaf_rn(lines[row0 + j][threadIdx.x], wy, v);
    }
    // mul_ and add_ are separate PyTorch ops with separate rounding.
    const float q = __fmul_rn(fmaxf(0.f, fminf(1.f, v)), 255.f);
    dst[(size_t(blockIdx.z)*oh + y)*ow + x] = U8(__fadd_rn(q, .5f));
}
}  // namespace

extern "C" int pyramid8(const U8 *src, U8 *dst, float *table, const float *normalized,
                        int planes, int w, int h, int ow, int oh, hipStream_t stream) {
    if (!src || !dst || !table || !normalized || planes<1 || planes>65535 ||
        w>32767 || h>32767 || ow<1 || oh<1 || ow>w || oh>h || 2*w>9*ow || 2*h>9*oh)
        return int(hipErrorInvalidValue);
    const dim3 block(tile_w, tile_h);
    const dim3 grid((ow+tile_w-1)/tile_w, (oh+tile_h-1)/tile_h, planes);
    const int blocks = (ow+oh+127)/128;
    if (4*w <= 9*ow && 4*h <= 9*oh) {
        filters<5><<<blocks,128,0,stream>>>(table,w,h,ow,oh);
        resize_tile<5,3><<<grid,block,0,stream>>>(src,dst,table,normalized,w,h,ow,oh);
    } else {
        filters<9><<<blocks,128,0,stream>>>(table,w,h,ow,oh);
        resize_tile<9,6><<<grid,block,0,stream>>>(src,dst,table,normalized,w,h,ow,oh);
    }
    return int(hipGetLastError());
}
