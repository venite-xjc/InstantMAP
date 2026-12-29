// Read the existing training render. Compute full-image PSNR and mean RGB
// SSIM without emitting any new image-sized tensors or scheduling a render.
#include "training_quality.h"
#include <cuda_fp16.h>
#include <cuda_runtime.h>

namespace instantgs::training_quality {
namespace {

constexpr int radius = 5;
constexpr int rows = heightTile + 2 * radius;
constexpr int cols = widthTile + 2 * radius;
constexpr int threads = 256;
// Normalized 11-tap Gaussian, standard deviation 1.5.
__constant__ float weights[11] = {
    .001028380084f, .007598758135f, .036000772128f, .109360689510f, .213005537711f,
    .266011724862f,
    .213005537711f, .109360689510f, .036000772128f, .007598758135f, .001028380084f
};

__device__ inline float2 warpSum(float2 v) {
    #pragma unroll
    for (int delta = 16; delta; delta /= 2) {
        v.x += __shfl_down_sync(0xffffffff, v.x, delta);
        v.y += __shfl_down_sync(0xffffffff, v.y, delta);
    }
    return v;
}

__device__ inline float2 blockSum(float2 v) {
    __shared__ float2 sums[threads/32];
    v = warpSum(v);
    if (threadIdx.x % 32 == 0) sums[threadIdx.x/32] = v;
    __syncthreads();
    if (threadIdx.x < 32)
        v = warpSum(threadIdx.x < threads/32 ? sums[threadIdx.x] : make_float2(0, 0));
    return v;  // Only thread 0 consumes the result.
}

__global__ void tiles(const __half* __restrict__ packed, const uint8_t* __restrict__ target,
                      int h, int w, float2* __restrict__ partial) {
    __shared__ float2 raw[rows][cols];
    __shared__ float filtered[5][rows][widthTile];
    const int x0 = blockIdx.x * widthTile, y0 = blockIdx.y * heightTile;
    const int channel = blockIdx.z;
    for (int i = threadIdx.x; i < rows*cols; i += threads) {
        const int x = x0 + i%cols - radius;
        const int y = y0 + i/cols - radius;
        float2 pixel = {0.f, 0.f};
        if (unsigned(x) < unsigned(w) && unsigned(y) < unsigned(h)) {
            // The renderer packs adjacent rows, including a dead lane for odd h.
            const int64_t pair = (int64_t(channel)*((h+1)/2) + y/2) * w + x;
            pixel.x = __saturatef(__half2float(packed[2*pair + (y&1)]));
            pixel.y = target[(channel*h + y)*w + x] / 255.f;
        }
        raw[i/cols][i%cols] = pixel;
    }
    __syncthreads();

    const int x = threadIdx.x % widthTile;
    for (int y = threadIdx.x/widthTile; y < rows; y += threads/widthTile) {
        float ax = 0.f, ay = 0.f, xx = 0.f, yy = 0.f, xy = 0.f;
        #pragma unroll
        for (int j = 0; j < 11; ++j) {
            const float2 p = raw[y][x+j];
            const float k = weights[j];
            ax += k*p.x; ay += k*p.y;
            xx += k*(p.x*p.x); yy += k*(p.y*p.y); xy += k*(p.x*p.y);
        }
        filtered[0][y][x] = ax;
        filtered[1][y][x] = ay;
        filtered[2][y][x] = xx;
        filtered[3][y][x] = yy;
        filtered[4][y][x] = xy;
    }
    __syncthreads();

    float2 total = {0.f, 0.f};
    #pragma unroll
    for (int y = threadIdx.x/widthTile; y < heightTile; y += threads/widthTile) {
        if (x0+x >= w || y0+y >= h) continue;
        float m[5] = {};
        #pragma unroll
        for (int j = 0; j < 11; ++j) {
            #pragma unroll
            for (int t = 0; t < 5; ++t)
                m[t] += weights[j] * filtered[t][y+j][x];
        }
        const float a = m[0], b = m[1];
        const float vx = m[2] - a*a, vy = m[3] - b*b, cov = m[4] - a*b;
        constexpr float c1 = .0001f, c2 = .0009f;
        const float2 p = raw[y+radius][x+radius];
        total.x += (p.x-p.y)*(p.x-p.y);
        total.y += ((2*a*b+c1)*(2*cov+c2)) / ((a*a+b*b+c1)*(vx+vy+c2));
    }
    total = blockSum(total);
    if (!threadIdx.x)
        partial[(channel*gridDim.y + blockIdx.y)*gridDim.x + blockIdx.x] = total;
}

__global__ void finish(const float2* partial, int count, int samples, float* result) {
    float2 sum = {0.f, 0.f};
    for (int i = threadIdx.x; i < count; i += threads) {
        sum.x += partial[i].x;
        sum.y += partial[i].y;
    }
    sum = blockSum(sum);
    if (!threadIdx.x) {
        result[0] = fminf(99.f, -10.f * log10f(sum.x / samples));
        result[1] = sum.y / samples;
    }
}
// Mobile hints use the sum of 60x80x3 squared errors in each of 12x16 cells.
// One block owns each cell, avoiding atomics and a separate clear operation.
__global__ void mobileCells(const __half2* packed, const uint8_t* target, float* cells) {
    constexpr int w = 1280, h = 720, cellW = 80, pairs = 30;
    const int x0 = (blockIdx.x % 16)*cellW;
    const int y0 = (blockIdx.x / 16)*pairs;
    float2 total = {0.f, 0.f};
    for (int i = threadIdx.x; i < 3*pairs*cellW; i += threads) {
        const int x = x0 + i%cellW;
        const int y = y0 + (i/cellW)%pairs + (i/(pairs*cellW))*(h/2);
        const float2 pixel = __half22float2(packed[y*w+x]);
        const float d0 = __saturatef(pixel.x) - target[2*y*w+x] / 255.f;
        const float d1 = __saturatef(pixel.y) - target[(2*y+1)*w+x] / 255.f;
        total.x += d0*d0;
        total.y += d1*d1;
    }
    total = blockSum(total);
    if (!threadIdx.x) cells[blockIdx.x] = total.x + total.y;
}
}  // namespace

cudaError_t measure(const void* image, const uint8_t* target, float* partial, float* result,
                    int height, int width, bool patches, cudaStream_t stream) {
    const dim3 grid((width+widthTile-1)/widthTile, (height+heightTile-1)/heightTile, 3);
    auto* buffer = reinterpret_cast<float2*>(partial);
    tiles<<<grid, threads, 0, stream>>>(static_cast<const __half*>(image), target, height, width, buffer);
    auto err = cudaGetLastError();
    if (err != cudaSuccess) return err;
    finish<<<1, threads, 0, stream>>>(buffer, grid.x*grid.y*grid.z, height*width*3, result);
    if (patches) {
        err = cudaGetLastError();
        if (err != cudaSuccess) return err;
        mobileCells<<<192, threads, 0, stream>>>(static_cast<const __half2*>(image), target, result+2);
    }
    return cudaGetLastError();
}
}  // namespace instantgs::training_quality
