#pragma once
#include "rasterizer/kernels.h"
#include <cstdint>

namespace pgsr {
using Raster = CudaRasterizer::Rasterizer;
struct Options {
    int start = 234, interval = 8;
    float normal = 0.f, flatten = 0.f;
    int draws = 0;
    float distortion = 0.f;
};
inline thread_local Options options;
inline thread_local float* preview = nullptr;
inline int64_t scratch(int P, int W, int H, bool train) {
    // One contiguous stream-ordered allocation: plane features, adjoints,
    // four blended channels, alpha, depth, sample adjoints and edge extrema.
    int64_t pixels = train ? int64_t((horizontalTiles(W)+3)/4)*BLOCK_X*((verticalTiles(H)+3)/4)*BLOCK_Y : int64_t(W)*H;
    return (train ? 8LL : 4LL)*P + pixels*(train ? 11 : 6) + 8;
}
void run(const Raster::Cameras&, const Raster::GaussianInputs&, const Raster::ImageSettings&,
    const uint2*, const uint32_t*, const Mean2DConicOpacity*, const AdamStep*,
    Mean2DConicColorGrad*, float*, cudaStream_t, launch_graph::List*, float*);
}
