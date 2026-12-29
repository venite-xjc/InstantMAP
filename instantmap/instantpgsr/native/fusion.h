#pragma once
#include "pgsr.h"
#include "zipdepth.cuh"

namespace pgsr {
// Per-draw pointers only. The actual allocations are owned by ForwardContext
// and the sample buffer. No device globals, host readbacks or extra tile sort.
struct Fusion {
    float4 *plane, *grad, *pixel, *adj;
    float *alpha, *depth, *gz;
    uint2 *packed, *prefix;
    float3 *moments, *moment_prefix;
    float distortion;
    float2 focal[kMaxBatchViews];
    const unsigned char* targets[kMaxBatchViews];
    int* edges;
    float inv_scale;
    int select;
};
inline thread_local Fusion active{};
inline thread_local bool one_view=false;
inline int select_view(int B,int step) { return one_view ? (step-1)%B : -1; }
struct Scope {
    Scope(){active={};}
    ~Scope(){active={};}
};
inline int64_t pixels(int w,int h){return int64_t(w)*2*pixel2Rows(h);}
inline int64_t space(int B,int P,int w,int h) {
    return 8LL*B*P+(options.distortion>0 ? 16LL:13LL)*(one_view ? 1:B)*pixels(w,h)+2*kMaxBatchViews;
}
inline size_t prefix_bytes(size_t buckets) {
    return buckets*BLOCK_SIZE*(sizeof(uint2)+(active.moments?sizeof(float3):0));
}
inline void bind_prefix(uint2* rgb,size_t buckets) {
    const size_t count=buckets*BLOCK_SIZE;
    active.prefix=rgb+count;
    if(active.moments) active.moment_prefix=(float3*)(active.prefix+count);
}
inline void setup(float* m, int B, int P, int W, int H, float depth_scale,
                  const float* tx, const float* ty,int step) {
    auto& a=active;
    const int64_t points=int64_t(B)*P,n=(one_view?1:B)*pixels(W,H);
    a.select=select_view(B,step);
    a.grad=(float4*)m; a.plane=a.grad+points; a.pixel=a.plane+points; a.adj=a.pixel+n;
    a.packed=(uint2*)(a.adj+n); a.alpha=(float*)(a.packed+n);
    a.depth=a.alpha+n; a.gz=a.depth+n; a.edges=(int*)(a.gz+n);
    if(options.distortion>0) {
        a.moments=(float3*)(a.edges+2*kMaxBatchViews);
        a.distortion=options.distortion*(one_view?B:1)*pixelGradientScale(W*H)/(W*H);
    }
    a.inv_scale=1.f/(depth_scale>.0001f?depth_scale:1.f);
    for(int v=0;v<B;++v) a.focal[v]={2*tx[v]/W,2*ty[v]/H};
}
void loss(int B,int W,int H,float strength, cudaStream_t stream, launch_graph::List* record,ZipBatch zip);
}
