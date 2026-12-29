#pragma once
#include "zipdepth.cuh"

namespace pgsr {
// One linear 256-thread block per 16x16 image tile. Keep blockIdx.y for
// the supervision view, including the rotating single-view training mode.
__host__ __device__ inline int zipPatchBlocks(int W,int H) {
    return ((W+15)/16)*((H+15)/16);
}
__device__ __forceinline__ int2 zipPatchPixel(int W) {
    const int tiles=(W+15)/16;
    return make_int2((blockIdx.x%tiles)*16+(threadIdx.x&15),
                     (blockIdx.x/tiles)*16+(threadIdx.x>>4));
}

// First reduce each warp, then broadcast the eight partials in groups of
// eight lanes. No pixel statistics are written to device memory.
__device__ __forceinline__ float3 zipPatchSum(float3 v,float3* partial) {
    #pragma unroll
    for(int d=16;d;d>>=1) {
        v.x+=__shfl_down_sync(0xffffffff,v.x,d);
        v.y+=__shfl_down_sync(0xffffffff,v.y,d);
        v.z+=__shfl_down_sync(0xffffffff,v.z,d);
    }
    if(!(threadIdx.x&31))partial[threadIdx.x>>5]=v;
    __syncthreads();
    v=partial[threadIdx.x&7];
    #pragma unroll
    for(int d=4;d;d>>=1) {
        v.x+=__shfl_xor_sync(0xffffffff,v.x,d,8);
        v.y+=__shfl_xor_sync(0xffffffff,v.y,d,8);
        v.z+=__shfl_xor_sync(0xffffffff,v.z,d,8);
    }
    return v;
}

// z is already divided by camera extent. X=1/z and Y are thus in the
// same units. Use alpha as a stopped weight in both the mean and variance.
// Every lane participates in the reductions, including partial edge tiles.
__device__ __forceinline__ float zipPatchDerivative(const ZipBatch& zip,int cam,
        const float* depth,const float* opacity,int x,int y,int W,int H) {
    const bool inside=x<W && y<H;
    const int i=y*W+x;
    const float z=inside?depth[i]:0.f;
    const float alpha=inside?opacity[i]:0.f;
    const float target=inside?zipSample(zip,cam,x,y,W,H):0.f;
    const bool valid=alpha>=.5f && z>1.e-5f && target>0.f &&
                     isfinite(alpha) && isfinite(z) && isfinite(target);
    const float global=valid?zipDerivative(z,target,alpha):0.f;
    const int area=min(16,W-(x&~15))*min(16,H-(y&~15));
    const int count=__syncthreads_count(valid);
    if(count<16 || 2*count<area)return global;

    __shared__ float3 partial[2][8];
    const float w=valid?alpha:0.f;
    const float X=valid?1.f/z:0.f, Y=valid?target:0.f;
    const float3 sums=zipPatchSum(make_float3(w,w*X,w*Y),partial[0]);
    const float invSum=1.f/sums.x, meanY=sums.z*invSum;
    const float u=X-sums.y*invSum,v=Y-meanY;
    // Two passes avoid E[X^2]-E[X]^2 cancellation on a flat, distant plane.
    const float3 second=zipPatchSum(make_float3(w*u*u,w*v*v,w*u*v),partial[1]);
    if(!valid)return 0.f;
    const float eps=fmaxf(1.e-12f,.000625f*meanY*meanY);
    const float vx=second.x*invSum+eps,vy=second.y*invSum+eps;
    const float cov=second.z*invSum+eps;
    // rho=(Cov(X,Y)+eps)/sqrt((Var(X)+eps)*(Var(Y)+eps)).
    // For 0.04*sum(w)*(1-rho), the centering terms cancel exactly.
    // The variance contributes cov*u/vx, and dX/dz=-X^2 flips the sign.
    const float local=.04f*w*X*X*rsqrtf(vx*vy)*(v-u*(cov/vx));
    // Flat target patches contain little directional information. Keep the
    // robust global anchor there, even at the largest requested fraction.
    const float mix=zip.patch*(second.y*invSum/vy);
    return global+mix*(local-global);
}
}
