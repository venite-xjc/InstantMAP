#pragma once
#include "zipdepth.cuh"

namespace pgsr {
namespace ms {
// A CTA holds four 16x16 tiles, one lane per pixel. The parent reuses
// the same samples, masks and centered moments as the four children.
struct Mean {
    float mass, count, x, y, u, v;
};
struct Cov {
    float xx, yy, xy, uu, uv, vv, xu, xv;
};
struct Fit {
    float x, y, u, v, slopeU, slopeV;
    float corr, ratio, plane;
};
struct Scratch {
    Mean warp[32], center[5];
    Cov moments[32];
    Fit fit[5];
};

template<int N>
__device__ __forceinline__ float sum(float x) {
    #pragma unroll
    for(int d=N/2;d;d>>=1)x+=__shfl_xor_sync(0xffffffff,x,d,N);
    return x;
}
template<int N>
__device__ __forceinline__ Mean reduce(Mean a) {
    return {sum<N>(a.mass),sum<N>(a.count),sum<N>(a.x),sum<N>(a.y),sum<N>(a.u),sum<N>(a.v)};
}
template<int N>
__device__ __forceinline__ Cov reduce(Cov a) {
    return {sum<N>(a.xx),sum<N>(a.yy),sum<N>(a.xy),sum<N>(a.uu),sum<N>(a.uv),
            sum<N>(a.vv),sum<N>(a.xu),sum<N>(a.xv)};
}
__device__ __forceinline__ Mean center(Mean s) {
    float r=1.f/fmaxf(s.mass,1.e-8f);
    return {s.mass,s.count,s.x*r,s.y*r,s.u*r,s.v*r};
}
__device__ __forceinline__ Cov outer(float w,float x,float y,float u,float v) {
    return {w*x*x,w*y*y,w*x*y,w*u*u,w*u*v,w*v*v,w*x*u,w*x*v};
}
__device__ __forceinline__ Fit solve(const ZipBatch& zip,Mean m,Cov s,int area) {
    Fit f{};
    if(m.count<16 || 2*m.count<area || m.mass<=0.f)return f;
    const float iw=1.f/m.mass;
    const float xx=s.xx*iw,yy=s.yy*iw,xy=s.xy*iw;
    const float scale2=fmaxf(1.e-12f,m.y*m.y);
    const float eps=fmaxf(1.e-12f,.000625f*scale2);
    const float signal=yy/(yy+eps);
    f.x=m.x; f.y=m.y; f.u=m.u; f.v=m.v;
    // Regularized correlation. The floor retains local supervision even
    // with a weak but non-zero monocular depth gradient.
    f.ratio=(xy+eps)/(xx+eps);
    f.corr=zip.local*.04f*(.30f+.70f*signal)*rsqrtf((xx+eps)*(yy+eps));
    // Under perspective projection an inverse-depth plane is affine in
    // screen coordinates. Fit both slopes with alpha-weighted least squares.
    const float det=s.uu*s.vv-s.uv*s.uv;
    if(zip.plane>0.f && det>1.e-7f*m.mass*m.mass) {
        f.slopeU=(s.vv*s.xu-s.uv*s.xv)/det;
        f.slopeV=(s.uu*s.xv-s.uv*s.xu)/det;
        const float mse=fmaxf(0.f,xx-iw*(s.xu*f.slopeU+s.xv*f.slopeV));
        const float flat=1.f-signal;
        // Charbonnier penalty on the whole patch RMS. Orthogonality of
        // the residual eliminates the derivatives of the fitted slopes.
        f.plane=zip.plane*flat*flat*rsqrtf(scale2*(mse+.0001f*scale2));
    }
    return f;
}
__device__ __forceinline__ float deriv(const Fit& f,float x,float y,float u,float v) {
    float a=x-f.x,b=y-f.y;
    float err=a-f.slopeU*(u-f.u)-f.slopeV*(v-f.v);
    return f.corr*(b-f.ratio*a)-f.plane*err;
}

__device__ __forceinline__ float gradient(const ZipBatch& zip,int cam,const float* depth,
        const float* opacity,int x,int y,int W,int H,Scratch& shared) {
    int lane=threadIdx.x&31,warp=threadIdx.x>>5,tile=threadIdx.x>>8;
    bool inside=x<W && y<H;
    float z=inside?depth[y*W+x]:0.f;
    float alpha=inside?opacity[y*W+x]:0.f;
    float Y=inside?zipSample(zip,cam,x,y,W,H):0.f;
    bool valid=alpha>=.5f && z>1.e-5f && Y>0.f && isfinite(z) && isfinite(Y) && isfinite(alpha);
    const float w=valid?alpha:0.f;
    const float X=valid?1.f/z:0.f;
    if(!valid)Y=0.f;
    const float u=((x&31)-15.5f)/16.f,v=((y&31)-15.5f)/16.f;
    Mean part=reduce<32>(Mean{w,float(valid),w*X,w*Y,w*u,w*v});
    if(!lane)shared.warp[warp]=part;
    __syncthreads();
    if(warp==0){
        const Mean a=shared.warp[lane];
        const Mean fine=center(reduce<8>(a)),coarse=center(reduce<32>(a));
        if(!(lane&7))shared.center[lane>>3]=fine;
        if(!lane)shared.center[4]=coarse;
    }
    __syncthreads();
    Mean m=shared.center[tile];
    Cov s=reduce<32>(outer(w,X-m.x,Y-m.y,u-m.u,v-m.v));
    if(!lane)shared.moments[warp]=s;
    __syncthreads();
    if(warp==0){
        int k=lane>>3;
        const Mean a=shared.center[k],b=shared.center[4];
        const Cov child=reduce<8>(shared.moments[lane]);
        // Parallel-axis shift from each child mean to the parent mean.
        const Cov off=outer(a.mass,a.x-b.x,a.y-b.y,a.u-b.u,a.v-b.v);
        Cov shifted={child.xx+off.xx,child.yy+off.yy,child.xy+off.xy,child.uu+off.uu,
                     child.uv+off.uv,child.vv+off.vv,child.xu+off.xu,child.xv+off.xv};
        const Cov parent=reduce<32>((lane&7)?Cov{}:shifted);
        const int width=min(32,W-(x&~31)),height=min(32,H-(y&~31));
        if(!(lane&7)){
            int area=max(0,min(16,width-16*(k&1)))*max(0,min(16,height-16*(k>>1)));
            shared.fit[k]=solve(zip,a,child,area);
        }
        if(!lane)shared.fit[4]=solve(zip,b,parent,width*height);
    }
    __syncthreads();
    if(!valid)return 0.f;
    float g16=deriv(shared.fit[tile],X,Y,u,v);
    float g32=deriv(shared.fit[4],X,Y,u,v);
    return (1.f-zip.local)*zipDerivative(z,Y,w)+w*X*X*((1.f-zip.coarse)*g16+zip.coarse*g32);
}
} // namespace ms

__host__ __device__ inline int zipMultiBlocks(int W,int H) {return ((W+31)/32)*((H+31)/32);}
__device__ __forceinline__ int2 zipMultiPixel(int W) {
    int cols=(W+31)/32;
    return make_int2((blockIdx.x%cols)*32+((threadIdx.x>>8)&1)*16+(threadIdx.x&15),
                     (blockIdx.x/cols)*32+(threadIdx.x>>9)*16+((threadIdx.x>>4)&15));
}
} // namespace pgsr
