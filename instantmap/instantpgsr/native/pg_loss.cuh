// Lives in the same translation unit as the reference single-view stencil.
// The normal adjoint has a direct path and an indirect path via z=D/(-N.r).
#include "zipdepth_patch.cuh"
#include "zipdepth_multiscale.cuh"
namespace pgsr {
__device__ inline Frame fullFrame(Fusion a,int W,int H,int j) {
    Frame f{};
    const int base=j*2*W*pixel2Rows(H);
    f.W=f.w=W; f.H=f.h=H;
    int cam=a.select<0?j:a.select;
    f.ix=a.focal[cam].x; f.iy=a.focal[cam].y;
    f.pixel=a.pixel+base; f.residual=a.adj+base; f.alpha=a.alpha+base;
    f.depth=a.depth+base; f.gz=a.gz+base; f.target=a.targets[cam]; f.edges=a.edges+2*j;
    return f;
}
// A strip (pixel path) or a square (patch path) per block. Zero adjoints
// and reduce the RGB edge range in the same launch as depth supervision.
template<bool ZIP,bool PATCH=false,bool MULTI=false>
__global__ void setupLoss(Fusion a,int W,int H,ZipBatch zip) {
    if(pair_overflow::overflowed()) return;
    Frame f=fullFrame(a,W,H,blockIdx.y);
    int x,y;
    if constexpr(MULTI) {
        const int2 p=zipMultiPixel(W);
        x=p.x; y=p.y;
        const int cam=a.select<0?int(blockIdx.y):a.select;
        __shared__ ms::Scratch shared;
        const float g=ms::gradient(zip,cam,f.depth,f.alpha,x,y,W,H,shared);
        if(x<W && y<H){
            f.gz[y*W+x]=zip.weight*g;
            f.residual[y*W+x]={0,0,0,0};
        }
    } else if constexpr(PATCH) {
        const int2 p=zipPatchPixel(W);
        x=p.x; y=p.y;
        const int cam=a.select<0?int(blockIdx.y):a.select;
        const float g=zipPatchDerivative(zip,cam,f.depth,f.alpha,x,y,W,H);
        if(x<W && y<H){
            f.gz[y*W+x]=zip.weight*g;
            f.residual[y*W+x]={0,0,0,0};
        }
    } else {
        const int i=blockIdx.x*blockDim.x+threadIdx.x;
        x=i%W; y=i/W;
        if(i<W*H){
            float grad=0.f;
            if constexpr(ZIP) {
                const int cam=a.select<0?int(blockIdx.y):a.select;
                float inv=zipSample(zip,cam,x,y,W,H);
                grad=zip.weight*zipDerivative(f.depth[i],inv,f.alpha[i]);
            }
            f.gz[i]=grad; f.residual[i]={0,0,0,0};
        }
    }
    bool ok=x>0&&y>0&&x+1<W&&y+1<H;
    int v=ok?edge(f,x,y):0;
    int lo=__reduce_min_sync(0xffffffff,ok?v:765);
    int hi=__reduce_max_sync(0xffffffff,v);
    // Reduce once per CTA. Two atomics per warp create a hot spot on large views.
    constexpr int warps=MULTI?32:8;
    __shared__ int lower[warps], upper[warps];
    if((threadIdx.x&31)==0){lower[threadIdx.x/32]=lo; upper[threadIdx.x/32]=hi;}
    __syncthreads();
    if(threadIdx.x<32){
        int l=__reduce_min_sync(0xffffffff,threadIdx.x<warps?lower[threadIdx.x]:765);
        int h=__reduce_max_sync(0xffffffff,threadIdx.x<warps?upper[threadIdx.x]:0);
        if(threadIdx.x==0){atomicMax(f.edges,765-l); atomicMax(f.edges+1,h);}
    }
}
__global__ void normalLoss(Fusion a,int W,int H,float weight){
    if(pair_overflow::overflowed()) return;
    Frame f=fullFrame(a,W,H,blockIdx.y);
    f.weight=weight;
    stencil(f,765-f.edges[0],f.edges[1]);
}
// Pack H/2 by W rows, four interleaved half2 per pixel pair. Each word is
// scaled like the RGB adjoints consumed by InstantGS' reverse bucket walk.
__global__ void packLoss(Fusion a,int W,int H) {
    if(pair_overflow::overflowed()) return;
    int pair=blockIdx.x*blockDim.x+threadIdx.x;
    if(pair>=pixel2Rows(H)*W)return;
    int x=pair%W,y=2*(pair/W);
    Frame f=fullFrame(a,W,H,blockIdx.y);
    float4 g[2];
    #pragma unroll
    for(int p=0;p<2;++p){
        int i=(y+p)*W+x;
        g[p]={0,0,0,0};
        if(y+p<H){
            vec3 r=ray(f,x,y+p);
            float z=f.depth[i], q=-dot(v3(f.pixel[i]),r);
            float gd=z>0?f.gz[i]/q:0;
            float4 t=f.residual[i];
            float4 h={t.x+gd*z*r.x,t.y+gd*z*r.y,t.z+gd*z,gd};
            // Bound pathological near-tangent derivatives before FP16 reduction.
            float peak=fmaxf(fmaxf(fabsf(h.x),fabsf(h.y)),fmaxf(fabsf(h.z),fabsf(h.w)));
            if(isfinite(peak) && isfinite(h.x+h.y+h.z+h.w)){
                float k=peak>1.f?1.f/peak:1.f;
                g[p]={h.x*k,h.y*k,h.z*k,h.w*k};
            }
        }
    }
    __half2* packed=(__half2*)(a.packed+2*(pair+blockIdx.y*W*pixel2Rows(H)));
    packed[0]=__floats2half2_rn(g[0].x,g[1].x);
    packed[1]=__floats2half2_rn(g[0].y,g[1].y);
    packed[2]=__floats2half2_rn(g[0].z,g[1].z);
    packed[3]=__floats2half2_rn(g[0].w,g[1].w);
}
void loss(int B,int W,int H,float strength,cudaStream_t stream,launch_graph::List* record,ZipBatch zip) {
    using launch_graph::launchOrRecord;
    // RGB sums per-view gradients across the batch. In fast mode one
    // rotating camera estimates that sum for both geometric terms.
    if(active.select>=0) {
        strength*=B;
        zip.weight*=B;
    }
    B=active.select<0?B:1;
    const dim3 grid((W*H+255)/256,B);
    float weight=strength*pixelGradientScale(W*H)/std::max(1,(W-2)*(H-2));
    if(zip.weight>0.f){
        zip.weight*=pixelGradientScale(W*H)/(W*H);
        if(zip.local>0.f)
            launchOrRecord(stream,record,setupLoss<true,true,true>,dim3(zipMultiBlocks(W,H),B),dim3(1024),0,active,W,H,zip);
        else if(zip.patch>0.f)
            launchOrRecord(stream,record,setupLoss<true,true>,dim3(zipPatchBlocks(W,H),B),dim3(256),0,active,W,H,zip);
        else
            launchOrRecord(stream,record,setupLoss<true>,grid,dim3(256),0,active,W,H,zip);
    } else launchOrRecord(stream,record,setupLoss<false>,grid,dim3(256),0,active,W,H,zip);
    launchOrRecord(stream,record,normalLoss,grid,dim3(256),0,active,W,H,weight);
    launchOrRecord(stream,record,packLoss,dim3((W*pixel2Rows(H)+255)/256,B),dim3(256),0,active,W,H);
}
}

namespace pgsr {
// One launch fuses rectified RGB resize, replicated padding, conversion and
// normalization. The last incomplete batch repeats its final image.
__global__ void zipInput(const unsigned char* rgb,__half* out,int n,int H,int W,int h,int w) {
    constexpr int height=384, width=576;
    int x=blockIdx.x*blockDim.x+threadIdx.x,y=blockIdx.y;
    if(x>=width)return;
    int ox=max(0,min(w-1,x-(width-w)/2)),oy=max(0,min(h-1,y-(height-h)/2));
    float u=fmaxf(0.f,(ox+.5f)*W/w-.5f),v=fmaxf(0.f,(oy+.5f)*H/h-.5f);
    int l=min(int(u),W-1),r=min(l+1,W-1),t=min(int(v),H-1),b=min(t+1,H-1);
    float a=u-l,d=v-t;
    const auto* p=rgb+(int64_t(min(int(blockIdx.z)/3,n-1))*3+blockIdx.z%3)*W*H;
    float top=p[t*W+l]*(1.f-a)+p[t*W+r]*a;
    float bot=p[b*W+l]*(1.f-a)+p[b*W+r]*a;
    out[(blockIdx.z*height+y)*width+x]=__float2half_rn((top+(bot-top)*d)*(1.f/255.f));
}
void zip_input(const uint8_t* input,void* output,int n,int H,int W,int h,int w,cudaStream_t stream){
    zipInput<<<dim3(5,384,24),128,0,stream>>>(input,static_cast<__half*>(output),n,H,W,h,w);
}
}
#include "zipdepth_align.cuh"
