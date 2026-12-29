// InstantPGSR. Reuse the RGB projection, antialiasing, per-tile depth order,
// and projected adjoints. No extra sorting or host/device synchronization.
#include <algorithm>
#include "pgsr.h"
#include "plane_axis.cuh"
#include "common/overflow.cuh"
REGISTER_PAIR_OVERFLOW_TU

namespace pgsr {
struct Frame {
    int W,H,w,h,x0,y0,points,base;
    float ix,iy,weight;
    const float* view;
    const uint2* ranges;
    const unsigned* ids;
    const Mean2DConicOpacity* projected;
    const unsigned char* target;
    const float* raw_opacity;
    float4 *planes,*grad,*pixel,*residual;
    float *alpha,*depth,*gz;
    int* edges;
};
__device__ inline vec3 ray(const Frame& f,int x,int y) {
    return {(x+f.x0+.5f-f.W*.5f)*f.ix, (y+f.y0+.5f-f.H*.5f)*f.iy,1.f};
}
__device__ inline vec3 v3(float4 p){return {p.x,p.y,p.z};}
__device__ inline vec3 cross3(vec3 a,vec3 b) {
    return {a.y*b.z-a.z*b.y,a.z*b.x-a.x*b.z,a.x*b.y-a.y*b.x};
}

__global__ void features(Frame f,const float3* xyz,const vec3* scale,const vec4* quat) {
    int i=blockIdx.x*blockDim.x+threadIdx.x;
    if (i>=f.points) return;
    mat3 R=quatToRotation(activateRotation(loadRotation(quat,i)));
    f.planes[i]=plane(xyz[i],axis(R,shortest(scale[i])),f.view);
    if(f.grad) {
        f.grad[i]={0,0,0,0};
        if(i==0){ f.edges[0]=765; f.edges[1]=0; }
    }
}

// Sum over RGB instead of averaging; the factor of 3 cancels in min-max scaling.
__device__ inline int edge(const Frame& f,int x,int y) {
    const int stride=f.W*f.H;
    const unsigned char* p=f.target+y*f.W+x;
    int gx=0,gy=0;
    #pragma unroll
    for(int c=0;c<3;c++,p+=stride){
        gx+=abs(int(p[1])-int(p[-1]));
        gy+=abs(int(p[f.W])-int(p[-f.W]));
    }
    return max(gx,gy);
}
__global__ void extrema(Frame f){
    int i=blockIdx.x*blockDim.x+threadIdx.x;
    int x=i%f.W, y=i/f.W;
    bool ok=x>0&&y>0&&x+1<f.W&&y+1<f.H;
    int v=ok?edge(f,x,y):0, lo=ok?v:765, hi=v;
    #pragma unroll
    for(int n=16;n;n>>=1){
        lo=min(lo,__shfl_down_sync(0xffffffff,lo,n));
        hi=max(hi,__shfl_down_sync(0xffffffff,hi,n));
    }
    if((i&31)==0){atomicMin(f.edges,lo); atomicMax(f.edges+1,hi);}
}

// Depth derives from the blended plane, not a weighted mean of centre Z.
// One block traverses the RGB tile a chunk at a time. Geometry uses FP32.
template<bool BACK>
__global__ void __launch_bounds__(128) blend(Frame f, Mean2DConicColorGrad* grads, float* opacity) {
    if (pair_overflow::overflowed())return;
    const int t=threadIdx.x;
    int x=blockIdx.x*BLOCK_X+(t%BLOCK_X), y=blockIdx.y*BLOCK_Y+t/BLOCK_X;
    int u=x+f.x0,v=y+f.y0,i=x+y*f.w;
    bool valid=x<f.w&&y<f.h;
    const uint2 range=f.ranges[(blockIdx.y+f.y0/BLOCK_Y)*horizontalTiles(f.W)+blockIdx.x+f.x0/BLOCK_X];
    __shared__ Mean2DConicOpacity geom[BLOCK_SIZE];
    __shared__ float4 attr[BLOCK_SIZE];
    __shared__ int ids[BLOCK_SIZE];
    float4 s={0,0,0,0}, g={0,0,0,0};
    float T=valid?1.f:0.f;
    if constexpr(BACK) {
        if(valid){
            s=f.pixel[i];
            const vec3 r=ray(f,x,y);
            const float z=f.depth[i], q=-dot(v3(s),r);
            // z=D/q, q=-N.r. N also has a direct path through the L1 loss.
            float gd=z>0?f.gz[i]/q:0.f;
            g=f.residual[i];
            g.x+=gd*z*r.x; g.y+=gd*z*r.y; g.z+=gd*z; g.w=gd;
            if((g.x==0&&g.y==0&&g.z==0&&gd==0)||!isfinite(g.x+g.y+g.z+gd))T=0;
        }
    }
    constexpr float stop=1.f/8192.f;
    for(unsigned p=range.x; p<range.y; p+=BLOCK_SIZE) {
        if(__syncthreads_count(T>=stop)==0)break;
        if(p+t<range.y){
            int id=f.ids[p+t];
            geom[t]=f.projected[id];
            ids[t]=id;
            attr[t]=f.planes[id-f.base];
        }
        __syncthreads();
        int count=min((unsigned)BLOCK_SIZE,range.y-p);
        for(int k=0;k<count && T>=stop;++k) {
            auto m=geom[k];
            float dx=u-m.xy.x,dy=v-m.xy.y;
            float4 a=unpackConicOpacity(m);
            float power=dx*(a.x*dx+2.f*a.y*dy)+a.z*dy*dy;
            float alpha=fminf(kMaxAlpha,a.w)*exp2f(fminf(0.f,power));
            if(alpha<1.f/256.f)continue;
            const float w=T*alpha;
            float4 h=attr[k];
            if constexpr(!BACK){
                s.x+=w*h.x; s.y+=w*h.y; s.z+=w*h.z; s.w+=w*h.w;
            } else {
                // Remove the current contribution to recover the post-splat tail.
                s.x-=w*h.x; s.y-=w*h.y; s.z-=w*h.z; s.w-=w*h.w;
                int id=ids[k],j=id-f.base;
                float4* dg=f.grad+j;
                atomicAdd(&dg->x,w*g.x); atomicAdd(&dg->y,w*g.y);
                atomicAdd(&dg->z,w*g.z); atomicAdd(&dg->w,w*g.w);
                float glog=w*(h.x*g.x+h.y*g.y+h.z*g.z+h.w*g.w)
                    -alpha/(1.f-alpha)*(s.x*g.x+s.y*g.y+s.z*g.z+s.w*g.w);
                auto& d=grads[id];
                const float A=a.x/kConicLog2Scale, B=a.y/kConicLog2Scale, C=a.z/kConicLog2Scale;
                atomicAdd(&d.dL_dmean2D.x,glog*(A*dx+B*dy)*(.5f*f.W));
                atomicAdd(&d.dL_dmean2D.y,glog*(B*dx+C*dy)*(.5f*f.H));
                // The symmetric off-diagonal derivative is split between Q01 and Q10.
                float aa=0,ab=0,cc=0;
                if(a.w<kMaxAlpha){
                    float sig=1.f/(1.f+__expf(-f.raw_opacity[j]));
                    atomicAdd(opacity+j,glog/fmaxf(sig,1e-6f));
                    // rho=sqrt(det(I - filter*Q)) from the upstream pixel filter.
                    float xx=1-kFilterVariance*A,yy=1-kFilterVariance*C,xy=kFilterVariance*B;
                    float det=xx*yy-xy*xy;
                    if(det>1e-5f){
                        float fct=kFilterVariance/det;
                        aa=fct*yy; ab=fct*xy; cc=fct*xx;
                    }
                }
                atomicAdd(&d.dL_dconic2D.x,-.5f*glog*(dx*dx+aa));
                atomicAdd(&d.dL_dconic2D.y,-.5f*glog*(dx*dy+ab));
                atomicAdd(&d.dL_dconic2D.z,-.5f*glog*(dy*dy+cc));
            }
            T*=1-alpha;
        }
    }
    if(!BACK && valid) {
        f.pixel[i]=s;
        f.alpha[i]=1.f-T;
        float q=-dot(v3(s),ray(f,x,y));
        f.depth[i]=(q>1.e-5f && s.w>0)?s.w/q:0.f;
        if(f.grad){ f.gz[i]=0.f; f.residual[i]={0,0,0,0}; }
    }
}

__device__ inline float sgn(float a){return float(a>0)-float(a<0);}
__global__ void consistency(Frame f) {
    if (pair_overflow::overflowed()) return;
    int i=threadIdx.x+blockIdx.x*blockDim.x;
    int x=i%f.w, y=i/f.w;
    if(x==0||y==0||x+1>=f.w||y+1>=f.h)return;
    const int l=i-1,r=i+1,u=i-f.w,b=i+f.w;
    const float* z=f.depth;
    if(!(f.alpha[i]>.1f && z[i]>0 && z[l]>0 && z[r]>0 && z[u]>0 && z[b]>0))return;
    vec3 rl=ray(f,x-1,y),rr=ray(f,x+1,y),ru=ray(f,x,y-1),rb=ray(f,x,y+1);
    vec3 X=rr*z[r]-rl*z[l],Y=ru*z[u]-rb*z[b];
    vec3 c=cross3(X,Y);
    float len2=dot(c,c);
    if(!(len2>1e-22f && isfinite(len2)))return;
    float inv=rsqrtf(len2);
    vec3 nd=c*inv;
    // PGSR's target opacity and the source-image edge weight are detached.
    vec3 e=v3(f.pixel[i])-nd*f.alpha[i];
    float gate=1.f-float(edge(f,x+f.x0,y+f.y0)-f.edges[0])/max(1,f.edges[1]-f.edges[0]);
    vec3 gn=vec3(sgn(e.x),sgn(e.y),sgn(e.z))*(gate*gate*f.weight);
    f.residual[i]={gn.x,gn.y,gn.z,0};
    vec3 gc=(gn-nd*dot(nd,gn))*(-f.alpha[i]*inv);
    vec3 gx=cross3(Y,gc),gy=cross3(gc,X);
    atomicAdd(f.gz+r, dot(gx,rr)); atomicAdd(f.gz+l,-dot(gx,rl));
    atomicAdd(f.gz+u, dot(gy,ru)); atomicAdd(f.gz+b,-dot(gy,rb));
}

void run(const Raster::Cameras& cams,const Raster::GaussianInputs& s,const Raster::ImageSettings& im,
    const uint2* ranges,const uint32_t* ids,const Mean2DConicOpacity* splats,const AdamStep* step,
    Mean2DConicColorGrad* grads,float* opacity,cudaStream_t stream,launch_graph::List* record,float* mem) {
    const int j=step?step->pg_view:0;
    const int W=im.width,H=im.height,P=s.P;
    const int tx=horizontalTiles(W),ty=verticalTiles(H);
    Frame f{};
    f.W=f.w=W; f.H=f.h=H; f.points=P; f.base=j*P;
    f.view=cams.viewmatrix+16*cams.image_indices.index[j];
    f.ix=2.f*cams.tan_fovx[j]/W; f.iy=2.f*cams.tan_fovy[j]/H;
    f.ranges=ranges+j*tx*ty; f.ids=ids; f.projected=splats;
    if(step){
        // Cycle through a 4x4 partition of full-resolution tiles. Each loss
        // uses true neighbouring rays; no interpolation or secondary image pyramid.
        int phase=step->pg_phase;
        int nx=std::min(tx,4),ny=std::min(ty,4);
        int px=phase%nx,py=(phase/nx)%ny;
        f.x0=BLOCK_X*(tx*px/nx); f.y0=BLOCK_Y*(ty*py/ny);
        f.w=std::min(W,BLOCK_X*(tx*(px+1)/nx))-f.x0;
        f.h=std::min(H,BLOCK_Y*(ty*(py+1)/ny))-f.y0;
        f.weight=step->pg_normal/std::max(1,(f.w-2)*(f.h-2));
        f.grad=(float4*)mem; mem+=4LL*P;
        f.target=step->pg_image;
        f.raw_opacity=step->opacity_param;
    }
    const int N=f.w*f.h;
    f.planes=(float4*)mem; f.pixel=f.planes+P;
    f.alpha=(float*)(f.pixel+N); f.depth=f.alpha+N;
    f.gz=f.depth+N;
    if(step){
        // Align the residual even for odd input sizes.
        f.residual=(float4*)(((uintptr_t)(f.gz+N)+15)&~uintptr_t(15));
        f.edges=(int*)(f.residual+N);
    }
    using launch_graph::launchOrRecord;
    launchOrRecord(stream,record,features,dim3((P+255)/256),dim3(256),0,f,
        (const float3*)s.means3D,(const vec3*)s.scales,(const vec4*)s.rotations);
    if(step)launchOrRecord(stream,record,extrema,dim3((W*H+255)/256),dim3(256),0,f);
    const dim3 grid(horizontalTiles(f.w),verticalTiles(f.h));
    launchOrRecord(stream,record,blend<false>,grid,dim3(BLOCK_SIZE),0,f,grads,opacity);
    if(step){
        launchOrRecord(stream,record,consistency,dim3((N+255)/256),dim3(256),0,f);
        launchOrRecord(stream,record,blend<true>,grid,dim3(BLOCK_SIZE),0,f,grads,opacity);
    }
}
}
