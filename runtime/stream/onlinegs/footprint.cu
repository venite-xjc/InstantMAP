// Camera-consistent constraints on InstantMAP's Gaussian tensors.
// Keep packed SH and optimizer indexing intact. The renderer accepts log sigmas.
#include <cuda_runtime.h>
#include <cmath>

struct Pose { float p[12]; };
__device__ inline float coord(const Pose& a, int j, float3 x) {
    return x.x*a.p[3*j]+x.y*a.p[3*j+1]+x.z*a.p[3*j+2]+a.p[9+j];
}

__global__ void project_bounds(int n,int m,int w,int h,float f,float px,float strength,
    const Pose *views,const float *depths,const float3 *xyz,float *opacity,
    float3 *sigma,int *counts) {
    int i=blockIdx.x*blockDim.x+threadIdx.x;
    if(i>=n)return;
    float3 p=xyz[i];
    float z0=INFINITY, z1=INFINITY, z2=INFINITY;
    int bad=0, close=0, hits=0, first=-1,last=-1;
    int W=(w+31)/32,H=(h+31)/32;
    for (int j=0;j<m;j++){
        const Pose &a=views[j];
        float z=coord(a,2,p);
        if(!(z>1e-5f)) continue;
        float x=f*coord(a,0,p)/z+.5f*w, y=f*coord(a,1,p)/z+.5f*h;
        if(!(x>=0 && x<w && y>=0 && y<h))continue;
        z2=fminf(z2,fmaxf(z,z1));
        z1=fminf(z1,fmaxf(z,z0));
        z0=fminf(z,z0);
        float d=depths[(j*H+int(y)/32)*W+int(x)/32];
        if(!(d>0))continue;
        if(z<.70f*d) {
            if(!bad) first=j;
            bad++; last=j;
            if(z<.48f*d)close++;
        }
        if(z>.84f*d && z<1.18f*d)hits++;
    }
    // Require multiple separated contradictions and veto when even one
    // observed nearby surface may explain this Gaussian.
    if(!hits && bad>=3 && last-first>=3 && opacity[i]>-6.f && strength>0.f){
        float b=(close>=3 || bad>=7)?3.f:1.25f;
        opacity[i]=fmaxf(-9.f,opacity[i]-strength*b);
        atomicAdd(counts,1);
        if(opacity[i]<-5.55f)atomicAdd(counts+1,1);
    }
    if(!isfinite(z2) || px<=0.f)return;
    // Third-nearest in-frame depth avoids a single grazing view. This is
    // an axis/depth proxy for a 1 sigma radius, not an ellipse raster bound.
    float limit=logf(fmaxf(1.e-7f,z2*px/f));
    float3 s=sigma[i];
    if(fmaxf(s.x,fmaxf(s.y,s.z))>limit){
        sigma[i]=make_float3(fminf(s.x,limit),fminf(s.y,limit),fminf(s.z,limit));
        atomicAdd(counts+2,1);
    }
}
extern "C" int constrain(int n,int m,int w,int h,float f,float px,float strength,
    const Pose *views,const float *depths,const float3 *xyz,float *opacity,
    float3 *sigma,int *counts,cudaStream_t stream) {
    project_bounds<<<(n+127)/128,128,0,stream>>>(n,m,w,h,f,px,strength,
        views,depths,xyz,opacity,sigma,counts);
    return cudaGetLastError();
}
