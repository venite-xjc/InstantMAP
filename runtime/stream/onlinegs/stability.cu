// Stream-v9 only. Run between training slices on the mapper CUDA stream.
#include <cuda_runtime.h>
#include <cmath>
__device__ float clip(float x,float d){return fminf(d,fmaxf(-d,x));}
__device__ signed char code(float x,int e){
    return (signed char)__float2int_rn(clip(ldexpf(x,-e),127.f));
}
// Fit the common luminance more freely than angular chroma. Do not change
// the exponent of a shared block or touch padding in its final partial warp.
__global__ void project(int n,signed char *rest,float *dc,float strength){
    int i=blockIdx.x*blockDim.x+threadIdx.x;
    if(i>=n)return;
    int lane=i%32;
    signed char *block=rest+(i/32)*47*32;
    for(int k=0;k<15;k++){
        signed char* v=block+k*96;
        const signed char* e=block+45*32+k*4;
        float r=ldexpf(float(v[2*lane]),e[0]);
        float g=ldexpf(float(v[2*lane+1]),e[1]);
        float b=ldexpf(float(v[64+lane]),e[2]);
        float y=(r+g+b)/3.f;
        float m=clip(y*(1.f-.045f*strength),k<3?.55f:.33f);
        float keep=1.f-strength*(k<3?.48f:.66f);
        float bound=k<3?.13f:.078f;
        v[2*lane]=code(m+clip((r-y)*keep,bound),e[0]);
        v[2*lane+1]=code(m+clip((g-y)*keep,bound),e[1]);
        v[64+lane]=code(m+clip((b-y)*keep,bound),e[2]);
    }
    // Allow modest overshoot for view-independent appearance.
    for(int k=0;k<3;k++)dc[i*3+k]=clip(dc[i*3+k],2.08f);
}
struct View {float mat[12];};
__device__ inline float dotv(const View& v,int j,float3 p){
    return v.mat[j*3]*p.x+v.mat[j*3+1]*p.y+v.mat[j*3+2]*p.z+v.mat[9+j];
}
// Only attenuate points well in front of sparse observed surfaces in
// multiple cameras. Nearby measurements in another view veto the decision.
__global__ void votes(int n,int m,int w,int h,float f,const View* views,
    const float *depths,const float3* pts,float* opacity,int* counts){
    int i=blockIdx.x*blockDim.x+threadIdx.x;
    if(i>=n || opacity[i]<-5.f)return;
    float3 p=pts[i];
    int conflict=0,hits=0;
    int W=(w+31)/32,H=(h+31)/32;
    for(int j=0;j<m;j++){
        const View& v=views[j];
        float z=dotv(v,2,p);
        if(!(z>.2f))continue;
        float a=f/z;
        float u=dotv(v,0,p)*a+w*.5f, t=dotv(v,1,p)*a+h*.5f;
        if(!(u>=0 && u<w && t>=0 && t<h))continue;
        int idx=(j*H+int(t)/32)*W+int(u)/32;
        float d=depths[idx];
        if(!(d>0))continue;
        if(z<.72f*d)conflict++;
        else if(z>.87f*d && z<1.17f*d && ++hits>=2)return;
    }
    if(conflict>=3 && !hits){
        opacity[i]=fmaxf(-8.f,opacity[i]-(conflict>=6?2.8f:1.35f));
        atomicAdd(counts,1);
    }
}
extern "C" int regularize(int n,signed char* rest,float* dc,float strength,cudaStream_t stream){
    project<<<(n+127)/128,128,0,stream>>>(n,rest,dc,strength);
    return cudaGetLastError();
}
extern "C" int clean(int n,int m,int w,int h,float f,const View* views,const float* d,
                      const float3* xyz,float* opacity,int* num,cudaStream_t stream){
    votes<<<(n+127)/128,128,0,stream>>>(n,m,w,h,f,views,d,xyz,opacity,num);
    return cudaGetLastError();
}
