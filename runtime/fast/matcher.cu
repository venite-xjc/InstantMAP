#include <cuda_runtime.h>
#include <cuda_fp16.h>
#include <cublas_v2.h>
#include <cstdio>
#include <algorithm>

// Row-major, contiguous RootSIFT descriptors. One warp per descriptor.
static __global__ void rootsift(const uchar4* src, half* dst, int rows) {
    const int t=blockIdx.x*blockDim.x+threadIdx.x;
    if(t>=rows*32) return;
    const auto a=src[t];
    float sum=a.x+a.y+a.z+a.w;
    for(int i=16;i;i/=2) sum+=__shfl_xor_sync(0xffffffff,sum,i);
    float inv=1.f/fmaxf(1.f,sum);
    dst[4*t]=sqrtf(a.x*inv); dst[4*t+1]=sqrtf(a.y*inv);
    dst[4*t+2]=sqrtf(a.z*inv); dst[4*t+3]=sqrtf(a.w*inv);
}

static __global__ void addresses(half* desc,int2* pairs,half* sim,half** ptr,int pitch,int n,int batch){
    int i=blockIdx.x*blockDim.x+threadIdx.x;
    if(i>=batch) return;
    ptr[i]=desc+size_t(pairs[i].y)*pitch;
    ptr[i+batch]=desc+size_t(pairs[i].x)*pitch;
    ptr[i+batch*2]=sim+size_t(i)*n*n;
}

// Find best and runner-up over all columns, preserving ties as ambiguous.
static __global__ void select_matches(half* sim,int n,float r2,int* best,int rows) {
    int t=blockIdx.x*blockDim.x+threadIdx.x, i=t/32, lane=t%32;
    if(i>=rows) return;
    const auto row=sim+size_t(i)*n;
    float a=-1,b=-1; int index=-1;
    for(int j=lane;j<n;j+=32){
        float v=__half2float(row[j]);
        if(v>a){b=a; a=v; index=j;} else b=fmaxf(b,v);
    }
    for(int k=16;k;k/=2){
        float x=__shfl_down_sync(0xffffffff,a,k), y=__shfl_down_sync(0xffffffff,b,k);
        int j=__shfl_down_sync(0xffffffff,index,k);
        if(x>a){b=fmaxf(y,a); a=x; index=j;} else b=fmaxf(b,x);
    }
    if(lane==0 && a>.70f && 1-a<r2*(1-b)){
        // One-to-one among ratio-test survivors. Upper bits sort by similarity.
        unsigned int key=(__half_as_ushort(__float2half(a))<<16)|(i%n);
        atomicMax((unsigned int*)(best+(i/n)*n+index),key);
    }
}

// Other errors retain their signed source line. Never infer the CUDA error
// from that line number in the Python process receiving the match results.
static constexpr int MATCHER_OOM = -1000002;  // instantmap/sfm/_cuda.py
static int matcher_error(cudaError_t rc, const char* op, int line) {
    fprintf(stderr,"%s failed: %s (%s)\n",op,cudaGetErrorString(rc),cudaGetErrorName(rc));
    return rc == cudaErrorMemoryAllocation ? MATCHER_OOM : line;
}
#define CUDA(x) do{auto rc=(x);if(rc!=cudaSuccess)return matcher_error(rc,#x,__LINE__);}while(0)
#define BLAS(x) do{auto rc=(x);if(rc!=CUBLAS_STATUS_SUCCESS){ \
    fprintf(stderr,"%s failed: %s (%d)\n",#x,rc==CUBLAS_STATUS_ALLOC_FAILED?"CUBLAS_STATUS_ALLOC_FAILED":"cuBLAS",int(rc)); \
    return rc==CUBLAS_STATUS_ALLOC_FAILED?MATCHER_OOM:__LINE__;}}while(0)
template<class T> struct Buf{
    T* p=nullptr;
    cudaError_t alloc(size_t n){return cudaMalloc(&p,n*sizeof(T));}
    ~Buf(){if(p)cudaFree(p);}
};
struct Blas { cublasHandle_t h=nullptr; ~Blas(){if(h)cublasDestroy(h);} };
extern "C" int match(const unsigned char* data,int images,int pitch,const int2* host_pairs,
                     int count,int n,float ratio,int* host_out){
    if(n<32 || n%32 || n>pitch || pitch>8192 || images<=0 || images>4096 || count<=0)return -1;
    const int batch=std::min(count,std::min(1024,128*1024*1024/(n*n)));
    size_t rows=size_t(images)*pitch;
    Blas ctx; BLAS(cublasCreate(&ctx.h));
    Buf<half> desc,sim; Buf<uchar4> input; Buf<half*> ptr; Buf<int2> pairs; Buf<int> best;
    CUDA(input.alloc(rows*32));CUDA(desc.alloc(rows*128));CUDA(sim.alloc(size_t(batch)*n*n));
    CUDA(ptr.alloc(3*batch));CUDA(pairs.alloc(count));CUDA(best.alloc(size_t(count)*n));
    CUDA(cudaMemcpy(input.p,data,rows*128,cudaMemcpyHostToDevice));
    CUDA(cudaMemcpy(pairs.p,host_pairs,sizeof(int2)*count,cudaMemcpyHostToDevice));
    CUDA(cudaMemset(best.p,0,sizeof(int)*size_t(count)*n));
    rootsift<<<(rows+7)/8,256>>>(input.p,desc.p,rows);
    float alpha=1, beta=0;
    for(int i=0;i<count;i+=batch){
        int b=std::min(batch,count-i);
        addresses<<<(b+127)/128,128>>>(desc.p,pairs.p+i,sim.p,ptr.p,pitch*128,n,b);
        BLAS(cublasGemmBatchedEx(ctx.h,CUBLAS_OP_T,CUBLAS_OP_N,n,n,128,&alpha,
            (const void**)ptr.p,CUDA_R_16F,128,(const void**)(ptr.p+b),CUDA_R_16F,128,
            &beta,(void**)(ptr.p+2*b),CUDA_R_16F,n,b,CUBLAS_COMPUTE_32F,CUBLAS_GEMM_DEFAULT_TENSOR_OP));
        select_matches<<<(b*n+7)/8,256>>>(sim.p,n,ratio*ratio,best.p+size_t(i)*n,b*n);
        CUDA(cudaGetLastError());
    }
    CUDA(cudaMemcpy(host_out,best.p,sizeof(int)*size_t(count)*n,cudaMemcpyDeviceToHost));
    return 0;
}
