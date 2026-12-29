#include <cuda_runtime.h>
#include <cub/cub.cuh>
#include "vendor/cudaSift.h"
#include <algorithm>
#include <cmath>
#include <cstdio>
#include <vector>
#include "../matcher.cu"
#ifdef MATCH7
#include "top7.cuh"
static bool use_vector=true;
extern "C" void vector_mode(int enable){use_vector=enable!=0;}
#endif

// Preserve the quantized RootSIFT representation on the device between
// extraction, pair selection and full matching. No inter-scene feature cache.
static half *bank=nullptr;
static int image_count=0, stride=0;
static cublasHandle_t handle=nullptr;
// Owned on this GPU until geometric verification has consumed the row table.
static std::vector<int*> fine_blocks;
extern "C" int release_matches(){
    for(int *p:fine_blocks)CUDA(cudaFreeAsync(p,0));
    fine_blocks.clear();
    return 0;
}
extern "C" int begin_images(int n,int k){
    if(n<2 || n>4096 || k%256 || k<256 || k>8192)return -1;
    if(!handle){
        BLAS(cublasCreate(&handle));
        cudaMemPool_t pool;
        int dev;CUDA(cudaGetDevice(&dev));CUDA(cudaDeviceGetDefaultMemPool(&pool,dev));
        unsigned long long threshold=2ULL<<30;
        CUDA(cudaMemPoolSetAttribute(pool,cudaMemPoolAttrReleaseThreshold,&threshold));
    }
    if(release_matches())return -1;
    if(bank)CUDA(cudaFreeAsync(bank,0));
    bank=nullptr;
    image_count=n;stride=k;
    CUDA(cudaMallocAsync(&bank,size_t(n)*k*128*sizeof(half),0));
    return 0;
}
__global__ void reduce_counts(int* vals,int n,int* dst){
    int t=threadIdx.x;
    __shared__ int partial[8];
    int count=0;
    for(int j=t;j<n;j+=256)count+=vals[blockIdx.x*n+j]!=0;
    for(int s=16;s;s>>=1)count+=__shfl_down_sync(~0u,count,s);
    if(!(t%32))partial[t/32]=count;
    __syncthreads();
    if(!t){int sum=0;for(int j=0;j<8;j++)sum+=partial[j];dst[blockIdx.x]=sum;}
}
template<typename T>struct Tmp{
    T* p=nullptr;
    cudaError_t alloc(size_t n){return cudaMallocAsync(&p,n*sizeof(T),0);}
    ~Tmp(){if(p)cudaFreeAsync(p,0);}
};
static int match_impl(const int2* pairs,int count,int n,float ratio,int coarse,int* out,int** device){
    if(!bank || count<=0 || n<32 || n>stride || n%32)return -1;
    const int batch=std::min(count,std::min(1024,128*1024*1024/(n*n)));
    Tmp<half> sim;Tmp<half*> ptr;Tmp<int2> links;Tmp<int> best,scores;
    CUDA(sim.alloc(size_t(batch)*n*n));CUDA(ptr.alloc(3*batch));
    CUDA(links.alloc(count));CUDA(best.alloc(size_t(count)*n));
    CUDA(cudaMemcpy(links.p,pairs,count*sizeof(int2),cudaMemcpyHostToDevice));
    CUDA(cudaMemsetAsync(best.p,0,sizeof(int)*size_t(count)*n));
    float alpha=1,beta=0;
    for(int i=0;i<count;i+=batch){
        int b=std::min(batch,count-i);
        addresses<<<(b+127)/128,128>>>(bank,links.p+i,sim.p,ptr.p,stride*128,n,b);
        BLAS(cublasGemmBatchedEx(handle,CUBLAS_OP_T,CUBLAS_OP_N,n,n,128,&alpha,
            (const void**)ptr.p,CUDA_R_16F,128,(const void**)(ptr.p+b),CUDA_R_16F,128,
            &beta,(void**)(ptr.p+2*b),CUDA_R_16F,n,b,CUBLAS_COMPUTE_32F,CUBLAS_GEMM_DEFAULT_TENSOR_OP));
#ifdef MATCH7
        if(use_vector && n%256==0)
            top7<<<(b*n+7)/8,256>>>(sim.p,n,ratio*ratio,best.p+size_t(i)*n,b*n);
        else
#endif
            select_matches<<<(b*n+7)/8,256>>>(sim.p,n,ratio*ratio,best.p+size_t(i)*n,b*n);
    }
    if(device){
        // Bound outstanding work without synchronizing SIFT or the DMA stream.
        CUDA(cudaStreamSynchronize(0));
        fine_blocks.push_back(best.p);
        *device=best.p;
        best.p=nullptr;
    }else if(coarse){
        CUDA(scores.alloc(count));
        reduce_counts<<<count,256>>>(best.p,n,scores.p);
        CUDA(cudaMemcpy(out,scores.p,count*sizeof(int),cudaMemcpyDeviceToHost));
    }else CUDA(cudaMemcpy(out,best.p,size_t(count)*n*sizeof(int),cudaMemcpyDeviceToHost));
    return 0;
}
extern "C" int device_match(const int2* pairs,int count,int n,float ratio,int coarse,int* out){
    return match_impl(pairs,count,n,ratio,coarse,out,nullptr);
}
extern "C" int keep_match(const int2* pairs,int count,int n,float ratio,int** device){
    return match_impl(pairs,count,n,ratio,0,nullptr,device);
}
extern "C" int read_match(const int* device,size_t count,int* out){
    CUDA(cudaMemcpy(out,device,count*sizeof(int),cudaMemcpyDeviceToHost));
    return 0;
}

constexpr int MAX_SIFT=32768;
#define TRY(expr) do { cudaError_t rc=(expr); if(rc!=cudaSuccess){fprintf(stderr,"%s: %s\n",#expr,cudaGetErrorString(rc));return -__LINE__;} }while(0)
template<class T> struct Array {
    T *p=nullptr;
    cudaError_t alloc(size_t n){return cudaMalloc(&p,n*sizeof(T));}
    ~Array(){if(p)cudaFree(p);}
};
__global__ void gray(const uchar3 *bgr,float *dst,int width,int height,int pitch){
    int t=blockIdx.x*blockDim.x+threadIdx.x;
    if(t>=width*height)return;
    auto p=bgr[t]; dst[t/width*pitch+t%width]=.114f*p.x+.587f*p.y+.299f*p.z;
}
__global__ void rank_points(const SiftPoint *pts,int n,float *score,int *ids){
    int i=blockIdx.x*blockDim.x+threadIdx.x;
    if(i>=n)return;
    score[i]=fabsf(pts[i].sharpness)*sqrtf(fminf(pts[i].scale,10.f));
    ids[i]=i;
}
__global__ void gather(const SiftPoint *pts,int n,int *idx,int k,unsigned char *out,float2 *xy){
    int t=blockIdx.x*blockDim.x+threadIdx.x;
    int i=t/128,j=t%128;
    if(i>=k)return;
    if(i>=n){out[t]=0;return;}
    const SiftPoint& pt=pts[idx[i]];
    if(!j)xy[i]=make_float2(pt.xpos+.5f,pt.ypos+.5f);
    out[t]=(unsigned char)fminf(255.f,fmaxf(0.f,pt.data[j]*512.f+.5f));
}
// A single instance is reused on one device. CudaSift uses device-global scratch state.
struct Extractor {
    int w,h,k,up;
    Array<uchar3> bgr;
    CudaImage im;
    Array<float> score,sorted,plane;
    Array<int> ids,rank;
    Array<unsigned char> packed,scratch;
    Array<float2> kp;
    SiftData features{};
    float *temp=nullptr;
    size_t bytes=0;
    ~Extractor(){if(temp)FreeSiftTempMemory(temp);if(features.d_data)FreeSiftData(features);}
    int init(int W,int H,int K,int scaleUp){
        w=W; h=H; k=K; up=scaleUp;
        int pitch=((w+127)/128)*128;
        TRY(bgr.alloc(w*h));TRY(plane.alloc(pitch*h));TRY(kp.alloc(k));TRY(packed.alloc(k*128));
        TRY(score.alloc(MAX_SIFT));TRY(sorted.alloc(MAX_SIFT));TRY(ids.alloc(MAX_SIFT));TRY(rank.alloc(MAX_SIFT));
        TRY(cub::DeviceRadixSort::SortPairsDescending(nullptr,bytes,score.p,sorted.p,ids.p,rank.p,MAX_SIFT));
        TRY(scratch.alloc(bytes));
        im.Allocate(w,h,pitch,false,plane.p);
        InitSiftData(features,MAX_SIFT,false,true);
        temp=AllocSiftTempMemory(w,h,5,up);
        return 0;
    }
};
static Extractor *ctx=nullptr;
extern "C" int extract(const unsigned char *src,int w,int h,int k,int up,float threshold,
                       int index,float2 *coords){
    if(w<64 || h<64 || k!=stride || index<0 || index>=image_count || !bank)return -1;
    half *dst=bank+size_t(index)*stride*128;
    if(!ctx || w!=ctx->w || h!=ctx->h || k!=ctx->k || up!=ctx->up){
        delete ctx;ctx=new Extractor;
        int rc=ctx->init(w,h,k,up);
        if(rc){ delete ctx;ctx=nullptr;return rc; }
    }
    auto &e=*ctx;
    TRY(cudaMemcpy(e.bgr.p,src,w*h*3,cudaMemcpyHostToDevice));
    gray<<<(w*h+255)/256,256>>>(e.bgr.p,e.plane.p,w,h,e.im.pitch);
    ExtractSift(e.features,e.im,5,1.f,threshold,0.f,up,e.temp);
    int n=e.features.numPts;
    if(!n){TRY(cudaMemset(dst,0,k*128*sizeof(half)));return 0;}
    rank_points<<<(n+255)/256,256>>>(e.features.d_data,n,e.score.p,e.ids.p);
    size_t bytes=e.bytes;
    TRY(cub::DeviceRadixSort::SortPairsDescending(e.scratch.p,bytes,e.score.p,e.sorted.p,e.ids.p,e.rank.p,n));
    gather<<<(k+1)/2,256>>>(e.features.d_data,n,e.rank.p,k,e.packed.p,e.kp.p);
    rootsift<<<(k+7)/8,256>>>((uchar4*)e.packed.p,dst,k);
    TRY(cudaMemcpy(coords,e.kp.p,std::min(n,k)*sizeof(float2),cudaMemcpyDeviceToHost));
    return std::min(n,k);
}
extern "C" void release_extractor(){
    release_matches();
    delete ctx;ctx=nullptr;
    if(bank)cudaFree(bank);bank=nullptr;
    if(handle)cublasDestroy(handle);handle=nullptr;
}
