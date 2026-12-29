// Batched CudaSift frontend. Kernel launches mirror vendor/cudaSiftH.cu
// (Mårten Björkman, MIT, see vendor/LICENSE). The counter symbols are
// device-global: exactly one stream may execute the detector at a time.
#include <cstring>
#include <memory>
#include <vector>
#include "extract.cu"
#include "vendor/cudaSiftH.cu"
#include "selected.cuh"
namespace {
constexpr int LEVELS=5, SLOTS=3;
__global__ void score_all(const SiftPoint *pts,float *score,int *ids){
    int i=blockIdx.x*blockDim.x+threadIdx.x;
    if(i>=MAX_SIFT)return;
    ids[i]=i;
    // Full image scale is needed even before materializing the descriptor.
    score[i]=i<d_PointCounter[10] ?
        fabsf(pts[i].sharpness)*sqrtf(fminf(pts[i].scale*pts[i].subsampling,10.f)) : -1.f;
}

// One warp per feature. Preserve the uint8 quantization used by the matcher.
__global__ void store_features(const SiftPoint *pts,const int *order,int k,
        const uchar3 *bgr,int w,int h,half *dest,float2 *xy,uchar3 *rgb,int *count){
    int i=blockIdx.x*8+threadIdx.x/32, lane=threadIdx.x%32;
    int n=min(k,int(d_PointCounter[10]));
    if(!i && !lane)*count=n;
    if(i>=k)return;
    int offset=i*128+4*lane;
    if(i>=n){
        *reinterpret_cast<unsigned long long*>(dest+offset)=0;
        if(!lane){xy[i]=make_float2(0,0);rgb[i]=make_uchar3(0,0,0);}
        return;
    }
    const SiftPoint& pt=pts[order[i]];
    float v[4];
    #pragma unroll
    for(int j=0;j<4;j++)
        v[j]=float(int(fminf(255.f,fmaxf(0.f,pt.data[4*lane+j]*512.f+.5f))));
    float sum=v[0]+v[1]+v[2]+v[3];
    for(int j=16;j;j>>=1)sum+=__shfl_xor_sync(0xffffffff,sum,j);
    float inv=1.f/fmaxf(1.f,sum);
    half2 *d=reinterpret_cast<half2*>(dest+offset);
    d[0]=__floats2half2_rn(sqrtf(v[0]*inv),sqrtf(v[1]*inv));
    d[1]=__floats2half2_rn(sqrtf(v[2]*inv),sqrtf(v[3]*inv));
    if(!lane){
        float x=pt.xpos+.5f,y=pt.ypos+.5f;
        xy[i]=make_float2(x,y);
        uchar3 c=bgr[min(max(int(y),0),h-1)*w+min(max(int(x),0),w-1)];
        rgb[i]=make_uchar3(c.z,c.y,c.x);
    }
}

// Reuse only empty staging storage across scenes. Every submitted frame
// overwrites its slot before DMA. No image or feature is looked up by name.
struct Pinned {
    unsigned char *ptr=nullptr;
    size_t capacity=0;
    int reserve(size_t size){
        if(capacity>=size)return 0;
        clear();
        size=(size+4194303)&~size_t(4194303);
        // A pinned host allocation failure is not evidence of VRAM exhaustion.
        auto status=cudaMallocHost(&ptr,size);
        if(status!=cudaSuccess){
            fprintf(stderr,"cudaMallocHost failed: %s\n",cudaGetErrorString(status));
            return -__LINE__;
        }
        capacity=size;
        return 0;
    }
    void clear(){
        if(ptr)cudaFreeHost(ptr);
        ptr=nullptr; capacity=0;
    }
} staging;

struct Slot {
    Tmp<uchar3> dev;
    uchar3 *host=nullptr;
    cudaEvent_t ready=nullptr,used=nullptr;
    bool busy=false;
    ~Slot(){
        if(ready)cudaEventDestroy(ready);
        if(used)cudaEventDestroy(used);
    }
};

struct Frontend {
    int w,h,k,n;
    size_t pixels,sort_bytes=0;
    // Optional caller-owned [n,h,w,3] uint8 BGR storage. Borrowed until graph_close.
    uchar3 *frames=nullptr;
    float threshold;
    cudaStream_t compute=nullptr,transfer=nullptr;
    cudaGraphExec_t graph=nullptr;
    std::vector<cudaEvent_t> fences;
    Slot slots[SLOTS];
    int sequence=0;
    Textures tex{};
    Tmp<float> gray_image,level[LEVELS],dog,score,sorted;
    Tmp<SiftPoint> points;
    Tmp<int> ids,order,counts;
    Tmp<unsigned char> scratch;
    Tmp<float2> xy;
    Tmp<uchar3> rgb;
    unsigned int *counter=nullptr;
    ~Frontend(){
        if(compute)cudaStreamSynchronize(compute);
        if(transfer)cudaStreamSynchronize(transfer);
        if(graph)cudaGraphExecDestroy(graph);
        for(auto fence:fences)if(fence)cudaEventDestroy(fence);
        for(auto t:tex.obj)if(t)cudaDestroyTextureObject(t);
        if(compute)cudaStreamDestroy(compute);
        if(transfer)cudaStreamDestroy(transfer);
    }
    int pitch(int i)const{return ((w>>i)+127)&~127;}
    int init(int width,int height,int cap,float thresh,uchar3 *shared=nullptr){
        w=width; h=height; k=stride; n=image_count; threshold=thresh;
        pixels=size_t(w)*h;
        if(w<64 || h<64 || pixels>64000000 || cap!=k || !bank)return -1;
        frames=shared;
        if(frames){
            static_assert(sizeof(uchar3)==3);
            cudaPointerAttributes attr{};
            int device;
            TRY(cudaGetDevice(&device));
            TRY(cudaPointerGetAttributes(&attr,frames));
            if(attr.type!=cudaMemoryTypeDevice || attr.device!=device)return -2;
        }
        TRY(cudaStreamSynchronize(0)); // descriptor bank allocated by begin_images
        TRY(cudaStreamCreateWithFlags(&compute,cudaStreamNonBlocking));
        TRY(cudaStreamCreateWithFlags(&transfer,cudaStreamNonBlocking));
        fences.resize(n,nullptr);
        TRY(gray_image.alloc(size_t(pitch(0))*(h+32)));
        TRY(dog.alloc(size_t(pitch(0))*(h+8)*(NUM_SCALES+3)));
        TRY(points.alloc(MAX_SIFT));TRY(score.alloc(MAX_SIFT));TRY(sorted.alloc(MAX_SIFT));
        TRY(ids.alloc(MAX_SIFT));TRY(order.alloc(MAX_SIFT));
        TRY(counts.alloc(n));TRY(xy.alloc(size_t(n)*k));TRY(rgb.alloc(size_t(n)*k));
        TRY(cub::DeviceRadixSort::SortPairsDescending(nullptr,sort_bytes,score.p,sorted.p,
                                                      ids.p,order.p,MAX_SIFT,0,32,compute));
        TRY(scratch.alloc(sort_bytes));
        for(int i=0;i<LEVELS;i++){
            // ScaleDown writes whole half-tiles even on the final odd row.
            TRY(level[i].alloc(size_t(pitch(i))*((h>>i)+32)));
        }
        // Pool allocations run on the default stream. Both nonblocking
        // streams and texture creation must see them before use.
        if(!frames)for(auto &s:slots)TRY(s.dev.alloc(pixels));
        TRY(cudaStreamSynchronize(0));
        for(int i=0;i<LEVELS;i++){
            cudaResourceDesc r{};
            r.resType=cudaResourceTypePitch2D;
            r.res.pitch2D.devPtr=level[i].p;r.res.pitch2D.desc=cudaCreateChannelDesc<float>();
            r.res.pitch2D.width=w>>i;r.res.pitch2D.height=h>>i;
            r.res.pitch2D.pitchInBytes=pitch(i)*sizeof(float);
            cudaTextureDesc t{};
            t.addressMode[0]=t.addressMode[1]=cudaAddressModeClamp;
            t.filterMode=cudaFilterModeLinear;t.readMode=cudaReadModeElementType;
            TRY(cudaCreateTextureObject(&tex.obj[i],&r,&t,nullptr));
        }
        if(staging.reserve(pixels*3*SLOTS))return -__LINE__;
        for(int i=0;i<SLOTS;i++){
            auto &s=slots[i];
            s.host=reinterpret_cast<uchar3*>(staging.ptr)+pixels*i;
            TRY(cudaEventCreateWithFlags(&s.ready,cudaEventDisableTiming));
            if(!frames)TRY(cudaEventCreateWithFlags(&s.used,cudaEventDisableTiming));
        }
        float laplace[8*12*16]{},low[2*LOWPASS_R+1],down[5];
        PrepareLaplaceKernels(LEVELS,0.f,laplace);
        auto gaussian=[](float *a,int radius,float scale){
            float s=0;
            for(int i=-radius;i<=radius;i++)s+=(a[i+radius]=expf(-float(i*i)*scale));
            for(int i=0;i<=radius*2;i++)a[i]/=s;
        };
        gaussian(low,LOWPASS_R,.5f);gaussian(down,2,1.f);
        int max_points=MAX_SIFT;
        TRY(cudaGetSymbolAddress((void**)&counter,d_PointCounter));
        TRY(cudaMemcpyToSymbol(d_MaxNumPoints,&max_points,sizeof(int)));
        TRY(cudaMemcpyToSymbol(d_LaplaceKernel,laplace,sizeof(laplace)));
        TRY(cudaMemcpyToSymbol(d_LowPassKernel,low,sizeof(low)));
        TRY(cudaMemcpyToSymbol(d_ScaleDownKernel,down,sizeof(down)));
        cudaGraph_t captured=nullptr;
        TRY(cudaStreamBeginCapture(compute,cudaStreamCaptureModeThreadLocal));
        int rc=record();
        cudaError_t status=cudaStreamEndCapture(compute,&captured);
        if(rc || status!=cudaSuccess){if(captured)cudaGraphDestroy(captured);return -__LINE__;}
        status=cudaGraphInstantiate(&graph,captured,nullptr,nullptr,0);
        cudaGraphDestroy(captured);
        TRY(status);
        return 0;
    }
    int record(){
        TRY(cudaMemsetAsync(counter,0,17*sizeof(int),compute));
        dim3 blocks(iDivUp(w,LOWPASS_W),iDivUp(h,LOWPASS_H));
        LowPassBlock<<<blocks,dim3(LOWPASS_W+2*LOWPASS_R,4),0,compute>>>(
            gray_image.p,level[0].p,w,pitch(0),h);
        for(int i=0;i<LEVELS-1;i++){
            dim3 grid(iDivUp(w>>i,SCALEDOWN_W),iDivUp(h>>i,SCALEDOWN_H));
            ScaleDown<<<grid,SCALEDOWN_W+4,0,compute>>>(
                level[i+1].p,level[i].p,w>>i,pitch(i),h>>i,pitch(i+1));
        }
        for(int i=LEVELS-1;i>=0;i--){
            int width=w>>i,height=h>>i,p=pitch(i),octave=LEVELS-i;
            dim3 lap(iDivUp(width,LAPLACE_W),height);
            LaplaceMultiMem<<<lap,LAPLACE_W+2*LAPLACE_R,0,compute>>>(
                level[i].p,dog.p,width,p,height,octave);
            dim3 grid(iDivUp(width,MINMAX_W)*NUM_SCALES,iDivUp(height,MINMAX_H));
            FindPointsMultiNew<<<grid,MINMAX_W+2,0,compute>>>(dog.p,points.p,
                width,p,height,float(1<<i),0.f,threshold,1.f/NUM_SCALES,10.f,octave);
            ComputeOrientationsCONST<<<512,121,0,compute>>>(tex.obj[i],points.p,octave);
        }
        score_all<<<MAX_SIFT/256,256,0,compute>>>(points.p,score.p,ids.p);
        TRY(cub::DeviceRadixSort::SortPairsDescending(scratch.p,sort_bytes,score.p,sorted.p,
                                                       ids.p,order.p,MAX_SIFT,0,32,compute));
        selected_descriptors<<<k,dim3(16,8),0,compute>>>(points.p,order.p,tex,k);
        TRY(cudaGetLastError());
        return 0;
    }
    int submit(int index,const unsigned char *bgr){
        if(index<0 || index>=n || !bgr)return -1;
        Slot &s=slots[sequence++%SLOTS];
        if(s.busy){
            // Reuse pinned host slots after DMA. Only the rolling device
            // buffers need to wait for the preceding SIFT color lookup.
            TRY(cudaEventSynchronize(s.ready));
            if(!frames)TRY(cudaStreamWaitEvent(transfer,s.used));
        }
        // Input-specific kernels sit outside the graph. Each image owns
        // its final row in the shared tensor even for out-of-order decoding.
        auto *frame=frames ? frames+size_t(index)*pixels : s.dev.p;
        memcpy(s.host,bgr,pixels*3);
        TRY(cudaMemcpyAsync(frame,s.host,pixels*3,cudaMemcpyHostToDevice,transfer));
        TRY(cudaEventRecord(s.ready,transfer));
        TRY(cudaStreamWaitEvent(compute,s.ready));
        size_t start=size_t(index)*k;
        gray<<<(pixels+255)/256,256,0,compute>>>(frame,gray_image.p,w,h,pitch(0));
        TRY(cudaGraphLaunch(graph,compute));
        store_features<<<k/8,256,0,compute>>>(points.p,order.p,k,frame,w,h,bank+start*128,
                                            xy.p+start,rgb.p+start,counts.p+index);
        TRY(cudaGetLastError());
        if(!frames)TRY(cudaEventRecord(s.used,compute));
        s.busy=true;
        return 0;
    }
};
std::unique_ptr<Frontend> active;
}
extern "C" int graph_start(int w,int h,int k,float threshold){
    active.reset(new Frontend);
    return active->init(w,h,k,threshold);
}
extern "C" int graph_start_shared(int w,int h,int k,float threshold,uchar3 *frames,int n){
    if(!frames || n!=image_count)return -1;
    active.reset(new Frontend);
    return active->init(w,h,k,threshold,frames);
}
extern "C" int graph_submit(int index,const unsigned char *bgr){
    if(!active)return -1;
    return active->submit(index,bgr);
}
// Each fence is written once, then consumed by the matcher worker. The
// default stream is independent of the two nonblocking frontend streams.
extern "C" int graph_record(int group){
    if(!active || group<0 || group>=active->n || active->fences[group])return -1;
    auto &e=active->fences[group];
    TRY(cudaEventCreateWithFlags(&e,cudaEventDisableTiming));
    TRY(cudaEventRecord(e,active->compute));
    return 0;
}
extern "C" int graph_wait(int group){
    if(!active || group<0 || group>=active->n || !active->fences[group])return -1;
    TRY(cudaStreamWaitEvent(0,active->fences[group]));
    return 0;
}
extern "C" int graph_drain(){
    if(!active)return -1;
    TRY(cudaStreamSynchronize(active->compute));
    return 0;
}
extern "C" int graph_finish(float2 *coords,uchar3 *rgb,int *counts){
    if(!active)return -1;
    auto &g=*active;
    TRY(cudaStreamSynchronize(g.compute));
    TRY(cudaMemcpy(counts,g.counts.p,g.n*sizeof(int),cudaMemcpyDeviceToHost));
    TRY(cudaMemcpy(coords,g.xy.p,size_t(g.n)*g.k*sizeof(float2),cudaMemcpyDeviceToHost));
    TRY(cudaMemcpy(rgb,g.rgb.p,size_t(g.n)*g.k*sizeof(uchar3),cudaMemcpyDeviceToHost));
    return 0;
}
extern "C" int graph_close(){
    active.reset();
    TRY(cudaStreamSynchronize(0));
    return 0;
}
extern "C" void release_graph(){
    active.reset();
    staging.clear();
    release_extractor();
}
