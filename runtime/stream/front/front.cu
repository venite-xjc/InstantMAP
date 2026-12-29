// Compile an isolated copy of the v10 kernels and CUDA graph without touching
// v10's shared library, source files, global state, or offline entry points.
#include "graph10.cu"
#include "tracking.cuh"

namespace {
Pinned result;
static_assert(sizeof(float2)==8 && sizeof(uchar3)==3 && sizeof(int2)==8);
}

extern "C" int stream_open(int w,int h,int cap,int k,float threshold){
    if(active) return -1;
    int rc=begin_images(cap,k);
    if(rc)return rc;
    if((rc=graph_start(w,h,k,threshold)))return rc;
    return result.reserve(size_t(k)*(sizeof(float2)+sizeof(uchar3))+sizeof(int));
}

// Python owns the destination arrays. Return only this slot's metadata,
// retaining the full FP16 descriptor bank and graph between submissions.
// The only wait on success is for the detector stream after compact D2H.
extern "C" int stream_extract(int slot,const unsigned char *bgr,
                              float2 *xy,uchar3 *rgb,int *count, unsigned char *capture){
    if(!active || !result.ptr || !xy || !rgb || !count)return -1;
    int rc=graph_submit(slot,bgr);
    if(rc)return rc;
    auto& g=*active;
    if(capture) {
        // Preserve the uploaded bytes for training before recycling the SIFT slot.
        auto& src = g.slots[(g.sequence-1)%SLOTS];
        TRY(cudaMemcpyAsync(capture,src.dev.p,g.pixels*3,cudaMemcpyDeviceToDevice,g.compute));
    }
    size_t from=size_t(slot)*g.k;
    size_t xbytes=sizeof(float2)*g.k,cbytes=sizeof(uchar3)*g.k;
    auto* host=result.ptr;
    TRY(cudaMemcpyAsync(host,g.xy.p+from,xbytes,cudaMemcpyDeviceToHost,g.compute));
    TRY(cudaMemcpyAsync(host+xbytes,g.rgb.p+from,cbytes,cudaMemcpyDeviceToHost,g.compute));
    TRY(cudaMemcpyAsync(host+xbytes+cbytes,g.counts.p+slot,sizeof(int),cudaMemcpyDeviceToHost,g.compute));
    TRY(cudaStreamSynchronize(g.compute));
    memcpy(count,host+xbytes+cbytes,sizeof(int));
    if(*count<0 || *count>g.k)return -2;
    memcpy(xy,host,sizeof(float2)*(*count));
    memcpy(rgb,host+xbytes,sizeof(uchar3)*(*count));
    return 0;
}

extern "C" int stream_close(){
    tracking.reset();
    release_graph();
    result.clear();
    return 0;
}
