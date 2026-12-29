// Only the final transient slot is used. The detector, score sort, RootSIFT,
// cuBLAS and top-two matching are identical to the full graph. Materialize
// just the descriptors consulted by the first PnP, and defer any extra rows
// until a failed pose actually requests the wider search.
namespace {
constexpr int TRACK_K=1536, RESCUE_K=3072, REFS=3;
struct TrackGraph {
    cudaGraphExec_t graph=nullptr;
    Pinned io;
    Tmp<int2> pairs;
    Tmp<half*> pointers;
    Tmp<half> sim;
    Tmp<int> matches;
    int detected=-1;
    static constexpr size_t bytes_pairs=REFS*sizeof(int2);
    static constexpr size_t bytes_match=REFS*TRACK_K*sizeof(int);
    static constexpr size_t bytes_xy=TRACK_K*sizeof(float2);
    ~TrackGraph(){
        if(graph)cudaGraphExecDestroy(graph);
        io.clear();
    }
    int init(Frontend& g){
        if(g.n<REFS+1 || g.k<RESCUE_K)return -1;
        if(io.reserve(bytes_pairs+bytes_match+bytes_xy+sizeof(int)))return -2;
        TRY(pairs.alloc(REFS));
        TRY(pointers.alloc(3*REFS));
        TRY(sim.alloc(REFS*TRACK_K*TRACK_K));
        TRY(matches.alloc(REFS*TRACK_K));
        TRY(cudaStreamSynchronize(0));
        BLAS(cublasSetStream(handle,g.compute));
        cudaGraph_t capture=nullptr;
        TRY(cudaStreamBeginCapture(g.compute,cudaStreamCaptureModeThreadLocal));
        int rc=record(g);
        cudaError_t status=cudaStreamEndCapture(g.compute,&capture);
        BLAS(cublasSetStream(handle,0));
        if(rc || status!=cudaSuccess){
            if(capture)cudaGraphDestroy(capture);
            return -3;
        }
        status=cudaGraphInstantiate(&graph,capture,nullptr,nullptr,0);
        cudaGraphDestroy(capture);
        TRY(status);
        return 0;
    }
    int record(Frontend& g){
        auto stream=g.compute;
        auto& src=g.slots[0];
        int slot=g.n-1;
        size_t start=size_t(slot)*g.k;
        TRY(cudaMemcpyAsync(src.dev.p,src.host,g.pixels*3,cudaMemcpyHostToDevice,stream));
        TRY(cudaMemcpyAsync(pairs.p,io.ptr,bytes_pairs,cudaMemcpyHostToDevice,stream));
        gray<<<(g.pixels+255)/256,256,0,stream>>>(src.dev.p,g.gray_image.p,g.w,g.h,g.pitch(0));
        // record() uses k for the descriptor launch, not the bank stride.
        int stride_saved=g.k;
        g.k=TRACK_K;
        int rc=g.record();
        g.k=stride_saved;
        if(rc)return rc;
        gather(g,TRACK_K);
        TRY(cudaMemsetAsync(matches.p,0,bytes_match,stream));
        addresses<<<1,32,0,stream>>>(bank,pairs.p,sim.p,pointers.p,g.k*128,TRACK_K,REFS);
        float alpha=1,beta=0;
        auto p=pointers.p;
        BLAS(cublasGemmBatchedEx(handle,CUBLAS_OP_T,CUBLAS_OP_N,TRACK_K,TRACK_K,128,&alpha,
            (const void**)p,CUDA_R_16F,128,(const void**)(p+REFS),CUDA_R_16F,128,&beta,
            (void**)(p+2*REFS),CUDA_R_16F,TRACK_K,REFS,CUBLAS_COMPUTE_32F,CUBLAS_GEMM_DEFAULT_TENSOR_OP));
        top7<<<REFS*TRACK_K/8,256,0,stream>>>(sim.p,TRACK_K,.82f*.82f,matches.p,REFS*TRACK_K);
        TRY(cudaGetLastError());
        auto out=io.ptr+bytes_pairs;
        TRY(cudaMemcpyAsync(out,matches.p,bytes_match,cudaMemcpyDeviceToHost,stream));
        TRY(cudaMemcpyAsync(out+bytes_match,g.xy.p+start,bytes_xy,cudaMemcpyDeviceToHost,stream));
        TRY(cudaMemcpyAsync(out+bytes_match+bytes_xy,g.counter+10,sizeof(int),cudaMemcpyDeviceToHost,stream));
        return 0;
    }
    static void gather(Frontend& g,int k){
        int slot=g.n-1;
        size_t start=size_t(slot)*g.k;
        store_features<<<k/8,256,0,g.compute>>>(g.points.p,g.order.p,k,g.slots[0].dev.p,g.w,g.h,
            bank+start*128,g.xy.p+start,g.rgb.p+start,g.counts.p+slot);
    }
    int run(Frontend& g,const unsigned char* bgr,const int* refs,float2* xy,int* raw){
        int slot=g.n-1;
        auto host=reinterpret_cast<int2*>(io.ptr);
        for(int j=0;j<REFS;++j){
            if(refs[j]<0 || refs[j]>=slot)return -1;
            host[j]=make_int2(refs[j],slot);
        }
        memcpy(g.slots[0].host,bgr,3*g.pixels);
        TRY(cudaGraphLaunch(graph,g.compute));
        TRY(cudaStreamSynchronize(g.compute));
        auto out=io.ptr+bytes_pairs;
        memcpy(raw,out,bytes_match);
        memcpy(xy,out+bytes_match,bytes_xy);
        memcpy(&detected,out+bytes_match+bytes_xy,sizeof(int));
        detected=std::min(detected,g.k);
        return 0;
    }
    int rescue(Frontend& g,float2* xy){
        if(detected<0)return -1;
        int n=std::min(detected,RESCUE_K);
        if(n>TRACK_K){
            selected_descriptors<<<n-TRACK_K,dim3(16,8),0,g.compute>>>(
                g.points.p,g.order.p+TRACK_K,g.tex,n-TRACK_K);
        }
        gather(g,RESCUE_K);
        TRY(cudaGetLastError());
        TRY(cudaMemcpyAsync(io.ptr,g.xy.p+size_t(g.n-1)*g.k,n*sizeof(float2),
                            cudaMemcpyDeviceToHost,g.compute));
        TRY(cudaStreamSynchronize(g.compute));
        memcpy(xy,io.ptr,n*sizeof(float2));
        detected=-1;
        return 0;
    }
};
std::unique_ptr<TrackGraph> tracking;
}
extern "C" int stream_track(const unsigned char *bgr,const int *refs,float2 *xy,int *raw,int *count){
    if(!active || !bgr || !refs || !xy || !raw || !count)return -1;
    if(!tracking){
        auto t=std::make_unique<TrackGraph>();
        int rc=t->init(*active);
        if(rc)return rc;
        tracking=std::move(t);
    }
    int rc=tracking->run(*active,bgr,refs,xy,raw);
    *count=tracking->detected;
    return rc;
}
extern "C" int stream_rescue(float2* xy){
    if(!active || !tracking || !xy)return -1;
    return tracking->rescue(*active,xy);
}
