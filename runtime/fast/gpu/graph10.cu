// Include the same extractor and descriptor bank. A preview reads only
// images whose graph_wait event has already been consumed on this stream.
#define MATCH7
#include "graph.cu"
namespace {
__global__ void previewXY(const float2 *xy, int stride, const int *index, int k, float2 *out) {
    int im=blockIdx.x;
    for(int j=threadIdx.x;j<k;j+=blockDim.x)
        out[im*k+j]=xy[size_t(index[im])*stride+j];
}
}
extern "C" int preview_points(const int* ids,int count,int k,float2 *out,int *size){
    if(!active || !ids || !out || !size || count<1 || count>active->n || k<1 || k>active->k)return -1;
    for(int i=0;i<count;++i)if(ids[i]<0 || ids[i]>=active->n)return -2;
    size[0]=active->w; size[1]=active->h;
    Tmp<int> order; Tmp<float2> rows;
    TRY(order.alloc(count));
    TRY(rows.alloc(size_t(count)*k));
    TRY(cudaMemcpy(order.p,ids,count*sizeof(int),cudaMemcpyHostToDevice));
    previewXY<<<count,256>>>(active->xy.p,active->k,order.p,k,rows.p);
    TRY(cudaGetLastError());
    TRY(cudaMemcpy(out,rows.p,size_t(count)*k*sizeof(float2),cudaMemcpyDeviceToHost));
    return 0;
}
