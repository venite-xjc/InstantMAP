// Eight-point RANSAC, gpu/verify.cu. A SIMD group owns a complete hypothesis.
#include <metal_stdlib>
using namespace metal;
inline uint advance_rng(thread uint &state) {
    state^=state<<13;state^=state>>17;state^=state<<5;
    return state;
}
inline float sampson(threadgroup const float *f,float4 x) {
    float a=f[0]*x.x+f[1]*x.y+f[2], b=f[3]*x.x+f[4]*x.y+f[5];
    float c=f[0]*x.z+f[3]*x.w+f[6], d=f[1]*x.z+f[4]*x.w+f[7];
    float r=a*x.z+b*x.w+f[6]*x.x+f[7]*x.y+f[8];
    return r*r/(a*a+b*b+c*c+d*d+1e-16f);
}
struct Config {uint trials; float tau2;};
kernel void hypotheses(device const float4 *points [[buffer(0)]],
                       device const uint *off [[buffer(1)]],
                       device float *models [[buffer(2)]],
                       constant Config &cfg [[buffer(3)]],
                       uint2 group [[threadgroup_position_in_grid]],
                       uint warp [[simdgroup_index_in_threadgroup]],
                       uint lane [[thread_index_in_simdgroup]]) {
    uint p=group.y,t=group.x*4+warp;
    if(t>=cfg.trials)return;
    device float *model=models+(p*cfg.trials+t)*10;
    if(lane==0)model[9]=-1.f;
    uint n=off[p+1]-off[p];
    if(n<18)return;
    threadgroup float a[4][81];
    threadgroup float *m=a[warp];
    device const float4 *src=points+off[p];
    uint rng=1234567u+t*734123u+p*28283u;
    uint limit=t%3?n:min(n,96u);
    uint index[8];
    for(uint i=0;i<8;i++){
        uint r=advance_rng(rng)%limit;
        for(int j=0;j<int(i);j++)if(index[j]==r){r=(r+1)%limit;j=-1;}
        index[i]=r;
    }
    if(lane<8){
        float4 x=src[index[lane]];
        threadgroup float *v=m+9*lane;
        v[0]=x.x*x.z;v[1]=x.y*x.z;v[2]=x.z;
        v[3]=x.x*x.w;v[4]=x.y*x.w;v[5]=x.w;
        v[6]=x.x;v[7]=x.y;v[8]=1.f;
    }
    simdgroup_barrier(mem_flags::mem_threadgroup);
    for(uint k=0;k<8;k++){
        uint pivot=k;
        float top=abs(m[9*k+k]);
        for(uint j=k+1;j<8;j++){
            float z=abs(m[9*j+k]);
            if(z>top){top=z;pivot=j;}
        }
        if(top<1e-8f)return;
        simdgroup_barrier(mem_flags::mem_threadgroup);
        if(lane<9){
            float tmp=m[9*k+lane];
            m[9*k+lane]=m[9*pivot+lane];m[9*pivot+lane]=tmp;
        }
        simdgroup_barrier(mem_flags::mem_threadgroup);
        float divisor=m[9*k+k];
        simdgroup_barrier(mem_flags::mem_threadgroup);
        if(lane<9)m[9*k+lane]/=divisor;
        simdgroup_barrier(mem_flags::mem_threadgroup);
        if(lane<8 && lane!=k){
            float coeff=m[9*lane+k];
            for(uint j=k+1;j<9;j++)m[9*lane+j]-=coeff*m[9*k+j];
        }
        simdgroup_barrier(mem_flags::mem_threadgroup);
    }
    if(lane<9)m[72+lane]=lane==8?1.f:-m[9*lane+8];
    simdgroup_barrier(mem_flags::mem_threadgroup);
    float score=0;
    uint step=max(1u,n/256u);
    for(uint j=lane*step;j<n;j+=32*step)
        score+=max(0.f,1.f-sampson(m+72,src[j])/cfg.tau2);
    for(uint k=16;k;k/=2)score+=simd_shuffle_down(score,ushort(k));
    if(lane<9)model[lane]=m[72+lane];
    if(lane==0)model[9]=score;
}
