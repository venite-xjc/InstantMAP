// RootSIFT similarities are nonnegative halfs. Vectorize 8 columns at
// a time. Each lane reduces four pairs in parallel, then merges lanes.
// Embed the original shuffle-tree tie order for equal similarities.
static __device__ __forceinline__ void insert_value(unsigned x,unsigned& a,unsigned& b){
    b=max(b,min(x,a));a=max(x,a);
}
static __global__ void top7(const half *__restrict__ sim,int n,float r2,int* best,int rows){
    int t=blockIdx.x*blockDim.x+threadIdx.x,i=t/32,lane=t%32;
    if(i>=rows)return;
    const uint4* row=reinterpret_cast<const uint4*>(sim+size_t(i)*n);
    unsigned a[4]={},b[4]={};
    for(int j=lane;j<n/8;j+=32){
        uint4 q=row[j];
        unsigned v[4]={q.x,q.y,q.z,q.w};
        #pragma unroll
        for(int k=0;k<4;++k){
            int c=j*8+2*k;
            // Compare similarities first, with equal scores broken by
            // bit-reversed lane number and then by lower column index.
            unsigned tiebreak=65535-((__brev(c&31)>>16)+(c>>5));
            insert_value((v[k]<<16)|tiebreak,a[k],b[k]);
            insert_value((v[k]&0xffff0000u)|(tiebreak-32768),a[k],b[k]);
        }
    }
    unsigned x=a[0],y=b[0];
    #pragma unroll
    for(int k=1;k<4;++k){
        y=max(y,max(b[k],min(x,a[k])));x=max(x,a[k]);
    }
    #pragma unroll
    for(int k=16;k;k/=2){
        unsigned u=__shfl_down_sync(0xffffffffULL,x,k),v=__shfl_down_sync(0xffffffffULL,y,k);
        y=max(y,max(v,min(x,u)));x=max(x,u);
    }
    if(!lane){
        float first=__half2float(__ushort_as_half(x>>16));
        float second=__half2float(__ushort_as_half(y>>16));
        if(first>.70f && 1-first<r2*(1-second)){
            unsigned key=(x&0xffff0000u)|(i%n);
            unsigned col=((~x&2047)<<5)|(__brev(~x&0xf800)>>16);
            atomicMax(reinterpret_cast<unsigned*>(best+(i/n)*n+col),key);
        }
    }
}
