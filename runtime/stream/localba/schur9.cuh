// FP64 point elimination for the shared SIMPLE_RADIAL camera model.
// There is one camera Jacobian per observation, but only TWO lens columns
// per point. Factor the latter out of the all-pairs camera interaction.
__device__ __forceinline__ V reduce3(V v){
    #pragma unroll
    for(int s=16;s>0;s>>=1){
        v.x+=__shfl_down_sync(0xffffffffu,v.x,s);
        v.y+=__shfl_down_sync(0xffffffffu,v.y,s);
        v.z+=__shfl_down_sync(0xffffffffu,v.z,s);
    }
    return vec(__shfl_sync(0xffffffffu,v.x,0),__shfl_sync(0xffffffffu,v.y,0),
               __shfl_sync(0xffffffffu,v.z,0));
}

__global__ void cameraSchur(int d,int n,const int2* __restrict__ ids,const int* __restrict__ off,
                            const Block* __restrict__ H,const V* __restrict__ W,double* A,double* rhs,int fixed){
    const int k=(blockIdx.x*blockDim.x+threadIdx.x)/32,l=threadIdx.x%32;
    if(k>=n || ids[k].x<fixed)return;
    const int p=ids[k].y, row=6*(ids[k].x-fixed);
    // One warp forms the 6 rows for this observation. Reuse the other
    // observation's column, loading it just once for the six dot products.
    V R[6];
    #pragma unroll
    for(int i=0;i<6;i++){
        R[i]=mv(H[p].h,W[k*8+i]);
        if(l==i)atomicAdd(rhs+row+i,-dot(R[i],H[p].b));
    }
    if((l&7)>=6)return;
    for(int j=off[p]+(l>>3);j<off[p+1];j+=4){
        if(ids[j].x<fixed)continue;
        const int b=6*(ids[j].x-fixed)+(l&7);
        if(b>=row+6)continue;
        const V q=W[8*j+(l&7)];
        #pragma unroll
        for(int i=0;i<6;++i)if(row+i>=b)atomicAdd(A+row+i+b*d,-dot(R[i],q));
    }
}

__global__ void lensSchur(int d,int m,const int2* __restrict__ ids,const int* __restrict__ off,
                          const Block* __restrict__ H,const V* __restrict__ W,double* A,double* rhs,int fixed){
    const int p=(blockIdx.x*blockDim.x+threadIdx.x)/32,l=threadIdx.x%32;
    if(p>=m)return;
    V f=vec(0,0,0),r=vec(0,0,0);
    for(int j=off[p]+l;j<off[p+1];j+=32){
        f=f+W[8*j+6]; r=r+W[8*j+7];
    }
    f=reduce3(f); r=reduce3(r);
    const V F=mv(H[p].h,f),K=mv(H[p].h,r);
    if(l==0){
        atomicAdd(rhs+d-2,-dot(F,H[p].b)); atomicAdd(rhs+d-1,-dot(K,H[p].b));
        atomicAdd(A+(d-2)*(d+1),-dot(F,f)); atomicAdd(A+d-1+(d-2)*d,-dot(K,f));
        atomicAdd(A+(d-1)*(d+1),-dot(K,r));
    }
    if((l&7)>=6)return;
    for(int j=off[p]+(l>>3);j<off[p+1];j+=4){
        if(ids[j].x<fixed)continue;
        const int b=6*(ids[j].x-fixed)+(l&7);
        const V q=W[8*j+(l&7)];
        atomicAdd(A+d-2+b*d,-dot(F,q));atomicAdd(A+d-1+b*d,-dot(K,q));
    }
}
