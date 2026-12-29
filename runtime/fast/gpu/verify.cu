#include <cuda_runtime.h>
#include <cstdio>
#include <algorithm>
#include <cmath>
#define TRY(x) do{cudaError_t rc=(x);if(rc!=cudaSuccess){fprintf(stderr,"GPU verification: %s\n",cudaGetErrorString(rc));return -__LINE__;}}while(0)
template<class T> struct Buffer{
    T* p=nullptr;
    cudaError_t alloc(size_t n){return cudaMallocAsync(&p,n*sizeof(T),0);}
    ~Buffer(){if(p)cudaFreeAsync(p,0);}
};
__device__ unsigned next_id(unsigned &x){
    x ^= x << 13; x ^= x >> 17; x ^= x << 5;return x;
}
__global__ void compact(const float2* xy,const int2* pairs,const int* raw,const int*const* rows,
                       int k,float4 *points,int *indices,int *sizes){
    int p=blockIdx.x,t=threadIdx.x;
    const int2 ij=pairs[p];
    __shared__ int offset,scan[8];
    if(!t)offset=0;
    __syncthreads();
    const int *row=rows?rows[p]:raw+p*k;
    for(int j=t;j<k;j+=256){
        int v=row[j];
        unsigned mask=__ballot_sync(~0u,v!=0);
        int lane=t%32;
        if(!lane)scan[t/32]=__popc(mask);
        __syncthreads();
        int a=offset+__popc(mask&((1u<<lane)-1));
        for(int l=0;l<t/32;++l)a+=scan[l];
        if(v){
            int i=v&65535;
            auto x=xy[ij.x*k+i],y=xy[ij.y*k+j];
            points[p*k+a]=make_float4(x.x,x.y,y.x,y.y);
            indices[p*k+a]=(j<<16)|i;
        }
        __syncthreads();
        if(!t)for(int l=0;l<8;++l)offset+=scan[l];
        __syncthreads();
    }
    if(!t)sizes[p]=offset;
}
__device__ __forceinline__ void design(float4 x,float *z){
    z[0]=x.x*x.z;z[1]=x.y*x.z;z[2]=x.z;
    z[3]=x.x*x.w;z[4]=x.y*x.w;z[5]=x.w;
    z[6]=x.x;z[7]=x.y;z[8]=1;
}
__device__ __forceinline__ float sampson(const float *f,float4 x,float *den=nullptr){
    float a=f[0]*x.x+f[1]*x.y+f[2],b=f[3]*x.x+f[4]*x.y+f[5];
    float c=f[0]*x.z+f[3]*x.w+f[6],d=f[1]*x.z+f[4]*x.w+f[7];
    float r=a*x.z+b*x.w+f[6]*x.x+f[7]*x.y+f[8];
    float s=a*a+b*b+c*c+d*d+1e-16f;
    if(den)*den=s;
    return r*r/s;
}
// Each warp solves an eight-point system using pivoted elimination and
// scores the resulting hypothesis against a subset of correspondences.
__global__ void ransac(const float4* points,const int *sizes,int k,int trials,
                       float tau2,float *models,unsigned long long *best){
    int p=blockIdx.y, trial=blockIdx.x*8+threadIdx.x/32;
    int n=sizes[p],lane=threadIdx.x%32;
    if(n<18 || trial>=trials)return;
    const float4 *pts=points+p*k;
    __shared__ float A[8][9][9];
    float (*m)[9]=A[threadIdx.x/32];
    unsigned rng=1234567u+trial*734123u+p*28283u;
    int limit=trial%3? n:min(n,96);
    int index[8];
    #pragma unroll
    for(int i=0;i<8;i++){
        int s=next_id(rng)%limit;
        for(int a=0;a<i;a++) if(index[a]==s){s=(s+1)%limit;a=-1;}
        index[i]=s;
        if(lane==i)design(pts[s],m[i]);
    }
    __syncwarp();
    for(int a=0;a<8;a++){
        int pivot=a;float v=fabsf(m[a][a]);
        for(int j=a+1;j<8;j++)if(fabsf(m[j][a])>v){v=fabsf(m[j][a]);pivot=j;}
        if(v<1e-8f)return;
        __syncwarp();
        if(lane<9){float tmp=m[a][lane];m[a][lane]=m[pivot][lane];m[pivot][lane]=tmp;}
        __syncwarp();
        float t=m[a][a];__syncwarp();
        if(lane<9)m[a][lane]/=t;
        __syncwarp();
        if(lane<8 && lane!=a){
            float r=m[lane][a];
            for(int j=a+1;j<9;j++)m[lane][j]-=r*m[a][j];
        }
        __syncwarp();
    }
    if(lane<8)m[8][lane]=-m[lane][8];
    if(lane==8)m[8][8]=1.f;
    __syncwarp();
    float score=0;
    int step=max(1,n/256);
    for(int j=lane*step;j<n;j+=32*step)score+=fmaxf(0.f,1.f-sampson(m[8],pts[j])/tau2);
    for(int s=16;s;s>>=1)score+=__shfl_down_sync(~0u,score,s);
    if(lane<9)models[(p*trials+trial)*9+lane]=m[8][lane];
    if(!lane)atomicMax(best+p,((unsigned long long)__float_as_uint(score)<<32)|trial);
}
__device__ void eigenvector(double *a,float* f){
    // Shifted inverse iteration on the nine-dimensional normal matrix.
    double v[9];
    for(int i=0;i<9;i++){
        v[i]=f[i];
        for(int j=0;j<=i;j++){
            double t=a[i*9+j];
            for(int k=0;k<j;k++)t-=a[i*9+k]*a[j*9+k];
            a[i*9+j]=i==j?sqrt(fmax(1e-15,t+1.e-10*a[80])):t/a[j*9+j];
        }
    }
    for(int step=0;step<3;step++){
        for(int i=0;i<9;i++){
            for(int j=0;j<i;j++)v[i]-=a[i*9+j]*v[j];
            v[i]/=a[i*9+i];
        }
        double norm=1.e-30;
        for(int i=8;i>=0;i--){
            for(int j=i+1;j<9;j++)v[i]-=a[j*9+i]*v[j];
            v[i]/=a[i*9+i]; norm+=v[i]*v[i];
        }
        for(int i=0;i<9;i++)v[i]/=sqrt(norm);
    }
    for(int i=0;i<9;i++)f[i]=v[i];
}
__global__ void refine(const float4* points,int* indices,int *sizes,int k,int trials,float tau2,
                       const float* models,const unsigned long long *best,float* out){
    int p=blockIdx.x,t=threadIdx.x,n=sizes[p];
    if(n<18 || !best[p]){if(!t)sizes[p]=0;return;}
    __shared__ float f[9], z[9][128], weight[128];
    __shared__ double A[81];
    if(t<9)f[t]=models[(p*trials+int(best[p]&0xffffffffULL))*9+t];
    __syncthreads();
    int i=t/9,j=t%9;
    for(int it=0;it<3;it++){
        double sum=0;
        for(int base=0;base<n;base+=128){
            int l=base+t;
            float4 pt=l<n?points[p*k+l]:make_float4(0,0,0,0);
            float d,err=sampson(f,pt,&d);
            weight[t]=l<n && err<tau2*(it==0?2.25f:1.f)?1.f/fmaxf(d,1e-10f):0.f;
            float r[9];design(pt,r);
            #pragma unroll
            for(int a=0;a<9;a++)z[a][t]=r[a];
            __syncthreads();
            if(t<81 && i>=j){
                #pragma unroll 8
                for(int a=0;a<128;a++)sum+=double(z[i][a])*z[j][a]*weight[a];
            }
            __syncthreads();
        }
        if(t<81)A[t]=sum;
        __syncthreads();
        if(!t && A[80]>0)eigenvector(A,f);
        __syncthreads();
    }
    if(t<9)out[p*9+t]=f[t];
    for(int l=t;l<n;l+=128)if(!(sampson(f,points[p*k+l])<tau2))indices[p*k+l]=-1;
}
static int verify_impl(const float2* xy,int n,int k,const int2 *pairs,int count,const int *raw,
                      int trials,float threshold,int *out,int* lengths,float* models,const int*const* rows){
    if(n<2||k%256||trials<1||count<1)return -1;
    Buffer<float2> coords;Buffer<int2> links;Buffer<int> matches,indices,sizes;
    Buffer<float4> pts;Buffer<float> hypotheses,fund;Buffer<unsigned long long> best;
    size_t total=size_t(count)*k;
    Buffer<const int*> table;
    TRY(coords.alloc(n*k));TRY(links.alloc(count));
    if(rows){
        TRY(table.alloc(count));
        TRY(cudaMemcpy(table.p,rows,count*sizeof(int*),cudaMemcpyHostToDevice));
    }else{
        TRY(matches.alloc(total));
        TRY(cudaMemcpy(matches.p,raw,total*sizeof(int),cudaMemcpyHostToDevice));
    }
    TRY(indices.alloc(total));TRY(sizes.alloc(count));TRY(pts.alloc(total));
    TRY(hypotheses.alloc(count*trials*9));TRY(fund.alloc(count*9));TRY(best.alloc(count));
    TRY(cudaMemcpy(coords.p,xy,n*k*sizeof(float2),cudaMemcpyHostToDevice));
    TRY(cudaMemcpy(links.p,pairs,count*sizeof(int2),cudaMemcpyHostToDevice));
    TRY(cudaMemset(best.p,0,count*sizeof(unsigned long long)));
    TRY(cudaMemset(indices.p,255,total*sizeof(int)));
    compact<<<count,256>>>(coords.p,links.p,matches.p,table.p,k,pts.p,indices.p,sizes.p);
    ransac<<<dim3((trials+7)/8,count),256>>>(pts.p,sizes.p,k,trials,threshold*threshold,hypotheses.p,best.p);
    refine<<<count,128>>>(pts.p,indices.p,sizes.p,k,trials,threshold*threshold,hypotheses.p,best.p,fund.p);
    TRY(cudaGetLastError());
    TRY(cudaMemcpy(out,indices.p,total*sizeof(int),cudaMemcpyDeviceToHost));
    TRY(cudaMemcpy(lengths,sizes.p,count*sizeof(int),cudaMemcpyDeviceToHost));
    TRY(cudaMemcpy(models,fund.p,count*9*sizeof(float),cudaMemcpyDeviceToHost));
    return 0;
}
extern "C" int verify(const float2* xy,int n,int k,const int2 *pairs,int count,const int *raw,
                      int trials,float threshold,int *out,int* lengths,float* models){
    return verify_impl(xy,n,k,pairs,count,raw,trials,threshold,out,lengths,models,nullptr);
}
extern "C" int verify_rows(const float2* xy,int n,int k,const int2 *pairs,int count,const int*const* rows,
                      int trials,float threshold,int *out,int* lengths,float* models){
    return verify_impl(xy,n,k,pairs,count,nullptr,trials,threshold,out,lengths,models,rows);
}
