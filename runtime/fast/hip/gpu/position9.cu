// Eight FP64 IRLS passes, following fast_position.cc. Inputs and outputs use
// the same host ABI, including in-place normalization of the input directions.
#include <hip/hip_runtime.h>
#include <hipsolver/hipsolver.h>
#include <algorithm>
#include <cmath>
#include <vector>

namespace {
using V=double3;
struct M { V r[3]; };
__device__ inline V add(V a,V b) {return make_double3(a.x+b.x,a.y+b.y,a.z+b.z);}
__device__ inline V sub(V a,V b) {return make_double3(a.x-b.x,a.y-b.y,a.z-b.z);}
__device__ inline V mul(double x,V v) {return make_double3(x*v.x,x*v.y,x*v.z);}
__device__ inline double dot(V a,V b) {return a.x*b.x+a.y*b.y+a.z*b.z;}
__device__ inline V cross(V a,V b) {
    return make_double3(a.y*b.z-a.z*b.y,a.z*b.x-a.x*b.z,a.x*b.y-a.y*b.x);
}
__device__ inline V mv(const M& m,V v) {
    return make_double3(dot(m.r[0],v),dot(m.r[1],v),dot(m.r[2],v));
}
__device__ inline V times(V v,const M& m) {
    return add(add(mul(v.x,m.r[0]),mul(v.y,m.r[1])),mul(v.z,m.r[2]));
}
__device__ inline M inverse(const M& a) {
    // Symmetric 3x3 point block. Mirror the upper triangle of the inverse.
    V u=cross(a.r[1],a.r[2]),v=cross(a.r[2],a.r[0]),w=cross(a.r[0],a.r[1]);
    double z=1./dot(a.r[0],u);
    M out;
    out.r[0]=mul(z,u);
    out.r[1]=mul(z,make_double3(u.y,v.y,v.z));
    out.r[2]=mul(z,make_double3(u.z,v.z,w.z));
    return out;
}

// Track/camera lookup for Schur assembly. Traverse repeated IDs in their
// original order, including when the input cameras are descending.
__global__ void index_tracks(int m,int n,const int* off,const int* id,
                             int* first,int* next,int* point) {
    int p=blockIdx.x*blockDim.x+threadIdx.x;
    if(p>=m)return;
    for(int k=off[p+1]-1;k>=off[p];--k) {
        int& h=first[size_t(p)*n+id[k]];
        next[k]=h; h=k; point[k]=p;
    }
}

__global__ void weights(int m,int iter,double lam,double cut,const int* off,
                        const int* id,const V* ray,const V* C,const V* X,
                        M* W,V* b,M* inv,V* target) {
    int p=blockIdx.x*blockDim.x+threadIdx.x;
    if(p>=m)return;
    M A={}; V t={};
    for(int k=off[p];k<off[p+1];++k) {
        V u=ray[k], delta=sub(X[p],C[id[k]]);
        double d=iter?dot(u,delta):1.;
        double depth=fmax(.15,fmin(4.,d));
        V diff=sub(delta,mul(d,u));
        double e=dot(diff,diff)/(depth*depth);
        double w=iter?1./(1.+e/(cut*cut)):1.;
        if(iter>=2)w/=depth*depth;
        if(d<=0.)w*=.003;
        w=fmax(w,1.e-6);
        double a=1.-lam;
        double xy=-a*(u.x*u.y),xz=-a*(u.x*u.z),yz=-a*(u.y*u.z);
        M h;
        h.r[0]=mul(w,make_double3(1.-a*(u.x*u.x),xy,xz));
        h.r[1]=mul(w,make_double3(xy,1.-a*(u.y*u.y),yz));
        h.r[2]=mul(w,make_double3(xz,yz,1.-a*(u.z*u.z)));
        W[k]=h;
        for(int r=0;r<3;++r)A.r[r]=add(A.r[r],h.r[r]);
        V z=mul(w*lam*depth,u);
        b[k]=z; t=add(t,z);
    }
    inv[p]=inverse(A);
    target[p]=t;
}

__global__ void products(int count,const int* point,const M* W,const M* inv,M* R) {
    int k=blockIdx.x*blockDim.x+threadIdx.x;
    if(k>=count)return;
    M a=inv[point[k]];
    for(int r=0;r<3;++r)R[k].r[r]=times(W[k].r[r],a);
}

// A thread owns one row of a 3x3 camera pair, accumulating the observations
// in exactly the CPU order. cuSOLVER consumes column-major lower triangular S.
__global__ void assemble(int n,const int* starts,const int* order,const int* point,
                         const int* first,const int* next,const M* W,const M* R,
                         const V* b,const V* target,double* S,double* rhs) {
    int a=blockIdx.y,r=blockIdx.z,c=blockIdx.x*blockDim.x+threadIdx.x;
    if(c>a)return;
    V sum={}; double t=0.;
    for(int q=starts[a];q<starts[a+1];++q) {
        int k=order[q],p=point[k];
        int l=first[size_t(p)*n+c];
        if(l<0)continue;
        V row=R[k].r[r];
        if(c==a) {
            V v=b[k];
            t+=dot(row,target[p])-(r==0?v.x:(r==1?v.y:v.z));
            sum=add(sum,W[k].r[r]);
        }
        do {sum=sub(sum,times(row,W[l]));l=next[l];} while(l>=0);
    }
    int i=a*3+r,d=3*n;
    if(c==a) {
        rhs[i]=t;
        if(r==0)sum.x+=1.e-9;
        if(r==1)sum.y+=1.e-9;
        if(r==2)sum.z+=1.e-9;
    }
    S[i+(3*c)*d]=sum.x;
    S[i+(3*c+1)*d]=sum.y;
    S[i+(3*c+2)*d]=sum.z;
}

__global__ void backsub(int m,const int* off,const int* id,const M* W,
                        const V* target,const M* inv,const V* C,V* X,double* lengths) {
    int p=blockIdx.x*blockDim.x+threadIdx.x;
    if(p>=m)return;
    V t=target[p];
    for(int k=off[p];k<off[p+1];++k)t=add(t,mv(W[k],C[id[k]]));
    V x=mv(inv[p],t);
    X[p]=x;
    for(int k=off[p];k<off[p+1];++k) {
        V v=sub(x,C[id[k]]);
        lengths[k]=fmin(3.,sqrt(dot(v,v)));
    }
}

// Coalesced loads, serial sum to preserve the CPU normalization order.
__global__ void normalization(int count,const double* lengths,double* scale,int* status) {
    __shared__ double buf[1024];
    double total=0.;
    for(int base=0;base<count;base+=1024) {
        int end=min(count-base,1024);
        for(int i=threadIdx.x;i<end;i+=blockDim.x)buf[i]=lengths[base+i];
        __syncthreads();
        if(!threadIdx.x)for(int i=0;i<end;++i)total+=buf[i];
        __syncthreads();
    }
    if(!threadIdx.x) {
        *status=total>1.e-8?0:4;
        *scale=total>1.e-8?count/total:1.;
    }
}

__global__ void apply_scale(int n,int m,const double* scale,V* C,V* X,int* status) {
    int i=blockIdx.x*blockDim.x+threadIdx.x;
    if(i<n) {
        V v=mul(*scale,C[i]);
        if(!isfinite(v.x)||!isfinite(v.y)||!isfinite(v.z))atomicExch(status,3);
        C[i]=v;
    }
    if(i<m)X[i]=mul(*scale,X[i]);
}

struct Solver {
    hipsolverHandle_t solver=nullptr;
    ~Solver(){if(solver)hipsolverDestroy(solver);}
};
thread_local Solver state;
template<typename T> struct Buffer {
    T* p=nullptr;
    hipError_t alloc(size_t count){return hipMallocAsync(&p,sizeof(T)*count,0);}
    ~Buffer(){if(p)hipFreeAsync(p,0);}
};
#define TRY9(expr) do { if((expr)!=0)return -__LINE__; } while(0)
#define ALLOC9(T,name,size) Buffer<T> name; TRY9(name.alloc(size))
#define UP9(dest,src,size) TRY9(hipMemcpyAsync(dest.p,src,(size)*sizeof(*dest.p),hipMemcpyHostToDevice,0))
} // namespace

extern "C" int position(int n,int m,const int* offset,const int* id,
                        double* directions,double* centers,double* points) {
    if(n<3||n>4096||m<=0||!offset||!id||!directions||!centers||!points||
       offset[0]||offset[m]<=0)return 1;
    int count=offset[m],d=3*n;
    std::vector<int> starts(n+1,0),order(count);
    for(int p=0;p<m;++p)if(offset[p]>=offset[p+1]||offset[p+1]>count)return 1;
    for(int k=0;k<count;++k){
        if(id[k]<0||id[k]>=n)return 2;
        ++starts[id[k]+1];
    }
    for(int i=0;i<n;++i)starts[i+1]+=starts[i];
    auto cursor=starts;
    for(int k=0;k<count;++k){
        order[cursor[id[k]]++]=k;
        double* u=directions+3*k;
        double length=std::sqrt(u[0]*u[0]+u[1]*u[1]+u[2]*u[2]);
        if(length>0.)for(int j=0;j<3;++j)u[j]/=length;
    }
    if(!state.solver)TRY9(hipsolverCreate(&state.solver));
    ALLOC9(int,off,m+1); ALLOC9(int,ids,count); ALLOC9(int,st,n+1); ALLOC9(int,idx,count);
    ALLOC9(int,first,size_t(m)*n); ALLOC9(int,next,count); ALLOC9(int,point,count);
    ALLOC9(V,ray,count); ALLOC9(V,C,n); ALLOC9(V,X,m);
    ALLOC9(M,W,count); ALLOC9(M,R,count); ALLOC9(V,b,count);
    ALLOC9(M,inv,m); ALLOC9(V,target,m); ALLOC9(double,lengths,count);
    ALLOC9(double,S,size_t(d)*d); ALLOC9(double,scale,1); ALLOC9(int,status,32);
    int ws=0;
    TRY9(hipsolverDnDpotrf_bufferSize(state.solver,HIPSOLVER_FILL_MODE_LOWER,d,S.p,d,&ws));
    ALLOC9(double,work,ws);
    UP9(off,offset,m+1); UP9(ids,id,count); UP9(st,starts.data(),n+1);
    UP9(idx,order.data(),count); UP9(ray,directions,count);
    TRY9(hipMemsetAsync(C.p,0,n*sizeof(V),0));
    TRY9(hipMemsetAsync(X.p,0,m*sizeof(V),0));
    TRY9(hipMemsetAsync(first.p,255,size_t(n)*m*sizeof(int),0));
    TRY9(hipMemsetAsync(status.p,0,32*sizeof(int),0));
    int blocks=(m+127)/128;
    index_tracks<<<blocks,128>>>(m,n,off.p,ids.p,first.p,next.p,point.p);
    const double prior[]={.05,.005,.0006,.00012,.00003,.00001,.000004,.000003};
    const double cutoff[]={1.,.14,.065,.04,.025,.018,.014,.012};
    for(int it=0;it<8;++it) {
        int* info=status.p+4*it;
        weights<<<blocks,128>>>(m,it,prior[it],cutoff[it],off.p,ids.p,ray.p,C.p,X.p,W.p,b.p,inv.p,target.p);
        products<<<(count+127)/128,128>>>(count,point.p,W.p,inv.p,R.p);
        assemble<<<dim3((n+63)/64,n,3),64>>>(n,st.p,idx.p,point.p,first.p,next.p,W.p,R.p,b.p,
                                               target.p,S.p,reinterpret_cast<double*>(C.p));
        TRY9(hipsolverDnDpotrf(state.solver,HIPSOLVER_FILL_MODE_LOWER,d,S.p,d,work.p,ws,info));
        TRY9(hipsolverDnDpotrs(state.solver,HIPSOLVER_FILL_MODE_LOWER,d,1,S.p,d,
                              reinterpret_cast<double*>(C.p),d,info+1));
        backsub<<<blocks,128>>>(m,off.p,ids.p,W.p,target.p,inv.p,C.p,X.p,lengths.p);
        normalization<<<1,256>>>(count,lengths.p,scale.p,info+2);
        apply_scale<<<(std::max(n,m)+255)/256,256>>>(n,m,scale.p,C.p,X.p,info+3);
        TRY9(hipGetLastError());
    }
    int flags[32];
    TRY9(hipMemcpyAsync(flags,status.p,sizeof(flags),hipMemcpyDeviceToHost,0));
    TRY9(hipMemcpyAsync(centers,C.p,n*sizeof(V),hipMemcpyDeviceToHost,0));
    TRY9(hipMemcpyAsync(points,X.p,m*sizeof(V),hipMemcpyDeviceToHost,0));
    TRY9(hipStreamSynchronize(0));
    for(int i=0;i<32;i+=4){
        if(flags[i]||flags[i+1]||flags[i+3])return 3;
        if(flags[i+2])return 4;
    }
    return 0;
}
