#include <cuda_runtime.h>
#include <cusolverDn.h>
#include <cstdio>
#include <cmath>
#include <algorithm>
// Stream-v1 copy of fast/gpu/ba.cu. Prefix camera observations still
// constrain landmarks and (optionally) intrinsics. The fixed pose columns
// are never assembled, eliminated or updated.
// One shared SIMPLE_RADIAL camera. Left increments on each world-to-camera
// pose, Euclidean point increments, log(f) and k as two shared columns.
using V=double3;
__device__ inline V vec(double a,double b,double c){return make_double3(a,b,c);}
__device__ inline V operator+(V a,V b){return vec(a.x+b.x,a.y+b.y,a.z+b.z);}
__device__ inline V operator-(V a,V b){return vec(a.x-b.x,a.y-b.y,a.z-b.z);}
__device__ inline V operator*(double s,V a){return vec(a.x*s,a.y*s,a.z*s);}
__device__ inline double dot(V a,V b){return a.x*b.x+a.y*b.y+a.z*b.z;}
__device__ inline V cross(V a,V b){return vec(a.y*b.z-a.z*b.y,a.z*b.x-a.x*b.z,a.x*b.y-a.y*b.x);}
struct Pose {V r[3],t;};
struct Lens {double f,cx,cy,k;};
struct Block {V h[3],b;};
__device__ inline V mv(const V *a,V x){return vec(dot(a[0],x),dot(a[1],x),dot(a[2],x));}
__device__ inline V tmv(const V *a,V x){return x.x*a[0]+x.y*a[1]+x.z*a[2];}
__device__ inline int column(int i,int c,int d){return i<6?6*c+i:d-8+i;}
__global__ void linearize(const Pose* poses,const Lens* intr,const V* points,const int2* ids,
                          const double2* uv,int num,double scale,int d,double *A,double *rhs,
                          Block* blocks,V* W,double *cost,bool assemble,int fixed,bool lock_lens){
    int k=blockIdx.x*blockDim.x+threadIdx.x;
    if(k>=num)return;
    int c=ids[k].x,p=ids[k].y;
    Pose pose=poses[c];Lens K=*intr;
    V v=mv(pose.r,points[p])+pose.t;
    if(v.z<=1.e-6){atomicAdd(cost,scale*2000.);if(assemble)for(int i=0;i<8;++i)W[k*8+i]=vec(0,0,0);return;}
    double x=v.x/v.z,y=v.y/v.z,r=x*x+y*y,u=K.f*(1+K.k*r);
    double a=u*x+K.cx-uv[k].x,b=u*y+K.cy-uv[k].y;
    double e=sqrt(a*a+b*b);
    atomicAdd(cost,e<scale?.5*e*e:scale*(e-.5*scale));
    if(!assemble)return;
    double w=e<scale?1.:scale/e;
    double q=2.*K.f*K.k;
    double xx=(u+q*x*x)/v.z,xy=q*x*y/v.z,yy=(u+q*y*y)/v.z;
    V jx=vec(xx,xy,-x*xx-y*xy),jy=vec(xy,yy,-x*xy-y*yy);
    V rx=cross(v,jx),ry=cross(v,jy);
    V px=tmv(pose.r,jx),py=tmv(pose.r,jy);
    double J[8]={rx.x,rx.y,rx.z,jx.x,jx.y,jx.z,u*x,K.f*r*x};
    double L[8]={ry.x,ry.y,ry.z,jy.x,jy.y,jy.z,u*y,K.f*r*y};
    const int first = c<fixed ? 6 : 0;
    const int end = lock_lens ? 6 : 8;
    for(int i=first;i<end;i++){
        int h=column(i,c-fixed,d);
        atomicAdd(rhs+h,-w*(J[i]*a+L[i]*b));
        W[k*8+i]=w*(J[i]*px+L[i]*py);
        for(int j=first;j<=i;j++){
            int col=column(j,c-fixed,d);
            atomicAdd(A+h+d*col,w*(J[i]*J[j]+L[i]*L[j]));
        }
    }
    double *H=(double*)(blocks+p);
    double* P=(double*)&px;double* Q=(double*)&py;
    for(int i=0;i<3;i++){
        for(int j=0;j<3;j++)atomicAdd(H+i*3+j,w*(P[i]*P[j]+Q[i]*Q[j]));
        atomicAdd(H+9+i,-w*(a*P[i]+b*Q[i]));
    }
}
__global__ void damp(double* mat, Block *blocks,int m,int d,double lambda){
    int t=blockIdx.x*blockDim.x+threadIdx.x;
    if(t<d)mat[t*d+t]=mat[t*d+t]*(1+lambda)+1.e-7;
    if(t>=m)return;
    Block x=blocks[t];
    x.h[0].x=x.h[0].x*(1+lambda)+1.e-7;
    x.h[1].y=x.h[1].y*(1+lambda)+1.e-7;
    x.h[2].z=x.h[2].z*(1+lambda)+1.e-7;
    V z=cross(x.h[0],x.h[1]);
    double r=1./dot(z,x.h[2]);
    blocks[t].h[0]=r*cross(x.h[1],x.h[2]);
    blocks[t].h[1]=r*cross(x.h[2],x.h[0]);
    blocks[t].h[2]=r*z;
}
#include "schur9.cuh"
__global__ void step_points(const int *offsets,const int2 *ids,const Block *blocks,const V *W,
                            const double *delta,int d,int m,const V* points,V* result,int fixed,bool lock_lens){
    int t=blockIdx.x*blockDim.x+threadIdx.x;
    int p=t/32,l=t%32;if(p>=m)return;
    V sum=vec(0,0,0);
    for(int j=offsets[p]*8+l;j<offsets[p+1]*8;j+=32){
        const int c=ids[j/8].x-fixed;
        if(j%8<6 ? c>=0 : !lock_lens)sum=sum+delta[column(j%8,c,d)]*W[j];
    }
    for(int i=16;i;i/=2){
        sum.x+=__shfl_down_sync(~0u,sum.x,i);
        sum.y+=__shfl_down_sync(~0u,sum.y,i);
        sum.z+=__shfl_down_sync(~0u,sum.z,i);
    }
    if(l==0)result[p]=points[p]+mv(blocks[p].h,blocks[p].b-sum);
}
__device__ V rotate(V v,V omega){
    double a=sqrt(dot(omega,omega)),b=a>1e-7?sin(a)/a:1.,c=a>1e-7?(1.-cos(a))/(a*a):.5;
    const V z=cross(omega,v);
    return v+b*z+c*cross(omega,z);
}
__global__ void step_cameras(const double *delta,int n,const Pose *a,Pose *b,const Lens *ki,Lens* ko,int fixed,bool lock_lens){
    int c=blockIdx.x*blockDim.x+threadIdx.x;
    if(c>=n)return;
    if(!c){
        *ko=*ki;
        if(!lock_lens){ko->f*=exp(delta[(n-fixed)*6]);ko->k+=delta[(n-fixed)*6+1];}
    }
    if(c<fixed){b[c]=a[c];return;}
    V omega=((const V*)delta)[2*(c-fixed)];
    for(int j=0;j<3;j++){
        V col=vec(((double*)&a[c].r[0])[j],((double*)&a[c].r[1])[j],((double*)&a[c].r[2])[j]);
        V out=rotate(col,omega);
        ((double*)&b[c].r[0])[j]=out.x;((double*)&b[c].r[1])[j]=out.y;((double*)&b[c].r[2])[j]=out.z;
    }
    b[c].t=rotate(a[c].t,omega)+((const V*)delta)[2*(c-fixed)+1];
}

#define CHECK(x) do{auto rc=(x);if(rc){fprintf(stderr,"BA failed: %s (%d)\n",#x,int(rc));return -__LINE__;}}while(0)
static cudaStream_t stream=0;
static cudaError_t copy_ba(void* dst,const void* src,size_t size,cudaMemcpyKind kind){
    cudaError_t rc=cudaMemcpyAsync(dst,src,size,kind,stream);
    if(rc==cudaSuccess && kind==cudaMemcpyDeviceToHost)rc=cudaStreamSynchronize(stream);
    return rc;
}
template<class T> struct Buf{
    T* p=nullptr;
    cudaError_t alloc(size_t n){return cudaMallocAsync(&p,n*sizeof(T),stream);}
    ~Buf(){if(p)cudaFreeAsync(p,stream);}
};
static cusolverDnHandle_t solver=nullptr;
extern "C" int local_warm_ba(){
    if(!solver){
        CHECK(cudaStreamCreateWithFlags(&stream,cudaStreamNonBlocking));
        CHECK(cusolverDnCreate(&solver));
        CHECK(cusolverDnSetStream(solver,stream));
    }
    return 0;
}
extern "C" int local_optimize(int nc,int np,int num,Pose* host_pose,Lens* host_k,V* host_xyz,
                       const int2* host_ids,const int* host_offsets,const double2* host_uv,
                       int steps,double scale,double *stats,int fixed,int lock_lens){
    if(nc<2 || np<3 || num<10 || nc>4096 || fixed<0 || fixed>nc)return -1;
    CHECK(local_warm_ba());
    // Keep two regularized zero columns when the lens is locked, so
    // the point-only case also has a valid reduced system.
    int d=6*(nc-fixed)+2;
    Buf<Pose> cams[2];Buf<Lens> lens[2];Buf<V> pts[2],W;
    Buf<Block> blocks;Buf<double2> uv;Buf<int2> ids;Buf<int> offsets,info;
    Buf<double> A,rhs,work,cost;
    for(int i=0;i<2;i++){CHECK(cams[i].alloc(nc));CHECK(lens[i].alloc(1));CHECK(pts[i].alloc(np));}
    CHECK(W.alloc(8*num));CHECK(blocks.alloc(np));CHECK(uv.alloc(num));
    CHECK(ids.alloc(num));CHECK(offsets.alloc(np+1));CHECK(info.alloc(1));
    CHECK(A.alloc(size_t(d)*d));CHECK(rhs.alloc(d));
    CHECK(cost.alloc(2));
    int ws=0;
    CHECK(cusolverDnDpotrf_bufferSize(solver,CUBLAS_FILL_MODE_LOWER,d,A.p,d,&ws));
    CHECK(work.alloc(ws));
    CHECK(copy_ba(cams[0].p,host_pose,nc*sizeof(Pose),cudaMemcpyHostToDevice));
    CHECK(copy_ba(lens[0].p,host_k,sizeof(Lens),cudaMemcpyHostToDevice));
    CHECK(copy_ba(pts[0].p,host_xyz,np*sizeof(V),cudaMemcpyHostToDevice));
    CHECK(copy_ba(ids.p,host_ids,num*sizeof(int2),cudaMemcpyHostToDevice));
    CHECK(copy_ba(uv.p,host_uv,num*sizeof(double2),cudaMemcpyHostToDevice));
    CHECK(copy_ba(offsets.p,host_offsets,(np+1)*sizeof(int),cudaMemcpyHostToDevice));
    int active=0,accepted=0;
    double lambda=.001;
    for(int it=0;it<steps;it++){
        stats[2]=it+1;
        int other=active^1;
        CHECK(cudaMemsetAsync(A.p,0,sizeof(double)*d*d,stream));
        CHECK(cudaMemsetAsync(rhs.p,0,sizeof(double)*d,stream));
        CHECK(cudaMemsetAsync(blocks.p,0,sizeof(Block)*np,stream));
        CHECK(cudaMemsetAsync(cost.p,0,sizeof(double),stream));
        linearize<<<(num+127)/128,128,0,stream>>>(cams[active].p,lens[active].p,pts[active].p,ids.p,uv.p,num,scale,d,A.p,rhs.p,blocks.p,W.p,cost.p,true,fixed,lock_lens);
        double initial,trial;
        damp<<<(std::max(np,d)+127)/128,128,0,stream>>>(A.p,blocks.p,np,d,lambda);
        cameraSchur<<<(num+3)/4,128,0,stream>>>(d,num,ids.p,offsets.p,blocks.p,W.p,A.p,rhs.p,fixed);
        if(!lock_lens)lensSchur<<<(np+3)/4,128,0,stream>>>(d,np,ids.p,offsets.p,blocks.p,W.p,A.p,rhs.p,fixed);
        // Fetch the cost and Cholesky status together, before using the factor.
        struct Feedback {double value;int status;};
        Feedback feedback;
        int* flag=reinterpret_cast<int*>(cost.p+1);
        CHECK(cusolverDnDpotrf(solver,CUBLAS_FILL_MODE_LOWER,d,A.p,d,work.p,ws,flag));
        CHECK(copy_ba(&feedback,cost.p,sizeof(Feedback),cudaMemcpyDeviceToHost));
        initial=feedback.value;
        if(!it)stats[0]=stats[1]=initial;
        const int status=feedback.status;
        if(status){lambda*=10;continue;}
        CHECK(cusolverDnDpotrs(solver,CUBLAS_FILL_MODE_LOWER,d,1,A.p,d,rhs.p,d,info.p));
        step_cameras<<<(nc+127)/128,128,0,stream>>>(rhs.p,nc,cams[active].p,cams[other].p,lens[active].p,lens[other].p,fixed,lock_lens);
        step_points<<<(np+7)/8,256,0,stream>>>(offsets.p,ids.p,blocks.p,W.p,rhs.p,d,np,pts[active].p,pts[other].p,fixed,lock_lens);
        CHECK(cudaMemsetAsync(cost.p,0,sizeof(double),stream));
        linearize<<<(num+127)/128,128,0,stream>>>(cams[other].p,lens[other].p,pts[other].p,ids.p,uv.p,num,scale,d,A.p,rhs.p,blocks.p,W.p,cost.p,false,fixed,lock_lens);
        CHECK(copy_ba(&trial,cost.p,sizeof(double),cudaMemcpyDeviceToHost));
        if(std::isfinite(trial) && trial<initial){
            active=other;accepted++;stats[1]=trial;
            lambda=std::max(1.e-9,lambda*.25);
            if(initial-trial<1e-5*initial)break;
        }else{
            lambda*=8;
            if(lambda>1e4)break;
        }
    }
    stats[3]=accepted;
    CHECK(copy_ba(host_pose,cams[active].p,nc*sizeof(Pose),cudaMemcpyDeviceToHost));
    CHECK(copy_ba(host_k,lens[active].p,sizeof(Lens),cudaMemcpyDeviceToHost));
    CHECK(copy_ba(host_xyz,pts[active].p,np*sizeof(V),cudaMemcpyDeviceToHost));
    return 0;
}
