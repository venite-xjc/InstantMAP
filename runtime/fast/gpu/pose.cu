#include <cuda_runtime.h>
#include <cstdio>
#include <cmath>
// Refine calibrated relative rotations on verified matches using a robust
// tangent-plane Sampson residual. Translation is a unit direction.
using Vec=double3;
struct Pose{Vec R[3],t;};
__device__ inline Vec operator+(Vec a,Vec b){return make_double3(a.x+b.x,a.y+b.y,a.z+b.z);}
__device__ inline Vec operator*(double a,Vec b){return make_double3(a*b.x,a*b.y,a*b.z);}
__device__ inline double dot(Vec a,Vec b){return a.x*b.x+a.y*b.y+a.z*b.z;}
__device__ inline Vec cross(Vec a,Vec b){return make_double3(a.y*b.z-a.z*b.y,a.z*b.x-a.x*b.z,a.x*b.y-a.y*b.x);}
__device__ Vec rotate(Vec v,Vec r){
    double a=sqrt(dot(r,r)),s=a>1e-7?sin(a)/a:1.,c=a>1e-7?(1-cos(a))/(a*a):.5;
    Vec z=cross(r,v);
    return v+s*z+c*cross(r,z);
}
template<bool adaptive>
__global__ void estimate(Pose *poses,const int* offsets,const float4 *uv,double threshold,int* valid,
                         int* updates,double epsilon){
    int i=blockIdx.x,t=threadIdx.x;
    __shared__ Pose p;
    __shared__ double sums[4][27];
    __shared__ int done;
    if(!t)p=poses[i];
    __syncthreads();
    for(int iter=0;iter<=8;iter++){
        double A[27]={};
        double sigma=threshold*(iter<2?4.:iter<4?2.:1.);
        int end=offsets[i+1];
        if(iter<8)end=min(end,offsets[i]+256);
        for(int k=offsets[i]+t;k<end;k+=128){
            auto z=uv[k];Vec x=make_double3(z.x,z.y,1.),y=make_double3(z.z,z.w,1.);
            Vec u=make_double3(dot(p.R[0],x),dot(p.R[1],x),dot(p.R[2],x));
            Vec l=cross(p.t,u),v=cross(y,p.t);
            Vec a=v.x*p.R[0]+v.y*p.R[1]+v.z*p.R[2];
            double den=a.x*a.x+a.y*a.y+l.x*l.x+l.y*l.y+1.e-16;
            double err=dot(y,l);
            if(iter==8){
                // Test both possible signs of the translation. A pair must
                // use one sign consistently across its triangulated rays.
                double aa=dot(u,u),ab=dot(u,y),bb=dot(y,y);
                double tx=dot(u,p.t),ty=dot(y,p.t);
                double d1=ab*ty-bb*tx,d2=aa*ty-ab*tx;
                valid[k]=(err*err<den*threshold*threshold && d1*d2>0)?(d1>0?1:-1):0;
                continue;
            }
            double w=1./(den+err*err/(sigma*sigma));
            Vec r=cross(u,v),q=cross(u,y);
            double j[6]={r.x,r.y,r.z,q.x,q.y,q.z};
            int ix=0;
            for(int a=0;a<6;a++){
                for(int b=0;b<=a;b++)A[ix++]+=w*j[a]*j[b];
                A[21+a]-=w*j[a]*err;
            }
        }
        if(iter==8)break;
        for(int j=0;j<27;j++){
            double v=A[j];
            for(int s=16;s;s/=2)v+=__shfl_down_sync(~0u,v,s);
            if(!(t%32))sums[t/32][j]=v;
        }
        __syncthreads();
        if(!t){
            double H[6][6],b[6],tr=0;
            for(int a=0;a<27;a++)A[a]=sums[0][a]+sums[1][a]+sums[2][a]+sums[3][a];
            int ix=0;
            for(int a=0;a<6;a++){
                b[a]=A[21+a];
                for(int j=0;j<=a;j++)H[a][j]=A[ix++];
                tr+=H[a][a];
            }
            // Remove the unobservable translation scale. Otherwise dt=-t
            // annihilates the linearized algebraic residual for every ray.
            double unit[3]={p.t.x,p.t.y,p.t.z};
            for(int a=0;a<3;a++)for(int b=0;b<=a;b++)
                H[3+a][3+b]+=tr*unit[a]*unit[b];
            for(int a=0;a<6;a++){
                H[a][a]+=tr*(iter<2?1.e-5:1.e-8)+1.e-10;
                for(int j=0;j<=a;j++){
                    double v=H[a][j];
                    for(int k=0;k<j;k++)v-=H[a][k]*H[j][k];
                    H[a][j]=(a==j)?sqrt(fmax(1e-14,v)):v/H[j][j];
                }
                for(int j=0;j<a;j++)b[a]-=H[a][j]*b[j];
                b[a]/=H[a][a];
            }
            for(int a=5;a>=0;a--){
                for(int j=a+1;j<6;j++)b[a]-=H[j][a]*b[j];
                b[a]/=H[a][a];
            }
            Vec r=make_double3(b[0],b[1],b[2]),q=make_double3(b[3],b[4],b[5]);
            double scale=fmin(1.,.15/sqrt(dot(r,r)+1.e-20));
            if constexpr(adaptive){
                // Once the robust scale has settled, test predicted gain of
                // this damped step in geometric residual units. Always use
                // all rays for the final sign and cheirality decision.
                double gain=0;
                for(int a=0;a<6;++a)gain+=A[21+a]*b[a];
                int n=min(256,offsets[i+1]-offsets[i]);
                done=(iter>=4 && scale==1. && gain>=0 && gain<=n*threshold*threshold*epsilon);
                if(done || iter==7)updates[i]=iter+1;
            }
            Vec z=p.t+scale*q;
            p.t=(1./sqrt(dot(z,z)+1.e-30))*z;
            for(int j=0;j<3;j++){
                Vec v=make_double3(((double*)&p.R[0])[j],((double*)&p.R[1])[j],((double*)&p.R[2])[j]);
                v=rotate(v,scale*r);
                ((double*)&p.R[0])[j]=v.x;((double*)&p.R[1])[j]=v.y;((double*)&p.R[2])[j]=v.z;
            }
        }
        __syncthreads();
        if constexpr(adaptive){if(done)iter=7;}
    }
    __syncthreads();
    int count=0;
    for(int k=offsets[i]+t;k<offsets[i+1];k+=128)count+=valid[k];
    __shared__ int votes;
    if(!t)votes=0;
    __syncthreads();
    atomicAdd(&votes,count);
    __syncthreads();
    int sign=votes<0?-1:1;
    for(int k=offsets[i]+t;k<offsets[i+1];k+=128)valid[k]=valid[k]==sign;
    if(!t){p.t=double(sign)*p.t;poses[i]=p;}
}
template<class T> struct Buf{T* p=nullptr;~Buf(){if(p)cudaFreeAsync(p,0);}};
#define TRY(e) do{if((e)!=cudaSuccess)return -__LINE__;}while(0)
// One block per image pair, one warp per candidate essential matrix.
// Vote over all verified rays, including those outside the minimal sample.
__global__ void choose(const float* matrices,const int* starts,const int* offsets,
                       const float4* uv,float threshold,int* selected){
    int i=blockIdx.x,t=threadIdx.x,l=t%32,h=t/32;
    __shared__ float scores[16];
    float best=-1.f;
    for(int j=starts[i]+h;j<starts[i+1];j+=16){
        const float* f=matrices+9*j;
        float score=0;
        for(int k=offsets[i]+l;k<offsets[i+1];k+=32){
            float4 x=uv[k];
            float a=f[0]*x.x+f[1]*x.y+f[2],b=f[3]*x.x+f[4]*x.y+f[5];
            float c=f[0]*x.z+f[3]*x.w+f[6],d=f[1]*x.z+f[4]*x.w+f[7];
            float r=a*x.z+b*x.w+f[6]*x.x+f[7]*x.y+f[8];
            score+=fmaxf(0.f,1.f-r*r/(threshold*threshold*(a*a+b*b+c*c+d*d)+1.e-18f));
        }
        for(int s=16;s;s/=2)score+=__shfl_down_sync(~0u,score,s);
        best=fmaxf(best,score);
    }
    if(!l)scores[h]=best;
    __syncthreads();
    if(!t){
        int j=0;for(int a=1;a<16;a++)if(scores[a]>scores[j])j=a;
        selected[i]=starts[i]+j;
    }
}
extern "C" int select_pose(int n,int obs,int total,const float* matrices,const int* starts,
                    const int* offsets,const float4* uv,float threshold,int* selected){
    Buf<float> A;Buf<int> L,O,S;Buf<float4> points;
    TRY(cudaMallocAsync(&A.p,sizeof(float)*9*total,0));TRY(cudaMallocAsync(&L.p,sizeof(int)*(n+1),0));
    TRY(cudaMallocAsync(&O.p,sizeof(int)*(n+1),0));TRY(cudaMallocAsync(&S.p,sizeof(int)*n,0));
    TRY(cudaMallocAsync(&points.p,sizeof(float4)*obs,0));
    TRY(cudaMemcpy(A.p,matrices,9*total*sizeof(float),cudaMemcpyHostToDevice));
    TRY(cudaMemcpy(L.p,starts,(n+1)*sizeof(int),cudaMemcpyHostToDevice));
    TRY(cudaMemcpy(O.p,offsets,(n+1)*sizeof(int),cudaMemcpyHostToDevice));
    TRY(cudaMemcpy(points.p,uv,obs*sizeof(float4),cudaMemcpyHostToDevice));
    choose<<<n,512>>>(A.p,L.p,O.p,points.p,threshold,S.p);
    TRY(cudaMemcpy(selected,S.p,n*sizeof(int),cudaMemcpyDeviceToHost));
    return 0;
}
extern "C" int improve(int n,int obs,Pose* poses,const int *offsets,const float4 *uv,double threshold,int* mask){
    Buf<Pose> P;Buf<int> idx,M;Buf<float4> pts;
    TRY(cudaMallocAsync(&P.p,sizeof(Pose)*n,0));TRY(cudaMallocAsync(&idx.p,sizeof(int)*(n+1),0));
    TRY(cudaMallocAsync(&M.p,obs*sizeof(int),0));TRY(cudaMallocAsync(&pts.p,obs*sizeof(float4),0));
    TRY(cudaMemcpy(P.p,poses,sizeof(Pose)*n,cudaMemcpyHostToDevice));
    TRY(cudaMemcpy(idx.p,offsets,sizeof(int)*(n+1),cudaMemcpyHostToDevice));
    TRY(cudaMemcpy(pts.p,uv,obs*sizeof(float4),cudaMemcpyHostToDevice));
    estimate<false><<<n,128>>>(P.p,idx.p,pts.p,threshold,M.p,nullptr,0.);
    TRY(cudaMemcpy(poses,P.p,sizeof(Pose)*n,cudaMemcpyDeviceToHost));
    TRY(cudaMemcpy(mask,M.p,obs*sizeof(int),cudaMemcpyDeviceToHost));
    return 0;
}
extern "C" int improve_budget(int n,int obs,Pose* poses,const int *offsets,const float4 *uv,
                              double threshold,int* mask,int* updates,double epsilon){
    if(n<=0 || obs<=0 || offsets[0] || offsets[n]!=obs || epsilon<0)return -1;
    Buf<Pose> P;Buf<int> idx,M,N;Buf<float4> pts;
    TRY(cudaMallocAsync(&P.p,sizeof(Pose)*n,0));TRY(cudaMallocAsync(&idx.p,sizeof(int)*(n+1),0));
    TRY(cudaMallocAsync(&M.p,obs*sizeof(int),0));TRY(cudaMallocAsync(&pts.p,obs*sizeof(float4),0));
    TRY(cudaMallocAsync(&N.p,n*sizeof(int),0));
    TRY(cudaMemcpy(P.p,poses,sizeof(Pose)*n,cudaMemcpyHostToDevice));
    TRY(cudaMemcpy(idx.p,offsets,sizeof(int)*(n+1),cudaMemcpyHostToDevice));
    TRY(cudaMemcpy(pts.p,uv,obs*sizeof(float4),cudaMemcpyHostToDevice));
    estimate<true><<<n,128>>>(P.p,idx.p,pts.p,threshold,M.p,N.p,epsilon);
    TRY(cudaGetLastError());
    TRY(cudaMemcpy(poses,P.p,sizeof(Pose)*n,cudaMemcpyDeviceToHost));
    TRY(cudaMemcpy(mask,M.p,obs*sizeof(int),cudaMemcpyDeviceToHost));
    TRY(cudaMemcpy(updates,N.p,n*sizeof(int),cudaMemcpyDeviceToHost));
    return 0;
}
