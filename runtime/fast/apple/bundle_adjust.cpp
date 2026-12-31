// Host FP64 backend for gpu/ba.cu. Metal cannot represent the double camera
// system. Reuse its actual residuals, Jacobians, damping and pose increments.
#define ACCELERATE_NEW_LAPACK
#include <Accelerate/Accelerate.h>
#include <algorithm>
#include <cmath>
#include <vector>
#include <cstring>
#include <new>
struct double3 {double x,y,z;};
struct double2 {double x,y;};
struct int2 {int x,y;};
static double3 make_double3(double x,double y,double z) {return {x,y,z};}
static inline void addTo(double *out,double v){*out+=v;}
#ifdef IM_STREAM_BA
#include "build/solve/stream_ba_math.inc"
#else
#include "build/solve/ba_math.inc"
#endif
static_assert(sizeof(Pose)==12*sizeof(double) && sizeof(Block)==12*sizeof(double));

// Eliminate each landmark separately. Camera columns are sparse, the two
// shared lens columns are summed over the entire track (gpu/schur9.cuh).
static void eliminate(int d,int m,const int2 *ids,const int *off,const Block *H,
                      const V *W,double *A,double *rhs,int fixed,bool lock_lens) {
    for(int p=0;p<m;p++){
        V f{},r{};
        for(int k=off[p];k<off[p+1];k++) {
            const int row=6*(ids[k].x-fixed);
            if(!lock_lens){f=f+W[8*k+6];r=r+W[8*k+7];}
            if(row<0)continue;
            V R[6];
            for(int i=0;i<6;i++){
                R[i]=mv(H[p].h,W[k*8+i]);
                rhs[row+i]-=dot(R[i],H[p].b);
            }
            for(int j=off[p];j<off[p+1];j++){
                const int col=6*(ids[j].x-fixed);
                if(col<0 || col>row)continue;
                for(int b=0;b<6;b++){
                    double *dst=A+(col+b)*d+row;
                    V v=W[j*8+b];
                    for(int i=(col==row?b:0);i<6;i++)dst[i]-=dot(R[i],v);
                }
            }
        }
        if(lock_lens)continue;
        V F=mv(H[p].h,f),K=mv(H[p].h,r);
        rhs[d-2]-=dot(F,H[p].b);rhs[d-1]-=dot(K,H[p].b);
        A[(d-2)*(d+1)]-=dot(F,f); A[d-1+(d-2)*d]-=dot(K,f);A[(d-1)*(d+1)]-=dot(K,r);
        for(int j=off[p];j<off[p+1];j++)for(int a=0;a<6;a++){
            const int col=6*(ids[j].x-fixed)+a;
            if(col<0)continue;
            A[d-2+col*d]-=dot(F,W[8*j+a]);A[d-1+col*d]-=dot(K,W[8*j+a]);
        }
    }
}

template<bool per_camera>
static int solve(int nc,int np,int num,Pose *cams,Lens *intr,V *points,
                 const int2 *ids,const int *off,const double2 *uv,
                 int steps,double scale,double *stats,int fixed=0,bool lock_lens=false) {
    if(nc<1 || nc>4096 || np<1 || num<np || off[0] || off[np]!=num || steps<=0 || scale<=0)return -1;
    for(int p=0;p<np;++p){
        if(off[p]>=off[p+1] || off[p+1]>num)return -2;
        for(int i=off[p];i<off[p+1];i++)
            if(ids[i].y!=p || ids[i].x<0 || ids[i].x>=nc)return -3;
    }
    const int d=(nc-fixed)*6+2;
    std::vector<double> A(size_t(d)*d),rhs(d),prev(nc),next(nc);
    std::vector<Block> blocks(np);
    std::vector<V> W(size_t(num)*8),altX(np);
    std::vector<Pose> alt(nc);
    Lens lens{};
    auto evaluate=[&](const Pose *poses,const Lens *K,const V *X,bool assemble,std::vector<double>& losses) {
        if(assemble){
            std::fill(A.begin(),A.end(),0.);
            std::fill(rhs.begin(),rhs.end(),0.);
            std::fill(blocks.begin(),blocks.end(),Block{});
        }
        std::fill(losses.begin(),losses.end(),0.);
        double cost=0;
#ifdef IM_STREAM_BA
        for(int k=0;k<num;k++)linearize(k,poses,K,X,ids,uv,num,scale,d,
            A.data(),rhs.data(),blocks.data(),W.data(),&cost,assemble,fixed,lock_lens);
#else
        for(int k=0;k<num;k++)linearize<per_camera>(k,poses,K,X,ids,uv,num,scale,d,
            A.data(),rhs.data(),blocks.data(),W.data(),&cost,assemble,losses.data());
#endif
        return cost;
    };
    double lambda=.001,initial=0;
    bool ready=false;
    int accepted=0;
    for(int it=0;it<steps;it++){
        if(!ready)initial=evaluate(cams,intr,points,true,prev);
        ready=false;
        if(!it)stats[0]=stats[1]=initial;
        for(int j=0;j<std::max(d,np);j++)damp(j,A.data(),blocks.data(),np,d,lambda);
        eliminate(d,np,ids,off,blocks.data(),W.data(),A.data(),rhs.data(),fixed,lock_lens);
        __LAPACK_int dim=d,nrhs=1,info=0;
        const char lower='L';
        dposv_(&lower,&dim,&nrhs,A.data(),&dim,rhs.data(),&dim,&info);
        if(info<0)return -4;
#ifdef IM_STREAM_BA
        stats[2]=it+1;
#endif
        if(info){lambda*=10;continue;}
#ifdef IM_STREAM_BA
        for(int c=0;c<nc;c++)step_cameras(c,rhs.data(),nc,cams,alt.data(),intr,&lens,fixed,lock_lens);
#else
        for(int c=0;c<nc;c++)step_cameras(c,rhs.data(),nc,cams,alt.data(),intr,&lens);
#endif
        for(int p=0;p<np;p++){
            V sum{};
            for(int j=off[p];j<off[p+1];j++)
                for(int k=ids[j].x<fixed?6:0;k<(lock_lens?6:8);k++)
                    sum=sum+rhs[column(k,ids[j].x-fixed,d)]*W[j*8+k];
            altX[p]=points[p]+mv(blocks[p].h,blocks[p].b-sum);
        }
        bool prepare=per_camera && it+1<steps;
        double trial=evaluate(alt.data(),&lens,altX.data(),prepare,next);
        stats[2]=it+1;
        if(std::isfinite(trial) && trial<initial){
            std::copy(alt.begin(),alt.end(),cams);*intr=lens;
            std::copy(altX.begin(),altX.end(),points);
            accepted++;stats[1]=trial;
            lambda=std::max(1.e-9,lambda*.25);
            if(initial-trial<1e-5*initial)break;
            if constexpr(per_camera){
                double delta=0;
                for(int c=0;c<nc;c++)
                    delta=std::max(delta,std::abs(prev[c]-next[c])/std::max(1.,prev[c]));
                if(accepted>=3 && initial-trial<.001*initial && delta<.01)break;
                ready=prepare;
            }
            initial=trial;prev.swap(next);
        }else{
            lambda*=8;
            if(lambda>1e4)break;
        }
    }
    stats[3]=accepted;
    return 0;
}

#ifdef IM_STREAM_BA
// Both callers own their scratch for the entire solve, including while
// the background worker is adjusting an earlier snapshot.
extern "C" int local_warm_ba(){return 0;}
extern "C" int async_device_id(){return 0;}
extern "C" int async_warm_on(int device){return device==0?0:-1;}
extern "C" int local_optimize(int nc,int np,int num,Pose *cams,Lens *intr,V *points,
            const int2 *ids,const int *off,const double2 *uv,int steps,double scale,double *stats,
            int fixed,int lock_lens){
    if(nc<2 || np<3 || num<10 || fixed<0 || fixed>nc)return -1;
    try{return solve<false>(nc,np,num,cams,intr,points,ids,off,uv,steps,scale,stats,fixed,lock_lens);}
    catch(const std::bad_alloc&){return -5;}
}
extern "C" int async_optimize(int nc,int np,int num,Pose *cams,Lens *intr,V *points,
            const int2 *ids,const int *off,const double2 *uv,int steps,double scale,double *stats,
            int fixed,int lock_lens){
    return local_optimize(nc,np,num,cams,intr,points,ids,off,uv,steps,scale,stats,fixed,lock_lens);
}
#else
extern "C" int warm_ba(){return 0;}
extern "C" int optimize(int nc,int np,int num,Pose *cams,Lens *intr,V *points,
            const int2 *ids,const int *off,const double2 *uv,int steps,double scale,double *stats){
    try{return solve<true>(nc,np,num,cams,intr,points,ids,off,uv,steps,scale,stats);}
    catch(const std::bad_alloc&){return -5;}
}
extern "C" int optimize_full(int nc,int np,int num,Pose *cams,Lens *intr,V *points,
            const int2 *ids,const int *off,const double2 *uv,int steps,double scale,double *stats){
    try{return solve<false>(nc,np,num,cams,intr,points,ids,off,uv,steps,scale,stats);}
    catch(const std::bad_alloc&){return -5;}
}
#endif
