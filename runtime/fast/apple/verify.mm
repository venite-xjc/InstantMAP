// Port of gpu/verify.cu + verify9.cu. Keep the double-precision weighted
// inverse iteration on Apple silicon's CPU and run the hypotheses on Metal.
#include "backend.hpp"
#include <dispatch/dispatch.h>
#include "build/verify.inc"

namespace instantmap {
struct PairPoint {float x,y,z,w;};
struct Hypothesis {float f[9],score;};
struct Config {uint32_t trials;float tau2;};

static float sampson(const float *f,const PairPoint &x,float &den) {
    float a=f[0]*x.x+f[1]*x.y+f[2],b=f[3]*x.x+f[4]*x.y+f[5];
    float c=f[0]*x.z+f[3]*x.w+f[6],d=f[1]*x.z+f[4]*x.w+f[7];
    float r=a*x.z+b*x.w+f[6]*x.x+f[7]*x.y+f[8];
    den=a*a+b*b+c*c+d*d+1.e-16f;
    return r*r/den;
}
static int refine(const PairPoint *points,int *indices,int n,const Hypothesis *models,
                  Config cfg,float *out) {
    if(n<18)return 0;
    int best=-1;
    // CUDA uses atomicMax of the positive float score and then trial index.
    for(unsigned i=0;i<cfg.trials;i++){
        if(models[i].score>=0 && (best<0 || models[i].score>=models[best].score))best=int(i);
    }
    if(best<0 || (!best && !models[0].score))return 0;
    float f[9];
    memcpy(f,models[best].f,sizeof(f));
    for(int it=0;it<3;it++){
        double A[81]={};
        for(int j=0;j<n;j++){
            auto q=points[j];
            float d;
            if(!(sampson(f,q,d)<cfg.tau2*(it==0?2.25f:1.f)))continue;
            float w=1.f/fmaxf(d,1.e-10f);
            float z[9]={q.x*q.z,q.y*q.z,q.z,q.x*q.w,q.y*q.w,q.w,q.x,q.y,1.f};
            for(int a=0;a<9;a++)for(int b=0;b<=a;b++)A[9*a+b]+=double(z[a])*z[b]*w;
        }
        if(A[80]>0)eigenvector(A,f);
    }
    memcpy(out,f,sizeof(f));
    int kept=0;
    for(int i=0;i<n;i++){
        float den;
        if(sampson(f,points[i],den)<cfg.tau2)indices[kept++]=indices[i];
    }
    return kept>=16?kept:0;
}

static void verify(const char *folder,const float *xy,int n,int k,const int *pairs,int count,
                   const int *raw,int trials,float tau,int *meta,int *packed) {
    require(n>=2 && n<=4096 && k>=256 && k%256==0 && k<=8192 &&
            count>=1 && count<=65535 && trials>0 && trials<=4096 && tau>0,
            "Invalid geometry dimensions");
    Device device(folder);
    auto kernel=device.pipeline(device.compile("verify.metal"),"hypotheses");
    Buffer offsets=device.buffer((count+1)*sizeof(int));
    int *off=static_cast<int*>(offsets.contents);
    off[0]=0;
    for(int i=0;i<count;i++){
        int m=0;
        require(uint32_t(pairs[i*2])<uint32_t(n) && uint32_t(pairs[i*2+1])<uint32_t(n),
                "Invalid verification image id");
        for(int j=0;j<k;j++){
            int key=raw[i*k+j];
            if(key){
                require((key&65535)<k,"Invalid correspondence index");
                ++m;
            }
        }
        off[i+1]=off[i]+m;
    }
    memset(meta,0,(11*count+1)*sizeof(int));
    if(!off[count])return;
    Buffer pts=device.buffer(size_t(off[count])*sizeof(PairPoint));
    auto *v=static_cast<PairPoint*>(pts.contents);
    std::vector<int> keys(off[count]),kept(count);
    auto *idx=keys.data(),*keptRows=kept.data();
    for(int i=0;i<count;i++){
        int next=off[i];
        for(int j=0;j<k;j++)if(int key=raw[i*k+j]){
            int src=key&65535;
            const float *x=xy+2*(pairs[2*i]*k+src);
            const float *y=xy+2*(pairs[2*i+1]*k+j);
            v[next]={x[0],x[1],y[0],y[1]};
            idx[next++]=(j<<16)|src;
        }
    }
    Buffer models=device.buffer(size_t(count)*trials*sizeof(Hypothesis));
    auto cmd=device.command();
    auto enc=device.kernel(cmd,kernel,{pts,offsets,models});
    Config cfg{uint32_t(trials),tau*tau};
    [enc setBytes:&cfg length:sizeof(cfg) atIndex:3];
    Device::dispatch(enc,MTLSizeMake(divUp(trials,4),count,1),128);
    Device::finish(cmd);
    const auto *hyp=static_cast<const Hypothesis*>(models.contents);
    int *sizes=meta+count+1;
    dispatch_apply(count,DISPATCH_APPLY_AUTO,^(size_t i){
        const int num=off[i+1]-off[i];
        float f[9]={};
        keptRows[i]=refine(v+off[i],idx+off[i],num,hyp+i*trials,cfg,f);
        sizes[i]=num;
        memcpy(sizes+count+9*i,f,sizeof(f));
    });
    for(int i=0;i<count;i++){
        memcpy(packed+meta[i],idx+off[i],sizeof(int)*keptRows[i]);
        meta[i+1]=meta[i]+keptRows[i];
    }
}
}
extern "C" int im_verify(const char *folder,const float *xy,int n,int k,const int *pairs,
                         int count,const int *raw,int trials,float tau,int *meta,int *packed){
    return instantmap::protect([&]{
        instantmap::verify(folder,xy,n,k,pairs,count,raw,trials,tau,meta,packed);
    });
}
