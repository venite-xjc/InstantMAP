// Host schedule for the five-octave CudaSift port. See gpu/graph.cu and
// gpu/vendor/cudaSiftH.cu (MIT, copyright 2017 Mårten Björkman).
#include "backend.hpp"
#include <array>

namespace instantmap {
constexpr uint32_t kLimit=32768;
struct Level { int w,h,offset,oct; };
struct Pyramid {
    Level levels[5];
    float gaussian[5][8][5];
    float low[5],down[3],threshold;
};
struct Feature {
    float x,y,scale,score,angle,secondary;
    uint32_t level,order;
};
static_assert(sizeof(Feature)==32 && sizeof(Pyramid)==916);

// graph.cu normalizes the low-pass filters in signed tap order. In
// PrepareLaplaceKernels the exponent is computed in double before expf.
static void gaussian(float *f,int r,float inv) {
    float sum=0;
    for(int k=-r;k<=r;++k) {
        f[std::abs(k)]=expf(-float(k*k)*inv);
        sum+=f[std::abs(k)];
    }
    for(int k=0;k<=r;++k)f[k]/=sum;
}

static void laplace_filter(float *f,float variance) {
    float sum=0;
    for(int k=0;k<=4;++k) {
        f[k]=expf(float(-double(k)*k/2.0/variance));
        sum+=f[k]*(k==0?1:2);
    }
    for(int k=0;k<=4;++k)f[k]/=sum;
}

struct Detector: Device {
    Pipeline grayscale,blur,laplace,detect,orientation,descriptor;
    Pyramid p{};
    Buffer raw,tmp,gray,pyr,dog,counter,points,chosen,output;
    const int width,height,limit;
    std::vector<Feature> candidates;

    Detector(const char *folder,int w,int h,int k,float threshold):
      Device(folder),width(w),height(h),limit(k) {
        require(w>=64 && h>=64 && int64_t(w)*h<=64000000 &&
                k>=32 && k<=8192 && k%32==0 && threshold>0,"Invalid image parameters");
        auto lib=compile("sift.metal");
        grayscale=pipeline(lib,"grayscale");blur=pipeline(lib,"blur_axis");
        laplace=pipeline(lib,"laplace");detect=pipeline(lib,"extrema");
        orientation=pipeline(lib,"orientations");descriptor=pipeline(lib,"descriptors");
        int total=0;
        p.threshold=threshold;
        gaussian(p.low,4,.5f); gaussian(p.down,2,1.f);
        float initBlur=0;
        for(int i=0;i<5;i++) {
            p.levels[i]={w>>i,h>>i,total,i};
            total+=(w>>i)*(h>>i);
            float sc=powf(2.f,-.2f);
            for(int j=0;j<8;j++) {
                laplace_filter(p.gaussian[i][j],sc*sc-initBlur*initBlur);
                sc*=powf(2.f,.2f);
            }
            initBlur=sqrtf(initBlur*initBlur+.25f)*.5f;
        }
        raw=buffer(w*h*3); tmp=buffer(w*h*4,false); gray=buffer(w*h*4,false);
        pyr=buffer(total*4,false);dog=buffer(size_t(w)*h*7*4,false);
        counter=buffer(4);points=buffer(kLimit*sizeof(Feature));
        chosen=buffer(k*sizeof(Feature));output=buffer(k*128);
        candidates.reserve(2*kLimit);
    }

    int extract(const uint8_t *rgb,float *xy,uint8_t *desc,float *metadata) {
        require(rgb && xy && desc,"Missing SIFT buffer");
        auto cmd=command();
        memcpy(raw.contents,rgb,width*height*3);
        zero(cmd,counter);
        unsigned size=width*height;
        auto e=kernel(cmd,grayscale,{raw,gray});
        [e setBytes:&size length:4 atIndex:2];
        dispatch(e,MTLSizeMake(divUp(size,256),1,1),256);
        for(unsigned l=0;l<5;l++){
            for(unsigned axis=0;axis<2;axis++){
                unsigned op[2]={l,axis};
                e=kernel(cmd,blur,{axis?tmp:(l?pyr:gray),axis?pyr:tmp});
                [e setBytes:&p length:sizeof(p) atIndex:2];
                [e setBytes:op length:8 atIndex:3];
                unsigned pixels=p.levels[l].w*p.levels[axis||!l?l:l-1].h;
                dispatch(e,MTLSizeMake(divUp(pixels,256),1,1),256);
            }
        }
        for(int l=4;l>=0;--l){
            Level d=p.levels[l];
            e=kernel(cmd,laplace,{pyr,dog});
            [e setBytes:&p length:sizeof(p) atIndex:2];
            [e setBytes:&l length:4 atIndex:3];
            dispatch(e,MTLSizeMake(divUp(d.w,128),d.h,1),136);
            e=kernel(cmd,detect,{dog,points,counter});
            [e setBytes:&p length:sizeof(p) atIndex:3];
            [e setBytes:&l length:4 atIndex:4];
            dispatch(e,MTLSizeMake(5*divUp(d.w,30),divUp(d.h,8),1),32);
        }
        e=kernel(cmd,orientation,{pyr,points,counter});
        [e setBytes:&p length:sizeof(p) atIndex:3];
        dispatch(e,MTLSizeMake(kLimit,1,1),128);
        finish(cmd);
        uint32_t count=*static_cast<const uint32_t*>(counter.contents);
        require(count<=kLimit,"SIFT detector exceeded 32768 points");
        auto all=static_cast<const Feature*>(points.contents);
        candidates.clear();
        for(uint32_t i=0;i<count;i++){
            auto f=all[i];
            candidates.push_back(f);
            if(f.secondary>=0){
                f.angle=f.secondary;
                f.order|=0x80000000u;
                candidates.push_back(f);
            }
        }
        require(candidates.size()<=kLimit,"SIFT orientation expansion exceeded 32768 points");
        int n=std::min(limit,int(candidates.size()));
        memset(desc,0,limit*128);memset(xy,0,limit*2*sizeof(float));
        if(metadata)memset(metadata,0,limit*4*sizeof(float));
        if(!n)return 0;
        // CUDA radix sort is stable over the order of GPU atomic appends.
        // Use a deterministic level/position tie-break on Apple instead.
        std::partial_sort(candidates.begin(),candidates.begin()+n,candidates.end(),
            [](const Feature& a,const Feature& b) {
                if(a.score!=b.score)return a.score>b.score;
                if(a.level!=b.level)return a.level>b.level;
                return a.order<b.order;
            });
        memcpy(chosen.contents,candidates.data(),n*sizeof(Feature));
        cmd=command();
        e=kernel(cmd,descriptor,{pyr,chosen,output});
        [e setBytes:&p length:sizeof(p) atIndex:3];
        dispatch(e,MTLSizeMake(n,1,1),128);
        finish(cmd);
        memcpy(desc,output.contents,n*128);
        for(int i=0;i<n;i++) {
            auto& f=candidates[i];
            float subsample=float(1<<f.level);
            xy[i*2]=f.x*subsample+.5f;
            xy[i*2+1]=f.y*subsample+.5f;
            if(metadata){
                metadata[i*4]=f.scale; metadata[i*4+1]=f.angle;
                metadata[i*4+2]=f.level; metadata[i*4+3]=f.score;
            }
        }
        return n;
    }
};
}

using namespace instantmap;
extern "C" {
int im_detector(const char *folder,int w,int h,int k,float threshold,Detector **out) {
    return protect([&]{*out=new Detector(folder,w,h,k,threshold);});
}
int im_extract(Detector *det,const uint8_t *rgb,float *xy,uint8_t *desc,float *metadata,int *n) {
    return protect([&]{*n=det->extract(rgb,xy,desc,metadata);});
}
void im_free_detector(Detector *det) {@autoreleasepool {delete det;}}
}
