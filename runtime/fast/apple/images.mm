// Shared mapping and 1x/2x/4x targets for the offline photo handoff.
// The FP64 map and two small sets of filter taps are built once per scene.
#include "backend.hpp"

namespace instantmap {
struct Image {uint32_t w,h,ow,oh,taps;};
struct ImageBank : Device {
    Pipeline warp,reduce;
    Buffer map,normalized,src,full;
    Buffer level[2],table[2];
    Image dims[2];
    int w,h,capacity;
    size_t bytes;

    static void filters(float *tab,int w,int h,int ow,int oh,int taps) {
        int stride=ow+oh;
        for(int k=0;k<stride;++k) {
            int input=k<ow?w:h, output=k<ow?ow:oh;
            float x=(k<ow?k:k-ow)+.5f,ratio=float(input)/output,inv=1.f/ratio;
            int first=std::max(0,int(std::fma(ratio,x,-ratio)+.5f));
            int end=std::min(input,int(std::fma(ratio,x,ratio)+.5f));
            float offset=std::fma(-ratio,x,float(first)),sum=0;
            tab[k]=float(first);
            for(int j=0;j<taps;j++){
                float d=fabsf((j+offset+.5f)*inv);
                float value=first+j<end?std::max(0.f,1.f-d):0.f;
                tab[k+(j+1)*stride]=value;
                sum+=value;
            }
            for(int j=0;j<taps;j++)tab[k+(j+1)*stride]/=sum;
        }
    }

    ImageBank(const char *dir,int xsize,int ysize,int cap,const double *K,double focal,bool stream=false):
      Device(dir),w(xsize),h(ysize),capacity(cap) {
        require(w>=8 && h>=8 && w<=32767 && h<=32767 && cap>0 && cap<=32 &&
                int64_t(w)*h*cap<=1<<26,"Invalid image dimensions or batch size");
        require(focal>0. && std::isfinite(focal) && K && K[0]>0.,"Invalid focal length");
        for(int i=0;i<4;i++)require(std::isfinite(K[i]),"Nonfinite calibration");
        auto lib=compile("images.metal");
        warp=pipeline(lib,"rectify");
        if(!stream)reduce=pipeline(lib,"pyramid");
        bytes=size_t(w)*h*3;
        src=buffer(bytes*cap);
        full=buffer(bytes*cap);
        map=buffer(size_t(w)*h*8);
        auto *out=static_cast<uint32_t*>(map.contents);
        auto coord=[](double p,int size){
            return int(std::nearbyint(std::clamp(p*32.,0.,(size-1)*32.)));
        };
        for(int y=0;y<h;y++) for(int x=0;x<w;x++){
            double a=(x-(w-1)*.5)/focal,b=(y-(h-1)*.5)/focal;
            double s=1.+K[3]*(a*a+b*b);
            int qx=coord(K[0]*(a*s)+(K[1]-.5),w),qy=coord(K[0]*(b*s)+(K[2]-.5),h);
            int ix=std::min(qx>>5,w-2),iy=std::min(qy>>5,h-2);
            *out++=iy*w+ix;
            *out++=((qy-iy*32)<<6)|(qx-ix*32);
        }
        if(stream) {
            dims[0]={uint32_t(w),uint32_t(h),uint32_t(w),uint32_t(h),0};
            return;
        }
        normalized=buffer(256*sizeof(float));
        for(int j=0;j<256;++j)static_cast<float*>(normalized.contents)[j]=float(j)/255.f;
        for(int i=0;i<2;i++){
            int scale=i?4:2;
            // Match Python round() for output allocation even when an
            // embedding process has changed the FP rounding environment.
            auto size=[scale](int n) -> uint32_t {
                int q=n/scale,twice=2*(n%scale);
                return q+(twice>scale || (twice==scale && (q&1)));
            };
            uint32_t u=size(w),v=size(h);
            require(2u*w<=9*u && 2u*h<=9*v,"Image too small for training pyramid");
            uint32_t taps=(4u*w<=9*u && 4u*h<=9*v)?5:9;
            dims[i]={uint32_t(w),uint32_t(h),u,v,taps};
            table[i]=buffer((taps+1)*(u+v)*sizeof(float));
            filters(static_cast<float*>(table[i].contents),w,h,u,v,taps);
            level[i]=buffer(size_t(u)*v*3*cap);
        }
    }

    void convert(const uint8_t *rgb,int n,uint8_t *one,uint8_t *two,uint8_t *four) {
        require(n>0 && n<=capacity && rgb && one && (!reduce || (two && four)),"Invalid RGB stack");
        memcpy(src.contents,rgb,n*bytes);
        auto cmd=command();
        auto e=kernel(cmd,warp,{src,map,full});
        [e setBytes:&dims[0] length:sizeof(Image) atIndex:3];
        dispatch(e,MTLSizeMake(divUp(w*h,128),n,1),128);
        for(int i=0;reduce && i<2;i++){
            e=kernel(cmd,reduce,{full,table[i],normalized,level[i]});
            [e setBytes:&dims[i] length:sizeof(Image) atIndex:4];
            dispatch(e,MTLSizeMake(divUp(dims[i].ow*dims[i].oh,128),n*3,1),128);
        }
        finish(cmd);
        memcpy(one,full.contents,n*bytes);
        if(!reduce)return;
        memcpy(two,level[0].contents,size_t(n)*3*dims[0].ow*dims[0].oh);
        memcpy(four,level[1].contents,size_t(n)*3*dims[1].ow*dims[1].oh);
    }
};
}
using namespace instantmap;
extern "C" {
int im_image_bank(const char *folder,int w,int h,int cap,const double *K,double f,ImageBank **out) {
    return protect([&]{*out=new ImageBank(folder,w,h,cap,K,f);});
}
int im_live_bank(const char *folder,int w,int h,int cap,const double *K,double f,ImageBank **out) {
    return protect([&]{*out=new ImageBank(folder,w,h,cap,K,f,true);});
}
int im_convert(ImageBank *bank,const uint8_t *src,int n,uint8_t *one,uint8_t *two,uint8_t *four) {
    return protect([&]{bank->convert(src,n,one,two,four);});
}
void im_free_images(ImageBank *bank) {@autoreleasepool {delete bank;}}
}
