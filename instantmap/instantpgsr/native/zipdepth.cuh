#pragma once
#include "common/batch.h"

namespace pgsr {
// Copy only the selected pointers into the loss node. RGB and the splat
// forward/backward kernels do not pay for extra launch arguments or storage.
struct ZipBatch {
    const unsigned short* maps[kMaxBatchViews]{};
    int width=0, height=0;
    float weight=0.f;
    float patch=0.f;
    float local=0.f,plane=0.f,coarse=0.f;
};
#ifdef __CUDACC__
// Scale-symmetric robust loss. z is in units of camera extent. inv is its
// target reciprocal in the SAME units. Alpha and target are stop-gradient.
// s = z * inv, r = 2*(s-1)/(s+1), L = a*sqrt(r*r + 0.02^2).
__device__ __forceinline__ float zipDerivative(float z,float inv,float alpha) {
    if(!(alpha>=.5f && inv>0 && z>1.e-5f))return 0.f;
    float t=1.f/(1.f+z*inv);
    float r=2.f-4.f*t;
    return (4.f*alpha)*inv*t*t*r*rsqrtf(r*r+.0004f);
}

__device__ __forceinline__ float zipSample(const ZipBatch& zip, int cam, int x,int y,int W,int H) {
    float u=fmaxf(0.f,(x+.5f)*float(zip.width)/W-.5f);
    float v=fmaxf(0.f,(y+.5f)*float(zip.height)/H-.5f);
    int x0=min(int(u),zip.width-2),y0=min(int(v),zip.height-2);
    float dx=fminf(1.f,u-x0),dy=fminf(1.f,v-y0);
    const __half* p=reinterpret_cast<const __half*>(zip.maps[cam]) + y0*zip.width+x0;
    float a=__half2float(p[0]), b=__half2float(p[1]);
    float c=__half2float(p[zip.width]),d=__half2float(p[zip.width+1]);
    // Do not interpolate across masked pixels or large depth discontinuities.
    float lo=fminf(fminf(a,b),fminf(c,d)), hi=fmaxf(fmaxf(a,b),fmaxf(c,d));
    if(!(lo>0.f && hi<1.3f*lo))return 0.f;
    float l=a+(b-a)*dx, h=c+(d-c)*dx;
    return l+(h-l)*dy;
}
#endif
}
