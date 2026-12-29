#pragma once
#include <cuda_fp16.h>

// Normalized pairwise depth distortion along one ray. For a facing plane
// (n,d), q=-n.r and z=d/q in units of camera extent. Use u=(z-1)/(z+1)
// to bound the contribution of distant splats without dividing by q.
// The three moments sum w*(1,u,u²) with w=T*alpha from the RGB walk.
namespace pgsr {
__device__ __forceinline__ void accumulate(float3& s,float4 a,float2 r,float w) {
    const float q=-(a.x*r.x+a.y*r.y+a.z);
    if(q>0.f && a.w>0.f && q+a.w>=.01f) {
        const float u=__fdividef(a.w-q,a.w+q);
        s.x+=w;
        s.y+=w*u;
        s.z+=w*u*u;
    }
}

// Sum w*(u-mean)^2 = M2-M1²/W. Differentiating the weighted mean cancels.
// Match the precision used in the inner half2 walk for the suffix seed.
__device__ __forceinline__ float center(float3 s) {
    return s.x>0.f ? __fdividef(s.y,s.x) : 0.f;
}
__device__ __forceinline__ float suffix(float3 total,float3 prefix,float mean) {
    float value=(total.z-prefix.z)-mean*(2.f*(total.y-prefix.y)-mean*(total.x-prefix.x));
    return fmaxf(0.f,value);
}

// Evaluate two adjacent pixel rows. The gradients wrt n and d join the
// plane adjoints before reduction. delta also flows through the same reverse
// visibility recurrence as RGB, including occlusion by rejected planes.
__device__ __forceinline__ void distortPair(
    const __half2* a,__half2 center,__half2 rx,__half2 ry,__half2 strength,
    __half2 weight,__half2& delta,__half2* grad) {
    const __half2 zero=__float2half2_rn(0.f), one=__float2half2_rn(1.f);
    const __half2 q=__hneg2(__hfma2(a[0],rx,__hfma2(a[1],ry,a[2])));
    const __half2 d=a[3], den=__hadd2(d,q);
    const unsigned valid=__hgt2_mask(q,zero) & __hgt2_mask(d,zero)
        & __hge2_mask(den,__float2half2_rn(.01f));
    const __half2 inv=h2rcp(__hmax2(den,__float2half2_rn(.01f)));
    const __half2 u=__hmul2(__hsub2(d,q),inv);
    const __half2 diff=__hsub2(u,center);
    __half2 g=__hmul2(strength,diff);
    *reinterpret_cast<unsigned*>(&g)&=valid;
    delta=__hfma2(g,diff,delta);
    const __half2 factor=__hmul2(__hmul2(__hadd2(g,g),weight),inv);
    const __half2 gn=__hmul2(factor,__hadd2(one,u));
    grad[0]=__hfma2(gn,rx,grad[0]);
    grad[1]=__hfma2(gn,ry,grad[1]);
    grad[2]=__hadd2(grad[2],gn);
    grad[3]=__hfma2(factor,__hsub2(one,u),grad[3]);
}
}
