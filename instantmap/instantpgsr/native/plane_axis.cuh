#pragma once
#include "rasterizer/projection.cuh"

namespace pgsr {
__device__ inline int shortest(vec3 s) {
    return s.x <= s.y && s.x <= s.z ? 0 : (s.y <= s.z ? 1 : 2);
}
__device__ inline vec3 axis(const mat3& R, int k) {
    return {R[0][k], R[1][k], R[2][k]};
}
__device__ inline vec3 cameraVector(vec3 n, const float* v) {
    return {v[0]*n.x+v[4]*n.y+v[8]*n.z,
            v[1]*n.x+v[5]*n.y+v[9]*n.z,
            v[2]*n.x+v[6]*n.y+v[10]*n.z};
}
__device__ inline float4 plane(const float3 p, const vec3 nw, const float* v) {
    const float3 c=transformPoint4x3(p,v);
    vec3 n=cameraVector(nw,v);
    float d=-(n.x*c.x+n.y*c.y+n.z*c.z);
    if (d<0) n=n*(-1.f);
    return {n.x,n.y,n.z,fabsf(d)};
}
// The shortest-axis index and facing sign are piecewise constant. Derivatives
// flow through both d=-n.p and n=R_view R(q)e_k. q is normalized by InstantGS.
__device__ inline void planeStep(int i, const float3 p, vec3 scale, const mat3& R, vec4 q, float inv,
    bool clamped, const float* v, const AdamStep& step, float3& gp, vec3& gs, vec4& gq) {
    const int k=shortest(scale);
    gs[k]+=step.pg_flat*scale[k];
    if (!step.pg_buffer) return;
    const float4 g=reinterpret_cast<const float4*>(step.pg_buffer)[i];
    if (g.x==0 && g.y==0 && g.z==0 && g.w==0) return;
    const float3 c=transformPoint4x3(p,v);
    const vec3 world=axis(R,k);
    const vec3 cam=cameraVector(world,v);
    const float sign=(cam.x*c.x+cam.y*c.y+cam.z*c.z)>0 ? -1.f : 1.f;
    gp.x-=sign*g.w*world.x; gp.y-=sign*g.w*world.y; gp.z-=sign*g.w*world.z;
    const float3 gn=transformVec4x3Transpose({g.x-g.w*c.x,g.y-g.w*c.y,g.z-g.w*c.z},v);
    mat3 gr(0.f);
    gr[k]=vec3(gn.x,gn.y,gn.z)*sign;
    const vec4 dq=quatToRotationBackward(q,gr);
    gq-= (q*(clamped?0.f:dot(q,dq))-dq)*inv;
}
}
