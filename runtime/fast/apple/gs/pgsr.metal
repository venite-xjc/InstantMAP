// InstantMAP deacf148 InstantPGSR V2. Only compiled in the geometry training library.
// Keep plane distances in units of the scene extent during optimization.
struct PlaneParams {
    int selected;
    uint enabled;
    float invExtent, normal, distortion, flatten;
};
struct PlaneGrad {
    atomic_float v[4];
};
inline uint shortestAxis(float3 s) {
    return s.x <= s.y && s.x <= s.z ? 0 : (s.y <= s.z ? 1 : 2);
}
inline float3 pgRay(uint x, uint y, constant Params &p) {
    return float3((float2(x,y) + .5f - .5f*float2(p.w,p.h)) * (1.f/float2(p.fx,p.fy)),1.f);
}
inline uint pgView(uint slot, constant PlaneParams &pg) {
    return pg.selected < 0 ? slot : uint(pg.selected);
}
inline uint pgCount(constant Params &p, constant PlaneParams &pg) {
    return pg.selected < 0 ? p.b : 1u;
}
inline bool pgActive(uint view, constant PlaneParams &pg) {
    return pg.selected < 0 || uint(pg.selected) == view;
}
inline uint pgLocal(uint i, uint stride, constant PlaneParams &pg) {
    return pg.selected < 0 ? i : i % stride;
}

kernel void trainingPlanes(device const Gaussian *gaussians [[buffer(0)]],
                           device const Splat *projected [[buffer(1)]],
                           device float4 *attributes [[buffer(2)]],
                           device float4 *grad [[buffer(3)]],
                           constant Params &p [[buffer(4)]], constant PlaneParams &pg [[buffer(9)]],
                           uint k [[thread_position_in_grid]]) {
    if (k >= pgCount(p,pg)*p.n) return;
    uint id = k % p.n, v = pgView(k/p.n,pg);
    grad[k] = 0.f;
    if (!projected[v*p.n+id].valid) return;
    device const Gaussian &g = gaussians[id];
    constant View &c = p.views[v];
    float3 axis = rotation(normQuat(g.quat))[shortestAxis(g.logs.xyz)];
    float3 n = float3(dot(c.x.xyz,axis),dot(c.y.xyz,axis),dot(c.z.xyz,axis));
    float d = -dot(n,camera(g.pos.xyz,c));
    attributes[k] = float4(d < 0.f ? -n : n, abs(d)*pg.invExtent);
}

// The RGB image is NCHW uint8. Use the maximum of the two channel-summed
// central differences, normalized by the extrema of each complete image.
inline int pgEdge(device const uchar *gt, uint i, uint stride, uint w) {
    int gx = 0, gy = 0;
    for (uint c=0; c<3; ++c, i+=stride) {
        gx += abs(int(gt[i+1])-int(gt[i-1]));
        gy += abs(int(gt[i+w])-int(gt[i-w]));
    }
    return max(gx,gy);
}
kernel void setupPlaneLoss(device const uchar *targets [[buffer(0)]],
                           device atomic_int *edges [[buffer(1)]],
                           device float *gz [[buffer(2)]],
                           device float4 *residual [[buffer(3)]],
                           constant Params &p [[buffer(4)]], constant PlaneParams &pg [[buffer(9)]],
                           uint2 tid [[thread_position_in_grid]], uint lane [[thread_index_in_simdgroup]]) {
    uint i = tid.x, s = tid.y, wh = p.w*p.h;
    uint x = i % p.w, y = i / p.w;
    bool inner = x > 0 && x+1 < p.w && y > 0 && y+1 < p.h;
    if (i < wh) {
        gz[s*wh+i] = 0;
        residual[s*wh+i] = 0;
    }
    int e = inner ? pgEdge(targets+pgView(s,pg)*3*wh,i,wh,p.w) : 0;
    int lo = simd_max(inner ? 765-e : 0), hi = simd_max(e);
    if (!lane) {
        atomic_fetch_max_explicit(edges+2*s,lo,memory_order_relaxed);
        atomic_fetch_max_explicit(edges+2*s+1,hi,memory_order_relaxed);
    }
}

// Backpropagate the normal L1 term along both paths. Alpha and edge
// weights are detached. Camera Z is D/(-dot(N, ray)), never mean Z.
kernel void normalLoss(device const uchar *targets [[buffer(0)]],
                       device const int *edges [[buffer(1)]],
                       device const float4 *nd [[buffer(2)]],
                       device const float *depth [[buffer(3)]],
                       device const float4 *rgb [[buffer(4)]],
                       device atomic_float *gz [[buffer(5)]],
                       device float4 *residual [[buffer(6)]],
                       constant Params &p [[buffer(7)]], constant PlaneParams &pg [[buffer(9)]],
                       uint i [[thread_position_in_grid]]) {
    uint w = p.w, wh = w*p.h, s = i/wh, x = i%w, y = (i%wh)/w;
    if (s>=pgCount(p,pg) || x==0 || x+1>=w || y==0 || y+1>=p.h) return;
    uint v = pgView(s,pg);
    float a = 1.f - rgb[v*wh+i%wh].w;
    uint l=i-1, r=i+1, u=i-w, b=i+w;
    if (!(a>.1f && depth[i]>0 && depth[l]>0 && depth[r]>0 && depth[u]>0 && depth[b]>0)) return;
    float3 rl=pgRay(x-1,y,p), rr=pgRay(x+1,y,p), ru=pgRay(x,y-1,p), rb=pgRay(x,y+1,p);
    float3 X = rr*depth[r]-rl*depth[l], Y = ru*depth[u]-rb*depth[b];
    float3 c = cross(X,Y);
    float len2 = dot(c,c);
    if (!(len2>1.e-22f && isfinite(len2))) return;
    float inv = rsqrt(len2);
    float3 n = c*inv;
    int lo = 765-edges[2*s], hi=edges[2*s+1];
    int e = pgEdge(targets+v*3*wh,i%wh,wh,w);
    float gate = 1.f - float(e-lo)/float(max(1,hi-lo));
    float3 gn = sign(nd[i].xyz-a*n)*(pg.normal*gate*gate);
    residual[i] = float4(gn,0.f);
    float3 gc = (gn-n*dot(n,gn))*(-a*inv);
    float3 gx = cross(Y,gc), gy = cross(gc,X);
    atomic_fetch_add_explicit(gz+r, dot(gx,rr), memory_order_relaxed);
    atomic_fetch_add_explicit(gz+l,-dot(gx,rl), memory_order_relaxed);
    atomic_fetch_add_explicit(gz+u, dot(gy,ru), memory_order_relaxed);
    atomic_fetch_add_explicit(gz+b,-dot(gy,rb), memory_order_relaxed);
}

kernel void packPlaneLoss(device const float4 *nd [[buffer(0)]],
                          device const float *depth [[buffer(1)]],
                          device const float *gz [[buffer(2)]],
                          device const float4 *residual [[buffer(3)]],
                          device half4 *adj [[buffer(4)]],
                          constant Params &p [[buffer(5)]], constant PlaneParams &pg [[buffer(9)]],
                          uint i [[thread_position_in_grid]]) {
    uint wh=p.w*p.h;
    if (i>=pgCount(p,pg)*wh) return;
    float3 r=pgRay(i%p.w,(i%wh)/p.w,p);
    float z=depth[i];
    float gd=z>0.f ? gz[i]/(-dot(nd[i].xyz,r)) : 0.f;
    float4 g=float4(residual[i].xyz+gd*z*r,gd);
    float m=max(max(abs(g.x),abs(g.y)),max(abs(g.z),abs(g.w)));
    adj[i] = isfinite(m) && isfinite(g.x+g.y+g.z+g.w) ? half4(g/max(m,1.f)) : half4(0);
}
