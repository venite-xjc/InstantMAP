// InstantMAP deacf148, instantpgsr/native/plane_axis.cuh and z_planes.cu.
// The CUDA rotation object stores the transpose of our column-major R.
// Its row k is column k of R. The first shortest scale wins ties.
kernel void planeFeatures(device const Gaussian *gs [[buffer(0)]],
                          device const Splat *projected [[buffer(1)]],
                          device float4 *planes [[buffer(2)]],
                          constant Params &p [[buffer(3)]], uint i [[thread_position_in_grid]]) {
    if (i >= p.n || !projected[i].valid) return;
    constant View &v = p.views[0];
    float3 s = gs[i].logs.xyz;
    uint k = s.x <= s.y && s.x <= s.z ? 0 : (s.y <= s.z ? 1 : 2);
    float4 q = gs[i].quat;
    float3 a = rotation(q * rsqrt(max(dot(q,q),1.e-24f)))[k];
    float3 n = float3(dot(v.x.xyz,a),dot(v.y.xyz,a),dot(v.z.xyz,a));
    float d = -dot(n, camera(gs[i].pos.xyz,v));
    planes[i] = float4(d < 0.f ? -n : n, abs(d));
}

// Reuse the original per-tile sorted keys. Plane export uses a separate
// FP32 visibility walk, not the training pass's half-precision RGB weights.
kernel void planeBlend(device const uint *starts [[buffer(0)]],
                       device const uint2 *keys [[buffer(1)]],
                       device const Splat *projected [[buffer(2)]],
                       device const float4 *planes [[buffer(3)]],
                       device float *out [[buffer(4)]],
                       constant Params &p [[buffer(5)]],
                       uint t [[threadgroup_position_in_grid]], uint lane [[thread_index_in_threadgroup]]) {
    uint x = 16 * (t % p.tw) + lane % 16;
    uint y = 8 * (t / p.tw) + lane / 16;
    bool valid = x < p.w && y < p.h;
    float T = valid ? 1.f : 0.f;
    float4 s = 0.f;
    constexpr float stop = 1.f / 8192.f;
    uint end = starts[t+1];
    for (uint base = starts[t]; base < end && simd_any(T >= stop); base += 32) {
        uint count = min(32u,end-base);
        // Four SIMD groups cover the eight pixel rows. Each group needs
        // the same ordered list, including the final partial block.
        uint key = keys[base + min(lane % 32,count-1)].y;
        float2 pos = projected[key].xy;
        half4 geom = projected[key].Q;
        float4 attr = planes[key];
        for (ushort j = 0; j < count; ++j) {
            float2 delta = float2(x,y) - simd_broadcast(pos,j);
            float4 a = float4(simd_broadcast(geom,j));
            float4 h = simd_broadcast(attr,j);
            // Q has the opposite sign to CUDA's packed conic.
            float power = -delta.x * (a.x*delta.x + 2.f*a.y*delta.y) - a.z*delta.y*delta.y;
            float alpha = min(255.f/256.f,a.w) * exp2(min(0.f,power));
            if (T >= stop && alpha >= 1.f/256.f) {
                s = fma(float4(T*alpha),h,s);
                T *= 1.f-alpha;
            }
        }
    }
    if (!valid) return;
    float3 ray = float3((float2(x,y) + .5f - .5f*float2(p.w,p.h)) / float2(p.fx,p.fy),1.f);
    float den = -dot(s.xyz,ray);
    uint i = y*p.w+x, pixels = p.w*p.h;
    // Match RenderState.render_planes: interleaved (Nx,Ny,Nz,D), then A, Z.
    reinterpret_cast<device float4 *>(out)[i] = s;
    out[4*pixels+i] = 1.f-T;
    out[5*pixels+i] = den > 1.e-5f && s.w > 0.f ? s.w/den : 0.f;
}
