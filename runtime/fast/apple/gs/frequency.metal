// Frequency-based refinement, statistics_kernels.cu: one Gaussian owner,
// the same Gaussian draws and 3x3x3 probe grid, no atomic stats reduction.
inline float2 sampleMap(device const half *maps, device const float4 *dl, float2 xy, constant Params &p,
                        bool withGrad) {
    int2 at = int2(floor(xy));
    float2 frac = xy - float2(at);
    float f = 0.f, g = 0.f;
    // Match the scaled half gradients consumed by both CUDA probes and raster backward.
    uint scale = 1u << (max(8u, 31u - clz(p.w * p.h)) - 8u);
    for (int y = 0; y < 2; y++)
        for (int x = 0; x < 2; x++) {
            int2 pix = at + int2(x, y);
            if (uint(pix.x) >= p.w || uint(pix.y) >= p.h) continue;
            float w = (x ? frac.x : 1 - frac.x) * (y ? frac.y : 1 - frac.y);
            uint k = pix.y * p.w + pix.x;
            f += w * float(maps[k]);
            if (withGrad) {
                float3 grad = abs(float3(half3(dl[k].xyz * float(scale))));
                g += w * grad.x;
                g += w * grad.y;
                g += w * grad.z;
            }
        }
    return float2(f + 1.e-5f, g * (float(p.w * p.h) / 3.f / float(scale)));
}
inline float3 projectedAxisLengthSq(float2 ratio, float iz, float2 focal, float2 limit,
                                    float3 sx, float3 sy, float3 sz) {
    float2 diag = focal * iz, off = -diag * clamp(ratio, -limit, limit);
    float3 x = diag.x * sx + off.x * sz, y = diag.y * sy + off.y * sz;
    return x * x + y * y + 1.e-8f;
}
kernel void frequency(device const Gaussian *gs [[buffer(0)]], device const Splat *sp [[buffer(1)]],
#ifdef IM_PACKED_STATE
                      device const Piece *parts [[buffer(2)]], device const uint *base [[buffer(8)]],
                      device const uchar *written [[buffer(9)]],
#else
                      device Grad *grads [[buffer(2)]],
#endif
                      device Stats *stats [[buffer(3)]],
                      device Probe *probe [[buffer(4)]], device const half *maps [[buffer(5)]],
                      device const float4 *dl [[buffer(6)]], constant Params &p [[buffer(7)]],
                      uint id [[thread_position_in_grid]]) {
    if (id >= p.n || sigmoid(gs[id].pos.w) <= .4f) return;
    for (uint v = 0; v < p.b; v++) {
        uint i = v * p.n + id;
#ifdef IM_PACKED_STATE
        uint bits = base[p.n * p.b + i];
        if (!bits) continue;
        Piece piece = tileSum(bits, base, written, parts, i);
        if (piece.c.w == 0) continue;
        float2 g = piece.a.xy;
#else
        if (!sp[i].valid || readGrad(grads[i], 11) == 0) continue;
        float2 g = float2(readGrad(grads[i], 0), readGrad(grads[i], 1));
#endif
        constexpr float cutoff = 2.e-5f;
        if (!(dot(g, g) > cutoff * cutoff)) continue;
        constant View &c = p.views[v];
        float3 X = gs[id].pos.xyz;
        float3 s = exp(gs[id].logs.xyz);
        float3x3 R = rotation(normQuat(gs[id].quat));
        float3 t = camera(X, c);
        float iz = 1.f / t.z;
        float2 xy = sp[i].xy;
        float3 u = s * (jac0(t.xy * iz, iz, c, p) * R), b = s * (jac1(t.xy * iz, iz, c, p) * R);
        float L11 = sqrt(dot(u, u) + .1f), L21 = dot(b, u) / L11,
              L22 = sqrt(max(1.e-6f, dot(b, b) + .1f - L21 * L21));
        uint seed = p.step * 8u + v;
        float U1 = 1 - unitHash(pcgHash(id ^ pcgHash(seed)));
        float U2 = unitHash(pcgHash(id ^ pcgHash(seed ^ 0x9e3779b9u ^ pcgHash(0u))));
        float2 noise = sqrt(-2.f * log(U1)) * float2(cos(6.2831853f * U2), sin(6.2831853f * U2));
        float2 sample = xy + float2(L11 * noise.x, L21 * noise.x + L22 * noise.y);
        device const half *fm = maps + v * p.w * p.h;
        device const float4 *loss = dl + v * p.w * p.h;
        float rate = sampleMap(fm, loss, sample, p, false).x;
        // Reuse the projected center and camera-space axes across the 27 probes.
        float2 size = float2(p.w, p.h), center = .5f * (size - 1.f);
        float2 tanFov = .5f * size / float2(p.fx, p.fy), limit = 1.3f * tanFov;
        float2 focal = .5f * size / tanFov, invF = 1.f / focal;
        float3 sx = (c.x.xyz * R) * s, sy = (c.y.xyz * R) * s, sz = (c.z.xyz * R) * s;
        float depth = sp[i].z;
        float3 origin = float3((xy - center) * (depth * invF), depth);
        float3 eta = sqrt(projectedAxisLengthSq((xy - center) * invF, 1.f / depth, focal, limit, sx, sy, sz)) * rate;
        float m = max(eta.x, max(eta.y, eta.z));
        stats[id].seen++;
        if (m > .75f)
            stats[id].high++;
        else if (m <= .1f)
            stats[id].low++;
        uint3 levels = uint3(min(ceil(sqrt(max(eta, 1.f))), 65535.f));
        for (uint j = 0; j < 3; j++)
            stats[id].k[j] = max(stats[id].k[j], levels[j]);
        for (int j = 0; j < 27; j++) {
            float3 offset = float3(j / 9 - 1, (j / 3) % 3 - 1, j % 3 - 1);
            float3 tv = origin + float3(dot(sx, offset), dot(sy, offset), dot(sz, offset));
            if (!(tv.z > .2f)) continue;
            float inv = 1.f / tv.z;
            float2 ratio = tv.xy * inv, spx = focal * ratio + center;
            if (any(spx < 0.f) || any(spx >= size)) continue;
            float2 sampleStats = sampleMap(fm, loss, spx, p, true);
            float3 a2 = projectedAxisLengthSq(ratio, inv, focal, limit, sx, sy, sz);
            bool high = sampleStats.x * sqrt(max(a2.x, max(a2.y, a2.z))) > .75f;
            probe[id].counts[j] += high ? 65537u : 1u;
            probe[id].loss[j] += sampleStats.y;
        }
    }
}
