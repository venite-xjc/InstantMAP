// Apple implementation of InstantGS e2a14b9, rasterizer/projection.cuh,
// tile_walk.cuh and forward.cu. All splats use the InstantMAP compact box.
#include <metal_stdlib>
using namespace metal;
// Offline quantized training only. FP8 moments and integer SH times
// a power of two have at most eight significant bits. Preserve those
// bits and the entire exponent. All arithmetic still uses float.
#ifdef IM_PACKED_STATE
typedef ushort State;
typedef ushort4 State4;
inline float loadState(State v) { return as_type<float>(uint(v) << 16); }
inline float4 loadState(State4 v) { return as_type<float4>(uint4(v) << 16); }
inline State storeState(float v) { return ushort(as_type<uint>(v) >> 16); }
inline State4 storeState(float4 v) { return ushort4(as_type<uint4>(v) >> 16); }
#else
typedef float State;
typedef float4 State4;
inline float loadState(float v) { return v; }
inline float4 loadState(float4 v) { return v; }
inline float storeState(float v) { return v; }
inline float4 storeState(float4 v) { return v; }
#endif
struct Gaussian {
    float4 pos; // xyz, logit
    float4 logs;
    float4 quat; // wxyz
#ifdef IM_PACKED_STATE
    float4 dc;
    ushort sh[45];
#else
    packed_float3 sh[16];
#endif
};
struct Moment {
    State m[11], r[11]; // xyz, opacity, scale, rotation
    State4 rgb[16];     // RGB m1 and shared RMS
    float4 ema;
};
inline float3 loadSH(device const Gaussian &g, uint j) {
#ifdef IM_PACKED_STATE
    if (!j) return g.dc.xyz;
    uint i = 3 * (j - 1);
    return float3(loadState(g.sh[i]), loadState(g.sh[i + 1]), loadState(g.sh[i + 2]));
#else
    return float3(g.sh[j]);
#endif
}
inline void storeSH(device Gaussian &g, uint j, float3 value) {
#ifdef IM_PACKED_STATE
    if (!j) g.dc.xyz = value;
    else for (uint k = 0; k < 3; k++) g.sh[3 * (j - 1) + k] = storeState(value[k]);
#else
    g.sh[j] = packed_float3(value);
#endif
}
struct Stats {
    float grad, absGrad;
    uint count, ever, seen, high, low, start, k[3];
};
struct Probe {
    uint counts[27];
    float loss[27];
};
struct View {
    float4 x, y, z, center;
};
struct Params {
    uint n, w, h, b, tw, th, degree, step;
    float fx, fy, compact, lr;
    float slr, rlr, entropy, reg;
    float invBias1, invBias2, extent, ema;
    uint freq, record, quantized, train;
    View views[4];
};
struct Splat {
    float2 xy;
    half4 Q;     // +0.5 log2(e) * inverse covariance, opacity
    half4 color; // linear RGB, log2 opacity
    float z;
    uint valid;
};
struct Grad {
    atomic_float v[12]; // xy, abs xy, qxx qxy qyy, opacity, rgb, maxT
};
inline float3x3 rotation(float4 q) {
    float w = q.x, x = q.y, y = q.z, z = q.w;
    return float3x3(float3(1 - 2 * (y * y + z * z), 2 * (x * y + w * z), 2 * (x * z - w * y)),
                    float3(2 * (x * y - w * z), 1 - 2 * (x * x + z * z), 2 * (y * z + w * x)),
                    float3(2 * (x * z + w * y), 2 * (y * z - w * x), 1 - 2 * (x * x + y * y)));
}
inline float3 camera(float3 x, constant View &c) {
    float4 v = float4(x, 1.f);
    return float3(dot(c.x, v), dot(c.y, v), dot(c.z, v));
}
inline float sigmoid(float x) { return 1.f / (1.f + exp(-x)); }
inline float4 normQuat(float4 q) { return q * rsqrt(max(dot(q, q), 1.e-20f)); }
// Real SH and analytic Cartesian derivatives. Coefficients in upstream PLY order.
inline float4 basis(uint j, float3 v) {
    float x = v.x, y = v.y, z = v.z, X = x * x, Y = y * y, Z = z * z;
    switch (j) {
    case 0:
        return float4(.282094791774f, 0, 0, 0);
    case 1:
        return -.488602511903f * float4(y, 0, 1, 0);
    case 2:
        return .488602511903f * float4(z, 0, 0, 1);
    case 3:
        return -.488602511903f * float4(x, 1, 0, 0);
    case 4:
        return 1.092548430592f * float4(x * y, y, x, 0);
    case 5:
        return -1.092548430592f * float4(y * z, 0, z, y);
    case 6:
        return .315391565253f * float4(2 * Z - X - Y, -2 * x, -2 * y, 4 * z);
    case 7:
        return -1.092548430592f * float4(x * z, z, 0, x);
    case 8:
        return .546274215296f * float4(X - Y, 2 * x, -2 * y, 0);
    case 9:
        return -.590043589927f * float4(y * (3 * X - Y), 6 * x * y, 3 * (X - Y), 0);
    case 10:
        return 2.890611442641f * float4(x * y * z, y * z, x * z, x * y);
    case 11:
        return -.457045799464f * float4(y * (4 * Z - X - Y), -2 * x * y, 4 * Z - X - 3 * Y, 8 * y * z);
    case 12:
        return .373176332590f *
               float4(z * (2 * Z - 3 * X - 3 * Y), -6 * x * z, -6 * y * z, 6 * Z - 3 * X - 3 * Y);
    case 13:
        return -.457045799464f * float4(x * (4 * Z - X - Y), 4 * Z - 3 * X - Y, -2 * x * y, 8 * x * z);
    case 14:
        return 1.445305721320f * float4(z * (X - Y), 2 * x * z, -2 * y * z, X - Y);
    default:
        return -.590043589927f * float4(x * (X - 3 * Y), 3 * (X - Y), -6 * x * y, 0);
    }
}
inline float3 jac0(float2 r, float iz, constant View &v, constant Params &p) {
    return (v.x.xyz - v.z.xyz * clamp(r.x, -.65f * p.w / p.fx, .65f * p.w / p.fx)) * (p.fx * iz);
}
inline float3 jac1(float2 r, float iz, constant View &v, constant Params &p) {
    return (v.y.xyz - v.z.xyz * clamp(r.y, -.65f * p.h / p.fy, .65f * p.h / p.fy)) * (p.fy * iz);
}
inline uint tiles(constant Params &p) { return p.tw * p.th; }
// Test whether an ellipse intersects a 16x8 tile using the constrained
// minimum of the quadratic along its four edges. No circular bound.
inline bool intersects(float2 lo, float2 hi, float3 q, float t) {
    if (all(lo <= 0.f) && all(hi >= 0.f)) return true;
    float2 x = float2(lo.x, hi.x), y = clamp(-q.y * x / q.z, lo.y, hi.y);
    float2 a = x * (q.x * x + 2 * q.y * y) + q.z * y * y;
    y = float2(lo.y, hi.y);
    x = clamp(-q.y * y / q.x, lo.x, hi.x);
    float2 b = x * (q.x * x + 2 * q.y * y) + q.z * y * y;
    return min(min(a.x, a.y), min(b.x, b.y)) <= t;
}
// tile_walk.cuh::encodePackedSortDepth, without the payload bit shifts.
// The high bits are reserved for the tile id across the entire batch.
inline uint depthKey(float z, constant Params &p) {
    uint levels = 1u << clz(tiles(p) * p.b);
    float q = fast::divide(z, z + p.extent);
    return min(uint(q * float(levels)), levels - 1);
}
// In packed training, sort [depth, Gaussian id, ordinal] as two uints.
// depthKey already leaves enough bits for an ordinal within the tiled
// batch. A Gaussian occurs at most once in each tile, so the ordinal
// cannot change depth ties. The 32-bit id may span both words.
inline uint gaussianId(uint2 key, constant Params &p) {
#ifdef IM_PACKED_STATE
    uint bits = clz(tiles(p) * p.b);
    return (key.x << bits) | (key.y >> (32u - bits));
#else
    return key.y;
#endif
}
template <bool emit>
inline uint walk(float2 xy, half4 Q, float z, uint k, constant Params &p, device atomic_uint *counts,
                 device uint2 *keys) {
    float3 q = float3(Q.xyz);
    float det = q.x * q.z - q.y * q.y;
    float full = log2(float(Q.w) * 256.f), t = full * p.compact;
    if (!(det > 0 && t >= 0 && q.x > 0)) return false;
    float2 radius = sqrt(q.zx * (t / det));
    float2 tile = float2(16, 8);
    float2 a = clamp((xy - radius) / tile, 0.f, float2(p.tw, p.th));
    float2 b = clamp((xy + radius) / tile + 1.f, 0.f, float2(p.tw, p.th));
    if (any(b < 1.f) || any(a >= b)) return false;
    uint2 low = uint2(a), high = uint2(b);
    if (any(low >= high)) return false;
    float cut = full + .0625f + (8 * q.x * q.z / det * full + 256 * q.x + 64 * q.z) / 262144.f;
    float2 bound = sqrt(q.zx * (cut / det));
    int2 ll = int2(ceil(xy - bound)), hh = int2(floor(xy + bound));
    uint base = (k / p.n) * tiles(p);
    uint key = emit ? depthKey(z, p) : 0u;
    // valid uses the low four bits for activity and SH clamp flags.
    // Count only emitted entries, even if a wider ellipse passed culling.
    uint mask = 0, members = 0;
#ifdef IM_PACKED_STATE
    // Let active lanes walk large rectangles in row order. The prefix
    // within each strip is the same ordinal as the serial loop below.
    if (tiles(p)*p.b > 2048u) {
        uint width = high.x-low.x, area = width*(high.y-low.y);
        bool wide = area > 64u;
        uint pending = uint(simd_vote::vote_t(simd_ballot(wide)));
        if (pending) {
            uint rank = simd_prefix_exclusive_sum(1u), lanes = simd_sum(1u);
            do {
                ushort owner = ushort(ctz(pending));
                pending &= pending-1u;
                uint size = simd_broadcast(area,owner), pitch = simd_broadcast(width,owner);
                uint2 origin = simd_broadcast(low,owner);
                float2 center = simd_broadcast(xy,owner);
                float3 conic = simd_broadcast(q,owner);
                float gate = simd_broadcast(t,owner);
                int2 mn = simd_broadcast(ll,owner), mx = simd_broadcast(hh,owner);
                uint first = simd_broadcast(base,owner), id = simd_broadcast(k,owner);
                uint depth = simd_broadcast(key,owner), n = 0, accepted = 0;
                for (uint start = 0; start < size; start += lanes) {
                    uint idx = start+rank;
                    uint x = origin.x+idx%pitch, y = origin.y+idx/pitch;
                    float2 lo = float2(x,y)*tile-center;
                    bool hit = idx < size && intersects(lo,lo+tile,conic,gate);
                    accepted |= uint(simd_any(hit));
                    bool write = hit && int(x*16+15)>=mn.x && int(y*8+7)>=mn.y
                                     && int(x*16)<=mx.x && int(y*8)<=mx.y;
                    uint ordinal = n+simd_prefix_exclusive_sum(uint(write));
                    n += simd_sum(uint(write));
                    if (write) {
                        uint pos = atomic_fetch_add_explicit(counts+first+y*p.tw+x,1u,memory_order_relaxed);
                        if (emit) {
                            uint bits = clz(tiles(p)*p.b);
                            keys[pos] = uint2((depth<<(32u-bits))|(id>>bits),(id<<(32u-bits))|ordinal);
                        }
                    }
                }
                if (k == id) { members = n; mask = accepted; }
            } while (pending);
            if (wide) return mask | (members << 4);
        }
    }
#endif
    for (uint y = low.y; y < high.y; y++)
        for (uint x = low.x; x < high.x; x++) {
            float2 lo = float2(x, y) * tile - xy;
            if (!intersects(lo, lo + tile, q, t)) continue;
            mask = 1;
            if (int(x * 16 + 15) < ll.x || int(y * 8 + 7) < ll.y || int(x * 16) > hh.x || int(y * 8) > hh.y)
                continue;
            uint bin = base + y * p.tw + x;
            uint pos = atomic_fetch_add_explicit(counts + bin, 1u, memory_order_relaxed);
#ifdef IM_PACKED_STATE
            if (emit) {
                uint bits = clz(tiles(p) * p.b);
                keys[pos] = uint2((key << (32u - bits)) | (k >> bits), (k << (32u - bits)) | members);
            }
            ++members;
#else
            if (emit) keys[pos] = uint2(key, k);
#endif
        }
    return mask | (members << 4);
}
kernel void project(device const Gaussian *gs [[buffer(0)]], device Splat *out [[buffer(1)]],
                    device atomic_uint *counts [[buffer(2)]], constant Params &p [[buffer(3)]],
#ifdef IM_PACKED_STATE
                    device uint *base [[buffer(4)]],
#endif
                    uint id [[thread_position_in_grid]]) {
    // Scale and rotation are shared across the batch. Camera-dependent
    // covariance, color, culling and tile counts remain per view.
    if (id >= p.n) return;
    device const Gaussian &g = gs[id];
    float3 X = g.pos.xyz;
    float3 s = exp(g.logs.xyz);
    float3x3 R = rotation(normQuat(g.quat));
    float opacity = sigmoid(g.pos.w);
    for (uint v = 0; v < p.b; v++) {
        uint k = v * p.n + id;
#ifdef IM_PACKED_STATE
        // The second plane holds visibility and clamp flags in view order.
        // A valid splat can have zero emitted tiles. Adam still sees it.
        device uint *flags = base + p.n * p.b;
        flags[k] = 0u;
#else
        out[k].valid = 0u;
#endif
        constant View &c = p.views[v];
        float3 t = camera(X, c);
        if (!(t.z > .2f)) continue;
        float iz = 1.f / t.z;
        float2 r = t.xy * iz;
        float2 xy = float2(p.fx, p.fy) * r + .5f * (float2(p.w, p.h) - 1);
        float3 u = s * (jac0(r, iz, c, p) * R), v1 = s * (jac1(r, iz, c, p) * R);
        float a = dot(u, u), b = dot(u, v1), d = dot(v1, v1);
        float det0 = max(1.e-6f, a * d - b * b);
        a += .1f;
        d += .1f;
        float det = a * d - b * b;
        if (!(det > 0.f)) continue;
        half4 Q = half4(half3(float3(d, -b, a) * (.72134752044f / det)), half(opacity * sqrt(det0 / det)));
        uint mask = walk<false>(xy, Q, t.z, k, p, counts, nullptr);
        if (!mask) continue;
#ifdef IM_PACKED_STATE
        // Give each visible splat one contiguous range, in walk order.
        // SIMD allocation order affects only the address of that range.
        uint count = mask >> 4;
        if (count) {
            uint offset = simd_prefix_exclusive_sum(count);
            uint total = simd_sum(count);
            uint first = 0;
            // The unused word between the tile histogram and per-view
            // entropy counts is cleared with the rest of the histogram.
            if (simd_is_first())
                first = atomic_fetch_add_explicit(counts + tiles(p) * p.b, total, memory_order_relaxed);
            base[k] = simd_broadcast_first(first) + offset;
        }
#endif
        float3 dir = normalize(X - c.center.xyz);
        float3 color = float3(.5f);
#pragma unroll
        for (uint i = 0; i < 16; i++) {
            if (i >= (p.degree + 1) * (p.degree + 1)) break;
            color += loadSH(g, i) * basis(i, dir).x;
        }
        mask += (color.x < 0.f ? 2u : 0u) + (color.y < 0.f ? 4u : 0u) + (color.z < 0.f ? 8u : 0u);
#ifdef IM_PACKED_STATE
        flags[k] = mask;
#endif
        out[k] = {xy, Q, half4(half3(max(color, 0.f)), half(log2(min(float(Q.w), 255.f / 256.f)))), t.z,
                  mask};
        if (p.entropy != 0)
            atomic_fetch_add_explicit(counts + tiles(p) * p.b + 1 + v, 1u, memory_order_relaxed);
    }
}
kernel void prefix(device const uint *hist [[buffer(0)]], device uint *starts [[buffer(1)]],
                   device uint *cursor [[buffer(2)]], constant Params &p [[buffer(3)]],
                   uint i [[thread_index_in_threadgroup]], uint lane [[thread_index_in_simdgroup]],
                   uint wave [[simdgroup_index_in_threadgroup]]) {
    threadgroup uint tmp[8];
    uint n = tiles(p) * p.b, total = 0, biggest = 0;
    for (uint j = 0; j < n; j += 256) {
        uint c = (j + i < n) ? hist[j + i] : 0;
        biggest = max(biggest, c);
        uint offset = simd_prefix_exclusive_sum(c), sum = simd_sum(c);
        if (!lane) tmp[wave] = sum;
        threadgroup_barrier(mem_flags::mem_threadgroup);
        uint v = lane < 8 ? tmp[lane] : 0;
        uint prev = simd_prefix_exclusive_sum(v);
        offset += total + simd_broadcast(prev, ushort(wave));
        // Stop at the allocation limit before a 32-bit offset can wrap.
        total = min(total + simd_sum(v), (1u << 26) + 1u);
        if (j + i < n) {
            starts[j + i] = offset;
            cursor[j + i] = offset;
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }
    uint m = simd_max(biggest);
    if (!lane) tmp[wave] = m;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    uint best = simd_max(lane < 8 ? tmp[lane] : 0u);
    if (!i) {
        starts[n] = total;
        starts[n + 1] = best;
    }
}
kernel void emitKeys(device const Splat *s [[buffer(0)]], device atomic_uint *cursor [[buffer(1)]],
                     device uint2 *keys [[buffer(2)]], constant Params &p [[buffer(3)]],
#ifdef IM_PACKED_STATE
                     device const uint *base [[buffer(4)]],
#endif
                     uint k [[thread_position_in_grid]]) {
#ifdef IM_PACKED_STATE
    if (k >= p.n * p.b || !(base[p.n * p.b + k] >> 4)) return;
#else
    if (k >= p.n * p.b || !s[k].valid) return;
#endif
    walk<true>(s[k].xy, s[k].Q, s[k].z, k, p, cursor, keys);
}

#ifdef IM_PACKED_STATE
// The same twelve floats as Grad. Every piece has a single writer. Only the
// hit tiles contribute, and the visibility statistic is a logical OR.
struct Piece { float4 a, b, c; };
inline Piece tileSum(uint mask, device const uint *base, device const uchar *written,
                     device const Piece *parts, uint k) {
    uint count = mask >> 4;
    if (!count) return Piece{};
    uint first = base[k];
    Piece g = written[first] ? parts[first] : Piece{};
    for (uint j = first + 1; j < first + count; ++j) {
        if (written[j]) {
            Piece a = parts[j];
            g.a += a.a;
            g.b += a.b;
            g.c += a.c;
        }
    }
    g.c.w = min(1.f, g.c.w);
    return g;
}
kernel void combineTiles(device const Splat *sp [[buffer(0)]], device const uint *base [[buffer(1)]],
                         device const uchar *written [[buffer(2)]], device const Piece *parts [[buffer(3)]],
                         device Piece *dst [[buffer(4)]], constant Params &p [[buffer(5)]],
                         uint k [[thread_position_in_grid]]) {
    if (k < p.n * p.b) dst[k] = tileSum(base[p.n * p.b + k], base, written, parts, k);
}
#endif
