// Segment by tile, sort front-to-back. Use the Gaussian id as a stable tie
// break regardless of the order in which the projection kernels emitted it.
inline bool lessKey(uint2 x, uint2 y) { return x.x < y.x || (x.x == y.x && x.y < y.y); }
// At distances below 32, all partners in the bitonic network are
// in the same SIMD group. Keep those keys in registers between exchanges.
inline uint2 exchangeKey(uint2 key, uint i, uint level, uint stride) {
    uint2 other = simd_shuffle_xor(key, ushort(stride));
    bool maximum = bool(i & level) != bool(i & stride);
    return (lessKey(other, key) != maximum) ? other : key;
}
kernel void sortTiles(device const uint *starts [[buffer(0)]], device uint2 *keys [[buffer(1)]],
                      device uint2 *other [[buffer(2)]], uint2 tile [[threadgroup_position_in_grid]],
                      uint lane [[thread_index_in_threadgroup]],
                      uint2 threads [[threads_per_threadgroup]]) {
    uint first = starts[tile.x] + tile.y * 1024, end = starts[tile.x + 1];
    if (first >= end) return;
    // Choose the first destination by the number of remaining merges
    // for this tile. All runs finish in keys, even a trailing singleton.
    uint levels = 32u - clz((end - starts[tile.x] - 1) >> 10);
    device uint2 *result = (levels & 1) ? other : keys;
    if (first + 1 == end) {
        if (!lane && (levels & 1)) result[first] = keys[first];
        return;
    }
    uint n = min(end - first, 1024u);
    uint size = max(32u, 1u << uint(32 - clz(n - 1)));
    threadgroup uint2 scratch[1024];
    for (uint i = lane; i < size; i += threads.x) {
        uint2 key = i < n ? keys[first + i] : uint2(0xffffffffu);
#pragma unroll
        for (uint k = 2; k <= 32; k *= 2)
            for (uint step = k / 2; step; step /= 2)
                key = exchangeKey(key, i, k, step);
        scratch[i] = key;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    for (uint k = 64; k <= size; k *= 2) {
        for (uint step = k / 2; step >= 32; step /= 2) {
            for (uint t = lane; t < size / 2; t += threads.x) {
                uint left = 2 * t - (t & (step - 1)), right = left + step;
                uint2 x = scratch[left], y = scratch[right];
                bool swap = lessKey(y, x) != bool(left & k);
                scratch[left] = swap ? y : x;
                scratch[right] = swap ? x : y;
            }
            threadgroup_barrier(mem_flags::mem_threadgroup);
        }
        for (uint i = lane; i < size; i += threads.x) {
            uint2 key = scratch[i];
#pragma unroll
            for (uint step = 16; step; step /= 2)
                key = exchangeKey(key, i, k, step);
            scratch[i] = key;
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }
    for (uint i = lane; i < n; i += threads.x)
        result[first + i] = scratch[i];
}
// Each key finds its unique rank within the adjoining sorted run.
kernel void mergeTiles(device const uint *starts [[buffer(0)]], device uint2 *keys [[buffer(1)]],
                       device uint2 *temp [[buffer(2)]], constant uint &width [[buffer(3)]],
                       uint2 tile [[threadgroup_position_in_grid]],
                       uint lane [[thread_index_in_threadgroup]]) {
    uint first = starts[tile.x], end = starts[tile.x + 1];
    if (end - first <= width) return;
    uint levels = 32u - clz((end - first - 1) / width);
    device const uint2 *src = (levels & 1) ? temp : keys;
    device uint2 *dst = (levels & 1) ? keys : temp;
    for (uint i = first + lane; i < end; i += 256) {
        uint group = (i - first) / width;
        uint other = first + (group ^ 1u) * width;
        uint lo = other, hi = min(end, lo + width);
        uint2 key = src[i];
        while (lo < hi) {
            uint mid = (lo + hi) / 2;
            if (lessKey(src[mid], key))
                lo = mid + 1;
            else
                hi = mid;
        }
        dst[i - (group & 1u) * width + lo - other] = key;
    }
}
// One 32-lane SIMD group covers a 16x8 tile. Each lane handles four rows
// of one column. Keep the calibration and half scaling of forward.cu.
inline uint2 pixelColumn(uint t, uint lane, constant Params &p) {
    uint tile = t % tiles(p);
    return uint2(16 * (tile % p.tw) + lane % 16, 8 * (tile / p.tw) + 4 * (lane / 16));
}
inline float3 cholesky(float3 q) {
    float a = max(q.x, 5.9604644775390625e-8f);
    float inv = rsqrt(a), w = q.y * inv;
    return float3(a * inv, w, sqrt(max(fma(-w, w, q.z), 0.f)));
}
inline uint slotIndex(uint begin, uint depth, uint lane) {
    return ((begin >> 6) + (depth >> 6) - 1) * 128 + 4 * lane;
}
kernel void draw(device const uint *starts [[buffer(0)]], device const uint2 *keys [[buffer(1)]],
                 device const Splat *splats [[buffer(2)]], device float4 *rgb [[buffer(3)]],
                 device half4 *prefix [[buffer(4)]], device uint *last [[buffer(5)]],
#ifdef IM_PGSR
                 constant PlaneParams &pg [[buffer(9)]], device const float4 *attr [[buffer(10)]],
                 device float4 *nd [[buffer(11)]], device float *z [[buffer(12)]],
                 device half4 *planePrefix [[buffer(13)]], device packed_float3 *moments [[buffer(14)]],
                 device packed_float3 *momentPrefix [[buffer(15)]],
#endif
                 constant Params &p [[buffer(6)]], uint t [[threadgroup_position_in_grid]],
                 uint lane [[thread_index_in_threadgroup]]) {
    uint2 xy = pixelColumn(t, lane, p);
    bool4 valid = (xy.x < p.w) & (uint4(xy.y) + uint4(0,1,2,3) < p.h);
    float2 center = float2(xy - uint2(lane % 16, (lane / 16) * 4)) + float2(8,4);
    half4 lx = half4(half(int(lane % 16) - 8));
    float4 ly = float4(int(lane / 16) * 4 - 4) + float4(0,1,2,3);
    half4 r = 0, g = 0, b = 0, T = select(half4(0),half4(128),valid);
    float4 cr = 0, cg = 0, cb = 0;
    uint4 contributors = 0;
#ifdef IM_PGSR
    bool usePlane = pgActive(t/tiles(p),pg);
    float4 sums[4] = {};
    float3 stats[4] = {};
    float3 ray[4];
    for (uint k=0;k<4;++k) ray[k] = pgRay(xy.x,xy.y+k,p);
#endif
    uint begin = starts[t], length = starts[t + 1] - begin;
    for (uint offset = 0; offset < length; offset += 32) {
        if (offset && (offset & 63u) == 0u) {
            cr += float4(r); cg += float4(g); cb += float4(b);
            r = g = b = half4(0);
            if (p.train) {
                uint slot = slotIndex(begin, offset, lane);
                for (uint k = 0; k < 4; ++k)
                    prefix[slot + k] = half4(half(cr[k]),half(cg[k]),half(cb[k]),T[k]);
#ifdef IM_PGSR
                if (usePlane) for (uint k=0;k<4;++k) {
                    planePrefix[slot+k] = half4(sums[k]);
                    if (pg.distortion>0) momentPrefix[slot+k] = packed_float3(stats[k]);
                }
#endif
            }
        }
        uint count = min(32u, length - offset);
        uint key = gaussianId(keys[begin + offset + min(lane, count - 1)], p);
        Splat s = splats[key];
#ifdef IM_PGSR
        float4 feature = usePlane ? attr[pgLocal(key,p.n,pg)] : float4(0);
#endif
        float3 f = cholesky(float3(s.Q.xyz));
        float2 delta = s.xy - center;
        float2 origin = -.5f * float2(fma(f.x, 2.f * delta.x, f.y * (2.f * delta.y)), f.z * (2.f * delta.y));
        bool4 active = false;
        for (ushort j = 0; j < count; ++j) {
            // The last short chunk tests termination every two contributors.
            if ((j & (uint(j | 15) < count ? 3u : 1u)) == 0u)
#ifdef IM_PACKED_STATE
            {
                active = T > half4(128.h / 8192.h);
                // All 128 pixels are inactive at an original termination
                // check. No later key in this chunk can change T or color.
                if (!simd_any(any(active))) break;
            }
#else
                active = T > half4(128.h / 8192.h);
#endif
            float2 uv = simd_broadcast(origin, j);
            float3 a = simd_broadcast(f, j);
            half4 color = simd_broadcast(s.color, j);
            float4 v = fma(float4(a.z), ly, float4(uv.y));
            half4 peak = half4(fma(-v, v, float4(color.w)));
            half4 shift = half4(fma(float4(a.y), ly, float4(uv.x)));
            half4 u = fma(half4(half(a.x)), lx, shift);
            half4 power = fma(-u,u,peak);
            bool4 hit = active & (power >= half4(-8));
            half4 alpha = select(half4(0), exp2(power), hit);
            half4 weight = T * alpha;
#ifdef IM_PGSR
            if (usePlane) {
                float4 h = simd_broadcast(feature,j);
                for (uint k=0;k<4;++k) {
                    float w = float(weight[k])*(1.f/128.f);
                    sums[k] = fma(float4(w),h,sums[k]);
                    if (pg.distortion>0) {
                        float q = -dot(h.xyz,ray[k]);
                        if (q>0.f && h.w>0.f && q+h.w>=.01f) {
                            float u = (h.w-q)/(h.w+q);
                            stats[k] += float3(w,w*u,w*u*u);
                        }
                    }
                }
            }
#endif
            r = fma(half4(color.x),weight,r);
            g = fma(half4(color.y),weight,g);
            b = fma(half4(color.z),weight,b);
            T -= weight;
            if (p.train) contributors = select(contributors,uint4(offset + j + 1),hit);
        }
        if (!simd_any(any(T > half4(128.h / 8192.h)))) break;
    }
    uint first = ((t / tiles(p)) * p.h + xy.y) * p.w + xy.x;
    for (uint k = 0; k < 4; ++k) if (valid[k]) {
        uint i = first + k * p.w;
        float3 c = float3(cr[k],cg[k],cb[k]) + float3(r[k],g[k],b[k]);
        rgb[i] = float4(float3(half3(c * (1.f/128.f))),float(T[k]) * (1.f/128.f));
        if (p.train) last[i] = min(contributors[k],131071u);
#ifdef IM_PGSR
        if (usePlane) {
            uint dst = pgLocal(i,p.w*p.h,pg);
            nd[dst] = sums[k];
            float q = -dot(sums[k].xyz,ray[k]);
            z[dst] = q>1.e-5f && sums[k].w>0 ? sums[k].w/q : 0.f;
            if (pg.distortion>0) moments[dst] = packed_float3(stats[k]);
        }
#endif
    }
}

// The 3x3 separable SSIM filter in training/loss.cu uses zero extension.
// Write the derivative w.r.t. the three image moments, then apply the
// adjoint filter and the L1/L2 terms. Scale out pixelGradientScale here.
inline float weight(int x, int y) {
    return (x == 0 ? .384397341753f : .307801329123f) * (y == 0 ? .384397341753f : .307801329123f);
}
#ifdef IM_PACKED_STATE
// Each group reads 32 pixels of a row. The last four lanes feed both
// 3x3 windows. Rotate partial rows in registers and keep tap order fixed.
struct LossMoments {
    float3 x, y, xx, xy, yy;
    void add(float3 u, float3 v, float w) thread {
        x += u*w;
        y += v*w;
        xx += u*u*w;
        xy += u*v*w;
        yy += v*v*w;
    }
};
struct LossAdjoint {
    float3 a, b, c;
    void add(float3 i, float3 j, float3 k, float w) thread {
        a += i*w;
        b += j*w;
        c += k*w;
    }
};
kernel void lossGrad(device const float4 *rgb [[buffer(0)]], device const uchar *gt [[buffer(1)]],
                     device float4 *dl [[buffer(2)]], constant Params &p [[buffer(3)]],
                     uint3 tile [[threadgroup_position_in_grid]], uint lane [[thread_index_in_simdgroup]]) {
    // One forward row above and below, plus the same halo for the adjoint.
    // At row y, m0 is centered at (x+1,y-1) and d0 at (x+2,y-2).
    constexpr int rows = 32;
    uint plane = p.w*p.h;
    int x = int(tile.x*28+lane)-2, y0 = int(tile.y*rows);
    LossMoments m0 = {}, m1 = {};
    LossAdjoint d0 = {}, d1 = {};
    float3 xa = 0, xb = 0, ya = 0, yb = 0;
    int stop = min(y0+rows,int(p.h))+2;
    for (int y=y0-2;y<stop;++y) {
        float3 u = 0, v = 0;
        if (uint(x)<p.w && uint(y)<p.h) {
            uint j = uint(y) * p.w + uint(x);
            u = rgb[tile.z*plane+j].xyz;
            j += tile.z*3*plane;
            v = float3(gt[j],gt[j+plane],gt[j+2*plane]) * (1.f / 255.f);
        }
        LossMoments m2 = {};
        for (ushort k=0;k<3;k++) {
            float3 a = simd_shuffle_down(u,k), b = simd_shuffle_down(v,k);
            m0.add(a,b,weight(int(k)-1,1));
            m1.add(a,b,weight(int(k)-1,0));
            m2.add(a,b,weight(int(k)-1,-1));
        }
        float3 X = m0.x, Y = m0.y;
        float3 A = X * X + Y * Y + .0001f, B = (m0.xx - X * X) + (m0.yy - Y * Y) + .0009f;
        float3 C = 2 * X * Y + .0001f, D = 2 * (m0.xy - X * Y) + .0009f;
        float3 inv = 1.f / (A * B), cd = C * D * inv * inv;
        bool inside = uint(x+1)<p.w && uint(y-1)<p.h;
        float3 a = inside ? (Y * (D - C) * inv - X * cd * (B - A)) : float3(0);
        float3 b = inside ? -cd * A : float3(0);
        float3 c = inside ? C * inv : float3(0);
        LossAdjoint d2 = {};
        for (ushort k=0;k<3;k++) {
            float3 i = simd_shuffle_down(a,k), j = simd_shuffle_down(b,k), l = simd_shuffle_down(c,k);
            d0.add(i,j,l,weight(int(k)-1,1));
            d1.add(i,j,l,weight(int(k)-1,0));
            d2.add(i,j,l,weight(int(k)-1,-1));
        }
        if (lane<28 && uint(x+2)<p.w && y>=y0+2) {
            float3 diff = xa - ya;
            float3 g = (-1.3f * (d0.a + xa * d0.b + ya * d0.c) + .35f * sign(diff) + 12.f * diff) / (3.f * p.w * p.h);
            dl[(tile.z*p.h+uint(y-2))*p.w+uint(x+2)] = float4(g,0);
        }
        m0 = m1; m1 = m2; d0 = d1; d1 = d2;
        xa=xb; xb=simd_shuffle_down(u,2);
        ya=yb; yb=simd_shuffle_down(v,2);
    }
}
#else
struct Deriv {
    float4 a, b, c;
};
inline float3 target(device const uchar *stack, uint i, constant Params &p) {
    uint plane = p.w * p.h;
    uint j = (i / plane) * 3 * plane + i % plane;
    return float3(stack[j], stack[j + plane], stack[j + plane * 2]) * (1.f / 255.f);
}
inline Deriv moments(device const float4 *rgb, device const uchar *gt, constant Params &p, uint i, int x,
                     int y) {
    float3 X = 0, Y = 0, XX = 0, XY = 0, YY = 0;
    for (int j = -1; j <= 1; j++)
        for (int k = -1; k <= 1; k++) {
            if (uint(x + k) >= p.w || uint(y + j) >= p.h) continue;
            uint idx = i + j * int(p.w) + k;
            float3 a = rgb[idx].xyz, b = target(gt, idx, p);
            float w = weight(k, j);
            X += a * w;
            Y += b * w;
            XX += a * a * w;
            XY += a * b * w;
            YY += b * b * w;
        }
    float3 A = X * X + Y * Y + .0001f, B = (XX - X * X) + (YY - Y * Y) + .0009f;
    float3 C = 2 * X * Y + .0001f, D = 2 * (XY - X * Y) + .0009f;
    float3 inv = 1.f / (A * B), cd = C * D * inv * inv;
    return {float4((Y * (D - C) * inv - X * cd * (B - A)), 0), float4(-cd * A, 0), float4(C * inv, 0)};
}
// One output per lane. The adjoint 3x3 window needs a one-pixel halo
// of moment derivatives. Use the same zero padding and accumulation order
// as the original two passes, without a full-frame derivative buffer.
kernel void lossGrad(device const float4 *rgb [[buffer(0)]], device const uchar *gt [[buffer(1)]],
                     device float4 *dl [[buffer(2)]], constant Params &p [[buffer(3)]],
                     uint3 tile [[threadgroup_position_in_grid]], uint lane [[thread_index_in_threadgroup]]) {
    constexpr uint W = 16, H = 16, pitch = W + 2;
    threadgroup Deriv ds[(W + 2) * (H + 2)];
    uint2 origin = tile.xy * uint2(W, H);
    uint offset = tile.z * p.w * p.h;
    for (uint j = lane; j < pitch * (H + 2); j += W * H) {
        uint col = origin.x + j % pitch - 1, row = origin.y + j / pitch - 1;
        if (col < p.w && row < p.h)
            ds[j] = moments(rgb, gt, p, offset + row * p.w + col, int(col), int(row));
        else
            ds[j] = Deriv{};
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    uint x = origin.x + lane % W, y = origin.y + lane / W;
    if (x >= p.w || y >= p.h) return;
    uint i = offset + y * p.w + x;
    float3 X = rgb[i].xyz, Y = target(gt, i, p), diff = X - Y;
    float3 a = 0, b = 0, c = 0;
    uint base = (lane / W) * pitch + lane % W;
    for (int j = 0; j < 3; j++)
        for (int k = 0; k < 3; k++) {
            uint idx = base + j * pitch + k;
            float w = weight(k - 1, j - 1);
            a += ds[idx].a.xyz * w;
            b += ds[idx].b.xyz * w;
            c += ds[idx].c.xyz * w;
        }
    float3 g = (-1.3f * (a + X * b + Y * c) + .35f * sign(diff) + 12.f * diff) / (3.f * p.w * p.h);
    dl[i] = float4(g, 0);
}
#endif
inline void addGradient(device Grad &g, uint j, float x) {
    atomic_fetch_add_explicit(&g.v[j], x, memory_order_relaxed);
}
// Reconstruct each CUDA-style 64-entry bucket independently from its exit
// state. Small buckets on CUDA can use 16 or 32 according to occupancy.
// InstantGS bucketBlendPixel2 accumulates four vertical pairs in binary16.
// Lanes 0..15 carry the even rows, 16..31 the odd rows of the same columns.
// Only cross-column and cross-parity sums use float.
inline float rowSum(half4 v) {
    return float(((v.x + v.y) + v.z) + v.w);
}
inline float rowMoment(half4 w, half4 v) {
    return float(fma(w.w, v.w, fma(w.z, v.z, fma(w.y, v.y, w.x * v.x))));
}
#ifdef IM_PGSR
// distortion.cuh updates each plane component immediately after its RGB-weighted term.
inline float planeSum(half4 contributions, half4 correction, half4 derivative) {
    half total = 0;
    for (uint k = 0; k < 4; ++k)
        total = fma(correction[k], derivative[k], total + contributions[k]);
    return simd_sum(float(total));
}
#endif
inline half4 gradDot(half4 x, half4 y, half4 z, half4 dx, half4 dy, half4 dz, half4 initial) {
    return fma(z,dz,fma(y,dy,fma(x,dx,initial)));
}
inline half4 powerRows(float3 q, float x, float y0, uint row, float logOpacity) {
    float Y = fma(-q.z, y0, -q.y*x);
    float a = fma(x,-q.x*x,fma(y0,Y-q.y*x,logOpacity));
    float d = fma(-2.f,Y,-q.z);
    float4 n = float4(0, 2, 4, 6);
#ifdef IM_PACKED_STATE
    // The even rows use n*(n-1) = 0, 2, 12, 30. The parity is
    // exactly 0 or 1, so its final multiply introduces no rounding.
    float4 even = float4(a, fma(-2.f,q.z,fma(2.f,d,a)),
                        fma(-12.f,q.z,fma(4.f,d,a)), fma(-30.f,q.z,fma(6.f,d,a)));
    float4 add = fma(2.f*n,float4(-q.z),float4(d));
    return half4(fma(float4(row),add,even));
#else
    float4 even = fma(n*(n-1),float4(-q.z),fma(n,float4(d),float4(a)));
    return half4(row ? even + fma(2*n,float4(-q.z),float4(d)) : even);
#endif
}
// Forward checkpoints store contiguous groups of four rows.
inline uint pairedSlot(uint first, uint k) {
    return first + 64 * (k / 2) + 2 * (k % 2);
}
#ifdef IM_PACKED_STATE
// Keep one of eight sums per lane instead of replicating every sum in
// every lane. Each channel still combines partners at distances 1,2,4,8,16.
// The low three lane bits select the input vector, its half and its element.
inline float reduceMoments(float4 a, float4 b, uint lane) {
    float4 four = (lane & 1u) ? b : a;
    four += simd_shuffle_xor((lane & 1u) ? a : b, 1);
    float2 two = (lane & 2u) ? four.zw : four.xy;
    two += simd_shuffle_xor((lane & 2u) ? four.xy : four.zw, 2);
    float one = (lane & 4u) ? two.y : two.x;
    one += simd_shuffle_xor((lane & 4u) ? two.x : two.y, 4);
    one += simd_shuffle_xor(one, 8);
    return one + simd_shuffle_xor(one, 16);
}
#endif
kernel void backward(device const uint *starts [[buffer(0)]], device const uint2 *keys [[buffer(1)]],
                     device const Splat *splats [[buffer(2)]], device const float4 *rgb [[buffer(3)]],
                     device const float4 *dl [[buffer(4)]],
#ifdef IM_PACKED_STATE
                     device Piece *parts [[buffer(5)]], device const uint *baseSlot [[buffer(9)]],
                     device uchar *written [[buffer(10)]],
#else
                     device Grad *grads [[buffer(5)]],
#endif
                     device const half4 *prefix [[buffer(6)]], device const uint *last [[buffer(7)]],
#ifdef IM_PGSR
                     constant PlaneParams &pg [[buffer(9)]], device const float4 *attr [[buffer(10)]],
                     device const float4 *nd [[buffer(11)]], device const half4 *adj [[buffer(12)]],
                     device const half4 *planePrefix [[buffer(13)]], device const packed_float3 *moments [[buffer(14)]],
                     device const packed_float3 *momentPrefix [[buffer(15)]], device PlaneGrad *planeGrad [[buffer(16)]],
#endif
                     constant Params &p [[buffer(8)]], uint t [[threadgroup_position_in_grid]],
#ifdef IM_PACKED_STATE
                     uint groups [[threadgroups_per_grid]],
#endif
                     uint lane [[thread_index_in_threadgroup]]) {
#ifdef IM_PACKED_STATE
    uint firstBucket = 0, stride = 64;
    // Buckets restart at their own saved exit state. Independent groups
    // can traverse alternate buckets without reordering any pixel updates.
    uint total = tiles(p) * p.b;
    if (groups > total) {
        uint splits = groups / total;
        firstBucket = (t % splits) * 64;
        t /= splits;
        stride *= splits;
        if (starts[t+1] - starts[t] <= firstBucket) return;
    }
#endif
    uint row = lane / 16;
    uint2 xy = pixelColumn(t, lane % 16, p) + uint2(0, row);
    uint first = ((t/tiles(p))*p.h + xy.y)*p.w + xy.x;
    uint begin = starts[t];
    uint scale = 1u << (max(8u,31u-clz(p.w*p.h)) - 8u);
    float inv = 1.f/(128.f*float(scale));
    half4 gx = 0, gy = 0, gz = 0, exitT = 0, r = 0, g = 0, b = 0;
    uint4 end = 0;
#ifdef IM_PGSR
    bool usePlane = pgActive(t/tiles(p),pg);
    uint start = pgLocal(first,p.w*p.h,pg);
    half4 geom[4] = {};
    half4 mu = 0, rayX = 0, rayY = 0;
    if (usePlane) for (uint k=0;k<4;++k) if (xy.x<p.w && xy.y+2*k<p.h) {
        uint i = start+2*k*p.w;
        half4 g0 = adj[i];
        for (uint u=0;u<4;++u) geom[u][k] = g0[u];
        if (pg.distortion>0) {
            float3 stat = float3(moments[i]);
            mu[k] = half(stat.x>0 ? stat.y/stat.x : 0.f);
            float3 ray = pgRay(xy.x,xy.y+2*k,p);
            rayX[k] = half(ray.x);
            rayY[k] = half(ray.y);
        }
    }
#endif
    for (uint k=0; k<4; ++k) if (xy.x<p.w && xy.y+2*k<p.h) {
        uint i = first + 2*k*p.w;
        half3 grad = half3(dl[i].xyz * float(scale));
        gx[k] = grad.x; gy[k] = grad.y; gz[k] = grad.z;
        half4 c = half4(rgb[i] * 128.f);
        r[k] = c.x; g[k] = c.y; b[k] = c.z; exitT[k] = c.w;
        end[k] = last[i];
    }
    uint depth = simd_max(max(max(end.x,end.y),max(end.z,end.w)));
#ifdef IM_PACKED_STATE
    for (uint base=firstBucket; base<depth; base+=stride) {
#else
    for (uint base=0; base<depth; base+=64) {
#endif
        half4 T = exitT, rec = 0;
        if (base+64 < depth) {
            uint slot = slotIndex(begin,base+64,lane%16) + row;
            half4 xr = 0, xg = 0, xb = 0;
            for (uint k=0; k<4; ++k) if (end[k] > base+64) {
                half4 state = prefix[pairedSlot(slot,k)];
                T[k] = state.w;
                half it = half(1.f/float(state.w));
                xr[k] = (r[k]-state.x)*it;
                xg[k] = (g[k]-state.y)*it;
                xb[k] = (b[k]-state.z)*it;
            }
            rec = gradDot(xr,xg,xb,gx,gy,gz,half4(0));
#ifdef IM_PGSR
            if (usePlane) for (uint k=0;k<4;++k) if (end[k]>base+64) {
                uint i = start+2*k*p.w;
                if (pg.distortion>0) {
                    float3 rest = float3(moments[i])-float3(momentPrefix[pairedSlot(slot,k)]);
                    float m = float(mu[k]);
                    float loss = max(0.f,rest.z-m*(2.f*rest.y-m*rest.x));
                    rec[k] += half(loss*pg.distortion*128.f/float(T[k]));
                }
                half4 tail = half4(nd[i]-float4(planePrefix[pairedSlot(slot,k)]));
                half v = 0;
                for (uint u=0;u<4;++u) v = fma(tail[u],geom[u][k],v);
                rec[k] += v * (half(1.f/float(T[k]))*128.h);
            }
#endif
        }
        for (uint top=min(depth,base+64); top>base; top-=min(top-base,32u)) {
            uint count = min(top-base,32u);
            uint2 current = keys[begin+top-1-min(lane,count-1)];
            uint key = gaussianId(current, p);
#ifdef IM_PACKED_STATE
            uint ordinal = current.y & (0xffffffffu >> clz(tiles(p) * p.b));
            uint dest = baseSlot[key] + ordinal;
#endif
            Splat part = splats[key];
#ifdef IM_PGSR
            half4 ph = usePlane ? half4(attr[pgLocal(key,p.n,pg)]) : half4(0);
#endif
            float3 iq = float3(part.Q.xyz);
            float cross = iq.y * rsqrt(max(iq.x,5.9604644775390625e-8f));
            iq.z = max(iq.z,cross*cross);
#ifdef IM_PACKED_STATE
            ushort limit = ushort(count);
            for (ushort j=0; j<limit; ++j) {
                float2 center = simd_broadcast(part.xy,j);
                float2 qxy = float2(as_type<half2>(simd_broadcast(as_type<uint>(part.Q.xy),j)));
                float3 q = float3(qxy, simd_broadcast(iq.z,j));
                half4 color = as_type<half4>(simd_broadcast(as_type<uint2>(part.color),j));
#else
            for (ushort j=0; j<count; ++j) {
                float2 center = simd_broadcast(part.xy,j);
                float3 q = simd_broadcast(iq,j);
                half4 color = simd_broadcast(part.color,j);
#endif
                float dx = float(xy.x)-center.x, y0 = float(xy.y-row)-center.y;
                half4 power = powerRows(q,-dx,-y0,row,float(color.w));
                bool4 hit = (end >= uint4(top-j)) & (power >= half4(-8));
                if (!simd_any(any(hit))) continue;
                half4 alpha = select(half4(0),exp2(power),hit);
                half4 recip = half4(float4(1)/float4(half4(1)-alpha));
                T = min(half4(128),T*recip);
                half4 weight = T*alpha;
                half4 delta = gradDot(half4(color.x),half4(color.y),half4(color.z),gx,gy,gz,-rec);
#ifdef IM_PGSR
                float4 dh = 0;
                if (usePlane) {
                    half4 h = simd_broadcast(ph,j);
                    half4 planeG[4];
                    for (uint u=0;u<4;++u) {
                        delta = fma(half4(h[u]),geom[u],delta);
                        planeG[u] = weight*geom[u];
                    }
                    if (pg.distortion>0) {
                        // distortion.cuh: bounded pairwise distance along the ray.
                        // Occluded entries still participate in the visibility recurrence.
                        half4 q0 = -fma(half4(h.x),rayX,fma(half4(h.y),rayY,half4(h.z)));
                        half4 den = half4(h.w)+q0;
                        bool4 valid = (q0>0.h) & (h.w>0.h) & (den>=.01h);
                        half4 invDen = half4(1.f/float4(max(den,half4(.01h))));
                        half4 u = (half4(h.w)-q0)*invDen;
                        half4 diff = u-mu;
                        half4 g = select(half4(0),half(pg.distortion)*diff,valid);
                        delta = fma(g,diff,delta);
                        half4 factor = ((g+g)*weight)*invDen;
                        half4 gn = factor*(1.h+u);
                        dh.x = inv*planeSum(planeG[0],gn,rayX);
                        dh.y = inv*planeSum(planeG[1],gn,rayY);
                        dh.z = inv*planeSum(planeG[2],gn,half4(1));
                        dh.w = inv*planeSum(planeG[3],factor,1.h-u);
                    } else {
                        for (uint u=0;u<4;++u) dh[u] = inv*simd_sum(rowSum(planeG[u]));
                    }
                }
#endif
                rec = fma(alpha,delta,rec);
                // Reduce moments about the first row, as in bucketReduceGaussian.
                // Here dx and y0 are pixel minus center and q is the negated CUDA conic.
#ifdef IM_PACKED_STATE
                half4 rows = row ? half4(1, 3, 5, 7) : half4(0, 2, 4, 6);
#else
                half4 rows = half4(0, 2, 4, 6) + half(row);
#endif
                half4 dp = weight * delta;
                float w0 = rowSum(dp);
                float w1 = rowMoment(rows, dp);
                float w2 = rowMoment(rows * rows, dp);
                float2 factor = (.69314718056f * inv) * float2(p.w,p.h);
                float2 ab = 0;
                if (p.record) {
                    half ax = half(fma(y0, q.y, q.x*dx)), ay = half(fma(y0, q.z, q.y*dx));
                    float bx = rowMoment(abs(fma(rows, half4(q.y), half4(ax))), abs(dp));
                    float by = rowMoment(abs(fma(rows, half4(q.z), half4(ay))), abs(dp));
                    ab = factor * float2(simd_sum(bx), simd_sum(by));
                }
#ifdef IM_PACKED_STATE
                // Lane order after reduction is X, Y, red, YY, XX, XY, blue, opacity.
                float firstY = fma(y0, w0, w1);
                float m = reduceMoments(float4(dx*w0, dx*dx*w0, rowSum(weight*gx), rowSum(weight*gz)),
                                        float4(firstY, dx*firstY, fma(y0, fma(y0, w0, w1+w1), w2), w0), lane);
                float X = simd_broadcast(m, 0), Y = simd_broadcast(m, 1);
                float2 mean = factor * float2(fma(q.x, X, q.y*Y), fma(q.z, Y, q.y*X));
                float3 dc = inv * float3(simd_broadcast(m, 2), simd_sum(rowSum(weight*gy)), simd_broadcast(m, 6));
                float3 shape = (-.5f*inv) * float3(simd_broadcast(m, 4), simd_broadcast(m, 5), simd_broadcast(m, 3));
                float op = inv * simd_broadcast(m, 7);
#else
                float3 dc = inv * float3(simd_sum(rowSum(weight*gx)), simd_sum(rowSum(weight*gy)),
                                         simd_sum(rowSum(weight*gz)));
                float firstY = fma(y0, w0, w1);
                float X = simd_sum(dx*w0), Y = simd_sum(firstY);
                float2 mean = factor * float2(fma(q.x, X, q.y*Y), fma(q.z, Y, q.y*X));
                float op = inv * simd_sum(w0);
                float3 shape = (-.5f*inv) * float3(simd_sum(dx*dx*w0), simd_sum(dx*firstY),
                                                    simd_sum(fma(y0, fma(y0, w0, w1+w1), w2)));
#endif
                bool seen = p.freq && simd_any(any(hit & (T > half4(115.1875h))));
#ifdef IM_PACKED_STATE
                // The gradient is identical in all lanes. Let the lane
                // that loaded this key write directly to its own slot.
                uint idx = dest;
                if (lane == j) {
                    Piece value = {float4(mean, ab), float4(shape, op*exp2(-float(color.w))),
                                   float4(dc, seen ? 1.f : 0.f)};
                    parts[idx] = value;
                    written[idx] = 1;
#else
                uint idx = simd_broadcast(key,j);
                if (lane == 0) {
                    device Grad &gr = grads[idx];
#ifdef IM_PGSR
                    if (usePlane) {
                        device PlaneGrad &gg = planeGrad[pgLocal(idx,p.n,pg)];
                        for (uint u=0;u<4;++u)
                            atomic_fetch_add_explicit(&gg.v[u],dh[u],memory_order_relaxed);
                    }
#endif
                    addGradient(gr,0,mean.x);
                    addGradient(gr,1,mean.y);
                    if (p.record) {
                        addGradient(gr,2,ab.x);
                        addGradient(gr,3,ab.y);
                    }
                    addGradient(gr,4,shape.x);
                    addGradient(gr,5,shape.y);
                    addGradient(gr,6,shape.z);
                    addGradient(gr,7,op*exp2(-float(color.w)));
                    addGradient(gr,8,dc.x);
                    addGradient(gr,9,dc.y);
                    addGradient(gr,10,dc.z);
                    if (seen) atomic_store_explicit(&gr.v[11],1.f,memory_order_relaxed);
#endif
                }
            }
        }
    }
}
