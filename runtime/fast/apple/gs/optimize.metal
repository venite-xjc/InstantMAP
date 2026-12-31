// Fused projected-parameter backward and sparse Adam. Models keep their
// own moments, only the FP8/SH quantization grid is shared across 32 lanes.
inline uint pcgHash(uint input) {
    uint state = input * 747796405u + 2891336453u;
    uint v = ((state >> ((state >> 28) + 4)) ^ state) * 277803737u;
    return (v >> 22) ^ v;
}
inline float unitHash(uint v) { return float(v >> 8) * 5.9604644775390625e-8f; }
inline float uniformRound(uint step, uint id, uint stream) {
    return unitHash(pcgHash(step) + id * 2882110345u + stream * 2360945575u);
}
inline float pow2i(int e) { return as_type<float>(uint(max(-126, e) + 127) << 23); }
inline int blockScale(float x, bool sh) {
    uint a = as_type<uint>(simd_max(abs(x)));
    int e = int(a >> 23) - 127;
    return max(-126, e - (sh ? 5 : 7) - int((a & 0x7fffffu) <= (sh ? 0x7e0000u : 0x600000u)));
}
// CUDA quantization.cuh floors __fmaf_rd(value, scale, u). Adding u in
// round-to-nearest can round a value just below an integer up to it.
// Scaling by a power of two is exact, as is 1-u for this 24-bit stream.
inline float stochasticFloor(float x, float u) {
    float whole = trunc(x);
    float part = x - whole;
    return whole + float(part >= 1.f - u) - float(part < -u);
}
inline float fp8(float v, float u, bool root) {
    int s = blockScale(v, false);
    if (v == 0.f) return 0.f;
    int e = max(-126, max(int(as_type<uint>(abs(v)) >> 23) - 127, s - 6) - 3);
    // A change of binary exponent handles the inverse grid spacing.
    float step = pow2i(e), q = v * pow2i(-e);
    q = root ? max(1.f, stochasticFloor(q, u)) : rint(q);
    return clamp(q * step, -448.f * pow2i(s), 448.f * pow2i(s));
}
inline float sh8(float x, float u) {
    int s = blockScale(x, true);
    float unit = pow2i(s);
    return unit * stochasticFloor(x * pow2i(-s), u);
}
inline float readGrad(device Grad &g, int i) { return atomic_load_explicit(&g.v[i], memory_order_relaxed); }
#ifdef IM_ONLINE_GS
constant float beta2 = .998f, dcRate = .0019f, restRate = .000052f, opacityRate = .029f;
#else
constant float beta2 = .9985f, dcRate = .0025f, restRate = .00065f, opacityRate = .05f;
#endif
inline float4 quatAdjoint(float4 raw, float4 q, float3x3 d) {
    float3 v = q.yzw;
    float w = q.x;
    float tr = d[0].x + d[1].y + d[2].z;
    float3 skew = float3(d[1].z - d[2].y, d[2].x - d[0].z, d[0].y - d[1].x);
    float4 grad = 2.f * float4(w * tr + dot(skew, v), -tr * v + d * v + v * d + w * skew);
    return (grad - q * dot(grad, q)) * rsqrt(max(dot(raw, raw), 1.e-20f));
}

#ifdef IM_PACKED_STATE
// A long tile list can hold up all 32 Gaussians. For such a list, let
// lanes 0..11 accumulate one component each in the original tile order.
inline Piece laneSum(uint mask, device const uint *base, device const uchar *written,
                     device const Piece *parts, uint k, uint lane) {
    uint count = mask >> 4;
    uint pending = simd_or(count > 32u ? (1u << lane) : 0u);
    Piece total = count <= 32u ? tileSum(mask, base, written, parts, k) : Piece{};
    while (pending) {
        uint source = ctz(pending);
        pending &= pending - 1;
        uint first = base[simd_shuffle(k, ushort(source))];
        uint end = first + simd_shuffle(count, ushort(source));
        device const float *values = (device const float *)parts;
        float sum = 0;
        if (lane < 12) {
            // Preserve the sign of a single zero and never read unwritten slots.
            if (written[first]) sum = values[12 * first + lane];
            uint j = first + 1;
            for (; j + 4 <= end; j += 4) {
                bool hit[4];
                float x[4];
#pragma unroll
                for (uint i = 0; i < 4; ++i) hit[i] = written[j + i] != 0;
#pragma unroll
                for (uint i = 0; i < 4; ++i)
                    if (hit[i]) x[i] = values[12 * (j + i) + lane];
#pragma unroll
                for (uint i = 0; i < 4; ++i)
                    if (hit[i]) sum += x[i];
            }
            for (; j < end; ++j)
                if (written[j]) sum += values[12 * j + lane];
        }
        Piece result;
#pragma unroll
        for (ushort i = 0; i < 4; ++i) {
            result.a[i] = simd_shuffle(sum, i);
            result.b[i] = simd_shuffle(sum, 4 + i);
            result.c[i] = simd_shuffle(sum, 8 + i);
        }
        result.c.w = min(1.f, result.c.w);
        if (lane == source) total = result;
    }
    return total;
}
#endif

kernel void optimize(device Gaussian *gs [[buffer(0)]], device Moment *mom [[buffer(1)]],
                     device Stats *stats [[buffer(2)]], device const Splat *pr [[buffer(3)]],
#ifdef IM_PACKED_STATE
                     device const Piece *parts [[buffer(4)]], device const uint *base [[buffer(7)]],
                     device const uchar *written [[buffer(8)]],
#else
                     device Grad *grads [[buffer(4)]],
#endif
                     device const uint *hist [[buffer(5)]],
#ifdef IM_PGSR
                     constant PlaneParams &pg [[buffer(9)]], device const float4 *planeGrad [[buffer(10)]],
#endif
#ifdef IM_ONLINE_GS
                     device char *exponents [[buffer(7)]],
#endif
                     constant Params &p [[buffer(6)]], uint id [[thread_position_in_grid]]) {
    bool live = id < p.n;
    uint mask = 0;
    if (live)
        for (uint v = 0; v < p.b; v++)
#ifdef IM_PACKED_STATE
            if (base[p.n * (p.b + v) + id]) mask |= 1u << v;
#else
            if (pr[p.n * v + id].valid) mask |= 1u << v;
#endif
    if (!simd_any(mask != 0)) return;
    uint h = live ? id : 0;
    device Gaussian &g = gs[h];
    device Moment &m = mom[h];
    float4 pos = live ? g.pos : float4(0), raw = live ? g.quat : float4(1, 0, 0, 0);
    float3 logs = live ? g.logs.xyz : float3(0);
    float3 s = exp(logs);
    float4 q = normQuat(raw);
    float3x3 R = rotation(q), dR = float3x3(0.f);
    float3 dxyz = 0, ds = 0;
    float opacity = sigmoid(pos.w);
    float op = 0, invCount = 0;
#ifdef IM_PACKED_STATE
    uint gradientViews = 0;
#else
    bool update = false;
#endif
    float3 dirs[4], dc[4];
    float3 shPos[4];
    for (uint v = 0; v < 4; v++) {
        dirs[v] = float3(0);
        dc[v] = float3(0);
        shPos[v] = float3(0);
    }
    for (uint v = 0; v < p.b; v++) {
#ifndef IM_PACKED_STATE
        if (!(mask & (1u << v))) continue;
#endif
        uint i = p.n * v + id;
        constant View &c = p.views[v];
#ifdef IM_PACKED_STATE
        // All lanes must participate in the shuffles, even in a partial group.
        bool valid = (mask & (1u << v)) != 0u;
        uint bits = valid ? base[p.n * p.b + i] : 0u;
        Piece piece = laneSum(bits, base, written, parts, i, id & 31u);
        if (!valid) continue;
        float2 gm = piece.a.xy;
        float3 dq = piece.b.xyz, color = piece.c.xyz;
        float dop = piece.b.w;
#else
        device Grad &gv = grads[i];
        float2 gm = float2(readGrad(gv, 0), readGrad(gv, 1));
        float3 dq = float3(readGrad(gv, 4), readGrad(gv, 5), readGrad(gv, 6));
        float dop = readGrad(gv, 7);
        float3 color = float3(readGrad(gv, 8), readGrad(gv, 9), readGrad(gv, 10));
#endif
        if (p.record) {
            stats[id].grad += length(gm);
#ifdef IM_PACKED_STATE
            stats[id].absGrad += length(piece.a.zw);
#else
            stats[id].absGrad += length(float2(readGrad(gv, 2), readGrad(gv, 3)));
#endif
            stats[id].count++;
            stats[id].ever = 1;
        }
        op += dop;
        if (p.entropy > 0) invCount += 1.f / float(max(1u, hist[tiles(p) * p.b + 1 + v]));
        if (dop == 0 && !any(color != 0.f) && !any(gm != 0.f) && !any(dq != 0.f)) continue;
#ifdef IM_PACKED_STATE
        gradientViews |= 1u << v;
#else
        update = true;
        uint bits = pr[i].valid;
#endif
        dc[v] = color * float3((bits & 2u) == 0u, (bits & 4u) == 0u, (bits & 8u) == 0u);
        dirs[v] = normalize(pos.xyz - c.center.xyz);
        float3 t = camera(pos.xyz, c);
        float iz = 1.f / t.z;
        float2 ratio = t.xy * iz;
        float3 T0 = jac0(ratio, iz, c, p), T1 = jac1(ratio, iz, c, p);
        float3 u0 = s * (T0 * R), u1 = s * (T1 * R);
        float a = dot(u0, u0) + .1f, b = dot(u0, u1), d = dot(u1, u1) + .1f;
        float det = a * d - b * b;
        float inv = 1.f / (det * det + 1.e-7f);
        float da = inv * (-d * d * dq.x + 2 * b * d * dq.y - b * b * dq.z);
        float db = 2 * inv * (b * d * dq.x - (det + 2 * b * b) * dq.y + a * b * dq.z);
        float dd = inv * (-b * b * dq.x + 2 * a * b * dq.y - a * a * dq.z);
        float3 g0 = 2 * da * u0 + db * u1, g1 = 2 * dd * u1 + db * u0;
        ds += g0 * u0 + g1 * u1;
        for (uint k = 0; k < 3; k++)
            dR[k] += s[k] * (g0[k] * T0 + g1[k] * T1);
        float3 axis = s * (c.z.xyz * R);
        float2 dv = float2(p.fx, p.fy) * (2.f * gm / float2(p.w, p.h)) * iz;
        if (abs(ratio.x) <= .65f * p.w / p.fx) dv.x -= p.fx * iz * iz * dot(axis, g0);
        if (abs(ratio.y) <= .65f * p.h / p.fy) dv.y -= p.fy * iz * iz * dot(axis, g1);
        float dz = -2 * iz * ((a - .1f) * da + b * db + (d - .1f) * dd) - dot(ratio, dv);
        dxyz += c.x.xyz * dv.x + c.y.xyz * dv.y + c.z.xyz * dz;
    }
#ifdef IM_PGSR
    // A geometry draw bypasses the RGB-only sparse zero-gradient skip.
    // Axis choice and the camera-facing sign are piecewise constant.
    if (pg.enabled && mask) update = true;
    if (update) {
        uint axis = shortestAxis(s);
        ds[axis] += pg.flatten*s[axis];
        if (pg.enabled) for (uint v=0; v<p.b; ++v) {
            if (!(mask & (1u<<v)) || !pgActive(v,pg)) continue;
            float4 g0 = planeGrad[pgLocal(v*p.n+id,p.n,pg)];
            g0.w *= pg.invExtent;
            constant View &c = p.views[v];
            float3 center = camera(pos.xyz,c), world = R[axis];
            float3 dir = float3(dot(c.x.xyz,world),dot(c.y.xyz,world),dot(c.z.xyz,world));
            float facing = dot(dir,center)>0.f ? -1.f : 1.f;
            dxyz -= (facing*g0.w)*world;
            float3 gn = g0.xyz - g0.w*center;
            dR[axis] += facing*(c.x.xyz*gn.x+c.y.xyz*gn.y+c.z.xyz*gn.z);
        }
    }
#endif
    // CUDA uses one active mask per 32-Gaussian exponent block. There
    // is no block to requantize if every render gradient is zero.
#ifdef IM_PACKED_STATE
    bool update = gradientViews != 0;
    uint shViews = simd_or(gradientViews);
    bool active = shViews != 0;
#else
    bool active = simd_any(update);
#endif
    bool entropy = invCount > 0 && opacity > 1.e-6f && opacity < 1.f - 1.e-6f;
    if (!active && !simd_any(entropy)) return;
    // The SH positional derivative uses the pre-update coefficients.
    uint coefficients = active ? (p.degree + 1) * (p.degree + 1) : 0;
    for (uint j = 0; j < coefficients; j++) {
        float3 coeff = live ? loadSH(g, j) : float3(0);
        float3 dx = 0;
#ifdef IM_PACKED_STATE
        // Only these views assigned dc and dirs. Keep ascending view order.
        for (uint remaining = shViews; remaining; remaining &= remaining - 1u) {
            uint v = ctz(remaining);
#else
        for (uint v = 0; v < p.b; v++) {
#endif
            float4 sh = basis(j, dirs[v]);
            dx += dc[v] * sh.x;
            if (j) shPos[v] += sh.yzw * dot(dc[v], coeff);
        }
        float4 moment = live ? loadState(m.rgb[j]) : float4(0);
        if (update) {
            moment.xyz = .6f * moment.xyz + .4f * dx;
            moment.w = sqrt(beta2 * moment.w * moment.w + ((1.f - beta2) / 3.f) * dot(dx, dx));
            float rate = j ? restRate : dcRate;
#ifdef IM_ONLINE_GS
            if (p.train==2) rate = j ? .00005f : .001f;
#endif
            coeff -= rate * p.invBias1 * moment.xyz / (moment.w * p.invBias2 + 1.e-8f);
        }
        if (p.quantized) {
            for (uint k = 0; k < 3; k++)
                moment[k] = fp8(moment[k], 0, false);
            moment.w = fp8(moment.w, uniformRound(p.step, id, j ? 3 * (j - 1) : 72), true);
            if (j)
                for (uint k = 0; k < 3; k++) {
#ifdef IM_ONLINE_GS
                    int exp = blockScale(coeff[k],true);
                    if (!(id%32)) exponents[(id/32)*45+3*(j-1)+k] = char(exp);
#endif
                    coeff[k] = sh8(coeff[k], uniformRound(p.step, id, 128 + 3 * (j - 1) + k));
                }
        }
        if (live) {
            m.rgb[j] = storeState(moment);
            storeSH(g, j, coeff);
        }
    }
    for (uint v = 0; v < p.b; v++)
        if (mask & (1u << v)) {
            float3 d = dirs[v], gd = shPos[v];
            dxyz += (gd - d * dot(gd, d)) / max(length(pos.xyz - p.views[v].center.xyz), 1.e-10f);
        }
    float4 dq = quatAdjoint(raw, q, dR);
    float dO = op * opacity * (1 - opacity);
    float dEntropy = entropy ? -p.entropy * invCount * opacity * (1 - opacity) * pos.w : 0.f;
    float4 ema = live && p.ema > 0 ? m.ema : float4(0);
    for (uint j = 0; j < 11; j++) {
        if (!active && j != 3) continue; // Entropy alone can update opacity.
        float x = j < 4 ? pos[j] : j < 7 ? logs[j - 4] : raw[j - 7];
        float dx = j < 3 ? dxyz[j] : j == 3 ? dO : j < 7 ? ds[j - 4] : dq[j - 7];
        float lr = j < 3 ? p.lr : j == 3 ? opacityRate : j < 7 ? p.slr : p.rlr;
#ifdef IM_ONLINE_GS
        if (p.train==2 && j==3) lr = .018f;
#endif
        float first = live ? loadState(m.m[j]) : 0.f, root = live ? loadState(m.r[j]) : 0.f;
        if (update || (entropy && j == 3)) {
            first = .6f * first + .4f * dx;
            root = sqrt(beta2 * root * root + (1.f - beta2) * dx * dx);
            float inv = 1.f / (root * p.invBias2 + 1.e-8f);
            float penalty = j == 3 ? dEntropy : j >= 4 && j < 7 ? p.reg * s[j - 4] : 0.f;
            x -= lr * (p.invBias1 * first * inv + clamp(penalty * inv, -10.f, 10.f));
            if (j < 4)
                pos[j] = x;
            else if (j < 7)
                logs[j - 4] = x;
            else
                raw[j - 7] = x;
        }
        if (p.quantized) {
            uint stream = j < 3 ? 64 + j : j == 3 ? 80 : j < 7 ? 88 + j - 4 : 96 + j - 7;
            first = fp8(first, 0, false);
            root = fp8(root, uniformRound(p.step, id, stream), true);
        }
        if (live) {
            m.m[j] = storeState(first);
            m.r[j] = storeState(root);
        }
    }
    if (live) {
        if (p.ema > 0 && update) {
            // training/adam.cuh updateEma: accumulate the change in half
            // precision. A 249-step tail fits a single residual segment.
            float4 delta = float4(logs, pos.w) - float4(g.logs.xyz, g.pos.w);
            m.ema = float4(half4(fma(-delta, float4(p.ema), ema)));
        }
        g.pos = pos;
        g.logs.xyz = logs;
        g.quat = raw;
    }
}


// training/storage/storage_kernels.cu, gatherGaussiansCUDA and
// gatherGaussianAdamStatesCUDA. A density operation changes the members
// of a quantization block. Recompute its shared scales before projection,
// using the gather (not the optimizer) stochastic-rounding streams.
kernel void reblock(device Gaussian *gs [[buffer(0)]], device Moment *mom [[buffer(1)]],
#ifdef IM_ONLINE_GS
                    device char *exponents [[buffer(3)]],
#endif
                    constant Params &p [[buffer(2)]], uint id [[thread_position_in_grid]]) {
    bool live = id < p.n;
    if (!simd_any(live)) return;
    uint h = live ? id : 0;
    for (uint j = 0; j < (p.degree + 1) * (p.degree + 1); ++j) {
        if (j) {
            float3 sh = live ? loadSH(gs[h], j) : float3(0);
            for (uint k = 0; k < 3; ++k) {
#ifdef IM_ONLINE_GS
                int exp = blockScale(sh[k],true);
                if (!(id%32)) exponents[(id/32)*45+3*(j-1)+k] = char(exp);
#endif
                sh[k] = sh8(sh[k], uniformRound(p.step, id, 288 + 3 * (j - 1) + k));
            }
            if (live) storeSH(gs[h], j, sh);
        }
        float4 rgb = live ? loadState(mom[h].rgb[j]) : float4(0);
        for (uint k = 0; k < 3; ++k)
            rgb[k] = fp8(rgb[k], 0, false);
        rgb.w = fp8(rgb.w, uniformRound(p.step, id, 256 + j), true);
        if (live) mom[h].rgb[j] = storeState(rgb);
    }
    for (uint j = 0; j < 11; ++j) {
        // XYZ, opacity, scale, rotation. Each field reserves four streams.
        uint stream = j < 3 ? 336 + j : j == 3 ? 340 : j < 7 ? 344 + j - 4 : 348 + j - 7;
        float v = fp8(live ? loadState(mom[h].m[j]) : 0.f, 0, false);
        float r = fp8(live ? loadState(mom[h].r[j]) : 0.f, uniformRound(p.step, id, stream), true);
        if (live) {
            mom[h].m[j] = storeState(v);
            mom[h].r[j] = storeState(r);
        }
    }
}
