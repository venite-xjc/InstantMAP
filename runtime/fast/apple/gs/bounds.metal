// runtime/stream/onlinegs/footprint.cu. Only opacity logits and log scales
// change. The SH blocks, moments and Gaussian indexing stay in place.
struct GuardPose {
    packed_float3 rows[3];
    packed_float3 translation;
};
kernel void projectBounds(device Gaussian *g [[buffer(0)]], device const GuardPose *poses [[buffer(1)]],
                          device const float *depths [[buffer(2)]], device atomic_uint *counts [[buffer(3)]],
                          constant uint4 &shape [[buffer(4)]], constant float4 &values [[buffer(5)]],
                          uint i [[thread_position_in_grid]]) {
    if (i >= shape.x) return;
    uint m = shape.y, w = shape.z, h = shape.w;
    float f = values.x, pixels = values.y, strength = values.z;
    float3 p = g[i].pos.xyz;
    float z0 = INFINITY, z1 = INFINITY, z2 = INFINITY;
    uint bad = 0, close = 0, hits = 0, first = 0, last = 0;
    uint W = (w + 31) / 32, H = (h + 31) / 32;
    for (uint j = 0; j < m; ++j) {
        device const GuardPose &a = poses[j];
        float z = dot(p, float3(a.rows[2])) + a.translation.z;
        if (!(z > 1e-5f)) continue;
        float x = f * (dot(p, float3(a.rows[0])) + a.translation.x) / z + .5f * w;
        float y = f * (dot(p, float3(a.rows[1])) + a.translation.y) / z + .5f * h;
        if (!(x >= 0 && x < w && y >= 0 && y < h)) continue;
        z2 = min(z2, max(z, z1));
        z1 = min(z1, max(z, z0));
        z0 = min(z, z0);
        float d = depths[(j * H + uint(y) / 32) * W + uint(x) / 32];
        if (!(d > 0)) continue;
        if (z < .70f * d) {
            if (!bad) first = j;
            ++bad;
            last = j;
            if (z < .48f * d) ++close;
        }
        if (z > .84f * d && z < 1.18f * d) ++hits;
    }
    float opacity = g[i].pos.w;
    if (!hits && bad >= 3 && last - first >= 3 && opacity > -6.f && strength > 0.f) {
        opacity = max(-9.f, opacity - strength * (close >= 3 || bad >= 7 ? 3.f : 1.25f));
        g[i].pos.w = opacity;
        atomic_fetch_add_explicit(counts, 1u, memory_order_relaxed);
        if (opacity < -5.55f) atomic_fetch_add_explicit(counts + 1, 1u, memory_order_relaxed);
    }
    if (!isfinite(z2) || pixels <= 0.f) return;
    float limit = log(max(1.e-7f, z2 * pixels / f));
    float3 s = g[i].logs.xyz;
    if (max(s.x, max(s.y, s.z)) > limit) {
        g[i].logs.xyz = min(s, float3(limit));
        atomic_fetch_add_explicit(counts + 2, 1u, memory_order_relaxed);
    }
}
