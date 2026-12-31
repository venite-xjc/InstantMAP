
// Stream-only angular regularization, onlinegs/stability.cu. Each channel
// uses the stored quantization exponent, including in partial blocks.
kernel void liveProject(device Gaussian *rows [[buffer(0)]],
                        device const char *exponents [[buffer(1)]],
                        constant uint &n [[buffer(2)]],
                        constant float &strength [[buffer(3)]],
                        uint i [[thread_position_in_grid]]) {
    if (i >= n) return;
    device Gaussian &g = rows[i];
    g.sh[0] = packed_float3(clamp(float3(g.sh[0]), -2.08f, 2.08f));
    for (uint j=0; j<15; ++j) {
        float3 c = g.sh[j+1];
        float y = (c.x+c.y+c.z)/3.f;
        float upper = j<3 ? .55f : .33f;
        float m = clamp(y*(1.f-.045f*strength),-upper,upper);
        float keep = 1.f-strength*(j<3 ? .48f : .66f);
        float bound = j<3 ? .13f : .078f;
        float3 value = m+clamp((c-y)*keep,-bound,bound);
        for (uint k=0;k<3;++k) {
            int e = exponents[(i/32)*45+j*3+k];
            value[k] = rint(clamp(value[k]*pow2i(-e),-127.f,127.f))*pow2i(e);
        }
        g.sh[j+1] = packed_float3(value);
    }
}

// Free-space votes from onlinegs/stability.cu. Unlike the offline scale
// guard, one nearby measurement vetoes attenuation.
kernel void liveVotes(device Gaussian *g [[buffer(0)]],
                      device const GuardPose *poses [[buffer(1)]],
                      device const float *depths [[buffer(2)]],
                      device atomic_uint *counts [[buffer(3)]],
                      constant uint4 &shape [[buffer(4)]],
                      constant float4 &values [[buffer(5)]],
                      uint i [[thread_position_in_grid]]) {
    if (i>=shape.x || g[i].pos.w < -5.f) return;
    float3 p=g[i].pos.xyz;
    uint w=shape.z,h=shape.w,W=(w+31)/32,H=(h+31)/32,conflict=0;
    for (uint j=0;j<shape.y;++j) {
        device const GuardPose &v=poses[j];
        float z=dot(float3(v.rows[2]),p)+v.translation.z;
        if (!(z>.2f)) continue;
        float a=values.x/z;
        float u=(dot(float3(v.rows[0]),p)+v.translation.x)*a+.5f*w;
        float y=(dot(float3(v.rows[1]),p)+v.translation.y)*a+.5f*h;
        if (!(u>=0 && u<w && y>=0 && y<h)) continue;
        float d=depths[(j*H+uint(y)/32)*W+uint(u)/32];
        if (!(d>0)) continue;
        if (z<.72f*d) ++conflict;
        else if (z>.87f*d && z<1.17f*d) return;
    }
    if (conflict>=3) {
        g[i].pos.w=max(-8.f,g[i].pos.w-(conflict>=6 ? 2.8f : 1.35f));
        atomic_fetch_add_explicit(counts,1u,memory_order_relaxed);
    }
}
