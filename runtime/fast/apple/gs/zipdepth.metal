// InstantPGSR V2 disparity supervision. Maps contain calibrated inverse Z
// in units of scene extent, ordered by training UID (not the image file index).
struct ZipSettings {
    uint w, h, count, side;
    float weight, patch, localMix, plane, coarse;
    uint ids[4];
};

inline float zipTarget(device const half *src, uint x, uint y,
                       constant Params &p, constant ZipSettings &z) {
    float u = max(0.f, (float(x)+.5f)*float(z.w)/float(p.w)-.5f);
    float v = max(0.f, (float(y)+.5f)*float(z.h)/float(p.h)-.5f);
    uint l = min(uint(u), z.w-2), t = min(uint(v), z.h-2);
    float dx = min(1.f, u-float(l)), dy = min(1.f, v-float(t));
    src += t*z.w+l;
    float a=src[0], b=src[1], c=src[z.w], d=src[z.w+1];
    float low=min(min(a,b),min(c,d)), high=max(max(a,b),max(c,d));
    if (!(low>0.f && high<1.3f*low)) return 0.f;
    float top = fma(b-a,dx,a), bottom = fma(d-c,dx,c);
    return fma(bottom-top,dy,top);
}
inline float zipGlobal(float depth, float target, float alpha) {
    float t = 1.f/(1.f+depth*target);
    float r = 2.f-4.f*t;
    return (4.f*alpha)*target*t*t*r*rsqrt(r*r+.0004f);
}
inline float4 zipReduce(float4 value, threadgroup float4 *partial, uint lane, uint group) {
    value = simd_sum(value);
    if (!lane) partial[group] = value;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    float4 total = simd_sum(lane<8 ? partial[lane] : float4(0));
    threadgroup_barrier(mem_flags::mem_threadgroup);
    return total;
}

// A 256-thread group handles one 16x16 patch or four rows per lane in a
// 32x32 parent. Dispatch the two scales in sequence to avoid shared writes.
kernel void zipLoss(device const float *depth [[buffer(0)]],
                    device const float4 *rgb [[buffer(1)]],
                    device const half *maps [[buffer(2)]],
                    device float *gz [[buffer(3)]],
                    constant Params &p [[buffer(4)]],
                    constant PlaneParams &pg [[buffer(9)]],
                    constant ZipSettings &z [[buffer(10)]],
                    uint2 block [[threadgroup_position_in_grid]],
                    uint tid [[thread_index_in_threadgroup]],
                    uint lane [[thread_index_in_simdgroup]],
                    uint group [[simdgroup_index_in_threadgroup]]) {
    uint wh=p.w*p.h, columns=(p.w+z.side-1)/z.side, s=block.y;
    uint bx=block.x%columns*z.side, by=block.x/columns*z.side;
    uint v=pgView(s,pg), n=z.side==16 ? 1u : 4u;
    device const half *src=maps+z.ids[v]*z.w*z.h;
    float4 moments=0;
    float2 center=0;
    float X[4], Y[4], W[4], U[4], V[4], anchor[4];
    uint index[4];
    threadgroup float4 partial[8];
    for (uint j=0; j<n; ++j) {
        uint x=bx+tid%z.side, y=by+(tid+j*256)/z.side;
        bool inside=x<p.w && y<p.h;
        uint i=y*p.w+x;
        float d=inside ? depth[s*wh+i] : 0.f;
        float a=inside ? 1.f-rgb[v*wh+i].w : 0.f;
        float target=inside ? zipTarget(src,x,y,p,z) : 0.f;
        bool good=a>=.5f && d>1.e-5f && target>0.f && isfinite(a) && isfinite(d) && isfinite(target);
        index[j]=inside ? i : wh;
        X[j]=good ? 1.f/d : 0.f;
        Y[j]=good ? target : 0.f;
        W[j]=good ? a : 0.f;
        U[j]=(float(x&31)-15.5f)/16.f;
        V[j]=(float(y&31)-15.5f)/16.f;
        anchor[j]=good ? zipGlobal(d,target,a) : 0.f;
        moments+=float4(W[j],float(good),W[j]*X[j],W[j]*Y[j]);
        center+=W[j]*float2(U[j],V[j]);
    }
    bool multi=z.localMix>0.f;
    if (!multi && z.patch==0.f) {
        if (index[0]<wh) gz[s*wh+index[0]]=z.weight*anchor[0];
        return;
    }
    moments=zipReduce(moments,partial,lane,group);
    float imass=1.f/max(moments.x,1.e-8f);
    uint area=min(z.side,p.w-bx)*min(z.side,p.h-by);
    bool reliable=moments.y>=16.f && moments.y*2>=float(area) && moments.x>0.f;
    float2 xy=moments.zw*imass, uv=0;
    if (multi) uv=zipReduce(float4(center,0,0),partial,lane,group).xy*imass;
    float4 cov=0, fit=0;
    for (uint j=0;j<n;++j) {
        float x=X[j]-xy.x, y=Y[j]-xy.y, u=U[j]-uv.x, v=V[j]-uv.y;
        cov+=W[j]*float4(x*x,y*y,x*y,u*u);
        fit+=W[j]*float4(u*v,v*v,x*u,x*v);
    }
    cov=zipReduce(cov,partial,lane,group);
    if (multi) fit=zipReduce(fit,partial,lane,group);
    float scale2=max(1.e-12f,xy.y*xy.y), eps=max(1.e-12f,.000625f*scale2);
    float xx=cov.x*imass, yy=cov.y*imass, cross=cov.z*imass;
    float rho=(cross+eps)/(xx+eps), signal=yy/(yy+eps);
    float strength=.04f*rsqrt((xx+eps)*(yy+eps));
    float slopeU=0.f, slopeV=0.f, plane=0.f;
    if (multi && reliable && z.plane>0.f) {
        float det=cov.w*fit.y-fit.x*fit.x;
        if (det>1.e-7f*moments.x*moments.x) {
            slopeU=(fit.y*fit.z-fit.x*fit.w)/det;
            slopeV=(cov.w*fit.w-fit.x*fit.z)/det;
            float mse=max(0.f,xx-imass*(fit.z*slopeU+fit.w*slopeV));
            float flat=1.f-signal;
            plane=z.plane*flat*flat*rsqrt(scale2*(mse+.0001f*scale2));
        }
    }
    for (uint j=0;j<n;++j) {
        if (index[j]>=wh) continue;
        uint i=s*wh+index[j];
        float dx=X[j]-xy.x, dy=Y[j]-xy.y;
        float corr=strength*(dy-dx*rho), factor=W[j]*X[j]*X[j];
        if (!multi) {
            float g=reliable ? anchor[j]+z.patch*signal*(factor*corr-anchor[j]) : anchor[j];
            gz[i]=z.weight*g;
        } else {
            float error=dx-slopeU*(U[j]-uv.x)-slopeV*(V[j]-uv.y);
            float g=reliable ? factor*(z.localMix*(.30f+.70f*signal)*corr-plane*error) : 0.f;
            if (z.side==16) gz[i]=z.weight*((1.f-z.localMix)*anchor[j]+(1.f-z.coarse)*g);
            else gz[i]+=z.weight*z.coarse*g;
        }
    }
}
