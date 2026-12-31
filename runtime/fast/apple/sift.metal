// Apple GPU adaptation of gpu/graph.cu and gpu/selected.cuh. The detector,
// orientation and descriptor equations derive from CudaSift (MIT, copyright
// 2017 Mårten Björkman). See ../gpu/vendor/LICENSE, included with this port.
#include <metal_stdlib>
using namespace metal;
constant uint kLimit=32768;
struct Level { int w,h,offset,oct; };
struct Pyramid {
    Level levels[5];
    float gaussian[5][8][5];
    float low[5], down[3], threshold;
};
struct Feature {
    float x,y,scale,score,angle,secondary;
    uint level,order;
};

kernel void grayscale(device const packed_uchar3 *rgb [[buffer(0)]],
                      device float *dst [[buffer(1)]],
                      constant uint &count [[buffer(2)]],
                      uint i [[thread_position_in_grid]]) {
    if(i<count) {
        float3 c = float3(uchar3(rgb[i]));
        dst[i] = fma(.299f,c.x,fma(.587f,c.y,.114f*c.z));
    }
}

// Separable low pass (radius 4) and octave decimation (radius 2).
kernel void blur_axis(device const float *src [[buffer(0)]],
                      device float *dst [[buffer(1)]],
                      constant Pyramid &p [[buffer(2)]],
                      constant uint2 &op [[buffer(3)]],
                      uint i [[thread_position_in_grid]]) {
    uint l=op.x; bool horizontal=op.y==0;
    Level out=p.levels[l], prev=p.levels[l?l-1:0];
    int w=out.w, h=horizontal ? prev.h : out.h;
    if(i>=uint(w*h))return;
    int x=int(i)%w,y=int(i)/w;
    int k=(horizontal?x:y)*(l?2:1);
    int limit=(horizontal?prev.w:prev.h)-1;
    int stride=horizontal?1:w;
    int base=horizontal?(l?prev.offset:0)+y*prev.w:x;
    constant float *filter=l?p.down:p.low;
    float center=src[base+stride*k],s=center*filter[0];
    if(l){
        float outer=src[base+max(0,k-2)*stride]+src[base+min(limit,k+2)*stride];
        float inner=src[base+max(0,k-1)*stride]+src[base+min(limit,k+1)*stride];
        // ScaleDown orders its horizontal and vertical taps differently.
        s=horizontal ? fma(filter[0],center,fma(filter[1],inner,filter[2]*outer))
                     : fma(filter[1],inner,fma(filter[2],outer,s));
    }else{
        for(int j=1;j<=4;j++)
            s=fma(filter[j],src[base+max(0,k-j)*stride]+src[base+min(limit,k+j)*stride],s);
    }
    dst[(horizontal?0:out.offset)+i]=s;
}

// Eight Gaussian levels per octave yield seven adjacent differences.
kernel void laplace(device const float *pyr [[buffer(0)]],
                    device float *dog [[buffer(1)]],
                    constant Pyramid &p [[buffer(2)]],
                    constant uint &l [[buffer(3)]],
                    uint2 g [[threadgroup_position_in_grid]],
                    uint t [[thread_index_in_threadgroup]]) {
    Level d=p.levels[l];
    threadgroup float tmp[8][136];
    int x=int(128*g.x+t), y=int(g.y), sx=clamp(x-4,0,d.w-1);
    float v[5];
    v[0]=pyr[d.offset+y*d.w+sx];
    for(int j=1;j<=4;j++)
        v[j]=pyr[d.offset+max(0,y-j)*d.w+sx]+pyr[d.offset+min(d.h-1,y+j)*d.w+sx];
    for(int k=0;k<8;k++){
        constant float *f=p.gaussian[l][k];
        float a=v[0]*f[0];
        for(int j=1;j<=4;j++)a=fma(f[j],v[j],a);
        tmp[k][t]=a;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if(t>=128 || x>=d.w)return;
    float prev=0;
    for(int k=0;k<8;k++){
        constant float *f=p.gaussian[l][k];
        float b=f[0]*tmp[k][t+4];
        for(int j=1;j<=4;j++)b=fma(f[j],tmp[k][t+4-j]+tmp[k][t+4+j],b);
        if(k)dog[((k-1)*d.h+y)*d.w+x]=b-prev;
        prev=b;
    }
}

// One SIMD group per 30 x 8 tile/scale, including the original pre-filter cap.
kernel void extrema(device const float *dog [[buffer(0)]],
                    device Feature *points [[buffer(1)]],
                    device atomic_uint *counter [[buffer(2)]],
                    constant Pyramid &p [[buffer(3)]],
                    constant uint &l [[buffer(4)]],
                    uint2 g [[threadgroup_position_in_grid]],
                    uint lane [[thread_index_in_simdgroup]]) {
    Level d=p.levels[l];
    int w=d.w,h=d.h,size=w*h,scale=int(g.x%5),x=int(g.x/5)*30+int(lane);
    uint hits=0;
    if(lane<30 && x>0 && x<w-1) {
        for(uint j=0;j<8;j++){
            int y=int(g.y*8+j);
            if(y<=0 || y>=h-1)continue;
            device const float *ptr=dog+(scale+1)*size+y*w+x;
            float val=ptr[0];
            if(abs(val)<=p.threshold)continue;
            float mn=val,mx=val;
            bool strict=true;
            for(int u=-1;u<=1;u++)for(int v=-1;v<=1;v++){
                int off=u*size+v*w;
                float a=ptr[off-1], b=ptr[off+1];
                float lo=min(a,b),hi=max(a,b);
                if(u || v){lo=min(lo,ptr[off]);hi=max(hi,ptr[off]);}
                mn=min(mn,lo);mx=max(mx,hi);
                strict=strict && (val>0?val>hi:val<lo);
            }
            if(strict && (val==mx || val==mn))hits|=1u<<j;
        }
    }
    uint pos=simd_prefix_exclusive_sum(popcount(hits));
    for(uint j=0;j<8 && pos<32;j++){
        if(!(hits&(1u<<j)))continue;
        pos++;
        int y=int(g.y*8+j);
        device const float *a=dog+(scale+1)*size+y*w+x;
        float val=a[0], dxx=2*val-a[-1]-a[1], dyy=2*val-a[-w]-a[w];
        float dxy=.25f*(a[w+1]+a[-w-1]-a[-w+1]-a[w-1]);
        float tr=dxx+dyy, det=dxx*dyy-dxy*dxy;
        if(!(tr*tr<10.f*det))continue;
        float dx=.5f*(a[1]-a[-1]),dy=.5f*(a[w]-a[-w]),ds=.5f*(a[-size]-a[size]);
        float dss=2*val-a[size]-a[-size];
        float dxs=.25f*(a[size+1]+a[-size-1]-a[-size+1]-a[size-1]);
        float dys=.25f*(a[size+w]+a[-size-w]-a[size-w]-a[-size+w]);
        float ixx=dyy*dss-dys*dys,ixy=dys*dxs-dxy*dss,ixs=dxy*dys-dyy*dxs;
        float inv=1.f/(ixx*dxx+ixy*dxy+ixs*dxs);
        float iyy=dxx*dss-dxs*dxs,iys=dxy*dxs-dxx*dys;
        float ox=inv*(ixx*dx+ixy*dy+ixs*ds),oy=inv*(ixy*dx+iyy*dy+iys*ds);
        float os=inv*(ixs*dx+iys*dy+det*ds);
        if(abs(ox)>.5f || abs(oy)>.5f || abs(os)>.5f) {
            ox=dx/dxx;oy=dy/dyy;os=ds/dss;
        }
        float sc=exp2(float(scale)/5.f)*exp2(os*.2f);
        float score=abs(val+.5f*(dx*ox+dy*oy+ds*os))*sqrt(min(sc*float(1u<<l),10.f));
        if(!isfinite(score) || !isfinite(sc) || !(sc>0))continue;
        uint id=atomic_fetch_add_explicit(counter,1u,memory_order_relaxed);
        if(id<kLimit)points[id]=Feature{float(x)+ox,float(y)+oy,sc,score,0,-1,l,
                                      uint((scale*h+y)*w+x)};
    }
}

// CUDA's unnormalized texture reads use half-pixel centers. Coordinates
// here already have that 0.5 subtracted. Quantize the bilinear phase to 1/256.
inline float sample_at(device const float *pyr, Level d, float2 xy) {
    float2 v=clamp(xy,float2(0),float2(d.w-1,d.h-1));
    int2 b=int2(v);
    float2 f=rint((v-float2(b))*256.f)*(1.f/256.f);
    int i=d.offset+b.y*d.w+b.x;
    int dx=b.x<d.w-1, dy=b.y<d.h-1?d.w:0;
    return mix(mix(pyr[i],pyr[i+dx],f.x),mix(pyr[i+dy],pyr[i+dy+dx],f.x),f.y);
}

inline float interp_peak(threadgroup float *bins,int i) {
    float next=bins[(i+1)&31],prev=bins[(i+31)&31];
    float pk=i+.5f*(next-prev)/(2.f*bins[i]-next-prev);
    return 11.25f*(pk<0?pk+32.f:pk);
}

kernel void orientations(device const float *pyr [[buffer(0)]],
                         device Feature *points [[buffer(1)]],
                         device const uint *counter [[buffer(2)]],
                         constant Pyramid &p [[buffer(3)]],
                         uint i [[threadgroup_position_in_grid]],
                         uint t [[thread_index_in_threadgroup]]) {
    if(i>=counter[0])return;
    Feature pt=points[i];Level d=p.levels[pt.level];
    threadgroup int bins[121];
    threadgroup float mag[121],hist[32],smooth[32];
    if(t<121) {
        float2 delta=float2(int(t%11)-5,int(t/11)-5);
        float2 xy=float2(pt.x,pt.y)+delta;
        float gx=sample_at(pyr,d,xy+float2(1,0))-sample_at(pyr,d,xy-float2(1,0));
        float gy=sample_at(pyr,d,xy+float2(0,1))-sample_at(pyr,d,xy-float2(0,1));
        int bin=int(16.f*atan2(gy,gx)/3.1416f+16.5f);
        bins[t]=bin>31?0:bin;
        float inv=-1.f/(4.5f*pt.scale*pt.scale);
        mag[t]=sqrt(gx*gx+gy*gy)*exp(inv*delta.x*delta.x)*exp(inv*delta.y*delta.y);
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if(t<32){
        float v=0;
        for(int k=0;k<121;k++)if(bins[k]==int(t))v+=mag[k];
        hist[t]=v;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if(t<32)smooth[t]=6.f*hist[t]+4.f*(hist[(t+31)&31]+hist[(t+1)&31])+hist[(t+30)&31]+hist[(t+2)&31];
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if(t==0){
        int first=-1,second=-1;float a=0,b=0;
        for(int k=0;k<32;k++){
            float v=smooth[k];
            if(v<=smooth[(k+31)&31] || v<smooth[(k+1)&31])continue;
            if(v>a){second=first;b=a;first=k;a=v;}
            else if(v>b){second=k;b=v;}
        }
        if(first>=0)points[i].angle=interp_peak(smooth,first);
        // graph.cu consumes counter[10], not the last octave's secondary angles.
        if(pt.level && second>=0 && b>.8f*a)points[i].secondary=interp_peak(smooth,second);
    }
}

inline float descriptor_angle(float y,float x) {
    float ax=abs(x),ay=abs(y);
    if(max(ax,ay)==0)return 0;
    float a=min(ax,ay)/max(ax,ay),s=a*a;
    float r=((-0.0464964749f*s+0.15931422f)*s-0.327622764f)*s*a+a;
    if(ay>ax)r=1.57079637f-r;
    if(x<0)r=3.14159274f-r;
    return y<0?-r:r;
}

kernel void descriptors(device const float *pyr [[buffer(0)]],
                        device const Feature *points [[buffer(1)]],
                        device uchar *out [[buffer(2)]],
                        constant Pyramid &p [[buffer(3)]],
                        uint i [[threadgroup_position_in_grid]],
                        uint t [[thread_index_in_threadgroup]]) {
    Feature pt=points[i];Level d=p.levels[pt.level];
    float theta=(2.f*3.1415f/360.f)*pt.angle;
    float2 ex=float2(cos(theta),sin(theta)),ey=float2(-ex.y,ex.x);
    threadgroup float mag[256],ang[256],sums[4],sums2[4];
    for(uint j=t;j<256;j+=128){
        float x=float(j%16)-7.5f,y=float(j/16)-7.5f;
        float2 xy=float2(pt.x,pt.y)+.75f*pt.scale*(x*ex+y*ey);
        float dx=sample_at(pyr,d,xy+ex)-sample_at(pyr,d,xy-ex);
        float dy=sample_at(pyr,d,xy+ey)-sample_at(pyr,d,xy-ey);
        mag[j]=exp(-y*y/128.f)*exp(-x*x/128.f)*sqrt(dx*dx+dy*dy);
        ang[j]=4.f/3.1415f*descriptor_angle(dy,dx)+4.f;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    // One thread per histogram bin, gathering the 8x8 support instead of
    // contending on floating-point atomics.
    int bx=int(t/8)%4,by=int(t/32),ba=int(t%8);
    float value=0.f;
    for(int y=max(0,4*by-2);y<=min(15,4*by+5);y++){
        float wy=1.f-abs((float(y)-1.5f)*.25f-float(by));
        for(int x=max(0,4*bx-2);x<=min(15,4*bx+5);x++){
            float wx=1.f-abs((float(x)-1.5f)*.25f-float(bx));
            int j=16*y+x,bin=int(ang[j]);float f=ang[j]-float(bin);
            float a=(bin==ba?1.f-f:0.f)+((bin<7?bin+1:0)==ba?f:0.f);
            value+=a*(wy*(wx*mag[j]));
        }
    }
    float total=simd_sum(value*value);
    if((t&31)==0)sums[t/32]=total;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    total=sums[0]+sums[1]+sums[2]+sums[3];
    value=min(.2f,value*rsqrt(max(1.e-30f,total)));
    total=simd_sum(value*value);
    if((t&31)==0)sums2[t/32]=total;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    total=sums2[0]+sums2[1]+sums2[2]+sums2[3];
    value*=rsqrt(max(1.e-30f,total));
    out[i*128+t]=uchar(clamp(value*512.f+.5f,0.f,255.f));
}
