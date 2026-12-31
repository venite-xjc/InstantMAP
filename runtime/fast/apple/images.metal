// InstantGS v10 shared_rgb.cu (resolution 1) and pyramid8.cu.
// The input here is RGB from the Apple decoder. CUDA uses interleaved BGR.
#include <metal_stdlib>
using namespace metal;
struct Image {uint w,h,ow,oh,taps;};

kernel void rectify(device const packed_uchar3 *src [[buffer(0)]],
                    device const uint2 *map [[buffer(1)]],
                    device uchar *dst [[buffer(2)]],
                    constant Image &s [[buffer(3)]],
                    uint2 grid [[thread_position_in_grid]]) {
    uint idx=grid.x,plane=s.w*s.h;
    if(idx>=plane)return;
    uint2 q=map[idx];
    uint j=grid.y*plane+q.x;
    int dx=int(q.y&63u),dy=int(q.y>>6);
    int3 a=int3(uchar3(src[j])),b=int3(uchar3(src[j+1]));
    int3 c=int3(uchar3(src[j+s.w])),d=int3(uchar3(src[j+s.w+1]));
    int3 u=a*32+(b-a)*dx,l=c*32+(d-c)*dx;
    int3 v=(u*32+(l-u)*dy+512)>>10;
    // Full-resolution stream images arrive as BGR directly from the tracker.
    if(s.taps==0)v=v.zyx;
    uint out=grid.y*3*plane+idx;
    dst[out]=uchar(v.x);
    dst[out+plane]=uchar(v.y);
    dst[out+plane*2]=uchar(v.z);
}

// Read directly from full-resolution data at both scales. Keep horizontal
// and vertical FP32 fused multiply-adds in CUDA's tap order.
kernel void pyramid(device const uchar *src [[buffer(0)]],
                    device const float *weights [[buffer(1)]],
                    device const float *normalized [[buffer(2)]],
                    device uchar *dst [[buffer(3)]],
                    constant Image &s [[buffer(4)]],
                    uint2 grid [[thread_position_in_grid]]) {
    uint plane=s.ow*s.oh,idx=grid.x;
    if(idx>=plane)return;
    uint x=idx%s.ow,y=idx/s.ow+s.ow,stride=s.ow+s.oh;
    uint left=uint(weights[x]),top=uint(weights[y]);
    float v=0.f;
    for(uint j=0;j<s.taps;j++){
        uint base=(grid.y*s.h+min(s.h-1,top+j))*s.w;
        float row=0.f;
        for(uint i=0;i<s.taps;i++){
            uint pixel=src[base+min(s.w-1,left+i)];
            row=fma(normalized[pixel],weights[x+(i+1)*stride],row);
        }
        v=fma(row,weights[y+(j+1)*stride],v);
    }
    float q=clamp(v,0.f,1.f)*255.f;
    dst[grid.y*plane+idx]=uchar(q+.5f);
}
