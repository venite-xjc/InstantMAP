// SIMPLE_RADIAL undistortion, area downsampling and BGR8 -> planar RGB8.
// The map is shared across the entire scene. No full-size remapped stack.
#include <cuda_runtime.h>
#include <cstdint>

namespace {
using U8 = unsigned char;

// The pixel convention matches initUndistortRectifyMap(..., CV_16SC2).
// Pack the first byte offset and two 5-bit subpixel fractions. At the
// right/bottom edge, select the last pixel using fraction 32.
__global__ void build_map(int2 *map, int w, int h, double f, double cx,
                          double cy, double k, double new_f) {
    int x = blockIdx.x * blockDim.x + threadIdx.x;
    int y = blockIdx.y * blockDim.y + threadIdx.y;
    if (x >= w || y >= h) return;
    double a = (x - (w-1)*0.5) / new_f, b = (y - (h-1)*0.5) / new_f;
    double scale = 1.0 + k*(a*a + b*b);
    int qx = __double2int_rn(32.0*(f*(a*scale) + (cx-0.5)));
    int qy = __double2int_rn(32.0*(f*(b*scale) + (cy-0.5)));
    qx = max(0, min(qx, (w-1)*32));
    qy = max(0, min(qy, (h-1)*32));
    int ix = min(qx >> 5, w-2), iy = min(qy >> 5, h-2);
    map[y*w+x] = make_int2(3*(iy*w+ix), ((qy-iy*32)<<6) | (qx-ix*32));
}

__device__ __forceinline__ int blend(int a, int b, int c, int d, int wx, int wy) {
    int upper = a*32 + (b-a)*wx, lower = c*32 + (d-c)*wx;
    return (upper*32 + (lower-upper)*wy + 512) >> 10;
}

__device__ __forceinline__ int3 pixel(const U8 *src, int pitch, int2 sample) {
    const U8 *p = src + sample.x;
    const U8 *q = p + pitch;
    int dx = sample.y & 63, dy = sample.y >> 6;
    return make_int3(blend(p[2],p[5],q[2],q[5],dx,dy),
                     blend(p[1],p[4],q[1],q[4],dx,dy),
                     blend(p[0],p[3],q[0],q[3],dx,dy));
}

// Output pixel i covers [i*input/output, (i+1)*input/output).
// Keep the boundaries as integer numerators to handle odd dimensions.
struct Span {
    int lo, hi, left, right, unit;
    __device__ Span(int i, int input, int output) {
        int a=i*input, b=a+input;
        lo=a/output; hi=(b-1)/output;
        left=(lo+1)*output-a;
        right=b-hi*output;
        unit=output;
    }
    __device__ __forceinline__ int weight(int i) const {
        return i==lo ? left : i==hi ? right : unit;
    }
};

template<int scale>
__global__ void sample_images(const U8 *__restrict__ images,
                              const int2 *__restrict__ map,
                              U8 *__restrict__ rgb, const int *__restrict__ order, int w,int h,int ow,int oh) {
    int x=blockIdx.x*blockDim.x+threadIdx.x, y=blockIdx.y*blockDim.y+threadIdx.y;
    if (x>=ow || y>=oh) return;
    int plane=ow*oh;
    const U8 *src=images+size_t(order ? order[blockIdx.z] : blockIdx.z)*3*w*h;
    U8 *out=rgb+size_t(blockIdx.z)*3*plane+y*ow+x;
    int3 sum=make_int3(0,0,0);
    if constexpr (scale>0) {
        #pragma unroll
        for (int j=0;j<scale;j++) {
            #pragma unroll
            for (int i=0;i<scale;i++) {
                int3 c=pixel(src,3*w,map[(y*scale+j)*w+x*scale+i]);
                sum.x+=c.x; sum.y+=c.y; sum.z+=c.z;
            }
        }
        constexpr int area=scale*scale;
        out[0]=(sum.x+area/2)/area;
        out[plane]=(sum.y+area/2)/area;
        out[plane*2]=(sum.z+area/2)/area;
    } else {
        // General INTER_AREA, including half scale on odd image sizes.
        Span xs(x,w,ow), ys(y,h,oh);
        float3 acc=make_float3(0,0,0);
        for (int j=ys.lo;j<=ys.hi;j++) {
            int3 row=make_int3(0,0,0);
            for (int i=xs.lo;i<=xs.hi;i++) {
                int3 c=pixel(src,3*w,map[j*w+i]);
                int wx=xs.weight(i);
                row.x+=wx*c.x; row.y+=wx*c.y; row.z+=wx*c.z;
            }
            float wy=float(ys.weight(j));
            acc.x+=row.x*wy; acc.y+=row.y*wy; acc.z+=row.z*wy;
        }
        float inv=1.f/float(w*h);
        out[0]=__float2int_rn(acc.x*inv);
        out[plane]=__float2int_rn(acc.y*inv);
        out[plane*2]=__float2int_rn(acc.z*inv);
    }
}
}

extern "C" int shared_rgb_ordered(const U8 *images, int2 *map, U8 *result, int n,
                          int w,int h,int ow,int oh,double f,double cx,
                          double cy,double k,double new_f,cudaStream_t stream,const int *order) {
    if (!images || !map || !result || n<1 || n>65535 || w<2 || h<2 ||
        ow<1 || oh<1 || ow>w || oh>h || w>32767 || h>32767 ||
        int64_t(w)*h*3>INT32_MAX) return int(cudaErrorInvalidValue);
    const dim3 block(32,8);
    const dim3 grid((ow+31)/32,(oh+7)/8,n);
    build_map<<<dim3((w+31)/32,(h+7)/8),block,0,stream>>>(map,w,h,f,cx,cy,k,new_f);
    auto err=cudaGetLastError();
    if (err!=cudaSuccess) return int(err);
    if (ow*2==w && oh*2==h)
        sample_images<2><<<grid,block,0,stream>>>(images,map,result,order,w,h,ow,oh);
    else if (ow==w && oh==h)
        sample_images<1><<<grid,block,0,stream>>>(images,map,result,order,w,h,ow,oh);
    else
        sample_images<0><<<grid,block,0,stream>>>(images,map,result,order,w,h,ow,oh);
    return int(cudaGetLastError());
}

// Preserve the original entry point for v6 and v7 callers.
extern "C" int shared_rgb(const U8 *images, int2 *map, U8 *result, int n,
                          int w,int h,int ow,int oh,double f,double cx,
                          double cy,double k,double new_f,cudaStream_t stream) {
    return shared_rgb_ordered(images,map,result,n,w,h,ow,oh,f,cx,cy,k,new_f,stream,nullptr);
}
