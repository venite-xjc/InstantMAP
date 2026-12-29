// Independent stream adapter. Candidate locations are spaced on a rectified
// image grid. Keep reprojection-supported points with a photometric residual.
#include <cuda_runtime.h>
#include <math.h>
__global__ void seed(int w,int h,float f,float units,int n,int key,
                     const float3* points,const float* pose,const unsigned char* image,
                     const unsigned char* rendered,float* result) {
    const int sx=(w+9)/10;
    int i=blockIdx.x*blockDim.x+threadIdx.x;
    int u=10*(i%sx)+2+key%6, v=10*(i/sx)+2+(key*5)%6;
    if(u>=w||v>=h)return;
    int idx=u+v*w;
    int error=0;
    for(int j=0;j<3;j++)error+=abs(int(image[idx+j*w*h])-int(rendered[idx+j*w*h]));
    if(error<=57)return;
    float a=1.e20f,b=a,c=a,d0=0,d1=0,d2=0;
    for(int j=0;j<n;++j){
        float3 p=points[j];
        float x=u-p.x,y=v-p.y;
        float v2=x*x+y*y;
        if(v2>=c)continue;
        if(v2<a){c=b;d2=d1;b=a;d1=d0;a=v2;d0=p.z;}
        else if(v2<b){c=b;d2=d1;b=v2;d1=p.z;}
        else {c=v2;d2=p.z;}
    }
    if(a>11025.f || b>30625.f)return;
    float d=fmaxf(fminf(d0,d1),fminf(d2,fmaxf(d0,d1)));
    if(!(d>1.e-5f) || fabsf(d0-d)>.2f*d || fminf(fabsf(d1-d0),fabsf(d2-d0))>.25f*d)return;
    float *r=result+i*15;
    float X=(u+.5f-w*.5f)*(d/f)-pose[9],Y=(v+.5f-h*.5f)*(d/f)-pose[10],Z=d-pose[11];
    float scale=logf(fmaxf(d*5.5f*units/f,1.e-5f));
    #pragma unroll
    for(int j=0;j<3;++j) {
        r[j]=(X*pose[j]+Y*pose[j+3]+Z*pose[j+6])*units;
        r[4+j]=scale;
        r[11+j]=(float(image[idx+j*w*h])*(1.f/255)-.5f)*3.54490770f;
    }
    r[3]=-1.73460106f; // logit(0.15)
    r[7]=1.f;
    r[14]=float(error);
}
extern "C" int fill_seeds(int w,int h,float f,float units,int n,int key,const float3* points,
    const float* pose,const unsigned char* image,const unsigned char* rendered,float* out,cudaStream_t stream) {
    int cells=((w+9)/10)*((h+9)/10);
    if(n<3||cells<=0||f<=0)return -1;
    seed<<<(cells+127)/128,128,0,stream>>>(w,h,f,units,n,key,points,pose,image,rendered,out);
    return int(cudaGetLastError());
}
