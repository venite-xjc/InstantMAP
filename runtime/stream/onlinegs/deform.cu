// Apply the sparse map correction to the dense model. A splat has no
// permanent training-view ID after densification. Blend the most relevant
// previous frusta using angle and distance, and transport through each lens.
#include <cuda_runtime.h>
struct View {float r0[9],c0[3],r1[9],c1[3],q[4],scale,pad[3];};
__device__ inline float dotr(const float*r,float x,float y,float z){
    return r[0]*x+r[1]*y+r[2]*z;
}
__global__ void adjust(int n,int m,float hx,float hy,float ratio,float k0,float k1,
                       const View *__restrict__ views,const float3* xyz,float* out){
    int i=blockIdx.x*blockDim.x+threadIdx.x;
    if(i>=n)return;
    float3 p=xyz[i];
    constexpr int L=4;
    float cost[L]={1.e30f,1.e30f,1.e30f,1.e30f};int ids[L]={-1,-1,-1,-1};
    for(int a=0;a<m;++a){
        const View &v=views[a];
        float x=p.x-v.c0[0],y=p.y-v.c0[1],z=p.z-v.c0[2];
        float d=dotr(v.r0+6,x,y,z);
        if(d<=1.e-6f)continue;
        float u=dotr(v.r0,x,y,z)*hx/d,w=dotr(v.r0+3,x,y,z)*hy/d;
        float a2=fmaxf(u*u,w*w);
        if(a2>1.12f)continue;
        float c=(x*x+y*y+z*z+1.e-8f)*(1.f+.36f*a2);
        if(c>=cost[L-1])continue;
        int id=a;
        #pragma unroll
        for(int j=0;j<L;++j){
            float old=cost[j];int before=ids[j];
            bool better=c<old;
            cost[j]=better?c:old;ids[j]=better?id:before;
            c=better?old:c;id=better?before:id;
        }
    }
    float *dst=out+8*i;
    float sum=0,x1=0,y1=0,z1=0,qw=0,qx=0,qy=0,qz=0,sc=0;
    #pragma unroll
    for(int j=0;j<L;++j){
        if(ids[j]<0)break;
        const View &v=views[ids[j]];
        float x=p.x-v.c0[0],y=p.y-v.c0[1],z=p.z-v.c0[2];
        float D=dotr(v.r0+6,x,y,z);
        float X=dotr(v.r0,x,y,z),Y=dotr(v.r0+3,x,y,z);
        float r=(X*X+Y*Y)/(D*D),b=ratio*(1.f+k0*r);
        float t=b;
        #pragma unroll
        for(int k=0;k<3;++k)t=b/fmaxf(.7f,1.f+k1*r*t*t);
        X*=t;Y*=t;
        float w=cost[0]/cost[j];
        w*=w;
        x1+=w*(v.c1[0]+v.scale*(v.r1[0]*X+v.r1[3]*Y+v.r1[6]*D));
        y1+=w*(v.c1[1]+v.scale*(v.r1[1]*X+v.r1[4]*Y+v.r1[7]*D));
        z1+=w*(v.c1[2]+v.scale*(v.r1[2]*X+v.r1[5]*Y+v.r1[8]*D));
        sc+=w*v.scale*t;
        qw+=w*v.q[0];qx+=w*v.q[1];qy+=w*v.q[2];qz+=w*v.q[3];
        sum+=w;
    }
    if(sum==0){
        const View &v=views[m];
        dst[0]=v.c1[0]+v.scale*dotr(v.r0,p.x,p.y,p.z);
        dst[1]=v.c1[1]+v.scale*dotr(v.r0+3,p.x,p.y,p.z);
        dst[2]=v.c1[2]+v.scale*dotr(v.r0+6,p.x,p.y,p.z);
        dst[3]=logf(v.scale);
        for(int k=0;k<4;++k)dst[4+k]=v.q[k];
        return;
    }
    dst[0]=x1/sum;dst[1]=y1/sum;dst[2]=z1/sum;dst[3]=logf(sc/sum);
    float r=rsqrtf(qw*qw+qx*qx+qy*qy+qz*qz);
    dst[4]=qw*r;dst[5]=qx*r;dst[6]=qy*r;dst[7]=qz*r;
}
extern "C" int transport(int n,int m,float hx,float hy,float ratio,float k0,float k1,
                         const View *views,const float3* xyz,float* out,cudaStream_t stream){
    if(n<=0||m<=0||!views||!xyz||!out)return -1;
    adjust<<<(n+127)/128,128,0,stream>>>(n,m,hx,hy,ratio,k0,k1,views,xyz,out);
    return int(cudaGetLastError());
}
