// Per-view IRLS on the sparse SfM tracks. No per-camera host readbacks.
namespace pgsr {
__global__ void zipPairs(float2* pairs,const __half* maps,int w,int h,const int* ids,int m,
                         const float* xyz,int points,const float* poses,float fx,float fy,float extent){
    int k=blockDim.x*blockIdx.x+threadIdx.x, v=blockIdx.y;
    if(k>=m)return;
    int i=v*m+k,id=ids[i];
    pairs[i]=make_float2(0.f,0.f);
    if(id<0||id>=points)return;
    const auto p=xyz+3*id,t=poses+12*v;
    float z=t[8]*p[0]+t[9]*p[1]+t[10]*p[2]+t[11];
    if(!(z>0.f))return;
    float x=(t[0]*p[0]+t[1]*p[1]+t[2]*p[2]+t[3])*fx/z;
    float y=(t[4]*p[0]+t[5]*p[1]+t[6]*p[2]+t[7])*fy/z;
    if(!(fabsf(x)<.995f&&fabsf(y)<.995f))return;
    x=(.5f+x*.5f)*w-.5f; y=(.5f+y*.5f)*h-.5f;
    int l=int(x),u=int(y);
    if(x<0.f||y<0.f||l+1>=w||u+1>=h)return;
    const __half* src=maps+(v*h+u)*w+l;
    float dx=x-l,dy=y-u;
    // A zero raw disparity is invalid. Do not blend it into a valid track.
    float tl=__half2float(src[0]),tr=__half2float(src[1]);
    float bl=__half2float(src[w]),br=__half2float(src[w+1]);
    if(!(tl>0.f && tr>0.f && bl>0.f && br>0.f))return;
    float a=tl*(1.f-dx)+tr*dx;
    float b=bl*(1.f-dx)+br*dx;
    float pred=a+(b-a)*dy,target=extent/z;
    if(isfinite(pred)&&isfinite(target))pairs[i]=make_float2(pred,target);
}
__device__ inline float zipSum(float x,float* shared){
    int lane=threadIdx.x%32, warp=threadIdx.x/32;
    for(int i=16;i;i>>=1)x+=__shfl_down_sync(0xffffffff,x,i);
    if(lane==0)shared[warp]=x;
    __syncthreads();
    x=lane<8?shared[lane]:0.f;
    for(int i=4;i;i>>=1)x+=__shfl_down_sync(0xffffffff,x,i);
    return __shfl_sync(0xffffffff,x,0);
}
__global__ void zipFit(float2* coeff,const float2* pairs,int m) {
    __shared__ float temp[8][8];
    const float2* row=pairs+blockIdx.x*m;
    float a=0,b=0,mx=0,my=0,vx=0,vy=0,cov=0;
    int n=0;
    // Recenter on the previous mean before accumulating second moments.
    for(int it=0;it<4;++it){
        float sum=0,sx=0,sy=0,sxx=0,syy=0,sxy=0;
        for(int j=threadIdx.x;j<m;j+=256){
            float2 p=row[j];
            if(p.y<=0)continue;
            if(!it)++n;
            float r=(p.x*a+b-p.y)/fmaxf(1.e-6f,p.y+.05f*my);
            float wt=it?1.f/(1.f+r*r*156.25f):1.f;
            float x=p.x-mx,y=p.y-my;
            sum+=wt; sx+=wt*x; sy+=wt*y;
            sxx+=wt*x*x; syy+=wt*y*y; sxy+=wt*x*y;
        }
        float inv=1.f/fmaxf(1.f,zipSum(sum,temp[0]));
        float x=zipSum(sx,temp[1])*inv,y=zipSum(sy,temp[2])*inv;
        vx=zipSum(sxx,temp[3])*inv-x*x;
        vy=zipSum(syy,temp[4])*inv-y*y;
        cov=zipSum(sxy,temp[5])*inv-x*y;
        mx+=x; my+=y;
        a=cov/fmaxf(1.e-12f,vx);
        b=my-a*mx;
        __syncthreads();
    }
    int support=0;
    for(int j=threadIdx.x;j<m;j+=256){
        float2 p=row[j];
        if(p.y>0 && fabsf(p.x*a+b-p.y)<.15f*fmaxf(1.e-6f,p.y+.05f*my))++support;
    }
    float count=zipSum(n,temp[6]), ok=zipSum(support,temp[7]);
    if(!threadIdx.x){
        bool use=count>=16 && ok>=.55f*count && vx>1.e-10f && vy>1.e-5f*my*my &&
                 cov>.4f*sqrtf(vx*vy) && a>0 && isfinite(a+b);
        coeff[blockIdx.x]=use?make_float2(a,b):make_float2(0,0);
    }
}
__global__ void zipCalibrate(__half* maps,const float2* coeff,int pixels){
    int k=blockIdx.x*blockDim.x+threadIdx.x, v=blockIdx.y;
    if(k>=pixels)return;
    int i=v*pixels+k;
    // A positive fitted shift must never turn missing depth into a target.
    float raw=__half2float(maps[i]);
    float inv=raw*coeff[v].x+coeff[v].y;
    maps[i]=__float2half_rn((raw>0.f && inv>1.e-4f && inv<1.e3f)?inv:0.f);
}
void zip_align(void* maps,int n,int w,int h,const int* ids,int m,const float* xyz,int points,
               const float* poses,float fx,float fy,float extent,void* pairs,void* coeff,cudaStream_t stream){
    auto pred=static_cast<__half*>(maps);
    auto samples=static_cast<float2*>(pairs),ab=static_cast<float2*>(coeff);
    zipPairs<<<dim3((m+255)/256,n),256,0,stream>>>(samples,pred,w,h,ids,m,xyz,points,poses,fx,fy,extent);
    zipFit<<<n,256,0,stream>>>(ab,samples,m);
    zipCalibrate<<<dim3((w*h+255)/256,n),256,0,stream>>>(pred,ab,w*h);
}
}
