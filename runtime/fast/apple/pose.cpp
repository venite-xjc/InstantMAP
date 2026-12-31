// Double-precision calibrated pose refinement, one independent edge per worker.
#include <algorithm>
#include <cmath>
#include <dispatch/dispatch.h>
using std::min;
struct double3{double x,y,z;};
struct float4{float x,y,z,w;};
static double3 make_double3(double x,double y,double z){return {x,y,z};}
#include "build/solve/pose_math.inc"
static_assert(sizeof(Pose)==12*sizeof(double));

extern "C" int improve(int n,int obs,Pose* poses,const int *offsets,const float4 *uv,
                       double threshold,int* mask) {
    if(n<=0 || obs<=0 || offsets[0] || offsets[n]!=obs)return -1;
    dispatch_apply(n,DISPATCH_APPLY_AUTO,^(size_t i){
        fit<false>(i,poses,offsets,uv,threshold,mask,nullptr,0);
    });
    return 0;
}
extern "C" int improve_budget(int n,int obs,Pose* poses,const int *offsets,const float4 *uv,
                              double threshold,int* mask,int* updates,double epsilon){
    if(n<=0 || obs<=0 || offsets[0] || offsets[n]!=obs || epsilon<0)return -1;
    dispatch_apply(n,DISPATCH_APPLY_AUTO,^(size_t i){
        fit<true>(i,poses,offsets,uv,threshold,mask,updates,epsilon);
    });
    return 0;
}

// Use the same 32-lane summation and stable candidate order as pose.cu::choose.
extern "C" int select_pose(int n,int obs,int total,const float *matrices,const int *starts,
                           const int *offsets,const float4 *uv,float threshold,int *selected){
    if(n<=0 || offsets[0] || offsets[n]!=obs || starts[0] || starts[n]!=total)return -1;
    for(int i=0;i<n;i++)if(starts[i+1]<=starts[i] || starts[i+1]-starts[i]>16)return -2;
    dispatch_apply(n,DISPATCH_APPLY_AUTO,^(size_t i){
        float best=-1.f;
        int choice=starts[i];
        for(int j=starts[i];j<starts[i+1];j++){
            const float *f=matrices+9*j;
            float scores[32]={};
            for(int k=offsets[i];k<offsets[i+1];k++){
                float4 x=uv[k];
                float a=f[0]*x.x+f[1]*x.y+f[2],b=f[3]*x.x+f[4]*x.y+f[5];
                float c=f[0]*x.z+f[3]*x.w+f[6],d=f[1]*x.z+f[4]*x.w+f[7];
                float r=a*x.z+b*x.w+f[6]*x.x+f[7]*x.y+f[8];
                scores[(k-offsets[i])%32]+=fmaxf(0,1-r*r/(threshold*threshold*(a*a+b*b+c*c+d*d)+1.e-18f));
            }
            for(int step=16;step;step/=2)
                for(int lane=0;lane<step;lane++)scores[lane]+=scores[lane+step];
            if(scores[0]>best){best=scores[0];choice=j;}
        }
        selected[i]=choice;
    });
    return 0;
}
