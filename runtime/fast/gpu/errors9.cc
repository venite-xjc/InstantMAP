// Reprojection diagnostics in point order, without gathering a 3x4 matrix per observation.
#include <cmath>
extern "C" int errors9(int n,int points,int count,const double* camera,const double* K,
                       const double* X,const int* obs,const int* off,const double* uv,double* errors){
    if(n<1 || points<1 || off[0] || off[points]!=count)return 1;
    for(int p=0;p<points;++p){
        if(off[p+1]<=off[p] || off[p+1]>count)return 2;
        double sum=0;
        const double* q=X+3*p;
        for(int j=off[p];j<off[p+1];++j){
            int c=obs[j*2];
            if(c<0 || c>=n || obs[j*2+1]!=p)return 3;
            const double* r=camera+c*12;
            auto project=[&](int i){return (r[i]*q[0]+r[i+1]*q[1]+r[i+2]*q[2])+r[i+3];};
            const double z=project(8);
            if(!(z>0.))return 4;
            const double a=project(0)/z,b=project(4)/z;
            const double f=K[0]*(1.+K[3]*(a*a+b*b));
            const double dx=f*a+K[1]-uv[2*j],dy=f*b+K[2]-uv[2*j+1];
            sum+=std::sqrt(dx*dx+dy*dy);
        }
        if(!std::isfinite(sum))return 5;
        errors[p]=sum/(off[p+1]-off[p]);
    }
    return 0;
}
