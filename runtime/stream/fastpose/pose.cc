// Calibrated P3P + independent RANSAC and reprojection refinement.
// Coordinates use the pinhole SIMPLE_RADIAL camera, positive camera Z.
#include <algorithm>
#include <cmath>
#include <cstdint>
#include <vector>
#include <cstring>
using namespace std;
namespace {
struct Vec {
    double x,y,z;
    Vec operator-(Vec b)const {return {x-b.x,y-b.y,z-b.z};}
    Vec operator+(Vec b)const {return {x+b.x,y+b.y,z+b.z};}
    Vec operator*(double s)const {return {s*x,s*y,s*z};}
    double dot(Vec b)const {return x*b.x+y*b.y+z*b.z;}
    Vec cross(Vec b)const {return {y*b.z-z*b.y,z*b.x-x*b.z,x*b.y-y*b.x};}
    double sq()const {return dot(*this);}
    Vec unit()const {return *this*(1/sqrt(sq()));}
};
struct Mat {
    Vec x,y,z;
    Vec operator*(Vec v)const {return {x.dot(v),y.dot(v),z.dot(v)};}
    Mat T()const {return {{x.x,y.x,z.x},{x.y,y.y,z.y},{x.z,y.z,z.z}};}
};
struct Pose {Mat R;Vec t;};
struct Pt {double x,y;};
struct Lens {double f,cx,cy,k;};
struct Data{
    const Vec* X;const Pt* uv;Lens K;
    Vec ray(int i)const {
        double x=(uv[i].x-K.cx)/K.f, y=(uv[i].y-K.cy)/K.f;
        double a=(x*x+y*y)*K.k,s=1;
        for(int q=0;q<4;++q)s=1/(1+a*s*s);
        return Vec{x*s,y*s,1}.unit();
    }
    double err(Pose const& c,int i)const {
        Vec v=c.R*X[i]+c.t;
        if(!(v.z>0.))return 1e10;
        double x=v.x/v.z,y=v.y/v.z,g=K.f*(1+K.k*(x*x+y*y));
        double a=x*g+K.cx-uv[i].x,b=y*g+K.cy-uv[i].y;
        return a*a+b*b;
    }
};
Mat frame(Vec u,Vec v){
    Vec a=u.unit(),c=u.cross(v).unit();
    return {a,c.cross(a),c};
}
double cubic(double a,double b,double c){
    // Largest real root of x^3+a*x^2+b*x+c.
    double h=a/3,p=b/3-h*h,q=(c+h*(2*h*h-b))*.5,d=q*q+p*p*p;
    if(d>0){
        double v=cbrt(-q-copysign(sqrt(d),q));
        return v-p/v-h;
    }
    if(p>=0)return -h;
    double r=sqrt(-p);
    return 2*r*cos(acos(clamp(q/(p*r),-1.,1.))/3)-h;
}
int quartic(const double* c,double* out){
    if(abs(c[4])<1.e-11)return 0;
    double d=1/c[4],h=.25*c[3]*d,b=c[2]*d,e=c[1]*d;
    double p=b-6*h*h,q=e-2*h*(b-4*h*h),r=c[0]*d-h*(e-h*(b-3*h*h));
    double w=cubic(2*p,p*p-4*r,-q*q);
    if(!(w>0.))return 0;
    double s=sqrt(w),y=q/s;
    int n=0;
    for(int j:{-1,1}){
        double disc=-w-2*p+2*j*y;
        if(disc<0.)continue;
        double m=-h-.5*j*s,t=.5*sqrt(disc);
        out[n++]=m+t;out[n++]=m-t;
    }
    return n;
}
int p3p(Data const& d,int i,int j,int k,Pose* result){
    // Ratios x=depth2/depth1 and y=depth3/depth1 satisfy
    // D=x^2-2*a*x+1, y^2-2*b*y+1=u*D, y*L=N.
    double ij=(d.X[i]-d.X[j]).sq(),ik=(d.X[i]-d.X[k]).sq(),jk=(d.X[j]-d.X[k]).sq();
    if(ik>ij && ik>=jk){swap(j,k);swap(ij,ik);}
    else if(jk>ij){swap(i,k);swap(ij,jk);}
    Vec A=d.X[i],B=d.X[j],C=d.X[k],ab=B-A,ac=C-A;
    if(ab.cross(ac).sq()<=1.e-10*ij*ij)return 0;
    Vec f=d.ray(i),g=d.ray(j),h=d.ray(k);
    double a=f.dot(g),b=f.dot(h),c=g.dot(h);
    double u=ik/ij,v=jk/ij;
    double N[]={1+v-u,-2*a*(v-u),v-u-1},L[]={2*b,-2*c,0},P[]={1-u,2*a*u,-u};
    double s[5]={},roots[4];
    for(int p=0;p<3;p++)for(int q=0;q<3;q++){
        s[p+q]+=N[p]*(N[q]-2*b*L[q]);
        if(p+q<4)s[p+q]+=P[p]*(q==0?L[0]*L[0]:q==1?2*L[0]*L[1]:L[1]*L[1]);
        else s[p+q]+=P[p]*L[1]*L[1];
    }
    Mat world=frame(ab,ac);
    int nr=quartic(s,roots),n=0;
    for(int p=0;p<nr;p++){
        double x=roots[p];
        if(!(x>0.))continue;
        double y=(N[0]+x*(N[1]+x*N[2]))/(L[0]+x*L[1]);
        if(!(y>0.))continue;
        for(int it=0;it<2;it++){
            double D=1+x*(x-2*a);
            double F=1+y*(y-2*b)-u*D,G=x*x+y*(y-2*c*x)-v*D;
            double Fx=-u*(x-a),Fy=y-b,Gx=x-c*y-v*(x-a),Gy=y-c*x;
            double z=.5/(Fx*Gy-Fy*Gx);
            x-=(Gy*F-Fy*G)*z;y-=(Fx*G-Gx*F)*z;
        }
        if(!(x>0. && y>0.))continue;
        double D=1+x*(x-2*a);
        if(!(D>0.))continue;
        Vec e=g*x-f,l=h*y-f;
        if(abs(l.sq()-u*D)>D*1.e-5||abs((l-e).sq()-v*D)>D*1.e-5)continue;
        Mat camera=frame(e,l);
        // R = camera^T * world.
        Mat W=world.T(),T=camera.T();
        Mat R={W*T.x,W*T.y,W*T.z};
        Vec t=f*sqrt(ij/D)-R*A;
        result[n++]={R,t};
    }
    return n;
}
struct Rng {
    uint32_t x;
    int pick(unsigned n){x^=x<<13;x^=x>>17;x^=x<<5;return int(uint64_t(x)*n>>32);}
};
int gather(Data const& d,Pose const& c,int n,int* ids,double max_e){
    int m=0;
    for(int i=0;i<n;i++)if(d.err(c,i)<max_e)ids[m++]=i;
    return m;
}
int robust(Data const& d,int n,int need,int* ids,Pose& c){
    Rng rng{uint32_t(n)*1253u+80179};
    int screen[48];
    for(int& i:screen)i=rng.pick(n);
    int best=0;double score=0;
    int limit=450;
    for(int it=0;it<limit;it++){
        int a=rng.pick(n),b,cid;
        do b=rng.pick(n);while(b==a);
        do cid=rng.pick(n);while(cid==a||cid==b);
        Pose cand[4];
        int count=p3p(d,a,b,cid,cand);
        for(int p=0;p<count;p++){
            auto& M=cand[p];int hits=0;
            for(int i:screen)if(d.err(M,i)<16.)hits++;
            if(hits<max(2,int(18.*best/n)))continue;
            int votes=0;double value=0;
            for(int i=0;i<n;i++){
                double e=d.err(M,i);
                if(e<16.){votes++;value+=1.-e*.03125;}
            }
            if(value<=score)continue;
            best=votes;score=value;c=M;
            double ratio=double(best)/n;
            if(ratio>.20)limit=min(limit,max(10,int(ceil(-9.21/log1p(-ratio*ratio*ratio)))));
        }
    }
    return best>=max(6,need/2)?gather(d,c,n,ids,16.):0;
}
bool refine(Data const& d,int m,const int* ids,Pose& c){
    auto lens=d.K;
    double cost=1e60;
    Pose backup=c;
    for(int it=0;it<5;it++){
        double H[6][7]={};
        double sum=0.;
        for(int j=0;j<m;j++){
            int i=ids[j];
            Vec v=c.R*d.X[i]+c.t;
            if(!(v.z>0.))return false;
            double z=1/v.z,x=v.x*z,y=v.y*z,f=lens.f,r=lens.k;
            double g=f*(1+r*(x*x+y*y));
            double dx=d.uv[i].x-lens.cx-x*g,dy=d.uv[i].y-lens.cy-y*g;
            sum+=dx*dx+dy*dy;
            double a=g+2*f*r*x*x,b=2*f*r*x*y,e=g+2*f*r*y*y;
            double h=x*a+y*b,k=x*b+y*e;
            double J[]={-b-y*h,a+x*h,x*b-y*a,z*a,z*b,-z*h,dx};
            double K[]={-e-y*k,b+x*k,x*e-y*b,z*b,z*e,-z*k,dy};
            for(int u=0;u<6;u++)for(int t=u;t<7;t++)
                H[u][t]+=J[u]*J[t]+K[u]*K[t];
        }
        if(sum>=cost){c=backup;return true;}
        if(cost-sum<sum*1.e-7)return true;
        cost=sum;
        for(int u=0;u<6;u++){
            H[u][u]*=1.000001;
            if(!(H[u][u]>1.e-18))return false;
            for(int t=u+1;t<6;t++){
                double s=H[u][t]/H[u][u];
                for(int k=t;k<7;k++)H[t][k]-=H[u][k]*s;
            }
        }
        double p[6];
        for(int u=5;u>=0;--u){
            double b=H[u][6];
            for(int t=u+1;t<6;t++)b-=H[u][t]*p[t];
            p[u]=b/H[u][u];
        }
        Vec w={p[0],p[1],p[2]},t={p[3],p[4],p[5]};
        if(w.sq()<1.e-18 && t.sq()<1.e-18)break;
        double q=sqrt(w.sq()),A=q>0?sin(q)/q:1,B=q>0?(1-cos(q))/(q*q):.5;
        auto rot=[&](Vec v){Vec u=w.cross(v);return v+u*A+w.cross(u)*B;};
        Mat T=c.R.T();
        backup=c;
        c={Mat{rot(T.x),rot(T.y),rot(T.z)}.T(),rot(c.t)+t};
    }
    return true;
}
}
extern "C" int solve_pose(int n,int w,int h,int need,Vec* X,Pt* uv,Lens* lens,
        Pose* camera,int* sel,double* med,int* cells){
    if(n<need||need<6||!(lens->f>0.))return 0;
    Data d{X,uv,*lens};Pose c;
    int m=robust(d,n,need,sel,c);
    for(double e:{16.,9.}){
        if(m<max(6,need/2)||!refine(d,m,sel,c))return 0;
        m=gather(d,c,n,sel,e);
    }
    if(m<need||m<n*.12)return 0;
    unsigned mask=0;
    vector<double> residual(m);
    for(int j=0;j<m;++j){
        int i=sel[j];
        residual[j]=d.err(c,i);
        int col=clamp(int(4*uv[i].x/w),0,3),row=clamp(int(3*uv[i].y/h),0,2);
        mask|=1u<<(4*row+col);
    }
    *cells=__builtin_popcount(mask);
    if(*cells<3)return 0;
    auto mid=residual.begin()+m/2;
    nth_element(residual.begin(),mid,residual.end());
    *med=sqrt(m%2?*mid:.5*(*mid+*max_element(residual.begin(),mid)));
    *camera=c;
    return m;
}

// Same voting and tie order as native.cc::collect. Sparse-set membership
// (slot < n && pp[slot] == p) avoids clearing an O(map size) array per pose.
// Each worker owns scratch, and the actual observations belong to the caller.
extern "C" int collect_pose(int m,int k,int stride,int nx,int rows,int nxy,int use_float,
        const int* ref,const int* match,const int* map,const Vec* xyz,const void* xy,
        int* jj,int* pp,Vec* X,Pt* uv){
    if(m<1 || m>64 || k>stride || k<1 || nx<0)return -1;
    thread_local vector<int> slots,scores;
    if(int(slots.size())<nx)slots.resize(nx);
    if(int(scores.size())<k)scores.resize(k);
    const int* refs[64];
    for(int r=0;r<m;++r){
        if(ref[r]<0 || ref[r]>=rows)return -1;
        refs[r]=map+size_t(ref[r])*stride;
    }
    int n=0;
    for(int j=0;j<k;++j){
        int ids[64],votes[64],cnt=0,best=-1,score=0;
        for(int r=0;r<m;++r){
            int v=match[r*k+j];
            if(!v)continue;
            int i=v&65535;
            if(i>=stride)return -1;
            int p=refs[r][i];
            if(p<0)continue;
            if(p>=nx)return -1;
            int a=0;while(a<cnt && ids[a]!=p)++a;
            if(a==cnt){ids[cnt]=p;votes[cnt++]=0;}
            votes[a]+=65536+(v>>16);
            if(votes[a]>score){score=votes[a];best=p;}
        }
        if(best<0)continue;
        if(j>=nxy)return -1;
        int slot=slots[best];
        if(slot>=n || pp[slot]!=best){
            slot=slots[best]=n++;
            pp[slot]=best;
            X[slot]=xyz[best];
        }else if(score<=scores[slot])continue;
        jj[slot]=j;
        scores[slot]=score;
        if(use_float){
            const auto* p=static_cast<const float*>(xy)+2*j;
            uv[slot]={p[0],p[1]};
        }else uv[slot]=static_cast<const Pt*>(xy)[j];
    }
    return n;
}
