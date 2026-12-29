// Global positions from unit bearing vectors and known camera rotations.
// Per iteration: eliminate each landmark, solve for the camera centers, then
// recover landmarks. A decaying depth prior avoids the all-zero solution.
#include <Eigen/Dense>
#include <vector>
#include <cmath>
#include <algorithm>

using V=Eigen::Vector3d;
using M=Eigen::Matrix3d;
using Rows=Eigen::Matrix<double,Eigen::Dynamic,3,Eigen::RowMajor>;
extern "C" int position(int n, int m, const int* offset, const int* id,
                        double* directions, double* centers, double* points) {
    if(n<3 || n>4096 || m<=0)return 1;
    Eigen::Map<Rows> ray(directions,offset[m],3), C(centers,n,3), X(points,m,3);
    C.setZero(); X.setZero();
    const int count=offset[m];
    std::vector<M> W(count), inv(m);
    std::vector<V> b(count), target(m);
    for(int i=0;i<count;++i){
        if(id[i]<0 || id[i]>=n)return 2;
        ray.row(i).normalize();
    }
    Eigen::MatrixXd S(3*n,3*n);
    Eigen::VectorXd rhs(3*n);
    const double prior[]={.05,.005,.0006,.00012,.00003,.00001,.000004,.000003};
    const double cutoff[]={1.,.14,.065,.04,.025,.018,.014,.012};
    for(int iter=0;iter<8;++iter){
        const double lambda=prior[iter];
        S.setZero();
        rhs.setZero();
        for(int p=0;p<m;++p){
            const int begin=offset[p], end=offset[p+1];
            M A=M::Zero();
            V t=V::Zero();
            for(int k=begin;k<end;k++){
                const V u=ray.row(k);
                const V delta=X.row(p)-C.row(id[k]);
                const double d=iter ? u.dot(delta) : 1.;
                const double depth=std::clamp(d,.15,4.);
                const double e=(delta-u*d).squaredNorm()/(depth*depth);
                double weight=iter ? 1./(1.+e/(cutoff[iter]*cutoff[iter])) : 1.;
                if(iter>=2) weight/=depth*depth;
                if(d<=0.)weight*=.003;
                weight=std::max(weight,1e-6);
                W[k]=weight*(M::Identity()-(1.-lambda)*(u*u.transpose()));
                b[k]=weight*lambda*depth*u;
                A+=W[k]; t+=b[k];
            }
            inv[p]=A.inverse();
            target[p]=t;
            for(int k=begin;k<end;k++){
                const int a=id[k]*3;
                const M R=W[k]*inv[p];
                rhs.segment<3>(a)+=R*t-b[k];
                S.block<3,3>(a,a)+=W[k];
                for(int l=begin;l<end;l++){
                    const int c=id[l]*3;
                    if(c<=a) S.block<3,3>(a,c).noalias()-=R*W[l];
                }
            }
        }
        // Damped, minimum-norm translation gauge.
        S.diagonal().array()+=1e-9;
        const Eigen::VectorXd sol=S.llt().solve(rhs);
        if(!sol.allFinite())return 3;
        C=Eigen::Map<const Rows>(sol.data(),n,3);
        for(int p=0;p<m;p++){
            V t=target[p];
            for(int k=offset[p];k<offset[p+1];k++)
                t.noalias()+=W[k]*C.row(id[k]).transpose();
            X.row(p)=inv[p]*t;
        }
        double avg=0;
        for(int p=0;p<m;p++)
            for(int k=offset[p];k<offset[p+1];k++)
                avg+=std::min(3.,(X.row(p)-C.row(id[k])).norm());
        if(!(avg>1.e-8))return 4;
        C*=count/avg; X*=count/avg;
    }
    return 0;
}
