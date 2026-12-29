// The same eight IRLS steps and dense point Schur complement as ../position.cc.
// Compile with -O3 -march=native -DNDEBUG -fopenmp -I/usr/include/eigen3.
// Define POSITION_SERIAL_LLT for Eigen's original serial factorization.
#define EIGEN_DONT_PARALLELIZE
#include <Eigen/Dense>
#include <algorithm>
#include <cmath>
#include <vector>
#ifdef _OPENMP
#include <omp.h>
#endif

namespace {
using V = Eigen::Vector3d;
using M = Eigen::Matrix3d;
using Rows = Eigen::Matrix<double,Eigen::Dynamic,3,Eigen::RowMajor>;
using Dense = Eigen::MatrixXd;
using Vector = Eigen::VectorXd;
struct Observation { int point, index; };

bool solve(Dense& S, Vector& rhs, int threads) {
    const int d = int(S.rows());
#ifndef POSITION_SERIAL_LLT
    if (d >= 480 && threads > 1) {
        // Right-looking Cholesky. Each worker owns one block column of
        // the trailing matrix. Implicit barriers separate the three steps.
        constexpr int tile = 64;
        bool ok = true;
        #pragma omp parallel num_threads(threads)
        {
            for (int p=0; p<d; p+=tile) {
                const int b = std::min(tile,d-p);
                #pragma omp single
                {
                    Eigen::LLT<Dense> diag(S.block(p,p,b,b));
                    ok = diag.info() == Eigen::Success;
                    if (ok) S.block(p,p,b,b) = diag.matrixL();
                }
                if (!ok) break;
                // Solve L_pp L_ip^T = S_ip^T for the panel.
                #pragma omp for schedule(static)
                for (int i=p+b; i<d; i+=tile) {
                    auto panelT = S.block(i,p,std::min(tile,d-i),b).transpose();
                    S.block(p,p,b,b).triangularView<Eigen::Lower>().solveInPlace(panelT);
                }
                // Update S_ij -= L_ip L_jp^T. Computing the complete
                // diagonal tile keeps each update a single rectangular GEMM.
                #pragma omp for schedule(static,1)
                for (int j=p+b; j<d; j+=tile) {
                    const int width = std::min(tile,d-j);
                    S.block(j,j,d-j,width).noalias() -=
                        S.block(j,p,d-j,b)*S.block(j,p,width,b).transpose();
                }
            }
        }
        if (!ok) return false;
        S.triangularView<Eigen::Lower>().solveInPlace(rhs);
        S.transpose().triangularView<Eigen::Upper>().solveInPlace(rhs);
        return rhs.allFinite();
    }
#endif
    Eigen::LLT<Dense> llt(S);
    if (llt.info()!=Eigen::Success) return false;
    llt.solveInPlace(rhs);
    return rhs.allFinite();
}
}  // namespace

extern "C" int position(int n, int m, const int* offset, const int* id,
                        double* directions, double* centers, double* points) {
    if (n<3 || n>4096 || m<=0 || offset[0] || offset[m]<=0) return 1;
    const int count=offset[m];
    Eigen::Map<Rows> ray(directions,count,3), C(centers,n,3), X(points,m,3);
    C.setZero(); X.setZero();
    int threads = 1;
#ifdef _OPENMP
    if (count>=2048) threads = std::min(8,omp_get_max_threads());
#endif
    // Stable grouping by camera gives each block row a unique writer,
    // without replicating the dense system for every thread. Preserve the
    // order of landmarks and observations within each camera.
    std::vector<int> starts(n+1,0);
    bool ordered = true;
    for (int p=0; p<m; ++p) {
        if (offset[p]>=offset[p+1] || offset[p+1]>count) return 1;
        for (int k=offset[p]; k<offset[p+1]; ++k) {
            if (id[k]<0 || id[k]>=n) return 2;
            ++starts[id[k]+1];
            if (k>offset[p] && id[k]<=id[k-1]) ordered = false;
        }
    }
    for (int i=0; i<n; ++i) starts[i+1]+=starts[i];
    std::vector<int> next=starts;
    std::vector<Observation> work(count);
    for (int p=0; p<m; ++p)
        for (int k=offset[p]; k<offset[p+1]; ++k)
            work[next[id[k]]++]={p,k};
    #pragma omp parallel for num_threads(threads) schedule(static) if(threads>1)
    for (int i=0; i<count; ++i) ray.row(i).normalize();
    std::vector<M> W(count), inv(m);
    std::vector<V> b(count), target(m);
    std::vector<double> lengths(count);
    Dense S=Dense::Zero(3*n,3*n);
    Vector rhs(3*n);
    const double prior[]={.05,.005,.0006,.00012,.00003,.00001,.000004,.000003};
    const double cutoff[]={1.,.14,.065,.04,.025,.018,.014,.012};
    for (int iter=0; iter<8; ++iter) {
        const double lambda=prior[iter];
        #pragma omp parallel num_threads(threads) if(threads>1)
        {
            // Tracks are stored longest first, so distribute small groups
            // round-robin instead of assigning all long tracks to one core.
            #pragma omp for schedule(static,32)
            for (int p=0; p<m; ++p) {
                M A=M::Zero();
                V t=V::Zero();
                for (int k=offset[p]; k<offset[p+1]; ++k) {
                    const V u=ray.row(k);
                    const V delta=X.row(p)-C.row(id[k]);
                    const double d=iter ? u.dot(delta) : 1.;
                    const double depth=std::clamp(d,.15,4.);
                    const double e=(delta-u*d).squaredNorm()/(depth*depth);
                    double weight=iter ? 1./(1.+e/(cutoff[iter]*cutoff[iter])) : 1.;
                    if (iter>=2) weight/=depth*depth;
                    if (d<=0.) weight*=.003;
                    weight=std::max(weight,1e-6);
                    W[k]=weight*(M::Identity()-(1.-lambda)*(u*u.transpose()));
                    b[k]=weight*lambda*depth*u;
                    A+=W[k]; t+=b[k];
                }
                inv[p]=A.inverse();
                target[p]=t;
            }
            std::vector<M> row(n);
            #pragma omp for schedule(dynamic,4)
            for (int a=0; a<n; ++a) {
                for (int c=0; c<=a; ++c) row[c].setZero();
                V r=V::Zero();
                for (int q=starts[a]; q<starts[a+1]; ++q) {
                    const int p=work[q].point, k=work[q].index;
                    const M R=W[k]*inv[p];
                    r+=R*target[p]-b[k];
                    row[a]+=W[k];
                    // tracks.cc yields strictly increasing camera IDs.
                    // For other callers retain the original lower test.
                    const int last=ordered ? k+1 : offset[p+1];
                    for (int l=offset[p]; l<last; ++l) {
                        const int c=id[l];
                        if (ordered || c<=a) row[c].noalias()-=R*W[l];
                    }
                }
                rhs.segment<3>(3*a)=r;
                for (int c=0; c<=a; ++c) S.block<3,3>(3*a,3*c)=row[c];
            }
        }
        S.diagonal().array()+=1e-9;
        if (!solve(S,rhs,threads)) return 3;
        C=Eigen::Map<const Rows>(rhs.data(),n,3);
        #pragma omp parallel for schedule(static,32) num_threads(threads) if(threads>1)
        for (int p=0; p<m; ++p) {
            V t=target[p];
            for (int k=offset[p]; k<offset[p+1]; ++k)
                t.noalias()+=W[k]*C.row(id[k]).transpose();
            X.row(p)=inv[p]*t;
            for (int k=offset[p]; k<offset[p+1]; ++k)
                lengths[k]=std::min(3.,(X.row(p)-C.row(id[k])).norm());
        }
        // Serial sum maintains the reference normalization order.
        double avg=0;
        for (double v:lengths) avg+=v;
        if (!(avg>1.e-8)) return 4;
        C*=count/avg; X*=count/avg;
    }
    return 0;
}
