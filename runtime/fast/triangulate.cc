// Re-use all geometrically verified matches after pose optimization.
// The output assignment is a compact zero-based point index per keypoint.
#include <Eigen/Dense>
#include <vector>
#include <numeric>
#include <cmath>
#include <algorithm>
using M=Eigen::Matrix3d;
using V=Eigen::Vector3d;
using XY=Eigen::Matrix<double,Eigen::Dynamic,2,Eigen::RowMajor>;
using XYZ=Eigen::Matrix<double,Eigen::Dynamic,3,Eigen::RowMajor>;
using Rot=Eigen::Matrix<double,3,3,Eigen::RowMajor>;

// All registered cameras belong to one component in the memory pipeline.
// The legacy wrapper below can also skip unregistered cameras.
extern "C" int connect_tracks(int n,int pitch,int nlinks,const int* pairs,int minimum,
                              int *start,int *links,const double* centers){
    const int count=n*pitch;
    std::vector<int> parent(count,-1);
    auto root=[&](int a){
        while(parent[a]>=0){
            int b=parent[a];
            if(parent[b]>=0)parent[a]=parent[b];
            a=b;
        }
        return a;
    };
    for(int k=0;k<nlinks;k++){
        int i=pairs[2*k], j=pairs[2*k+1];
        if(i<0 || j<0 || i>=count || j>=count)return -1;
        if(centers && (!std::isfinite(centers[3*(i/pitch)]) || !std::isfinite(centers[3*(j/pitch)])))continue;
        int a=root(i),b=root(j);
        if(a==b)continue;
        if(parent[b]<parent[a])std::swap(a,b);
        parent[a]+=parent[b];parent[b]=a;
    }
    std::vector<int> indices(count,-1);
    int candidates=0;
    int used=0;
    for(int i=0;i<count;i++)if(parent[i]<=-minimum && -parent[i]<=n*2){
        indices[i]=candidates;
        start[candidates++]=used;used-=parent[i];
    }
    start[candidates]=used;
    std::vector<int> offset(start,start+candidates);
    for(int i=0;i<count;i++){
        int p=indices[root(i)];
        if(p>=0)links[offset[p]++]=i;
    }
    return candidates;
}

// links is private scratch. Rejected observations are invalidated in-place.
extern "C" int solve_tracks(int n,int pitch,int candidates,const int* start,int* links,
    const double* xy,const double* K,const double* rotations,const double* centers,
    int* ids,double* xyz,double* err,int minimum,double threshold,int threads){
    const int count=n*pitch;
    const double f=K[0], radial=K[3];
    const Eigen::Vector2d pp(K[1],K[2]);
    const Eigen::Map<const XY> uv(xy,count,2);
    const Eigen::Map<const XYZ> C(centers,n,3);
    std::vector<M> R(n);
    for(int i=0;i<n;i++) R[i]=Eigen::Map<const Rot>(rotations+9*i);
    std::vector<V> results(candidates);
    std::vector<double> errors(candidates,-1);
    #pragma omp parallel for num_threads(threads) schedule(dynamic,256)
    for(int p=0;p<candidates;p++){
        const int first=start[p], len=start[p+1]-first;
        int* keys=links+first;
        std::vector<V> rays(len);
        for(int k=0;k<len;k++){
            int j=keys[k];
            const Eigen::Vector2d distorted=(uv.row(j).transpose()-pp)/f;
            Eigen::Vector2d pt=distorted;
            for(int l=0;l<3;l++)pt=distorted/(1.+radial*pt.squaredNorm());
            rays[k]=R[j/pitch].transpose()*V(pt[0],pt[1],1.).normalized();
        }
        V x=V::Zero();
        int active=len;
        for(int it=0;it<3;it++){
            M H=M::Zero(); V g=V::Zero();
            for(int k=0;k<len;k++)if(keys[k]>=0){
                const int id=keys[k]/pitch;
                const V c=C.row(id);
                const M A=M::Identity()-rays[k]*rays[k].transpose();
                const double w=it==0?1.:1./std::max(1.e-8,(x-c).squaredNorm());
                H+=A*w;g.noalias()+=w*(A*c);
            }
            x=H.ldlt().solve(g);
            if(!x.allFinite())break;
            double sum=0, angle=0;
            active=0;
            int prev=-1;
            V ray0=V::Zero();
            for(int k=0;k<len;k++)if(keys[k]>=0){
                const int id=keys[k]/pitch;
                const V z=R[id]*(x-C.row(id).transpose());
                const Eigen::Vector2d q=z.head<2>()/z.z();
                const double e=(f*(1.+radial*q.squaredNorm())*q+pp-uv.row(keys[k]).transpose()).norm();
                if(z.z()<=0 || !(e<=threshold*(it==0?3.:1.)) || id==prev){
                    keys[k]=-1;continue;
                }
                if(!active)ray0=rays[k];
                else angle=std::max(angle,ray0.cross(rays[k]).squaredNorm());
                prev=id;active++;sum+=e;
            }
            if(active<minimum || angle<0.000305)break;
            if(it==2){results[p]=x;errors[p]=sum/active;}
        }
    }
    int total=0;
    for(int p=0;p<candidates;p++)if(errors[p]>=0){
        for(int k=start[p];k<start[p+1];k++)
            if(links[k]>=0)ids[links[k]]=total;
        Eigen::Map<V>(xyz+3*total)=results[p];
        err[total++]=errors[p];
    }
    return total;
}

extern "C" int triangulate(int n,int pitch,int nlinks,const int* pairs,const double* xy,
    const double* K,const double* rotations,const double* centers,int* ids,
    double* xyz,double* err,int minimum,double threshold,int threads){
    std::vector<int> start(n*pitch/minimum+1), links(n*pitch);
    int candidates=connect_tracks(n,pitch,nlinks,pairs,minimum,start.data(),links.data(),centers);
    if(candidates<=0)return candidates;
    return solve_tracks(n,pitch,candidates,start.data(),links.data(),xy,K,rotations,centers,
                        ids,xyz,err,minimum,threshold,threads);
}
