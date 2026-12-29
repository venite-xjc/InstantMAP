// Stable counting scatter. The track lengths have already been validated
// during color aggregation. Avoid sorting a second copy of the observations.
#include <cstdint>
#include <vector>
#include <algorithm>

extern "C" int pack(int n,int k,int m,int total,const int* ids,const int* lengths,
    const int* sizes,const double* const* xy,int* offsets,int* obs,double* uv) {
    if(n<1 || k<1 || m<1 || total<1) return 1;
    offsets[0]=0;
    for(int p=0;p<m;++p) {
        if(lengths[p]<2 || lengths[p]>total-offsets[p]) return 2;
        offsets[p+1]=offsets[p]+lengths[p];
    }
    if(offsets[m]!=total) return 3;
    std::vector<int> next(offsets,offsets+m);
    for(int i=0;i<n;++i) {
        if(sizes[i]<0 || sizes[i]>k) return 4;
        for(int j=0;j<k;++j) {
            int p=ids[i*k+j];
            if(p==-1) continue;
            if(p<0 || p>=m || j>=sizes[i]) return 5;
            int a=next[p]++;
            if(a>=offsets[p+1]) return 6;
            obs[2*a]=i; obs[2*a+1]=p;
            uv[2*a]=xy[i][2*j]; uv[2*a+1]=xy[i][2*j+1];
        }
    }
    return std::equal(next.begin(),next.end(),offsets+1) ? 0 : 7;
}
