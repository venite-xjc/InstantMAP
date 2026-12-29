// Offsets describe complete tracks. Build the camera normal matrix of a scalar
// difference model after eliminating a free landmark in each track.
#include <cmath>
#include <algorithm>
#include <vector>
extern "C" int clique(int n,int m,int stride,const int* off,const int* obs,double *L,const double *R,double* score) {
    if(n<2||stride<1||m<1||off[0]!=0)return -1;
    for(int p=0;p<m;p++){
        const int a=off[p],b=off[p+1]; if(b-a<2||b-a>n)return -2;
        const double inv=1./(b-a);
        double mass=0;
        for(int k=a;k<b;k++){
            int i=obs[k]/stride;
            if(i<0||i>=n)return -3;
            for(int j=a;j<k;j++){
                int h=obs[j]/stride;
                if(h==i)return -4;
                if(R)mass+=R[n*i+h]*inv;
                else{
                    L[n*i+i]+=inv; L[n*h+h]+=inv;
                    L[n*i+h]-=inv; L[n*h+i]-=inv;
                }
            }
        }
        if(R)score[p]=mass;
    }
    return 0;
}

extern "C" int pick(int n,int m,int stride,int quota,const int* off,const int* obs,const int* order,int* selected) {
    std::vector<int> use(n);int num=0;
    for(int t=0;t<m;t++){
        int p=order[t];
        if(p<0||p>=m)return -1;
        bool need=false;
        for(int k=off[p];k<off[p+1];k++)if(use[obs[k]/stride]<quota){need=true;break;}
        if(!need)continue;
        selected[num++]=p;
        for(int k=off[p];k<off[p+1];k++)use[obs[k]/stride]++;
    }
    return num;
}

extern "C" void copy_prefix(int n,const int *old,const int *dest,const int* matches,int* out) {
    for(int p=0;p<n;p++)std::copy_n(matches+2*old[p],2*(dest[p+1]-dest[p]),out+2*dest[p]);
}

