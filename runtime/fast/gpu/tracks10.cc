// Same union order, visibility order and track selection as tracks.cc.
// Avoid sorting all candidate roots by using their bounded length as a key.
#include <algorithm>
#include <vector>
#include <climits>
extern "C" int tracks10(int n,int k,int total,const int* pairs,int quota,int cap,
                        int* off,int* out){
    if(n<3 || k<1 || n>INT_MAX/k || total<1 || total>INT_MAX/2 || cap<3 || quota<=0)return -1;
    const int size=n*k;
    cap=std::min(n,cap);
    std::vector<int> par(size,-1);
    auto root=[&](int i){
        while(par[i]>=0){
            int j=par[i];
            if(par[j]>=0)par[i]=par[j];
            i=j;
        }
        return i;
    };
    for(int q=0;q<2*total;q+=2){
        int a=pairs[q],b=pairs[q+1];
        if((unsigned)a>=(unsigned)size||(unsigned)b>=(unsigned)size)return -2;
        a=root(a); b=root(b);
        if(a==b)continue;
        if(par[a]>par[b])std::swap(a,b);
        par[a]+=par[b]; par[b]=a;
    }
    // A component longer than n necessarily has a duplicated camera.
    std::vector<std::vector<int>> bin(cap+1);
    std::vector<int> begin(size);
    int num=0;
    for(int i=0;i<size;++i){
        const int len=-par[i];
        if(len<3||len>cap)continue;
        num+=len;
        begin[i]=num;
        bin[len].push_back(i);
    }
    std::vector<int> data(num);
    for(int i=0;i<size;++i){
        if(par[i]==-1)continue;
        int r=root(i),len=-par[r];
        if(len>=3&&len<=cap)data[--begin[r]]=i;
    }
    int m=0,w=0;
    std::vector<int> per(n,0),cam(cap);
    off[0]=0;
    for(int len=cap;len>=3;--len)for(int r:bin[len]){
        const int* d=data.data()+begin[r];
        bool need=false,unique=true;
        for(int j=0;j<len;++j){
            int im=cam[j]=d[j]/k;
            if(j && im==cam[j-1]){unique=false;break;}
            need|=per[im]<quota;
        }
        if(!need||!unique)continue;
        for(int j=0;j<len;++j)++per[cam[j]];
        std::copy_n(d,len,out+w);
        w+=len; off[++m]=w;
    }
    return m;
}
