#include <vector>
#include <algorithm>
#include <numeric>
#include <cmath>
#include <cstdio>
// Merge consistent feature observations and pick long tracks until each
// camera has enough support. The full set remains available to triangulate.
extern "C" int tracks(int n,int k,int total,const int* links,int target,int longest,
                      int* offsets,int *out){
    int count=n*k;
    std::vector<int> parent(count,-1);
    auto root=[&](int a){
        while(parent[a]>=0){
            int b=parent[a];
            if(parent[b]>=0)parent[a]=parent[b];
            a=b;
        }
        return a;
    };
    for(int l=0;l<total;l++){
        int u=links[2*l],v=links[2*l+1];
        if(u<0||v<0||u>=count||v>=count)return -1;
        int a=root(u),b=root(v);
        if(a==b)continue;
        if(parent[a]>parent[b])std::swap(a,b);
        parent[a]+=parent[b];parent[b]=a;
    }
    std::vector<int> order,starts(count,-1),data(count);
    int used=0;
    for(int i=0;i<count;i++)if(parent[i]<=-3 && parent[i]>=-longest){
        order.push_back(i);
        used-=parent[i];starts[i]=used;
    }
    for(int i=0;i<count;i++){
        int a=root(i);
        if(starts[a]>=0)data[--starts[a]]=i;
    }
    std::sort(order.begin(),order.end(),[&](int a,int b){
        if(parent[a]!=parent[b])return parent[a]<parent[b];
        return a<b;
    });
    int points=0,num=0;
    std::vector<int> per(n,0);
    offsets[0]=0;
    for(int a:order){
        int len=-parent[a],s=starts[a];
        bool need=false,good=true;
        for(int j=0;j<len;j++){
            int im=data[s+j]/k;
            if(j>0 && im==data[s+j-1]/k)good=false;
            if(per[im]<target)need=true;
        }
        if(!good||!need)continue;
        for(int j=0;j<len;j++){
            int id=data[s+j];
            ++per[id/k];out[num++]=id;
        }
        offsets[++points]=num;
    }
    return points;
}
