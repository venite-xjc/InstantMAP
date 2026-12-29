// CPU bookkeeping around resident matching and the GPU Schur solver.
// A feature slot maps to at most one persistent landmark. No correspondence
// is committed until an independently estimated pose passes the PnP gates.
#include <algorithm>
#include <vector>
#include <cmath>
#include <cstdint>
#include <cstring>
using std::vector;
struct V{double x,y,z;};
struct U{double x,y;};
struct Cam{double R[9]; V t;};
struct Lens{double f,x,y,k;};
inline V operator+(V a,V b){return {a.x+b.x,a.y+b.y,a.z+b.z};}
inline V operator-(V a,V b){return {a.x-b.x,a.y-b.y,a.z-b.z};}
inline V operator*(V a,double s){return {s*a.x,s*a.y,s*a.z};}
inline double dot(V a,V b){return a.x*b.x+a.y*b.y+a.z*b.z;}
inline V tm(const double*R,V a){
    return {R[0]*a.x+R[3]*a.y+R[6]*a.z,R[1]*a.x+R[4]*a.y+R[7]*a.z,R[2]*a.x+R[5]*a.y+R[8]*a.z};
}
inline V mul(const double*R,V a){
    return {R[0]*a.x+R[1]*a.y+R[2]*a.z,R[3]*a.x+R[4]*a.y+R[5]*a.z,R[6]*a.x+R[7]*a.y+R[8]*a.z};
}
inline V ray(Cam const& c, Lens const& k,U p){
    double x=(p.x-k.x)/k.f,y=(p.y-k.y)/k.f,a=k.k*(x*x+y*y),s=1;
    for(int i=0;i<5;i++)s=1/(1+a*s*s);
    return tm(c.R,V{x*s,y*s,1})*(1/std::sqrt(1+s*s*(x*x+y*y)));
}
inline double err(Cam const& c,Lens const& k,U p,V X){
    V v=mul(c.R,X)+c.t;
    if(!(v.z>1e-7))return 1e12;
    double x=v.x/v.z,y=v.y/v.z,f=k.f*(1+k.k*(x*x+y*y));
    double a=x*f+k.x-p.x,b=y*f+k.y-p.y;
    return a*a+b*b;
}

// Undistort the snapshot's private keypoint copy once. Each edge reuses one
// essential matrix, without expanding it for every matching observation.
extern "C" int sampson(int n,int points,int edges,int total,U* xy,const int* rows,
    const Lens* K,const int* pairs,const int* offsets,const int* matches,
    const double* essential,double tol,int* rejected){
    if(n<=0 || points<0 || edges<0 || total<0 || rows[0]!=0 || rows[n]!=points ||
       offsets[0]!=0 || offsets[edges]!=total || !(K->f>0) || !(tol>0))return -1;
    for(int i=0;i<n;i++)if(rows[i+1]<rows[i])return -1;
    for(int h=0;h<points;h++){
        const double x=(xy[h].x-K->x)/K->f,y=(xy[h].y-K->y)/K->f;
        U p{x,y};
        for(int t=0;t<4;t++){
            const double d=std::max(.1,1+K->k*(p.x*p.x+p.y*p.y));
            p={x/d,y/d};
        }
        xy[h]=p;
    }
    for(int e=0;e<edges;e++){
        const int i=pairs[2*e],j=pairs[2*e+1],lo=offsets[e],hi=offsets[e+1];
        if(i<0 || i>=n || j<0 || j>=n || lo<0 || hi<lo || hi>total)return -1;
        const int ni=rows[i+1]-rows[i],nj=rows[j+1]-rows[j];
        const double* E=essential+size_t(e)*9;
        int lost=0;
        for(int h=lo;h<hi;h++){
            const int a=matches[2*h],b=matches[2*h+1];
            if(a<0 || a>=ni || b<0 || b>=nj)return -1;
            const U u=xy[rows[i]+a],v=xy[rows[j]+b];
            const V q{v.x,v.y,1},r=mul(E,{u.x,u.y,1}),s=tm(E,q);
            const double d=dot(r,q)*K->f;
            const double den=r.x*r.x+r.y*r.y+s.x*s.x+s.y*s.y;
            lost+=!(d*d<tol*tol*den);
        }
        rejected[e]=lost;
    }
    return 0;
}

// Select one 3D hypothesis per new keypoint, preferring repeated support.
// A landmark competes for at most one new keypoint.
extern "C" int collect(int m,int k,int stride,int nx,const int* ref,const int* match,
    const int* map,int* jj,int* pp){
    if(m<1||m>64||k>stride)return -1;
    int n=0;
    vector<int> used(nx,-1),scores(k);
    for(int j=0;j<k;j++){
        int ids[64],votes[64],cnt=0,best=-1,score=0;
        for(int r=0;r<m;r++){
            int v=match[r*k+j];if(!v)continue;
            int p=map[ref[r]*stride+(v&65535)];if(p<0)continue;
            int a=0;while(a<cnt && ids[a]!=p)++a;
            if(a==cnt){ids[cnt]=p;votes[cnt++]=0;}
            votes[a]+=65536+(v>>16);
            if(votes[a]>score){score=votes[a];best=p;}
        }
        if(best<0)continue;
        int slot=used[best];
        if(slot<0)slot=used[best]=n++;
        if(score>scores[slot]){jj[slot]=j;pp[slot]=best;scores[slot]=score;}
    }
    return n;
}
// Extend inliers or triangulate using a real baseline. The two-ray proposal
// is checked in all available views before modifying the observation table.
extern "C" int extend(int m,int k,int stride,int nx,int t,const int*ref,const int*match,
    int*map,const U*xy,const Cam*c,const Lens*l,V*X,const double mindeg){
    if(m<1||m>64||k>stride)return -1;
    const Lens K=*l;
    V origin=tm(c[t].R,c[t].t)*(-1),centers[64];
    for(int a=0;a<m;a++)centers[a]=tm(c[ref[a]].R,c[ref[a]].t)*(-1);
    double angle=std::sin(mindeg*0.01745329251994);angle*=angle;
    int n=nx;
    for(int j=0;j<k;j++){
        int h=t*stride+j,cur=map[h];
        if(cur>=0)continue;
        int ix[64],row[64],cnt=0;
        for(int a=0;a<m;a++){
            int v=match[a*k+j];if(!v)continue;
            int key=ref[a]*stride+(v&65535);
            if(map[key]<0){ix[cnt]=key;row[cnt++]=a;}
        }
        if(!cnt)continue;
        V r=ray(c[t],K,xy[h]),best{};
        double score=-1;
        for(int i=0;i<cnt;i++){
            const int a=row[i];
            V b=ray(c[ref[a]],K,xy[ix[i]]);
            V d=centers[a]-origin;
            double u=dot(r,b),s=1-u*u;
            if(s<angle)continue;
            double D=dot(d,r),E=dot(d,b);
            double z=(D-u*E)/s,w=(u*D-E)/s;
            if(z<=1e-6||w<=1e-6)continue;
            V x=(origin+r*z+centers[a]+b*w)*.5;
            double e=std::max(err(c[t],K,xy[h],x),err(c[ref[a]],K,xy[ix[i]],x));
            if(!(e<3.24))continue;
            double v=1+.15*std::min(s*10.,1.)-.03*e;
            for(int q=0;q<cnt;q++)if(q!=i){
                double g=err(c[ref[row[q]]],K,xy[ix[q]],x);
                if(g<9)v+=1-.05*g;
            }
            if(v>score){score=v;best=x;}
        }
        if(score<0)continue;
        map[h]=n;X[n]=best;
        for(int i=0;i<cnt;i++)
            if(err(c[ref[row[i]]],K,xy[ix[i]],best)<9)map[ix[i]]=n;
        ++n;
    }
    return n;
}
// Build compressed point-major observations. Fixed cameras still constrain
// structure; tracks solely between fixed cameras do not need a local solve.
extern "C" int pack(int n,int stride,int nx,int fixed,const int* frames,const int* map,
 const U* xy,int*pts,int*ids,int*off,U*uv){
    vector<int> cnt(nx),index(nx,-1),keys;
    keys.reserve(n*stride/2);
    for(int a=0;a<n;a++){
        int base=frames[a]*stride;
        for(int j=base;j<base+stride;j++){
            int p=map[j];if(p<0)continue;
            if(p>=nx)return -1;
            if(++cnt[p]>=2 && a>=fixed && index[p]<0){
                index[p]=int(keys.size());keys.push_back(p);
            }
        }
    }
    off[0]=0;
    for(size_t u=0;u<keys.size();u++){
        int p=keys[u];pts[u]=p;off[u+1]=off[u]+cnt[p];cnt[p]=off[u];
    }
    for(int a=0;a<n;a++){
        int base=frames[a]*stride;
        for(int j=base;j<base+stride;j++){
            int p=map[j];if(p<0||index[p]<0)continue;
            int at=cnt[p]++;ids[2*at]=a;ids[2*at+1]=index[p];uv[at]=xy[j];
        }
    }
    return int(keys.size());
}


// Apply only to a private BA copy. A landmark previously seen in front of
// the camera may have moved behind that camera after a local adjustment.
extern "C" int filter_tracks(int n,int stride,int nx,const int*frames,int*map,
    const U*xy,const Cam*c,const Lens*K,const V*X,double maxerr){
    int dropped=0;
    for (int a=0;a<n;a++){
        int start=frames[a]*stride;
        for(int h=start;h<start+stride;h++){
            int p=map[h];
            if(p>=0 && (p>=nx || !(err(c[a],*K,xy[h],X[p])<maxerr*maxerr))){
                map[h]=-1;
                dropped++;
            }
        }
    }
    return dropped;
}

// Test *all* history matches geometrically, independently of the shortlist
// used to estimate the pose. Complete tracks in both directions. Never
// replace a competing ID or allow the same landmark twice in one image.
extern "C" int connect_history(int n,int k,int stride,int nx,int t,const int*frames,
    const int*matches,int*map,const U*xy,const Cam*c,const Lens*K,const V*X,int*out){
    vector<int> seen(nx,-1);
    vector<unsigned char> current(nx);
    for(int j=t*stride;j<(t+1)*stride;j++) if(map[j]>=0)current[map[j]]=1;
    int total=0;
    for(int a=0;a<n;a++){
        int i=frames[a],base=i*stride,added=0;
        bool indexed=false;
        for(int j=0;j<k;j++){
            int h=matches[a*k+j]; if(!h)continue;
            int x=t*stride+j,y=base+(h&65535),p=map[x],q=map[y];
            if(p>=0&&q<0 && err(c[i],*K,xy[y],X[p])<4. && err(c[t],*K,xy[x],X[p])<16.){
                if(!indexed){
                    for(int l=base;l<base+stride;l++)if(map[l]>=0)seen[map[l]]=a;
                    indexed=true;
                }
                if(seen[p]!=a){map[y]=p;seen[p]=a;++added;}
            }else if(p<0&&q>=0&&!current[q]&&err(c[t],*K,xy[x],X[q])<4. && err(c[i],*K,xy[y],X[q])<16.){
                map[x]=q;current[q]=1;++added;
            }
        }
        out[a]=added;
        total+=added;
    }
    return total;
}

// Background only. Count support BEFORE clipping large reprojection errors.
// A well supported map point may still be useful to recover a displaced camera.
extern "C" void assess(int n,int stride,int nx,const int*frames,const int*map,
    const U*xy,const Cam*c,const Lens*K,const V*X,int*stats,int*support){
    for(int a=0;a<n;a++){
        int s=frames[a]*stride;
        for(int h=s;h<s+stride;h++){
            int p=map[h];if(p<0||p>=nx)continue;
            double e=err(c[a],*K,xy[h],X[p]);
            stats[3*a]++;
            if(e<16){++support[p];stats[3*a+1]++;}
            if(!(e<100))stats[3*a+2]++;
        }
    }
}

// Verified candidate aliases are only evaluated on the private BA map.
// Triangulate a joint ray intersection and require ALL observations to
// agree. No two features of one camera can own the same resulting point.
extern "C" int unite(int n,int stride,int nx,int count,const int*frames,int*map,
    const U*xy,const Cam*c,const Lens*K,V*X,const int*pairs,int*parent){
    vector<int> first(nx,-1),needed(nx);
    for(int z=0;z<count*2;++z)if(pairs[z]>=0&&pairs[z]<nx)needed[pairs[z]]=1;
    struct Obs{int a,h,next;};
    vector<Obs> obs;
    vector<V> ctr(n);
    for(int a=0;a<n;a++){
        ctr[a]=tm(c[a].R,c[a].t)*(-1);
        int s=frames[a]*stride;
        for(int h=s;h<s+stride;h++){
            int p=map[h];if(p<0||p>=nx||!needed[p])continue;
            obs.push_back({a,h,first[p]});first[p]=int(obs.size())-1;
        }
    }
    vector<int> seen(n,-1);
    int merged=0;
    for(int i=0;i<count;i++){
        int p=pairs[2*i],q=pairs[2*i+1];
        if(p<0||q<0||p>=nx||q>=nx||p==q||parent[p]!=p||parent[q]!=q||first[p]<0||first[q]<0)continue;
        int total=0;bool ok=true;
        double xx=0,yy=0,zz=0,xz=0,xy0=0,yz=0;
        V rhs{},ray0{};double angle=0;
        for(int point:{p,q})for(int k=first[point];k>=0;k=obs[k].next){
            auto o=obs[k];int a=o.a;
            if(seen[a]==i){ok=false;break;}
            seen[a]=i;
            V r=ray(c[a],*K,xy[o.h]);
            if(!total++)ray0=r;
            else angle=std::max(angle,1-dot(r,ray0));
            xx+=1-r.x*r.x;yy+=1-r.y*r.y;zz+=1-r.z*r.z;
            xy0-=r.x*r.y;xz-=r.x*r.z;yz-=r.y*r.z;
            rhs=rhs+ctr[a]-r*dot(ctr[a],r);
        }
        if(!ok||total<4||angle<.00025)continue;
        V u{yy*zz-yz*yz,xz*yz-xy0*zz,xy0*yz-xz*yy};
        V v{u.y,xx*zz-xz*xz,xz*xy0-xx*yz};
        V w{u.z,v.z,xx*yy-xy0*xy0};
        double det=xx*u.x+xy0*u.y+xz*u.z;
        if(!(det>1.e-8))continue;
        V pos{dot(u,rhs)/det,dot(v,rhs)/det,dot(w,rhs)/det};
        double sum=0;
        for(int point:{p,q})for(int k=first[point];k>=0;k=obs[k].next){
            auto o=obs[k];
            double e=err(c[o.a],*K,xy[o.h],pos);
            if(!(e<10.24)){ok=false;break;}
            sum+=e;
        }
        if(!ok||sum>2.25*total)continue;
        X[p]=pos;parent[q]=p;
        for(int k=first[q];k>=0;k=obs[k].next)map[obs[k].h]=p;
        first[p]=first[q]=-1;++merged;
    }
    return merged;
}

// Snapshot result can lag new observations. Apply alias only if the
// arriving observations have not given either landmark a competing owner.
extern "C" int reindex_tracks(int n,int stride,int nx,const int*frames,int*map,int*parent){
    vector<int> seen(nx,-1);
    for(int a=0;a<n;a++){
        int begin=frames[a]*stride;
        for(int i=begin;i<begin+stride;i++){
            int p=map[i];if(p<0||p>=nx)continue;
            int q=parent[p];
            if(seen[q]==a){
                if(p==q){
                    for(int j=begin;j<i;j++)if(map[j]>=0&&map[j]<nx&&parent[map[j]]==q)parent[map[j]]=map[j];
                }else parent[p]=p;
            }
            seen[q]=a;
        }
    }
    int cnt=0;
    for(int i=0;i<nx;i++)cnt+=parent[i]!=i;
    for(int a=0;a<n;a++){
        int begin=frames[a]*stride;
        for(int i=begin;i<begin+stride;i++)if(map[i]>=0&&map[i]<nx)map[i]=parent[map[i]];
    }
    return cnt;
}
