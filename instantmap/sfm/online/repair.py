"""Outlier recovery on a private full-map snapshot, ahead of residual trimming."""
from time import perf_counter
import numpy as np
from .native import map_library as native

def pointers(*a):
    return tuple(x.ctypes.data for x in a)

def centers(c):
    return -np.einsum('nji,nj->ni',c[:,:9].reshape(-1,3,3),c[:,9:])

def project(c,x,K,uv):
    v=x@c[:9].reshape(3,3).T+c[9:]
    z=v[:,2]
    q=v[:,:2]/np.maximum(z[:,None],1.e-9)
    d=np.linalg.norm(q*(K[0]*(1+K[3]*np.sum(q*q,1)[:,None]))+K[1:3]-uv,axis=1)
    d[~np.isfinite(d)|(z<=0)]=1.e6
    return d

def record(events,idx,before,after,event):
    if not len(idx):return
    a,b=centers(before),centers(after)
    distance=np.linalg.norm(a-b,axis=1)
    radius=max(1.e-10,np.linalg.norm(a-a.mean(0))/np.sqrt(len(a)))
    i=int(np.argmax(distance))
    e=dict(event)
    e.update(frame_ids=[int(i) for i in idx],before=a.tolist(),after=b.tolist(),
             moved_rms_pct=float(100*np.sqrt(np.mean(distance**2))/radius),
             moved_max_pct=float(100*distance[i]/radius),worst_frame=int(idx[i]),
             cameras=len(idx))
    for k in ['merged','repaired']:e.setdefault(k,0)
    events.append(e)

def assess(C,F,M,U,X,K):
    stats=np.zeros((len(F),3),np.int32)
    support=np.zeros(len(X),np.int32)
    native().assess(len(F),M.shape[1],len(X),*pointers(F,M,U,C,K,X,stats,support))
    return stats,support

def needs_scan(s,limit=48):
    # A long window is not necessary to spot a broken previously shared track.
    f=np.asarray(s.reg[-limit:],np.int32)
    stat,_=assess(s.C[f],f,s.ids,s.xy,s.xyz[:s.nx],s.K)
    return bool(np.any((stat[:,2]>=30)&(stat[:,2]>.22*stat[:,0])))

def estimate(X,uv,K):
    import cv2
    # PnP uses only previously rejected, cross-view-supported points. It does
    # not start from the disputed pose. Reserve interleaved points to validate.
    n=len(X)
    if n<18:return
    M=np.array([[K[0],0,K[1]],[0,K[0],K[2]],[0,0,1.]],np.float64)
    D=np.array([K[3],0.,0.,0.])
    train=np.arange(n)%5!=0
    ok,r,t,_=cv2.solvePnPRansac(X[train],uv[train],M,D,iterationsCount=120,
                                    reprojectionError=4.,confidence=.999,flags=cv2.SOLVEPNP_EPNP)
    if not ok:return
    for step in (4.,3.):
        c=np.r_[cv2.Rodrigues(r)[0].ravel(),t.ravel()]
        d=project(c,X,K,uv)
        keep=d<step
        if keep.sum()<max(14,.47*n) or np.mean(keep[~train])<.45:return
        r,t=cv2.solvePnPRefineLM(X[keep],uv[keep],M,D,r,t)
    cells=(uv[keep]*[2/max(K[1],1),1.5/max(K[2],1)]).astype(int)
    if len(np.unique(cells[:,0]+4*cells[:,1]))<3 or np.median(d[keep])>1.8:return
    return np.r_[cv2.Rodrigues(r)[0].ravel(),t.ravel()],int(keep.sum())

def corrected(c,q,v):
    R=c[:9].reshape(3,3)@q.T
    return np.r_[R.ravel(),c[9:]-R@v]

def graph_solve(a,edges,weights,target):
    """IRLS on world-frame SE(3) increments, with PnP absolute priors.
    Strong covisibility edges propagate a correction. A disagreed edge can
    break rather than pulling a trustworthy part of the graph along with it.
    """
    from scipy.sparse import coo_matrix,diags
    from scipy.sparse.linalg import spsolve
    n=len(a)
    if not len(edges):return target
    i,j=edges.T
    D=coo_matrix((np.tile([1.,-1.],len(i)),(np.repeat(np.arange(len(i)),2),edges.ravel())),shape=(len(i),n)).tocsr()
    def solve(w):return spsolve((D.T@diags(w)@D+diags(a)).tocsc(),a[:,None]*target)
    x=solve(weights)
    for _ in range(3):
        residual=np.linalg.norm(x[i]-x[j],axis=1)
        x=solve(weights/np.maximum(1,residual/.024))
    return x

def recover(s,stats,support):
    import cv2
    C,X,K,F=s.C,s.xyz,s.K,s.frames
    # Do not treat an isolated bad match as a bad camera.
    candidates=np.flatnonzero((stats[:,2]>=18)&(stats[:,2]>.075*stats[:,0]))
    detections={}
    for h in sorted(candidates,key=lambda i:-stats[i,2])[:72]:
        if h==0:continue
        idx=F[h]
        j=np.flatnonzero(s.ids[idx]>=0)
        p=s.ids[idx,j]
        y=s.xy[idx,j]
        d=project(C[h],X[p],K,y)
        mask=(d>8)&(support[p]>0)
        fit=estimate(X[p[mask]],y[mask],K)
        if fit is None:continue
        c,n=fit
        d2=project(c,X[p],K,y)
        # Single-camera hypotheses require net gain. A whole shifted
        # segment can instead be rescued by mutually consistent estimates.
        gain=int((d2<4).sum()-(d<4).sum())
        if n<20 and gain<10:continue
        q=c[:9].reshape(3,3).T@C[h,:9].reshape(3,3)
        t=c[:9].reshape(3,3).T@(C[h,9:]-c[9:])
        detections[int(h)]=(q,t,gain,n)
    s.event.update(suspects=len(candidates),pnp_seeds=len(detections))
    if not detections:return
    locations=centers(C)
    origin=locations.mean(0)
    radius=max(1.e-6,np.linalg.norm(locations-origin)/np.sqrt(len(C)))
    a=np.maximum(.02,.1*stats[:,1]/np.maximum(1,stats[:,0]))
    a[0]=1e6
    target=np.zeros((len(F),6))
    for h,(Q,t,_,_) in detections.items():
        target[h]=np.r_[cv2.Rodrigues(Q)[0].ravel(),(Q@origin+t-origin)/radius]
    for h,(_,_,gain,num) in list(detections.items()):
        other=any(abs(k-h)<=5 and k!=h and np.linalg.norm(target[k]-target[h])<.055 for k in detections)
        if not other and gain<max(12,.2*num):
            del detections[h]
            target[h]=0
        else:a[h]=max(20.,min(num,200))
    if not detections:return
    # Build camera-to-camera constraints from tracks still agreeing in the
    # current map. Discontinuous observations carry no rigidity constraint.
    obs,features=np.nonzero(s.ids>=0)
    cam=np.searchsorted(F,obs)
    p=s.ids[obs,features]
    relevant=np.zeros(len(F),bool)
    for h in detections:relevant[max(0,h-6):h+33]=True
    score=np.zeros(len(obs),bool)
    for h in np.where(relevant)[0]:
        l,r=np.searchsorted(cam,[h,h+1])
        score[l:r]=project(C[h],X[p[l:r]],K,s.xy[obs[l:r],features[l:r]])<4
    ids=np.flatnonzero(score)
    ids=ids[np.argsort(p[ids],kind='stable')]
    edges=[]
    for delta in (1,3,8):
        keep=p[ids[delta:]]==p[ids[:-delta]]
        edges.append(cam[ids[:-delta][keep]]*len(F)+cam[ids[delta:][keep]])
    keys,n=np.unique(np.concatenate(edges),return_counts=True)
    mask=n>=12
    edges=np.stack(np.divmod(keys[mask],len(F)),axis=1)
    weights=np.minimum(n[mask]/60.,3.)
    s.event.update(graph_edges=len(edges))
    sol=graph_solve(a,edges,weights,target)
    # Opposite sides of a tear can both generate credible but inverse
    # increments. Score competing rigid components, never apply both.
    seeds=np.array(sorted(detections))
    costs=np.array([detections[i][-1] for i in seeds])
    best=None
    tried=0
    while len(seeds) and tried<4:
        gap=np.linalg.norm(target[seeds,None]-target[seeds][None],axis=2)
        same=(gap<.050)&(np.abs(seeds[:,None]-seeds[None])<60)
        chosen=same[np.argmax(same@costs)]
        group=seeds[chosen]
        seeds,costs=seeds[~chosen],costs[~chosen]
        if not len(group):continue
        tried+=1
        increment=np.median(target[group],axis=0)
        Q=cv2.Rodrigues(increment[:3])[0]
        trans=origin+radius*increment[3:]-Q@origin
        chosen=np.zeros(len(C),bool)
        chosen[group]=True
        # Diffusion only along edges that retain matching inlier tracks.
        diffuse=(np.linalg.norm(sol-increment,axis=1)<.46*np.linalg.norm(increment))&relevant
        diffuse[:max(1,min(group)-28)]=False
        diffuse[max(group)+29:]=False
        options=[chosen]
        if np.any(diffuse&~chosen):options.insert(0,chosen|diffuse)
        # Account for newly registered views beyond the last cross-link.
        if len(C)-1-max(group)<10:
            tail=chosen.copy();tail[min(group):]=True
            if not any(np.array_equal(tail,x) for x in options):options.append(tail)
        for move in options:
            changed=np.flatnonzero(move)
            new=C.copy()
            for h in changed:
                new[h]=corrected(C[h],Q,trans)
            # Compare every observation of each affected landmark in both
            # coordinate systems, including the fixed side of the seam.
            mask=np.zeros(len(X),bool)
            mask[p[move[cam]]]=True
            relevant_obs=np.flatnonzero(mask[p])
            sub=p[relevant_obs]
            local=cam[relevant_obs]
            pixel=s.xy[obs[relevant_obs],features[relevant_obs]]
            Xmove=X@Q.T+trans
            def errors(cams,points):
                values=np.empty(len(sub))
                starts=np.r_[0,np.flatnonzero(np.diff(local))+1,len(sub)]
                for l,r in zip(starts[:-1],starts[1:]):
                    values[l:r]=project(cams[local[l]],points[sub[l:r]],K,pixel[l:r])
                return values
            base=errors(C,X)
            hold=errors(new,X)
            shift=errors(new,Xmove)
            # For a point seen only on one side "move" can be inferred
            # from reprojection alone. Ties favor its original coordinates.
            score=lambda z:np.minimum(1.,(z/5.)**2)
            benefit=np.bincount(sub,weights=score(hold)-score(shift),minlength=len(X))
            movable=benefit>1.e-5
            after=np.where(movable[sub],shift,hold)
            old_ok=int(np.sum(base<4))
            new_ok=int(np.sum(after<4))
            better=float(np.sum(score(base)-score(after)))
            gain=new_ok-old_ok
            affected=int(move[local].sum())
            residual=np.bincount(local,weights=(after<4).astype(float)-(base<4),minlength=len(F))
            # Keep other cameras intact. If two components are equivalent
            # prefer the one that leaves more early trusted views fixed.
            if (gain<max(18,.009*affected) or better<max(16,.008*affected)
                    or np.any(residual < -np.maximum(20.,stats[:,1]*.12))):continue
            rank=better+.2*gain-.01*len(changed)
            if best is None or rank>best[0]:
                best=(rank,old_ok,new_ok,new,movable,Xmove,changed)
    s.event['graph_hypotheses']=tried
    if best is not None:
        _,before,after,new,movable,x,changed=best
        C[:]=new
        X[movable]=x[movable]
        s.event.update(repaired=int(len(changed)),repair_ids=F[changed].tolist(),repair_points=int(movable.sum()),
                       repair_before=before,repair_after=after)

def prepare(s):
    start=perf_counter()
    health,support=assess(s.C,s.frames,s.ids,s.xy,s.xyz,s.K)
    recover(s,health,support)
    if len(s.pairs) and not s.links:
        parent=np.arange(len(s.xyz),dtype=np.int32)
        n=native().unite(len(s.frames),s.ids.shape[1],len(parent),len(s.pairs),
            *pointers(s.frames,s.ids,s.xy,s.C,s.K,s.xyz,s.pairs,parent))
        if n:
            s.alias=parent
            s.event['merged_candidates']=n
    s.event['recovery_ms']=(perf_counter()-start)*1000

def commit(s,result):
    e=result.event
    if hasattr(result,'alias'):
        f=np.asarray(s.reg,np.int32)
        parent=result.alias
        e['merged']=native().reindex_tracks(len(f),s.stride,len(parent),*pointers(f,s.ids,parent))
        for i,(_,_,p) in enumerate(s.waiting_links):
            m=p<len(parent)
            p[m]=parent[p[m]]
    return e
