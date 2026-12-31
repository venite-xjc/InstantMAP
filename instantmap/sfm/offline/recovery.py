"""Recover weak relative poses and resect cameras after restoring full tracks."""
import ctypes as ct
import numpy as np
import cv2

def reopen(E,s,edges,args,T,offsets,uv,mask,fit):
    """Reopen only ambiguous edges that failed an actual GPU geometric fit.

    Keep the original five-point seeds on re-opened edges, using a compact
    candidate table and the complete original set of capped rays per edge.
    Pilot fits on successful edges are retained, not estimated twice.
    """
    import pipeline
    import fast_pose
    import native_lib
    stat=args.pose_budget
    counts=np.add.reduceat(mask,offsets[:-1])
    spans=np.diff(offsets)
    weak=(s[:,1]<args.spectral*s[:,0]) | (edges.lengths<100)
    # A fit with at least 90% support has little room for improvement.
    retry=weak & ((counts<.9*spans-1.e-12)|(counts<24)|(s[:,1]<.7*s[:,0]))
    rows=np.flatnonzero(retry)
    stat.update(poly_before=int(weak.sum()),poly_after=len(rows),
                retained_pilot=int((weak&~retry).sum()))
    if not len(rows):return
    data,starts=fast_pose.candidates(E,s,edges,uv,offsets,args,retry=retry)
    lengths=spans[rows]
    off=np.r_[np.int32(0),np.cumsum(lengths,dtype=np.int32)]
    idx=np.arange(off[-1])+np.repeat(offsets[rows]-off[:-1],lengths)
    pos=uv[idx]
    select=native_lib.library('pose').select_pose
    select.argtypes=[ct.c_int]*3+[ct.c_void_p]*4+[ct.c_float,ct.c_void_p]
    choice=np.empty(len(rows),np.int32)
    rc=select(len(rows),len(pos),len(data),data.ctypes.data,starts.ctypes.data,
              off.ctypes.data,pos.ctypes.data,args.budget_pose_tau,choice.ctypes.data)
    if rc:raise RuntimeError(f'Reopening pose estimate failed {rc}')
    u,_,vt=np.linalg.svd(data[choice].astype(np.float64))
    u[:,:,2]*=np.linalg.det(u@vt)[:,None]
    W=np.array([[0.,-1,0],[1,0,0],[0,0,1.]])
    a,b=u@W@vt,u@W.T@vt
    first=np.trace(a,axis1=1,axis2=2)>np.trace(b,axis1=1,axis2=2)
    alt=np.empty((len(rows),12))
    alt[:,:9]=np.where(first[:,None,None],a,b).reshape(-1,9)
    alt[:,9:]=u[:,:,2]
    new=fit(alt,off,pos)
    stat['support_delta']=int(new.sum()-mask[idx].sum())
    # Compare again after both candidates receive the same half-turn correction.
    args.pose_original=(rows,idx,off,T[rows].copy(),mask[idx].copy())
    T[rows]=alt
    mask[idx]=new

def retain_stronger(args,geom,coords,K,orient):
    if not hasattr(args,'pose_original'):return
    rows,idx,off,pre,pre_mask=args.pose_original
    del args.pose_original
    T,links,offsets,mask=geom
    orient((pre,links[idx],off,pre_mask),coords,K)
    score0=np.add.reduceat(pre_mask,off[:-1])
    score1=np.add.reduceat(mask,offsets[:-1])[rows]
    keep=score0>=score1
    T[rows[keep]]=pre[keep]
    entries=np.repeat(keep,np.diff(off))
    mask[idx[entries]]=pre_mask[entries]
    args.pose_budget.update(reverted=int(keep.sum()),accepted_support=int(np.maximum(0,score1-score0).sum()))


def mass(full,ids,npts):
    off,keys=full.future.result()
    # A surviving track is one 3D point even if some of its keys were dropped.
    accepted=ids.ravel()[keys]
    pts=np.maximum.reduceat(accepted,off[:-1])
    which=np.repeat(pts,np.diff(off))
    mask=which>=0
    cameras=keys[mask]//full.k
    q=which[mask]
    alive=accepted[mask]>=0
    if not np.array_equal(accepted[mask][alive],q[alive]):raise RuntimeError('split tracks')
    count=np.bincount(q[alive],minlength=npts)
    kept=np.bincount(cameras[alive],weights=1.-1./count[q[alive]],minlength=len(ids))
    orphan=count[q[~alive]]
    missing=np.bincount(cameras[~alive],weights=orphan/(1.+orphan),minlength=len(ids))
    return cameras,keys[mask],q,kept,missing

def resect(full,ids,X,cams,K,a,stats):
    frame,keys,points,present,absent=mass(full,ids,len(X))
    stats['min_retained_fraction']=float(np.min(present/np.maximum(present+absent,1.e-10)))
    todo=np.flatnonzero(absent>present)
    stats['resection_candidates']=len(todo)
    stats['resections']=0
    f,cx,cy,k=K
    intr=np.array([[f,0,cx],[0,f,cy],[0,0,1.]])
    dist=np.array([k,0.,0.,0.])
    for i in todo:
        take=frame==i
        obj=X[points[take]]
        uv=full.coords[keys[take]]
        if len(obj)<12:continue
        def score(R,t):
            z=obj@R.T+t.reshape(1,3)
            u=z[:,:2]/np.maximum(z[:,2:],1.e-10)
            du=f*u*(1+k*(u*u).sum(1,keepdims=True)) + [cx,cy] - uv
            err=(du*du).sum(1)
            return np.flatnonzero((z[:,2]>0)&(err<a.max_error**2))
        old=score(cams[i,:9].reshape(3,3),cams[i,9:])
        ok,r,t,inliers=cv2.solvePnPRansac(obj,uv,intr,dist,iterationsCount=10000,
                   confidence=.9999,reprojectionError=a.max_error,flags=cv2.SOLVEPNP_AP3P)
        if not ok or len(inliers)<12:continue
        b=inliers.ravel()
        r,t=cv2.solvePnPRefineLM(obj[b],uv[b],intr,dist,r,t)
        R=cv2.Rodrigues(r)[0]
        new=score(R,t)
        if len(new)>len(old) and len(new)>=12:
            cams[i,:9]=R.ravel()
            cams[i,9:]=t.ravel()
            stats['resections']+=1
            stats.setdefault('changes',[]).append([int(i),len(old),len(new)])
    return stats['resections']>0

