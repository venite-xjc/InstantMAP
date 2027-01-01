"""In-memory relative pose, rotation averaging and camera-only graph assembly."""
from pathlib import Path
from time import perf_counter as clock
import ctypes as ct
import numpy as np
import pycolmap as pc
import bundle
import native_lib
ROOT=Path(__file__).resolve().parent
P,I=ct.c_void_p,ct.c_int

def poses(edges,coords,K,args):
    f,cx,cy,k=K
    adaptive=getattr(args,'adaptive_pose',False)
    pilot=(adaptive and args.minimal and getattr(args,'fused',False) and
           hasattr(edges,'lengths') and not args.seed_pose)
    if adaptive:
        args.pose_budget=stat=dict(edges=len(edges),calls=0,steps=0,rays=0,ray_steps=0,
            early=0,poly_before=0,poly_after=0,retry_before=0,retry_after=0)
        args.budget_pose_tau=3./f
    # Essential matrix decomposition. For overlapping photos choose the
    # smaller-angle of the two rotations, then refine with calibrated bearings.
    cal=np.array([[f,0,cx],[0,f,cy],[0,0,1.]])
    matrices=edges.matrices if hasattr(edges,'matrices') else np.stack([e[2] for e in edges])
    E=cal.T@matrices@cal
    W=np.array([[0.,-1,0],[1,0,0],[0,0,1.]])
    T=np.empty((len(edges),12))
    if args.minimal and getattr(args,'infra9',False) and not pilot:
        # The five-point selector overwrites T. Only spectral tests use this
        # first decomposition. Resolve threshold ties with the original SVD.
        s=np.linalg.svd(E,compute_uv=False)
        borderline=np.abs(s[:,1]-args.spectral*s[:,0])<=1e-10*s[:,0]
        if np.any(borderline):s[borderline]=np.linalg.svd(E[borderline])[1]
    else:
        u,s,vt=np.linalg.svd(E)
        u[:,:,2]*=np.linalg.det(u@vt)[:,None]
        A,B=u@W@vt,u@W.T@vt
        choose=np.trace(A,axis1=1,axis2=2)>np.trace(B,axis1=1,axis2=2)
        T[:,:9]=np.where(choose[:,None,None],A,B).reshape(-1,9)
        T[:,9:]=u[:,:,2]
    if getattr(args,'fused',False):
        import fast_pose
        lengths,offsets,links,uv=fast_pose.links_and_uv(edges,coords,K,args)
    else:
        lengths=[min(len(e[3]),args.edge_cap) for e in edges]
        offsets=np.array([0,*np.cumsum(lengths)],np.int32)
        links=np.concatenate([m[:args.edge_cap]+np.array([a*args.features,b*args.features],np.uint32)
                              for a,b,F,m in edges]).astype(np.int32)
        uv=np.ascontiguousarray(((coords[links]-[cx,cy])/f).reshape(-1,4),np.float32)
    if args.minimal and not pilot:
        if getattr(args,'fused',False):
            data,starts=fast_pose.candidates(E,s,edges,uv,offsets,args)
        else:
            import cv2
            from concurrent.futures import ThreadPoolExecutor
            # Exactly five observations per polynomial solve. No inlier score
            # or verification mask from OpenCV is used.
            rng=np.random.default_rng(42)
            if args.stable:
                # Removing a borderline link must not perturb every later
                # polynomial sample. Index this small random table by image IDs.
                index=np.array([(i*4099+j)%65536 for i,j,_,_ in edges])
                sample=rng.integers(0,1<<24,(65536,2,5),dtype=np.int32)[index]
            else:
                sample=rng.integers(0,1<<24,(len(edges),2,5))
            sample=offsets[:-1,None,None]+np.arange(5)*(np.diff(offsets)//5)[:,None,None]+sample%(np.diff(offsets)//5)[:,None,None]
            points=uv[sample].astype(np.float64)
            unit=np.eye(3)
            # On well-conditioned edges the projected E is already a useful
            # seed. Reserve the polynomial solve for low support or skewed spectra.
            fallback=(s[:,1]<args.spectral*s[:,0]) | (np.array([len(e[3]) for e in edges])<100)
            print("minimal seed count",fallback.sum(),len(edges))
            def candidates(i):
                if not fallback[i]:
                    return E[i:i+1]
                result=[]
                for obs in points[i]:
                    mat,_=cv2.findEssentialMat(obs[:,:2],obs[:,2:],unit,maxIters=1)
                    if mat is not None:result.extend(mat.reshape(-1,3,3))
                return np.stack(result[:16]) if result else E[i:i+1]
            def chunk(indices):
                return [candidates(i) for i in indices]
            with ThreadPoolExecutor(args.threads) as pool:
                mats=[m for group in pool.map(chunk,np.array_split(np.arange(len(edges)),args.threads)) for m in group]
            starts=np.array([0,*np.cumsum([len(m) for m in mats])],np.int32)
            data=np.ascontiguousarray(np.concatenate(mats),np.float32)
        select=native_lib.library('pose').select_pose
        select.argtypes=[I,I,I,P,P,P,P,ct.c_float,P]
        choice=np.empty(len(edges),np.int32)
        rc=select(len(edges),len(uv),len(data),data.ctypes.data,starts.ctypes.data,offsets.ctypes.data,uv.ctypes.data,3./f,choice.ctypes.data)
        if rc:raise RuntimeError(f"Candidate selection failed {rc}")
        u,s,vt=np.linalg.svd(data[choice].astype(np.float64))
        u[:,:,2]*=np.linalg.det(u@vt)[:,None]
        A,B=u@W@vt,u@W.T@vt
        choose=np.trace(A,axis1=1,axis2=2)>np.trace(B,axis1=1,axis2=2)
        T[:,:9]=np.where(choose[:,None,None],A,B).reshape(-1,9)
        T[:,9:]=u[:,:,2]
    if args.seed_pose:
        from concurrent.futures import ThreadPoolExecutor
        opt=pc.RANSACOptions(max_error=2.5,min_num_trials=3,max_num_trials=32,confidence=.98,random_seed=42)
        cam=pc.Camera.create_from_model_name(1,"SIMPLE_RADIAL",f,int(cx*2),int(cy*2))
        def init(i):
            l=links[offsets[i]:min(offsets[i+1],offsets[i]+120)]
            result=pc.estimate_relative_pose(cam,coords[l[:,0]],cam,coords[l[:,1]],opt)
            if result:
                p=result['cam2_from_cam1']
                T[i,:9]=p.rotation.matrix().ravel()
                T[i,9:]=p.translation
        with ThreadPoolExecutor(args.threads) as pool:
            list(pool.map(init,range(len(edges))))
    mask=np.empty(len(uv),np.int32)
    refine=native_lib.library('pose').improve
    refine.argtypes=[I,I,P,P,P,ct.c_double,P]
    if adaptive:
        refine=native_lib.library('pose').improve_budget
        refine.argtypes=[I,I,P,P,P,ct.c_double,P,P,ct.c_double]
    def fit(poses,off,x):
        good=np.empty(len(x),np.int32)
        if adaptive:
            updates=np.empty(len(poses),np.int32)
            eps=.0004
            rc=refine(len(poses),len(x),poses.ctypes.data,off.ctypes.data,x.ctypes.data,3./f,
                      good.ctypes.data,updates.ctypes.data,eps)
            if not rc:
                if np.any((updates<5)|(updates>8)):raise RuntimeError("invalid pose steps")
                cost=np.minimum(256,np.diff(off))
                stat['calls']+=len(poses)
                stat['steps']+=int(updates.sum())
                stat['early']+=int((updates<8).sum())
                stat['ray_steps']+=int((cost*updates).sum())
                stat['rays']+=int(cost.sum())
        else:
            rc=refine(len(poses),len(x),poses.ctypes.data,off.ctypes.data,x.ctypes.data,3./f,good.ctypes.data)
        if rc:raise RuntimeError(f"GPU pose error {rc}")
        return good
    mask=fit(T,offsets,uv)
    if pilot:
        from instantmap.sfm.offline.recovery import reopen
        reopen(E,s,edges,args,T,offsets,uv,mask,fit)
    # A fundamental matrix is underconstrained for predominantly planar
    # pairs. Reinitialize poor fits with the polar factor of the ray covariance.
    weak=np.flatnonzero(np.add.reduceat(mask,offsets[:-1])<.85*np.diff(offsets))
    if len(weak) and not (args.seed_pose or args.minimal):
        idx=np.concatenate([np.arange(offsets[i],offsets[i+1]) for i in weak])
        off=np.array([0,*np.cumsum(np.diff(offsets)[weak])],np.int32)
        x=uv[idx]
        pick=off[:-1,None]+(np.diff(off)[:,None]*np.arange(24)//24)
        rays=np.ones((len(weak),24,2,3))
        rays[:,:,:,:2]=x[pick].reshape(len(weak),24,2,2)
        rays/=np.linalg.norm(rays,axis=3,keepdims=True)
        u,_,vt=np.linalg.svd(rays[:,:,1].transpose(0,2,1)@rays[:,:,0])
        u[:,:,2]*=np.linalg.det(u@vt)[:,None]
        R=u@vt
        if adaptive:stat['retry_before']=len(weak)*3
        for axis,direction in enumerate(np.eye(3)):
            if adaptive and axis:
                valid=np.add.reduceat(mask[idx],off[:-1])
                again=valid<np.diff(off)*.90
                if not again.any():break
                if not again.all():
                    rows=np.repeat(again,np.diff(off))
                    idx,x=idx[rows],x[rows]
                    R,weak=R[again],weak[again]
                    off=np.r_[np.int32(0),np.cumsum(np.diff(off)[again],dtype=np.int32)]
            if adaptive:stat['retry_after']+=len(weak)
            alt=np.empty((len(weak),12))
            alt[:,:9]=R.reshape(-1,9)
            alt[:,9:]=direction
            good=fit(alt,off,x)
            better=np.add.reduceat(good,off[:-1])>np.add.reduceat(mask[idx],off[:-1])
            T[weak[better]]=alt[better]
            use=np.repeat(better,np.diff(off))
            mask[idx[use]]=good[use]
    return T,links,offsets,mask

def graph(files,cam,edges,geometry,weighted=False,fused=False):
    T,links,offsets,valid=geometry
    counts=np.add.reduceat(valid,offsets[:-1])
    rec=pc.Reconstruction()
    rec.add_camera_with_trivial_rig(cam)
    for i,path in enumerate(files,1):
        rec.add_image_with_trivial_frame(pc.Image(name=path.name,camera_id=1,image_id=i),pc.Rigid3d())
    g=pc.PoseGraph()
    selected=[]
    degree=np.zeros(len(files),int)
    indices=np.flatnonzero(counts>=13)
    pairs=edges.pairs[indices].tolist() if hasattr(edges,'pairs') else [edges[a][:2] for a in indices]
    for a,(i,j) in zip(indices,pairs):
        pose=pc.Rigid3d(pc.Rotation3d(T[a,:9].reshape(3,3)),T[a,9:])
        edge=pc.PoseGraphEdge(pose)
        support=int(counts[a])
        if weighted:
            # Edge caps are for pose fitting. Estimate full inlier support
            # for rotation averaging, or strong and weak edges get equal votes.
            length=int(edges.lengths[a]) if hasattr(edges,'lengths') else len(edges[a][3])
            support=round(support*length/(offsets[a+1]-offsets[a]))
        edge.num_matches=support
        g.add_edge(i+1,j+1,edge)
        selected.append(a)
        degree[i]+=1;degree[j]+=1
    print("support",len(selected),np.percentile(degree,[0,5,50,100]))
    opts=pc.RotationEstimatorOptions()
    opts.random_seed=42
    if weighted:
        opts.reweighting=pc.RotationAveragingReweighting.INLIER_MATCH_COUNT
    if not pc.run_rotation_averaging(opts,g,rec,[]):raise RuntimeError("Rotation averaging failed")
    missing=[files[i].name for i in range(len(files)) if not rec.image(i+1).has_pose]
    if missing:raise RuntimeError(f"Disconnected views {missing[:12]}")
    R=np.stack([rec.image(i+1).cam_from_world().rotation.matrix() for i in range(len(files))])
    if fused:
        import fast_pose
        return rec,R,fast_pose.graph_links(edges,T,R,selected,links,offsets,valid)
    good=np.zeros(len(edges),bool)
    for a in selected:
        i,j,_,_=edges[a]
        good[a]=np.sum((R[j]@R[i].T)*T[a,:9].reshape(3,3))>1+2*np.cos(np.deg2rad(10))
    return rec,R,links[(valid!=0)&np.repeat(good,np.diff(offsets))]

def tracks(links,n,args):
    offsets=np.empty(n*args.features//3+1,np.int32)
    out=np.empty(n*args.features,np.int32)
    fn=native_lib.library('tracks').tracks
    fn.argtypes=[I,I,I,P,I,I,P,P]
    m=fn(n,args.features,len(links),links.ctypes.data,args.tracks,args.longest,offsets.ctypes.data,out.ctypes.data)
    if m<=0:raise RuntimeError("Empty track set")
    return offsets[:m+1],out[:offsets[m]]

def position(R,K,coords,off,feat,args):
    f,cx,cy,_=K
    n=len(R);m=len(off)-1
    ids=feat//args.features
    uv=coords[feat]
    dirs=np.ones((len(ids),3))
    dirs[:,:2]=(uv-[cx,cy])/f
    rays=np.ascontiguousarray(np.einsum('ij,ijk->ik',dirs,R[ids]))
    C=np.zeros((n,3));X=np.zeros((m,3))
    if getattr(args,'gp9',False) and 96<=n<=2048 and n*m<=64000000:
        fn=native_lib.library('_position9').position
    elif getattr(args,'parallel_position',False):
        fn=native_lib.library('fast_position').position
    else:
        fn=ct.CDLL(str(ROOT.parent/'position.so')).position
    fn.argtypes=[I,I]+[P]*5
    rc=fn(n,m,*(x.ctypes.data for x in (off,ids,rays,C,X)))
    if rc:raise RuntimeError(f"Position error {rc}")
    cams=np.empty((n,12))
    cams[:,:9]=R.reshape(n,9)
    cams[:,9:]=-np.einsum("ijk,ik->ij",R,C)
    obs=np.column_stack((ids,np.repeat(np.arange(m,dtype=np.int32),np.diff(off))))
    return cams,X,obs,uv

def filter_obs(cams,K,X,ids,uv,offsets,threshold):
    im=ids[:,0]
    p=cams[im]
    v=np.einsum('ijk,ik->ij',p[:,:9].reshape(-1,3,3),X[ids[:,1]])+p[:,9:]
    q=v[:,:2]/np.maximum(v[:,2:],1.e-8)
    pred=q*(K[0]*(1.+K[3]*(q*q).sum(1,keepdims=True)))+K[1:3]
    keep=((pred-uv)**2).sum(axis=1)<threshold**2
    counts=np.add.reduceat(keep,offsets[:-1])
    good=counts>=3
    keep&=good[ids[:,1]]
    new=ids[keep]
    new[:,1]=(np.cumsum(good)-1)[new[:,1]]
    off=np.zeros(good.sum()+1,np.int32)
    off[1:]=np.cumsum(counts[good])
    if len(new)<30:raise RuntimeError("Insufficient tracks after filtering")
    return X[good],new,uv[keep],off

def update_rec(rec,cams,K):
    rec.camera(1).params=K
    for i,c in enumerate(cams,1):
        rec.frame(i).set_cam_from_world(1,pc.Rigid3d(pc.Rotation3d(c[:9].reshape(3,3)),c[9:]))

def polish(rec,cams,K,coords,xy,edges,args,full=None):
    # Rebuild tracks from the untruncated match graph after a sparse solve.
    # Allow a larger residual here; the final pass still uses max_error.
    import export_model
    from copy import copy
    relaxed=copy(args)
    relaxed.max_error=max(6.,args.max_error)
    if hasattr(full,'solve_packed'):
        X,ids,offsets,uv=full.solve_packed(rec,relaxed)
        print('polish tracks/obs',len(X),len(ids))
        bundle.solve(cams,K,X,ids,offsets,uv,args.polish,1.,fast=getattr(args,'ba9',False),full_steps=True)
        update_rec(rec,cams,K)
        return
    assignment,X,_=(full.solve(rec,relaxed) if full is not None else
                    export_model.triangulate(rec,edges,xy,relaxed))
    feat=np.flatnonzero(assignment.ravel()>=0)
    pid=assignment.ravel()[feat]
    order=np.argsort(pid,kind='stable')
    offsets=np.zeros(len(X)+1,np.int32)
    offsets[1:]=np.cumsum(np.bincount(pid,minlength=len(X)))
    ids=np.column_stack((feat[order]//args.features,pid[order])).astype(np.int32)
    print('polish tracks/obs',len(X),len(ids))
    bundle.solve(cams,K,X,ids,offsets,coords[feat[order]],args.polish,1.)
    update_rec(rec,cams,K)

def reconstruct(files,cam,xy,edges,args,times,mark,full=None):
    K=cam.params.copy()
    n=len(xy)
    padded=np.zeros((n,args.features,2))
    for i,x in enumerate(xy):padded[i,:len(x)]=x
    coords=padded.reshape(-1,2)
    if full is not None:full.coords=coords
    geometry=poses(edges,coords,K,args)
    mark('calibrate_db')
    t=clock()
    fused=getattr(args,'fused',False)
    if fused:
        import fast_pose
    prune=fast_pose.filter_obs if fused else filter_obs
    rec,R,links=graph(files,cam,edges,geometry,args.weighted,fused)
    off,feat=tracks(links,n,args)
    times['graph']=round(clock()-t,6)
    t=clock()
    cams,X,ids,uv=position(R,K,coords,off,feat,args)
    X,ids,uv,off=prune(cams,K,X,ids,uv,off,.055*K[0])
    times['position']=round(clock()-t,6)
    t=clock()
    solve_opts={'fast':True,'full_steps':True} if getattr(args,'ba9',False) else {}
    for step in range(args.ba_rounds):
        bundle.solve(cams,K,X,ids,off,uv,args.ba_steps,2. if step==0 else 1.,**solve_opts)
        X,ids,uv,off=prune(cams,K,X,ids,uv,off,4 if step+1==args.ba_rounds else 8)
    print("solve points",len(X),"min support",np.bincount(ids[:,0],minlength=n).min())
    update_rec(rec,cams,K)
    if args.polish:
        at=clock()
        polish(rec,cams,K,coords,xy,edges,args,full)
        times['polish']=round(clock()-at,6)
    times["ba"]=round(clock()-t,6)
    print("graph GP BA",times['graph'],times['position'],times['ba'])
    return rec
