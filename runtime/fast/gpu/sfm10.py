"""Single-camera image-only SfM. Scene policies are inferred from matches.

A single SfM entry point for a directory of unordered or ordered pictures.
No reference poses, learned scene IDs or separate image-count presets.
"""
import argparse
import ctypes as ct
from concurrent.futures import ThreadPoolExecutor
from copy import copy
import json
from pathlib import Path
from time import perf_counter as clock

import engine
from pipeline import pc,np
import bearing10, bundle, direct, fast_pose, focal10, frontend, geometry9
import memory_model, online10, resect10, tri9
from online import DeviceRows,keep_match
from functools import lru_cache
from instantmap.sfm.offline import coupling, recovery

@lru_cache(None)
def graph_library():
    lib=ct.CDLL(str(engine.ROOT/'_graph10.so'))
    lib.preview_points.argtypes=[ct.c_void_p,ct.c_int,ct.c_int,ct.c_void_p,ct.c_void_p]
    return lib

def close():
    with engine._device_lock:
        if graph_library.cache_info().currsize:graph_library().release_graph()

class CalibratedMatcher(online10.Matcher):
    """Estimate lens conditioning once with a subset of completed early rows.

    No extra match jobs or device-wide barrier. We keep the final global
    calibration check since a prefix may not represent all photographs.
    """
    pilot=None
    def _advance(self,lib,group,new,final):
        super()._advance(lib,group,new,final)
        if self.pilot is not None or final or len(self.parts)<2:return
        k=self.parts[-1][0]
        if k>=self.args.features:return
        # Fixed adjacent pairs in the first two complete chunks. Each of
        # these pairs is guaranteed to be requested regardless of arrival
        # order. Never choose a sample by the order in which JPEGs decoded.
        limit=min(self.n,self.chunk*2)
        if not self.available[:limit].all():return
        rows=[(q,addr) for width,q,addr in self.parts if width==k]
        ids=np.concatenate([q for q,_ in rows])
        pointers=np.concatenate([base+np.arange(len(q),dtype=np.uintp)*k*4 for q,base in rows])
        i,j=self.pairs[ids].T
        sel=np.flatnonzero((j<limit)&(j-i<=self.args.adjacent))
        if len(sel)<sum(max(limit-t,0) for t in range(1,self.args.adjacent+1)):
            self.pilot={'incomplete':True}
            return
        sel=sel[np.argsort(ids[sel])][:256]
        frames,inv=np.unique(self.pairs[ids[sel]],return_inverse=True)
        frames=np.ascontiguousarray(frames,np.int32)
        pairs=np.ascontiguousarray(inv.reshape(-1,2),np.int32)
        size=np.empty(2,np.int32)
        xy=np.empty((len(frames),k,2),np.float32)
        rc=lib.preview_points(frames.ctypes.data,len(frames),k,xy.ctypes.data,size.ctypes.data)
        if rc:raise RuntimeError(f'Cannot sample completed features ({rc})')
        cfg=copy(self.args)
        cfg.features=k
        cfg.trials=128
        edges=geometry9.verify(xy,pairs,DeviceRows(pointers[sel],k),*map(int,size),cfg)
        self.pilot={'tested':len(sel),'verified':len(edges)}
        if len(edges)<64:return
        focal10.focal_estimate(edges,*map(int,size),self.pilot)
        if self.pilot['weak']:
            self.args.feature_limits=(self.args.features,)*2

def config():
    a=engine.config()
    a.infra9=a.vector_top2=a.gp9=a.ba9=a.fused=True
    a.features=6144
    return a

def verify(xy,pairs,raw,w,h,a):
    # Keep each GPU verification scratch allocation bounded, including
    # when the input exceeds the CUDA grid-y limit.
    size=min(65535, (128<<20)//a.features)
    if len(pairs)<=size:
        return geometry9.verify(xy,pairs,raw,w,h,a)
    chunks=[]
    for i in range(0,len(pairs),size):
        part=(DeviceRows(raw.addresses[i:i+size],a.features)
              if hasattr(raw,'addresses') else raw[i:i+size])
        chunks.append(geometry9.verify(xy,pairs[i:i+size],part,w,h,a))
    def cat(key):
        return np.concatenate([getattr(g,key) for g in chunks])
    offsets=np.r_[np.int32(0),np.cumsum(cat('lengths'),dtype=np.int32)]
    return geometry9.Edges(cat('pairs'),offsets,cat('matches'),cat('matrices'),a.features)

def orient(geometry,coords,K):
    """A half turn around t changes R but not E. Refit only rejected poses."""
    T,links,off,valid=geometry
    support=np.add.reduceat(valid,off[:-1])
    weak=np.flatnonzero((support<13)&(np.diff(off)>=100)&(support<.2*np.diff(off)))
    if not len(weak):return 0
    # The two rays projected onto t's orthogonal complement must have
    # the same direction if the scene is in front of both cameras.
    q=off[weak,None]+np.diff(off)[weak,None]*np.arange(1,17)//17
    x,y=((coords[links[q]]-K[1:3])/K[0]).transpose(2,0,1,3)
    rot=T[weak,:9].reshape(-1,3,3)
    u=x@rot[:,:,:2].transpose(0,2,1)+rot[:,None,:,2]
    t=T[weak,None,9:]
    score=(u[:,:,:2]*y).sum(2)+u[:,:,2]-(u*t).sum(2)*((y*t[:,:,:2]).sum(2)+t[:,:,2])
    idx=weak[(score<-.01).sum(1)>=14]
    if not len(idx):return 0
    trial=T[idx].copy()
    r=trial[:,:9].reshape(-1,3,3)
    t=trial[:,9:]
    r[:]=2*t[:,:,None]@(t[:,None,:]@r)-r
    span=np.diff(off)[idx]
    boundaries=np.r_[np.int32(0),np.cumsum(span,dtype=np.int32)]
    gather=np.arange(boundaries[-1])+np.repeat(off[idx]-boundaries[:-1],span)
    uv=np.ascontiguousarray(((coords[links[gather]]-K[1:3])/K[0]).reshape(-1,4),np.float32)
    mask=np.empty(len(uv),np.int32)
    fn=ct.CDLL(str(engine.ROOT/'pose.so')).improve
    fn.argtypes=[ct.c_int]*2+[ct.c_void_p]*3+[ct.c_double,ct.c_void_p]
    rc=fn(len(idx),len(uv),trial.ctypes.data,boundaries.ctypes.data,uv.ctypes.data,
          3./K[0],mask.ctypes.data)
    if rc:raise RuntimeError('Cheirality recheck failed')
    new=np.add.reduceat(mask,boundaries[:-1])
    # Reopening an edge can change the topology of the whole graph.
    # Demand strong, spatially independent evidence before admitting it.
    good=(new>=np.maximum(100,.75*span))&(new>support[idx])
    T[idx[good]]=trial[good]
    take=np.repeat(good,span)
    valid[gather[take]]=mask[take]
    return int(good.sum())

def tracks(links,n,a):
    native=ct.CDLL(str(engine.ROOT/'_tracks10.so')).tracks10
    I,P=ct.c_int,ct.c_void_p
    native.argtypes=[I,I,I,P,I,I,P,P]
    if links.dtype!=np.int32 or links.shape!=(len(links),2) or not links.flags.c_contiguous:
        raise ValueError('Invalid feature links')
    off=np.empty(n*a.features//3+1,np.int32)
    buf=np.empty(n*a.features,np.int32)
    count=native(n,a.features,len(links),links.ctypes.data,a.tracks,a.longest,
                 off.ctypes.data,buf.ctypes.data)
    if count<=0:raise RuntimeError('Empty track set')
    return off[:count+1],buf[:off[count]]

def solve(files,xy,edges,cam,a,full,mark,stats,*,streaming=False):
    """Allocate scarce observations first. Restore the complete graph before handoff."""
    K=cam.params.copy()
    n=len(xy)
    padded=np.zeros((n,a.features,2))
    for row,pts in zip(padded,xy):row[:len(pts)]=pts
    coords=full.coords=padded.reshape(-1,2)
    pose_cfg=copy(a)
    pose_cfg.threads=min(a.threads,16)
    report=stats.setdefault('compression',{})
    estimator=coupling.thin(n,edges,a,report)
    pose_cfg.edge_cap=estimator.width
    pose_cfg.adaptive_pose=not streaming
    geom=direct.poses(estimator,coords,K,pose_cfg)
    stats['reoriented']=orient(geom,coords,K)
    recovery.retain_stronger(pose_cfg,geom,coords,K,orient)
    stats['pose_budget']=getattr(pose_cfg,'pose_budget',{})
    mark('relative')
    rec,R,links=direct.graph(files,cam,edges,geom,a.weighted,True)
    mark('rotation')
    # Where possible, use matched rays to estimate a robust depth prior.
    # This only seeds the centers. All 6 degrees of freedom remain free.
    cams=bearing10.initialize(R,K,coords,edges,a)
    stats['plane_supported']=cams is not None
    if cams is None:
        off,feat=coupling.tracks(links,n,a,tracks,report)
        cams,X,obs,uv=direct.position(R,K,coords,off,feat,a)
        X,obs,uv,off=fast_pose.filter_obs(cams,K,X,obs,uv,off,.055*K[0])
        stats['ba_input']=[len(X),len(obs)]
        schedule=[(0.,a.ba_steps,2.),(0.,a.ba_steps,1.)]
    else:
        # No initial 3D point estimates. Retriangulate from broad to tight
        # tolerances, using a stratified subset in the first coarse solve.
        # A large reduced camera system has cubic factorization cost.
        # Limit repeated solves at loose tolerances, keep all final steps.
        first,second=(10,7) if n>=1024 else (20,13)
        schedule=[(.055*K[0],first,4.),(10.,second,1.6),(4.,12,.24)]
    mark('position')
    for j,(gate,steps,scale) in enumerate(schedule):
        if gate:
            direct.update_rec(rec,cams,K)
            relaxed=copy(a)
            relaxed.max_error=max(gate,a.max_error)
            assignment,X,_=full.solve(rec,relaxed)
            if j and resect10.repair(full,assignment,X,cams,K):
                direct.update_rec(rec,cams,K)
                assignment,X,_=full.solve(rec,relaxed)
            obs,off,uv=full._pack(assignment,X)
            if j<2 and len(X)>9:
                # Preserve every track supporting low-coverage cameras.
                # Sample redundant observations only as whole tracks.
                stride=3 if j==0 else 2
                counts=np.bincount(obs[:,0],minlength=n)
                sparse=counts<stride*a.tracks
                keep=(np.arange(len(X))%stride)==0
                keep[obs[sparse[obs[:,0]],1]]=True
                sampled=keep[obs[:,1]]
                obs=obs[sampled]
                obs[:,1]=(np.cumsum(keep,dtype=np.int32)-1)[obs[:,1]]
                uv=uv[sampled]
                off=np.r_[np.int32(0),np.cumsum(np.diff(off)[keep],dtype=np.int32)]
                X=X[keep]
        result=bundle.solve(cams,K,X,obs,off,uv,steps,scale,fast=True,full_steps=streaming)
        stats.setdefault('ba_work',[]).append([len(X),len(obs),int(result[2]),int(result[3])])
        if not gate and j+1<len(schedule):
            X,obs,uv,off=fast_pose.filter_obs(cams,K,X,obs,uv,off,8)
    direct.update_rec(rec,cams,K)
    # Restore all verified tracks. The provisional graph only determined the
    # initial poses. A camera can now regain support on independent landmarks.
    ids,X,_=full.solve(rec,a)
    if recovery.resect(full,ids,X,cams,K,a,report):
        direct.update_rec(rec,cams,K)
        ids,X,_=full.solve(rec,a)
    obs,off,uv=full._pack(ids,X)
    state=bundle.solve(cams,K,X,obs,off,uv,a.ba_steps,1.,fast=True,full_steps=streaming)
    report.update(return_obs=len(obs),return_tracks=len(X),
                  return_steps=int(state[2]),return_accept=int(state[3]))
    direct.update_rec(rec,cams,K)
    mark('ba')
    return rec

def reconstruct(image_dir,*,image_sink=None):
    with engine._device_lock:
        return _run(image_dir,image_sink)

def _run(image_dir,image_sink):
    a=config()
    times={}
    stats={'compression':{}}
    start=last=clock()
    def mark(key):
        nonlocal last
        now=clock()
        times[key]=now-last
        last=now
    files=sorted(f for f in Path(image_dir).iterdir() if f.suffix.lower() in ('.jpg','.jpeg','.png'))
    n=len(files)
    if not 3<=n<=4096:raise ValueError('Expected 3 to 4096 images')
    capacity=a.features
    select=coupling.propose(engine.p.select_pairs,stats['compression'])
    online=CalibratedMatcher(n,a,engine.p.match,select)
    w,h,points,lib,colors=frontend.extract(files,a,online,image_sink=image_sink,library=graph_library())
    try:
        pairs,raw,stats['overlap']=online.result()
        stats['pilot']=online.pilot
        mark('frontend')
        xy=[x[:a.features] for x in points]
        edges=verify(xy,pairs,raw,w,h,a)
        if not len(edges):raise RuntimeError('No geometrically verified pairs')
        mark('verify')
        d=stats['calibration']={}
        focal=focal10.focal_estimate(edges,w,h,d)
        stats['initial_width']=a.features
        # When the most numerous matches do not constrain the lens, use
        # the remaining descriptors already extracted on the device.
        if d['weak'] and a.features<capacity:
            if lib.release_matches():raise RuntimeError('Cannot release initial rows')
            expanded=copy(a)
            expanded.features=capacity
            addr=keep_match(lib,pairs,capacity,a.ratio)
            raw=DeviceRows(addr+np.arange(len(pairs),dtype=np.uintp)*capacity*4,capacity)
            richer=verify(points,pairs,raw,w,h,expanded)
            fine={}
            if len(richer) and len(np.unique(richer.pairs))>=len(np.unique(edges.pairs)):
                estimate=focal10.focal_estimate(richer,w,h,fine)
                if not fine['weak'] or (fine.get('informative',0)>=5 and fine.get('cluster',0.)>=.25):
                    focal=estimate
                edges,xy,a=richer,points,expanded
            stats['refined_calibration']=fine
    finally:
        if lib.release_matches():raise RuntimeError('Cannot release match buffers')
    mark('calibration')
    if d['weak']:
        # Near-parallel views give ill-conditioned five-point samples.
        # Use the existing nonminimal solver and full support weights.
        a.minimal=False
    a.weighted=True
    cam=pc.Camera.create_from_model_name(1,'SIMPLE_RADIAL',focal,w,h)
    cam.has_prior_focal_length=True
    with ThreadPoolExecutor(1) as pool:
        full=tri9.FullTracks(pool,n,edges,a)
        rec=solve(files,xy,edges,cam,a,full,mark,stats)
    ready=getattr(image_sink,'on_cameras_ready',None)
    if ready is not None:ready(rec.camera(1).params.copy(),tuple(f.name for f in files))
    ids,xyz,errors=full.solve(rec,a)
    mark('triangulate')
    model=memory_model.build(rec,xy,colors,ids,xyz,errors)
    if hasattr(image_sink,'bind_tracks'):image_sink.bind_tracks(full)
    mark('handoff')
    times['total']=last-start
    stats.update(input=n,registered=len(model.names),points=len(xyz),initial_f=focal,
                 camera=model.intrinsics.tolist(),min_obs=model.min_obs,pairs=len(pairs),
                 edges=len(edges),inliers=len(edges.matches),reproj=float(errors.mean()),
                 track_len=model.length,times=times,args=vars(a))
    return model,stats

if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('images',type=Path)
    p.add_argument('output',type=Path)
    args=p.parse_args()
    if args.output.exists():p.error('Choose a new output directory')
    try:
        model,stats=reconstruct(args.images)
        stats['validated']=model.validate()
        args.output.mkdir(exist_ok=False,parents=True)
        model.save(args.output/'sparse.npz')
        (args.output/'timing.json').write_text(json.dumps(stats,indent=2,allow_nan=False))
        print('READY',stats['registered'],stats['points'],stats['times'],flush=True)
    finally:close()
