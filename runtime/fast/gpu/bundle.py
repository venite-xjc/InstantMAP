"""CUDA Levenberg-Marquardt with point Schur elimination and shared intrinsics."""
import ctypes as ct
from pathlib import Path
import numpy as np
import pycolmap as pc

lib=ct.CDLL(str(Path(__file__).with_name("ba.so")))
fn=lib.optimize
fn.argtypes=[ct.c_int]*3+[ct.c_void_p]*6+[ct.c_int,ct.c_double,ct.c_void_p]

from functools import lru_cache

@lru_cache(None)
def ba9():
    mod=ct.CDLL(str(Path(__file__).with_name('_ba9.so')))
    mod.optimize.argtypes=mod.optimize_full.argtypes=fn.argtypes
    if mod.warm_ba():raise RuntimeError('SfM BA initialization failed')
    return mod

def solve(cams,K,X,ids,offsets,uv,steps,scale,*,fast=False,full_steps=False):
    arrays=(cams,K,X,ids,offsets,uv)
    if any(not x.flags.c_contiguous for x in arrays) or [x.dtype for x in arrays]!=[np.float64]*3+[np.int32]*2+[np.float64]:
        raise ValueError("Invalid BA layout")
    if (cams.shape!=(len(cams),12) or K.shape!=(4,) or X.shape!=(len(X),3) or
        not len(ids) or ids.shape!=(len(ids),2) or uv.shape!=(len(ids),2) or
        offsets.shape!=(len(X)+1,) or offsets[0]!=0 or np.any(offsets[1:]<offsets[:-1]) or
        offsets[-1]!=len(ids) or ids[:,0].max()>=len(cams) or ids[:,1].max()>=len(X) or ids.min()<0):
        raise ValueError("Bad observations")
    stats=np.zeros(4)
    optimize=fn
    if fast:
        optimize=ba9().optimize_full if full_steps else ba9().optimize
    rc=optimize(len(cams),len(X),len(ids),*(x.ctypes.data for x in arrays),steps,scale,stats.ctypes.data)
    if rc or not np.isfinite(stats).all() or stats[1]>stats[0]:
        raise RuntimeError(f"GPU BA returned {rc}: {stats}")
    print("CUDA LM",stats,flush=True)
    return stats

def refine(rec,xy,args):
    n=len(xy)
    uvmap=np.empty((n,args.features,2))
    for i,pts in enumerate(xy):uvmap[i,:len(pts)]=pts
    manager=pc.ObservationManager(rec)
    for it in range(args.ba_rounds):
        pts=list(rec.points3D.values())
        offsets=np.zeros(len(pts)+1,np.int32)
        offsets[1:]=np.cumsum([p.track.length() for p in pts])
        obs=np.array([(e.image_id-1,e.point2D_idx) for p in pts for e in p.track.elements],np.int32)
        uv=uvmap[obs[:,0],obs[:,1]]
        obs[:,1]=np.repeat(np.arange(len(pts)),np.diff(offsets))
        poses=np.zeros((n,12))
        for i in rec.reg_image_ids():
            pose=rec.image(i).cam_from_world()
            poses[i-1,:9]=pose.rotation.matrix().ravel()
            poses[i-1,9:]=pose.translation
        K=rec.camera(1).params.copy()
        X=np.array([p.xyz for p in pts])
        solve(poses,K,X,obs,offsets,uv,args.ba_steps,2. if it==0 else 1.)
        rec.camera(1).params=K
        for i in rec.reg_image_ids():
            pose=poses[i-1]
            rec.frame(i).set_cam_from_world(1,pc.Rigid3d(pc.Rotation3d(pose[:9].reshape(3,3)),pose[9:]))
        for p,x in zip(pts,X):p.xyz=x
        manager.filter_all_points3D(4 if it+1==args.ba_rounds else 8,1.)
        rec.normalize()

def mapping(v2,db,xy,args,times):
    from time import perf_counter as now
    t=now()
    opts=pc.GlobalPipelineOptions()
    opts.multiple_models=False
    opts.decompose_relative_pose=False
    opts.num_threads=args.threads
    opts.random_seed=42
    opts.image_path=""
    m=opts.mapper
    m.num_threads=args.threads
    m.track_required_tracks_per_view=args.tracks
    m.skip_retriangulation=m.skip_global_positioning=m.skip_bundle_adjustment=True
    models=pc.ReconstructionManager()
    pc.GlobalPipeline(opts,db,models).run()
    if not models.size():raise RuntimeError("No reconstruction")
    rec=models.get(0)
    times['graph']=round(now()-t,6)
    t=now()
    v2.fast_position(rec,xy,args)
    times['position']=round(now()-t,6)
    t=now()
    refine(rec,xy,args)
    times['ba']=round(now()-t,6)
    print("graph GP BA",times['graph'],times['position'],times['ba'])
    return rec
