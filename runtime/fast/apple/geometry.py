"""InstantMAP's normalized eight-point verification and lens initialization."""
import ctypes as ct
import numpy as np
from .matcher import P, I, F, ROOT, check, library
from .build.geometry import Edges, _edges
from ..gpu.focal10 import focal_estimate


def verify(xy,pairs,raw,w,h,trials):
    xy=np.asarray(xy)
    raw=np.asarray(raw)
    pairs=np.asarray(pairs)
    if (xy.ndim!=3 or xy.shape[2]!=2 or raw.ndim!=2 or
            pairs.shape!=(len(raw),2) or xy.shape[1]<raw.shape[1] or
            not np.issubdtype(pairs.dtype,np.integer) or raw.dtype!=np.int32 or
            not 0<len(raw) or pairs.min()<0 or pairs.max()>=len(xy) or
            not (256<=raw.shape[1]<=8192 and raw.shape[1]%256==0) or
            not 0<trials<=4096 or min(w,h)<=0):
        raise ValueError('Invalid verification inputs')
    n=len(pairs)
    k=raw.shape[1]
    # RANSAC seeds depend on the local pair number. Preserve the original
    # sfm10.verify chunk boundaries when constructing large maps.
    limit=min(65535,(128<<20)//k)
    if n>limit:
        chunks=[verify(xy,pairs[i:i+limit],raw[i:i+limit],w,h,trials)
                for i in range(0,n,limit)]
        def cat(key):
            return np.concatenate([getattr(c,key) for c in chunks])
        offsets=np.r_[np.int32(0),np.cumsum(cat('lengths'),dtype=np.int32)]
        return Edges(cat('pairs'),offsets,cat('matches'),cat('matrices'),k)
    pairs=np.ascontiguousarray(pairs,dtype='i4')
    raw=np.ascontiguousarray(raw)
    size=max(w,h)*.5
    coords=np.ascontiguousarray((xy[:,:k]-np.array([w*.5,h*.5]))/size,dtype='f4')
    if not np.isfinite(coords).all():
        raise ValueError('Nonfinite feature coordinates')
    meta=np.empty(11*n+1,dtype='i4')
    packed=np.empty(n*k,dtype='i4')
    lib=library()
    lib.im_verify.argtypes=[ct.c_char_p,P,I,I,P,I,P,I,F,P,P]
    check(lib.im_verify(bytes(ROOT),coords.ctypes.data,len(coords),k,pairs.ctypes.data,n,
                        raw.ctypes.data,trials,2.3/size,meta.ctypes.data,packed.ctypes.data))
    return _edges(pairs,meta,packed,k,w,h)


def calibration_pilot(matcher,xy,w,h,args,report):
    """Reconstruct the first two complete upload windows in filename order.

    Reuse coarse scores already on the host. Only the adjacent prefix pairs
    can affect the final feature budget in sfm10.CalibratedMatcher.
    """
    def run(pairs,counts):
        n=len(xy)
        chunk=min(args.chunk,max(2,n//3))
        limit=2*chunk
        if n-limit<5 or not args.adaptive or chunk<6:
            return
        idx=np.flatnonzero(pairs[:,1]<limit)
        i,j=pairs[idx].T
        score=np.full((limit,limit),-1,'i4')
        score[i,j]=score[j,i]=counts[idx]
        for stop in (chunk,limit):
            prefix=score[:stop,:stop]
            if np.median(np.partition(prefix,-5,axis=1)[:,-5])<.16*args.coarse:
                return
        width=getattr(args,'feature_limits',(6144,3072))[1]
        chosen=pairs[idx[j-i<=args.adjacent][:256]]
        if width>=matcher.shape[1] or len(chosen)<64:
            return
        raw=matcher.match(chosen,width,args.ratio)
        edges=verify(xy[:limit],chosen,raw,w,h,128)
        pilot=report['pilot']={'tested':len(chosen),'verified':len(edges)}
        if len(edges)>=64:
            focal_estimate(edges,w,h,pilot)
            if pilot['weak']:
                args.feature_limits=(matcher.shape[1],)*2
    return run


def calibrate(matcher,xy,pairs,raw,w,h,args):
    """The weak-calibration retry in gpu/sfm10.py uses the full feature bank."""
    edges=verify(xy,pairs,raw,w,h,args.trials)
    if not len(edges):
        raise RuntimeError('No geometrically verified pairs')
    report={}
    focal=focal_estimate(edges,w,h,report)
    if report['weak'] and args.features<matcher.shape[1]:
        expanded=matcher.match(pairs,matcher.shape[1],args.ratio)
        richer=verify(xy,pairs,expanded,w,h,args.trials)
        fine={}
        if len(richer) and len(np.unique(richer.pairs))>=len(np.unique(edges.pairs)):
            estimate=focal_estimate(richer,w,h,fine)
            if not fine['weak'] or (fine.get('informative',0)>=5 and fine.get('cluster',0.)>=.25):
                focal=estimate
            edges,raw,args.features=richer,expanded,matcher.shape[1]
        report['refined_calibration']=fine
    if report['weak']:
        args.minimal=False
    args.weighted=True
    return edges,focal,report,raw
