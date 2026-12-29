import ctypes as ct
from pathlib import Path
import numpy as np

def verify(xy,pairs,raw,w,h,args):
    count,k=raw.shape
    coords=np.zeros((len(xy),k,2),np.float32)
    size=max(w,h)*.5
    if getattr(args,'fused',False):
        import fast_pose
        fast_pose.normalized(xy,coords,w,h)
    else:
        for i,x in enumerate(xy):
            coords[i,:len(x)]=(x-[w/2,h/2])/size
    pairs=np.ascontiguousarray(pairs,np.int32)
    f=np.empty((count,3,3),np.float32)
    result=np.empty((count,k),np.int32)
    lengths=np.empty(count,np.int32)
    lib=ct.CDLL(str(Path(__file__).with_name('verify.so')))
    device=hasattr(raw,'addresses')
    fn=lib.verify_rows if device else lib.verify
    source=raw.addresses if device else raw
    p,n=ct.c_void_p,ct.c_int
    fn.argtypes=[p,n,n,p,n,p,n,ct.c_float,p,p,p]
    err=fn(coords.ctypes.data,len(xy),k,pairs.ctypes.data,count,source.ctypes.data,args.trials,2.3/size,
           result.ctypes.data,lengths.ctypes.data,f.ctypes.data)
    if err:raise RuntimeError(f"Geometry error {err}")
    valid=np.flatnonzero(lengths>=18)
    # Enforce rank two for focal estimation. Inlier testing is entirely on the device.
    u,s,v=np.linalg.svd(f[valid].astype(np.float64))
    s[:,2]=0
    T=np.array([[1/size,0,-w/2/size],[0,1/size,-h/2/size],[0,0,1.]])
    matrices=T.T@((u*s[:,None,:])@v)@T
    if getattr(args,'fused',False):
        return fast_pose.edges(result,lengths,valid,pairs,matrices)
    edges=[]
    for a,m in zip(valid,matrices):
        packed=result[a,:lengths[a]]
        packed=packed[packed>=0]
        if len(packed)<16:continue
        i,j=pairs[a]
        edges.append((int(i),int(j),m,packed.view(np.uint16).reshape(-1,2).astype(np.uint32)))
    return edges
