"""Build full tracks while camera estimation runs. Input order is unchanged."""
import ctypes as ct
from pathlib import Path
import numpy as np

lib=ct.CDLL(str(Path(__file__).with_name('_tri_async.so')))
I,P=ct.c_int,ct.c_void_p
lib.connect_tracks.argtypes=[I,I,I,P,I,P,P,P]
lib.solve_tracks.argtypes=[I,I,I]+[P]*9+[I,ct.c_double,I]

def prepare(n,k,minimum,edges):
    # This call has no dependency on poses or focal length. direct.graph
    # rejects disconnected models before solve() is allowed to consume it.
    pairs=np.concatenate([m+np.array([i*k,j*k],np.uint32) for i,j,_,m in edges])
    pairs=np.ascontiguousarray(pairs,np.int32)
    off=np.empty(n*k//minimum+1,np.int32)
    links=np.empty(n*k,np.int32)
    count=lib.connect_tracks(n,k,len(pairs),pairs.ctypes.data,minimum,
                             off.ctypes.data,links.ctypes.data,None)
    if count<=0:raise RuntimeError("No connected tracks")
    return off[:count+1],links[:off[count]]

class FullTracks:
    def __init__(self,pool,n,edges,args):
        self.n,self.k,self.minimum=n,args.features,args.min_track
        self.future=pool.submit(prepare,n,self.k,self.minimum,edges)
        self.coords=None

    def solve(self,rec,args):
        n,k=self.n,self.k
        off,links=self.future.result()
        if (rec.num_reg_images()!=n or args.min_track!=self.minimum or
            self.coords.shape!=(n*k,2) or self.coords.dtype!=np.float64 or
            not self.coords.flags.c_contiguous):raise ValueError('Invalid full track inputs')
        R,C=np.empty((n,3,3)),np.empty((n,3))
        for i in range(n):
            im=rec.image(i+1)
            R[i]=im.cam_from_world().rotation.matrix()
            C[i]=im.projection_center()
        param=np.ascontiguousarray(rec.camera(1).params,np.float64)
        if not np.isfinite(C).all():raise ValueError('Invalid camera centers')
        ids=np.full((n,k),-1,np.int32)
        xyz=np.empty((len(off)-1,3))
        errors=np.empty(len(xyz))
        # The optional relaxed solve must not prune the final observation set.
        buf=(off,links.copy(),self.coords,param,R,C,ids,xyz,errors)
        count=lib.solve_tracks(n,k,len(off)-1,*(a.ctypes.data for a in buf),
                               args.min_track,args.max_error,min(args.threads,12))
        if count<=0:raise RuntimeError("No valid triangulated points")
        return ids,xyz[:count],errors[:count]
