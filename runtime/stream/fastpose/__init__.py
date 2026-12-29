"""Independent robust minimal-pose estimator and SIMPLE_RADIAL refinement."""
from pathlib import Path
import ctypes as ct
import numpy as np
_lib=ct.CDLL(str(Path(__file__).with_name('_pose.so')))
_lib.solve_pose.argtypes=[ct.c_int]*4+[ct.c_void_p]*7
_lib.solve_pose.restype=ct.c_int

def solve(X,uv,K,w,h,min_pnp):
    X,uv,K=(np.ascontiguousarray(a,np.float64) for a in (X,uv,K))
    n=len(X)
    if X.shape!=(n,3) or uv.shape!=(n,2) or K.shape!=(4,) or w<=0 or h<=0 or min_pnp<6:
        raise ValueError('invalid camera or match dimensions')
    if n<min_pnp:return None
    c=np.empty(12);sel=np.empty(n,np.int32);med=ct.c_double();cells=ct.c_int()
    m=_lib.solve_pose(n,w,h,min_pnp,X.ctypes.data,uv.ctypes.data,K.ctypes.data,
            c.ctypes.data,sel.ctypes.data,ct.byref(med),ct.byref(cells))
    if m==0:return None
    return c,sel[:m],dict(correspondences=n,inliers=m,grid=cells.value,pnp_med=med.value)


_lib.collect_pose.argtypes = [ct.c_int]*7+[ct.c_void_p]*9
_lib.collect_pose.restype = ct.c_int


class Associations:
    """One per session. Valid until the next solve, which copies inlier IDs."""
    def __init__(self, stride):
        self.j = np.empty(stride, np.int32)
        self.p = np.empty(stride, np.int32)
        self.X = np.empty((stride,3), np.float64)
        self.uv = np.empty((stride,2), np.float64)
        self.outputs = tuple(a.ctypes.data for a in (self.j,self.p,self.X,self.uv))

    def collect(self, ref, packed, ids, xyz, nx, xy, k):
        if (packed.shape != (len(ref), k) or k > len(self.j) or ids.shape[1] != len(self.j) or
                xy.shape != (len(xy),2) or xy.dtype not in (np.float32,np.float64) or
                len(xyz) < nx or xyz.shape[1] != 3 or xyz.dtype != np.float64 or
                any(a.dtype != np.int32 for a in (ref,packed,ids)) or
                any(not a.flags.c_contiguous for a in (ref,packed,ids,xyz,xy))):
            raise ValueError('Inconsistent association arrays')
        n = _lib.collect_pose(len(ref), k, len(self.j), nx, len(ids), len(xy),
            int(xy.dtype == np.float32), ref.ctypes.data, packed.ctypes.data,
            ids.ctypes.data, xyz.ctypes.data, xy.ctypes.data, *self.outputs)
        if n < 0:
            raise RuntimeError('Invalid PnP association')
        return self.j[:n], self.p[:n], self.X[:n], self.uv[:n]
