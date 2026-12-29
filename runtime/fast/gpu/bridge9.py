"""Use the triangulator's original ordering in the asynchronous BA packer."""
from dataclasses import replace
from pathlib import Path
import ctypes as ct
import numpy as np
import infra8

class StagedImages(infra8.PreparedImages):
    def bind_tracks(self,tracks):
        self._pack=tracks._pack

    def pack(self,model):
        # Only immutable track data are used while the main thread creates
        # GS cameras. Do not keep the source's coordinate bank after packing.
        collect=self._pack
        del self._pack
        obs,offsets,uv=collect(model.ids,model.xyz)
        if not np.array_equal(np.diff(offsets),model.track_lengths):
            raise ValueError('Track lengths changed at the handoff')
        pose=np.column_stack((model.w2c[:,:,:3].reshape(-1,9),model.w2c[:,:,3]))
        return pose,model.intrinsics.copy(),model.xyz.copy(),obs,offsets,uv

_errors=ct.CDLL(str(Path(__file__).with_name('_errors9.so'))).errors9
_errors.argtypes=[ct.c_int]*3+[ct.c_void_p]*7
_errors.restype=ct.c_int

def correct(model,solution,arrays):
    # Only refresh the diagnostics. The fixed-intrinsics pose solution has
    # already been computed by the original solver in a private CUDA stream.
    T,X=solution[:2]
    _,K,_,obs,off,uv=arrays
    errors=np.empty(len(X))
    T=np.ascontiguousarray(T)
    rc=_errors(len(T),len(X),len(obs),*(a.ctypes.data for a in (T,K,X,obs,off,uv,errors)))
    if rc:raise ValueError('Invalid refined geometry')
    return replace(model,w2c=T,xyz=X,errors=errors)
