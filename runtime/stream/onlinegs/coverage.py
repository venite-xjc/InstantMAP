"""Incremental coverage correction. Called only on a new training camera."""
import ctypes as ct
from pathlib import Path
import numpy as np
import torch
from . import _gs_append

_fill=ct.CDLL(str(Path(__file__).with_name('_coverage.so'))).fill_seeds
_fill.argtypes=[ct.c_int]*2+[ct.c_float]*2+[ct.c_int]*2+[ct.c_void_p]*6
_fill.restype=ct.c_int

@torch.no_grad()
def extend(gs,s,key):
    if key not in gs.train or not hasattr(s,'K') or len(gs.g.get_xyz)>2_100_000:return 0
    ids=s.ids[key]
    p=s.xyz[ids[(ids>=0)&(ids<s.nx)]]
    if len(p)<12:return 0
    row=s.C[key]
    q=p@row[:9].reshape(3,3).T+row[9:]
    q=q[np.isfinite(q).all(1)&(q[:,2]>1.e-5)]
    if len(q)<12:return 0
    sink=gs.sink
    w,h,f=sink.width,sink.height,sink.focal
    q[:,:2]=q[:,:2]/q[:,2:3]*f+[w*.5-.5,h*.5-.5]
    cam=sink.camera(key)
    state=gs.render_for_error()
    rgb=cam.original_image.contiguous()
    pred=state.render_byte_images([cam])[0].contiguous()
    assert rgb.dtype==pred.dtype==torch.uint8 and rgb.shape==pred.shape==(3,h,w)
    args=dict(dtype=torch.float32,device=rgb.device)
    xyz=torch.as_tensor(q,**args).contiguous()
    pose=torch.as_tensor(row,**args).contiguous()
    out=torch.zeros(((w+9)//10*((h+9)//10),15),**args)
    result=_fill(w,h,f,sink.world_scale,len(q),key,xyz.data_ptr(),pose.data_ptr(),
                  rgb.data_ptr(),pred.data_ptr(),out.data_ptr(),torch.cuda.current_stream().cuda_stream)
    if result:raise RuntimeError(f'Seed projection failed with CUDA error {result}')
    # Cap the patch size without systematic scanline bias.
    indices=torch.nonzero(out[:,14],as_tuple=True)[0]
    if len(indices)<4:return 0
    if len(indices)>3000:
        indices=indices[torch.arange(3000,device=indices.device)*len(indices)//3000]
    from .stability import confirmed
    rows=confirmed(gs,s,key,out[indices,:14])
    if len(rows)<4:return 0
    rows[:,3]=-2.19722458
    rows[:,4:7]-=.32
    _gs_append.patch(gs.g.training_storage,rows)
    indices=rows
    gs.added+=len(indices)
    gs.inserts+=1
    return len(indices)
