"""Multi-view free-space and footprint constraints for phone reconstructions."""
import ctypes as ct
from functools import lru_cache
import os
from pathlib import Path
from time import perf_counter
from types import SimpleNamespace

import numpy as np
import torch


@lru_cache(maxsize=1)
def _kernel():
    fn=ct.CDLL(str(Path(__file__).with_name('onlinegs')/'_footprint.so')).constrain
    fn.argtypes=[ct.c_int]*4+[ct.c_float]*3+[ct.c_void_p]*7
    fn.restype=ct.c_int
    return fn


def enabled():
    return os.getenv("INSTANTMAP_GUARD","1")!="0"


@torch.no_grad()
def _run(g, sink, state, order, pixels, strength, collect=True, cache=None):
    from onlinegs.stability import depth_grid
    if len(order)<4:return {}
    start=perf_counter()
    p=g.gaussian_parameters
    n=len(p.xyz)
    if not n:return {}
    for a,m in ((p.xyz,3),(p.scaling,3),(p.opacity,1)):
        if a.numel()!=n*m or a.dtype!=torch.float32 or not a.is_contiguous() or not a.is_cuda:
            raise ValueError('Invalid Gaussian tensor layout')
    device=p.xyz.device
    # One profile belongs to one solve. Its camera solution is fixed by
    # step 128, well before the first guard. Live poses never use this cache.
    if cache:
        views,depths=cache
    else:
        poses=np.asarray(state.C[order],dtype=np.float32).copy()
        poses[:,9:]*=sink.world_scale
        cfg=SimpleNamespace(sink=sink)
        grid=np.zeros((len(order),(sink.height+31)//32,(sink.width+31)//32),np.float32)
        if strength:
            for j,k in enumerate(order):
                depth=depth_grid(cfg,state,k)
                if depth is not None:grid[j]=depth
        views=torch.as_tensor(poses,device=device)
        depths=torch.as_tensor(grid,device=device)
        if cache is not None:cache.extend((views,depths))
    counts=torch.zeros(3,dtype=torch.int32,device=device)
    rc=_kernel()(n,len(order),sink.width,sink.height,sink.focal,pixels,strength,
        views.data_ptr(),depths.data_ptr(),p.xyz.data_ptr(),p.opacity.data_ptr(),
        p.scaling.data_ptr(),counts.data_ptr(),torch.cuda.current_stream(device).cuda_stream)
    if rc:raise RuntimeError(f'Gaussian footprint guard failed ({rc})')
    if not collect:return {}
    bad,low,large=counts.tolist()
    return dict(candidates=n,views=len(order),attenuated=bad,low_alpha_after=low,
                scales_limited=large,pixels=float(pixels),strength=float(strength),
                elapsed_s=round(perf_counter()-start,6))


def apply_filter(g,w2c,xyz,ids,width,height,focal,world_scale=1.,*,pixels=40.,strength=1.,_cache=None):
    poses=np.asarray(w2c)
    if len(poses)<4:return {}
    if not (0<=pixels<=4096 and 0<=strength<=5 and focal>0 and world_scale>0):
        raise ValueError('Invalid geometry filter settings')
    sink=SimpleNamespace(width=width,height=height,focal=float(focal),world_scale=float(world_scale))
    state=SimpleNamespace(ids=ids,xyz=xyz,nx=len(xyz),
             C=np.column_stack([poses[:,:3,:3].reshape(-1,9),poses[:,:3,3]]))
    order=np.rint(np.linspace(0,len(poses)-1,min(64,len(poses)))).astype(int)
    return _run(g,sink,state,order,pixels,strength,cache=_cache)


def live_limit(gs,state,final=False):
    """Clamp only scale here. The live mapper already runs its free-space vote."""
    if not enabled() or len(gs.train)<4:return
    keys=gs.train
    count=min(48 if final else 16,len(keys))
    order=[keys[k] for k in np.rint(np.linspace(0,len(keys)-1,count)).astype(int)]
    _run(gs.g,gs.sink,state,order,56.,0.,collect=False)



class GeometryConstraints:
    """Correct the model before the final fit, so color and coverage can adapt."""
    steps=(380,570,740,865,935)

    def __init__(self):
        self.history=[]
        self.grids=[]

    def __call__(self,step,g,m,focal):
        amount={380:.24,570:.38,740:.45,865:.42,935:.15}[step]
        stats=apply_filter(g,m.w2c,m.xyz,m.ids,m.width,m.height,float(focal),
                           _cache=self.grids,pixels=float(os.getenv('INSTANTMAP_RADIUS_PX','40')),
                           strength=amount*float(os.getenv('INSTANTMAP_FREE_SPACE','1')))
        self.history.append(dict(step=step,**stats))


def configure(profile):
    if enabled():profile.geometry_constraints=GeometryConstraints()
