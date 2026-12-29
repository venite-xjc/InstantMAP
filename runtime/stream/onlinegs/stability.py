"""Regularizers run only between completed optimizer slices on the owner stream."""
import ctypes as ct
from pathlib import Path
import cv2
import numpy as np
import torch
from . import _gs_append
lib=ct.CDLL(str(Path(__file__).with_name('_stability.so')))
I,P,F=ct.c_int,ct.c_void_p,ct.c_float
lib.regularize.argtypes=[I,P,P,F,P]
lib.clean.argtypes=[I]*4+[F]+[P]*6
lib.regularize.restype=lib.clean.restype=I

@torch.no_grad()
def project(gs,strength=1.):
    p=gs.g.gaussian_parameters
    sh=_gs_append.packed_rest(p)
    n=len(p.xyz)
    assert sh.is_contiguous() and sh.dtype==torch.int8 and sh.shape==((n+31)//32,47,32)
    assert p.dc.is_contiguous() and p.dc.dtype==torch.float32 and p.dc.numel()==n*3
    if lib.regularize(n,sh.data_ptr(),p.dc.data_ptr(),strength,torch.cuda.current_stream().cuda_stream):
        raise RuntimeError('Directional regularization failed')
    gs.projections+=1

def depth_grid(gs,s,key):
    # Construct a conservative lower bound from neighboring measured tracks.
    w,h,f=gs.sink.width,gs.sink.height,gs.sink.focal
    ids=s.ids[key]
    ids=ids[(ids>=0)&(ids<s.nx)]
    if len(ids)<16:return
    pose=s.C[key]
    pts=s.xyz[ids]@pose[:9].reshape(3,3).T+pose[9:]
    pts=pts[np.isfinite(pts).all(1)&(pts[:,2]>1.e-5)]
    uv=pts[:,:2]*(f/pts[:,2:])+[w*.5,h*.5]
    valid=((uv>=0)&(uv<[w,h])).all(1)
    if valid.sum()<16:return
    x,y=(uv[valid]/32).astype(np.int32).T
    grid=np.full(((h+31)//32,(w+31)//32),1.e12,np.float32)
    np.minimum.at(grid,(y,x),pts[valid,2]*gs.sink.world_scale)
    cnt=cv2.boxFilter((grid<1.e10).astype(np.uint8),-1,(3,3),normalize=False,borderType=cv2.BORDER_CONSTANT)
    # Reject isolated or sparse patches. Using the minimum preserves silhouettes.
    return np.where(cnt>=2,cv2.erode(grid,np.ones((3,3),np.uint8)),0.).astype(np.float32)

@torch.no_grad()
def clean(gs,s,final=False):
    if len(gs.train)<8:return
    order=gs.train
    if not final:
        # Current neighborhood plus a rolling subset of the reference path.
        prefix=order[:-9]
        stride=max(1,len(prefix)//8)
        phase=(gs.sweeps*7)%stride
        order=prefix[phase::stride][:8]+order[-9:]
    else:
        order=[order[i] for i in np.linspace(0,len(order)-1,min(len(order),64)).round().astype(int)]
    depths=[];views=[]
    for k in order:
        d=depth_grid(gs,s,k)
        if d is None:continue
        depths.append(d)
        views.append(s.C[k])
    if len(views)<3:return
    T=np.array(views,dtype=np.float32)
    T[:,9:]*=gs.sink.world_scale
    p=gs.g.gaussian_parameters
    assert p.xyz.is_contiguous() and p.opacity.is_contiguous()
    assert p.xyz.dtype==p.opacity.dtype==torch.float32
    d=torch.as_tensor(np.stack(depths),device=p.xyz.device)
    V=torch.as_tensor(T,device=p.xyz.device)
    if gs.conflicts is None:gs.conflicts=torch.zeros(1,device=p.xyz.device,dtype=torch.int32)
    rc=lib.clean(len(p.xyz),len(V),gs.sink.width,gs.sink.height,gs.sink.focal,
        V.data_ptr(),d.data_ptr(),p.xyz.data_ptr(),p.opacity.data_ptr(),
        gs.conflicts.data_ptr(),torch.cuda.current_stream().cuda_stream)
    if rc:raise RuntimeError('Multi-view cleanup failed')
    gs.sweeps+=1

@torch.no_grad()
def confirmed(gs,s,key,rows):
    """Require independent photometric support along at least two other rays."""
    if len(rows)==0:return rows
    sink=gs.sink
    prev=[k for k in gs.train[-19:] if k!=key]
    paged=getattr(sink,'host_rows',False)
    if len(prev)<2 or (not paged and sink._target is None):return rows[:0]
    refs=np.asarray(prev)[-np.array([i for i in (1,2,4,7,11,16) if i<=len(prev)])]
    if len(refs)<2:return rows[:0]
    device=rows.device
    x=rows[:,:3]/sink.world_scale
    cams=s.C[refs]
    T=torch.as_tensor(cams,device=device,dtype=torch.float32)
    uvz=x@T[:,:9].reshape(-1,3,3).transpose(-1,-2)+T[:,None,9:]
    z=uvz[:,:,2]
    u=(uvz[:,:,0]*sink.focal/z+sink.width*.5).long()
    v=(uvz[:,:,1]*sink.focal/z+sink.height*.5).long()
    ok=(z>1.e-5)&(u>=0)&(u<sink.width)&(v>=0)&(v<sink.height)
    ctr=-np.einsum('nji,nj->ni',cams[:,:9].reshape(-1,3,3),cams[:,9:])
    a=s.C[key]
    norm=np.linalg.norm(ctr+a[:9].reshape(3,3).T@a[9:],axis=1)
    ok &= torch.as_tensor(norm,dtype=torch.float32,device=device)[:,None]>.008*z
    u=u.clamp(0,sink.width-1);v=v.clamp(0,sink.height-1)
    if paged:
        # Sample just the requested pixels, never gather full-size images.
        bgr=torch.stack([sink.camera(int(k)).original_image.permute(1,2,0)[v[j],u[j]]
                         for j,k in enumerate(refs)]).float()
    else:
        bgr=sink._target.permute(0,2,3,1)[torch.as_tensor(refs,device=device)[:,None],v,u].float()
    color=255*(rows[:,11:14]*.28209479+.5)
    ok &= (bgr-color[None]).abs().mean(-1)<27
    return rows[ok.sum(0)>=2]
