"""Render on the mapper thread between training slices. No web dependencies."""
import json
import math
from pathlib import Path
from time import perf_counter as clock
from types import SimpleNamespace

import numpy as np
import torch
import instantgs
from shared_rgb import camera_focal
from .jpeg import Encoder


def _num(o,k,default,lo,hi,integer=False):
    v=o.get(k)
    if v is None:return default
    if (type(v) not in (int,float) or not lo<=v<=hi or (integer and v!=int(v))):
        raise ValueError(f'Invalid {k} (expected {lo} to {hi})')
    return int(v) if integer else float(v)


def _size(p,s):
    w=_num(p,'width',800,320,1600,True)
    h=max(1,round(s.height*w/s.width))
    if w*h>6_291_456:raise ValueError('Image too large')
    return w,h,_num(p,'quality',85,45,96,True)


def _pose(T,params,hw,depth):
    """Above-view orbit, roll, dolly and pan in a right/down/forward camera."""
    yaw,pitch,roll=(math.radians(_num(params,key,0,-limit,limit))
                    for key,limit in [('yaw',360),('pitch',89),('roll',360)])
    dx,dy=(_num(params,k,0,-2,2) for k in ['pan_x','pan_y'])
    zoom=_num(params,'zoom',1.,.2,5.)
    R,t=T[:,:3],T[:,3]
    c=-R.T@t
    eye=params.get('eye')
    if eye is not None and (not isinstance(eye,list) or len(eye)!=3 or
            any(type(v) not in (int,float) or not -32<=v<=32 for v in eye)):
        raise ValueError('Expected a bounded camera offset')
    # The virtual trackball sends the complete local camera frame. Preserve
    # the Euler protocol below for archived evaluations and older clients.
    axes=params.get('axes')
    if axes is not None:
        if (eye is None or not isinstance(axes,list) or len(axes)!=9 or
                any(type(v) not in (int,float) or not -1.00001<=v<=1.00001 for v in axes)):
            raise ValueError('Invalid camera frame')
        B=np.asarray(axes,dtype=np.float64).reshape(3,3)
        if np.max(np.abs(B@B.T-np.eye(3)))>1.e-5 or np.linalg.det(B)<.99999:
            raise ValueError('Camera axes must form a right-handed rotation')
        Q=B@R
        center=c+depth*(R.T@np.array(eye,dtype=np.float64))
        return Q,center,-Q@center
    if eye is None and yaw==pitch==roll==dx==dy==0 and zoom==1:
        return R,c,t
    sy,cy=math.sin(yaw),math.cos(yaw)
    sp,cp=math.sin(pitch),math.cos(pitch)
    sr,cr=math.sin(roll),math.cos(roll)
    # Columns of Q are the camera axes in world space.
    Q=R.T @ np.array([[cy,0.,sy],[0.,1.,0.],[-sy,0.,cy]])
    Q=Q @ np.array([[1.,0.,0.],[0.,cp,-sp],[0.,sp,cp]])
    Q=Q @ np.array([[cr,-sr,0.],[sr,cr,0.],[0.,0.,1.]])
    # Explicit eye offsets are in the original camera's right/down/forward
    # basis, independent of orientation. Preserve the old orbit protocol.
    if eye is not None:
        center=c+depth*(R.T@np.array(eye,dtype=np.float64))
    else:
        center=c+depth*(R[2]+Q@np.array([dx*2*hw[0],-dy*2*hw[1],-1./zoom]))
    return Q.T,center,-Q.T@center


def _centers(poses):
    return -np.einsum('nji,nj->ni',poses[:,:,:3],poses[:,:,3])


def _depth(T,xyz,tx,ty,fallback):
    if xyz is None or not len(xyz):
        return fallback
    sample=xyz[::max(1,len(xyz)//4096)]
    a=sample@T[:,:3].T+T[:,3]
    z=a[:,2]
    ok=(z>1.e-6)&(abs(a[:,0])<z*tx)&(abs(a[:,1])<z*ty)
    if ok.sum()<8:return fallback
    return max(1.e-6,float(np.median(z[ok])))


# _rebind is linked to the stock extension. Never import that second binary
# into the private InstantPGSR process, even if the pybind names look identical.
_private_planes=callable(getattr(instantgs.RenderState,'render_planes',None))
_bind_render_state=None
if not _private_planes:
    try:
        from ._rebind import bind as _bind_render_state
    except ImportError:
        pass

class Renderer:
    """Read-only Gaussian input, private camera buffers and reusable render scratch."""

    def __init__(self,gs):
        self.gs=gs
        self._planes=None
        self._state=self._output=self._blank=self._jpeg=None
        self._device=gs.sink.device
        self._host=torch.empty(28,dtype=torch.float32,pin_memory=True)
        self._matrix=self._host.numpy()
        self._gpu=torch.empty_like(self._host,device=self._device)
        self._V=self._gpu[:16].view(4,4)
        self._C=self._gpu[16:19]
        self._R=self._gpu[19:].view(3,3)
        self._encoder='nvjpeg'
        self._pivot_key=None
        self._point_depth=1.

    @classmethod
    def from_trainer(cls,gs):
        """Bind a live OnlineGS. from_trainer, render, info and close share one owner."""
        return cls(gs)

    @classmethod
    def from_run(cls,path,*,planes=False,trained=None):
        """Load one trusted local export. Do not accept this path from a network client."""
        root=Path(path)
        run=json.loads((root/'run.json').read_text()) if (root/'run.json').exists() else {}
        pgsr=run.get('backend')=='instantpgsr' or bool(run.get('pgsr'))
        if planes:
            if not pgsr:raise ValueError('Depth and normal require a saved InstantPGSR scene')
            if not _private_planes:
                from instantmap.instantpgsr.view_worker import ArchiveRenderer
                return ArchiveRenderer(root,torch.cuda.current_device())
        from scene import GaussianModel
        scene=cls._archive(root,run)
        device=scene.sink.device=torch.device('cuda',torch.cuda.current_device())
        if trained is None:
            scene.g=GaussianModel()
            scene.g.load_ply(str(root/'gs'/'onlinegs.ply'))
        else:
            scene.g=trained
        if len(scene.g.get_xyz)!=scene.gaussians:raise ValueError('Inconsistent archive')
        scene.bg=torch.zeros(3,device=device)
        view=cls(scene)
        if pgsr and _private_planes:
            from instantmap.instantpgsr.preview import PlanePreview
            view._planes=PlanePreview()
        return view

    @staticmethod
    def _archive(root,run):
        """CPU metadata for the viewer and sparse display. Never read the PLY here."""
        meta=json.loads((root/'gs'/'onlinegs.json').read_text())
        scale=float((run.get('gssink') or {}).get('world_scale',10.))
        with np.load(root/'trajectory.npz',allow_pickle=False) as d:
            poses=d['final']
            keep=np.isfinite(poses).all(axis=(1,2))
            if 'registered' in d.files:keep &= d['registered'].astype(bool)
            ids=d['frame_ids'] if 'frame_ids' in d.files else np.arange(len(poses))
            keys=tuple(map(int,ids[keep]))
            F=d['intrinsics']
            T=np.ascontiguousarray(poses[keep],dtype=np.float64)
        if not keys or len(set(keys))!=len(keys) or T.shape!=(len(keys),3,4):
            raise ValueError('Invalid archived camera table')
        xyz=colors=None
        if (root/'map.npz').exists():
            with np.load(root/'map.npz',allow_pickle=False) as d:
                xyz=d['xyz']
                if 'rgb' in d:colors=d['rgb']
        w,h=int(meta['width']),int(meta['height'])
        sink=SimpleNamespace(width=w,height=h,world_scale=scale,frame_ids=keys,
              focal=camera_focal(w,h,F),_last=T,_slots={k:i for i,k in enumerate(keys)},
              revision=int(meta.get('latest_revision',len(keys))))
        C=_centers(T[:16])*scale
        extent=max(.1,float(np.linalg.norm(C-C.mean(0),axis=1).max())*1.1)
        return SimpleNamespace(sink=sink,gaussians=meta['gaussians'],iter=int(meta.get('steps',0)),
            extent=meta.get('extent',extent),prev_xyz=xyz,sparse_rgb=colors)

    def _summary(self):
        if self.gs is None:raise RuntimeError('Renderer closed')
        gs=self.gs
        s=gs.sink
        n=len(gs.g.get_xyz) if gs.g is not None else 0
        ready=bool(n and len(s.frame_ids) and s.focal)
        fov=math.degrees(2*math.atan(s.width/(2*s.focal))) if ready else None
        return dict(ready=ready,cameras=len(s.frame_ids),revision=int(s.revision),
                    gaussians=n,steps=int(gs.iter),width=s.width,height=s.height,fov=fov)

    def info(self):
        """Get the current registered camera path in Gaussian world coordinates."""
        meta=self._summary()
        s=self.gs.sink
        keys=list(map(int,s.frame_ids))
        poses=s._last[[s._slots[k] for k in keys]]
        meta.update(frame_ids=keys,centers=(_centers(poses)*s.world_scale).tolist(),
                    directions=poses[:,2,:3].tolist())
        return meta

    def _buffers(self,w,h):
        if self._output is None or self._output.shape!=(3,h,w):
            self._output=torch.empty((3,h,w),dtype=torch.uint8,device=self._device)
            self._blank=torch.zeros((1,3,h,w),dtype=torch.uint8,device=self._device)

    @torch.no_grad()
    def warmup(self,width=800,quality=85):
        """Pay first CUDA and nvJPEG costs before capture, without touching training."""
        start=clock()
        if self._summary()['ready']:
            self.render(dict(width=width,quality=quality))
        else:
            w,h,q=_size(dict(width=width,quality=quality),self.gs.sink)
            self._buffers(w,h)
            points=np.indices((16,16),dtype=np.float32).reshape(2,-1).T
            xyz=torch.from_numpy(np.ascontiguousarray(np.c_[(points-7.5)*.015,
                                                            np.ones(256,np.float32)]))
            params=instantgs.gaussian_model.point_cloud_parameters(
                xyz,torch.full_like(xyz,.5),opacity=.2,sh_c0=.5/math.sqrt(math.pi))
            native=instantgs.RenderState(params,self.gs.bg,.25,0,1.)
            self._matrix[:16]=np.eye(4).ravel()
            self._matrix[16:19]=0.
            self._matrix[19:]=np.eye(3).ravel()
            self._gpu.copy_(self._host,non_blocking=True)
            cam=instantgs.Camera(0,h,w,self._V,self._C,self._R,.5,.5*h/w,
                                 self._blank,0,self._blank[0])
            self._encode(native.render(cam,out=self._output),q)
            if _bind_render_state is not None:
                self._state,self._extent=native,1.
        return (clock()-start)*1000

    def _camera(self,p):
        if not isinstance(p,dict):raise ValueError('Expected a JSON object')
        meta=self._summary()
        if not meta['ready']:raise RuntimeError('Waiting for the first reconstruction')
        gs=self.gs
        s=gs.sink
        key=_num(p,'frame',-1,-1,2**31-1,True)
        if key==-1:key=int(s.frame_ids[-1])
        if key not in s._slots or key not in s.frame_ids:
            raise ValueError('Unknown frame')
        w,h,q=_size(p,s)
        fov=_num(p,'fov',meta['fov'],15,115)
        tx=math.tan(math.radians(.5*fov))
        ty=tx*h/w
        A=s._last[s._slots[key]]
        pivot=(meta['revision'],key)
        # Tracking the latest camera needs no CPU projection of sparse points.
        moved=any(p.get(k) for k in ('yaw','pitch','pan_x','pan_y','roll','eye','pick')) or p.get('zoom',1)!=1
        if moved and self._pivot_key!=pivot:
            self._point_depth=_depth(A,getattr(gs,'prev_xyz',None),
                .36*s.width/s.focal,.36*s.height/s.focal,
                max(.01,gs.extent/s.world_scale))
            self._pivot_key=pivot
        R,c,t=_pose(A,p,(tx,ty),self._point_depth)
        c=c*s.world_scale
        meta.update(frame=key,width=w,height=h,fov=fov,center=c.tolist(),direction=R[2].tolist())
        return R,c,t,tx,ty,q,meta

    def _pick(self,p):
        # Compute just one pixel on the thread that owns the current model.
        # The browser's eye offsets and pivot use the reference camera depth.
        uv=p['pick']
        if (not isinstance(uv,list) or len(uv)!=2 or
                any(type(v) not in (int,float) or not 0<=v<=1 for v in uv)):
            raise ValueError('Invalid pick coordinates')
        from .picking import pick_depth
        R,c,_,tx,ty,_,meta=self._camera(p)
        ray=np.array([(2*uv[0]-1)*tx,(2*uv[1]-1)*ty,1.])
        z=pick_depth(self.gs.g.gaussian_parameters,R,c,ray,meta['width']/(2*tx),(tx,ty))
        depth=None if z is None else float(z/(self._point_depth*self.gs.sink.world_scale))
        return dict(frame=meta['frame'],revision=meta['revision'],ray=ray.tolist(),depth=depth)

    def _draw(self,p):
        R,c,t,tx,ty,q,meta=self._camera(p)
        gs=self.gs
        s=gs.sink
        key,w,h=meta['frame'],meta['width'],meta['height']
        M=self._matrix
        V=M[:16].reshape(4,4)
        V[:3,:3]=R.T
        V[3,:3]=t*s.world_scale
        V[:3,3]=0.
        V[3,3]=1.
        M[16:19]=c
        M[19:]=R.ravel()
        self._gpu.copy_(self._host,non_blocking=True)
        # Hold only one render scratch area. Rebind views of mutable tensors
        # after every edit, including densification and storage reallocation.
        if self._state is not None and _bind_render_state is not None:
            _bind_render_state(self._state,gs.g.gaussian_parameters,gs.g.active_sh_degree,float(gs.extent))
            self._extent=float(gs.extent)
        elif self._state is None or self._extent!=float(gs.extent):
            self._extent=float(gs.extent)
            self._state=instantgs.RenderState(gs.g.gaussian_parameters,gs.bg,.25,
                               gs.g.active_sh_degree,float(gs.extent))
        else:self._state.set_gaussians(gs.g)
        self._buffers(w,h)
        cam=instantgs.Camera(key,h,w,self._V,self._C,self._R,tx,ty,
                            self._blank,0,self._blank[0])
        channel=p.get('channel','rgb')
        if channel=='rgb':
            img=self._state.render(cam,out=self._output)
        else:
            img=self._planes.draw(self._state,cam,gs,channel,meta)
        meta.update(channel=channel)
        return img,q,meta

    def _encode(self,img,q):
        if self._encoder=='nvjpeg':
            if self._jpeg is None:
                try:self._jpeg=Encoder()
                except OSError:self._encoder='opencv'
        if self._jpeg is not None:
            return self._jpeg.encode(img,q)
        import cv2
        bgr=instantgs.image_ops.png_pixels(img).numpy()[:,:,::-1]
        ok,buf=cv2.imencode('.jpg',bgr,[cv2.IMWRITE_JPEG_QUALITY,q])
        if not ok:raise RuntimeError('JPEG encoding failed')
        return buf.tobytes()

    @torch.no_grad()
    def render(self,params=None):
        start=clock()
        if params is None:params={}
        if not isinstance(params,dict):raise ValueError('Expected a JSON object')
        channel=params.get('channel','rgb')
        if channel not in ('rgb','normal','depth'):raise ValueError('Invalid render channel')
        if channel!='rgb' and self._planes is None:
            raise ValueError('Depth and normal require a saved InstantPGSR scene and renderer')
        if 'pick' in params:
            hit=self._pick(params)
            return b'',dict(pivot=hit,total_ms=(clock()-start)*1000)
        img,q,meta=self._draw(params)
        torch.cuda.current_stream(self._device).synchronize()
        end_render=clock()
        image=self._encode(img,q)
        end=clock()
        meta.update(encoder=self._encoder,bytes=len(image),render_ms=(end_render-start)*1000,
                    encode_ms=(end-end_render)*1000,total_ms=(end-start)*1000)
        return image,meta

    def close(self):
        if self.gs is None:return
        torch.cuda.current_stream(self._device).synchronize()
        if self._jpeg is not None:self._jpeg.close()
        self.gs=self._state=self._output=self._blank=self._jpeg=None
        self._planes=None
        self._gpu=self._V=self._C=self._R=self._matrix=self._host=None

