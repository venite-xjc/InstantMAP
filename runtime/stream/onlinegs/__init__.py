"""Time-budgeted online mapping on the installed, read-only InstantGS trainer."""
import argparse
import json
import math
from pathlib import Path
from time import perf_counter as clock
from types import SimpleNamespace
import numpy as np
import torch
import instantgs
from scene import GaussianModel
from arguments import add_scene_arguments, add_training_arguments, check_arguments
from arguments.schedule import training_schedule
from . import _gs_append, _gs_refresh
from .history import Replay

def options():
    parser=argparse.ArgumentParser()
    add_scene_arguments(parser,training=True)
    add_training_arguments(parser)
    opt=parser.parse_args(['-s','.', '-r','1','--compact_box_mult','0.25','--lambda_dssim','0.65',
                           '--skip_lpips','--eval'])
    # Online stream has no final iteration or EMA tail. Repeat a middle slice
    # of the native schedule; keep Adam, Gaussian and statistics storage live.
    opt.res_downscales=[]
    opt.res_downscale_until_iter=[]
    opt.batch_sizes=[2]
    opt.batch_size_until_iter=[]
    opt.sh_degree_iterations=[96,272,540]
    opt.ema_decay=0.
    opt.densification_interval=64
    opt.structure_densification_interval=256
    opt.prune_iterations=[160,416,672,928]
    opt.opacity_reset_after_structure_densify=0
    opt.densify_until_iter=960
    opt.initial_capacity=786432
    # The same storage lives through thousands of updates. A recurring 25%
    # optimizer cull or opacity entropy tail would erase mature regions.
    opt.optimizer_prune_fraction=.08
    opt.lambda_opacity_entropy=0.
    opt.prune_min_opacity=.025
    opt.position_lr_init=0.00015
    opt.position_lr_final=0.000006
    opt.scaling_lr_init=.036
    opt.scaling_lr_final=.004
    opt.rotation_lr_init=.003
    opt.rotation_lr_final=.00065
    opt.feature_lr=.0019
    opt.feature_rest_lr=.000052
    opt.opacity_lr=.029
    opt.adam_beta2=.998
    check_arguments([opt])
    return opt

def world_motion(prev,cur):
    """Consensus Sim(3) carrying the old camera coordinate system to the new."""
    n=len(prev)
    R0=prev[:,:9].reshape(n,3,3)
    R1=cur[:,:9].reshape(n,3,3)
    c0=-np.einsum('nji,nj->ni',R0,prev[:,9:])
    c1=-np.einsum('nji,nj->ni',R1,cur[:,9:])
    U,_,V=np.linalg.svd(np.einsum('nji,njk->ik',R1,R0))
    U[:,-1]*=np.linalg.det(U@V)
    R=U@V
    X=(c0-c0.mean(0))@R.T
    Y=c1-c1.mean(0)
    scale=float((X*Y).sum()/max(1.e-12,(X*X).sum()))
    if not .8 <scale <1.25: scale=1.
    return R,scale,np.median(c1-scale*c0@R.T,axis=0)

def deform(g,old,new,units):
    # A global similarity handles gauge shifts. Remaining non-rigid changes
    # enter through replay of historical observations at their updated poses.
    R,s,b=world_motion(old,new)
    p=g.gaussian_parameters
    A=torch.as_tensor(np.c_[R,b*units],device=p.xyz.device,dtype=p.xyz.dtype)
    p.xyz.copy_((p.xyz@A[:,:3].T).mul_(s).add_(A[:,3]))
    p.scaling.add_(math.log(s))
    # Quaternion multiplication q_update * q_old, scalar first.
    w=math.sqrt(max(1.e-12,1.+np.trace(R)))*.5
    x,y,z=(R[2,1]-R[1,2])/(4*w),(R[0,2]-R[2,0])/(4*w),(R[1,0]-R[0,1])/(4*w)
    Q=p.xyz.new_tensor([[w,-x,-y,-z],[x,w,-z,y],[y,z,w,-x],[z,-y,x,w]])
    p.rotation.copy_(p.rotation@Q.T)
    return s

def seeds(s,train,start,units):
    # Colors only from training frames. Source point IDs append monotonically.
    frames=np.array(train[::-1],np.int32)
    ids=s.ids[frames]
    row,col=np.nonzero(ids>=start)
    p=ids[row,col]
    if not len(p): return None
    p,k=np.unique(p,return_index=True)
    rgb=s.rgb[frames[row[k]],col[k]]
    xyz=s.xyz[p]
    valid=np.isfinite(xyz).all(axis=1)
    if np.count_nonzero(valid)<4:return None
    return np.ascontiguousarray(xyz[valid]*units,np.float32),np.ascontiguousarray(rgb[valid]/255.,np.float32)

class OnlineGS:
    def __init__(self,sink,output_dir):
        self.sink=sink
        self.out=Path(output_dir)
        self.opt=options()
        self.schedule=training_schedule(self.opt)
        self.rng=np.random.default_rng(2026)
        self.replay=Replay(self.rng)
        self.g=None
        self.density_slot=1
        self.paused=False
        self.seen=self.views_seen=self.iter=self.revision=0
        self.events=self.warps=self.first_count=self.added=self.inserts=0
        self.slot=1
        self.expected=1.2
        self.steps_ms=[]
        self.update_ms=[]
        self.prepare_ms=[]
        self.per_cam={}
        self.train=[]
        self.state_mem=0
        self.live_peak=0
        self.last_train_rev=0
        self.overshoot=[]
        self.bg=torch.zeros(3,device=sink.device)
        self.api_calls=0
        self.scale=1.
        self.old=None
        self.prev_xyz=None
        self.conflicts=None
        self.sweeps=self.projections=0
        self.next_projection=320
        self.next_sweep=32
        self.local_warps=0
        self.boost=0
        self._state=None
        self.workspace=None
        self.reuses=0

    @torch.no_grad()
    def warmup(self):
        """Exercise lazy CUDA paths with synthetic cameras, gray cards and noise."""
        from gssink.targets import TargetSink
        if self.g is not None:raise RuntimeError("Warm only an empty mapper")
        w,h=self.sink.width,self.sink.height
        aux=TargetSink(w,h,12)
        try:
            rng=np.random.default_rng(78)
            cal=np.array([w,.5*w,.5*h,0.])
            C=np.zeros((12,12))
            C[:,:9]=np.eye(3).reshape(-1)
            C[:,9]=np.linspace(-.04,.04,len(C))
            frame_ids=list(range(12))
            rgb=rng.integers(0,256,(12,1024,3),np.uint8)
            xyz=rng.uniform(-.18,.18,(12288,3))
            xyz[:,2]+=1
            ids=np.arange(12288,dtype=np.int32).reshape(len(C),-1)
            for i in frame_ids:aux.ingest(i,np.full((h,w,3),75+i*3,np.uint8))
            fake=SimpleNamespace(C=C,reg=frame_ids,ids=ids.copy(),rgb=rgb,nx=10240,xyz=xyz)
            fake.ids[10:]=-1
            tr=OnlineGS(aux,self.out)
            tr.workspace=self.workspace
            for k in [0,1]:
                pose=np.concatenate([C[:,:9].reshape(-1,3,3),C[:,9:,None]],axis=2)
                aux.publish(frame_ids,pose,cal)
                tr.update(fake)
                tr.slot=255 if k else 1
                tr.step(25.)
                fake.ids=ids
                fake.nx=12288
                C[:,10]+=.001
            # Warm the first full-camera correction, including Torch dispatch.
            # The twelve synthetic cameras above also cover the fallback view.
            from .warp import warp as elastic
            fake.K=cal
            elastic(tr,fake,C,C,cal,xyz,world_motion(C,C))
            # Ensure all delayed trainer work has completed before the real session.
            torch.cuda.synchronize()
            if self.workspace is not None and tr._state is not None:
                self.workspace.save(tr._state)
                tr._state.release_buffers()
                tr._state=None
        finally:
            aux.close()

    @torch.no_grad()
    def update(self,s):
        start=clock()
        if self.sink.frame_ids!=tuple(s.reg):raise RuntimeError("Stale camera table")
        policy=getattr(self.sink,'cadence',None)
        train=self.train=policy.ids(s.reg) if policy else [t for t in s.reg if t%8]
        poses=s.C[s.reg]
        units=self.sink.world_scale
        self.revision=self.sink.revision
        self.api_calls+=1
        n=0
        warp=False
        if self.g is not None and self.old is not None:
            old=self.old
            cur=poses[:len(old)]
            delta=np.abs(old-cur)
            # Handle significant window corrections even when the global
            # calibration did not move. Ignore subpixel numerical chatter.
            if (np.max(delta[:,:9])>.006 or np.max(delta[:,9:])>.002 or
                    self.last_calib!=self.sink.calib_revision):
                motion=world_motion(old,cur)
                if self.prev_xyz is not None and hasattr(s,"K") and len(old)>=16 and getattr(getattr(s,"opt",None),"warp",1):
                    from .warp import warp as elastic
                    self.scale*=elastic(self,s,old,cur,self.prev_K,self.prev_xyz,motion)
                    self.local_warps+=1
                    if np.max(np.linalg.norm(old[:,:9]-cur[:,:9],axis=1))>.018:
                        self.boost=6
                else:
                    self.scale*=deform(self.g,old,cur,units)
                self.warps+=1
                warp=True
        # Adapt geometry thresholds to the growing baseline, without touching
        # the scene gauge, optimizer storage or the Gaussian parameters.
        if self.g is not None and len(train)>=24 and len(train)//16!=getattr(self,"radius_bucket",-1):
            self.radius_bucket=len(train)//16
            centers=-np.einsum('nji,nj->ni',poses[:,:9].reshape(-1,3,3),poses[:,9:])*units
            radius=float(np.quantile(np.linalg.norm(centers-centers.mean(0),axis=1),.95)*1.1)
            if radius>self.extent*1.25:
                if self._state is not None:
                    self._state.release_buffers()
                    self._state=None
                self.extent=min(radius,self.extent*2)
                self.plan=self.schedule.compile(self.opt,self.extent)
        self.old=poses.copy()
        if hasattr(s,'K'):
            self.prev_K=s.K.copy()
            # Received CPU snapshots are owned by the mapper after the IPC ack.
            # Standalone callers can pass mutable maps, which still need a copy.
            if len(getattr(self, 'sparse_rgb',()))<s.nx:
                colors=np.empty((s.nx,3),np.uint8)
                colors[:]=[125,196,184]
                begin=len(getattr(self,'sparse_rgb',()))
                if begin: colors[:begin]=self.sparse_rgb
                for frame in reversed(s.reg[-10:]):
                    row=s.ids[frame]
                    valid=(row>=begin)&(row<s.nx)
                    colors[row[valid]]=s.rgb[frame][valid]
                self.sparse_rgb=colors
            self.prev_xyz=s.xyz[:s.nx] if hasattr(s,'host_images') else s.xyz[:s.nx].copy()
        self.last_calib=self.sink.calib_revision
        points,views=s.nx-self.seen,len(train)-self.views_seen
        insert=(policy.should_insert(points,views) if policy else
                points>=512 or (points>=32 and views>=4))
        if len(train)>=3 and (self.g is None or insert):
            region=train[max(0,self.views_seen-12):]
            pack=seeds(s,region,self.seen,units)
            if pack is not None:
                xyz,rgb=pack
                n=len(xyz)
                if self.g is None:
                    center=-(poses[:,9:,None]*poses[:,:9].reshape(-1,3,3)).sum(1)*units
                    self.extent=max(.1,float(np.linalg.norm(center-center.mean(0),axis=1).max())*1.1)
                    self.plan=self.schedule.compile(self.opt,self.extent)
                    self.g=g=GaussianModel()
                    g.create_from_pcd(SimpleNamespace(points=xyz,colors=rgb), self.extent, self.opt.pcd_init_opacity)
                    g.setup_training(self.opt,self.schedule,xyz,self.opt.initial_capacity)
                    self.first_count=n
                else:
                    p=instantgs.gaussian_model.point_cloud_parameters(torch.from_numpy(xyz),torch.from_numpy(rgb),
                                             opacity=.11,sh_c0=.5/math.sqrt(math.pi))
                    # KNN on a small arriving subset overestimates support.
                    # Cap footprint relative to depth in the most recent view.
                    c=poses[-1]
                    depth=np.abs(xyz@c[6:9]+units*c[11])
                    lim=np.log(np.maximum(depth*getattr(self,'seed_pixels',16.)/self.sink.focal,3.2e-4)).astype(np.float32)
                    p.scaling.clamp_max_(torch.as_tensor(lim[:,None],device=p.xyz.device))
                    _gs_append.append(self.g.training_storage,p)
                    self.added+=n
                    self.inserts+=1
                self.seen=s.nx
                self.views_seen=len(train)
        if n or warp:torch.cuda.current_stream().synchronize()
        self.update_ms.append((clock()-start)*1000)
        return dict(insert=n,live=len(self.g.get_xyz) if self.g else 0,warped=int(warp),steps=self.iter)

    def render_for_error(self):
        """Reuse one private scratch buffer. Storage moves on splits/compaction."""
        from viewer import _bind_render_state
        state=getattr(self,'error_state',None)
        if state is None or _bind_render_state is None:
            state=self.error_state=instantgs.RenderState(self.g.gaussian_parameters,self.bg,.25,
                                      self.g.active_sh_degree,float(self.extent))
        else:
            _bind_render_state(state,self.g.gaussian_parameters,self.g.active_sh_degree,float(self.extent))
        return state

    def _batch(self,count):
        train=self.train
        by_id={}
        views=[]
        batches=[]
        images=[]
        for k,pair in enumerate(self.replay.batches(train,count,self.iter,
                                                     getattr(self,'replay_history',False))):
            images.append(pair)
            for i in pair:
                if i not in by_id:
                    by_id[i]=len(views)
                    views.append(self.sink.camera(i))
            batches.append((self.slot+k,[by_id[i] for i in pair]))
        # Native batched draws index transforms by permanent camera UID.
        V,C=self.sink.views,self.sink.centers
        if any(i!=self.sink._slots[i] for i in by_id):
            n=max(by_id)+1
            indices=np.zeros(n,np.int64)
            for i in by_id:indices[i]=self.sink._slots[i]
            index=torch.as_tensor(indices,device=V.device)
            V,C=V[index],C[index]
        g=self.g
        if self._state is None:
            factory=self.workspace if self.workspace is not None else instantgs.TrainingState
            self._state=factory.prepare(g.training_storage,g.active_sh_degree_ref,self.bg,(0,0,0),
                 self.extent,self.opt,self.plan,2026+self.iter,instantgs.C1,instantgs.C2,batches,views,(V,C))
        else:
            _gs_refresh.refresh(self._state,self.plan,2026+self.iter,batches,views,(V,C))
            self.reuses+=1
        return self._state,images

    @torch.no_grad()
    def step(self,budget_ms=50.):
        if self.g is None or budget_ms<7 or len(self.train)<3:return 0
        budget_ms=float(budget_ms)
        start=clock()
        # Freeze *statistics collection* as well as topology at the live
        # target. Re-enable density only when the map has actually grown.
        goal=min(1_250_000,195_000+4900*len(self.train))
        pause=len(self.g.get_xyz)>=goal
        if self.replay.finishing:
            pause=self.final_left<=self.polish or len(self.g.get_xyz)>=1_650_000
        if pause and not self.paused:
            self.density_slot=self.slot
            self.slot=961
        elif self.paused and not pause:
            self.slot=self.density_slot
        self.paused=pause
        end=1000 if pause else 641
        n=min(end-self.slot,96,max(1,int(budget_ms/max(.15,self.expected)*1.4)))
        # A time-shared GPU can spend more time switching contexts than
        # drawing. Submit a small group before polling the CUDA stream.
        group=2 if getattr(self,'coalesce',False) else 1
        n=min(end-self.slot,max(n,group))
        if self.replay.finishing:
            n=min(n,self.final_left if pause else self.final_left-self.polish)
        state,images=self._batch(n)
        self.prepare_ms.append((clock()-start)*1000)
        done=0
        while done<n:
            left=budget_ms-(clock()-start)*1000
            if done and left<max(2.,self.expected*1.5):break
            count=min(8,n-done,max(group,int((left-1.)/max(.2,self.expected)*.85)))
            tic=clock()
            for _ in range(count):
                i=self.slot
                state.train_step(i)
                if i in self.schedule.density_iterations:
                    state.densify_and_prune(i)
                    self.events+=1
                self.replay.submitted(done)
                for frame in images[done]:
                    self.per_cam[frame]=self.per_cam.get(frame,0)+1
                done+=1
                self.iter+=1
                self.slot+=1
            torch.cuda.current_stream().synchronize()
            self.expected=.72*self.expected+.28*min(6.,(clock()-tic)*1000/count)
        state.finalize_training()
        if self.iter>=self.next_projection:
            from .stability import project
            project(self,.85)
            self.next_projection=self.iter+256
        self.state_mem=max(self.state_mem,int(state.state_buffer_bytes))
        del state
        # End before the last native structure event, which releases stats.
        if self.slot==end:self.slot=961 if pause else 385
        self.live_peak=max(self.live_peak,len(self.g.get_xyz))
        self.last_train_rev=self.revision
        if self.boost:self.boost-=1
        used=(clock()-start)*1000
        self.steps_ms.append(used)
        self.overshoot.append(max(0.,used-budget_ms))
        return done

    @torch.no_grad()
    def finish(self):
        if self._state is not None:
            self._state.release_buffers()
            self._state=None
        from .save import finish
        return finish(self)

