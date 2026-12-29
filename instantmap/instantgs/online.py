"""Single owner for GPU targets, native optimizer and render state."""
from time import perf_counter as clock
import torch
import numpy as np
from gssink.targets import TargetSink
from onlinegs import OnlineGS
from .cadence import Cadence
from instantmap.sfm.online import matrices
from viewer import Renderer

_primed=set()

class Mapper:
    def __init__(self,w,h,out,cap,budget,refresh,*,live_phone=False,holdout=None,host_rows=False):
        self.sink=sink=TargetSink(w,h,cap)
        sink.reserve(host_rows=host_rows)
        self.cadence=sink.cadence=Cadence(not live_phone if holdout is None else holdout)
        self.gs=OnlineGS(sink,out/'gs')
        self.coverage=None
        self.fill_count=0
        self.start_time=None
        if refresh:
            from refresh import Workspace
            import os
            if Workspace is not None and os.getenv('STREAM_ONLINE_REUSE','1')!='0':
                self.gs.workspace=Workspace()
        self.viewer=Renderer.from_trainer(self.gs)
        self.budget=budget
        self.refresh=refresh
        self.version=self.remaining=0
        self.events=[]
        self.refreshes=[]
        self.last=None
        self.job=None

    def preallocate(self):
        import os
        self.reserve_bytes=0
        if not self.refresh or os.getenv('STREAM_PRIME','1')=='0':return

        owners=[w for w in (self.gs.workspace,)
                if w is not None and hasattr(w,'prime')]
        if not owners:return
        # Plan for two full-res draws using the online trainer's existing
        # initial point capacity. Grow natively above this hint. Size in bytes.
        capacity=self.gs.opt.initial_capacity
        pixels=self.sink.width*self.sink.height
        sizes=[capacity*160,capacity*224,pixels*32,capacity*80,pixels*128,pixels*160]
        sizes=[((n+(2<<20)-1)//(2<<20))*(2<<20) for n in sizes]
        free,_=torch.cuda.mem_get_info()
        if free<max(8<<30,len(owners)*sum(sizes)*5):return
        for owner in owners:
            owner.prime(self.gs.bg,sizes)
            self.reserve_bytes+=owner.bytes

    def warm(self):
        self.preallocate()
        key=(self.sink.device,self.sink.width,self.sink.height)
        if key not in _primed:
            self.gs.warmup()
            _primed.add(key)
        if hasattr(self.viewer,'warmup'):self.viewer.warmup()

    @torch.no_grad()
    def commit(self,s):
        sink=self.sink
        start=clock()
        new=s.reg[len(sink.frame_ids):]
        # perf_counter has a shared epoch across the Linux workers.
        # Only tag a newly registered training view. A pure BA revision
        # must never restart the input-to-first-batch clock.
        due=getattr(s,'latest_map_due',None)
        self.received_at=due if new and (not self.cadence.holdout or new[-1]%8) else None
        if hasattr(s,'host_images'):
            sink.ingest_rows(new,s.host_images)
        else:
            for t in new:sink.capture(t)
        sink.publish(s.reg,matrices(s.C[s.reg]),s.K)
        b=clock()
        self.version=s.revision
        self.last=s
        result=self.gs.update(s)
        self.cadence.publish(len(s.reg),result['insert'])
        if self.start_time is None:self.start_time=start
        if new and new[-1] in self.gs.train and len(self.gs.train)>16:
            self.coverage=new[-1]
        if result['warped']:
            self.gs.replay.next_probe=min(self.gs.replay.next_probe,self.gs.iter+3)
        # Keep optimizer exposure tied to information, not upload latency.
        # A static phone or a stalled link cannot overfit a tiny prefix forever.
        # Limit repeated exposure as the number of overlapping cameras grows.
        quota=int(np.clip(700/np.sqrt(max(1,len(self.gs.train))),28,64))
        self.idle_until=self.gs.iter+max(12,min(380,quota*len(new)))
        self.remaining=self.budget
        self.events.append(dict(rev=s.revision,cameras=len(s.reg),rectified=sink._last_batch,
             start_s=start-self.start_time,idle_ms=0.,idle_steps=0,foreground_steps=0,
             frame=s.reg[-1],new_views=len(new),input_to_train_ms=None,
             refresh_count=len(self.refreshes),first_step_ms=None,heldout=int(self.cadence.holdout),
             publish_ms=(b-start)*1e3,update_ms=(clock()-b)*1e3,train_ms=0.,**result))

    def journal(self):
        gs=self.gs
        return dict(holdout=self.cadence.holdout,refreshes=[],
                    total_steps=gs.iter,extra_steps=self.cadence.idle_steps,
                    online_ms=self.cadence.total_ms,final_s=getattr(self,'final_s',None),
                    trained_cameras=len(gs.per_cam),camera_revision=self.version,
                    incremental=True,angular_projections=gs.projections,geometry_sweeps=gs.sweeps,
                    attenuations=int(gs.conflicts.item()) if gs.conflicts is not None else 0,
                    model_initializations=int(gs.g is not None),
                    history_replays=gs.replay.replayed,probes=gs.replay.probed,
                    pose_transports=gs.warps,new_seeds=gs.added,
                    coverage_seeds=self.fill_count,density_events=gs.events,guard=getattr(self,'guard',None))

    def stats(self):
        gs=self.gs
        return dict(self.cadence.status([],False),gs_input_to_train_ms=getattr(self,"input_ms",None),
                    target_bytes=self.sink.image_storage_bytes(),
                    gs_replays=gs.replay.replayed,gs_probes=gs.replay.probed,gs_refits=gs.warps)

    @torch.no_grad()
    def measure(self,ids,between=None):
        """Read training-view errors on device. One host transfer per group."""
        gs=self.gs
        state=gs.render_for_error()
        scores=[]
        for j,i in enumerate(ids):
            cam=gs.sink.camera(i)
            pred=state.render_byte_images([cam])[0]
            scores.append((pred[:,::3,::3].float()-cam.original_image[:,::3,::3]).square().mean())
            if between and (j+1)%8==0:between()
        v=torch.stack(scores).cpu().numpy()
        gs.replay.observe(ids,np.sqrt(v))
        return 10*np.log10(255**2/np.maximum(1.e-6,v))

    def train_slice(self,idle=False):
        gs=self.gs
        if gs.g is None:return False
        a=clock()
        gs.coalesce=self.cadence.congested
        gs.replay_history=idle
        done=gs.step(11. if idle else min(self.remaining,7.1))
        gs.replay_history=False
        ms=(clock()-a)*1e3
        e=self.events[-1]
        self.cadence.trained(ms,done,idle)
        if idle:
            e['idle_ms']+=ms
            e['idle_steps']+=done
        else:
            self.remaining-=ms
            e['train_ms']+=ms
            e['foreground_steps']+=done
        if done and e['first_step_ms'] is None:
            end=clock()
            e['first_step_ms']=(end-self.start_time-e['start_s'])*1000.
            if self.received_at is not None and not idle:
                self.input_ms=e['input_to_train_ms']=max(0.,(end-self.received_at)*1000.)
        return bool(done)

    @torch.no_grad()
    def tick(self,allow=True):
        gs=self.gs
        if self.coverage is not None and gs.g is not None and self.events[-1]['foreground_steps']:
            from onlinegs.coverage import extend
            i=self.coverage
            self.coverage=None
            start=clock()
            count=extend(gs,self.last,i)
            self.fill_count+=count
            e=self.events[-1]
            e['fill_ms']=(clock()-start)*1000.
            e['fill']=count
            e['insert']+=count
            return True
        if self.remaining>=7. and gs.g is not None:
            return self.train_slice()
        if not allow or self.last is None or gs.g is None:return False
        if len(gs.train)>=gs.next_sweep:
            from onlinegs.stability import clean
            clean(gs,self.last)
            from geometry_filter import live_limit
            live_limit(gs,self.last)
            gs.next_sweep=len(gs.train)+18
            return True
        replay=gs.replay
        if gs.iter>=replay.next_probe:
            self.measure(replay.probes(gs.train,3))
            replay.next_probe=gs.iter+42
            return True
        if gs.iter<self.idle_until and self.cadence.idle_ready():return self.train_slice(idle=True)
        return False

    @torch.no_grad()
    def freeze_preview(self):
        """Hand off a renderable preview without training another model at stop."""
        from onlinegs.stability import clean
        from geometry_filter import live_limit
        start=clock()
        gs=self.gs
        if self.last is not None:
            clean(gs,self.last,final=True)
            live_limit(gs,self.last,final=True)
        if gs._state is not None:
            gs._state.release_buffers()
            gs._state=None
        gs.error_state=None
        gs.g.release_training_storage()
        gs.last_train_rev=gs.revision
        torch.cuda.current_stream().synchronize()
        self.guard=dict(steps=0,preview_only=True)
        self.final_s=clock()-start

    @torch.no_grad()
    def finalize(self,interrupt,between):
        """Continue the existing Adam state. No new point cloud or model."""
        from onlinegs import _gs_append
        start=clock()
        gs=self.gs
        ids=sorted(gs.train)
        if len(ids)<3 or interrupt.is_set():return
        # Stratified validation includes the first and last training cameras.
        # Checkpoint the packed model before the last density and fit passes.
        parts=np.array_split(ids,3)
        keys=[int(i) for p in parts for i in p[np.rint(np.linspace(0,len(p)-1,min(12,len(p)))).astype(int)]]
        def scores():
            values=self.measure(keys,between)
            cuts=np.cumsum([min(len(p),12) for p in parts])[:-1]
            return np.asarray([float(a.mean()) for a in np.split(values,cuts)])
        before=scores()
        if not np.isfinite(before).all():raise RuntimeError('Nonfinite model before finish')
        backup=_gs_append.copy_params(gs.g.gaussian_parameters)
        from onlinegs.stability import clean,project
        clean(gs,self.last,final=True)
        project(gs)
        gs.replay.finishing=True
        # First collect residual gradients on the entire corrected map, then
        # let a longer low-LR tail recover fine detail on every viewpoint.
        gs.final_left=min(1900,max(960,6*len(ids)))
        gs.polish=gs.final_left-512
        gs.paused=False
        gs.slot=385
        begin=gs.iter
        gs.coalesce=False
        while gs.final_left and not interrupt.is_set():
            ran=gs.step(19.)
            if not ran:raise RuntimeError('No progress during final refinement')
            gs.final_left-=ran
            between()
        if interrupt.is_set():return
        project(gs,.7)
        after=scores()
        accepted=bool(np.isfinite(after).all() and (after>=before-.08).all()
                      and after.mean()>=before.mean())
        self.guard=dict(keys=keys,before=before.tolist(),
            after=after.tolist() if np.isfinite(after).all() else None,
            accepted=accepted,steps=gs.iter-begin)
        # Drop temporary graphics references before the terminal rollback. The
        # detached checkpoint is render-only and never paired with stale Adam.
        if gs._state is not None:
            gs._state.release_buffers()
            gs._state=None
        gs.error_state=None
        gs.g.release_training_storage()
        if not accepted:gs.g.gaussian_parameters=backup
        del backup
        gs.last_train_rev=gs.revision
        torch.cuda.current_stream().synchronize()
        self.final_s=clock()-start

    @torch.no_grad()
    def score(self):
        from types import SimpleNamespace
        from utils.image_utils import ImageMetrics
        import instantgs
        gs=self.gs
        if not self.cadence.holdout:raise RuntimeError('A live all-view session has no held-out evaluation targets')
        render=instantgs.prepare_render_state(SimpleNamespace(
            gaussians=gs.g,background=gs.bg,cameras_extent=gs.extent),.25)
        metric=ImageMetrics(None)
        ids=[i for i in gs.sink.frame_ids if i%8==0]
        assert set(gs.per_cam).isdisjoint(ids)
        for i in ids:
            cam=gs.sink.camera(i)
            metric.add([(render.render_byte_images([cam])[0],cam.original_image)])
        results=metric.per_view_scores()
        return dict(views=len(ids),steps=gs.iter,gaussians=len(gs.g.get_xyz),
            psnr=float(results['PSNR'].mean()),ssim=float(results['SSIM'].mean()),
            per_view=[dict(frame=int(t),psnr=float(results['PSNR'][i]),ssim=float(results['SSIM'][i])) for i,t in enumerate(ids)])

    def retire(self):
        """After final training, retain only the render model and camera metadata."""
        if self.gs._state is not None or self.job is not None or not hasattr(self,'final_s'):
            raise RuntimeError('Retire only a consolidated scene')
        self.last=self.base=None
        self.sink.close()  # preserves CPU camera table, focal and sparse pivot data
        self.gs.workspace=None
        self.sink._refresh_scratch=None

    def close(self):
        if self.job is not None:self.job.close()
        self.viewer.close()
        if self.gs._state is not None:
            self.gs._state.release_buffers()
            self.gs._state=None
        self.gs=None
        self.sink.close()
