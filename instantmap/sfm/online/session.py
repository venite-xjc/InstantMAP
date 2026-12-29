"""Single camera incremental reconstruction. No access to a scene, future frames or reference poses."""
import os
from pathlib import Path
from time import perf_counter as clock
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass
import numpy as np

from . import repair
from .alignment import verify_loop, propose_suffix
from .history import History, evidence, rotation_delta, strong
from .native import map_library
from ..offline.native import connected_indices


def seed_graph(n, edges):
    """Keep the dominant part of a phone seed without rematching its images."""
    keep = connected_indices(n, edges.pairs.tolist())
    if len(keep) == n:
        return keep, edges
    if len(keep) < max(3, (3*n+3)//4):
        raise RuntimeError('Insufficient connected edges')
    # Compact indices are local to the seed solver. The session continues
    # using the original slots, including gaps that later PnP can recover.
    lut = np.full(n, -1, dtype=np.int32)
    lut[keep] = np.arange(len(keep))
    remapped = lut[edges.pairs]
    valid = np.flatnonzero((remapped >= 0).all(axis=1))
    offsets = np.r_[np.int32(0), np.cumsum(edges.lengths[valid], dtype=np.int32)]
    matches = (edges.matches if len(valid)==len(edges) else
               np.concatenate([edges.matches[edges.offsets[i]:edges.offsets[i+1]] for i in valid]))
    return keep, type(edges)(remapped[valid], offsets, matches, edges.matrices[valid], edges.width)

def ptr(*arrays):
    return tuple(a.ctypes.data for a in arrays)

def matrices(C):
    w2c=np.empty((len(C),3,4))
    w2c[:,:,:3]=C[:,:9].reshape(-1,3,3)
    w2c[:,:,3]=C[:,9:]
    return w2c

def poses(T):
    return np.ascontiguousarray(np.c_[T[:,:,:3].reshape(-1,9),T[:,:,3]])

def err2(X,c,K,uv):
    q=X @ c[:9].reshape(3,3).T+c[9:]
    v=q[:,:2]/np.maximum(q[:,2:],1e-9)
    pred=v*(K[0]*(1+K[3]*(v*v).sum(1,keepdims=True)))+K[1:3]
    e=((pred-uv)**2).sum(1)
    e[q[:,2]<=0]=np.inf
    return e

@dataclass
class Config:
    seed:int=16
    window:int=12
    anchors:int=3
    refine_every:int=40
    local_steps:int=4
    global_steps:int=15
    active:int=512
    history_k:int=1024
    covisible:int=0
    final_steps:int=18
    capacity:int=1024
    nearby:int=6
    extra:int=4
    k:int=3072
    angle:float=1.2
    min_pnp:int=22
    fix_after:int=512
    remote:int=5
    loop_steps:int=26
    key_ratio:float=.98
    fast_pnp:int=1
    background:int=1
    followup:int=9
    warp:int=1
    transient:int=0

class Clock:
    def __init__(self):self.parts={};self.last=clock()
    def mark(self,key):
        now=clock()
        self.parts[key]=self.parts.get(key,0.)+(now-self.last)*1000
        self.last=now

class Session:
    """The map owner. Each push contributes one candidate mapping frame."""
    stride=6144
    def __init__(self,w,h,opt=None,sink=None):
        # Resolve the native solver only when a map is actually requested.
        if opt is None:opt=Config()
        self.opt=opt
        self.sink=sink
        self.w,self.h=w,h
        cap=opt.capacity
        # All permanent descriptors must survive for the complete session.
        opt.active=cap
        opt.history_k=int(os.getenv('STREAM_HISTORY_K',opt.history_k))
        opt.covisible=int(os.getenv('STREAM_COVISIBLE',opt.covisible))
        if not 256<=opt.history_k<=opt.k or opt.history_k%32:raise ValueError('Invalid history width')
        self.corrections=[]
        self.prefix_events=[]
        self.persistent_ids=sink is not None
        self._published=None
        self.joins=[]
        self.last_health=0
        self.recovery_candidate=self.loop_candidate=None
        self.recovered_at=-100
        if not (3<=opt.seed<=cap and opt.window>opt.anchors+1):
            raise ValueError('Invalid seed, window or map capacity')
        from front import Front
        import localba
        import sfm10
        self.lib=map_library()
        self.localba=localba
        self.solver=sfm10
        self.closed=False
        self.bg=None
        self.correction=None
        self.front=Front(w,h,capacity=opt.active+opt.transient,k=self.stride)
        try:
            self._allocate(opt,cap)
        except BaseException:
            self.close()
            raise

    def _allocate(self,opt,cap):
        self.xy=np.empty((cap,self.stride,2),np.float64)
        self.rgb=np.empty((cap,self.stride,3),np.uint8)
        self.counts=np.zeros(cap,np.int32)
        self.C=np.full((cap,12),np.nan)
        self.ids=np.full((cap,self.stride),-1,np.int32)
        self.xyz=np.empty((65536,3))
        self.K=None
        self.names=[]
        self.reg=[]
        self.keys=[]
        self.nx=0
        self.revision=0
        self.last_global=0
        self.last_loop=-100
        self.slotid=np.full(opt.active,-1,np.int32)
        self.localba.warm()
        self.pending_loop = False
        self.waiting_links=[]
        self.provisional=[]
        self.revisit_check = 0
        if opt.background:
            from asyncba import BackgroundBA
            self.bg = BackgroundBA()
        from .consistency import Correction
        from asyncba import worker_pool
        self.correction = Correction(worker_pool('stream-correction'))
        self.retried = {}
        if opt.fast_pnp:
            from fastpose import solve, Associations
            self.pose_solver = solve
            self.associations = Associations(self.stride)

    def close(self):
        if self.closed:return
        self.closed=True
        try:
            if self.correction:self.correction.close()
            if self.bg:self.bg.close()
        finally:
            try:self.front.close()
            finally:
                if self.sink:self.sink.close()

    def __enter__(self):
        return self

    def __exit__(self,*unused):
        self.close()

    def model(self):
        """Copy registered cameras and supported tracks into an offline-compatible model."""
        from .model import materialize
        return materialize(self)

    def camera_table(self):
        f=np.asarray(self.publication,np.int32)
        return f,matrices(self.C[f]),self.K

    @property
    def publication(self):
        # A recovered earlier frame must append to the sink, even though
        # tracking and BA always consume the chronologically sorted map.
        return self.reg if self._published is None else self._published

    def reserve_points(self,m):
        if m>len(self.xyz):
            x=np.empty((max(m,len(self.xyz)*2),3))
            x[:self.nx]=self.xyz[:self.nx]
            self.xyz=x

    def bootstrap(self,indices,timer,log):
        # Only at startup. Reuse the exact GPU descriptors already extracted
        # for the frames in this prefix, including the original point indices.
        solver=self.solver
        from pipeline import pc,select_pairs
        a=solver.config()
        n=len(indices)
        frames=np.array(indices,np.int32)
        pairs=np.ascontiguousarray(np.column_stack(np.triu_indices(n,1)),np.int32)
        slots=frames[pairs]%self.opt.active
        coarse=self.front.counts(slots)
        keep=select_pairs(pairs,coarse,n,a)
        timer.mark('retrieve')
        raw=self.front.packed(slots[keep],a.features,a.ratio)
        timer.mark('match')
        xy=[self.xy[t,:min(self.counts[t],a.features)] for t in indices]
        edges=solver.verify(xy,pairs[keep],raw,self.w,self.h,a)
        used,edges=seed_graph(n,edges)
        if len(used)!=n:
            log['seed_excluded']=n-len(used)
            indices=[indices[i] for i in used]
            frames=frames[used]
            xy=[xy[i] for i in used]
            n=len(used)
        timer.mark('verify')
        info={}
        if len(edges)<n-1:raise RuntimeError('Insufficient connected edges')
        focal=solver.focal10.focal_estimate(edges,self.w,self.h,info)
        if info['weak']:
            a.minimal=False
            a.weighted=True
        cam=pc.Camera.create_from_model_name(1,'SIMPLE_RADIAL',focal,self.w,self.h)
        cam.has_prior_focal_length=True
        files=[Path(self.names[t]) for t in indices]
        timer.mark('calibrate')
        def step(s):timer.mark('seed_'+s)
        with ThreadPoolExecutor(1) as pool:
            full=solver.tri9.FullTracks(pool,n,edges,a)
            rec=solver.solve(files,xy,edges,cam,a,full,step,{},streaming=True)
        ids,xyz,errors=full.solve(rec,a)
        model=solver.memory_model.build(rec,xy,[self.rgb[t,:self.counts[t]] for t in indices],ids,xyz,errors)
        if model.min_obs<18 or not np.isfinite(model.w2c).all() or not np.isfinite(xyz).all():
            raise ValueError('Seed geometry has insufficient support')
        self.K=model.intrinsics.copy()
        self.C[frames]=poses(model.w2c)
        self.ids[frames,:a.features]=ids
        self.reserve_points(len(xyz))
        self.nx=len(xyz)
        self.xyz[:self.nx]=xyz
        self.reg=list(indices); self.keys=list(indices); self.last_global=len(self.reg)
        log.update(seed_weak=int(info['weak']),pairs=len(raw),match_k=a.features,min_seed_support=model.min_obs)
        timer.mark('triangulate')

    def pnp(self,t,ref,packed,k,timer,phase='',xy=None):
        if not len(ref):return None
        opt=self.opt
        if opt.fast_pnp:
            j,p,X,uv=self.associations.collect(ref,packed,self.ids,self.xyz,self.nx,
                                              self.xy[t] if xy is None else xy,k)
            num=len(j)
        else:
            jj=np.empty(k,np.int32);pp=np.empty(k,np.int32)
            num=self.lib.collect(len(ref),k,self.stride,self.nx,*ptr(ref,packed,self.ids,jj,pp))
            if num<0:raise RuntimeError('Bad association')
            j,p=jj[:num],pp[:num]
            X=self.xyz[p]
            uv=self.xy[t,j] if xy is None else xy[j].astype(np.float64)
        timer.mark(phase+'associate')
        if num<opt.min_pnp:return None
        if opt.fast_pnp:
            result=self.pose_solver(X,uv,self.K,self.w,self.h,opt.min_pnp)
            timer.mark(phase+'pnp')
            if result is None:return None
            c,sel,stats=result
            return c,j[sel],p[sel],stats
        import cv2
        f,x,y,rad=self.K
        M=np.array([[f,0,x],[0,f,y],[0,0,1.]])
        D=np.array([rad,0.,0.,0.])
        ok,r,v,sel=cv2.solvePnPRansac(X,uv,M,D,iterationsCount=400,reprojectionError=4.,
                   confidence=.9999,flags=cv2.SOLVEPNP_AP3P)
        if not ok or len(sel)<opt.min_pnp:
            timer.mark(phase+'pnp');return None
        sel=sel.ravel()
        for limit in (4.,3.):
            r,v=cv2.solvePnPRefineLM(X[sel],uv[sel],M,D,r,v,criteria=(3,6,1e-6))
            c=np.r_[cv2.Rodrigues(r)[0].ravel(),v.ravel()]
            e=err2(X,c,self.K,uv)
            sel=np.flatnonzero(e<limit**2)
            if len(sel)<opt.min_pnp:
                timer.mark(phase+'pnp');return None
        cells=(uv[sel]*[4/self.w,3/self.h]).astype(np.int32)
        cover=len(np.unique(cells[:,1]*4+cells[:,0]))
        timer.mark(phase+'pnp')
        if cover<3 or len(sel)<num*.12:return None
        return c,j[sel],p[sel],dict(correspondences=int(num),inliers=len(sel),grid=cover,
                                  pnp_med=float(np.sqrt(np.median(e[sel]))))

    def remap(self,i,refs,angle=None):
        # Both endpoints have already been localized. The incoming camera
        # contributes no pose or guessed geometry to this operation.
        slots=np.column_stack([refs,np.full_like(refs,i)])
        k=self.stride
        raw=self.front.packed(slots,k)
        self.reserve_points(self.nx+k)
        n=self.lib.extend(len(refs),k,self.stride,self.nx,i,
                    *ptr(refs,raw,self.ids,self.xy,self.C,self.K,self.xyz),self.opt.angle if angle is None else angle)
        if not self.nx<=n<=self.nx+k:raise RuntimeError('Bad remap count')
        delta=int(n-self.nx)
        self.nx=n
        return delta

    def register(self,t,timer,log):
        opt=self.opt
        history=History(self,t,timer,log)
        k=opt.k
        pose=history.choose(timer,log)
        if pose is None:return False
        main,other,ref,packed,cut=pose
        self.recovery_candidate=None
        c,j,p,stats=main
        log.update(stats)
        self.C[t]=c
        self.ids[t,j]=p
        self.reg.append(t)
        if self._published is not None:self._published.append(t)
        closure=False
        if other is not None:
            b,u,q,h=other
            diff=err2(self.xyz[q],c,self.K,self.xy[t,u])
            gap=float(np.sqrt(np.median(diff)))
            rot=float(np.degrees(np.arccos(np.clip((np.dot(c[:9],b[:9])-1)*.5,-1.,1.))))
            log.update(far_gap=gap,far_angle=rot,far_inliers=len(q))
            # Large disagreements must be supported by independently fitted
            # landmark similarities on more than one arriving frame.
            confident=strong(self,other,ref[cut:],packed[cut:])
            consistent=False
            if confident and (gap>=6 or rot>=1.5):
                fit=verify_loop(self.xyz[:self.nx],self.xy[t],self.K,main,other)
                if fit is not None:
                    log.update(fit.summary())
                    previous=self.loop_candidate
                    consistent=bool(previous and t-previous[0]<=4 and fit.consistent(previous[1]))
                    self.loop_candidate=(t,fit)
                    log['sim3_consistent']=int(consistent)
                    if consistent:
                        correction=propose_suffix(self,None,fit,previous[1])
                        before=self.C[self.reg] if correction is not None else None
                        if correction is not None and correction.apply(self):
                            repair.record(self.corrections,self.reg,before,self.C[self.reg],
                                dict(mode='repair',accepted=True,reason='',snapshot_frame=t,apply_frame=t,
                                     repaired=len(correction.frames),**correction.summary()))
                            log.update(correction.summary())
                            log['sim3_corrected']=1
                            self.loop_candidate=None
                            c=self.C[t].copy()
                            diff=err2(self.xyz[q],c,self.K,self.xy[t,u])
                            gap=float(np.sqrt(np.median(diff)))
                            rot=rotation_delta(c,b)
                            closure=True
            # Never let one high-residual remote PnP overwrite the local
            # track. Even a wrong loop can achieve a small final reprojection
            # error by moving one whole camera. Require the independently
            # verified multi-frame transform above for a large conflict.
            conflict=gap>=.06*self.w or rot>=8
            if confident and np.isfinite(gap) and (not conflict or consistent):
                # Keep independently verified duplicate 3D hypotheses for
                # triangulation after a loop has brought both sides together.
                old=self.ids[t,u]
                candidates=(old>=0)&(old!=q)
                if candidates.any():
                    self.joins.append(np.column_stack((q[candidates],old[candidates])).astype(np.int32))
                    self.joins=self.joins[-80:]
                use=((self.ids[t,u]<0)|((u%3)==0)) & ~np.isin(q,p,assume_unique=True)
                if (use.sum()>=25 and gap>=4 and (t-self.last_loop>=12 or (self.revisit_check and len(self.reg)>=self.revisit_check))):
                    if self.bg:
                        # A candidate loop may disagree by tens of pixels.
                        # Only the BA snapshot may use these correspondences
                        # until the camera and point correction is accepted.
                        self.waiting_links.append((t,u[use].copy(),q[use].copy()))
                    else:
                        self.ids[t,u[use]]=q[use]
                    closure=True
                    self.last_loop=t
                    log['loop_links']=int(use.sum())
                else:
                    good=use&(diff<9)
                    self.ids[t,u[good]]=q[good]
            elif gap>=4:
                log['loop_rejected']=1
        timer.mark('verify')
        links=np.empty(len(history.past),np.int32)
        log['extended_obs']=self.lib.connect_history(len(links),opt.history_k,self.stride,self.nx,t,
                *ptr(history.past,history.raw,self.ids,self.xy,self.C,self.K,self.xyz,links))
        log['extended_far_obs']=int(links[history.past<=t-24].sum())
        timer.mark('extend_history')
        if closure and not self.bg:
            self.adjust(self.reg,1,opt.loop_steps,len(self.reg)>opt.fix_after,timer,log,'loop',scale=4.)
            self.last_global=len(self.reg)
        prev=self.keys[-1]
        prev_pts=self.ids[prev]
        prev_pts=prev_pts[prev_pts>=0]
        overlap=np.intersect1d(prev_pts,p,assume_unique=True).size/max(len(prev_pts),1)
        if overlap>opt.key_ratio and t-prev<3 and not closure and not log.get('relocalized'):
            log['keyframe']=0
            timer.mark('select_key')
            return True
        log['keyframe']=1
        self.keys.append(t)
        timer.mark('select_key')
        self.reserve_points(self.nx+k)
        new=self.lib.extend(cut,k,self.stride,self.nx,t,
                    *ptr(ref,packed,self.ids,self.xy,self.C,self.K,self.xyz),opt.angle)
        if not self.nx<=new<=self.nx+k:raise RuntimeError('Bad triangulation count')
        log['added']=int(new-self.nx)
        self.nx=new
        timer.mark('triangulate')
        local=self.reg[-opt.window:]
        fixed=opt.anchors
        # A temporal window straddling a tracking gap has fixed cameras
        # that may see none of the recovered region. Anchor to the old
        # map until enough of the new segment is fixed locally.
        if log.get('relocalized') or log.get('reinforced'):
            self.recovered_at=len(self.reg)
        if log.get('resume_gap'):
            self.gap_recovered_at=len(self.reg)
            self.revisit_check=len(self.reg)+max(4,opt.window//2)
        recovering=len(self.reg)-self.recovered_at<opt.window
        target=max(opt.covisible,3 if recovering else 0)
        if target and len(self.reg)>opt.window:
            # Old cameras that still see today's points constrain them while
            # the recent window moves. Their own poses stay fixed.
            anchors=[]
            for i in history.order[:24]:
                a=int(history.past[i])
                if a>=local[0] or any(abs(a-b)<(2 if recovering else 5) for b in anchors):continue
                if history.votes[i]<16:break
                if np.intersect1d(self.ids[a,self.ids[a]>=0],p,assume_unique=True).size>=12:
                    anchors.append(a)
                    if len(anchors)==target:break
                if len(anchors)==0 and history.votes[i]<30:break
            local=sorted(anchors)+local
            fixed+=len(anchors)
            log['old_anchors']=len(anchors)
        # A small BA with a shifted window would drag shared points out of
        # the old map. Let the full graph arbitrate the conflicting evidence.
        damaged=self.bg is not None and repair.needs_scan(self,opt.window+1)
        timer.mark('health')
        if not damaged:
            self.adjust(local,fixed,opt.local_steps,True,timer,log,'local')
        else:log['local_quarantined']=1
        n=len(self.reg)
        schedule=damaged or bool(log.get("resume_gap")) or opt.refine_every and (n-self.last_global>=opt.refine_every or n==32)
        if self.bg:
            if not self.bg.pending and n-self.last_health>=6:
                self.last_health=n
                if not schedule and n-self.last_global>=5 and repair.needs_scan(self):
                    schedule=True
                    log['early_repair']=1
                timer.mark('health')
            if closure and opt.followup and not self.revisit_check and (gap>16. or rot>2.):
                # A single returning view can be weakly constrained. Re-check
                # once several more independent views see the revisited region.
                self.revisit_check=n+opt.followup
            recheck=bool(self.revisit_check and n>=self.revisit_check)
            self.pending_loop |= closure or recheck or bool(self.waiting_links)
            if self.pending_loop or schedule:
                mode='loop' if self.pending_loop else 'global'
                if not self.bg.pending:self.waiting_links=self._unique_links(self.waiting_links)
                launched=self.bg.submit(self,mode,opt.loop_steps if self.pending_loop else opt.global_steps,
                    n>opt.fix_after,log,scale=4. if self.pending_loop else 1.5,links=self.waiting_links)
                timer.mark('bg_submit')
                if launched:
                    self.provisional,self.waiting_links=self.waiting_links,[]
                    if recheck:
                        self.revisit_check=0
                        log['recheck']=1
                    self.last_global=n
                    self.pending_loop=False
        elif schedule:
            self.adjust(self.reg,1,opt.global_steps,n>opt.fix_after,timer,log,'global')
            self.last_global=n
        return True

    def _revisit(self,row,timer):
        """Try one gap per new view, using observations from both sides."""
        if not self.reg or self.reg[-1]+1==len(self.reg) or not self.opt.fast_pnp:
            return False
        if self.bg and self.bg.pending:
            return False
        # Prefer the edge of a gap where the new camera supplies a baseline.
        missing=np.flatnonzero(~np.isfinite(self.C[:self.reg[-1],0]))
        ready=[int(i) for i in missing if len(self.reg)-self.retried.get(i,-100)>=self.opt.window]
        if not ready:return False
        i=ready[-1]
        self.retried[i]=len(self.reg)
        ref=np.array(sorted(self.reg,key=lambda j:abs(j-i))[:10],np.int32)
        pairs=np.column_stack((ref,np.full_like(ref,i)))
        raw=self.front.packed(pairs,self.stride,.87)
        pose=self.pnp(i,ref,raw,self.stride,timer,'retry_')
        if pose is None:return False
        c,j,p,stats=pose
        views,votes=evidence(self,pose,ref,raw)
        if views<2 or votes<8 or stats['pnp_med']>1.65 or stats['grid']<3:
            return False
        if self.persistent_ids:
            self._published=self.publication+[i]
        self.C[i]=c
        self.ids[i,j]=p
        self.reg.insert(int(np.searchsorted(self.reg,i)),i)
        self.keys.insert(int(np.searchsorted(self.keys,i)),i)
        row.update(recovered_frame=i,recovered_inliers=len(j))
        return True

    def adjust(self,frames,fixed,steps,fixK,timer,log,mode,scale=1.5):
        f=np.ascontiguousarray(frames,np.int32)
        cap=len(f)*self.stride
        points=np.empty(cap,np.int32)
        ids=np.empty((cap,2),np.int32)
        off=np.empty(cap+1,np.int32)
        uv=np.empty((cap,2))
        n=self.lib.pack(len(f),self.stride,self.nx,fixed,*ptr(f,self.ids,self.xy,points,ids,off,uv))
        if n<3:raise ValueError('Too few tracks for adjustment')
        x=self.xyz[points[:n]]
        cams=self.C[f]
        K=self.K.copy()
        end=off[n]
        log[mode+'_points']=n;log[mode+'_obs']=int(end)
        timer.mark(mode+'_pack')
        result=self.localba.solve(cams,K,x,ids[:end],off[:n+1],uv[:end],steps=steps,
                scale=scale,n_fixed=fixed,fix_intrinsics=fixK)
        if abs(K[0]/self.K[0]-1)<.15 and abs(K[3])<.35 and np.isfinite(cams).all() and np.isfinite(x).all():
            self.C[f]=cams
            self.K=K
            self.xyz[points[:n]]=x
            log[mode+'_accepted']=int(result[3])
        timer.mark(mode+'_ba')

    def poll(self):
        """Publish ready background work between arrivals, never wait for it."""
        if self.closed:raise RuntimeError('Session closed')
        if self.correction.task is None or not self.correction.task.done():
            return False
        changed = self._poll({}) if self.bg and self.bg.pending else False
        if not self.correction.poll(self,{}) and not changed:
            return False
        self.revision+=1
        if self.sink:self.sink.publish(*self.camera_table())
        return True

    def push(self,name,bgr):
        """Consume exactly one arriving frame. The sink is current at return."""
        if self.closed:raise RuntimeError('Session closed')
        if bgr.shape!=(self.h,self.w,3) or bgr.dtype!=np.uint8:
            raise ValueError('Expected BGR uint8 with original frame dimensions')
        timer=Clock()
        t=len(self.names)
        if t>=self.opt.capacity:raise OverflowError('Increase session capacity')
        row=dict(frame=t,name=name,status='buffer',keyframe=0)
        corrected=False
        if self.bg and self.bg.pending:
            corrected=self._poll(row)
            timer.mark('bg_commit')
        corrected=self.correction.poll(self,row) or corrected
        timer.mark("prefix_commit")
        self.names.append(name)
        capture=None
        if self.sink and hasattr(self.sink,'capture'):
            capture=self.sink.capture(t)
            timer.mark('ingest')
        elif self.sink and hasattr(self.sink,"ingest"):
            self.sink.ingest(t,bgr)
            timer.mark("ingest")
        slot=t%self.opt.active
        xy,rgb=self.front.extract(slot,bgr,capture)
        self.slotid[slot]=t
        self.xy[t,:len(xy)]=xy;self.rgb[t,:len(xy)]=rgb
        self.counts[t]=len(xy)
        timer.mark('sift')
        row['features']=len(xy)
        changed=False
        if self.K is None:
            if t+1>=self.opt.seed and (t+1-self.opt.seed)%4==0:
                try:
                    self.bootstrap(list(range(max(0,t+1-self.opt.seed),t+1)),timer,row)
                    row.update(status='seed',keyframe=1)
                    changed=True
                except (RuntimeError,ValueError) as exc:
                    row['error']=str(exc)[:130]
                    row['status']='retry'
                    timer.mark('seed_retry')
        else:
            changed=self.register(t,timer,row)
            row['status']='tracked' if changed else 'lost'
        if changed:corrected=self._revisit(row,timer) or corrected
        timer.mark("revisit")
        self.correction.submit(self)
        timer.mark("prefix_submit")
        if changed or corrected:
            ids,T,K=self.camera_table()
            self.revision+=1
            if self.sink:
                self.sink.publish(ids,T,K)
                row.update(registered_targets=getattr(self.sink,'_last_batch',0),calibration=self.sink.calib_revision)
            timer.mark('publish')
        row.update(points=self.nx,registered=len(self.reg),revision=self.revision,
                   f=float(self.K[0]) if self.K is not None else None)
        return row,timer.parts

    def _unique_links(self,links):
        # A landmark can acquire a different feature while BA is pending.
        # Never add its second observation to the same camera.
        output=[]
        for i,j,p in links:
            keep=(self.ids[i,j]==p) | ~np.isin(p,self.ids[i])
            if keep.any():output.append((i,j[keep],p[keep]))
        return output

    def _poll(self,row,wait=False):
        prev=len(self.bg.events)
        f=np.asarray(self.reg,np.int32)
        before=self.C[f]
        changed=self.bg.poll(self,row,wait=wait)
        if len(self.bg.events)>prev:
            ev=self.bg.events[-1]
            repair.record(self.corrections,f,before,self.C[f],ev)
            if ev.get('merged'):self.joins.clear()
        if changed:
            self.loop_candidate=None
            for i,j,p in self._unique_links(self.provisional):
                ok=err2(self.xyz[p],self.C[i],self.K,self.xy[i,j])<36.
                self.ids[i,j[ok]]=p[ok]
        if not self.bg.pending:self.provisional=[]
        return changed

    def drain(self):
        """Consume all pending observations, then solve the final full graph."""
        changed=self._poll({},wait=True) if self.bg and self.bg.pending else False
        if self.bg and self.waiting_links:
            self.provisional,self.waiting_links=self._unique_links(self.waiting_links),[]
            self.bg.submit(self,'loop',self.opt.loop_steps,len(self.reg)>self.opt.fix_after,
                           {},scale=4.,links=self.provisional)
            changed=self._poll({},wait=True) or changed
        changed=self.correction.poll(self,{},wait=True) or changed
        if self.bg and self.reg and self.opt.final_steps:
            self.bg.submit(self,'final',self.opt.final_steps,len(self.reg)>self.opt.fix_after,{},scale=1.)
            changed=self._poll({},wait=True) or changed
        self.correction.submit(self,final=True)
        changed=self.correction.poll(self,{},wait=True) or changed
        if changed:
            self.revision+=1
            if self.sink:self.sink.publish(*self.camera_table())
        return changed
