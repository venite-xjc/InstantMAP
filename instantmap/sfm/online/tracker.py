"""One CPU owner of the map. Full-pose tracking between training views."""
from collections import deque
import json
from dataclasses import dataclass, field
from . import history, repair
from time import perf_counter as clock
from types import SimpleNamespace
import numpy as np
from .session import Clock, Config, Session, matrices


@dataclass
class Frame:
    """BGR uint8 frame. Arrival times use the perf_counter clock, in seconds."""
    number: int
    name: str
    image: np.ndarray
    arrived: float = field(default_factory=clock)
    read_ms: float = 0.
    decode_ms: float = 0.



class CaptureRows:
    """One exclusive raw slot per mapping frame. Ready on SIFT return."""
    calib_revision=0
    def __init__(self,raw):self.raw=raw
    def capture(self,t):return self.raw[t]
    def publish(self,*args):pass
    def close(self):self.raw=None

def snapshot(s,borrow=False):
    # Raw pixels and feature colors are write-once. BA may change all other rows.
    # A synchronous IPC writer can copy directly to the owned transfer slot.
    # Async queues always need independent copies of the evolving map.
    n=len(s.names)
    xyz,ids=s.xyz[:s.nx],s.ids[:n]
    if borrow:
        xyz.flags.writeable=ids.flags.writeable=False
    else:
        xyz,ids=xyz.copy(),ids.copy()
    return SimpleNamespace(reg=s.publication.copy(),C=s.C[:n].copy(),K=s.K.copy(),nx=s.nx,
         xyz=xyz,ids=ids,rgb=s.rgb[:n],opt=s.opt,
         revision=s.revision,w=s.w,h=s.h,latest_map_due=getattr(s,"latest_map_due",None))

class Tracker:
    """Incremental SfM with optional pose publications and external image storage.

    Leave raw and send unset for standalone tracking. cap counts map frames,
    not intermediate frames. The caller supplies a single ordered producer.
    """
    def __init__(self,w,h,fps=5,raw=None,send=None,cap=1024,borrow_snapshot=False):
        if not np.isfinite(fps) or fps<=0:raise ValueError('Expected a positive frame rate')
        if not 16<=cap<=4096-97:raise ValueError('Expected 16 to 3999 mapping slots')
        self.stride=max(1,round(fps/5))
        self.send=send
        self.borrow_snapshot=borrow_snapshot
        self.host_raw=raw if isinstance(raw,np.ndarray) else None
        self.delay=deque(maxlen=96)
        sink=None if raw is None or self.host_raw is not None else CaptureRows(raw)
        self.s=Session(w,h,Config(capacity=cap,transient=97),sink)
        self.s.persistent_ids = send is not None or sink is not None
        self._finished=False
        self.rows=[]
        self.maps=[]
        self.first=np.full((cap,3,4),np.nan)
        self.first_at=np.full(cap,-1,np.int32)
        self.version=self.tracked=self.seen=0
        self.prev_map=-100
        self.last_ts=None
        self.next_tmp=0
        self.live_poses=[]
        # Tracking-only retries never reorder the map or reassign a GS slot.
        # The 96 temporary descriptors share a ring with the bootstrap queue.
        self.late=deque(maxlen=44)
        self.retried=0

    def __enter__(self):
        return self

    def __exit__(self,*unused):
        self.close()

    def close(self):
        """Release native storage. Call finish() first to apply final BA."""
        self.s.close()

    def camera_table(self):
        """Return mapping indices, world-to-camera transforms and shared intrinsics."""
        ids,w2c,k=self.s.camera_table()
        return ids,w2c,None if k is None else k.copy()

    def model(self):
        return self.s.model()

    def warm(self):
        if self.rows or self._finished or self.s.closed:
            raise RuntimeError('Only warm up a fresh tracker')
        s=self.s
        noise=np.random.default_rng(29).integers(0,256,(s.h,s.w,3),np.uint8)
        for i in range(3):s.front.extract(i,np.roll(noise,i*5,axis=1))
        pairs=np.array([[0,1],[1,2],[0,2]],np.int32)
        s.front.counts(pairs);s.front.packed(pairs,3072);s.front.packed(pairs,6144)
        s.front.counts(np.tile(pairs,(120,1)))
        s.front.packed(np.tile(pairs,(5,1)),3072)
        s.front.packed(np.tile(pairs,(40,1)),6144)
        s.front.track(noise,[0,1,2])
        s.front.rescue()
        s.front.history(np.tile(pairs,(50,1)),s.opt.history_k)
        s.solver.bundle.ba9()

    def offer(self):
        if self.s.revision!=self.version:
            if self.send is not None:self.send(snapshot(self.s,self.borrow_snapshot))
            self.version=self.s.revision

    def _first_poses(self):
        """Backfill recovered frame IDs once, without overwriting early poses."""
        s=self.s
        if len(s.reg)<=self.seen:return
        keys=np.asarray(s.reg,np.int32)
        keys=keys[self.first_at[keys]<0]
        self.first[keys]=matrices(s.C[keys])
        self.first_at[keys]=len(s.names)-1
        self.seen=len(s.reg)
        for i in keys:
            row=self.maps[i]
            if row.get('late_track'):
                # Its earlier tracking-only recovery becomes a real camera.
                self.tracked-=1
            if row['status'] in ('retro','lost','retry','buffer') and (s.prefix_events or i in s.retried):
                row.update(status='recovered',registered_at=len(s.names)-1)
                row.setdefault('first_pose_ms',(clock()-row['_due'])*1000)

    def locate(self,slot,xy,row,idx,retro=False,image=None):
        s=self.s
        timer=Clock()
        if retro:
            ref=sorted(s.reg,key=lambda i:abs(i-idx))[:4]
        else:
            ref=s.reg[-1:-4:-1]
        for k in (1536,3072):
            rr=np.asarray(ref,np.int32)
            if image is not None and k==1536:
                # Use only the three newest registered poses. No future input
                # is consumed, even when the source is an unpaced replay.
                xy,raw,row['features']=s.front.track(image,rr%s.opt.active)
                timer.mark('sift_match')
            else:
                slots=np.column_stack([rr%s.opt.active,np.full(len(ref),slot,np.int32)])
                timer.mark('retrieve')
                raw=s.front.packed(slots,k)
                timer.mark('match')
            pose=s.pnp(None,rr,raw,k,timer,xy=xy)
            if pose is not None:
                c,_,_,stats=pose
                row.update(stats,status='retro' if retro else 'tracked')
                self.tracked+=1
                self.live_poses.append((row['seq'],s.revision,c.copy()))
                break
            row['status']='lost'
            if k==1536:
                if image is not None:
                    xy=s.front.rescue()
                    timer.mark('rescue')
                past=np.array([i for i in s.keys if len(s.names)-i<=s.opt.active],np.int32)
                slots=np.column_stack([past%s.opt.active,np.full(len(past),slot,np.int32)])
                votes=s.front.counts(slots)
                ref=past[np.argsort(-votes)[:8]]
        for key,v in timer.parts.items():row[('retro_' if retro else '')+key+'_ms']=v

    def backfill(self,n):
        if self.s.K is not None:
            for _ in range(min(len(self.delay),n)):
                slot,xy,r,idx=self.delay.popleft()
                self.locate(slot,xy,r,idx,True)
                r['first_pose_ms']=(clock()-r['_due'])*1e3

    def remember(self,row,image):
        if self.delay:return
        s=self.s
        if row['mapping']:
            idx=slot=row['frame']
            xy=s.xy[idx]
        else:
            idx=len(s.names)-1
            slot=s.opt.active+self.next_tmp
            self.next_tmp=(self.next_tmp+1)%96
            xy,_=s.front.extract(slot,image)
        self.late.append((idx,slot,xy,row))

    def retry_one(self,final=False):
        """Look backwards from re-acquired, geometrically localized views.

        A successful retry is a tracking pose only. We require two consistent
        reference views on the recovered map. Never extrapolate a missing
        pose or count it as an additional training camera.
        """
        while self.late and self.late[-1][3]['status']!='lost':
            self.late.pop()
        if not self.late:return
        s=self.s
        idx,slot,xy,row=self.late[-1]
        # A global correction may insert older cameras anywhere in reg.
        pos=int(np.searchsorted(s.reg,idx,side='right'))
        if len(s.reg)-pos<2:return
        self.late.pop()
        self.retried+=1
        k=s.opt.k
        post=np.asarray(s.reg[pos:pos+6],np.int32)
        pre=np.asarray(s.reg[max(0,pos-5):pos],np.int32)
        ref=np.r_[post,pre]
        slots=np.column_stack((ref,np.full_like(ref,slot)))
        packed=s.front.packed(slots,k,.86)
        # More than one future neighbor must see this pose. A retry cannot
        # be accepted on exactly the evidence rejected during the live pass.
        for n in (len(post),len(ref)):
            pose=s.pnp(None,ref[:n],packed[:n],k,Clock(),xy=xy)
            if pose is None:continue
            c,j,p,h=pose
            if h['grid']<4 or h['pnp_med']>1.5 or len(j)<32:continue
            a,b=history.evidence(s,pose,post,packed[:len(post)])
            if a<2 or b<12:continue
            z=float(np.median(s.xyz[p]@c[6:9]+c[11]))
            if z<=0:continue
            d=np.linalg.norm(history.center(c)-history.center(s.C[post[0]]))/z
            if d>.45 or history.rotation_delta(c,s.C[post[0]])>50:continue
            row.update(h,status='retro',late_track=1,late_at=len(s.names)-1,
                       late_revision=s.revision,late_views=a,late_votes=b)
            row['first_pose_ms']=(clock()-row['_due'])*1000
            self.live_poses.append((row['seq'],s.revision,c.copy()))
            self.tracked+=1
            return True

    def push(self,f,phone=False):
        """Admit a Frame. Select by timestamp in phone mode, by fps otherwise."""
        s=self.s
        if self._finished or s.closed:raise RuntimeError('Tracker finished or closed')
        if f.image.shape!=(s.h,s.w,3) or f.image.dtype!=np.uint8:
            raise ValueError('Expected BGR uint8 with original frame dimensions')
        a=clock()
        i=len(self.rows)
        map_now=(i-self.prev_map>=self.stride) if not phone else (
           self.last_ts is None or f.arrived-self.last_ts>=.175)
        row=dict(seq=i,source_frame=f.number,name=f.name,_due=f.arrived,
                 read_ms=f.read_ms,decode_ms=f.decode_ms,mapping=int(map_now))
        if map_now:
            if len(s.names)>=s.opt.capacity:raise OverflowError('Increase session capacity')
            self.last_ts=f.arrived
            self.prev_map=i
            if self.host_raw is not None:self.host_raw[len(s.names)]=f.image
            if phone:
                # Only keep two recent map images when no host bank exists.
                # The dual-GPU service already owns these shared image rows.
                if self.host_raw is not None:s.phone_raw=self.host_raw
                else:
                    if not hasattr(s,'phone_raw'):s.phone_raw={}
                    slot=len(s.names)
                    s.phone_raw[slot]=f.image
                    s.phone_raw.pop(slot-3,None)
            res,parts=s.push(f.name,f.image)
            row.update(res)
            row.update({k+'_ms':v for k,v in parts.items()})
            self.maps.append(row)
            if len(s.reg)>self.seen:
                s.latest_map_due=f.arrived
                self._first_poses()
            p=clock()
            self.offer()
            row['snapshot_ms']=(clock()-p)*1000
        else:
            slot=s.opt.active+96
            if s.K is None:
                slot=s.opt.active+self.next_tmp
                self.next_tmp=(self.next_tmp+1)%96
                xy,_=s.front.extract(slot,f.image)
                row.update(sift_ms=(clock()-a)*1000,status='buffer',features=len(xy))
                self.delay.append((slot,xy,row,len(s.names)-1))
            else:self.locate(slot,None,row,len(s.names)-1,image=f.image)
        if phone and s.K is not None:
            if row['status']=='lost':
                self.remember(row,f.image)
            elif self.late:
                a0=clock()
                self.retry_one()
                row['retry_ms']=(clock()-a0)*1000
        b=clock()
        row.update(sfm_ms=(b-a)*1000,latency_ms=(b-f.arrived)*1000,
                   queue_ms=max(0.,(a-f.arrived)*1000-f.read_ms-f.decode_ms))
        if row['status'] in ('seed','tracked'):
            row['first_pose_ms']=row['latency_ms']
            if row['status']=='seed':
                for j in s.reg:
                    entry=self.maps[j]
                    entry.update(first_pose_ms=(b-entry['_due'])*1000)
        self.rows.append(row)
        self.backfill(2)
        return row

    @property
    def registered(self):return len(self.s.reg)+self.tracked

    def poll(self):
        """Offer a completed global revision even if the camera is paused."""
        if self._finished or not self.s.poll():return False
        self._first_poses()
        self.offer()
        return True

    def finish(self):
        """Commit pending global BA and publish the final camera revision once."""
        if self._finished:return
        if self.s.closed:raise RuntimeError('Tracker closed')
        start=clock()
        self.s.drain()
        self._first_poses()
        s=self.s
        if s.reg:
            f=np.asarray(s.reg,np.int32)
            A=self.first[f]
            before=np.c_[A[:,:,:3].reshape(-1,9),A[:,:,3]]
            accepted=[e for e in (s.bg.events if s.bg else [])+s.prefix_events if e['accepted']]
            repair.record(s.corrections,f,before,s.C[f],
                dict(mode='overall',snapshot_frame=int(f[0]),apply_frame=int(f[-1]),
                     accepted=True,reason='',repaired=sum(e.get('repaired',0) for e in accepted),
                     merged=sum(e.get('merged',0) for e in accepted)))
        self.offer()
        self.backfill(len(self.delay))
        for _ in range(min(8,len(self.late))):
            self.retry_one()
        self.sfm_finish_ms=(clock()-start)*1e3
        self._finished=True

    def save(self,out):
        s=self.s
        n=len(s.names)
        (out/'corrections.json').write_text(json.dumps(s.corrections,allow_nan=False))
        (out/'prefix.json').write_text(json.dumps(s.prefix_events,allow_nan=False))
        np.savez_compressed(out/'trajectory.npz',names=s.names,registered=self.first_at[:n]>=0,
            first=self.first[:n],first_at=self.first_at[:n],final=matrices(s.C[:n]),intrinsics=s.K,keys=s.keys)
        np.savez_compressed(out/'map.npz',xyz=s.xyz[:s.nx],ids=s.ids[:n],rgb=s.rgb[:n])
        if self.live_poses:
            seq,ver,C=zip(*self.live_poses)
            np.savez_compressed(out/'tracking.npz',seq=seq,revision=ver,poses=matrices(np.array(C)))

