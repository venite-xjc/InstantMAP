"""Timestamped input -> tracking -> latest complete map -> GPU training & display."""
from collections import deque
from pathlib import Path
from time import perf_counter as clock
from threading import Thread
from ingest import Ingress
import os, gc, csv, dataclasses, json, traceback
import numpy as np
import torch
from capture import cv2
from instantmap.sfm.online import Tracker, matrices
from instantmap.instantgs.online import Mapper
from onlinegs.save import stats
from tracking_review import TrackingReview, preview_map

def rows_csv(path,rows):
    if not rows:return
    fields=list(dict.fromkeys(k for r in rows for k in r if not k.startswith('_')))
    with path.open('w') as f:
        writer=csv.DictWriter(f,fields,extrasaction='ignore')
        writer.writeheader()
        writer.writerows(rows)

class Live(Ingress):
    def __init__(self,source,fps,out,*,budget=40,cap=1024,refresh=0,limit=0,
                 pace=True,deliver=None,publish=None,phone=None,stop=None,save=True,hold=None,standby=None,corrections=None):
        super().__init__(source,fps,out,cap=cap,limit=limit,pace=pace,phone=phone,save=save,stop=stop)
        if phone:self.review=TrackingReview()
        if corrections is not None:self.corrections=corrections
        self.out.mkdir(parents=True,exist_ok=True)
        self.pending=deque(maxlen=1)
        self.budget,self.refresh=budget,refresh
        self.hold=hold
        self.standby=standby
        self.standby_s=0.
        self.tracker_warm=0.
        self.deliver,self.publish=deliver,publish
        self.rendered=0
        self.first_ready=self.first_jpeg=None

    def render(self,force=False):
        owner=self.g
        if owner.gs.iter and self.first_ready is None:
            self.first_ready=clock()-self.begin
            force=True
        if self.deliver and owner.gs.iter and self.deliver(owner.viewer):
            if not self.rendered:self.first_jpeg=clock()-self.begin
            self.rendered+=1
        if self.phone and not self.phone.finish.is_set():
            self.phone.sampling.sample(owner.gs)
        if self.publish and (force or clock()-self.last_event>.2):
            info=owner.viewer.info()
            info.pop('directions',None)
            info.update(self.status)
            info.update(owner.stats())
            if self.phone:
                info['preview_errors']=owner.gs.replay.loss
            info["optimized"]=len(owner.gs.per_cam)
            info.update(state='live',setup_s=self.setup,ready_s=self.first_ready,first_jpeg_s=self.first_jpeg,
                       gs_ms=owner.events[-1]['train_ms'] if owner.events else 0,
                       message='重建中' if info['ready'] else '正在收集初始化视角，请缓慢横向移动')
            self.publish(info)
            self.last_event=clock()

    def store_phone(self,t,reason):
        if not self.phone or self.phone.archive is None:return
        archive=self.phone.archive
        self.phone.end(reason)
        archive.close(self.phone.reason,t if hasattr(t,'sfm_finish_ms') else None,
                      getattr(getattr(self,'g',None),'events',[]),
                      {**self.phone.drop_reasons,**self.drop_reasons},
                      gs=getattr(self,'g',None) and self.g.journal())
        archive.wait()

    @torch.no_grad()
    def run(self):
        w,h=(self.phone.size if self.phone else (1280,720))
        cv2.setRNGSeed(1)
        cv2.setNumThreads(2)
        start=clock()
        worker=t=None
        self.device=os.getenv('STREAM_TRACK_GPU') or None
        tracker_closed=False
        received_revision=0
        g=None
        threads=[]
        try:
            if self.device:
                from isolate import Worker
                worker=self.standby.take(self) if self.standby else Worker(self.device,self.cap)
                self.standby_s=max(0.,start-worker.born)
                worker.assign(self)
            self.g=g=Mapper(w,h,self.out,self.cap,self.budget,self.refresh,live_phone=bool(self.phone),
                            holdout=self.save or not self.phone,host_rows=worker is not None)
            self.mapper_s=clock()-start
            if worker:
                worker.ready()
            else:
                t=self.t=Tracker(w,h,self.fps,g.sink._raw,self.pending.append,self.cap)
                t.warm()
                g.warm()
            gc.set_threshold(8000,50,1000)
            self.last_event=0
            self.begin=clock()
            self.setup=self.begin-start
            print('warm_s',self.setup,'tracker_warm_s',self.tracker_warm,
                  'prestarted_s',min(self.standby_s,self.tracker_warm),flush=True)
            for fn in ((worker.listen,) if worker else (self.track,self.feed)):
                th=Thread(target=fn,daemon=True)
                th.start()
                threads.append(th)
            # With an independent tracker the first 16 mapping views arrive
            # over three seconds. Prime GS kernels while those views arrive.
            warm_start=clock()
            if worker:g.warm()
            self.backend_warm=clock()-warm_start
            print('mapping_init_s',self.mapper_s,'overlap_warm_s',self.backend_warm,flush=True)
            while True:
                try:update=self.pending.pop()
                except IndexError:update=None
                while self.waiting.is_set() and not self.done.is_set():
                    self.done.wait(.0005)
                with self.dispatch:
                    if update is not None:
                        received_revision=update.revision
                        if self.phone:update=preview_map(update,g.sink.frame_ids)
                    if update is not None:
                        g.commit(update)
                        # Render the new camera only after one short native batch.
                        if g.remaining>=7.:g.train_slice()
                    self.render()
                    if not self.waiting.is_set() and g.tick(allow=not self.end.is_set()):continue
                if self.done.is_set() and not self.pending:break
                self.done.wait(.002)
            if self.error:raise RuntimeError(self.error)
            if worker:
                t=self.t
                if (self.standby and not self.stop.is_set() and
                        self.device!=os.environ.get('CUDA_VISIBLE_DEVICES')):
                    self.standby.prime()
            if received_revision!=t.s.revision:
                raise RuntimeError('Missing camera revision')
            if not worker:
                # Tracking has drained. Keep its CPU trajectory and BA log, but
                # release the SIFT workspace and the tracker's raw tensor alias.
                t.s.close()
                tracker_closed=True
                t.s.phone_raw=None
            self.wall=clock()-self.begin
            self.render(force=True)
            self.online={}
            if self.refresh and g.gs.iter and not self.stop.is_set():
                if self.save:
                    self.online=g.score()
                    (self.out/'live.json').write_text(json.dumps(self.online,indent=2,allow_nan=False))
                    print('LIVE',self.online['psnr'],self.online['ssim'],flush=True)
                if (self.phone and self.hold and not self.save and self.phone.archive
                        and self.phone.incoming>=3 and not self.phone.archive.error
                        and os.getenv('INSTANTMAP_PREVIEW_TAIL','0')=='0'):
                    g.freeze_preview()
                else:
                    g.finalize(self.stop,self.render)
                self.render(force=True)
            self.store_phone(t,'cancelled' if self.stop.is_set() else 'completed')
            if self.hold and (g.gs.iter or self.phone) and not self.stop.is_set():
                if not g.gs.iter:
                    # A short/unsuccessful stream can still have a valid image set.
                    g.sink.close()
                    g.gs.workspace=None
                    torch.cuda.empty_cache()
                if not self.save and worker:
                    # All incoming rows have already been consumed. No IPC
                    # reader can access this session again during inspection.
                    for th in threads:th.join()
                    worker.close()
                    worker=None
                self.hold(g.viewer,self)
            if not self.save:return dict(registered=t.registered,received=self.received)
            return self.export()
        finally:
            self.stop.set()
            for th in threads:th.join()
            if self.phone and self.phone.archive and not self.phone.archive.closed:
                # A failed worker may only have the incrementally journaled events.
                self.store_phone(getattr(self,'t',None) if self.done.is_set() else None,'interrupted')
            if worker:worker.close()
            elif t and not self.device and not tracker_closed:t.s.close()
            if g:g.close()
            gc.collect()

    def export(self):
        g,t=self.g,self.t
        s=t.s
        if not s.reg:raise RuntimeError('No registered images')
        out=self.out
        order=list(g.sink.frame_ids)
        if sorted(order)!=s.reg:raise RuntimeError('Stale published frame IDs')
        bridge=g.sink.check(order,matrices(s.C[order]),s.K)
        if not self.device:t.save(out)
        metrics=g.gs.finish()
        rows_csv(out/'frames.csv',t.rows)
        rows_csv(out/'events.csv',g.events)
        (out/'gs_timing.json').write_text(json.dumps(g.journal(),indent=2,allow_nan=False))
        (out/'background.json').write_text(json.dumps(s.bg.events,indent=2))
        times={}
        for key,rows in [('all',t.rows),('mapping',t.maps),('tracking',[x for x in t.rows if not x['mapping']]),
                         ('steady',[x for x in t.rows if x['status']=='tracked']),('mapper',g.events)]:
            times[key]={col:stats([r[col] for r in rows if col in r]) for col in sorted(set().union(*rows)) if col.endswith('_ms')}
        result=dict(scene=self.source,fps=self.fps,width=s.w,height=s.h,config=dataclasses.asdict(s.opt),
            received=self.received,processed=len(t.rows),registered=t.registered,dropped=self.dropped,
            mapped=len(s.reg),map_inputs=len(t.maps),tracked=t.tracked,
            retro=sum(r['status']=='retro' for r in t.rows),gs_updates=len(g.events),steps=metrics['steps'],
            psnr=metrics['psnr'],ssim=metrics['ssim'],views=metrics['views'],refreshes=g.refreshes,
            ready_s=self.first_ready,wall_s=self.wall,setup_s=self.setup,first_jpeg_s=self.first_jpeg,
            overlap_warm_s=self.backend_warm,mapper_init_s=self.mapper_s,
            tracker_warm_s=self.tracker_warm,standby_s=min(self.standby_s,self.tracker_warm),
            final_s=getattr(g,'final_s',0),online_psnr=self.online.get('psnr',metrics['psnr']),
            online_ssim=self.online.get('ssim',metrics['ssim']),
            span_s=t.rows[-1]['_due']-self.begin,peak_queue=self.peak,renders=self.rendered,
            reserved_scratch_mib=g.reserve_bytes/2**20,peak_gib=torch.cuda.max_memory_allocated()/2**30,gs_budget_ms=self.budget,
            sfm_finish_ms=t.sfm_finish_ms,ipc_deferred=getattr(t,"coalesced",0),isolated=self.device is not None,realtime=self.pace,bridge_revision=g.version,gssink=bridge,times=times)
        (out/'run.json').write_text(json.dumps(result,indent=2,allow_nan=False))
        print('RESULT',{k:v for k,v in result.items() if k not in ('times','config','gssink','refreshes')},flush=True)
        return result

