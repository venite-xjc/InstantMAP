"""Capture, backpressure and SfM loop. Usable without the GS or torch runtime."""
from pathlib import Path
from time import perf_counter as clock,perf_counter_ns,time_ns
from threading import Event,Lock
from queue import Queue,Empty,Full
import traceback
import numpy as np
from capture import Input,jpg,replay

class Phone:
    size=(1280,720)
    def __init__(self,record=False):
        from recording import Recording
        from view_quality import Sampling
        self.sampling=Sampling()
        self.excluded=frozenset()
        self.archive=Recording() if record else None
        self.reason=''
        self.drop_reasons={}
        self.q=Queue(28)
        self.finish=Event()
        self.armed=Event()
        self.incoming=self.dropped=0
        self.last=clock()

    def end(self,reason):
        if not self.reason:
            self.ended=clock()
            self.reason=reason
        self.finish.set()
        if self.archive:self.archive.end()

    def push(self,data,observed_ns=None,wall_ns=None,meta=None):
        stamp=observed_ns if observed_ns is not None else perf_counter_ns()
        self.last=stamp*1.e-9
        if self.archive:self.archive.image(self.incoming,data,stamp,wall_ns or time_ns(),meta)
        item=(self.incoming,self.last,data)
        self.incoming+=1
        try:self.q.put_nowait(item)
        except Full:
            try:
                lost=self.q.get_nowait()
                self.drop_reasons[lost[0]]='phone_queue'
                self.dropped+=1
            except Empty:pass
            self.q.put_nowait(item)

    def __call__(self,send,stop):
        self.armed.set()
        while not stop.is_set():
            try:idx,due,payload=self.q.get(timeout=.05)
            except Empty:
                if self.finish.is_set():break
                if clock()-self.last>90:
                    self.end('idle_timeout')
                    break
                continue
            start=clock()
            im=jpg(payload)
            if im is None or im.shape!=(720,1280,3):
                self.drop_reasons[idx]='decode'
                self.dropped+=1
                continue
            if not send(Input(idx,f'{idx:08}.jpg',im,due,0.,(clock()-start)*1e3)):break

class Ingress:
    def __init__(self,source,fps,out,*,cap,limit,pace,phone,save,stop=None):
        self.source,self.fps,self.out=source,fps,Path(out)
        self.cap,self.limit,self.pace=cap,limit,pace
        self.save,self.phone=save,phone
        self.frames=Queue(18)
        self.dispatch=Lock()
        self.waiting=Event()
        self.done,self.end=Event(),Event()
        self.stop=stop or Event()
        self.received=self.dropped=self.peak=0
        self.error=None
        self.status={}
        self.drop_reasons={}
        self.corrections=[]
        self.ba_seen=self.change_seen=0
        self.begin=0.
        self.review=None

    def ingest(self,frame):
        if self.stop.is_set():return False
        self.received+=1
        while True:
            try:
                self.frames.put(frame,timeout=0 if self.pace else .1)
                self.peak=max(self.peak,self.frames.qsize())
                return True
            except Full:
                if self.stop.is_set():return False
                if self.pace:
                    try:
                        lost=self.frames.get_nowait()
                        self.drop_reasons[lost.number]='tracker_queue'
                        self.dropped+=1
                    except Empty:pass

    def feed(self):
        try:
            if self.phone:self.phone(self.ingest,self.stop)
            else:replay(self.source,self.fps,self.ingest,self.stop,self.pace,self.limit)
        except Exception:
            self.error=traceback.format_exc()
        finally:
            self.end.set()

    def receive_trace(self,row,changes,events):
        self.corrections.extend(changes)
        if self.phone and self.phone.archive:
            self.phone.archive.trace(row,changes,events)

    def emit_trace(self,row=None):
        s=self.t.s
        changes=getattr(s,'corrections',())[self.change_seen:]
        events=s.bg.events[self.ba_seen:] if s.bg and self.phone else []
        self.ba_seen+=len(events)
        self.change_seen+=len(changes)
        if changes or self.phone:
            self.receive_trace(dict(row) if row is not None and self.phone else None,changes,events)

    def _map_status(self):
        s=self.t.s
        self.status.update(registered=self.t.registered,points=s.nx,
                           correction_pending=bool(s.correction.task or (s.bg and s.bg.pending)))
        if self.review:
            self.status['tracking_review']=self.review.update(self.t)
        if hasattr(self,'report'):self.report(self.status)

    def track(self):
        try:
            t=self.t
            while not self.stop.is_set():
                try:frame=self.frames.get(timeout=.03)
                except Empty:
                    if self.end.is_set():break
                    if t.s.correction.task is not None:
                        with self.dispatch:
                            updated=t.poll()
                        if updated:self.emit_trace()
                        if updated or t.s.correction.task is None:self._map_status()
                    continue
                self.waiting.set()
                with self.dispatch:
                    self.waiting.clear()
                    r=t.push(frame,bool(self.phone))
                self.emit_trace(r)
                i=len(t.rows)
                if i%64==0 or r['status'] in ('seed','retry'):
                    print(self.source,i,r['status'],len(t.s.reg),t.registered,
                        round(r['latency_ms'],1),r.get('error',''),flush=True)
                if i%3==1 or r['mapping']:
                    window=t.rows[-max(10,self.fps*2):]
                    elapsed=max(1.e-4,clock()-window[0]['_due'])
                    self.status=dict(received=self.received,dropped=self.dropped,
                         tracking=('init' if t.s.K is None else 'lost' if len(window)>=3 and
                                   all(z['status']=='lost' for z in window[-3:]) else 'ok'),
                         queue=self.frames.qsize(),tracked=i,
                         fps=(len(window)-1)/elapsed,tracking_fps=sum(a['status'] in ('seed','tracked') for a in window[1:])/elapsed,
                         p95_ms=float(np.percentile([a['latency_ms'] for a in window],95)),
                         latency_ms=r['latency_ms'],sfm_ms=r['sfm_ms'])
                    if self.phone and len(t.maps)>=self.cap:
                        self.status['map_limit']=True
                    self._map_status()
                if len(t.maps)>=self.cap:
                    if self.phone:
                        # The session is full. Drain it like an explicit stop
                        # so the complete JPEG archive can still run offline.
                        self.phone.end('map_limit')
                    else:
                        self.stop.set()
                    break
            with self.dispatch:t.finish()
            self.emit_trace()
            self._map_status()
        except Exception:
            self.error=traceback.format_exc()
            self.stop.set()
        finally:
            self.done.set()

