"""Optional independent tracking GPU. Only anonymous RAM and a private socketpair.

One producer writes every raw image and SIFT colour row exactly once. Immutable
bundles of poses, point associations and geometry use independent transfer slots.
A slot can be reused only after the receiver has copied it and acknowledged it.
No JPEG, database, model, camera file or disk path crosses the hot path.
"""
import os,sys,socket,mmap,subprocess,traceback,gc
from time import perf_counter as clock
from multiprocessing.connection import Connection
from types import SimpleNamespace as NS
from threading import Thread,Lock
from queue import Empty,Queue
from pathlib import Path
import numpy as np

class Bank:
    def __init__(self,cap,fd=None):
        own=fd is None
        if own:fd=os.memfd_create('instantmap')
        self.fd=fd
        specs=[
          ('raw',(cap,720,1280,3),'u1'),
          ('rgb',(cap,6144,3),'u1'),
          ('ids',(4,cap,6144),'i4'),
          ('xyz',(4,cap*6144,3),'f8')]
        n=sum(int(np.prod(shape))*np.dtype(dtype).itemsize for _,shape,dtype in specs)
        if own:os.ftruncate(fd,n)
        self.memory=mmap.mmap(fd,n)
        offset=0
        for key,shape,dtype in specs:
            view=np.ndarray(shape,dtype,self.memory,offset)
            setattr(self,key,view)
            offset+=view.nbytes
    def close(self):
        os.close(self.fd)
        # The mmap is owned by numpy base references until the last view dies.

class Standby:
    """Own at most one unused, synthetic-only SfM process. Never recycle a map."""
    def __init__(self,device,cap):
        self.device,self.cap=device,cap
        self.idle=None

    def prime(self):
        if self.idle and self.idle.proc.poll() is not None:self.close()
        if self.idle is None:self.idle=Worker(self.device,self.cap)

    def take(self,owner):
        if owner.cap>self.cap:raise ValueError('Standby capacity exceeded')
        self.prime()
        worker,self.idle=self.idle,None
        return worker

    def close(self):
        if self.idle:self.idle.close()
        self.idle=None

class Worker:
    def __init__(self,device,cap):
        self.born=clock()
        self.bank=bank=Bank(cap)
        a,b=socket.socketpair()
        self.link=Connection(a.detach())
        other=b.fileno()
        try:
            self.proc=subprocess.Popen([sys.executable,'-u','-B',__file__,str(other),str(bank.fd),str(cap)],
                env=dict(os.environ,CUDA_VISIBLE_DEVICES=str(device)),pass_fds=(other,bank.fd))
        except BaseException:
            self.bank.close()
            self.link.close()
            raise
        finally:b.close()
        self.stopped=False
        self.lock=Lock()

    def assign(self,owner):
        self.owner=owner
        self.link.send(dict(source=owner.source,fps=owner.fps,out=owner.out,cap=owner.cap,
            limit=owner.limit,pace=owner.pace,save=owner.save,mobile=bool(owner.phone)))

    def send(self,packet):
        # Serialize acknowledgements with variable-length camera messages.
        with self.lock:self.link.send(packet)

    def ready(self):
        if not self.link.poll(60):raise RuntimeError('Tracking GPU unavailable')
        kind,data=self.link.recv()
        if kind!='ready':raise RuntimeError(data)
        self.owner.tracker_warm=data-self.born

    def control(self):
        o=self.owner
        try:
            if o.phone:o.phone.armed.set()
            if getattr(o.phone,'replay_capture',None):
                for row,due,jpg,_ in o.phone.packets(o.stop):
                    if o.done.is_set():return
                    self.send(('jpg',(row['source_frame'],due,jpg)))
                self.send(('stop' if o.stop.is_set() else 'end',None))
                return
            while not o.stop.is_set() and not o.done.is_set():
                if not o.phone:
                    o.stop.wait(.05)
                    continue
                try:packet=o.phone.q.get(timeout=.05)
                except Empty:
                    if o.phone.finish.is_set() or clock()-o.phone.last>90:
                        o.phone.end('idle_timeout')
                        self.send(('end',None))
                        return
                    continue
                self.send(('jpg',packet))
            if not o.done.is_set():self.send(('stop',None))
        except Exception:
            if not (o.stop.is_set() or o.done.is_set()):
                o.error=traceback.format_exc()
                o.stop.set()
                try:self.send(('stop',None))
                except (OSError,EOFError):pass

    def listen(self):
        o,bank=self.owner,self.bank
        try:
            self.send(('start',o.begin))
            self.sender=Thread(target=self.control,daemon=True)
            self.sender.start()
            while True:
                kind,data=self.link.recv()
                if kind=='snapshot':
                    slot,s,n=data
                    s.xyz=bank.xyz[slot,:s.nx].copy()
                    s.ids=bank.ids[slot,:n].copy()
                    s.rgb=bank.rgb[:n]
                    s.host_images=bank.raw[:n]
                    self.send(('ack',slot))
                    o.pending.append(s)
                elif kind=='trace':o.receive_trace(*data)
                elif kind=='status':
                    o.status=data
                    if data.get('map_limit') and o.phone:o.phone.end('map_limit')
                elif kind=='end':o.end.set()
                elif kind=='done':
                    o.t=data
                    o.status['correction_pending']=False
                    o.drop_reasons.update(data.drop_reasons)
                    data.s.corrections=o.corrections
                    o.received,o.dropped,o.peak=data.received,data.dropped,data.peak
                    return
                elif kind=='error':raise RuntimeError(data)
        except Exception:o.error=traceback.format_exc()
        finally:o.end.set();o.done.set()

    def close(self):
        if self.stopped:return
        self.stopped=True
        if hasattr(self,'sender'):self.sender.join(2)
        self.link.close()
        try:self.proc.wait(8)
        except subprocess.TimeoutExpired:
            self.proc.terminate()
            self.proc.wait()
        self.bank.close()
        self.bank=None

class Publication:
    """Bound IPC backlog without blocking tracking on the GS owner's GIL.

    A snapshot is a complete map, including all intervening cameras. An
    unwritten revision can be coalesced. Raw image and color rows remain in
    the session bank. Never replace an unacknowledged slot or skip the tail.
    """
    def __init__(self,link,bank):
        self.link,self.bank=link,bank
        self.slots=Queue(maxsize=len(bank.ids))
        for i in range(len(bank.ids)):self.slots.put(i)
        self.deferred=self.revision=0

    def __call__(self,s,final=False):
        try:slot=self.slots.get(timeout=10 if final else 0)
        except Empty:
            if final:raise TimeoutError('Final camera snapshot not acknowledged')
            self.deferred+=1
            return
        n=len(s.C)
        self.bank.xyz[slot,:s.nx]=s.xyz
        self.bank.ids[slot,:n]=s.ids
        del s.rgb,s.xyz,s.ids
        self.link.send(('snapshot',(slot,s,n)))
        self.revision=s.revision

    def finish(self,session):
        if self.revision!=session.revision:
            from instantmap.sfm.online import snapshot
            self(snapshot(session,borrow=True),final=True)

def child(link,fd,cap):
    from ingest import Ingress,Phone
    import cv2
    from instantmap.sfm.online import Tracker
    bank=Bank(cap,fd)
    send=Publication(link,bank)
    def controls():
        try:
            while True:
                key,msg=link.recv()
                if key=='ack':send.slots.put_nowait(msg)
                elif key=='jpg':
                    phone.last=clock()
                    phone.q.put(msg,timeout=2)
                elif key=='end':phone.finish.set()
                elif key=='stop':
                    o.stop.set()  # Still accept acknowledgements through final publication.
        except (OSError,EOFError):o.stop.set()
    cv2.setRNGSeed(1)
    cv2.setNumThreads(2)
    t=Tracker(1280,720,5,bank.raw,send,cap,borrow_snapshot=True)
    try:
        t.s.rgb=bank.rgb
        t.warm()
        gc.collect()
        gc.set_threshold(8000,50,1000)
        ready=clock()
        try:args=link.recv()
        except EOFError:return
        if not 16<=args['cap']<=cap:raise ValueError('Invalid tracking capacity')
        phone=Phone() if args.pop('mobile') else None
        o=Ingress(phone=phone,**args)
        if phone:
            from tracking_review import TrackingReview
            o.review=TrackingReview()
        o.t=t
        t.stride=max(1,round(o.fps/5))
        link.send(('ready',ready))
        kind,o.begin=link.recv()
        assert kind=='start'
        Thread(target=controls,daemon=True).start()
        feeder=Thread(target=o.feed,daemon=True)
        feeder.start()
        o.report=lambda d:link.send(('status',d))
        o.receive_trace=lambda *d:link.send(('trace',d))
        o.track()
        if o.error:raise RuntimeError(o.error)
        send.finish(t.s)
        link.send(('end',None))
        s=t.s
        state=NS(w=s.w,h=s.h,revision=s.revision,opt=s.opt,reg=s.reg,K=s.K,prefix_events=s.prefix_events,
                 C=s.C[:len(s.names)],bg=NS(events=s.bg.events))
        result=NS(s=state,rows=t.rows,coalesced=send.deferred,sfm_finish_ms=t.sfm_finish_ms,registered=t.registered,tracked=t.tracked,
            received=o.received,dropped=o.dropped,peak=o.peak)
        result.maps=[r for r in result.rows if r['mapping']]
        result.drop_reasons=o.drop_reasons
        if phone:
            from recording import poses
            result.drop_reasons.update(phone.drop_reasons)
            result.camera_export=poses(t)
        link.send(('done',result))
        if o.save:t.save(o.out)
        o.stop.set()
        feeder.join()
    finally:
        t.s.close()
        bank.close()

if __name__=='__main__':
    c=Connection(int(sys.argv[1]))
    try:child(c,int(sys.argv[2]),int(sys.argv[3]))
    except Exception:
        msg=traceback.format_exc()
        print(msg,flush=True)
        try:c.send(('error',msg))
        except OSError:pass
        sys.exit(1)
