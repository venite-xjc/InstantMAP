"""Private IPC to the single-card tracking context and live GS scheduling."""
import logging
from multiprocessing.connection import Connection
from pathlib import Path
from queue import Empty, Full
import socket
import subprocess
import sys
from time import perf_counter as clock

import cv2
import numpy as np
from lineage import sources
from recording import dump, write
from tracking_review import PickupReview


class TrackerLink:
    def __init__(self, phone):
        path=Path(__file__).with_name('pickup_pose.py')
        owner,child=socket.socketpair()
        self.link=Connection(owner.detach())
        with child:
            self.proc=subprocess.Popen([sys.executable,'-Bu',str(path),str(child.fileno()),
                                        str(phone.parent),str(phone.reference_frame)],
                pass_fds=(child.fileno(),),stdin=subprocess.DEVNULL,cwd=path.parent)
        try:
            self.wait(phone,30.)
            if self.link.recv()!='ready':
                raise RuntimeError('Tracker not ready')
        except BaseException:
            self.close()
            raise

    def wait(self,phone,timeout):
        deadline=clock()+timeout
        while not self.link.poll(.1):
            if phone.finish.is_set():raise InterruptedError()
            if clock()>deadline:raise TimeoutError('SIFT context timed out')

    def track(self,phone,jpeg):
        self.link.send_bytes(jpeg)
        self.wait(phone,8.)
        return self.link.recv()

    def close(self):
        try:
            if self.proc.poll() is None:
                try:self.link.send_bytes(b'')
                except (BrokenPipeError,OSError):pass
                try:self.proc.wait(timeout=1.5)
                except subprocess.TimeoutExpired:
                    self.proc.kill()
                    self.proc.wait()
        finally:self.link.close()


def process(phone,ref):
    """Keep the JPEG archive independent of pose or preview failure."""
    link=None
    log=[]
    review=PickupReview(phone.reference_frame)
    try:
        detector=cv2.ORB_create(nfeatures=1000)
        keys,desc=detector.detectAndCompute(ref,None)
        matcher=cv2.BFMatcher(cv2.NORM_HAMMING)
        try:
            link=TrackerLink(phone)
        except InterruptedError:return
        except Exception:
            logging.exception('Pickup tracking init failed')
            phone.tracking='failed'
        phone.armed.set()
        while not phone.finish.is_set():
            try:i,due,jpeg=phone.q.get(timeout=.05)
            except Empty:
                if clock()-phone.last>90:phone.end('idle_timeout')
                continue
            if not link:continue
            try:
                result=link.track(phone,jpeg)
                if not result:continue
                phone.tracking_review=review.observe(phone.base+i,result)
                phone.sfm_ms=result['ms']
                if i%2==0 and desc is not None:
                    phone.inliers=0
                    mono=cv2.imdecode(np.frombuffer(jpeg,np.uint8),cv2.IMREAD_REDUCED_GRAYSCALE_2|cv2.IMREAD_IGNORE_ORIENTATION)
                    pts,features=detector.detectAndCompute(mono,None)
                    if features is not None and len(features)>1:
                        matches=[a for a,b in matcher.knnMatch(desc,features,k=2) if a.distance<.76*b.distance]
                        if len(matches)>=8:
                            a=np.float32([keys[m.queryIdx].pt for m in matches])
                            b=np.float32([pts[m.trainIdx].pt for m in matches])
                            _,mask=cv2.findHomography(a,b,cv2.RANSAC,3.,maxIters=300)
                            phone.inliers=int(mask.sum()) if mask is not None else 0
                record=dict(frame=phone.base+i,inliers=result['inliers'],sfm_ms=result['ms'])
                log.append(record)
                if 'pose' not in result:
                    phone.tracking='lost'
                    continue
                record.update(w2c=result['pose'].tolist(),anchors=result['anchored'],grid=result['grid'],
                              new_points=len(result['xyz']),median_px=result['median_px'])
                phone.tracking='ok'
                item=(phone.base+i,jpeg,result,due)
                try:phone.located.put_nowait(item)
                except Full:
                    try:phone.located.get_nowait()
                    except Empty:pass
                    phone.located.put_nowait(item)
            except InterruptedError:break
            except Exception:
                logging.exception('Pickup tracking stopped, still archiving inputs')
                link.close()
                link=None
                phone.tracking='failed'
    finally:
        phone.armed.set()
        if link:link.close()
        if phone.archive.path.exists():write(phone.archive.path/'live_poses.json',dump(log).encode())


class Preview:
    """Use a copy of the offline PLY. Never train a viewer owned by OfflinePass."""
    def __init__(self,p):
        self.id=p.archive.id
        self.sampling=p.sampling
        self.excluded=p.excluded
        self.gs=None
        self.limit=p.limit
        self.base=p.base
        self.received=self.points=self.count=self.steps=0
        self.gs_ms=self.sfm_ms=self.latency=0.
        self.tracking='init'
        self.review=None
        self.retired=False
        self.active=False
        self.available=False
        self.history=[]
        self.start=clock()
        try:
            from pickup_gs import PickupGS
            _,images=sources(p.parent)
            self.gs=PickupGS(p.parent,images,p.reference_frame)
        except Exception:
            logging.exception('Could not start live GS')
            self.tracking='failed'

    def update(self,p):
        self.received=p.incoming
        self.sfm_ms=p.sfm_ms
        self.review=getattr(p,'tracking_review',None)
        if p.tracking=='failed':
            self.review=dict(self.review or {},state='failed',last_good=p.reference_frame)
        if not self.gs:return
        self.tracking=p.tracking
        try:
            # Drain one frame at a time, leaving a render opportunity between slices.
            if not p.finish.is_set() or not p.located.empty():
                try:
                    frame,jpeg,r,due=p.located.get_nowait()
                except Empty:pass
                else:
                    from capture import jpg
                    img=jpg(jpeg)
                    self.gs.push(frame,img,r['pose'],r['xyz'],r['rgb'])
                    self.points+=len(r['xyz'])
                    self.count+=1
                    self.latency=(clock()-due)*1000
                    self.history.append(dict(frame=frame,elapsed_s=clock()-self.start,
                                             lag_ms=self.latency,sfm_ms=r['ms'],steps=self.gs.steps))
                if self.count:
                    self.active=bool(self.gs.tick())
                    if not p.finish.is_set():
                        self.gs.sample(self.sampling)
                    self.steps=self.gs.steps
                    self.gs_ms=self.gs.gs_ms
                    self.available=self.steps>0
        except Exception:
            logging.exception('Live GS failed, still archiving inputs')
            self.tracking='failed'
            self.available=self.active=False
            self.close()

    def finish(self,p):
        if self.retired:return
        self.retired=True
        self.excluded=p.excluded
        self.active=False
        if self.gs:
            import torch
            self.gs.retire()
            torch.cuda.empty_cache()
        data=self.stats()
        print('pickup preview',data,flush=True)
        if p.archive.path.exists():
            try:write(p.archive.path/'preview.json',dump(dict(data,frames=self.history)).encode())
            except OSError:logging.exception('Failed to store preview timing')

    def stats(self):
        return dict(pickup_available=self.available,pickup_id=self.id,pickup_registered=self.count,
                    pickup_points=self.points,pickup_steps=self.steps,pickup_tracking=self.tracking,
                    pickup_review=self.review,
                    pickup_gs_ms=self.gs_ms,pickup_sfm_ms=self.sfm_ms)

    def info(self):
        data=self.gs.viewer.info()
        data.pop('directions',None)
        data.update(state='ready' if self.retired else 'live',gs_training=self.active,
                    registered=data['cameras'],received=self.base+self.received,points=self.points,
                    gs_ms=self.gs_ms,sfm_ms=self.sfm_ms,tracking=self.tracking,latency_ms=self.latency,
                    message='在线补拍预览' if self.retired else '正在补拍建图',
                    dropped=max(0,self.received-self.count),queue=0)
        return data

    def close(self):
        self.available=self.active=False
        if self.gs:
            gs,self.gs=self.gs,None
            gs.close()
