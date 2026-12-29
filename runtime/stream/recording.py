"""Private phone captures. Only the input and the SfM/mapper metadata are stored."""
from contextlib import contextmanager
from datetime import datetime, timezone
from os import getuid
from pathlib import Path
from queue import SimpleQueue
from threading import Thread, Lock, BoundedSemaphore
from time import time_ns
import csv
import dataclasses
import json
import logging
import math
import os
import re
import stat
import secrets
import shutil
import numpy as np

ROOT = Path(os.environ['INSTANTMAP_STATE']) / 'captures'
RESERVE = 256 * 1024**2


class CaptureError(RuntimeError):
    pass


def clean(value):
    if isinstance(value, np.ndarray):
        return clean(value.tolist())
    if isinstance(value, np.generic):
        return clean(value.item())
    if isinstance(value, float) and not math.isfinite(value):
        return None
    if isinstance(value, dict):
        return {str(k): clean(x) for k, x in value.items() if not str(k).startswith('_')}
    if isinstance(value, (list, tuple)):
        return [clean(x) for x in value]
    return value


def dump(value):
    return json.dumps(clean(value), ensure_ascii=False, allow_nan=False, separators=(',', ':'))


def write(path, body):
    tmp = path.with_suffix(path.suffix + '.part')
    with tmp.open('wb') as f:
        os.fchmod(f.fileno(),0o600)
        f.write(body)
    os.replace(tmp, path)


def write_table(path, rows):
    tmp = path.with_suffix('.csv.part')
    keys = dict.fromkeys(k for r in rows for k in r if not k.startswith('_'))
    with tmp.open('w', newline='') as f:
        writer = csv.DictWriter(f, keys, extrasaction='ignore')
        writer.writeheader()
        writer.writerows(clean(rows))
    os.replace(tmp, path)


def poses(tracker):
    """Small final camera export, deliberately excludes the live point map."""
    s=tracker.s
    n=len(s.names)
    c=s.C[:n]
    final=np.empty((n,3,4),dtype=c.dtype)
    final[:,:,:3]=c[:,:9].reshape(-1,3,3)
    final[:,:,3]=c[:,9:]
    result={'trajectory':dict(names=np.asarray(s.names,dtype=str),registered=tracker.first_at[:n]>=0,
        first=tracker.first[:n],first_at=tracker.first_at[:n],final=final,
        intrinsics=s.K if s.K is not None else np.empty(0),keys=np.asarray(s.keys,dtype=np.int32))}
    if tracker.live_poses:
        seq,revision,cameras=zip(*tracker.live_poses)
        a=np.asarray(cameras)
        p=np.empty((len(seq),3,4),dtype=a.dtype)
        p[:,:,:3]=a[:,:9].reshape(-1,3,3)
        p[:,:,3]=a[:,9:]
        result['tracking']=dict(seq=seq,revision=revision,poses=p)
    return result


def correction_stats(records):
    overall=bool(records and records[-1].get('mode')=='overall')
    return dict(correction_count=len(records),correction_overall=overall,
        correction_accepted=sum(bool(e.get('accepted')) for e in records if e.get('mode')!='overall'))


def correction_page(records,index,uid,run_id):
    """Bound each response to one coordinate set, preserving the event index."""
    count=len(records)
    if type(index) is not int or index < -1 or index>=count:
        raise ValueError('Unknown correction index')
    if index==-1:index=count-1
    summaries=[{k:v for k,v in e.items() if v is None or isinstance(v,(str,int,float,bool))}
               for e in records]
    return dict(type='corrections',id=uid,run_id=run_id,count=count,index=index,
                summaries=clean(summaries),event=clean(records[index]) if count else None)


_CAPTURE_ID=re.compile(r'[0-9]{8}T[0-9]{6}Z-[0-9a-f]{10}')
_FIELDS=('received','registered','mapped','correction_count','started_unix_ns')
_METRICS=('snapshot_frame','apply_frame','merged','repaired','cost_before','cost_after',
          'moved_rms_pct','moved_max_pct','worst_frame','cameras','worker_ms',
          'loop_before_px','loop_after_px')
_REASONS=('', 'no_improvement','invalid_geometry','invalid_calibration','invalid_rotation',
          'loop_not_aligned','stale','superseded','invalid_tail','insufficient_support','invalid_pose')


@contextmanager
def _directory(name,parent=None):
    # Pin directories while checking children. Never follow archive symlinks.
    fd=os.open(name,os.O_RDONLY|os.O_NOFOLLOW|os.O_DIRECTORY,dir_fd=parent)
    try:
        info=os.fstat(fd)
        if info.st_uid!=getuid() or info.st_mode & (0o022 if parent is None else 0o077):
            raise ValueError('Unsafe archive')
        yield fd
    finally:
        os.close(fd)


def _read_json(directory,name,limit,header_only=False):
    fd=os.open(name,os.O_RDONLY|os.O_NOFOLLOW|os.O_NONBLOCK,dir_fd=directory)
    with os.fdopen(fd,'rb') as f:
        info=os.fstat(fd)
        if (not stat.S_ISREG(info.st_mode) or info.st_uid!=getuid() or info.st_nlink!=1
                or info.st_mode & 0o022 or not 0<info.st_size<=limit):
            raise ValueError('Unsafe archive')
        if not header_only:
            return json.loads(f.read(info.st_size))


def _archive(directory,name,include_events):
    if not isinstance(name,str) or not _CAPTURE_ID.fullmatch(name):
        raise ValueError('Invalid archive ID')
    datetime.strptime(name[:16],'%Y%m%dT%H%M%SZ')
    with _directory(name,directory) as sub:
        meta=_read_json(sub,'capture.json',65536)
        # A tracker that exited before its final snapshot left no pose counts
        # in older archives. The independent JPEG writer can still be complete.
        if (isinstance(meta,dict) and 'registered' not in meta and 'mapped' not in meta
                and type(meta.get('saved_images')) is int and meta['saved_images']==meta.get('received')):
            meta.update(registered=0,mapped=0)
        if (not isinstance(meta,dict) or meta.get('format')!='instantnvs-phone-v1'
                or meta.get('capture_id')!=name or meta.get('state')!='saved'
                or meta.get('saved_images',meta.get('received'))!=meta.get('received')
                or any(type(meta.get(k)) is not int or meta[k]<0 for k in _FIELDS)):
            raise ValueError('Incomplete archive')
        events=_read_json(sub,'corrections.json',128*1024**2,header_only=not include_events)
        return dict(capture_id=name,state='saved',**{k:meta[k] for k in _FIELDS}),events


def archives(uid,root=None):
    entries=[]
    try:
        with _directory(ROOT if root is None else root) as directory:
            for name in os.listdir(directory):
                try:
                    entry,_=_archive(directory,name,False)
                    entries.append(entry)
                except (ValueError,OSError,RecursionError):
                    continue
    except FileNotFoundError:
        pass
    entries.sort(key=lambda e:e['started_unix_ns'],reverse=True)
    return dict(type='archives',id=uid,entries=entries[:50])


def _public_event(event,coordinates):
    # Never forward arbitrary archive contents, even from an authenticated viewer.
    if not isinstance(event,dict) or event.get('mode') not in ('global','loop','repair','final','overall'):
        raise ValueError('Bad correction')
    result=dict(mode=event['mode'],accepted=event.get('accepted') is True,
                reason=event.get('reason') if event.get('reason') in _REASONS else '')
    for key in _METRICS:
        value=event.get(key)
        if type(value) in (int,float) and math.isfinite(value):
            result[key]=value
    if coordinates:
        ids=event.get('frame_ids')
        if not isinstance(ids,list) or not ids or not all(type(i) is int and i>=0 for i in ids):
            raise ValueError('Bad frame IDs')
        result['frame_ids']=ids
        for key in ('before','after'):
            data=event.get(key)
            if (not isinstance(data,list) or len(data)!=len(ids) or
                    not all(isinstance(p,list) and len(p)==3 and
                            all(type(x) in (int,float) and math.isfinite(x) for x in p) for p in data)):
                raise ValueError('Bad camera centers')
            result[key]=data
    return result


def archive_page(capture_id,index,uid,root=None):
    with _directory(ROOT if root is None else root) as directory:
        entry,events=_archive(directory,capture_id,True)
    if not isinstance(events,list) or len(events)!=entry['correction_count']:
        raise ValueError('Incomplete archive')
    selected=len(events)-1 if index==-1 else index
    records=[_public_event(e,i==selected) for i,e in enumerate(events)]
    return dict(correction_page(records,index,uid,capture_id),capture_id=capture_id)


class Recording:
    """Serialize unmodified bytes on a private writer thread, independent of SfM."""
    def __init__(self, root=ROOT, *, supplement=False):
        self.supplement=supplement
        self.started_ns=time_ns()
        self.id=datetime.now(timezone.utc).strftime('%Y%m%dT%H%M%SZ-')+secrets.token_hex(5)
        self.path=Path(root)/self.id
        self.images=self.path/'images'
        self.saved=0
        self.received=0
        self.nbytes=0
        self.state='recording'
        self.error=''
        self.origin=None
        self.closed=False
        self.lock=Lock()
        self.q=SimpleQueue()
        self.slots=BoundedSemaphore(96)
        self.thread=Thread(target=self._writer,name='capture-writer',daemon=True)
        self.thread.start()

    def stats(self):
        return dict(capture_id=self.id,capture_state=self.state,capture_error=self.error,
                    saved_images=self.saved)

    def image(self, idx, payload, observed_ns, wall_ns, meta=None):
        with self.lock:
            if self.error or self.closed or self.state!='recording':
                raise CaptureError(self.error or '本次采集已结束')
            self.received+=1
            if not self.slots.acquire(blocking=False):
                self.error='原图写入队列已满，已暂停接收，请检查服务器存储'
                self.state='error'
                raise CaptureError(self.error)
            if self.origin is None:self.origin=observed_ns
            item=dict(source_frame=idx,name=f'{idx:08}.jpg',size=len(payload),
                      received_unix_ns=wall_ns,elapsed_ns=observed_ns-self.origin,
                      capture_ms=(meta or {}).get('capture_ms'),media_s=(meta or {}).get('media_s'))
            self.q.put(('image',(item,payload)))

    def trace(self,row,corrections,background):
        with self.lock:
            if not self.closed and self.thread.is_alive():
                self.q.put(('trace',(row,corrections,background)))

    def end(self):
        with self.lock:
            if self.state=='recording':self.state='finishing'

    def close(self,reason,tracker=None,events=None,drops=None,gs=None):
        with self.lock:
            if self.closed:return
            self.closed=True
            if not self.error:self.state='finishing'
            self.q.put(('end',(reason,tracker,events or [],drops or {},gs)))

    def wait(self,seconds=15):
        self.thread.join(seconds)
        return not self.thread.is_alive()

    def _writer(self):
        private=False
        try:
            root=self.path.parent
            root.mkdir(mode=0o700,exist_ok=True)
            st=root.lstat()
            if root.is_symlink() or st.st_uid!=getuid() or st.st_mode & 0o022:
                raise OSError('Unsafe capture directory')
            self.path.mkdir(mode=0o700)
            private=True
            self.images.mkdir(mode=0o700)
            initial=dict(capture_id=self.id,state='recording',started_unix_ns=self.started_ns,
                         format='instantnvs-phone-v1',stream_version=9,width=1280,height=720)
            if self.supplement:initial['role']='supplement'
            write(self.path/'capture.json',dump(initial).encode())
            entries,early,edits,ba=[],[],[],[]
            p=self.path
            with (p/'input.jsonl').open('x',buffering=1) as inputs, \
                 (p/'progress.jsonl').open('x',buffering=1) as progress, \
                 (p/'corrections.jsonl').open('x',buffering=1) as correction_log, \
                 (p/'background.jsonl').open('x',buffering=1) as ba_log:
                while True:
                    kind,data=self.q.get()
                    if kind=='end':break
                    if kind=='image':
                        item,payload=data
                        if self.saved%16==0 and shutil.disk_usage(p).free<RESERVE:
                            raise OSError('Insufficient recording space')
                        write(self.images/item['name'],payload)
                        inputs.write(dump(item)+'\n')
                        entries.append(item)
                        self.saved+=1
                        self.nbytes+=len(payload)
                        self.slots.release()
                    elif kind=='trace':
                        row,changes,events=data
                        if row is not None:
                            early.append(row)
                            progress.write(dump(row)+'\n')
                        for e in changes:correction_log.write(dump(e)+'\n')
                        for e in events:ba_log.write(dump(e)+'\n')
                        edits.extend(changes)
                        ba.extend(events)
            reason,t,events,drops,gs=data
            if gs is not None:write(p/"gs_timing.json",dump(gs).encode())
            rows=t.rows if t is not None else early
            by_input={r['source_frame']:r for r in rows}
            for e in entries:
                key=e['source_frame']
                r=by_input.get(key)
                if self.supplement:
                    e.update(dropped=0,status='offline_input')
                elif r is None:
                    e.update(dropped=1,reason=drops.get(key,'unprocessed'))
                else:
                    e.update(dropped=0,seq=r['seq'],mapping=r['mapping'],
                             frame=r.get('frame'),status=r['status'])
            write_table(p/'inputs.csv',entries)
            write_table(p/'frames.csv',rows)
            write_table(p/'events.csv',events)
            if t is not None:
                ba=t.s.bg.events
                arrays=t.camera_export if hasattr(t,'camera_export') else poses(t)
                for key,a in arrays.items():
                    tmp=p/(key+'.part.npz')
                    np.savez_compressed(tmp,**a)
                    os.replace(tmp,p/(key+'.npz'))
                initial.update(registered=t.registered,mapped=len(t.s.reg),
                               config=dataclasses.asdict(t.s.opt),sfm_finish_ms=t.sfm_finish_ms)
                if getattr(t.s,'prefix_events',None):
                    write(p/'prefix.json',dump(t.s.prefix_events).encode())
            elif not self.supplement:
                initial.update(registered=0,mapped=0)
            write(p/'corrections.json',dump(edits).encode())
            write(p/'background.json',dump(ba).encode())
            initial.update(state='error' if self.error else 'saved',reason=reason,
                capture_error=self.error,finished_unix_ns=time_ns(),received=self.received,
                saved_images=self.saved,
                bytes=self.nbytes,processed=len(rows),dropped=0 if self.supplement else len(entries)-len(rows),
                **correction_stats(edits))
            write(p/'capture.json',dump(initial).encode())
            self.state=initial['state']
        except Exception:
            logging.exception('Phone capture %s failed',self.id)
            self.error='手机存档写入失败，请检查服务器可用容量与权限'
            self.state='error'
            try:
                if private:
                    write(self.path/'failure.json',dump(dict(capture_id=self.id,
                          saved_images=self.saved,error=self.error)).encode())
            except OSError:pass

