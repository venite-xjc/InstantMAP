"""Bounded, single-writer background global BA for Stream-v2."""
import ctypes as ct
from instantmap.sfm.online import repair
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass
from functools import lru_cache
from pathlib import Path
from threading import Lock
from time import perf_counter as clock

import numpy as np


# The independent DSO has its own nonblocking CUDA stream and cuSOLVER
# handle. Only the background workers share this guard, never local BA.
_guard = Lock()
_device = None


@lru_cache(maxsize=1)
def _libraries():
    root = Path(__file__).parent
    ba = ct.CDLL(str(root / '_globalba.so'))
    pack = ct.CDLL(str(root.parent / '_stream_map.so')).pack
    I, P = ct.c_int, ct.c_void_p
    pack.argtypes = [I] * 4 + [P] * 7
    ba.async_optimize.argtypes = [I]*3 + [P]*6 + [I,ct.c_double,P,I,I]
    ba.async_warm_on.argtypes = [I]
    reject = ct.CDLL(str(root.parent / '_stream_map.so')).filter_tracks
    reject.argtypes = [I]*3 + [P]*6 + [ct.c_double]
    return ba, pack, reject


def _warm(device):
    global _device
    with _guard:
        if device < 0 or _device not in (None,device):
            raise RuntimeError('Use one visible CUDA device per process')
        if _libraries()[0].async_warm_on(device):
            raise RuntimeError('Failed to initialize the background BA stream')
        _device = device


def worker_pool(name):
    """Bind a single solver worker to the owner's visible CUDA device."""
    device = _libraries()[0].async_device_id()
    return ThreadPoolExecutor(1, thread_name_prefix=name, initializer=_warm, initargs=(device,))


@dataclass
class _Snapshot:
    mode: str
    frame: int
    frames: np.ndarray
    C: np.ndarray
    K: np.ndarray
    xyz: np.ndarray
    ids: np.ndarray
    xy: np.ndarray
    steps: int
    fix_K: bool
    scale: float
    event: dict
    links: tuple=()


def _run(s):
    start = clock()
    ba, pack, reject = _libraries()
    ev = s.event
    stride = s.ids.shape[1]
    nc, nx = len(s.frames), len(s.xyz)
    cap = nc*stride
    pts = np.empty(nx, np.int32)
    offsets = np.empty(nx+1, np.int32)
    ids = np.empty((cap,2), np.int32)
    uv = np.empty((cap,2), np.float64)
    if hasattr(s,'pairs'):repair.prepare(s)
    ev['filtered']=reject(nc,stride,nx,*(a.ctypes.data for a in
            (s.frames,s.ids,s.xy,s.C,s.K,s.xyz)), 6. if s.mode=='final' else 20.)
    # Prefer multiview tracks for the last pass, provided every camera
    # still has enough support. Do not mutate the live feature table.
    if s.mode=='final':
        count=np.bincount(s.ids.ravel()+1,minlength=nx+1)
        strong=count>=3
        strong[0]=False
        keep=strong[s.ids+1]
        if np.min(keep.sum(axis=1)[s.frames])>=48:
            ev['short_tracks']=int(np.sum(count[1:]==2))
            s.ids[~keep]=-1
    # Explicit closure edges are independent of the current estimate.
    for i,j,p in s.links:s.ids[i,j]=p
    n = pack(nc, stride, nx, 1, *(a.ctypes.data for a in
              (s.frames,s.ids,s.xy,pts,ids,offsets,uv)))
    if not 3 <= n <= nx or not 10 <= offsets[n] <= cap:
        raise ValueError('Malformed track map or insufficient support for BA')
    nz = int(offsets[n])
    X = s.xyz[pts[:n]]
    K0 = s.K.copy()
    def link_residual():
        errors=[]
        for i,j,p in s.links:
            c=s.C[np.searchsorted(s.frames,i)]
            x=s.xyz[p]@c[:9].reshape(3,3).T+c[9:]
            uv=x[:,:2]/np.maximum(1.e-8,x[:,2:])
            pixel=uv*(s.K[0]*(1+s.K[3]*np.sum(uv**2,axis=1,keepdims=True)))+s.K[1:3]
            e=np.linalg.norm(pixel-s.xy[i,j],axis=1)
            e[x[:,2]<=0]=1.e6
            errors.extend(e)
        return np.asarray(errors)
    if s.links:
        e0=link_residual()
        ev.update(loop_before_px=float(np.median(e0)),loop_tested=len(e0))
    anchor = s.C[0].copy()
    stats = np.zeros(4)
    packed = clock()
    with _guard:
        rc = ba.async_optimize(nc,n,nz,*(a.ctypes.data for a in
                  (s.C,s.K,X,ids,offsets,uv)),s.steps,s.scale,stats.ctypes.data,1,int(s.fix_K))
    solved = clock()
    if rc:
        raise RuntimeError(f'Background BA CUDA error {rc}')
    ev.update(points=n, observations=nz, pack_ms=(packed-start)*1000,
              solve_ms=(solved-packed)*1000, steps=int(stats[2]), successful_steps=int(stats[3]))
    reason = ''
    if not np.isfinite(stats).all() or stats[1] >= stats[0] or not stats[3]:
        reason = 'no_improvement'
    elif not np.array_equal(s.C[0],anchor) or not np.isfinite(s.C).all() or not np.isfinite(X).all():
        reason = 'invalid_geometry'
    elif not (abs(s.K[0]/K0[0]-1)<.15 and abs(s.K[3])<.35 and
              np.array_equal(s.K[1:3],K0[1:3]) and (not s.fix_K or np.array_equal(s.K,K0))):
        reason = 'invalid_calibration'
    else:
        R = s.C[:,:9].reshape(-1,3,3)
        if np.max(abs(R @ R.transpose(0,2,1)-np.eye(3))) > 1e-5 or np.any(np.linalg.det(R)<=0):
            reason = 'invalid_rotation'
        else:
            s.xyz[pts[:n]] = X
    if s.links and not reason:
        e1=link_residual()
        med=float(np.median(e1))
        ev.update(loop_after_px=med,loop_fraction=float(np.mean(e1<5)))
        if not np.isfinite(med) or med>max(4.,.8*ev['loop_before_px']) or med>12.:
            reason='loop_not_aligned'
    if np.isfinite(stats[:2]).all():
        ev.update(cost_before=float(stats[0]), cost_after=float(stats[1]))
    # Observations are no longer needed. Release the largest snapshots before
    # the foreground sees the result. No live Session object enters this thread.
    s.ids = s.xy = None
    ev.update(reason=reason, worker_ms=(clock()-start)*1000)
    return s


def _centers(c):
    return -np.einsum('nji,nj->ni',c[:,:9].reshape(-1,3,3), c[:,9:])


def _tail(before, after, C, X):
    # Preserve the new observations in the last overlapping camera's frame.
    # Fit a robust scale using recent camera baselines. An SE(3) fallback
    # handles nearly pure rotation and inconclusive scale estimates.
    Q = after[-1,:9].reshape(3,3).T @ before[-1,:9].reshape(3,3)
    u, v = _centers(before[-8:]), _centers(after[-8:])
    a = np.linalg.norm(u[:-1]-u[-1],axis=1)
    b = np.linalg.norm(v[:-1]-v[-1],axis=1)
    ok = (a>1e-9) & (b>1e-9)
    scale = float(np.median(b[ok]/a[ok])) if ok.sum()>=3 else 1.
    if not .75 <= scale <= 1.333:
        scale = 1.
    d = v[-1] - scale*(Q @ u[-1])
    R = C[:,:9].reshape(-1,3,3) @ Q.T
    C[:,:9] = R.reshape(-1,9)
    C[:,9:] = scale*C[:,9:] - R@d
    return C, scale*(X@Q.T)+d, scale


class BackgroundBA:
    """Call submit/poll/close from the same owner thread as Session.push."""

    def __init__(self):
        self._pool = ThreadPoolExecutor(1,thread_name_prefix='stream-global-ba')
        self._task = None
        self.events = []
        self.skipped = 0
        self._pool.submit(_warm,_libraries()[0].async_device_id()).result()

    @property
    def pending(self):
        return self._task is not None

    def submit(self,s,mode,steps,fixK,row,scale=1.5,links=()):
        if self.pending:
            self.skipped += 1
            row['bg_busy'] = mode
            return False
        if mode not in ('global','loop','final') or int(steps)<=0 or not scale>0:
            raise ValueError('Invalid background BA settings')
        started = clock()
        frames = np.asarray(s.reg,dtype=np.int32)
        frame = int(frames[-1])
        # Pixel coordinates are immutable once a frame is extracted. Restrict
        # the view to past rows. Mutable associations/poses/points are copied.
        xy = s.xy[:frame+1].view()
        xy.flags.writeable = False
        snap = _Snapshot(mode,frame,frames,s.C[frames],s.K.copy(),s.xyz[:s.nx].copy(),
                         s.ids[:frame+1].copy(),xy,int(steps),bool(fixK),float(scale),
                         dict(mode=mode,snapshot_frame=frame,cameras=len(frames),
                              snapshot_points=int(s.nx)),tuple(links))
        if (frames.ndim != 1 or not 2 <= len(frames) <= 4096 or frames[0]<0 or
            np.any(np.diff(frames)<=0) or snap.C.shape!=(len(frames),12) or
            snap.K.shape!=(4,) or snap.xyz.shape!=(s.nx,3) or
            xy.shape!=(*snap.ids.shape,2) or snap.ids.shape[0]!=frame+1 or
            snap.ids.dtype!=np.int32 or not snap.ids.flags.c_contiguous or
            any(a.dtype!=np.float64 or not a.flags.c_contiguous for a in
                (snap.C,snap.K,snap.xyz,xy))):
            raise ValueError('Unexpected snapshot dimensions, IDs or layout')
        if hasattr(s,'joins'):
            snap.pairs=np.ascontiguousarray(np.concatenate(s.joins),np.int32) if s.joins else np.empty((0,2),np.int32)
        self._task = self._pool.submit(_run,snap)
        self._submit_ms = (clock()-started)*1000
        row.update(bg_submitted=mode,bg_snapshot=frame)
        return True

    def poll(self,s,row,wait=False):
        if not self.pending or (not wait and not self._task.done()):
            return False
        result = self._task.result()
        start = clock()
        self._task = None
        ev, f, nx = result.event, result.frames, len(result.xyz)
        tail = np.asarray(s.reg[len(f):],dtype=np.int32)
        applied = len(s.names)
        ev.update(apply_frame=applied,lag_frames=applied-result.frame,
                  tail_frames=len(tail),submit_ms=self._submit_ms)
        if not ev['reason']:
            if (nx>s.nx or not np.array_equal(s.reg[:len(f)],f)
                    or not np.array_equal(s.C[f[0]],result.C[0])):
                ev['reason'] = 'superseded'
            elif len(tail)>2*int(s.opt.window):
                ev['reason'] = 'stale'
            elif len(tail) or s.nx > nx:
                cams,xyz,scale = _tail(s.C[f],result.C,s.C[tail],s.xyz[nx:s.nx])
                ev['tail_scale'] = scale
                if not np.isfinite(cams).all() or not np.isfinite(xyz).all():
                    ev['reason'] = 'invalid_tail'
                else:
                    s.C[tail], s.xyz[nx:s.nx] = cams,xyz
            if not ev['reason']:
                # Single writer. Readers see the updated table only on the next
                # publish. Feature IDs and newly added observations are retained.
                s.C[f] = result.C
                s.K = result.K
                s.xyz[:nx] = result.xyz
                repair.commit(s,result)
        ev.update(accepted=not ev['reason'],apply_ms=(clock()-start)*1000)
        self.events.append(ev)
        row.update(bg_mode=ev['mode'],bg_origin=int(result.frame),
                   bg_lag=ev['lag_frames'],bg_tail=len(tail),bg_ok=int(ev['accepted']),
                   bg_reason=ev['reason'],bg_worker_ms=ev['worker_ms'],
                   bg_pack_ms=ev['pack_ms'],bg_solve_ms=ev['solve_ms'])
        return ev['accepted']

    def close(self):
        self._pool.shutdown(wait=True)
        if self.pending:
            self._task.result()
            self._task = None
