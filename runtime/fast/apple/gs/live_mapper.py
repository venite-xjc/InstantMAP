"""Apple storage and render calls for the original online mapper policy."""
from time import perf_counter
import numpy as np
from instantmap.instantgs.cadence import Cadence
from ..build.solve.live_policy import MapperPolicy, clean
from ..build.solve.guard import live_limit
from .engine import Engine
from .live import OnlineGS
from .live_targets import TargetSink


def confirmed(gs, state, key, rows):
    """Photometric support from two other cameras, using published frame IDs."""
    prev = [k for k in gs.train[-19:] if k!=key]
    if len(prev)<2 or not len(rows):
        return rows[:0]
    refs = np.asarray(prev)[-np.array([i for i in (1,2,4,7,11,16) if i<=len(prev)])]
    sink = gs.sink
    x = rows[:,:3]/sink.world_scale
    cams = state.C[refs]
    T = cams.astype('f')
    uvz = x@T[:,:9].reshape(-1,3,3).transpose(0,2,1)+T[:,None,9:]
    z = uvz[:,:,2]
    with np.errstate(invalid='ignore',divide='ignore'):
        u = (uvz[:,:,0]*sink.focal/z+sink.width*.5).astype('i8')
        v = (uvz[:,:,1]*sink.focal/z+sink.height*.5).astype('i8')
    ok = (z>1.e-5)&(u>=0)&(u<sink.width)&(v>=0)&(v<sink.height)
    ctr = -np.einsum('nji,nj->ni',cams[:,:9].reshape(-1,3,3),cams[:,9:])
    a = state.C[key]
    norm = np.linalg.norm(ctr+a[:9].reshape(3,3).T@a[9:],axis=1)
    ok &= norm.astype('f')[:,None]>.008*z
    slots = np.array([sink._slots[k] for k in refs])
    pixels = sink._target.transpose(0,2,3,1)[slots[:,None],v.clip(0,sink.height-1),u.clip(0,sink.width-1)]
    color = 255*(rows[:,11:14]*.28209479+.5)
    ok &= np.abs(pixels-color[None]).mean(-1)<27
    return rows[ok.sum(0)>=2]


class Mapper(MapperPolicy):
    def __init__(self,w,h,out,cap,budget,refresh,*,live_phone=False,holdout=None,host_rows=False):
        from .viewer import LiveRenderer
        self.sink = sink = TargetSink(w,h,cap)
        sink.reserve(host_rows=host_rows)
        self.cadence = sink.cadence = Cadence(not live_phone if holdout is None else holdout)
        self.gs = OnlineGS(sink,out/'gs')
        self.viewer = LiveRenderer(self.gs)
        self.coverage = self.start_time = self.last = self.job = None
        self.fill_count = self.version = self.remaining = 0
        self.budget,self.refresh = budget,refresh
        self.events,self.refreshes = [],[]
        self.peak = self.reserve_bytes = 0

    def warm(self):
        self.gs.warmup()

    def pixels(self, key):
        return self.gs.pixels(key)

    def score(self):
        gs = self.gs
        if not self.cadence.holdout:
            raise RuntimeError('A live all-view session has no held-out evaluation targets')
        ids = [i for i in self.sink.frame_ids if i%8==0]
        if not ids or not set(gs.per_cam).isdisjoint(ids):
            raise RuntimeError('Invalid holdout')
        values = [dict(frame=int(i),psnr=float(p),ssim=float(s))
                  for i in ids for p,s in [gs.score_view(i)]]
        return dict(views=len(ids),steps=gs.iter,gaussians=gs.g.n,per_view=values,
                    psnr=float(np.mean([r['psnr'] for r in values])),
                    ssim=float(np.mean([r['ssim'] for r in values])))

    def measure(self, ids, between=None):
        scores = []
        for j,i in enumerate(ids):
            pred = self.pixels(i)
            rgb = self.sink.camera(i).original_image
            scores.append(np.square(pred[:,::3,::3].astype('f')-rgb[:,::3,::3]).mean())
            if between and (j+1)%8==0:
                between()
        v = np.asarray(scores)
        self.gs.replay.observe(ids,np.sqrt(v))
        return 10*np.log10(255**2/np.maximum(1.e-6,v))

    def extend(self, s, key):
        gs,sink = self.gs,self.sink
        if key not in gs.train or not hasattr(s,'K') or gs.g.n>2_100_000:
            return 0
        ids = s.ids[key]
        p = s.xyz[ids[(ids>=0)&(ids<s.nx)]]
        if len(p)<12:
            return 0
        row = s.C[key]
        q = p@row[:9].reshape(3,3).T+row[9:]
        q = q[np.isfinite(q).all(1)&(q[:,2]>1.e-5)]
        if len(q)<12:
            return 0
        q[:,:2] = q[:,:2]/q[:,2:3]*sink.focal+[sink.width*.5-.5,sink.height*.5-.5]
        rgb = sink.camera(key).original_image
        out = gs.g.coverage(q,row,rgb,self.pixels(key),sink.focal,sink.world_scale,key)
        index = np.flatnonzero(out[:,14])
        if len(index)>3000:
            index = index[np.arange(3000)*len(index)//3000]
        rows = confirmed(gs,s,key,out[index,:14])
        if len(rows)<4:
            return 0
        params = np.zeros((len(rows),60),'f')
        params[:,:3] = rows[:,:3]
        params[:,3] = -2.19722458
        params[:,4:7] = rows[:,4:7]-.32
        params[:,8:15] = rows[:,7:14]
        gs.g.append(params)
        gs.added+=len(rows)
        gs.inserts+=1
        return len(rows)

    def seal(self, backup=None):
        """Discard moments and statistics before binding a render-only checkpoint."""
        gs = self.gs
        self.peak = max(self.peak,gs.g.metrics()['metal_peak_bytes'])
        rows = gs.g.read() if backup is None else backup
        gs.g.close()
        gs.g = Engine(rows)

    def freeze_preview(self):
        start = perf_counter()
        gs = self.gs
        if self.last is not None:
            clean(gs,self.last,final=True)
            live_limit(gs,self.last,final=True)
        self.seal()
        gs.last_train_rev = gs.revision
        self.guard = dict(steps=0,preview_only=True)
        self.final_s = perf_counter()-start

    def retire(self):
        if self.gs.g.train or not hasattr(self,'final_s'):
            raise RuntimeError('Cannot retire an active trainer')
        self.sink._cache.clear()
        self.sink._raw = self.sink._target = None
        self.last = None
        self.gs.prev_xyz = self.gs.prev_xyz.copy()

    def close(self):
        self.viewer.close()
        self.gs.close()
        self.sink.close()
