"""Train an isolated copy of the offline model while localizing extra images."""
from collections import deque
from pathlib import Path
from concurrent.futures import ThreadPoolExecutor
import cv2
import numpy as np

from ..build.solve.live_policy import PickupPolicy, _anchors, _MixedViews
from .viewer import ArchiveRenderer
from .engine import Engine
from .scene import morton
from .live import OnlineGS
from .live_mapper import Mapper
from .live_targets import TargetSink


class PickupTrainer(OnlineGS):
    def draw(self, step, pair):
        views, targets = self.sink.batch(pair)
        self.g.run(views,self.sink.width,self.sink.height,self.sink.focal,degree=3,
                   step=step,extent=self.extent,targets=targets)


class PickupGS(PickupPolicy):
    def __init__(self, parent: Path, images: list[Path], reference_frame: int):
        self.steps = self.count = self.added = self._goal = 0
        self.gs_ms = 0.
        self._start = len(images)
        self._capacity = 4096-self._start
        if self._capacity<=0:
            raise ValueError('No remaining camera slots')
        self.viewer = ArchiveRenderer.from_run(parent)
        self._trainer = None
        try:
            scene = self.viewer.gs
            table = scene.sink
            if table.world_scale!=1.:
                raise ValueError('Expected a full offline Gaussian export')
            keys = table.frame_ids
            anchors = _anchors(keys, reference_frame)
            self.target_frames = dict(enumerate(anchors))
            self._old = len(anchors)
            self._recent = deque(maxlen=min(160,self._capacity))
            size = self._old+self._recent.maxlen
            with np.load(parent/'trajectory.npz',allow_pickle=False) as d:
                self._K = d['intrinsics'].copy()
            self._poses = np.empty((size,3,4),np.float64)
            self._poses[:self._old] = table._last[[table._slots[i] for i in anchors]]
            poses = np.empty((len(keys)+self._capacity,3,4),np.float64)
            poses[:len(keys)] = table._last
            table._last = poses
            sink = self.sink = TargetSink(table.width,table.height,size,world_scale=1.)
            sink.reserve(fixed_lens=True)
            self._trainer = gs = PickupTrainer(sink,parent)
            gs.extent = float(scene.extent)
            gs.replay = _MixedViews(self._old)
            gs.next_projection = float('inf')
            gs.degree = 3
            source = self.viewer.engine.gaussian_parameters
            rows = source[morton(source[:,:3])]
            del source
            self.viewer.engine.close()
            gs.g = self.viewer.engine = scene.g = Engine(rows,train=True,online=True)
            del rows
            gs.g.start_pickup()
            def read(k):
                bgr = cv2.imread(str(images[k]),cv2.IMREAD_COLOR|cv2.IMREAD_IGNORE_ORIENTATION)
                if bgr is None or bgr.shape!=(sink.height,sink.width,3):
                    raise ValueError('Invalid anchor image')
                return bgr
            with ThreadPoolExecutor(6) as pool:
                for i,bgr in enumerate(pool.map(read,anchors)):
                    sink.ingest(i,bgr)
            sink.publish(range(self._old),self._poses[:self._old],self._K)
        except Exception:
            self.close()
            raise

    @property
    def gs(self):
        return self._trainer

    def pixels(self, key):
        return self._trainer.pixels(key)

    def extend(self, sample, key):
        return Mapper.extend(self,sample,key)

    def append_patch(self, rows):
        g = np.zeros((len(rows),60),'f')
        g[:,:7] = rows[:,:7]
        g[:,8:15] = rows[:,7:14]
        self._trainer.g.append(g)

    def retire(self):
        gs,self._trainer = self._trainer,None
        if gs is None:
            return
        gs.sink.close()
        if gs.g is not None and gs.g.handle:
            model = gs.g.read()
            gs.g.close()
            self.viewer.engine = self.viewer.gs.g = Engine(model)

    def close(self):
        if self._trainer is not None:
            self._trainer.sink.close()
            self._trainer = None
        self.viewer.close()
