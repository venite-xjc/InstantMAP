"""Live pickup preview in the coordinate system of an immutable offline export.

All methods run on the viewer's CUDA owner thread. The public renderer retains
every camera ID. The optimizer has a compact, bounded table of training images.
"""
from collections import deque
from pathlib import Path
from time import perf_counter
from types import SimpleNamespace

import numpy as np
import torch

from arguments import check_arguments
from arguments.schedule import training_schedule
from gssink import CameraSink
from onlinegs import OnlineGS, _gs_append
from onlinegs.coverage import extend
from resume_gs import _targets
from shared_rgb import rectify
from viewer import Renderer


def _anchors(keys, reference):
    """Cover the old path, with the reference neighborhood last for overlap tests."""
    index = keys.index(reference)
    near = sorted(range(len(keys)), key=lambda i: abs(i-index))[:8]
    wide = np.linspace(0, len(keys)-1, min(len(keys), 24)).round().astype(int)
    return [keys[i] for i in wide if i not in near] + [keys[i] for i in reversed(near)]


class _MixedViews:
    finishing = False

    def __init__(self, old):
        self.old = old

    def batches(self, train, count, iteration, idle):
        new = train[self.old:]
        for i in range(count):
            step = iteration+i
            if i == 0 or step % 4 == 0:
                key = new[-1]
            elif step % 2:
                key = new[-1-(step//2) % min(8, len(new))]
            else:
                key = new[(step//4) % len(new)]
            yield key, train[step % self.old]

    def submitted(self, _):
        # Sampling is keyed by actual optimizer iteration when a slice ends early.
        pass


class PickupGS:
    @torch.no_grad()
    def __init__(self, parent: Path, images: list[Path], reference_frame: int):
        self.steps = self.count = self.added = self._goal = 0
        self.gs_ms = 0.
        self._start = len(images)
        self._capacity = 4096-self._start
        if self._capacity <= 0:
            raise ValueError('No remaining camera slots')
        self.viewer = Renderer.from_run(parent)
        self._trainer = None
        try:
            scene = self.viewer.gs
            table = scene.sink
            if table.world_scale != 1. or scene.g.active_sh_degree != 3:
                raise ValueError('Expected a full offline Gaussian export')
            keys = table.frame_ids
            anchors = _anchors(keys, reference_frame)
            self.target_frames = dict(enumerate(anchors))
            self._old = len(anchors)
            self._recent = deque(maxlen=min(160, self._capacity))
            size = self._old + self._recent.maxlen
            with np.load(Path(parent)/'trajectory.npz', allow_pickle=False) as d:
                self._K = d['intrinsics'].copy()
            self._poses = np.empty((size, 3, 4), np.float64)
            self._poses[:self._old] = table._last[[table._slots[i] for i in anchors]]
            # Render poses are never recycled, even when a training image expires.
            poses = np.empty((len(keys)+self._capacity, 3, 4), np.float64)
            poses[:len(keys)] = table._last
            table._last = poses
            sink = CameraSink(table.width, table.height, size, world_scale=1.)
            self._trainer = gs = OnlineGS(sink, parent)
            gs.g, gs.extent = scene.g, float(scene.extent)
            gs.replay = _MixedViews(self._old)
            # Retain the full SH degree and the original topology. The only
            # additions are triangulated points and verified residual patches.
            opt = gs.opt
            opt.no_sample_bbox_faces = True
            opt.densify_until_iter = 0
            opt.prune_iterations = []
            opt.optimizer_prune_fraction = 0.
            opt.position_lr_init = opt.position_lr_final = 1.5e-5
            opt.scaling_lr_init = opt.scaling_lr_final = .008
            opt.rotation_lr_init = opt.rotation_lr_final = .001
            opt.feature_lr, opt.feature_rest_lr, opt.opacity_lr = .001, .00005, .018
            check_arguments([opt])
            gs.schedule = training_schedule(opt)._replace(sh_degrees={1: 3})
            gs.plan = gs.schedule.compile(opt, gs.extent)
            gs.next_projection = float('inf')
            gs.g.spatial_lr_scale = gs.extent
            gs.g.setup_training(opt, gs.schedule, scene.prev_xyz, len(gs.g.get_xyz)+65536)
            old = _targets(sink, images, anchors, self._poses[:self._old], self._K)
            # At 1280 x 720 this bank is at most 507 MiB. Only rectified RGB is kept.
            sink._target = torch.empty((size, 3, sink.height, sink.width),
                                       dtype=torch.uint8, device=sink.device)
            for i, cam in enumerate(old):
                sink._target[i].copy_(cam.original_image)
                sink._cache[i] = sink.bind_target(i, sink._target, i, sink.calib_revision)
            torch.cuda.current_stream(sink.device).synchronize()
        except Exception:
            self.close()
            raise

    def _insert(self, key, xyz, rgb):
        """Seed measured geometry with a small depth-dependent projected footprint."""
        gs = self._trainer
        sink = gs.sink
        room = 2_100_000-len(gs.g.get_xyz)
        if len(xyz) < 4:
            return
        pose = self._poses[key]
        q = xyz @ pose[:, :3].T + pose[:, 3]
        depth = q[:, 2]
        valid = (np.isfinite(q).all(1) & (depth > .2)
                 & (np.abs(q[:, 0])*sink.focal < .5*sink.width*depth)
                 & (np.abs(q[:, 1])*sink.focal < .5*sink.height*depth))
        ids = np.flatnonzero(valid)
        if len(ids) < 4:
            return
        # Above the soft density budget still admit a few measured points to
        # cover newly explored space. Pause residual interpolation in this case.
        limit = max(96, min(1024, room))
        if len(ids) > limit:
            ids = ids[np.linspace(0, len(ids)-1, limit, dtype=int)]
        points = xyz[ids]
        # Use the v9 depth and photometric checks for residuals between tracks.
        if self.count % 3 == 0 and room >= 4096 and len(points) >= 12:
            poses = self._poses[:len(gs.train)]
            sample = SimpleNamespace(K=self._K, ids={key: np.arange(len(points))},
                                     xyz=points, nx=len(points),
                                     C=np.column_stack((poses[:, :, :3].reshape(-1, 9),
                                                        poses[:, :, 3])))
            self.added += extend(gs, sample, key)
        rows = np.zeros((len(points), 14), np.float32)
        rows[:, :3] = points
        rows[:, 3] = -2.19722458
        rows[:, 4:7] = np.log(depth[ids, None]*(4./sink.focal))
        rows[:, 7] = 1.
        rows[:, 11:14] = (rgb[ids].astype(np.float32)/255.-.5)*3.54490770
        _gs_append.patch(gs.g.training_storage, torch.as_tensor(rows, device=sink.device))
        self.added += len(points)

    @torch.no_grad()
    def push(self, frame: int, bgr: np.ndarray, pose: np.ndarray, xyz: np.ndarray, rgb: np.ndarray):
        """Publish one registered image, preserving gaps in the archive numbering."""
        gs = self._trainer
        if gs is None:
            return  # A late localization after Stop cannot modify a retired preview.
        table, sink = self.viewer.gs.sink, gs.sink
        if (frame in table._slots or not self._start <= frame < 4096
                or self.count >= self._capacity):
            raise ValueError('Duplicate pickup camera or exhausted capacity')
        if (pose.shape != (3, 4) or not np.isfinite(pose).all()
                or bgr.dtype != np.uint8 or bgr.shape != (sink.height, sink.width, 3)
                or xyz.shape != (len(xyz), 3) or rgb.shape != xyz.shape or rgb.dtype != np.uint8):
            raise ValueError('Invalid pickup pose, image or sparse cloud')
        raw = torch.as_tensor(np.ascontiguousarray(bgr)[None], device=sink.device)
        target, _ = rectify(raw, self._K, 1)
        key = self._old + self.count % self._recent.maxlen
        self._recent.append(key)
        # Optimizer keys wrap around while public camera IDs never do.
        self.target_frames.pop(key, None)
        self.target_frames[key] = frame
        self._poses[key] = pose
        sink._target[key].copy_(target[0])
        n = self._old + len(self._recent)
        sink.publish(range(n), self._poses[:n], self._K)
        sink._cache[key] = sink.bind_target(key, sink._target, key, sink.calib_revision)
        gs.train = list(range(self._old)) + list(self._recent)
        self._insert(key, xyz, rgb)
        if len(xyz):
            scene=self.viewer.gs
            if scene.sparse_rgb is not None:scene.sparse_rgb=np.concatenate([scene.sparse_rgb,rgb])
            scene.prev_xyz=np.concatenate([scene.prev_xyz,xyz])
        slot = len(table.frame_ids)
        table._last[slot] = pose
        table._slots[frame] = slot
        table.frame_ids += (int(frame),)
        table.revision += 1
        self.count += 1
        # A stalled phone cannot keep optimizing one frame indefinitely.
        self._goal = min(self.steps+96, self._goal+32)

    @torch.no_grad()
    def tick(self):
        """Run one short optimizer slice between requests on the owner thread."""
        gs = self._trainer
        if gs is None or self.steps >= self._goal:
            return 0
        start = perf_counter()
        done = gs.step(20.)
        self.steps += done
        self.viewer.gs.iter += done
        self.gs_ms = (perf_counter()-start)*1000
        return done

    def sample(self, history):
        history.sample(self._trainer, self.target_frames)

    @torch.no_grad()
    def retire(self):
        """Leave only the viewer, its Gaussian parameters and CPU camera table."""
        gs, self._trainer = self._trainer, None
        if gs is None:
            return
        torch.cuda.current_stream(gs.sink.device).synchronize()
        if gs._state is not None:
            gs._state.release_buffers()
            gs._state = None
        gs.error_state = None
        gs.sink._target = None
        gs.sink.close()
        if hasattr(gs.g, 'training_storage'):
            gs.g.release_training_storage()

    def close(self):
        try:
            self.retire()
        finally:
            self.viewer.close()
