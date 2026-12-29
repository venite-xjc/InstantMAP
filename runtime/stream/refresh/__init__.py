"""Cooperative InstantGS refresh on one completed, in-memory Stream revision."""
import ctypes as ct
import os
from pathlib import Path
from random import Random
import pyramid8
from time import perf_counter
from types import SimpleNamespace

import instantgs
import joint6 as native
import numpy as np
import torch
from scene import GaussianModel
from scene.cameras import CameraMetadata, CameraSet
from scene.dataset_readers import get_scene_radius
from utils.graphics_utils import focal2fov


try:
    from ._scratch import Workspace
except ModuleNotFoundError:
    Workspace = None


def _workspace(sink):
    if Workspace is None or os.getenv('STREAM_REFRESH_REUSE', '1') == '0':
        return None
    scratch = getattr(sink, '_refresh_scratch', None)
    if scratch is None:
        sink._refresh_scratch = scratch = Workspace()
    return scratch


_path = Path(__file__).with_name('_refresh_seeds.so')
_native = ct.CDLL(str(_path)).seed_cloud if _path.exists() else None
if _native:
    _native.argtypes = [ct.c_int] * 4 + [ct.c_double] + [ct.c_void_p] * 6
    _native.restype = ct.c_int


def _pack(s, ids, scale):
    if (_native and s.ids.dtype == np.int32 and s.ids.ndim == 2 and
            s.rgb.dtype == np.uint8 and s.rgb.shape == (*s.ids.shape, 3) and
            s.xyz.dtype == np.float64 and s.xyz.shape[1:] == (3,) and
            0 < s.nx <= len(s.xyz) and all(x.flags.c_contiguous for x in (s.ids,s.rgb,s.xyz))):
        frames = np.array(ids, np.int32)
        points = np.empty((s.nx, 3), np.float32)
        colors = np.empty_like(points)
        n = _native(len(frames), s.ids.shape[1], s.nx, len(s.ids), scale,
                    *(x.ctypes.data for x in (frames, s.ids, s.rgb, s.xyz, points, colors)))
        if n < 0:
            raise ValueError("Invalid camera or point ID")
        return SimpleNamespace(points=points[:n], colors=colors[:n])
    from onlinegs import seeds
    pack = seeds(s, ids, 0, scale)
    if pack is None:
        raise ValueError("Not enough train-visible seeds")
    return SimpleNamespace(points=pack[0], colors=pack[1])


def _freeze(s, sink):
    if sink.frame_ids != tuple(s.reg) or not np.array_equal(s.K, sink.K):
        raise ValueError("Publish this snapshot before starting its refresh")
    policy=getattr(sink,'cadence',None)
    ids=policy.ids(s.reg) if policy else [i for i in s.reg if i%8]
    paged=getattr(sink,'host_rows',False)
    if len(ids) < 4 or (not paged and sink._target is None):
        raise ValueError("Expected a reserved sink with at least four training views")
    rng = Random(0)
    order = list(ids)
    rng.shuffle(order)
    if not policy or policy.holdout:rng.shuffle([i for i in s.reg if not i%8])
    if paged:
        targets=torch.stack([sink.camera(k).original_image for k in order])
    else:
        index = torch.as_tensor(order, device=sink.device, dtype=torch.long)
        targets = sink._target.index_select(0, index)
    poses = s.C[order]
    T = np.empty((len(order), 3, 4), np.float64)
    T[:, :, :3] = poses[:, :9].reshape(-1, 3, 3)
    T[:, :, 3] = poses[:, 9:] * sink.world_scale

    cloud = _pack(s, ids, sink.world_scale)
    if len(cloud.points) < 4:
        raise ValueError("Not enough train-visible seeds")
    torch.cuda.current_stream(sink.device).synchronize()
    return targets, T, cloud, order, rng, float(sink.focal), int(sink.revision)


def _batches(cameras, schedule, iterations, rng):
    """Single-resolution input specialization of CameraSet.sample_camera_batches.

    Independent RNG, contiguous local camera UIDs and disjoint transform storage.
    """
    n = len(cameras.indices)
    levels = cameras.resolution_cameras
    selected = [cam for level in levels for cam in level]
    stack = list(reversed(range(n)))
    batches = []
    for step in range(1, iterations):
        size, level = schedule.iteration_plan[step]
        batch = []
        while len(batch) < size:
            for k in range(len(stack) - 1, -1, -1):
                if stack[k] not in batch:
                    batch.append(stack[k])
                    stack[k] = stack[-1]
                    stack.pop()
                    break
            else:
                rows = list(range(n))
                rng.shuffle(rows)
                stack[:0] = reversed(rows)
        batches.append((step, [n * level + i for i in batch]))
    return batches, selected, cameras.stacked_transforms


@torch.no_grad()
def build(snapshot, sink, iterations=1000, slice_ms=12.):
    """Yield None between bounded work slices, then one renderable result.

    Capture and publishing share a single CUDA stream. Once the first next()
    returns, no further reads of snapshot or sink occur. The caller can close
    this generator at a yield boundary to abandon a superseded revision.
    """
    if not 800 <= iterations <= 2000 or not 1 <= slice_ms <= 100:
        raise ValueError("Invalid refresh budget")
    targets, T, cloud, ids, rng, f, revision = _freeze(snapshot, sink)
    scratch = _workspace(sink)
    sink_policy=getattr(sink,"cadence",None)
    del snapshot, sink
    yield None

    opt = native.options('.', iterations, 1, True, False)
    schedule = native.training_schedule(opt)
    n, _, h, w = targets.shape
    info = [CameraMetadata(focal2fov(f, h), focal2fov(f, w), '', str(i), w, h) for i in ids]
    cameras = CameraSet(T[:, :, :3].transpose(0, 2, 1).copy(), T[:, :, 3].copy(), info, list(range(n)))
    extent = float(get_scene_radius(cameras, cloud.points))
    if not 0 < extent < float('inf'):
        raise ValueError("Degenerate refresh geometry")
    stream = torch.cuda.current_stream(targets.device)
    native.build_views(cameras, T, targets, schedule, profile=pyramid8, ordered=True)
    stream.synchronize()
    yield None

    g = GaussianModel()
    g.create_from_pcd(cloud, extent, opt.pcd_init_opacity)
    g.setup_training(opt, schedule, cloud.points, opt.initial_capacity)
    bg = torch.zeros(3, device=targets.device)
    stream.synchronize()
    yield None

    plan = schedule.compile(opt, extent)
    batches = _batches(cameras, schedule, iterations, rng)
    yield None
    prepare = scratch.prepare if scratch is not None else instantgs.TrainingState.prepare
    state = prepare(g.training_storage, g.active_sh_degree_ref, bg, (0, 0, 0),
            extent, opt, plan, 0, instantgs.C1, instantgs.C2, *batches)
    del batches
    try:
        stream.synchronize()
        yield None
        step, estimate = 1, 1.
        while step < iterations:
            # A synchronization after just one native step is particularly
            # costly on a shared GPU. Keep batches bounded for the viewer.
            minimum = 10 if getattr(sink_policy,'congested',False) else 3
            limit = min(iterations, step + min(24, max(minimum, int(slice_ms / estimate))))
            start, first = perf_counter(), step
            while step < limit:
                state.train_step(step)
                if step in schedule.density_iterations:
                    state.densify_and_prune(step)
                step += 1
            stream.synchronize()
            elapsed = (perf_counter() - start) * 1000
            estimate = max(.1, .4 * estimate + .6 * elapsed / (step - first))
            yield None
        state.finalize_training()
        if scratch is not None:
            scratch.save(state)
    except GeneratorExit:
        # The single owner closes only after a synchronized yield. Preserve
        # storage, never optimizer/graph/scene state, on calibration changes.
        if scratch is not None:
            scratch.save(state)
        raise
    finally:
        state.release_buffers()
        g.release_training_storage()
        stream.synchronize()
    del state, cameras, T, targets, cloud, plan
    yield SimpleNamespace(g=g, extent=extent, bg=bg, steps=step - 1,
                          revision=revision, train_ids=tuple(sorted(ids)))


@torch.no_grad()
def warmup(sink):
    """Prime refresh kernels with synthetic gray cards. Never publish to sink."""
    n, m = 12, 1024
    w, h = sink.width, sink.height
    rng = np.random.default_rng(87)
    xyz = rng.uniform(-.18, .18, (n*m, 3))
    xyz[:, 2] += 1
    poses = np.zeros((n, 12), np.float64)
    poses[:, :9] = np.eye(3).reshape(-1)
    poses[:, 9] = np.linspace(-.04, .04, n)
    s = SimpleNamespace(reg=list(range(n)), C=poses, K=np.array([w, w/2, h/2, 0.]),
                        ids=np.arange(n*m, dtype=np.int32).reshape(n,m),
                        rgb=rng.integers(0, 256, (n,m,3), np.uint8), xyz=xyz, nx=n*m)
    fake = SimpleNamespace(device=sink.device, world_scale=sink.world_scale, K=s.K,
                           focal=w, frame_ids=tuple(s.reg), revision=0,
                           _target=torch.full((n,3,h,w), 104, dtype=torch.uint8, device=sink.device))
    fake._refresh_scratch = _workspace(sink)
    for _ in build(s, fake):
        pass
