"""InstantMAP joint6.py / joint10.py offline photo protocol."""

import ctypes as ct
import json
import random
from pathlib import Path
from time import perf_counter

import numpy as np
import pycolmap as pc
from scipy.spatial import cKDTree

from .engine import ROOT, I, P


def split_views(names, eval_views):
    """gs_pipe.scene_info uses the stem, not input order or the extension."""
    stems = [Path(name).stem for name in names]
    if len(set(stems)) != len(names):
        raise ValueError("Expected unique image stems")
    rows = sorted(range(len(names)), key=stems.__getitem__)
    train = [row for i, row in enumerate(rows) if not eval_views or i % 8]
    if not train:
        raise ValueError("No training cameras")
    return train, rows[::8] if eval_views else []


def scene_radius(T, points):
    """Match get_scene_radius, including float32 inversion before centering."""
    transforms = np.empty((len(T), 4, 4), "f")
    transforms[:, :3] = T
    transforms[:, 3] = (0, 0, 0, 1)
    centers = np.ascontiguousarray(np.linalg.inv(transforms)[:, :3, 3].T)
    mean = centers.mean(axis=1, keepdims=True)
    radius = np.linalg.norm(centers - mean, axis=0).max() * 1.1
    if not radius > 0 and len(points):
        radius = np.linalg.norm(np.asarray(points, "f") - mean.T, axis=1).max() * 1.1
    if not np.isfinite(radius) or radius <= 0:
        raise ValueError("Degenerate scene radius")
    return float(radius)


def plan(training, held=()):
    # CameraSet.sample_camera_batches, restricted to equal-sized RGB views.
    rng = random.Random(0)
    order = list(range(training)) if isinstance(training, int) else list(training)
    test = list(held)
    rng.shuffle(order)
    # joint6.make_scene consumes both shuffles before sampling more batches.
    rng.shuffle(test)
    count = len(order)
    rows = list(range(count))
    stack = rows[::-1]
    for step in range(1, 1000):
        batch = []
        while len(batch) < min(count, 4 if step < 800 else 2):
            for j in range(len(stack) - 1, -1, -1):
                if stack[j] not in batch:
                    break
            else:
                extra = rows.copy()
                rng.shuffle(extra)
                stack[:0] = extra[::-1]
                continue
            batch.append(stack[j])
            stack[j] = stack[-1]
            stack.pop()
        yield (
            step,
            [order[i] for i in batch],
            4 if step < 400 else 2 if step < 600 else 1,
            sum(step >= s for s in (150, 350, 550)),
        )


def morton(x):
    u = ((x - x.min(0)) / np.maximum(np.ptp(x, axis=0), 1.0e-12) * 2097151).astype(np.uint64)

    def spread(t):
        t = (t | (t << 32)) & 0x1F00000000FFFF
        t = (t | (t << 16)) & 0x1F0000FF0000FF
        t = (t | (t << 8)) & 0x100F00F00F00F00F
        t = (t | (t << 4)) & 0x10C30C30C30C30C3
        return (t | (t << 2)) & 0x1249249249249249

    return np.argsort(spread(u[:, 0]) | spread(u[:, 1]) << 1 | spread(u[:, 2]) << 2, kind="stable")


def initialize(xyz, rgb):
    """Original 3-neighbor RMS scales and all six 16 by 16 boundary faces."""
    X = np.ascontiguousarray(xyz, "f")
    n = len(X)
    if n < 4:
        raise ValueError("Fewer than four initial points")
    dist = cKDTree(X).query(X, 4, workers=4)[0][:, 1:]
    out = np.zeros((n + 1536, 60), "f")
    out[:, 8] = 1.0
    out[:n, :3] = X
    out[:n, 3] = np.log(0.2 / 0.8)
    out[:n, 4:7] = 0.5 * np.log(np.maximum(np.mean(dist**2, axis=1, keepdims=True), 1.0e-7))
    out[:n, 12:15] = (rgb / 255.0 - 0.5) / 0.282094791773878
    lo, hi = X.min(0), X.max(0)
    for face in range(6):
        axis = face // 2
        a, b = sorted({0, 1, 2} - {axis})
        t = out[n + 256 * face : n + 256 * (face + 1)]
        t[:, axis] = (hi if face % 2 else lo)[axis]
        t[:, a] = np.linspace(lo[a], hi[a], 16).repeat(16)
        t[:, b] = np.tile(np.linspace(lo[b], hi[b], 16), 16)
        t[:, 4:7] = np.log((hi - lo).mean() / 16.0)
        t[:, 3] = np.log(0.05 / 0.95)
    return out[morton(out[:, :3])]


def cameras(T):
    V = np.zeros((len(T), 4, 4), "f")
    V[:, :3] = T
    V[:, 3, :3] = np.einsum("nji,nj->ni", T[:, :, :3], -T[:, :, 3])
    return V


def table(T, names, w, h, f):
    return [
        dict(
            id=i,
            img_name=Path(name).stem,
            width=w,
            height=h,
            position=(-t[:, :3].T @ t[:, 3]).tolist(),
            rotation=t[:, :3].T.tolist(),
            fx=f,
            fy=f,
        )
        for i, (name, t) in enumerate(zip(names, T))
    ]


class Scene:
    def __init__(self, sparse, targets, *, eval_views=False):
        m = pc.Reconstruction(sparse)
        meta = json.loads((targets / "targets.json").read_text())
        self.names = meta["names"]
        if (
            len(m.cameras) != 1
            or m.num_reg_images() != len(self.names)
            or len(set(self.names)) != len(self.names)
        ):
            raise ValueError("Expected a registered single-camera scene")
        self.width, self.height, self.focal = meta["width"], meta["height"], meta["focal_px"]
        if min(self.width, self.height) < 16:
            raise ValueError("The structure pyramid requires at least 16 pixels per side")
        camera = next(iter(m.cameras.values()))
        if camera.model.name != "SIMPLE_RADIAL" or not np.array_equal(
            camera.params, meta["source_camera"]
        ):
            raise ValueError("Mismatched camera and training images")
        self.K = camera.params.copy()
        images = {i.name: i for i in m.images.values()}
        self.ims = [images[name] for name in self.names]
        self.T = np.stack([v.cam_from_world().matrix() for v in self.ims])
        self.T[:, :, 3] *= 10.0
        self.train, self.held = split_views(self.names, eval_views)
        ids = sorted(m.points3D)
        self.lookup = {k: i for i, k in enumerate(ids)}
        self.X = 10.0 * np.stack([m.points3D[i].xyz for i in ids])
        self.extent = scene_radius(self.T[self.train], self.X)
        self.colors = np.stack([m.points3D[i].color for i in ids])
        self.model = m
        self.images = {k: np.load(targets / f"rgb_{k}.npy", mmap_mode="r") for k in (1, 2, 4)}
        for k, x in self.images.items():
            if (
                x.shape != (len(self.ims), 3, round(self.height / k), round(self.width / k))
                or x.dtype != np.uint8
            ):
                raise ValueError("Incorrect RGB pyramid")

    def refine(self):
        """Same five fixed-intrinsic LM iterations. Publish poses after draw 128."""
        begin = perf_counter()
        obs = []
        xy = []
        for v, im in enumerate(self.ims):
            for pt in im.points2D:
                if pt.has_point3D():
                    obs.append((v, self.lookup[pt.point3D_id]))
                    xy.append(pt.xy)
        ids = np.array(obs, dtype="i4")
        order = ids[:, 1].argsort(kind="stable")
        ids = ids[order]
        uv = np.array(xy, dtype="f8")[order]
        off = np.r_[np.int32(0), np.bincount(ids[:, 1], minlength=len(self.X)).cumsum(dtype="i4")]
        T, _, pose = refine_fixed(self.T, self.K, self.X, ids, off, uv, begin)
        return T, pose


def refine_fixed(initial, intrinsics, points, ids, off, uv, begin):
    cameras = np.ascontiguousarray(
        np.column_stack([initial[:, :, :3].reshape(-1, 9), initial[:, :, 3]])
    )
    K = intrinsics.copy()
    X = points.copy()
    fixed = ct.CDLL(str(ROOT / "build/fixed_ba.so")).optimize_full
    fixed.argtypes = [I] * 3 + [P] * 6 + [I, ct.c_double, P]
    stats = np.zeros(4)
    start = perf_counter()
    rc = fixed(
        len(cameras),
        len(X),
        len(ids),
        *(x.ctypes.data for x in (cameras, K, X, ids, off, uv)),
        5,
        1.0,
        stats.ctypes.data,
    )
    if (
        rc
        or not np.isfinite(stats).all()
        or stats[1] > stats[0]
        or not np.array_equal(K, intrinsics)
        or not np.isfinite(cameras).all()
        or not np.isfinite(X).all()
    ):
        raise RuntimeError(f"Invalid BA solution {rc}: {stats}")
    T = np.concatenate([cameras[:, :9].reshape(-1, 3, 3), cameras[:, 9:, None]], axis=2)
    return (
        T,
        X,
        dict(
            observations=len(ids),
            packing_s=start - begin,
            solve_s=perf_counter() - start,
            stats=stats.tolist(),
        ),
    )
