"""Metal renderer for the original archive viewer and its camera controls."""

from time import perf_counter
from types import SimpleNamespace

import cv2
import numpy as np
from scipy.special import expit
from viewer import Renderer

from .engine import Engine, load_ply


def pick_depth(params, R, center, ray, focal, half_fov):
    """stream/viewer/picking.py on the read-only Gaussian buffer, one click at a time."""
    if not np.isfinite(focal) or focal <= 0:
        raise ValueError("Invalid pick focal length")
    R, center, ray = (np.asarray(x, "f") for x in (R, center, ray))
    limits = np.asarray(half_fov, "f") * 1.3
    hits = []
    for start in range(0, len(params), 131072):
        g = params[start : start + 131072]
        xyz = (g[:, :3] - center) @ R.T
        z = xyz[:, 2]
        fz = focal / np.maximum(z, 0.2)
        xy = xyz[:, :2] / np.maximum(z[:, None], 0.2)
        offset = (xy - ray[:2]) * focal
        jac = np.clip(xy, -limits, limits)
        scales = np.exp(g[:, 4:7])
        variance = (fz * scales.max(1)) ** 2 * (1 + (jac**2).sum(1))
        alpha = expit(g[:, 3])
        idx = np.flatnonzero(
            (z > 0.2) & (alpha >= 1 / 256) & ((offset**2).sum(1) <= 12 * (variance + 0.1))
        )
        if not len(idx):
            continue
        q = g[idx, 8:12]
        q /= np.maximum(np.linalg.norm(q, axis=1, keepdims=True), 1e-12)
        w, v = q[:, :1], q[:, 1:]
        sigma = scales[idx] * fz[idx, None]

        def axis(k):
            grad = R[k] - jac[idx, k, None] * R[2]
            return (grad + 2 * np.cross(v, np.cross(v, grad) - w * grad)) * sigma

        u, t = axis(0), axis(1)
        trace = (u**2 + t**2).sum(1)
        raw = (np.cross(u, t) ** 2).sum(1)
        det = raw + 0.1 * (trace + 0.1)
        dx, dy = offset[idx].T
        num = ((dx[:, None] * t - dy[:, None] * u) ** 2).sum(1) + 0.1 * (dx**2 + dy**2)
        opacity = alpha[idx]
        a = opacity * np.sqrt(np.maximum(raw, 1e-6) / det) * np.exp(-0.5 * num / det)
        weight = np.minimum(1, focal * 0.10 / np.maximum(np.sqrt(trace), 1))
        a *= np.where(opacity < 0.5, weight, 1)
        good = (a >= 1 / 256) & np.isfinite(z[idx]) & ((q**2).sum(1) > 0.9)
        if good.any():
            hits.append(np.stack((z[idx][good], np.minimum(a[good], 255 / 256)), axis=1))
    if not hits:
        return None
    depth, a = np.concatenate(hits).T
    order = np.argsort(depth, kind="stable")
    cumulative = 1 - np.cumprod(1 - a[order])
    mid = np.searchsorted(cumulative, 0.5 * cumulative[-1])
    return float(depth[order[mid]]) if cumulative[-1] >= 0.2 else None


class ArchiveRenderer(Renderer):
    """Use the upstream metadata, trackball, picking and frame protocol."""

    def __init__(self, scene, root, *, planes=False):
        g = load_ply(root / "gs/onlinegs.ply")
        if len(g) != scene.gaussians:
            raise ValueError("Inconsistent archive")
        self.engine = Engine(g)
        params = self.engine._buffer_view(0)
        params.flags.writeable = False
        scene.g = SimpleNamespace(get_xyz=params[:, :3], gaussian_parameters=params)
        self.gs = scene
        self._planes = self._pivot_key = None
        if planes:
            from .planes import PlanePreview
            self._planes = PlanePreview()
        self._point_depth = 1.0
        self._encoder = "opencv"

    def warmup(self, width=800, quality=85):
        start = perf_counter()
        self.render(dict(width=width, quality=quality))
        return (perf_counter() - start) * 1000

    def _draw(self, p):
        R, c, t, tx, ty, q, meta = self._camera(p)
        view = np.zeros((1, 4, 4), "f")
        view[0, :3, :3] = R
        view[0, :3, 3] = t * self.gs.sink.world_scale
        view[0, 3, :3] = c
        w, h = meta["width"], meta["height"]
        channel = p.get("channel", "rgb")
        if channel != "rgb":
            maps = self.engine.run(view, w, h, w / (2 * tx), h / (2 * ty),
                                   extent=self.gs.extent, planes=True)
            meta.update(channel=channel)
            return self._planes.draw(maps, channel, meta), q, meta
        img = self.engine.run(view, w, h, w / (2 * tx), h / (2 * ty), extent=self.gs.extent,
                              degree=getattr(self.gs,'degree',3))
        meta.update(channel="rgb")
        return img[0, :, :, :3], q, meta

    def _encode(self, img, q):
        bgr = (img[:, :, ::-1].clip(0, 1) * 255 + 0.5).astype("u1")
        ok, data = cv2.imencode(".jpg", bgr, [cv2.IMWRITE_JPEG_QUALITY, q])
        if not ok:
            raise RuntimeError("JPEG encoding failed")
        return data.tobytes()

    def close(self):
        if self.gs is not None:
            self.gs.g = None
            self.gs = None
            self.engine.close()


class LiveRenderer(ArchiveRenderer):
    """Borrow the active buffer, which can change on each density event or rollback."""
    def __init__(self, gs):
        self.gs = gs
        self._planes = self._pivot_key = None
        self._point_depth = 1.
        self._encoder = 'opencv'

    @property
    def engine(self):
        return self.gs.g

    def close(self):
        self.gs = None
