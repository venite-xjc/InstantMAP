"""Camera-space InstantPGSR export and preview for the Apple renderer."""

import numpy as np

from .engine import Engine, load_ply, views_from_table


def settings(preset, distortion):
    """Match instantpgsr.trainer.supervision defaults for a fused V2 extension."""
    from instantmap.instantpgsr.trainer import default_distortion
    import os

    if preset is None:
        preset = os.getenv("INSTANTPGSR_PRESET", "fast")
    if preset not in ("fast", "full"):
        raise ValueError("InstantPGSR preset must be fast or full")
    normal = float(os.getenv("INSTANTPGSR_NORMAL", ".015" if preset == "fast" else ".010"))
    flatten = float(os.getenv("INSTANTPGSR_FLATTEN", "1.0"))
    if distortion is None:
        distortion = default_distortion()
    start = int(os.getenv("INSTANTPGSR_START", "1"))
    interval = int(os.getenv("INSTANTPGSR_INTERVAL", "1"))
    if (min(start, interval) < 1 or not np.isfinite([normal, flatten]).all()
            or min(normal, flatten) < 0 or type(distortion) not in (float, int) or not 0 <= distortion <= 10):
        raise ValueError("Invalid InstantPGSR configuration")
    return dict(preset=preset, start=start, interval=interval, normal=normal, flatten=flatten,
                distortion=distortion)


def save_view(engine, extent, view, path, *, w2c=None):
    """Keep the public CUDA NPZ fields, units and camera convention."""
    width, height = view["width"], view["height"]
    # InstantGS stores each tan(FoV/2) as float32. The CUDA exporter and
    # projection both recover their focal lengths from these camera fields.
    fx = width / (2 * float(np.float32(width / (2 * view["fx"]))))
    fy = height / (2 * float(np.float32(height / (2 * view["fy"]))))
    if w2c is None:
        R = np.asarray(view["rotation"], dtype=np.float64).T
        t = -R @ np.asarray(view["position"], dtype=np.float64)
        w2c = np.column_stack((R, t))
    maps = engine.run(views_from_table([view]), width, height, fx, fy, extent=extent, planes=True)
    if not all(np.isfinite(data).all() for data in maps.values()):
        raise RuntimeError("Nonfinite plane render")
    with path.open("xb") as stream:
        np.savez(stream, image_name=view["img_name"], w2c=w2c,
                 intrinsics=[fx, fy, (width-1)/2, (height-1)/2], **maps)


def export_maps(model, extent, views, chosen, folder):
    with Engine(load_ply(model)) as engine:
        for i in chosen:
            save_view(engine, extent, views[i], folder / f"{i:06d}.npz")
            print(i, views[i]["img_name"], flush=True)


def depth_limits(z, valid):
    """Same visible-surface rank sampling as instantmap.instantpgsr.preview."""
    counts = np.cumsum(valid, dtype=np.int32)
    if not counts.size or not counts[-1]:
        return None
    size = min(32749, z.size)
    ranks = (np.arange(size, dtype="f") + .5) * (np.float32(counts[-1]) / np.float32(size))
    indices = np.searchsorted(counts, np.ceil(ranks).astype(np.int32))
    values = np.sort(z.ravel()[indices])
    trim = size // 50
    return [float(values[trim]), float(values[-1-trim])]


class PlanePreview:
    """Display valid normals and log depth with the workbench Turbo palette."""
    def __init__(self):
        self.palette = None

    def draw(self, maps, channel, meta):
        import cv2

        z, alpha = maps["depth"], maps["alpha"]
        valid = np.isfinite(z) & (z > 0) & np.isfinite(alpha) & (alpha >= .5)
        if channel == "normal":
            n = maps["normal"].transpose(1, 2, 0)
            length = np.linalg.norm(n, axis=-1)
            valid &= np.isfinite(length) & (length > 1.e-6)
            rgb = ((n / np.maximum(length[..., None], 1.e-6) + 1) * 127.5).clip(0, 255)
        elif channel == "depth":
            if self.palette is None:
                lut = cv2.applyColorMap(np.arange(256, dtype="u1"), cv2.COLORMAP_TURBO)
                self.palette = lut.reshape(256, 3)[:, ::-1].copy()
            bounds = meta["depth_range"] = depth_limits(z, valid)
            if bounds is None:
                return np.zeros((*z.shape, 3), dtype="f")
            near, far = np.log(np.maximum(np.asarray(bounds, "f"), 1.e-30))
            log_z = np.log(z, where=valid, out=np.zeros_like(z))
            index = 127.5 + ((near + far) * .5 - log_z) * (255 / max(far - near, 1.e-4))
            rgb = self.palette[index.clip(0, 255).astype("u1")]
        else:
            raise ValueError("Expected a depth or normal channel")
        rgb[~valid] = 0
        return rgb.astype("u1").astype("f") / 255
