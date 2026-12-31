"""Apple implementation of the V2 ZipDepth prior. Torch is optional and loaded on demand."""

import json
import os
from pathlib import Path
import subprocess
import sys
from tempfile import TemporaryDirectory
from time import perf_counter

import numpy as np


def fit_track(pred, target):
    """Four FP32 centered IRLS updates and the support test from zipdepth_align.cuh."""
    if len(pred) < 16:
        return 0., 0.
    a = b = mx = my = np.float32(0)
    for it in range(4):
        if it:
            r = (pred*a+b-target) / np.maximum(1.e-6, target+.05*my)
            w = 1./(1.+r*r*156.25)
        else:
            w = np.ones_like(pred)
        inv = np.float32(1)/np.maximum(np.float32(1), w.sum())
        x, y = pred-mx, target-my
        wx, wy = w*x, w*y
        dx, dy = wx.sum()*inv, wy.sum()*inv
        vx = (wx*x).sum()*inv - dx*dx
        vy = (wy*y).sum()*inv - dy*dy
        cov = (wx*y).sum()*inv - dx*dy
        mx += dx
        my += dy
        a = cov / np.maximum(np.float32(1.e-12), vx)
        b = my-a*mx
    support = np.count_nonzero(abs(pred*a+b-target) < .15*np.maximum(1.e-6, target+.05*my))
    # Match zipFit's FP32 cutoff. In binary64, .55 * 100 is just above 55.
    cutoff = np.float32(.55)*np.float32(len(pred))
    if (support >= cutoff and vx > 1.e-10 and vy > 1.e-5*my*my
            and cov > .4*np.sqrt(vx*vy) and a > 0 and np.isfinite(a+b)):
        return a, b
    return 0., 0.


def align_view(raw, points, pose, ids, fx_ndc, fy_ndc, extent):
    """Sample only visible sparse tracks. Never turn a masked prediction into a depth."""
    ids = ids[(ids >= 0) & (ids < len(points))]
    p = points[ids] @ pose[:, :3].T + pose[:, 3]
    p = p[p[:, 2] > 0]
    xy = p[:, :2] * np.array([fx_ndc, fy_ndc], 'f') / p[:, 2:]
    h, w = raw.shape
    uv = (.5 + .5*xy)*np.array([w, h], 'f')-.5
    keep = (abs(xy) < .995).all(1) & (uv >= 0).all(1) & (uv < [w-1, h-1]).all(1)
    u, v = uv[keep].T
    x, y = u.astype('i'), v.astype('i')
    dx, dy = u-x.astype('f'), v-y.astype('f')
    tl, tr = raw[y, x].astype('f'), raw[y, x+1].astype('f')
    bl, br = raw[y+1, x].astype('f'), raw[y+1, x+1].astype('f')
    top, bottom = tl*(1-dx)+tr*dx, bl*(1-dx)+br*dx
    pred = top+(bottom-top)*dy
    target = np.float32(extent)/p[keep, 2]
    valid = (tl>0) & (tr>0) & (bl>0) & (br>0) & np.isfinite(pred) & np.isfinite(target)
    a, b = fit_track(pred[valid], target[valid])
    adjusted = raw.astype('f')*a+b
    raw[:] = np.where((raw>0) & (adjusted>1.e-4) & (adjusted<1.e3), adjusted, 0.)
    return a, b


class Prior:
    def __init__(self, weight, patch, progress):
        from instantmap.instantpgsr.prior import multiscale_options
        from instantmap.instantpgsr.trainer import DEFAULT_ZIPDEPTH_WEIGHT
        from instantmap.zipdepth import available

        if weight is None:
            weight = DEFAULT_ZIPDEPTH_WEIGHT
        if type(weight) not in (float, int) or not 0 < weight <= 10:
            raise ValueError("ZipDepth weight must be in (0, 10]")
        if patch is not None and (type(patch) not in (float, int) or not 0 <= patch <= 1):
            raise ValueError("ZipDepth patch fraction must be in [0, 1]")
        if not available():
            raise RuntimeError("Install ZipDepth with scripts/setup_zipdepth.py")
        self.multi = multiscale_options(None, patch, metal=True)
        self.patch = self.multi['local'] if self.multi else (.5 if patch is None else patch)
        self.weight, self.progress = float(weight), progress

    def __call__(self, scene):
        from instantmap.zipdepth.inference import BATCH, HEIGHT, WIDTH

        self.progress("gs", .54, "ZipDepth")
        rows = scene.train
        self.lookup = {idx: uid for uid, idx in enumerate(rows)}
        begin = perf_counter()
        # PyCOLMAP and macOS PyTorch ship different OpenMP runtimes. Keep their
        # lifetimes separate and release the model before allocating the optimizer.
        with TemporaryDirectory(prefix="instantmap-zipdepth-") as tmp:
            cmd = [sys.executable, "-B", __file__, tmp, str(len(rows)), str(scene.height), str(scene.width)]
            env = dict(os.environ, PYTORCH_ENABLE_MPS_FALLBACK="0")
            # Inherit the same Apple bindings as the parent process.
            with subprocess.Popen(cmd, stdin=subprocess.PIPE, env=env) as child:
                try:
                    with child.stdin:
                        for k in rows:
                            child.stdin.write(memoryview(np.ascontiguousarray(scene.images[1][k])).cast('B'))
                except BrokenPipeError:
                    pass
                if child.wait():
                    raise RuntimeError("ZipDepth Apple GPU inference failed. See the worker error above.")
            stats = json.loads((Path(tmp)/'timing.json').read_text())
            self.maps = np.load(Path(tmp)/'depth.npy', allow_pickle=False)
        h, w = self.maps.shape[-2:]
        infer = perf_counter()
        xyz, poses = np.asarray(scene.X,'f'), np.asarray(scene.T,'f')
        coeff = [align_view(self.maps[j], xyz, poses[k], scene.model.ids[k],
                            2*scene.focal/scene.width, 2*scene.focal/scene.height, scene.extent)
                 for j,k in enumerate(rows)]
        aligned = sum(int(a>0) for a,b in coeff)
        if not aligned:
            raise RuntimeError("No training camera has a reliable ZipDepth alignment")
        end = perf_counter()
        self.metrics = dict(**stats, cuda_graph=False, model="ZipDepth Base", weight=self.weight,
                            patch=self.patch, train_views=len(rows), aligned_views=aligned,
                            rejected_views=len(rows)-aligned, input_hw=[HEIGHT, WIDTH], cropped_hw=[h,w],
                            batch=BATCH, map_mb=self.maps.nbytes/1.e6,
                            align_s=end-infer, total_s=end-begin)
        if self.multi:
            self.metrics["multiscale"] = self.multi


def infer_worker(folder, count, height, width):
    """Read exactly the training rows over a private pipe in fixed-size batches."""
    import resource
    import torch
    from instantmap.zipdepth.inference import BATCH, get_engine, infer_maps

    begin = perf_counter()
    with torch.inference_mode():
        kind, engine = get_engine('mps')
        torch.mps.synchronize()
        start = perf_counter()
        for i in range(0, count, BATCH):
            rgb = np.empty((min(BATCH, count-i), 3, height, width), dtype='u1')
            if sys.stdin.buffer.readinto(rgb) != rgb.nbytes:
                raise ValueError("Incomplete ZipDepth input")
            pred = infer_maps(torch.from_numpy(rgb), engine, device=engine.device, restore_size=False)
            if i == 0:
                maps = np.lib.format.open_memmap(folder/'depth.npy', 'w+', 'f2',
                                                 (count, *pred.shape[-2:]))
            data = pred.cpu().numpy()
            if not np.isfinite(data).all():
                raise RuntimeError("Nonfinite ZipDepth result")
            maps[i:i+len(rgb)] = data
        maps.flush()
        end = perf_counter()
    stats = dict(backend=kind, init_s=start-begin, infer_s=end-start,
                 worker_peak_rss_bytes=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss)
    (folder/'timing.json').write_text(json.dumps(stats))


if __name__ == "__main__":
    infer_worker(Path(sys.argv[1]), *map(int, sys.argv[2:]))
