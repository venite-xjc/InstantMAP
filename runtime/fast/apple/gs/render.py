"""Render a standard InstantGS model. Optional full or held-out RGB evaluation."""

import argparse
import json
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from time import perf_counter

import numpy as np
from PIL import Image

from .engine import Engine, load_ply, views_from_table


def score(pred, truth):
    """training_quality.cu: clipped linear values, zero padded 11x11 SSIM."""
    import cv2

    def blur(x):
        return cv2.GaussianBlur(x, (11, 11), 1.5, borderType=cv2.BORDER_CONSTANT)

    x = np.ascontiguousarray(pred.clip(0, 1), dtype="f")
    y = np.ascontiguousarray(truth.transpose(1, 2, 0), dtype="f") / 255.0
    a, b = blur(x), blur(y)
    xx, yy, xy = blur(x * x) - a * a, blur(y * y) - b * b, blur(x * y) - a * b
    ssim = ((2 * a * b + 0.0001) * (2 * xy + 0.0009)) / (
        (a * a + b * b + 0.0001) * (xx + yy + 0.0009)
    )
    mse = np.square(x - y).mean(dtype="f8")
    return float(-10 * np.log10(max(1e-10, mse))), float(ssim.mean(dtype="f8"))


def select_cameras(cams, info, holdout):
    names = [c["img_name"] for c in cams]
    if not names or len(set(names)) != len(names) or any(not v or Path(v).name != v for v in names):
        raise ValueError("Need unique camera names")
    if not holdout:
        return cams
    expected = sorted(names)[::8]
    if (
        info.get("test_names") != expected
        or info.get("holdout_views") != len(expected)
        or info.get("training_views") != len(cams) - len(expected)
        or not info.get("finalized")
    ):
        raise ValueError("Expected a completed --eval-views training run")
    lookup = {c["img_name"]: c for c in cams}
    return [lookup[name] for name in expected]


def evaluate(folder, dest, targets=None, compact=0.25, *, holdout=False):
    cams = json.loads((folder / "cameras.json").read_text())
    info = {}
    for file in (folder / "metrics.json", folder / ".instantmap/gs/onlinegs.json"):
        if file.is_file():
            info.update(json.loads(file.read_text()))
    selected = select_cameras(cams, info, holdout)
    names = [c["img_name"] for c in selected]
    extent = info.get("extent")
    if extent is None:
        # Standalone PLY exports may include only the final cameras.
        centers = np.array([c["position"] for c in cams])
        extent = float(1.1 * np.linalg.norm(centers - centers.mean(0), axis=1).max()) or 1.0
    if targets:
        import cv2

        cv2.setNumThreads(1)
        frames = json.loads((targets / "targets.json").read_text())
        idx = {Path(v).stem: i for i, v in enumerate(frames["names"])}
        if len(idx) != len(frames["names"]) or set(idx) != {c["img_name"] for c in cams}:
            raise ValueError("View names differ")
        gt = np.load(targets / "rgb_1.npy", mmap_mode="r")
        if (
            gt.dtype != np.uint8
            or gt.ndim != 4
            or gt.shape[:2] != (len(idx), 3)
            or any(gt.shape[2:] != (c["height"], c["width"]) for c in cams)
        ):
            raise ValueError("Mismatched full-resolution RGB targets")
    cams = selected
    model = load_ply(folder / "point_cloud/iteration_1000/point_cloud.ply")
    dest.mkdir(parents=True, exist_ok=False)
    poses = views_from_table(cams)

    def store(name, rgb):
        x = rgb[0, :, :, :3]
        if not np.isfinite(x).all():
            raise RuntimeError("Nonfinite render")
        path = dest / (name + ".png")
        pixels = (x.clip(0, 1) * 255 + 0.5).astype("u1")
        Image.fromarray(pixels).save(path, compress_level=2)
        d = dict(name=name)
        if targets:
            # joint6.assess scores render_byte_images. Keep the all-view
            # training benchmark on its original clipped, pre-byte protocol.
            pred = pixels.astype("f") / 255 if holdout else x
            d["psnr"], d["ssim"] = score(pred, gt[idx[name]])
        return d

    with Engine(model) as e, ThreadPoolExecutor(3) as pool:
        del model

        def draw(i):
            c = cams[i]
            return e.run(
                poses[i : i + 1],
                int(c["width"]),
                int(c["height"]),
                c["fx"],
                c["fy"],
                compact=compact,
                extent=extent,
            )

        # Benchmark one frame at a time, synchronizing and reading back each.
        for i in range(min(5, len(cams))):
            draw(i)
        ms = []
        for i in range(len(cams)):
            t = perf_counter()
            draw(i)
            ms.append((perf_counter() - t) * 1000)
        meta = e.metrics()
        meta.update(
            renderer=e.device,
            extent=extent,
            extent_source="training" if "extent" in info else "estimated",
            split="holdout" if holdout else "all",
            prediction="uint8" if holdout else "clipped_rgb",
            compact=compact,
            median_ms=float(np.median(ms)),
            mean_ms=float(np.mean(ms)),
            p95_ms=float(np.percentile(ms, 95)),
            fps=1000 / float(np.mean(ms)),
            frames=len(cams),
        )
        print(meta, flush=True)
        pending = []
        rows = []
        for i, name in enumerate(names):
            if len(pending) >= 5:
                rows.append(pending.pop(0).result())
            pending.append(pool.submit(store, name, draw(i)))
        rows.extend(f.result() for f in pending)
    if targets:
        for k in ("psnr", "ssim"):
            meta[k] = float(np.mean([x[k] for x in rows]))
    print(meta, flush=True)
    for r, t in zip(rows, ms):
        r["render_ms"] = t
    (dest / "metrics.json").write_text(
        json.dumps(dict(meta, views=rows), indent=2, allow_nan=False) + "\n"
    )
    return meta


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("scene", type=Path)
    p.add_argument("output", type=Path)
    p.add_argument("--targets", type=Path)
    p.add_argument("--compact", type=float, default=0.25)
    p.add_argument("--holdout", action="store_true", help="Use the recorded GS test cameras only")
    a = p.parse_args()
    evaluate(a.scene, a.output, a.targets, a.compact, holdout=a.holdout)
