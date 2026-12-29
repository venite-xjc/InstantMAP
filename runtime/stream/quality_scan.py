"""Rank regions for recapture on an exported offline reconstruction.

The reference JPEGs are training views. This measures their reconstruction
error, not novel-view accuracy or coverage of surfaces outside the photos.
"""
from concurrent.futures import ThreadPoolExecutor
import handoff
import json
import logging
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np


# Overlapping 320 x 240 windows on the rectified 1280 x 720 viewer image.
_ROWS, _COLS, _SPAN = 12, 16, 4


def save_training_views(root, quality, frame_ids):
    """Export only measured training rows. The sample index is not a frame ID."""
    if quality.get('source') != 'training_rgb':
        return
    rows = {}
    for row in quality.get('per_view', ()):
        if not isinstance(row, dict):
            continue
        i, step = row.get('index'), row.get('step')
        if (type(i) is not int or not 0 <= i < len(frame_ids)
                or type(step) is not int or step <= 0):
            continue
        try:
            p, s = float(row['psnr']), float(row['ssim'])
            cells = np.asarray(row.get('cells'), dtype=np.float32)
        except (TypeError, KeyError, ValueError, OverflowError):
            continue
        if (cells.shape != (_ROWS, _COLS) or not np.isfinite(cells).all() or (cells < 0).any()
                or not np.isfinite((p, s)).all()):
            continue
        key = int(frame_ids[i])
        if key not in rows or step > rows[key][0]:
            rows[key] = (step, p, s, cells)
    if not rows:
        return
    steps, psnr, ssim, cells = zip(*rows.values())
    path = root/'training_quality.npz'
    pending = path.with_suffix('.pending')
    with pending.open('wb') as stream:
        np.savez(stream, frame_ids=list(rows), steps=steps, psnr=psnr, ssim=ssim, cells=cells)
    pending.replace(path)


def _windows(cells, scale=1.):
    # Training cells are normalized RGB MSE. Re-rendered cells are byte MSE.
    patches = np.lib.stride_tricks.sliding_window_view(
        cells, (_SPAN, _SPAN), axis=(1, 2))[:, ::2, ::2]
    mse = patches.mean((-2, -1)) / scale
    return -10 * np.log10(mse.clip(min=1.e-10))


def _training_views(root, keys):
    path = root/'training_quality.npz'
    if not path.is_file() or path.is_symlink():
        return {}
    try:
        with np.load(path, allow_pickle=False) as table:
            ids, steps = table['frame_ids'], table['steps']
            p, s, cells = table['psnr'], table['ssim'], table['cells']
        if (ids.dtype.kind not in 'iu' or steps.dtype.kind not in 'iu'
                or not set(ids) <= set(keys) or len(set(ids)) != len(ids)
                or cells.shape != (len(ids), _ROWS, _COLS)):
            raise ValueError('Invalid training frame table')
        good = (steps > 0) & np.isfinite(p) & np.isfinite(s)
        good &= np.isfinite(cells).all((1, 2)) & (cells >= 0).all((1, 2))
        windows = _windows(cells[good])
        return {int(ids[i]): (int(steps[i]), p[i], s[i], w)
                for i, w in zip(np.flatnonzero(good), windows, strict=True)}
    except Exception:
        logging.exception('Ignoring damaged training scores')
        return {}


def _decoded(keys, read, h, w):
    """Return ordered references, reusing the host array after the consumer syncs."""
    size = 8
    raw = np.empty((min(size, len(keys)), h, w, 3), dtype=np.uint8)
    with ThreadPoolExecutor(max_workers=3) as pool:
        # Submit exactly one batch ahead so JPEG reads overlap GPU rendering.
        pending = pool.map(read, keys[:size])
        for start in range(0, len(keys), size):
            batch = keys[start:start + size]
            for i, image in enumerate(pending):
                raw[i] = image
            pending = pool.map(read, keys[start + size:start + 2 * size])
            yield batch, raw[:len(batch)]


def _measure(renderer, images, intrinsics, keys=None):
    import cv2
    import torch
    from shared_rgb import rectify
    from utils.image_utils import ImageMetrics

    sink = renderer.gs.sink
    h, w = sink.height, sink.width
    metrics = ImageMetrics(None)

    def read(frame):
        raw = cv2.imread(str(images[frame]), cv2.IMREAD_COLOR)
        if raw is None or raw.shape != (h, w, 3):
            raise ValueError(f'Missing or malformed camera image {frame}')
        return raw

    # Keep a bounded decode queue. The GPU only holds one small batch of
    # references plus the renderer scratch, regardless of capture length.
    cells = []
    if keys is None:
        keys = sink.frame_ids
    with torch.no_grad():
        for batch, raw in _decoded(keys, read, h, w):
            handoff.pump()
            refs, _ = rectify(torch.as_tensor(raw, device=sink.device), intrinsics, 1)
            for frame, ref in zip(batch, refs):
                rgb = renderer._draw(dict(frame=frame, width=w))[0]
                metrics.add([(rgb, ref)])
                diff = rgb.float().sub_(ref).square_()
                # Copying these scalars synchronizes before _draw overwrites
                # its pinned camera matrix and shared uint8 output.
                cells.append(diff.reshape(3, _ROWS, h // _ROWS, _COLS, w // _COLS)
                             .mean((0, 2, 4)).cpu().numpy())
    scores = metrics.per_view_scores()
    psnr = np.minimum(np.asarray(scores['PSNR']), 99.)
    ssim = np.asarray(scores['SSIM'])
    if not (np.isfinite(psnr).all() and np.isfinite(ssim).all()):
        raise ValueError('Invalid image metrics')
    return psnr, ssim, _windows(np.stack(cells), 255. ** 2)


def _strong_tracks(xyz, observations, centers):
    """Require three views and at least 1.5 degrees RMS ray spread.

    Use chord lengths on the unit sphere. Repeated frames taken from the
    same camera center add observations but no triangulation baseline.
    """
    count = np.zeros(len(xyz), np.int32)
    rays = np.zeros_like(xyz, dtype=np.float64)
    for center, ids in zip(centers, observations):
        v = xyz[ids] - center
        v /= np.maximum(np.linalg.norm(v, axis=1, keepdims=True), 1.e-10)
        rays[ids] += v
        count[ids] += 1
    spread = 2 * (1 - np.linalg.norm(rays, axis=1) / np.maximum(count, 1))
    return (count >= 3) & (spread >= np.deg2rad(1.5) ** 2)


def _targets(keys, poses, xyz, ids, patches, fov):
    """Rank poor patches and suppress nearby timestamps and 3D locations."""
    centers = -np.einsum('nji,nj->ni', poses[:, :, :3], poses[:, :, 3])
    if xyz is None:
        xyz = np.empty((0, 3))
    if ids is not None:
        observations = [np.unique(row[(row >= 0) & (row < len(xyz))]) for row in ids]
        strong = _strong_tracks(xyz, observations, centers)
    else:
        # Older exports lack feature tracks. Frustum projection can include
        # occluded points, so do not report these as actual observations.
        sample = np.arange(0, len(xyz), max(1, (len(xyz) + 16383) // 16384))
        observations = [sample] * len(keys)
        strong = None

    candidates = []
    span = _SPAN / np.array([_COLS, _ROWS])
    for i, (frame, pose, obs, windows) in enumerate(zip(keys, poses, observations, patches)):
        if i % 32 == 0:
            handoff.pump()
        r, t = pose[:, :3], pose[:, 3]
        cam = xyz[obs] @ r.T + t
        good = (cam[:, 2] > 1.e-6) & (np.abs(cam[:, :2]) < cam[:, 2:] * fov * .5).all(1)
        cam, obs = cam[good], obs[good]
        uv = .5 + cam[:, :2] / (cam[:, 2:] * fov)
        fallback = float(np.median(cam[:, 2])) if len(cam) else None
        # A small pool per view lets geometry break ties between bad patches.
        for k in windows.argsort(axis=None)[:4]:
            y, x = np.unravel_index(k, windows.shape)
            db = float(windows[y, x])
            if db >= 30:
                break
            lo = np.array([2 * x / _COLS, 2 * y / _ROWS])
            hi = lo + span
            mask = ((uv >= lo) & (uv < hi)).all(1)
            n = int(mask.sum())
            depth = float(np.median(cam[mask, 2])) if n else fallback
            point = None
            radius = 0.
            if depth is not None:
                ray = np.r_[((lo + hi) * .5 - .5) * fov, 1.]
                point = centers[i] + depth * (ray @ r)
                radius = depth * np.linalg.norm(span * fov) * .5

            reliable = int(strong[obs[mask]].sum()) if strong is not None else None
            sparse = n < 8
            narrow = reliable is not None and reliable < max(4, n * .2)
            # Only boost low-support regions with actual photometric error.
            # Smooth, well-reconstructed walls may have no SIFT points.
            if sparse or narrow:
                reason = ('局部特征点少，带上周围纹理缓慢横移补拍' if sparse else
                          '多角度观测少，保持框内区域居中并向侧面移动补拍')
            else:
                reason = '局部渲染误差大，保持画面重叠，靠近后慢速补拍'
            priority = (30 - db) * (1.25 if sparse or narrow else 1.)
            target = dict(frame=int(frame), box=np.r_[lo, hi].round(6).tolist(),
                          issue='coverage' if sparse else 'baseline' if narrow else 'photo',
                          psnr=round(db, 2), points=n, strong_points=reliable, reason=reason)
            candidates.append((priority, point, radius, target))

    gap = max(2, min(15, round(len(keys) * .03)))
    kept = []
    for _, p, radius, target in sorted(candidates, key=lambda c: -c[0]):
        if any(abs(target['frame'] - old['frame']) < gap or
               (p is not None and q is not None and np.linalg.norm(p - q) < max(radius, size))
               for q, size, old in kept):
            continue
        kept.append((p, radius, target))
        if len(kept) == 5:
            break
    return [target for _, _, target in kept]


def _renderer(root, ply_dir):
    from viewer import Renderer

    if ply_dir is None:
        return Renderer.from_run(root, trained=handoff.model(root))
    # Renderer eagerly loads its archive. Expose a second model at the same
    # evaluation poses without copying or changing either input directory.
    gs = Path(ply_dir).resolve(strict=True)
    if not (gs / 'onlinegs.ply').is_file():
        gs = gs / 'gs'
    with TemporaryDirectory(prefix='stream-quality-') as tmp:
        folder = Path(tmp)
        for name in ('trajectory.npz', 'run.json', 'map.npz'):
            if (root / name).is_file():
                (folder / name).symlink_to((root / name).resolve())
        (folder / 'gs').symlink_to(gs, target_is_directory=True)
        return Renderer.from_run(folder)


def scan(model_dir: Path, images: list[Path], ply_dir=None, *, training=False) -> dict:
    """Collect phone quality or evaluate a model at archived cameras.

    Comparison and benchmark callers always use final renders. Only the
    worker publishing the current timeline opts into training observations.
    """
    root = Path(model_dir)
    with np.load(root / 'trajectory.npz', allow_pickle=False) as traj:
        intrinsics, poses = traj['intrinsics'], traj['final']
        keep = np.isfinite(poses).all((1, 2))
        if 'registered' in traj.files:
            keep &= traj['registered'].astype(bool)
        frames = traj['frame_ids'] if 'frame_ids' in traj else np.arange(len(poses))
        keys = tuple(map(int, frames[keep]))
        poses = np.ascontiguousarray(poses[keep], dtype=np.float64)
    if not keys or len(set(keys)) != len(keys) or min(keys) < 0 or max(keys) >= len(images):
        raise ValueError('Invalid offline camera IDs')

    values = _training_views(root, keys) if training and ply_dir is None else {}
    missing = [key for key in keys if key not in values]
    xyz = ids = None
    if missing:
        renderer = _renderer(root, ply_dir)
        try:
            sink = renderer.gs.sink
            if tuple(sink.frame_ids) != keys:
                raise ValueError('Mismatched renderer frame table')
            fov = np.array([sink.width, sink.height]) / sink.focal
            xyz = getattr(renderer.gs, 'prev_xyz', None)
            measured = _measure(renderer, images, intrinsics, missing)
            for frame, p, s, w in zip(missing, *measured, strict=True):
                values[frame] = (None, p, s, w)
        finally:
            renderer.close()
    else:
        # The saved focal is already rectified. Do not import the renderer,
        # load the PLY or open any JPEG when all frames were observed.
        meta = json.loads((root/'gs'/'onlinegs.json').read_text())
        fov = np.array([meta['width'], meta['height']]) / meta['focal']

    if (root / 'map.npz').exists():
        with np.load(root / 'map.npz', allow_pickle=False) as data:
            if xyz is None:
                xyz = data['xyz']
            if 'ids' in data.files:
                ids = data['ids']
                if len(ids) == len(keep) and not keep.all():
                    ids = ids[keep]
                if ids.ndim != 2 or len(ids) != len(keys):
                    raise ValueError('Expected one SfM observation row per offline camera')

    steps, psnr, ssim, patches = zip(*(values[key] for key in keys))
    rows = [dict(frame=key, psnr=round(float(p), 3), ssim=round(float(s), 5),
                 worst_patch_psnr=round(float(w.min()), 3))
            for key, p, s, w in zip(keys, psnr, ssim, patches, strict=True)]
    for row, step in zip(rows, steps):
        if step is not None:
            row['step'] = step
    measured = [step for step in steps if step is not None]
    source = 'final_render' if not measured else 'mixed' if missing else 'training_rgb'
    timing = dict(step_min=min(measured), step_max=max(measured)) if measured else {}
    return dict(views=len(rows), source=source, training_views=len(measured), final_views=len(missing),
                mean_psnr=round(float(np.mean(psnr)), 3),
                mean_ssim=round(float(np.mean(ssim)), 5), per_view=rows,
                reference='training_views', support='tracks' if ids is not None else 'projection',
                targets=_targets(keys, poses, xyz, ids, patches, fov), **timing)
