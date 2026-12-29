"""Training-view scores and non-destructive, source-indexed offline edits."""
from dataclasses import dataclass, replace
import json
import math
from pathlib import Path
import shutil

import numpy as np

from .storage import result_cache
from .pipeline import IMAGES


def _indices(values, n):
    if (not isinstance(values, list) or len(values) > n or
            any(type(i) is not int or not 0 <= i < n for i in values) or
            len(set(values)) != len(values)):
        raise ValueError('Invalid source frame IDs')
    return set(values)


def _names(folder):
    return sorted(p.name for p in folder.iterdir()
                  if p.suffix.lower() in IMAGES and p.is_file())


@dataclass
class Inputs:
    """names never shrinks. A frame ID indexes the original, sorted file list."""
    folder: Path
    names: list[str]
    excluded: set[int]
    bundled: bool

    def selected(self):
        return [name for i, name in enumerate(self.names) if i not in self.excluded]

    def manifest(self):
        return dict(names=self.names, excluded=sorted(self.excluded),
                    directory=None if self.bundled else str(self.folder))

    def without(self, frames, registered):
        drop = _indices(frames, len(self.names))
        if not drop or not drop <= set(registered) or drop & self.excluded:
            raise ValueError('Select registered cameras from the current model')
        if len(registered) - len(drop) < 3:
            raise ValueError('Keep at least three registered cameras')
        return replace(self, excluded=self.excluded | drop)

    def link(self, target):
        target.mkdir()
        for name in self.selected():
            (target/name).symlink_to((self.folder/name).resolve(strict=True))

    def copy_samples(self, target):
        """A filtered movie still owns its JPEGs and original timestamps."""
        dest = target/'images'
        dest.mkdir()
        for name in self.selected():
            shutil.copyfile(self.folder/name, dest/name)
        index = self.folder.parent/'frames.json'
        if index.is_file() and not index.is_symlink():
            data = json.loads(index.read_text())
            keep = set(self.selected())
            data['frames'] = [row for row in data['frames'] if row['name'] in keep]
            (target/'frames.json').write_text(json.dumps(data))


def registered_views(root):
    with np.load(result_cache(root)/'trajectory.npz', allow_pickle=False) as traj:
        keys = traj['frame_ids'].tolist()
        names = traj['names'].tolist() if 'names' in traj else [f'{i:08d}.jpg' for i in keys]
    _indices(keys, 4096)
    return dict(zip(keys, names, strict=True))


def sources(storage, root, metrics, registered, hint=None):
    """Revalidate roots, including after a move, restart or policy change.

    Phone and video exports have local images. Older directory exports can be
    relinked explicitly if every registered name still matches its source ID.
    """
    cache = result_cache(root)
    path = cache/'inputs.json'
    spec = json.loads(path.read_text()) if path.is_file() else {}
    directory = spec.get('directory')
    bundled = directory is None and (root/'images').is_dir()
    if bundled:
        folder = root/'images'
        if folder.is_symlink() or any(p.is_symlink() for p in folder.iterdir()):
            raise ValueError('Unexpected link in exported images')
    else:
        if directory:
            # A revoked or missing path must not silently select another
            # directory with the same basename and numbered photographs.
            try:
                folder = storage.source(directory)
            except (OSError, ValueError):
                if not hint:
                    raise
                folder = storage.source(hint)
        elif hint:
            folder = storage.source(hint)
        else:
            # Earlier CLI exports only recorded an input label.
            label = metrics.get('input_name')
            if not label or Path(label).name != label or label in ('.', '..'):
                raise ValueError('Choose the original image directory')
            candidates = {p if p.name == label else p/label for p in storage.roots}
            matches = [p for p in candidates if p.is_dir()]
            if len(matches) != 1:
                raise ValueError('Choose the original image directory')
            folder = storage.source(matches[0])
        if not folder.is_dir():
            raise ValueError('Choose the original image directory')
    names = spec.get('names') or _names(folder)
    if (not isinstance(names, list) or not 3 <= len(names) <= 4096 or
            any(not isinstance(s, str) or Path(s).name != s or Path(s).suffix.lower() not in IMAGES
                or '\x00' in s or '\\' in s for s in names) or names != sorted(set(names))):
        raise ValueError('Invalid archived source names')
    excluded = _indices(spec.get('excluded', metrics.get('manually_excluded', [])), len(names))
    if any(i >= len(names) or names[i] != name or i in excluded for i, name in registered.items()):
        raise ValueError('Source names do not match this reconstruction')
    if not spec and metrics.get('received', len(names)) != len(names):
        raise ValueError('Unexpected source image count')
    inputs = Inputs(folder, names, excluded, bundled)
    if any(not (folder/name).is_file() for name in inputs.selected()):
        raise ValueError('Missing source images')
    return inputs


def replay_options(metrics):
    """Reapply the selected scene's trainer, including explicitly zero weights."""
    mode = metrics['mode']
    options = dict(mode=mode, video=bool(metrics.get('video')))
    if mode == 'gs':
        backend = metrics.get('backend', 'instantgs')
        # Phone exports can include a geometry filter log for either trainer.
        # Only InstantGS accepts the offline geometry option.
        geometry = metrics.get('geometry', metrics.get('geometry_constraints'))
        options.update(backend=backend, geometry=backend == 'instantgs' and bool(geometry))
        if backend == 'instantpgsr':
            pg = metrics.get('pgsr') or {}
            if pg.get('preset') in ('fast', 'full'):
                options['pgsr_preset'] = pg['preset']
            if 'distortion' in pg:
                options['pgsr_distortion'] = pg['distortion']
            depth = metrics.get('zipdepth')
            if depth:
                options['zipdepth'] = True
                for key in ('weight', 'patch'):
                    if key in depth:
                        options['zipdepth_'+key] = depth[key]
    return options


def _score(frame, row):
    """Validate a measured RGB pair. No aggregate or neighbouring scores."""
    if not isinstance(row, dict):
        return None
    p, s = row.get('psnr'), row.get('ssim')
    if any(isinstance(v, bool) or not isinstance(v, (float, int, np.floating, np.integer))
           or not math.isfinite(v) for v in (p, s)):
        return None
    step = row.get('step')
    if step is not None and (isinstance(step, bool) or not isinstance(step, (int, np.integer)) or step <= 0):
        return None
    value = dict(frame=int(frame), psnr=round(float(p), 3), ssim=round(float(s), 5))
    if step is not None:
        value['step'] = int(step)
    return value


def coverage(rows, count):
    """Each training sample carries its iteration. Other rows use the final model."""
    steps = [row['step'] for row in rows if 'step' in row]
    source = None
    if rows:
        source = 'final_render' if not steps else 'training_rgb' if len(steps) == len(rows) else 'mixed'
    summary = dict(source=source, reference='training_views', views=len(rows), registered=count,
                   training_views=len(steps), final_views=len(rows)-len(steps))
    if steps:
        summary.update(step_min=min(steps), step_max=max(steps))
    return summary


def cached_scores(root, registered):
    path = result_cache(root)/'quality.json'
    if not path.is_file() or path.is_symlink():
        return []
    entries = json.loads(path.read_text()).get('per_view', [])
    rows = {}
    for row in entries:
        if not isinstance(row, dict):
            continue
        frame = row.get('frame')
        if type(frame) is not int or frame not in registered:
            continue
        value = _score(frame, row)
        if value is not None:
            rows[frame] = value
    return [rows[i] for i in registered if i in rows]


def review(storage, root, metrics, hint=None):
    registered = registered_views(root)
    try:
        inputs = sources(storage, root, metrics, registered, hint)
    except (OSError, ValueError, TypeError, KeyError):
        inputs = None
    try:
        scores = cached_scores(root, registered)
    except (OSError, ValueError, TypeError, KeyError, AttributeError, OverflowError):
        scores = []
    report = dict(scores=scores, can_exclude=bool(inputs and len(registered) > 3),
                  excluded=sorted(inputs.excluded) if inputs else metrics.get('manually_excluded', []),
                  **coverage(scores, len(registered)))
    if not inputs:
        report['reason'] = 'missing_inputs'
    elif len(registered) <= 3:
        report['reason'] = 'too_few'
    elif metrics.get('mode') != 'gs':
        report['reason'] = 'no_quality'
    return report, inputs, registered


def _rows(keys, metric):
    vectors = metric.per_view_scores()
    rows = []
    for frame, p, s in zip(keys, vectors['PSNR'], vectors['SSIM'], strict=True):
        value = _score(frame, dict(psnr=min(float(p), 99.), ssim=float(s)))
        if value is None:
            raise ValueError('Invalid image metrics')
        rows.append(value)
    return rows


def _render_missing(scene, frame_ids, missing):
    """Read rectified targets already resident in the training process."""
    import instantgs
    import torch
    from utils.image_utils import ImageMetrics, view_batches
    cameras = scene.train_cameras
    # The trainer shuffles indices. Keep the camera and its model row together.
    lookup = dict(zip(cameras.indices, cameras.cameras, strict=True))
    if set(lookup) != set(range(len(frame_ids))):
        raise ValueError('Incomplete training camera table')
    with torch.no_grad():
        render = instantgs.prepare_render_state(scene, .25)
        metric = ImageMetrics(None)
        for _, batch in view_batches([lookup[i] for i in missing], quiet=True):
            outputs = render.render_byte_images(batch)
            metric.add(zip(outputs, (v.original_image for v in batch), strict=True))
        return _rows([frame_ids[i] for i in missing], metric)


def score_training_views(scene, frame_ids):
    """Map the last observed training RGB per model row to original frame IDs.

    Older builds have no observation hook. Only render rows without a valid
    sample and keep the two measurement sources distinguishable in the export.
    """
    keys = list(map(int, frame_ids))
    rows = {}
    observed = getattr(scene, 'view_quality', None)
    if isinstance(observed, dict) and observed.get('source') == 'training_rgb':
        for row in observed.get('per_view') or []:
            i = row.get('index') if isinstance(row, dict) else None
            if (isinstance(i, bool) or not isinstance(i, (int, np.integer)) or not 0 <= i < len(keys)):
                continue
            frame = keys[i]
            value = _score(frame, row)
            if value and value.get('step', 0) > rows.get(frame, {}).get('step', 0):
                rows[frame] = value
    missing = [i for i, frame in enumerate(keys) if frame not in rows]
    if missing:
        try:
            for row in _render_missing(scene, keys, missing):
                rows[row['frame']] = row
        except Exception:
            if not rows:
                raise
            import logging
            logging.exception('Final-view scoring failed, retaining measured training views')
    per_view = [rows[key] for key in keys if key in rows]
    return dict(per_view=per_view, **coverage(per_view, len(keys)))


def score_archive(root, inputs, stopped):
    """Read-only fallback for older archives. Yield between small batches."""
    import cv2
    import torch
    from shared_rgb import rectify
    from utils.image_utils import ImageMetrics
    from viewer import Renderer
    cache = result_cache(root)
    with np.load(cache/'trajectory.npz', allow_pickle=False) as traj:
        intrinsics = traj['intrinsics']
    renderer = Renderer.from_run(cache)
    try:
        sink = renderer.gs.sink
        w, h = sink.width, sink.height
        width = min(w, 1600, int((6_291_456 * w/h)**.5))
        metric = ImageMetrics(None)
        for i, key in enumerate(sink.frame_ids):
            if stopped():
                return
            with torch.no_grad():
                raw = cv2.imread(str(inputs.folder/inputs.names[key]), cv2.IMREAD_COLOR|cv2.IMREAD_IGNORE_ORIENTATION)
                if raw is None or raw.shape != (h, w, 3):
                    raise ValueError('Missing reference image')
                refs, _ = rectify(torch.as_tensor(raw[None], device=sink.device), intrinsics, 1)
                rgb = renderer._draw(dict(frame=key, width=width))[0]
                if refs[0].shape != rgb.shape:
                    refs = torch.nn.functional.interpolate(refs.float(), size=rgb.shape[1:], mode='area').round().byte()
                metric.add([(rgb, refs[0])])
                torch.cuda.current_stream().synchronize()
            if i % 4 == 3:
                yield None
        yield _rows(sink.frame_ids, metric)
    finally:
        renderer.close()
