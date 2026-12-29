"""Offline export API shared by command-line jobs and the service.

Install an alternative trainer with register_backend("method", train). A
trainer receives the ordered file list and keyword arguments video, progress.
It can use instantmap.sfm.reconstruct or share images with a custom mapper.
Its result owns the refined geometry and implements save(out, cache).
Geometry-aware loss terms can read model.ids, xy, xyz, errors and track_lengths
directly before training without depending on the web service or COLMAP files.
"""
from __future__ import annotations
from pathlib import Path
from time import perf_counter
from typing import Callable, Protocol

import numpy as np

from ..sfm import reconstruct, write_colmap
from ..sfm.offline import image_paths
from .pipeline import check_distortion, zipdepth_options
from ..instantgs.gaussian import export_gaussians, write_json


class Result(Protocol):
    model: object
    metrics: dict

    def save(self, out: Path, cache: Path) -> None: ...


Progress = Callable[[str, float, str], None]


class Trainer(Protocol):
    def __call__(self, paths: list[Path], *, video: bool, progress: Progress) -> Result: ...


_trainers: dict[str, Trainer] = {}


def register_backend(name: str, train: Trainer):
    """Register a trusted process-local trainer. Names never trigger arbitrary imports."""
    if not name or name in ('instantgs', 'instantpgsr') or name in _trainers or not callable(train):
        raise ValueError(f'Invalid or occupied trainer name {name!r}')
    _trainers[name] = train


def resolve_backend(name):
    """Resolve a built-in, embedded or explicitly installed trainer."""
    if name == 'instantgs':
        from ..instantgs import train
        return train
    if name == 'instantpgsr':
        from ..instantpgsr import train
        return train
    if name in _trainers:
        return _trainers[name]
    from importlib.metadata import entry_points
    entries = list(entry_points(group='instantmap.trainers', name=name))
    if len(entries) != 1:
        raise ValueError(f'Expected one installed trainer named {name!r}, found {len(entries)}')
    train = entries[0].load()
    register_backend(name, train)
    return train


def _write_preview(model, cache, names):
    original = {name: i for i, name in enumerate(names)}
    ids = np.asarray([original[name] for name in model.names], dtype=np.int32)
    np.savez(cache/'trajectory.npz', final=model.w2c, frame_ids=ids, names=model.names,
             registered=np.ones(len(ids), dtype=np.bool_), intrinsics=model.intrinsics)
    np.savez(cache/'map.npz', xyz=model.xyz, rgb=model.rgb, ids=model.ids)
    return ids


def run(images: Path, out: Path, *, mode: str, video: bool = False,
        progress: Progress | None = None, backend: str = 'instantgs', geometry: bool = False,
        pgsr_preset: str | None = None, zipdepth: bool = False, zipdepth_weight: float | None = None,
        zipdepth_patch: float | None = None, pgsr_distortion: float | None = None,
        review: dict | None = None) -> dict:
    """Build an empty output folder. total_s is compute, wall_s includes export."""
    options = zipdepth_options(mode, backend, zipdepth, zipdepth_weight, zipdepth_patch)
    if pgsr_distortion is not None:
        check_distortion(mode, backend, pgsr_distortion)
        options['distortion'] = pgsr_distortion
    out = Path(out)
    out.mkdir(parents=True, exist_ok=True)
    if any(out.iterdir()):
        raise FileExistsError('The reconstruction directory must be empty')
    if pgsr_preset is not None and (mode != 'gs' or backend != 'instantpgsr' or pgsr_preset not in ('fast', 'full')):
        raise ValueError('Select --backend instantpgsr with the fast or full preset')
    begin = perf_counter()
    notify = progress or (lambda *args: None)
    paths = image_paths(images)
    names = [p.name for p in paths]
    excluded = set()
    if review is not None and 'names' in review:
        excluded = set(review['excluded'])
        active = [i for i in range(len(review['names'])) if i not in excluded]
        if [review['names'][i] for i in active] != names:
            raise ValueError('The source files changed during reconstruction')
        names = review['names']
    if mode == 'sfm':
        model, data = reconstruct(images, video=video, progress=notify)
        result = None
    elif mode == 'gs':
        train = resolve_backend(backend)
        if geometry and backend!='instantgs':
            raise ValueError('Geometry constraints require the InstantGS backend')
        if geometry:
            options['geometry'] = True
        if pgsr_preset is not None:
            options['preset'] = pgsr_preset
        result = train(paths, video=video, progress=notify, **options)
        model, data = result.model, dict(result.metrics)
        data.update(backend=backend)
    else:
        raise ValueError('Expected mode sfm or gs')

    notify('export', .82, 'COLMAP')
    start = perf_counter()
    write_colmap(model, out/'sparse'/'0')
    cache = out/'.instantmap'
    cache.mkdir(mode=0o700)
    frame_ids = _write_preview(model, cache, names)
    # A CLI reconstruction opened in the desktop must resolve the same inputs
    # as a GUI job, even when the selected directory is several levels deep.
    directory = str(Path(images).resolve()) if review is None else review['directory']
    write_json(cache/'inputs.json', dict(names=names, excluded=sorted(excluded), directory=directory))
    data.update(geometry=geometry, manually_excluded=sorted(excluded),
                received=len(names), active_inputs=len(paths))
    if excluded:
        data['excluded_frame_ids'] = [active[i] for i in data.get('excluded_frame_ids', [])]
    if result is not None:
        notify('export', .9, backend)
        result.save(out, cache)
    data.update(export_s=perf_counter()-start, wall_s=perf_counter()-begin,
                gssink=dict(world_scale=1.))
    scene = getattr(result, 'scene', None)
    if scene is not None and backend in ('instantgs', 'instantpgsr'):
        # Collect scores while the worker still owns the rectified references.
        from .view_quality import score_training_views
        notify('quality', .97, backend)
        begin_score = perf_counter()
        try:
            quality = score_training_views(scene, frame_ids)
            write_json(cache/'quality.json', quality)
            data['view_quality'] = {k: v for k, v in quality.items() if k != 'per_view'}
        except Exception:
            import traceback
            traceback.print_exc()  # An optional score failure must not discard the trained model.
        data.update(quality_s=perf_counter()-begin_score, wall_s=perf_counter()-begin)
    write_json(cache/'run.json', data)
    write_json(out/'metrics.json', data)
    notify('export', 1., 'Complete')
    return data


__all__ = ['run', 'export_gaussians', 'register_backend', 'Trainer', 'Result']
