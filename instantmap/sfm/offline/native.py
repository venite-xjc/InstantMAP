"""Thin adapters to the global and time-ordered sparse solvers.

Only CUDA entry points import the native runtime. mappers, COLMAP I/O, GS
trainers and HTTP code can be distributed independently.
"""
import gc
from contextlib import contextmanager
from contextvars import ContextVar
from pathlib import Path
import tempfile
from time import perf_counter


_reuse = ContextVar('reuse_sfm_workspace', default=False)


@contextmanager
def session():
    """Reuse extractor scratch between serial requests. Never reuse input or poses."""
    import sfm10
    token = _reuse.set(True)
    try:
        yield
    finally:
        _reuse.reset(token)
        if not _reuse.get():
            sfm10.close()
            sfm10.engine.close()


def image_paths(images):
    root = Path(images).resolve(strict=True)
    paths = sorted(p for p in root.iterdir() if p.suffix.lower() in {'.jpg', '.jpeg', '.png'})
    if not 3 <= len(paths) <= 4096 or not all(p.is_file() for p in paths):
        raise ValueError(f'Expected 3 to 4096 JPEG or PNG files, found {len(paths)}')
    return paths


def connected_indices(n, pairs, excluded=()):
    """Largest verified connected component, with a stable tie-break."""
    neighbours = [set() for _ in range(n)]
    unseen = set(range(n)).difference(excluded)
    for a, b in pairs:
        if a in unseen and b in unseen:
            neighbours[a].add(b)
            neighbours[b].add(a)
    best = set()
    for i in range(n):
        if i in unseen:
            unseen.remove(i)
            todo = [i]
            found = {i}
            while todo:
                pending = neighbours[todo.pop()] & unseen
                unseen -= pending
                found |= pending
                todo.extend(pending)
            if len(found) > len(best):
                best = found
    return sorted(best)


def _component(paths, pairs, missing):
    excluded = [i for i, p in enumerate(paths) if p.name in missing]
    return [paths[i] for i in connected_indices(len(paths), pairs, excluded)]


def _recoverable(error, paths, native):
    # The pinned solver only reports the first 12 disconnected cameras. Its
    # graph and build frames retain the full public index arrays. Fail closed
    # if the native implementation changes rather than guessing which to drop.
    tail = error.__traceback__
    while tail.tb_next:
        tail = tail.tb_next
    frame = tail.tb_frame
    data = frame.f_locals
    if (frame.f_code is native.direct.graph.__code__
            and str(error).startswith(('Disconnected views ', 'Rotation averaging failed'))
            and len(data.get('files', ())) == len(paths) and 'pairs' in data):
        return _component(paths, data['pairs'], set(data.get('missing', ())))
    if (frame.f_code is native.memory_model.build.__code__ and str(error) == 'Unobserved image'
            and len(data.get('ids', ())) == len(paths)):
        return [p for p, ids in zip(paths, data['ids']) if (ids >= 0).any()]
    return []


def _native_sfm(folder, temporal):
    import sfm10
    if not temporal:
        return sfm10.reconstruct(folder)
    import sequence9
    cfg = sfm10.engine.config()
    sequence9.configure_sfm(cfg, span=9, cap=4608, cyclic=False, focal=0., fast=True)
    cfg.infra9 = cfg.gp9 = cfg.ba9 = True
    return sfm10.engine.reconstruct(folder, cfg)


def solve(paths, video, solver, progress):
    """Use one common retry policy for fused training and standalone SfM."""
    import sfm10
    temporal = bool(video)
    current = paths
    retries = []
    subsets = 0
    while True:
        label = 'sequence9' if temporal else 'global'
        progress('sfm', .08, label)
        start = perf_counter()
        success = False
        try:
            if current is paths:
                output = solver(paths[0].parent, temporal)
            else:
                with tempfile.TemporaryDirectory(prefix='instantmap-sfm-') as tmp:
                    folder = Path(tmp) / 'images'
                    folder.mkdir()
                    for path in current:
                        (folder / path.name).symlink_to(path.resolve(strict=True))
                    output = solver(folder, temporal)
            success = True
            return output, label, retries
        except (RuntimeError, ValueError, AssertionError) as error:
            reason = str(error).split(' [', 1)[0][:180]
            if temporal:
                # Always give the global solver the full sequence first.
                temporal, subset = False, paths
            else:
                if subsets >= 2:
                    raise
                subset = _recoverable(error, current, sfm10)
                if not 3 <= len(subset) < len(current):
                    raise
                subsets += 1
        finally:
            if not (success and _reuse.get()):
                sfm10.close()
                if label == 'sequence9':
                    sfm10.engine.close()
        gc.collect()
        retries.append(dict(solver=label, reason=reason, received=len(current),
                            retained=len(subset), elapsed_s=perf_counter()-start))
        current = subset


def metrics(model, log, paths, solver, retries, video):
    times = {key:float(value) for key, value in log['times'].items()}
    cost = sum(r['elapsed_s'] for r in retries)
    accepted = set(model.names)
    return dict(mode='sfm', video=bool(video), solver=solver,
                width=int(model.width), height=int(model.height), camera_model='SIMPLE_RADIAL',
                intrinsics=[float(x) for x in model.intrinsics],
                received=len(paths), registered=len(model.names), points=len(model.xyz),
                excluded_frame_ids=[i for i, p in enumerate(paths) if p.name not in accepted],
                sfm_s=cost+times['total'], sfm_stages_s=times, reproj_px=float(log['reproj']),
                total_s=cost+times['total'], steps=0, gaussians=0, gs_s=0.,
                retry_s=cost, retries=retries,
                **{k:log[k] for k in ('compression','pose_budget','ba_input','ba_work') if k in log})


def reconstruct(images, *, video=False, progress=None):
    """Return (host model, metrics). Does not write files or import any trainer.

    Images are lexicographically ordered. Temporal mode expects sequential
    filenames, attempts sparse temporal pairing and falls back to the global solver.
    Select the GPU before loading this process using CUDA_VISIBLE_DEVICES.
    """
    paths = image_paths(images)
    progress = progress or (lambda *args: None)
    (model, log), solver, retries = solve(paths, video, _native_sfm, progress)
    return model, metrics(model, log, paths, solver, retries, video)
