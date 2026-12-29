"""An isolated phone rebuild using original photos, on a single GPU.

The parent passes a completed recording and a fresh private output directory.
No streaming poses, tracks, intrinsics or Gaussians enter reconstruction.
"""
import argparse
from contextlib import nullcontext
import gc
import json
import os
import handoff
from pathlib import Path
from tempfile import TemporaryDirectory
import time
from archive_images import pictures
from memory_guard import cuda_oom
from instantmap.sfm.offline.native import _recoverable as connected_subset
from pose_review import SfmFailure, check_cameras, review
from view_quality import exclusions


def link_directory(prefix, count):
    """Temporary private index of validated images, never a copy of the pixels.

    A cluster may configure TMPDIR on a NAS. Creating and unlinking thousands
    of links there can take longer than the actual SfM solve. Keep the small
    index in local tmpfs when available, without crowding a small /dev/shm.
    """
    try:
        fs = os.statvfs('/dev/shm')
        if (fs.f_bavail * fs.f_frsize >= (16 << 20) + 8192 * count
                and fs.f_favail > count + 64):
            return TemporaryDirectory(prefix=prefix, dir='/dev/shm')
    except OSError:
        pass
    return TemporaryDirectory(prefix=prefix)


def write_json(path, values):
    pending = path.with_suffix('.pending')
    pending.write_text(json.dumps(values, indent=2, allow_nan=False) + '\n')
    pending.replace(path)


def timeline_quality(scan, out, images):
    if (out/'training_quality.npz').is_file():
        return scan(out, images, training=True)
    return scan(out, images)


class Rejected(Exception):
    """Invalid capture history or inputs, without a geometry diagnosis."""


def report_failure(out, error):
    """Publish a typed rejection before cleanup. Keep the CUDA traceback in worker.log."""
    if cuda_oom(error):
        write_json(out/'rejected.json', dict(code='CUDA_OOM', reason='显存不足，请释放显存后重试。'))
    elif isinstance(error, SfmFailure):
        write_json(out/'rejected.json', dict(code='SFM_FAILED', reason=error.reason))
        raise SystemExit(str(error))
    elif isinstance(error, Rejected):
        write_json(out/'rejected.json', dict(reason=str(error)))
        raise SystemExit(str(error))


def retry_subset(error, paths, sfm):
    """Recover only from known geometry failures. Preserve CUDA and training errors."""
    if cuda_oom(error):
        return None
    if isinstance(error, SfmFailure):
        return [p for p in paths if p.name not in error.excluded]
    text = str(error)
    if text.startswith(('Disconnected views', 'Rotation averaging failed', 'Unobserved image')):
        return connected_subset(error, paths, sfm)
    if text in ('Invalid camera centers', 'Degenerate scene radius', 'Nonfinite BA output'):
        # These stages can fail before the pre-training check. Only use rows
        # unambiguously linked to the current solve's input order.
        tb = error.__traceback__
        while tb.tb_next:
            tb = tb.tb_next
        data = tb.tb_frame.f_locals
        model = data.get('model')
        poses = (data.get('C') if text == 'Invalid camera centers' else
                 data.get('T') if text == 'Nonfinite BA output' else getattr(model, 'w2c', None))
        if poses is not None and len(poses) == len(paths):
            import numpy as np
            return [p for p, row in zip(paths, poses) if np.isfinite(row).all()]
        return []
    if text.startswith(('No geometrically verified pairs', 'No verified correspondences',
                        'No reconstruction', 'No connected tracks', 'No valid triangulated points',
                        'Empty track set', 'No coupling tracks', 'Insufficient tracks after filtering',
                        'Inconsistent triangulation or missing images', 'Invalid refined geometry',
                        'Invalid SIMPLE_RADIAL intrinsics', 'Non-monotonic radial mapping',
                        'Principal point outside frame', 'Joint refinement failed')):
        return []
    return None


def refit_supervision(options):
    if options['backend'] == 'instantgs':
        return nullcontext((None, dict(backend='instantgs')))
    from instantmap.instantpgsr.trainer import supervision
    return supervision(version='v2', preset=options.get('pgsr_preset', 'fast'),
                       distortion=options.get('pgsr_distortion'),
                       zipdepth=options.get('zipdepth', False),
                       zipdepth_weight=options.get('zipdepth_weight'),
                       zipdepth_patch=options.get('zipdepth_patch'), progress=lambda *args: None)


def solve_once(folder, joint10, options, frames):
    # Profile callbacks are scoped to one attempt, including a failed retry.
    # They never alter the solver, the GS training schedule or the input arrays.
    from geometry_filter import configure
    profile = joint10.Profile()
    profile.training_quality = 'patches'
    configure(profile)
    report = {}
    correct = getattr(profile, 'correct', None)
    if correct:
        # The existing BA worker runs alongside GS. Check the final *camera*
        # residuals there instead of adding a serial pass after training.
        def corrected(*args):
            model = correct(*args)
            report['sfm_review'] = review(model, frames)
            return model
        profile.correct = corrected
    with refit_supervision(options) as (prior, metadata):
        def prepare(scene, model):
            check_cameras(model)
            if prior is not None:
                prior(scene, model)
        profile.prepare_prior = prepare
        try:
            scene, model, log = joint10.j.reconstruct(
                folder, profile=profile, eval_views=False,
                iterations=1000, resolution=1, pose_steps=5, switch=128, world_scale=10.)
        finally:
            del profile.prepare_prior
    if model is not None and 'sfm_review' not in report:
        report['sfm_review'] = review(model, frames)
    log.update(metadata, **report)
    return scene, model, log


def reconstruct(paths, joint10, *, excluded=frozenset()):
    from phone_refit import selected
    options = selected()
    frames = {p.name: i for i, p in enumerate(paths) if i not in excluded}
    current = [p for p in paths if p.name in frames] if excluded else paths
    retries = []
    while True:
        start = time.perf_counter()
        try:
            with link_directory('instantmap-retry-', len(current)) as tmp:
                folder = current[0].parent
                if retries or excluded:
                    # Keep original names so all variants use the same timeline.
                    folder = Path(tmp) / 'images'
                    folder.mkdir()
                    for path in current:
                        (folder / path.name).symlink_to(path.absolute())
                return (*solve_once(folder, joint10, options, frames), retries)
        except (RuntimeError, ValueError) as error:
            subset = retry_subset(error, current, joint10.sfm10)
            if subset is None:
                raise
            # Count against the original capture, not a shrinking subset.
            # A minority component cannot stand in for a completed scene.
            if len(retries) >= 2 or not max(3, len(frames) // 2 + 1) <= len(subset) < len(current):
                if isinstance(error, SfmFailure):
                    raise
                raise SfmFailure('无法建立稳定的相机轨迹，请保持画面重叠，从纹理清晰的位置缓慢横移拍摄。') from error
            reason = 'unreliable poses' if isinstance(error, SfmFailure) else str(error).split(' [', 1)[0]
        # Exit the except block to release the discarded model and CUDA buffers.
        joint10.sfm10.close()
        gc.collect()
        joint10.j.torch.cuda.empty_cache()
        retry = dict(reason=reason, input=len(current), retained=len(subset),
                     elapsed_s=time.perf_counter() - start)
        retries.append(retry)
        print('v10 retry', json.dumps(retry), flush=True)
        current = subset


def export(out, paths, scene, model, log, j):
    np = j.np
    t = log['v6']
    n = len(model.names)
    frames = {p.name: i for i, p in enumerate(paths)}
    ids = np.array([frames[name] for name in model.names], dtype=np.int32)
    if (len(set(ids)) != n or t['train_views'] != n or t['test_views'] or
            model.w2c.shape != (n, 3, 4) or model.intrinsics.shape != (4,) or
            (model.width, model.height) != (1280, 720) or
            not np.isfinite(model.w2c).all() or not np.isfinite(model.xyz).all()):
        raise ValueError('Invalid v10 result or camera split')
    focal = j.shared_rgb.camera_focal(model.width, model.height, model.intrinsics)
    g = scene.gaussians
    if not len(g.get_xyz) or not j.torch.isfinite(g.get_xyz).all().item():
        raise ValueError('Invalid Gaussian geometry')
    # joint6.reconstruct already applies the same world scale to both the final
    # point coordinates and the translations. The renderer must not do it again.
    np.savez(out / 'trajectory.npz', final=model.w2c, frame_ids=ids, names=model.names,
             registered=np.ones(n, dtype=np.bool_), intrinsics=model.intrinsics)
    np.savez(out / 'map.npz', xyz=model.xyz, rgb=model.rgb, ids=model.ids)
    from instantmap.sfm import write_colmap
    write_colmap(model, out/'sparse'/'0')
    dest = out / 'gs'
    dest.mkdir(mode=0o700)
    g.save_ply(str(dest / 'onlinegs.ply'))
    handoff.retain(out, g)
    training = dict(backend=log.get('backend', 'instantgs'))
    if training['backend'] == 'instantpgsr':
        from instantmap.instantpgsr.trainer import save_first_planes
        training['pgsr'] = log['pgsr']
        if 'zipdepth' in log:
            training['zipdepth'] = log['zipdepth']
        save_first_planes(scene, model, out)
    meta = dict(steps=int(t['iterations']), gaussians=len(g.get_xyz),
                width=int(model.width), height=int(model.height), extent=float(scene.cameras_extent),
                focal=float(focal), train_views=n, holdout_views=0, ply='onlinegs.ply', **training)
    write_json(dest / 'onlinegs.json', meta)
    measurements = getattr(scene, 'view_quality', None)
    if measurements:
        try:
            from quality_scan import save_training_views
            save_training_views(out, measurements, ids)
        except Exception:
            import logging
            logging.exception('Training observations unavailable, falling back to final renders')
    # Keep the BA time separately. It overlaps the first GS steps.
    return dict(version=10, geometry_constraints=log.get('constraints',[]), received=len(paths), registered=n, mapped=n, points=len(model.xyz),
                excluded_frame_ids=log['sfm_review']['rejected_ids'], sfm_review=log['sfm_review'],
                gaussians=meta['gaussians'], steps=meta['steps'], gssink=dict(world_scale=1.0),
                sfm_s=float(t['sfm']), prep_s=float(t['prep']), gs_s=float(t['train']),
                pose_s=float(t['pose']), total_s=float(t['total']), reproj_px=float(log['reproj']),
                sfm_stages_s={k: float(v) for k, v in log['times'].items()}, **training)


def main(argv=None):
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--capture', type=Path, required=True)
    p.add_argument('--exclude', type=json.loads, default=[])
    p.add_argument('--out', type=Path, required=True)
    args = p.parse_args(argv)
    os.umask(0o077)
    start_read = time.perf_counter()
    paths = pictures(args.capture)
    excluded = exclusions(args.exclude, len(paths))
    args.out.mkdir(mode=0o700, exist_ok=False)
    visible = os.environ.get('CUDA_VISIBLE_DEVICES', '').strip()
    if not visible or ',' in visible:
        raise RuntimeError('Select exactly one GPU for the offline worker')
    print('v10 inputs', len(paths), 'GPU', visible, flush=True)
    from phone_refit import activate
    activate()
    import joint10
    j = joint10.j
    if j.torch.cuda.device_count() != 1:
        raise RuntimeError('Expected one visible CUDA device')
    try:
        j.setup()
        with j.torch.no_grad():
            read_s = time.perf_counter() - start_read
            scene, model, log, retries = reconstruct(paths, joint10, excluded=excluded)
            start = time.perf_counter()
            result = export(args.out, paths, scene, model, log, j)
            result.update(manually_excluded=sorted(excluded), active_inputs=len(paths)-len(excluded))
            result['input_setup_s'] = read_s
            result['retries'] = retries
            result['retry_s'] = sum(r['elapsed_s'] for r in retries)
            result['sfm_s'] += result['retry_s']
            result['total_s'] += result['retry_s']
            result['export_s'] = time.perf_counter() - start
    except Exception as error:
        report_failure(args.out, error)
        raise
    finally:
        joint10.sfm10.close()
        j.engine.close()
    write_json(args.out / 'run.json', result)
    handoff.publish(args.out, result, write_json)
    del scene, model
    gc.collect()
    j.torch.cuda.empty_cache()
    try:
        from quality_scan import scan
        quality = timeline_quality(scan, args.out, paths)
        write_json(args.out / 'quality.json', quality)
        print('quality', quality['mean_psnr'], quality['mean_ssim'], flush=True)
    except Exception:
        import logging
        logging.exception('No quality scan, keeping offline result')
    print('v10 complete', json.dumps(result), flush=True)


if __name__ == '__main__':
    try:
        main()
    finally:
        handoff.finish()
