"""Rebuild all accepted captures, optionally adding a pickup, from original JPEGs.

The live preview and the previous PLY never enter the v10 solver. Their
coordinate systems are independent. We use the previous offline cameras
only for registration checks and comparing the two exported models.
"""
import argparse
import gc
import json
import logging
import os
import handoff
from pathlib import Path
from tempfile import TemporaryDirectory
from time import perf_counter as now

import numpy as np

from lineage import sources, archive, EXTRA, RUNS
from offline_worker import reconstruct, export, write_json, link_directory, reject_sfm, timeline_quality
from pose_review import SfmFailure
from view_quality import checked_ids, exclusions


class Rejected(Exception):
    pass


def centers(T):
    return -np.einsum('nji,nj->ni', T[:, :, :3], T[:, :, 3])


def fit(old, joint):
    """Robust similarity from corresponding W2C orientations and camera centers."""
    A, B = centers(old), centers(joint)
    radius = np.percentile(np.linalg.norm(A-np.median(A, axis=0), axis=1), 80)
    if len(A) < 3 or radius < 1.e-5:
        raise SfmFailure('原相机基线太短，无法稳定定位')
    R = old[:, :, :3].transpose(0, 2, 1) @ joint[:, :, :3]
    keep = np.ones(len(R), bool)
    for _ in range(5):
        u, _, v = np.linalg.svd(R[keep].sum(axis=0))
        Q = u @ np.diag([1., 1., np.linalg.det(u @ v)]) @ v
        angles = np.rad2deg(np.arccos(np.clip(((R*Q).sum((1, 2))-1)*.5, -1., 1.)))
        a, b = A[keep].mean(0), B[keep].mean(0)
        x = (B[keep]-b) @ Q.T
        scale = (x*(A[keep]-a)).sum() / max(1.e-15, (x*x).sum())
        offset = a - scale*(Q @ b)
        residual = np.linalg.norm(scale*(B @ Q.T)+offset-A, axis=1)/radius
        keep = (residual <= max(.004, 3*np.median(residual))) & (angles <= max(.2, 3*np.median(angles)))
        if np.sum(keep) < max(3, .75*len(A)):
            raise SfmFailure('重叠视角对齐不稳定，请从原机位缓慢移动补拍')
    stats = dict(anchors=len(A), inliers=int(keep.sum()), scale=float(scale),
                 center_p90=float(np.percentile(residual, 90)), angle_p90=float(np.percentile(angles, 90)))
    if not 0 < scale < 1.e6 or stats['center_p90'] > .045 or stats['angle_p90'] > 1.5:
        raise SfmFailure('新旧轨迹无法稳定对齐，请保持同一镜头和倍率')
    return Q, scale, offset, stats


def geometry(parent, model, old_count, total, *, excluded=frozenset()):
    """Validate the old/new bridge and express pickup cameras in the parent frame."""
    ids = np.array([int(Path(n).stem) for n in model.names], dtype=np.int32)
    fresh = ids >= old_count
    with np.load(parent/'trajectory.npz', allow_pickle=False) as prev:
        keys, P, K = prev['frame_ids'], prev['final'], prev['intrinsics']
    if excluded:
        keep = ~np.isin(keys, list(excluded))
        keys, P = keys[keep], P[keep]
    index = {int(k): i for i, k in enumerate(ids)}
    shared = np.isin(keys,ids)
    if len(index) != len(ids) or shared.sum()<max(3,.97*len(keys)):
        raise SfmFailure('新模型缺少原有相机，请先对准参考画面再继续移动')
    new_count = total-old_count-sum(i >= old_count for i in excluded)
    if fresh.sum() < max(3, .55*new_count):
        raise SfmFailure('注册的补拍图像不足，请带上更多原场景并缓慢移动')
    common = [index[k] for k in keys[shared]]
    seen = np.zeros(len(model.xyz)+1, dtype=bool)
    seen[model.ids[common]] = True
    seen[-1] = False
    new_tracks = model.ids[fresh]
    bridges = seen[new_tracks]
    support = int(np.unique(new_tracks[bridges]).size)
    linked = int((bridges.sum(axis=1) >= 8).sum())
    if support < 30 or linked < 2:
        raise SfmFailure('新旧场景的共同特征太少，请先重拍原视角再向外移动')
    Q, scale, offset, align = fit(P[shared], model.w2c[common])
    # X_parent = scale * Q @ X_child + offset. Transform only temporary
    # evaluation poses. The rebuilt Gaussian scene stays in its native frame.
    T = model.w2c[fresh].copy()
    T[:, :, :3] = T[:, :, :3] @ Q.T
    T[:, :, 3] = T[:, :, 3]*scale - T[:, :, :3] @ offset
    align.update(shared_points=support, linked_views=linked, focal_ratio=float(model.intrinsics[0]/K[0]),
                 rotation=Q.tolist(), offset=offset.tolist())
    if (not .97 <= align['focal_ratio'] <= 1.03 or not np.isfinite(T).all()
            or (model.width, model.height) != (1280, 720)):
        raise SfmFailure('相机参数变化过大，请保持同一镜头和倍率')
    return align, ids[fresh], T, model.intrinsics.copy()


def rebuild(parent, out, images, old_count, joint10, *, excluded=frozenset()):
    """A pure rerun has no old/new split, so it needs no alignment to the parent."""
    # A private, contiguous namespace avoids repeated 00000000.jpg names
    # across rounds. Keep original frame IDs even after a v10 subset retry.
    with link_directory('instantmap-pickup-', len(images)) as tmp:
        folder = Path(tmp)/'images'
        folder.mkdir()
        paths = [folder/f'{i:08}.jpg' for i in range(len(images))]
        for path, img in zip(paths, images):
            path.symlink_to(img.absolute())
        options = {'excluded': excluded} if excluded else {}
        scene, model, log, retries = reconstruct(paths, joint10, **options)
        start = now()
        ids = T = K = None
        if old_count is not None:
            align, ids, T, K = geometry(parent, model, old_count, len(images), **options)
        data = export(out, paths, scene, model, log, joint10.j)
        if data['steps'] != 1000:
            raise RuntimeError('Unexpected v10 schedule')
        retry_s = sum(r['elapsed_s'] for r in retries)
        data['sfm_s'] += retry_s
        data['total_s'] += retry_s
        data.update(rebuild='full_v10', retries=retries, retry_s=retry_s, export_s=now()-start)
        if old_count is None:
            data['rerun'] = True
        else:
            data.update(alignment=align, old_count=old_count, new_views=len(ids),
                        old_views=data['registered']-len(ids))
        return data, ids, T, K


def previous_views(parent, images, ids, T, K, scan):
    # Use the exact saved old poses, old intrinsics and reference images.
    # Both models see the pickup at the same pose and with the same new
    # intrinsics, so their rectified targets for these frames are identical.
    # Older archives had only final renders. New timelines may contain
    # training observations at different iterations, which cannot serve
    # as a baseline against a finished pickup model.
    old = None
    for name in ('quality_final.json', 'quality.json'):
        cache = parent/name
        if cache.is_file() and not cache.is_symlink():
            try:
                candidate = json.loads(cache.read_text())
                if (candidate.get('source', 'final_render') == 'final_render'
                        and candidate.get('per_view') and all('step' not in r for r in candidate['per_view'])):
                    old = candidate
                    break
            except (OSError, TypeError, ValueError, AttributeError):
                logging.warning('Ignoring unreadable comparison cache')
    if old is None:
        old = scan(parent, images)
    with TemporaryDirectory(prefix='pickup-eval-') as tmp:
        folder = Path(tmp)
        np.savez(folder/'trajectory.npz', frame_ids=ids, final=T, intrinsics=K)
        write_json(folder/'run.json', dict(gssink=dict(world_scale=1.)))
        fresh = scan(folder, images, ply_dir=parent)
    return old, fresh


def scores(old, fresh, after):
    by_id = {v['frame']:v for v in after['per_view']}

    def mean(rows):
        if not rows:
            raise ValueError('No comparable views')
        return dict(views=len(rows), **{k: round(float(np.mean([v[k] for v in rows])), 5)
                                        for k in ('psnr','ssim')})

    results = {}
    # Recovered previously unregistered views have no original score.
    # They enter the new quality report but not the paired comparison.
    for label, baseline in [('old', old), ('new', fresh)]:
        rows = [v for v in baseline['per_view'] if v['frame'] in by_id]
        results[label] = dict(before=mean(rows), after=mean([by_id[v['frame']] for v in rows]))
    results['original'] = results['old']['before']
    return results


def evaluate(parent, out, images, data, ids, T, K, begin):
    """Publish the new camera scores before the optional old/new comparison."""
    try:
        from quality_scan import scan
        after = timeline_quality(scan, out, images)
        write_json(out/'quality.json', after)
    except Exception:
        logging.exception('No quality scan, keeping published model')
        return
    if ids is None:
        return
    try:
        old, fresh = previous_views(parent, images, ids, T, K, scan)
        if after.get('source') in ('training_rgb', 'mixed'):
            # This slower, paired evaluation runs only for a real pickup,
            # after the UI already has its camera scores and guidance.
            after = scan(out, images)
            try:
                write_json(out/'quality_final.json', after)
            except OSError:
                logging.warning('Unable to cache final comparison scores for the next pickup')
        results = scores(old, fresh, after)
        data.update(comparison=results, checked_s=now()-begin)
        prior_scores = results['old']['before']
        if any(results['old']['after'][k] < prior_scores[k]-tol
               for k,tol in [('psnr',.5),('ssim',.01)]):
            data['quality_warning']='全量离线重建后原视角平均画质下降，可切换到上版离线对比'
        if (results['new']['after']['psnr'] <= results['new']['before']['psnr']
                or results['new']['after']['ssim'] < results['new']['before']['ssim']-.005):
            data['quality_warning']='全量离线重建后补拍视角的画质未改善，可切换到上版离线对比'
        write_json(out/'run.json', data)
        print('comparison', results, flush=True)
    except Exception:
        logging.exception('No pickup comparison, keeping current view scores')


def run(parent, out, cid, excluded=None):
    captures, images = sources(parent)
    # Version numbers count retrainings. Rerunning an existing capture set
    # adds a version but no capture, so len(captures) is no longer a version.
    source = json.loads((parent/'run.json').read_text())
    previous = source.get('resume_round', 0)
    old = checked_ids(source.get('manually_excluded', []), len(images))
    if type(previous) is not int or previous < len(captures)-1:
        raise Rejected('上一版离线重建的版本记录无效')
    boundary = None
    if cid is not None:
        if cid in captures:
            raise Rejected('补拍存档重复')
        boundary = len(images)
        images.extend(archive(EXTRA, cid))
        captures = [*captures, cid]
    if not 3 <= len(images) <= 4096:
        raise Rejected('离线重建需要 3 到 4096 张输入图像')
    selected = checked_ids([] if excluded is None else excluded, len(images))
    hidden = exclusions(sorted(old | selected), len(images), boundary)
    from phone_refit import activate
    activate()
    import joint10
    j = joint10.j
    if j.torch.cuda.device_count() != 1:
        raise RuntimeError('Full v10 rebuild requires one visible GPU')
    j.setup()
    begin = now()
    try:
        with j.torch.no_grad():
            data, ids, T, K = rebuild(parent, out, images, boundary, joint10, excluded=hidden)
    finally:
        joint10.sfm10.close()
        j.engine.close()
    gc.collect()
    j.torch.cuda.empty_cache()
    data.update(resume_round=previous+1, manually_excluded=sorted(hidden), active_inputs=len(images)-len(hidden))
    write_json(out/'run.json',data)
    write_json(out/'lineage.json',dict(captures=captures, parent=parent.parent.name))
    handoff.publish(out, data, write_json)
    print('v10 rebuild', data, flush=True)
    evaluate(parent, out, images, data, ids, T, K, begin)


def validate_paths(parent, out):
    """Only allow a fresh sibling version within the same capture archive."""
    capture, version, leaf = parent.relative_to(RUNS).parts
    if (parent.resolve(strict=True) != parent or out.resolve(strict=False) != out or
            out.parent.parent != RUNS/capture or leaf != 'model' or out.name != 'model' or
            not version.startswith(('v10-', 'resume-')) or
            not out.parent.name.startswith('resume-') or
            (parent/'rejected.json').exists() or
            any((parent/name).is_symlink() for name in ('lineage.json', 'run.json'))):
        raise ValueError('Invalid offline model version paths')


def main(argv=None):
    p = argparse.ArgumentParser()
    p.add_argument('--parent', type=Path, required=True)
    p.add_argument('--exclude', type=json.loads, default=[])
    p.add_argument('--out', type=Path, required=True)
    action = p.add_mutually_exclusive_group(required=True)
    action.add_argument('--supplement')
    action.add_argument('--rerun', action='store_true')
    args = p.parse_args(argv)
    os.umask(0o077)
    args.parent, args.out = args.parent.absolute(), args.out.absolute()
    validate_paths(args.parent, args.out)
    args.out.mkdir(mode=0o700,parents=True,exist_ok=False)
    try:
        run(args.parent, args.out, args.supplement, args.exclude)
    except SfmFailure as error:
        reject_sfm(args.out, error)
    except Rejected as error:
        write_json(args.out/'rejected.json', dict(reason=str(error)))
        raise SystemExit(str(error))


if __name__ == '__main__':
    try:
        main()
    finally:
        handoff.finish()
