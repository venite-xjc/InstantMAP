"""Fine-tune an archived offline model in its original coordinate system.

The caller aligns the joint reconstruction to the parent before this step.
Each round reads one immutable parent and writes a separate viewer export.
"""
from concurrent.futures import ThreadPoolExecutor
import json
import math
from pathlib import Path
from random import Random
from time import perf_counter


def _batches(old, new):
    """Replay every registered image. Limit oversampling of short pickups."""
    if not old or not new:
        raise ValueError('Continuation requires registered old and new views')
    rng = Random(2026)
    # Prefer one old and one new view per update. Limit the relative
    # sampling weight of the smaller set to 4x for very uneven captures.
    major, minor = sorted((old, new), key=len, reverse=True)
    quota = min(len(major), 4 * len(minor))
    epoch = len(major) + quota
    steps = max(256, (epoch + 1) // 2, min(864, epoch*2))
    picks = 2 * steps * quota // epoch

    def cycle(rows):
        previous = None
        while True:
            order = rng.sample(rows, len(rows))
            if len(rows) > 1 and order[0] == previous:
                order.reverse()
            yield from order
            previous = order[-1]

    a, b = cycle(major), cycle(minor)
    batches = []
    for step in range(1, steps + 1):
        mixed = step * picks // steps != (step - 1) * picks // steps
        batches.append((step, [next(a), next(b if mixed else a)]))
    # Finish with a pass over original cameras to restore old details.
    old_only = cycle(old)
    for _ in range(max(32, min(256, len(old)))):
        batches.append((len(batches)+1, [next(old_only), next(old_only)]))
    return batches


def _targets(sink, images, ids, T, K):
    """Use dense local UIDs for the native batch transform table."""
    import cv2
    import numpy as np
    import shared_rgb
    import torch

    def read(frame):
        path = images[frame]
        bgr = cv2.imread(str(path), cv2.IMREAD_COLOR | cv2.IMREAD_IGNORE_ORIENTATION)
        if bgr is None or bgr.shape != (sink.height, sink.width, 3):
            raise ValueError(f'Invalid continuation frame {frame}')
        return bgr

    sink.publish(range(len(ids)), T, K)
    cameras = []
    # Only keep the rectified RGB targets resident. Discard raw BGR chunks
    # immediately to avoid a second full-sized image stack.
    with ThreadPoolExecutor(max_workers=6) as pool:
        for start in range(0, len(ids), 32):
            batch = ids[start:start + 32]
            raw = np.stack(list(pool.map(read, batch)))
            stack, _ = shared_rgb.rectify(torch.from_numpy(raw).to(sink.device), K, 1)
            for row in range(len(batch)):
                cameras.append(sink.bind_target(start + row, stack, row, sink.calib_revision))
    return cameras


def _seeds(g, extent, bg, sink, cameras, new, T, xyz, rgb, tracks):
    """Add sparse geometry only at multi-view residuals in the new capture."""
    import instantgs
    import numpy as np
    import torch
    from onlinegs import _gs_append

    if tracks is None or len(new) < 2 or len(xyz) < 4:
        return 0
    render = instantgs.RenderState(g.gaussian_parameters, bg, .25, g.active_sh_degree, extent)
    X = torch.as_tensor(xyz, dtype=torch.float32, device=sink.device)
    colors = torch.as_tensor(rgb, dtype=torch.float32, device=sink.device)
    poses = torch.as_tensor(T, dtype=torch.float32, device=sink.device)
    votes = torch.zeros(len(X), dtype=torch.int32, device=sink.device)
    depth = torch.full_like(X[:, 0], float('inf'))
    w, h, f = sink.width, sink.height, sink.focal
    for i in np.linspace(0, len(new) - 1, min(96, len(new)), dtype=int):
        key = new[i]
        row = tracks[key]
        observed = np.unique(row[(row >= 0) & (row < len(xyz))])
        if not len(observed):
            continue
        idx = torch.as_tensor(observed, dtype=torch.long, device=sink.device)
        cam = cameras[key]
        pred = render.render_byte_images([cam])[0]
        pose = poses[key]
        q = X[idx] @ pose[:, :3].T + pose[:, 3]
        z = q[:, 2]
        u = (q[:, 0] * f / z + .5 * w).floor().long()
        v = (q[:, 1] * f / z + .5 * h).floor().long()
        keep = (z > .2) & (u >= 0) & (u < w) & (v >= 0) & (v < h)
        u, v = u.clamp(0, w - 1), v.clamp(0, h - 1)
        target = cam.original_image[:, v, u].T.float()
        keep &= (target - colors[idx]).abs().mean(1) < 28
        keep &= (target - pred[:, v, u].T.float()).abs().mean(1) > 20
        votes[idx] += keep.int()
        depth[idx] = torch.where(keep, torch.minimum(depth[idx], z), depth[idx])
    idx = torch.where(votes >= 2)[0]
    if len(idx) < 4:
        return 0
    if len(idx) > 65536:
        idx = idx[torch.topk(votes[idx], 65536).indices]
    selected = idx.cpu().numpy()
    seeds = instantgs.gaussian_model.point_cloud_parameters(
        torch.from_numpy(xyz[selected]), torch.from_numpy(rgb[selected].astype(np.float32) / 255.),
        opacity=.1, sh_c0=.5 / math.sqrt(math.pi))
    # Sparse KNN in a small arriving fragment can grossly overestimate size.
    seeds.scaling.clamp_max_((depth[idx, None] * (5. / f)).log())
    del render
    _gs_append.append(g.training_storage, seeds)
    return len(idx)


def train(parent: Path, out: Path, images: list[Path], old_count: int) -> dict:
    """Load parent PLY weights, recreate Adam and train on the joint cameras."""
    import instantgs
    import numpy as np
    import torch
    from arguments import check_arguments
    from arguments.schedule import training_schedule
    from gssink import CameraSink
    from onlinegs import options
    from scene import GaussianModel

    start = perf_counter()
    meta = json.loads((parent / 'gs' / 'onlinegs.json').read_text())
    w, h, extent = int(meta['width']), int(meta['height']), float(meta['extent'])
    if not 0 < extent < math.inf or not 0 < old_count < len(images):
        raise ValueError('Invalid parent scale or continuation boundary')
    with np.load(out / 'trajectory.npz', allow_pickle=False) as data:
        valid = data['registered'].astype(bool)
        ids = data['frame_ids'][valid].tolist()
        T, K = data['final'][valid], data['intrinsics']
    if len(set(ids)) != len(ids) or any(not 0 <= i < len(images) for i in ids):
        raise ValueError('Invalid continuation frame IDs')
    with np.load(out / 'map.npz', allow_pickle=False) as data:
        xyz = np.ascontiguousarray(data['xyz'], dtype=np.float32)
        rgb = data['rgb']
        tracks = data['ids'] if 'ids' in data.files else None
    if tracks is not None:
        if len(tracks) == len(valid) and not valid.all():
            tracks = tracks[valid]
        if tracks.ndim != 2 or len(tracks) != len(ids):
            raise ValueError('Invalid continuation observation table')
    if (xyz.ndim != 2 or xyz.shape[1] != 3 or rgb.shape != xyz.shape
            or rgb.dtype != np.uint8 or not np.isfinite(xyz).all()):
        raise ValueError('Invalid continuation point cloud')
    old = [i for i, key in enumerate(ids) if key < old_count]
    new = [i for i, key in enumerate(ids) if key >= old_count]
    batches = _batches(old, new)
    opt = options()
    # The checkpoint contains full-degree SH and a finished topology.
    # Large extensions benefit from densification. A few pickup images
    # should not repeatedly subdivide all splats in an already dense scene.
    opt.iterations = len(batches) + 1
    opt.no_sample_bbox_faces = True
    opt.prune_iterations = []
    extra_budget = min(336, int(336 * min(1., 4*len(new)/len(ids))))
    remaining = max(0, 2_000_000 - int(meta['gaussians']))
    opt.densify_until_iter = min(extra_budget, len(batches)//3, remaining//3000)
    opt.prune_min_opacity = .001
    opt.optimizer_prune_fraction = 0.
    opt.position_lr_init, opt.position_lr_final = 2.5e-5, 2.e-6
    opt.scaling_lr_init, opt.scaling_lr_final = .014, .002
    opt.rotation_lr_init, opt.rotation_lr_final = .001, .0003
    opt.feature_lr, opt.feature_rest_lr, opt.opacity_lr = .0015, .00006, .027
    check_arguments([opt])
    schedule = training_schedule(opt)._replace(sh_degrees={1: 3})

    with torch.no_grad():
        g = GaussianModel()
        g.load_ply(str(parent / 'gs' / 'onlinegs.ply'))
        count = len(g.get_xyz)
        if not count or count != meta['gaussians'] or g.active_sh_degree != 3:
            raise ValueError('Invalid parent Gaussian checkpoint')
        g.spatial_lr_scale = extent
        g.setup_training(opt, schedule, xyz, count + (524288 if opt.densify_until_iter else 65536))
        bg = torch.zeros(3, device=g.get_xyz.device)
        sink = CameraSink(w, h, len(ids), world_scale=1.)
        try:
            cameras = _targets(sink, images, ids, T, K)
            added = _seeds(g, extent, bg, sink, cameras, new, T, xyz, rgb, tracks)
            state = instantgs.TrainingState.prepare(
                g.training_storage, g.active_sh_degree_ref, bg, (0, 0, 0), extent,
                opt, schedule.compile(opt, extent), 2026, instantgs.C1, instantgs.C2,
                batches, cameras, (sink.views, sink.centers))
            torch.cuda.synchronize()
            begin = perf_counter()
            for step, _ in batches:
                state.train_step(step)
                if step in schedule.density_iterations and len(g.get_xyz) < 2_000_000:
                    state.densify_and_prune(step)
            state.finalize_training()
            state.release_buffers()
            g.release_training_storage()
            end = perf_counter()
        finally:
            sink.close()
        p = g.gaussian_parameters
        if (len(g.get_xyz) < count * .90 or
                not all(torch.isfinite(t).all().item()
                        for t in (p.xyz, p.opacity, p.scaling, p.rotation, p.dc))):
            raise RuntimeError('Invalid continued Gaussian model')
        dest = out / 'gs'
        dest.mkdir(mode=0o700)
        g.save_ply(str(dest / 'onlinegs.ply'))
        result = dict(steps=int(meta['steps']) + len(batches), resume_steps=len(batches),
                      densify_until=opt.densify_until_iter,
                      parent_gaussians=count, seed_gaussians=added, net_gaussians=len(g.get_xyz)-count, gaussians=len(g.get_xyz),
                      old_views=len(old), new_views=len(new), optimizer_reset=True)
        archive = dict(result, width=w, height=h, extent=extent, focal=float(sink.focal),
                       train_views=len(ids), holdout_views=0, ply='onlinegs.ply')
        (dest / 'onlinegs.json').write_text(json.dumps(archive, indent=2, allow_nan=False) + '\n')
        return dict(result, prep_s=begin - start, gs_s=end - begin, export_s=perf_counter() - end)
