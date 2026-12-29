"""The fused CUDA image/SfM/GS path, with the unmodified v10 training schedule."""
from dataclasses import dataclass
import os

from ..sfm.offline import metrics, solve
from .gaussian import camera_table, save_standard, write_json


@dataclass
class TrainedScene:
    model: object
    scene: object
    metrics: dict

    def save(self, out, cache):
        import torch
        import shared_rgb
        m = self.model
        g = self.scene.gaussians
        focal = float(shared_rgb.camera_focal(m.width, m.height, m.intrinsics))
        table = camera_table(m.names, m.w2c, m.width, m.height, focal)
        dest = cache / 'gs'
        dest.mkdir()
        with torch.no_grad():
            path = save_standard(g, out, table, self.metrics['steps'])
            # No extra copy on normal filesystems; both paths remain usable
            # when either a private scene archive or a public PLY is moved.
            try:
                os.link(path, dest/'onlinegs.ply')
            except OSError:
                g.save_ply(str(dest/'onlinegs.ply'))
        write_json(dest/'onlinegs.json', dict(
            steps=self.metrics['steps'], gaussians=self.metrics['gaussians'],
            width=int(m.width), height=int(m.height), focal=focal,
            extent=float(self.scene.cameras_extent), train_views=len(m.names),
            holdout_views=0, ply='onlinegs.ply'))


def train(paths, *, video, progress, eval_views=False, geometry=False, prepare_prior=None):
    # Lazy imports: standalone SfM does not require Torch or an InstantGS build.
    from . import joint10, joint9

    j = joint10.j
    if j.torch.cuda.device_count() != 1:
        raise RuntimeError('Select one device via CUDA_VISIBLE_DEVICES')
    j.setup()

    def joint(folder, temporal):
        profile = joint9.Profile(video=True, cyclic=False, focal=0.) if temporal else joint10.Profile()
        if not eval_views:
            profile.training_quality = 'rgb'
        if geometry:
            from geometry_filter import configure
            configure(profile)
        if prepare_prior is not None:
            profile.prepare_prior = prepare_prior
        resize = profile.levels

        def prepare(rgb, scales):
            progress('gs', .51, 'Preparing rectified camera images')
            return resize(rgb, scales)

        profile.levels = prepare
        return j.reconstruct(folder, profile=profile, resolution=1, iterations=1000,
                             pose_steps=5, switch=128, eval_views=eval_views, world_scale=10.)

    (scene, model, log), method, retries = solve(paths, video, joint, progress)
    data = metrics(model, log, paths, method, retries, video)
    timing = log['v6']
    if bool(timing['test_views']) != eval_views or timing['train_views'] + timing['test_views'] != len(model.names):
        raise RuntimeError('Unexpected camera split in the fused pipeline')
    # Position, intrinsics and point updates are already in the returned model.
    # Its scale matches the PLY. The viewer must not scale it a second time.
    data.update(geometry_constraints=log.get('constraints',[]),mode='gs', backend='instantgs', test_views=timing['test_views'], steps=int(timing['iterations']),
                gaussians=int(timing['gaussians']), sfm_s=data['retry_s']+float(timing['sfm']),
                prep_s=float(timing['prep']), gs_s=float(timing['train']),
                pose_s=float(timing['pose']), peak_gb=float(timing['peak_gb']),
                total_s=data['retry_s']+float(timing['total']))
    return TrainedScene(model, scene, data)
