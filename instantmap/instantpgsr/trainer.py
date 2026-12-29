"""Single-view plane regularization for the private InstantGS CUDA extension."""
from contextlib import contextmanager
from importlib.machinery import EXTENSION_SUFFIXES
import math
import os
from pathlib import Path
import sys

DEFAULT_ZIPDEPTH_WEIGHT = .5


def default_distortion():
    value = float(os.getenv('INSTANTPGSR_DISTORTION', '.4'))
    if not 0 <= value <= 10:
        raise ValueError('INSTANTPGSR_DISTORTION must be in [0,10]')
    return value


def _lib():
    default = Path(__file__).resolve().parents[2]/'workspace/pgsr/lib'
    return Path(os.getenv('INSTANTPGSR_LIB', default)).expanduser().resolve()


def available():
    return any((_lib()/('_instantgs'+ext)).is_file() for ext in EXTENSION_SUFFIXES)


def activate():
    """Choose the private extension before any native import in this process."""
    if '_instantgs' in sys.modules:
        if not hasattr(sys.modules['_instantgs'], 'pg_config'):
            raise RuntimeError('InstantGS already loaded. Run InstantPGSR in a fresh worker.')
        return
    if not available():
        raise RuntimeError('Build InstantPGSR first with python3 scripts/build_instantpgsr.py')
    directory = str(_lib())
    if sys.path[0] != directory:
        sys.path.insert(0, directory)


def render_planes(scene, camera):
    """Full image, camera coordinates. N and D include alpha, z does not."""
    activate()
    import instantgs
    state = instantgs.prepare_render_state(scene, .25)
    rgb, buf = state.render_planes(camera)
    h, w = rgb.shape[-2:]
    n = h*w
    nd = buf[:4*n].view(h, w, 4)
    return dict(rgb=rgb, normal=nd[:, :, :3].permute(2, 0, 1),
                distance=nd[:, :, 3], alpha=buf[4*n:5*n].view(h, w),
                depth=buf[5*n:].view(h, w))


def save_planes(scene, view, w2c, path):
    import numpy as np
    import torch
    with torch.no_grad():
        maps = render_planes(scene, view)
        h, w = maps['depth'].shape
        with Path(path).open('xb') as stream:
            np.savez(stream, image_name=view.image_name, w2c=w2c,
                     intrinsics=[w/(2*view.tanfovx), h/(2*view.tanfovy), (w-1)/2, (h-1)/2],
                     **{key: val.cpu().numpy() for key, val in maps.items()})


def save_first_planes(scene, model, out):
    cameras = scene.train_cameras
    row, view = min(zip(cameras.indices, cameras.cameras, strict=True), key=lambda pair: pair[0])
    folder = out/'planes'
    folder.mkdir()
    save_planes(scene, view, model.w2c[row], folder/'first.npz')


class PlaneScene:
    def __init__(self, trained):
        self._trained = trained
        self.scene, self.model, self.metrics = trained.scene, trained.model, trained.metrics

    def save(self, out, cache):
        self._trained.save(out, cache)
        save_first_planes(self.scene, self.model, out)


@contextmanager
def supervision(*, progress, version=None, preset=None, zipdepth=False, zipdepth_weight=None, zipdepth_patch=None,
                distortion=None):
    """Bind one solve's plane losses. Read metrics after leaving the context."""
    activate()
    import torch  # Load libtorch before the extension.
    import _instantgs as native
    fused = hasattr(native, 'pg_fused')
    actual = 'v2' if fused else 'v1'
    if version is not None and version != actual:
        raise RuntimeError(f'Expected InstantPGSR {version}, loaded {actual} from {native.__file__}')
    start = int(os.getenv('INSTANTPGSR_START', '1' if fused else '234'))
    period = int(os.getenv('INSTANTPGSR_INTERVAL', '1' if fused else '6'))
    if preset is not None and not fused:
        raise RuntimeError('Rebuild the InstantPGSR extension before selecting a V2 preset')
    if preset is None:
        preset = os.getenv('INSTANTPGSR_PRESET', 'fast') if fused else 'v1'
    if fused and preset not in ('fast', 'full'):
        raise ValueError('InstantPGSR preset must be fast or full')
    normal = float(os.getenv('INSTANTPGSR_NORMAL', '.015' if preset=='fast' else '.010'))
    flatten = float(os.getenv('INSTANTPGSR_FLATTEN', '1.0'))
    distortion_supported = fused and callable(getattr(native, 'pg_distortion', None))
    if distortion is None:
        distortion = default_distortion() if distortion_supported or 'INSTANTPGSR_DISTORTION' in os.environ else 0.
    if type(distortion) not in (int, float) or not 0 <= distortion <= 10:
        raise ValueError('InstantPGSR distortion weight must be in [0,10]')
    if distortion and not distortion_supported:
        raise RuntimeError('Rebuild InstantPGSR V2 with scripts/build_instantpgsr.py for distortion loss')
    if not all(math.isfinite(x) and x >= 0 for x in (normal, flatten)) or period < 1 or start < 1:
        raise ValueError('Invalid InstantPGSR configuration')
    prior=None
    if zipdepth:
        if not hasattr(native,'pg_zip_align'):
            raise RuntimeError('Rebuild InstantPGSR with scripts/build_instantpgsr.py to use ZipDepth')
        from .prior import Prior
        from ..zipdepth import available
        weight=DEFAULT_ZIPDEPTH_WEIGHT if zipdepth_weight is None else zipdepth_weight
        if type(weight) not in (float,int) or not 0<weight<=10:
            raise ValueError('ZipDepth weight must be in (0,10]')
        prior=Prior(native,weight,progress,patch=zipdepth_patch)
        if not available():
            raise RuntimeError('Install ZipDepth with scripts/setup_zipdepth.py')
    elif zipdepth_weight is not None:
        raise ValueError('zipdepth_weight requires zipdepth=True')
    elif zipdepth_patch is not None:
        raise ValueError('zipdepth_patch requires zipdepth=True')
    if fused:
        native.pg_one_view(preset == 'fast')
    native.pg_config(start, period, normal, flatten)
    try:
        if distortion_supported:
            native.pg_distortion(distortion)
        metrics = {}
        yield prior, metrics
        if prior:
            updates=native.pg_zipdepth_draws()
            if not updates or prior.metrics is None:
                raise RuntimeError('ZipDepth did not supervise any training steps')
            metrics['zipdepth']=dict(prior.metrics,draws=updates)
        draws = native.pg_draws()
        if (normal > 0 or distortion > 0) and draws == 0:
            raise RuntimeError('No plane supervision applied. Check native extension and training schedule.')
        metrics.update(backend='instantpgsr', pgsr=dict(
            start=start, interval=period, normal=normal, flatten=flatten, distortion=distortion, draws=draws,
            version=actual, preset=preset, views_per_step='all' if preset=='full' else 'one',
            fused=fused, tile_partition=[1, 1] if fused else [4, 4], multiview=False))
    finally:
        if prior:
            native.pg_zipdepth_clear()
        native.pg_config(start, period, 0., 0.)
        if fused:
            native.pg_one_view(False)


def train(paths, *, video, progress, eval_views=False, version=None, preset=None, zipdepth=False,
          zipdepth_weight=None, zipdepth_patch=None, distortion=None):
    with supervision(progress=progress, version=version, preset=preset, distortion=distortion,
                     zipdepth=zipdepth, zipdepth_weight=zipdepth_weight, zipdepth_patch=zipdepth_patch) as (prior, metrics):
        from ..instantgs import train as train_rgb
        result = train_rgb(paths, video=video, progress=progress, eval_views=eval_views,
                           **({'prepare_prior':prior} if prior else {}))
    result.metrics.update(metrics)
    return PlaneScene(result)
