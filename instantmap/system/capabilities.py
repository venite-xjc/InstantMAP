"""Inventory of the built-in trainers. No plugin lookup or device work in catalog requests."""
from dataclasses import dataclass
from hashlib import sha256
from importlib.machinery import EXTENSION_SUFFIXES
import json
import os
from pathlib import Path
import subprocess
import sys


@dataclass(frozen=True)
class PGSR:
    version: str
    zipdepth: bool = False
    patch: bool = False
    wide_weights: bool = False

    @property
    def presets(self):
        return ['fast', 'full'] if self.version == 'v2' else []

    @property
    def installed(self):
        return self.version in ('v1', 'v2')

    def check_weights(self, options):
        if not self.wide_weights and ('pgsr_distortion' in options or options.get('zipdepth_weight', 0) > 1):
            raise ValueError('Rebuild InstantPGSR with scripts/build_instantpgsr.py to adjust loss weights')


def _features(native):
    if not all(callable(getattr(native, k, None)) for k in ('pg_config', 'pg_draws')):
        raise RuntimeError('Not an InstantPGSR extension')
    if not callable(getattr(native.RenderState, 'render_planes', None)):
        raise RuntimeError('Missing plane renderer')
    if not hasattr(native, 'pg_fused'):
        return PGSR('v1')
    if not native.pg_fused() or not callable(getattr(native, 'pg_one_view', None)):
        raise RuntimeError('Incomplete InstantPGSR V2 extension')
    hooks = ('pg_zip_input', 'pg_zip_align', 'pg_zipdepth', 'pg_zipdepth_clear', 'pg_zipdepth_draws')
    zipdepth = all(callable(getattr(native, k, None)) for k in hooks)
    limit = getattr(native, 'pg_loss_weight_max', None)
    wide = callable(limit) and limit() == 10 and callable(getattr(native, 'pg_distortion', None))
    return PGSR('v2', zipdepth, zipdepth and callable(getattr(native, 'pg_zip_patch', None)), wide)


def _probe(path):
    # InstantGS and InstantPGSR both register _instantgs. Only a fresh interpreter
    # may inspect the private extension. Paths come from the operator's environment.
    # Importing PyTorch from a cold network filesystem can take over a minute.
    timeout = int(os.environ.get('INSTANTMAP_PROBE_TIMEOUT', '300'))
    if timeout <= 0:
        raise ValueError('INSTANTMAP_PROBE_TIMEOUT must be a positive number of seconds')
    try:
        child = subprocess.run([sys.executable, '-B', str(Path(__file__).resolve()), str(path)],
                               stdin=subprocess.DEVNULL, capture_output=True, text=True, timeout=timeout)
    except subprocess.TimeoutExpired as exc:
        raise RuntimeError(f'InstantPGSR probe exceeded {timeout}s. Check Torch import time or '
                           'increase INSTANTMAP_PROBE_TIMEOUT and retry.') from exc
    if child.returncode:
        raise RuntimeError(child.stderr.strip()[-600:] or 'InstantPGSR probe failed')
    return PGSR(**json.loads(child.stdout.strip().splitlines()[-1]))


def _digest(path):
    digest = sha256()
    with path.open('rb') as stream:
        for block in iter(lambda: stream.read(1024*1024), b''):
            digest.update(block)
    return digest.hexdigest()


def write_manifest(staged, *, v1):
    """Check the actual bindings before publishing a new extension."""
    actual = _probe(staged)
    if actual != (PGSR('v1') if v1 else PGSR('v2', True, actual.patch, actual.wide_weights)):
        raise RuntimeError(f'Unexpected InstantPGSR build capabilities {actual}')
    metadata = dict(format=1, sha256=_digest(staged), version=actual.version, zipdepth=actual.zipdepth,
                    patch=actual.patch, wide_weights=actual.wide_weights)
    manifest = staged.parent/'capabilities.json'
    manifest.write_text(json.dumps(metadata, indent=2)+'\n')
    return manifest


def discover(*, verify=False):
    """Run at service startup or from doctor, never in response to network input."""
    from ..instantpgsr.trainer import _lib
    directory = _lib()
    path = next((directory/('_instantgs'+ext) for ext in EXTENSION_SUFFIXES
                 if (directory/('_instantgs'+ext)).is_file()), None)
    if path is None:
        return PGSR('missing')
    if not verify:
        try:
            metadata = json.loads((directory/'capabilities.json').read_text())
            if (metadata['format'] == 1 and metadata['version'] in ('v1', 'v2')
                    and type(metadata['zipdepth']) is bool and type(metadata.get('patch', False)) is bool
                    and type(metadata.get('wide_weights', False)) is bool
                    and metadata['sha256'] == _digest(path)):
                zipdepth = metadata['version'] == 'v2' and metadata['zipdepth']
                return PGSR(metadata['version'], zipdepth, zipdepth and metadata.get('patch', False),
                            metadata['version']=='v2' and metadata.get('wide_weights', False))
        except (OSError, KeyError, TypeError, ValueError):
            pass  # Old builds do not have metadata. Check the actual binary once.
    try:
        return _probe(path)
    except (OSError, subprocess.SubprocessError, RuntimeError, IndexError, ValueError, TypeError):
        return PGSR('broken')


def zipdepth_status(pgsr):
    """Only static checks here. Engine deserialization is reserved for doctor and training."""
    if not pgsr.zipdepth:
        return 'native'
    try:
        from ..zipdepth.inference import available
        installed = available()
    except (ImportError, OSError, RuntimeError):
        installed = False
    if not installed:
        return 'files'
    kind = os.getenv('INSTANTMAP_ZIPDEPTH_BACKEND', 'auto')
    if kind == 'tensorrt':
        from ..zipdepth.trt import PLAN, INFO
        if not (PLAN.is_file() and INFO.is_file()):
            return 'engine'
    elif kind not in ('auto', 'torch'):
        return 'setting'
    return 'ready'


def doctor():
    """An explicit CLI check may import the stock extension and validate the optional engine."""
    from ..zipdepth.inference import ZIP, DIGEST
    from ..zipdepth.trt import PLAN, INFO, load_engine
    try:
        import torch
        import _instantgs
        import instantgs
        if hasattr(_instantgs, 'pg_config'):
            raise RuntimeError('Remove the InstantPGSR library from PYTHONPATH')
        print('InstantGS     OK')
    except Exception as exc:
        print('InstantGS     unavailable', exc)
    pgsr = discover(verify=True)
    print('InstantPGSR  ', pgsr.version, ' '.join(pgsr.presets))
    if pgsr.presets:
        print('PGSR weights', '0–10' if pgsr.wide_weights else 'rebuild with python3 scripts/build_instantpgsr.py')
    print('ZipDepth CUDA', 'OK' if pgsr.zipdepth else 'rebuild with python3 scripts/build_instantpgsr.py')
    if pgsr.zipdepth:
        print('ZipDepth patch', 'OK' if pgsr.patch else 'rebuild with python3 scripts/build_instantpgsr.py')
    source = (ZIP/'ZipDepth/zipdepth/model/architecture.py').is_file()
    weights = ZIP/'zipdepth_base.pth'
    state = 'missing'
    if weights.is_file():
        try:
            state = 'OK' if _digest(weights) == DIGEST else 'checksum mismatch'
        except OSError:
            state = 'unreadable'
    print('ZipDepth code', 'OK' if source else 'missing')
    print('ZipDepth Base', state)
    if not source or state != 'OK':
        print('              python3 scripts/setup_zipdepth.py')
    engine = 'not built'
    if PLAN.is_file() and INFO.is_file():
        try:
            import torch
            engine = 'OK' if load_engine(torch.device('cuda:0')) is not None else 'incompatible'
        except Exception as exc:
            engine = f'unavailable ({exc})'
    elif PLAN.is_file() or INFO.is_file():
        engine = 'incomplete'
    print('TensorRT FP16', engine)
    kind = os.getenv('INSTANTMAP_ZIPDEPTH_BACKEND', 'auto')
    selected = 'unavailable'
    if source and state == 'OK' and zipdepth_status(pgsr) == 'ready':
        if kind != 'torch' and engine == 'OK':
            selected = 'TensorRT FP16'
        elif kind != 'tensorrt':
            selected = 'PyTorch FP16'
    print('ZipDepth     ', selected, f'({kind})')


if __name__ == '__main__':
    # Called only by _probe. Do not import the operator's stock instantgs package.
    from importlib.util import spec_from_file_location, module_from_spec
    import torch
    spec = spec_from_file_location('_instantgs', sys.argv[1])
    extension = module_from_spec(spec)
    spec.loader.exec_module(extension)
    print(json.dumps(vars(_features(extension))))
