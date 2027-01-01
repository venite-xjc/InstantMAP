"""Smoke-test the selected runtime. No service, scene data or training job required."""
import argparse
from ctypes import CDLL, c_int, byref
from pathlib import Path
import os
import subprocess
import sys

ROOT = Path(os.environ.get("INSTANTMAP_ROOT", Path(__file__).resolve().parents[1])) / "runtime"
sys.path.insert(0, str(ROOT.parent))
for _directory in (ROOT / "fast/gpu", ROOT / "stream", ROOT / "fast/pydeps", ROOT / "fast"):
    _entry = str(_directory)
    if _entry not in sys.path:
        sys.path.append(_entry)
import native_lib


def load_all(folder, names):
    for name in names.split():
        try:
            CDLL(str(ROOT / folder / f"{name}.so"))
        except OSError as error:
            raise SystemExit(f"Unable to load {folder}/{name}.so\n{error}") from error


def load_sfm(names):
    for name in names.split():
        try:
            native_lib.library(name)
        except (OSError, RuntimeError, ValueError) as error:
            raise SystemExit(f"Unable to load {native_lib.BACKEND} library {name}.so\n{error}") from error


def driver_library():
    if native_lib.BACKEND == "hip":
        for root in (os.environ.get("SFM_ROCM_HOME"), os.environ.get("ROCM_PATH"),
                     os.environ.get("HIP_PATH"), "/opt/rocm"):
            if not root:
                continue
            library = Path(root) / "lib"
            for candidate in (library / "libamdhip64.so", *sorted(library.glob("libamdhip64.so.*"))):
                if candidate.is_file():
                    return CDLL(str(candidate))
        return CDLL("libamdhip64.so")
    return CDLL("libcuda.so.1")


def check_sfm():
    import cv2
    import numpy
    import pycolmap
    import scipy
    import PIL
    import sfm10
    import sequence9

    load_all("fast", "position triangulate")
    load_sfm("""
        matcher tracks _tracks10 _memory_model _fast_pose _tri9 fast_position _tri_async
        sift extract graph _graph7 _graph10 verify _verify9 pose ba _ba9 _coupling _position9
    """)
    # Resolve the driver directly. Some SfM modules use the static CUDA runtime.
    driver = driver_library()
    devices = c_int()
    if native_lib.BACKEND == "hip":
        if driver.hipGetDeviceCount(byref(devices)) or devices.value < 1:
            raise SystemExit("No GPU visible to the HIP runtime")
    elif driver.cuInit(0) or driver.cuDeviceGetCount(byref(devices)) or devices.value < 1:
        raise SystemExit("No GPU visible to the CUDA driver")
    print(f"SfM OK ({native_lib.BACKEND}) · pycolmap {pycolmap.__version__} · OpenCV {cv2.__version__} · {devices.value} visible GPU(s)")


def check_online():
    from instantmap.sfm.online import Tracker, Session
    from instantmap.sfm.online.native import map_library
    map_library()
    import front, fastpose, localba, asyncba
    load_all("stream", "_stream_map fastpose/_pose front/_stream_front localba/_localba asyncba/_globalba")
    print("Online SfM OK · Tracker + Session · local and global BA")


def check_full():
    import torch
    from instantmap.sfm.online.native import map_library
    map_library()
    import instantgs
    import _instantgs
    import instantgs_image_loader
    import instantgs_cuda_context
    import joint10
    import onlinegs
    import stream
    from refresh import _scratch
    from viewer import _rebind
    import fastapi
    import uvicorn
    import websockets

    if hasattr(_instantgs, 'pg_config'):
        raise SystemExit('Expected stock InstantGS. Remove the InstantPGSR library directory from PYTHONPATH.')
    load_all("fast/gpu", "_errors9 _pack7 _pyramid7 _pyramid8 _shared_rgb _fixed_ba")
    load_all("stream", "_stream_map fastpose/_pose front/_stream_front localba/_localba "
                       "asyncba/_globalba refresh/_refresh_seeds onlinegs/_warp "
                       "onlinegs/_coverage onlinegs/_stability onlinegs/_footprint")
    if not torch.cuda.is_available() or torch.cuda.get_device_capability(0) < (8, 0):
        raise SystemExit("InstantGS needs a visible CUDA GPU with compute capability >= 8.0")
    print(f"InstantGS + Stream + Web OK · Torch {torch.__version__} · {torch.cuda.get_device_name(0)}")


def check_pgsr(depth_backend=None):
    # Match the offline worker's import order. The two extension variants
    # register identically named Python modules and may not share a process.
    from instantmap.instantpgsr import activate
    activate()
    import torch
    import _instantgs as native
    import instantgs

    if not (callable(getattr(native, 'pg_fused', None)) and native.pg_fused()
            and callable(getattr(instantgs.RenderState, 'render_planes', None))):
        raise RuntimeError(f'Expected fused InstantPGSR V2, found {native.__file__}')
    native.pg_config(1, 1, .015, 1.)
    native.pg_one_view(True)
    native.pg_one_view(False)
    if native.pg_draws() != 0:
        raise RuntimeError('Plane supervision did not reset')
    print(f"InstantPGSR V2 OK · Fast + Full · {native.__file__}")
    from instantmap.zipdepth import available
    if available() or depth_backend:
        hooks = ('pg_zip_align', 'pg_zip_input', 'pg_zipdepth', 'pg_zipdepth_clear', 'pg_zipdepth_draws')
        if not all(callable(getattr(native, name, None)) for name in hooks):
            raise RuntimeError("Installed InstantPGSR extension predates ZipDepth support")
        native.pg_zipdepth_clear()
        if native.pg_zipdepth_draws() != 0:
            raise RuntimeError("ZipDepth supervision did not reset")
        if depth_backend:
            check_zipdepth(native, depth_backend)
        else:
            print("ZipDepth files and native bindings present · add --with-zipdepth to test GPU inference")
    else:
        print("Optional ZipDepth not installed · enable with python3 scripts/setup_zipdepth.py")


def check_zipdepth(native, backend):
    """Check the independent estimator and, if supplied, the native training adapter."""
    import torch
    from setup_zipdepth import ROOT as zip_root, setup
    from instantmap.zipdepth import estimate_inverse_depth
    from instantmap.zipdepth.inference import BATCH, HEIGHT, WIDTH, get_engine, load_model

    setup(zip_root, check=True)
    device = torch.device("cuda:0")
    if not torch.cuda.is_available():
        raise RuntimeError("ZipDepth requires CUDA-enabled PyTorch and a visible GPU")
    torch.cuda.set_device(device)
    with torch.inference_mode():
        label, engine = get_engine(device, backend)
        if native is None:
            # Standalone check requires neither OpenCV nor a native extension.
            rgb = torch.randint(256, (BATCH, 3, HEIGHT, WIDTH), dtype=torch.uint8,
                                generator=torch.Generator().manual_seed(153))
            batch = (rgb.to(device).float()/255).half()
            pred = estimate_inverse_depth(rgb, device=device, backend=backend)
        else:
            from build_zipdepth_trt import sample
            rgb = sample(device).mul(255).round().byte().contiguous()
            batch = native.pg_zip_input(rgb, HEIGHT, WIDTH)
            pred = engine(batch)
        if pred.shape != (BATCH, HEIGHT, WIDTH) or not pred.is_cuda or not torch.isfinite(pred).all():
            raise RuntimeError(f"Invalid ZipDepth output from {label}")
        # Match the engine builder's FP32 acceptance threshold.
        ref = load_model(device)(batch.float())[:, 0]
        rel = float((pred - ref).abs().mean() / ref.abs().mean().clamp_min(1e-6))
        if not rel < .02:
            raise RuntimeError(f"ZipDepth {label} relative L1 {rel:.5f} vs FP32, expected below 0.02")
        if native is not None:
            try:
                native.pg_zipdepth(pred.half().contiguous(), .02)
            finally:
                native.pg_zipdepth_clear()
        print(f"ZipDepth Base GPU OK · {label} · {tuple(pred.shape)} · relative L1 {rel:.5f} vs FP32")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("target", choices=("sfm", "full", "pgsr", "zipdepth"))
    parser.add_argument("--with-online", action="store_true", help="Check standalone online SfM libraries")
    parser.add_argument("--skip-pgsr", action="store_true", help="Check a full installation without InstantPGSR")
    parser.add_argument("--with-zipdepth", action="store_true", help="Check ZipDepth assets and PyTorch GPU inference")
    parser.add_argument("--with-tensorrt", action="store_true", help="Check ZipDepth assets and TensorRT GPU inference")
    args = parser.parse_args()
    if native_lib.BACKEND == "hip" and (args.target != "sfm" or args.with_online):
        parser.error("SFM_BACKEND=hip supports the offline sfm check only (without --with-online)")
    backend = "tensorrt" if args.with_tensorrt else "torch" if args.with_zipdepth else None
    if args.target == "zipdepth":
        try:
            check_zipdepth(None, backend)
        except Exception as error:
            raise SystemExit(f'ZipDepth check failed: {error}') from error
        return
    if backend and (args.target == "sfm" or args.skip_pgsr):
        parser.error("ZipDepth requires full or pgsr without --skip-pgsr")
    if args.target == "pgsr" and args.skip_pgsr:
        parser.error("Cannot check pgsr with --skip-pgsr")
    if args.target == "pgsr":
        try:
            check_pgsr(backend)
        except Exception as error:
            if backend:
                flag = "--with-tensorrt" if args.with_tensorrt else "--with-zipdepth"
                raise SystemExit(f'InstantPGSR + ZipDepth check failed: {error}\n'
                                 f'Rebuild with bash scripts/bootstrap.sh full --reuse {flag}') from error
            raise SystemExit(f'InstantPGSR V2 unavailable: {error}\n'
                             'Rebuild with python3 -B scripts/build_instantpgsr.py, '
                             'or use bash scripts/bootstrap.sh full --check --skip-pgsr.') from error
        return
    if args.target == "full":
        # Torch must load its own CUDA dependencies first in a mixed toolkit setup.
        import torch
    check_sfm()
    if args.target == "sfm" and args.with_online:
        check_online()
    if args.target == "full":
        check_full()
        if not args.skip_pgsr:
            sys.stdout.flush()
            command = [sys.executable, "-B", __file__, "pgsr"]
            if backend:
                command.append("--with-tensorrt" if args.with_tensorrt else "--with-zipdepth")
            child = subprocess.run(command)
            if child.returncode:
                raise SystemExit("InstantPGSR V2 check failed")


if __name__ == "__main__":
    main()
