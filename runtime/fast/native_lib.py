"""Resolve accelerator libraries for the selected SfM backend."""
import ctypes as ct
import os
from pathlib import Path

HERE = Path(__file__).resolve().parent
BACKEND = os.environ.get("SFM_BACKEND", "cuda").strip().lower()
if BACKEND not in ("cuda", "hip"):
    raise ValueError(f"Unsupported SFM_BACKEND={BACKEND!r}; expected 'cuda' or 'hip'")

_HIP_DEVICE_ATTRIBUTE_WARP_SIZE = 87
_hip_wave_checked = False


def path(name):
    if not name or "/" in name or "\\" in name:
        raise ValueError(f"Invalid native library name: {name!r}")
    if BACKEND == "hip":
        return HERE / "gpu_hip" / f"{name}.so"
    if name == "matcher":
        return HERE / "matcher.so"
    return HERE / "gpu" / f"{name}.so"


def _hip_runtime():
    roots = (os.environ.get("SFM_ROCM_HOME"), os.environ.get("ROCM_PATH"),
             os.environ.get("HIP_PATH"), "/opt/rocm")
    for root in roots:
        if not root:
            continue
        library = Path(root) / "lib"
        candidates = (library / "libamdhip64.so", *sorted(library.glob("libamdhip64.so.*")))
        for candidate in candidates:
            if candidate.is_file():
                return ct.CDLL(str(candidate))
    try:
        return ct.CDLL("libamdhip64.so")
    except OSError as error:
        raise OSError("Unable to locate libamdhip64.so; set SFM_ROCM_HOME") from error


def hip_wave_sizes():
    runtime = _hip_runtime()
    count = ct.c_int()
    rc = runtime.hipGetDeviceCount(ct.byref(count))
    if rc or count.value < 1:
        raise RuntimeError(f"hipGetDeviceCount failed ({rc}) or no GPU is visible")
    sizes = []
    for device in range(count.value):
        size = ct.c_int()
        rc = runtime.hipDeviceGetAttribute(ct.byref(size), _HIP_DEVICE_ATTRIBUTE_WARP_SIZE, device)
        if rc:
            raise RuntimeError(f"hipDeviceGetAttribute(warpSize) failed for device {device} ({rc})")
        sizes.append(size.value)
    return tuple(sizes)


def check_hip_wave32():
    sizes = hip_wave_sizes()
    if any(size != 32 for size in sizes):
        raise RuntimeError(
            "InstantMAP HIP kernels require wave32 GPUs; "
            f"visible device wave sizes: {sizes}"
        )
    return sizes


def library(name):
    global _hip_wave_checked
    target = path(name)
    if not target.is_file():
        raise OSError(
            f"Missing {target}. Build the {BACKEND} backend with "
            f"`SFM_BACKEND={BACKEND} bash runtime/fast/build.sh sfm`."
        )
    if BACKEND == "hip" and not _hip_wave_checked:
        check_hip_wave32()
        _hip_wave_checked = True
    return ct.CDLL(str(target))
