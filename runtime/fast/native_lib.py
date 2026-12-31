"""Resolve accelerator libraries for the selected SfM backend."""
import ctypes as ct
import os
from pathlib import Path

HERE = Path(__file__).resolve().parent
BACKEND = os.environ.get("SFM_BACKEND", "cuda").strip().lower()
if BACKEND not in ("cuda", "hip"):
    raise ValueError(f"Unsupported SFM_BACKEND={BACKEND!r}; expected 'cuda' or 'hip'")


def path(name):
    if not name or "/" in name or "\\" in name:
        raise ValueError(f"Invalid native library name: {name!r}")
    if BACKEND == "hip":
        return HERE / "gpu_hip" / f"{name}.so"
    if name == "matcher":
        return HERE / "matcher.so"
    return HERE / "gpu" / f"{name}.so"


def library(name):
    target = path(name)
    if not target.is_file():
        raise OSError(
            f"Missing {target}. Build the {BACKEND} backend with "
            f"`SFM_BACKEND={BACKEND} bash runtime/fast/build.sh sfm`."
        )
    return ct.CDLL(str(target))
