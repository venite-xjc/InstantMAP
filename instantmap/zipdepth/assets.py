"""Single source of truth for the optional model. No Torch or NumPy imports."""
import os
from pathlib import Path

URL = "https://github.com/fabiotosi92/ZipDepth.git"
REVISION = "91f3fd21e131641f51e8d35736d1958350180e3a"
WEIGHTS = "zipdepth_base.pth"
SHA256 = "a55910bb0b99c8c5e641cb9206e810b269690ad94e8a2ef08c827c4679391a65"


def asset_root():
    """Keep relative paths stable when a worker changes its working directory."""
    project = Path(__file__).resolve().parents[2]
    path = Path(os.getenv("INSTANTMAP_ZIPDEPTH_ROOT") or "workspace/zipdepth").expanduser()
    return (project / path).resolve()


ZIP = asset_root()
BATCH, HEIGHT, WIDTH = 8, 384, 576
