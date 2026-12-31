"""Build the Apple backend and run the standard CLI from a private Python tree."""
import fcntl
import hashlib
from importlib.util import find_spec
import os
from pathlib import Path
import platform
import subprocess
import sys
import tempfile


HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[2]


def sources():
    """The CLI, workbench and subprocesses must use the same Python modules."""
    yield ROOT / "scripts/check_native.py"
    for folder in ("instantmap", "runtime/stream"):
        for path in sorted((ROOT / folder).rglob("*.py")):
            parts = path.relative_to(ROOT / folder).parts
            if parts[0] not in ("web", "samples", "tests", "build") and not path.is_symlink():
                yield path


def prepare(cache):
    """Apply the Apple bindings only to fresh copies, never the checkout."""
    bindings = (HERE / "bindings.patch").read_bytes()
    files = {p.relative_to(ROOT): p.read_bytes() for p in sources()}
    digest = hashlib.sha256(Path(__file__).read_bytes())
    digest.update(bindings)
    for name, data in files.items():
        digest.update(bytes(name) + b"\0" + hashlib.sha256(data).digest())
    app = cache / digest.hexdigest()[:20]
    if app.is_dir():
        return app

    # Keep in-flight workers on their original version if the checkout changes.
    with tempfile.TemporaryDirectory(dir=cache) as scratch:
        stage = Path(scratch) / "app"
        for name, data in files.items():
            dest = stage / name
            dest.parent.mkdir(parents=True, exist_ok=True)
            dest.write_bytes(data)
        # No Git worktree, index, symlinks or user data are visible to git apply.
        subprocess.run(["/usr/bin/git", "apply", "--no-index", "--whitespace=error", "-"],
                       cwd=stage, input=bindings, check=True,
                       env={"PATH": os.defpath, "GIT_CEILING_DIRECTORIES": str(cache)})
        for name in ("frontend", "runtime/fast"):
            (stage / name).symlink_to(os.path.relpath(ROOT / name, (app / name).parent))
        stage.rename(app)
    return app


def build():
    cache = ROOT / ".build/apple"
    cache.mkdir(mode=0o700, parents=True, exist_ok=True)
    with (cache / "build.lock").open("a") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX)
        app = prepare(cache)
        for directory, target in ((HERE, "sfm"), (HERE / "gs", "all")):
            subprocess.run(["make", "-s", "-j2", f"PYTHON={sys.executable}", target],
                           cwd=directory, check=True)
    return app


def configure(app):
    # A Python process started from the repository would otherwise load the CUDA
    # package from cwd before PYTHONPATH. This also applies to the child workers.
    os.environ["PYTHONSAFEPATH"] = "1"
    os.environ["INSTANTMAP_ROOT"] = str(ROOT)
    os.environ.setdefault("VECLIB_MAXIMUM_THREADS", "1")
    assets = Path(os.environ.get("INSTANTMAP_ZIPDEPTH_ROOT") or "workspace/zipdepth").expanduser()
    os.environ["INSTANTMAP_ZIPDEPTH_ROOT"] = str(ROOT / assets)
    paths = [str(app), str(app / "runtime/stream")]
    paths.extend(p for p in os.getenv("PYTHONPATH", "").split(os.pathsep) if p)
    os.environ["PYTHONPATH"] = os.pathsep.join(dict.fromkeys(paths))


def main(args):
    if args and not any(a in ("-h", "--help", "--version") for a in args) and args[0] != "connect":
        if sys.platform != "darwin" or platform.machine() != "arm64" or sys.version_info < (3, 11):
            raise SystemExit("Use native arm64 Python 3.11+ on macOS. See runtime/fast/apple/README.md")
        required = ["numpy", "scipy", "PIL", "cv2", "pycolmap"]
        if args[0] == "serve":
            required.extend(["fastapi", "uvicorn", "websockets"])
        missing = [name for name in required if find_spec(name) is None]
        if missing:
            raise SystemExit(f"Missing {', '.join(missing)}. See runtime/fast/apple/README.md")
        try:
            configure(build())
        except (OSError, subprocess.CalledProcessError) as exc:
            raise SystemExit(f"Apple build failed ({exc}). See runtime/fast/apple/README.md") from exc
    os.execv(sys.executable, [sys.executable, "-Bu", "-m", "instantmap", *args])


if __name__ == "__main__":
    main(sys.argv[1:])
