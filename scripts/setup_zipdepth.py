"""Fetch the official ZipDepth checkout and base checkpoint into the workspace.

Requires Git and Python only. No packages are installed and no existing
checkout or checkpoint is updated. Use --check for an offline verification.
"""
import argparse
import hashlib
import os
from pathlib import Path
import shutil
import subprocess
import sys
import tempfile

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from instantmap.zipdepth.assets import URL, REVISION, WEIGHTS, SHA256, asset_root
ROOT = asset_root()


def git(path, *args):
    return subprocess.check_output(
        ["git", "-C", str(path), *args], text=True
    ).strip()


def verify_weights(path):
    digest = hashlib.sha256()
    with path.open("rb") as file:
        for block in iter(lambda: file.read(1024 * 1024), b""):
            digest.update(block)
    if digest.hexdigest() != SHA256:
        raise ValueError(f"SHA-256 mismatch for {path}. Existing files left untouched.")


def verify_checkout(repo):
    if not (repo / ".git").exists() or git(repo, "rev-parse", "HEAD") != REVISION:
        raise ValueError(f"Expected the official ZipDepth revision {REVISION} at {repo}")
    if git(repo, "diff", "--name-only", "HEAD", "--"):
        raise ValueError(f"Local edits in {repo}. Choose a separate directory with --root.")
    verify_weights(repo / "checkpoints" / WEIGHTS)


def setup(root, check=False):
    repo, weights = root / "ZipDepth", root / WEIGHTS
    have_weights = os.path.lexists(weights)
    if have_weights or check:
        verify_weights(weights)
    if os.path.lexists(repo) or check:
        verify_checkout(repo)
    else:
        root.mkdir(parents=True, exist_ok=True)
        with tempfile.TemporaryDirectory(dir=root, prefix=".zipdepth-") as tmp:
            staged = Path(tmp) / "ZipDepth"
            staged.mkdir()
            git(staged, "init", "-q")
            git(staged, "remote", "add", "origin", URL)
            git(staged, "fetch", "--depth=1", "origin", REVISION)
            git(staged, "checkout", "-q", "--detach", REVISION)
            verify_checkout(staged)
            if os.path.lexists(repo):
                raise FileExistsError(repo)
            staged.rename(repo)
    if not have_weights:
        # Publish a verified independent copy, without a partial output or
        # replacing an existing file if two installations run concurrently.
        with tempfile.TemporaryDirectory(dir=root, prefix=".zipdepth-") as tmp:
            staged = Path(tmp) / WEIGHTS
            shutil.copyfile(repo / "checkpoints" / WEIGHTS, staged)
            verify_weights(staged)
            os.link(staged, weights)
    print(f"ZipDepth {REVISION}  {repo}")
    print(f"SHA-256 {SHA256}  {weights}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, default=ROOT, help="Directory for ZipDepth/ and its .pth file")
    parser.add_argument("--check", action="store_true", help="Verify local files without downloads")
    args = parser.parse_args()
    try:
        dest = args.root.expanduser().resolve()
        setup(dest, args.check)
        if dest != ROOT:
            import shlex
            print("For builds and training, set export INSTANTMAP_ZIPDEPTH_ROOT=" + shlex.quote(str(dest)))
    except (OSError, ValueError, subprocess.CalledProcessError) as error:
        raise SystemExit(f"ZipDepth setup failed: {error}") from error
