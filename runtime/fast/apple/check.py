"""Run the Apple tests with the same Python modules as the workbench."""
import os
import subprocess
import sys

from launch import HERE, ROOT, build, configure


def main():
    os.umask(0o077)
    os.environ.update(PYTHONDONTWRITEBYTECODE="1", OPENBLAS_NUM_THREADS="1")
    configure(build())
    for suite in (HERE / "tests", HERE / "gs/tests"):
        subprocess.run([sys.executable, "-B", "-m", "unittest", "discover", "-s", str(suite)],
                       cwd=ROOT, check=True)


if __name__ == "__main__":
    main()
