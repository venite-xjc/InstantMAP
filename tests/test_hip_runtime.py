"""Runtime wave32 guard and target checks (no GPU required)."""
import ctypes as ct
import os
from pathlib import Path
import subprocess
import sys
import unittest
from unittest import mock

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "runtime" / "fast"))
os.environ["SFM_BACKEND"] = "hip"
import native_lib


class FakeRuntime:
    def __init__(self, sizes):
        self.sizes = sizes

    def hipGetDeviceCount(self, pointer):
        pointer._obj.value = len(self.sizes)
        return 0

    def hipDeviceGetAttribute(self, pointer, attribute, device):
        if attribute != native_lib._HIP_DEVICE_ATTRIBUTE_WARP_SIZE:
            return 1
        pointer._obj.value = self.sizes[device]
        return 0


class HipRuntimeTests(unittest.TestCase):
    def test_accepts_wave32_devices(self):
        with mock.patch.object(native_lib, "_hip_runtime", return_value=FakeRuntime((32, 32))):
            self.assertEqual(native_lib.check_hip_wave32(), (32, 32))

    def test_rejects_any_wave64_device(self):
        with mock.patch.object(native_lib, "_hip_runtime", return_value=FakeRuntime((32, 64))):
            with self.assertRaisesRegex(RuntimeError, r"\(32, 64\)"):
                native_lib.check_hip_wave32()

    def test_build_rejects_non_wave32_architecture(self):
        from tempfile import TemporaryDirectory
        with TemporaryDirectory() as tmp:
            root = Path(tmp)
            (root / "bin").mkdir()
            (root / "bin/hipcc").write_text("#!/bin/sh\n")
            (root / "bin/hipcc").chmod(0o755)
            (root / "Eigen").mkdir()
            (root / "Eigen/Core").write_text("")
            env = {**os.environ, "SFM_BACKEND": "hip", "SFM_ARCH": "gfx942",
                   "SFM_ROCM_HOME": str(root), "EIGEN_INCLUDE_DIR": str(root)}
            result = subprocess.run(
                ["bash", str(ROOT / "runtime/fast/build.sh"), "sfm"],
                env=env, capture_output=True, text=True,
            )
        self.assertNotEqual(result.returncode, 0)
        self.assertIn("wave32", result.stderr)


if __name__ == "__main__":
    unittest.main()
