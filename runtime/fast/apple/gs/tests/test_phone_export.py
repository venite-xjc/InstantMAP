"""Exercise the same mobile archive conversion as the desktop export action."""
import json
from pathlib import Path
import sys
from tempfile import TemporaryDirectory
import unittest

import numpy as np

from instantmap.instantgs.gaussian import export_gaussians
from runtime.fast.apple.gs.engine import load_ply, save_ply


@unittest.skipUnless(sys.platform == "darwin", "Apple archive backend")
class PhoneExport(unittest.TestCase):
    def test_archive(self):
        with TemporaryDirectory() as directory:
            root = Path(directory)
            gs = root / "gs"
            gs.mkdir()
            model = np.random.default_rng(7).normal(size=(13, 60)).astype("f")
            model[:, 7] = 0
            save_ply(gs / "onlinegs.ply", model)
            poses = np.tile(np.eye(4)[:3], (4, 1, 1))
            poses[0, :, 3] = [1, 2, 3]
            poses[1, 0, 0] = np.nan
            np.savez(root / "trajectory.npz", final=poses, registered=[1, 1, 0, 1], frame_ids=[4, 5, 8, 11])
            meta = dict(gaussians=13, steps=1000, width=1280, height=720, focal=1150.)
            (gs / "onlinegs.json").write_text(json.dumps(meta))
            (root / "run.json").write_text(json.dumps(dict(gssink=dict(world_scale=10.))))
            dest = root / "out"
            cloud = export_gaussians(root, dest)
            self.assertEqual(cloud, dest / "point_cloud/iteration_1000/point_cloud.ply")
            self.assertEqual(cloud.read_bytes(), (gs / "onlinegs.ply").read_bytes())
            np.testing.assert_array_equal(load_ply(cloud), model)
            cameras = json.loads((dest / "cameras.json").read_text())
            self.assertEqual([v["img_name"] for v in cameras], ["00000004", "00000011"])
            self.assertEqual(cameras[0]["position"], [-10., -20., -30.])
            self.assertEqual(cameras[1]["fy"], 1150.)
            with self.assertRaises(FileExistsError):
                export_gaussians(root, dest)
            (gs / "onlinegs.json").write_text(json.dumps(dict(meta, gaussians=14)))
            with self.assertRaises(ValueError):
                export_gaussians(root, root / "bad")
            self.assertFalse((root / "bad").exists())
