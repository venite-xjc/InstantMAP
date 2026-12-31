"""Offline interoperability checks for the Apple back end."""

import json
import tempfile
import unittest
from pathlib import Path

import cv2
import numpy as np

from runtime.fast.apple.build.selection import global_config
from runtime.fast.apple.build.solve import sequence
from runtime.fast.apple.build.solve.guard import GeometryConstraints
from runtime.fast.apple.gs.engine import Engine, save_ply


def model():
    g = np.zeros((5, 60), "f")
    g[:, 2] = [1, 2.2, 3.8, 5, -0.1]
    g[:, 3] = [-5, 1, 1, 1, 1]
    g[:, 4:7] = np.log(0.35)
    g[:, 8] = 1
    return g


class Offline(unittest.TestCase):
    def test_sequence9(self):
        cfg = global_config()
        sequence.configure_sfm(cfg, span=9, cap=4608, cyclic=False, focal=0.0, fast=True)
        self.assertEqual((cfg.features, cfg.ba_rounds, cfg.ba_steps, cfg.polish), (4608, 3, 32, 8))
        for n in (3, 10, 11, 128):
            pairs, required = sequence._candidates(n, cfg.adjacent, cfg.cyclic)
            dense = np.stack(np.triu_indices(n, 1), 1)
            keep = sequence.ordered(dense, np.zeros(len(dense)), n, cfg)
            np.testing.assert_array_equal(pairs, dense[keep])
            self.assertTrue(required.all())

    def test_free_space_veto_and_depth_limit(self):
        self.assertEqual(GeometryConstraints.steps, (380, 570, 740, 865, 935))
        poses = np.zeros((4, 12), "f")
        poses[:, :9] = np.eye(3).reshape(-1)
        grid = np.full((4, 2, 3), 4, "f")
        base = model()
        # Near z=1 gets three strong votes. The fourth view supports z=2.2,
        # vetoing its attenuation. The z<0 point needs no scale clipping.
        grid[-1] = 2.2
        with Engine(base, train=True) as e:
            self.assertEqual(e.constrain(poses, grid, 80, 48, 100, 6, 0.25), [1, 1, 4])
            expected = base.copy()
            expected[0, 3] -= 0.75
            expected[:4, 4:7] = np.log(base[:4, 2:3] * 6 / 100)
            np.testing.assert_allclose(e.read(), expected, rtol=0, atol=5e-7)
            np.testing.assert_array_equal(e.read(1), 0)
            with self.assertRaises(ValueError):
                e.constrain(poses, grid[:2], 80, 48, 100, 6, 0.25)

    def test_archive_renderer(self):
        from viewer import Renderer

        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            g = model()
            save_ply(root / "gs/onlinegs.ply", g)
            meta = dict(width=320, height=240, focal=280, extent=2, gaussians=len(g), steps=1000)
            (root / "gs/onlinegs.json").write_text(json.dumps(meta))
            (root / "run.json").write_text(json.dumps(dict(gssink=dict(world_scale=1))))
            np.savez(
                root / "trajectory.npz",
                final=np.eye(4)[None, :3],
                intrinsics=[280, 160, 120, 0],
                frame_ids=[7],
            )
            view = Renderer.from_run(root)
            try:
                data, info = view.render(dict(frame=7, width=320))
                self.assertEqual(info["frame"], 7)
                image = cv2.imdecode(np.frombuffer(data, "u1"), cv2.IMREAD_COLOR)
                self.assertEqual(image.shape, (240, 320, 3))
                self.assertGreater(image[120, 160].mean(), 90)
                _, meta = view.render(dict(frame=7, width=320, pick=[0.5, 0.5]))
                self.assertAlmostEqual(meta["pivot"]["depth"], 2.2 / 2, places=5)
                np.testing.assert_array_equal(view.engine.read(), g)
                with self.assertRaises(ValueError):
                    view.render(dict(frame=3))
            finally:
                view.close()
            with self.assertRaises(RuntimeError):
                view.render({})
