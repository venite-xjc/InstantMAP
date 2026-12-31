"""Independent projection and plane checks against deacf148 native/z_planes.cu."""
import json
import tempfile
import unittest
from pathlib import Path

import cv2
import numpy as np
from scipy.spatial.transform import Rotation

from runtime.fast.apple.gs.engine import Engine, save_ply
from runtime.fast.apple.gs.tests.test_gs import VIEW, splats


def reference(model, view, w, h, fx, fy):
    """Dense CPU walk. Use compact=1 on Metal so no ellipse tails are culled by the tile budget."""
    R, t = view[:3, :3].astype("d"), view[:3, 3].astype("d")
    Y, X = np.mgrid[:h, :w]
    center = np.array([(w-1)/2, (h-1)/2])
    ray = np.stack(((X-center[0])/fx, (Y-center[1])/fy, np.ones_like(X)), -1)
    trans = np.ones((h, w))
    acc = np.zeros((h, w, 4))
    model = np.asarray(model, dtype="d")
    for i in np.argsort(model[:, :3] @ R[2] + t[2], kind="stable"):
        g = model[i]
        c = R @ g[:3] + t
        if c[2] <= .2:
            continue
        rot = R @ Rotation.from_quat(np.roll(g[8:12], -1)).as_matrix()
        n = rot[:, np.argmin(g[4:7])]
        if n @ c > 0:
            n = -n
        plane = np.r_[n, -n @ c]
        scale = np.exp(g[4:7])
        r = c[:2]/c[2]
        u, v = np.clip(r, [-.65*w/fx, -.65*h/fy], [.65*w/fx, .65*h/fy])
        J = np.array([[fx, 0, -fx*u], [0, fy, -fy*v]]) / c[2]
        M = J @ rot @ np.diag(scale)
        cov = M @ M.T
        filt = cov + .1*np.eye(2)
        # The packed conic and opacity are FP16. Plane evaluation is FP32 on device.
        A = (np.linalg.inv(filt)*(-.5/np.log(2))).astype("f2").astype("d")
        rho = np.sqrt(max(1.e-6, np.linalg.det(cov)) / np.linalg.det(filt))
        alpha = min(float(np.float16(rho/(1+np.exp(-g[3])))), 255/256)
        mx, my = r*np.array([fx, fy])+center
        delta = np.stack((X-mx, Y-my), -1)
        q = np.einsum("...i,ij,...j->...", delta, A, delta)
        alpha = alpha*np.exp2(np.minimum(0, q))
        mask = (alpha >= 1/256) & (trans >= 1/8192)
        acc[mask] += (trans[mask]*alpha[mask])[:, None]*plane
        trans[mask] *= 1-alpha[mask]
    den = -(acc[..., :3]*ray).sum(-1)
    z = np.divide(acc[..., 3], den, out=np.zeros_like(den), where=(den > 1.e-5) & (acc[..., 3] > 0))
    return dict(normal=acc[..., :3].transpose(2, 0, 1), distance=acc[..., 3], alpha=1-trans, depth=z)


def angled_scene():
    g = splats(4)
    g[:, :3] = [[.12, .04, 3.2], [-.07, .22, 2.1], [.03, -.12, 2.5], [0, 0, -.6]]
    g[:, 3] = [1.3, -.25, 1.6, 2.]
    g[:, 4:7] = np.log([[.062, .6, .55], [.45, .071, .55], [.39, .38, .085], [.2, .2, .05]])
    angles = [[4, 75, 2], [83, 11, 0], [16, -21, 9], [0, 0, 0]]
    g[:, 8:12] = np.roll(Rotation.from_euler("xyz", angles, degrees=True).as_quat(), 1, axis=1) * 1.31
    v = VIEW.copy()
    v[0, :3, :3] = Rotation.from_euler("xyz", [-5., 7., 12.], degrees=True).as_matrix()
    v[0, :3, 3] = [-.08, -.04, .15]
    v[0, 3, :3] = -v[0, :3, :3].T @ v[0, :3, 3]
    return g, v


class TestPlanes(unittest.TestCase):
    def check_model(self, g, v, w, h, fx, fy):
        with Engine(g) as e:
            before = e.run(v, w, h, fx, fy, compact=1)
            maps = e.run(v, w, h, fx, fy, compact=1, planes=True)
            np.testing.assert_array_equal(before, e.run(v, w, h, fx, fy, compact=1))
            np.testing.assert_array_equal(e.read(), g)
            rgb = (before[0, :, :, :3].clip(0, 1)*255+.5).astype("u1")
            np.testing.assert_array_equal(maps["rgb"], rgb.transpose(2, 0, 1))
            ref = reference(g, v[0], w, h, fx, fy)
            for k in ref:
                self.assertEqual(maps[k].dtype, np.float32)
                np.testing.assert_array_equal(maps[k] == 0, ref[k] == 0)
                np.testing.assert_allclose(maps[k], ref[k], atol=5.e-6, rtol=2.e-5, err_msg=k)
        return maps

    def test_tilted_occlusion_and_partial_tile(self):
        maps = self.check_model(*angled_scene(), 37, 23, 29, 31)
        self.assertGreater(np.count_nonzero(maps["depth"]), 100)
        self.assertGreater(maps["depth"].max(), 3)
        self.assertGreater(maps["alpha"].max(), .9)

    def test_tie_and_invalid_rays(self):
        g = splats(1)
        maps = self.check_model(g, VIEW, 33, 17, 28, 25)
        # Equal scales select +X. The origin is on the plane: distance and Z must be zero.
        self.assertGreater(maps["normal"][0, 8, 16], 0.)
        np.testing.assert_array_equal(maps["depth"], 0.)
        g[0, 2] = -.5
        maps = self.check_model(g, VIEW, 15, 7, 22, 22)
        np.testing.assert_array_equal(maps["alpha"], 0.)

    def test_long_lists_early_exit_and_reuse(self):
        g = splats(179)
        g[:, 6] = np.log(.045)
        g[:, 3] = -1.5
        g[-1, 3] = 50
        out = self.check_model(g, VIEW, 17, 9, 15, 14)
        self.assertLess(1-out["alpha"][4, 8], 1/8192)
        with Engine(g) as e:
            for w, h in [(47, 18), (1, 1), (16, 8), (1, 1)]:
                p = e.run(VIEW, w, h, 14, planes=True)
                self.assertEqual(p["depth"].shape, (h, w))
                self.assertTrue(np.isfinite(p["depth"]).all())
            with self.assertRaises(ValueError):
                e.run(np.repeat(VIEW, 2, axis=0), 16, 8, 10, planes=True)
            with self.assertRaises(ValueError):
                e.run(VIEW, 16, 8, 10, planes=True, step=1)

    def test_depth_preview(self):
        from runtime.fast.apple.gs.planes import PlanePreview
        preview = PlanePreview()
        meta = {"frame": 1}
        z = np.arange(1, 101, dtype="f").reshape(10, 10)
        alpha = np.ones_like(z)
        maps = {"depth": z, "alpha": alpha}
        preview.draw(maps, "depth", meta)
        self.assertEqual(meta["depth_range"], [3., 98.])
        alpha.fill(0)
        alpha[2, 2] = 1
        preview.draw(maps, "depth", meta)
        self.assertEqual(meta["depth_range"], [23., 23.])
        z[2, 2] = np.nan
        self.assertFalse(preview.draw(maps, "depth", meta).any())
        self.assertIsNone(meta["depth_range"])

    def test_saved_channels(self):
        from viewer import Renderer
        with tempfile.TemporaryDirectory() as d:
            root = Path(d)
            g = splats(1)
            g[0, 6] = -4
            g[0, 3] = 4
            save_ply(root / "gs/onlinegs.ply", g)
            meta = dict(width=320, height=240, extent=2, gaussians=1, steps=1000)
            (root / "gs/onlinegs.json").write_text(json.dumps(meta))
            np.savez(root/"trajectory.npz", final=np.eye(4)[None, :3], intrinsics=[280, 160, 120, 0],
                     frame_ids=[7])
            with self.assertRaises(ValueError):
                Renderer.from_run(root, planes=True)
            run = dict(backend="instantpgsr", gssink=dict(world_scale=1))
            (root/"run.json").write_text(json.dumps(run))
            view = Renderer.from_run(root, planes=True)
            try:
                for channel in ("depth", "normal", "rgb"):
                    data, info = view.render(dict(frame=7, width=320, channel=channel))
                    self.assertEqual(info["channel"], channel)
                    img = cv2.imdecode(np.frombuffer(data, "u1"), cv2.IMREAD_COLOR)
                    self.assertEqual(img.shape, (240, 320, 3))
                    self.assertGreater(img[120, 160].mean(), 40)
                    self.assertEqual(img[0, 0].max(), 0)
                    if channel == "depth":
                        np.testing.assert_allclose(info["depth_range"], [2., 2.], atol=1.e-5)
            finally:
                view.close()
