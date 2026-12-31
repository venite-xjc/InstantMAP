"""Independent V2 plane loss checks on fixed optimizer inputs."""
import ctypes
import os
import unittest
from unittest.mock import patch

import numpy as np

from runtime.fast.apple.gs.planes import settings
from runtime.fast.apple.gs.tests.test_gs import Engine, VIEW, raw, splats
from runtime.fast.apple.gs.tests.test_planes import angled_scene


def compute(g, views, rgb, step=1, preset="full", normal=.01, flatten=1., distortion=.4,
            start=1, interval=1, focal=19., extent=4.):
    b, _, h, w = rgb.shape
    with Engine(g, True) as e:
        if preset:
            e.configure_planes(preset=preset, start=start, interval=interval, normal=normal,
                               flatten=flatten, distortion=distortion)
        image = e.run(views, w, h, focal, step=step, targets=rgb, degree=0, extent=extent,
                      quantized=False, compact=1, readback=True)
        result = dict(image=image, model=e.read(), moment=e.read(1), count=e.plane_draws(),
                      projected=raw(e, 5, (b, len(g), 12)))
        if result["count"]:
            n = b if preset == "full" else 1
            data = ctypes.cast(e.lib.gs_address(e.handle, 9), ctypes.POINTER(ctypes.c_uint16))
            packed = np.ctypeslib.as_array(data, shape=(n, h, w, 4)).view("f2").copy()
            result.update(nd=raw(e, 6, (n, h, w, 4)), z=raw(e, 7, (n, h, w)),
                          grad=raw(e, 8, (n, len(g), 4)), packed=packed)
        for a in result.values():
            if not np.isfinite(a).all():
                raise AssertionError("Nonfinite output from InstantPGSR")
    return result


def objective(nd, alpha, target, f):
    """Direct L1 objective in double precision. Alpha and edge weights stay detached."""
    h, w = alpha.shape
    y, x = np.mgrid[:h, :w]
    ray = np.stack(((x-(w-1)/2)/f, (y-(h-1)/2)/f, np.ones_like(y)), -1)
    q = -(nd[:, :, :3]*ray).sum(-1)
    z = np.divide(nd[..., 3], q, out=np.zeros_like(q), where=(q>1.e-5) & (nd[..., 3]>0))
    xyz = z[..., None]*ray
    cross = np.cross(xyz[1:-1, 2:]-xyz[1:-1, :-2], xyz[:-2, 1:-1]-xyz[2:, 1:-1])
    length = np.linalg.norm(cross, axis=2)
    valid = (alpha[1:-1, 1:-1]>.1) & (length>1.e-11)
    for view in (z[1:-1, 1:-1], z[1:-1, 2:], z[1:-1, :-2], z[2:, 1:-1], z[:-2, 1:-1]):
        valid &= view>0
    y = target.astype("d")
    gx = np.abs(y[:, 1:-1, 2:]-y[:, 1:-1, :-2]).sum(0)
    gy = np.abs(y[:, 2:, 1:-1]-y[:, :-2, 1:-1]).sum(0)
    edge = np.maximum(gx, gy)
    gates = (1-(edge-edge.min())/max(1, np.ptp(edge)))**2
    normals = cross[valid]/length[valid, None]
    residual = nd[1:-1, 1:-1, :3][valid] - normals*alpha[1:-1, 1:-1][valid, None]
    return (gates[valid]*np.abs(residual).sum(-1)).sum() / gates.size


class Supervision(unittest.TestCase):
    def test_config_and_schedule(self):
        with patch.dict(os.environ, {}, clear=True):
            self.assertEqual(settings(None, None), dict(preset="fast", normal=.015, interval=1,
                                                       distortion=.4, start=1, flatten=1.))
            self.assertEqual(settings("full", 0)["normal"], .01)
        for preset, distortion in (("wrong", .1), ("fast", float("nan")), ("full", 10.1)):
            with self.assertRaises(ValueError):
                settings(preset, distortion)
        g, v = angled_scene()
        rgb = np.full((1, 3, 11, 19), 64, "u1")
        baseline = compute(g, v, rgb, preset=None)
        skipped = compute(g, v, rgb, start=2, flatten=0)
        self.assertEqual(skipped["count"], 0)
        for k in ("projected", "model", "moment"):
            np.testing.assert_allclose(baseline[k], skipped[k], atol=2.e-6, rtol=1.e-5)
        for step, expected in ((1, 0), (2, 1), (3, 0), (5, 1)):
            self.assertEqual(compute(g, v, rgb, start=2, interval=3, step=step)["count"], expected)

    def test_fast_camera_and_full(self):
        g, v = angled_scene()
        cams = np.concatenate((v, VIEW, v, VIEW))
        cams[2:, 0, 3] -= .15
        rgb = np.random.default_rng(125).integers(0, 256, (4, 3, 13, 21), dtype="u1")
        base = compute(g, cams, rgb, preset=None)
        full = compute(g, cams, rgb)
        np.testing.assert_array_equal(full["image"], base["image"])
        self.assertTrue(np.any(abs(full["moment"] - base["moment"]) > 1.e-6))
        for i in range(4):
            one = compute(g, cams, rgb, step=i+1, preset="fast")
            solo = compute(g, cams[i:i+1], rgb[i:i+1], step=i+1, normal=.04, distortion=1.6)
            np.testing.assert_array_equal(one["image"], base["image"])
            for k in ("nd", "z"):
                np.testing.assert_array_equal(one[k][0], full[k][i])
                np.testing.assert_array_equal(one[k], solo[k])
            np.testing.assert_allclose(one["grad"], solo["grad"], rtol=1.e-3, atol=3.e-6)
            self.assertGreater(np.linalg.norm(one["grad"]), 1.e-5)
            rest = np.arange(4) != i
            np.testing.assert_allclose(one["projected"][rest], base["projected"][rest],
                                       rtol=1.e-5, atol=2.e-6)

    def test_normal_numeric_derivative(self):
        g, v = angled_scene()
        h, w, f = 13, 19, 15.
        rgb = np.random.default_rng(8).integers(0, 256, (1,3,h,w), dtype="u1")
        result = compute(g, v, rgb, normal=.02, distortion=0, focal=f)
        a = 1.-result["image"][0, :, :, 3].astype("d")
        nd = result["nd"][0].astype("d")
        actual = result["packed"][0].astype("d")
        self.assertGreater(np.abs(actual).max(), .0001)
        self.assertLess(np.abs(actual).max(), 1.)  # No tangent clamp on this fixture.
        # Include both the direct and four-neighbor paths for every plane parameter.
        expected = np.zeros_like(actual)
        for index in np.ndindex(nd.shape):
            if not a[index[:2]]:
                continue
            plus = nd.copy()
            minus = nd.copy()
            delta = 1.e-8
            plus[index] += delta
            minus[index] -= delta
            expected[index] = .02*(objective(plus, a, rgb[0], f)-objective(minus, a, rgb[0], f))/(2*delta)
        np.testing.assert_allclose(actual, expected, atol=3.e-7, rtol=.002)

    def test_distortion_and_flatten(self):
        g = splats(2)
        g[:, 2] = [2., 4.]
        g[:, 6] = np.log(.08)
        target = np.full((1, 3, 1, 1), 82, dtype="u1")
        geom = compute(g, VIEW, target, focal=10., normal=0, distortion=.4)
        base = compute(g, VIEW, target, focal=10., preset=None)
        flat = compute(g, VIEW, target, focal=10., normal=0, distortion=0)
        self.assertEqual(flat["count"], 0)
        # Adam beta1 = .6. Only the shortest log-scale gets flatten * B / (N * extent).
        dm = flat["moment"][:, :11] - base["moment"][:, :11]
        want = np.zeros_like(dm)
        want[:, 6] = .4 * np.exp(g[:, 6]) / 8.
        np.testing.assert_allclose(dm, want, rtol=1.e-5, atol=1.e-7)
        # Evaluate the weighted variance independently of the backward implementation.
        weights = []
        t = 1.
        for row in g:
            opacity = .5/(1+.1/(10*.2/row[2])**2)
            alpha = np.float16(2.**float(np.float16(np.log2(np.float16(opacity)))))
            weight = float(np.float16(t*alpha))
            weights.append(weight)
            t = float(np.float16(t-weight))
        def variance(planes):
            u = (planes[:, 3]+planes[:, 2])/(planes[:, 3]-planes[:, 2])
            return .4 * np.dot(weights, (u-np.average(u, weights=weights))**2)
        planes = np.array([[0., 0., -1., .5], [0., 0., -1., 1.]])
        eps = np.eye(8).reshape(-1, 2, 4)*1.e-6
        expected = np.array([(variance(planes+d)-variance(planes-d))/2.e-6 for d in eps]).reshape(2, 4)
        np.testing.assert_allclose(geom["grad"][0], expected, atol=2.e-5, rtol=.004)
        self.assertGreater(np.linalg.norm((geom["projected"]-base["projected"])[..., 7]), 1.e-5)
