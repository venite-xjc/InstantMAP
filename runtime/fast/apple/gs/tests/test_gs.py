"""Independent checks for the Apple InstantGS training and rendering path."""

import ctypes
import hashlib
import tempfile
import unittest
from pathlib import Path

import cv2
import numpy as np
from runtime.fast.apple.gs.engine import Engine, load_ply, save_ply
from runtime.fast.apple.gs.render import score, select_cameras
from runtime.fast.apple.gs.scene import plan, scene_radius, split_views
from runtime.fast.apple.gs.tests.reference_blend import reference, half, row_pairs
from scipy.spatial.transform import Rotation

VIEW = np.eye(4, dtype="f")[None]
C0 = 0.282094791773878


def splats(n):
    g = np.zeros((n, 60), "f")
    g[:, 2] = np.linspace(2, 3, n)
    g[:, 4:7] = np.log(0.2)
    g[:, 8] = 1
    return g


def loss(rgb, gt):
    # CPU double-precision objective. Unlike evaluation SSIM this uses a 3x3 window.
    k = np.array([0.307801329123, 0.384397341753, 0.307801329123])

    def blur(t):
        return cv2.sepFilter2D(t, -1, k, k, borderType=cv2.BORDER_CONSTANT)

    a, b = blur(rgb), blur(gt)
    cov = blur(rgb * gt) - a * b
    ssim = (
        (2 * a * b + 0.0001)
        * (2 * cov + 0.0009)
        / ((a * a + b * b + 0.0001) * (blur(rgb**2 + gt**2) - a * a - b * b + 0.0009))
    )
    return (0.35 * abs(rgb - gt) + 6 * (rgb - gt) ** 2 + 0.65 * (1 - ssim)).mean()


def raw(e, which, shape):
    addr = e.lib.gs_address(e.handle, which)
    return np.ctypeslib.as_array(ctypes.cast(addr, ctypes.POINTER(ctypes.c_float)), shape=shape).copy()


def finite(f, x, eps=1e-5):
    return (f(x + eps) - f(x - eps)) / (2 * eps)


class MetalTraining(unittest.TestCase):
    def test_indexed_training(self):
        # Consecutive queued updates, repeated views and changes in target size.
        rng = np.random.default_rng(211)
        g = splats(67)
        g[:, :2] = rng.uniform(-.25, .25, (len(g), 2))
        with Engine(g, True, packed=True) as ref, Engine(g, True, packed=True) as test:
            for step, ids, w in [(1, [4], 16), (2, [1, 0, 1, 3], 64), (3, [2, 0, 4], 35),
                                 (4, [3, 4], 32), (5, [0, 4], 16), (6, [4], 16)]:
                images = rng.integers(256, size=(5, 3, 16, w), dtype="u1")
                cameras = np.repeat(VIEW, len(ids), axis=0)
                cameras[:, 0, 3] = np.arange(len(ids)) * .03
                kw = dict(step=step, readback=step == 5)
                a = ref.run(cameras, w, 16, 20, targets=images[ids], **kw)
                b = test.run(cameras, w, 16, 20, targets=images, target_indices=ids, **kw)
                images.fill(0)
                if step == 4:
                    np.testing.assert_array_equal(test.score(1), ref.score(1))
                if step == 5:
                    np.testing.assert_array_equal(a, b)
            for i in range(3):
                np.testing.assert_array_equal(test.read(i).view("u4"), ref.read(i).view("u4"))
            for ids in ([-1], [5], [2**32], [1.1], [0, 1]):
                with self.assertRaises(ValueError):
                    test.run(VIEW, 16, 16, 20, step=7, targets=images, target_indices=ids)

    def test_packed_state(self):
        # One tile gives a deterministic order for every atomic reduction.
        # Include the last partial exponent block, a prune and an EMA tail.
        g = splats(67)
        rng = np.random.default_rng(93)
        g[:, :2] = rng.uniform(-.2, .2, (len(g), 2))
        g[7, 3] = -10
        g[:, 12:15] = rng.normal(0, .1, (len(g), 3))
        g[:, 15:] = rng.integers(-127, 128, (len(g), 45)) * (2. ** -11)
        gt = rng.integers(0, 256, (1, 3, 8, 16), dtype="u1")
        with Engine(g, True) as full, Engine(g, True, packed=True) as packed:
            np.testing.assert_array_equal(packed.read(), g)
            for step in (1, 201, 499, 749, 751, 841, 999):
                result = [e.run(VIEW, 16, 8, 15, step=step, targets=gt, readback=True)
                          for e in (full, packed)]
                np.testing.assert_array_equal(*result)
                if step in (749, 999):
                    event = 750 if step == 749 else 1000
                    self.assertEqual(full.event(event, 1.0), packed.event(event, 1.0))
                    self.assertEqual(packed.n, 66)
                for i in range(3):
                    np.testing.assert_array_equal(full.read(i), packed.read(i))
            with self.assertRaisesRegex(RuntimeError, "quantized training"):
                packed.run(VIEW, 16, 8, 15, step=1, targets=gt, quantized=False)
        g[0, 15] = .1234567
        with self.assertRaisesRegex(RuntimeError, "initial SH"):
            Engine(g, True, packed=True)

    def test_packed_tile_reduction(self):
        # Equal depth across a 1024-entry merge, several tiles per splat,
        # and a two-view tail that reuses the larger four-view buffers.
        rng = np.random.default_rng(914)
        g = splats(1061)
        g[:, 2] = 2
        g[:, :2] = rng.uniform(-.06, .06, (len(g), 2))
        g[:, 3] = -3
        g[:, 12:15] = rng.normal(0, .5, (len(g), 3))
        g[-5:, 2] = -2
        views = np.repeat(VIEW, 4, axis=0)
        views[:, 0, 3] = [-.03, 0, .03, .07]
        views[:, 3, 0] = -views[:, 0, 3]
        with Engine(g, True, packed=True) as a, Engine(g, True, packed=True) as b:
            for count, w, h, step in ((4, 63, 35, 1), (2, 33, 17, 751), (1, 8, 8, 999)):
                gt = rng.integers(0, 256, (count, 3, h, w), dtype="u1")
                def run(e):
                    return e.run(views[:count], w, h, w, step=step, targets=gt, readback=True)

                image = run(a)
                np.testing.assert_array_equal(image, run(b))
                shape = (count, len(g), 12)
                grad = raw(a, 5, shape)
                np.testing.assert_array_equal(grad, raw(b, 5, shape))
                np.testing.assert_array_equal(grad[:, -5:], 0)
                for i in range(3):
                    np.testing.assert_array_equal(a.read(i), b.read(i))
                if step == 1:
                    with Engine(g, True) as reference:
                        np.testing.assert_array_equal(image, run(reference))
                        expected = raw(reference, 5, shape)
                        self.assertGreater(np.linalg.norm(expected), 0)
                        self.assertLess(np.linalg.norm(grad - expected), 5.e-5 * np.linalg.norm(expected))

            # If there are no tile pairs, the previous step's gradients must be gone.
            behind = VIEW.copy()
            behind[0, 2, 3] = -20
            behind[0, 3, 2] = 20
            a.run(behind, 8, 8, 8, step=999, targets=gt)
            np.testing.assert_array_equal(raw(a, 5, (1, len(g), 12)), 0)

    def test_packed_gradient_readback(self):
        # A diagnostic read can happen after pruning has changed the model
        # size. The returned gradients must still describe the original draw.
        g = splats(97)
        g[:, 0] = np.linspace(-0.45, 0.45, len(g))
        g[-11:, 3] = -12
        views = np.repeat(VIEW, 2, axis=0)
        views[1, 2, 3], views[1, 3, 2] = -20, 20
        target = np.full((2, 3, 27, 61), 205, "u1")
        shape = (2, len(g), 12)
        with Engine(g, True, packed=True) as a, Engine(g, True, packed=True) as b:
            for e in (a, b):
                e.set_maps(np.ones((2, 27, 61), "f2"))
                e.run(views, 61, 27, 50, step=600, targets=target)
                e.run(views, 61, 27, 50, step=749, targets=target)
            before = raw(a, 5, shape)
            self.assertTrue(np.isfinite(before).all() and np.any(before[0]))
            np.testing.assert_array_equal(before[1], 0)
            for e in (a, b):
                self.assertEqual(e.event(750, 1.0)["after"], len(g) - 11)
                np.testing.assert_array_equal(raw(e, 5, shape), before)
                np.testing.assert_array_equal(raw(e, 5, shape), before)
            for i in range(3):
                np.testing.assert_array_equal(a.read(i), b.read(i))

    def test_packed_loss_strips(self):
        # The original tiled kernel remains the reference. Check every channel
        # at both halos and at partial SIMD groups, including a one-pixel tail.
        rng = np.random.default_rng(149)
        model = splats(39)
        model[:, :2] = rng.uniform(-1, 1, (len(model), 2))
        model[:, 12:15] = rng.normal(0, .4, (len(model), 3))
        for w, h, b in ((1, 1, 1), (27, 31, 2), (28, 32, 4), (29, 33, 3), (57, 65, 4), (119, 79, 2)):
            with self.subTest(size=(w, h), views=b):
                views = np.repeat(VIEW, b, axis=0)
                views[:, 0, 3] = np.linspace(-.3, .3, b)
                targets = rng.integers(0, 256, (b, 3, h, w), dtype="u1")
                targets[0, :, :h // 2] = 255
                gradients = []
                for packed in (False, True):
                    with Engine(model, True, packed=packed) as engine:
                        engine.run(views, w, h, max(w, h), step=752, targets=targets)
                        gradients.append(raw(engine, 4, (b, h, w, 4)))
                np.testing.assert_array_equal(*gradients)

    def test_multiview_quads_and_loss_halo(self):
        # Cross both 16x8 raster and 16x16 loss tiles, including a final
        # one-pixel row/column. Each view has a different pose and target.
        w, h = 33, 17
        rng = np.random.default_rng(15)
        g = splats(47)
        g[:, :2] = rng.uniform(-1.3, 1.3, (len(g), 2))
        g[:, 12:] = rng.normal(0, 0.06, (len(g), 48))
        v = np.repeat(VIEW, 4, axis=0)
        v[:, 0, 3] = [-0.25, 0.03, 0.23, 0.51]
        v[:, 3, 0] = -v[:, 0, 3]
        target = rng.integers(20, 235, (4, 3, h, w), dtype="u1")
        with Engine(g, True) as e:
            single = np.concatenate([e.run(view[None], w, h, 22) for view in v])
            out = e.run(v, w, h, 22, step=601, readback=True, targets=target)
            np.testing.assert_array_equal(out, single)
            for i in range(4):
                expected = score(out[i, :, :, :3], target[i])
                np.testing.assert_allclose(e.score(i), expected, rtol=0, atol=5e-6)
            dl = raw(e, 4, (4, h, w, 4))[:, :, :, :3].astype("d")
            g0 = e.read()
            # The late training batch reuses the larger four-view buffers.
            pair = e.run(v[:2], w, h, 22, step=800, readback=True, targets=target[:2])
            pair_grad = raw(e, 5, (2, len(g), 12))
            with self.assertRaises(RuntimeError):
                e.score(2)
        with Engine(g0, True) as clean:
            other = clean.run(v[:2], w, h, 22, step=800, readback=True, targets=target[:2])
            np.testing.assert_array_equal(pair, other)
            np.testing.assert_allclose(pair_grad, raw(clean, 5, pair_grad.shape), rtol=2e-5, atol=1e-6)
        for i in range(len(v)):
            gt = target[i].transpose(1, 2, 0).astype("d") / 255
            for at in [(0, 0, 0), (7, 15, 2), (8, 16, 0), (15, 31, 1), (16, 32, 2)]:

                def shifted(delta, frame=out[i], at=at, gt=gt):
                    image = frame[:, :, :3].astype("d")
                    image[at] += delta
                    return loss(image, gt)

                self.assertAlmostEqual(dl[i][at], finite(shifted, 0), delta=2.0e-6)

    def test_depth_ties_and_partial_sort_blocks(self):
        # Equal depths must retain the Gaussian ID tie-break across SIMD
        # groups, including a trailing block containing a single key.
        n = 1025
        g = splats(n)
        g[:, 2] = 2
        g[:, 3] = np.log(0.007 / 0.993)
        g[:, 12] = np.linspace(-1.2, 1.2, n)
        with Engine(g) as e:
            frame = e.run(VIEW, 17, 9, 24, degree=0)
        expected = reference(g,17,9,24,only_center=True)[0,0]
        np.testing.assert_array_equal(frame[0,4,8],expected)

    def test_mixed_merge_lengths(self):
        # One tile per run. Identical depths force the ID tie-break. The
        # final tile needs three merges and contains a singleton tail.
        counts = (0, 1, 31, 1024, 1025, 2048, 2049, 4097)
        w = 16 * len(counts)
        g = splats(sum(counts))
        g[:, 2] = 2
        g[:, 3] = -4
        g[:, 4:7] = np.log([.125, .125, 1.e-6])
        g[:, 12:15] = np.random.default_rng(7).uniform(-1, 1, (len(g), 3))
        g[:, 0] = np.repeat(2 * np.arange(len(counts)) - len(counts) + 1, counts)
        with Engine(g) as e:
            frame = e.run(VIEW, w, 8, 16, degree=0)
        offset = 0
        for j, n in enumerate(counts):
            actual = frame[:, :, j * 16:(j + 1) * 16]
            if n:
                part = g[offset:offset + n].copy()
                part[:, 0] = 0
                with Engine(part) as e:
                    expected = e.run(VIEW, 16, 8, 16, degree=0)
                    self.assertEqual(e.metrics()["max_tile_pairs"], n)
                np.testing.assert_array_equal(actual, expected)
            else:
                np.testing.assert_array_equal(actual[..., :3], 0)
            offset += n

    def test_bucket_boundaries_and_reverse(self):
        # Vary the occupancy on both sides of a 64-splat boundary. Include
        # early exits and a long translucent stack crossing a sort block.
        for n,a in [(1,.5),(4,.25),(33,.25),(63,.04),(64,.04),(65,.04),(129,.04),
                    (190,.45),(257,.015),(1025,.008)]:
            with self.subTest(n=n):
                g=splats(n)
                g[:,2]=2
                g[:,4:7]=np.log(.5)
                g[:,3]=np.log(a/(1-a))
                rng=np.random.default_rng(15)
                g[:,12:15]=rng.uniform(-1.5,1.5,(n,3))
                targets=rng.integers(0,256,(1,3,8,16),dtype='u1')
                with Engine(g,True) as e:
                    im=e.run(VIEW,16,8,16,step=1,degree=0,targets=targets,
                             quantized=False,compact=1,readback=True)[0]
                    dl=raw(e,4,(8,16,4))[...,:3].astype('d')
                    gradients=raw(e,5,(n,12))[:,:11]
                rgb,expected=reference(g,16,8,16,dl)
                np.testing.assert_array_equal(im,rgb)
                np.testing.assert_allclose(gradients,expected,rtol=2.e-6,atol=3.e-7)

    def test_column_moments(self):
        # A tilted conic on odd partial tiles checks all eleven gradient fields.
        # Use the observed exit T and image gradient, and reconstruct the rest
        # from the input Gaussian without reading the projected Metal buffers.
        for w,h,f in ((21,13,16),(33,17,16),(29,9,16),(15,7,16)):
            g=splats(1)
            g[0,:3]=[.625,-.25,4]
            g[0,4:7]=np.log([.5,.875,.25])
            g[0,8:12]=[1,0,0,.25]
            g[0,12:15]=[.8,-.5,.125]
            target=np.random.default_rng(81).integers(0,256,(1,3,h,w),dtype='u1')
            with Engine(g,True) as e:
                pred=e.run(VIEW,w,h,f,step=1,degree=0,targets=target,compact=1,readback=True)[0]
                dl=raw(e,4,(h,w,4))[...,:3].astype('d')
                grads=raw(e,5,(12,))[:11]
            a=g[0].astype('d')
            px,py,pz=a[:3]
            J=f/pz*np.array([[1,0,-px/pz],[0,1,-py/pz]])
            U=J@Rotation.from_quat(a[[9,10,11,8]]).as_matrix()@np.diag(np.exp(a[4:7]))
            C=U@U.T
            q=half(.5/np.log(2.)*np.linalg.inv(C+.1*np.eye(2)))
            log=half(np.log2(half(.5*np.sqrt(np.linalg.det(C)/np.linalg.det(C+.1*np.eye(2))))))
            y,x=np.mgrid[:h,:w]
            dx=x-((w-1)/2+f*px/pz)
            y0=y-y%8-((h-1)/2+f*py/pz)
            dy=y0+y%8
            power=half(log-q[0,0]*dx*dx-2*q[0,1]*dx*dy-q[1,1]*dy*dy)
            alpha=half(np.exp2(power))*((power>=-8)&(pred[...,3]<1))
            T=np.minimum(128.,half(128*pred[...,3]*half(1./half(1-alpha))))
            scale=2**max(0,(w*h).bit_length()-1-8)
            loss_g=half(dl*scale)
            color=half(.5+C0*a[12:15])
            delta=0.
            for k in range(3):
                delta=half(delta+color[k]*loss_g[:,:,k])
            weight=half(T*alpha)
            dp=half(weight*delta)
            ab=[]
            for u,v in q:
                ab.append(row_pairs(abs(dp)*abs(half(half(u*dx+v*y0)+v*(y%8)))).sum())
            col=dx[0]
            m0,m1,m2=[row_pairs(dp*(y%8)**k).sum(axis=1) for k in range(3)]
            offset=y0[::8]
            sx=(m0*col).sum()
            vertical=m1+m0*offset
            sy=vertical.sum()
            units=np.log(2.)*np.array([w,h])
            means=units*(q@np.array([sx,sy]))
            cov=-.5*np.array([(m0*col*col).sum(),(vertical*col).sum(),(m2+offset*(m1+vertical)).sum()])
            dc=row_pairs(half(weight[...,None]*loss_g)).sum((0,1,2))
            expected=np.r_[means,units*ab,cov,m0.sum()*np.exp2(-log),dc]/(128*scale)
            np.testing.assert_allclose(grads,expected,rtol=2.e-6,atol=3.e-7)

    def test_packed_depth_keys(self):
        # With 33 x 33 tiles this pair occupies separate 21-bit depth bins
        # for one view, but the same 19-bit bin in a batch of four.
        g = splats(2)
        g[:, 2] = [2.000010, 2.000002]
        g[:, 12:14] = [[1.5, -1.5], [-1.5, 1.5]]
        with Engine(g) as e:
            for b in (1, 4):
                levels = 1 << (32 - (33 * 33 * b).bit_length())
                keys = np.floor(g[:, 2] / (g[:, 2] + 2) * levels)
                self.assertEqual(keys[0] == keys[1], b == 4)
                v = np.repeat(VIEW, b, axis=0)
                out = e.run(v, 513, 257, 24, degree=0, extent=2)
                red, green = out[:, 128, 256, 0], out[:, 128, 256, 1]
                self.assertTrue(np.all(red > green) if b == 4 else np.all(green > red))
                np.testing.assert_array_equal(out[..., :3], out[..., :3].astype("f2"))
            with self.assertRaises(ValueError):
                e.run(VIEW, 16, 8, 15, extent=0)

    def test_inactive_block_and_opacity_entropy(self):
        # All RGB channels clamp to black. Visibility statistics are still
        # collected, while only an enabled entropy penalty moves opacity.
        g = splats(35)
        g[:, 3] = 1.0
        g[:, 12:15] = -10.0
        g[:, 15:] = np.linspace(-0.123, 0.123, 45)
        black = np.zeros((1, 3, 8, 16), "u1")
        with Engine(g, True) as e:
            e.run(VIEW, 16, 8, 15, step=199, degree=3, targets=black)
            np.testing.assert_array_equal(e.read(), g)
            self.assertTrue((e.read(2).view("u4")[:, 2] == 1).all())
            e.run(VIEW, 16, 8, 15, step=201, degree=3, targets=black)
            updated = e.read()
            self.assertTrue((updated[:, 3] > g[:, 3]).all())
            updated[:, 3] = g[:, 3]
            np.testing.assert_array_equal(updated, g)

    def test_reblock_after_prune(self):
        # Independent binary grids for E4M3 and signed SH values. Behind the
        # camera so a draw sets the active degree without changing any values.
        rng = np.random.default_rng(92)
        g = splats(66)
        g[:, 2] = -g[:, 2]
        g[7, 3] = -10.0
        g[:, 12:] = rng.normal(scale=0.2, size=(66, 48))
        m = np.zeros((66, 92), "f")
        m[:, :11] = rng.normal(scale=0.05, size=(66, 11))
        m[:, 11:22] = rng.uniform(0.0, 0.15, (66, 11))
        rgb = m[:, 24:88].reshape(66, 16, 4)
        rgb[:, :, :3] = rng.normal(scale=0.03, size=(66, 16, 3))
        rgb[:, :, 3] = rng.uniform(0.0, 0.1, (66, 16))
        # After pruning and the depth reorder these go to lanes 4, 2, 0.
        # Nearest float addition rounds just below an integer up to it.
        # CUDA floors a downward-rounded FMA for both SH and Adam roots.
        g[34:66, 15] = 0.75
        g[61, 15] = -37.07095718383789 / 128
        m[63, 11] = 12.88550853729248 / 512
        m[65, 27] = 12.203634262084961 / 1024
        with Engine(g, True) as e:
            ctypes.memmove(e.lib.gs_address(e.handle, 1), m.ctypes.data, m.nbytes)
            e.run(VIEW, 16, 8, 15, step=749, degree=3, targets=np.zeros((1, 3, 8, 16), "u1"))
            self.assertEqual(e.event(750, 1.0)["after"], 65)
            actual, moments = e.read(), e.read(1)
        ids = np.delete(np.arange(66), 7)[::-1]
        expected, state = g[ids], m[ids]
        mask = 0xFFFFFFFF
        pcg = (750 * 747796405 + 2891336453) & mask
        word = (((pcg >> ((pcg >> 28) + 4)) ^ pcg) * 277803737) & mask
        seed = word ^ (word >> 22)
        for i in range(0, 65, 32):

            def quantize(x, stream=None, sh=False):
                limit = 127 if sh else 448
                scale = np.ceil(np.log2(float(np.max(abs(x))) / limit))
                if not sh:
                    scale = np.maximum(np.frexp(abs(x))[1] - 1, scale - 6) - 3
                unit = np.exp2(scale).astype("f")
                if stream is None:
                    return unit * np.rint(x / unit)
                u = np.array(
                    [
                        ((seed + n * 2882110345 + stream * 2360945575) & mask) >> 8
                        for n in range(i, i + len(x))
                    ],
                    "f",
                ) * np.float32(2.0**-24)
                q = np.floor(x.astype("f8") / unit + u)
                return unit * (q if sh else np.maximum(q, 1))

            group = expected[i : i + 32]
            block = state[i : i + 32]
            for j in range(45):
                group[:, 15 + j] = quantize(group[:, 15 + j], 288 + j, True)
            for j, stream in enumerate((336, 337, 338, 340, 344, 345, 346, 348, 349, 350, 351)):
                block[:, j] = quantize(block[:, j])
                block[:, 11 + j] = quantize(block[:, 11 + j], stream)
            for j in range(16):
                for k in range(4):
                    at = 24 + j * 4 + k
                    block[:, at] = quantize(block[:, at], 256 + j if k == 3 else None)
        np.testing.assert_array_equal(actual, expected)
        np.testing.assert_array_equal(moments, state)

    def test_schedule(self):
        # Digest from the pinned CameraSet.sample_camera_batches and training_schedule.
        rows = list(plan(128))
        self.assertEqual(
            hashlib.sha256(str(rows).encode()).hexdigest(),
            "81cca7e0d82817d31bd257c3a9ea14161710243a595bef3e18ef7a01bfed84c7",
        )
        self.assertTrue(all(len(ids) == len(set(ids)) for _, ids, _, _ in plan(3)))

    def test_holdout_schedule(self):
        names = [f"{i:04d}.jpg" for i in range(128)]
        train, held = split_views(names, True)
        rows = list(plan(train, held))
        self.assertEqual(held, list(range(0, 128, 8)))
        self.assertEqual(
            hashlib.sha256(str(rows).encode()).hexdigest(),
            "64d3a648da666126b3e8a96c016953cd536f9f9417dc8c025cfd9599f0c3e0f0",
        )
        used = [i for _, batch, _, _ in rows for i in batch]
        self.assertEqual(len(used), 3596)
        self.assertEqual(set(used), set(train))
        self.assertFalse(set(used).intersection(held))
        self.assertEqual(split_views(["xy.jpg", "x.jpg", "x-1.jpg"], True), ([2, 0], [1]))
        with self.assertRaises(ValueError):
            split_views(["a.jpg", "a.png"], True)
        with self.assertRaises(ValueError):
            split_views(["a.jpg"], True)

    def test_holdout_evaluation(self):
        cams = [{"img_name": f"{i:02d}"} for i in reversed(range(10))]
        meta = dict(test_names=["00", "08"], training_views=8, holdout_views=2, finalized=True)
        self.assertEqual(select_cameras(cams, meta, True), [cams[9], cams[1]])
        for bad in ({}, dict(meta, test_names=["00", "09"]), dict(meta, finalized=False)):
            with self.assertRaises(ValueError):
                select_cameras(cams, bad, True)
        self.assertEqual(select_cameras(cams, {}, False), cams)
        t = np.repeat(np.eye(4)[None, :3], 3, axis=0)
        t[:, 0, 3] = [0, 2, 40]
        self.assertAlmostEqual(scene_radius(t[:2], []), 1.1)
        self.assertAlmostEqual(scene_radius(t[:1], [[0, 0, 3]]), 3.3, places=6)

    def test_ply(self):
        g = np.random.default_rng(0).normal(size=(33, 60)).astype("f")
        g[:, 7] = 0
        with tempfile.TemporaryDirectory() as d:
            path = Path(d) / "point_cloud.ply"
            save_ply(path, g)
            np.testing.assert_array_equal(load_ply(path), g)
            with self.assertRaises(FileExistsError):
                save_ply(path, g)

    def test_tile_sort_blend(self):
        # An odd image includes partial tiles and a pixel exactly on the optical axis.
        # Cross both the 1024-element sort and the second merge boundary.
        rng = np.random.default_rng(2)
        for n in (1, 33, 1025, 2099):
            g = splats(n)
            a = 0.006 if n > 1000 else 0.25
            g[:, 3] = np.log(a / (1 - a))
            g[:, 12:15] = rng.uniform(-1.5, 1.5, (n, 3))
            expected = reference(g,31,19,24,only_center=True)[0,0]
            with Engine(g[rng.permutation(n)]) as e:
                out = e.run(VIEW, 31, 19, 24, degree=0)
                np.testing.assert_allclose(out[0, 9, 15], expected, atol=5e-5)
                self.assertTrue(np.isfinite(out).all())

    def test_empty_tiles_and_scoring(self):
        g = splats(2)
        g[:, 2] = -0.1
        with Engine(g) as e:
            out = e.run(VIEW, 35, 21, 35)
            np.testing.assert_array_equal(out[..., :3], 0)
            np.testing.assert_array_equal(out[..., 3], 1)
        p, s = score(out[0, :, :, :3], np.zeros((3, 21, 35), "u1"))
        self.assertAlmostEqual(s, 1)
        self.assertTrue(p > 90)

    def test_loss_and_backward(self):
        g = splats(1)
        g[0, :3] = [0.11, -0.07, 2.4]
        g[0, 4:7] = np.log([0.24, 0.37, 0.12])
        g[0, 8:12] = [0.9, -0.26, 0.31, 0.05]
        g[0, 12:15] = [-0.6, 0.23, 0.48]
        w, h, f = 19, 13, 21
        target = np.random.default_rng(7).integers(20, 235, (1, 3, h, w), dtype="u1")
        gt = target[0].transpose(1, 2, 0).astype("d") / 255
        with Engine(g, True) as e:
            x = e.run(
                VIEW, w, h, f, step=1, degree=0, targets=target, quantized=False, compact=1, readback=True
            )
            rgb = x[0, :, :, :3].astype("d")
            dl = raw(e, 4, (h, w, 4))[..., :3].astype("d")
            grads = raw(e, 5, (12,)).astype("d")
            m = e.read(1)[0].astype("d") / 0.4
            self.assertTrue(np.isfinite(e.read()).all())
        for at in [(0, 0, 1), (6, 10, 0), (5, 11, 2), (12, 18, 0)]:

            def shifted(d):
                a = rgb.copy()
                a[at] += d
                return loss(a, gt)

            self.assertAlmostEqual(dl[at], finite(shifted, 0), delta=2e-6)
        # With one splat the exit T and rounded conic determine the
        # reconstructed transmittance. Check binary16 rounding independently.
        a = g[0].astype('d')
        px,py,pz = a[:3]
        J = f / pz * np.array([[1,0,-px/pz],[0,1,-py/pz]])
        U = J @ Rotation.from_quat(a[[9,10,11,8]]).as_matrix() @ np.diag(np.exp(a[4:7]))
        cov = U @ U.T
        Q = half(.5 / np.log(2.) * np.linalg.inv(cov + .1*np.eye(2)))
        opacity = half(.5*np.sqrt(np.linalg.det(cov)/np.linalg.det(cov+.1*np.eye(2))))
        y,xp = np.mgrid[:h,:w]
        u,v = xp - ((w-1)/2 + f*px/pz), y - ((h-1)/2 + f*py/pz)
        power = half(half(np.log2(opacity)) - (Q[0,0]*u*u + 2*Q[0,1]*u*v + Q[1,1]*v*v))
        alpha = half(np.exp2(power)) * ((power>=-8) & (x[0,:,:,3]<1))
        T = np.minimum(128.,half(128*x[0,:,:,3]*half(1./half(1-alpha))))
        dc = row_pairs(half(half(dl)*half(T*alpha)[...,None])).sum((0,1,2))/128.
        np.testing.assert_allclose(grads[8:11], dc, atol=3e-6)
        np.testing.assert_allclose(m[24:27], C0 * dc, atol=3e-6)

        # Differentiate the projected covariance and normalized centers independently
        # of the rasterizer. InstantGS treats the prefilter factor as constant.
        def jacobian_objective(a):
            px, py, pz = a[:3]
            J = f / pz * np.array([[1, 0, -px / pz], [0, 1, -py / pz]])
            U = J @ Rotation.from_quat(a[[9, 10, 11, 8]]).as_matrix() @ np.diag(np.exp(a[4:7]))
            Q = np.linalg.inv(U @ U.T + 0.1 * np.eye(2))
            center = 2 * f * np.array([px / w, py / h]) / pz
            return (
                grads[:2] @ center
                + np.sum(Q * grads[[4, 5, 5, 6]].reshape(2, 2))
                + grads[7] / (1 + np.exp(-a[3]))
            )

        numeric = [
            finite(lambda v: jacobian_objective(g[0] + v * row), 0)
            for row in np.delete(np.eye(60), 7, 0)[:11]
        ]
        np.testing.assert_allclose(m[:11], numeric, atol=2e-6, rtol=2e-4)

    def test_probe_uses_scaled_half_pixel_gradients(self):
        # The center probe lands on a single pixel, so no interpolation is needed.
        x = splats(1)
        x[0, 3] = 1
        x[0, 4:7] = np.log(.3125)
        gt = np.random.default_rng(32).integers(0, 256, (1, 3, 33, 33), dtype="u1")
        for packed in (False, True):
            with self.subTest(packed=packed), Engine(x, True, packed=packed) as e:
                e.set_maps(np.ones((1, 33, 33), "f2"))
                e.run(VIEW, 33, 33, 32, step=20, degree=0, targets=gt, readback=True)
                dl = raw(e, 4, (33, 33, 4))[16, 16, :3]
                grad = (dl * np.float32(4)).astype("f2").astype("f")
                expected = np.abs(grad).sum() * np.float32(33 * 33 / 3 / 4)
                probes = e.read(3)[0]
                self.assertEqual(probes[13].view("u4"), 65537)
                self.assertAlmostEqual(probes[27 + 13], expected, delta=2.e-6)

    def test_probe_split_ratio_rounding(self):
        # Consecutive FP32 values at the 70% cutoff in the CUDA eight-lane reduction.
        for packed in (False, True):
            for raw_loss, children in [(0x3F3127E7, 26), (0x3F3127E8, 27)]:
                with self.subTest(packed=packed, loss=raw_loss), Engine(splats(1), True, packed=packed) as e:
                    stats = e._buffer_view(2)
                    stats.view("u4")[0, 2:5] = 1
                    stats[0, :2] = .002
                    stats.view("u4")[0, 8:] = 3
                    probes = e._buffer_view(3)
                    probes.view("u4")[0, :27] = 65537
                    probes[0, 27:] = 1
                    probes.view("u4")[0, 27 + 13] = raw_loss
                    del stats, probes
                    self.assertEqual(e.event(200, 1.)["children"], children)
                    self.assertEqual(e.n, children)

    def test_density_morton_ties_follow_cuda_slots(self):
        # DC red tracks the source through each event. Even for identical
        # centers the stable sort must keep old slots before appended rows.
        for step, expected in [(80, [1, 0, 2, 0, 3]), (200, [0, 1, 2, 0, 3]),
                               (400, [0, 1, 2, 0, 0, 3])]:
            g = splats(4)
            g[:, 12] = np.arange(4)
            g[:, :3] = [0, 0, 2]
            g[-1, :3] = [2, 1, 3]
            g[0, 4] = 0
            if step == 80:
                g[1, 0] = -1
            if step == 200:
                g[0, 4:7] = -9
            for packed in (False, True):
                with self.subTest(step=step, packed=packed), Engine(g, True, packed=packed) as e:
                    stats = e._buffer_view(2)
                    stats.view("u4")[:, 2:5] = 1
                    stats[0, :2] = 0.002
                    if step == 400:
                        stats.view("u4")[0, 8:] = [3, 1, 1]
                        e._buffer_view(3).view("u4")[0, :27] = 65537
                    del stats
                    e.event(step, 1.0)
                    np.testing.assert_array_equal(e.read()[:, 12], expected)

    def test_density_and_ema(self):
        g = splats(2)
        g[1, 3] = -10.0
        with Engine(g, True) as e:
            ev = e.event(750, 1.0)
            self.assertEqual(ev["after"], 1)
            beta = float(np.float32(0.98))
            ema = e.read()[0, 3:7].astype("d")
            target = np.full((1, 3, 8, 16), 180, "u1")
            for step in range(751, 1000):
                e.run(VIEW, 16, 8, 15, targets=target, step=step, degree=0)
                ema = beta * ema + (1 - beta) * e.read()[0, 3:7]
            e.event(1000, 1.0)
            np.testing.assert_allclose(e.read()[0, 3:7], ema, atol=0.002)
