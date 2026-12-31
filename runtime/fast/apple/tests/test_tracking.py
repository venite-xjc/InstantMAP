"""Streaming bank, original tracking contract and independent dense LM oracle."""
from concurrent.futures import ThreadPoolExecutor
from types import SimpleNamespace
import unittest
from unittest.mock import patch
import cv2
import numpy as np

from runtime.fast.apple.tracking import Front, PrefixCache
from runtime.fast.apple.matcher import Matcher
from runtime.fast.apple.build.solve import localba, asyncba


class Tracking(unittest.TestCase):
    def test_two_prefix_widths(self):
        calls = []
        def audit(pairs, k, ratio):
            calls.append((len(pairs), k, ratio))
            v = pairs[:, 0]*100 + pairs[:, 1] + int(10000*ratio)
            return np.asarray(v[:, None] + np.arange(k), np.int32)
        s = SimpleNamespace(opt_capacity=200, front=SimpleNamespace(audit=audit))
        cache = PrefixCache()
        a = np.array([[3, 8], [0, 1], [8, 9]], 'i4')
        b = np.array([[8, 9], [3, 8], [9, 13], [0, 1]], 'i4')
        for pairs, count in ((a, 3), (b, 1), (a, 0)):
            for k in (3072, 6144):
                expected = audit(pairs, k, .82)
                value = cache.match(s, pairs, k, .82)
                self.assertEqual(calls[-1], (count, k, .82))
                self.assertFalse(value.flags.writeable)
                np.testing.assert_array_equal(value, expected)
        cache.match(s, a, 3072, .91)
        self.assertEqual(calls[-1], (3, 3072, .91))

    def test_recovery_rows(self):
        bgr = np.random.default_rng(12).integers(0, 256, (256, 320, 3), dtype=np.uint8)
        pairs = np.array([[0, 2], [1, 2], [3, 2]], np.int32)
        with Front(320, 256, 8) as f:
            for i in range(4):
                f.extract(i, np.roll(bgr, i*2, 1))
            expected = f.audit(pairs, 6144, .82)
            self.assertGreater(np.count_nonzero(expected), 30)
            with patch.object(f, '_match', wraps=f._match) as run:
                f.packed(pairs[:2], 6144).fill(0)
                order = [2, 0, 1]
                np.testing.assert_array_equal(f.packed(pairs[order], 6144), expected[order])
                self.assertEqual(len(run.call_args.args[0]), 1)
                self.assertEqual(run.call_count, 2)
                np.testing.assert_array_equal(f.packed(pairs, 6144), expected)
                self.assertEqual(run.call_count, 2)
                np.testing.assert_array_equal(f.audit(pairs, 6144, .82), expected)
                self.assertEqual(run.call_count, 2)
                f.packed(pairs, 3072)
                f.packed(pairs, 6144, .90)
                f.packed(pairs[:, ::-1], 6144)
                self.assertEqual(run.call_count, 5)
                f.extract(1, np.zeros_like(bgr))
                after = f.packed(pairs, 6144)
                self.assertEqual(len(run.call_args.args[0]), 1)
                self.assertFalse(after[1].any())
                np.testing.assert_array_equal(after, f.audit(pairs, 6144, .82))
                direct = f._match(pairs, 6144, .82, False, int(f.slot_counts[pairs].max()))
                np.testing.assert_array_equal(after, direct)
                f.extract(2, np.zeros_like(bgr))
                self.assertFalse(f.packed(pairs, 6144).any())

    def test_streaming_bank(self):
        rng = np.random.default_rng(90)
        bank = rng.integers(0, 256, (19, 512, 128), dtype=np.uint8)
        pairs = np.column_stack((np.arange(18), np.arange(1, 19)))
        with Matcher() as stream, Matcher() as offline:
            for i, desc in enumerate(bank):
                stream.update_slot(i, desc)
            bank[16] = bank[15]
            stream.update_slot(16, bank[16])
            offline.upload(bank)
            np.testing.assert_array_equal(offline.roots(), stream.roots())
            np.testing.assert_array_equal(offline.match(pairs,512,.82), stream.match(pairs,512,.82))
            with self.assertRaises(ValueError):
                stream.update_slot(20, bank[0])

    def test_reserved_slot(self):
        bgr = np.random.default_rng(12).integers(0,256,(256,320,3),dtype=np.uint8)
        frame = np.roll(bgr, 3, 1)
        pairs = [[0,2],[1,2],[3,2]]
        capture = np.empty_like(bgr)
        with Front(320,256,2048) as f:
            for i in (0,1,3):
                f.extract(i, np.roll(bgr, i, 1))
            xy, rgb = f.extract(2, frame, capture)
            np.testing.assert_array_equal(capture, frame)
            x,y = np.clip(xy.astype(int), 0, (319,255)).T
            np.testing.assert_array_equal(rgb, frame[y,x,::-1])
            ref = f.packed(pairs,1536)
            wide = f.packed(pairs,3072)
            self.assertGreater(np.count_nonzero(ref), 50)
            with ThreadPoolExecutor(1) as pool:
                audit = pool.submit(f.audit,pairs*2,3072,.82)
                short,raw,n = f.track(frame,[0,1,3])
                np.testing.assert_array_equal(audit.result(), np.tile(wide,(2,1)))
            self.assertEqual(f.bank.shape[0], 5)
            self.assertEqual(n,len(xy))
            np.testing.assert_array_equal(short,xy[:1536])
            np.testing.assert_array_equal(raw,ref)
            transient = [[0,2047],[1,2047],[3,2047]]
            with self.assertRaises(RuntimeError):
                f.packed(transient)
            np.testing.assert_array_equal(f.rescue(),xy[:3072])
            np.testing.assert_array_equal(f.packed(transient),wide)
            with self.assertRaises(ValueError):
                f.packed(transient,6144)
            with self.assertRaises(RuntimeError):
                f.rescue()
            f.track(frame,[0,1,3])
            f.extract(0,frame)
            with self.assertRaises(RuntimeError):
                f.rescue()

    def test_padded_pairs(self):
        img = np.random.default_rng(219).integers(0,256,(128,160,3),dtype=np.uint8)
        with Front(160,128,8) as f:
            for i,bgr in enumerate((img, np.roll(img,3,1), np.zeros_like(img))):
                f.extract(i,bgr)
            pairs = np.asarray([[0,1],[1,2],[2,0],[2,2]]*6,np.int32)
            self.assertLess(f.slot_counts[:3].max(), 1536)
            for k in (224,1024,3072,6144):
                for coarse in (False, True):
                    full = f.bank.match(pairs,k,.82,coarse)
                    np.testing.assert_array_equal(f.audit(pairs,k,.82,coarse),full)
                    np.testing.assert_array_equal(f.packed(pairs,k,.82,coarse),full)
            xy,raw,n = f.track(img,[0,1,2])
            full = f.bank.match([[0,3],[1,3],[2,3]],1536,.82)
            np.testing.assert_array_equal(full,raw)

    def test_dense_local_step(self):
        # Differentiate the actual projections with centered differences.
        # Solve all pose, lens and point columns together, without Schur.
        rng = np.random.default_rng(315)
        nc, npnt = 4, 12
        X = rng.uniform(-1.,1.,(npnt,3)) + [0,0,4]
        K = np.array([850.,512.,384.,-.021])
        C = np.tile(np.r_[np.eye(3).ravel(),0.,0.,0.],(nc,1))
        C[:,9] = np.linspace(-.5,.5,nc)
        ids = np.column_stack((np.tile(np.arange(nc),npnt),np.repeat(np.arange(npnt),nc))).astype('i4')
        off = np.arange(npnt+1,dtype='i4')*nc
        def project(c,k,p):
            y = p[ids[:,1]] + c[ids[:,0],9:]
            for i in range(nc):
                y[i::nc] = p @ c[i,:9].reshape(3,3).T + c[i,9:]
            x = y[:,:2] / y[:,2:]
            return x * k[0]*(1+k[3]*(x*x).sum(1,keepdims=True)) + k[1:3]
        uv = project(C,K,X) + rng.normal(0,.5,(len(ids),2))
        uv[::7] += (3.,-2.)
        err = project(C,K,X)-uv
        w = np.repeat(np.minimum(1,1.5/np.linalg.norm(err,axis=1)),2)
        for fixed in (0,1,3,4):
            for lock in (False,True):
                def apply(delta):
                    c,k,p = C.copy(), K.copy(), X.copy()
                    for i in range(fixed,nc):
                        d = delta[6*(i-fixed):6*(i-fixed+1)]
                        R = cv2.Rodrigues(d[:3])[0]
                        c[i,:9] = (R@C[i,:9].reshape(3,3)).ravel()
                        c[i,9:] = R@C[i,9:]+d[3:]
                    if not lock:
                        k[0] *= np.exp(delta[(nc-fixed)*6])
                        k[3] += delta[(nc-fixed)*6+1]
                    p += delta[-npnt*3:].reshape(-1,3)
                    return c,k,p
                h = 1e-6
                basis = np.eye(6*(nc-fixed)+2*int(not lock)+3*npnt)*h
                J = np.column_stack([((project(*apply(d))-project(*apply(-d)))/(2*h)).ravel()
                                     for d in basis])
                A = (J.T*w)@J
                A += np.diag(.001*A.diagonal()+1.e-7)
                step = np.linalg.solve(A,-(J.T*w)@err.ravel())
                expected = apply(step)
                arrays = (C.copy(), K.copy(), X.copy(), ids, off, uv)
                stats = localba.solve(*arrays,steps=1,n_fixed=fixed,fix_intrinsics=lock)
                self.assertEqual(stats[3],1)
                np.testing.assert_array_equal(arrays[0][:fixed],C[:fixed])
                if lock:
                    np.testing.assert_array_equal(arrays[1],K)
                for x,y in zip(arrays[:3],expected):
                    np.testing.assert_allclose(x,y,rtol=2e-8,atol=2e-8)
                bg = asyncba._libraries()[0]
                state = np.zeros(4)
                other = (C.copy(), K.copy(), X.copy(), ids, off, uv)
                self.assertEqual(bg.async_optimize(nc,npnt,len(ids),*(v.ctypes.data for v in other),
                                                   1,1.5,state.ctypes.data,fixed,int(lock)),0)
                np.testing.assert_array_equal(stats,state)
                for x,y in zip(arrays[:3],other[:3]):
                    np.testing.assert_array_equal(x,y)
