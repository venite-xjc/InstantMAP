"""Online training must retain its own rates, probes and history on append."""
import unittest
import numpy as np
from runtime.fast.apple.gs.engine import Engine


def seeds(n):
    x = np.zeros((n,60),'f')
    x[:,0] = np.linspace(-.06,.06,n)
    x[:,2] = np.linspace(2.,3.,n)
    x[:,4:7] = np.log(.14)
    x[:,8] = 1.
    return x


class LiveOptimizer(unittest.TestCase):
    def test_stream_append(self):
        with Engine(seeds(35),train=True,online=True) as engine:
            rng = np.random.default_rng(319)
            for k in (1,2,3):
                a = engine._buffer_view(k)
                a[:] = rng.random(a.shape)
            before = [engine.read(k) for k in range(4)]
            extra = seeds(18)
            engine.append(extra)
            self.assertEqual(engine.metrics()['gaussians'],53)
            np.testing.assert_array_equal(engine.read(),np.vstack((before[0],extra)))
            for k in (1,2,3):
                end = 32 if k==1 else 35
                np.testing.assert_array_equal(engine.read(k)[:end],before[k][:end])
                self.assertFalse(engine.read(k)[end:].any())
            engine.append(extra)
            self.assertEqual(engine.metrics()['gaussians'],71)
            np.testing.assert_array_equal(engine.read(1)[:32],before[1][:32])
            with self.assertRaises(ValueError):
                engine.append(np.full_like(extra,np.nan))

    def test_live_rates(self):
        g = seeds(1)
        targets = np.full((2,3,32,32),220,'u1')
        views = np.repeat(np.eye(4,dtype='f')[None],2,0)
        with Engine(g,train=True,online=True) as e:
            e.run(views,32,32,32,step=1,degree=0,targets=targets,quantized=False)
            m = e.read(1)[0]
            self.assertGreater(abs(m[3]),1e-7)
            self.assertAlmostEqual(m[14],np.sqrt(1-np.float32(.998))*abs(m[3]/.4),places=6)
            x = e.read()[0]
            self.assertAlmostEqual(x[3],-.029*np.sign(m[3]),places=5)
            self.assertAlmostEqual(x[12],.0019,places=6)
            self.assertFalse(m[-4:].any())
            e.run(views,32,32,32,step=961,degree=3,targets=targets,quantized=False)
            self.assertFalse(e.read(1)[0,-4:].any())
            with self.assertRaises(RuntimeError):
                e.event(1000,1.)

    def test_stream_density(self):
        g = seeds(100)
        g[:5,3] = np.log(.03/.97)
        with Engine(g,train=True,online=True) as e:
            self.assertEqual(e.event(160,2.)['after'],100)
            for step in (256,512,768):
                e._buffer_view(2).view('u4')[:,3]=1
                e._buffer_view(1)[:,14]=.001
                n = e.n
                result = e.event(step,2.)
                self.assertEqual(result['optimizer_pruned'],int(n*.08))
                self.assertEqual(e.read(3).shape,(e.n,54))
            e.event(896,2.)
            self.assertEqual(e.read(3).shape,(e.n,54))
            self.assertEqual(e.event(928,2.)['after'],e.n)
            with self.assertRaises(RuntimeError):
                e.event(200,2.)
