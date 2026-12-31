"""Exercise detection, match packing, geometric consistency and empty inputs."""
import unittest
import numpy as np
from runtime.fast.apple.sift import Detector
from runtime.fast.apple.geometry import verify


class FrontEnd(unittest.TestCase):
    def test_featureless_views_reach_geometry(self):
        from pathlib import Path
        from tempfile import TemporaryDirectory
        from PIL import Image
        from runtime.fast.apple.reconstruct import reconstruct
        with TemporaryDirectory() as folder:
            for i in range(3):
                Image.new('RGB', (320, 256)).save(Path(folder)/f'{i:08d}.jpg')
            for temporal in (False, True):
                with self.assertRaisesRegex(RuntimeError, 'No (geometrically verified pairs|verified correspondences)'):
                    reconstruct(Path(folder), temporal=temporal)

    def test_no_features_and_padding(self):
        d=np.zeros((192,256,3),np.uint8)
        with Detector(256,192,1024) as detector:
            xy,v,rgb=detector.extract(d)
            self.assertEqual(len(xy),0)
            self.assertEqual(len(rgb),0)
            self.assertFalse(v.any())
            image=np.random.default_rng(218).integers(0,256,d.shape,'u1')
            results=detector.extract(image)
            xy,v,rgb=results
            self.assertGreater(len(xy),10)
            self.assertTrue(v[:len(xy)].any(axis=1).all())
            self.assertFalse(v[len(xy):].any())
            x,y=xy.astype(int).T
            np.testing.assert_array_equal(rgb,image[y,x])
            for a,b in zip(results,detector.extract(image)):
                np.testing.assert_array_equal(a,b)
            with self.assertRaises(ValueError):
                detector.extract(d[:,:,0])
        with self.assertRaises(RuntimeError):
            detector.extract(d)

    def test_two_views(self):
        rng=np.random.default_rng(41)
        xyz=rng.uniform((-1.25,-1.0,3.),(1.25,1.,7.),(256,3))
        t=.08
        R=np.array([[np.cos(t),0.,np.sin(t)],[0,1,0],[-np.sin(t),0,np.cos(t)]])
        def project(x):
            return 700*x[:,:2]/x[:,2:]+[512.,384.]
        uv=project(xyz)
        v=project(xyz@R.T+[-.41,.02,.05])
        v[224:]=rng.uniform([0,0],[1024,768],(32,2))
        v+=rng.normal(0,.06,v.shape)
        xy=np.stack([uv,v])
        raw=((0x3c00<<16)|np.arange(256,dtype='i4'))[None,:]
        weak=np.zeros_like(raw)
        weak[0,:17]=raw[0,:17]
        pairs=np.array([[0,1],[0,1]])
        result=verify(xy,pairs,np.concatenate([weak,raw]),1024,768,256)
        self.assertEqual(len(result),1)
        a,b,f,links=result[0]
        self.assertEqual((a,b),(0,1))
        self.assertTrue(np.isfinite(f).all())
        self.assertEqual(np.linalg.matrix_rank(f),2)
        self.assertGreaterEqual(len(links),220)
        self.assertLess(len(links),234)
        np.testing.assert_array_equal(links[:,0],links[:,1])
        self.assertTrue((links[1:,0]>links[:-1,0]).all())
        self.assertEqual(len(verify(xy,pairs[:1],weak,1024,768,256)),0)
        self.assertEqual(len(verify(xy,pairs[:1],weak*0,1024,768,256)),0)
        with self.assertRaises(ValueError):
            verify(xy,pairs+1,raw.repeat(2,axis=0),1024,768,256)
