"""An arriving frame may be registered late or receive revised intrinsics."""
import unittest
import numpy as np

from runtime.fast.apple.gs.live_targets import TargetSink
from runtime.fast.apple.gs.scene import cameras
from runtime.fast.apple.prepare import targets


class LiveTargets(unittest.TestCase):
    def test_camera_order_and_recalibration(self):
        w,h = 128,96
        rng = np.random.default_rng(407)
        bgr = rng.integers(0,256,(11,h,w,3),dtype=np.uint8)
        lens = np.array([120.,64.,48.,-.032])
        poses = np.tile(np.eye(4)[:3],(11,1,1))
        poses[:,:,3] = rng.normal(0,.02,(11,3))
        target = TargetSink(w,h,11)
        self.addCleanup(target.close)
        target.reserve()
        with self.assertRaises(ValueError):
            target.publish([0],poses[:1],lens)
        target.ingest_rows(range(11),bgr)
        keys = [0,2,7,8]
        target.publish(keys,poses[keys],lens)
        version = target.camera(2)
        self.assertEqual(target._last_batch,4)
        poses[2,:,3] += [.05,0,0]
        keys = [0,2,7,8,5,1,3,9,10,4,6]
        target.publish(keys,poses[keys],lens)
        self.assertIs(version,target.camera(2))
        self.assertEqual(target._last_batch,7)
        self.assertEqual(target.revised_poses,1)
        target.publish(keys,poses[keys],lens)
        self.assertEqual(target._last_batch,0)
        for k in (lens,np.array([124.,64.,48.,-.013])):
            target.publish(keys,poses[keys],k)
            v,images = target.batch(keys)
            truth = next(targets([bgr[keys,:,:,::-1]],w,h,k,11))[1]
            np.testing.assert_array_equal(truth,images)
            A = poses[keys].copy()
            A[:,:,3] *= 10
            np.testing.assert_allclose(cameras(A),v,rtol=1.e-6,atol=1.e-6)
            for j,i in enumerate(keys):
                cam = target.camera(i)
                self.assertEqual(cam.uid,i)
                np.testing.assert_array_equal(cam.original_image,truth[j])
                np.testing.assert_array_equal(cam.camera_center,v[j,3,:3])
        self.assertEqual(target._last_batch,11)
        self.assertEqual(target.calib_revision,2)
        self.assertIsNot(version,target.camera(2))
        self.assertEqual(target.image_storage_bytes(),2*bgr.nbytes)
        target.close()
        with self.assertRaises(KeyError):
            target.camera(0)
