"""Single-writer synchronous camera bridge for the installed InstantGS renderer.

A publication is the entire registered camera table, keyed by permanent frame ID.
The device transforms survive subsequent local or global BA. Only use a render
consumer between publishes on the same CUDA stream. The preview cameras share
one blank target. Attach actual rectified images before assembling training data.
"""
import numpy as np
import torch
from instantgs import Camera, camera_upload
from shared_rgb import camera_focal


class CameraSink:
    def __init__(self, width, height, capacity=1024, world_scale=10.0):
        self.width, self.height, self.capacity = map(int, (width, height, capacity))
        self.world_scale = float(world_scale)
        if min(self.width, self.height, self.capacity) < 1 or not np.isfinite(world_scale) or world_scale <= 0:
            raise ValueError('Invalid camera size, capacity or world scale')
        self.device = torch.device('cuda', torch.cuda.current_device())
        self._blank = torch.zeros((1, 3, self.height, self.width), device=self.device, dtype=torch.uint8)
        self._image = self._blank[0]
        # Same layout as instantgs/interface/camera.cpp. One fixed allocation,
        # one pinned host transfer per complete pose update, including history.
        n = self.capacity
        self._host = torch.zeros(n*28, dtype=torch.float32, pin_memory=True)
        h = self._host.numpy()
        self._V = h[:16*n].reshape(n,4,4)
        self._V[:,3,3] = 1
        self._C = h[16*n:19*n].reshape(n,3)
        self._R = h[19*n:].reshape(n,3,3)
        self._packed = torch.empty_like(self._host, device=self.device)
        self.views = self._packed[:16*n].view(n,4,4)
        self.centers = self._packed[16*n:19*n].view(n,3)
        self.rotations = self._packed[19*n:].view(n,3,3)
        self._rows = tuple(zip(self.views.unbind(), self.centers.unbind(), self.rotations.unbind()))
        self._slots = {}
        self._cache = {}
        self._present = np.zeros(n, dtype=bool)
        self._last = np.zeros((n,3,4), dtype=np.float64)
        self._changed = np.zeros(n, dtype=bool)
        self.frame_ids = ()
        self.revision = self.calib_revision = 0
        self.revised_poses = self.revision_events = self.max_revised = 0
        self.K = None
        self.focal = None
        self.closed = False
        torch.cuda.current_stream(self.device).synchronize()

    def _validate(self, frame_ids, w2c, K):
        if self.closed:
            raise RuntimeError('Camera sink is closed')
        ids = np.asarray(frame_ids)
        A, k = np.asarray(w2c, dtype=np.float64), np.asarray(K, dtype=np.float64)
        if ids.ndim != 1 or ids.dtype.kind not in 'iu' or len(ids)==0 or np.any(ids<0):
            raise ValueError('Expected a non-empty list of non-negative permanent frame IDs')
        if A.shape != (len(ids),3,4) or not np.isfinite(A).all() or k.shape != (4,):
            raise ValueError('Expected finite world-to-camera poses and shared SIMPLE_RADIAL K')
        keys = tuple(ids.tolist())
        if len(set(keys)) != len(keys):
            raise ValueError('Duplicate frame ID')
        return keys, A, k

    def _native(self, frame_id, slot, stack, row, image):
        return Camera(frame_id, self.height, self.width, *self._rows[slot],
                      self.width/(2*self.focal), self.height/(2*self.focal), stack, row, image)

    def publish(self, frame_ids, w2c, K):
        """Publish all current poses in one transaction. Return global revision."""
        keys, A, k = self._validate(frame_ids,w2c,K)
        focal = camera_focal(self.width,self.height,k)
        new = [i for i in keys if i not in self._slots]
        if len(self._slots)+len(new) > self.capacity:
            raise OverflowError('Permanent camera slots exhausted, increase capacity')
        for i in new:
            self._slots[i] = len(self._slots)
        s = np.asarray([self._slots[i] for i in keys],dtype=np.intp)
        modified = self._present[s] & np.any(self._last[s] != A,axis=(1,2))
        self._changed[s[modified]] = True
        count = int(modified.sum())
        self.max_revised = max(self.max_revised, count)
        self.revised_poses += count
        self.revision_events += int(count>0)
        self._last[s] = A
        self._present[s] = True
        r = A[:,:,:3]
        t = A[:,:,3] * self.world_scale
        self._V[s,:,:3] = A.transpose(0,2,1)
        self._V[s,3,:3] = t
        self._C[s] = -np.einsum('nji,nj->ni',r,t)
        self._R[s] = r
        self._packed.copy_(self._host, non_blocking=True)
        if self.K is None or not np.array_equal(self.K,k):
            self.K = k.copy()
            self.focal = focal
            self.calib_revision += 1
            # FOV in NativeCamera is immutable. Rebuild native handles on K
            # changes, keeping all transform storage and frame IDs stable.
            self._cache.clear()
        for i in keys:
            if i not in self._cache and not hasattr(self, '_versions'):
                self._cache[i] = self._native(i,self._slots[i],self._blank,0,self._image)
        torch.cuda.current_stream(self.device).synchronize()
        self.frame_ids = keys
        self.revision += 1
        return self.revision

    def camera(self, frame_id):
        """Return a live native render camera. Reacquire after K changes."""
        if self.closed or frame_id not in self.frame_ids:
            raise KeyError(frame_id)
        return self._cache[frame_id]

    def bind_target(self, frame_id, rectified_rgb, row, calib_revision):
        """Make a native camera bound to a real, currently rectified RGB target."""
        if frame_id not in self._slots:raise KeyError(frame_id)
        if calib_revision != self.calib_revision:
            raise RuntimeError('Stale rectification for camera')
        if (rectified_rgb.device!=self.device or rectified_rgb.dtype!=torch.uint8
                or rectified_rgb.ndim!=4 or rectified_rgb.shape[1:]!=(3,self.height,self.width)
                or not rectified_rgb.is_contiguous() or not 0 <= row < len(rectified_rgb)):
            raise ValueError('Expected CUDA byte [N,3,H,W] and valid target row')
        return self._native(frame_id,self._slots[frame_id],rectified_rgb,row,rectified_rgb[row])

    def check(self, frame_ids, w2c, K):
        """Untimed reference check against native InstantGS GPU upload."""
        keys,A,k = self._validate(frame_ids,w2c,K)
        if self.frame_ids!=keys or not np.array_equal(self.K,k):
            raise AssertionError('Unexpected camera IDs or calibration')
        t = np.ascontiguousarray(A[:,:,3]*self.world_scale)
        r = np.ascontiguousarray(A[:,:,:3].transpose(0,2,1))
        _, ref = camera_upload.upload_camera_transforms(r,t)
        cams = [self._cache[i] for i in keys]
        if any(c.uid!=i for i,c in zip(keys,cams)):
            raise AssertionError('Native camera IDs do not match input IDs')
        focal = camera_focal(self.width,self.height,k)
        tx,ty = np.float32(self.width/(2*focal)),np.float32(self.height/(2*focal))
        if any(c.tanfovx!=tx or c.tanfovy!=ty for c in cams):
            raise AssertionError('Native camera FOV differs from rectified intrinsics')
        differences = {}
        for i,field in enumerate(('world_view_transform','camera_center','view_rotation')):
            src = torch.stack([row[i] for row in ref])
            dst = torch.stack([getattr(c,field) for c in cams])
            torch.testing.assert_close(dst,src,rtol=1e-6,atol=1e-6)
            differences[field] = float((dst-src).abs().max().item())
        return dict(version=int(self.revision), cameras=len(keys), unique_camera_ids=len(self._slots),
                    calib_versions=int(self.calib_revision), focal_rectified=float(focal),
                    revisions_with_historical_changes=self.revision_events,
                    max_revised_per_publish=self.max_revised, historical_pose_updates=self.revised_poses,
                    unique_revised_ids=int(self._changed.sum()), world_scale=self.world_scale,
                    upload_bytes_per_publish=self.capacity*112, verified_gpu=True,
                    max_abs_vs_instantgs=differences)

    def close(self):
        if self.closed:
            return
        torch.cuda.current_stream(self.device).synchronize()
        self._cache.clear()
        self._rows = ()
        self._image = self._blank = self._packed = self._host = None
        self.views = self.centers = self.rotations = self._V = self._R = self._C = None
        self.closed = True
