"""Append-only stream camera slots, with Metal BGR-to-RGB rectification."""
import ctypes as ct
from operator import index
import numpy as np

from ..matcher import ROOT, library, check, P, I
from ..build.solve.live_policy import CameraPolicy


class TargetSink(CameraPolicy):
    def __init__(self, width, height, capacity=1024, world_scale=10.):
        self.width, self.height, self.capacity = map(index,(width,height,capacity))
        self.world_scale = float(world_scale)
        if (not 8 <= min(width,height) or max(width,height)>32767 or width*height > 1<<26
                or not 1 <= capacity <= 4096 or not np.isfinite(world_scale) or world_scale<=0):
            raise ValueError('Invalid stream dimensions, capacity or world scale')
        self.device = 'metal'
        self.closed = False
        self._slots, self._cache, self._versions = {}, {}, {}
        self.frame_ids = ()
        self._V = self.views = np.zeros((capacity,4,4),np.float32)
        self._V[:,3,3] = 1
        self._C = self.centers = np.zeros((capacity,3),np.float32)
        self._R = self.rotations = np.zeros((capacity,3,3),np.float32)
        self._rows = tuple(zip(self.views,self.centers,self.rotations))
        self._present = np.zeros(capacity,bool)
        self._changed = np.zeros(capacity,bool)
        self._last = np.zeros((capacity,3,4),np.float64)
        self.revision = self.calib_revision = self.revised_poses = self.revision_events = 0
        self.max_revised = self._last_batch = self._rectified_count = self._recalibrations = 0
        self._written = np.zeros(capacity,bool)
        self.K = self.focal = self._raw = self._target = None
        self._chunk = min(capacity,8,(1<<26)//(width*height))
        self._bank = P()
        self.lib = library()
        self.lib.im_live_bank.argtypes = [ct.c_char_p,I,I,I,P,ct.c_double,ct.POINTER(P)]
        self.lib.im_convert.argtypes = [P,P,I,P,P,P]
        self.lib.im_free_images.argtypes,self.lib.im_free_images.restype = [P],None

    def reserve(self, *, host_rows=False, fixed_lens=False):
        if self._raw is not None or self.closed:
            raise RuntimeError('Reserve once, before capture')
        # Uninitialized virtual ranges, committed only as a frame arrives.
        # Registered targets are stored in compact slot order.
        # Pickup keeps a fixed calibration. Discard its raw BGR as soon as
        # it is rectified, retaining just the original bounded RGB bank.
        self._raw = {} if fixed_lens else np.empty((self.capacity,self.height,self.width,3),np.uint8)
        self._target = np.empty((self.capacity,3,self.height,self.width),np.uint8)

    def capture(self, frame_id):
        if self.closed or self._raw is None:
            raise RuntimeError('Reserve targets before capture')
        i = index(frame_id)
        if not 0 <= i < self.capacity:
            raise IndexError('Capture slot out of bounds')
        if isinstance(self._raw,dict):
            if i not in self._raw:
                self._raw[i] = np.empty((self.height,self.width,3),np.uint8)
            self._versions.pop(i,None)
        self._written[i] = True
        return self._raw[i]

    def ingest(self, frame_id, bgr):
        if bgr.dtype!=np.uint8 or bgr.shape!=(self.height,self.width,3):
            raise ValueError('Expected original BGR uint8 pixels')
        np.copyto(self.capture(frame_id), bgr)

    def ingest_rows(self, ids, source):
        for i in ids:
            self.ingest(i,source[i])

    def _recalibrate(self):
        new = P()
        check(self.lib.im_live_bank(bytes(ROOT), self.width, self.height, self._chunk,
                                    self.K.ctypes.data, self.focal, ct.byref(new)))
        self.lib.im_free_images(self._bank)
        self._bank = new

    def publish(self, frame_ids, w2c, K):
        keys, poses, lens = self._validate(frame_ids,w2c,K)
        fixed = isinstance(self._raw,dict)
        if fixed and self.K is not None and not np.array_equal(lens,self.K):
            raise ValueError('Cannot recalibrate a fixed-lens pickup')
        if max(keys)>=self.capacity or not self._written[list(keys)].all():
            raise ValueError('Uncaptured frame in camera publication')
        prior = self.calib_revision
        revision = super().publish(keys,poses,lens)
        if prior!=self.calib_revision:
            self._recalibrations += int(prior>0)
            self._versions.clear()
            self._recalibrate()
        pending = [i for i in keys if self._versions.get(i)!=self.calib_revision]
        self._last_batch = len(pending)
        for start in range(0,len(pending),self._chunk):
            batch = pending[start:start+self._chunk]
            slots = [self._slots[i] for i in batch]
            n = len(batch)
            if fixed:
                raw = self._raw[batch[0]][None] if n==1 else np.stack([self._raw[i] for i in batch])
            else:
                raw = (self._raw[batch[0]:batch[0]+n] if batch[-1]-batch[0]==n-1 and
                       all(j==batch[0]+k for k,j in enumerate(batch)) else self._raw[batch])
            contiguous = all(j==slots[0]+k for k,j in enumerate(slots))
            targets = self._target[slots[0]:slots[0]+n] if contiguous else np.empty_like(self._target[:n])
            check(self.lib.im_convert(self._bank,raw.ctypes.data,n,targets.ctypes.data,None,None))
            if not contiguous:
                self._target[slots] = targets
            for i,slot in zip(batch,slots):
                self._cache[i] = self._native(i,slot,self._target,slot,self._target[slot])
                self._versions[i] = self.calib_revision
                if fixed:
                    del self._raw[i]
        self._rectified_count += len(pending)
        return revision

    def batch(self, ids):
        """Return packed Apple camera matrices and full-resolution targets in draw order."""
        if self.closed or not ids or any(self._versions.get(i)!=self.calib_revision for i in ids):
            raise ValueError('Camera target is unavailable or stale')
        slots = [self._slots[i] for i in ids]
        views = np.ascontiguousarray(self._V[slots].transpose(0,2,1))
        views[:,3,:3] = self._C[slots]
        views[:,3,3] = 0
        return views, self._target[slots]

    def image_storage_bytes(self):
        raw = len(self._raw) if isinstance(self._raw,dict) else int(self._written.sum())
        return (raw+len(self._slots))*self.width*self.height*3

    def check(self, frame_ids, w2c, K):
        if isinstance(self._raw,dict):
            raise ValueError('Full pixel audit needs retained raw images')
        from ..build.selection import camera_focal
        keys,A,k = self._validate(frame_ids,w2c,K)
        if keys!=self.frame_ids or not np.array_equal(k,self.K):
            raise AssertionError('Unexpected camera IDs or calibration')
        focal = camera_focal(self.width,self.height,k)
        if focal!=self.focal:
            raise AssertionError('Unexpected rectified focal length')
        delta = 0.
        for begin in range(0,len(keys),self._chunk):
            ids = keys[begin:begin+self._chunk]
            views,rgb = self.batch(ids)
            pose = A[begin:begin+len(ids)]
            ref = np.zeros_like(views)
            ref[:,:3,:3] = pose[:,:,:3]
            ref[:,:3,3] = pose[:,:,3]*self.world_scale
            ref[:,3,:3] = -np.linalg.solve(pose[:,:,:3],pose[:,:,3:])[:,:,0]*self.world_scale
            np.testing.assert_allclose(views,ref,rtol=1.e-6,atol=1.e-6)
            delta = max(delta,float(abs(views-ref).max()))
            for i in ids:
                cam = self.camera(i)
                if (cam.uid!=i or cam.image_index!=self._slots[i] or
                        cam.original_image.ctypes.data!=self._target[self._slots[i]].ctypes.data):
                    raise AssertionError('Wrong RGB binding')
            fresh = np.empty_like(rgb)
            raw = np.ascontiguousarray(self._raw[list(reversed(ids))])
            check(self.lib.im_convert(self._bank,raw.ctypes.data,len(ids),fresh.ctypes.data,None,None))
            if not np.array_equal(fresh[::-1],rgb):
                raise AssertionError('Stale rectified pixels')
        return dict(version=self.revision,cameras=len(keys),unique_camera_ids=len(self._slots),
                    calib_versions=self.calib_revision,focal_rectified=float(focal),
                    revisions_with_historical_changes=self.revision_events,
                    max_revised_per_publish=self.max_revised,historical_pose_updates=self.revised_poses,
                    unique_revised_ids=int(self._changed.sum()),world_scale=self.world_scale,
                    max_abs_vs_camera_reference=delta,verified_current_rgb=True,target_u8_max_error=0,
                    ingested_images=int(self._written.sum()),bound_rgb_targets=len(keys),
                    calibration_rebuilds=self._recalibrations,total_rectifications=self._rectified_count,
                    last_rectification_batch=self._last_batch,verified_target_calibration=self.calib_revision,
                    raw_bytes=int(self._written.sum())*self.width*self.height*3)

    def close(self):
        if not self.closed:
            self.closed = True
            self._cache.clear()
            self._target = self._raw = None
            self.lib.im_free_images(self._bank)
            self._bank = P()

    def __del__(self):
        if getattr(self,'_bank',None):
            self.close()
