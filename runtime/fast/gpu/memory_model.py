"""Single-camera SfM results that can be passed directly to another Python stage."""
import ctypes as ct
from dataclasses import dataclass
from functools import lru_cache
from pathlib import Path

import numpy as np


@lru_cache(maxsize=1)
def _aggregate():
    # Keep the leading underscore so the shared library does not shadow this module.
    fn = ct.CDLL(str(Path(__file__).with_name('_memory_model.so'))).color_tracks
    fn.argtypes = [ct.c_int]*3 + [ct.c_void_p]*6
    fn.restype = ct.c_int
    return fn


@dataclass
class MemoryModel:
    """All arrays are on the host. Camera i follows the input filename order.

    w2c[i] is [R | t] with positive camera Z forward. The shared SIMPLE_RADIAL
    parameters are [f, cx, cy, k]. ids[i,j] is the zero-based row in xyz/rgb
    observed at pixel xy[i][j], or -1 for unused or padded keypoints. errors
    stores the arithmetic mean of observation distances in pixels per point.
    counts is per image and track_lengths per point. The model owns references
    to the triangulator's NumPy buffers and needs no live reconstruction object.
    """
    names: tuple
    w2c: np.ndarray
    intrinsics: np.ndarray
    width: int
    height: int
    xyz: np.ndarray
    rgb: np.ndarray
    errors: np.ndarray
    counts: np.ndarray
    track_lengths: np.ndarray
    xy: tuple
    ids: np.ndarray

    @property
    def length(self):
        return float(self.track_lengths.mean())

    @property
    def min_obs(self):
        return int(self.counts.min())

    def poses(self):
        """Return the filename-to-(center, rotation, support) mapping used in evaluate.py."""
        r, t = self.w2c[:, :, :3], self.w2c[:, :, 3]
        centers = -np.einsum('nji,nj->ni', r, t)
        return {name: (centers[i], r[i], int(self.counts[i])) for i, name in enumerate(self.names)}

    def validate(self, atol=1.e-5):
        """Independently reproject every retained observation. Run outside timing."""
        n, m = len(self.names), len(self.xyz)
        if (not n or not m or len(set(self.names)) != n or self.w2c.shape != (n,3,4)
                or self.xyz.shape != (m,3) or self.rgb.shape != (m,3) or self.rgb.dtype != np.uint8
                or self.intrinsics.shape != (4,) or self.intrinsics[0] <= 0
                or min(self.width,self.height) < 1 or self.errors.shape != (m,)
                or self.counts.shape != (n,) or self.track_lengths.shape != (m,)
                or len(self.xy) != n or self.ids.ndim != 2 or len(self.ids) != n
                or self.ids.dtype != np.int32 or np.any(self.ids < -1) or np.any(self.ids >= m)):
            raise ValueError('Invalid model dimensions or assignments')
        for a in (self.w2c, self.intrinsics, self.xyz, self.errors):
            if not np.isfinite(a).all():
                raise ValueError('Non-finite model values')
        r = self.w2c[:, :, :3]
        if (not np.allclose(r @ r.transpose(0,2,1), np.eye(3), atol=1.e-7, rtol=0)
                or not np.allclose(np.linalg.det(r), 1., atol=1.e-7, rtol=0)):
            raise ValueError('Invalid camera rotations')
        lengths = np.zeros(m, np.int32)
        residuals = np.zeros(m)
        f, cx, cy, k = self.intrinsics
        for i, row in enumerate(self.ids):
            feat = np.flatnonzero(row >= 0)
            p = row[feat]
            if (not len(p) or len(p) != self.counts[i] or len(np.unique(p)) != len(p)
                    or feat[-1] >= len(self.xy[i]) or self.xy[i].shape[1:] != (2,)):
                raise ValueError(f'Invalid observations in {self.names[i]}')
            camera = self.xyz[p] @ r[i].T + self.w2c[i,:,3]
            if np.any(camera[:,2] <= 0):
                raise ValueError(f'Point behind camera in {self.names[i]}')
            q = camera[:,:2]/camera[:,2:]
            predicted = q * (f*(1+k*np.sum(q*q, axis=1, keepdims=True))) + [cx,cy]
            lengths[p] += 1
            residuals[p] += np.linalg.norm(predicted-self.xy[i][feat], axis=1)
        if lengths.min() < 2 or not np.array_equal(lengths, self.track_lengths):
            raise ValueError('Inconsistent track lengths')
        residuals /= lengths
        if not np.allclose(residuals, self.errors, atol=atol, rtol=0):
            raise ValueError('Stored and recomputed reprojection errors differ')
        return float(residuals.mean())

    def save(self, path):
        """Optional NPZ. Store ragged xy as concatenated rows with xy_offsets."""
        offsets = np.cumsum([0, *map(len,self.xy)], dtype=np.int64)
        with Path(path).open('wb') as dst:
            np.savez(dst, names=self.names, w2c=self.w2c, intrinsics=self.intrinsics,
                     width=self.width, height=self.height, xyz=self.xyz, rgb=self.rgb,
                     errors=self.errors, counts=self.counts, track_lengths=self.track_lengths,
                     xy=np.concatenate(self.xy), xy_offsets=offsets, ids=self.ids)


def load(path):
    """Read an explicitly saved model. No pickle or external image data required."""
    with np.load(path, allow_pickle=False) as data:
        arrays = dict(data)
    arrays['names'] = tuple(arrays['names'].tolist())
    arrays['width'], arrays['height'] = int(arrays['width']), int(arrays['height'])
    offsets = arrays.pop('xy_offsets')
    if (offsets.shape != (len(arrays['names'])+1,) or offsets[0] != 0
            or offsets[-1] != len(arrays['xy']) or (np.diff(offsets) < 0).any()):
        raise ValueError('Invalid keypoint offsets')
    arrays['xy'] = tuple(np.split(arrays['xy'], offsets[1:-1]))
    return MemoryModel(**arrays)


def build(rec, xy, colors, ids, xyz, errors):
    """Materialize camera poses and aggregate point colors without any model I/O."""
    n, m = len(xy), len(xyz)
    if (not n or not m or len(colors) != n or ids.ndim != 2 or len(ids) != n
            or ids.dtype != np.int32 or not ids.flags.c_contiguous or xyz.shape != (m,3)
            or errors.shape != (m,) or m > ids.size or rec.num_reg_images() != n):
        raise ValueError('Inconsistent triangulation or missing images')
    xy = tuple(xy)
    # Adaptive matching can truncate xy to 3072 while colors retains 6144 rows.
    colors = tuple(np.ascontiguousarray(c, dtype=np.uint8) for c in colors)
    sizes, addresses = np.empty(n,np.int32), np.empty(n,np.uintp)
    for i, (obs, pixels) in enumerate(zip(xy, colors)):
        if obs.shape[1:] != (2,) or pixels.shape[1:] != (3,) or len(pixels) < len(obs):
            raise ValueError(f'Inconsistent keypoint colors for view {i}')
        sizes[i], addresses[i] = len(obs), pixels.ctypes.data
    counts = np.empty(n,np.int32)
    lengths = np.empty(m,np.int32)
    rgb = np.empty((m,3),np.uint8)
    rc = _aggregate()(n, ids.shape[1], m, *(a.ctypes.data for a in
                      (ids,sizes,addresses,counts,lengths,rgb)))
    if rc:
        raise ValueError(['', 'Invalid sizes', 'Could not allocate color support',
                          'Invalid keypoint or point index', 'Duplicate track in image',
                          'Unobserved image', 'Track too short'][rc])
    w2c = np.empty((n,3,4))
    names = []
    for i in range(n):
        image = rec.image(i+1)
        pose = image.cam_from_world()
        w2c[i,:,:3] = pose.rotation.matrix()
        w2c[i,:,3] = pose.translation
        names.append(image.name)
    cam = rec.camera(1)
    return MemoryModel(tuple(names), w2c, cam.params.copy(), cam.width, cam.height,
                       xyz, rgb, errors, counts, lengths, xy, ids)
