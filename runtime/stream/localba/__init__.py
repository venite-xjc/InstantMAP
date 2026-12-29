"""Single-GPU, shared SIMPLE_RADIAL local bundle adjustment for Stream-v2."""
import ctypes as ct
from functools import lru_cache
from pathlib import Path
from threading import Lock

import numpy as np

_lock = Lock()


@lru_cache(maxsize=1)
def _library():
    lib = ct.CDLL(str(Path(__file__).with_name('_localba.so')))
    lib.local_optimize.argtypes = (
        [ct.c_int] * 3 + [ct.c_void_p] * 6 +
        [ct.c_int, ct.c_double, ct.c_void_p, ct.c_int, ct.c_int]
    )
    lib.local_optimize.restype = ct.c_int
    if lib.local_warm_ba():
        raise RuntimeError('Could not initialize local BA solver')
    return lib


def warm():
    with _lock:
        _library()


def solve(cams, K, X, ids, offsets, uv, steps=6, scale=1.5, n_fixed=2,
          fix_intrinsics=True):
    """Update cams, K and X in place. Returns [initial, final, attempted, accepted].

    Camera rows are world-to-camera [R.ravel(), t]. Anchor the first n_fixed
    poses exactly. With free intrinsics, only f and k in [f,cx,cy,k] can change.
    ids rows [cam_id, point_id] are grouped by point and indexed by offsets.
    """
    arrays = (cams, K, X, ids, offsets, uv)
    if any(not isinstance(a, np.ndarray) or not a.flags.c_contiguous or
           not a.flags.aligned for a in arrays):
        raise ValueError('Expected aligned, C-contiguous NumPy arrays')
    if any(not a.flags.writeable for a in arrays[:3]):
        raise ValueError('Camera, lens and point arrays must be writable')
    if [a.dtype for a in arrays] != [np.float64]*3+[np.int32]*2+[np.float64]:
        raise ValueError('Expected float64 arrays except int32 ids and offsets')
    n, m, l = len(cams), len(X), len(ids)
    if not (2 <= n <= 4096 and m >= 3 and 10 <= l < 2**28 and
            cams.shape == (n, 12) and K.shape == (4,) and X.shape == (m, 3)
            and ids.shape == (l, 2) and uv.shape == (l, 2)
            and offsets.shape == (m+1,) and 0 <= n_fixed <= n and
            int(n_fixed) == n_fixed and steps > 0 and int(steps) == steps
            and np.isfinite(scale) and scale > 0 and K[0] > 0):
        raise ValueError('Invalid local BA dimensions or solver options')
    if (offsets[0] != 0 or offsets[-1] != l or np.any(offsets[1:] < offsets[:-1])
            or ids[:, 0].min() < 0 or ids[:, 0].max() >= n or
            not np.array_equal(ids[:, 1], np.repeat(np.arange(m, dtype=np.int32),
                                                     np.diff(offsets)))):
        raise ValueError('Invalid local BA observation indices or grouping')
    stats = np.zeros(4, dtype=np.float64)
    with _lock:
        rc = _library().local_optimize(n, m, l, *(a.ctypes.data for a in arrays),
                                       int(steps), float(scale), stats.ctypes.data,
                                       int(n_fixed), int(bool(fix_intrinsics)))
    if rc or not np.isfinite(stats).all() or stats[1] > stats[0]:
        raise RuntimeError(f'Local BA error {rc}: {stats}')
    return stats
