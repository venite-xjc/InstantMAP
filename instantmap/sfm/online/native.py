"""Map and loop-repair ABI. The shared objects live beside their build scripts."""
import ctypes as ct
from functools import lru_cache
from pathlib import Path

import numpy as np


STREAM = Path(__file__).resolve().parents[3] / "runtime" / "stream"


@lru_cache(maxsize=1)
def map_library():
    try:
        lib = ct.CDLL(str(STREAM / "_stream_map.so"))
    except OSError as error:
        raise RuntimeError(f"Build online SfM with bash runtime/stream/build.sh sfm. {error}") from error
    I, P = ct.c_int, ct.c_void_p
    lib.collect.argtypes = [I]*4 + [P]*5
    lib.extend.argtypes = [I]*5 + [P]*7 + [ct.c_double]
    lib.connect_history.argtypes = [I]*5 + [P]*8
    lib.pack.argtypes = [I]*4 + [P]*7
    lib.assess.argtypes = [I]*3 + [P]*8
    lib.assess.restype = None
    lib.unite.argtypes = [I]*4 + [P]*8
    lib.reindex_tracks.argtypes = [I]*3 + [P]*3
    if not hasattr(lib, "sampson"):
        raise RuntimeError("Rebuild online SfM with bash runtime/stream/build.sh sfm")
    lib.sampson.argtypes = [I]*4 + [P]*7 + [ct.c_double, P]
    return lib


def _indices(values, shape):
    a = np.asarray(values)
    if a.shape != shape or a.dtype.kind not in 'iu' or a.size > 2**31-1:
        raise ValueError("Invalid match table")
    # GPU verification emits uint32. Native bounds checks also reject any
    # negative index, including a uint32 with the sign bit set.
    if a.dtype == np.uint32:
        a = a.view(np.int32)
    elif a.dtype.itemsize > 4 and a.size and (a.min() < 0 or a.max() > 2**31-1):
        raise ValueError("Match index outside int32 range")
    return np.require(a, dtype=np.int32, requirements=['C', 'A'])


def sampson_rejections(edges, xy, K, P, tol):
    """Count rejected matches per edge in pixels on the background worker."""
    n = len(xy)
    P = np.asarray(P, dtype=np.float64)
    K = np.require(K, dtype=np.float64, requirements=['C', 'A'])
    if not 0 < n <= 4096 or P.shape != (n, 3, 4) or K.shape != (4,):
        raise ValueError("Invalid camera table")
    sizes = [len(p) for p in xy]
    if sum(sizes) > 2**31-1 or max(sizes) > edges.width:
        raise ValueError("Invalid keypoint counts")
    # The native routine undistorts this private array in place.
    pts = np.ascontiguousarray(np.concatenate(xy), dtype=np.float64)
    if pts.shape != (sum(sizes), 2):
        raise ValueError("Invalid keypoint table")
    rows = np.empty(n+1, np.int32)
    rows[0] = 0
    np.cumsum(sizes, out=rows[1:])
    m = len(edges.pairs)
    pairs = _indices(edges.pairs, (m, 2))
    offsets = _indices(edges.offsets, (m+1,))
    matches = _indices(edges.matches, (len(edges.matches), 2))
    if m and (pairs.min() < 0 or pairs.max() >= n):
        raise ValueError("Invalid camera index")
    i, j = pairs.T
    R, t = P[:, :, :3], P[:, :, 3]
    A = R[j] @ R[i].transpose(0, 2, 1)
    x, y, z = (t[j] - np.einsum('nij,nj->ni', A, t[i])).T
    zero = np.zeros_like(x)
    skew = np.stack([zero,-z,y,z,zero,-x,-y,x,zero], axis=1).reshape(m, 3, 3)
    E = np.ascontiguousarray(skew @ A)
    out = np.empty(m, np.int32)
    ptrs = [a.ctypes.data for a in (pts, rows, K, pairs, offsets, matches, E)]
    if map_library().sampson(n, len(pts), m, len(matches), *ptrs, tol, out.ctypes.data):
        raise ValueError("Invalid Sampson observations")
    return out
