"""Use the original triangulator's sorted feature links to build BA observations."""
import ctypes as ct
from pathlib import Path

import numpy as np
import tri_async

_collect = ct.CDLL(str(Path(__file__).with_name('_tri9.so'))).pack_ordered
_collect.argtypes = [ct.c_int] * 4 + [ct.c_void_p] * 6
_collect.restype = ct.c_int


def pack_ordered(links, assignment, coords, points):
    n, k = assignment.shape
    if (links.ndim != 1 or links.dtype != np.int32 or assignment.dtype != np.int32
            or coords.dtype != np.float64 or coords.shape != (n * k, 2)
            or not all(a.flags.c_contiguous for a in (links, assignment, coords))
            or not 0 < points <= len(links) <= n * k <= np.iinfo(np.int32).max):
        raise ValueError('Invalid triangulation arrays')
    obs = np.empty((len(links), 2), np.int32)
    offsets = np.empty(points + 1, np.int32)
    uv = np.empty((len(links), 2), np.float64)
    count = _collect(n, k, points, len(links),
                     *(a.ctypes.data for a in (links, assignment, coords, obs, offsets, uv)))
    if count <= 0:
        raise ValueError(f'Invalid triangulation order ({count})')
    return obs[:count], offsets, uv[:count]


def prepare(n, k, minimum, edges):
    if not hasattr(edges, 'global_links'):
        return tri_async.prepare(n, k, minimum, edges)
    pairs = edges.global_links(k)
    if (pairs.dtype != np.int32 or pairs.ndim != 2 or pairs.shape[1] != 2
            or not pairs.flags.c_contiguous or len(pairs) > np.iinfo(np.int32).max):
        raise ValueError('Invalid global match buffer')
    off = np.empty(n * k // minimum + 1, np.int32)
    links = np.empty(n * k, np.int32)
    count = tri_async.lib.connect_tracks(n, k, len(pairs), pairs.ctypes.data, minimum,
                                         off.ctypes.data, links.ctypes.data, None)
    if count <= 0:
        raise RuntimeError('No connected tracks')
    return off[:count + 1], links[:off[count]]


class FullTracks(tri_async.FullTracks):
    def __init__(self, pool, n, edges, args):
        self.n, self.k, self.minimum = n, args.features, args.min_track
        self.coords = None
        self.future = pool.submit(prepare, n, self.k, self.minimum, edges)

    def _pack(self, ids, xyz):
        # The triangulator filters a private copy of links for each pass.
        # ids marks precisely which keys survived that pass.
        _, links = self.future.result()
        return pack_ordered(links, ids, self.coords, len(xyz))

    def solve_packed(self, rec, args):
        ids, xyz, _ = super().solve(rec, args)
        return (xyz, *self._pack(ids, xyz))


def check():
    # Compare with direct.polish's stable grouping. Candidate order differs
    # from image order, complete tracks and individual observations are lost.
    rng = np.random.default_rng(42)
    for n, k, m in [(3, 13, 4), (53, 71, 50), (355, 4608, 1800)]:
        xy = rng.normal(size=(n * k, 2))
        assignment = np.full((n, k), -1, np.int32)
        perm = np.stack([rng.permutation(k)[:m] for _ in range(n)])
        groups = []
        points = 0
        for i in range(m):
            cameras = np.sort(rng.choice(n, min(n, 3 + i % 23), replace=False))
            keys = cameras * k + perm[cameras, i]
            groups.append(keys)
            if i % 4:
                assignment.ravel()[keys[:max(3, len(keys) - i % 3)]] = points
                points += 1
        links = np.concatenate(groups).astype(np.int32)
        actual = pack_ordered(links, assignment, xy, points)
        feat = np.flatnonzero(assignment.ravel() >= 0)
        pid = assignment.ravel()[feat]
        order = np.argsort(pid, kind='stable')
        expected = (np.column_stack((feat[order] // k, pid[order])).astype(np.int32),
                    np.r_[0, np.cumsum(np.bincount(pid))].astype(np.int32),
                    xy[feat[order]])
        for a, b in zip(actual, expected):
            assert a.dtype == b.dtype and a.shape == b.shape and a.tobytes() == b.tobytes()
    print('PASS ordered observations, offsets and pixels are byte-identical')


if __name__ == '__main__':
    check()
