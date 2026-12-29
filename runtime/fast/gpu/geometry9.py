"""Keep graph inliers compact and in v8 pair/feature order."""
import ctypes as ct
from pathlib import Path
import numpy as np


_lib = ct.CDLL(str(Path(__file__).with_name('_verify9.so')))
_I, _P = ct.c_int, ct.c_void_p
_lib.verify9.argtypes = [_P, _I, _I, _P, _I, _P, _I, _I, ct.c_float, _P, _P]
_lib.links9.argtypes = [_I]*4 + [_P]*3 + [_I, _P]


class Edges:
    """Array-backed edge sequence. Create individual views only on demand."""
    def __init__(self, pairs, offsets, matches, matrices, width):
        self.pairs = pairs
        self.offsets = offsets
        self.lengths = np.diff(offsets)
        self.matches = matches
        self.width = width
        self.matrices = matrices

    def __len__(self):
        return len(self.pairs)

    def __getitem__(self,index):
        if isinstance(index,slice):
            return [self[i] for i in range(*index.indices(len(self)))]
        i,j = self.pairs[index]
        if index < 0: index += len(self)
        return int(i), int(j), self.matrices[index], self.matches[self.offsets[index]:self.offsets[index+1]]

    def _links(self, cap, stride):
        count = int(np.minimum(self.lengths, cap).sum()) if cap < self.width else len(self.matches)
        out = np.empty((count, 2), np.int32)
        written = _lib.links9(len(self.pairs), len(self.matches), cap, stride,
                              self.offsets.ctypes.data, self.pairs.ctypes.data,
                              self.matches.ctypes.data, count, out.ctypes.data)
        if written != count:
            raise ValueError('Inconsistent inlier layout')
        return out

    def global_links(self, stride):
        if stride < self.width or (len(self.pairs) and int(self.pairs.max()) + 1 > 2147483647 // stride):
            raise ValueError('Invalid global feature index stride')
        return self._links(self.width, stride)

    def capped_links(self, cap):
        if cap < 0:
            raise ValueError('Negative correspondence cap')
        return self._links(min(cap, self.width), 0)


def _edges(pairs, meta, packed, k, w, h):
    n = len(pairs)
    offsets = meta[:n+1]
    sizes = meta[n+1:2*n+1]
    f = meta[2*n+1:].view(np.float32).reshape(n, 3, 3)
    valid = np.flatnonzero(sizes >= 18)
    # Preserve v8's rank-two projection, including the original SVD input
    # batch before filtering by the final number of inliers.
    u, s, v = np.linalg.svd(f[valid].astype(np.float64))
    s[:, 2] = 0
    size = max(w, h) * .5
    T = np.array([[1/size, 0, -w/2/size], [0, 1/size, -h/2/size], [0, 0, 1.]])
    matrices = T.T @ ((u*s[:, None, :]) @ v) @ T
    keep = np.diff(offsets)[valid] >= 16
    selected = valid[keep]
    starts = np.empty(len(selected)+1, np.int32)
    starts[0] = 0
    starts[1:] = offsets[selected+1]
    matches = packed[:offsets[n]].view(np.uint16).reshape(-1, 2).astype(np.uint32)
    return Edges(pairs[selected], starts, matches, matrices[keep], k)


def verify(xy, pairs, raw, w, h, args):
    count, k = raw.shape
    coords = np.zeros((len(xy), k, 2), np.float32)
    size = max(w, h) * .5
    if getattr(args, 'fused', False):
        import fast_pose
        fast_pose.normalized(xy, coords, w, h)
    else:
        for i, x in enumerate(xy):
            coords[i, :len(x)] = (x - [w/2, h/2]) / size
    pairs = np.ascontiguousarray(pairs, np.int32)
    if pairs.shape != (count, 2) or (count and (pairs.min() < 0 or pairs.max() >= len(xy))):
        raise ValueError('Invalid image pairs')
    device = hasattr(raw, 'addresses')
    source = np.ascontiguousarray(raw.addresses, np.uintp) if device else np.ascontiguousarray(raw, np.int32)
    if device and source.shape != (count,):
        raise ValueError('Expected one device match pointer per image pair')
    meta = np.empty(11*count+1, np.int32)
    # Reserve address space for the worst case. Only the compact prefix is
    # written and read, and the returned edge views do not retain this buffer.
    packed = np.empty(count*k, np.int32)
    rc = _lib.verify9(coords.ctypes.data, len(xy), k, pairs.ctypes.data, count,
                      source.ctypes.data, int(device), args.trials, 2.3/size,
                      meta.ctypes.data, packed.ctypes.data)
    if rc:
        raise RuntimeError(f'Compact geometry error {rc}')
    return _edges(pairs, meta, packed, k, w, h)
