"""Synchronous streaming API over v10 RootSIFT and GPU feature matching.

One owner per process extracts and tracks frames. A background audit may
read completed, permanent slots while the owner adds new ones. The owner
must join the audit before closing the descriptor bank or reusing slots.
"""
import ctypes as ct
from functools import lru_cache
from operator import index
from pathlib import Path
import threading

import numpy as np
from instantmap.sfm._cuda import frontend_error

_owner = threading.Lock()


@lru_cache(maxsize=1)
def _load():
    api = ct.CDLL(str(Path(__file__).resolve().with_name('_stream_front.so')))
    I, P, F = ct.c_int, ct.c_void_p, ct.c_float
    api.stream_open.argtypes = [I, I, I, I, F]
    api.stream_close.argtypes = []
    api.stream_extract.argtypes = [I, P, P, P, P, P]
    api.stream_track.argtypes = [P, P, P, P, P]
    api.stream_rescue.argtypes = [P]
    api.device_match.argtypes = [P, I, I, F, I, P]
    return api


def _check(rc, name):
    if rc:
        raise frontend_error(rc, f'{name} failed with status {rc}')


class Front:
    def __init__(self, width, height, capacity=96, k=6144, threshold=1.6):
        self.width, self.height, self.capacity, self.k = map(index, (width, height, capacity, k))
        if not (2 <= capacity <= 4096 and 256 <= k <= 8192 and k % 256 == 0):
            raise ValueError('Invalid descriptor bank capacity or stride')
        if min(width, height) < 64 or width * height > 64_000_000 or not 0 < threshold < 1e4:
            raise ValueError('Invalid frame geometry or SIFT threshold')
        self.slot_counts = np.full(self.capacity, -1, np.int32)
        self._pending = None
        self._narrow = False
        # Tracking graph capture temporarily rebinds the matcher's cuBLAS stream.
        self._matcher = threading.Lock()
        self.lib = _load()
        if not _owner.acquire(False):
            raise RuntimeError('Only one active Front is supported per process')
        self.closed = False
        try:
            _check(self.lib.stream_open(width, height, capacity, k, threshold), 'stream_open')
        except BaseException:
            self.close()
            raise

    def extract(self, slot, bgr, capture=None):
        """Upload BGR uint8, retain FP16 descriptors, return owned xy and RGB."""
        if self.closed:
            raise RuntimeError('Front is closed')
        slot = index(slot)
        if slot < 0 or slot >= self.capacity:
            raise IndexError('Slot out of bounds')
        if bgr.shape != (self.height, self.width, 3) or bgr.dtype != np.uint8:
            raise ValueError('Expected BGR uint8 with original frame dimensions')
        image = np.ascontiguousarray(bgr)
        xy = np.empty((self.k, 2), np.float32)
        rgb = np.empty((self.k, 3), np.uint8)
        if capture is not None and not (
                capture.is_cuda and str(capture.dtype)=='torch.uint8'
                and capture.is_contiguous() and tuple(capture.shape)==bgr.shape):
            raise ValueError('Capture must be contiguous BGR8 on the same GPU')
        self.slot_counts[slot] = -1
        self._pending = None
        if slot == self.capacity - 1:
            self._narrow = False
        _check(self.lib.stream_extract(slot, image.ctypes.data, xy.ctypes.data, rgb.ctypes.data,
                                       self.slot_counts.ctypes.data+slot*4,
                                       None if capture is None else capture.data_ptr()), 'stream_extract')
        n = int(self.slot_counts[slot])
        if not 0 <= n <= self.k or not np.isfinite(xy[:n]).all():
            self.slot_counts[slot] = -1
            raise RuntimeError('Invalid SIFT output')
        return xy[:n], rgb[:n]

    def track(self, bgr, refs):
        """Match 3 resident references in one CUDA graph. Reserve the last slot.

        This slot is private until rescue() materializes the wider descriptor
        prefix. The pyramid is available until the next track/extract call.
        """
        if self.closed:
            raise RuntimeError('Front is closed')
        if bgr.shape != (self.height, self.width, 3) or bgr.dtype != np.uint8:
            raise ValueError('Expected BGR uint8 with original frame dimensions')
        refs = np.ascontiguousarray(refs, np.int32)
        if (self.k < 3072 or refs.shape != (3,) or refs.min() < 0 or
                refs.max() >= self.capacity-1 or self.slot_counts[refs].min() < 0):
            raise ValueError('Three initialized slots and a transient slot are required')
        image = np.ascontiguousarray(bgr)
        xy = np.empty((1536, 2), np.float32)
        raw = np.empty((3, 1536), np.int32)
        n = ct.c_int()
        self.slot_counts[-1] = -1
        self._pending = None
        with self._matcher:
            _check(self.lib.stream_track(image.ctypes.data, refs.ctypes.data, xy.ctypes.data,
                                         raw.ctypes.data, ct.byref(n)), 'stream_track')
        if not 0 <= n.value <= self.k or not np.isfinite(xy[:n.value]).all():
            raise RuntimeError('Invalid tracking features')
        self._pending = n.value
        return xy[:n.value], raw, n.value

    def rescue(self):
        """Expand the same detection to 3072 without rerunning the detector."""
        if self.closed or self._pending is None:
            raise RuntimeError('No pending tracking frame')
        n = min(self._pending, 3072)
        xy = np.empty((3072,2), np.float32)
        self._pending = None
        _check(self.lib.stream_rescue(xy.ctypes.data), 'stream_rescue')
        if not np.isfinite(xy[:n]).all():
            raise RuntimeError('Invalid rescue features')
        self.slot_counts[-1] = n
        self._narrow = True
        return xy[:n]

    def packed(self, pairs, k=3072, ratio=.82, coarse=False):
        """Rows compatible with geometry9.verify. Coarse mode returns counts."""
        if self.closed:
            raise RuntimeError('Front is closed')
        k = index(k)
        if not 32 <= k <= self.k or k % 32 or not 0 < ratio < 1:
            raise ValueError('Bad match width or ratio')
        pairs = np.asarray(pairs)
        if pairs.size == 0:
            return np.empty(0 if coarse else (0, k), np.int32)
        if pairs.ndim != 2 or pairs.shape[1] != 2 or pairs.dtype.kind not in 'iu':
            raise ValueError('Expected integer [N, 2] (reference, current) slots')
        if pairs.min() < 0 or pairs.max() >= self.capacity:
            raise IndexError('Slot out of bounds')
        pairs = np.ascontiguousarray(pairs, np.int32)
        if self.slot_counts[pairs].min() < 0:
            raise RuntimeError('Descriptor slot is empty')
        if self._narrow and k > 3072 and np.any(pairs == self.capacity-1):
            raise ValueError('Transient slot contains at most 3072 descriptors')
        out = np.empty(len(pairs) if coarse else (len(pairs), k), np.int32)
        with self._matcher:
            _check(self.lib.device_match(pairs.ctypes.data, len(pairs), k, ratio, int(coarse),
                                         out.ctypes.data), 'device_match')
        return out

    def audit(self, pairs, k, ratio, coarse=False):
        """Match immutable history in short batches so tracking can interleave."""
        k = index(k)
        if not 32 <= k <= self.k or k % 32:
            raise ValueError('Bad match width')
        # Each pair compares k × k descriptors. Bound the work per lock hold.
        batch = 4096 if coarse else 48 * 3072**2 // k**2
        if len(pairs) <= batch:
            return self.packed(pairs, k, ratio, coarse)
        out = np.empty(len(pairs) if coarse else (len(pairs), k), np.int32)
        for start in range(0, len(pairs), batch):
            part = slice(start, start + batch)
            out[part] = self.packed(pairs[part], k, ratio, coarse)
        return out

    def history(self, pairs, k=1024, ratio=.82):
        """Return a packed correspondence row for *every* keyframe pair.

        The caller supplies permanent history slots with no temporal pruning.
        Use the same matching kernel and output layout as packed() so its
        feature indices address the full detection directly. No count-only
        retrieval, no per-reference allocation and no Python loop.
        """
        return self.packed(pairs, k, ratio, coarse=False)

    def match(self, pairs, k=3072, ratio=.82):
        """For each pair return int32 [N, 2] reference and current feature IDs."""
        raw = self.packed(pairs, k, ratio)
        out = []
        for row in raw:
            cur = np.flatnonzero(row)
            m = np.empty((len(cur), 2), np.int32)
            m[:, 0] = row[cur] & 0xffff
            m[:, 1] = cur
            out.append(m)
        return out

    def close(self):
        if not self.closed:
            self.closed = True
            try:
                _check(self.lib.stream_close(), 'stream_close')
            finally:
                _owner.release()

    def __enter__(self):
        return self

    def __exit__(self, *unused):
        self.close()

    def counts(self, pairs, k=224, ratio=.84):
        """Number of accepted coarse correspondences per pair, int32[N]."""
        return self.packed(pairs, k, ratio, coarse=True)
