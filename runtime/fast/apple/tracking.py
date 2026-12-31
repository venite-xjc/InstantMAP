"""Resident Apple descriptor bank for the original incremental mapper."""
from collections import OrderedDict
from contextlib import contextmanager
import ctypes as ct
from operator import index
from threading import Event, RLock
from types import SimpleNamespace

import cv2
import numpy as np

from instantmap.sfm.online.consistency import MatchCache
from runtime.stream.front import Front as _Front
from ..gpu import focal10
from .build.selection import global_config
from .geometry import verify
from .matcher import Matcher
from .reconstruct import native
from .sift import Detector


def _config():
    a = global_config()
    a.gp9 = False  # Original CPU position solver, as in photo reconstruction.
    return a


def _verify(xy, pairs, raw, w, h, a):
    k = raw.shape[1]
    padded = np.zeros((len(xy), k, 2), np.float64)
    for i, points in enumerate(xy):
        padded[i, :len(points)] = points[:k]
    return verify(padded, pairs, raw, w, h, a.trials)


def online_solver():
    # Install the private flat modules before Session loads localba, asyncba,
    # fastpose and pipeline. Keep the seed and audit on solve(streaming=True).
    s = native()
    # On a new installation the first dlopen can block for hundreds of ms.
    # Open the lazy native modules before the caller admits camera frames.
    modules = ('pose', '_tracks10', 'fast_position', '_memory_model', '_coupling')
    handles = tuple(ct.CDLL(str(s.engine.ROOT / (name + '.so'))) for name in modules)
    return SimpleNamespace(config=_config, verify=_verify, focal10=focal10,
                           solve=s.solve, tri9=s.tri9, bundle=s.bundle,
                           memory_model=s.memory_model, _handles=handles)


class PrefixCache(MatchCache):
    """Keep both feature widths of an immutable prefix within the original row budget."""
    def __init__(self):
        super().__init__()
        self.other = None

    def match(self, s, pairs, k, ratio):
        # A weak focal estimate triggers a second, wider pass. The next
        # prefix starts narrow again. Reuse raw rows only, never RANSAC
        # decisions, which depend on the current ordered list of pairs.
        if self.rows is not None and self.rows[0] != (k, ratio):
            self.rows, self.other = self.other, self.rows
        out = super().match(s, pairs, k, ratio)
        if self.other is not None and out.nbytes + self.other[2].nbytes > 128 << 20:
            self.other = None
        return out


class Front(_Front):
    """Inherit history, counts and packed match decoding unchanged."""
    def __init__(self, width, height, capacity=96, k=6144, threshold=1.6):
        self.width, self.height, self.capacity, self.k = map(index, (width, height, capacity, k))
        if not (2 <= capacity <= 4096 and 256 <= k <= 8192 and k % 256 == 0 and 0 < threshold < 1e4):
            raise ValueError('Invalid descriptor bank capacity, stride or threshold')
        self.slot_counts = np.full(capacity, -1, np.int32)
        self._physical = np.full(capacity, -1, np.int32)
        self._used = 0
        self._recent = OrderedDict()
        self._tokens = [None] * self.capacity
        self._pending = None
        self._narrow = self.closed = False
        self._matcher = RLock()
        self._idle = Event()
        self._idle.set()
        self.detector = Detector(width, height, k, threshold)
        self.threshold = threshold
        self.recording = None
        self.bank = Matcher()

    @contextmanager
    def _foreground(self):
        # Session has one frame producer. Give it the next turn when an
        # immutable prefix audit is running in a background thread.
        self._idle.clear()
        try:
            with self._matcher:
                yield
        finally:
            self._idle.set()

    def _store(self, slot, bgr):
        if self.closed:
            raise RuntimeError('Front is closed')
        if not 0 <= slot < self.capacity:
            raise IndexError('Slot out of bounds')
        if bgr.shape != (self.height, self.width, 3) or bgr.dtype != np.uint8:
            raise ValueError('Expected BGR uint8 with original frame dimensions')
        self.slot_counts[slot] = -1
        self._tokens[slot] = object()
        self._pending = None
        pixels = cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB)
        xy, desc, rgb = self.detector.extract(pixels)
        if self.recording is not None:
            self.recording.feature(slot, pixels, self.threshold, xy, desc)
        if self._physical[slot] < 0:
            self.bank.update_slot(self._used, desc)
            self._physical[slot] = self._used
            self._used += 1
        else:
            self.bank.update_slot(self._physical[slot], desc)
        return xy.astype(np.float32), rgb

    def extract(self, slot, bgr, capture=None):
        slot = index(slot)
        with self._foreground():
            xy, rgb = self._store(slot, bgr)
            if capture is not None:
                if not (isinstance(capture, np.ndarray) and capture.dtype == np.uint8
                        and capture.shape == bgr.shape and capture.flags.c_contiguous):
                    raise ValueError('Expected a contiguous BGR8 capture slot')
                np.copyto(capture, bgr)
            if slot == self.capacity - 1:
                self._narrow = False
            self.slot_counts[slot] = len(xy)
            return xy, rgb

    def track(self, bgr, refs):
        refs = np.ascontiguousarray(refs, np.int32)
        slot = self.capacity - 1
        with self._foreground():
            if (self.k < 3072 or refs.shape != (3,) or refs.min() < 0 or
                    refs.max() >= slot or self.slot_counts[refs].min() < 0):
                raise ValueError('Three initialized slots and a transient slot are required')
            xy, _ = self._store(slot, bgr)
            pairs = np.column_stack((refs, np.full(3, slot, np.int32)))
            limit = max(len(xy), int(self.slot_counts[refs].max()))
            raw = self._match(pairs, 1536, .82, False, limit)
            # Detection is shared between the 1536 and 3072 paths. Keep the
            # transient slot inaccessible to history until rescue publishes it.
            self._pending = xy[:3072]
            return xy[:1536], raw, len(xy)

    def rescue(self):
        with self._foreground():
            if self.closed or self._pending is None:
                raise RuntimeError('No pending tracking frame')
            xy, self._pending = self._pending, None
            self.slot_counts[-1] = len(xy)
            self._narrow = True
            return xy

    def packed(self, pairs, k=3072, ratio=.82, coarse=False):
        with self._foreground():
            out = self._packed(pairs, k, ratio, coarse, reuse=True)
            if self.recording is not None and k in (224, 3072, 6144):
                # Resolve the slot identities before the next frame replaces them.
                self.recording.matches(pairs, k, ratio, coarse, out)
            return out

    def audit(self, pairs, k, ratio, coarse=False):
        # Bound one Metal submission, without pruning historical pairs or
        # changing the order in which the verifier consumes the result.
        k = index(k)
        if not 32 <= k <= self.k or k % 32:
            raise ValueError('Bad match width')
        batch = min(2048, max(1, 8 * 3072**2 // k**2))
        out = np.empty(len(pairs) if coarse else (len(pairs), k), np.int32)
        for start in range(0, len(pairs), batch):
            part = slice(start, start + batch)
            self._idle.wait()
            with self._matcher:
                out[part] = self._packed(pairs[part], k, ratio, coarse)
        if self.recording is not None:
            self.recording.matches(pairs, k, ratio, coarse, out)
        return out

    def _packed(self, pairs, k, ratio, coarse, reuse=False):
        if self.closed:
            raise RuntimeError('Front is closed')
        k = index(k)
        if not 32 <= k <= self.k or k % 32 or not 0 < ratio < 1:
            raise ValueError('Bad match width or ratio')
        pairs = np.asarray(pairs)
        if not pairs.size:
            return np.empty(0 if coarse else (0, k), np.int32)
        if pairs.ndim != 2 or pairs.shape[1] != 2 or pairs.dtype.kind not in 'iu':
            raise ValueError('Expected integer [N, 2] descriptor slots')
        if pairs.min() < 0 or pairs.max() >= self.capacity:
            raise IndexError('Slot out of bounds')
        counts = self.slot_counts[pairs]
        if counts.min() < 0:
            raise RuntimeError('Descriptor slot is empty')
        if self._narrow and k > 3072 and np.any(pairs == self.capacity - 1):
            raise ValueError('Transient slot contains at most 3072 descriptors')
        limit = int(counts.max())
        if not coarse and k in (3072, 6144) and len(pairs) <= 64:
            return self._recent_matches(pairs, k, ratio, limit, reuse)
        return self._match(pairs, k, ratio, coarse, limit)

    def _recent_matches(self, pairs, k, ratio, limit, remember):
        # Rescue may rematch the same references over consecutive frames.
        # Slots get new identities on every write, including warmup and the
        # transient ring. Keep correspondence rows, never mutable 3D IDs.
        keys = [(self._tokens[i], self._tokens[j], k, float(ratio)) for i, j in pairs]
        cache = self._recent
        out = np.empty((len(keys), k), np.int32)
        missing = []
        for i, key in enumerate(keys):
            if key in cache:
                out[i] = cache[key]
                if remember:
                    cache.move_to_end(key)
            else:
                missing.append(i)
        if missing:
            out[missing] = self._match(pairs[missing], k, ratio, False, limit, audit=not remember)
            # The prefix worker owns a separate immutable history. It can
            # consume live rows but must not evict foreground recovery data.
            if not remember:
                return out
            for i in missing:
                cache[keys[i]] = out[i].copy()
                if len(cache) > 512:  # at most 12 MiB of raw rows
                    cache.popitem(last=False)
        return out

    def _match(self, pairs, k, ratio, coarse, limit, *, audit=False):
        # Every descriptor after the detected count is exactly zero. A
        # zero similarity cannot pass the 0.70 gate or improve a nonnegative
        # runner-up. Keep the full requested row stride and feature IDs.
        active = min(k, max(32, (limit + 31) // 32 * 32))
        if (not coarse and k == active == 3072 and self.recording is not None
                and self.recording.wants_prefix()):
            top = np.empty((len(pairs), 3072, 2), np.uint32)
            raw = self.bank.match(self._physical[pairs], active, ratio, winners=top)
            self.recording.prefix(pairs, top)
        elif audit and k == 6144 and self.recording is not None:
            # Prefix keys use the full row stride even with a short bank.
            # Metal still skips trailing zero tiles on each side separately.
            top = self.recording.prior(pairs)
            if top is not None:
                active = k
            raw = self.bank.match(self._physical[pairs], active, ratio, winners=top)
        else:
            raw = self.bank.match(self._physical[pairs], active, ratio, coarse)
        if active == k or coarse:
            return raw
        out = np.zeros((len(pairs), k), np.int32)
        out[:, :active] = raw
        return out

    def close(self):
        with self._matcher:
            if not self.closed:
                self.closed = True
                self.bank.close()
                self.detector.close()
                self._recent.clear()
                self._pending = None
