"""Single-capture handoff. Only SIFT output and unverified matches are reusable."""
from contextlib import contextmanager
from hashlib import sha256
from struct import Struct, pack
from tempfile import NamedTemporaryFile
from threading import Lock
import os
import numpy as np

_HEADER = Struct('<32sI32s')
_LIMIT = 384 << 20
_MAX_RECORDS = 120000


def _frame(pixels, k, threshold):
    h = sha256(pack('<cIIIf', b'F', *pixels.shape[:2], k, threshold))
    h.update(pixels)
    return h.digest()


def _pair(left, right, width, ratio, coarse):
    return sha256(pack('<cIf?', b'P', width, ratio, coarse) + left + right).digest()


def _prefix(left, right):
    # The two raw 3072-wide winners precede the ratio and mutual tests.
    return sha256(b'T' + left + right).digest()


def _checksum(key, data):
    h = sha256(key)
    h.update(data)
    return h.digest()


class Recording:
    """Append on the two producers. Stop caching on budget exhaustion or I/O errors."""
    def __init__(self):
        self.lock = Lock()
        self.slots = {}
        self.keys = set()
        self.prefix_index = {}
        self.size = 0
        self.prefix_bytes = 0
        try:
            self.file = NamedTemporaryFile(prefix='instantmap-sift-', buffering=512 << 10)
        except OSError:
            self.file = None

    def _put(self, key, data):
        with self.lock:
            if self.file is None or key in self.keys or len(self.keys) >= _MAX_RECORDS:
                return
            size = memoryview(data).nbytes
            if self.size + _HEADER.size + size > _LIMIT:
                return
            try:
                checksum = _checksum(key, data)
                self.file.write(_HEADER.pack(key, size, checksum))
                self.file.write(data)
            except OSError:
                self.close()
                return
            self.keys.add(key)
            self.size += _HEADER.size + size
            return self.size - size, checksum

    def feature(self, slot, pixels, threshold, xy, desc):
        if self.file is None:
            return
        self.slots[slot] = sha256(desc).digest()
        key = _frame(pixels, len(desc), threshold)
        # Positions originate as float32. The detector zeroes the unused tail.
        if key not in self.keys:
            self._put(key, xy.astype('<f4').tobytes() + desc[:len(xy)].tobytes())

    def matches(self, pairs, k, ratio, coarse, raw):
        if self.file is None:
            return
        # Prefix slots are immutable. Foreground callers hold the slot lock.
        for (i, j), row in zip(pairs, raw):
            a, b = self.slots.get(i), self.slots.get(j)
            if a is not None and b is not None:
                self._put(_pair(a, b, k, ratio, coarse), row)

    def wants_prefix(self):
        return (self.file is not None and self.prefix_bytes < 96 << 20
                and self.size < _LIMIT and len(self.keys) < _MAX_RECORDS)

    def prefix(self, pairs, winners):
        for (i, j), row in zip(pairs, winners):
            a, b = self.slots.get(i), self.slots.get(j)
            if a is not None and b is not None and self.wants_prefix():
                key = _prefix(a, b)
                if key not in self.keys:
                    entry = self._put(key, row)
                    if entry is not None:
                        self.prefix_index[key] = entry
                        self.prefix_bytes += row.nbytes

    def prior(self, pairs):
        """Read a complete audit batch from this capture, before the offline handoff."""
        with self.lock:
            if self.file is None:
                return None
            rows = []
            for i, j in pairs:
                a, b = self.slots.get(i), self.slots.get(j)
                if a is None or b is None:
                    return None
                key = _prefix(a, b)
                where = self.prefix_index.get(key)
                if where is None:
                    return None
                rows.append((key, *where))
            top = np.empty((len(rows), 3072, 2), '<u4')
            try:
                # Read by offset so the next append and the worker's index stay valid.
                self.file.flush()
                for row, (key, offset, checksum) in zip(top, rows):
                    data = os.pread(self.file.fileno(), row.nbytes, offset)
                    if len(data) != row.nbytes or _checksum(key, data) != checksum:
                        return None
                    row[:] = np.frombuffer(data, '<u4').reshape(3072, 2)
            except OSError:
                return None
            return top

    def finish(self):
        # The correction worker has joined. The parent keeps the file open
        # until the isolated worker publishes its model or exits.
        if self.file is not None:
            try:
                self.file.flush()
            except OSError:
                self.close()
        f, self.file = self.file, None
        self.keys.clear()
        self.prefix_index.clear()
        self.slots.clear()
        return f

    def close(self):
        f, self.file = self.file, None
        if f is not None:
            try:
                f.close()
            except OSError:
                pass


class _Reader:
    def __init__(self, stream):
        self.fd = stream.fileno()
        self.stats = dict(features=0, matches=[])
        self.index = {}
        size = os.fstat(self.fd).st_size
        if not 0 < size <= _LIMIT:
            raise ValueError('Invalid cache length')
        start = 0
        while start < size:
            head = stream.read(_HEADER.size)
            if len(head) != _HEADER.size or len(self.index) >= _MAX_RECORDS:
                raise ValueError('Invalid cache index')
            key, n, checksum = _HEADER.unpack(head)
            start += _HEADER.size
            if n > 8192*136 or start+n > size or key in self.index:
                raise ValueError('Invalid cache record')
            self.index[key] = start, n, checksum
            start += n
            stream.seek(start)

    def _get(self, key):
        entry = self.index.get(key)
        if entry is None:
            return None
        offset, n, checksum = entry
        try:
            data = os.pread(self.fd, n, offset)
        except OSError:
            return None
        if len(data) == n and _checksum(key, data) == checksum:
            return data

    def feature(self, pixels, k, threshold):
        data = self._get(_frame(pixels, k, threshold))
        if data is None or len(data) % 136 or len(data) > k*136:
            return None
        n = len(data)//136
        xy = np.frombuffer(data, '<f4', 2*n).reshape(n, 2).astype('f8')
        if not np.isfinite(xy).all():
            return None
        desc = np.zeros((k, 128), 'u1')
        desc[:n] = np.frombuffer(data, 'u1', offset=n*8).reshape(n, 128)
        x, y = np.clip(xy.astype('i4'), 0, (pixels.shape[1]-1, pixels.shape[0]-1)).T
        self.stats['features'] += 1
        return xy, desc, pixels[y, x]

    def bind(self, matcher, bank):
        self.matcher = matcher
        self.shape = matcher.shape
        self.hashes = [sha256(row).digest() for row in bank]
        self.narrow = ~bank[:, 3072:].any(axis=(1, 2)) if bank.shape[1] == 6144 else None
        return self

    def match(self, pairs, width, ratio, coarse=False):
        # Recompute the graph and preserve the verifier's exact input order.
        # Both full descriptor banks, their order, width and ratio must agree.
        out = np.empty(len(pairs) if coarse else (len(pairs), width), 'i4')
        missing = []
        extend = []
        padded = 0
        for r, (i, j) in enumerate(pairs):
            key = _pair(self.hashes[i], self.hashes[j], width, ratio, coarse)
            data = self._get(key)
            if (data is None and not coarse and width == 6144 and self.narrow is not None
                    and self.narrow[i] and self.narrow[j]):
                # The skipped half is entirely zero on both sides, as in
                # Front._match. It can neither win nor raise the second score.
                short = self._get(_pair(self.hashes[i], self.hashes[j], 3072, ratio, False))
                if short is not None and len(short) == 3072*4:
                    out[r, :3072] = np.frombuffer(short, '<i4')
                    out[r, 3072:] = 0
                    padded += 1
                    continue
            if data is None or len(data) != (4 if coarse else 4*width):
                if not coarse and width == 6144 and _prefix(self.hashes[i], self.hashes[j]) in self.index:
                    extend.append(r)
                else:
                    missing.append(r)
            else:
                row = np.frombuffer(data, '<i4')
                out[r] = row[0] if coarse else row
        hits = len(pairs) - len(missing) - len(extend)
        # Upload a bounded window of prefix keys. Compare all the other
        # tiles, then apply the ratio and target collision tests from scratch.
        if extend:
            prior = np.empty((min(112, len(extend)), 3072, 2), 'u4')
            for start in range(0, len(extend), len(prior)):
                chosen = []
                for r in extend[start:start+len(prior)]:
                    i, j = pairs[r]
                    data = self._get(_prefix(self.hashes[i], self.hashes[j]))
                    if data is None or len(data) != 3072*8:
                        missing.append(r)
                        continue
                    prior[len(chosen)] = np.frombuffer(data, '<u4').reshape(3072, 2)
                    chosen.append(r)
                if chosen:
                    out[chosen] = self.matcher.match(pairs[chosen], width, ratio, winners=prior[:len(chosen)])
        self.stats['matches'].append(dict(width=int(width), coarse=bool(coarse), pairs=len(pairs),
                                         hits=hits, padded=padded, extended=len(pairs)-len(missing)-hits))
        if len(missing) == len(pairs):
            del out
            return self.matcher.match(pairs, width, ratio, coarse)
        if missing:
            out[missing] = self.matcher.match(pairs[missing], width, ratio, coarse)
        return out


@contextmanager
def reading(path):
    if path is None:
        yield None
        return
    try:
        stream = open(path, 'rb')
    except OSError:
        yield None
        return
    with stream:
        try:
            reader = _Reader(stream)
        except (OSError, ValueError):
            reader = None
        yield reader
