"""Sparse scheduling for the fixed-width video matcher in video/sequence.py.

Only loop candidates outside the mandatory local window need a coarse score.
The returned rows retain the dense triangular enumeration's order, including
loop closures, because verify.cu seeds each trial with the selected row ID.
"""
from concurrent.futures import ThreadPoolExecutor
from operator import index
from time import perf_counter
import numpy as np
import online


def configure_sfm(a, *, span=9, cap=4608, cyclic=True, focal=1180., fast=True):
    """Apply the video settings to a single request. Use focal=0 for estimation."""
    span, cap, focal = index(span), index(cap), float(focal)
    if span < 1 or cap % 256 or not a.coarse <= cap <= 8192:
        raise ValueError('Invalid temporal span or descriptor budget')
    if not np.isfinite(focal) or focal < 0:
        raise ValueError('Invalid initial focal length')
    a.sequence9 = True
    a.sparse_video = bool(fast)
    a.video_focal = focal
    a.vector_top2 = True
    a.feature_limits = (cap, cap)
    a.features = cap
    a.early = 0
    a.adjacent = span
    a.weighted = a.stable = True
    a.polish, a.ba_steps, a.ba_rounds = 8, 32, 3
    a.cyclic = bool(cyclic)
    a.minimal = True
    a.trials, a.tracks, a.edge_cap, a.longest = 384, 220, 320, 100


def ordered(pairs, counts, n, args):
    """The original selection test, usable on either all rows or loop rows."""
    gap = pairs[:, 1] - pairs[:, 0]
    keep = gap <= args.adjacent
    if args.cyclic:
        keep |= (gap >= n - args.adjacent - 7) & (counts >= 6)
    return keep


def shortlist(lib, n, args, match):
    """Dense reference for --serial and --crosscheck on identical descriptors."""
    pairs = np.column_stack(np.triu_indices(n, 1))
    counts = match(lib, pairs, args.coarse, .84, True)
    return pairs[ordered(pairs, counts, n, args)]


def _candidates(n, span, cyclic):
    # Per image i, append gaps [1, span], then [n-span-7, n-i-1].
    # Short sequences may have overlapping windows. Local pairs win all ties.
    span = min(span, n - 1)
    last_gap = np.arange(n - 1, 0, -1, dtype=np.int32)
    local = np.minimum(last_gap, span)
    first_loop = max(span + 1, n - span - 7) if cyclic else n
    widths = local + np.maximum(0, last_gap - first_loop + 1)
    starts = np.cumsum(widths, dtype=np.int32) - widths
    i = np.repeat(np.arange(n - 1, dtype=np.int32), widths)
    slot = np.arange(len(i), dtype=np.int32) - starts[i]
    fixed = slot < local[i]
    gap = np.where(fixed, slot + 1, first_loop + slot - local[i])
    return np.column_stack((i, i + gap)), fixed


class Matcher(online.Matcher):
    """Reuse the standard CUDA fence, readback and device-row assembly paths."""

    def __init__(self, n, args, match, select=ordered):
        if args.feature_limits != (args.features, args.features) or args.early:
            raise ValueError('Video scheduling requires a fixed feature budget')
        self.n, self.args, self.match, self.select = n, args, match, select
        self.chunk = min(args.chunk, max(2, n // 3))
        self.pairs, self.fixed = _candidates(n, args.adjacent, args.cyclic)
        self.loop = np.flatnonzero(~self.fixed)
        self.available = np.zeros(n, bool)
        self.cached = np.zeros(len(self.pairs), bool)
        self.pending, self.jobs, self.parts, self.finest = [], [], [], []
        self.submitted = 0
        self.drained = None
        self.worker = ThreadPoolExecutor(1)

    def _advance(self, lib, group, new, final):
        if lib.graph_wait(group):
            raise RuntimeError('Matcher fence failed')
        self.available[new] = True
        i, j = self.pairs.T
        ready = self.fixed & ~self.cached & self.available[i] & self.available[j]
        if final:
            if not self.available.all():
                raise RuntimeError('Incomplete video capture')
            # One scored batch, even when endpoint images arrived out of order.
            if self.loop.size:
                loop = self.pairs[self.loop]
                counts = self.match(lib, loop, self.args.coarse, .84, True)
                ready[self.loop] = self.select(loop, counts, self.n, self.args)
            self.selected = np.flatnonzero(self.fixed | ready)
        todo = np.flatnonzero(ready)
        if todo.size:
            width = self.args.features
            before = perf_counter()
            raw = online.keep_match(lib, self.pairs[todo], width, self.args.ratio)
            self.finest.append((before, perf_counter(), len(todo), self.submitted))
            self.parts.append((width, todo, raw))
            self.cached[todo] = True

    def result(self):
        pairs, raw, stats = super().result()
        stats.update(coarse_pairs=len(self.loop), dense_pairs=self.n*(self.n-1)//2)
        return pairs, raw, stats
