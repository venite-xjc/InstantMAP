"""Incremental scheduling for the original dense coarse matcher.

Only the rows with at least one newly available image need to be considered
at a fence. Keep a short ranked tail per image for the speculative matching
policy. The final selection still sees the full original pair table.
"""
from time import perf_counter
import numpy as np
import online


def _row_bases(n):
    """For i < j, base[i] + j is the flat index in np.triu_indices(n, 1)."""
    if not 3 <= n <= 4096:
        raise ValueError('Expected 3 to 4096 images')
    i = np.arange(n, dtype=np.int64)
    return (i * (2*n - i - 1) // 2 - i - 1).astype(np.int32)


class Matcher(online.Matcher):
    def __init__(self, n, args, match, select):
        self._base = _row_bases(n)
        rank = min(n, max(5, args.early))
        self._tail = np.full((n, rank), -1, np.int32)
        super().__init__(n, args, match, select)

    def _new_pairs(self, new, old):
        """Return sorted unique row IDs and a new-by-(old,new) lookup."""
        cols = np.concatenate((old, new))
        left = np.minimum(new[:, None], cols)
        rows = self._base[left] + np.maximum(new[:, None], cols)
        # For the new-by-new square the diagonal is never a real pair.
        # Its temporary address must be valid for the gather below.
        np.fill_diagonal(rows[:, old.size:], 0)
        upper = np.triu_indices(new.size, 1)
        ids = np.concatenate((rows[:, :old.size].ravel(), rows[:, old.size:][upper]))
        ids.sort()
        return ids, rows

    def _update_tail(self, images, scores):
        rank = self._tail.shape[1]
        if scores.shape[1] > rank:
            scores.partition(-rank, axis=1)
        kept = scores[:, -rank:]
        kept.sort(axis=1)
        self._tail[images, -kept.shape[1]:] = kept

    def _predict(self, new, old, ids, rows):
        scores = self.coarse[rows]
        np.fill_diagonal(scores[:, old.size:], -1)
        if old.size:
            merged = np.concatenate((self._tail[old], scores[:, :old.size].T), axis=1)
            self._update_tail(old, merged)
        self._update_tail(new, scores)
        count = old.size + new.size
        if count < 6:
            return None, ()
        args = self.args
        width = args.features
        if args.adaptive:
            top = self._tail[self.available, -5]
            low, high = getattr(args, 'feature_limits', (6144, 3072))
            width = low if np.median(top) < .16 * args.coarse else high

        # Until six images are ready, the original matcher defers all early
        # work. At the first eligible fence also consider those deferred rows.
        if 0 < old.size < 6:
            ids = np.flatnonzero(self.coarse >= 0)
        i, j = self.pairs[ids].T
        early = j - i <= args.adjacent
        if args.early:
            # For a fixed rank the kth largest score cannot decrease as
            # rows arrive. While the rank is clamped to count-1 all rows
            # scoring >= 4 are already eligible. Earlier rejected rows can
            # therefore never become eligible at a later fence.
            k = min(count - 1, args.early)
            threshold = self._tail[:, -k]
            values = self.coarse[ids]
            early |= (values >= np.minimum(threshold[i], threshold[j])) & (values >= 4)
        return width, ids[early]

    def _advance(self, lib, group, new, final):
        if lib.graph_wait(group):
            raise RuntimeError('Matcher fence failed')
        new = np.sort(np.asarray(new, np.int32))
        if (not new.size or new[0] < 0 or new[-1] >= self.n or
                np.any(new[1:] == new[:-1]) or self.available[new].any()):
            raise ValueError('Invalid or duplicate image index')
        old = np.flatnonzero(self.available).astype(np.int32)
        ids, rows = self._new_pairs(new, old)
        self.available[new] = True
        p, args = self.pairs, self.args
        self.coarse[ids] = self.match(lib, p[ids], args.coarse, .84, True)
        if final:
            if (self.coarse < 0).any():
                raise RuntimeError('Incomplete coarse scoring')
            self.selected = np.flatnonzero(self.select(p, self.coarse, self.n, args))
            width = args.features
            todo = self.selected[self.cached[self.selected] != width]
        else:
            width, todo = self._predict(new, old, ids, rows)
        if len(todo):
            before = perf_counter()
            raw = online.keep_match(lib, p[todo], width, args.ratio)
            self.finest.append((before, perf_counter(), len(todo), self.submitted))
            self.parts.append((width, todo, raw))
            self.cached[todo] = width
