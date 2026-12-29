"""Phone SfM feedback from committed poses, without extra matching or renders."""
from bisect import bisect_left

import numpy as np

from instantmap.sfm.online.session import err2


def rigid(cameras):
    """Validate world-to-camera rows (nine rotation entries, then translation)."""
    valid = np.isfinite(cameras).all(1)
    r = cameras[valid, :9].reshape(-1, 3, 3)
    with np.errstate(over='ignore', invalid='ignore'):
        valid[valid] = ((np.abs(r @ r.transpose(0, 2, 1) - np.eye(3)).max((1, 2)) < .01)
                        & (np.linalg.det(r) > 0))
    return valid


def valid_slots(s):
    if not s.reg or s.K is None or not np.isfinite(s.K).all() or s.K[0] <= 0:
        return []
    ids = np.asarray(s.reg)
    return ids[rigid(s.C[ids])].tolist()


def preview_map(snapshot, published):
    """Admit valid new cameras, preserving the append-only trainer slot order.

    A broken update of an existing slot cannot be applied partially. Retain the
    previous complete preview until a later snapshot repairs its geometry.
    """
    slots = valid_slots(snapshot)
    if len(slots) < 3 or not set(published).issubset(slots):
        return None
    if slots[:len(published)] != list(published):
        seen = set(published)
        slots = [*published, *(slot for slot in slots if slot not in seen)]
    # The snapshot is a private copy. The SfM owner keeps all rows for BA.
    snapshot.reg = slots
    return snapshot


def _risk(frame, points, grid, error, baseline=False):
    # These are warnings, not gates. The online PnP accepts 22 inliers and
    # three cells. Its independent loop verifier needs more support.
    if points < 38:
        reason = 'support'
    elif not np.isfinite(error) or error > 1.9:
        reason = 'error'
    elif grid < 4:
        reason = 'coverage'
    elif baseline:
        reason = 'baseline'
    else:
        return None
    row = dict(frame=int(frame), reason=reason, points=int(points), grid=int(grid))
    if np.isfinite(error):
        row['median_px'] = round(float(error), 2)
    return row


def _inspect(s, slot, frame, previous):
    """Re-measure the current map so a later BA can clear an earlier warning."""
    row = s.ids[slot, :s.counts[slot]]
    j = np.flatnonzero((row >= 0) & (row < s.nx))
    n = len(j)
    if n < 38:
        return _risk(frame, n, 0, np.inf)
    # Sample a bounded number of actual observations per camera. No GPU sync.
    if n > 160:
        j = j[np.arange(160) * n // 160]
    uv, xyz, c = s.xy[slot, j], s.xyz[row[j]], s.C[slot]
    residual = err2(xyz, c, s.K, uv)
    error = float(np.sqrt(np.median(residual)))
    cells = (uv[residual < 16] * (4/s.w, 3/s.h)).astype(np.int32)
    grid = len(np.unique(cells[:, 0] + cells[:, 1] * 4))
    narrow = False
    if previous is not None:
        a = s.C[previous]
        offset = c[:9].reshape(3, 3).T @ c[9:] - a[:9].reshape(3, 3).T @ a[9:]
        depth = np.median(xyz @ c[6:9] + c[11])
        # About half a degree of parallax across several mapping views.
        narrow = np.linalg.norm(offset) < .008 * depth
    return _risk(frame, n, grid, error, narrow)


class TrackingReview:
    """Read on the SfM owner thread. Only mapping attempts can form gaps."""
    def __init__(self):
        self.checked = set()
        self.weak = {}
        self.cursor = 0

    def update(self, tracker):
        s, maps = tracker.s, tracker.maps
        ids = [int(row['source_frame']) for row in maps]
        final = tracker._finished
        slots = valid_slots(s)
        current = set(slots)
        # A late retry may have localized a frame solely for tracking. It is
        # not a training camera, but it is no longer a localization failure.
        unplaced = [i for i, row in enumerate(maps)
                    if i not in current and not row.get('late_track')]
        bad = set(s.reg) - current
        # Allow two newer neighbors for a retry. Pending frames never enter
        # the preview. Full registration later removes a rejection as well.
        before = slots[-2] if len(slots) >= 2 else -1
        if final and (slots or len(ids) >= s.opt.seed):
            before = len(ids)
        rejected = [ids[i] for i in unplaced if i < before or i in bad]
        for i in self.checked - current:
            self.weak.pop(i, None)
        inspect = current - self.checked
        if self.weak:
            # Rotate through at most two weak historical cameras per update.
            weak = list(self.weak)
            inspect.update(weak[(self.cursor + k) % len(weak)] for k in range(2))
            self.cursor += 2
        for i in sorted(inspect):
            index = bisect_left(slots, i)
            neighbor = slots[index - 4] if index >= 4 else None
            if index + 4 < len(slots):
                neighbor = slots[index + 4]
            risk = _inspect(s, i, ids[i], neighbor)
            if risk:
                self.weak[i] = risk
            else:
                self.weak.pop(i, None)
        self.checked = current
        if not slots:
            state = ('failed' if final and len(ids) >= s.opt.seed else
                     'lost' if len(ids) >= s.opt.seed + 4 else
                     'weak' if len(ids) >= s.opt.seed else 'starting')
        elif len(ids) - 1 - slots[-1] >= 3:
            state = 'lost'
        else:
            state = 'weak' if self.weak or unplaced else 'ok'
        good = next((ids[i] for i in reversed(slots) if i not in self.weak), None)
        return dict(state=state, source_ids=ids, rejected_ids=rejected,
                    weak_views=[self.weak[i] for i in sorted(self.weak)[-32:]],
                    weak_count=len(self.weak), pending=len(unplaced) - len(rejected),
                    last_good=good, last_seen=ids[-1] if ids else None)


class PickupReview:
    """Pickup PnP has no retry queue. The offline pass can still recover it."""
    def __init__(self, reference):
        self.good = int(reference)
        self.rejected, self.weak = [], []
        self.misses = 0

    def observe(self, frame, result):
        if 'pose' not in result:
            self.rejected.append(frame)
            self.misses += 1
        else:
            self.misses = 0
            risk = _risk(frame, result['inliers'], result['grid'], result['median_px'])
            if risk:
                self.weak.append(risk)
            else:
                self.good = frame
        state = 'lost' if self.misses >= 3 else 'weak' if self.misses or self.weak else 'ok'
        return dict(state=state, rejected_ids=self.rejected.copy(), weak_views=self.weak[-32:],
                    weak_count=len(self.weak), pending=0, last_good=self.good, last_seen=frame)
