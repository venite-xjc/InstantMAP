"""Read the incremental map into a detached, COLMAP-compatible MemoryModel."""
import numpy as np

from .session import err2, matrices


def materialize(s):
    """Use the latest committed map. Never change tracking or bundle adjustment."""
    if s.K is None or not s.reg or not s.nx:
        raise ValueError("No registered map. Supply more overlapping frames.")
    from memory_model import MemoryModel

    # BA may leave behind unused landmarks or multiple observations of one
    # point in a view. A COLMAP track has at most one observation per camera.
    support = np.zeros(s.nx, np.int32)
    rows = []
    for i in s.reg:
        ids = s.ids[i, :s.counts[i]]
        j = np.flatnonzero((ids >= 0) & (ids < s.nx))
        residual = err2(s.xyz[ids[j]], s.C[i], s.K, s.xy[i, j])
        good = np.flatnonzero(np.isfinite(residual))
        if not len(good):
            continue
        order = good[np.lexsort((residual[good], ids[j[good]]))]
        p = ids[j[order]]
        best = order[np.r_[True, p[1:] != p[:-1]]]
        slots = j[best]
        rows.append((i, slots, np.sqrt(residual[best])))
        support[ids[slots]] += 1

    retained = np.flatnonzero(support >= 2)
    if not len(retained):
        raise ValueError("The map has no shared landmarks")
    compact = np.full(s.nx, -1, np.int32)
    compact[retained] = np.arange(len(retained), dtype=np.int32)
    errors = np.zeros(len(retained))
    colors = np.zeros((len(retained), 3), np.float64)
    indices, xy, tracks = [], [], []
    for i, slots, residual in rows:
        points = compact[s.ids[i, slots]]
        keep = points >= 0
        if not keep.any():
            continue
        points, slots = points[keep], slots[keep]
        errors[points] += residual[keep]
        colors[points] += s.rgb[i, slots]
        indices.append(i)
        xy.append(s.xy[i, slots])
        tracks.append(points)

    lengths = support[retained]
    counts = np.array([len(p) for p in tracks], np.int32)
    ids = np.full((len(tracks), counts.max()), -1, np.int32)
    for i, points in enumerate(tracks):
        ids[i, :len(points)] = points
    return MemoryModel(
        names=tuple(s.names[i] for i in indices), w2c=matrices(s.C[indices]),
        intrinsics=s.K.copy(), width=s.w, height=s.h, xyz=s.xyz[retained],
        rgb=np.rint(colors / lengths[:, None]).astype(np.uint8),
        errors=errors / lengths, counts=counts, track_lengths=lengths,
        xy=tuple(xy), ids=ids,
    )
