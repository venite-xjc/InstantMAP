"""Single-camera focal estimation with a conditioning check across the match graph.

No filename, capture order, reference calibration or image-count threshold is
used. The first estimate uses v9's grid, edge ordering and median objective.
"""
import numpy as np


def _blocks(F):
    sq = F * F
    return (sq[:, :2, :2].sum(axis=(1, 2)),
            sq[:, :2, 2].sum(axis=1) + sq[:, 2, :2].sum(axis=1),
            sq[:, 2, 2])


def _residuals(F, fs, w, h):
    """Compute 1 - sigma2/sigma1 for all 61 focal lengths, without stacking Es."""
    side = float(max(w, h))
    K = np.array([[side, 0., w * .5], [0., side, h * .5], [0., 0., 1.]])
    A = K.T @ F @ K
    u, v, t = A[:, 0], A[:, 1], A[:, 2]
    cof = np.stack((np.cross(v, t), np.cross(t, u), np.cross(u, v)), axis=1)
    a, b, c = _blocks(A)
    ca, cb, cc = _blocks(cof)
    # E = D A D, D = diag(sqrt(x),sqrt(x),1).
    # ||E||^2 = a*x^2+b*x+c, ||cof(E)||^2 = x^2*(ca+cb*x+cc*x^2).
    # For rank two these invariants are s1^2+s2^2 and (s1*s2)^2.
    x = ((fs / side) ** 2)[:, None]
    norm = (a * x + b) * x + c
    with np.errstate(invalid='ignore', divide='ignore'):
        q = ((cc * x + cb) * x + ca) * (x / norm) ** 2
        gap = 1. - 4. * q
        ratio = 2. * np.sqrt(q) / (1. + np.sqrt(np.maximum(0., gap)))
        det = np.einsum('ij,ij->i', u, cof[:, 0])
        bad = (~np.isfinite(ratio) | (q < 1.e-14) | (gap < 1.e-10)
               | (3. * (det * x**2)**2 > 1.e-18 * q * norm**3))
        if bad.any():
            r, j = np.nonzero(bad)
            k = np.broadcast_to(K, (len(fs), 3, 3)).copy()
            k[:, 0, 0] = k[:, 1, 1] = fs
            sv = np.linalg.svd(k[r].transpose(0, 2, 1) @ F[j] @ k[r], compute_uv=False)
            ratio[r, j] = sv[:, 1] / sv[:, 0]
    return 1. - np.where(np.isfinite(ratio), ratio, 0.)


def _conditioned(F, lengths, fs, w, h):
    # Broad-baseline pairs can have less overlap than the nearly parallel
    # views that dominate the top matches. Select by observability in both
    # focal directions and by proximity to the essential manifold.
    candidates = np.flatnonzero(lengths >= 40)
    step = 8  # ~22% focal change on the original log-spaced grid
    votes = np.zeros(len(fs))
    total = 0
    for start in range(0, len(candidates), 4096):
        idx = candidates[start:start + 4096]
        R = _residuals(F[idx], fs, w, h)
        k = R.argmin(axis=0)
        j = np.arange(len(idx))
        err = R[k, j]
        rise = np.minimum(R[np.maximum(k-step, 0), j],
                          R[np.minimum(k+step, len(fs)-1), j]) - err
        ok = (err < .04) & (rise > .015)
        weight = (np.minimum(rise[ok], .1) / (.015 + err[ok])
                  * np.sqrt(np.minimum(lengths[idx[ok]], 300.) / 300.))
        votes += np.bincount(k[ok], weights=weight, minlength=len(fs))
        total += int(ok.sum())
    # Require a compact group, not a handful of edge minima spread over
    # the full range. If no such evidence exists use the neutral grid center.
    mass = np.convolve(votes, [1., 2., 3., 2., 1.], mode='same')
    mode = int(mass.argmax())
    cluster = votes[max(0, mode-3):mode+4].sum() / max(votes.sum(), 1.e-12)
    return mode if total >= 5 and cluster >= .25 else len(fs)//2, total, cluster


def focal_estimate(edges, w, h, diagnostics=None):
    """Drop-in v9 call. Optional mutable diagnostics records support and ambiguity."""
    fs = np.geomspace(.45, 2., 61) * max(w, h)
    if hasattr(edges, 'matrices'):
        F, lengths = np.asarray(edges.matrices), np.asarray(edges.lengths)
    else:
        F = np.stack([e[2] for e in edges])
        lengths = np.fromiter((len(e[3]) for e in edges), np.int32, len(edges))
    top = np.argsort(-lengths, kind='stable')[:500]
    costs = np.median(_residuals(F[top], fs, w, h), axis=1)
    k = int(costs.argmin())
    rise = min(costs[max(0, k-8)], costs[min(len(fs)-1, k+8)]) - costs[k]
    weak = k in (0, len(fs)-1) or rise < .002
    if diagnostics is not None:
        diagnostics.update(initial=float(fs[k]), rise=float(rise), weak=bool(weak),
                           minimum=float(costs[k]))
    if weak:
        k, total, cluster = _conditioned(F, lengths, fs, w, h)
        if diagnostics is not None:
            diagnostics.update(informative=total, cluster=float(cluster))
    return float(fs[k])
