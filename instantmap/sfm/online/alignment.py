"""Conservative local-to-history Sim(3) verification. Only explicit suffix commit writes to the live map."""
from dataclasses import dataclass
import numpy as np


def _angle(a, b):
    return float(np.degrees(np.arccos(np.clip((np.sum(a*b)-1.)*.5, -1., 1.))))


def _center(c):
    return -c[9:] @ c[:9].reshape(3, 3)


def _pose(c, scale, R, t):
    c = np.asarray(c)
    old = c[..., :9].reshape(*c.shape[:-1], 3, 3)
    new = old @ R.T
    return np.concatenate((new.reshape(c.shape[:-1]+(9,)), scale*c[..., 9:] - new@t), axis=-1)


@dataclass(frozen=True)
class LoopFit:
    """X_history = scale * X_local @ R.T + t. Only independent inliers retained."""
    scale: float
    R: np.ndarray
    t: np.ndarray
    j: np.ndarray
    local_ids: np.ndarray
    history_ids: np.ndarray
    anchor: np.ndarray
    depth: float
    support: int
    error: float
    angle: float
    pixels: float

    def pose(self, c):
        """Transform a packed world-to-camera pose or an array of such poses."""
        return _pose(c, self.scale, self.R, self.t)

    def points(self, X):
        return self.scale * (np.asarray(X) @ self.R.T) + self.t

    def consistent(self, previous):
        """Compare two corrections near the observed cameras, independent of origin."""
        if previous is None or abs(np.log(self.scale/previous.scale)) > .08:
            return False
        if _angle(self.R, previous.R) > 3.:
            return False
        return all(np.linalg.norm(self.points(a.anchor)-previous.points(a.anchor)) <= .04*a.depth
                   for a in (self, previous))

    def summary(self):
        return dict(sim3_pairs=self.support, sim3_inliers=len(self.j),
                    sim3_scale=self.scale, sim3_relative_error=self.error,
                    sim3_pose_deg=self.angle, sim3_median_px=self.pixels)


def _similarity(x, y, w=None):
    """Weighted proper-rotation Umeyama, batched for many minimal hypotheses."""
    if w is None:
        w = np.full((*x.shape[:-1], 1), 1./x.shape[-2])
    else:
        w = (w / w.sum())[:, None]
    a, b = (w*x).sum(axis=-2), (w*y).sum(axis=-2)
    x, y = x - a[..., None, :], y - b[..., None, :]
    u, d, v = np.linalg.svd(np.swapaxes(w*y, -1, -2) @ x)
    sign = np.where(np.linalg.det(u@v) < 0, -1., 1.)
    u[..., :, 2] *= sign[..., None]
    d[..., 2] *= sign
    R = u@v
    scale = d.sum(axis=-1)/np.maximum((w*x*x).sum(axis=(-1,-2)), 1e-30)
    t = b - scale[..., None] * (R @ a[..., None])[..., 0]
    good = (d[..., 1] > .01*d[..., 0]) & (scale >= .001) & (scale <= 1000.)
    return scale, R, t, good


def _reproject(X, c, K, uv):
    q = X @ c[:9].reshape(3, 3).T + c[9:]
    z = q[:, 2]
    if not np.all(z > 0):
        return np.inf
    n = q[:, :2]/z[:, None]
    pred = K[1:3] + n*(K[0]*(1.+K[3]*np.sum(n*n, axis=1, keepdims=True)))
    return np.median(np.linalg.norm(pred-uv, axis=1))


def verify_loop(xyz, xy, K, main, other, min_inliers=12):
    """Verify independent landmark pairs tied by the same current-frame feature.

    main and other are Session.pnp results from local and historical views.
    A shared ID cannot vote for its own alignment. Scale is free, with residuals
    normalized by historical camera range. Returns None on weak evidence.
    """
    if main is None or other is None:
        return None
    c, i, p, _ = main
    b, u, q, _ = other
    if min(len(i), len(u)) < min_inliers:
        return None
    j, li, hi = np.intersect1d(i, u, return_indices=True)
    a, h = np.asarray(p)[li], np.asarray(q)[hi]
    keep = (a != h) & (a >= 0) & (h >= 0) & (a < len(xyz)) & (h < len(xyz))
    if np.count_nonzero(keep) < min_inliers:
        return None
    j, a, h = j[keep], a[keep], h[keep]
    # Avoid duplicated points and cross-pair aliases, even for noisy proposals.
    _, index, count = np.unique(np.concatenate((a, h)), return_inverse=True, return_counts=True)
    keep = (count[index].reshape(2, -1) == 1).all(axis=0)
    j, a, h = j[keep], a[keep], h[keep]
    n = len(j)
    if n < min_inliers or np.any(j < 0) or np.any(j >= len(xy)):
        return None
    X, Y, uv = xyz[a], xyz[h], xy[j]
    if not all(np.isfinite(z).all() for z in (X, Y, uv, c, b, K)) or min(K[:3]) <= 0:
        return None
    source, target = _center(c), _center(b)
    depth = np.linalg.norm(Y-target, axis=1)
    if np.any(depth < 1e-12):
        return None
    norm = 1./depth
    # Deterministic, independent of the tracker's RNG. Score at most 256
    # points per hypothesis, then test every correspondence during refinement.
    rng = np.random.default_rng(2026)
    sample = rng.integers(n, size=(80, 3))
    use = np.arange(n) if n <= 256 else rng.choice(n, 256, replace=False)
    threshold = .035
    required = max(min_inliers, (n+1)//2)
    try:
        s, R, t, good = _similarity(X[sample], Y[sample])
        if not good.any():
            return None
        s, R, t = s[good], R[good], t[good]
        e = s[:, None, None]*(X[use] @ R.transpose(0, 2, 1)) + t[:, None] - Y[use]
        d2 = np.einsum('ijk,ijk->ij', e, e) * norm[use]**2
        k = int(np.argmin(np.minimum(d2, threshold**2).sum(axis=1)))
        s, R, t = s[k], R[k], t[k]
        for _ in range(3):
            err = np.linalg.norm(s*(X @ R.T) + t - Y, axis=1)*norm
            m = err < threshold
            if m.sum() < required:
                return None
            s, R, t, good = _similarity(X[m], Y[m], norm[m]**2)
            if not good:
                return None
    except np.linalg.LinAlgError:
        return None
    err = np.linalg.norm(s*(X @ R.T) + t - Y, axis=1)*norm
    m = err < threshold
    if m.sum() < required or np.median(err[m]) > .02:
        return None
    cells = np.floor(uv[m] * [2./K[1], 1.5/K[2]]).astype(np.int32)
    if len(np.unique(cells[:, 0] + 4*cells[:, 1])) < 4:
        return None

    # Independent PnP and 3-D estimates must agree on both viewing direction
    # and center. A small set of depth outliers must not steer a large warp.
    new = _pose(c, s, R, t)
    angle = _angle(new[:9], b[:9])
    distance = float(np.median(depth[m]))
    if angle > 3. or np.linalg.norm(_center(new)-target) > .035*distance:
        return None
    px = float(max(_reproject(Y[m], new, K, uv[m]),
                   _reproject(s*(X[m] @ R.T)+t, b, K, uv[m])))
    if not np.isfinite(px) or px > max(6., .01*K[0]):
        return None
    return LoopFit(float(s), R, t, j[m], a[m], h[m], source, distance,
                   n, float(np.median(err[m])), angle, px)


def _busy(s):
    return ((s.bg is not None and s.bg.pending) or bool(s.waiting_links)
            or bool(s.provisional) or bool(s.pending_loop))


@dataclass(frozen=True)
class SuffixCorrection:
    """One-shot proposal for immediate use by the Session's single writer."""
    owner: int
    version: tuple
    frames: np.ndarray
    point_ids: np.ndarray
    old_c: np.ndarray
    old_x: np.ndarray
    new_c: np.ndarray
    new_x: np.ndarray
    shared: int
    before: float
    after: float

    def apply(self, s):
        """Write the checked rows. Caller owns revision bump and publication."""
        if (id(s) != self.owner or (s.revision,s.nx,len(s.reg)) != self.version or _busy(s)
                or not np.array_equal(self.frames, s.reg[-len(self.frames):])
                or not np.array_equal(self.old_c, s.C[self.frames])
                or not np.array_equal(self.old_x, s.xyz[self.point_ids])
                or not s.C.flags.writeable or not s.xyz.flags.writeable):
            return False
        s.C[self.frames] = self.new_c
        s.xyz[self.point_ids] = self.new_x
        return True

    def summary(self):
        return dict(sim3_cut=int(self.frames[0]), sim3_moved_cams=len(self.frames),
                    sim3_moved_points=len(self.point_ids), sim3_shared=self.shared,
                    sim3_seam_before=self.before, sim3_seam_after=self.after)


def _find_cut(s, frames, first, fit):
    # Never repair routine loop drift by rigidly moving an arbitrary interval.
    # The boundary must be independently visible in the motion sequence.
    candidate = np.arange(max(16, s.opt.seed), len(frames)-3)
    if first is not None:
        candidate = candidate[candidate == np.searchsorted(frames,first)]
    if not len(candidate):
        return None
    C = s.C[frames]
    centers = -np.einsum('ni,nij->nj', C[:,9:], C[:,:9].reshape(-1,3,3))
    dt = np.diff(frames)
    if (dt <= 0).any():
        return None
    step = np.linalg.norm(np.diff(centers,axis=0),axis=1) / dt
    base = np.median(step[candidate[:,None] - np.arange(2,10)], axis=1)
    tail = np.median(step[candidate[:,None] + np.arange(3)], axis=1)
    base = np.maximum(base,1e-8*fit.depth)
    old = step[candidate-1]/base
    new = np.linalg.norm(fit.points(centers[candidate])-centers[candidate-1],axis=1)
    new /= base*dt[candidate-1]
    ratio = tail/base
    # A long gap cannot on its own tell us where the camera should be.
    jump = (old > 7.) & (new < .55*old)
    collapse = ((ratio < .15)|(ratio > 7.)) & (dt[candidate-1]>1) & (new <= old+.5)
    reliable = ((jump|collapse) & (new <= 4.) & (dt[candidate-1] <= 12)
                & (fit.scale*ratio > .2) & (fit.scale*ratio < 5.))
    if not reliable.any():
        return None
    best = np.argmax(np.where(reliable,old-new,-np.inf))
    k = int(candidate[best])
    angle0 = _angle(C[k-1,:9],C[k,:9])
    angle1 = _angle(C[k-1,:9],fit.pose(C[k])[:9])
    if angle1 > min(60., max(18.,angle0+3.)):
        return None
    return k,float(old[best]),float(new[best])


def _seam_errors(s, frames, ids, shared, poses):
    """Observe cross-boundary tracks without touching their 3-D positions."""
    rows, cols = np.nonzero(shared[ids])  # final lookup entry is the -1 sentinel
    points = ids[rows,cols]
    cameras = poses[rows]
    v = np.einsum('nij,nj->ni', cameras[:,:9].reshape(-1,3,3),s.xyz[points])+cameras[:,9:]
    z = v[:,2]
    ray = v[:,:2]/np.where(z>0,z,1.)[:,None]
    xy = s.K[1:3] + ray*(s.K[0]*(1+s.K[3]*np.sum(ray*ray,axis=1,keepdims=True)))
    e = np.linalg.norm(xy-s.xy[frames[rows],cols],axis=1)
    return points,np.where((z>0)&np.isfinite(e),e,np.inf)


def propose_suffix(s, first, fit, previous):
    """Return a guarded local-to-history correction, or None without mutation.

    first is a suspected break's frame ID or None for a motion-based search.
    Caller must supply fits from two nearby, distinct observations of the same
    historical region. Append the current *local* pose and associations before
    calling. Reject on any unresolved BA or reliable cross-boundary anchors.
    """
    if fit is None or not fit.consistent(previous) or _busy(s):
        return None
    if np.linalg.norm(fit.points(previous.anchor)-fit.points(fit.anchor)) < .001*fit.depth:
        return None
    if (abs(np.log(fit.scale)) < .3 and _angle(fit.R,np.eye(3)) < 8.
            and np.linalg.norm(fit.points(fit.anchor)-fit.anchor) < .12*fit.depth):
        return None
    frames = np.asarray(s.reg, dtype=np.int32)
    if not len(frames) or not np.isfinite(s.C[frames]).all():
        return None
    if np.linalg.norm(_center(s.C[frames[-1]])-fit.anchor)*fit.scale > .015*fit.depth:
        return None
    cut = _find_cut(s, frames, first, fit)
    if not cut:
        return None
    k, before, after = cut
    head, tail = frames[:k],frames[k:]
    left,right = s.ids[head],s.ids[tail]
    counts0 = np.bincount(left[left>=0],minlength=s.nx)
    counts1 = np.bincount(right[right>=0],minlength=s.nx)
    if len(counts0)!=s.nx or len(counts1)!=s.nx:
        return None
    owned = (counts0==0) & (counts1>0)
    shared = (counts0>0) & (counts1>0)
    # Even weak constraints from many common features call for joint BA.
    common = int(shared.sum())
    if common > 64:
        return None
    for match in (fit, previous):
        i, j = match.local_ids,match.history_ids
        if max(i.max(),j.max()) >= s.nx:
            return None
        # Revalidate both proposals against today's map. Each association
        # needs at least two observations in its own part of the trajectory.
        ok = owned[i] & (counts1[i]>=2) & (counts0[j]>=2) & (counts1[j]==0)
        err = np.linalg.norm(fit.points(s.xyz[i])-s.xyz[j],axis=1)
        if np.count_nonzero(ok & (err < .04*match.depth)) < max(12,.7*len(i)):
            return None
    C = s.C[tail]
    new = fit.pose(C)
    if common:
        lookup = np.r_[shared,False]
        p,e0 = _seam_errors(s,head,left,lookup,s.C[head])
        q,e1 = _seam_errors(s,tail,right,lookup,C)
        if len(np.intersect1d(p[e0<=4],q[e1<=4]))>=3:
            return None
        _,e2 = _seam_errors(s,tail,right,lookup,new)
        # No degradation of reliable observations. Clip gross errors only.
        if (np.any((e1<=4)&(e2>np.minimum(4,e1+.5))) or
                np.sum(np.minimum(e2,12.)**2)>np.sum(np.minimum(e1,12.)**2)+1e-8):
            return None
    index = np.flatnonzero(owned)
    X = s.xyz[index]
    moved = fit.points(X)
    if not np.isfinite(new).all() or not np.isfinite(moved).all():
        return None
    return SuffixCorrection(id(s),(s.revision,s.nx,len(frames)),tail,index,C,X,new,moved,
                            common,before,after)
