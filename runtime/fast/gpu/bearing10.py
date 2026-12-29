"""Optional translation seed from a well-supported common tangent plane.

All evidence comes from rotations and verified feature correspondences.
The plane is only used to initialize camera centers. BA remains unconstrained.
"""
import numpy as np


def _basis(R, K):
    # A world direction seen at a consistent camera-relative direction is
    # the leading right singular vector of the mean world-to-camera rotation.
    # Reject an unobservable normal, a wide range of tilts or a horizon
    # passing through many images before touching any match data.
    u, s, vt = np.linalg.svd(R.mean(axis=0))
    if s[0] < .98 or s[0] - s[1] < .05:
        return None
    sign = 1. if u[2, 0] >= 0 else -1.
    normal = sign * vt[0]
    axis = R @ normal
    lower = axis[:, 2] - np.abs(axis[:, :2]) @ (K[1:3] / K[0])
    cosine = axis @ (sign * u[:, 0])
    if (np.percentile(lower, 10) < .035 or
            np.percentile(cosine, 10) < np.cos(np.deg2rad(12.))):
        return None
    return np.column_stack((vt[1], vt[2], normal))


def _shifts(R, K, coords, edges, stride):
    # Take the same number of evenly spaced matches on every edge so a
    # single heavily textured region cannot dominate a camera pair.
    bins = 15
    sample = (edges.offsets[:-1, None] +
              edges.lengths[:, None] * (2 * np.arange(bins) + 1) // (2 * bins))
    matches = edges.matches[sample]
    f, cx, cy, radial = K

    def project(side):
        ids = edges.pairs[:, side]
        pixels = coords[ids[:, None] * stride + matches[:, :, side].astype(np.int32)]
        xy = (pixels - (cx, cy)) / f
        if radial:
            distorted = xy
            for _ in range(3):
                xy = distorted / np.maximum(.2, 1 + radial * (xy * xy).sum(2, keepdims=True))
        rot = R[ids]
        rays = xy @ rot[:, :2] + rot[:, 2:3]
        z = rays[:, :, 2]
        return rays[:, :, :2] / np.maximum(.08, z[:, :, None]), z > .08

    a, va = project(0)
    b, vb = project(1)
    # A match has C_i + a = C_j + b for a plane one unit away.
    delta = a - b
    shift = np.median(delta, axis=1)
    error = np.linalg.norm(delta - shift[:, None], axis=2)
    base = np.linalg.norm(shift, axis=1)
    tol = .035 + .14 * base
    inliers = va & vb & (error < tol[:, None])
    votes = inliers.mean(axis=1)
    mad = np.median(error, axis=1)
    # Give some weight to links between distinct orientations even when
    # the scene relief gives them higher scatter than near-duplicates.
    support = np.sqrt(edges.lengths)
    weight = support * votes**2 / (1. + (mad / (.035 + .05 * base))**2)
    return shift, weight, votes, base


def _solve(i, j, delta, weight, n, prior=None):
    from scipy.sparse import coo_matrix
    from scipy.sparse.csgraph import connected_components
    from scipy.sparse.linalg import spsolve

    # One translation gauge, two right hand sides. The graph structure and
    # camera translations have no sequence-order assumptions.
    orig = len(i)
    if prior is not None:
        first, displacement, strength = prior
        i = np.r_[i,first]
        j = np.r_[j,first+1]
        delta = np.vstack((delta,displacement))
        weight = np.r_[weight,np.full(len(first),strength)]
    row = np.arange(len(i))
    incidence = coo_matrix((np.tile([-1., 1.], len(i)),
                            (np.repeat(row, 2), np.column_stack((i, j)).ravel())),
                           shape=(len(i), n)).tocsr()
    graph = coo_matrix((weight, (i, j)), shape=(n, n)).tocsr()
    if connected_components(graph, directed=False, return_labels=False) != 1:
        return None
    incidence = incidence[:, 1:]
    w = weight
    for cutoff in (.30, .14, .07, .035):
        weighted = incidence.multiply(w[:, None]).T.tocsr()
        v = spsolve(weighted @ incidence, weighted @ delta, permc_spec="MMD_AT_PLUS_A")
        residual = np.linalg.norm(incidence @ v - delta, axis=1)
        w = weight / (1. + (residual / cutoff)**2)
        if prior is not None:
            # Huber loss on the motion prior. A restart or a real change
            # in velocity must not hold two disconnected paths together.
            limit=np.maximum(cutoff,np.linalg.norm(displacement,axis=1)*.75)
            w[orig:] = weight[orig:]*np.minimum(1.,limit/np.maximum(residual[orig:],1.e-9))
    return np.vstack((np.zeros((1, 2)), v))


def initialize(R, K, coords, edges, args):
    """Return unconstrained BA seed [R|t] as (N,12), or None on weak evidence."""
    basis = _basis(R, K)
    if basis is None:
        return None
    shift, weight, votes, base = _shifts(R @ basis, K, coords, edges, args.features)
    i, j = edges.pairs.T
    good = (votes >= .53) & np.isfinite(weight) & (weight > 0.)
    degree = np.bincount(np.r_[i[good], j[good]], minlength=len(R))
    if good.mean() < .5 or np.mean(degree >= 2) < .95:
        print("Plane seed insufficient support", round(good.mean(), 3), flush=True)
        return None
    usable = (votes > 0) & np.isfinite(weight) & (weight > 0.)
    import motion10
    prior=motion10.motion(R@basis,i,j,shift,weight,votes)
    plane = _solve(i[usable], j[usable], shift[usable], weight[usable], len(R),prior)
    if plane is None or not np.isfinite(plane).all():
        return None
    error = np.linalg.norm(plane[j] - plane[i] - shift, axis=1)
    consistent = good & (error < .055 + .16 * base)
    reliable = np.bincount(np.r_[i[consistent], j[consistent]], minlength=len(R))
    fraction = np.sum(edges.lengths[consistent]) / np.sum(edges.lengths)
    print("Plane seed support", round(good.mean(), 3), "agreement", round(fraction, 3),
          "links", np.percentile(reliable, [0, 5, 50]), flush=True)
    if fraction < .65 or np.mean(reliable >= 2) < .93:
        return None
    plane -= plane.mean(axis=0)
    if np.linalg.norm(plane, axis=1).mean() < .03:
        return None
    centers = plane @ basis[:, :2].T
    trans = -np.einsum('nij,nj->ni', R, centers)
    return np.ascontiguousarray(np.column_stack((R.reshape(-1, 9), trans)), np.float64)
