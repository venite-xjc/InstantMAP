"""Phone-only checks on the sparse model before training and after joint BA."""
import numpy as np


class SfmFailure(RuntimeError):
    """An unusable solve, optionally identifying cameras worth excluding on retry."""

    def __init__(self, reason, excluded=()):
        self.reason = 'SfM 重建失败。' + reason
        self.excluded = frozenset(excluded)
        super().__init__('SFM_FAILED: ' + self.reason)


def check_cameras(model):
    """The native model owns one unique track observation per nonnegative ID."""
    poses = model.w2c
    if (len(model.names) < 3 or not len(model.xyz) or not np.isfinite(model.xyz).all()
            or not np.isfinite(model.intrinsics).all() or model.intrinsics[0] <= 0):
        raise SfmFailure('场景几何或标定不稳定，请保持同一倍率并缓慢横移拍摄。')
    # Reject only physically invalid poses and cameras with too little
    # support for a redundant 6-DoF fit. Low but usable support is a hint.
    valid = np.isfinite(poses).all(axis=(1, 2))
    rot = poses[valid, :, :3]
    valid[valid] = ((np.linalg.det(rot) > 0)
                    & (np.abs(rot @ rot.transpose(0, 2, 1) - np.eye(3)).max(axis=(1, 2)) < 1.e-3))
    counts = getattr(model, 'counts', None)
    if counts is None:
        counts = np.count_nonzero(model.ids >= 0, axis=1)
    valid &= counts >= 6
    if not valid.all():
        raise SfmFailure('部分机位无法可靠定位，请从已有纹理的区域开始补拍。',
                         [name for name, keep in zip(model.names, valid) if not keep])
    return counts


def review(model, frames):
    """Score final cameras in original image pixels and return original frame IDs."""
    counts = check_cameras(model)
    # Texture content varies from scene to scene. Cap the relative threshold
    # so a textured part of the scan cannot make every other view look weak.
    low = np.clip(.2 * np.median(counts), 24, 96)
    f, cx, cy, k = model.intrinsics
    weak, rejected = [], []
    for i, name in enumerate(model.names):
        n = int(counts[i])
        row = dict(frame=frames[name], points=n)
        reason = 'support' if n < low else None
        if hasattr(model, 'xy'):
            # Compute per-camera residuals, not the point error averaged over
            # all of its observers. Keep scratch bounded to one camera.
            idx = np.flatnonzero(model.ids[i] >= 0)
            q = model.xyz[model.ids[i, idx]] @ model.w2c[i, :, :3].T + model.w2c[i, :, 3]
            front = q[:, 2] > 0
            uv = q[front, :2] / q[front, 2:]
            pred = uv * (f * (1 + k * (uv * uv).sum(1, keepdims=True))) + [cx, cy]
            residual = np.linalg.norm(pred - model.xy[i][idx[front]], axis=1)
            residual = residual[np.isfinite(residual)]
            # Triangulation accepts up to 3 px. Allow one extra pixel after
            # the fixed-intrinsics refinement. Retry gross outliers only.
            inliers = int(np.count_nonzero(residual <= 4.))
            if inliers < 6 or inliers < n * .25:
                rejected.append(name)
                continue
            med = float(np.median(residual))
            row.update(inliers=inliers, reproj_px=round(med, 3))
            if med > 1.5 or inliers < .75 * n:
                reason = 'error'
        if reason:
            weak.append(dict(row, reason=reason))
    if rejected:
        raise SfmFailure('部分视角的重投影偏差过大，请回到有重叠的位置补拍。', rejected)
    return dict(rejected_ids=sorted(set(frames.values()) - {frames[name] for name in model.names}),
                weak_views=weak)
