"""Estimate a depth for one clicked pixel from the current Gaussian model."""
import math

import torch


_CHUNK = 131072
_PIXEL_VAR = .1
_MIN_ALPHA = 1. / 256


def _hits(params, part, camera, center, ray, focal, limits):
    # First bound the projected ellipse by a circle. Only nearby candidates
    # need full anisotropic projection. Read the live tensors without edits.
    xyz = (params.xyz[part].float() - center) @ camera.T
    z = xyz[:, 2]
    fz = focal / z.clamp_min(.2)
    xy = xyz[:, :2] / z[:, None].clamp_min(.2)
    offset = (xy - ray[:2]) * focal
    # Match the rasterizer's bounded covariance Jacobian. A splat outside
    # the field of view near the camera otherwise covers the whole screen.
    # Its *mean* (the offset above) must remain unclamped.
    jac = xy.clamp(min=-limits, max=limits)
    scales = params.scaling[part].float().exp()
    variance = (fz * scales.amax(dim=1)).square() * (1 + jac.square().sum(1))
    alpha = params.opacity[part].reshape(-1).float().sigmoid()
    near = (z > .2) & (alpha >= _MIN_ALPHA) & (
        offset.square().sum(1) <= 12 * (variance + _PIXEL_VAR))
    idx = near.nonzero().flatten()
    if not idx.numel():
        return None

    # Rows of the pinhole Jacobian in the Gaussian's principal-axis frame.
    # Apply inverse unit quaternion (w,xyz) to each world-space gradient.
    q = torch.nn.functional.normalize(params.rotation[part][idx].float(), dim=1)
    w, v = q[:, :1], q[:, 1:]
    sigma = scales[idx] * fz[idx, None]

    def axis(k):
        grad = camera[k] - jac[idx, k, None] * camera[2]
        return (grad + 2 * torch.linalg.cross(v, torch.linalg.cross(v, grad) - w * grad)) * sigma

    u, t = axis(0), axis(1)
    # Stable 2x2 inverse quadratic form, even for long thin splats.
    trace = (u.square() + t.square()).sum(1)
    raw = torch.linalg.cross(u, t).square().sum(1)
    det = raw + _PIXEL_VAR * (trace + _PIXEL_VAR)
    dx, dy = offset[idx].unbind(1)
    num = (dx[:, None] * t - dy[:, None] * u).square().sum(1)
    num = num + _PIXEL_VAR * (dx.square() + dy.square())
    opacity = alpha[idx]
    a = opacity * (raw.clamp_min(1e-6) / det).sqrt() * torch.exp(-.5 * num / det)
    # Reduce leverage of broad, translucent foreground haze. Opaque large
    # surfaces remain pickable even for close-up views.
    weight = (focal * .10 / trace.sqrt().clamp_min(1.)).clamp(max=1.)
    a = a * torch.where(opacity < .5, weight, 1.)
    good = (a >= _MIN_ALPHA) & torch.isfinite(z[idx]) & (q.square().sum(1) > .9)
    return torch.stack((z[idx], a.clamp(max=1.-_MIN_ALPHA)), dim=1)[good]


@torch.no_grad()
def pick_depth(params, R, center, ray, focal, half_fov=(1.,1.)):
    """Return the front-to-back weighted median camera Z, or None on a miss.

    R maps world to camera. Center and Gaussian XYZ must share world units.
    Ray uses right/down/forward camera coordinates (x, y, 1). Focal is in
    rendered pixels. This samples only the requested ray at click time.
    """
    focal = float(focal)
    if not math.isfinite(focal) or focal <= 0:
        raise ValueError('Invalid pick focal length')
    camera, center, ray = (torch.as_tensor(a, device=params.xyz.device, dtype=torch.float32)
                           for a in (R, center, ray))
    limits = 1.3 * camera.new_tensor(half_fov)
    hits = []
    for start in range(0, len(params.xyz), _CHUNK):
        chunk = _hits(params, slice(start, start + _CHUNK), camera, center, ray, focal, limits)
        if chunk is not None and chunk.numel():
            hits.append(chunk)
    if not hits:
        return None
    depth, a = torch.cat(hits).unbind(1)
    depth, order = depth.sort()
    # Cumulative composited opacity equals the integral of contribution
    # weights. Pick an actual layer, avoiding an average in empty space.
    cumulative = 1 - torch.cumprod(1 - a[order], 0)
    mid = torch.searchsorted(cumulative, .5 * cumulative[-1])
    return float(depth[mid]) if float(cumulative[-1]) >= .2 else None
