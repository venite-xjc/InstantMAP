"""Interactive, camera-space visualizations of the native plane renderer."""


def depth_limits(z, valid):
    """Estimate the 2nd and 98th percentiles across the current visible surface."""
    import torch

    # Sample by rank among valid pixels so a tiny object against a large
    # background still fills the palette. Keep the sort bounded on the GPU.
    counts = valid.flatten().cumsum(0, dtype=torch.int32)
    size = min(32749, z.numel())  # Avoid strides aligned with common image widths.
    ranks = (torch.arange(size, device=z.device) + .5) * (counts[-1] / size)
    indices = torch.searchsorted(counts, ranks.ceil().int())
    values = z.flatten().index_select(0, indices).sort().values
    trim = size // 50
    bounds = torch.stack((values[trim], values[-1-trim]))
    return torch.where(counts[-1] > 0, bounds, 0.)


class PlanePreview:
    """Convert composited normals or camera Z to planar RGB8 on the render device."""
    def __init__(self):
        self._palette = None

    def draw(self, state, camera, scene, channel, meta):
        import torch

        if channel not in ('depth', 'normal'):
            raise ValueError('Expected a depth or normal channel')
        _, buffer = state.render_planes(camera)
        h, w = meta['height'], meta['width']
        pixels = h*w
        if buffer.numel() != 6*pixels:
            raise RuntimeError('Incompatible InstantPGSR plane buffer')
        alpha, z = buffer[4*pixels:].view(2, h, w)
        valid = torch.isfinite(z) & (z > 0) & torch.isfinite(alpha) & (alpha >= .5)
        if channel == 'normal':
            # The first three channels of ND are alpha-weighted, in camera space.
            n = buffer[:4*pixels].view(h, w, 4)[..., :3]
            length = torch.linalg.vector_norm(n, dim=-1)
            valid &= torch.isfinite(length) & (length > 1e-6)
            rgb = ((n / length.clamp_min(1e-6)[..., None] + 1)*127.5).clamp_(0, 255).byte()
        else:
            if self._palette is None:
                import cv2
                import numpy as np
                lut = cv2.applyColorMap(np.arange(256, dtype=np.uint8), cv2.COLORMAP_TURBO)
                self._palette = torch.as_tensor(lut.reshape(256, 3)[:, ::-1].copy(), device=z.device)
            bounds = depth_limits(z, valid)
            # Log Z preserves detail at both ends of the range. Center a flat
            # surface in the palette instead of stretching numerical noise.
            near, far = bounds.clamp_min(1e-30).log().unbind()
            span = (far - near).clamp_min(1e-4)
            index = 127.5 + ((near + far) * .5 - z.log()) * (255 / span)
            rgb = self._palette[index.nan_to_num_(nan=0.).clamp_(0, 255).long()]
            limits = bounds.tolist()
            meta['depth_range'] = limits if limits[0] > 0 else None
        rgb.masked_fill_(~valid[..., None], 0)
        return rgb.permute(2, 0, 1).contiguous()
