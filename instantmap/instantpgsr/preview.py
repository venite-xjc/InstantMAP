"""Interactive, camera-space visualizations of the native plane renderer."""
import math


def depth_limits(scene, frame):
    """Fix the palette to the reference camera so orbiting does not change colors."""
    import numpy as np

    sink = scene.sink
    xyz = getattr(scene, 'prev_xyz', None)
    if xyz is not None and len(xyz):
        pose = sink._last[sink._slots[frame]]
        points = xyz[::max(1, (len(xyz)+16383)//16384)]
        camera = points @ pose[:, :3].T + pose[:, 3]
        z = camera[:, 2]
        visible = (np.isfinite(camera).all(axis=1) & (z > 1e-6)
                   & (abs(camera[:, 0]) <= z*(.5*sink.width/sink.focal))
                   & (abs(camera[:, 1]) <= z*(.5*sink.height/sink.focal)))
        if visible.sum() >= 8:
            near, far = np.percentile(z[visible], [5, 95])*sink.world_scale
            if math.isfinite(far) and 1e-6 < near <= far:
                # Flat scenes need finite contrast around a single depth.
                if far < near*1.1:
                    near, far = .85*near, 1.15*far
                return float(near), float(far)
    extent = float(scene.extent)
    if not math.isfinite(extent) or extent <= 0:
        raise ValueError('Invalid scene extent for depth display')
    return max(1e-6, .15*extent), max(1e-5, 5.*extent)


class PlanePreview:
    """Convert composited normals or camera Z to planar RGB8 on the render device."""
    def __init__(self):
        self._palette = self._frame = self._limits = None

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
            if self._frame != meta['frame']:
                self._limits = depth_limits(scene, meta['frame'])
                self._frame = meta['frame']
            near, far = self._limits
            meta['depth_range'] = [near, far]
            # Inverse Z puts nearby detail at the warm end of the palette.
            index = (z.reciprocal() - 1/far) * (255/(1/near - 1/far))
            rgb = self._palette[index.nan_to_num_(nan=0.).clamp_(0, 255).long()]
        rgb.masked_fill_(~valid[..., None], 0)
        return rgb.permute(2, 0, 1).contiguous()
