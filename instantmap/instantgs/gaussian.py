"""Interoperable Graphdeco Gaussian PLY and camera metadata."""
import json
from pathlib import Path
import numpy as np


def write_json(path, data):
    with Path(path).open('x', encoding='utf-8') as file:
        json.dump(data, file, ensure_ascii=False, allow_nan=False, indent=2)
        file.write('\n')


def camera_table(names, views, width, height, focal):
    """3DGS uses centered rectified pinhole intrinsics and camera-to-world."""
    result = []
    for i, (name, view) in enumerate(zip(names, views, strict=True)):
        rotation = view[:, :3].T
        result.append(dict(id=i, img_name=Path(name).stem, width=int(width), height=int(height),
                           position=(-rotation @ view[:, 3]).tolist(), rotation=rotation.tolist(),
                           fx=float(focal), fy=float(focal)))
    return result


def standard_ply(g, path):
    """Decode SH3 and serialize the 62 little-endian float32 properties."""
    import torch
    p = g.gaussian_parameters
    n = len(p.xyz)
    rest = g.get_features_rest
    if rest.shape == (n, 15, 3):
        rest = rest.transpose(1, 2)
    if rest.shape != (n, 3, 15) or not n:
        raise ValueError('Expected a populated SH3 Gaussian model')
    xyz, dc, sh, opacity, scaling, rotation = g.construct_list_of_attributes()
    names = xyz + ['nx', 'ny', 'nz'] + dc + sh + opacity + scaling + rotation
    if len(names) != 62:
        raise ValueError('Invalid 3DGS vertex attributes')
    header = ['ply', 'format binary_little_endian 1.0', f'element vertex {n}']
    header += ['property float '+name for name in names]
    header.append('end_header')
    with path.open('xb') as handle:
        handle.write(('\n'.join(header)+'\n').encode('ascii'))
        # Raw logits and log-scales are required, not sigmoid/exp activations.
        for first in range(0, n, 65536):
            sl = slice(first, first+65536)
            values = torch.cat((p.xyz[sl], torch.zeros_like(p.xyz[sl]), p.dc[sl].reshape(-1, 3),
                                rest[sl].reshape(-1, 45), p.opacity[sl].reshape(-1, 1),
                                p.scaling[sl].reshape(-1, 3), p.rotation[sl].reshape(-1, 4)), dim=1)
            records = values.detach().contiguous().cpu().numpy().astype('<f4', copy=False)
            if not np.isfinite(records).all():
                raise ValueError('Non-finite Gaussian attributes')
            handle.write(records)


def save_standard(g, out, cameras, steps):
    cloud = Path(out)/'point_cloud'/f'iteration_{steps}'/'point_cloud.ply'
    cloud.parent.mkdir(parents=True, exist_ok=True)
    standard_ply(g, cloud)
    write_json(Path(out)/'cameras.json', cameras)
    return cloud


def export_gaussians(run, out):
    """Convert an existing private streaming run without retraining.

    Accepts a directory containing trajectory.npz and gs/onlinegs.{json,ply}.
    The supplied output directory may already contain a sparse model.
    """
    import torch
    from scene import GaussianModel
    run = Path(run)
    metadata = json.loads((run/'gs/onlinegs.json').read_text())
    info = json.loads((run/'run.json').read_text())
    scale = float(info.get('gssink', {}).get('world_scale', 1.0))
    with np.load(run/'trajectory.npz', allow_pickle=False) as archive:
        poses = archive['final']
        valid = np.isfinite(poses).all(axis=(1, 2))
        if 'registered' in archive:
            valid &= archive['registered'].astype(bool)
        keys = archive['frame_ids'] if 'frame_ids' in archive else np.arange(len(poses))
        names = archive['names'] if 'names' in archive else np.array([f'{k:08d}.jpg' for k in keys])
        poses = poses[valid]
        poses[:, :, 3] *= scale
        names = names[valid]
    cameras = camera_table(names, poses, metadata['width'], metadata['height'], metadata['focal'])
    with torch.no_grad():
        g = GaussianModel()
        g.load_ply(str(run/'gs/onlinegs.ply'))
        if len(g.get_xyz) != metadata['gaussians'] or not len(poses):
            raise ValueError('Incomplete archived reconstruction')
        return save_standard(g, out, cameras, int(metadata['steps']))
