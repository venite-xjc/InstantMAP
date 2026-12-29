"""Build the compact workbench example from Mip-NeRF 360 garden/sparse/0."""
import argparse
import struct
from pathlib import Path

import numpy as np


def read_model(folder):
    import pycolmap

    model = pycolmap.Reconstruction(str(folder))
    images = sorted(model.images.values(), key=lambda image: image.name)
    rot = np.stack([im.cam_from_world().rotation.matrix() for im in images])
    ctr = np.stack([im.projection_center() for im in images])
    points = list(model.points3D.values())
    xyz = np.stack([p.xyz for p in points])
    rgb = np.stack([p.color for p in points])
    # Align the table with the average vertical, centered on the camera rays.
    def unit(v):
        return v / np.linalg.norm(v)

    up = unit(-rot[:, 1].mean(axis=0))
    right = unit(np.cross(rot[0, 2], up))
    axes = np.stack([right, up, np.cross(up, right)])
    project = np.eye(3) - rot[:, 2, :, None] * rot[:, 2, None, :]
    mid = np.linalg.solve(project.sum(0), (project @ ctr[:, :, None]).sum(0)).flatten()
    return dict(xyz=((xyz - mid) @ axes.T).astype('f'), rgb=rgb,
                ctr=(ctr - mid) @ axes.T, rot=rot @ axes.T)


def encode(path, xyz, rgb, ctr, rot):
    x, y, z = xyz.T
    radial = np.hypot(x, z)
    # Preserve thin structures, thinning the foreground gravel much more.
    near = (radial < 2.25) & (y > -1.46) & (y < 1.12)
    order = np.lexsort((x, y, z))
    keep = np.where(y < -1.25, .27 * np.clip(2.25 - radial, 0, 1),
                    np.where(radial < 1.34, 1., .045))
    selected = order[near[order] & (np.random.default_rng(360).random(len(order)) < keep[order])]
    coords = np.rint((xyz[selected] + 2.5) * 200).astype(np.uint32)
    values = coords[:, 0] | (coords[:, 1] << 10) | (coords[:, 2] << 20)
    r, g, b = rgb[selected].astype(np.uint16).T
    colors = ((r >> 3) << 11) | ((g >> 2) << 5) | (b >> 3)
    cameras = np.concatenate((ctr, rot.reshape(-1, 9)), axis=1)
    with Path(path).open('wb') as out:
        out.write(struct.pack('<4sII', b'GRD1', len(values), len(cameras)))
        out.write(values.astype('<u4').tobytes())
        out.write(colors.astype('<u2').tobytes())
        out.write(np.rint(cameras * 4096).astype('<i2').tobytes())
    print(f'{len(values)} points, {len(cameras)} cameras, {Path(path).stat().st_size} bytes')


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('model', type=Path)
    parser.add_argument('--output', type=Path, default=Path(__file__).resolve().parents[1] / 'frontend/garden.bin')
    args = parser.parse_args()
    encode(args.output, **read_model(args.model))
