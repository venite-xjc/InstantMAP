"""COLMAP binary I/O for in-memory SIMPLE_RADIAL sparse reconstructions.

The output tracks address compact, zero-based per-image observation slots.
Image, camera and landmark IDs start at one. No pycolmap or GPU is needed.
"""
from pathlib import Path
from struct import pack

import numpy as np


def _quaternions(rotations):
    """R(world to camera) -> Hamilton [w,x,y,z], including half turns."""
    a, b, c, d, e, f, g, h, i = np.moveaxis(rotations.reshape(-1, 9), 0, 1)
    # 4*q*q.T is symmetric. Choose the best-conditioned row for each camera.
    Q = np.array([[1+a+e+i, h-f, c-g, d-b],
                  [h-f, 1+a-e-i, b+d, c+g],
                  [c-g, b+d, 1-a+e-i, f+h],
                  [d-b, c+g, f+h, 1-a-e+i]]).transpose(2, 0, 1)
    row = np.argmax(Q.diagonal(axis1=1, axis2=2), axis=1)
    q = Q[np.arange(len(Q)), row]
    q /= np.linalg.norm(q, axis=1, keepdims=True)
    q[q[:, 0] < 0] *= -1
    return q


_OBS = np.dtype([('uv', '<f8', 2), ('pid', '<u8')])
_POINT = np.dtype([('pid', '<u8'), ('xyz', '<f8', 3), ('rgb', 'u1', 3),
                   ('error', '<f8'), ('length', '<u8')])


def _write_images(file, model, camera_rows):
    n = len(model.names)
    q = _quaternions(model.w2c[:, :, :3])
    file.write(pack('<Q', n))
    for i, (name, uv, ids) in enumerate(zip(model.names, model.xy, model.ids)):
        if not name or '\x00' in name or Path(name).name != name:
            raise ValueError('Expected an image filename')
        feat = np.flatnonzero(ids >= 0)
        if not len(feat) or feat[-1] >= len(uv):
            raise ValueError(f'Invalid observations for {name}')
        pixels = uv[feat]
        if not np.isfinite(pixels).all():
            raise ValueError('Non-finite feature location')
        obs = np.empty(len(feat), dtype=_OBS)
        obs['uv'] = pixels
        obs['pid'] = ids[feat]+1
        file.write(pack('<i7di', i+1, *q[i], *model.w2c[i, :, 3], 1))
        file.write(name.encode('utf-8')+b'\0')
        file.write(pack('<Q', len(obs)))
        file.write(obs)
        camera_rows[i+1] = camera_rows[i]+len(obs)


def _write_points(file, model, offsets):
    count = len(model.xyz)
    row, col = np.nonzero(model.ids >= 0)
    pid = model.ids[row, col]
    lengths = np.bincount(pid, minlength=count)
    if (len(lengths) != count or len(pid) != offsets[-1] or np.any(lengths < 2)
            or not np.array_equal(lengths, model.track_lengths)):
        raise ValueError('Invalid point tracks')
    reverse = np.argsort(pid, kind='stable')
    tracks = np.column_stack((row+1, np.arange(len(row))-offsets[row]))[reverse].astype('<u4')
    sorted_ids = pid[reverse]
    if np.any((tracks[1:, 0] == tracks[:-1, 0]) & (sorted_ids[1:] == sorted_ids[:-1])):
        raise ValueError('A track cannot observe the same image twice')
    starts = np.r_[0, np.cumsum(lengths)]
    file.write(pack('<Q', count))
    # Interleave variable-length records in blocks. Bound the temporary index
    # arrays even for reconstructions with millions of track elements.
    h = _POINT.itemsize
    for start in range(0, count, 8192):
        end = min(count, start+8192)
        lo, hi = starts[start], starts[end]
        points = np.empty(end-start, dtype=_POINT)
        points['pid'] = np.arange(start+1, end+1)
        points['xyz'] = model.xyz[start:end]
        points['rgb'] = model.rgb[start:end]
        points['error'] = model.errors[start:end]
        points['length'] = lengths[start:end]
        buf = np.empty(points.nbytes+(hi-lo)*8, dtype='u1')
        hp = np.arange(end-start)*h+(starts[start:end]-lo)*8
        buf[hp[:, None]+np.arange(h)] = points.view('u1').reshape(-1, h)
        for first in range(lo, hi, 65536):
            last = min(hi, first+65536)
            tp = np.arange(first-lo, last-lo)*8+(sorted_ids[first:last]-start+1)*h
            buf[tp[:, None]+np.arange(8)] = tracks[first:last].view('u1').reshape(-1, 8)
        file.write(buf)


def write_colmap(model, directory):
    """Write a sparse model in *directory*, e.g. output/sparse/0.

    The supplied model uses unrectified pixel coordinates and the native
    shared camera [f, cx, cy, k]. Geometry units are preserved.
    """
    destination = Path(directory)
    n, m = len(model.names), len(model.xyz)
    if (not m or not n or len(set(model.names)) != n or model.w2c.shape != (n, 3, 4)
            or min(model.width, model.height) < 1 or model.intrinsics.shape != (4,)
            or model.intrinsics[0] <= 0 or model.xyz.shape != (m, 3)
            or model.rgb.shape != (m, 3) or model.rgb.dtype != np.uint8
            or model.errors.shape != (m,) or len(model.xy) != n or model.ids.ndim != 2
            or len(model.ids) != n or np.any(model.ids >= m) or np.any(model.ids < -1)):
        raise ValueError('Malformed SIMPLE_RADIAL reconstruction')
    for values in (model.w2c, model.xyz, model.errors, model.intrinsics):
        if not np.isfinite(values).all():
            raise ValueError('Non-finite camera, point or error')
    R = model.w2c[:, :, :3]
    if not (np.allclose(R @ R.transpose(0, 2, 1), np.eye(3), atol=1e-5)
            and np.all(np.linalg.det(R) > 0)):
        raise ValueError('Invalid world-to-camera matrix')
    destination.mkdir(exist_ok=True, parents=True)
    paths = [destination / name for name in ('cameras.bin', 'images.bin', 'points3D.bin')]
    if any(path.exists() or path.is_symlink() for path in paths):
        raise FileExistsError('A COLMAP reconstruction already exists in this directory')
    offsets = np.zeros(n+1, np.int64)
    written = []
    try:
        with paths[0].open('xb') as stream:
            written.append(paths[0])
            stream.write(pack('<QiiQQ4d', 1, 1, 2, model.width, model.height, *model.intrinsics))
        with paths[1].open('xb', buffering=2**20) as stream:
            written.append(paths[1])
            _write_images(stream, model, offsets)
        with paths[2].open('xb', buffering=2**20) as stream:
            written.append(paths[2])
            _write_points(stream, model, offsets)
    except BaseException:
        for path in written:
            path.unlink(missing_ok=True)
        raise
    return destination
