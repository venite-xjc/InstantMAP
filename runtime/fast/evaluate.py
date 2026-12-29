"""Compare two COLMAP sparse models after reconstruction, by image filename."""
from argparse import ArgumentParser
import csv
import json
from pathlib import Path
import struct
import sys

import numpy as np


def poses(path):
    """Read camera centers, rotations and observation counts from images.bin."""
    # Reference tracks can contain invalid point IDs. We only use image records.
    import pycolmap as pc

    buf = path if isinstance(path, bytes) else (Path(path) / "images.bin").read_bytes()
    images = {}
    offset = 8
    for _ in range(struct.unpack_from("<Q", buf)[0]):
        row = struct.unpack_from("<i7di", buf, offset)
        rotation = pc.Rotation3d(np.array([*row[2:5], row[1]])).matrix()
        end = buf.index(b"\0", offset + 64)
        name = buf[offset + 64:end].decode()
        if name in images:
            raise ValueError(f"Duplicate image name: {name}")
        count = struct.unpack_from("<Q", buf, end + 1)[0]
        offset = end + 9
        ids = np.frombuffer(buf, dtype="<i8", count=count * 3, offset=offset)[2::3]
        images[name] = (-rotation.T @ row[5:8], rotation, np.count_nonzero(ids != -1))
        offset += count * 24
    if offset != len(buf):
        raise ValueError("Unexpected trailing bytes in images.bin")
    return images


def reference_poses(root):
    """Accept a scene root or the directory containing images.bin."""
    root = Path(root)
    for folder in (root / "sparse" / "0", root):
        if (folder / "images.bin").is_file():
            return poses(folder)
    return None


def pose_auc5(reference, estimate):
    """Relative camera AUC in percent, with unregistered ordered pairs scoring zero."""
    if not estimate.keys() <= reference.keys() or len(reference) < 2:
        raise ValueError('Expected matching filenames and at least two reference cameras')
    keys = sorted(estimate)
    if len(keys) < 2:
        return 0.0

    def unpack(cameras):
        centers = np.stack([cameras[k][0] for k in keys]).astype(float)
        rotations = np.stack([cameras[k][1] for k in keys]).astype(float)
        transposed = rotations.transpose(0, 2, 1)
        if not np.allclose(rotations @ transposed, np.eye(3), atol=1e-3):
            raise ValueError('Expected orthonormal camera rotations')
        return centers, rotations, transposed

    def relatives(data, i, j):
        centers, rotations, transposed = data
        delta = centers[i] - centers[j]
        delta /= np.maximum(np.linalg.norm(delta, axis=1, keepdims=True), 1e-14)
        return rotations[i] @ transposed[j], np.einsum('nij,nj->ni', rotations[j], delta)

    pred, ref = unpack(estimate), unpack(reference)
    score = 0.0
    # Bound scratch memory even for thousands of cameras.
    n = len(keys)
    for start in range(0, n * n, 65536):
        i, j = np.divmod(np.arange(start, min(start + 65536, n*n)), n)
        keep = i != j
        i, j = i[keep], j[keep]
        R, t = relatives(pred, i, j)
        S, u = relatives(ref, i, j)
        cos_r = ((R*S).sum(axis=(1, 2)) - 1) / 2
        cos_t = (t*u).sum(axis=1)
        error = np.degrees(np.arccos(np.clip(np.minimum(cos_r, cos_t), -1, 1)))
        score += np.maximum(0, 1-error/5).sum()
    return 100 * score / (len(reference) * (len(reference)-1))


def compare(estimated, reference, verbose=False):
    """Align common cameras by a similarity, then report percentages and degrees."""
    names = sorted(estimated.keys() & reference.keys())
    if len(names) < 3:
        raise ValueError("Need at least three matching camera names")

    def stack(d):
        c, r, n = zip(*(d[k] for k in names))
        return np.stack(c).astype(float), np.stack(r), np.array(n)

    x, rx, num = stack(estimated)
    y, ry, _ = stack(reference)
    x -= x.mean(0)
    y -= y.mean(0)
    if not np.any(x) or not np.any(y):
        raise ValueError("Camera centers must span a nonzero baseline")
    u, sv, vt = np.linalg.svd(y.T @ x)
    d = np.array([1, 1, np.sign(np.linalg.det(u @ vt))])
    r = (u * d) @ vt
    scale = sv @ d / np.sum(x * x)
    pos = 100 * np.linalg.norm(scale * x @ r.T - y, axis=1) / np.sqrt(np.sum(y*y) / len(y))
    ang = np.rad2deg(np.arccos(np.clip((np.sum((rx @ r.T)*ry, axis=(1, 2))-1)/2, -1, 1)))
    if verbose:
        print("missing", sorted(reference.keys() - estimated.keys()), file=sys.stderr)
        for i in np.argsort(ang)[-5:]:
            print(names[i], int(num[i]), round(ang[i], 3), round(pos[i], 3), file=sys.stderr)
    return dict(auc5=pose_auc5(reference, estimated), min_obs=int(num.min()), rot50=np.median(ang), rot95=np.percentile(ang, 95),
                rot_max=ang.max(), center50=np.median(pos), center95=np.percentile(pos, 95),
                center_max=pos.max(), center_rmse=np.sqrt(np.mean(pos**2)))


def main():
    parser = ArgumentParser(description=__doc__)
    parser.add_argument("estimate", type=Path, help="Result directory or sparse/0")
    parser.add_argument("reference", type=Path, help="Reference scene directory or sparse/0")
    parser.add_argument("--csv", type=Path, help="Also write a new one-row CSV")
    parser.add_argument("--verbose", action="store_true", help="List missing and worst cameras on stderr")
    args = parser.parse_args()
    try:
        pred = reference_poses(args.estimate)
        ref = reference_poses(args.reference)
        if not pred or not ref:
            parser.error("Both models need a nonempty images.bin in the given folder or its sparse/0")
        if not pred.keys() <= ref.keys():
            parser.error("The estimate contains filenames absent from the reference")
        result = dict(registered=len(pred), inputs=len(ref), **compare(pred, ref, args.verbose))
        print(json.dumps(result, allow_nan=False, default=float))
        if args.csv:
            with args.csv.open("x", newline="", encoding="utf8") as file:
                writer = csv.DictWriter(file, fieldnames=list(result))
                writer.writeheader()
                writer.writerow(result)
    except (OSError, ValueError, struct.error) as exc:
        parser.error(str(exc))


if __name__ == "__main__":
    main()
