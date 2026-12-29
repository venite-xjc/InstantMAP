"""One InstantGS training job with an SfM scene supplied over standard input.

Run in the InstantGS checkout with its own Python environment and train.py
arguments. Send one np.savez payload on stdin and close the pipe. No sparse
model, PLY cache, or rectified image directory is required.
"""
from argparse import ArgumentParser
from io import BytesIO
import os
from pathlib import Path
import sys
from types import SimpleNamespace

import numpy as np


def receive(stream):
    fields = ('names', 'w2c', 'intrinsics', 'width', 'height', 'xyz', 'rgb')
    with np.load(BytesIO(stream.read()), allow_pickle=False) as packet:
        m = SimpleNamespace(**{key: packet[key] for key in fields})
    if m.names.ndim != 1 or m.names.dtype.kind not in 'US':
        raise ValueError('Expected an array of image names')
    m.names = [v.decode('utf8') if isinstance(v, bytes) else v for v in m.names.tolist()]
    if any(not name or name in ('.', '..') or '/' in name or '\\' in name or '\0' in name
           for name in m.names):
        raise ValueError('Expected one filename per camera')
    m.width, m.height = int(m.width.item()), int(m.height.item())
    n = len(m.names)
    if (n < 3 or len({Path(name).stem for name in m.names}) != n
            or m.w2c.shape != (n, 3, 4) or m.intrinsics.shape != (4,)
            or m.xyz.ndim != 2 or m.xyz.shape[1] != 3 or not len(m.xyz)
            or m.rgb.shape != m.xyz.shape or m.rgb.dtype != np.uint8
            or min(m.width, m.height) < 2 or m.intrinsics[0] <= 0):
        raise ValueError('Invalid camera or point cloud dimensions')
    if not all(np.isfinite(x).all() for x in (m.w2c, m.intrinsics, m.xyz)):
        raise ValueError('Nonfinite SfM model')
    return m


class RectifiedImages:
    """CameraSet.load calls take concurrently. The two remap arrays are read-only."""
    def __init__(self, model, resolution):
        import cv2
        from utils.image_prefetch import image_shape
        cv2.setNumThreads(1)
        self.resolution = resolution
        w, h = self.size = model.width, model.height
        _, oh, ow = image_shape(self.size, resolution)
        self.target = ow, oh
        f, cx, cy, k = map(float, model.intrinsics)
        # The native GS camera assumes a centered pinhole. Pick an output
        # focal length that keeps even the corners inside the source frame.
        mx, my = min(cx, w - cx) - .5, min(cy, h - cy) - .5
        if min(mx, my) <= 0:
            raise ValueError('Principal point outside frame')
        x, y = (w - 1) / 2, (h - 1) / 2
        r2 = (x*x + y*y) / (f*f)
        self.focal = f * max(1., x/mx, y/my) * (1. + max(0., k) * r2)
        if k < 0 and 1. + 3*k*(x*x + y*y)/(self.focal**2) <= 0:
            raise ValueError('Non-monotonic radial mapping')
        # SfM uses (0.5, 0.5) at the top-left pixel, OpenCV uses (0, 0).
        source = np.array([[f, 0, cx-.5], [0, f, cy-.5], [0, 0, 1.]])
        dest = np.array([[self.focal, 0, x], [0, self.focal, y], [0, 0, 1.]])
        self.maps = None
        if k or not np.array_equal(source, dest):
            self.maps = cv2.initUndistortRectifyMap(
                source, np.array([k, 0., 0., 0.]), None, dest, self.size, cv2.CV_16SC2)

    def take(self, path):
        import cv2
        image = cv2.imread(path, cv2.IMREAD_COLOR | cv2.IMREAD_IGNORE_ORIENTATION)
        if image is None or image.shape[1::-1] != self.size:
            raise ValueError(f'Unreadable or mismatched input image {path}')
        if self.maps is not None:
            image = cv2.remap(image, *self.maps, interpolation=cv2.INTER_LINEAR,
                              borderMode=cv2.BORDER_REPLICATE)
        if self.target != self.size:
            image = cv2.resize(image, self.target, interpolation=cv2.INTER_AREA)
        return np.ascontiguousarray(image[:, :, ::-1].transpose(2, 0, 1))

    def close(self):
        self.maps = None


def scene_info(model, args, focal):
    from scene.cameras import CameraMetadata, CameraSet
    from scene.dataset_readers import SceneInfo, get_scene_radius
    from utils.graphics_utils import BasicPointCloud, focal2fov
    # CameraSet stores R^T and t, while the wire format is [R | t].
    rotations = np.ascontiguousarray(model.w2c[:, :, :3].transpose(0, 2, 1), np.float64)
    translations = np.ascontiguousarray(model.w2c[:, :, 3], np.float64)
    folder = Path(args.source_path).absolute() / args.images
    w, h = model.width, model.height
    info = [CameraMetadata(focal2fov(focal, h), focal2fov(focal, w), str(folder / name),
                           Path(name).stem, w, h) for name in model.names]
    rows = sorted(range(len(info)), key=lambda i: info[i].image_name)
    train_rows = [idx for i, idx in enumerate(rows) if not args.eval or i % 8]
    train_set = CameraSet(rotations, translations, info, train_rows)
    test_set = CameraSet(rotations, translations, info, rows[::8] if args.eval else [])
    cloud = BasicPointCloud(np.ascontiguousarray(model.xyz, np.float32), model.rgb / 255.)
    radius = get_scene_radius(train_set, cloud.points)
    if not np.isfinite(radius) or radius <= 0:
        raise ValueError('Degenerate scene radius')
    print(f'Pipe scene: {len(train_rows)} train, {len(test_set.indices)} test, '
          f'{len(model.xyz)} points, f={focal:.5f}, source k={model.intrinsics[3]:.7f}')
    return SceneInfo(cloud, train_set, test_set, radius, None)


def main():
    # The activated GS environment supplies the native training extensions.
    sys.path.insert(0, os.getcwd())
    os.environ.setdefault('PYTORCH_CUDA_ALLOC_CONF', 'expandable_segments:True')
    from arguments import add_scene_arguments, add_training_arguments, check_arguments
    from utils.scene_manager import retain_cuda_context
    from utils.system_utils import exit_process
    import train

    parser = ArgumentParser(description=__doc__, allow_abbrev=False)
    add_scene_arguments(parser, training=True)
    add_training_arguments(parser)
    parser.add_argument('--quiet', action='store_true')
    args = parser.parse_args()
    check_arguments([args])
    model = receive(sys.stdin.buffer)
    retain_cuda_context()
    from utils.general_utils import safe_state
    from scene import dataset_readers
    safe_state(args.quiet)
    images = RectifiedImages(model, args.resolution)
    scene = scene_info(model, args, images.focal)
    # Do not construct SceneManager. Its default prefetch opens images.bin
    # before Scene is instantiated, even when a custom scene reader is used.
    manager = SimpleNamespace(prefetch=images, cam_extrinsics=None, prefetch_next=lambda: None)
    original = dataset_readers.read_colmap_scene_info
    try:
        dataset_readers.read_colmap_scene_info = lambda *a, **kw: scene
        train.train(args, manager)
    finally:
        dataset_readers.read_colmap_scene_info = original
        images.close()
    print('Training complete.', flush=True)
    exit_process()


if __name__ == '__main__':
    main()
