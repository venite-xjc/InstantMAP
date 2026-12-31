"""Local Metal context. All cameras use centered pinhole pixel coordinates."""

import ctypes as ct
import math
from functools import lru_cache
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parent
P = ct.c_void_p
I = ct.c_int


@lru_cache(1)
def library():
    lib = ct.CDLL(str(ROOT / "build/instantgs.dylib"))
    lib.gs_create.argtypes = [ct.c_char_p, P, I, I, ct.POINTER(P)]
    lib.gs_error.restype = ct.c_char_p
    lib.gs_name.argtypes = [P]
    lib.gs_name.restype = ct.c_char_p
    lib.gs_destroy.argtypes = [P]
    lib.gs_destroy.restype = None
    lib.gs_run.argtypes = [P, P, P, P]
    lib.gs_address.argtypes = [P, I]
    lib.gs_address.restype = P
    lib.gs_metrics.argtypes = [P, P]
    lib.gs_metrics.restype = None
    return lib


def check(code):
    if code:
        raise RuntimeError(library().gs_error().decode())


def views_from_table(table):
    views = np.zeros((len(table), 4, 4), "f")
    for i, row in enumerate(table):
        R = np.asarray(row["rotation"], dtype="f8").T
        C = np.asarray(row["position"], dtype="f8")
        views[i, :3, :3] = R
        views[i, :3, 3] = -R @ C
        views[i, 3, :3] = C
    return views


def fields():
    return (
        ["x", "y", "z", "nx", "ny", "nz"]
        + [f"f_dc_{i}" for i in range(3)]
        + [f"f_rest_{i}" for i in range(45)]
        + ["opacity"]
        + [f"scale_{i}" for i in range(3)]
        + [f"rot_{i}" for i in range(4)]
    )


def load_ply(file):
    with Path(file).open("rb") as f:
        header = f.read(4096).split(b"end_header\n", 1)
        if len(header) != 2:
            raise ValueError("Expected a binary InstantGS PLY")
        lines = header[0].decode("ascii").splitlines()
        if (
            lines[:2] != ["ply", "format binary_little_endian 1.0"]
            or [s.split()[-1] for s in lines if s.startswith("property float ")] != fields()
        ):
            raise ValueError("Unexpected SH3 PLY layout")
        n = int(next(line.split()[-1] for line in lines if line.startswith("element vertex ")))
        if not 0 < n <= 8_000_000:
            raise ValueError("Invalid Gaussian count")
        f.seek(len(header[0]) + len(b"end_header\n"))
        rows = np.fromfile(f, "<f4", n * 62).reshape(n, 62)
    model = np.zeros((n, 60), "f")
    model[:, :3] = rows[:, :3]
    model[:, 3] = rows[:, 54]
    model[:, 4:7] = rows[:, 55:58]
    model[:, 8:12] = rows[:, 58:62]
    model[:, 12:15] = rows[:, 6:9]
    model[:, 15:].reshape(n, 15, 3)[:] = rows[:, 9:54].reshape(n, 3, 15).transpose(0, 2, 1)
    return model


def save_ply(file, model):
    header = ["ply", "format binary_little_endian 1.0", f"element vertex {len(model)}"]
    header.extend("property float " + name for name in fields())
    file = Path(file)
    file.parent.mkdir(parents=True, exist_ok=True)
    with file.open("xb") as f:
        f.write(("\n".join(header + ["end_header", ""])).encode("ascii"))
        for i in range(0, len(model), 32768):
            g = model[i : i + 32768]
            if not np.isfinite(g).all():
                raise ValueError("Nonfinite model")
            rows = np.zeros((len(g), 62), "<f4")
            rows[:, :3] = g[:, :3]
            rows[:, 54] = g[:, 3]
            rows[:, 55:58] = g[:, 4:7]
            rows[:, 58:62] = g[:, 8:12]
            rows[:, 6:9] = g[:, 12:15]
            rows[:, 9:54].reshape(-1, 3, 15)[:] = g[:, 15:].reshape(-1, 15, 3).transpose(0, 2, 1)
            rows.tofile(f)


class Engine:
    """One owner per scene. Readbacks finish all preceding GPU commands."""

    def __init__(self, model, train=False, *, online=False, packed=False):
        self.lib = library()
        self.handle = P()
        if online and not train:
            raise ValueError("Online mode requires train=True")
        if packed and (online or not train):
            raise ValueError("Packed state requires offline training")
        self.packed = packed
        self._pending = False
        self.online = online
        self.pickup = False
        x = np.ascontiguousarray(model, dtype="f")
        if x.ndim != 2 or x.shape[1] != 60 or not np.isfinite(x).all():
            raise ValueError("Expected finite [N,60] Gaussian parameters")
        check(
            self.lib.gs_create(
                bytes(ROOT / "build"), x.ctypes.data, len(x), 3 if packed else 2 if online else int(train), ct.byref(self.handle)
            )
        )
        self.device = self.lib.gs_name(self.handle).decode()
        self.n = len(x)
        self.train = train
        if train:
            self.lib.gs_event.argtypes = [P, I, ct.c_float, P]
            self.lib.gs_maps.argtypes = [P, P, ct.c_size_t]
            self.lib.gs_score.argtypes = [P, I, P]
            self.lib.gs_constrain.argtypes = [P] * 6

    def configure_planes(self, *, preset, start, interval, normal, distortion, flatten):
        if not self.handle or not self.train or self.online:
            raise ValueError("Plane supervision requires an offline training engine")
        if preset not in ("fast", "full"):
            raise ValueError("Expected a fast or full InstantPGSR preset")
        options = np.empty(6, dtype="f")
        options.view("i4")[:3] = preset == "fast", start, interval
        options[3:] = normal, distortion, flatten
        self.lib.gs_configure_pg.argtypes = [P, P]
        check(self.lib.gs_configure_pg(self.handle, options.ctypes.data))

    def plane_draws(self):
        if not self.handle:
            raise RuntimeError("Engine closed")
        self.lib.gs_pg_draws.argtypes = [P]
        return self.lib.gs_pg_draws(self.handle)

    def configure_zip(self, maps, weight, patch, multi=None):
        if (not self.handle or not self.train or self.online or maps.dtype != np.float16
                or maps.ndim != 3 or not maps.flags.c_contiguous):
            raise ValueError("Expected offline FP16 contiguous ZipDepth maps")
        n, h, w = maps.shape
        config = np.zeros(13, dtype='f')
        config.view('u4')[:3] = w, h, n
        config[4:6] = weight, patch
        if multi:
            config[6:9] = multi["local"], multi["plane"], multi["coarse"]
        self.lib.gs_zip_init.argtypes = [P, P, P]
        self.lib.gs_zip_views.argtypes = [P, P, I]
        self.lib.gs_zip_draws.argtypes = [P]
        check(self.lib.gs_zip_init(self.handle, maps.ctypes.data, config.ctypes.data))

    def zip_views(self, ids):
        if not self.handle or not 1 <= len(ids) <= 4:
            raise ValueError("Expected one to four ZipDepth training UIDs")
        rows = np.asarray(ids, dtype="u4")
        check(self.lib.gs_zip_views(self.handle, rows.ctypes.data, len(rows)))

    def zip_draws(self):
        if not self.handle:
            raise RuntimeError("Engine closed")
        return self.lib.gs_zip_draws(self.handle)

    def coverage(self, points, pose, target, pred, focal, units, key):
        xyz, pose = np.ascontiguousarray(points, 'f'), np.ascontiguousarray(pose,'f')
        target, pred = np.ascontiguousarray(target,'u1'), np.ascontiguousarray(pred,'u1')
        channels,h,w = target.shape
        if (not self.handle or not self.online or channels!=3 or target.shape!=pred.shape or
                xyz.shape!=(len(xyz),3) or pose.shape!=(12,) or not 0<=key<4096 or
                not (1<=w<=16384 and 1<=h<=16384)):
            raise ValueError('Invalid coverage inputs')
        shape,lens = np.array([w,h,len(xyz),key],'i'), np.array([focal,units],'f')
        rows = np.empty((((w+9)//10)*((h+9)//10),15),'f')
        self.lib.gs_coverage.argtypes = [P]*8
        check(self.lib.gs_coverage(self.handle,*(x.ctypes.data for x in (shape,lens,xyz,pose,target,pred,rows))))
        return rows

    def clean(self, poses, grid, w, h, f):
        return self.constrain(poses, grid, w, h, f, 0., 0., live=True)[0]

    def constrain(self, poses, grid, w, h, f, pixels, strength, *, live=False):
        self.wait()
        m = len(poses)
        poses = np.ascontiguousarray(poses, "f")
        grid = np.ascontiguousarray(grid, "f")
        if (
            not self.train
            or not self.handle
            or poses.shape != (m, 12)
            or not ((3 if live else 4) <= m <= 64 and 1 <= w <= 16384 and 1 <= h <= 16384)
            or not (0 <= strength <= 5 and 0 <= pixels <= 4096 and f > 0 and np.isfinite(f))
            or grid.shape != (m, (h + 31) // 32, (w + 31) // 32)
        ):
            raise ValueError("Invalid constraint inputs")
        shape = np.array([self.n, m, w, h], "u4")
        values = np.array([f, pixels, strength, int(live)], "f")
        counts = np.empty(3, "u4")
        check(
            self.lib.gs_constrain(
                self.handle, *(a.ctypes.data for a in (shape, values, poses, grid, counts))
            )
        )
        return counts.tolist()

    def score(self, slot, *, patches=False):
        self.wait()
        if not self.handle or not self.train or not 0 <= slot < 4:
            raise ValueError("Invalid training slot")
        scores = np.empty(194 if patches else 2, "f")
        check(self.lib.gs_score(self.handle, slot, scores.ctypes.data))
        if patches:
            self.lib.gs_cells.argtypes = [P,I,P]
            check(self.lib.gs_cells(self.handle,slot,scores[2:].ctypes.data))
        return scores

    def append(self, rows):
        if not self.online or not self.handle:
            raise RuntimeError("Inactive online engine")
        x = np.ascontiguousarray(rows, dtype="f")
        if (x.ndim != 2 or x.shape[1] != 60 or len(x) < 1 or not np.isfinite(x).all()
                or x[:,15:].any()):
            raise ValueError("Expected finite online seeds with zero higher SH coefficients")
        self.lib.gs_append.argtypes = [P,P,I]
        check(self.lib.gs_append(self.handle, x.ctypes.data, len(x)))
        self.n += len(x)

    def transport(self, table, old_K, new_K, width, height):
        table = np.ascontiguousarray(table, dtype='f')
        lens = np.array([old_K[0]*2/width, old_K[0]*2/height, old_K[0]/new_K[0], old_K[3], new_K[3]],'f')
        if (not self.handle or not self.online or table.ndim!=2 or table.shape[1]!=32
                or not np.isfinite(table).all() or not np.isfinite(lens).all() or np.any(table[:,28]<=0)):
            raise ValueError("Invalid live transport")
        self.lib.gs_transport.argtypes = [P,I,P,P]
        check(self.lib.gs_transport(self.handle,len(table)-1,table.ctypes.data,lens.ctypes.data))

    def project_live(self, strength):
        if not self.handle or not self.online:
            raise ValueError("Inactive online training")
        self.lib.gs_project_live.argtypes = [P,ct.c_float]
        check(self.lib.gs_project_live(self.handle,strength))

    def start_pickup(self):
        if not self.handle or not self.online or self.pickup:
            raise ValueError("Expected a fresh live engine")
        self.lib.gs_begin_pickup.argtypes = [P]
        check(self.lib.gs_begin_pickup(self.handle))
        self.pickup = True

    def event(self, step, extent):
        self.wait()
        if not self.handle or not self.train:
            raise RuntimeError("Inactive training engine")
        counts = np.zeros(4, "u4")
        before = self.n
        check(self.lib.gs_event(self.handle, step, extent, counts.ctypes.data))
        self.metrics()
        return dict(
            step=step,
            before=before,
            after=self.n,
            **dict(zip(["parents", "children", "clones", "optimizer_pruned"], map(int, counts))),
        )

    def set_maps(self, maps):
        self.wait()
        maps = np.ascontiguousarray(maps, dtype="f2")
        if not self.handle or not self.train or maps.ndim != 3:
            raise ValueError("Expected frequency maps")
        check(self.lib.gs_maps(self.handle, maps.ctypes.data, maps.size))

    def wait(self):
        """Fence the one queued offline update before a host observation."""
        if self._pending:
            self._pending = False
            check(self.lib.gs_drain(self.handle))

    def close(self):
        if self.handle:
            try:
                self.wait()
            finally:
                self.lib.gs_destroy(self.handle)
                self.handle = P()

    def __enter__(self):
        return self

    def __exit__(self, *a):
        self.close()

    def metrics(self):
        self.wait()
        if not self.handle:
            raise RuntimeError("Closed engine")
        x = np.zeros(3, "u8")
        self.lib.gs_metrics(self.handle, x.ctypes.data)
        self.n = int(x[0])
        return dict(gaussians=self.n, metal_peak_bytes=int(x[1]), max_tile_pairs=int(x[2]))

    def read(self, which=0):
        view = self._buffer_view(which)
        return view if view.flags.owndata else view.copy()

    @property
    def gaussian_parameters(self):
        view = self._buffer_view(0)
        view.flags.writeable = False
        return view

    @property
    def get_xyz(self):
        return self.gaussian_parameters[:,:3]

    def _buffer_view(self, which):
        """Borrow a unified-memory buffer only until the next mutation or close."""
        self.wait()
        if not self.handle or which not in (0, 1, 2, 3) or (which and not self.train):
            raise ValueError("Invalid readback")
        addr = self.lib.gs_address(self.handle, which)
        if not addr:
            raise RuntimeError("Missing Metal buffer")
        if self.packed and which < 2:
            # Expand directly into the public FP32 layout, including the
            # uncompressed DC color and the four EMA values.
            raw = np.ctypeslib.as_array(
                ct.cast(addr, ct.POINTER(ct.c_uint16)), shape=(self.n, (80, 96)[which])
            )
            out = np.empty((self.n, (60, 92)[which]), dtype="f")
            if which == 0:
                out[:, :15] = raw[:, :30].view("f")
                np.left_shift(raw[:, 32:77], 16, dtype="u4", out=out[:, 15:].view("u4"))
            else:
                np.left_shift(raw[:, :88], 16, dtype="u4", out=out[:, :88].view("u4"))
                out[:, 88:] = raw[:, 88:].view("f")
            return out
        return np.ctypeslib.as_array(
            ct.cast(addr, ct.POINTER(ct.c_float)), shape=(self.n, [60, 92, 11, 54][which])
        )

    def run(
        self,
        views,
        width,
        height,
        fx,
        fy=None,
        *,
        degree=3,
        compact=0.25,
        step=0,
        extent=1.0,
        targets=None,
        target_indices=None,
        readback=False,
        quantized=True,
        planes=False,
    ):
        if not self.handle:
            raise RuntimeError("Engine closed")
        b = len(views)
        indexed = target_indices is not None
        if indexed and not (self.packed and step and targets is not None):
            raise ValueError("Indexed targets require packed offline training")
        if planes and (step or b != 1):
            raise ValueError("Plane export requires a single view without an optimizer step")
        if not (1 <= b <= 4 and views.shape == (b, 4, 4) and np.isfinite(views).all()):
            raise ValueError("Expected [B,4,4] camera rows and centers")
        if not 0 < width <= 16384 or not 0 < height <= 16384 or b * width * height > 1 << 26:
            raise ValueError("Invalid image dimensions")
        if (
            not 0 <= degree <= 3
            or extent <= 0
            or not np.isfinite([fx, fx if fy is None else fy, compact, extent]).all()
        ):
            raise ValueError("Invalid camera, SH degree or extent")
        params = np.zeros(88, "f")
        u = params.view("u4")
        u[:8] = self.n, width, height, b, 0, 0, degree, step
        params[8:11] = fx, fx if fy is None else fy, compact
        params[18] = extent  # Also needed by the packed depth key in render-only calls.
        params[24:88].reshape(4, 4, 4)[:b] = views
        src = None
        if step:
            if not self.train or not 1 <= step < 1000:
                raise ValueError("Invalid training step")
            if indexed:
                ids = np.asarray(target_indices)
                if (ids.shape != (b,) or ids.dtype.kind not in "iu" or np.any(ids < 0)
                        or targets.ndim != 4 or not 0 < len(targets) < 2**32 or np.any(ids >= len(targets))
                        or targets.dtype != np.uint8 or targets.shape[1:] != (3, height, width)
                        or not targets.flags.c_contiguous):
                    raise ValueError("Expected valid indices into contiguous uint8 NCHW images")
                ids = np.ascontiguousarray(ids, "u4")
            elif (
                targets is None
                or targets.shape != (b, 3, height, width)
                or targets.dtype != np.uint8
            ):
                raise ValueError("Expected uint8 NCHW targets")
            src = targets if indexed else np.ascontiguousarray(targets)
            frac = step / 1000.0
            params[11:14] = (
                extent * 0.00016 * (0.000005 / 0.00016) ** frac,
                0.04 * 0.25**frac,
                0.004 * 0.5**frac,
            )
            params[14] = (
                0.03 if any(i < step <= i + 100 and step % 2 for i in (200, 400, 600)) else 0.0
            )
            params[15] = 1.0e-7 if step <= 700 else 0.0
            ema_weight = float(np.float32(0.98)) ** (751 - step) if step > 750 else 0.0
            params[16:20] = 1 / (1 - 0.6**step), 1 / math.sqrt(1 - 0.9985**step), extent, ema_weight
            u[20:24] = int(step <= 600 and step % 20 == 0), int(step <= 680), int(quantized), 1
            if self.online:
                # Original onlinegs.options() and training_schedule().compile().
                # The caller supplies a cyclic optimizer slot, not wall-clock age.
                params[11:16] = (
                    getattr(self,'initial_extent',extent) * .00015 * (.000006 / .00015) ** frac,
                    .036 * (.004 / .036) ** frac,
                    .003 * (.00065 / .003) ** frac,
                    0., 1.e-7 if step <= 960 else 0.,
                )
                params[17] = 1 / math.sqrt(1 - .998**step)
                params[19] = 0.
                u[20:22] = int(step <= 768 and step % 20 == 0), int(step <= 896)
                if self.pickup:
                    params[11:16] = extent*1.5e-5, .008, .001, 0., 0.
                    u[20:24] = 0,0,int(quantized),2
        out = np.empty((b, height, width, 4), "f") if readback or not step else None
        if indexed:
            self.lib.gs_run_indexed.argtypes = [P, P, P, ct.c_uint32, P, P]
            self.lib.gs_drain.argtypes = [P]
            check(self.lib.gs_run_indexed(self.handle, params.ctypes.data, src.ctypes.data,
                                          len(src), ids.ctypes.data, out.ctypes.data if readback else None))
            self._pending = not readback
            return out
        self.wait()
        if planes:
            self.lib.gs_planes.argtypes = [P, P, P, P]
            aux = np.empty((6, height, width), dtype="f")
            check(self.lib.gs_planes(self.handle, params.ctypes.data, out.ctypes.data, aux.ctypes.data))
            nd = aux[:4].reshape(height, width, 4)
            rgb = (out[0, :, :, :3].clip(0, 1) * 255 + .5).astype("u1")
            return dict(rgb=rgb.transpose(2, 0, 1), normal=nd[:, :, :3].transpose(2, 0, 1),
                        distance=nd[:, :, 3], alpha=aux[4], depth=aux[5])
        check(
            self.lib.gs_run(
                self.handle,
                params.ctypes.data,
                src.ctypes.data if step else None,
                out.ctypes.data if out is not None else None,
            )
        )
        return out
