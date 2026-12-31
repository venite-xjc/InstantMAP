"""Apple in-memory handoff for the stock CLI and offline worker."""

import os
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass
from pathlib import Path
from tempfile import TemporaryDirectory
from time import perf_counter

import numpy as np

from instantmap.instantgs.gaussian import camera_table, write_json
from instantmap.instantgs.training_quality import make_report
from instantmap.sfm.offline import metrics, solve

from ..build.selection import camera_focal
from ..frontend import decode
from ..prepare import targets
from ..reconstruct import reconstruct
from .engine import Engine, save_ply
from .render import score
from .scene import cameras, refine_fixed, scene_radius, split_views
from .train import fit


def pyramid(model, folder, capture, temp):
    """Reuse SIFT input pixels where possible. Bound staging for larger sources."""
    n, w, h = len(model.names), model.width, model.height
    cap = max(1, min(n, 8, (8 << 20) // (w * h)))
    levels = {}
    for k in (1, 2, 4):
        shape = (n, 3, round(h / k), round(w / k))
        if capture:
            levels[k] = np.empty(shape, dtype="u1")
        else:
            levels[k] = np.lib.format.open_memmap(temp / f"rgb_{k}.npy", "w+", np.uint8, shape)
    with ThreadPoolExecutor(4) as pool:

        def batches():
            for i in range(0, n, cap):
                if capture:
                    yield capture[0][i : i + cap]
                else:
                    files = [folder / name for name in model.names[i : i + cap]]
                    yield np.stack(list(pool.map(decode, files)))

        count = 0
        for group in targets(batches(), w, h, model.intrinsics, cap):
            last = count + len(group[1])
            for k in levels:
                levels[k][count:last] = group[k]
            count = last
    if count != n:
        raise RuntimeError("Incomplete image pyramid")
    capture.clear()
    return levels


class JointScene:
    def __init__(self, model, packed, images, eval_views):
        self.model, self.packed, self.images = model, packed, images
        self.names = model.names
        self.train, self.held = split_views(self.names, eval_views)
        self.width, self.height = model.width, model.height
        self.focal = camera_focal(model.width, model.height, model.intrinsics)
        self.T, self.X, self.colors = model.w2c, model.xyz, model.rgb
        # joint6.reconstruct scales both before the fixed-intrinsics solve.
        self.T[:, :, 3] *= 10.0
        self.X *= 10.0
        self.extent = scene_radius(self.T[self.train], self.X)

    def refine(self):
        from ..build.solve.correction import correct

        T, X, pose = refine_fixed(
            self.T, self.model.intrinsics, self.X, *self.packed, perf_counter()
        )
        arrays = (None, self.model.intrinsics, None, *self.packed)
        self.refined = correct(self.model, (T, X), arrays)
        self.refined.validate()
        return T, pose

    def collect(self, measured, gaussians):
        """Most views are measured on the last training visit, as in joint6."""
        rows = [(i, measured[i][0]) for i in sorted(measured)]
        self.view_quality = make_report(rows, [measured[i][1] for i, _ in rows])
        missing = sorted(set(self.train) - measured.keys())
        self.final_scores = {}
        if missing:
            poses = cameras(self.refined.w2c)
            with Engine(gaussians) as engine:
                for i in missing:
                    rgb = engine.run(
                        poses[i : i + 1], self.width, self.height, self.focal, extent=self.extent
                    )[0, :, :, :3]
                    pixels = (rgb.clip(0, 1) * 255 + 0.5).astype("u1")
                    self.final_scores[i] = score(pixels.astype("f") / 255, self.images[1][i])


@dataclass
class TrainedScene:
    model: object
    scene: JointScene
    metrics: dict
    gaussians: np.ndarray

    def save(self, out, cache):
        s, m = self.scene, self.model
        path = out / "point_cloud/iteration_1000/point_cloud.ply"
        save_ply(path, self.gaussians)
        cameras = camera_table(m.names, m.w2c, m.width, m.height, s.focal)
        write_json(out / "cameras.json", cameras)
        if "pgsr" in self.metrics:
            from .planes import save_view
            first = cameras[min(s.train)]
            (out / "planes").mkdir()
            with Engine(self.gaussians) as engine:
                save_view(engine, s.extent, first, out / "planes/first.npz")
        dest = cache / "gs"
        dest.mkdir()
        try:
            os.link(path, dest / "onlinegs.ply")
        except OSError:
            save_ply(dest / "onlinegs.ply", self.gaussians)
        write_json(
            dest / "onlinegs.json",
            dict(
                steps=1000,
                gaussians=len(self.gaussians),
                width=m.width,
                height=m.height,
                focal=s.focal,
                extent=s.extent,
                train_views=len(s.train),
                holdout_views=len(s.held),
                ply="onlinegs.ply",
            ),
        )


def train(paths, *, video, progress, eval_views, geometry, prepare_prior, pgsr=None):
    if prepare_prior is not None and pgsr is None:
        raise ValueError("Depth priors require InstantPGSR")
    constraints = None
    if geometry:
        from ..build.solve.guard import GeometryConstraints, enabled

        if enabled():
            constraints = GeometryConstraints()

    def joint(folder, temporal):
        return reconstruct(folder, temporal=temporal, training=True)

    (model, log, packed, capture), method, retries = solve(paths, video, joint, progress)
    start = perf_counter()
    progress("gs", 0.51, "Preparing rectified camera images")
    with TemporaryDirectory(prefix="instantmap-targets-") as temp:
        images = pyramid(model, paths[0].parent, capture, Path(temp))
        scene = JointScene(model, packed, images, eval_views)
        if prepare_prior is not None:
            prepare_prior(scene)
        g, _, info, measured = fit(
            scene, start=start, progress=progress, quality=not eval_views, constraints=constraints,
            pgsr=pgsr, release_levels=True, prior=prepare_prior,
        )
        if not eval_views:
            scene.collect(measured, g)
        del scene.images, images, scene.packed, scene.model, scene.X, scene.T
    log["reproj"] = float(scene.refined.errors.mean())
    data = metrics(scene.refined, log, paths, method, retries, video)
    data.update(
        mode="gs",
        backend="instantgs",
        device=info["device"],
        geometry_constraints=constraints.history if constraints else [],
        steps=info["steps"],
        gaussians=len(g),
        prep_s=info["prep_s"],
        gs_s=info["gs_s"],
        total_s=data["sfm_s"] + info["train_pipeline_s"],
        pose_s=info["camera_refinement"]["solve_s"],
        peak_gb=info["metal_peak_bytes"] / 1e9,
        metal_peak_bytes=info["metal_peak_bytes"],
        sparse_reproj_px=log["reproj_px"],
        test_views=len(scene.held),
        test_names=info["test_names"],
        training_views=len(scene.train),
        camera_refinement=info["camera_refinement"],
        events=info["events"],
        finalized=info["finalized"],
    )
    if pgsr is not None:
        data.update(backend="instantpgsr", pgsr=info["pgsr"])
        if prepare_prior is not None:
            data["zipdepth"] = info["zipdepth"]
        scene.gaussians = g
        m = scene.refined
        scene.cameras = camera_table(m.names, m.w2c, m.width, m.height, scene.focal)
    return TrainedScene(scene.refined, scene, data, g)
