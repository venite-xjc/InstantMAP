"""Train the stock InstantMAP offline InstantGS 1,000-step schedule on Metal."""

import argparse
import json
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from time import perf_counter

import cv2
import numpy as np

from .engine import Engine, save_ply
from .scene import Scene, cameras, initialize, plan, table
from .structure import structure_map


def run(sparse, targets, dest, *, until=999, eval_views=False):
    if not 1 <= until <= 999:
        raise ValueError("Expected a draw in 1..999")
    dest.mkdir(parents=True, exist_ok=False)
    cv2.setNumThreads(1)
    start = perf_counter()
    scene = Scene(sparse, targets, eval_views=eval_views)
    model, T, metrics, _ = fit(scene, until=until, start=start)
    end = perf_counter()
    folder = dest / "point_cloud" / f"iteration_{metrics['steps']}"
    save_ply(folder / "point_cloud.ply", model)
    (dest / "cameras.json").write_text(
        json.dumps(table(T, scene.names, scene.width, scene.height, scene.focal), indent=2) + "\n"
    )
    metrics["export_s"] = perf_counter() - end
    (dest / "metrics.json").write_text(json.dumps(metrics, indent=2, allow_nan=False) + "\n")
    print({k: v for k, v in metrics.items() if k not in ("segments", "events")})
    return metrics


def fit(scene, *, start, until=999, progress=None, quality=False, constraints=None, pgsr=None,
        release_levels=False, prior=None):
    """Same optimizer for the standalone diagnostic and native in-memory handoff."""
    sequence = list(plan(scene.train, scene.held))[:until]
    last_level = {scale: step for step, _, scale, _ in sequence}
    visits = {}
    scores = {}
    if quality:
        for step, indices, scale, _ in sequence:
            if scale == 1 and step > 128:
                for i in indices:
                    visits[i] = step
    # Only the target images actually used for frequency sampling need maps.
    wanted = sorted(
        {
            (scale, i)
            for step, indices, scale, _ in sequence
            if step % 20 == 0 and step <= 600
            for i in indices
        }
    )
    events = []
    with ThreadPoolExecutor(4) as pool:
        maps = dict(
            zip(wanted, pool.map(lambda k: structure_map(scene.images[k[0]][k[1]]), wanted))
        )
    t0 = perf_counter()
    model = initialize(scene.X, scene.colors)
    V = cameras(scene.T)
    T = scene.T
    pose = None
    print(
        "Initialization", len(model), "splats, extent", scene.extent, "maps", len(maps), flush=True
    )
    with Engine(model, train=True, packed=pgsr is None) as engine, ThreadPoolExecutor(1) as worker:
        if pgsr is not None:
            engine.configure_planes(**pgsr)
            if prior is not None:
                engine.configure_zip(prior.maps, prior.weight, prior.patch, prior.multi)
                del prior.maps
        del model
        prepared = perf_counter()
        solve = worker.submit(scene.refine)
        segments = []
        last = prepared
        for step, indices, scale, degree in sequence:
            if prior is not None:
                engine.zip_views([prior.lookup[i] for i in indices])
            images = scene.images[scale]
            indexed = engine.packed and images.flags.c_contiguous
            b, (h, w) = len(indices), images.shape[-2:]
            if step % 20 == 0 and step <= 600:
                engine.set_maps(np.stack([maps[scale, i] for i in indices]))
            engine.run(
                V[indices],
                w,
                h,
                scene.focal * w / scene.width,
                scene.focal * h / scene.height,
                degree=degree,
                step=step,
                extent=scene.extent,
                targets=images if indexed else images[indices],
                target_indices=indices if indexed else None,
            )
            del images
            # The in-memory handoff owns this pyramid. Keep full targets for final scoring.
            if release_levels and scale != 1 and step == last_level[scale]:
                del scene.images[scale]
            if step == 600:
                maps.clear()
            for slot, i in enumerate(indices):
                if visits.get(i) == step:
                    scores[i] = (step, engine.score(slot,patches=quality=='patches'))
            if (step % 40 == 0 and 80 <= step <= 680) or step in (250, 450, 500, 650, 750):
                engine.wait()
                t = perf_counter()
                ev = engine.event(step, scene.extent)
                ev["seconds"] = round(perf_counter() - t, 5)
                events.append(ev)
                print(
                    "event",
                    step,
                    ev["before"],
                    "->",
                    ev["after"],
                    ev["parents"],
                    ev["children"],
                    ev["clones"],
                    ev["optimizer_pruned"],
                    flush=True,
                )
            if constraints and step in constraints.steps:
                constraints(step, engine, scene.refined, scene.focal)
            if step == 128:
                T, pose = solve.result()
                V = cameras(T)
                print("Switch after step 128", pose, flush=True)
            if step % 50 == 0 or step == until:
                engine.wait()
                if progress:
                    progress("gs", 0.52 + 0.29 * step / 1000, f"InstantGS {step}/1000")
                stamp = perf_counter()
                seg = dict(
                    step=step,
                    scale=scale,
                    degree=degree,
                    batch=b,
                    elapsed=round(stamp - prepared, 5),
                    segment_s=round(stamp - last, 5),
                    **engine.metrics(),
                )
                print("stage", seg, flush=True)
                segments.append(seg)
                last = stamp
        if until == 999:
            engine.event(1000, scene.extent)
        end = perf_counter()
        model = engine.read()
        metrics = dict(
            backend="InstantGS Metal",
            device=engine.device,
            steps=1000 if until == 999 else until,
            draws=until,
            finalized=until == 999,
            training_views=len(scene.train),
            holdout_views=len(scene.held),
            test_names=[Path(scene.names[i]).stem for i in scene.held],
            sh_degree=degree,
            width=scene.width,
            height=scene.height,
            focal=scene.focal,
            initial_sfm_points=len(scene.X),
            extent=scene.extent,
            camera_refinement=pose,
            ingest_maps_s=t0 - start,
            prep_s=prepared - start,
            gs_s=end - prepared,
            train_pipeline_s=end - start,
            segments=segments,
            events=events,
            **engine.metrics(),
        )
        if pgsr is not None:
            draws = engine.plane_draws()
            expected = len(range(pgsr["start"], until + 1, pgsr["interval"]))
            if prior is not None:
                used = engine.zip_draws()
                if not used or used != expected or used != draws:
                    raise RuntimeError("ZipDepth did not supervise the complete geometric schedule")
                metrics['zipdepth'] = dict(prior.metrics, draws=used)
            if pgsr["normal"] > 0 or pgsr["distortion"] > 0:
                if not draws or draws != expected:
                    raise RuntimeError(f"InstantPGSR used {draws} geometric draws, expected {expected} nonempty")
            metrics["pgsr"] = dict(**pgsr, version="v2", fused=True, draws=draws, multiview=False,
                                   views_per_step="one" if pgsr["preset"] == "fast" else "all",
                                   tile_partition=[1, 1])
    return model, T, metrics, scores


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("sparse", type=Path)
    p.add_argument("targets", type=Path)
    p.add_argument("output", type=Path)
    p.add_argument("--eval-views", action="store_true", help="Hold out every eighth view from GS")
    p.add_argument(
        "--until",
        type=int,
        default=999,
        help="Debug prefix only. The stock schedule finalizes after draw 999.",
    )
    a = p.parse_args()
    run(a.sparse, a.targets, a.output, until=a.until, eval_views=a.eval_views)
