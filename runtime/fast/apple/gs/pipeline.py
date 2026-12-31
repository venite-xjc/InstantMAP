"""Offline image directory to an InstantGS SH3 model on Apple Silicon."""

import argparse
import json
from pathlib import Path
from time import perf_counter

from ..prepare import prepare
from ..reconstruct import reconstruct
from .train import run


def pipeline(images, output, *, eval_views=False):
    output.mkdir(parents=True, exist_ok=False)
    sparse = output / "sfm" / "sparse" / "0"
    targets = output / "targets"
    start = perf_counter()
    model, sfm = reconstruct(images, output / "sfm")
    del model
    solved = perf_counter()
    prepare(images, sparse, targets)
    ready = perf_counter()
    training = run(sparse, targets, output / "scene", eval_views=eval_views)
    done = perf_counter()
    summary = dict(
        device=training["device"],
        input=sfm["input"],
        registered=sfm["registered"],
        training_views=training["training_views"],
        holdout_views=training["holdout_views"],
        points=sfm["points"],
        reproj_px=sfm["reproj_px"],
        gaussians=training["gaussians"],
        steps=training["steps"],
        sfm_core_s=sfm["sfm_s"],
        sfm_with_save_s=solved - start,
        preparation_s=ready - solved + training["prep_s"],
        gs_s=training["gs_s"],
        through_training_s=ready - start + training["train_pipeline_s"],
        through_export_s=done - start,
        gs_metal_peak_bytes=training["metal_peak_bytes"],
    )
    report = json.dumps(summary, indent=2, allow_nan=False)
    (output / "timing.json").write_text(report + "\n")
    print(report, flush=True)
    return summary


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("images", type=Path, help="Single-camera photos of the same dimensions")
    p.add_argument("output", type=Path, help="New output directory")
    p.add_argument("--eval-views", action="store_true", help="Hold out every eighth view from GS")
    args = p.parse_args()
    pipeline(args.images, args.output, eval_views=args.eval_views)
