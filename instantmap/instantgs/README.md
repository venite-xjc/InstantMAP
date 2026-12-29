# InstantGS integration

This package is the InstantMAP adapter for the upstream InstantGS trainer.

| File | Responsibility |
| --- | --- |
| [trainer.py](trainer.py) | Build a training job from registered images, share decoded RGB with SfM and report metrics |
| [joint10.py](joint10.py) · [joint9.py](joint9.py) | Select the general or ordered-frame solver and configure the image handoff |
| [joint6.py](joint6.py) · [joint7.py](joint7.py) | Run the existing training schedule and overlap early training with camera refinement |
| [training_quality.py](training_quality.py) · [native](native/) | Read full-resolution training RGB once per camera, reduce PSNR and SSIM on the GPU, and collect phone patch errors |
| [online.py](online.py) · [cadence.py](cadence.py) | Apply live camera revisions and schedule incremental optimization |
| [gaussian.py](gaussian.py) | Export standard SH3 PLY and camera metadata |

The shared image buffers, online optimizer bindings, replay, coverage and view rendering live under [runtime/fast](../../runtime/fast/) and [runtime/stream](../../runtime/stream/). The package name `instantmap.instantgs` is distinct from the upstream import `instantgs`. The [installer](../../scripts/bootstrap.sh) fetches the pinned upstream checkout separately. Do not place its files in this package.

The system calls `train(paths, video=False, progress=callback)` after the process has selected one CUDA device. The returned object owns a refined sparse model, a scene and training metrics. `save(out, cache)` writes Gaussian data. The [system](../system/trainers.py) also writes COLMAP and publishes the output directory. See the [public entry point](../../docs/QUICKSTART.md) for image and video input.

InstantPGSR uses the same training schedule with a separately built extension. The optional prior hook receives the rectified training cameras and the sparse model after the training split. This module does not import a depth model or add plane losses to stock InstantGS.

## Training scores

The [build hook](../../scripts/training_metrics.py) extends the generated InstantGS and InstantPGSR bindings. Each camera is identified by its resident target tensor. The adapter reads the final scheduled draw for that camera after pose correction, before the shared pixel buffer is reused. It copies only the reduced values back to the CPU and records the step. Training schedules, loss gradients and optimizers are unchanged. For phone captures the same draw supplies a grid of 12 × 16 mean squared errors for recapture hints.

After upgrading the training extension, rebuild the streaming adapters against that same binary. A full bootstrap builds both together. Run `bash scripts/bootstrap.sh full --check` to verify the installed extensions. Older extensions can still score views through final rendering.
