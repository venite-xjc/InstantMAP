<h1 align="center"><img src="frontend/mark.svg" width="40" height="40" align="center" alt=""> InstantMAP: CUDA-Accelerated SfM and Real-Time NVS</h1>

<p align="center">
  <a href="README.zh-CN.md"><img src="docs/assets/badges/zh.svg" alt="简体中文"></a>
  <a href="#installation"><img src="docs/assets/badges/install.svg" alt="Install"></a>
  <a href="#command-line"><img src="docs/assets/badges/cli.svg" alt="CLI"></a>
  <a href="#web-workbench"><img src="docs/assets/badges/web.svg" alt="Web UI"></a>
  <a href="LICENSE"><img src="docs/assets/badges/license.svg" alt="Apache-2.0"></a>
</p>

<p align="center">
  <a href="https://github.com/venite-xjc/InstantMAP/raw/refs/heads/main/docs/assets/instantmap-demo.mp4">
    <picture>
      <source media="(prefers-reduced-motion: no-preference)" type="image/avif" srcset="docs/assets/instantmap-demo.avif">
      <img src="docs/assets/instantmap-demo.jpg" width="100%" alt="InstantMAP demo showing offline reconstruction, novel views and real-time phone scanning">
    </picture>
  </a>
</p>

InstantMAP runs **SfM in under a second per scene** on Mip-NeRF 360 with pose accuracy close to COLMAP. We rewrote the core SfM stages in CUDA, matching selected image pairs and using sparse observations in early bundle adjustment. InstantMAP supports **offline global SfM** and **online incremental SfM**.

[![SfM throughput and camera pose accuracy. InstantMAP processes 308.73 FPS on Mip-NeRF 360, averaging 0.698 seconds per scene. The lower chart compares pose AUC at 5 degrees across five datasets.](docs/assets/benchmark.svg)](docs/assets/benchmark.svg)

FPS measures input images per second. [Benchmark details](docs/RESULTS.md) · [Per-scene data](docs/sfm-benchmarks.csv) · [Solver comparison](docs/RESULTS.md#same-matches-different-solvers)

## Novel views

InstantMAP integrates [InstantGS](instantmap/instantgs/) and our [InstantPGSR](docs/INSTANTPGSR.md) to turn unposed photos into a scene you can explore from new viewpoints in seconds. **Online incremental 3DGS** updates the scene as you capture more views.

| Mip-NeRF 360 | Time ↓ | PSNR ↑ | SSIM ↑ |
|:--|--:|--:|--:|
| **InstantMAP + InstantGS** | **2.56 s** | **27.51 dB** | **0.821** |
| [InstantGS](https://arxiv.org/html/2612.29510v1) (GT) | 0.60 s | 27.32 dB | 0.822 |

Results are means across [nine scenes](docs/SCENES.md#instantgs-comparison). Our time includes SfM on unposed photos, image preparation and 1,000 training steps. The [InstantGS paper](https://github.com/jonggul2/InstantGS#results) uses the dataset’s COLMAP poses (GT) and reports only training time on an RTX 5090.

[![Fifteen held-out views from Mip-NeRF 360, DTU and Mill 19 with SfM + GS time and scene PSNR](docs/assets/novel-views.jpg)](docs/assets/novel-views.jpg)

*One held-out view per scene. Red shows total SfM + GS time, followed by mean PSNR across the scene’s test views.* [All 15 results](docs/render-gallery.csv)

## Get started

Use the [interactive workbench](#web-workbench) to run global reconstruction on photos or video, or [connect your phone](#live-capture) to see camera poses, a sparse cloud and a live 3DGS preview as you scan. After a scan, you can review the model, exclude misplaced views and capture missing angles.

### Installation

InstantMAP now supports [Apple Silicon Macs with Metal](runtime/fast/apple/).

Start with the [system packages and CUDA setup](docs/INSTALL.md#linux-gpu-host). The full build below runs on a **Linux x86-64 GPU host** with Python 3.11, CUDA Toolkit 12.8 and an NVIDIA GPU with compute capability 8.0 or higher. On Windows, use [WSL2](docs/INSTALL.md#windows). For a remote GPU, SSH into the server first.

```bash
mkdir -p "$HOME/code" "$HOME/data"
git clone https://github.com/venite-xjc/InstantMAP.git "$HOME/code/InstantMAP"
cd "$HOME/code/InstantMAP"
CUDA_VISIBLE_DEVICES=0 bash scripts/bootstrap.sh full
bin/instantmap doctor --gpu 0
```

The full installer creates `.venv` and builds **InstantGS and InstantPGSR V2**. Run a [command](#command-line) or [open the workbench](#web-workbench) once the GPU check passes.

<details>
<summary>Install SfM alone or enable ZipDepth</summary>

Replace the `bootstrap.sh full` line above with one of the following commands.

| What you want | Build command |
|---|---|
| Image folders → COLMAP, without PyTorch | `bash scripts/bootstrap.sh sfm` |
| Offline SfM on AMD ROCm/HIP (gfx1103/wave32, no online/full) | `SFM_BACKEND=hip SFM_ROCM_HOME=/opt/rocm SFM_ARCH=gfx1103 bash scripts/bootstrap.sh sfm` |
| Offline and incremental SfM as a library | `bash scripts/bootstrap.sh sfm --with-online` |
| InstantGS, InstantPGSR, web UI and phone capture | `bash scripts/bootstrap.sh full` |
| Full build with ZipDepth on PyTorch | `bash scripts/bootstrap.sh full --with-zipdepth` |
| Full build with ZipDepth and TensorRT | `bash scripts/bootstrap.sh full --with-tensorrt` |

On multi-GPU hosts, prefix the build command with `CUDA_VISIBLE_DEVICES=0` to select the target GPU. See the [quickstart](docs/QUICKSTART.md) for more examples.

</details>

## Command line

### Recover camera poses

Place 3 to 4,096 overlapping, same-size JPEG or PNG photos from one camera in `~/data/scene/images`, or change `-i` to your image folder. Point `-o` at a new or empty directory.

```bash
bin/instantmap sfm -i "$HOME/data/scene/images" -o ./results/garden
```

Open `results/garden/sparse/0` in COLMAP alongside the original images. It contains `cameras.bin`, `images.bin` and `points3D.bin`. The top-level `metrics.json` records registration, reprojection error and stage timings.

### Render new views

With the full build, `gs` runs SfM and InstantGS on one GPU. It writes the COLMAP model, `cameras.json` and a standard Gaussian PLY under `point_cloud/iteration_<steps>/`.

```bash
bin/instantmap gs -i "$HOME/data/scene/images" -o ./results/scene
bin/instantmap gs -i ./walk.mp4 --fps 5 --width 1280 -o ./results/walk
```

Video files use sequential matching automatically. For a directory of frames in filename order, add `--video`.

For depth and surface normals, select InstantPGSR. Add `--zipdepth` if you installed ZipDepth and want monocular depth supervision.

```bash
bin/instantmap gs -i "$HOME/data/scene/images" -o ./results/planes \
  --backend instantpgsr --pgsr-preset fast
```

## Web workbench

Switch between the camera path, sparse cloud and trained Gaussians. Scrub the timeline to inspect a view, or double-click in the scene to set the orbit center.

<a href="docs/assets/workbench-offline.gif"><img src="docs/assets/workbench-offline.gif" width="100%" alt="Choose a folder, run SfM and switch to the 3DGS view"></a>

### Start the workbench

Install the full build on your GPU workstation. Point `--input-root` at an existing folder on that machine.

```bash
bin/instantmap serve --gpu 0 --input-root "$HOME/data" --port 17501 --open
```

Or, with the project installed at `~/code/InstantMAP` on a GPU server, run this from a [local clone on your Mac or Linux laptop](docs/INSTALL.md#remote-gpu). Replace `my-gpu-host` with your SSH host.

```bash
bin/instantmap connect my-gpu-host --start --gpu 0 --input-root '~/data' --open
```

From **Home**, choose **Use photos or video** to browse folders on the GPU host. Select **SfM only** or **SfM + 3DGS** and click **Reconstruct**. The **Quick guide** walks you through both workflows.

### Live capture

1. Open [the workbench](http://127.0.0.1:17501/). Put your phone and the desktop client on the same network.
2. Select **Phone scan → Show QR code**. Scan it with your phone, tap **Open camera**, and allow camera access. Check the local preview. If your browser offers multiple rear cameras, tap **Switch lens** to cycle through them.
3. Tap **Start capture** to begin sending frames. Lens switching is disabled during capture. On your next visit, the page tries to reuse the lens you chose. Move slowly around the scene and switch from the live **3DGS** preview to **Cloud** to check camera coverage.
4. Select **Stop and reconstruct** to run an offline pass. Tap **Add views** on the same phone to capture a missed area. To change the reference, first choose a camera on the desktop and click **Send current view to phone**. Match the reference with the original lens and zoom. If the browser cannot verify them, confirm the match manually. Stop again to refine the combined set.

*InstantGS updates the live preview. When you stop scanning, InstantPGSR Fast refines the scene by default. Choose Full or InstantGS under **Offline rebuild**. ZipDepth is optional.*

<a href="docs/assets/workbench-phone.gif"><img src="docs/assets/workbench-phone.gif" width="100%" alt="Pair a phone, scan and add views using a reference image"></a>

### Review and rebuild

Box-select misplaced cameras or [filter views by PSNR and SSIM](docs/QUICKSTART.md#review-and-exclude-views). Adjust the selection before confirming. InstantMAP keeps the original photos, so you can [add views](#live-capture) or [retry after freeing GPU memory](docs/MEMORY.md).

<a href="docs/assets/workbench-review.gif"><img src="docs/assets/workbench-review.gif" width="100%" alt="Select cameras, filter by image quality and review exclusions before rebuilding"></a>

On **Home**, open **Storage** to see and copy paths on the GPU host. **Scene history** lets you open exports or delete old data. Saved scenes and phone captures are separate. Review the folders, file count and size before confirming a permanent deletion. **Reset** clears the preview and keeps saved files. Keep the pairing QR code private. See [security and storage](SECURITY.md).

[Setup and HTTPS](docs/QUICKSTART.md) · [Installation options](docs/INSTALL.md) · [Memory planning](docs/MEMORY.md)

## Inside InstantMAP

The SfM core first finds enough reliable tracks to place the cameras. It then brings back more observations for bundle adjustment and triangulation. During live capture, global corrections run on a snapshot while the foreground keeps tracking new frames.

| Module | Role |
|---|---|
| [SfM](instantmap/sfm/) | [Global reconstruction](instantmap/sfm/offline/), [incremental tracking](instantmap/sfm/online/) and COLMAP export |
| [InstantGS](instantmap/instantgs/) | Novel view synthesis and live Gaussian previews |
| [InstantPGSR](instantmap/instantpgsr/) | Plane-based reconstruction, depth and normals |
| [ZipDepth](instantmap/zipdepth/) | Optional monocular depth estimates with PyTorch or TensorRT |
| [System](instantmap/system/) | Jobs, trainer integration, storage, SSH and phone sessions |
| [Frontend](frontend/) | Bilingual desktop workbench and mobile camera |

To embed SfM in another application, load `source scripts/env.sh` in your shell, then use the Python API.

```python
from instantmap.sfm.offline import reconstruct, write_colmap

model, stats = reconstruct("./images")
print(stats["registered"], model.xyz.shape)
write_colmap(model, "./results/api/sparse/0")
```

[Standalone SfM](docs/SFM.md) · [Module boundaries](docs/ARCHITECTURE.md) · [InstantPGSR](docs/INSTANTPGSR.md) · [ZipDepth](docs/ZIPDEPTH.md)

<details>
<summary>Contributing, license and credits</summary>

See [Contributing](CONTRIBUTING.md) for the CPU test suite, native checks and release commands. Use [CITATION.cff](CITATION.cff) to cite the software version.

InstantMAP's original code is licensed under [Apache-2.0](LICENSE). The [third-party notices](THIRD_PARTY_NOTICES.md) cover bundled source, models, data and research references.

InstantMAP uses [COLMAP](https://github.com/colmap/colmap), [CudaSift](https://github.com/Celebrandil/CudaSift), [InstantGS](https://github.com/jonggul2/InstantGS) and optionally [ZipDepth](https://github.com/fabiotosi92/ZipDepth). We thank the authors of [InstantSfM](https://github.com/cre185/InstantSfM) and [PGSR](https://github.com/zju3dv/PGSR) for their research.

</details>
