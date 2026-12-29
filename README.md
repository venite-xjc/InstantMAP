<h1 align="center"><img src="frontend/mark.svg" width="40" height="40" align="center" alt=""> InstantMAP: CUDA-Accelerated SfM and Real-Time NVS</h1>

<p align="center"><strong>0.698 s for SfM &nbsp;·&nbsp; 2.56 s from photos to 3DGS &nbsp;·&nbsp; 27.51 dB PSNR &nbsp;·&nbsp; 0.821 SSIM</strong><br>Mip-NeRF 360 &nbsp;·&nbsp; 9 scenes &nbsp;·&nbsp; No input poses</p>

<p align="center">
  <b>English</b> · <a href="README.zh-CN.md">简体中文</a>
  <br>
  <a href="#novel-views">Renders</a> · <a href="#benchmarks">SfM benchmarks</a> · <a href="#quick-start">Quick start</a> · <a href="#live-capture">Phone scan</a> · <a href="docs/INSTALL.md">Installation</a>
</p>

InstantMAP registered **all 1,940 photos** on Mip-NeRF 360. After warm-up on one A100, it recovered camera poses and a sparse point cloud in **under a second per scene** across all nine scenes.

Run **offline SfM** on photos or video, or [connect your phone](#live-capture) for **incremental SfM** and watch the map grow as you move.

One framework connects SfM to [InstantGS](instantmap/instantgs/) for real-time 3D Gaussian Splatting (3DGS) and [InstantPGSR](instantmap/instantpgsr/) for RGB, depth and surface normals. You can also export a COLMAP model directly.

## Novel views

InstantMAP estimates poses from the photos. The [InstantGS paper](https://arxiv.org/html/2612.29510v1) uses the dataset’s [COLMAP poses](https://github.com/jonggul2/InstantGS/blob/e2a14b9df502f1dc5222d28f2b1e26707de389a2/scene/dataset_readers.py#L21-L33) (GT). On Mip-NeRF 360, our nine-scene mean is **0.19 dB higher in PSNR** and **0.001 lower in SSIM** than the paper’s default preset.

| Pipeline | Time per scene | PSNR ↑ | SSIM ↑ |
|:--|:--|--:|--:|
| **InstantMAP + InstantGS** | **2.56 s** · SfM + GS | **27.51 dB** | **0.821** |
| InstantGS (GT) | 0.60 s · GS only | 27.32 dB | 0.822 |
| InstantGS Quality (GT) | 2.41 s · GS only | 28.17 dB | 0.834 |

Both evaluations use the same resolutions and hold out every eighth view from GS training. The [paper](https://github.com/jonggul2/InstantGS#results) times training on an RTX 5090. Our [joint run](docs/SCENES.md) includes SfM, preparation and 1,000 GS steps. We measured standalone SfM separately.

[![Fifteen held-out 3DGS renders from Mip-NeRF 360, DTU and Mill 19, each labeled with reconstruction time and scene PSNR](docs/assets/novel-views.jpg)](docs/assets/novel-views.jpg)

*One held-out view per scene from Mip-NeRF 360, DTU and Mill 19. Green shows total SfM + GS time. The second number is the scene’s mean test PSNR from the same run.*

[Full image](docs/assets/novel-views.jpg) · [All 15 results](docs/render-gallery.csv) · [Per-scene comparison with InstantGS](docs/SCENES.md#instantgs-comparison)

## Benchmarks

On Mip-NeRF 360, the full COLMAP pipeline averaged **542.58 s** per scene. InstantMAP averaged **0.698 s** from image loading to a sparse model, a **777× speedup**. Across Mip-NeRF 360 and DTU, it registered all 2,795 images.

![Mean SfM time on Mip-NeRF 360 and relative pose AUC at 5 degrees on five datasets](docs/assets/benchmark.svg)

<details>
<summary>What happens when both solvers start from the same matches?</summary>

With the same geometrically verified correspondences and no database I/O, the InstantMAP solver took **0.318 s** per Mip-NeRF 360 scene.

| Dataset | InstantSfM | InstantMAP | Speedup | InstantMAP pose AUC@5° |
|---|---:|---:|---:|---:|
| Mip-NeRF 360 | 37.384 s | **0.318 s** | **117×** | 94.83 |
| DTU | 17.301 s | **0.137 s** | **126×** | 96.02 |

</details>

[Setup and full tables](docs/RESULTS.md) · [Per-scene measurements](docs/sfm-benchmarks.csv) · [Solver timings](docs/sfm-solver.csv)

## The workbench

Switch between the camera path, sparse cloud and trained Gaussians. Scrub the timeline to inspect a view, or double-click in the scene to set the orbit center.

| [Offline reconstruction](docs/assets/workbench.jpg) | [Phone scan](docs/assets/workbench-live.png) |
|:--|:--|
| [![Garden camera poses and sparse reconstruction](docs/assets/workbench.jpg)](docs/assets/workbench.jpg) | [![Phone capture and post-capture training settings](docs/assets/workbench-live.png)](docs/assets/workbench-live.png) |

**Review and rebuild.** Box-select misplaced cameras or filter views by PSNR and SSIM. Adjust the selection before confirming. InstantMAP keeps the original photos, so you can [add views](#live-capture) or [retry after freeing GPU memory](docs/MEMORY.md).

## Quick start

Start with the [system packages and CUDA setup](docs/INSTALL.md#linux-gpu-host). The full build below runs on a **Linux x86-64 GPU host** with Python 3.11, CUDA Toolkit 12.8 and an NVIDIA GPU with compute capability 8.0 or higher. On Windows, use [WSL2](docs/INSTALL.md#windows). For a remote GPU, SSH into the server first.

```bash
mkdir -p "$HOME/code" "$HOME/data"
git clone https://github.com/venite-xjc/InstantMAP.git "$HOME/code/InstantMAP"
cd "$HOME/code/InstantMAP"
CUDA_VISIBLE_DEVICES=0 bash scripts/bootstrap.sh full
bin/instantmap doctor --gpu 0
```

The full installer creates `.venv` and builds **InstantGS and InstantPGSR V2** by default. You can now [open the workbench](#live-capture) or reconstruct from the command line. For SfM alone or optional ZipDepth support, **replace the `bootstrap.sh full` line** with one command below.

| What you want | Build command |
|---|---|
| Image folders → COLMAP, without PyTorch | `bash scripts/bootstrap.sh sfm` |
| Offline and incremental SfM as a library | `bash scripts/bootstrap.sh sfm --with-online` |
| InstantGS, InstantPGSR, web UI and phone capture | `bash scripts/bootstrap.sh full` |
| Full build with ZipDepth on PyTorch | `bash scripts/bootstrap.sh full --with-zipdepth` |
| Full build with ZipDepth and TensorRT | `bash scripts/bootstrap.sh full --with-tensorrt` |

On multi-GPU hosts, prefix the build command with `CUDA_VISIBLE_DEVICES=0` to select the target GPU. See the [quickstart](docs/QUICKSTART.md) for more examples.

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

Video files use sequential matching automatically. For a directory of frames in filename order, add `--video`. For depth and normals, try `gs --backend instantpgsr` and optionally add `--zipdepth`.

## Live capture

*InstantGS updates the live preview. When you stop scanning, InstantPGSR Fast refines the scene by default. Choose Full or InstantGS under **After capture**. ZipDepth is optional.*

Install the full build on your GPU workstation. Point `--input-root` at an existing folder on that machine.

```bash
bin/instantmap serve --gpu 0 --input-root "$HOME/data" --port 17501 --open
```

Or, with the project installed at `~/code/InstantMAP` on a GPU server, run this from a [local clone on your Mac or Linux laptop](docs/INSTALL.md#remote-gpu). Replace `my-gpu-host` with your SSH host.

```bash
bin/instantmap connect my-gpu-host --start --gpu 0 --input-root '~/data' --open
```

1. Open [the workbench](http://127.0.0.1:17501/). Put your phone and the desktop client on the same network.
2. Select **Phone scan → Show QR code**. Scan it with your phone, tap **Start scan** and allow camera access.
3. Move slowly around the scene. The phone opens a live **3DGS** preview. Switch to **Cloud** to check camera coverage.
4. Select **Stop and reconstruct** to run an offline pass. Use **Add views** to capture a missed area. Stop again to refine the combined set.

From **Home**, choose **Use photos or video** to browse folders on the GPU host. Select **SfM only** or **SfM + 3DGS** and click **Reconstruct**. The **Quick guide** walks you through both workflows.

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

## Contributing and licensing

See [Contributing](CONTRIBUTING.md) for the CPU test suite, native checks and release commands. Use [CITATION.cff](CITATION.cff) to cite the software version.

InstantMAP's original code is licensed under [Apache-2.0](LICENSE). The [third-party notices](THIRD_PARTY_NOTICES.md) cover bundled source, models, data and research references.

## Credits

InstantMAP uses [COLMAP](https://github.com/colmap/colmap), [CudaSift](https://github.com/Celebrandil/CudaSift), [InstantGS](https://github.com/jonggul2/InstantGS) and optionally [ZipDepth](https://github.com/fabiotosi92/ZipDepth). We thank the authors of [InstantSfM](https://github.com/cre185/InstantSfM) and [PGSR](https://github.com/zju3dv/PGSR) for their research.
