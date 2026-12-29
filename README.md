<h1 align="center">InstantMAP: A CUDA-Accelerated Framework for SfM and Real-Time NVS</h1>

<h3 align="center">SfM can now run in under a second!</h3>

<p align="center">
  <img src="docs/assets/banner.svg" width="100%" alt="InstantMAP — cameras around a reconstructed point cloud">
</p>

<p align="center">
  <b>English</b> · <a href="README.zh-CN.md">简体中文</a>
  <br>
  <a href="docs/INSTALL.md">Installation</a> · <a href="#quick-start">Quick start</a> · <a href="#benchmarks">Benchmarks</a> · <a href="#live-capture">Live capture</a> · <a href="#inside-instantmap">Architecture</a>
</p>

**InstantMAP** supports both offline and incremental Structure from Motion (SfM) and now includes **InstantPGSR** training and rendering. [Connect your phone](#live-capture) to scan any scene and watch the camera path and 3D map grow in real time.

Start with photos or video and reconstruct a scene in seconds without known camera poses. Export a sparse **COLMAP** model from the command line, explore novel views with **InstantGS**, or render RGB, depth and surface normals with **InstantPGSR**.

**Manually exclude views** in offline reconstructions and phone scans. Box-select misplaced cameras in the SfM cloud or filter low-quality views by PSNR and SSIM. Review the selection and rebuild with the remaining photos. Your originals stay on disk.

[![InstantMAP workbench showing the Garden camera path, sparse cloud and stage timings](docs/assets/workbench.jpg)](docs/assets/workbench.jpg)

*Garden · 185 photos, 32,023 sparse points. Switch to the [3DGS view](docs/assets/workbench-gs.jpg) to see the same scene rendered with 1.75 million Gaussians.*

[Scene gallery](docs/SCENES.md) · [Cite InstantMAP](CITATION.cff) · [Apache-2.0](LICENSE)

## Benchmarks

On one A100, InstantMAP took **0.698 seconds** per Mip-NeRF 360 scene on average. Across Mip-NeRF 360 and DTU it registered **all 2,795 images**. Each of the 24 scenes finished in under a second after warm-up.

![Time per scene for seven methods and camera pose AUC on five datasets](docs/assets/benchmark.svg)

Timing starts at image loading. InstantMAP recovers cameras and a sparse point cloud. [VGGT-μ](https://github.com/davnords/vggt-mu) and [VGGT-Ω](https://github.com/facebookresearch/vggt-omega) predict cameras only. The other four mappers use exhaustive COLMAP GPU SIFT matching. Higher bars in the lower panel mean more accurate poses.

**How fast is the solver alone?** Give both solvers the same verified matches, remove database I/O, and the difference is still over 100×.

| Dataset | InstantSfM | InstantMAP | Speedup | InstantMAP pose AUC@5° |
|---|---:|---:|---:|---:|
| Mip-NeRF 360 | 37.384 s | **0.318 s** | **117×** | 94.83 |
| DTU | 17.301 s | **0.137 s** | **126×** | 96.02 |

[Benchmark setup and full tables](docs/RESULTS.md) · [Per-scene measurements](docs/sfm-benchmarks.csv) · [Solver timings](docs/sfm-solver.csv)

## From camera paths to novel views

![Camera paths, sparse clouds and sampled Gaussian centers for Garden, Bonsai and Kitchen](docs/assets/showcase.jpg)

*Top row, camera paths and sparse points. Bottom row, sampled Gaussian centers from the same viewpoints. Both rows use v10 exports.*

In a separate run on all nine Mip-NeRF 360 scenes, InstantMAP recovered the cameras and InstantGS trained for 1,000 steps. We held out every eighth image from training, giving 246 views for evaluation.

| SfM | Preparation | InstantGS | Mean total | PSNR | SSIM |
|---:|---:|---:|---:|---:|---:|
| 0.592 s | 0.074 s | 1.889 s | **2.56 s** | **27.51 dB** | **0.821** |

[All nine scenes](docs/SCENES.md) · [Garden render](docs/assets/view.jpg) · [Raw trials](docs/mip360-raw.tar.gz)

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

<picture>
  <source media="(prefers-color-scheme: dark)" srcset="docs/assets/workbench-live-dark.png">
  <img src="docs/assets/workbench-live.png" width="100%" alt="InstantMAP Phone scan, with capture tips and after-capture settings">
</picture>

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

From **Home**, choose **Use photos or video** to browse folders on the GPU host. Select **SfM only** or **SfM + 3DGS** and click **Reconstruct**. The **Quick guide** walks you through both workflows. Double-click the viewport to choose the orbit center. Scrub the timeline to return to a captured view.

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
