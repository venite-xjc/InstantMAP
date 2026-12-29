# InstantMAP quickstart

[中文指南](../README.zh-CN.md) · [Module boundaries](ARCHITECTURE.md) · [Benchmarks](RESULTS.md)

InstantMAP estimates camera poses and sparse geometry from unposed images or video. You can use the sparse reconstruction on its own, train a Gaussian scene, or stream images from a phone. For plane-based geometry, select InstantPGSR. ZipDepth is optional and can also run on its own.

## Build on the GPU host

Use Linux x86-64, CPython 3.11 with development headers and venv, Git, a C++17 compiler, OpenMP, Eigen 3, libjpeg and libdeflate development packages. The full build targets NVIDIA GPUs with compute capability 8.0 or later. Use the CUDA 12.8 toolkit and a compatible driver. Set `CUDA_HOME` if nvcc is outside your PATH.

Choose one installation command from the project root.

| Goal | Command |
| --- | --- |
| Offline SfM | `bash scripts/bootstrap.sh sfm` |
| Offline and incremental SfM | `bash scripts/bootstrap.sh sfm --with-online` |
| Complete desktop and phone application with both trainers | `bash scripts/bootstrap.sh full` |
| Include ZipDepth Base with PyTorch FP16 | `bash scripts/bootstrap.sh full --with-zipdepth` |
| Also build a local TensorRT FP16 engine | `bash scripts/bootstrap.sh full --with-tensorrt` |

Set `CUDA_VISIBLE_DEVICES=0` for the build to select a GPU. Append `--check` to the same command to verify an installation offline. On a configured full system, `bin/instantmap doctor --gpu 0` lists available features. Building TensorRT can take minutes and several GB of downloads. Use a trusted local engine built for the target machine. The default inference backend prefers a compatible TensorRT engine and otherwise uses PyTorch with CUDA Graphs.

The [installer](../scripts/bootstrap.sh) fetches a pinned [InstantGS checkout](https://github.com/jonggul2/InstantGS/tree/e2a14b9df502f1dc5222d28f2b1e26707de389a2). The [plane extension](../instantmap/instantpgsr/native/) builds against a private copy in the workspace. An explicit ZipDepth installation also downloads [ZipDepth Base](https://github.com/fabiotosi92/ZipDepth/tree/91f3fd21e131641f51e8d35736d1958350180e3a) and checks the weight digest. The archives exclude both upstream checkouts, network weights, engine plans, machine settings and capture data. See also the bundled [CUDA SIFT notice](../runtime/fast/gpu/vendor/LICENSE).

## Reconstruct and inspect

Use an image directory with 3–4096 same-size JPEG or PNG images from one camera. Choose a new or empty output directory for each run. Use `--video` for ordered frame directories. A video file triggers frame sampling and sequential matching automatically.

```bash
bin/instantmap sfm --gpu 0 -i /data/images -o workspace/results/sparse-only
bin/instantmap gs --gpu 0 -i /data/images -o workspace/results/rgb
bin/instantmap gs --gpu 0 --backend instantpgsr --pgsr-preset full \
    -i /data/images -o workspace/results/planes
bin/instantmap gs --gpu 0 --backend instantpgsr --pgsr-preset fast --zipdepth \
    -i /data/images -o workspace/results/depth
bin/instantmap planes --gpu 0 -i workspace/results/depth \
    -o workspace/maps --views 0 1
```

InstantPGSR uses single-view plane supervision. Fast rotates one supervised camera per update. Full covers every camera in the RGB batch. ZipDepth predicts relative inverse depth from training images, then the trainer fits it to sparse geometry separately for each camera. Low-support views are excluded from this depth loss. Neither path supplies a metric scale.

Both V2 presets penalize depth spread along each ray. Adjust `--pgsr-distortion` from 0 to 10 (default 0.4). Set it to 0 to disable the loss. To change the server default, set `INSTANTPGSR_DISTORTION` before launch. With `--zipdepth`, the separate `--zipdepth-weight` defaults to 0.5 and accepts positive values up to 10.

The workbench exposes both weights for offline reconstruction, phone scans after capture stops, and reruns. The ZipDepth arrows adjust the weight by 0.1. You can type a more precise value. Live previews use InstantGS. Check `pgsr.distortion` and `zipdepth.weight` in `metrics.json` for the applied weights. For the full range, rebuild older extensions with `python3 -B scripts/build_instantpgsr.py` in the configured GPU environment and restart the server.

Each result contains `sparse/0/` in binary COLMAP format and `metrics.json`. Gaussian results include `point_cloud/iteration_<steps>/point_cloud.ply` and `cameras.json`. Keep the hidden `.instantmap/` directory to reopen a model. InstantPGSR additionally writes `planes/first.npz`. The `planes` command uses zero-based camera indices and exports RGB, composited normals, plane distance, opacity, depth and calibration. Use `--all` with enough disk space.

## Start the workbench

```bash
bin/instantmap serve --gpu 0 --input-root /data --port 17501 --phone-port 17502
```

Open the [desktop workbench](http://127.0.0.1:17501/). From **Home**, select **Use photos or video** and choose an image folder or video on the GPU host. Select **SfM only** for cameras and sparse points, or **SfM + 3DGS** to explore new views. Click **Reconstruct**. Video opens **Advanced options** with sequential matching enabled. Results appear above the settings. Click **Save results** to pick an output folder, or select **Save automatically** before running.

Ordinary offline jobs default to InstantGS. Select **SfM + 3DGS** to switch to InstantPGSR.

Phone scans use InstantGS for live RGB previews. When you stop a scan or finish adding views, the full installation defaults to **InstantPGSR Fast**. Change **Phone scan → Offline rebuild** to use Full or InstantGS. The server remembers your choice. If InstantPGSR V2 is unavailable, the service uses InstantGS. Both PGSR presets support optional ZipDepth supervision. Once a PGSR result is ready, switch between RGB, depth and camera-space normals at the same viewpoint. The depth palette adapts to the visible scene as you move. Warm colors are closer and cool colors are farther away within the current view.

After capture, change the trainer and click **Rebuild offline** to recompute poses and Gaussians from the same photos. The live page retains the previous version for comparison. You can add photos from the latest model. Saving a phone model leaves the desktop preview intact.

Enabling ZipDepth automatically blends 16 × 16 local structure supervision with the original pixel loss on supported builds. Use `--zipdepth` alone for this default. For a pixel-only comparison, pass `--zipdepth --zipdepth-patch 0`.

For desktop-only use, add `--no-phone`. Keep the service on a trusted network. A Mac or Linux laptop with Python, OpenSSH and OpenSSL can launch the service over SSH. Replace the host alias and paths with your own. The quoted input path is resolved on the GPU host.

```bash
bin/instantmap connect my-gpu-host --project code/InstantMAP --start --gpu 0 \
    --input-root '~/data' --open
```

Open **Phone scan → Show QR code** and scan the QR code from the same LAN. The phone browser uses HTTPS. For a trusted connection, pass `--cert` and `--key` on the machine serving the phone page. The certificate must cover the advertised address. Use `--phone-interface` or `--phone-ip` if automatic selection picks the wrong network.

Keep the pairing QR code private. The GPU host stores phone photos, session logs and offline models under `workspace/state` by default, even when auto-save is off. Reset clears the current preview and keeps the captured files. Use a separate `--state` directory for test sessions. Inspect your exports before sharing them, particularly image names and any frame or capture data.

## Preview the map on your phone

Tap **Start scan** and allow camera access. Each scan and each new capture round opens a **3DGS** preview of the most recently registered camera. Tap **Cloud** to see the sparse cloud and camera path. Drag to orbit. Allow a few seconds for initialization. The render can lag behind the camera feed.

Expand the preview to keep the viewfinder in a corner. Close it to stop preview requests without interrupting capture. Your choice survives a brief reconnect during the same round. The phone always uploads the original camera image without overlays. For remote setups, update both the desktop bridge and the GPU service.

## Review and exclude views

Click **Quality filter** on the timeline in either workspace. In offline results you can also click the mean PSNR and SSIM under **Reconstruction data**. The count shows how many registered cameras have scores. Click a dip in either curve to inspect its view.

1. Enter a PSNR limit in dB or an SSIM limit. Leave a field blank to ignore it. With both limits set, choose **Either below** or **Both below**. Only scores strictly below the limit match.
2. **Add matches** adds the indicated number to your selection. It skips unscored views and keeps hand-picked ones. Check or uncheck individual rows. You can also select a single timeline view or drag around camera centers in the SfM cloud.
3. **Deselect all** clears the selection. **Exclude selected** opens the checklist. Confirm to rebuild with the remaining images, keeping at least three cameras. During a scan, confirmed exclusions apply when you stop and carry over to subsequent captures. Original photos and saved models remain on disk.

InstantGS and InstantPGSR record the last full-resolution training prediction per camera and store the scores in `.instantmap/quality.json`. These scores can differ from a fresh render of the final model. Cameras without training samples use final renders. Live scores are sampled. A gap on either curve means no score is available. SfM alone has no rendered RGB scores.

## Find views to recapture

If tracking is lost, return to the last tracked view and move sideways with visible details in common. Under **Suggested views**, select a camera to locate it on the timeline and in the sparse cloud. A gap points to a nearby registered camera. In the 3DGS RGB view, a box marks a poorly rendered area when a local score is available. Directions refer to the reference image.

After the offline pass, send a reference from the desktop or tap **Suggested view** on the paired phone. Match that view before moving into the gap. A failed pickup leaves the last good model available.

InstantMAP excludes unlocalized cameras from the reconstruction and keeps the originals for later attempts. Low rendering quality alone never discards a camera. Live estimates use existing sampled RGB errors. After capture, a background check compares renders with the training views. These scores cannot measure unseen surfaces.

## Integrate a component

Load `source scripts/env.sh` on the GPU host before calling Python. The [offline and online SfM interfaces](SFM.md) do not require Torch. The [ZipDepth API](ZIPDEPTH_STANDALONE.md) accepts batched RGB tensors independently of SfM.

```python
from instantmap.system import execute

stats = execute("/data/images", "workspace/my-result", mode="gs",
                backend="instantpgsr", pgsr_preset="fast", zipdepth=True)
print(stats["registered"], stats["zipdepth"]["aligned_views"])
```

Use a fresh interpreter when changing between InstantGS and InstantPGSR. They register native extensions with the same module name. The desktop application manages this automatically. For new trainers, see [the registry and protocol](../instantmap/system/trainers.py).
