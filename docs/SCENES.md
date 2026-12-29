# InstantMAP · Novel view synthesis

[English README](../README.md) · [中文主页](../README.zh-CN.md) · [Scene measurements](nvs-scenes.csv) · [Timing logs](mip360-raw.tar.gz)

## InstantGS comparison

These are the nine Mip-NeRF 360 scenes in [Tables 9 and 10 of the InstantGS paper](https://arxiv.org/html/2612.29510v1). The reference uses the default InstantGS preset and the [camera poses supplied with the dataset](https://github.com/jonggul2/InstantGS/blob/e2a14b9df502f1dc5222d28f2b1e26707de389a2/scene/dataset_readers.py#L21-L33). InstantMAP recovers the poses from the images and then trains InstantGS. Both methods score novel views. Each scene contributes equally to the mean.

| Scene | InstantMAP PSNR (dB) | Paper PSNR (dB) | InstantMAP SSIM | Paper SSIM |
|:--|--:|--:|--:|--:|
| Bicycle | 25.43 | 25.25 | 0.762 | 0.770 |
| Flowers | 22.71 | 21.97 | 0.647 | 0.631 |
| Garden | 27.17 | 27.12 | 0.843 | 0.857 |
| Stump | 27.09 | 27.14 | 0.791 | 0.800 |
| Treehill | 24.32 | 23.33 | 0.675 | 0.660 |
| Room | 30.65 | 31.07 | 0.908 | 0.916 |
| Counter | 28.56 | 28.46 | 0.904 | 0.901 |
| Kitchen | 30.85 | 30.86 | 0.920 | 0.923 |
| Bonsai | 30.79 | 30.72 | 0.937 | 0.937 |
| **Mean** | **27.51** | **27.32** | **0.821** | **0.822** |

The biggest PSNR gains are on Treehill and Flowers. Room has the largest drop. The comparison includes the effect of recovering camera poses from the images.

## 15 rendered scenes

[![Three rows of five held-out views from Mip-NeRF 360, DTU and Mill 19](assets/novel-views.jpg)](assets/novel-views.jpg)

Each tile shows a camera left out of Gaussian training. Its caption reports the time to recover the cameras, prepare the images and train the Gaussians, followed by PSNR averaged over all test cameras for that scene. The [gallery CSV](render-gallery.csv) records the three timings, test counts, PSNR, SSIM and the zero-based camera index. Each row corresponds to a tile, left to right and top to bottom.

- **[Mip-NeRF 360](https://jonbarron.info/mipnerf360/)** and **[Mill 19](https://meganerf.cmusatyalab.org/)** use the saved v10 Gaussians and their matching single-run scores. The Mip-NeRF 360 comparison table above averages two separate InstantMAP benchmark runs.
- **[DTU](https://roboimagedata.compute.dtu.dk/)** uses InstantMAP with 1,000 InstantGS steps on scans 24, 105, 65 and 110. We registered all 226 frames and held 30 out of Gaussian training. The renders use the full 1,554 × 1,162 images. Each scene was timed once after warm-up on a shared A100.

## From unposed images to a trained scene

All **1,940 images** registered in each run. SfM used every image. InstantGS trained for 1,000 steps and held out every eighth view for rendering evaluation. Across nine scenes, average reconstruction took **2.56 s** and the 246 held-out views scored **27.51 dB PSNR** and **0.821 SSIM** with equal weight per scene.

| Scene | Images | Held out | SfM (s) | Prep (s) | InstantGS (s) | Total (s) | PSNR (dB) | SSIM |
|:--|--:|--:|--:|--:|--:|--:|--:|--:|
| Bicycle | 194 | 25 | 0.633 | 0.088 | 1.673 | 2.395 | 25.427 | 0.762 |
| Bonsai | 292 | 37 | 0.667 | 0.076 | 1.474 | 2.216 | 30.788 | 0.937 |
| Counter | 240 | 30 | 0.514 | 0.031 | 1.772 | 2.317 | 28.557 | 0.904 |
| Flowers | 173 | 22 | 0.607 | 0.046 | 1.915 | 2.568 | 22.708 | 0.647 |
| Garden | 185 | 24 | 0.458 | 0.024 | 2.170 | 2.652 | 27.169 | 0.843 |
| Kitchen | 279 | 35 | 0.695 | 0.050 | 1.789 | 2.535 | 30.846 | 0.920 |
| Room | 311 | 39 | 0.826 | 0.087 | 1.927 | 2.840 | 30.645 | 0.908 |
| Stump | 125 | 16 | 0.429 | 0.117 | 2.350 | 2.896 | 27.090 | 0.791 |
| Treehill | 141 | 18 | 0.498 | 0.146 | 1.933 | 2.577 | 24.317 | 0.675 |
| All | 1940 | 246 | 0.592 | 0.074 | 1.889 | 2.555 | 27.505 | 0.821 |

Times are means of two warm runs per scene on one GPU with SSD inputs. We used quarter-size outdoor and half-size indoor images. Prep is the time left after subtracting the measured SfM and training intervals from the total. Timing excludes resizing, evaluation, export and web transfer.

Run `python3 scripts/plot_showcase.py` to recreate the CSV and print the table from the bundled logs. See the [benchmark notes](BENCHMARK.md) for the underlying measurements. The optional figure generator takes a separate v10 viewer export and requires NumPy and Pillow.

## Camera paths and Gaussian centers

![Camera paths and sparse points above Gaussian centers for Garden, Bonsai and Kitchen](assets/showcase.jpg)

**Top** · The camera centers run from mint to violet in capture order. A few frustums show where the cameras looked. Garden circles a table at several heights. The Bonsai camera sweeps up and down, while Kitchen follows a less regular path over a worktop.

**Bottom** · Sampled Gaussian centers from the same viewpoint. Both rows use the v10 visualization exports. The timing table above reports the separate InstantMAP + InstantGS benchmark.

## 中文说明

第一张表对照 InstantGS 论文表 9 和表 10 的默认档。论文使用数据集提供的 COLMAP 位姿，InstantMAP 从原图恢复位姿后训练 InstantGS。两组结果均按场景等权平均。九景中 Treehill 和 Flowers 的 PSNR 提升最多，Room 的 PSNR 降幅最大。

[15 景渲染图](assets/novel-views.jpg)每格展示一个未参与高斯训练的视角，标注生成该模型的总耗时与该场景留出视角的平均 PSNR。[配套数据](render-gallery.csv)按从左到右、从上到下的顺序记录各阶段耗时、SSIM 和相机编号。Mip-NeRF 360 与 Mill 19 使用已保存的 v10 模型及对应单轮成绩。DTU 四景由 InstantMAP 在共享 A100 上重新测得，226 张图像全部注册，30 张留作渲染评测。

九景对比表采用 InstantMAP 两轮联跑的均值。1,940 张照片全部参与 SfM，高斯训练 1,000 步，每八张留出一张用于渲染评估，共 246 张。可用 `python3 scripts/plot_showcase.py` 从原始记录复算。
