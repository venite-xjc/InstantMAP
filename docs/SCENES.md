# Mip-NeRF 360 · From camera poses to Gaussians

[English README](../README.md) · [中文主页](../README.zh-CN.md) · [CSV](nvs-scenes.csv) · [Timing logs](mip360-raw.tar.gz)

![Camera paths and sparse points above Gaussian centers for Garden, Bonsai and Kitchen](assets/showcase.jpg)

**Top** · The camera centers run from mint to violet in capture order. A few frustums show where the cameras looked. Garden circles a table at several heights. The Bonsai camera sweeps up and down, while Kitchen follows a less regular path over a worktop.

**Bottom** · Sampled Gaussian centers from the same viewpoint. Both rows use the v10 visualization exports. The table below reports the separate InstantMAP + InstantGS benchmark.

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

## 中文说明

上排展示稀疏点云和相机轨迹。相机中心按拍摄顺序从薄荷绿渐变到紫色，线框标出部分相机的朝向。下排从相同视角展示采样后的高斯中心。两排均来自 v10 的可视化导出。

上表单独统计 InstantMAP 与 InstantGS 的联跑结果。每轮 1,940 张照片全部参与 SfM，全部注册成功。高斯训练 1,000 步，每八张留一张用于渲染评估，共 246 张。每个场景预热后跑两次，先取两次均值，再对九个场景等权平均。Prep 为总时间扣除实测 SfM 与训练耗时后的准备和衔接时间。复算命令为 `python3 scripts/plot_showcase.py`。
