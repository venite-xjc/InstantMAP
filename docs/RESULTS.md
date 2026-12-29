# InstantMAP benchmarks

[English](../README.md) · [简体中文](../README.zh-CN.md) · [Per-scene data](sfm-benchmarks.csv) · [Matched-input timing](sfm-solver.csv)

## From images to cameras

We evaluate **53 scenes and 5,515 images** on an NVIDIA A100-SXM4 80 GB, with equal weight per scene. The timings cover image loading through camera recovery after warm-up. They exclude export, Gaussian training and visualization.

- **InstantMAP** uses the V35 front end and returns cameras, tracks and a sparse model in memory.
- **VGGT-μ** and **VGGT-Ω** predict cameras for every input. We time image loading, preprocessing, inference and the return of camera matrices to the CPU. Coverage counts output poses. No dense reconstruction or geometric verification is included.
- **FastMap, InstantSfM, GLOMAP and COLMAP** use the measured exhaustive COLMAP GPU SIFT front end plus the respective mapping time. These totals include differences in matching work. COLMAP uses its incremental mapper.

### SfM throughput on Mip-NeRF 360

FPS counts input images processed per second. We divide all 1,940 images by the sum of the nine scene times, using the [unrounded measurements](sfm-benchmarks.csv). The 777× speedup over COLMAP includes matching. The [solver comparison](#same-matches-different-solvers) gives both systems identical correspondences.

| Method | FPS ↑ | Seconds per scene ↓ |
|:--|--:|--:|
| **InstantMAP** | **308.73** | **0.698** |
| VGGT-μ | 36.45 | 5.913 |
| VGGT-Ω | 5.73 | 37.606 |
| FastMap | 0.95 | 227.092 |
| InstantSfM | 0.60 | 360.165 |
| GLOMAP | 0.49 | 440.193 |
| COLMAP | 0.40 | 542.583 |

### Time per scene in seconds ↓

| Dataset | Scenes | Images | InstantMAP | VGGT-μ | VGGT-Ω | FastMap | InstantSfM | GLOMAP | COLMAP |
|:--|--:|--:|--:|--:|--:|--:|--:|--:|--:|
| Mip-NeRF 360 | 9 | 1940 | **0.698** | 5.913 | 37.606 | 227.092 | 360.165 | 440.193 | 542.583 |
| DTU | 15 | 855 | **0.284** | 1.619 | 5.411 | 75.686 | 51.154 | 59.209 | 68.509 |
| ETH3D | 11 | 416 | **0.178** | 1.188 | 2.787 | 39.792 | 33.910 | 31.288 | 27.110 |
| KITTI | 11 | 1408 | **0.466** | 1.139 | 12.157 | 95.184 | 84.865 | 111.457 | 157.023 |
| 7-Scenes | 7 | 896 | **0.340** | 2.000 | 12.842 | 54.884 | 43.299 | 41.445 | 53.098 |

### Pose AUC@5° ↑

| Dataset | Scenes | Images | InstantMAP | VGGT-μ | VGGT-Ω | FastMap | InstantSfM | GLOMAP | COLMAP |
|:--|--:|--:|--:|--:|--:|--:|--:|--:|--:|
| Mip-NeRF 360 | 9 | 1940 | 94.85 | 55.40 | 79.07 | 97.32 | 91.69 | 97.15 | **97.80** |
| DTU | 15 | 855 | 96.02 | 40.36 | 61.71 | 38.30 | 82.87 | **96.62** | 96.55 |
| ETH3D | 11 | 416 | 66.81 | 49.49 | 74.16 | 59.90 | 58.51 | 49.01 | **80.59** |
| KITTI | 11 | 1408 | 54.43 | 48.85 | 53.59 | 50.74 | 24.09 | 50.29 | **56.46** |
| 7-Scenes | 7 | 896 | 29.58 | 24.58 | **45.15** | 23.48 | 26.25 | 30.06 | 33.91 |

For each ordered pair, take the larger of the relative rotation error and the translation direction error in degrees. Average `max(0, 1 − error / 5)` over all pairs and multiply by 100. Missing pairs contribute zero. ETH3D uses undistorted images. KITTI and 7-Scenes use 128 frames per sequence or scene. InstantMAP registered 371 of 416 images on ETH3D and every image on the other four sets.

### Evaluate a COLMAP model

Run the following in Bash from a built checkout. Choose a new output directory. The reference model is only used for scoring.

```bash
source scripts/env.sh
bin/instantmap sfm -i /data/garden/images -o workspace/garden
python runtime/fast/evaluate.py workspace/garden /data/garden/sparse/0
```

The evaluator matches filenames, reports coverage counts and scores AUC@5° over the full reference set. It uses a similarity alignment for camera center and rotation errors on the shared views. Compare at least three registered cameras. See the [benchmark notes](BENCHMARK.md) for the timing protocol.

### Learned camera evaluation

We rescored the archived [VGGT-Ω](https://github.com/facebookresearch/vggt-omega) 1B 512 camera runs with their original wall times. We ran [VGGT-μ](https://github.com/davnords/vggt-mu) 1.1.2 with its 256-pixel loader and default `predict` settings. Each model used PyTorch 2.8.0+cu128, four CPU threads and a warm-up on the first 16 Garden images. Loading weights is outside the timer. A scene is processed in a single call, in filename order.

Run `python3 scripts/plot_sfm.py` to regenerate both language versions of the chart from [371 per-scene records](sfm-benchmarks.csv). Run `python3 scripts/plot_showcase.py` to rebuild the [nine-scene table](SCENES.md) from the bundled logs.

## Same matches, different solvers

We feed the same verified correspondences to InstantSfM and InstantMAP. The [48 solver records](sfm-solver.csv) exclude feature extraction, matching, database loading and export. Ratios use the unrounded per-scene means.

| Dataset | InstantSfM | InstantMAP | Speedup | InstantSfM AUC@5° | InstantMAP AUC@5° |
|:--|--:|--:|--:|--:|--:|
| Mip-NeRF 360 | 37.384 s | 0.318 s | **117×** | 87.55 | **94.83** |
| DTU | 17.301 s | 0.137 s | **126×** | 66.91 | **96.02** |

## Novel views

The separate [InstantGS evaluation](BENCHMARK.md) uses all input images for SfM and holds out every eighth view for rendering evaluation. The RGB trainer runs 1,000 steps. On Mip-NeRF 360, the nine-scene mean was **2.56 s** for SfM and Gaussian training, **27.51 dB** PSNR and **0.821** SSIM. This earlier joint run and the V35 SfM benchmark were timed separately. The [per-scene results](mip360.csv) include both runs of the joint pipeline averaged per scene.

## 中文说明

本次汇总涵盖 5 组数据集、53 个场景、5,515 张图像。InstantMAP 使用 V35 自带前端，输出相机和稀疏模型。VGGT-μ（本次新测）与 VGGT-Ω（历史实测耗时、重新评分）从读图计时到相机矩阵返回 CPU，只预测相机位姿，不做稠密重建。其余四种组合使用 COLMAP GPU SIFT 全图对匹配的实测时间，加上各自的建图时间。COLMAP 指增量式建图，GLOMAP 指全局建图。单张 A100 80 GB 预热后按场景等权平均，不计导出、3DGS 和网页传输。Mip-NeRF 360 上的 777 倍来自 542.58 秒与 0.698 秒的比值。

[速度图](assets/benchmark.zh-CN.svg)中的 FPS 表示 SfM 每秒处理的输入图像数，用 Mip-NeRF 360 的 1,940 张图像除以九个场景的总耗时。柱长采用对数刻度。右侧的每景耗时为九个场景的算术平均值。

位姿精度按数据集比较 AUC@5°。每对相机取旋转和相对平移方向角误差中的较大值，计算 0 到 5° 范围内的准确率曲线下面积，满分 100，漏注册的相机对计零。ETH3D 使用去畸变图像，KITTI 和 7-Scenes 每段选 128 帧。

单独对比求解器时，两者使用相同的几何匹配，不计读库。Mip-NeRF 360 和 DTU 上，InstantMAP 的平均求解时间分别为 0.318 秒和 0.137 秒。新视角合成指标来自另一轮 [SfM 与 InstantGS 联跑](BENCHMARK.md)，训练 1,000 步，每八张留出一张评估渲染质量。
