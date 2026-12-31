<h1 align="center"><img src="frontend/mark.svg" width="40" height="40" align="center" alt=""> InstantMAP：CUDA 加速的 SfM 及实时 NVS 重建框架</h1>

<p align="center">
  <a href="README.md"><img src="docs/assets/badges/en.svg" alt="English"></a>
  <a href="#安装"><img src="docs/assets/badges/install-zh.svg" alt="安装"></a>
  <a href="#命令行"><img src="docs/assets/badges/cli-zh.svg" alt="命令行"></a>
  <a href="#网页工作台"><img src="docs/assets/badges/web-zh.svg" alt="工作台"></a>
  <a href="LICENSE"><img src="docs/assets/badges/license.svg" alt="Apache-2.0"></a>
</p>

<p align="center">
  <a href="https://github.com/venite-xjc/InstantMAP/raw/refs/heads/main/docs/assets/instantmap-demo.mp4">
    <picture>
      <source media="(prefers-reduced-motion: no-preference)" type="image/avif" srcset="docs/assets/instantmap-demo.avif">
      <img src="docs/assets/instantmap-demo.jpg" width="100%" alt="InstantMAP 离线重建、新视角合成和手机实时扫描演示">
    </picture>
  </a>
</p>
 
InstantMAP 采用 CUDA 重写了 SfM 的关键组件，通过稀疏化图像匹配和早期束调整，在 Mip-NeRF 360 上实现了**亚秒级 SfM**，位姿精度接近 COLMAP。系统同时支持**离线全局重建**和**在线增量建图**。

[![SfM 速度与位姿精度。InstantMAP 在 Mip-NeRF 360 上达到 308.73 FPS，平均每景 0.698 秒。下图对比五个数据集上的位姿 AUC@5°。](docs/assets/benchmark.zh-CN.svg)](docs/assets/benchmark.zh-CN.svg)

FPS 表示 SfM 每秒处理的输入图像数。[评测设置与完整结果](docs/RESULTS.md#中文说明) · [逐场景数据](docs/sfm-benchmarks.csv) · [求解器对比](docs/RESULTS.md#same-matches-different-solvers)

## 新视角渲染

InstantMAP 整合了 [InstantGS](instantmap/instantgs/) 和我们开发的 [InstantPGSR](docs/INSTANTPGSR.md)，只需几秒就能从无位姿图像重建场景，合成新视角。拍摄时还支持**在线增量式 3DGS 重建**，边拍边看渲染效果。

| Mip-NeRF 360 | 每景耗时 ↓ | PSNR ↑ | SSIM ↑ |
|:--|--:|--:|--:|
| **InstantMAP + InstantGS** | **2.56 秒** | **27.51 dB** | **0.821** |
| [InstantGS](https://arxiv.org/html/2612.29510v1)（GT） | 0.60 秒 | 27.32 dB | 0.822 |

表中为[九个场景的平均结果](docs/SCENES.md#instantgs-comparison)。InstantMAP 从原图估计位姿，耗时包含 SfM、数据准备和 1,000 步高斯训练。[InstantGS 论文](https://github.com/jonggul2/InstantGS#results)使用数据集提供的 COLMAP 位姿（GT），仅统计 RTX 5090 上的训练时间。

[![Mip-NeRF 360、DTU 和 Mill 19 的 15 个留出视角渲染，每景标注重建总耗时和平均 PSNR](docs/assets/novel-views.jpg)](docs/assets/novel-views.jpg)

*每景展示一个未参与高斯训练的视角。红色数字为 SfM + GS 总耗时，右侧为该场景留出视角的平均 PSNR。* [15 景数据](docs/render-gallery.csv)

## 开始重建

我们为 InstantMAP 做了一个[交互式工作台](#网页工作台)。导入照片或视频就能离线完成全局重建，也可以[手机扫码连接](#手机实时建图)，边走边看相机轨迹、点云和 3DGS。停拍后可以检查结果、剔除错误视角，再接着补拍。

### 安装

InstantMAP 现已支持在 [Apple 芯片 Mac 上使用 Metal 本地运行](runtime/fast/apple/)。

首次安装请先看[系统依赖与 CUDA 配置](docs/INSTALL.md#中文安装说明)。下面的命令在 **Linux x86-64 GPU 主机** 上安装完整版，需要 Python 3.11、CUDA Toolkit 12.8 和计算能力 ≥ 8.0 的 NVIDIA 显卡。Windows 本机使用 [WSL2](docs/INSTALL.md#windows-本机与远程连接)，使用远程 GPU 时请先 SSH 登录服务器。

```bash
mkdir -p "$HOME/code" "$HOME/data"
git clone https://github.com/venite-xjc/InstantMAP.git "$HOME/code/InstantMAP"
cd "$HOME/code/InstantMAP"
CUDA_VISIBLE_DEVICES=0 bash scripts/bootstrap.sh full
bin/instantmap doctor --gpu 0
```

完整安装会创建 `.venv`，默认编译 **InstantGS 和 InstantPGSR V2**。显卡检查通过后，就可以使用[命令行](#命令行)或[打开工作台](#网页工作台)。

<details>
<summary>只安装 SfM 或启用 ZipDepth</summary>

从下表选一条命令，替换上面的 `bootstrap.sh full` 那一行。

| 用途 | 安装命令 |
|---|---|
| 从照片导出 COLMAP 模型，无需 PyTorch | `bash scripts/bootstrap.sh sfm` |
| AMD ROCm/HIP 离线 SfM（gfx1103/wave32，不含在线/完整版） | `SFM_BACKEND=hip SFM_ROCM_HOME=/opt/rocm SFM_ARCH=gfx1103 bash scripts/bootstrap.sh sfm` |
| 在自己的项目里使用离线和增量 SfM | `bash scripts/bootstrap.sh sfm --with-online` |
| InstantGS、InstantPGSR、网页工作台和手机采集 | `bash scripts/bootstrap.sh full` |
| 完整版加 ZipDepth，使用 PyTorch 推理 | `bash scripts/bootstrap.sh full --with-zipdepth` |
| 完整版加 ZipDepth 和 TensorRT | `bash scripts/bootstrap.sh full --with-tensorrt` |

多卡机器可在安装命令前加 `CUDA_VISIBLE_DEVICES=0` 选择编译目标。其他选项见[安装指南](docs/INSTALL.md#选择安装范围)。

</details>

## 命令行

### 从照片恢复相机位姿

把同一相机拍摄的 3 到 4,096 张 JPEG 或 PNG 照片放到 `~/data/scene/images`，也可以将 `-i` 改成自己的照片目录。照片尺寸应一致，相邻视角应有重叠。输出路径选一个新目录或空目录。

```bash
bin/instantmap sfm -i "$HOME/data/scene/images" -o ./results/garden
```

在 COLMAP 中加载原图目录和 `results/garden/sparse/0` 即可查看结果。目录内含 `cameras.bin`、`images.bin` 和 `points3D.bin`。输出根目录下的 `metrics.json` 记录注册率、重投影误差和各阶段耗时。

### 从新视角浏览场景

完整版的 `gs` 命令在一张显卡上依次完成 SfM 和 InstantGS 训练。除了稀疏模型，还会导出 `cameras.json` 和标准 3DGS 文件 `point_cloud/iteration_<steps>/point_cloud.ply`。

```bash
bin/instantmap gs -i "$HOME/data/scene/images" -o ./results/scene
bin/instantmap gs -i ./walk.mp4 --fps 5 --width 1280 -o ./results/walk
```

视频文件自动启用顺序匹配。对于已按时间顺序命名的帧目录，加上 `--video` 即可。

需要深度和表面法线时，选择 InstantPGSR。已安装 ZipDepth 的用户还可以加上 `--zipdepth` 启用单目深度监督。

```bash
bin/instantmap gs -i "$HOME/data/scene/images" -o ./results/planes \
  --backend instantpgsr --pgsr-preset fast
```

## 网页工作台

在同一视窗中切换相机轨迹、稀疏点云和高斯渲染。拖动时间轴可以回到任意拍摄视角，双击场景可以指定旋转中心。

<a href="docs/assets/workbench-offline.gif"><img src="docs/assets/workbench-offline.gif" width="100%" alt="选择图像目录，运行 SfM 并切换到 3DGS 视图"></a>

### 启动工作台

在 GPU 工作站上安装完整版，将 `--input-root` 指向该机器上已有的目录。

```bash
bin/instantmap serve --gpu 0 --input-root "$HOME/data" --port 17501 --open
```

如果项目安装在远程服务器的 `~/code/InstantMAP`，在 [Mac 或 Linux 客户端的项目目录](docs/INSTALL.md#远程连接)运行下面的命令，把 `my-gpu-host` 换成自己的 SSH 主机名。

```bash
bin/instantmap connect my-gpu-host --start --gpu 0 --input-root '~/data' --open
```

在首页点 **从照片或视频重建**，选中 GPU 主机上的目录或视频，选择 **仅 SfM** 或 **SfM + 3DGS** 后点 **开始重建**。两种流程都可以在 **入门指南** 中随时查看。

### 手机实时建图

1. 打开[工作台](http://127.0.0.1:17501/)，让手机和运行客户端的电脑连到同一网络。
2. 选择 **手机扫描 → 显示连接二维码**。用手机扫码，点 **打开相机** 并授权，在手机上预览取景。若浏览器提供多个后置镜头，点 **切换镜头** 逐个查看。
3. 确认取景后点 **开始采集**，手机才会发送画面。采集中无法切换镜头。下次打开时，浏览器会优先使用上次选定的可用镜头。绕着场景缓慢移动，在 **3DGS** 实时预览小窗中切换到 **点云** 可查看拍摄轨迹。
4. 点击 **停止采集并离线重建**，用全部照片重新优化。发现遗漏时，直接在原手机上点 **补拍**。需要指定参考图时，先在电脑上选中相机，点击 **发送当前帧到手机作参考**。用原镜头和倍率对齐画面，再点 **开始补拍**。如果浏览器无法自动核对，请手动确认。停拍后再次优化。

*拍摄时用 InstantGS 实时预览，停拍后默认用 InstantPGSR 快速档重建。可在「停拍后离线重建」中切换到全量档或 InstantGS。ZipDepth 深度监督按需开启。*

<a href="docs/assets/workbench-phone.gif"><img src="docs/assets/workbench-phone.gif" width="100%" alt="连接手机、实时扫描并对照参考画面补拍"></a>

### 检查与重建

离线重建和手机扫描都支持[手动剔除视角](docs/USAGE.zh-CN.md#检查和剔除视角)。在点云里框选偏离轨迹的相机，或按 PSNR 和 SSIM 筛选低质量画面，核对后再确认剔除。工作台会保留原图，方便[继续补拍](#手机实时建图)或[释放显存后重试](docs/MEMORY.md)。

<a href="docs/assets/workbench-review.gif"><img src="docs/assets/workbench-review.gif" width="100%" alt="框选相机、按画质筛选并核对要剔除的视角后重建"></a>

在 **首页 → 存储目录** 查看和复制 GPU 主机上的实际路径。通过 **历史场景与任务** 打开场景或清理旧数据。保存的场景和手机采集分开管理，永久删除前可以核对目录、文件数和大小。**清除重置** 会保留已保存的文件。请勿公开配对二维码。详见[安全与数据存储](SECURITY.md)。

[完整安装](docs/INSTALL.md#中文安装说明) · [工作台操作与快捷键](docs/USAGE.zh-CN.md) · [显存占用](docs/MEMORY.md)

## 模块设计

InstantMAP 先挑出足以定位相机的可靠轨迹，再把更多观测加回光束法平差（BA）和三角化。在实时模式下，后台基于地图快照做全局纠正，前台继续接收和跟踪新帧。

| 模块 | 功能 |
|---|---|
| [SfM](instantmap/sfm/) | [离线全局重建](instantmap/sfm/offline/)、[在线增量跟踪](instantmap/sfm/online/) 和 COLMAP 导出 |
| [InstantGS](instantmap/instantgs/) | 新视角合成和实时高斯预览 |
| [InstantPGSR](instantmap/instantpgsr/) | 基于平面的几何重建、深度和法线渲染 |
| [ZipDepth](instantmap/zipdepth/) | 可选单目深度估计，支持 PyTorch 和 TensorRT |
| [系统框架](instantmap/system/) | 任务调度、训练器接入、存储、SSH 和手机会话 |
| [前端](frontend/) | 中英文桌面工作台和手机采集页 |

在其他项目中单独调用 SfM，先在终端运行 `source scripts/env.sh`，然后使用 Python 接口。

```python
from instantmap.sfm.offline import reconstruct, write_colmap

model, stats = reconstruct("./images")
print(stats["registered"], model.xyz.shape)
write_colmap(model, "./results/api/sparse/0")
```

[独立 SfM](docs/SFM.md) · [架构与扩展接口](docs/ARCHITECTURE.md) · [InstantPGSR](docs/INSTANTPGSR.md) · [ZipDepth](docs/ZIPDEPTH.md)

<details>
<summary>参与开发、许可与致谢</summary>

[贡献指南](CONTRIBUTING.md)介绍了如何在无 GPU 的机器上运行测试、验证原生组件和打包源码。引用项目时可使用 [CITATION.cff](CITATION.cff) 中的版本信息。

InstantMAP 原创代码采用 [Apache-2.0](LICENSE) 许可证。第三方代码、模型权重和数据集的来源与适用条款见[第三方声明](THIRD_PARTY_NOTICES.md)。

项目使用了 [COLMAP](https://github.com/colmap/colmap)、[CudaSift](https://github.com/Celebrandil/CudaSift)、[InstantGS](https://github.com/jonggul2/InstantGS) 和可选的 [ZipDepth](https://github.com/fabiotosi92/ZipDepth)。感谢 [InstantSfM](https://github.com/cre185/InstantSfM) 和 [PGSR](https://github.com/zju3dv/PGSR) 作者的研究工作。

</details>
