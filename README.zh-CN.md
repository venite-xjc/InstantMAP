<h1 align="center"><img src="frontend/mark.svg" width="40" height="40" align="center" alt=""> InstantMAP：CUDA 加速的 SfM 及实时 NVS 重建框架</h1>

<p align="center"><strong>SfM 仅需 0.698 秒 &nbsp;·&nbsp; 2.56 秒从照片到 3DGS &nbsp;·&nbsp; PSNR 27.51 dB &nbsp;·&nbsp; SSIM 0.821</strong><br>Mip-NeRF 360 &nbsp;·&nbsp; 九个场景平均 &nbsp;·&nbsp; 无需输入相机位姿</p>

<p align="center">
  <a href="README.md">English</a> · <b>简体中文</b>
  <br>
  <a href="#新视角渲染">渲染效果</a> · <a href="#速度与质量">SfM 评测</a> · <a href="#快速开始">快速开始</a> · <a href="#手机实时建图">手机扫描</a> · <a href="docs/INSTALL.md#中文安装说明">安装指南</a>
</p>

InstantMAP 在 Mip-NeRF 360 上成功注册了**全部 1,940 张照片**。单张 A100 预热后，九个场景都能在**一秒内**恢复相机位姿并生成稀疏点云。

InstantMAP 同时支持**离线 SfM** 和**增量式 SfM**。可以导入照片或视频，也可以[用手机扫码](#手机实时建图)，边拍边看相机轨迹和三维地图。

我们把 SfM、[InstantGS](instantmap/instantgs/) 和 [InstantPGSR](instantmap/instantpgsr/) 整合进同一套框架。你可以单独导出 COLMAP 模型，用 InstantGS 实时浏览 3DGS 场景，或用 InstantPGSR 渲染彩色图、深度图和法线图。

## 新视角渲染

InstantMAP 从照片估计位姿，[InstantGS 论文](https://arxiv.org/html/2612.29510v1)使用数据集提供的 [COLMAP 位姿](https://github.com/jonggul2/InstantGS/blob/e2a14b9df502f1dc5222d28f2b1e26707de389a2/scene/dataset_readers.py#L21-L33)（GT）。在 Mip-NeRF 360 的 246 个留出视角上，九景平均 PSNR 比论文默认配置高 **0.19 dB**，SSIM 低 **0.001**。

| 重建方式 | 平均每景耗时 | PSNR ↑ | SSIM ↑ |
|:--|:--|--:|--:|
| **InstantMAP + InstantGS** | **2.56 秒** · SfM + GS | **27.51 dB** | **0.821** |
| InstantGS（GT） | 0.60 秒 · 仅 GS | 27.32 dB | 0.822 |
| InstantGS Quality（GT） | 2.41 秒 · 仅 GS | 28.17 dB | 0.834 |

两边使用相同的评测分辨率，每 8 张照片留出 1 张评估渲染质量。[论文](https://github.com/jonggul2/InstantGS#results)只统计 RTX 5090 上的训练时间。我们的[联合重建](docs/SCENES.md)包括 SfM、数据准备和 1,000 步高斯训练。页首的 0.698 秒来自独立 SfM 测试。

[![Mip-NeRF 360、DTU 和 Mill 19 的 15 个留出视角渲染，图下标注每景重建总耗时和平均 PSNR](docs/assets/novel-views.jpg)](docs/assets/novel-views.jpg)

*Mip-NeRF 360、DTU 和 Mill 19 共 15 个场景，每景展示一个留出视角。绿色数字为该次 SfM + GS 总耗时，右侧为该场景的平均 PSNR。*

[查看大图](docs/assets/novel-views.jpg) · [15 景数据](docs/render-gallery.csv) · [与 InstantGS 逐场景对比](docs/SCENES.md#instantgs-comparison)

## 速度与质量

从读入图像到生成稀疏模型，COLMAP 在 Mip-NeRF 360 上平均每景用时 **542.58 秒**，InstantMAP 用时 **0.698 秒**，加速 **777 倍**。在 Mip-NeRF 360 和 DTU 两组数据上，2,795 张图像全部注册成功。

![Mip-NeRF 360 平均重建耗时与五组公开数据集的相机位姿精度 AUC@5°](docs/assets/benchmark.zh-CN.svg)

<details>
<summary>如果两个求解器使用完全相同的匹配，速度相差多少？</summary>

给两个求解器输入同一批经过几何验证的匹配，去掉数据库读写耗时，InstantMAP 在 Mip-NeRF 360 上平均每景只需 **0.318 秒**。

| 数据集 | InstantSfM | InstantMAP | 加速比 | InstantMAP 位姿 AUC@5° |
|---|---:|---:|---:|---:|
| Mip-NeRF 360 | 37.384 秒 | **0.318 秒** | **117×** | 94.83 |
| DTU | 17.301 秒 | **0.137 秒** | **126×** | 96.02 |

</details>

[评测设置与完整结果](docs/RESULTS.md) · [逐场景数据](docs/sfm-benchmarks.csv) · [求解器耗时](docs/sfm-solver.csv)

## 重建工作台

在同一视窗中切换相机轨迹、稀疏点云和高斯渲染。拖动时间轴可以回到任意拍摄视角，双击场景可以指定旋转中心。

| [离线重建](docs/assets/workbench.jpg) | [手机实时建图](docs/assets/workbench-live.png) |
|:--|:--|
| [![Garden 的相机位姿和稀疏点云](docs/assets/workbench.jpg)](docs/assets/workbench.jpg) | [![手机扫描、拍摄提示和停拍重建设置](docs/assets/workbench-live.png)](docs/assets/workbench-live.png) |

离线重建和手机扫描都支持[手动剔除视角](docs/USAGE.zh-CN.md#检查和剔除视角)。在点云里框选偏离轨迹的相机，或按 PSNR 和 SSIM 筛选低质量画面，核对后再确认剔除。工作台会保留原图，方便[继续补拍](#手机实时建图)或[释放显存后重试](docs/MEMORY.md)。

## 快速开始

首次安装请先看[系统依赖与 CUDA 配置](docs/INSTALL.md#中文安装说明)。下面的命令在 **Linux x86-64 GPU 主机** 上安装完整版，需要 Python 3.11、CUDA Toolkit 12.8 和计算能力 ≥ 8.0 的 NVIDIA 显卡。Windows 本机使用 [WSL2](docs/INSTALL.md#windows-本机与远程连接)，使用远程 GPU 时请先 SSH 登录服务器。

```bash
mkdir -p "$HOME/code" "$HOME/data"
git clone https://github.com/venite-xjc/InstantMAP.git "$HOME/code/InstantMAP"
cd "$HOME/code/InstantMAP"
CUDA_VISIBLE_DEVICES=0 bash scripts/bootstrap.sh full
bin/instantmap doctor --gpu 0
```

完整安装会创建 `.venv`，默认下载 InstantGS 并编译 **InstantGS 和 InstantPGSR V2**。安装后可以直接[打开工作台](#手机实时建图)或在命令行重建。只需要 SfM 或想启用 ZipDepth 时，**替换上面的 `bootstrap.sh full` 那一行**，从下表选一条即可。

| 用途 | 安装命令 |
|---|---|
| 从照片导出 COLMAP 模型，无需 PyTorch | `bash scripts/bootstrap.sh sfm` |
| 在自己的项目里使用离线和增量 SfM | `bash scripts/bootstrap.sh sfm --with-online` |
| InstantGS、InstantPGSR、网页工作台和手机采集 | `bash scripts/bootstrap.sh full` |
| 完整版加 ZipDepth，使用 PyTorch 推理 | `bash scripts/bootstrap.sh full --with-zipdepth` |
| 完整版加 ZipDepth 和 TensorRT | `bash scripts/bootstrap.sh full --with-tensorrt` |

多卡机器可在安装命令前加 `CUDA_VISIBLE_DEVICES=0` 选择编译目标。其他选项见[安装指南](docs/INSTALL.md#选择安装范围)。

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

视频文件自动启用顺序匹配。对于已按时间顺序命名的帧目录，加上 `--video` 即可。想同时查看深度和法线，可以使用 `gs --backend instantpgsr`，再按需加上 `--zipdepth` 启用单目深度监督。

## 手机实时建图

*拍摄时用 InstantGS 实时预览，停拍后默认用 InstantPGSR 快速档重建。可在「停拍后重建」中切换到全量档或 InstantGS。ZipDepth 深度监督按需开启。*

在 GPU 工作站上安装完整版，将 `--input-root` 指向该机器上已有的目录。

```bash
bin/instantmap serve --gpu 0 --input-root "$HOME/data" --port 17501 --open
```

如果项目安装在远程服务器的 `~/code/InstantMAP`，在 [Mac 或 Linux 客户端的项目目录](docs/INSTALL.md#远程连接)运行下面的命令，把 `my-gpu-host` 换成自己的 SSH 主机名。

```bash
bin/instantmap connect my-gpu-host --start --gpu 0 --input-root '~/data' --open
```

1. 打开[工作台](http://127.0.0.1:17501/)，让手机和运行客户端的电脑连到同一网络。
2. 选择 **手机扫描 → 显示连接二维码**。用手机扫码，点 **开始扫描** 并允许浏览器使用相机。
3. 绕着场景缓慢移动。手机会打开 **3DGS** 实时预览小窗，切换到 **点云** 可查看拍摄轨迹。
4. 点击 **停止采集并离线重建**，用全部照片重新优化。发现遗漏时点 **补拍新视角**，接着原场景采集，停拍后再次优化。

在首页点 **从照片或视频重建**，选中 GPU 主机上的目录或视频，选择 **仅 SfM** 或 **SfM + 3DGS** 后点 **开始重建**。两种流程都可以在 **入门指南** 中随时查看。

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

## 参与开发与许可

[贡献指南](CONTRIBUTING.md)介绍了如何在无 GPU 的机器上运行测试、验证原生组件和打包源码。引用项目时可使用 [CITATION.cff](CITATION.cff) 中的版本信息。

InstantMAP 原创代码采用 [Apache-2.0](LICENSE) 许可证。第三方代码、模型权重和数据集的来源与适用条款见[第三方声明](THIRD_PARTY_NOTICES.md)。

## 致谢

项目使用了 [COLMAP](https://github.com/colmap/colmap)、[CudaSift](https://github.com/Celebrandil/CudaSift)、[InstantGS](https://github.com/jonggul2/InstantGS) 和可选的 [ZipDepth](https://github.com/fabiotosi92/ZipDepth)。感谢 [InstantSfM](https://github.com/cre185/InstantSfM) 和 [PGSR](https://github.com/zju3dv/PGSR) 作者的研究工作。
