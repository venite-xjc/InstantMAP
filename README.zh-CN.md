<h1 align="center">InstantMAP：CUDA加速的SfM及实时NVS重建框架</h1>

<h3 align="center">SfM 现在可以在一秒内实现了！</h3>

<p align="center">
  <img src="docs/assets/banner.svg" width="100%" alt="InstantMAP 相机轨迹与三维点云">
</p>

<p align="center">
  <a href="README.md">English</a> · <b>简体中文</b>
  <br>
  <a href="docs/INSTALL.md#中文安装说明">安装指南</a> · <a href="#快速开始">快速开始</a> · <a href="#速度与质量">速度与质量</a> · <a href="#手机实时建图">手机实时建图</a> · <a href="#模块设计">模块设计</a>
</p>

**InstantMAP** 同时支持离线和增量式 SfM，现已加入 **InstantPGSR** 的训练与渲染支持。用手机扫码连接[工作台](#手机实时建图)，就能扫描任意场景，边拍边建图，实时查看相机轨迹和三维重建结果。

给 InstantMAP 一组照片或一段视频，无需预先提供相机位姿，几秒内就能重建三维场景。你可以从命令行导出 **COLMAP** 稀疏模型，用 **InstantGS** 从新视角浏览场景，或用 **InstantPGSR** 渲染彩色图、深度图和法线图。

离线重建和手机扫描都支持[手动剔除视角](docs/USAGE.zh-CN.md#检查和剔除视角)。在 SfM 点云中框选偏离轨迹的相机，或按 PSNR、SSIM 筛选低质量画面。逐帧核对后，用剩余照片重新建图，原图会保留。

[![InstantMAP 英文工作台中的 Garden 轨迹、稀疏点云与分阶段耗时](docs/assets/workbench.jpg)](docs/assets/workbench.jpg)

*Garden · 185 张照片，32,023 个稀疏点。切到 [3DGS 视图](docs/assets/workbench-gs.jpg) 看同一次重建的 175 万个高斯。*

[场景图集](docs/SCENES.md) · [软件引用](CITATION.cff) · [Apache-2.0](LICENSE)

## 速度与质量

在单张 A100 上，InstantMAP 平均只用 **0.698 秒** 就能完成一个 Mip-NeRF 360 场景的 SfM。Mip-NeRF 360 和 DTU 共 24 个场景，预热后每个场景都在一秒内完成，**2,795 张图全部注册**。

![七种方法的平均耗时与五组数据集的位姿精度](docs/assets/benchmark.zh-CN.svg)

上图从读图开始计时。InstantMAP 直接输出相机和稀疏点云。[VGGT-μ](https://github.com/davnords/vggt-mu) 和 [VGGT-Ω](https://github.com/facebookresearch/vggt-omega) 只预测相机。其余四种方法使用 COLMAP GPU SIFT 全图对匹配，再分别建图。下图比较位姿精度，越高越好。

**用完全相同的匹配，求解器本身有多快？** 去掉特征提取、匹配和数据库读写，InstantMAP 在两组数据上都比 InstantSfM 快 100 倍以上。

| 数据集 | InstantSfM | InstantMAP | 加速比 | InstantMAP 位姿 AUC@5° |
|---|---:|---:|---:|---:|
| Mip-NeRF 360 | 37.384 秒 | **0.318 秒** | **117×** | 94.83 |
| DTU | 17.301 秒 | **0.137 秒** | **126×** | 96.02 |

[评测设置与完整结果](docs/RESULTS.md) · [逐场景数据](docs/sfm-benchmarks.csv) · [求解器耗时](docs/sfm-solver.csv)

## 从相机轨迹到新视角

![Garden、Bonsai、Kitchen 的相机轨迹、稀疏点云与高斯中心](docs/assets/showcase.jpg)

*上排是相机轨迹和稀疏点云。下排从相同角度展示高斯中心采样。图像来自 v10 的场景导出。*

另一轮 InstantMAP 与 InstantGS 联跑覆盖 Mip-NeRF 360 全部九个场景。每八张留一张评估新视角，共 246 张。

| SfM | 准备与衔接 | InstantGS | 平均总耗时 | PSNR | SSIM |
|---:|---:|---:|---:|---:|---:|
| 0.592 秒 | 0.074 秒 | 1.889 秒 | **2.56 秒** | **27.51 dB** | **0.821** |

[九场景逐项结果](docs/SCENES.md) · [Garden 渲染图](docs/assets/view.zh-CN.jpg) · [原始测评记录](docs/mip360-raw.tar.gz)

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

<picture>
  <source media="(prefers-color-scheme: dark)" srcset="docs/assets/workbench-live-dark.png">
  <img src="docs/assets/workbench-live.png" width="100%" alt="InstantMAP 手机扫描界面，右侧提供停拍重建设置和拍摄提示">
</picture>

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

在首页点 **从照片或视频重建**，选中 GPU 主机上的目录或视频，选择 **仅 SfM** 或 **SfM + 3DGS** 后点 **开始重建**。两种流程都可以在 **入门指南** 中随时查看。双击三维视图可以指定旋转中心，拖动时间轴可以回到任意拍摄视角。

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
