# InstantPGSR V1 · 历史版本

此页保留第一版的实验记录。当前版本请参阅 [V2 使用说明](INSTANTPGSR.md)。如需复现 V1，构建时加 `--v1`，再指定 `export INSTANTPGSR_LIB="$PWD/workspace/pgsr/lib-v1"`。

InstantMAP 的可选离线训练器。它从无位姿图片或视频生成 COLMAP 模型、标准 SH3 高斯 PLY，以及可选视角的平面图。默认训练器、上游 InstantGS 源码和手机实时重建保持原样。

## 构建与运行

在 Linux NVIDIA GPU 主机上完成 [完整环境安装](INSTALL.md)，再从项目根目录运行以下命令。构建脚本读取固定版 [InstantGS e2a14b9](https://github.com/jonggul2/InstantGS/tree/e2a14b9df502f1dc5222d28f2b1e26707de389a2) 的源文件，在 `workspace/pgsr/build-src` 中生成独立副本，只向 `workspace/pgsr/lib-v1` 发布扩展。更换系统、Torch、CUDA 或 GPU 架构后请重新编译。

```bash
if [ -f .env ]; then source .env; fi
source scripts/env.sh
CUDA_VISIBLE_DEVICES=0 python3 -B scripts/build_instantpgsr.py --v1
export INSTANTPGSR_LIB="$PWD/workspace/pgsr/lib-v1"
bin/instantmap gs --gpu 0 --backend instantpgsr -i /data/scene/images -o /data/results/pgsr
```

网页的离线「SfM + 3DGS」面板在检测到扩展后提供 InstantPGSR。切换时只重建离线进程，第一次运行包含模块加载时间。旧服务需更新后端并重新启动才能提供选择器。现有的多视图飞点过滤选项 `--geometry` 只支持 InstantGS。此版不包含 PGSR 多视图损失、网格提取或实时平面训练。

## 平面和监督

实现参考 PGSR 的[高斯法线](https://github.com/zju3dv/PGSR/blob/de24f1a38b350387e8d8fe381b2cd70c1ae946e7/scene/gaussian_model.py#L145-L158)、[渲染入口](https://github.com/zju3dv/PGSR/blob/de24f1a38b350387e8d8fe381b2cd70c1ae946e7/gaussian_renderer/__init__.py#L136-L180)和[单视图损失](https://github.com/zju3dv/PGSR/blob/de24f1a38b350387e8d8fe381b2cd70c1ae946e7/train.py#L177-L196)。实现为独立的 CUDA 训练路径，沿用 InstantGS 的 1,000 步训练、相机更新和图像分辨率日程。具体实现见 [CUDA](../instantmap/instantpgsr/native/z_planes.cu) 和[优化器接入](../scripts/build_instantpgsr.py)。

1. 每个高斯取旋转矩阵中最短尺度对应的轴，翻转为朝向相机的单位法线 n。对相机坐标中的中心 p 计算 d = |n·p|。平面穿过高斯中心，最短轴有额外的压缩梯度，尺度仍可训练。
2. 复用 RGB 的投影、分块、深度顺序及滤波后不透明度。几何在独立 CUDA 核中以 FP32 进行前向合成。令 w 为透射率乘不透明度，N = Σwn，D = Σwd，A = Σw。对针孔射线 r = [(u−cx)/fx, (v−cy)/fy, 1] 求 z = D / (−N·r)。当分母不超过 1e−5 或 D 非正时写 0。
3. 由三维点 z r 的水平和竖直中心差分叉积得到单位法线 nᶻ。几何损失为图像边缘加权的 |N − stopgrad(A) nᶻ| 的逐通道 L1 和。梯度从 nᶻ 回到邻域 z，再经 D、N 和合成权重回到高斯位置、尺度、旋转和不透明度。没有外部深度标签，也没有跨视角 patch 或 NCC。低覆盖区域和无效邻域不参与损失。
4. 训练用单个批内视角，轮换 4×4 分区，每次约 1/16 画面。保留当前分辨率的真实相邻像素。第 234 步开始每 6 步一次，默认 128 次，法线权重 0.010。最短轴正则随可见高斯的优化更新施加，梯度系数按批大小、高斯总数和场景尺度归一化。权重和采样频率针对短训练日程调整，与官方长训练日程不同。程序记录 `metrics.json` 中的 `pgsr` 配置，`draws` 是提交次数，可能包含缓冲区溢出后的重放。

可在启动进程前设置 `INSTANTPGSR_INTERVAL`、`INSTANTPGSR_NORMAL` 和 `INSTANTPGSR_FLATTEN`，默认分别为 6、0.010、1.0。增大间隔可减少几何计算，设法线权重为 0 关闭几何图块损失，设压缩系数为 0 关闭最短轴正则。

## 导出与使用

标准 PLY 中保留旋转与尺度。平面可直接从二者重算。与标准 3DGS 一样，PLY 的 nx、ny、nz 仅为占位字段。默认额外保存首个相机的 `planes/first.npz`。可从已保存结果按 `cameras.json` 中从 0 开始的索引补渲染，不需重新训练。

```bash
bin/instantmap planes -i /data/results/pgsr -o /data/results/maps --gpu 0 --views 0 5 10
```

用 `--all` 替换 `--views 0 5 10` 可逐个导出全部视角。每张 1558×1038 的未压缩 NPZ 约 44 MB。必须选择新的或空的输出目录。

| NPZ 字段 | 格式与坐标 |
| --- | --- |
| rgb | uint8，3×H×W，去畸变后的 RGB |
| normal | FP32，3×H×W，相机坐标中的合成法线 N，未单位化 |
| distance、alpha | FP32，H×W，分别为 D 与 A |
| depth | FP32，H×W，光轴方向深度 z。无效处为 0，尺度由 SfM 决定，无法保证以米为单位 |
| image_name、w2c、intrinsics | 文件主名、3×4 世界到相机变换和 [fx,fy,cx,cy] |

在 Python 中，先调用 `instantmap.instantpgsr.activate()`，再加载联合重建和训练器。训练返回场景上的 `render_planes(scene, camera)` 提供完整分辨率的 CUDA 张量。反向传播已集成到原生优化器，导出接口只负责前向渲染。

## Mip-NeRF 360 实测

评测将室外图像宽高缩至原图的 1/4，室内缩至 1/2。预先把数据放在本地盘可减少网络盘抖动。

在一张共享 A100-SXM4-80GB 上，两种方法分别使用独立进程加载原版和独立编译的扩展，预热后交替运行。没有同时运行两种计时方法。SfM 使用全部图片，按文件名排序，每 8 张抽 1 张留出，不参与高斯训练。9 个场景共 1,940 个注册相机，246 个留出视角。各场景耗时取 3 次中位数，画质取 3 次平均，再按场景等权平均。[逐场景结果](instantpgsr.csv) 包含计时及独立几何评测。

| 指标 | InstantGS | InstantPGSR |
| --- | ---: | ---: |
| 高斯优化 | 3.151 s | 3.501 s |
| SfM 与训练计算时间 | 4.244 s | 4.652 s |
| 留出 PSNR | 27.509 dB | 27.477 dB |
| 留出 SSIM | 0.82086 | 0.81867 |
| 稀疏深度相对偏差 | 1.212% | 1.049% |
| 法线夹角 | 72.33° | 69.27° |

共享 GPU 负载变化会影响时间，计时不含评测和导出。几何另跑一次，两个训练器共用平面扩展，基线关闭几何损失。每场景选 3 个留出视角，要求 A 至少 0.5。深度偏差是渲染 z 与本次 SfM 轨迹中可见稀疏点深度的绝对相对误差中位数。法线夹角是渲染法线与深度反算法线的夹角中位数。两者衡量内部一致性，缺少独立几何真值。法线误差仍大，尤其在草木、细杆和物体边界处。
