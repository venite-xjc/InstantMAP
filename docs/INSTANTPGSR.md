# InstantPGSR V2

InstantPGSR V2 随 InstantMAP 完整版安装，从无位姿图片或视频生成 COLMAP 模型、标准 SH3 高斯 PLY 和平面图。手机停拍后默认使用快速档，普通离线任务仍默认使用 InstantGS。

## 构建与运行

在 Linux NVIDIA GPU 主机上完成 [完整环境安装](INSTALL.md)。完整安装已自动构建 V2。升级已有安装可单独执行下面的构建命令。构建脚本读取固定版 [InstantGS e2a14b9](https://github.com/jonggul2/InstantGS/tree/e2a14b9df502f1dc5222d28f2b1e26707de389a2) 的源文件，在 `workspace/pgsr/build-src` 中生成独立副本，只向 `workspace/pgsr/lib` 发布扩展。更换系统、Torch、CUDA 或 GPU 架构后请重新编译。

```bash
if [ -f .env ]; then source .env; fi
source scripts/env.sh
CUDA_VISIBLE_DEVICES=0 python3 -B scripts/build_instantpgsr.py
bin/instantmap gs --gpu 0 --backend instantpgsr --pgsr-preset fast -i /data/scene/images -o /data/results/pgsr
bin/instantmap gs --gpu 0 --backend instantpgsr --pgsr-preset full -i /data/scene/images -o /data/results/pgsr-full
```

### 选择训练模式

| 模式 | 平面监督 | 默认的法线损失权重 |
| --- | --- | ---: |
| fast（默认） | 每次参数更新都从 RGB 批次中轮换一台相机，覆盖该图的整个训练分辨率 | 0.015 |
| full | 每次参数更新覆盖 RGB 批次的全部相机，各自做整图监督 | 0.010 |

两档沿用 1,000 步训练计划，循环共执行 999 次带梯度的参数更新，随后收尾。每次更新都计算几何损失。全图指训练日程当前分辨率，保留 InstantGS 的粗到细训练。各相机之间没有几何匹配损失。

网页的离线「SfM + 3DGS」面板在检测到扩展后提供 InstantPGSR 和两个模式。切换时只重建离线进程，第一次运行包含模块加载时间。旧服务需更新后端并重新启动才能提供选择器。现有的多视图飞点过滤选项 `--geometry` 只支持 InstantGS。此版不包含 PGSR 多视图损失、网格提取或实时平面训练。

### 手机采集与可视化

「手机扫描 → 停拍后离线重建」默认选择 InstantPGSR Fast，可改为 Full 或 InstantGS，服务端会记住选择。首次采集和补拍都沿用实时 InstantGS，停止后使用所选训练器从全部原图重建。每轮可单独选择。从 0.7 起，手机停拍的 PGSR 与 InstantGS 共用基于稀疏点的自由空间和投影尺寸约束。第 380、570、740、865、935 步对空域冲突高斯降低透明度并限制过大尺度，可用 `INSTANTMAP_GUARD=0` 关闭。这项筛查没有引入 PGSR 跨视角匹配损失，与命令行 `--geometry` 分开配置。保存输出会保留 `planes/first.npz` 和可供重开的 `.instantmap/`。

在工作台打开当前、上版或保存的 PGSR 模型，可在同一相机下切换 RGB、深度和法线。几何视图使用当前相机重新渲染，和首帧导出图互相独立。深度使用沿相机 Z 轴的场景深度，每次渲染时，按当前画面内有效深度的第 2 和第 98 百分位设定范围，并在对数尺度上全图统一归一化，近处暖、远处冷。不同视角的颜色表示各自画面中的相对远近。法线在相机坐标系内归一化，XYZ 映射到 RGB。透明度低于 0.5 或深度无效的像素以黑色显示。

## 可选单目监督

Fast 和 Full 均支持 [ZipDepth](ZIPDEPTH.md)。完成可选安装后，命令增加 `--zipdepth` 即可开启，`--zipdepth-weight` 默认值为 0.5，取值范围为 (0, 10]。下方原版 V2 评测未启用 ZipDepth。

## 平面和监督

实现参考 PGSR 的[高斯法线](https://github.com/zju3dv/PGSR/blob/de24f1a38b350387e8d8fe381b2cd70c1ae946e7/scene/gaussian_model.py#L145-L158)、[渲染入口](https://github.com/zju3dv/PGSR/blob/de24f1a38b350387e8d8fe381b2cd70c1ae946e7/gaussian_renderer/__init__.py#L136-L180)和[单视图损失](https://github.com/zju3dv/PGSR/blob/de24f1a38b350387e8d8fe381b2cd70c1ae946e7/train.py#L177-L196)。实现为独立的 CUDA 训练路径，沿用 InstantGS 的 1,000 步训练、相机更新和图像分辨率日程。具体实现见 [CUDA](../instantmap/instantpgsr/native/z_planes.cu) 和[优化器接入](../scripts/build_instantpgsr.py)。

1. 每个高斯取旋转矩阵中最短尺度对应的轴，翻转为朝向相机的单位法线 n。对相机坐标中的中心 p 计算 d = |n·p|。平面穿过高斯中心，最短轴有额外的压缩梯度，尺度仍可训练。
2. 复用 RGB 的投影、分块、深度顺序及滤波后不透明度。在 RGB 的每次有效贡献中复用相同的权重，四个几何量用 FP32 累加。令 w 为透射率乘不透明度，N = Σwn，D = Σwd，A = Σw。对针孔射线 r = [(u−cx)/fx, (v−cy)/fy, 1] 求 z = D / (−N·r)。当分母不超过 1e−5 或 D 非正时写 0。
3. 由三维点 z r 的水平和竖直中心差分叉积得到单位法线 nᶻ。几何损失为图像边缘加权的 |N − stopgrad(A) nᶻ| 的逐通道 L1 和。梯度从 nᶻ 回到邻域 z，再经 D、N 和合成权重回到高斯位置、尺度、旋转和不透明度。没有外部深度标签，也没有跨视角 patch 或 NCC。低覆盖区域和无效邻域不参与损失。
4. 前向时将平面属性和投影一同计算，每个图块的 RGB 累积检查点也记录法线、距离的半精度前缀。反向复用 RGB 的透射率和逆序遍历，将几何项加入不透明度及投影梯度，用额外两条矩阵乘加指令和原有的空闲线程归约四个平面梯度。实现见 [构建时插入的前后向代码](../instantmap/instantpgsr/fusion.py)。训练无需另行遍历几何高斯。图像空间的边缘权重、深度差分及梯度打包由 [三个 CUDA 核](../instantmap/instantpgsr/native/pg_loss.cuh) 处理。
5. 场景尺度用于归一化训练中的平面距离，导出时仍在原 SfM 尺度上求值。接近平行于视线的平面可能导致极大的深度导数，进入 FP16 归约前对缩放后的像素梯度作有限值检查，并在最大绝对分量超过 1 时等比缩小。最短轴正则按每批可见高斯施加一次。权重和训练日程与官方长训练实现有区别。

0.7 修正了 Fast 模式的采样权重。RGB 反向累加整个批次，几何损失每步轮换一台相机，因此将单台相机的法线及 ZipDepth 梯度乘以当前批量大小。Full 对批内所有视图求和。升级需要重新构建私有扩展。下文旧基准反映修复前行为。

可用 `INSTANTPGSR_PRESET=fast|full` 配置默认档位，也可以在启动进程前设置 `INSTANTPGSR_START`、`INSTANTPGSR_INTERVAL`、`INSTANTPGSR_NORMAL` 和 `INSTANTPGSR_FLATTEN`。默认从第 1 步开始、间隔 1、压缩系数 1.0。法线一致性、最短轴压缩和射线深度损失各自独立，权重设为 0 可分别关闭。最终设置和监督次数写入 `metrics.json` 中的 `pgsr`。

### 射线深度收敛（distortion loss）

同一条射线上，前后两层高斯可以合成相似的颜色和平均深度。为了让贡献集中到一个表面，InstantPGSR V2 参考 [2DGS](https://arxiv.org/abs/2403.17888) 的射线深度约束，直接计算每个高斯平面与该射线的交点。倾斜平面上的高斯中心可以有不同深度，只要交点重合，损失就为零。

交点深度 z 先除以场景尺度，再映射为 u = (z − 1) / (z + 1)。对有效交点的可见性权重 w = Tα，令 W = Σw、μ = Σwu/W。每个像素的损失为 λΣw(u − μ)²，等价于 λΣᵢ<ⱼ wᵢwⱼ(uᵢ − uⱼ)²/W。没有有效交点时损失为零。无效交点仍参与遮挡。前向用三个 FP32 累积量计算，反向在每个分组恢复后方贡献，梯度同时更新平面、合成权重和透射率。见 [CUDA 实现](../instantmap/instantpgsr/native/distortion.cuh)。

新版 V2 默认权重 **0.4**，Fast 和 Full 均可与 ZipDepth 同时使用。网页离线任务和手机停拍、补拍后的 PGSR 重建都可以独立调节该权重。取值范围为 [0, 10]，设为 0 可关闭。启动前可设置 `INSTANTPGSR_DISTORTION` 修改默认值，网页或命令行 `--pgsr-distortion` 的显式设置优先。遮挡边界、半透明物体或细枝等区域可能本就存在多层贡献，细节受损时可调低权重。升级旧版扩展时，运行 `python3 -B scripts/build_instantpgsr.py` 后重启服务，才能使用完整的权重范围。

```bash
bin/instantmap gs --backend instantpgsr --pgsr-distortion 0 -i /data/images -o /data/results/base
bin/instantmap gs --backend instantpgsr --pgsr-distortion 0.4 -i /data/images -o /data/results/compact
```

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

[第一版](INSTANTPGSR_V1.md) 与 V2 共用构建目录，请依次编译。评测将室外图像宽高缩至原图的 1/4，室内缩至 1/2。

在一张共享 A100-SXM4-80GB 上用四个独立进程，分别加载原版、V1 和两种 V2 配置。输入图片预先暂存到本地盘，首个场景各预热一次，此后轮换顺序、串行计时。所有图像参与 SfM，按已注册文件名排序，每 8 张留出 1 张不参与高斯训练。共 1,940 台注册相机和 246 个留出视角。每种方法每场景重复 3 次。耗时取场景内中位数，画质取场景内均值，最后对九场景等权平均。共享 GPU 负载会波动。总计算时间不含首次加载、评测与导出。[逐场景结果](instantpgsr-v2.csv)

| 方法 | 优化 s | 总计算 s | PSNR dB | SSIM | 显存 GB | 深度偏差 | 法线夹角 |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| InstantGS | 1.884 | 2.533 | 27.510 | 0.82091 | 4.20 | 1.158% | 72.36° |
| InstantPGSR V1 | 2.159 | 2.841 | 27.479 | 0.81867 | 4.15 | 1.098% | 69.76° |
| V2 快速 | 2.192 | 2.820 | 27.460 | 0.81959 | 4.64 | 0.760% | 49.23° |
| V2 全量 | 2.500 | 3.232 | 27.423 | 0.82038 | 4.83 | 0.599% | 32.78° |

几何指标在另一张同型号卡上独立跑一次。原版基线通过关闭正则的 V1 扩展读取平面通道。每场景抽 3 个相同的留出视角，不透明度至少 0.5 的有效像素参与统计。深度偏差取渲染 z 与本次 SfM 可见稀疏点深度绝对相对误差的中位数。法线夹角取渲染法线与深度反算法线夹角的中位数。两者都反映内部一致性，缺少独立几何真值。V1、快速版和全量版的有效法线覆盖率分别为 99.67%、99.26%、99.03%。草木、重复纹理和遮挡边缘仍有明显误差。
