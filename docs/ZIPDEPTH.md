# ZipDepth 可选单目监督

在离线工作台的「SfM + 3DGS」或实时页的「停拍后离线重建」下选择 InstantPGSR V2，勾选「ZipDepth 深度监督」。快速和全量模式都可用，默认关闭。权重留空时使用 0.5，取值范围为 (0, 10]。结果面板显示实际推理后端、对齐成功的训练视角数和耗时。手机采集和补拍预览始终用 InstantGS。每轮停拍后才对注册视角执行深度估计和监督。网页的深度预览来自训练完成的高斯平面，即使关闭 ZipDepth 也可查看。

## 单独从 RGB 估计相对逆深度

使用 `instantmap.zipdepth` 只需 Git、Python 和支持 CUDA 的 PyTorch。此路径独立于 SfM、InstantGS 和 InstantPGSR，无需编译重建扩展。在项目根目录或独立 ZipDepth 包根目录运行以下命令，下载官方仓库和权重并对照 FP32 验证推理。

```bash
python3 -B scripts/setup_zipdepth.py
python3 -B scripts/check_native.py zipdepth --with-zipdepth
```

以下示例使用 Pillow 解码图片。已有 RGB 张量时可直接调用 `estimate_inverse_depth`。

```python
from PIL import Image
import torch
from instantmap.zipdepth import available, estimate_inverse_depth

with Image.open("scene.jpg") as image:
    frame = image.convert("RGB")
rgb = torch.frombuffer(bytearray(frame.tobytes()), dtype=torch.uint8)
rgb = rgb.reshape(1, frame.height, frame.width, 3).permute(0, 3, 1, 2)
if not available():
    raise RuntimeError("Run python3 scripts/setup_zipdepth.py first")
inverse_depth = estimate_inverse_depth(rgb, device="cuda:0", backend="auto")
print(inverse_depth.shape, inverse_depth.dtype, inverse_depth.device)
```

输入是 CPU 或 CUDA 上的 `uint8 [B, 3, H, W]` RGB 图像。输出是所选 GPU 上的 `float32 [B, H, W]`，数值较大表示相对较近，不能直接换算成米。接口接受任意正批量，按 8 张分批等比缩放、复制边缘填充到 384 × 576，最后一批重复末图补齐。预测后丢弃补齐的图和边缘，双线性插值恢复原分辨率。大批量的输出仍占用约 `4 × B × H × W` 字节显存。

[推理模块](../instantmap/zipdepth/inference.py)按进程、设备和实际后端复用引擎。不同 CUDA 流共享图时按序执行，调用返回的结果可跨后续推理保留。可选 `backend="torch"` 或 `backend="tensorrt"`。默认值遵循 `INSTANTMAP_ZIPDEPTH_BACKEND`，未设置时优先使用已构建的 [TensorRT 引擎](../instantmap/zipdepth/trt.py)。自定义资源目录时，在首次导入前设置 `INSTANTMAP_ZIPDEPTH_ROOT`，相对路径以项目根目录为准。

## 安装与加速

先按[安装说明](INSTALL.md)完成完整安装。旧环境需更新 InstantPGSR 原生扩展。以下命令在 Linux GPU 主机项目目录运行。

```bash
if [ -f .env ]; then source .env; fi
source scripts/env.sh
export CUDA_VISIBLE_DEVICES=0
python3 -B scripts/setup_zipdepth.py
python3 -B scripts/setup_zipdepth.py --check
python3 -B scripts/check_native.py pgsr
```

直接使用时，PyTorch 以 FP16 执行融合后的 Base 模型并复用 CUDA Graph。在 CUDA 12 环境中，可以先构建 TensorRT 引擎。一次构建所需的依赖和生成文件保存在工作区。构建过程可能需下载数 GB 的依赖。

```bash
python3 -B scripts/build_zipdepth_trt.py --install-deps --level 1
python3 -B scripts/build_zipdepth_trt.py --check
bin/instantmap gs --gpu 0 --backend instantpgsr --pgsr-preset fast \
    --zipdepth --zipdepth-weight 0.5 -i /data/scene/images -o /data/results/scene-depth
```

默认 `INSTANTMAP_ZIPDEPTH_BACKEND=auto` 优先加载本机已验证的 TensorRT 引擎。找不到兼容引擎时改用 PyTorch。指定 `tensorrt` 可要求加载引擎成功，指定 `torch` 可单独测备用路径。编译时可选 `--level 3` 做更长的策略搜索，更新已有引擎加 `--force`。更换 GPU、工具链或引擎之后，应重新构建并重启对应离线工作进程。请只使用受信任的本地引擎。

## 训练流程

[ZipDepth 官方说明](https://zipdepth.github.io/)将输出定义为相对逆深度。这里使用[固定版 Base 网络](https://github.com/fabiotosi92/ZipDepth/tree/91f3fd21e131641f51e8d35736d1958350180e3a)和官方权重。没有向外部服务传输图片。

1. 直接读取 GPU 上已去畸变的训练图，按 8 张一批等比缩放至 384 × 576 高宽范围，并复制边界填充。缩放、填充和转换在同一个 CUDA 核中完成。每张训练图只预测一次，裁去填充后以 FP16 存放。留出图不参加推理与高斯优化。
2. 训练前，将 SfM 中每台相机观测到的稀疏点重投影到对应的针孔图像。使用相机半视场角正切的倒数作为归一化焦距。若双线性采样邻域包含非正值或非有限值，跳过该条观测。标定后仍保留原始无效掩码。用四轮迭代重加权最小二乘，将单目视差拟合到相机范围除以光轴深度。至少需要 16 个有效点，且拟合斜率为正、深度有足够变化、相关性达标、至少 55% 的观测通过残差筛选。对齐失败的视角仍做正常 RGB 和平面训练。全部对齐失败时会明确报错。
3. 在已有的全图几何损失内核中，用训练相机 UID 寻址，包括单相机批次。按当前训练分辨率采样目标逆深度，跳过低不透明度、无效区域和明显的深度突变。令 s 为归一化渲染深度与目标逆深度的乘积，r = 2(s − 1)/(s + 1)。损失为权重乘以停止梯度的透明度覆盖量，再乘以 √(r² + 0.02²)，按图像像素数归一化。梯度由 z = D/(−N·rᶜ) 反向传播至平面和合成权重。没有引入跨视角损失。
4. 训练结束或异常退出时释放当前场景的监督图。引擎随工作进程复用。记录在 `metrics.json` 的 `zipdepth` 字段，含 `init_s`、`infer_s`、`align_s`、`total_s`、`map_mb`、`aligned_views`、`rejected_views` 和 `draws`。其中 `total_s` 属于场景准备时间，逐步监督开销已经计入 `gs_s`。

实现见 [GPU 推理](../instantmap/zipdepth/inference.py)、[TensorRT 运行时](../instantmap/zipdepth/trt.py)、[对齐](../instantmap/instantpgsr/native/zipdepth_align.cuh)和[融合损失](../instantmap/instantpgsr/native/pg_loss.cuh)。

## 默认的局部结构损失

离线重建、手机停拍、补拍和原位重跑均在启用 ZipDepth 后自动加入 16 × 16 局部结构监督。命令行只需传 `--zipdepth`。旧版原生库缺少局部损失内核时沿用逐像素监督，升级原生库即可使用局部项。

```bash
bin/instantmap gs --gpu 0 --backend instantpgsr --pgsr-preset fast \
  --zipdepth \
  -i /data/images -o workspace/results/patch
```

[DNGaussian](https://openaccess.thecvf.com/content/CVPR2024/papers/Li_DNGaussian_Optimizing_Sparse-View_3D_Gaussian_Radiance_Fields_with_Global-Local_Depth_CVPR_2024_paper.pdf#page=5) 用块内均值消除偏移，分别用块内、整图的标准差做归一化。[SparseGS 的深度相关性损失](https://openreview.net/pdf?id=O9GMl5UJbe#page=4) 比较对应图块的深度结构。这里借鉴两者，保留 SfM 对齐后的逐像素项来约束不同图块间的远近关系。单独比较标准化后的局部形状，会允许每块独立改变深度偏置和尺度。

[CUDA 实现](../instantmap/instantpgsr/native/zipdepth_patch.cuh) 在已有损失内核里划分不重叠的 16 × 16 块，不增加渲染遍数。设 X 为相机范围除以渲染深度，Y 为对齐后的 ZipDepth 逆深度。沿用原有效像素掩码，以停止梯度的不透明度 w 加权，计算各自的块内均值、方差和协方差。方差使用总体方差。令 ε = max(10⁻¹², (0.025 mean(Y))²)，相关系数与混合系数为

```text
ρ = (cov(X,Y) + ε) / sqrt((var(X) + ε) (var(Y) + ε))
f = patch × var(Y) / (var(Y) + ε)
L_block = (1 − f) × sum(L_pixel) + f × 0.04 × sum(w) × (1 − ρ)
```

逐块求和后沿用原来的权重和归一化。X 的均值与方差参与反向传播。若有效像素少于 16 个或不足块面积一半，直接使用原逐像素项。平坦区域的 f 自动减小，以免放大单目估计噪声。对齐失败的图仍跳过两种 ZipDepth 监督。网页、命令行和 Python 默认使用 0.5 的局部项占比上限。命令行接受 [0, 1]，用 `--zipdepth-patch 0` 可复现逐像素基线，设为 1 仍会根据方差调节。总权重 `--zipdepth-weight` 单独控制。以上为本项目的混合设计，未引入跨视角监督。

### Mip360 局部结构对照

两组均开启 ZipDepth，逐像素组使用 `--zipdepth-patch 0`，局部结构组使用 `--zipdepth-patch 0.5`。两组都指定 `--zipdepth-weight 0.02`，输入图像宽高为室内原图的 1/2、室外原图的 1/4。

[逐次结果](zipdepth-patch.csv) 含 54 次训练。共享 A100 单卡，Fast，1000 步，TensorRT FP16。使用下文 9 个场景的 246 个留出视角，逐场景核对留出相机名单，几何指标各抽 3 个视角。先运行一轮，再运行两轮，按场景与重复轮次交替先后顺序。每种设置每个场景运行三次，先对重复取均值，再等权平均各场景。

| ZipDepth 监督 | PSNR dB ↑ | SSIM ↑ | 稀疏深度偏差 ↓ | 法线夹角 ↓ | 高斯优化 s | 总计算 s |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| 逐像素 | 27.464 | 0.81984 | 0.7724% | 48.91° | 3.142 | 4.161 |
| 逐像素 + 16 × 16 局部项 | 27.462 | 0.81993 | 0.7779% | 48.96° | 3.449 | 4.465 |

加入局部项后，Garden、Bicycle、Bonsai、Flowers 的稀疏深度偏差下降，其余五个场景上升。法线夹角在五个场景下降。几何指标衡量自洽性，缺少独立真值。两种设置均重新求解 SfM，虽使用相同相机划分和种子，仍存在求解与 GPU 并行运算的波动。共享负载变化大，墙钟耗时差包含资源竞争。该测试没有显示稳定画质提升。从 0.6.1 起，开启 ZipDepth 即默认混合局部项。

## A100 实测

八张不同 Mip360 场景图片，使用相同 FP16 输入，预热后每轮运行 40 批，交替六轮取中位数。此处只计推理。TensorRT 10.10.0.31 配合 CUDA Graph 为 2.295 ms/批，PyTorch FP16 配合 CUDA Graph 为 6.931 ms/批。相对同输入的 FP32 网络，两者的平均绝对误差除以 FP32 输出平均绝对值，分别为 0.116% 和 0.135%。

[逐场景 CSV](zipdepth.csv) 包含九场景的 72 次实测，每场景每档开关各两次，交换顺序。快速档和全量档分别在两张共享 A100 上独立运行，适合比较同档开关。预热后取每场景两轮均值，对九个场景等权平均。总计算时间含 SfM 和训练，不含导出、首次引擎初始化和评测。共享负载波动会明显影响耗时。每 8 张留出一张，9 个场景共 246 个留出视角。每场景抽其中 3 张测几何。

| 配置 | 总计算 s | 高斯优化 s | PSNR dB | SSIM | 稀疏深度偏差 | 法线夹角 |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| Fast | 3.120 | 2.320 | 27.484 | 0.81971 | 0.780% | 49.77° |
| Fast + ZipDepth | 3.124 | 2.385 | 27.461 | 0.81976 | 0.793% | 48.97° |
| Full | 3.094 | 2.439 | 27.430 | 0.82051 | 0.619% | 32.79° |
| Full + ZipDepth | 3.315 | 2.607 | 27.416 | 0.82105 | 0.653% | 32.24° |

ZipDepth 推理与对齐平均每场景约 58 ms，其中约 1.7 ms 用于对齐。平均监督图占用约 83 MB，原生训练器统计的峰值显存增加约 0.10 GB，该统计不含 TensorRT 独立分配的全部运行时显存。约 76% 的训练相机通过对齐筛选。两档各有 6 个场景的稀疏深度偏差降低，Flowers 的退化使均值上升。法线夹角衡量渲染法线与深度反算法线的一致性，深度偏差衡量渲染深度与 SfM 可见点深度的一致性，都缺少独立真值。

## 实验性 16 × 16 与 32 × 32 双尺度监督

在已安装 ZipDepth 的 InstantMAP 根目录运行以下命令。候选扩展与工作台的默认扩展分开保存。此模式仅作用于启用 ZipDepth 的 InstantPGSR V2 重建。

```bash
if [ -f .env ]; then source .env; fi
source scripts/env.sh
export CUDA_VISIBLE_DEVICES=0
python3 -B scripts/build_instantpgsr.py --candidate
INSTANTPGSR_LIB="$PWD/workspace/pgsr/lib-fused" INSTANTPGSR_ZIP_MODE=multiscale \
  bin/instantmap gs --gpu 0 --backend instantpgsr --pgsr-preset full \
  --zipdepth --zipdepth-weight 0.02 -i /data/images -o workspace/results/multiscale
```

默认模式仍为 `legacy`。多尺度模式下，`INSTANTPGSR_ZIP_LOCAL` 默认为 0.75，取值范围为 (0, 1]。显式传入 `--zipdepth-patch` 会覆盖它，传入 0 则只用逐像素监督。`INSTANTPGSR_ZIP_COARSE` 控制 32 × 32 的权重，默认为 0.4，取值范围为 [0, 1]。`INSTANTPGSR_ZIP_PLANE` 控制平面项，默认为 3，取值范围为 [0, 5]，0 会关闭平面项。实际使用值写入 `metrics.json` 中的 `zipdepth.multiscale`。

[双尺度 CUDA 核函数](../instantmap/instantpgsr/native/zipdepth_multiscale.cuh) 复用同一次深度采样，在每个 32 × 32 区域内同时归约四个子块和父块。令 L 为局部权重，s 为 var(Y) / (var(Y) + ε)。全局项系数固定为 1 − L。每个尺度的相关性项系数为 0.04 × L × (0.3 + 0.7s)。按渲染不透明度加权拟合 X = a + bu + cv，允许平面倾斜。平面项为 P × (1 − s)² × sqrt(MSE / mean(Y)² + 0.01²)，MSE 为拟合残差的加权均方。两项均乘块内权重总和。无效或有效覆盖不足的窗口跳过局部项，退化的平面拟合单独跳过。全局项不因缺少局部样本而增大。整个先验仍受 `--zipdepth-weight` 控制。

在一次 362 张手机照片的单场景测试中，双尺度版本降低了 8 像素间隔的局部起伏，但没有降低相同区域的逆深度平面误差。建议保留原路径作为对照，另行检验目标场景。
