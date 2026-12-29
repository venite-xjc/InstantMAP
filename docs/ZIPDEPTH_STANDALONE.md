# ZipDepth for InstantMAP

独立估计 RGB 对应的相对逆深度。无需 SfM、InstantGS、InstantPGSR、网页或自编译 CUDA 扩展。需要 Linux、Git、Python 3.11、NVIDIA GPU 和支持 CUDA 的 PyTorch。以下命令从解压后的项目根目录执行。已有对应环境可跳过创建虚拟环境和安装依赖。

```bash
python3.11 -m venv .venv
source .venv/bin/activate
python -m pip install torch==2.8.0 torchvision==0.23.0 --index-url https://download.pytorch.org/whl/cu128
python -m pip install opencv-python-headless==4.11.0.86
python scripts/setup_zipdepth.py
python scripts/setup_zipdepth.py --check
CUDA_VISIBLE_DEVICES=0 python scripts/check_native.py zipdepth --with-zipdepth
```

安装脚本下载固定版本的 [ZipDepth](https://github.com/fabiotosi92/ZipDepth/tree/91f3fd21e131641f51e8d35736d1958350180e3a) 和 Base 权重，检查版本与 SHA-256。默认使用当前项目的 `workspace/zipdepth`。可在执行所有命令前设置 `export INSTANTMAP_ZIPDEPTH_ROOT=/path/to/local/models`，让多个工作目录共享同一份模型。

```python
import cv2
import numpy as np
import torch
from instantmap.zipdepth import estimate_inverse_depth

image = cv2.imread("input.jpg")
rgb = cv2.cvtColor(image, cv2.COLOR_BGR2RGB)
batch = torch.from_numpy(rgb).permute(2, 0, 1).unsqueeze(0)
prediction = estimate_inverse_depth(batch, device="cuda:0")
np.save("inverse_depth.npy", prediction[0].cpu().numpy())
```

输入为 uint8 RGB 的 [B, 3, H, W]，返回 CUDA 上 float32 的 [B, H, W]。输出是相对逆深度，未按相机和场景标定，不能直接当作米制深度。批量处理时应按相同分辨率分组。

在 CUDA 12 环境下可选安装 TensorRT。构建会下载数 GB 的依赖。引擎绑定 GPU 型号、架构、TensorRT 版本和输入规格。

```bash
CUDA_VISIBLE_DEVICES=0 python scripts/build_zipdepth_trt.py --install-deps --level 1
CUDA_VISIBLE_DEVICES=0 python scripts/build_zipdepth_trt.py --check
```

默认优先选择兼容的 TensorRT 引擎，缺失时使用 PyTorch FP16 与 CUDA Graph。调用时可通过 `backend="torch"` 或 `backend="tensorrt"` 固定后端。与 SfM 稀疏几何对齐、训练视角筛选和深度损失由完整版的 InstantPGSR 模块负责。
