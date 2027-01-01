# InstantMAP native SfM

应用层 API 在 [instantmap/sfm](../../instantmap/sfm)。此目录保留全局离线求解器、顺序帧前端和共享图像适配层的内部文件名。文件名末尾的数字表示实现来源，同一轮重建会组合多个模块。

## 独立调用

在项目根目录执行 `bash scripts/bootstrap.sh sfm` 后，可直接调用 Python。独立 SfM 不需要安装 InstantGS、PyTorch 或 Web 服务。

```bash
source scripts/env.sh
CUDA_VISIBLE_DEVICES=0 python - <<'PY'
from instantmap.sfm import reconstruct, write_colmap
model, metrics = reconstruct("images", video=False)
print(metrics["registered"], metrics["points"], metrics["sfm_s"])
write_colmap(model, "output/sparse/0")
PY
```

将接口嵌入其他工程时，需要保留 `instantmap/__init__.py`、`instantmap/sfm/`、`runtime/fast/`、`scripts/{env.sh,bootstrap.sh,check_native.py}` 和 `requirements-sfm.txt` 的相对路径。启动时加载环境脚本，或让解释器能搜索到项目根目录和 `runtime/fast/gpu`。每个进程同一时间只运行一个原生重建任务。GPU 选择应在首次导入 CUDA 模块前完成。

`SFM_BACKEND` 默认是 `cuda`，原生库位于 `runtime/fast/gpu/`；设置为 `hip` 时编译并使用 `runtime/fast/gpu_hip/` 下的库，由 `native_lib.py` 路由。HIP 当前只支持离线 `sfm` 目标（wave32，例如 gfx1103），完整版和在线模块仍为 CUDA。环境变量为 `SFM_BACKEND=hip`、`SFM_ROCM_HOME=/opt/rocm`、`SFM_ARCH=gfx1103`。

## 模块边界

| 功能 | 入口和数据 |
| --- | --- |
| 未排序图像 | `gpu/sfm10.py` 组织全局求解，观测分配、弱位姿恢复见 instantmap/sfm/offline。 |
| 顺序帧 | `gpu/engine.py` 和 `gpu/sequence9.py` 组织时间邻域匹配与闭环候选。调用端按文件名排序。 |
| 提取与匹配 | `gpu/frontend.py`、`gpu/graph10.cu`、`gpu/online10.py` 处理解码、特征以及匹配调度。 |
| 几何求解 | `gpu/geometry9.py`、`gpu/direct.py`、`gpu/bearing10.py`、`gpu/bundle.py`、`gpu/tri9.py` 负责验证、位姿、BA 和三角化。 |
| 跨后端数据 | [MemoryModel](gpu/memory_model.py) 持有 CPU 数组。外部优化器可直接访问观测、重投影误差和轨迹长度。 |
| InstantGS 适配 | `gpu/joint*.py`、`gpu/bridge9.py` 和 `gpu/shared_rgb.py` 复用已解码图像。只有完整构建才需要此组模块及附加原生库。 |

`w2c[i]` 表示从世界到相机的矩阵，前方为正 Z。共享内参按 `[f, cx, cy, k]` 排列。`ids[i, j]` 是第 i 幅图像第 j 个特征关联的点索引，未关联时为 -1。使用 `xy[i][j]` 前先检查关联有效性。只有导出到 COLMAP 时才将模型中的点、相机和图像 ID 转为从 1 开始的编号。

第三方 CudaSIFT 的许可见 [vendor/LICENSE](gpu/vendor/LICENSE)。
