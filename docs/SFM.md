# InstantMAP · 独立 SfM

完整项目和 `InstantMAP-SfM` 独立包都提供离线和在线 SfM。两者共用 COLMAP 二进制导出器。默认后端依赖 Linux x86_64、NVIDIA 驱动、完整 CUDA Toolkit、Python 3.11、g++ 和 Eigen3；建议使用 CUDA 12.8 和计算能力 8.0 及以上的 GPU。离线 `sfm` 另支持 AMD ROCm/HIP（见下文，实测 gfx1103 / wave32），在线和 `full` 构建仍仅支持 CUDA。无需安装 PyTorch、InstantGS 或网页服务。

## 安装

在工程根目录使用 Bash。首次安装时选择以下任意一种配置。脚本会在项目虚拟环境中安装依赖并编译原生库。

| 用途 | 安装命令 |
| --- | --- |
| 只用离线求解器 | `CUDA_VISIBLE_DEVICES=0 bash scripts/bootstrap.sh sfm` |
| 同时使用离线和在线求解器 | `CUDA_VISIBLE_DEVICES=0 bash scripts/bootstrap.sh sfm --with-online` |

已装离线 SfM 的用户可以只补编在线部分。先在项目根目录加载环境，再执行以下命令。已通过完整项目 `full` 安装的用户可跳过此步。

```bash
if [ -f .env ]; then source .env; fi
source scripts/env.sh
CUDA_VISIBLE_DEVICES=0 bash runtime/stream/build.sh sfm
CUDA_VISIBLE_DEVICES=0 bash scripts/bootstrap.sh sfm --with-online --check
```

这条命令编译建图、快速 PnP、GPU SIFT 与匹配、局部 BA 和后台全局 BA 共五个原生库。目标 GPU 架构默认按编译机的可见设备推断，也可通过 `SFM_ARCH` 指定，例如 A100 使用 `sm_80`。

### AMD ROCm / HIP（仅离线 SfM）

需要 ROCm Toolkit（`hipcc`、hipBLAS、hipSOLVER、hipCUB/rocPRIM）、Python 3.11、g++ 和 Eigen3；不安装 PyTorch，也不构建在线求解器或完整版。当前离线 HIP 路径面向 wave32（例如 gfx1103），并在 ROCm 10.2 上验证。

```bash
export SFM_BACKEND=hip
export SFM_ROCM_HOME=/opt/rocm
export SFM_ARCH=gfx1103
bash scripts/bootstrap.sh sfm
```

不指定 `SFM_ARCH` 时脚本从可见 AMD GPU 推断。`SFM_BACKEND` 默认是 `cuda`；设置 `hip` 后原生库编译到 `runtime/fast/gpu_hip/`，运行时由 `runtime/fast/native_lib.py` 按同一环境变量选择。`full`、`--with-online` 和完整版仅支持 CUDA，使用 `SFM_BACKEND=hip` 调用会直接报错。验证驱动和库可见性可运行：

```bash
source scripts/env.sh
python scripts/check_native.py sfm
```

HIP 环境下的离线命令与 CUDA 相同，`--gpu` 会设置 `HIP_VISIBLE_DEVICES`：

```bash
python -m instantmap.sfm --gpu 0 -i /data/photos -o /data/results/scene
```

## 离线 SfM

每个新 shell 先加载环境。通过 `CUDA_VISIBLE_DEVICES` 选择 Python 进程的 GPU。离线命令行支持用 `--gpu` 选择设备。

```bash
if [ -f .env ]; then source .env; fi
source scripts/env.sh
export CUDA_VISIBLE_DEVICES=0
python -m instantmap.sfm --gpu 0 -i /data/photos -o /data/results/scene
```

输入为同相机、同分辨率的 3 到 4096 张 JPEG 或 PNG，按文件名排序。如果是连续视频帧，在命令末尾加 `--video`。独立包只读取图片，完整项目另有直接读取视频、采样和可视化的功能。输出目录应尚不存在，结果在 `sparse/0` 和 `metrics.json`。

如果已有同一组照片的参考相机，可在重建结束后单独评估。两个参数都可以传入包含 `sparse/0/images.bin` 的场景目录或直接传入 `sparse/0`。

```bash
python runtime/fast/evaluate.py /data/results/scene /data/reference/scene --csv /data/results/poses.csv
```

评估器按文件名匹配相机。输出包括注册数、参考数、相似变换对齐后的相机中心误差（占参考轨迹均方根半径的百分比）和旋转误差（度）。误差只统计已匹配的相机，至少需三台。CSV 路径需为新文件。原始图像和三维点不参与评分。

在其他 Python 应用中，先在启动脚本加载 `scripts/env.sh` 并设置 `CUDA_VISIBLE_DEVICES`，再调用下列接口。

```python
from instantmap.sfm.offline import reconstruct, write_colmap

model, stats = reconstruct("/data/photos", video=False)
print(stats["registered"], stats["sfm_s"], stats["reproj_px"])
print(model.w2c.shape, model.xyz.shape)
write_colmap(model, "/data/results/scene2/sparse/0")
```

内参为共享的 SIMPLE_RADIAL，顺序是 `f, cx, cy, k`。相机外参从世界指向相机，正 Z 朝前。`model.ids[i, j]` 为第 i 张已注册图像的第 j 个观测关联的点索引，-1 表示无效。模型名见 `model.names`。每个进程同时使用一个原生求解器。接口返回主机数组，可以在不保留训练器的情况下传给其他应用。

对于同一进程内的串行任务，可以用 `session()` 保留提取器的工作缓冲，退出时释放。图像和位姿每次重新求解。

```python
from instantmap.sfm.offline import reconstruct, session

with session():
    for folder in ("/data/photos1", "/data/photos2"):
        model, stats = reconstruct(folder)
        print(folder, stats["sfm_s"])
```

旧代码中的 `instantmap.sfm.reconstruct`、`instantmap.sfm.session`、`instantmap.sfm.write_colmap` 与 `instantmap.sfm.native` 仍可使用。只运行离线重建时不会加载在线求解器。更多实现细节见 `runtime/fast/README.md`。

### 全局求解与观测恢复

未指定视频模式时，`solver` 为 `global`。图像粗匹配决定工作量，优先保留相邻视角和每张图的强邻居。剩余配额给能加强弱连接的图对。相对位姿先在有限观测上拟合，支持不足时重新生成五点假设，比较有效观测数再决定是否替换。初始化用的轨迹同样按相机之间的连接强度分配。

第一次 BA 后在完整轨迹上三角化。如果一台相机失去的几何支持超过保留下来的支持，用 PnP 尝试重定位。只有内点增加才接受。最后做一次全量 BA 和三角化。训练接口在这之后接收相机，继续复用解码图像。`metrics.json` 中的 `compression`、`pose_budget` 和 `ba_work` 分别记录观测分配、相对位姿重试和早期 BA 工作量。

从旧安装升级时，先按安装章节重新编译 SfM 原生库。新代码需要新的姿态、轨迹分配和 BA 符号。使用完整项目时按完整项目说明构建。

## 在线 SfM

使用 `instantmap.sfm.online.Tracker` 接收按时间顺序到达的图像。下面用目录模拟逐帧输入。所有帧大小应相同，格式为 OpenCV 输出的三通道 BGR、`uint8`。

```python
from pathlib import Path
import cv2
from instantmap.sfm.online import Frame, Tracker, write_colmap

files = sorted(Path("/data/sequence").glob("*.jpg"))
if not 16 <= len(files) <= 3999:
    raise ValueError("Choose a sequence of 16 to 3999 mapping candidates")
first = cv2.imread(str(files[0]))
if first is None:
    raise ValueError(f"Cannot decode {files[0]}")
height, width = first.shape[:2]
with Tracker(width, height, fps=5, cap=len(files)) as tracker:
    for i, path in enumerate(files):
        image = first if i == 0 else cv2.imread(str(path))
        if image is None:
            raise ValueError(f"Cannot decode {path}")
        row = tracker.push(Frame(i, path.name, image))
        print(i, row["status"], row["sfm_ms"])
    tracker.finish()
    map_ids, w2c, intrinsics = tracker.camera_table()
    model = tracker.model()
write_colmap(model, "/data/results/online/sparse/0")
```

- 输入文件名应唯一。默认用 16 个建图帧初始化，若视差或重叠不足，会继续收集并重试。完成初始化前，`camera_table()` 返回空位姿和 `None` 内参，`model()` 会提示需要更多重叠视角。
- 默认按 `max(1, round(fps / 5))` 帧的间隔选建图帧，其余帧只做定位。对于手机等不均匀输入，可调用 `tracker.push(frame, phone=True)`，这时按到达时间间隔至少 175 毫秒选建图帧。`Frame.arrived` 默认为当前 `time.perf_counter()` 秒数。回放时可传入同一时钟基准下的原始采集时间。
- `cap` 计建图帧，包含初始化和定位失败的建图候选。可取 16 到 3999，默认 1024。描述子常驻显存，容量越大，占用越多。独立使用时无需分配整段视频的原图缓存。每个进程同时使用一个跟踪器，按顺序调用 `push`。
- `camera_table()` 可在每帧后读取当前已注册建图帧索引、世界到相机的 3×4 位姿和共享内参。第 `k` 个建图帧对应的原始输入编号为 `tracker.maps[k]["source_frame"]`。后台优化可能修正所有已注册相机。需要接收完整地图时，可给 `Tracker` 传入 `send=callback`。每版地图更新后会同步调用该回调，参数包含 `revision`、`reg`、`C`、`K`、`xyz` 和 `ids` 等字段。默认不复制或分发整图快照。
- 结束输入时先调用 `finish()`，等待后台全局 BA 和最后一轮纠正。`model()` 将当前地图复制为与离线相同的主机模型，仅导出至少被两台相机观察到的路标和关联相机，去除相机后方、非有限和同一视角重复的观测。此操作不修改在线地图。退出上下文时释放原生资源，显式调用 `close()` 也可释放。

如果应用已自行选择建图帧，可直接使用 `Session(width, height, Config(capacity=512))`。每次 `session.push(name, bgr)` 返回状态字典和分阶段毫秒耗时。结束时调用 `session.drain()` 再执行 `session.model()`。同样支持 `with` 上下文管理。

### 已注册相机的全局纠正

默认每 40 个建图帧触发一次后台检查。后台只读取提交时已有的特征及相机快照，复用上一轮的匹配结果。最多保留一个任务，忙时跳过中间快照，空闲后直接检查最新地图。前台只在新帧到达或轮询时接收就绪结果。网页在两次收帧之间自动轮询。独立集成时可以在拥有地图的线程调用 `Tracker.poll()`，有新版本发布时返回 True。结束时 `finish()` 等待在途任务，并检查尚未覆盖的最新输入。

当图像分成多个内部匹配良好的片段时，后台对片段之间的候选图对使用更多特征重新匹配。相机缺失或相机图中某个相对运动方向损失超过一半的几何支持时，尝试重新求解。补注册也要检查已有相机间的几何支持，另有未参与求解的图对可用于验证。弱相机用满足视差和重投影条件的轨迹补充观测。证据仍不足时保留原地图。

提交前先检查后台 BA 和临时关联，再用共同相机把新结果对齐到原坐标系。后台运行期间新增的相机和路标随局部坐标系一起调整，共享路标保持原编号。既有相机不会被撤销，补回的早期相机追加到发布顺序末尾。遇到跟踪中断时，前台可用缺口两侧的相机重试定位一帧。

`Tracker.save()` 写出的 `prefix.json` 记录快照与生效帧号、后台耗时 `ms`、主线程提交耗时 `apply_ms`、补回数量及拒绝原因。前后台共享 GPU，初始化、局部跟踪和应用结果仍会占用前台时间。超过 1024 个建图帧后继续使用常规全局 BA 和闭环，停止重算整段历史图。更新旧安装时须重新构建在线原生库，随后运行 `python3 scripts/check_native.py sfm --with-online` 核对符号和依赖。

在线算法、回环检测和位姿纠正在 `instantmap/sfm/online/`，原生绑定与构建脚本在 `runtime/stream/` 下。离线求解和重试策略在 `instantmap/sfm/offline/`，两条路径都使用 `runtime/fast/` 中的基础几何算法。
