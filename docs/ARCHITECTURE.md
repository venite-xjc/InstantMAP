# InstantMAP 架构与扩展

## 六个模块

```text
frontend/                       桌面与手机的静态页面
  │ HTTP · WebSocket
instantmap/system/              任务、存储、后台进程和 SSH 桥接
  ├── sfm/offline/              单次求解和顺序帧求解
  ├── sfm/online/               跟踪、地图更新、闭环和全局 BA
  ├── instantgs/                RGB 联合训练、在线 Mapper 和标准 PLY
  └── instantpgsr/              平面监督、渲染与可选深度对齐
        └── zipdepth/           独立的相对逆深度推理
```

图中连线表示调用关系。四个算法模块与 `system/` 在 `instantmap/` 内平级。只有系统层需要理解任务、保存目录、浏览器消息和进程生命周期。前端通过协议消费结果，不导入任何计算模块。底层的 `runtime/fast` 和 `runtime/stream` 保持既有二进制布局，存放原生求解器、设备缓冲和实时采集适配。旧的 `instantmap.backends`、`instantmap.service`、`instantmap.pipeline`、`instantmap.bridge` 以及部分运行时文件保留兼容导入。

| 边界 | 接口 | 约定 |
| --- | --- | --- |
| 离线 SfM | [reconstruct](../instantmap/sfm/offline/native.py) | 图像目录 → 相机、稀疏点、观测关系、耗时 |
| 在线 SfM | [Tracker](../instantmap/sfm/online/tracker.py) | BGR 帧 → 相机修订和稀疏地图，`finish()` 后取 `model()` 可写 COLMAP |
| InstantGS | [train](../instantmap/instantgs/trainer.py) · [Mapper](../instantmap/instantgs/online.py) | 离线持有训练场景。实时端消费相机修订、更新高斯并提供预览 |
| InstantPGSR | [train](../instantmap/instantpgsr/trainer.py) · [prior](../instantmap/instantpgsr/prior.py) | 复用 RGB 训练器。通过独立分支扩展原生渲染，负责监督图与训练相机 UID 的对应关系 |
| ZipDepth | [estimate_inverse_depth](../instantmap/zipdepth/inference.py) | uint8 RGB → FP32 相对逆深度，可不依赖任何重建代码 |
| 系统与前端 | [执行器](../instantmap/system/pipeline.py) · [通信协议](../frontend/README.md) | 管理请求、工作进程、进度、授权目录、导出和视图交互 |

在 GPU 主机加载 `source scripts/env.sh` 后，可在新的 Python 进程中提交一项任务。默认训练器为 InstantGS。两个训练器的原生扩展都注册为 `_instantgs`，切换训练器时需要新进程。网页由工作进程管理器自动完成切换。独立 SfM 与 ZipDepth 不受这个限制。

```python
from instantmap.system import execute

metrics = execute("images", "results/planes", mode="gs", backend="instantpgsr",
                  pgsr_preset="fast", pgsr_distortion=0.4,
                  zipdepth=True, zipdepth_weight=0.5)
print(metrics["registered"], metrics["zipdepth"]["aligned_views"])
```

## 一次请求如何执行

| 入口 | 调用链 | 结果 |
| --- | --- | --- |
| `instantmap sfm` | `pipeline.execute` → `system.trainers.run` → `sfm.reconstruct` | COLMAP 稀疏模型、统计及预览数据 |
| `instantmap gs` | 相同的输入和导出流程 → `instantgs.train` → 融合的 SfM 与 InstantGS | 更新后的 COLMAP 模型、3DGS PLY、相机表和预览数据 |
| `instantmap gs --backend instantpgsr` | `instantpgsr.train` → 融合平面分支，可选调用 `zipdepth` | COLMAP、PLY、平面 NPZ、几何与监督统计 |
| `instantmap planes` | `system.planes.export_planes` → `instantpgsr.save_planes` | 从保存结果生成指定相机或全部相机的 NPZ |
| 网页离线任务 | `/ws/jobs` → `system.jobs.Jobs` → `system.worker.Worker` → `pipeline.execute` | 通过 `IMAP_WORKER` 返回进度，可选临时预览或保存 |
| 手机采集 | `/ws/phone` → `control.Controller` → `Live` → `Tracker` 和 `Mapper` | 实时轨迹、稀疏点、渲染和采集存档 |
| 停止采集 | `OfflinePass` → `offline_worker.py` 或 `resume_worker.py` | 从原图重新求解，生成新的离线版本 |

[CLI](../instantmap/__main__.py) 在导入计算模块前选择 GPU。[pipeline.py](../instantmap/system/pipeline.py) 负责视频抽帧、分辨率和数量检查、输出目录以及总耗时。视频文件自动走顺序帧路径，图像目录需显式设置 `--video`。运行服务的机器负责解析输入和输出路径，远程使用时 [bridge.py](../instantmap/system/bridge.py) 负责 SSH 转发和手机 HTTPS 入口。

网页离线计算进程串行处理请求，默认用 12 张合成图初始化，跨任务复用原生工作缓冲区。输入、对应、相机、稀疏点和训练模型每次重新生成。进程在失败或取消后退出，空闲十分钟或开始手机采集时也会回收。网页预览的显存由渲染线程持有，清除重置会释放该页模型。手机停拍后触发的离线训练仍在独立进程中执行。

清除操作使用 `run_id` 或 `serial` 校验当前任务。实时重置会清掉自动恢复指针，同时生成新的采集标识。手机重连时只有同一轮采集可自动恢复上传，切换场景后要在手机上重新点开始。配对只允许一台设备，每次认证会轮换令牌。

## 抽离 SfM

按[安装说明](INSTALL.md)执行 `bash scripts/bootstrap.sh sfm`，在 Bash 中加载 `source scripts/env.sh`，然后即可在自己的进程中调用以下代码。

```python
from instantmap.sfm import reconstruct, write_colmap

model, stats = reconstruct("images", video=False)
print(stats["registered"], stats["received"], stats["sfm_stages_s"])
write_colmap(model, "result/sparse/0")
```

只消费内存结果时可省略最后一行。最小文件集合与构建目录见 [runtime/fast/README.md](../runtime/fast/README.md)。直接调用 `reconstruct` 时请传入同一相机拍摄的等尺寸 JPEG 或 PNG，视频需提前抽帧。每个进程同一时间运行一个原生求解任务。

- [sfm/offline/native.py](../instantmap/sfm/offline/native.py) 管理文件顺序、选择求解器、重试及指标。顺序帧模式先使用 `sequence9`，必要时回到全局求解器。遇到可恢复的连通性问题会重试子集。检查 `excluded_frame_ids` 和 `retries`，用文件名关联原图。
- [runtime/fast/gpu](../runtime/fast/gpu) 的 Python 模块编排解码、匹配、几何验证、位姿求解、BA 和三角化。C++ 与 CUDA 编译成共享库，由 Python 通过 `ctypes` 调用。部分底层模块使用顶层导入和进程级缓存，现阶段推荐通过 `instantmap.sfm` 访问。
- [sfm/colmap.py](../instantmap/sfm/colmap.py) 只依赖 NumPy 和标准库。它检查位姿、点和观测的双向索引，写出 `cameras.bin`、`images.bin`、`points3D.bin`。图像 ID、相机 ID 和三维点 ID 从 1 开始，每幅图内的二维点索引从 0 开始。

### 几何数据约定

[MemoryModel](../runtime/fast/gpu/memory_model.py) 持有 CPU 数组。相机集合只包含已注册的图像，不能直接用原视频的帧号索引。

| 字段 | 约定 |
| --- | --- |
| `names[i]`、`w2c[i]` | 文件名及世界到相机的 3×4 矩阵 `[R \| t]`，相机前方为正 Z，相机中心为 `-R.T @ t` |
| `intrinsics`、`width`、`height` | 全场共享 SIMPLE_RADIAL 参数 `[f, cx, cy, k]` 及原始图像尺寸 |
| `ids[i, j]`、`xy[i][j]` | 第 i 幅图第 j 个特征关联的三维点行号与原图坐标。先过滤 `-1`，避免访问未关联或填充位置 |
| `xyz[p]`、`rgb[p]` | 第 p 个三维点坐标和颜色。单目重建缺少绝对米制尺度 |
| `errors[p]`、`track_lengths[p]` | 点的平均重投影误差，单位为像素，以及支持该点的观测数量 |

## 融合路径与几何约束

默认 [InstantGS 适配器](../instantmap/instantgs/trainer.py) 选择普通图像或视频的配置，调用 [joint6.reconstruct](../instantmap/instantgs/joint6.py)。SfM 把解码后的图像写入共享显存，`bridge9` 和 `shared_rgb` 准备去畸变图像与多分辨率数据。另一次位姿精化与早期高斯训练重叠，在第 128 步更新相机。统计中 `pose_s` 和 `gs_s` 有重叠，比较端到端耗时应使用 `wall_s`，计算部分使用 `total_s`。

有两处坐标容易混用。首先，SfM 特征在原图上，渲染使用去畸变后的居中针孔相机。其次，融合路径会对相机平移和三维点同时缩放，导出的相机与 PLY 已在同一坐标系。接入几何监督时应使用当前版本的位姿和内参，避免再次缩放。

例如，要给新的训练器构造稀疏深度参考，可以先提取有可靠关联的相机坐标。

```python
import numpy as np

def camera_points(model, i):
    p = model.ids[i]
    p = p[p >= 0]
    p = p[(model.track_lengths[p] >= 3) & np.isfinite(model.errors[p])]
    T = model.w2c[i]
    X = model.xyz[p] @ T[:, :3].T + T[:, 3]
    valid = X[:, 2] > 0
    return p[valid], X[valid]
```

这里的三视图筛选仅为示例。可将返回点重新投影到当前训练相机，过滤画外和遮挡点，以重投影误差或视差为依据设置权重，再比较渲染深度与相机 Z。若训练器输出沿射线的距离，需先统一深度定义。位姿更新、分辨率切换后应重投影。

现有代码提供这些观测数据。默认的 `state.train_step` 在原生扩展中执行，外层使用 `torch.no_grad()`，没有通用的可微损失回调。要让几何损失影响梯度，可以先实现独立训练器，或给原生训练步骤增加前向输出和反向梯度接口。InstantPGSR 已经通过独立扩展把平面损失与可选深度先验融合进了原生反向渲染。

### 0.3 的多视角校正

本项目的 `joint6` 外层读取可选的 `profile.geometry_constraints`。[GeometryConstraints](../runtime/stream/geometry_filter.py) 在 1,000 步中的第 380、570、740、865、935 步调用 [CUDA 校正核](../runtime/stream/onlinegs/footprint.cu)。相机精化已结束，离线过程跨五次调用复用同一份稀疏深度网格。末尾 65 步允许颜色、形状和覆盖重新收敛。上游 InstantGS 无需修改。

- 最多均匀选 64 个已注册视角。若某个高斯在至少三个相隔一定帧数的视角中比局部参考深度近 30% 以上，且没有参考面支持，就降低其不透明度。保留参数行和优化器索引，避免直接删除物体表面。
- 尺寸检验使用中心在画内的第三近相机，以焦距、深度和最长轴估计投影标准差，默认将超出 40 像素的轴缩短。它是训练中的近似约束，后续拟合可能重新长大。实时预览保留在线深度检查，尺度参考值放宽到 56 像素。
- 普通离线任务用 `--geometry` 开启，手机模式默认开启。启动进程前可设置 `INSTANTMAP_RADIUS_PX`（离线尺寸参考值，0 关闭）、`INSTANTMAP_FREE_SPACE`（离线冲突降权倍数，0 关闭）或 `INSTANTMAP_GUARD=0`（关闭本次新增的几何校正）。结果的 `geometry_constraints` 记录每次调用的统计，同一个高斯可能在多步中重复出现。

## 已接入的平面训练器

[InstantPGSR](INSTANTPGSR.md) 复用 InstantGS 的图像、投影、排序、优化器和 PLY。构建脚本在工作区内生成独立扩展。网页只允许选择本机可用的内置后端，切换时重建离线工作进程，防止动态库混用。手机采集与补拍的实时更新始终由 InstantGS 执行。

## 接入 2DGS 等训练器

[system/trainers.py](../instantmap/system/trainers.py) 定义了 `Trainer` 和 `Result` 两个 Python 协议。

1. 提供 `train(paths, *, video, progress)`。输入是有序路径列表，进度回调接受阶段、0 到 1 的进度和说明。最简单的实现可调用 `reconstruct(paths[0].parent, video=video)`，然后按 `model.names` 加载对应图像。
2. 返回包含 `model`、可 JSON 序列化的 `metrics` 和 `save(out, cache)` 的对象。若训练优化了相机，返回同步更新后的几何。公共导出流程写 COLMAP、轨迹、稀疏预览与统计，训练器负责自己的模型和预览资源。
3. 在同一进程内执行 `register_backend("my_method", train)`，再调用 `pipeline.execute(source, output, mode="gs", backend="my_method")`。注册表属于当前解释器，内置实现为 `instantgs` 和 `instantpgsr`。
4. 跨进程使用时，在训练器包的 `pyproject.toml` 中添加以下入口，安装至 GPU 主机的同一个 Python 环境。CLI 使用 `bin/instantmap gs --backend my_method -i INPUT -o OUTPUT`。网页离线任务从服务端设置的 `INSTANTMAP_TRAINER=my_method` 读取默认训练器，用户不能通过网页参数指定要导入的模块。手机实时与自动离线链路仍使用 InstantGS。

```toml
[project.entry-points."instantmap.trainers"]
my_method = "my_package.adapter:train"
```

[标准高斯导出器](../instantmap/instantgs/gaussian.py) 面向三阶球谐、62 个浮点属性的 3DGS。2DGS 的平面参数、PGSR 的网格或其他附加数据应由各自的适配器保存。要在网页交互预览，还需实现对应模型的加载与渲染，或显式生成兼容的预览副本。当前 `Renderer.from_run` 依赖私有缓存中的 InstantGS 模型和相机元数据。离线注册接口也不会自动接管实时训练、手机停止后的重建和补拍。

## 流式运行时与服务边界

[system/online.py](../instantmap/system/online.py) 负责配对、会话、消息校验和 WebSocket。`/ws/view` 提交渲染请求并接收状态，`/ws/jobs` 管理离线任务与结果，`/ws/phone` 接收横向 1280×720 JPEG。[system/geometry.py](../instantmap/system/geometry.py) 打包稀疏点、颜色和相机供浏览器显示。高斯图像由服务端渲染。

[在线 SfM](../instantmap/sfm/online/)、[增量高斯](../instantmap/instantgs/online.py) 和 [采集适配层](../runtime/stream) 分别持有地图、训练状态和采集会话。单卡允许多个进程共享同一物理设备。

1. `control.Controller` 管理任务，`recording` 保存手机原图和日志。`Tracker` 在跟踪进程里定位新帧并修正历史相机。`isolate` 用 Linux 共享内存和进程间消息传送图像、位姿与点的关联。
2. `Mapper.commit` 接收一个版本的相机和地图，把全部已注册相机发布给 `gssink`，`OnlineGS` 更新训练状态。`Mapper.tick` 在可用时间内训练，渲染请求由持有模型的工作线程处理。输入帧数、已定位帧数与参与高斯训练的相机数可能不同。
3. `rebuild_dispatch` 在拍摄时尝试预热独立进程，无法预热时按需启动。停拍时网页冻结实时预览，默认跳过仅用于实时预览的末尾追加训练。设置 `INSTANTMAP_PREVIEW_TAIL=1` 可保留该训练。`OfflinePass` 等待原图存档并检查显存，再提交本次离线任务。各轮都从原图启动全量重建。
4. 补拍期间，`pickup_pose` 使用上一版离线结果定位，`pickup_gs` 保留旧相机并混合旧锚点和新增视角进行预览训练。再次停止后，`resume_worker` 从所有轮次的原图重新运行全局求解器，检查共同相机、重叠轨迹与尺度对齐，再记录 `lineage.json`。上版模型保留供对照。继续补拍依赖采集记录和模型版本关系，仅有 PLY 无法恢复这个流程。
5. 模型、轨迹、稀疏点和补拍校验写入成功后原子发布 `published.json`。工作台载入并试渲染，同时离线进程继续执行 `quality_scan`。状态 `quality_pending` 表示评分和补拍建议仍在计算。PSNR 和 SSIM 只衡量已注册训练视角。后台质检失败时保留可渲染的模型。停拍到模型就绪的 `stop_to_view_s` 包含交接、载入和试渲染，首张图传到前端还需额外时间。

### 停拍选择与渲染

桌面通过 `/ws/view` 的 `phone_refit` 消息选择下一次离线训练器。[phone_refit.py](../runtime/stream/phone_refit.py) 校验内置训练器、模式、监督开关和权重。服务将当前配置原子保存到状态目录下的 `service/phone-refit.json`。每轮停止时保留该轮的选项，未停止的会话可以更新。切换训练器时更新预热进程。同一后端变更 Fast、Full 或深度监督设置时复用已导入的模块，按停拍参数执行。首次训练和补拍重建共享同一个平面监督上下文。服务把实际训练器及监督统计写入 `run.json`。浏览上版结果时使用上版的配置与统计。

在 `/ws/view` 的 `render` 或 `/ws/jobs` 的 `picture.params` 里填写 `channel`，默认 `rgb`。InstantPGSR 模型还支持 `depth`、`normal`。两个入口共用 [平面渲染进程](../instantmap/instantpgsr/view_worker.py)，每个被查看的模型在该进程仅加载一次。进程与主服务可见同一张卡，通过本地套接字交换相机参数和 JPEG。空闲 120 秒后释放，下一次请求再加载。手机 PGSR 训练进程在完整归档原子发布后，通过 [handoff](../runtime/stream/handoff.py) 直接渲染显存中的高斯。首帧优先，随后同一线程在质量评估批次之间处理交互请求。评分完成用独立标记通知主服务。首次交接失败、恢复归档或回收进程后都可从 PLY 重新加载。设置 `INSTANTMAP_HANDOFF=0` 可切回归档预览路径。实时预览、拾取和 SfM 稀疏点云的接口保持兼容。

### 视角协议

SfM 和 3DGS 共用 [gscontrols.js](../frontend/gscontrols.js) 中的虚拟轨迹球。指针映射到球面及其边缘的双曲面，转动后保持目标点 P 和半径 d 固定，用更新后的视线方向 f 计算相机中心 C = P − d f。双击时仅在成像平面内平移相机，将新目标移至中心，保留朝向和滚转。按住 Option 拖动或按 IJKL 才会固定光心转头。U/O 绕当前光轴滚转。

3DGS 向 [viewer._pose](../runtime/stream/viewer/__init__.py) 发送 `axes` 和 `eye`。前者是相对于采集相机右、下、前坐标系的三行正交单位基，后者是相同坐标系的光心偏移，由服务端乘以参考深度。旧版的 `yaw`、`pitch`、`roll` 仍可用于批量渲染。双击时通过 `pick` 传入图像内归一化坐标，左上角为零。离线和实时渲染均返回单条射线和相对深度，未命中时深度为 null。

[picking.py](../runtime/stream/viewer/picking.py) 在持有模型的渲染线程上按块筛选高斯。投影协方差按渲染器的视锥边界约束进行计算，透明度考虑抗锯齿滤波和大面积半透明前景。选取前向合成累计贡献达到总贡献一半的高斯深度。仅在双击时计算，不修改训练参数。SfM 在浏览器使用与渲染一致的投影，优先选取覆盖同一像素的最前方点。

## Metal 移植范围

当前 Mac 可以作为浏览器和 SSH 客户端。本地重建仍依赖 Linux 与 CUDA。离线训练器协议只覆盖应用层。原生计算、设备内存及实时渲染尚未抽象成跨平台接口。

| 工作包 | 需要替换的实现 | 建议验收 |
| --- | --- | --- |
| 首先跑通独立 SfM | 保留 Python 编排、CPU 几何与 COLMAP 导出。分别适配 SIFT、描述子匹配、几何验证、BA 与矩阵求解，处理 CUDA warp、CUB、cuBLAS、cuSOLVER 和双精度数值边界。可先保留 CPU 求解作为参照 | 对同一批输入比较有效匹配、注册率、重投影误差、对齐后轨迹与耗时 |
| 接入渲染与训练 | 先从已有 PLY 验证 Metal 光栅化。再实现训练反向、参数更新、增删高斯、内存生命周期及相机同步。现有 Torch CUDA 扩展直接调用原生训练状态 | 先比较固定相机的图像误差，再评估训练收敛、留出视角、峰值内存和耗时 |
| 恢复实时闭环 | 替换 Linux `memfd_create`、CUDA 流与事件、实时 BA、在线高斯更新及 CUDA 图像编码，重新设计共享缓冲与任务同步 | 回放同一手机输入，核对首帧延迟、跟踪稳定性、历史位姿修正及补拍后质量 |

建议按这三个阶段独立验收。界面、消息协议、原图存档、模型版本管理与导出格式均可沿用。实现全套本地 Metal 后端还需要逐个替换计算内核和设备相关的运行时代码。
