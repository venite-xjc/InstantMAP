# InstantMAP 使用手册

[English quickstart](QUICKSTART.md) · [安装](INSTALL.md) · [模块边界](ARCHITECTURE.md) · [性能与精度](BENCHMARK.md)

用同一套 SfM 核心做无位姿照片、视频和手机实时采集的三维重建。离线命令行可单独输出 COLMAP，或联动 InstantGS、InstantPGSR 生成标准 3DGS。网页提供中文和英文界面、三维视图、相机时间轴、阶段耗时、手机补拍和版本对比。

## 从哪里开始

| 模块 | 代码入口 | 负责什么 |
| --- | --- | --- |
| [InstantMAP SfM](SFM.md) | [离线](../instantmap/sfm/offline/) · [在线](../instantmap/sfm/online/) | 从无位姿图片求解相机与稀疏点，逐帧跟踪、闭环和全局 BA，导出 COLMAP |
| [InstantGS](../instantmap/instantgs/) | `train` · `online.Mapper` | 默认的 RGB 训练器、相机更新、增量高斯与标准 PLY |
| [InstantPGSR](INSTANTPGSR.md) | [训练器](../instantmap/instantpgsr/) · [CUDA](../instantmap/instantpgsr/native/) | 联合渲染 RGB、平面距离和法线，计算深度，融合单视图几何监督 |
| [ZipDepth](ZIPDEPTH.md) | [estimate_inverse_depth](../instantmap/zipdepth/inference.py) | 独立估计相对逆深度，支持 TensorRT 和 PyTorch |
| [系统框架](../instantmap/system/) | `execute` · `trainers` · `jobs` · `worker` | 输入和导出、任务与进程调度、服务、存储、SSH 和手机接入 |
| [前端界面](../frontend/README.md) | [桌面](../frontend/index.html) · [手机](../frontend/phone.html) | 双语界面、三维交互、进度、模型预览和实时采集 |

SfM 和 ZipDepth 可从独立源码包运行。InstantPGSR 复用 InstantGS 的训练日程和 SfM 图像交接。只有启用深度监督时，它才会请求 ZipDepth 预测，并用已注册相机和稀疏点对齐相对逆深度。

## 启动

当计算运行在本地 Linux 工作站时，需有 NVIDIA GPU 和 CUDA 工具链。远程方式在服务器上安装计算环境，Mac 或 Linux 客户端只需 Python 3.9 及以上、OpenSSH 和 OpenSSL。详细依赖和复用已有环境的方法见 [安装指南](INSTALL.md)。

在 GPU 主机的项目根目录构建一次。只需要 SfM 时，把 `full` 换为 `sfm`。

```bash
CUDA_VISIBLE_DEVICES=0 bash scripts/bootstrap.sh full
CUDA_VISIBLE_DEVICES=0 bash scripts/bootstrap.sh full --check
```

完整版自带的 [InstantPGSR V2](INSTANTPGSR.md) 将 RGB 与平面渲染的前向和反向融合。每步做整图深度和法线一致性监督，默认快速档轮换批内视角。加 `--pgsr-preset full` 可以同时覆盖批内所有视角。完整安装默认构建独立的 InstantPGSR 扩展，手机实时链路继续使用 InstantGS。

首次安装时，可按需要用以下一条命令替换上面的 `full` 构建命令。ZipDepth 默认不下载，安装后仍需在任务中显式开启。TensorRT 选项已包含 ZipDepth，首次会下载额外依赖并在当前 GPU 上编译引擎。

```bash
CUDA_VISIBLE_DEVICES=0 bash scripts/bootstrap.sh sfm --with-online
CUDA_VISIBLE_DEVICES=0 bash scripts/bootstrap.sh full --with-zipdepth
CUDA_VISIBLE_DEVICES=0 bash scripts/bootstrap.sh full --with-tensorrt
```

用 `bin/instantmap doctor --gpu 0` 查看完整环境中的训练器版本、权重和推理引擎。可在同一安装命令后加 `--check` 离线验证。旧环境升级与部署细节见[安装指南](INSTALL.md)。

### 命令行

```bash
bin/instantmap sfm --gpu 0 -i /data/scene/images -o /data/results/scene-sfm
bin/instantmap gs  --gpu 0 -i /data/scene/images -o /data/results/scene-gs
bin/instantmap gs  --gpu 0 --backend instantpgsr -i /data/scene/images -o /data/results/scene-pgsr
bin/instantmap gs  --gpu 0 --backend instantpgsr --zipdepth -i /data/scene/images -o /data/results/scene-depth
bin/instantmap planes --gpu 0 -i /data/results/scene-depth -o /data/results/maps --views 0 3
bin/instantmap gs  --gpu 0 -i /data/phone/images --geometry -o /data/results/phone-gs
bin/instantmap gs  --gpu 0 -i /data/clip.mp4 --fps 5 --width 1280 -o /data/results/clip
bin/instantmap sfm --gpu 0 -i /data/ordered-frames --video -o /data/results/sequence
```

- 输入为 3 到 4096 张同尺寸、共享相机内参的 JPEG 或 PNG。按文件名排序，连续帧文件名应补零。内参使用 SIMPLE_RADIAL，当前不做多相机分组。不能保证任意图像集都能注册成功。
- 视频文件自动启用顺序匹配。默认每秒采样 5 帧，`--width 0` 保留原图宽度。按时间邻域和跨帧候选建立匹配，求解失败时用同一批图像重新运行全局 SfM。视频帧和时间映射保存在 `images/` 和 `frames.json`。已有帧目录可用 `--video` 启用该匹配策略。
- `--gpu` 是运行环境内的设备序号。默认 0。程序为计算进程和跟踪子进程选择同一张卡，使用前应确认设备分配与容器可见卡一致。
- 输出应为新目录或空目录。目录图片默认保留在原来的输入路径。将模型交给其他程序时，提供原图目录和下表中的对应文件。

| 相对路径 | 用途 |
| --- | --- |
| `sparse/0/{cameras,images,points3D}.bin` | COLMAP 二进制稀疏模型，包含相机、关键点及双向观测轨迹 |
| `point_cloud/iteration_<steps>/point_cloud.ply` | 3DGS 的二进制 SH3 高斯点云，62 个浮点字段 |
| `cameras.json` | 训练相机和去畸变后的针孔参数 |
| `planes/first.npz` | InstantPGSR 额外导出的首个相机 RGB、法线、平面距离、透明度、深度和相机参数 |
| `metrics.json` | 注册、未注册帧、重投影误差、求解器和分阶段耗时 |
| `.instantmap/` | 工作台重开模型时读取的缓存，请与结果一起保留 |

`total_s` 是算法计算时间，`wall_s` 包含任务内的输入准备与导出。从网页提交到结果可用的等待时间还包括调度、进程准备和通信。部分位姿优化和 3DGS 训练重叠，不能用各阶段耗时相加估算总时间。

### 网页与手机

桌面工作台与手机采集页首次打开时使用浅色模式。点击右上角语言按钮旁的月亮可切换到深色，点击太阳切回浅色。两端分别记住选择。切换时会保留当前视角与所选相机，不会中断采集。

在 GPU 工作站直接启动，可重复设置 `--input-root`。工作台默认保存到 `--output-root`。如需其他位置，启动时可多次添加 `--save-root`，每次指定一个已有的可写目录。输入目录的读取权限和保存权限分开配置。

```bash
bin/instantmap serve --gpu 0 --port 17501 --phone-port 17502 \
  --input-root "$HOME/data" --output-root "$PWD/workspace/results" --open
```

在 Mac 或 Linux 上连接已配置的 GPU 主机，下列命令会按需启动远程服务，端口转发与手机 HTTPS 接入运行在客户端。输入和输出路径属于 GPU 主机。

```bash
python3 -m instantmap connect my-gpu-host --start --project code/InstantMAP \
  --gpu 0 --input-root '~/data' --port 17501 --phone-port 17502 --open
```

也可把 `.launch.env.example` 复制为 `.launch.env`，填写 SSH 主机别名等设置，然后双击 `Start InstantMAP.command`。启动窗口需保持运行。重复打开启动器会复用本机正在运行的服务。结束客户端的转发不会停止远端计算服务。如服务已在运行，修改 GPU、路径或手机地址需在保存任务后重启对应的 GPU 服务。

首次进入空闲工作台时，首页提供「从照片或视频重建」「手机扫描」和「打开已保存的场景」。可拖动示例点云练习旋转，按 R 复位。右上角「入门指南」随时可用。返回首页会保留当前任务和手机配对。

离线页的「SfM + 3DGS」默认使用 InstantGS。手机扫描页的 **停拍后重建** 默认使用 **InstantPGSR 快速档**，也可以选择全量档或 InstantGS。两个 PGSR 档位均可按需勾选「ZipDepth 深度监督」。若 V2 不可用，停拍后使用 InstantGS。设置保存在服务端，对首次停拍和补拍均生效。每次停止时锁定当轮选择，之后更改可用于下一轮或「重新离线重建」。拍摄和补拍中的实时预览始终使用 InstantGS。

新版 InstantPGSR V2 默认用 [distortion loss](INSTANTPGSR.md) 收拢同一射线上的多层表面。Fast、Full 的默认权重均为 0.4，取值范围为 [0, 10]。网页可在离线任务和手机停拍后的重建选项中单独调整这项权重。命令行可加 `--pgsr-distortion 0` 关闭，或在服务启动前设置 `INSTANTPGSR_DISTORTION`。实际权重见 `metrics.json` 的 `pgsr.distortion`。

启用 ZipDepth 后自动加入 16 × 16 局部结构监督，局部逆深度相关性与 SfM 对齐后的逐像素项混合。命令行使用 `--zipdepth` 即可，总权重 `--zipdepth-weight` 默认为 0.5，取值范围为 (0, 10]。离线和停拍重建的权重框每次增减 0.1，也可以直接输入更精细的数值。局部项占比上限独立设置，默认为 0.5。参见[损失和评测](ZIPDEPTH.md)。

在 3DGS 视图中，InstantGS 显示 RGB。InstantPGSR 还可切换 **深度** 和 **法线**，转动相机会重新渲染。深度图近暖远冷，单位为重建场景尺度。法线颜色表示相机坐标系下的方向。黑色代表缺少可靠覆盖。使用几何视图无需开启 ZipDepth。

手机扫描页保存和重跑独立于离线页的临时结果。离线页开始新重建或打开历史结果会替换当前离线预览。仅在存在未保存结果时提醒，可在该标签页取消「本页替换未保存结果前提醒」，刷新后恢复提醒。

1. 打开 [工作台](http://127.0.0.1:17501/)。在「离线重建」中点「浏览」，选择服务端的图片文件夹或视频。只需相机位姿和点云时，选择「仅 SfM」。想浏览新视角时，保留「SfM + 3DGS」。选中视频会展开「高级设置」，可调节抽帧速率和图像宽度。点击「开始重建」。临时结果保留到替换或退出服务。可提前勾选自动保存，也可先预览再保存。保存时可以选择或新建父目录，系统会在其中以结果名创建子目录，保留已有文件。另存为时默认沿用原结果的父目录。历史结果包含工作台保存在其他授权位置的场景。命令行生成的结果放到默认保存目录的直接子目录中即可从历史列表打开。
2. 左侧在点云和 3DGS 之间切换。点视锥或拖动相机时间轴选帧。按 `?` 查看操作指南。SfM 预览对大型点云抽样，导出使用完整点云。3DGS 从所选相机开始，由 GPU 服务器渲染后传回浏览器。
3. 在「手机扫描」中点「显示连接二维码」，在同一局域网用手机浏览器扫码。二维码在首次使用前 5 分钟有效。手机地址变动时，开启网卡跟踪的工作台会自动更新打开的二维码。也可以点「刷新地址」或「刷新二维码」。相机以横屏 1280 × 720 JPEG 传输。保持相邻视角重叠并缓慢侧移。网页会显示接收量、跟踪与建图数据和渲染。跟踪可早于高斯更新完成。
4. 电脑或手机点停止，系统自动从原图离线估计位姿并训练 3DGS。模型通过检查即可浏览，画质评分和补拍建议在后台完成。新采集的「停拍到模型就绪」含交接和模型载入，不含浏览器网络与显示时间。PSNR 和 SSIM 对比训练照片，只用于定位问题，不能作为留出视角评测。
5. 在最新离线模型中选参考相机，发送所选参考图，保持手机原浏览器标签页打开，点「开始补拍」。默认使用最后一个已注册视角。先复现参考画面，再拍新区域。补拍期间保留已有离线模型并在线扩展，停止后合并历次照片再跑全量离线过程。也可以在「停拍后重建」修改训练器，点击「重新离线重建」，用全部原图原位重跑 SfM 和高斯。完成后可对比上轮模型，并从最新模型继续补拍。当前工作区支持恢复最近成功的手机会话，历史导出文件用于浏览。
6. 手机原图、日志和续拍所需状态默认在 `workspace/state` 中自动保存，独立于可选的标准模型导出。请预留磁盘空间。若要保留可继续拍摄的会话，请保持状态目录完整。实时服务按单用户、单活跃采集设计，适用于可信主机和局域网。
7. 在「离线重建」或「手机扫描」的侧栏点 **清除重置**。确认后只清除当前页的任务和预览。离线页还会清空输入设置，刷新后仍是空场景。已保存结果可从历史结果打开。手机扫描页会取消当前场景的续拍入口，保留已经落盘的照片、日志及导出文件。已配对手机可以点「开始扫描」拍摄新场景。要继续原场景，请使用补拍功能。

### 查看存储和删除历史

首页的 **存储目录** 显示运行重建服务的主机路径。点开可复制原图、轨迹、补拍、历次模型、默认导出位置及模型权重目录。远程连接时路径指向服务器，Windows 本机重建时路径采用 WSL 的挂载位置。可以在启动时用 `--state` 指定内部存储，用 `--output-root` 指定导出目录。更换路径不会搬迁已有文件。

在 **历史场景与任务** 中，点场景名称可打开，点右侧垃圾桶可先查看删除范围、文件数和大小。选择 **永久删除** 后无法撤销。

- **已保存的场景** 只删除选中的那一份导出，包括随模型保存的图片。外部导入的原图和视频、独立的手机采集仍保留。
- **手机采集** 按场景归组。删除前需额外勾选确认，原图、轨迹、补拍及所有停拍重建版本都会删除，单独导出的模型保留。还需要补拍的场景请保留原始采集。
- 当前采集受保护。结束重建并确认不再继续补拍后，可先在 **手机扫描** 页执行 **清除重置**。被其他场景引用或包含未知文件的目录会保留。删除前请备份需要的内容。

### 边拍边看手机预览

点 **开始扫描** 并允许使用相机。每轮扫描和补拍都会自动打开 **3DGS** 小窗，显示最近定位视角的高斯渲染。建图初始化时会显示等待提示，预览可能比取景画面晚几个机位。点 **点云** 可查看稀疏点云和相机轨迹。补拍时可同时对照参考图。

点击放大可交换预览与取景画面的大小，拖动点云可旋转视角。关闭小窗即可停止请求预览，拍摄会继续。短暂重连后保留本轮选择。上传的照片不含预览画面。远程部署时请同时更新本机的手机页面和 GPU 服务。

### 检查和剔除视角

在首页点「如何手动剔除视角」可查看操作指南。离线重建和手机扫描共用时间轴。点击曲线低谷回看画面，或点「质量筛选」按 PSNR、SSIM 排序。离线页的「重建数据」也会显示两项均值及已评分相机数，点击可打开同一份列表。

1. 填写 PSNR（dB）和 SSIM 的下限。可以只填一项，或用「任一低于」「同时低于」组合。与下限相等的视角不会命中。
2. 点击「加入选择」批量勾选匹配项。已有选择会保留，未评分和已剔除的视角会跳过。点击行可回看，勾选框可增减。也可以在时间轴点「选择此帧」，或在 SfM 点云中点「框选相机」，拖框圈住相机中心。
3. 「取消本帧」只取消当前帧的选择。「取消选择」清空全部选择。两者都不会修改模型。
4. 点击「剔除所选」核对列表。确认后重新估计位姿并按当前模式重建，至少保留三个视角。扫描中确认的剔除在停拍时生效，补拍时继续沿用。原图和已保存的旧结果保留在磁盘上。

InstantGS 和 InstantPGSR 会记录每个相机在位姿修正后最后一次全分辨率训练画面的 PSNR 和 SSIM。离线结果写入 `.instantmap/quality.json`，包含原始帧号、来源和采样步数。各相机被采样的时刻不同，分数可能与最终模型重渲染的结果有差异。漏采的相机会在训练结束后补算。扫描时只对部分视角采样，曲线空白表示暂无评分。纯 SfM 模式可框选相机，没有 RGB 渲染分数。

### 如何判断哪里需要补拍

- **正在拍摄**。连续丢失定位时，先退回刚拍过的位置，等相机重新定位后再前进。手机提示特征少时，把有纹理的物体一起拍进去。提示视差不足时，保持目标在画面里，向侧面移动。正在等待重定位的帧仍有机会恢复。
- **查看建议**。手机扫描页用颜色标记点云相机和时间轴。点击「补拍建议」中的相机，查看对应的参考位置。相机序号对应时间轴，原图编号对应存档文件。定位失败的一段照片会关联到附近能定位的相机。看局部画质时切到 3DGS 的 RGB 视图，在原机位查看标记框。方向描述对应参考图的画面位置。
- **开始补拍**。停拍重建完成后，在电脑上选择相机并发送参考图，或在原手机上点「查看补拍建议」。对齐参考图后再移动，保持相邻画面重叠。如果补拍定位失败，系统会保留上一版模型。
- **保留原图**。自动排除只针对本轮位姿、模型和训练，后续全量重建仍会尝试恢复原图。弱视角可以参与训练。实时估算沿用训练中抽样的 RGB 误差，用 ≈ 标注。停拍后另用逐图 PSNR、SSIM 和局部误差检查画质。两者都不能推断从未拍到的表面。

手机短暂掉线将尝试自动恢复。40 秒仍未恢复时手机关闭摄像头，服务端为掉线保留 45 秒。配对凭据保留在手机原标签页，认证后有效期为 8 小时。关闭标签页、更换设备、解除配对、超时或重启 GPU 服务后需重新扫码。Mac 客户端进程运行期间会自动重连中断的 SSH 隧道。

网页默认启动常驻离线计算进程，用合成图片预热 CUDA，空闲十分钟或进入实时采集时会释放。拍摄期间显存充足时另行预热一次停拍任务。设置 `INSTANTMAP_PREWARM=0` 可关闭预热和复用。命令行单次运行需要单独初始化。九场景冷热对照见[同卡复测](BENCHMARK.md)。长时间拍摄前请查看[显存和帧数限制](MEMORY.md)。

服务的管理页面只监听 127.0.0.1。手机端口只提供采集页面及其 WebSocket。默认临时自签证书可能被浏览器拒绝，正式使用建议用 `--cert` 和 `--key` 配置信任的证书，证书应包含局域网 IP。网卡自动选择不正确时使用 `--phone-ip`。只运行离线工作台时用 `serve --no-phone`。避免将端口直接暴露到公网。

### 相机操作

点击三维视图获得焦点。SfM 和 3DGS 使用相同键位，可组合或长按。双击要查看的物体，画面平移至选中点并短暂标出中心。没有命中时保留原中心。左键拖动时，相机保持到该点的距离，沿球面移动并始终看向它。每次旋转都以按下时的视角和鼠标位置为准，按住左键绕一圈回到起点即可回到原视角。轨迹球上的十字标出旋转中心，空心圈标出拖动起点，起点靠近中心时只显示十字。松手后辅助线消失。沿画面边缘拖动还可滚转。

「键盘速度」位于视图底部。可分别设置移动速度和转头、滚转速度，范围各为 0.1–4 倍。设置保存在当前浏览器中，点「恢复默认」即可回到 1 倍。输入文字、调整滑块或打开对话框时暂停快捷键。

| 操作 | 控制 |
|---|---|
| 前后、左右、下上移动 | `W / S`、`A / D`、`Q / E`，按住 `Shift` 加速 |
| 向上看、向下看、向左看、向右看 | `I / K`、`J / L`，也可按住 `Alt / ⌥` 拖动 |
| 相机左倾、右倾 | `U / O` 绕相机当前 Z 轴滚转，相机中心和光轴方向保持不变 |
| 轨迹球旋转、平移、缩放 | 左键拖动、右键或 `Shift` 拖动、滚轮。触摸屏用单指拖动、双指拖动、捏合。选定中心后滚轮沿中心缩放 |
| 上一相机、下一相机、复位 | `[`、`]`、`R` 或重置视角按钮。点云回到全景，高斯回到选中的采集视角 |

SfM 选取附近的可见稀疏点。3DGS 按实际视角估计高斯表面深度。透明物体、遮挡交界处和缺少观测的区域可能选错深度，建议双击纹理清晰的实物表面。平移或键盘漫游会改变中心，可以随时重新双击。

### 几何约束

手机停拍、补拍后用 InstantGS 离线重建时默认开启，普通离线任务可在「高级设置」勾选「几何约束」或传 `gs --geometry`。训练中分五次减弱与多个视角的稀疏深度冲突的高斯，并约束过大尺度，再留出 65 步拟合。此操作可能影响局部细节，背景未覆盖区域仍可能模糊。InstantPGSR 只使用自己的单视图几何监督和可选的 ZipDepth。参数及诊断见[架构说明](ARCHITECTURE.md)。

## 二次开发

- [独立 SfM](SFM.md) 与 [原生模块索引](../runtime/fast/README.md) 说明 Python API、CUDA 模块和输出字段。
- [架构与适配器](ARCHITECTURE.md) 说明如何获取几何监督、注册新训练器和逐步替换计算后端。当前支持 CUDA 上的 InstantGS 和离线 InstantPGSR。2DGS 及 Metal 仍需相应的训练、渲染或计算实现。
- `runtime/fast` 和 `runtime/stream` 提供本地编译的算子、共享缓冲和采集适配。上游 InstantGS 由安装脚本获取，遵循原项目许可。CUDA SIFT 许可见 [vendor/LICENSE](../runtime/fast/gpu/vendor/LICENSE)。

在已安装完整版的 GPU 主机上，执行以下命令检查本机构建并打包源代码。

```bash
CUDA_VISIBLE_DEVICES=0 bash scripts/bootstrap.sh full --check
bin/instantmap doctor --gpu 0
python3 scripts/release.py --bundle
```

`scripts/release.py` 在 `dist/` 生成完整包 `InstantMAP.zip`、独立离线与在线求解器 `InstantMAP-SfM.zip`、独立估深包 `InstantMAP-ZipDepth.zip` 及 `SHA256SUMS`。附加 `--bundle` 会生成独立历史的 Git 快照，可用 `git clone dist/InstantMAP.bundle /path/to/InstantMAP` 在新目录检出。脚本不提交当前工作区，也不会推送远端。源码包不含本机配置、采集数据、编译产物、权重、引擎和外部仓库。
