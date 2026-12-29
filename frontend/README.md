# InstantMAP 前端

桌面工作台和手机采集页使用原生 JavaScript、HTML 和 CSS，直接由服务读取，无需打包工具。完整源码包解压后，保留 `frontend/` 和 `instantmap/` 的同级关系。资源路径由 [system/frontend.py](../instantmap/system/frontend.py) 根据安装位置解析，启动时的工作目录可以不同。

| 入口 | 文件和职责 |
| --- | --- |
| 工作台 `/` | `index.html`、`app.js`、`studio.css` 管理双语界面、主题、任务、时间轴与性能数据 |
| 历史和存储 | `library.js` 展示主机路径和分组历史，先预览删除范围，再用一次性凭据提交确认 |
| 视角检查 | `review.js` 绘制 PSNR、SSIM 曲线，按原始帧 ID 关联时间轴、逐帧评分、阈值筛选和相机框选 |
| 首页 | `garden.js` 解码 `garden.bin` 中的三维点和相机位姿，复用点云视口 |
| 三维操作 | `scene.js` 绘制稀疏点云和相机，`gscontrols.js` 为两种视图提供轨迹球和键盘控制 |
| 手机 `/phone.html` | `phone.html`、`phone.js` 和 `socket.js` 负责授权、拍摄与重连。样式按 `stream.css`、`phone.css` 的顺序加载 |
| 标志 | `InstantMAP.png` 和 `mark.svg` 保留在资源目录。两个 HTML 中嵌入了小尺寸 PNG，更新品牌时一并核对页面图标和页头 |

## 界面状态

首页、离线重建和手机扫描共用同一套连接。首页显示 Mip-NeRF 360 Garden 桌边的稀疏重建，可拖动旋转或展开相机轨迹。安装 NumPy 和 pycolmap 后，可用 `python scripts/sample_garden.py /path/to/garden/sparse/0` 更新示例。只有用户主动选取素材或打开历史时才读取对应目录或载入模型。回到首页会暂停桌面渲染请求，保留服务端重建和未保存预览。右上角「入门指南」可切换两种流程。

桌面视口顶部将 SfM、3DGS 和适用的渲染通道放在同一组工具栏中。手机扫描的版本选择保留在侧栏。手机端每轮开始拍摄或补拍时默认请求 3DGS 小窗，用户切换点云或关闭后，本轮重连保持该选择。旧服务未声明 IMV1 时继续单向上传。

## 运行和协议

在已配置的 GPU 主机上，从项目根目录执行 `bin/instantmap serve --gpu 0`，然后访问 `http://127.0.0.1:17501/`。远程主机可通过 `bin/instantmap connect <SSH 主机>` 转发。桌面资源始终来自服务主机。远程模式下，手机页面由本机的 [HTTPS 桥接器](../instantmap/system/bridge.py) 提供，两台主机应使用匹配的版本。

| 通道 | 交换内容 |
| --- | --- |
| `/health` | 工作台获取服务状态和手机连接地址 |
| `/ws/jobs` | `catalog` 报告后端能力、目录和历史记录。`run` 发起任务，`info` 获取进度，`scene` 和 `picture` 获取点云和渲染图，`save` 保存结果 |
| `/ws/jobs` 历史 | `history` 按结果或手机采集分组。`preview_delete` 返回目录清单和有效期 5 分钟的凭据，`delete_history` 仅接受凭据，服务端复核文件和占用状态 |
| `/ws/view` | 桌面发送 `pair`、`finish`、`phone_refit`、`variant`、`render` 等请求，接收实时统计和预览 |
| `/ws/phone` | 手机按 `begin` → `armed` 开始发送图像。每个 `frame_meta` 后紧跟一帧二进制 JPEG。`stop` 结束当前采集，`offer` 可邀请同一手机继续补拍 |

各连接先发送 `auth`，收到 `ready` 后再操作。[服务端](../instantmap/system/online.py) 会在桌面 HTML 的 `__KEY__` 位置注入会话凭据，因此直接打开文件无法建立连接。手机从配对链接的片段读取令牌并清除片段，避免在请求路径或日志中保存凭据。桌面使用 `id` 关联请求和回复。带二进制内容的回复先发送 `binary` 或 `meta` 消息，再发送对应数据。

## 停拍训练器和几何预览

实时采集和补拍过程都使用 InstantGS 预览。「停拍后离线重建」优先显示服务端已保存的选择。首次使用时，有 InstantPGSR V2 的服务默认选择快速档，否则选择 InstantGS。若 `catalog.zipdepth_available` 为真，可在这两种模式下启用 ZipDepth，默认权重为 `0.5`，上限由 `catalog.zipdepth_weight_max` 指定，新版为 `10`。若服务器返回 `catalog.pgsr_distortion_default`，可独立调整 `pgsr_distortion`，范围为 `[0, 10]`，默认 `0.4`，设为 `0` 关闭。

- `stats.phone_refit` 表示服务端当前设置。修改后，桌面通过 `phone_refit` 请求同步，收到确认即生效，各个桌面共享设置。每次停拍时锁定本轮设置，重建期间的修改用于下一轮。若 `catalog.zipdepth_patch` 为真，开启 ZipDepth 后自动附加 `zipdepth_patch=0.5`，离线页、自动停拍、补拍和原位重跑共用该设置。
- 当 `stats.can_rerun` 为真，手动重跑将 `run_id`、`round` 和当前设置随 `/ws/view` 的 `rerun` 请求发送。服务端将新模型登记为同一手机会话的下一版，保留上一版。手机模型保存用 `/ws/jobs` 的 `export_phone`，传入 `isolate=true`、`run_id` 和 `round`。这两项操作都不替换桌面离线任务。
- `stats.offline_memory_error` 或 `stats.resume_memory_error` 表示停拍重建或补拍重建时显存不足。此时优先显示显存提示，手机收到 `waiting.status=memory_error` 后等待桌面操作。目录和视频任务使用 `job.memory_error` 标识同类错误。
- 当 `stats.can_retry_offline` 为真时，桌面显示本轮可重试的照片数 `retry_inputs`。用户释放显存并点击重试后，桌面通过 `/ws/view` 发送 `retry_offline`，携带 `run_id`、`round`（首次为 0）、`retry_id` 和当前训练设置。服务端复用已保存的照片及剔除记录。若 `retry_reload` 为真，训练已完成，桌面隐藏训练选项并提供“重新加载模型”按钮。
- 离线任务的 `serial` 防止请求作用于过期结果，`model_id` 用于识别保存前后的同一个模型。实时、离线分别记住用户的 SfM 或 3DGS 选择。服务状态通知不负责切换页面。
- 预览依据当前模型的 `backend` 和服务端 `catalog.render_channels`。InstantPGSR 的高斯视图支持 RGB、深度和法线。手机扫描页只能在最新和上轮离线版查看这些几何通道。切换模型时重置为 RGB。
- 离线任务用 `picture.params.channel`，手机扫描页用 `render.channel`，取值为 `rgb`、`depth` 或 `normal`。稀疏点云与双击拾取沿用原协议，不发送通道参数。

## 维护与验证

- 在 `app.js` 和 `phone.js` 的各自词典中同步维护中英文。更改交互时同时检查触控、键盘和明暗主题。
- 添加资源时在 [资源入口](../instantmap/system/frontend.py) 的 `DESKTOP` 或 `PHONE` 中声明文件名，并在对应页面引用。手机端增加新类型还要更新桥接器的 `MIME`。说明文档、目录以及指向其他文件的符号链接不对外提供。
- 添加训练能力时先更新 [任务协议](../instantmap/system/jobs.py) 的 `catalog` 与参数校验。前端仅为服务端已声明的能力发送可选参数，并兼容旧版目录响应。

从项目根目录使用 Node.js 22 检查前端模块语法。

```bash
for file in frontend/*.js; do node --input-type=module --check < "$file"; done
```
