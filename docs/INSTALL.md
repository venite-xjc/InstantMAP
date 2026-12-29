# Installing InstantMAP · 安装 InstantMAP

## Linux GPU host

Start in the project root. Use an x86-64 Linux host, CPython 3.11 with `venv`, an NVIDIA driver, a complete CUDA Toolkit, g++ with C++17 and OpenMP, and Eigen 3. For a full build, add Git, Python development headers, libjpeg and libdeflate development packages. InstantGS needs a GPU with compute capability 8.0 or higher. Use CUDA Toolkit 12.8 with the pinned PyTorch wheels.

Choose one build. The installer creates a project-local `.venv`, compiles for the selected GPU and runs the corresponding checks. It does not install system packages.

| Installation | Command |
|---|---|
| Offline SfM | `CUDA_VISIBLE_DEVICES=0 bash scripts/bootstrap.sh sfm` |
| Offline and incremental SfM without PyTorch | `CUDA_VISIBLE_DEVICES=0 bash scripts/bootstrap.sh sfm --with-online` |
| Full workbench with InstantGS and InstantPGSR | `CUDA_VISIBLE_DEVICES=0 bash scripts/bootstrap.sh full` |
| Full workbench with optional depth supervision | Add `--with-zipdepth` for PyTorch or `--with-tensorrt` for TensorRT to the full build |

If `python3.11` or `nvcc` is missing from your shell's search path, set `PYTHON` to the interpreter executable or `CUDA_HOME` to the toolkit root before installing. Keep custom paths in a trusted, local `.env` file. For a ready-made Python environment with its own InstantGS extension, use `--reuse` to compile the project libraries. To verify an installation without downloads or builds, repeat your installation command with `--check` in place of `--reuse`.

For the complete source tree, run `bin/instantmap doctor --gpu 0` and try the [CLI examples](../README.md#quick-start). For the smaller `InstantMAP-SfM` archive, run `source scripts/env.sh` in Bash and use `python -m instantmap.sfm --help`. On macOS, use the [SSH client](../README.md#live-capture) to connect to a Linux host.

## Local and remote workbenches

| Where the GPU runs | Desktop command |
|---|---|
| Local Linux workstation | `bin/instantmap serve --gpu 0 --input-root "$HOME/data" --open` |
| Remote Linux server from Linux or macOS | `bin/instantmap connect my-gpu-host --start --project code/InstantMAP --input-root '~/data' --open` |
| Remote Linux server from Windows PowerShell | `.\instantmap.cmd connect my-gpu-host --start --project code/InstantMAP --input-root '~/data' --open` |
| Local NVIDIA GPU on Windows via WSL2 | `.\instantmap.cmd serve --gpu 0 --input-root 'D:\Photos' --open` |

Start in the full project checkout. The GPU host needs the full build above. Run the remote client with Python and OpenSSH. Make sure `ssh my-gpu-host` works first. Paths for `connect` refer to the remote host. Options for starting the GPU service only take effect on a new process. Add `--no-phone` to serve or connect for desktop-only use. The phone listener otherwise needs a LAN address and OpenSSL or a certificate and key on the desktop.

The home page lists paths as seen by the GPU service. The default folders are `workspace/results` and `workspace/state` inside the GPU checkout. Existing data in a custom workspace stays where it is. Point `--output-root` and `--state` at those folders when starting the service. Add `--save-root` for additional export locations.

### Windows

The desktop launcher requires Windows Python 3.11 or newer. A remote GPU connection uses [Windows OpenSSH](https://learn.microsoft.com/en-us/windows-server/administration/openssh/openssh_install_firstuse) directly and has no WSL dependency. For a local GPU, install [WSL2](https://learn.microsoft.com/en-us/windows/wsl/install) and the NVIDIA Windows driver, then install the CUDA Toolkit inside the distribution following [NVIDIA's WSL guide](https://docs.nvidia.com/cuda/wsl-user-guide/index.html). The host provides the GPU driver. Build the Linux project inside WSL, preferably on its Linux filesystem.

When keeping the Windows client and WSL build in separate directories, use the same release and set the distribution and Linux project path in PowerShell. Omit the first variable for the default distribution. The project variable defaults to the current checkout translated by `wslpath`.

```powershell
$env:INSTANTMAP_WSL_DISTRO = 'Ubuntu'
$env:INSTANTMAP_WSL_ROOT = '/home/yourname/code/InstantMAP'
.\instantmap.cmd doctor --gpu 0
.\instantmap.cmd sfm -i 'D:\Photos\Garden' -o 'D:\Maps\Garden SfM'
.\instantmap.cmd gs -i 'D:\Photos\Garden' -o 'D:\Maps\Garden GS'
.\instantmap.cmd serve --input-root 'D:\Photos' --output-root 'D:\Maps' --open
```

Double-clicking `instantmap.cmd` runs `serve --open`. For that shortcut, save any required variables and an optional `INSTANTMAP_WINDOWS_INPUT` folder in Windows user environment settings. Use an existing local drive folder or an absolute Linux path. A WSL workbench accepts drive paths pasted into the input field and checks them against the configured roots. The UI displays the translated Linux paths. Keep the capture workspace on the Linux filesystem.

The Windows client opens the browser using [WSL localhost forwarding](https://learn.microsoft.com/en-us/windows/wsl/networking). Phone HTTPS runs on the Windows LAN adapter. Use `--phone-interface 'Wi-Fi'` or `--phone-ip` to select it. The client checks PATH and conventional Git for Windows locations for OpenSSL. Supply `--cert` and `--key` on the desktop for trusted HTTPS. Keep the desktop port local. Only the phone HTTPS port needs to be reachable from a trusted phone.

## 中文安装说明

在实际运行重建的机器上执行构建。工作站和远程服务器使用同一套命令。Mac 可以通过 SSH 连接 Linux 主机，手机只需要浏览器。当前计算后端依赖 NVIDIA CUDA，尚无 Metal 内核。

### Windows 本机与远程连接

Windows 桌面启动器需要 Python 3.11 或更新版本。用远程 GPU 时，装好 Windows OpenSSH 客户端并确认可以登录服务器即可。以下命令中的目录位于远程 Linux 主机。

```powershell
.\instantmap.cmd connect my-gpu-host --project code/InstantMAP --start --input-root '~/data' --open
```

使用本机 NVIDIA 显卡时，在 Windows 安装 WSL2 和 NVIDIA 驱动，在 WSL2 的 Linux 发行版中安装 CUDA Toolkit，并在 Linux 文件系统内依照下文构建。WSL 使用 Windows 端驱动。Windows 端与 WSL 内的项目请使用同一版本。假设在 WSL 里安装到了 `/home/yourname/code/InstantMAP`，请在 Windows 端项目根目录的 PowerShell 执行以下命令。

```powershell
$env:INSTANTMAP_WSL_DISTRO = 'Ubuntu'
$env:INSTANTMAP_WSL_ROOT = '/home/yourname/code/InstantMAP'
.\instantmap.cmd doctor --gpu 0
.\instantmap.cmd serve --input-root 'D:\照片' --output-root 'D:\重建结果' --open
```

默认使用 WSL 的默认发行版，项目路径默认取 Windows 端当前项目映射到 WSL 的位置。双击 `instantmap.cmd` 等同于 `serve --open`。如需长期使用这个快捷方式，在 Windows 用户环境变量中设置发行版、WSL 项目路径以及可选的 `INSTANTMAP_WINDOWS_INPUT` 素材目录。离线命令行示例见上方 Windows 小节。工作台输入框支持粘贴已授权目录下的 Windows 盘符路径，首页显示 WSL 中的实际目录。建议采集记录和状态目录保留在 WSL 文件系统内。

Windows 浏览器通过本机回环端口访问 WSL 服务。手机 HTTPS 在 Windows 的局域网网卡上监听，优先查找 PATH 或常见 Git for Windows 安装目录中的 OpenSSL，也可提供自己的 `--cert` 和 `--key`。使用 `--phone-interface 'Wi-Fi'` 或 `--phone-ip` 指定网卡。只用离线工作台时加 `--no-phone`。

## 选择安装范围

| 命令 | 依赖和用途 |
| --- | --- |
| `bash scripts/bootstrap.sh sfm` | 图像目录 → COLMAP 稀疏模型。只安装 `requirements-sfm.txt`，无需 PyTorch、InstantGS 或 Web 服务。 |
| `bash scripts/bootstrap.sh sfm --with-online` | 同时安装离线和增量式 SfM，无需训练器。使用 `sfm --check --with-online` 验证。 |
| `bash scripts/bootstrap.sh full` | 安装 SfM、InstantGS、InstantPGSR V2、流式重建和网页服务。默认重建仍使用 InstantGS。 |
| `bash scripts/bootstrap.sh full --with-zipdepth` | 完整安装并获取 ZipDepth Base 源码和权重，在 GPU 上验证 PyTorch 推理。 |
| `bash scripts/bootstrap.sh full --with-tensorrt` | 包含 ZipDepth，为当前 GPU 构建或复用 TensorRT FP16 引擎并验证推理。 |
| `bash scripts/bootstrap.sh full --check` | 检查 Python 环境、驱动、动态库和模块导入。单独的子进程验证 InstantPGSR，避免与 InstantGS 加载同名模块。也可换成 `sfm --check`。 |
| `bash scripts/bootstrap.sh full --reuse` | 复用已有的 Python 与 InstantGS 扩展，重编本项目的原生库及 InstantPGSR 并检查。也可换成 `sfm --reuse`。 |
| `bash scripts/bootstrap.sh full --skip-pgsr` | 跳过 InstantPGSR 编译及检查，保留已安装的文件。此选项也适用于 `full --reuse` 和 `full --check`。 |

## GPU 主机准备

- Linux x86_64、Bash、CPython 3.11 及对应的 venv 和开发头文件。
- NVIDIA 驱动和完整 CUDA Toolkit，包含 nvcc、cuBLAS、cuSOLVER。推荐使用 CUDA 12.8 和计算能力不低于 8.0 的 GPU。完整安装默认使用 PyTorch 2.8.0 和 torchvision 0.23.0 的 cu128 wheel。
- C++17、OpenMP 和 Eigen 3。完整安装还需要 Git、libjpeg 与 libdeflate 开发包。HTTPS 手机端需要 OpenSSL 或自行提供证书。
- Debian 类系统上的常见包名有 `build-essential`、`libeigen3-dev`、`python3.11-dev`、`python3.11-venv`、`git`、`libjpeg-dev`、`libdeflate-dev` 和 `openssl`。根据发行版配置对应版本的 CUDA 和 Python。安装脚本不会修改系统包。

在项目根目录先检查编译器和驱动。

```bash
nvidia-smi --query-gpu=index,name,compute_cap --format=csv
python3.11 --version
nvcc --version
g++ --version
```

若 nvcc 不在 PATH 中，请在项目根目录的 `.env` 里设置 `export CUDA_HOME=/usr/local/cuda-12.8`，并按安装位置调整。若 Python 3.11 安装在自定义路径，可设置 `export PYTHON=/absolute/path/to/python3.11`。GPU 多于一张时，构建目标默认按第一张可见设备推断。指定 GPU 的示例如下。

```bash
CUDA_VISIBLE_DEVICES=0 bash scripts/bootstrap.sh full
bin/instantmap doctor --gpu 0
bin/instantmap serve --gpu 0 --input-root "$HOME/data" --port 17501
```

浏览器访问 [本机服务](http://127.0.0.1:17501)。远程场景在服务器安装完整版本，然后从装有 Python 3 和 OpenSSH 的 Mac 或 Linux 客户端执行下列命令。项目路径相对于远程用户的家目录。

```bash
bin/instantmap connect my-gpu-host --project code/InstantMAP --start --gpu 0 --open
```

工作台首页显示 GPU 主机上的实际目录。默认保存目录是项目下的 `workspace/results`，状态和手机采集保存在 `workspace/state`。若之前从其他工作目录启动，使用 `--output-root` 和 `--state` 指回原有位置。可用 `--output-root` 更改默认位置，用 `--save-root` 添加已有的可写目录。两种启动方式均支持多次指定 `--save-root`。例如，先在 GPU 主机创建 `~/exports`，再给上面的远程启动命令添加 `--save-root '~/exports'`。保留单引号让远端解析家目录。若使用双击启动器，在 `.launch.env` 中设置 `IMAP_OUTPUT=workspace/results` 和 `IMAP_SAVE_ROOTS=('~/exports')`。Mac 和 Linux 双击脚本还支持 `IMAP_STATE` 和 `IMAP_NO_PHONE=1`。修改启动参数后需重启 GPU 服务。

若只需可独立调用的 SfM，可以跳过上述完整安装。

```bash
bash scripts/bootstrap.sh sfm
bash scripts/bootstrap.sh sfm --check
bin/instantmap sfm -i "$HOME/data/scene/images" -o "$HOME/results/scene"
```

输出目录应为空或尚未创建。输入应为同一相机拍摄的等尺寸图像。对按文件名排序的连续帧增加 `--video`，视频文件可直接作为 `-i` 参数。完整安装的离线重建使用 `bin/instantmap gs -i INPUT -o OUTPUT`。

仅下载 `InstantMAP-SfM.zip` 时，安装脚本默认选择 `sfm`。此包不含完整工作台与 `bin/instantmap` 启动器。安装后在 Bash 中执行 `source scripts/env.sh`，使用 `python -m instantmap.sfm -i INPUT -o OUTPUT` 读取图像目录。输出目录须为新路径。详见独立包内的 README。

## InstantPGSR 和可选的 ZipDepth

标准完整安装已经构建 [InstantPGSR V2](INSTANTPGSR.md)。命令行通过 `gs --backend instantpgsr` 选择，网页在离线重建设置中切换训练器。Fast 每次更新轮换一台相机，Full 覆盖批内所有相机。安装器在 `workspace/pgsr/build-src` 中编译独立副本，向 `workspace/pgsr/lib` 发布扩展。请勿把该目录全局加入 `PYTHONPATH`。

已安装旧版 InstantMAP 的用户可以单独更新 InstantPGSR。使用项目的 GPU 环境，在项目根目录执行以下命令。

```bash
if [ -f .env ]; then source .env; fi
source scripts/env.sh
CUDA_VISIBLE_DEVICES=0 python3 -B scripts/build_instantpgsr.py
CUDA_VISIBLE_DEVICES=0 python3 -B scripts/check_native.py pgsr
```

ZipDepth 单目深度监督默认关闭。首次安装时，根据需要从下列命令选择一条。在已经配置好 Python 和 InstantGS 的主机上，可在同一条命令末尾加 `--reuse`。

```bash
CUDA_VISIBLE_DEVICES=0 bash scripts/bootstrap.sh full --with-zipdepth
CUDA_VISIBLE_DEVICES=0 bash scripts/bootstrap.sh full --with-tensorrt
```

`--with-tensorrt` 已经包含 ZipDepth，两项同时指定时按 TensorRT 处理。这两个选项都依赖 InstantPGSR，不能与 `sfm` 或 `--skip-pgsr` 同用。首次构建 TensorRT 需要 CUDA 12。若环境缺少 TensorRT 或 ONNX，安装器将可选组件装入 `workspace/zipdepth/trt_deps`。下载和解压可能占用数 GB 存储空间。重复安装会复用通过校验的源码、权重、已有依赖和兼容的引擎。更换 GPU 或 TensorRT 版本后，重新运行带 `--with-tensorrt` 的安装命令。

安装结束时会自动检查。以后可用相同选项加 `--check` 离线复检，不下载文件、不编译、不重建 TensorRT 引擎。

```bash
CUDA_VISIBLE_DEVICES=0 bash scripts/bootstrap.sh full --check --with-zipdepth
CUDA_VISIBLE_DEVICES=0 bash scripts/bootstrap.sh full --check --with-tensorrt
```

两种检查都先校验官方提交和权重，再通过 InstantPGSR 的 GPU 图像预处理和深度接口测试一批 8 张示例图。检查将选定后端的相对逆深度与同一输入的 PyTorch FP32 输出比较，要求结果有限且平均绝对差除以参考输出的平均绝对值小于 2%。TensorRT 检查强制加载匹配的引擎，不能回退到 PyTorch。普通 `full --check` 只检查原生扩展和可用接口，不要求下载模型，也不做这项 GPU 推理测试。

安装后在命令行明确启用单目深度监督，例如执行以下命令。

```bash
bin/instantmap gs --gpu 0 --backend instantpgsr --pgsr-preset fast --zipdepth \
    -i /data/scene/images -o /data/results/scene-zipdepth
```

如需单独准备模型，运行 `python3 -B scripts/setup_zipdepth.py`，只依赖 Git 和 Python 标准库。该脚本把[官方仓库固定提交](https://github.com/fabiotosi92/ZipDepth/tree/91f3fd21e131641f51e8d35736d1958350180e3a) 下载至 `workspace/zipdepth/ZipDepth`，从仓库内的 `checkpoints/` 取出 GPU 版 Base 权重，校验 SHA-256 后保存到 `workspace/zipdepth/zipdepth_base.pth`。脚本不会安装 Python 包或覆盖已有文件。运行 `python3 -B scripts/setup_zipdepth.py --check` 可离线检查代码版本及权重。离线部署时从已完成准备的机器复制这两个路径，保留仓库内的 `.git` 目录供校验。

训练器使用 ZipDepth 估计的相对逆深度。只有明确启用 `--zipdepth` 时才使用该先验。可同时传入 `--zipdepth-weight` 调节权重，默认值为 0.5，取值大于 0 且不超过 10。若扩展缺少 ZipDepth 接口或不支持新权重范围，请按上面的更新步骤重新编译 InstantPGSR 并重启服务。

标准安装可直接使用 PyTorch 推理。[TensorRT FP16 部署和评测说明](ZIPDEPTH.md)介绍了引擎构建、校验与两档质量实测。默认 `INSTANTMAP_ZIPDEPTH_BACKEND=auto` 优先使用本地兼容的 TensorRT 引擎，缺少引擎时使用 PyTorch。设为 `torch` 可固定采用 PyTorch，设为 `tensorrt` 则必须提前在目标 GPU 上构建匹配的引擎。

设置 `export INSTANTMAP_ZIPDEPTH_ROOT=/absolute/path/to/zipdepth` 后，安装、检查、TensorRT 构建、推理和网页实例会共用该资源目录。请在启动进程前设置。相对路径从 InstantMAP 工程根目录解析。若仅在 `setup_zipdepth.py` 指定 `--root`，请在后续命令中导出同一目录。独立推理见 [ZipDepth 单独使用](ZIPDEPTH_STANDALONE.md)。

编译后会在独立进程加载新扩展并检查接口，通过后才替换原生库。部分共享盘冷启动导入 PyTorch 较慢，默认检查超时为 300 秒，可在安装前设置 `export INSTANTMAP_PROBE_TIMEOUT=600`。已验证的新版本在服务启动时优先读取与扩展内容匹配的清单。

## 复用已有环境

默认安装写入项目的 `.venv/`、`.build/`、`.native/` 和 `runtime/`。完整安装会下载固定版本的 InstantGS。现有源码版本不一致时脚本会停止，避免覆盖本地改动。首次安装需要访问对应软件源。

复用独立环境时，把下列设置按需写入项目根目录的 `.env`。只使用可信配置文件，这些文件会作为 Bash 脚本执行。路径建议用绝对路径。

```bash
export INSTANTMAP_ENV_FILE="$HOME/envs/gsenv.sh"
export INSTANTGS_ROOT="$HOME/src/InstantGS"
export SFM_CUDA_HOME=/usr/local/cuda-12.1
```

`INSTANTMAP_ENV_FILE` 应激活已有 Python 环境并设置 Torch 使用的 `CUDA_HOME`。若同目录存在 `InstantGS/`，可省略 `INSTANTGS_ROOT`。先运行 `bash scripts/bootstrap.sh full --check`。仅缺本项目原生库时，执行 `bash scripts/bootstrap.sh full --reuse`。原 Python 环境应已提供 pycolmap、依赖包及已编译的 InstantGS。普通 `--reuse` 不调用 pip 或下载代码。只有显式加上 `--with-zipdepth` 或 `--with-tensorrt` 才会联网补齐尚未安装的可选组件。流式扩展需要源码头文件。若源码在外部，构建时会在 `runtime/InstantGS` 创建指向该目录的符号链接。

`bin/instantmap` 自动加载 `.env` 和 `scripts/env.sh`。手动调用 Python 时先在 Bash 中执行下列命令。

```bash
if [[ -f .env ]]; then source .env; fi
source scripts/env.sh
python -m instantmap --help
```

| 变量 | 作用 |
| --- | --- |
| `INSTANTMAP_VENV` | 默认是项目的 `.venv`，有外部环境脚本时以该脚本为准。 |
| `CUDA_HOME`、`SFM_CUDA_HOME` | Torch 和原生 SfM 的 CUDA 路径。默认共用同一 Toolkit。 |
| `SFM_ARCH`、`TORCH_CUDA_ARCH_LIST` | 目标设备架构，例如 A100 分别设置为 `sm_80` 和 `8.0`。 |
| `EIGEN_INCLUDE_DIR`、`JPEG_PREFIX` | 缺省值为 `/usr/include/eigen3` 和 `/usr`。 |
| `MAX_JOBS` | 编译 InstantGS 时并行任务数。内存紧张时可设为 1。 |

## 维护与排错

Mac 的 Wi-Fi 地址会随网络变化。在启动器的 `.launch.env` 设置 `IMAP_PHONE_INTERFACE=en0`，或在 `connect` 命令中传入 `--phone-interface en0`，即可跟随指定网卡。Linux 主机可指定本机网卡名，需要安装 `ip` 命令。该选项与固定地址 `--phone-ip`、`IMAP_PHONE_IP` 二选一。桌面入口保持在回环地址，手机端口只绑定指定网卡当前的 IPv4 地址。

工作台约每两秒检查一次网卡，在新地址监听成功后同步更新手机地址和已打开的二维码。也可在「手机扫描」的连接详情中点「刷新地址」重新检测。刷新地址不会主动解除配对或清空模型。网络切换让原连接断开时，手机需和电脑接入同一网络，再扫描新二维码。二维码过期可点「刷新二维码」，旧码随即失效。若指定了自有证书，证书需要涵盖新地址。

- `--check` 会加载本机动态库并检查 GPU 可见性。确认真实数据能用时，再跑一次代表性重建。仅通过导入检查无法验证显存上限、相机注册率或重建质量。
- 编译器找不到 nvcc 或 CUDA 头文件时，检查 `CUDA_HOME` 和 `SFM_CUDA_HOME`。避免把多个 CUDA 版本的 `lib64` 同时放进全局 `LD_LIBRARY_PATH`。
- 部分 C++ 内核按本机 CPU 指令集编译，流式扩展还会链接当前环境中 `_instantgs` 的路径。换机器、移动 Python 环境或切换 GPU 架构时，重新构建。跨机器部署只需复制源码与配置模板。
- 第三方 CudaSIFT 的 MIT 许可保留在 [vendor/LICENSE](../runtime/fast/gpu/vendor/LICENSE)。[InstantGS 源码](https://github.com/jonggul2/InstantGS/tree/e2a14b9df502f1dc5222d28f2b1e26707de389a2) 由安装脚本单独获取，遵循上游仓库的许可。构建入口只选择训练、图像加载和 CUDA 上下文扩展，跳过 Vulkan 桌面查看器，保留上游代码和训练策略。
