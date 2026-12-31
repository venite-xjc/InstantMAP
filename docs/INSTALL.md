# Installing InstantMAP · 安装 InstantMAP

[中文安装说明](#中文安装说明) · [Linux GPU host](#linux-gpu-host) · [Remote GPU](#remote-gpu) · [Windows](#windows)

Run the build once on the machine that will reconstruct your scenes. For a remote GPU, log in with `ssh my-gpu-host` first. Replace `my-gpu-host` with your SSH alias or `user@host`. For a local Windows GPU, [set up WSL2](#windows) first.

## Linux GPU host

### 1. Prepare the build tools

Use x86-64 Linux with Bash, an NVIDIA driver and a full [CUDA Toolkit 12.8](https://developer.nvidia.com/cuda-12-8-1-download-archive) including `nvcc`, cuBLAS and cuSOLVER. Follow the [Linux installation guide](https://docs.nvidia.com/cuda/archive/12.8.1/cuda-installation-guide-linux/index.html) for your distribution. The full build requires a GPU with compute capability **8.0 or higher**.

Install Git, a C++17 compiler with OpenMP, Eigen 3, the JPEG and libdeflate development libraries, and OpenSSL for phone capture. On Ubuntu or Debian, run the following if these packages are missing.

```bash
sudo apt-get update
sudo apt-get install -y git build-essential libeigen3-dev libjpeg-dev libdeflate-dev openssl
```

The installer uses **CPython 3.11** with development headers and `venv`. On Debian 12, run `sudo apt-get install -y python3.11 python3.11-dev python3.11-venv`. If your distribution ships a different Python and you have Conda, you can use `conda create -y -n imap-build python=3.11` followed by `conda activate imap-build`. Check the tools in the same shell.

```bash
nvidia-smi --query-gpu=index,name,compute_cap --format=csv
nvcc --version
g++ --version
python3.11 --version
python3.11 -m venv --help >/dev/null
```

If `nvcc` is missing, set `export CUDA_HOME=/usr/local/cuda-12.8` and `export PATH="$CUDA_HOME/bin:$PATH"` using your toolkit path. To select a custom interpreter, set `export PYTHON=/absolute/path/to/python3.11`. For SSH launches, put any required exports in a trusted `.env` in the project root so they also apply in new shells.

### 2. Clone the repository

```bash
mkdir -p "$HOME/code" "$HOME/data"
git clone https://github.com/venite-xjc/InstantMAP.git "$HOME/code/InstantMAP"
cd "$HOME/code/InstantMAP"
```

If GitHub asks you to sign in, use an account with repository access. With a GitHub SSH key, replace the HTTPS URL with `git@github.com:venite-xjc/InstantMAP.git`. If you already have a checkout, just enter its root directory.

### 3. Build and verify

The default full build includes InstantGS and InstantPGSR V2. With the full Git checkout, `bash scripts/bootstrap.sh` and `bash scripts/bootstrap.sh full` install the same components. The example uses GPU 0. To build just SfM or include ZipDepth, choose a different build from the table to replace the first line. On a multi-GPU host, use the same device index for the build and `--gpu`.

```bash
CUDA_VISIBLE_DEVICES=0 bash scripts/bootstrap.sh full
bin/instantmap doctor --gpu 0
```

| Installation | Build command |
|---|---|
| Image folders or video → COLMAP, without PyTorch | `bash scripts/bootstrap.sh sfm` |
| Add incremental SfM without the trainers | `bash scripts/bootstrap.sh sfm --with-online` |
| Full workbench with InstantGS and InstantPGSR | `bash scripts/bootstrap.sh full` |
| Full build with ZipDepth Base | `bash scripts/bootstrap.sh full --with-zipdepth` |
| Include ZipDepth and build a TensorRT FP16 engine | `bash scripts/bootstrap.sh full --with-tensorrt` |

The installer creates `.venv`, installs the Python packages, compiles the native libraries and runs checks. The full build also fetches a pinned InstantGS revision and the PyTorch 2.8.0 and torchvision 0.23.0 CUDA 12.8 wheels. Allow access to PyPI, GitHub and `download.pytorch.org` during setup. The launcher loads the environment automatically.

Look for **SfM OK** in the build log. The full build also prints **InstantGS + Stream + Web OK** and **InstantPGSR V2 OK**. ZipDepth and TensorRT are optional. To repeat the checks offline, append `--check` to the chosen build command, keeping any feature flags. Use `--reuse` only with an existing environment that already has the required packages and, for `full`, a built InstantGS extension.

The separate `InstantMAP-SfM.zip` archive has its own launcher instructions. After building, run `source scripts/env.sh` in Bash and use `python -m instantmap.sfm --help`. The examples below use the full Git checkout.

Phone scans use InstantGS for the live preview and InstantPGSR Fast after capture. A saved trainer choice takes precedence. If V2 is unavailable, the service uses InstantGS. The CLI and ordinary offline jobs still default to InstantGS.

### 4. Try a reconstruction

Point `-i` at 3 to 4,096 overlapping, same-size JPEG or PNG photos from one camera. Use a new or empty output directory. The example assumes your photos are in `~/data/scene/images`.

```bash
bin/instantmap sfm --gpu 0 -i "$HOME/data/scene/images" -o ./results/first-sfm
ls ./results/first-sfm/sparse/0
```

You should see `cameras.bin`, `images.bin` and `points3D.bin`. Open `results/first-sfm/metrics.json` to check registration and timing. With the full build you can [train a Gaussian scene](../README.md#render-new-views) or open the workbench below.

## Local and remote workbenches

On a **local Linux desktop**, run the following from the project root.

```bash
bin/instantmap serve --gpu 0 --input-root "$HOME/data" --open
```

Open [the workbench](http://127.0.0.1:17501/). Select a folder on the GPU host or [scan with a phone](../README.md#live-capture). For desktop-only use, add `--no-phone` to `serve` or `connect`. Phone capture needs a LAN address and OpenSSL or a certificate and key on the desktop.

### Remote GPU

After building `full` on the server, open a **local terminal** on Linux or macOS. The desktop needs Git, Python 3.9+ and OpenSSH. Clone the matching version here too. Only the GPU host runs `bootstrap.sh`.

```bash
git clone https://github.com/venite-xjc/InstantMAP.git
cd InstantMAP
bin/instantmap connect my-gpu-host --start --project code/InstantMAP --gpu 0 \
    --input-root '~/data' --open
```

`--start` launches the service on the server if needed. Keep this terminal open. The project path is relative to the remote home directory. The single quotes on `'~/data'` let the server expand the path. Changes to startup options take effect when the GPU service next starts.

The home page lists paths as seen by the GPU service. The default folders are `workspace/results` and `workspace/state` inside the GPU checkout. Existing data in a custom workspace stays where it is. Point `--output-root` and `--state` at those folders when starting the service. Add `--save-root` for additional export locations.

### Windows

Install Git and Python 3.11 or newer on Windows. Open PowerShell and clone the desktop launcher.

```powershell
git clone https://github.com/venite-xjc/InstantMAP.git
cd InstantMAP
```

**Remote GPU.** Install the [Windows OpenSSH client](https://learn.microsoft.com/en-us/windows-server/administration/openssh/openssh_install_firstuse). Once `ssh my-gpu-host` works and `full` is installed on the server, connect directly from PowerShell.

```powershell
.\instantmap.cmd connect my-gpu-host --start --project code/InstantMAP --gpu 0 --input-root '~/data' --open
```

**Local GPU.** Install [WSL2](https://learn.microsoft.com/en-us/windows/wsl/install) and the NVIDIA driver on Windows. Follow [NVIDIA's WSL guide](https://docs.nvidia.com/cuda/wsl-user-guide/index.html) to install the toolkit inside the distribution. WSL uses the Windows driver. Run the [Linux build steps](#linux-gpu-host) inside WSL2, preferably on its Linux filesystem.

When keeping the Windows client and WSL build in separate directories, use the same release and set the distribution and Linux project path in PowerShell. Omit the first variable for the default distribution. The project variable defaults to the current checkout translated by `wslpath`.

```powershell
$env:INSTANTMAP_WSL_DISTRO = 'Ubuntu'
$env:INSTANTMAP_WSL_ROOT = '/home/yourname/code/InstantMAP'
.\instantmap.cmd doctor --gpu 0
.\instantmap.cmd serve --input-root 'D:\Photos' --output-root 'D:\Maps' --open
```

To run from the command line, use these examples with your own photo and output folders.

```powershell
.\instantmap.cmd sfm -i 'D:\Photos\Garden' -o 'D:\Maps\Garden SfM'
.\instantmap.cmd gs -i 'D:\Photos\Garden' -o 'D:\Maps\Garden GS'
```

Double-clicking `instantmap.cmd` runs `serve --open`. For that shortcut, save any required variables and an optional `INSTANTMAP_WINDOWS_INPUT` folder in Windows user environment settings. Use an existing local drive folder or an absolute Linux path. A WSL workbench accepts drive paths pasted into the input field and checks them against the configured roots. The UI displays the translated Linux paths. Keep the capture workspace on the Linux filesystem.

The Windows client opens the browser using [WSL localhost forwarding](https://learn.microsoft.com/en-us/windows/wsl/networking). Phone HTTPS runs on the Windows LAN adapter. Use `--phone-interface 'Wi-Fi'` or `--phone-ip` to select it. The client checks PATH and conventional Git for Windows locations for OpenSSL. Supply `--cert` and `--key` on the desktop for trusted HTTPS. Keep the desktop port local. Only the phone HTTPS port needs to be reachable from a trusted phone.

## 中文安装说明

在实际执行重建的机器上编译一次即可。使用远程 GPU 时，先用 `ssh my-gpu-host` 登录服务器，把 `my-gpu-host` 换成自己的 SSH 别名或 `用户名@主机地址`。使用 Windows 本机显卡时，先[配置 WSL2](#windows-本机与远程连接)，再在 WSL 里完成下面的步骤。

### 第一步　准备 GPU 主机

使用 Linux x86-64、Bash 和 NVIDIA 显卡。完整版需要计算能力 **8.0 及以上** 的 GPU。按 [NVIDIA 安装指南](https://docs.nvidia.com/cuda/archive/12.8.1/cuda-installation-guide-linux/index.html)安装驱动和完整的 [CUDA Toolkit 12.8](https://developer.nvidia.com/cuda-12-8-1-download-archive)，包括 `nvcc`、cuBLAS 和 cuSOLVER。

编译还需要 Git、支持 C++17 和 OpenMP 的编译器、Eigen 3、libjpeg 和 libdeflate 开发包。手机 HTTPS 连接需要 OpenSSL。Ubuntu 或 Debian 上可以用以下命令安装这些依赖。

```bash
sudo apt-get update
sudo apt-get install -y git build-essential libeigen3-dev libjpeg-dev libdeflate-dev openssl
```

安装脚本使用 **CPython 3.11**，需要对应的开发头文件和 `venv`。Debian 12 上可运行 `sudo apt-get install -y python3.11 python3.11-dev python3.11-venv`。如果系统自带其他版本的 Python 且已经装了 Conda，可依次执行 `conda create -y -n imap-build python=3.11` 和 `conda activate imap-build`。在同一个终端检查环境。

```bash
nvidia-smi --query-gpu=index,name,compute_cap --format=csv
nvcc --version
g++ --version
python3.11 --version
python3.11 -m venv --help >/dev/null
```

如果找不到 `nvcc`，按实际安装位置执行 `export CUDA_HOME=/usr/local/cuda-12.8` 和 `export PATH="$CUDA_HOME/bin:$PATH"`。若 Python 在自定义目录，设置 `export PYTHON=/absolute/path/to/python3.11`。远程启动会新开一个终端环境，需要长期生效的路径可写进项目根目录的 `.env`。这个文件按 Bash 脚本执行，只使用可信配置。

### 第二步　克隆源码

```bash
mkdir -p "$HOME/code" "$HOME/data"
git clone https://github.com/venite-xjc/InstantMAP.git "$HOME/code/InstantMAP"
cd "$HOME/code/InstantMAP"
```

如果 GitHub 要求登录，请使用有仓库访问权限的账号。已配置 GitHub SSH 密钥时，可将上面的 HTTPS 地址替换为 `git@github.com:venite-xjc/InstantMAP.git`。已克隆过的用户直接进入项目根目录即可。

### 第三步　安装并检查

从 Git 克隆完整仓库后，`bash scripts/bootstrap.sh` 和 `bash scripts/bootstrap.sh full` 都会安装完整版。

- **完整版** 包含网页工作台、手机扫描、InstantGS 和 InstantPGSR V2，直接运行下面两行。
- **仅 SfM** 时，把第一行末尾的 `full` 换成 `sfm`。需要增量式 SfM 时用 `sfm --with-online`。
- **启用 ZipDepth** 时，在第一行末尾加 `--with-zipdepth` 或 `--with-tensorrt`。详见[安装选项](#选择安装范围)。

多卡机器上将两个 `0` 换成目标显卡编号。

```bash
CUDA_VISIBLE_DEVICES=0 bash scripts/bootstrap.sh full
bin/instantmap doctor --gpu 0
```

脚本自动创建 `.venv`，安装依赖，编译原生库并检查。完整版还会下载固定版本的 InstantGS，以及 PyTorch 2.8.0 和 torchvision 0.23.0 的 cu128 安装包。首次安装需要能访问 PyPI、GitHub 和 `download.pytorch.org`。后续使用 `bin/instantmap` 会自动加载环境。

安装日志出现 **SfM OK** 代表 SfM 通过检查。完整版还会显示 **InstantGS + Stream + Web OK** 和 **InstantPGSR V2 OK**。ZipDepth 和 TensorRT 是可选组件，默认不安装。以后在原安装命令末尾加 `--check`，保留其他功能选项，就能离线复检。

手机扫描和补拍时使用 InstantGS 实时预览，停拍后默认使用 InstantPGSR 快速档。服务端优先使用已保存的选择。若 V2 不可用，停拍后会使用 InstantGS。命令行和普通离线任务仍默认使用 InstantGS。

### 第四步　试跑一次 SfM

准备同一相机拍摄的 3 到 4,096 张等尺寸 JPEG 或 PNG 照片，相邻视角应有重叠。把照片放在 `~/data/scene/images`，或将 `-i` 换成自己的目录。输出目录应为空或尚未创建。

```bash
bin/instantmap sfm --gpu 0 -i "$HOME/data/scene/images" -o ./results/first-sfm
ls ./results/first-sfm/sparse/0
```

成功后会看到 COLMAP 的 `cameras.bin`、`images.bin` 和 `points3D.bin`。在 `results/first-sfm/metrics.json` 中可以查看注册率和各阶段耗时。完整版还可以[训练高斯场景](../README.zh-CN.md#从新视角浏览场景)。连续帧目录按文件名排序后可加 `--video`，视频文件可以直接传给 `-i`。

### 启动工作台

**本地 Linux 工作站**在项目目录运行下列命令，浏览器会打开[工作台](http://127.0.0.1:17501/)。在首页选择照片或视频，也可以用[手机扫码建图](../README.zh-CN.md#手机实时建图)。只使用桌面端时，给 `serve` 或 `connect` 加上 `--no-phone` 即可。

```bash
bin/instantmap serve --gpu 0 --input-root "$HOME/data" --open
```

### 远程连接

在服务器安装完整版后，回到 **Mac 或 Linux 客户端**，新开本地终端。准备 Git、Python 3.9+ 和 OpenSSH，手机扫描还需要 OpenSSL 或自己的证书。客户端克隆同一版本的源码即可，只有 GPU 主机需要编译。

```bash
git clone https://github.com/venite-xjc/InstantMAP.git
cd InstantMAP
bin/instantmap connect my-gpu-host --start --project code/InstantMAP --gpu 0 \
    --input-root '~/data' --open
```

`--start` 会在需要时启动远程服务。使用期间保持本地终端开启。`--project` 相对于远程用户的家目录，`'~/data'` 的单引号让服务器解析路径。浏览器会打开[本机工作台](http://127.0.0.1:17501/)，素材和结果都在 GPU 主机上。

### Windows 本机与远程连接

Windows 桌面启动器需要 Git 和 Python 3.11 或更新版本。先在 PowerShell 里克隆桌面端源码。

```powershell
git clone https://github.com/venite-xjc/InstantMAP.git
cd InstantMAP
```

**使用远程 GPU** 时，装好 [Windows OpenSSH 客户端](https://learn.microsoft.com/en-us/windows-server/administration/openssh/openssh_install_firstuse)，确认 `ssh my-gpu-host` 可以登录已安装完整版的服务器，再从 PowerShell 连接。

```powershell
.\instantmap.cmd connect my-gpu-host --start --project code/InstantMAP --gpu 0 --input-root '~/data' --open
```

**使用本机 NVIDIA 显卡** 时，在 Windows 安装 [WSL2](https://learn.microsoft.com/en-us/windows/wsl/install) 和 NVIDIA 驱动。在 WSL2 的 Linux 发行版中按 [NVIDIA 指南](https://docs.nvidia.com/cuda/wsl-user-guide/index.html)安装 CUDA Toolkit，接着在 Linux 文件系统中按[上面的步骤](#中文安装说明)克隆并编译。WSL 使用 Windows 端驱动。

Windows 端与 WSL 内的项目请使用同一版本。假设在 WSL 里安装到了 `/home/yourname/code/InstantMAP`，请在 Windows 端项目根目录的 PowerShell 执行以下命令。

```powershell
$env:INSTANTMAP_WSL_DISTRO = 'Ubuntu'
$env:INSTANTMAP_WSL_ROOT = '/home/yourname/code/InstantMAP'
.\instantmap.cmd doctor --gpu 0
.\instantmap.cmd serve --input-root 'D:\照片' --output-root 'D:\重建结果' --open
```

默认使用 WSL 的默认发行版，项目路径默认取 Windows 端当前项目映射到 WSL 的位置。双击 `instantmap.cmd` 等同于 `serve --open`。如需长期使用这个快捷方式，在 Windows 用户环境变量中设置发行版、WSL 项目路径以及可选的 `INSTANTMAP_WINDOWS_INPUT` 素材目录。离线命令行示例见上方 Windows 小节。工作台输入框支持粘贴已授权目录下的 Windows 盘符路径，首页显示 WSL 中的实际目录。建议采集记录和状态目录保留在 WSL 文件系统内。

Windows 浏览器通过本机回环端口访问 WSL 服务。手机 HTTPS 在 Windows 的局域网网卡上监听，优先查找 PATH 或常见 Git for Windows 安装目录中的 OpenSSL，也可提供自己的 `--cert` 和 `--key`。使用 `--phone-interface 'Wi-Fi'` 或 `--phone-ip` 指定网卡。只用离线工作台时加 `--no-phone`。

### 存储目录

工作台首页显示 GPU 主机上的实际目录。默认保存目录是项目下的 `workspace/results`，状态和手机采集保存在 `workspace/state`。若之前从其他工作目录启动，使用 `--output-root` 和 `--state` 指回原有位置。可用 `--output-root` 更改默认位置，用 `--save-root` 添加已有的可写目录。两种启动方式均支持多次指定 `--save-root`。例如，先在 GPU 主机创建 `~/exports`，再给上面的远程启动命令添加 `--save-root '~/exports'`。保留单引号让远端解析家目录。若使用双击启动器，在 `.launch.env` 中设置 `IMAP_OUTPUT=workspace/results` 和 `IMAP_SAVE_ROOTS=('~/exports')`。Mac 和 Linux 双击脚本还支持 `IMAP_STATE` 和 `IMAP_NO_PHONE=1`。修改启动参数后需重启 GPU 服务。

## 选择安装范围

| 命令 | 依赖和用途 |
| --- | --- |
| `bash scripts/bootstrap.sh sfm` | 图像目录 → COLMAP 稀疏模型。只安装 `requirements-sfm.txt`，无需 PyTorch、InstantGS 或 Web 服务。 |
| `bash scripts/bootstrap.sh sfm --with-online` | 同时安装离线和增量式 SfM，无需训练器。使用 `sfm --check --with-online` 验证。 |
| `bash scripts/bootstrap.sh full` | 安装 SfM、InstantGS、InstantPGSR V2、流式重建和网页服务。手机停拍后默认使用 InstantPGSR 快速档。 |
| `bash scripts/bootstrap.sh full --with-zipdepth` | 完整安装并获取 ZipDepth Base 源码和权重，在 GPU 上验证 PyTorch 推理。 |
| `bash scripts/bootstrap.sh full --with-tensorrt` | 包含 ZipDepth，为当前 GPU 构建或复用 TensorRT FP16 引擎并验证推理。 |
| `bash scripts/bootstrap.sh full --check` | 检查 Python 环境、驱动、动态库和模块导入。单独的子进程验证 InstantPGSR，避免与 InstantGS 加载同名模块。也可换成 `sfm --check`。 |
| `bash scripts/bootstrap.sh full --reuse` | 复用已有的 Python 与 InstantGS 扩展，重编本项目的原生库及 InstantPGSR 并检查。也可换成 `sfm --reuse`。 |
| `bash scripts/bootstrap.sh full --skip-pgsr` | 跳过 InstantPGSR 编译及检查，保留已安装的文件。此选项也适用于 `full --reuse` 和 `full --check`。 |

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
| `SFM_BACKEND` | SfM 原生后端：默认 `cuda`；离线 AMD 路径设置为 `hip`。 |
| `SFM_ROCM_HOME` | HIP 工具链与库根目录，默认 `/opt/rocm`（也可用 `ROCM_PATH`/`HIP_PATH`）。 |
| `SFM_ARCH`、`TORCH_CUDA_ARCH_LIST` | 目标设备架构，例如 CUDA A100 分别设置为 `sm_80` 和 `8.0`；HIP 例如 `gfx1103`。 |
| `EIGEN_INCLUDE_DIR`、`JPEG_PREFIX` | 缺省值为 `/usr/include/eigen3` 和 `/usr`。 |
| `MAX_JOBS` | 编译 InstantGS 时并行任务数。内存紧张时可设为 1。 |

## 维护与排错

Mac 的 Wi-Fi 地址会随网络变化。在启动器的 `.launch.env` 设置 `IMAP_PHONE_INTERFACE=en0`，或在 `connect` 命令中传入 `--phone-interface en0`，即可跟随指定网卡。Linux 主机可指定本机网卡名，需要安装 `ip` 命令。该选项与固定地址 `--phone-ip`、`IMAP_PHONE_IP` 二选一。桌面入口保持在回环地址，手机端口只绑定指定网卡当前的 IPv4 地址。

工作台约每两秒检查一次网卡，在新地址监听成功后同步更新手机地址和已打开的二维码。也可在「手机扫描」的连接详情中点「刷新地址」重新检测。刷新地址不会主动解除配对或清空模型。网络切换让原连接断开时，手机需和电脑接入同一网络，再扫描新二维码。二维码过期可点「刷新二维码」，旧码随即失效。若指定了自有证书，证书需要涵盖新地址。

- `--check` 会加载本机动态库并检查 GPU 可见性。确认真实数据能用时，再跑一次代表性重建。仅通过导入检查无法验证显存上限、相机注册率或重建质量。
- 编译器找不到 nvcc 或 CUDA 头文件时，检查 `CUDA_HOME` 和 `SFM_CUDA_HOME`。避免把多个 CUDA 版本的 `lib64` 同时放进全局 `LD_LIBRARY_PATH`。
- 部分 C++ 内核按本机 CPU 指令集编译，流式扩展还会链接当前环境中 `_instantgs` 的路径。换机器、移动 Python 环境或切换 GPU 架构时，重新构建。跨机器部署只需复制源码与配置模板。
- 第三方 CudaSIFT 的 MIT 许可保留在 [vendor/LICENSE](../runtime/fast/gpu/vendor/LICENSE)。[InstantGS 源码](https://github.com/jonggul2/InstantGS/tree/e2a14b9df502f1dc5222d28f2b1e26707de389a2) 由安装脚本单独获取，遵循上游仓库的许可。构建入口只选择训练、图像加载和 CUDA 上下文扩展，跳过 Vulkan 桌面查看器，保留上游代码和训练策略。
