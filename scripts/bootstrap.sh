#!/usr/bin/env bash
# Install and compile on the machine that hosts the GPU. No root access needed.
set -eo pipefail
root=$(cd "$(dirname "$0")/.." && pwd -P)
# The standalone source archive has no trainer requirements or UI.
default_target=full
if [[ -f "$root/requirements-sfm.txt" && ! -f "$root/requirements.txt" ]]; then
    default_target=sfm
fi
target="$default_target"
mode=install
skip_pgsr=0
with_zipdepth=0
with_tensorrt=0
with_online=0
usage() {
    echo "Default target: $default_target"
    cat <<'HELP'
Usage: bash scripts/bootstrap.sh [sfm|full] [--reuse|--check] [--with-online]
       [--skip-pgsr | --with-zipdepth | --with-tensorrt]

sfm    Build standalone SfM, without Torch or InstantGS.
--with-online  Add incremental tracking and BA to standalone SfM. Included in full.
full   Build SfM, InstantGS, InstantPGSR V2, streaming adapters and Web service.
       Includes InstantPGSR Fast for post-capture reconstruction by default.
       Uses a project virtualenv and a pinned InstantGS checkout.
--reuse  Use the current environment and prebuilt InstantGS. Only explicitly
         requested ZipDepth or TensorRT components can trigger downloads.
--check  Offline verification only. No installs, builds or downloads.
--skip-pgsr  Skip the separate InstantPGSR build and checks. Keep existing files.
--with-zipdepth  Include ZipDepth Base and test GPU inference with PyTorch.
--with-tensorrt  Include ZipDepth, build the GPU-specific TensorRT engine and
                 test GPU inference. Missing wheels install under workspace/.
HELP
}
die() { echo "InstantMAP: $*" >&2; exit 1; }
for arg in "$@"; do
    case "$arg" in
        sfm|full) target="$arg" ;;
        --reuse|--check) [[ $mode == install ]] || die "Choose only one mode"; mode="${arg#--}" ;;
        --skip-pgsr) skip_pgsr=1 ;;
        --with-zipdepth) with_zipdepth=1 ;;
        --with-online) with_online=1 ;;
        --with-tensorrt) with_zipdepth=1; with_tensorrt=1 ;;
        --help|-h) usage; exit 0 ;;
        *) usage >&2; exit 2 ;;
    esac
done
if (( with_zipdepth )) && [[ $target != full || $skip_pgsr == 1 ]]; then
    die "--with-zipdepth and --with-tensorrt require full without --skip-pgsr"
fi
if [[ $target == full && $default_target == sfm ]]; then
    die "This is the standalone SfM package. Get the full InstantMAP source for training and the web UI."
fi
check_flags=()
if [[ $target == sfm ]]; then
    if (( with_online )); then check_flags=(--with-online); fi
elif (( skip_pgsr )); then check_flags=(--skip-pgsr)
elif (( with_tensorrt )); then check_flags=(--with-tensorrt)
elif (( with_zipdepth )); then check_flags=(--with-zipdepth)
fi
if [[ -f "$root/.env" ]]; then source "$root/.env"; fi
backend="${SFM_BACKEND:-cuda}"
[[ $backend == cuda || $backend == hip ]] || die "SFM_BACKEND must be cuda or hip"
if [[ $backend == hip ]]; then
    [[ $target == sfm ]] || die "SFM_BACKEND=hip supports the offline sfm target only; full and online remain CUDA-only"
    (( with_online == 0 )) || die "SFM_BACKEND=hip does not support --with-online"
fi
export SFM_BACKEND="$backend"
[[ $(uname -sm) == 'Linux x86_64' ]] || die 'Build on an x86_64 Linux GPU host. On Mac, use bin/instantmap connect.'
if [[ $mode == install ]]; then
    [[ -z ${INSTANTMAP_ENV_FILE:-} && -z ${INSTANTMAP_PYTHON:-} ]] ||
        die "External environment selected. Use --reuse or unset INSTANTMAP_ENV_FILE and INSTANTMAP_PYTHON."
    venv="${INSTANTMAP_VENV:-$root/.venv}"
    if [[ ! -f "$venv/pyvenv.cfg" ]]; then
        python_cmd="${PYTHON:-python3.11}"
        command -v "$python_cmd" >/dev/null || die "Install Python 3.11 with venv, or set PYTHON to the path of python3.11."
        "$python_cmd" -c 'import sys; sys.exit(sys.version_info[:2] != (3, 11))' ||
            die "Set PYTHON to a Python 3.11 interpreter."
        "$python_cmd" -m venv "$venv"
    fi
fi
source "$root/scripts/env.sh"
python_cmd="${INSTANTMAP_PYTHON:-python3}"
if [[ $mode == install ]]; then
    python_cmd="$INSTANTMAP_VENV/bin/python"
    "$python_cmd" -c 'import sys; sys.exit(sys.version_info[:2] != (3, 11))' ||
        die "Expected Python 3.11 in $INSTANTMAP_VENV. Set INSTANTMAP_VENV to a fresh directory."
fi
if [[ $mode == reuse ]]; then
    # Check the shared Python ABI and dependencies before a lengthy native build.
    "$python_cmd" -B -c 'import cv2, numpy, PIL, pycolmap, scipy' ||
        die 'Missing SfM dependencies in the selected Python. Install requirements-sfm.txt or use the managed environment.'
fi
if [[ $mode != check ]]; then
    command -v g++ >/dev/null || die "Install g++"
    [[ -e "${EIGEN_INCLUDE_DIR:-/usr/include/eigen3}/Eigen/Core" ]] || die "Install libeigen3-dev or set EIGEN_INCLUDE_DIR"
    if [[ $backend == hip ]]; then
        rocm="${SFM_ROCM_HOME:-${ROCM_PATH:-${HIP_PATH:-/opt/rocm}}}"
        [[ -x "$rocm/bin/hipcc" ]] || die "Set SFM_ROCM_HOME to the ROCm toolkit root"
        if [[ -z ${SFM_ARCH:-} ]]; then
            if command -v amdgpu-arch >/dev/null 2>&1; then
                SFM_ARCH="$(amdgpu-arch 2>/dev/null | head -n1 || true)"
            fi
            if [[ -z $SFM_ARCH && -x "$rocm/bin/rocm_agent_enumerator" ]]; then
                SFM_ARCH="$("$rocm/bin/rocm_agent_enumerator" 2>/dev/null | grep -m1 '^gfx' || true)"
            fi
            [[ -n $SFM_ARCH ]] || die "Set SFM_ARCH, e.g. gfx1103"
            export SFM_ARCH
        fi
        [[ $SFM_ARCH == gfx* ]] || die "Use a HIP architecture like gfx1103"
        echo "Building $target for $SFM_ARCH using $rocm (HIP)"
    else
        [[ -x "$SFM_CUDA_HOME/bin/nvcc" ]] || die "Set SFM_CUDA_HOME to the CUDA toolkit root"
        if [[ -z ${SFM_ARCH:-} ]]; then
            gpu="${CUDA_VISIBLE_DEVICES:-0}"
            compute=$(nvidia-smi --id="${gpu%%,*}" --query-gpu=compute_cap --format=csv,noheader) ||
                die "Set SFM_ARCH, e.g. sm_80"
            export SFM_ARCH="sm_${compute/./}"
        fi
        [[ $SFM_ARCH =~ ^sm_([0-9]+)([0-9])$ ]] || die "Use an architecture like sm_80"
        capability="${BASH_REMATCH[1]}.${BASH_REMATCH[2]}"
        export TORCH_CUDA_ARCH_LIST="${TORCH_CUDA_ARCH_LIST:-$capability}"
        if [[ $target == full ]]; then
            (( ${SFM_ARCH#sm_} >= 80 )) || die "InstantGS requires compute capability 8.0 or newer"
        fi
        echo "Building $target for $SFM_ARCH using $SFM_CUDA_HOME"
    fi
fi

revision=e2a14b9df502f1dc5222d28f2b1e26707de389a2
repo=https://github.com/jonggul2/InstantGS.git
if [[ $mode == install ]]; then
    if [[ $target == sfm ]]; then
        "$python_cmd" -m pip install -r "$root/requirements-sfm.txt"
    else
        [[ -x "$CUDA_HOME/bin/nvcc" ]] || die "Set CUDA_HOME to CUDA 12.8"
        if [[ ! -e "$INSTANTGS_ROOT" && ! -L "$INSTANTGS_ROOT" ]]; then
            # Keep a failed network fetch out of the permanent source tree.
            mkdir -p "$(dirname "$INSTANTGS_ROOT")"
            checkout=$(mktemp -d "$INSTANTGS_ROOT.fetch.XXXXXX")
            git init -q "$checkout"
            git -C "$checkout" fetch --depth=1 "$repo" "$revision"
            git -C "$checkout" checkout --detach FETCH_HEAD
            mv -Tn "$checkout" "$INSTANTGS_ROOT"
        fi
        [[ $(git -C "$INSTANTGS_ROOT" rev-parse HEAD) == "$revision" ]] ||
            die "Expected InstantGS $revision. Existing checkout left untouched."
        "$python_cmd" -m pip install -r "$root/requirements.txt"
        "$python_cmd" -m pip install --index-url https://download.pytorch.org/whl/cu128 \
            torch==2.8.0 torchvision==0.23.0
        mkdir -p "$root/.native" "$root/.build/instantgs"
        # Publish the newly created checkout and extension directory on PYTHONPATH.
        source "$root/scripts/env.sh"
        (cd "$INSTANTGS_ROOT" && "$python_cmd" "$root/scripts/build_instantgs.py" \
            build_ext --build-lib "$root/.native" --build-temp "$root/.build/instantgs")
    fi
fi
if [[ $mode != check ]]; then
    if [[ $target == full ]]; then
        [[ -d "$INSTANTGS_ROOT/instantgs" ]] || die "Set INSTANTGS_ROOT to the InstantGS checkout"
        # Existing Stream adapters expect headers under runtime/InstantGS.
        headers="$root/runtime/InstantGS"
        if [[ ! -e $headers && ! -L $headers ]]; then
            ln -s "$(cd "$INSTANTGS_ROOT" && pwd -P)" "$headers"
        fi
        [[ $headers -ef "$INSTANTGS_ROOT" ]] || die "runtime/InstantGS conflicts with INSTANTGS_ROOT"
        "$python_cmd" -c 'import torch, instantgs, _instantgs'
    fi
    bash "$root/runtime/fast/build.sh" "$target"
    if [[ $target == sfm && $with_online == 1 ]]; then
        bash "$root/runtime/stream/build.sh" sfm
    fi
    if [[ $target == full ]]; then
        INSTANTMAP_PYTHON="$python_cmd" bash "$root/runtime/stream/build.sh"
        if (( ! skip_pgsr )); then
            "$python_cmd" -B "$root/scripts/build_instantpgsr.py"
        fi
        if (( with_zipdepth )); then
            "$python_cmd" -B "$root/scripts/setup_zipdepth.py"
        fi
        if (( with_tensorrt )); then
            # Avoid a multi-GB wheel download on subsequent installations.
            # Use the same workspace-first imports as the engine builder.
            trt_flags=()
            if ! "$python_cmd" -B - <<'PY'
import torch
from instantmap.zipdepth.trt import bindings, local_packages
try:
    with local_packages():
        import onnx
        trt = bindings()
        if not hasattr(trt, 'OnnxParser'):
            raise ImportError("Missing TensorRT ONNX parser")
except (ImportError, OSError):
    raise SystemExit(1)
PY
            then
                trt_flags=(--install-deps)
            fi
            "$python_cmd" -B "$root/scripts/build_zipdepth_trt.py" "${trt_flags[@]}"
        fi
    fi
fi
"$python_cmd" "$root/scripts/check_native.py" "$target" "${check_flags[@]}"

