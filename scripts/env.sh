#!/usr/bin/env bash
# Source this file. It never installs software, selects a GPU or changes cwd.
_instantmap_load() {
    local root before saved cwd requested_gs settings ROOT
    root="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd -P)" || return 1
    before="${PYTHONPATH:-}"
    requested_gs="${INSTANTGS_ROOT:-}"
    settings="${INSTANTMAP_ENV_FILE:-}"
    cwd="$PWD"
    export INSTANTMAP_ROOT="$root"
    export INSTANTMAP_VENV="${INSTANTMAP_VENV:-$root/.venv}"
    if [[ -n $settings ]]; then
        [[ -r "$settings" ]] || { echo "Unreadable INSTANTMAP_ENV_FILE: $settings" >&2; return 1; }
        # This is a trusted operator-supplied Bash environment, never a job parameter.
        [[ $settings == /* ]] || settings="$cwd/$settings"
        export INSTANTMAP_ENV_FILE="$settings"
        source "$settings" || return 1
        if [[ $PWD != "$cwd" ]]; then cd "$cwd" || return 1; fi
        if [[ -z $requested_gs && -d "${settings%/*}/InstantGS" ]]; then
            requested_gs="${settings%/*}/InstantGS"
        fi
    elif [[ -f "$INSTANTMAP_VENV/bin/activate" ]]; then
        source "$INSTANTMAP_VENV/bin/activate" || return 1
    fi
    export INSTANTGS_ROOT="${requested_gs:-${INSTANTGS_ROOT:-$root/runtime/InstantGS}}"
    if [[ -z ${CUDA_HOME:-} ]] && command -v nvcc >/dev/null 2>&1; then
        CUDA_HOME="$(cd "$(dirname "$(command -v nvcc)")/.." && pwd -P)" || return 1
    fi
    export CUDA_HOME="${CUDA_HOME:-/usr/local/cuda}"
    export SFM_CUDA_HOME="${SFM_CUDA_HOME:-$CUDA_HOME}"
    if [[ -d $CUDA_HOME/targets/x86_64-linux/include ]]; then
        export CUDA_INC_PATH="${CUDA_INC_PATH:-$CUDA_HOME/targets/x86_64-linux/include}"
    else
        export CUDA_INC_PATH="${CUDA_INC_PATH:-$CUDA_HOME/include}"
    fi
    export JPEG_PREFIX="${JPEG_PREFIX:-/usr}"
    export MAX_JOBS="${MAX_JOBS:-3}"
    export OMP_NUM_THREADS="${INSTANTMAP_OMP_THREADS:-6}" OPENBLAS_NUM_THREADS=1
    export PYTHONDONTWRITEBYTECODE=1 PYTHONNOUSERSITE=1
    export PYTORCH_CUDA_ALLOC_CONF="${PYTORCH_CUDA_ALLOC_CONF:-expandable_segments:False}"
    # Keep the Torch ABI of an existing installation. Avoid global LD_LIBRARY_PATH
    # overrides that can mix the SfM toolkit with Torch's cuBLAS and cuSOLVER.
    saved="${PYTHONPATH:-$before}"
    local pythonpath="$root:$root/runtime/fast:$root/runtime/fast/gpu:$root/runtime/stream:$root/runtime/fast/pydeps"
    if [[ -d "$INSTANTGS_ROOT" ]]; then pythonpath="$pythonpath:$INSTANTGS_ROOT"; fi
    if [[ -d "$root/.native" ]]; then pythonpath="$pythonpath:$root/.native"; fi
    if [[ ":$saved:" != *":$pythonpath:"* ]]; then
        export PYTHONPATH="$pythonpath${saved:+:$saved}"
    fi
    # A Conda CUDA toolkit may include its own Python, GCC and Git. Keep the
    # selected virtualenv and host compiler first. Native builds use nvcc by path.
    if [[ ":$PATH:" != *":$CUDA_HOME/bin:"* ]]; then export PATH="$PATH:$CUDA_HOME/bin"; fi
}
_instantmap_load || return 1
unset -f _instantmap_load
