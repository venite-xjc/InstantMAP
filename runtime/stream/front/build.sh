#!/usr/bin/env bash
# Build only the standalone frontend. The original detector and match kernels
# are included read-only and their state belongs to this separate library.
set -euo pipefail
cd "$(dirname "$0")"
export CUDA_HOME=${SFM_CUDA_HOME:-/usr/local/cuda}
unset CPATH CUDA_INC_PATH
compiler="$(command -v "${CXX:-g++}")"
libs="${SFM_CUDA_HOME:-${CUDA_HOME:-/usr/local/cuda}}/lib64"
[[ -d "$libs" ]] || libs="${libs%/*}/targets/x86_64-linux/lib"
v10=${V10_GPU_DIR:-../../fast/gpu}
test -f "$v10/graph10.cu" || { echo "Set V10_GPU_DIR to fast/gpu" >&2; exit 1; }
"$CUDA_HOME/bin/nvcc" -ccbin "$compiler" -O3 -std=c++17 -arch="${SFM_ARCH:-sm_80}" -Xcompiler=-fPIC \
    --shared -Xlinker -rpath -Xlinker "$libs" -I"$v10" \
    "$v10/vendor/cudaImage.cu" front.cu -lcublas -o "_stream_front.so.$$.tmp"
mv "_stream_front.so.$$.tmp" _stream_front.so
