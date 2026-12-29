#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")"
export CUDA_HOME=${SFM_CUDA_HOME:-/usr/local/cuda}
unset CPATH CUDA_INC_PATH
compiler="$(command -v "${CXX:-g++}")"
libs="${SFM_CUDA_HOME:-${CUDA_HOME:-/usr/local/cuda}}/lib64"
[[ -d "$libs" ]] || libs="${libs%/*}/targets/x86_64-linux/lib"
"$CUDA_HOME/bin/nvcc" -ccbin "$compiler" -std=c++17 -O3 -arch="${SFM_ARCH:-sm_80}" --shared -Xcompiler=-fPIC \
    -Xlinker -rpath -Xlinker "$libs" ba.cu -lcusolver -lcublas -o "_localba.so.$$.tmp"
mv "_localba.so.$$.tmp" _localba.so
