#!/bin/bash
set -e
cd "$(dirname "$0")"
unset CPATH CUDA_INC_PATH
compiler="$(command -v "${CXX:-g++}")"
libs="${SFM_CUDA_HOME:-${CUDA_HOME:-/usr/local/cuda}}/lib64"
[[ -d "$libs" ]] || libs="${libs%/*}/targets/x86_64-linux/lib"
"${SFM_CUDA_HOME:-${CUDA_HOME:-/usr/local/cuda}}"/bin/nvcc -ccbin "$compiler" -std=c++17 -O3 -arch="${SFM_ARCH:-sm_80}" -Xcompiler=-fPIC --shared deform.cu -o _warp.so
"${SFM_CUDA_HOME:-${CUDA_HOME:-/usr/local/cuda}}"/bin/nvcc -ccbin "$compiler" -std=c++17 -O3 -arch="${SFM_ARCH:-sm_80}" -Xcompiler=-fPIC --shared coverage.cu -o _coverage.so
"${SFM_CUDA_HOME:-${CUDA_HOME:-/usr/local/cuda}}"/bin/nvcc -ccbin "$compiler" -std=c++17 -O3 -arch="${SFM_ARCH:-sm_80}" -Xcompiler=-fPIC --shared stability.cu -o _stability.so
"${SFM_CUDA_HOME:-${CUDA_HOME:-/usr/local/cuda}}"/bin/nvcc -ccbin "$compiler" -std=c++17 -O3 -arch="${SFM_ARCH:-sm_80}" -Xcompiler=-fPIC --shared footprint.cu -o _footprint.so
