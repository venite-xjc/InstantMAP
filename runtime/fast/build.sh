#!/usr/bin/env bash
# Standalone native backend for v10 and the ordered-video frontend.
set -euo pipefail
target="${1:-sfm}"
[[ $target == sfm || $target == full ]] || { echo "usage: bash build.sh [sfm|full]" >&2; exit 2; }
cd "$(dirname "$0")"
cuda="${SFM_CUDA_HOME:-${CUDA_HOME:-/usr/local/cuda}}"
eigen="${EIGEN_INCLUDE_DIR:-/usr/include/eigen3}"
compiler="$(command -v "${CXX:-g++}")" || { echo "Missing C++ compiler. Set CXX." >&2; exit 1; }
arch="${SFM_ARCH:-native}"
[[ -x "$cuda/bin/nvcc" ]] || { echo "Missing nvcc in $cuda/bin. Set SFM_CUDA_HOME." >&2; exit 1; }
[[ -f "$eigen/Eigen/Core" ]] || { echo "Missing Eigen/Core. Set EIGEN_INCLUDE_DIR." >&2; exit 1; }
libs="$cuda/lib64"
if [[ ! -d $libs ]]; then libs="$cuda/targets/x86_64-linux/lib"; fi
# CPATH from a second toolkit would silently change the CUDA header ABI.
unset CPATH CUDA_INC_PATH
cxx=("$compiler" -std=c++17 -O3 -fPIC -shared -I"$eigen")
nvcc=("$cuda/bin/nvcc" -ccbin "$compiler" -std=c++17 -O3 -arch="$arch"
      --shared -Xcompiler=-fPIC -Xlinker -rpath -Xlinker "$libs")
build() {
    local output="$1"
    shift
    echo "[native] $output"
    "$@" -o "$output.$$.tmp"
    mv -f "$output.$$.tmp" "$output"
}
build position.so "${cxx[@]}" -march=native -DNDEBUG position.cc
build triangulate.so "${cxx[@]}" -march=native -DNDEBUG -fopenmp triangulate.cc
build matcher.so "${nvcc[@]}" matcher.cu -lcublas
cd gpu
build tracks.so "${cxx[@]}" -march=native -DNDEBUG tracks.cc
build _tracks10.so "${cxx[@]}" -march=native tracks10.cc
build _memory_model.so "${cxx[@]}" -ffp-contract=off memory_model.cc
build _fast_pose.so "${cxx[@]}" -ffp-contract=off fast_pose.cc
build _tri9.so "${cxx[@]}" tri9.cc
build fast_position.so "${cxx[@]}" -ffp-contract=fast -march=native -DNDEBUG -fopenmp fast_position.cc
build _tri_async.so "${cxx[@]}" -ffp-contract=fast -march=native -DNDEBUG -fopenmp ../triangulate.cc
build sift.so "${nvcc[@]}" vendor/cudaImage.cu vendor/cudaSiftH.cu
build extract.so "${nvcc[@]}" extract.cu -lcublas -L. -l:sift.so -Xlinker -rpath -Xlinker '$ORIGIN'
build graph.so "${nvcc[@]}" vendor/cudaImage.cu graph.cu -lcublas
build _graph7.so "${nvcc[@]}" -DMATCH7 vendor/cudaImage.cu graph.cu -lcublas
build _graph10.so "${nvcc[@]}" vendor/cudaImage.cu graph10.cu -lcublas
build verify.so "${nvcc[@]}" verify.cu
build _verify9.so "${nvcc[@]}" verify9.cu
build pose.so "${nvcc[@]}" pose.cu
build _coupling.so "${cxx[@]}" coupling.cc
build ba.so "${nvcc[@]}" ba.cu -lcusolver -lcublas
build _ba9.so "${nvcc[@]}" -DSCHUR9 ba.cu -lcusolver -lcublas
build _position9.so "${nvcc[@]}" position9.cu -lcusolver -lcublas

if [[ $target == full ]]; then
    build _errors9.so "${cxx[@]}" -ffp-contract=off errors9.cc
    build _pack7.so "${cxx[@]}" pack7.cc
    build _pyramid7.so "${nvcc[@]}" pyramid7.cu
    build _pyramid8.so "${nvcc[@]}" pyramid8.cu
    build _shared_rgb.so "${nvcc[@]}" shared_rgb.cu
    build _fixed_ba.so "${nvcc[@]}" -DV6_FIXED ba.cu -lcusolver -lcublas
fi
