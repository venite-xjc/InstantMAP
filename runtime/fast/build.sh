#!/usr/bin/env bash
# Standalone native backend for the selected accelerator.
set -euo pipefail
target="${1:-sfm}"
backend="${SFM_BACKEND:-cuda}"
[[ $target == sfm || $target == full ]] || { echo "usage: bash build.sh [sfm|full]" >&2; exit 2; }
[[ $backend == cuda || $backend == hip ]] || { echo "usage: SFM_BACKEND=cuda|hip bash build.sh [sfm|full]" >&2; exit 2; }
cd "$(dirname "$0")"
compiler="$(command -v "${CXX:-g++}")" || { echo "Missing C++ compiler. Set CXX." >&2; exit 1; }
eigen="${EIGEN_INCLUDE_DIR:-/usr/include/eigen3}"
[[ -f "$eigen/Eigen/Core" ]] || { echo "Missing Eigen/Core. Set EIGEN_INCLUDE_DIR." >&2; exit 1; }
build() {
    local output="$1"
    shift
    echo "[native] $output"
    "$@" -o "$output.$$.tmp"
    mv -f "$output.$$.tmp" "$output"
}

if [[ $backend == cuda ]]; then
    cuda="${SFM_CUDA_HOME:-${CUDA_HOME:-/usr/local/cuda}}"
    arch="${SFM_ARCH:-native}"
    [[ -x "$cuda/bin/nvcc" ]] || { echo "Missing nvcc in $cuda/bin. Set SFM_CUDA_HOME." >&2; exit 1; }
    libs="$cuda/lib64"
    if [[ ! -d $libs ]]; then libs="$cuda/targets/x86_64-linux/lib"; fi
    # CPATH from a second toolkit would silently change the CUDA header ABI.
    unset CPATH CUDA_INC_PATH
    cxx=("$compiler" -std=c++17 -O3 -fPIC -shared -I"$eigen")
    nvcc=("$cuda/bin/nvcc" -ccbin "$compiler" -std=c++17 -O3 -arch="$arch"
          --shared -Xcompiler=-fPIC -Xlinker -rpath -Xlinker "$libs")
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
    exit 0
fi

if [[ $target != sfm ]]; then
    echo "SFM_BACKEND=hip currently supports the offline sfm target only; 'full' remains CUDA-only." >&2
    exit 2
fi
rocm="${SFM_ROCM_HOME:-${ROCM_PATH:-${HIP_PATH:-/opt/rocm}}}"
hipcc="$rocm/bin/hipcc"
[[ -x "$hipcc" ]] || { echo "Missing hipcc in $rocm/bin. Set SFM_ROCM_HOME." >&2; exit 1; }
arch="${SFM_ARCH:-}"
if [[ -z $arch ]]; then
    if command -v amdgpu-arch >/dev/null 2>&1; then
        arch="$(amdgpu-arch 2>/dev/null | head -n1 || true)"
    fi
    if [[ -z $arch && -x "$rocm/bin/rocm_agent_enumerator" ]]; then
        arch="$("$rocm/bin/rocm_agent_enumerator" 2>/dev/null | grep -m1 '^gfx' || true)"
    fi
    [[ -n $arch ]] || { echo "Missing GPU architecture. Set SFM_ARCH, for example gfx1103." >&2; exit 1; }
fi
[[ $arch == gfx* ]] || { echo "Invalid SFM_ARCH=$arch. Use a HIP target such as gfx1103." >&2; exit 1; }
case "$arch" in
    gfx10*|gfx11*|gfx12*) ;;
    *)
        echo "Unsupported SFM_ARCH=$arch: HIP kernels assume wave32; use a wave32 target such as gfx1103." >&2
        exit 1 ;;
esac
# CPATH/CUDA_* from another toolkit would silently change the HIP header ABI.
unset CPATH CUDA_INC_PATH CUDA_PATH
cxx=("$compiler" -std=c++17 -O3 -fPIC -shared -I"$eigen")
hip=("$hipcc" -std=c++17 -O3 --offload-arch="$arch" --rocm-path="$rocm" --shared -fPIC)
out="$PWD/gpu_hip"
mkdir -p "$out"
build position.so "${cxx[@]}" -march=native -DNDEBUG position.cc
build triangulate.so "${cxx[@]}" -march=native -DNDEBUG -fopenmp triangulate.cc
build "$out/matcher.so" "${hip[@]}" hip/matcher.cu -lhipblas
build "$out/tracks.so" "${cxx[@]}" -march=native -DNDEBUG gpu/tracks.cc
build "$out/_tracks10.so" "${cxx[@]}" -march=native gpu/tracks10.cc
build "$out/_memory_model.so" "${cxx[@]}" -ffp-contract=off gpu/memory_model.cc
build "$out/_fast_pose.so" "${cxx[@]}" -ffp-contract=off gpu/fast_pose.cc
build "$out/_tri9.so" "${cxx[@]}" gpu/tri9.cc
build "$out/fast_position.so" "${cxx[@]}" -ffp-contract=fast -march=native -DNDEBUG -fopenmp gpu/fast_position.cc
build "$out/_tri_async.so" "${cxx[@]}" -ffp-contract=fast -march=native -DNDEBUG -fopenmp triangulate.cc
build "$out/sift.so" "${hip[@]}" hip/gpu/vendor/cudaImage.cu hip/gpu/vendor/cudaSiftH.cu
build "$out/extract.so" "${hip[@]}" hip/gpu/extract.cu -lhipblas -L"$out" -l:sift.so -Wl,-rpath,'$ORIGIN'
build "$out/graph.so" "${hip[@]}" hip/gpu/vendor/cudaImage.cu hip/gpu/graph.cu -lhipblas
build "$out/_graph7.so" "${hip[@]}" -DMATCH7 hip/gpu/vendor/cudaImage.cu hip/gpu/graph.cu -lhipblas
build "$out/_graph10.so" "${hip[@]}" hip/gpu/vendor/cudaImage.cu hip/gpu/graph10.cu -lhipblas
build "$out/verify.so" "${hip[@]}" hip/gpu/verify.cu
build "$out/_verify9.so" "${hip[@]}" hip/gpu/verify9.cu
build "$out/pose.so" "${hip[@]}" hip/gpu/pose.cu
build "$out/_coupling.so" "${cxx[@]}" gpu/coupling.cc
build "$out/ba.so" "${hip[@]}" hip/gpu/ba.cu -lhipsolver -lhipblas
build "$out/_ba9.so" "${hip[@]}" -DSCHUR9 hip/gpu/ba.cu -lhipsolver -lhipblas
build "$out/_position9.so" "${hip[@]}" hip/gpu/position9.cu -lhipsolver -lhipblas
echo "[native:hip:$arch] built in $out"
