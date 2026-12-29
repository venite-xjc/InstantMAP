#!/usr/bin/env bash
set -eu
if [[ ${INSTANTMAP_PYTHON:-} == */* && $INSTANTMAP_PYTHON != /* ]]; then
  export INSTANTMAP_PYTHON="$PWD/$INSTANTMAP_PYTHON"
fi
cd "$(dirname "$0")"
if [ "${1:-all}" = sfm ]; then
  # Standalone builds also work after the offline-only installer has exited.
  export SFM_ARCH="${SFM_ARCH:-native}"
  export SFM_CUDA_HOME="${SFM_CUDA_HOME:-${CUDA_HOME:-/usr/local/cuda}}"
fi
g++ -O3 -std=c++17 -fPIC -shared native.cc -o _stream_map.so
bash fastpose/build.sh
if [ "${1:-all}" != sfm ]; then
  bash refresh/build.sh "${1:-all}"
fi
if [ "${1:-all}" != cpu ]; then
  bash front/build.sh
  bash localba/build.sh
  bash asyncba/build.sh
  if [ "${1:-all}" = sfm ]; then exit 0; fi
  bash onlinegs/build_warp.sh
  bash onlinegs/build.sh
  (cd viewer && "${INSTANTMAP_PYTHON:-python3}" setup_rebind.py build_ext --inplace)
fi

