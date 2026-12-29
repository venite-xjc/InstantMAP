#!/bin/bash
set -eu
if [[ ${INSTANTMAP_PYTHON:-} == */* && $INSTANTMAP_PYTHON != /* ]]; then
  export INSTANTMAP_PYTHON="$PWD/$INSTANTMAP_PYTHON"
fi
cd "$(dirname "$0")"
g++ -std=c++17 -fPIC -O3 -shared seeds.cc -o _refresh_seeds.tmp.so
mv _refresh_seeds.tmp.so _refresh_seeds.so
if [ "${1:-all}" != cpu ]; then
  source ../../gsenv.sh
  export PYTHONDONTWRITEBYTECODE=1 MAX_JOBS=1
  "${INSTANTMAP_PYTHON:-python3}" -B setup.py build_ext
  for so in build/lib.*/_scratch*.so; do
    cp "$so" "${so##*/}.tmp"
    mv "${so##*/}.tmp" "${so##*/}"
  done
fi
