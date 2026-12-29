#!/usr/bin/env bash
set -eu
if [[ ${INSTANTMAP_PYTHON:-} == */* && $INSTANTMAP_PYTHON != /* ]]; then
  export INSTANTMAP_PYTHON="$PWD/$INSTANTMAP_PYTHON"
fi
cd "$(dirname "$0")"
source ../../gsenv.sh
export PYTHONDONTWRITEBYTECODE=1 MAX_JOBS=1
"${INSTANTMAP_PYTHON:-python3}" -B setup.py build_ext --inplace
