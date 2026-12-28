#!/bin/bash
# usage: ./py.sh script.py [args]   runs a build step in the Python that comes with Blender (numpy and OpenImageIO are inside).
# numpy gets one thread: its idle threads would only spin and slow down builds that run side by side
D="$(cd "$(dirname "$0")" && pwd)"; PY=${PET_PYTHON:-/d/Blender/blender-5.3.1-windows-arm64/5.3/python/bin/python.exe}
PYTHONPATH="$(cygpath -w "$D")" PYTHONDONTWRITEBYTECODE=1 OPENBLAS_NUM_THREADS=${OPENBLAS_NUM_THREADS:-1} "$PY" "$@"
