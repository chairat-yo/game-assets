#!/bin/bash
# usage: ./blender.sh script.py [args]   runs a build step in Blender without its window
cd "$(dirname "$0")"; s=$1; shift
B=${BLENDER:-/d/Blender/blender-5.3.1-windows-arm64/blender.exe}
PYTHONPATH="$(cygpath -w "$PWD")" "$B" -b --factory-startup --python-use-system-env --python-exit-code 1 -P "$s" -- "$@" 2>&1 | grep -vE '^$|TBBmalloc|Blender (5|quit)|render +\| Saved|CUEW|HIPEW|^Fra:|Saved: '
exit ${PIPESTATUS[0]}
