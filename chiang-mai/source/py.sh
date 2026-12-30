#!/bin/bash
# usage: ./py.sh -m cm.tex N brick size=512     runs a step in the Python that comes with Blender (numpy, OpenImageIO, openvdb inside); at most three at a time, so that parallel work does not fill the memory
D="$(cd "$(dirname "$0")" && pwd)"; cd "$D"; mkdir -p work; sl=
for w in $(seq 1 45); do for i in 1 2 3; do d=work/pslot_$i
  if mkdir $d 2>/dev/null; then echo $$ > $d/pid; sl=$d; break 2; fi; p=$(cat $d/pid 2>/dev/null); if [ -n "$p" ]; then kill -0 $p 2>/dev/null || rm -rf $d; elif [ -d $d ] && [ $(( $(date +%s) - $(stat -c %Y $d 2>/dev/null || date +%s) )) -gt 20 ]; then rmdir $d 2>/dev/null; fi; done; sleep 1; done
trap '[ -n "$sl" ] && rm -rf "$sl"' EXIT
PYTHONPATH="$(cygpath -w "$D")" PYTHONDONTWRITEBYTECODE=1 PYTHONIOENCODING=utf8 "${CM_PYTHON:-/d/Blender/blender-5.3.1-windows-arm64/5.3/python/bin/python.exe}" "$@"
