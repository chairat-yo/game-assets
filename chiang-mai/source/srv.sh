#!/bin/bash
# keeps the render server alive until work/srv/stop exists
cd "$(dirname "$0")"; rm -f work/srv/stop work/srv/pid work/srv/j_*
while [ ! -f work/srv/stop ]; do PYTHONDONTWRITEBYTECODE=1 PYTHONIOENCODING=utf8 PYTHONPATH="$(cygpath -w "$PWD")" /d/Blender/blender-5.3.1-windows-arm64/blender.exe -b --factory-startup --python-use-system-env -P srv.py 2>&1 | grep --line-buffered -E '^[0-9][0-9]:[0-9][0-9] |^server|Error|Traceback'; rm -f work/srv/pid; sleep 2; done
