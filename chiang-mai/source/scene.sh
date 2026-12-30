#!/bin/bash
# ./scene.sh <styles> <scene> out@.png [key=value ...]   one Blender on the graphics chip, takes its turn in the same queue as fastp.sh
cd "$(dirname "$0")"; W="$(cygpath -m "$PWD")/work"; [ -f ../textures/.final ] || export CM_TEX=${CM_TEX:-$W/tex}
mkdir -p work/qg work/sc; tk=work/qg/${PRI:-}$(date +%s%N)_$$; echo $$ > $tk; trap 'rm -f $tk; [ "$(cat work/gpu/pid 2>/dev/null)" = $$ ] && { rm -f work/gpu/pid; rmdir work/gpu 2>/dev/null; }' EXIT
source ./qwait.sh; first() { qfirst; }
while :; do if first && mkdir work/gpu 2>/dev/null; then echo $$ > work/gpu/pid; break; fi; p=$(cat work/gpu/pid 2>/dev/null); [ -n "$p" ] && ! kill -0 $p 2>/dev/null && rm -rf work/gpu; qnap; done; rm -f $tk
PYTHONDONTWRITEBYTECODE=1 PYTHONIOENCODING=utf8 PYTHONPATH="$(cygpath -w "$PWD")" ${BLENDER:-/d/Blender/blender-5.3.1-windows-arm64/blender.exe} -b --factory-startup --python-use-system-env -P ${SCRIPT:-scene.py} -- "$@"
