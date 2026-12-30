#!/bin/bash
# like scene.sh, but the place is built first and only the picture itself waits for the graphics chip
cd "$(dirname "$0")"; W="$(cygpath -m "$PWD")/work"; case "$*" in *w=2560*) CM_TEX=${CM_TEX:-$W/tex1k}; [ "$2" = umong ] && CM_RTS=2; case "$1$2" in Sumong|Soldtown) export CM_SHP=1024;; esac; export CM_RTS=${CM_RTS:-1};; esac; [ -f ../textures/.final ] || export CM_TEX=${CM_TEX:-$W/tex}
mkdir -p work/qg work/sc work/gate; G=work/gate/$$; rm -f $G.*
CM_GATE=$G PYTHONDONTWRITEBYTECODE=1 PYTHONIOENCODING=utf8 PYTHONPATH="$(cygpath -w "$PWD")" ${BLENDER:-/d/Blender/blender-5.3.1-windows-arm64/blender.exe} -b --factory-startup --python-use-system-env -P ${SCRIPT:-scene.py} -- "$@" &
B=$!; tk=; trap 'rm -f $tk $G.*; [ "$(cat work/gpu/pid 2>/dev/null)" = $$ ] && { rm -f work/gpu/pid work/gpu/big; rmdir work/gpu 2>/dev/null; }' EXIT
while [ ! -e $G.ready ]; do kill -0 $B 2>/dev/null || { wait $B; exit; }; sleep 1; done
tk=work/qg/${PRI:-}$(date +%s%N)_$$; echo $$ > $tk; source ./qwait.sh
while :; do if qfirst && mkdir work/gpu 2>/dev/null; then echo $$ > work/gpu/pid; break; fi; p=$(cat work/gpu/pid 2>/dev/null); [ -n "$p" ] && ! kill -0 $p 2>/dev/null && rm -rf work/gpu; qnap; done; rm -f $tk; touch work/gpu/big; sleep 2; powershell.exe -NoProfile -ExecutionPolicy Bypass -File work/gpumem.ps1 2700 240; touch $G.go; wait $B
f=${3//@/$1}; if [ ! "$f" -nt $G.go ]; then echo "OUT_OF_MEMORY no new picture"; else python -c "
from PIL import Image, ImageStat
import sys; m = ImageStat.Stat(Image.open(sys.argv[1]).convert('L').resize((64, 36))).mean[0]
print('OUT_OF_MEMORY black picture' if m < 2 else f'brightness {m:.0f}')" "$f"; fi
