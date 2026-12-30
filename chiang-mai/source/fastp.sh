#!/bin/bash
# usage: ./fast.sh out.jpg cols width "STYLE Asset args" "STYLE Asset args" ...   like views.sh, but one Blender session on the graphics chip (EEVEE); one at a time, does not wait in the processor queue
cd "$(dirname "$0")"; W="$(cygpath -m "$PWD")/work"; [ -f ../textures/.final ] || export CM_TEX=${CM_TEX:-$W/tex}; out=$1; cols=$2; wd=$3; shift 3; i=0; F=(); A=()
for v in "$@"; do set -- $v; s=$1; n=$2; shift 2; f=$W/f_$$_$i.png; A+=($s $n $f spp=16 w=960 h=720 "$@" +); F+=($f); i=$((i+1)); done
mkdir -p work/qg; tk=work/qg/${PRI:-}$(date +%s%N)_$$; echo $$ > $tk; lk=; trap 'rm -f $tk; [ -n "$lk" ] && [ "$(cat $lk/pid 2>/dev/null)" = $$ ] && { rm -f $lk/pid; rmdir $lk 2>/dev/null; }' EXIT
source ./qwait.sh; first() { qfirst; }
while :; do if first; then for d in work/gpu work/gpu2; do
    [ $d = work/gpu2 ] && [ "$(awk '/MemFree/{print $2}' /proc/meminfo)" -lt 3300000 ] && continue
    if mkdir $d 2>/dev/null; then echo $$ > $d/pid; lk=$d; break 2; fi; p=$(cat $d/pid 2>/dev/null); [ -n "$p" ] && ! kill -0 $p 2>/dev/null && rm -rf $d; done; fi; qnap; done; rm -f $tk
PYTHONDONTWRITEBYTECODE=1 PYTHONIOENCODING=utf8 PYTHONPATH="$(cygpath -w "$PWD")" ${BLENDER:-/d/Blender/blender-5.3.1-windows-arm64/blender.exe} -b --factory-startup --python-use-system-env -P look.py -- "${A[@]}" 2>&1 | grep --line-buffered -E 'tris|built|done|Error|FAILED|line '
ok=(); for f in "${F[@]}"; do [ -f $f ] && ok+=($f); done; [ ${#ok[@]} -gt 0 ] && ./py.sh -m cm.sheet img $W/$out $cols $wd ${ok[@]}; [ -n "$KEEP" ] || rm -f "${F[@]}"
