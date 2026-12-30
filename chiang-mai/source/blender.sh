#!/bin/bash
# usage: ./blender.sh script.py [args]   runs a build step in Blender without its window; at most CM_SLOTS (2) run at once, the rest wait in the order they came
cd "$(dirname "$0")"; s=$1; shift; B=${BLENDER:-/d/Blender/blender-5.3.1-windows-arm64/blender.exe}; mkdir -p work/q; slot=; tk=work/q/$(date +%s%N)_$$; echo $$ > $tk
trap 'rm -f $tk; [ -n "$slot" ] && { rm -f $slot/pid; rmdir $slot 2>/dev/null; }' EXIT
first() { for t in $(ls work/q); do p=${t#*_}; if kill -0 $p 2>/dev/null; then [ "work/q/$t" = "$tk" ] && return 0; return 1; else rm -f work/q/$t; fi; done; return 0; }
w=0
while [ -z "$slot" ]; do
  if first; then f=$(awk '/MemFree/{print $2}' /proc/meminfo)
    if [ ${f:-9999999} -gt ${CM_MEM:-1000000} ] || [ $w -gt 80 ]; then for i in $(seq 1 ${CM_SLOTS:-2}); do
      if mkdir work/slot_$i 2>/dev/null; then echo $$ > work/slot_$i/pid; slot=work/slot_$i; break; fi
      p=$(cat work/slot_$i/pid 2>/dev/null); [ -n "$p" ] && ! kill -0 $p 2>/dev/null && { rm -f work/slot_$i/pid; rmdir work/slot_$i 2>/dev/null; }
    done; else w=$((w+1)); fi; fi
  [ -z "$slot" ] && sleep 2; done
( sleep 4; rm -f $tk ) & 
PYTHONDONTWRITEBYTECODE=1 PYTHONIOENCODING=utf8 PYTHONPATH="$(cygpath -w "$PWD")" "$B" -b --factory-startup --python-use-system-env --python-exit-code 1 -P "$s" -- "$@" 2>&1 | grep --line-buffered -vE '^$|TBBmalloc|Blender (5|quit)|render +\| Saved|CUEW|HIPEW|^Fra:|Saved: '
exit ${PIPESTATUS[0]}
