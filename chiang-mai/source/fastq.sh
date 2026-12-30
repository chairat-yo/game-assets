#!/bin/bash
# like fastp.sh for work/run.py: takes its turn in the same queue, gives the views straight to the render server (srv.sh) and makes no contact sheet. Frames stay as work/f_<pid>_<i>.png
cd "$(dirname "$0")"; W="$(cygpath -m "$PWD")/work"; [ -f ../textures/.final ] || export CM_TEX=${CM_TEX:-$W/tex}; i=0; A=()
for v in "$@"; do set -- $v; s=$1; n=$2; shift 2; A+=("$s" "$n" "$W/f_$$_$i.png" spp=16 w=960 h=720 "$@" +); i=$((i+1)); done
mkdir -p work/qg; tk=work/qg/${PRI:-}$(date +%s%N)_$$; echo $$ > $tk; lk=; trap 'rm -f $tk; [ -n "$lk" ] && [ "$(cat $lk/pid 2>/dev/null)" = $$ ] && { rm -f $lk/pid; rmdir $lk 2>/dev/null; }' EXIT
source ./qwait.sh; first() { qfirst; }
while :; do if first; then for d in work/gpu work/gpu2; do if mkdir $d 2>/dev/null; then echo $$ > $d/pid; lk=$d; break 2; fi; p=$(cat $d/pid 2>/dev/null); [ -n "$p" ] && ! kill -0 $p 2>/dev/null && rm -rf $d; done; fi; qnap; done; rm -f $tk
python - "work/srv/a_$$.args" "${A[@]}" <<'P'
import sys, json; json.dump(sys.argv[2:], open(sys.argv[1], 'w', encoding='utf8'))
P
python work/srvjob.py "work/srv/a_$$.args"; r=$?
if [ $r -ge 3 ]; then ( unset CM_SERVER; PYTHONDONTWRITEBYTECODE=1 PYTHONIOENCODING=utf8 PYTHONPATH="$(cygpath -w "$PWD")" /d/Blender/blender-5.3.1-windows-arm64/blender.exe -b --factory-startup --python-use-system-env -P look.py -- "${A[@]}" ); fi 2>&1 | grep -E 'tris|built|done|Error|FAILED|line '
