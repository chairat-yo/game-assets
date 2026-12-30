#!/bin/bash
# usage: ./views.sh out.jpg cols width "STYLE Asset args" "STYLE Asset args" ...   parallel previews on one sheet; stops as soon as all are done
cd "$(dirname "$0")"; W="$(cygpath -m "$PWD")/work"; [ -f ../textures/.final ] || export CM_TEX=${CM_TEX:-$W/tex}; out=$1; cols=$2; wd=$3; shift 3; i=0; F=(); P=()
for v in "$@"; do set -- $v; s=$1; n=$2; shift 2; f=$W/v_$$_$i.png; ./blender.sh look.py $s $n $f threads=${T:-3} spp=12 w=720 h=500 "$@" > work/v_$$_$i.log 2>&1 & P+=($!); F+=($f); i=$((i+1)); done
bad=0; for k in "${!P[@]}"; do wait ${P[$k]} || { bad=1; echo "--- view $k failed"; tail -n 6 work/v_$$_$k.log; }; grep -h tris work/v_$$_$k.log; done
ok=(); for f in "${F[@]}"; do [ -f $f ] && ok+=($f); done; [ ${#ok[@]} -gt 0 ] && ./py.sh -m cm.sheet img $W/$out $cols $wd ${ok[@]}; rm -f work/v_$$_*; exit $bad
