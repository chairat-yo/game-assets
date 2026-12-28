#!/bin/bash
# paint every sheet of the named animals: paint.sh size names... [1]   all at once, or one after the other with a 1 at the end (4K needs about 5 GB each)
z=$1; shift; one=0; [ "${!#}" = 1 ] && one=1 && set -- "${@:1:$#-1}"; p=(); bad=0
for a in "$@"; do for s in 0 1; do case $a$s in *_toon1) continue;; esac; ./step.sh "$a sheet $s" paint_sheet.py $a $s $z & if [ $one = 1 ]; then wait $! || bad=1; else p+=($!); fi; done; done
for k in ${p[@]}; do wait $k || bad=1; done; exit $bad
