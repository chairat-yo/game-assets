#!/bin/bash
# sculpt and bake two animals at a time, then paint: all.sh level size names...   stops with exit code 1 when a step fails
l=$1; z=$2; shift 2; n=("$@")
for ((i=0;i<${#n[@]};i+=2)); do p=(); for a in "${n[@]:i:2}"; do ./step.sh "$a" bake.py $a $l & p+=($!); done; for k in ${p[@]}; do wait $k || exit 1; done; done
if [ $z -gt 2048 ]; then for a in "${n[@]}"; do ./paint.sh $z $a 1 || exit 1; done
else for ((i=0;i<${#n[@]};i+=2)); do ./paint.sh $z "${n[@]:i:2}" || exit 1; done; fi; echo finished
