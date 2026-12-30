#!/bin/bash
# ./exq.sh <styles> name1,name2,... | @file   exports changed models in small batches, one Blender at a time, low priority
cd "$(dirname "$0")"; k=$1; L=$2; [ "${L:0:1}" = @ ] && L=$(tr '\n ' ',,' < "${L:1}"); IFS=, read -ra A <<< "$L"; B=()
run() { [ ${#B[@]} -gt 0 ] && CM_SLOTS=1 ./blender.sh export.py $k "$(IFS=,; echo "${B[*]}")" new=1 | grep --line-buffered -aE 'LOD |unchanged|Error|Traceback|failed'; B=(); }
for n in "${A[@]}"; do [ -n "$n" ] && B+=("$n"); [ ${#B[@]} -ge 6 ] && run; done; run; echo "exported $k $(date +%T)"
