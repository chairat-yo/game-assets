#!/bin/bash
# one build step with a short report: step.sh label script.py args...   a crash without a message (memory, for instance) is reported too
n=$1; shift; o=$(./b.sh "$@" 2>&1); r=$?; echo "$o" | grep -E "^(paint|export|hair)|sculpt|rror|Trace|untangle" | sed "s/^/$n: /"
if [ $r != 0 ] || ! grep -qE "^(paint|export|hair)|sculpt [0-9]" <<<"$o"; then echo "$n: FAILED in $1 (exit code $r)"; tail -3 <<<"$o" | cut -c1-200; exit 1; fi
