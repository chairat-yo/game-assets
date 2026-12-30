#!/bin/bash
# ./thumbs.sh <N|H|S> [names,...]   small pictures of every model for the viewer: ../renders/thumbs/<style>/<name>.jpg ; takes turns with the other renders, 30 models at a time
cd "$(dirname "$0")"; W="$(cygpath -m "$PWD")/work"; k=$1; d=$(case $k in N) echo normal;; H) echo horror;; S) echo stylish;; esac); mkdir -p ../renders/thumbs/$d work/th
if [ -n "$2" ]; then L=(${2//,/ }); else L=($(./py.sh -c "from cm import assets as A; A.load(); print(' '.join(A.REG))" | tr -d '\r')); fi
for ((i=0; i<${#L[@]}; i+=30)); do V=(); M=()
  for n in "${L[@]:i:30}"; do [ -z "$2" ] && [ -f ../renders/thumbs/$d/$n.jpg ] && continue; x=''; case $n in River_Bank|Moat_Bank) x='gz=-2.4 el=20';; LannaLantern_*) x='gz=-1.9 el=4';; TungFlag*) x='gz=-3.6 el=4';; LanternString*) x='gz=-1.6 el=4';; CableSpan*) x='gz=-3 el=4';; BoSangUmbrella_C) x='gz=-1.4 el=6';; Road_*|Ground_*|Pavement_*|River_*|Plaza_*) x='gz=-.35 el=26 zoom=1.2';; esac; V+=($k $n $W/th/${n}_$k.png spp=8 w=480 h=360 az=28 el=12 $x +); M+=($n); done
  [ ${#V[@]} = 0 ] && continue
  SCRIPT=look.py ./scene.sh "${V[@]}" 2>&1 | grep -i "error" 
  python - "$d" "$k" "${M[@]}" <<'P'
import sys, os
from PIL import Image
d, k, *n = sys.argv[1:]
for x in n:
    f = f'work/th/{x}_{k}.png'
    if os.path.exists(f): i = Image.open(f).convert('RGB').resize((240, 180), Image.LANCZOS); i = i.point([min(255, round(255 * (v / 255) ** .68 * 1.12)) for v in range(256)] * 3) if k == 'H' else i; i.save(f'../renders/thumbs/{d}/{x}.jpg', quality=84, optimize=True); os.remove(f)
P
done; ls ../renders/thumbs/$d | wc -l
