#!/bin/bash
# ./final.sh <styles> <scene> [scene ...]   the finished pictures: ../renders/places/<scene>_<normal|horror|stylish>.jpg, 2560x1440, drawn with the 1K texture copies (tex1k.py)
cd "$(dirname "$0")"; export CM_TEX="$(cygpath -m "$PWD")/work/tex1k"; mkdir -p ../renders/places work/fin; st=$1; shift
for n in "$@"; do for ((i=0; i<${#st}; i++)); do k=${st:i:1}; d=$(case $k in N) echo normal;; H) echo horror;; S) echo stylish;; esac)
  ./scene.sh $k $n work/fin/${n}_$k.png w=2560 h=1440 spp=${SPP:-64} > work/fin/${n}_$k.log 2>&1; grep "Error\|Traceback" work/fin/${n}_$k.log
  python -c "
from PIL import Image; import os; f='work/fin/${n}_$k.png'
if os.path.exists(f): Image.open(f).convert('RGB').save('../renders/places/${n}_$d.jpg', quality=90, optimize=True, progressive=True); print('${n}_$d')"
done; done
