#!/bin/bash
# textures, exports and manifest of finished paint: ship.sh [names...]   stops with exit code 1 when a step fails
n=("$@"); [ ${#n[@]} = 0 ] && n=(elephant buffalo elephant_toon buffalo_toon)
for a in "${n[@]}"; do rm -f work/${a}_tex/Hair.png; ./step.sh $a hair_tex.py $a && python textures.py $a || exit 1; done
for ((i=0;i<${#n[@]};i+=2)); do p=(); for a in "${n[@]:i:2}"; do ./step.sh $a export.py $a .. & p+=($!); done; for k in ${p[@]}; do wait $k || exit 1; done; done
python manifest.py && echo shipped
