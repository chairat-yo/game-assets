"""run.py check_clip.py [kids|props] -> sculpted parts whose sampling box is too small, so a flat slice or a hole is cut into them"""
import bpy, sys
from tg import sdf, kid, assemble
from tg.core import *
what = sys.argv[1] if len(sys.argv) > 1 else 'kids'; seen = {}
def flush(n):
    for r in sdf.CLIP: seen.setdefault(r[:3], []).append((n, r[4]))
    sdf.CLIP = []
sdf.CLIP = []
if what == 'kids':
    for n in kid.CAST: bpy.ops.wm.read_factory_settings(use_empty=True); kid.make(n, **kid.CAST[n]); flush(n)
else:
    for i, r in assemble.reg().items():
        if 'fn' in r: r['fn'](); flush(i)
for (line, fn, side), L in sorted(seen.items(), key=lambda x: -max(v for _, v in x[1])): print(f'{fn}:{line} {side} radius {max(v for _, v in L):.3f} in', ', '.join(dict.fromkeys(n for n, _ in L)))
print('checked', what)
