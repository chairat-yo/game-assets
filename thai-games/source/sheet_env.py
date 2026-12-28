"""run.py sheet_env.py module out.png cols ids [zoom-res]"""
import sys, time, importlib
from tg.core import *
from tg import assemble
m = importlib.import_module('tg.' + sys.argv[1]); cols = int(sys.argv[3]); ids = list(m.REG); sel = sys.argv[4]
if ':' in sel: a, b = sel.split(':'); ids = ids[int(a or 0):int(b) if b else None]
else: ids = sel.split(',')
W = int(sys.argv[5]) if len(sys.argv) > 5 else 1600; t = time.time(); O = []; info = []
for i in ids: t1 = time.time(); g = assemble.make(i); O.append(g); info.append((i, [tris(x) for x in g], [round(x, 2) for x in g[0].dimensions], round(time.time() - t1, 1)))
print(info); assemble.sheet(O, sys.argv[2], cols, W); print(round(time.time() - t, 1))
