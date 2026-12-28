"""run.py sheet_props.py module out.png [cols] [ids|start:stop]"""
import sys, time, importlib
from tg.core import *
m = importlib.import_module('tg.' + sys.argv[1]); cols = int(sys.argv[3]) if len(sys.argv) > 3 else 5; ids = list(m.REG); sel = sys.argv[4] if len(sys.argv) > 4 else ':'
if ':' in sel: a, b = sel.split(':'); ids = ids[int(a or 0):int(b) if b else None]
else: ids = sel.split(',')
O = []; t = time.time()
for i in ids:
    r = m.REG[i]; o = build(i, r['fn'](), r['ol'], r['ao'], aod=None); O.append(o)
print([(o.name, sum(len(p.vertices) - 2 for p in o.data.polygons), [round(x, 2) for x in o.dimensions]) for o in O]); sheet(O, sys.argv[2], cols, res=(1600, None)); print(round(time.time() - t, 1))
