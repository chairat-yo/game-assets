import ctypes; ctypes.windll.kernel32.SetPriorityClass(ctypes.windll.kernel32.GetCurrentProcess(), 0x4000)   # let other work go first
import json, sys, numpy as np
from cm import assets as A
A.load(); k = sys.argv[1]; o = {}
for n, r in A.REG.items():
    try: p = A.build(n, k, 2 if k != 'S' else 0); lo, hi = p.v.min(0), p.v.max(0); o[n] = [r['group'], [round(float(x), 1) for x in (*lo, *hi)]]
    except Exception as e: o[n] = [r['group'], str(e)[:60]]
bad = [n for n, v in o.items() if isinstance(v[1], str)]; print(k, len(o), 'sizes, not built:', bad)
json.dump(o, open(f'data/dims{k}.json', 'w'))
