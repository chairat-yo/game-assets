"""which materials do the shipped models use? ./py.sh usefin.py part i n  (one part, all levels, N H S), then ./py.sh usefin.py join n  -> data/usefin.json"""
import sys, os, json, numpy as np
if sys.argv[1] == 'join':
    n = int(sys.argv[2]); d = dict(N=set(), H=set(), S=set()); bad = []
    for i in range(n):
        q = json.load(open(f'work/usefin_{i}.json')); bad += q['bad']
        for k in d: d[k] |= set(q[k])
    if bad: print('NOT WRITTEN, these models do not build:', *bad, sep='\n  '); sys.exit(1)
    old = json.load(open('data/usefin.json')); json.dump({k: sorted(v) for k, v in d.items()}, open('data/usefin.json', 'w'), indent=0)
    for k in d: print(k, len(d[k]), 'new', sorted(d[k] - set(old[k])), 'gone', sorted(set(old[k]) - d[k]))
    sys.exit()
from cm import assets as A, geo as G
A.load(); i, n = int(sys.argv[2]), int(sys.argv[3]); d = dict(N=set(), H=set(), S=set()); bad = []
for a in sorted(A.REG)[i::n]:
    only = A.REG[a].get('only')
    for k in (only or 'NHS'):
        for l in (0, 1, 2):
            try: p = A.build(a, k, l); d[k] |= {str(G.MATS[j]) for j in np.unique(p.m)}
            except Exception as e: bad.append(f'{k} {a} {l} {e!r}'[:200]); break
json.dump(dict({k: sorted(v) for k, v in d.items()}, bad=bad), open(f'work/usefin_{i}.json', 'w')); print('part', i, {k: len(v) for k, v in d.items()}, bad)
