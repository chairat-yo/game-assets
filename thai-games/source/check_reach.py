"""python check_reach.py [ids] -> games where a hand misses the point it is meant to hold (arm too short), worst first."""
import sys, os, types
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import numpy as np
from tg import stage as st, games, games2
E = {}; cur = [None, 0.]; k0 = st.Set.k
def k(s, name, clip, t, pos=(0, 0), h=0, sc=1., reach=None, **kw):
    K = k0(s, name, clip, t, pos, h, sc, reach, **kw)
    for sd, w in (reach or {}).items(): e = float(np.linalg.norm(K.fist(sd)[0] - np.asarray(w, float))); q = E.setdefault((cur[0], name, sd), [0, 0]); (e > q[0]) and q.__setitem__(slice(None), [e, cur[1]])
    return K
st.Set.k = k; ids = sys.argv[1].split(',') if len(sys.argv) > 1 and sys.argv[1] != 'all' else list(games.G)
for i in ids:
    for t in np.arange(12) / 12: cur[:] = [i, t]; s = st.Set(); games.G[i]['fn'](s, t)
for (g, n, sd), (e, t) in sorted(E.items(), key=lambda x: -x[1][0]):
    if e > .02: print(f'{g:22s} {n:6s} {sd}  {e:.3f} at t={t:.2f}')
print(len(ids), 'games,', len(E), 'reaching hands checked')
