"""rain streaks must run down. ./py.sh streak.py N|H all|part=1/3|Name,Name   prints, for every model with a fault: area (m2) of upright faces whose streaks run sideways, area of level faces with streaked material (zebra bands), with material and place"""
import sys, time, numpy as np
from cm import assets as A, geo as G
ST = {'blackstucco', 'concrete', 'elestucco', 'limeclean', 'limeold', 'limewash', 'whitelime', 'plaster', 'stone', 'cityrads', 'fibrecem', 'oldbrick', 'kadbrick'}
def check(p):
    j = np.isin(np.array(G.MATS)[p.m], list(ST)); f, uv, m = p.f[j], p.uv[j], p.m[j]
    if not len(f): return []
    t = f[:, 3] < 0; P = p.v[np.where(f < 0, f[:, [2]], f)]; n = np.cross(P[:, 2] - P[:, 0], P[:, 3] - P[:, 1]) / 2; n[t] = np.cross(P[t, 1] - P[t, 0], P[t, 2] - P[t, 0]) / 2; a = np.linalg.norm(n, axis=1); n /= np.maximum(a, 1e-12)[:, None]
    e1, e2, d1, d2 = P[:, 1] - P[:, 0], P[:, 2] - P[:, 0], uv[:, 1] - uv[:, 0], uv[:, 2] - uv[:, 0]; det = d1[:, 0] * d2[:, 1] - d1[:, 1] * d2[:, 0]; b = (e2 * d1[:, :1] - e1 * d2[:, :1]) * np.sign(det)[:, None]; b /= np.maximum(np.linalg.norm(b, axis=1), 1e-12)[:, None]      # b: world direction along the texture's height
    z = np.array([0, 0, 1.]) - n * n[:, 2:]; z /= np.maximum(np.linalg.norm(z, axis=1), 1e-9)[:, None]; k = np.abs((b * z).sum(1)); up = np.abs(n[:, 2]); ok = (np.abs(det) > 1e-10) & (a > 1e-4); c = P.mean(1); r = []
    for kind, s in (('SIDEWAYS', ok & (up < .5) & (k < .6)), ('LEVEL', ok & (n[:, 2] > .9))):
        for q in np.unique(m[s]): w = s & (m == q); i = np.argsort(-a[w])[:1]; r.append((a[w].sum(), kind, G.MATS[q], np.round(c[w][i][0], 1).tolist()))
    return sorted(r, reverse=True)
if __name__ == '__main__':
    A.load(); a = sys.argv[2]; L = [n for n in A.REG if '.' not in n]
    if a.startswith('part='): i, k = map(int, a[5:].split('/')); L = L[i - 1::k]
    elif a != 'all': L = a.split(',')
    for s in sys.argv[1]:
        for n in L:
            try: r = [x for x in check(A.build(n, s, 1)) if x[0] > (.25 if x[1] == 'SIDEWAYS' else 1.5)]
            except Exception as e: print(s, n, 'ERROR', type(e).__name__, e, flush=True); continue
            if r: print(f'{s} {n:32s}', ' '.join(f'{k} {m} {v:.1f} m2 @{x};' for v, k, m, x in r[:5]), flush=True)
    print('end', flush=True)
