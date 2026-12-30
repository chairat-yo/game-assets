"""which surfaces show the viewer their back? One-sided materials vanish in a game engine when seen from behind.
py.sh backface.py <styles> <assets,comma | all | part=1/4>     prints: style, asset, share of the visible surface that shows its back, the materials and places"""
import sys, json, time, numpy as np
from cm import assets as A, geo as G
TWO = {k for k, v in json.load(open('../unreal/materials.json', encoding='utf8')).items() if v['kind'] in ('Masked', 'Glass')}
def two(n):                                                                     # leaves, cloth cuts and glass are drawn from both sides
    return G.both(n) or n in TWO or any(w in n for w in ('leaf', 'leav', 'glass', 'flower', 'bloom', 'sign', 'litter', 'letter', 'frond', 'needle', 'fern', 'ivy', 'moss_', 'net', 'mesh', 'grille'))
def check(p, N=420000, R=104, seed=1):
    i = np.where(p.f < 0, p.f[:, [2]], p.f); P = p.v[i]; n = np.cross(P[:, 2] - P[:, 0], P[:, 3] - P[:, 1]) / 2; a = np.linalg.norm(n, axis=1); g = np.random.default_rng(seed); k = g.choice(len(a), N, p=a / a.sum()); u = g.random((N, 2)); flip = p.f[k, 3] < 0; tri_ = flip & (u.sum(1) > 1); u[tri_] = 1 - u[tri_]
    q = P[k]; u0, u1 = u[:, :1], u[:, 1:]; X = np.where(flip[:, None], q[:, 0] + (q[:, 1] - q[:, 0]) * u0 + (q[:, 2] - q[:, 0]) * u1, (q[:, 0] * (1 - u0) + q[:, 1] * u0) * (1 - u1) + (q[:, 3] * (1 - u0) + q[:, 2] * u0) * u1); nk = n[k] / np.maximum(a[k], 1e-12)[:, None]
    c = (X.max(0) + X.min(0)) / 2; r = np.linalg.norm(X.max(0) - X.min(0)) / 2; TW = np.array([two(n) for n in G.MATS]); bad = np.zeros(N, bool); seen = np.zeros(N, bool)
    for az, el in [(-90, 8), (0, 8), (90, 8), (180, 8), (-45, 30), (45, 30), (135, 30), (-135, 30), (-60, 70), (-90, -14)]:
        az, el = np.radians(az), np.radians(el); d = np.array([np.cos(el) * np.cos(az), np.cos(el) * np.sin(az), np.sin(el)]); s = np.array([-np.sin(az), np.cos(az), 0]); t = np.cross(d, s)
        x = ((X - c) @ s / r * .5 + .5) * R; y = ((X - c) @ t / r * .5 + .5) * R; z = (X - c) @ d; pix = np.clip(x.astype(int), 0, R - 1) * R + np.clip(y.astype(int), 0, R - 1); o = np.lexsort((-z, pix)); f = np.r_[True, pix[o][1:] != pix[o][:-1]]; w = o[f]; c_ = nk[w] @ d; seen[w] = True; im = np.zeros(R * R); im[pix[w]] = (c_ < -.12) & ~TW[p.m[k[w]]] & ~((el < 0) & (nk[w][:, 2] > .8) & (X[w, 2] < 1.6))   # floors seen from under the ground do not count
        b = im.reshape(R, R); e = np.pad(b, 1); q_ = sum(e[1 + i_:R + 1 + i_, 1 + j_:R + 1 + j_] for i_ in (-1, 0, 1) for j_ in (-1, 0, 1)); bad[w[((b > 0) & (q_ >= 6)).ravel()[pix[w]]]] = True   # single dots are gaps between the samples
    m = p.m[k]; out = []
    for j in np.unique(m[bad]): b = bad & (m == j); out.append((b.sum() / seen.sum(), G.MATS[j], np.round(np.median(X[b], 0), 1).tolist()))
    return bad.sum() / seen.sum(), sorted(out, reverse=True)
if __name__ == '__main__':
    A.load(); a = sys.argv[2]; L = [n for n in A.REG if '.' not in n]
    if a.startswith('part='): i, k = map(int, a[5:].split('/')); L = L[i - 1::k]
    elif a != 'all': L = a.split(',')
    for n in L:
        for s in sys.argv[1]:
            t = time.time()
            try: q, w = check(A.build(n, s)); print(f'{s} {n:34s} {q * 100:5.1f} %', ' '.join(f'{m}:{v * 100:.1f}@{x}' for v, m, x in w[:4] if v > .002), f'{time.time() - t:.0f}s', flush=True)
            except Exception as e: print(s, n, 'ERROR', type(e).__name__, e, flush=True)
