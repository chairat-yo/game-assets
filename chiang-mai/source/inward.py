"""finds closed parts whose faces look inwards. py.sh inward.py <styles> <assets,comma> """
import sys, numpy as np
from cm import assets as A
from cm.geo import *
def comps(p):
    q = np.round(p.v, 4); _, w = np.unique(q, axis=0, return_inverse=True); w = w.ravel(); F = np.asarray(p.f); F = np.where(F < 0, F[:, [2]], F); G = w[F]; lab = np.arange(w.max() + 1)
    while True:
        m = lab[G].min(1); new = lab.copy(); np.minimum.at(new, G.ravel(), np.repeat(m, 4)); new = new[new]
        if (new == lab).all(): break
        lab = new
    return lab[G[:, 0]], G
def check(p):
    c, G = comps(p); u, c = np.unique(c, return_inverse=True); n = len(u); E = np.concatenate([G[:, [0, 1]], G[:, [1, 2]], G[:, [2, 3]], G[:, [3, 0]]]); ec = np.tile(c, 4); k = E[:, 0] != E[:, 1]; E, ec = E[k], ec[k]; key = np.sort(E, 1); sg = np.where(E[:, 0] < E[:, 1], 1, -1); _, i, cn = np.unique(key[:, 0] * (G.max() + 1) + key[:, 1], return_inverse=True, return_counts=True); s = np.bincount(i.ravel(), sg); bad = (cn != 2) | (s != 0); ob = np.bincount(ec, bad[i.ravel()], n); F = np.asarray(p.f); F = np.where(F < 0, F[:, [2]], F); ct = np.stack([np.bincount(c, p.v[F].mean(1)[:, j], n) for j in range(3)], 1) / np.bincount(c, minlength=n)[:, None]; V = p.v[F] - ct[c][:, None]; vol = np.einsum('ij,ij->i', V[:, 0], np.cross(V[:, 1], V[:, 2])) + np.einsum('ij,ij->i', V[:, 0], np.cross(V[:, 2], V[:, 3])); vol = np.bincount(c, vol, n) / 6; ar = np.bincount(c, np.linalg.norm(np.cross(V[:, 2] - V[:, 0], V[:, 3] - V[:, 1]), axis=1) / 2, n); inc = np.bincount(ec, np.where((cn == 2) & (s != 0), 1, 0)[i.ravel()], n); neg = (ob == 0) & (vol < -1e-7); mats = [MATS[x] for x in np.unique(p.m[np.isin(c, np.where(neg)[0])])]; return n, int(neg.sum()), float(ar[neg].sum()), float(ar.sum()), int((inc > 0).sum()), mats
if __name__ == '__main__':
    A.load() if hasattr(A, 'load') else None
    for n in sys.argv[2].split(','):
        for k in sys.argv[1]:
            try: r = check(A.build(n, k, 1)); print(k, n, 'parts', r[0], 'inward', r[1], f'area {r[2]:.2f} of {r[3]:.0f} m2', 'mixed', r[4], ' '.join(r[5][:8]), flush=True)
            except Exception as e: print(k, n, 'ERROR', type(e).__name__, e, flush=True)
