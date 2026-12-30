"""solid modelling with distance functions, meshed by OpenVDB"""
import numpy as np, openvdb
from .geo import Part, nz, boxuv, mid, normals
def cone(a, b, ra, rb):
    a, b = np.array(a, np.float32), np.array(b, np.float32); ba = b - a; L = float(ba @ ba) + 1e-9
    def f(p): pa = p - a; t = np.clip(pa @ ba / L, 0, 1); return np.linalg.norm(pa - t[:, None] * ba, axis=1) - (ra + (rb - ra) * t)
    return f
def ell(c, r, R=None):
    c, r = np.array(c, np.float32), np.array(r, np.float32)
    def f(p): q = p - c; q = q if R is None else q @ np.asarray(R, np.float32); k0 = np.linalg.norm(q / r, axis=1); k1 = np.linalg.norm(q / (r * r), axis=1); return np.where(k1 < 1e-6, -r.min(), k0 * (k0 - 1) / np.maximum(k1, 1e-6))
    return f
def bx(c, h, r=.01, R=None):
    c, h = np.array(c, np.float32), np.array(h, np.float32)
    def f(p): q = p - c; q = q if R is None else q @ np.asarray(R, np.float32); d = np.abs(q) - (h - r); return np.linalg.norm(np.maximum(d, 0), axis=1) + np.minimum(d.max(1), 0) - r
    return f
def chain(pts, rad, flat=None):
    """tapered tube through points; flat=(axis vector, factor) squashes it"""
    pts = np.array(pts, np.float32); rad = np.broadcast_to(np.asarray(rad, np.float32), (len(pts),))
    def f(p):
        d = np.full(len(p), 99., np.float32)
        for a, b, ra, rb in zip(pts[:-1], pts[1:], rad[:-1], rad[1:]):
            ba = b - a; L = float(ba @ ba) + 1e-9; pa = p - a; t = np.clip(pa @ ba / L, 0, 1); q = pa - t[:, None] * ba
            if flat is not None: n = np.array(flat[0], np.float32); w = q @ n; q = q + (w * (flat[1] - 1))[:, None] * n
            d = np.minimum(d, np.linalg.norm(q, axis=1) - (ra + (rb - ra) * t))
        return d
    return f
def smin(a, b, k): h = np.maximum(k - np.abs(a - b), 0) / k; return np.minimum(a, b) - h * h * k * .25
def U(fs, k=.02):
    """smooth union; an item may be (fn, own k) or (fn, own k, 'cut')"""
    def f(p):
        d = None
        for g in fs:
            q, cut = k, False
            if isinstance(g, tuple): cut = len(g) > 2; q = g[1]; g = g[0]
            e = g(p); d = e if d is None else (-smin(-d, e, q) if cut else smin(d, e, q))
        return d
    return f
def mirx(f): return lambda p: f(np.stack([np.abs(p[:, 0]), p[:, 1], p[:, 2]], 1))
def mesh(f, lo, hi, vox, m='stone', adapt=0., relax=2):
    lo, hi = np.array(lo, np.float32) - 2 * vox, np.array(hi, np.float32) + 2 * vox; n = np.ceil((hi - lo) / vox).astype(int) + 1; cs = [np.arange(0, k + 3, 4) for k in n]; G = np.stack(np.meshgrid(*cs, indexing='ij'), -1).reshape(-1, 3).astype(np.float32)
    ev = lambda P: np.concatenate([f(P[i:i + 150000]) for i in range(0, len(P), 150000)]) if len(P) else np.zeros(0, np.float32)
    Dc = ev(G * vox + lo).reshape([len(c) for c in cs]); D = Dc[np.ix_(*[np.minimum((np.arange(k) + 2) // 4, len(c) - 1) for k, c in zip(n, cs)])].astype(np.float32); near = np.argwhere(np.abs(D) < vox * 7); D[tuple(near.T)] = ev(near.astype(np.float32) * vox + lo); D = np.clip(D, -5 * vox, 5 * vox)
    g = openvdb.FloatGrid(5 * vox); g.copyFromArray(D); P, T, Q = g.convertToPolygons(isovalue=0., adaptivity=adapt); P = P.astype(float) * vox + lo; F = np.concatenate([Q.astype(int), np.c_[T.astype(int), np.full(len(T), -1)]]) if len(T) else Q.astype(int)
    E = np.concatenate([F[:, [0, 1]], F[:, [1, 2]], np.where(F[:, [3]] < 0, F[:, [2, 0]], F[:, [2, 3]]), np.where(F[:, [3]] < 0, F[:, [0, 1]], F[:, [3, 0]])]); E = np.concatenate([E, E[:, ::-1]]); dg = np.bincount(E[:, 0], minlength=len(P)).astype(float)
    for lam in [.5, -.52] * relax: P = P + lam * (np.stack([np.bincount(E[:, 0], P[E[:, 1], k], len(P)) for k in range(3)], 1) / np.maximum(dg, 1)[:, None] - P)
    p = Part(P, F, m=mid(m)); i = np.where(F < 0, F[:, [2]], F); V = P[i] - P.mean(0); w = np.einsum('ij,ij->i', V[:, 0], np.cross(V[:, 1], V[:, 2])).sum(); return boxuv(p.flip() if w < 0 else p)
