"""Signed-distance modelling: smooth unions of round cones / ellipsoids -> clean quad mesh with analytic normals,
   crisp colour regions by clipping, and thin decals (eyes, folds) projected onto the surface."""
import numpy as np, openvdb
from .geo import M, col, mid, nz, weld, catmull, lens, join, outward, vol
def cone(a, b, ra, rb):
    a, b = np.array(a, float), np.array(b, float); ba = b - a; l2 = ba @ ba; rr = ra - rb; a2 = l2 - rr * rr; il2 = 1 / l2
    def f(p):
        pa = p - a; y = pa @ ba; z = y - l2; x2 = ((pa * l2 - y[:, None] * ba) ** 2).sum(1); y2 = y * y * l2; z2 = z * z * l2; k = np.sign(rr) * rr * rr * x2
        d = (np.sqrt(np.maximum(x2 * a2 * il2, 0)) + y * rr) * il2 - ra
        c1 = np.sign(z) * a2 * z2 > k; c2 = np.sign(y) * a2 * y2 < k
        return np.where(c1, np.sqrt(x2 + z2) * il2 - rb, np.where(c2, np.sqrt(x2 + y2) * il2 - ra, d))
    return f
def ball(c, r): c = np.array(c, float); return lambda p: np.linalg.norm(p - c, axis=1) - r
def ellip(c, r, A=None):
    c, r = np.array(c, float), np.array(r, float)
    def f(p):
        q = p - c; q = q if A is None else q @ A; k0 = np.linalg.norm(q / r, axis=1); k1 = np.linalg.norm(q / (r * r), axis=1); return np.where(k1 < 1e-9, -r.min(), k0 * (k0 - 1) / np.maximum(k1, 1e-9))
    return f
def smin(a, b, k): h = np.maximum(k - np.abs(a - b), 0) / k; return np.minimum(a, b) - h * h * k * .25
def smax(a, b, k): return -smin(-a, -b, k)
def union(fs, k=.02):
    def f(p):
        d = None
        for g in fs:
            q = k
            if isinstance(g, tuple): g, q = g
            e = g(p); d = e if d is None else smin(d, e, q)
        return d
    return f
def grad(f, p, e=5e-4):
    K = np.array([[1, -1, -1], [-1, -1, 1], [-1, 1, -1], [1, 1, 1]], float); return nz(sum(k * f(p + e * k)[:, None] for k in K))
def project(f, p, it=3, lim=.02):
    for _ in range(it): p = p - np.clip(f(p), -lim, lim)[:, None] * grad(f, p)
    return p
CLIP = None
def mesh(f, lo, hi, vox, c='#ffffff', mat='plain', relax=6, uv=None):
    lo, hi = np.array(lo, float) - 2 * vox, np.array(hi, float) + 2 * vox; n = np.ceil((hi - lo) / vox).astype(int) + 1
    ev = lambda G: np.concatenate([f(G[i:i+200000]) for i in range(0, len(G), 200000)]) if len(G) else np.zeros(0); ax = [np.arange(k) for k in n]
    if n.prod() > 60000:                                                     # coarse pass first, then only the cells near the surface
        cs = [np.arange(0, k + 3, 4) for k in n]; Gc = np.stack(np.meshgrid(*cs, indexing='ij'), -1); Dc = ev(Gc.reshape(-1, 3) * vox + lo).reshape(Gc.shape[:3]); D = Dc[np.ix_(*[np.minimum((a + 2) // 4, len(c) - 1) for a, c in zip(ax, cs)])].astype(np.float32); near = np.argwhere(np.abs(D) < vox * 6.5); D[tuple(near.T)] = ev(near * vox + lo); D = np.clip(D, -9 * vox, 9 * vox)
    else: D = ev(np.stack(np.meshgrid(*ax, indexing='ij'), -1).reshape(-1, 3) * vox + lo).reshape(n).astype(np.float32)
    if CLIP is not None:                                                     # audit: is the solid cut by the sides of its sampling box?
        import sys as _s
        for ax_, nm in enumerate('xyz'):
            for e_, sn in ((0, '-'), (-1, '+')):
                F_ = np.take(D, e_, ax_); k_ = (F_ < 0).sum()
                if k_: CLIP.append((_s._getframe(1).f_lineno, _s._getframe(1).f_code.co_name, sn + nm, int(k_), round(float(np.sqrt(k_ / np.pi) * vox), 4)))
    g = openvdb.FloatGrid(3 * vox); g.copyFromArray(D); pts, q = g.convertToQuads(isovalue=0.); P = pts.astype(float) * vox + lo; q = q.astype(int); P = project(f, P)
    E = np.concatenate([q[:, [0, 1]], q[:, [1, 2]], q[:, [2, 3]], q[:, [3, 0]]]); E = np.concatenate([E, E[:, ::-1]]); deg = np.bincount(E[:, 0], minlength=len(P)).astype(float)
    for _ in range(relax):
        A = np.zeros_like(P); np.add.at(A, E[:, 0], P[E[:, 1]]); P = project(f, P + .6 * (A / deg[:, None] - P), 2)
    m = M(P, q, None, np.broadcast_to(col(c), (len(q), 4, 3)).copy(), np.full(len(q), mid(mat)), np.full(len(q), 180.)); m = m if vol(m) > 0 else m.flip()
    return seamuv(m, uv) if uv else m
def seamuv(m, uv):
    """uv(P)->(n,2) with u periodic in 1 (angular); fixes the wrap per face."""
    P = m.fp(); U = uv(P.reshape(-1, 3)).reshape(len(m.f), 4, 2); U[..., 0] -= np.round(U[..., 0] - U[:, :1, 0]); m.uv = U; return m
def split(m, g, c=None, mat=None, keep=None, f=None):
    """Cut faces along g(p)=0. Inside (g<0) gets colour/material; keep='in'/'out' drops the other side."""
    s = g(m.v); s = np.where(np.abs(s) < 1e-7, 1e-7, s); I = np.where(m.f < 0, m.f[:, [2]], m.f); S = s[I]; mixed = (S.min(1) < 0) & (S.max(1) > 0); V = [x for x in m.v]; new = {}
    F, U, C, Mt, A, side = list(m.f[~mixed]), list(m.uv[~mixed]), list(m.c[~mixed]), list(m.m[~mixed]), list(m.a[~mixed]), list(S[~mixed][:, 0] < 0)
    for q in np.nonzero(mixed)[0]:
        n = 3 if m.f[q, 3] < 0 else 4; vi = m.f[q, :n]; pol = {True: [], False: []}
        for k in range(n):
            a, b = vi[k], vi[(k + 1) % n]; k2 = (k + 1) % n; pol[s[a] < 0].append((a, m.uv[q, k], m.c[q, k]))
            if (s[a] < 0) != (s[b] < 0):
                key = (min(a, b), max(a, b)); t = s[a] / (s[a] - s[b])
                if key not in new: V.append(m.v[a] * (1 - t) + m.v[b] * t); new[key] = len(V) - 1
                x = (new[key], m.uv[q, k] * (1 - t) + m.uv[q, k2] * t, m.c[q, k] * (1 - t) + m.c[q, k2] * t); pol[True].append(x); pol[False].append(x)
        for sd, P in pol.items():
            i = 0; L = len(P); fl = []
            if L == 3: fl = [(0, 1, 2, -1)]
            elif L == 4: fl = [(0, 1, 2, 3)]
            elif L == 5: fl = [(0, 1, 2, 3), (0, 3, 4, -1)]
            elif L == 6: fl = [(0, 1, 2, 3), (0, 3, 4, 5)]
            for t in fl:
                r = [P[x if x >= 0 else t[2]] for x in t]; F.append(np.array([r[0][0], r[1][0], r[2][0], r[3][0] if t[3] >= 0 else -1])); U.append(np.array([x[1] for x in r])); C.append(np.array([x[2] for x in r])); Mt.append(m.m[q]); A.append(m.a[q]); side.append(sd)
    r = M(np.array(V), np.array(F), np.array(U), np.array(C), np.array(Mt), np.array(A), np.concatenate([m.n, np.zeros((len(V) - len(m.n), 3))])); side = np.array(side, bool)
    if f is not None and new: ix = np.array(sorted(new.values())); r.v[ix] = project(f, r.v[ix], 2)
    if c is not None: r.c[side] = col(c)
    if mat is not None: r.m[side] = mid(mat)
    if keep: r = sub(r, side if keep == 'in' else ~side)
    return r
def sub(m, k):
    ix = np.unique(m.f[k][m.f[k] >= 0]); mp = np.full(len(m.v), -1); mp[ix] = np.arange(len(ix)); F = m.f[k]; return M(m.v[ix], np.where(F < 0, -1, mp[F]), m.uv[k], m.c[k], m.m[k], m.a[k], m.n[ix])
def front(f, x, z, y0=-.4, y1=0., it=26, ax=1):
    """First hit of the surface marching along +Y (or +X for ax=0) at given x,z."""
    x, z = np.broadcast_arrays(np.asarray(x, float), np.asarray(z, float)); sh = x.shape; x, z = x.ravel(), z.ravel(); y = np.full(len(x), y0)
    mk = (lambda y: np.stack([x, y, z], 1)) if ax == 1 else (lambda y: np.stack([y, x, z], 1))
    for _ in range(it * 2): y = np.clip(y + np.sign(y1 - y0) * f(mk(y)) * .9, min(y0, y1), max(y0, y1))
    return mk(y).reshape(*sh, 3)
def decal(f, X, Z, off, c, mat='face', cols=None, raw=False):
    """Grid of (x,z) points laid on the front of f, lifted by off."""
    from .geo import grid
    P = front(f, X, Z); n = grad(f, P.reshape(-1, 3)).reshape(P.shape)
    if raw: return grid(P + n * off, c=c, mat=mat, cols=cols, a=180., wld=False)
    g = grid(P + n * off, c=c, mat=mat, cols=cols, a=180.); c0 = g.v[g.f[0, :3]]
    N = np.cross(g.v[np.where(g.f < 0, g.f[:, [2]], g.f)][:, 1] - g.v[g.f[:, 0]], g.v[g.f[:, 2]] - g.v[g.f[:, 0]]).sum(0); return g if N[1] < 0 else g.flip()
def ell_decal(f, cx, cz, rx, rz, off, c, mat='face', rot=0, n=20, rings=4, edge=None, pw=2.):
    h = np.arange(n + 1) / n * 2 * np.pi; r = np.linspace(0, 1, rings + 1)[:, None]; ca, sa = np.cos(np.radians(rot)), np.sin(np.radians(rot)); cs, sn = np.cos(h), np.sin(h); k = (np.abs(cs) ** pw + np.abs(sn) ** pw) ** (-1 / pw)
    x, z = r * cs * k * rx, r * sn * k * rz; cols = None
    if edge is not None: t = (r * np.ones((1, n + 1)))[..., None]; t = t * t * (3 - 2 * t); cols = col(c) * (1 - t) + col(edge) * t
    return decal(f, cx + x * ca - z * sa, cz + x * sa + z * ca, off, c, mat, cols)
def stroke(f, pts, w, off=.0012, c='#3a1f1c', mat='face', sub=6, k=3, taper=.65):
    """Ink stroke following the surface near 3D points."""
    from .geo import grid
    P = project(f, catmull(pts, sub), 4, .05); T = nz(np.gradient(P, axis=0)); N = grad(f, P); S = nz(np.cross(N, T)); t = lens(P); t = t / t[-1]; h = w / 2 * np.maximum(np.sin(np.pi * t), 0) ** taper
    x = np.linspace(-1, 1, k); X = P[:, None] + x[None, :, None] * S[:, None] * h[:, None, None]; X = project(f, X.reshape(-1, 3), 2, .02); X = (X + grad(f, X) * off).reshape(len(P), k, 3)
    g = grid(X, c=c, mat=mat, a=180.); i = np.where(g.f < 0, g.f[:, [2]], g.f); FN = np.cross(g.v[i[:, 2]] - g.v[i[:, 0]], g.v[i[:, 3]] - g.v[i[:, 1]]) + np.cross(g.v[i[:, 1]] - g.v[i[:, 0]], g.v[i[:, 2]] - g.v[i[:, 0]]) * .01; return g if (FN * grad(f, g.v[i[:, 0]])).sum() > 0 else g.flip()
