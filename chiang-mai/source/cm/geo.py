"""Mesh toolkit. A Part holds verts, quads (4th index -1 = triangle), a uv in metres per corner, a material per face and a
tint per vertex. Shading is smooth with area-weighted normals, so chamfers read as real edges; hard edges have split verts."""
import numpy as np, math
MATS = []
def both(n):
    """thin cloth and glowing shells are seen from both sides"""
    return n in ('lumen', 'celadon') or any(w in n for w in ('silk', 'cloth', 'fabric', 'tarp', 'canvas', 'awning', 'glass'))
def mid(n):
    if n not in MATS: MATS.append(n)
    return MATS.index(n)
def nz(v): return v / np.maximum(np.linalg.norm(v, axis=-1, keepdims=True), 1e-12)
def hexc(h): h = h.lstrip('#'); return np.array([int(h[i:i+2], 16) / 255 for i in (0, 2, 4)])
def sstep(a, b, x): t = np.clip((x - a) / (b - a), 0, 1); return t * t * (3 - 2 * t)
class Part:
    __slots__ = ('v', 'f', 'uv', 'm', 'c')
    def __init__(s, v=None, f=None, uv=None, m=None, c=None):
        s.v = np.zeros((0, 3)) if v is None else np.asarray(v, float); s.f = np.zeros((0, 4), int) if f is None else np.asarray(f, int)
        s.uv = np.zeros((len(s.f), 4, 2)) if uv is None else np.asarray(uv, float)
        s.m = np.full(len(s.f), m if m is not None else 0, int) if np.ndim(m) == 0 else m
        s.c = np.ones((len(s.v), 3)) if c is None else c
    def cp(s, **k):
        r = Part(s.v, s.f, s.uv, s.m, s.c)
        for a, b in k.items(): setattr(r, a, b)
        return r
    def T(s, A):
        A = np.asarray(A, float); r = s.cp(v=s.v @ A[:3, :3].T + A[:3, 3]); return r.flip() if np.linalg.det(A[:3, :3]) < 0 else r
    def mv(s, x=0, y=0, z=0): return s.cp(v=s.v + (np.asarray(x, float) if np.ndim(x) else np.array([x, y, z], float)))
    def rot(s, ax, deg): return s.cp(v=s.v @ rotm(ax, deg).T)
    def sc(s, x, y=None, z=None): k = np.array([x, x if y is None else y, x if z is None else z], float); r = s.cp(v=s.v * k); return r.flip() if np.prod(k) < 0 else r
    def flip(s):
        t = s.f[:, 3] < 0; i = np.where(t[:, None], [2, 1, 0, 3], [3, 2, 1, 0]); r = np.arange(len(s.f))[:, None]; return s.cp(f=s.f[r, i], uv=s.uv[r, i])
    def mat(s, n): return s.cp(m=np.full(len(s.f), mid(n)))
    def tint(s, c): return s.cp(c=s.c * (np.asarray(c(s.v)) if callable(c) else (hexc(c) if isinstance(c, str) else np.asarray(c, float))))
    def map(s, fn): return s.cp(v=np.asarray(fn(s.v.copy())))
    def uvm(s, a=1, b=None, o=(0, 0)): return s.cp(uv=s.uv * [a, a if b is None else b] + o)
    def uvswap(s): return s.cp(uv=s.uv[..., ::-1])
    def __add__(s, o): return join([s, o])
    def bb(s): return s.v.min(0), s.v.max(0)
    def tris(s): return int((s.f[:, 3] < 0).sum() + 2 * (s.f[:, 3] >= 0).sum())
def rotm(ax, deg):
    a = {'x': (1, 0, 0), 'y': (0, 1, 0), 'z': (0, 0, 1)}[ax] if isinstance(ax, str) else ax; a = nz(np.array(a, float)); t = math.radians(deg)
    K = np.array([[0, -a[2], a[1]], [a[2], 0, -a[0]], [-a[1], a[0], 0]]); return np.eye(3) + math.sin(t) * K + (1 - math.cos(t)) * K @ K
def M4(R=None, t=(0, 0, 0), s=1.):
    A = np.eye(4); A[:3, :3] = (np.eye(3) if R is None else np.asarray(R)) * (np.asarray(s, float) if np.ndim(s) else s); A[:3, 3] = t; return A
def frame(z, up=(0, 0, 1)):
    z = nz(np.array(z, float)); u = np.array(up, float)
    if abs(z @ nz(u)) > .999: u = np.array([1., 0, 0]) if abs(z[0]) < .9 else np.array([0, 1., 0])
    x = nz(np.cross(u, z)); return np.stack([x, np.cross(z, x), z], 1)
def join(L):
    L = [x for x in L if x is not None and len(x.f)]
    if not L: return Part()
    o = np.cumsum([0] + [len(x.v) for x in L[:-1]])
    return Part(np.concatenate([x.v for x in L]), np.concatenate([np.where(x.f < 0, -1, x.f + k) for x, k in zip(L, o)]), np.concatenate([x.uv for x in L]), np.concatenate([x.m for x in L]), np.concatenate([x.c for x in L]))
def arr(p, R, t, s=None, tint=None, uvo=None):
    """n copies of p. R (n,3,3) or None, t (n,3), s (n,3) or None, tint (n,3), uvo (n,2) uv shift per copy."""
    t = np.asarray(t, float).reshape(-1, 3); n = len(t)
    if n == 0: return Part()
    v = p.v[None] if s is None else p.v[None] * np.asarray(s, float).reshape(n, 1, -1)
    v = np.broadcast_to(v, (n,) + p.v.shape) if R is None else np.einsum('nij,nvj->nvi', np.broadcast_to(R, (n, 3, 3)), np.broadcast_to(v, (n,) + p.v.shape))
    v = v + t[:, None]; k = np.arange(n)[:, None, None] * len(p.v); f = np.where(p.f[None] < 0, -1, p.f[None] + k)
    uv = np.broadcast_to(p.uv, (n,) + p.uv.shape); uv = uv if uvo is None else uv + np.asarray(uvo)[:, None, None]
    c = np.broadcast_to(p.c, (n,) + p.c.shape); c = c if tint is None else c * np.asarray(tint).reshape(n, 1, -1)
    return Part(v.reshape(-1, 3), f.reshape(-1, 4), uv.reshape(-1, 4, 2), np.tile(p.m, n), c.reshape(-1, 3))
def rots(ax, deg):
    deg = np.radians(np.asarray(deg, float)); c, s, o, i = np.cos(deg), np.sin(deg), np.zeros_like(deg), np.ones_like(deg)
    A = {'z': [[c, -s, o], [s, c, o], [o, o, i]], 'x': [[i, o, o], [o, c, -s], [o, s, c]], 'y': [[c, o, s], [o, i, o], [-s, o, c]]}[ax]; return np.moveaxis(np.array(A), -1, 0)
# ------------------------------------------------------------------ uv
def boxuv(p, grain=None):
    """uv in metres by projecting along the main axis of each face; u runs along `grain` (default: the longest side)."""
    i = np.where(p.f < 0, p.f[:, [2]], p.f); P = p.v[i]; N = np.abs(np.cross(P[:, 2] - P[:, 0], P[:, 3] - P[:, 1]) + np.cross(P[:, 1] - P[:, 0], P[:, 2] - P[:, 0]) * .01)
    e = np.ptp(p.v, axis=0); g = int(np.argmax(e)) if grain is None else grain; ax = N.argmax(1); uv = np.zeros((len(p.f), 4, 2))
    for a in range(3):
        k = ax == a
        if not k.any(): continue
        o = [x for x in range(3) if x != a]
        if o[1] == g or (g == a and e[o[1]] > e[o[0]]): o = o[::-1]
        uv[k] = P[k][:, :, o]
    return p.cp(uv=uv)
# ------------------------------------------------------------------ primitives
def box(sx, sy, sz, b=.01, m='teak', base=False, grain=None):
    """chamfered box, centred (or standing on z=0 with base=True)"""
    h = np.array([sx, sy, sz], float) / 2; b = min(b, h.min() * .8); V, idx = [], {}
    for s in np.ndindex(2, 2, 2):
        sg = np.array(s) * 2 - 1
        for a in range(3): d = np.full(3, b); d[a] = 0; idx[s + (a,)] = len(V); V.append(sg * (h - d))
    F = []
    for a in range(3):                                                        # main faces
        o1, o2 = (a + 1) % 3, (a + 2) % 3
        for q in (0, 1):
            c = []
            for u, w in ((0, 0), (1, 0), (1, 1), (0, 1)): s = [0] * 3; s[a] = q; s[o1] = u; s[o2] = w; c.append(idx[tuple(s) + (a,)])
            F.append(c if q else c[::-1])
    for a in range(3):                                                        # edges along axis a
        o1, o2 = (a + 1) % 3, (a + 2) % 3
        for u in (0, 1):
            for w in (0, 1):
                def k(e, ax): s = [0] * 3; s[a] = e; s[o1] = u; s[o2] = w; return idx[tuple(s) + (ax,)]
                q = [k(0, o1), k(1, o1), k(1, o2), k(0, o2)]; F.append(q if u != w else q[::-1])
    for s in np.ndindex(2, 2, 2): q = [idx[s + (0,)], idx[s + (1,)], idx[s + (2,)]]; F.append((q if sum(s) % 2 else q[::-1]) + [-1])
    p = Part(V, F, m=mid(m)); p = p.mv(z=sz / 2) if base else p; return boxuv(p, grain)
def grid(P, m='plaster', uv=None, wu=False, wv=False, flip=False):
    """quad sheet from points P (a,b,3); wu/wv close it. uv (a,b,2) in metres, default: arc length."""
    P = np.asarray(P, float); a, b = P.shape[:2]
    if uv is None:
        Q = np.concatenate([P, P[:1]], 0) if wu else P; Q = np.concatenate([Q, Q[:, :1]], 1) if wv else Q
        U = np.concatenate([np.zeros((1, Q.shape[1])), np.linalg.norm(np.diff(Q, axis=0), axis=2).cumsum(0)]); W = np.concatenate([np.zeros((Q.shape[0], 1)), np.linalg.norm(np.diff(Q, axis=1), axis=2).cumsum(1)], 1)
        if wu: U = U / max(U[-1].max(), 1e-9) * max(U[-1].max(), 1e-9)
        uv = np.stack([np.broadcast_to(U.max(1, keepdims=True) if wv else U, U.shape), np.broadcast_to(W.max(0, keepdims=True), W.shape)], -1)
    i, j = np.meshgrid(np.arange(a if wu else a - 1), np.arange(b if wv else b - 1), indexing='ij'); i, j = i.ravel(), j.ravel(); I, J = i + 1, j + 1
    f = np.stack([i * b + j, I % a * b + j, I % a * b + J % b, i * b + J % b], 1); u = np.stack([uv[i, j], uv[I, j], uv[I, J], uv[i, J]], 1); p = Part(P.reshape(-1, 3), f, u, mid(m)); return p.flip() if flip else p
def fillet(pts, r, n=2):
    """rounds the inner corners of a polyline (k,2): each becomes n+1 points on a small arc"""
    pts = np.asarray(pts, float); out = [pts[0]]
    for a, b, c in zip(pts[:-2], pts[1:-1], pts[2:]):
        u, w = a - b, c - b; lu, lw = np.linalg.norm(u), np.linalg.norm(w)
        if lu < 1e-9 or lw < 1e-9: continue
        d = min(r, lu * .45, lw * .45); p, q = b + u / lu * d, b + w / lw * d
        if u @ w / (lu * lw) < -.995: out.append(b); continue
        for t in np.linspace(0, 1, n + 1): out.append((1 - t) ** 2 * p + 2 * t * (1 - t) * b + t * t * q)
    return np.array(out + [pts[-1]])
def section(kind, r, b=.03, step=.12, n=4):
    """closed outline (k,2), counter-clockwise, half width r. square, redent (n steps cut into each corner), oct, circle"""
    if kind == 'square': c = np.array([[r, -r], [r, r], [-r, r], [-r, -r]])
    elif kind == 'redent':
        q = []; s = min(step, r * .6 / n)
        for i in range(n): q += [[r - s * i, r - s * (n - i)], [r - s * i, r - s * (n - i - 1)]] if False else [[r - s * i, r - s * (n - i)], [r - s * (i + 1), r - s * (n - i)]]
        q += [[r - s * n, r]]; q = np.array(q); q = np.concatenate([q[:1], q[1:]]); R = np.array([[0, -1], [1, 0]]); c = np.concatenate([q @ np.linalg.matrix_power(R, k).T for k in range(4)])
    elif kind == 'oct': a = np.radians(np.arange(8) * 45 - 22.5); c = np.stack([np.cos(a), np.sin(a)], 1) * r / math.cos(math.radians(22.5))
    elif kind.startswith('poly'): k = int(kind[4:]); a = 2 * np.pi * (np.arange(k) + .5) / k; return np.stack([np.cos(a), np.sin(a)], 1) * r / math.cos(math.pi / k)
    else: k = n if n > 8 else 48; a = 2 * np.pi * np.arange(k) / k; return np.stack([np.cos(a), np.sin(a)], 1) * r
    A, C = np.roll(c, 1, 0), np.roll(c, -1, 0); la, lc = np.linalg.norm(A - c, axis=1, keepdims=True), np.linalg.norm(C - c, axis=1, keepdims=True); d = np.minimum(b, np.minimum(la, lc) * .4)
    return np.stack([c + (A - c) / la * d, c + (C - c) / lc * d], 1).reshape(-1, 2)
def loft(prof, kind='square', b=.03, step=.12, n=4, m='plaster', r=.02, cap=True, seg=None, rn=2):
    """stack of sections along z. prof: (radius, z) from bottom to top"""
    prof = fillet(prof, r, rn) if r else np.asarray(prof, float); S = np.stack([section(kind, max(q[0], 1e-3), min(b, max(q[0], 1e-3) * .3), step, n) for q in prof])
    if seg:                                                                    # extra points along the straight sides, for displacement
        k = S.shape[1]; o = []
        for i in range(k):
            A, B = S[:, i], S[:, (i + 1) % k]; w = max(1, int(np.ceil(np.linalg.norm(B - A, axis=1).max() / seg)))
            o += [A + (B - A) * t for t in np.arange(w) / w]
        S = np.stack(o, 1)
    P = np.concatenate([S, np.broadcast_to(prof[:, None, 1:], S.shape[:2] + (1,))], 2); per = np.concatenate([S, S[:, :1]], 1); L = np.concatenate([np.zeros((len(S), 1)), np.linalg.norm(np.diff(per, axis=1), axis=2).cumsum(1)], 1)
    h = np.r_[0, np.linalg.norm(np.diff(prof, axis=0), axis=1).cumsum()]; k = int(np.argmax(L[:, -1])); uv = np.stack([np.broadcast_to(L[k], L.shape), np.broadcast_to(h[:, None], L.shape)], -1)
    P2 = P.transpose(1, 0, 2); uv2 = uv.transpose(1, 0, 2); p = grid(P2, m, uv2, wu=True)
    if cap:
        for e, fl in ((-1, False), (0, True)): p = p + ngon(P[e], m, fl)
    return p
def earclip(P):
    """triangles of a flat outline (k,3)"""
    nn = np.zeros(3)
    for a, b in zip(P, np.roll(P, -1, 0)): nn += np.cross(a, b)
    F = frame(nn if np.linalg.norm(nn) > 1e-12 else (0, 0, 1)); q = (P - P.mean(0)) @ F[:, :2]; k = len(q)
    c = q.mean(0); d = np.roll(q, -1, 0); cr = (q[:, 0] - c[0]) * (d[:, 1] - c[1]) - (q[:, 1] - c[1]) * (d[:, 0] - c[0])
    I = list(range(k)); T = []; X = lambda a, b, e: (b[0] - a[0]) * (e[1] - a[1]) - (b[1] - a[1]) * (e[0] - a[0]); g = 0
    e1 = d - q; e2 = np.roll(e1, -1, 0); convex = ((e1[:, 0] * e2[:, 1] - e1[:, 1] * e2[:, 0]) >= -1e-12).all()
    if convex: return np.array([(0, i, i + 1) for i in range(1, k - 1)]).reshape(-1, 3)
    while len(I) > 3 and g < len(I):
        i = I[0]; h, j = I[-1], I[1]; a, b, e = q[h], q[i], q[j]; ok = X(a, b, e) > 1e-12
        if ok:
            R = q[[r for r in I if r not in (h, i, j)]]; ok = not ((X(a, b, R.T) >= -1e-12) & (X(b, e, R.T) >= -1e-12) & (X(e, a, R.T) >= -1e-12)).any()
        if ok: T.append((h, i, j)); I.pop(0); g = 0; I = I[1:] + I[:1]
        else: I = I[1:] + I[:1]; g += 1
    return np.array(T + ([tuple(I)] if len(I) == 3 else [(I[0], I[a], I[a + 1]) for a in range(1, len(I) - 1)])).reshape(-1, 3)
def ngon(P, m='plaster', flip=False):
    """flat cap, triangulated"""
    P = np.asarray(P, float); T = earclip(P)
    if not len(T): return Part()
    d = np.cross(P[T[:, 1]] - P[T[:, 0]], P[T[:, 2]] - P[T[:, 0]]).sum(0); nn = np.zeros(3)
    for a, b in zip(P, np.roll(P, -1, 0)): nn += np.cross(a, b)
    T = T if d @ nn > 0 else T[:, ::-1]; f = np.c_[T, np.full(len(T), -1)]; p = boxuv(Part(P, f, m=mid(m))); return p.flip() if flip else p
def lathe(prof, n=32, m='plaster', r=.0, cap=True): return loft(prof, 'circle', n=max(n, 9), m=m, r=r, cap=cap)
def cyl(r0, r1, h, n=16, b=.01, m='teak', base=True):
    b = min(b, r0 * .4, r1 * .4, h * .3) if min(r0, r1) > 0 else 0; p = [(r0 - b, 0), (r0, b), (r1, h - b), (r1 - b, h)] if b > 0 else [(r0, 0), (r1, h)]
    q = loft(p, 'circle', n=max(n, 9), m=m, r=0); q = q.uvswap(); return q if base else q.mv(z=-h / 2)
def sweep(path, sec, m='teak', up=(0, 0, 1), scale=None, closed=False, cap=True, twist=None):
    """2D outline `sec` (k,2) carried along path (n,3). sec x = sideways, y = along the up direction. u runs along the path"""
    path = np.asarray(path, float); sec = np.asarray(sec, float); n = len(path); T = nz(np.roll(path, -1, 0) - np.roll(path, 1, 0)) if closed else nz(np.gradient(path, axis=0)); up = np.asarray(up, float); up = np.broadcast_to(up, path.shape)
    X = nz(np.cross(T, up)); Y = np.cross(X, T); s = np.ones((n, 2)) if scale is None else np.broadcast_to(np.asarray(scale, float).reshape(n, -1), (n, 2)); Q = sec[None] * s[:, None]
    if twist is not None: c, d = np.cos(twist)[:, None], np.sin(twist)[:, None]; Q = np.stack([Q[..., 0] * c - Q[..., 1] * d, Q[..., 0] * d + Q[..., 1] * c], -1)
    P = path[:, None] + X[:, None] * Q[..., :1] + Y[:, None] * Q[..., 1:]; per = np.r_[0, np.linalg.norm(np.diff(np.r_[sec, sec[:1]], axis=0), axis=1).cumsum()] * s.mean(); L = np.r_[0, np.linalg.norm(np.diff(np.r_[path, path[:1]], axis=0), axis=1).cumsum()]
    uv = np.stack(np.meshgrid(L, per, indexing='ij'), -1); p = grid(P, m, uv, wu=closed, wv=True, flip=area(sec) < 0)
    if cap and not closed: p = p + ngon(P[0], m, area(sec) < 0) + ngon(P[-1], m, area(sec) > 0)
    return p
def area(s): s = np.asarray(s); a, b = s, np.roll(s, -1, 0); return (a[:, 0] * b[:, 1] - a[:, 1] * b[:, 0]).sum() / 2
def rect(w, h, b=.005): b = min(b, w * .3, h * .3); x, y = w / 2, h / 2; return np.array([[x - b, -y], [x, -y + b], [x, y - b], [x - b, y], [-x + b, y], [-x, y - b], [-x, -y + b], [-x + b, -y]])
def circ(r, n=8): a = 2 * np.pi * np.arange(n) / n; return np.stack([np.cos(a), np.sin(a)], 1) * r
def rmf(P, up=(0, 0, 1), closed=False):
    """frames along a path that never twist: T along it, B on the side of `up` at the start, S sideways"""
    P = np.asarray(P, float); T = nz(np.gradient(P, axis=0)); u = np.asarray(up, float); u = u if abs(T[0] @ nz(u)) < .97 else np.array([0, 1., 0]) if abs(T[0][1]) < .9 else np.array([0, 0, 1.]); B = np.zeros_like(P); B[0] = nz(u - T[0] * (u @ T[0]))
    for i in range(1, len(P)):
        v1 = P[i] - P[i - 1]; c1 = v1 @ v1 + 1e-12; r = B[i - 1] - 2 / c1 * (v1 @ B[i - 1]) * v1; t = T[i - 1] - 2 / c1 * (v1 @ T[i - 1]) * v1; v2 = T[i] - t; c2 = v2 @ v2 + 1e-12; B[i] = nz(r - 2 / c2 * (v2 @ r) * v2)
    return T, B, nz(np.cross(T, B))
def tube(path, r, n=8, m='bark', cap=True):
    path = np.asarray(path, float); r = np.broadcast_to(r, (len(path),)); up = np.array([.0123, .0345, 1.])
    if len(path) > 2: d = nz(np.gradient(path, axis=0)) @ nz(up); up = rmf(path)[1] if (np.abs(d) > .93).any() and np.ptp(d) > .02 else up      # a path that turns through the vertical needs frames that do not flip
    return sweep(path, circ(1, n), m, up=up, scale=np.stack([r, r], 1), cap=cap)
def beam(a, b, w, h, c=.006, m='teak', up=(0, 0, 1)):
    a, b = np.array(a, float), np.array(b, float); L = np.linalg.norm(b - a); R = frame(b - a, up); return box(w, h, L, c, m, grain=2).T(M4(R, (a + b) / 2))
def prism(poly, d, b=.008, m='teak', back=True):
    """outline (k,2) in x,z extruded d along y (front at y=-d/2), with a chamfered front and back edge"""
    q = np.asarray(poly, float); q = q if area(q) > 0 else q[::-1]; k = len(q); A, C = q - np.roll(q, 1, 0), np.roll(q, -1, 0) - q; na, nc = nz(np.stack([A[:, 1], -A[:, 0]], 1)), nz(np.stack([C[:, 1], -C[:, 0]], 1)); nn = na + nc; nn = nn / np.maximum((nn * na).sum(1, keepdims=True), .35); i = q - nn * b
    y = d / 2; L = lambda o, yy: np.stack([o[:, 0], np.full(k, yy), o[:, 1]], 1); R = [L(i, -y), L(q, -y + b), L(q, y - b), L(i, y)]; P = np.stack(R); p = grid(P, m, wv=True); u = np.r_[0, np.linalg.norm(np.diff(np.r_[q, q[:1]], axis=0), axis=1).cumsum()]
    p = p + ngon(R[0], m, False) + (ngon(R[3], m, True) if back else Part()); return orient(p)
def orient(p):
    """turn the whole part inside out if its volume is negative"""
    i = np.where(p.f < 0, p.f[:, [2]], p.f); P = p.v[i] - p.v.mean(0); w = np.einsum('ij,ij->i', P[:, 0], np.cross(P[:, 1], P[:, 2])) + np.einsum('ij,ij->i', P[:, 0], np.cross(P[:, 2], P[:, 3])); return p.flip() if w.sum() < 0 else p
def catmull(pts, sub=8):
    p = np.asarray(pts, float); q = np.concatenate([2 * p[:1] - p[1:2], p, 2 * p[-1:] - p[-2:-1]]); t = np.linspace(0, 1, sub, endpoint=False)[:, None]; o = []
    for i in range(len(p) - 1): a, b, c, d = q[i:i+4]; o.append(.5 * (2 * b + (c - a) * t + (2 * a - 5 * b + 4 * c - d) * t * t + (3 * b - a - 3 * c + d) * t ** 3))
    return np.concatenate(o + [p[-1:]])
def resample(P, n): P = np.asarray(P, float); L = np.r_[0, np.linalg.norm(np.diff(P, axis=0), axis=1).cumsum()]; t = np.linspace(0, L[-1], n); return np.stack([np.interp(t, L, P[:, k]) for k in range(P.shape[1])], 1)
def normals(p):
    """area-weighted vertex normals"""
    i = np.where(p.f < 0, p.f[:, [2]], p.f); P = p.v[i]; N = np.cross(P[:, 2] - P[:, 0], P[:, 3] - P[:, 1]); t = p.f[:, 3] < 0; N[t] = np.cross(P[t, 1] - P[t, 0], P[t, 2] - P[t, 0]); o = np.zeros_like(p.v)
    for k in range(4): j = p.f[:, k]; g = j >= 0; np.add.at(o, j[g], N[g]) if False else None
    J = p.f.ravel(); g = J >= 0; NN = np.repeat(N, 4, 0)
    for a in range(3): o[:, a] = np.bincount(J[g], NN[g, a], len(p.v))
    return nz(o)
def vnoise(P, f=1., seed=0, oct=3):
    """smooth 3D value noise, roughly -1..1"""
    P = np.asarray(P, float) * f; o = np.zeros(len(P)); amp, tot = 1., 0.
    for k in range(oct):
        Q = P * 2 ** k + seed * 17.13 + k * 5.7; i = np.floor(Q).astype(np.int64); u = Q - i; u = u * u * (3 - 2 * u); r = 0
        for d in np.ndindex(2, 2, 2):
            h = (i[:, 0] + d[0]) * 73856093 ^ (i[:, 1] + d[1]) * 19349663 ^ (i[:, 2] + d[2]) * 83492791; h = (h ^ (h >> 13)) * 1274126177 & 0x7fffffff; h = (h ^ (h >> 16)) & 0xffff
            r = r + h / 32767.5 * np.prod(np.where(np.array(d), u, 1 - u), 1)
        o += amp * (r - 1); tot += amp; amp *= .5
    return o / tot
def weld(p, eps=1e-9):
    """drops faces without area and verts nobody uses"""
    i = np.where(p.f < 0, p.f[:, [2]], p.f); P = p.v[i]; A = np.linalg.norm(np.cross(P[:, 2] - P[:, 0], P[:, 3] - P[:, 1]), axis=1) * .5; t = p.f[:, 3] < 0; A[t] = np.linalg.norm(np.cross(P[t, 1] - P[t, 0], P[t, 2] - P[t, 0]), axis=1) * .5; k = A > eps; f = p.f[k]; u, inv = np.unique(f.ravel(), return_inverse=True); s = 1 if len(u) and u[0] < 0 else 0
    return Part(p.v[u[s:]], inv.reshape(-1, 4) - s, p.uv[k], p.m[k], p.c[u[s:]])
