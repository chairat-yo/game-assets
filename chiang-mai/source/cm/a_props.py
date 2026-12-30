"""street furniture, market goods, festival pieces and small props. The helpers at the top also serve a_vehicles.py"""
import numpy as np, math
from .geo import *
from . import kit as K, sdf as D
from .assets import asset as _asset
FINE = dict(KhaoSoiBowl=dict(weave=3.2), KhantokeTray=dict(weave=1.0, lacquer=2.0), StickyRiceBasket=dict(weave=1.0), Silverware=dict(silver=5.5), OfferingTree=dict(silver=5.5), LacquerBox=dict(lacquer=2.6, kanok=2.2), WoodElephant=dict(teak=2.4, lacquer=3.), TeaSet=dict(teak=1.6), IncenseBurner=dict(gilt=1.5))
def fine(p, d):
    """scale the pattern of some materials"""
    if not d or p is None: return p
    k = np.ones(len(p.f))
    for m, v in d.items(): k[p.m == mid(m)] = v
    return p.cp(uv=p.uv * k[:, None, None])
def asset(name, group, thai, **info):
    """registers a prop; the stylish set uses fewer, broader segments"""
    def d(fn):
        def g(st):
            if st.k == 'S': st.n = lambda a, lo=6: max(lo, int(a * .66 / (1, 2, 4)[st.lod]))
            return fine(fn(st), FINE.get(name, {}))
        return _asset(name, group, thai, **info)(g)
    return d
from .t_props import CELLS
A3 = np.array; RG = np.random.default_rng; sin, cos, pi = np.sin, np.cos, math.pi
# ------------------------------------------------------------------ helpers
def col(st, n, s=None, h=None):
    """colour of a painted part: N hex, S hex; horror fades the normal one"""
    if st.k == 'S': return hexc(s or n)
    c = hexc(n)
    if st.k == 'N': return np.clip(c.mean() + (c - c.mean()) * 1.18, .01, 1) * (1 if c.mean() > .6 else .90)
    return (hexc(h) if h else (c * .62 + .38 * c.mean()) * .88)
def th(st, k=1.32): return st.pick(1., 1., k)                                   # thickness factor of small parts
def bx(st, sx, sy, sz, b=.006, m='metal', base=False, grain=None): return box(sx, sy, sz, 0 if st.lod == 2 else b * st.bev, m, base, grain)
def rest(p): return p.mv(0, 0, -p.v[:, 2].min())                              # lay a fallen piece on the ground
def agree(g, N):
    """turn a grid so that its faces look along N"""
    return g if (normals(g) * np.asarray(N).reshape(-1, 3)).sum() >= 0 else g.flip()
def gnorm(P): return nz(np.cross(np.gradient(P, axis=0), np.gradient(P, axis=1)))
def wire(path, r, n=8, m='rubber', closed=False, cap=True):
    """round tube without twist; r may change along it"""
    P = np.asarray(path, float); k = len(P); T = nz(np.roll(P, -1, 0) - np.roll(P, 1, 0)) if closed else nz(np.gradient(P, axis=0)); u = np.cross(T[0], (0, 0, 1.)); u = nz(u if np.linalg.norm(u) > .05 else np.cross(T[0], (1., 0, 0))); X = np.zeros((k, 3))
    for i in range(k): u = nz(u - (u @ T[i]) * T[i]); X[i] = u
    Y = np.cross(T, X); a = 2 * pi * np.arange(n) / n
    if closed: e = nz(X[-1] - (X[-1] @ T[0]) * T[0]); d = math.atan2(e @ Y[0], e @ X[0]); t = -d * np.arange(k)[:, None] / k; X, Y = X * cos(t) + Y * sin(t), Y * cos(t) - X * sin(t)
    r = np.broadcast_to(r, (k,))[:, None, None]; Q = P[:, None] + (X[:, None] * cos(a)[None, :, None] + Y[:, None] * sin(a)[None, :, None]) * r; L = np.r_[0, np.linalg.norm(np.diff(np.r_[P, P[:1]], axis=0), axis=1).cumsum()]; uv = np.stack(np.meshgrid(L, np.arange(n + 1) / n * 2 * pi * float(r.mean()), indexing='ij'), -1); p = grid(Q, m, uv, wu=closed, wv=True, flip=True); p = p if (normals(p)[:n] * (Q[0] - P[0])).sum() > 0 else p.flip()
    if cap and not closed and n > 3:
        for e, s in ((0, -1), (-1, 1)): c = ngon(Q[e], m); p = p + (c if (normals(c)[0] @ T[e]) * s > 0 else c.flip())
    return p
def rd(pts, r=.03, n=4): return fillet(A3(pts, float), r, n)
def pipe(st, pts, r, bend=.03, m='steel', n=10, seg=4): return wire(rd(pts, bend, max(1, seg >> st.lod)) if len(pts) > 2 else A3(pts, float), r, st.n(n, 4), m)
def rod(st, a, b, r, m='steel', n=10, r1=None, bev=.002):
    a, b = A3(a, float), A3(b, float); L = np.linalg.norm(b - a)
    if st.lod == 2: return wire([a, b], [r, r1 or r], 4, m)
    return cyl(r, r1 or r, L, max(9, st.n(n)), bev * st.bev, m).T(M4(frame(b - a), a))
def ringt(st, R, r, m='steel', n=28, k=8, a0=0, a1=360, ax='z'):
    a = np.radians(np.linspace(a0, a1, st.n(n) + 1)); cl = abs(a1 - a0) >= 359.9; a = a[:-1] if cl else a; P = np.stack([cos(a) * R, sin(a) * R, 0 * a], 1); P = P if ax == 'z' else P @ rotm('x' if ax == 'y' else 'y', 90).T; return wire(P, r, st.n(k, 4), m, closed=cl)
def turn(st, prof, n=28, m='ceramic', r=.004, cap=True): return lathe(prof, max(9, st.n(n)), m, r * st.bev if st.lod == 0 else 0, cap)
def ball(st, r, m='rind', n=12, sz=1., k=None):
    n = max(6, st.n(n)); k = k or max(4, n // 2); a = np.linspace(-pi / 2, pi / 2, k + 1); b = 2 * pi * np.arange(n) / n; rr = np.maximum(cos(a), .004) * r; P = np.stack([rr[None] * cos(b)[:, None], rr[None] * sin(b)[:, None], np.broadcast_to(sin(a) * r * sz, (n, k + 1))], -1); return grid(P, m, wu=True)
def spl(X, Y):
    """smooth curve through (X, Y); returns a function"""
    X, Y = A3(X, float), A3(Y, float); d = np.diff(Y) / np.diff(X); t = np.r_[d[0], np.where(d[:-1] * d[1:] > 0, 2 * d[:-1] * d[1:] / (d[:-1] + d[1:] + 1e-12), 0), d[-1]]
    def f(x): x = np.asarray(x, float); i = np.clip(np.searchsorted(X, x) - 1, 0, len(X) - 2); h = X[i + 1] - X[i]; u = np.clip((x - X[i]) / h, 0, 1); return Y[i] * (1 + 2 * u) * (1 - u) ** 2 + t[i] * h * u * (1 - u) ** 2 + Y[i + 1] * u * u * (3 - 2 * u) + t[i + 1] * h * u * u * (u - 1)
    return f
def rr(w, h, r, n=4, c=(0, 0)):
    """rounded rectangle, counter-clockwise"""
    r = min(r, w * .499, h * .499); o = []
    for sx, sy, s in ((1, -1, -90), (1, 1, 0), (-1, 1, 90), (-1, -1, 180)): a = np.radians(s + np.linspace(0, 90, n + 1)); o.append(np.c_[c[0] + sx * (w / 2 - r) + r * cos(a), c[1] + sy * (h / 2 - r) + r * sin(a)])
    return np.concatenate(o)
def plate(poly, t, b=.004, m='metal'):
    """flat outline (x, y) with thickness t, lying on z=0"""
    return prism(poly, t, b, m).rot('x', -90).mv(0, 0, t / 2)
def rring(o, i, r, n=4, k=1):
    """rectangle o and rounded rectangle i inside it (x0, y0, x1, y1) as two outlines whose points belong together"""
    x0, y0, x1, y1 = o; a0, b0, a1, b1 = i; I, O = [], []; r = min(r, (a1 - a0) * .499, (b1 - b0) * .499)
    for q, (cx, cy, s, X, Y) in enumerate(((a1 - r, b0 + r, -90, x1, y0), (a1 - r, b1 - r, 0, x1, y1), (a0 + r, b1 - r, 90, x0, y1), (a0 + r, b0 + r, 180, x0, y0))):
        for j in range(n + 1): t = math.radians(s + 90 * j / n); p = (cx + r * cos(t), cy + r * sin(t)); I.append(p); first = j < n / 2; O.append((X, Y) if j * 2 == n else ((p[0], Y) if first == (q % 2 == 0) else (X, p[1])))
    I, O = A3(I), A3(O)
    if k > 1:
        def sub(P): N = np.roll(P, -1, 0); return np.concatenate([np.r_[P[a:a + 1], [P[a] + (N[a] - P[a]) * t / k for t in range(1, k)]] if a % (n + 1) == n else P[a:a + 1] for a in range(len(P))])
        I, O = sub(I), sub(O)
    return O, I
def sheetring(O, I, fn, t=.02, m='carpaint', m2=None, b=.004, rows=1, back=True, side=1):
    """skin between two outlines, mapped by fn(u, v) -> xyz, with a rolled edge round the hole and an inner face t deeper. side: +-1 picks the outer side"""
    L = [O + (I - O) * j / rows for j in range(rows + 1)]; e = 1e-3; dr = nz(I - O); L[-1] = I - dr * b
    def nn(q): return nz(np.cross(fn(q[:, 0] + e, q[:, 1]) - fn(q[:, 0] - e, q[:, 1]), fn(q[:, 0], q[:, 1] + e) - fn(q[:, 0], q[:, 1] - e))) * side
    R = [(q, 0.) for q in L] + [(I, b), (I, t - b)]; P = np.stack([fn(q[:, 0], q[:, 1]) - nn(q) * d for q, d in R]); uv = np.stack([np.r_[q, q[:1]] + [0, d] for q, d in R]); g = grid(P, m, uv, wv=True); g = agree(g, np.concatenate([nn(q) * (d == 0) for q, d in R])); o = [g]
    if back: L[-1] = I - dr * b; P = np.stack([fn(I[:, 0], I[:, 1]) - nn(I) * (t - b)] + [fn(q[:, 0], q[:, 1]) - nn(q) * t for q in L[::-1]]); h = grid(P, m2 or m, wv=True); o.append(agree(h, -np.concatenate([nn(q) for q in [I] + L[::-1]])))
    return join(o)
def skin(P, d=.02, b=.004, m='carpaint', out=(0, 0, 0), back=None, bt=.004):
    """body panel from a point grid: rounded edge and a flange that goes d inwards. `out` is a direction (or centre point function) that tells outside"""
    P = np.asarray(P, float); N = gnorm(P); o = np.asarray(out, float); s = np.sign((N * o).sum()) if np.any(o) else np.sign((N * (P - P.reshape(-1, 3).mean(0))).sum()); N = N * (s or 1); G0 = P, N
    def pad(Q, ax, ins):
        Q = np.moveaxis(Q, ax, 0); a, z = Q[0], Q[-1]
        if ins: L0, L1 = np.linalg.norm(Q[1] - a, axis=-1, keepdims=True), np.linalg.norm(Q[-2] - z, axis=-1, keepdims=True); i0, i1 = a + (Q[1] - a) * np.minimum(b / np.maximum(L0, 1e-9), .3), z + (Q[-2] - z) * np.minimum(b / np.maximum(L1, 1e-9), .3)
        else: i0, i1 = a, z
        return np.moveaxis(np.concatenate([a[None], a[None], i0[None], Q[1:-1], i1[None], z[None], z[None]]), 0, ax)
    for ax in (0, 1): P, N = pad(P, ax, True), pad(N, ax, False)
    f = lambda n: np.r_[d, b, np.zeros(n - 4), b, d]; Z = np.maximum(f(P.shape[0])[:, None], f(P.shape[1])[None]); Q = P - N * Z[..., None]; g = agree(grid(Q, m), N * (Z == 0)[..., None])
    if back: g = g + agree(grid(G0[0] - G0[1] * bt, back), -G0[1])
    return g
def slab(P, t, m='cloth', m2=None, uv=None, uv2=None, edge=True):
    """closed sheet of thickness t round the point grid P"""
    P = np.asarray(P, float); N = gnorm(P); a = agree(grid(P + N * t / 2, m, uv), N); c = agree(grid(P - N * t / 2, m2 or m, uv if uv2 is None else uv2), -N); o = [a, c]
    if edge:
        n, k = P.shape[:2]; ix = A3([(i, 0) for i in range(n)] + [(n - 1, j) for j in range(1, k)] + [(i, k - 1) for i in range(n - 2, -1, -1)] + [(0, j) for j in range(k - 2, 0, -1)]); E, M = P[ix[:, 0], ix[:, 1]], N[ix[:, 0], ix[:, 1]]
        C = nz(np.cross(np.roll(E, -1, 0) - np.roll(E, 1, 0), M)); C = C * (np.sign((C * (E - P.reshape(-1, 3).mean(0))).sum()) or 1); o.append(agree(grid(np.stack([E + M * t / 2, E - M * t / 2]), m, wv=True), np.concatenate([C, C])))
    return join(o)
def cutslab(P, t, m, keep):
    """slab with a hole: keep(centres) -> bool. The broken edge is closed, so that the sheet shows its thickness"""
    P = np.asarray(P, float); N = gnorm(P); a = agree(grid(P + N * t / 2, m), N); c = agree(grid(P - N * t / 2, m), -N); n = len(a.v); ctr = lambda p: p.v[np.where(p.f < 0, p.f[:, [2]], p.f)].mean(1); o = []
    ka, kc = keep(ctr(a)), keep(ctr(a)); mp = lambda p, k: p.cp(f=p.f[k], uv=p.uv[k], m=p.m[k])
    a, c = mp(a, ka), mp(c, kc); F = a.f; E = np.concatenate([F[:, [0, 1]], F[:, [1, 2]], F[:, [2, 3]], F[:, [3, 0]]]); ky = np.sort(E, 1) @ [n, 1]; u, iv, ct = np.unique(ky, return_inverse=True, return_counts=True); B = E[ct[iv.ravel()] == 1]; V = np.r_[a.v, c.v]; Q = np.stack([B[:, 1], B[:, 0], B[:, 0] + n, B[:, 1] + n], 1)
    return a + c + Part(V, Q, None, mid(m))
def cuv(name, s, t):
    """uv in the word sheet: s to the right, t from the top, both 0..1 inside the cell"""
    u, v, w, h = CELLS[name]; return np.stack([u + np.asarray(s) * w, 1 - (v + np.asarray(t) * h)], -1)
def decal(name, w, h, n=1, bow=0., m='signs', crop=(0, 0, 1, 1)):
    """printed face w x h, centred, looking to -y. bow: middle comes forward"""
    x = np.linspace(-1, 1, n + 1); P = np.stack([np.stack([x * w / 2, -bow * (1 - x * x), np.full(n + 1, z)], 1) for z in (h / 2, -h / 2)], 1); s, t = np.meshgrid((x + 1) / 2, (0., 1.), indexing='ij'); g = grid(P, m, cuv(name, crop[0] + s * (crop[2] - crop[0]), crop[1] + t * (crop[3] - crop[1]))); return agree(g, np.broadcast_to((0, -1., 0), P.shape))
def signboard(st, name, w, h, t=.03, m='teak', edge=.03, tc=(1, 1, 1), two=False, legs=0):
    """framed board, centred, front to -y"""
    e = edge * th(st); o = [bx(st, w, t, h, .004, m).tint(tc), decal(name, w - 2 * e * .6, h - 2 * e * .6).mv(0, -t / 2 - .002, 0)]; o.append(decal(name, w - 2 * e * .6, h - 2 * e * .6).rot('z', 180).mv(0, t / 2 + .002, 0)) if two else 0
    for s in (-1, 1): o += [bx(st, w + e, t + .018, e, .005, m).tint(tc).mv(0, 0, s * h / 2), bx(st, e, t + .022, h + e, .005, m).tint(tc).mv(s * w / 2, 0, 0)]
    return join(o)
def blade(L, w, bend=.3, m='bananaleaf', n=6, fold=.25, tip=.0, t=.0012, base=.25, wave=0., seed=0):
    """leaf along +x from the origin, rising and bending down; two sides"""
    s = np.linspace(0, 1, n + 1); hw = w / 2 * np.clip(sin(pi * np.clip(s, 0, 1) ** .8) ** .7, .02, 1); hw[0] = w / 2 * base; hw[-1] = w / 2 * max(tip, .02); a = np.cumsum(np.r_[0, np.full(n, -bend / n)]) * 2; x, z = np.r_[0, np.cumsum(cos(a[1:]) * L / n)], np.r_[0, np.cumsum(sin(a[1:]) * L / n)]; g = RG(seed); wv = wave * w * sin(s * 11 + g.random() * 6)
    P = np.stack([np.stack([x, k * hw, z + abs(k) * hw * fold + wv * k * abs(k)], 1) for k in (-1, 0, 1)], 1); uv = np.stack([np.broadcast_to((s * L)[:, None], (n + 1, 3)), np.stack([k * hw for k in (-1, 0, 1)], 1)], -1); a = grid(P, m, uv); a = a if normals(a)[:, 2].sum() > 0 else a.flip(); return a + a.mv(0, 0, -t).flip()
def heads(st, P, N, r, kind=1, tint=None, seed=0, n=10, dome=.45, jit=.25, fresh=False):
    """flower heads on points P looking along N: domes with the petal sheet. kind 0 rose 1 marigold 2 chrysanthemum 3 orchid"""
    P, N = A3(P, float).reshape(-1, 3), np.broadcast_to(A3(N, float), (len(np.reshape(P, (-1, 3))), 3)); g = RG(seed + 77); n = max(5, st.n(n, 5)); a = 2 * pi * np.arange(n) / n; R = A3((.02, .55, 1.)) if st.lod < 2 else A3((.02, 1.)); Q = np.stack([np.stack([cos(a) * q, sin(a) * q, np.full(n, dome * (1 - q ** 2.2))], 1) for q in R], 1); u0, v0 = kind % 2 * .5, 1 - kind // 2 * .5 - .5; uv = np.stack([u0 + .25 + Q[..., 0] * .244, v0 + .25 + Q[..., 1] * .244], -1); uv = np.concatenate([uv, uv[:1]]); d = grid(Q, 'bloom', uv, wu=True); d = d if normals(d)[:, 2].sum() > 0 else d.flip()
    r = np.broadcast_to(r, (len(P),)); M = np.stack([frame(q + g.normal(size=3) * jit) @ rotm('z', g.random() * 360) for q in N]) if len(P) else np.zeros((0, 3, 3)); t = None if tint is None else np.broadcast_to(tint, (len(P), 3)) * (1 + (g.random((len(P), 1)) - .5) * .28); t = t if st.k != 'H' or fresh else (1 if t is None else t) * np.tile(A3([.34, .29, .24]), (len(P), 1)); s = r * (1 + (g.random(len(P)) - .5) * .25); return arr(d, M, P, np.stack([s] * 3, 1), t)
def garland(st, path, r=.022, c='#f0a020', c2=None, seed=0, sp=1.35):
    """string of marigolds"""
    P = resample(path, max(2, int(np.linalg.norm(np.diff(A3(path, float), axis=0), axis=1).sum() / (r * sp) / (1, 1.6, 3)[st.lod]))); T = nz(np.gradient(P, axis=0)); g = RG(seed); b = ball(st, 1., 'bloom', 7, .8, 3); uv = np.stack([.75 + b.v[:, 0] * .24, .75 + b.v[:, 1] * .24], 1); b = b.cp(uv=uv[np.where(b.f < 0, 0, b.f)]); M = np.stack([frame(t) for t in T]); C = np.tile(hexc(c) if isinstance(c, str) else c, (len(P), 1)) * (1 + (g.random((len(P), 1)) - .5) * .3)
    if c2 is not None: k = np.arange(len(P)) % 7 == 0; C[k] = hexc(c2) if isinstance(c2, str) else c2
    return arr(b, M, P, np.full((len(P), 3), r * (1.0, 1.25, 2.2)[st.lod]), C)
def tuft(st, r=.3, n=40, h=.28, seed=0, c=(1, 1, 1)):
    """dry grass and weeds round a foot: horror only"""
    if st.k != 'H': return Part()
    g = RG(seed + 5); n = n // (1, 2, 5)[st.lod]; l = blade(1., .09, .55, n=3, fold=.1, t=.004); cl = g.random(4) * 360; a = cl[np.arange(n) % 4 * (g.random(n) < .85)] + g.normal(size=n) * 24; q = r * (.80 + .32 * g.random(n)); R = rots('z', a + g.normal(size=n) * 50) @ rots('y', -50 - g.random(n) * 35); s = h * (.4 + .8 * g.random(n)) * np.exp(-((a - cl[np.arange(n) % 4]) / 45) ** 2).clip(.35, 1); return arr(l, R, np.c_[cos(np.radians(a)) * q, sin(np.radians(a)) * q, 0 * a], np.stack([s, s * 1.2, s], 1), (A3([[.75, .72, .5]]) * (.6 + .7 * g.random((n, 1)))) * c)
def ivy(st, path, seed=0, r=.006, den=60, L=.075, wob=.03, c=(.75, .85, .5), spread=.07):
    """creeper along a path: horror only"""
    if st.k != 'H': return Part()
    g = RG(seed + 9); P = resample(catmull(path, 4), max(4, 40 >> st.lod)); P = P + np.stack([vnoise(P, 6, seed + k, 2) for k in range(3)], 1) * wob; low_ = float(np.min(np.asarray(path, float)[:, 2])) > -1e-6; P[:, 2] = np.maximum(P[:, 2], r + .001) if low_ else P[:, 2]; ln = np.linalg.norm(np.diff(P, axis=0), axis=1).sum(); n0 = ln * den; n = max(1, int(min(n0, 90 + (n0 - 90) * .30 if n0 > 90 else n0)) // (1, 2, 5)[st.lod]); L = L * min(1.45, (n0 / max(n * (1, 2, 5)[st.lod], 1)) ** .5); i = g.integers(1, len(P) - 1, n); l = blade(1., .95, .7, n=3, fold=.22, t=.006, base=.6); a = g.random(n) * 360; R = rots('z', a) @ rots('y', g.random(n) * 80 - 10) @ rots('x', g.normal(size=n) * 25); s = L * (.45 + 1.0 * g.random(n) ** 1.5); off = np.stack([cos(np.radians(a)), sin(np.radians(a)), g.normal(size=n) * .6], 1) * (g.random((n, 1)) * spread) * np.where(np.arange(n) % 3 == 0, 1., .28)[:, None]      # leaves without a twig sit on the stem
    side = [wire(rd(np.stack([P[j], P[j] + off[k] * .5 + [0, 0, .01], P[j] + off[k]]), .02, 2), r * .35, 3, 'bark', cap=False) for k, j in enumerate(i) if k % 3 == 0 and not st.lod]
    p = join([wire(P, np.linspace(r, r * .4, len(P)), st.n(6, 3), 'bark'), arr(l, R, P[i] + off, np.stack([s] * 3, 1), A3([c]) * (.5 + .8 * g.random((n, 1))) * (1 + (g.random((n, 3)) - .5) * .2))] + side); z = p.v[:, 2]; return p.cp(v=np.c_[p.v[:, :2], np.where(z > .002, z, .002 + .03 * (z - .002)).clip(0)]) if low_ else p      # nothing grows below the ground and lifts the prop
def ivy2(st, path, seed=0, r=.006, den=60, L=.075, wob=.03, c=(.75, .85, .5), spread=.07):
    """`ivy` for the models of the city set (horror only): small leaf cards near the camera, the folded leaves of `ivy` far away"""
    if st.k != 'H': return Part()
    return _ivycards(st, path, seed, r, den, L, wob, c, spread) if st.lod < 2 else ivy(st, path, seed, r, den, L, wob, c, spread)
def _ivycards(st, path, seed, r, den, L, wob, c, spread):
    """close version of `ivy`: a woody runner in a sleeve of small overlapping leaf cards (sheet sprayclimb), full near the root, thin at the tip, with single shoots that let go and hang"""
    from .a_city import _hangcards
    g = RG(seed + 9); P = catmull(A3(path, float), 6); ln = np.linalg.norm(np.diff(P, axis=0), axis=1).sum(); P = resample(P, max(6, int(ln / .09) if ln > 1 else 14) >> st.lod); P = P + np.stack([vnoise(P, 6, seed + k, 2) for k in range(3)], 1) * wob; low = float(A3(path, float)[:, 2].min()) > -1e-6; P[:, 2] = np.maximum(P[:, 2], r + .001) if low else P[:, 2]
    q = float(np.clip(L * 2.5, .070, .21)); n = max(4, int(ln / q * 3.4 * min(1.25, den / 55)) >> st.lod); t = np.sort(g.random(n) ** 1.25); I = t * (len(P) - 1); i0 = np.minimum(I.astype(int), len(P) - 2); f = (I - i0)[:, None]; C = P[i0] * (1 - f) + P[i0 + 1] * f; a = g.random(n) * 360; k = np.radians(a); out = np.stack([sin(k), -cos(k), 0 * k], 1); W = q * (1.20 - .60 * t) * (.70 + .55 * g.random(n)); far = np.where(g.random(n) < .22, 1., .30)[:, None]; C = C + out * (spread * .5 * far * g.random((n, 1)) + r) + np.c_[np.zeros((n, 2)), W * .5]; sh = A3([.25, .235, .235]) * (.62 + .60 * g.random((n, 1))) * (1 + (g.random((n, 3)) - .5) * .12)
    o = [wire(P, np.linspace(r, r * .35, len(P)), 6 if not st.lod else 4, 'bark').tint((.55, .52, .45)), _hangcards(C, W, W, g.integers(0, 4, n), a, .22 * W, g, sh, *((2, 2) if not st.lod else (1, 1)), 'cliS', g.normal(size=n) * 14 - 10)]
    m = int(ln / .55) >> st.lod
    if m: j = g.integers(1, len(P) - 1, m); b = g.random(m) * 360; w_ = q * (.55 + .4 * g.random(m)); o.append(_hangcards(P[j] + np.stack([sin(np.radians(b)), -cos(np.radians(b)), 0 * b], 1) * (spread * .35 + r), w_, w_ * (2.2 + 1.6 * g.random(m)), g.integers(0, 4, m), b, .10 * w_, g, sh[:m] if m <= n else np.repeat(sh[:1], m, 0), 1, 3, 'cliC'))
    p = join(o); z = p.v[:, 2]; return p.cp(v=np.c_[p.v[:, :2], np.where(z > .002, z, .002 + .03 * (z - .002)).clip(0)]) if low else p
def rust(st, p, seed=0, amt=1.):
    """uneven staining in the tint"""
    q = vnoise(p.v, 1.8, seed, 3); k = st.pick(.07, .34, .03) * amt; return p.tint(lambda v: np.clip(1 - k * (q[:, None] * 1.4 + .35) * A3([[.8, 1., 1.15]]), .3, 1.15))
def dent(st, p, a=.01, f=1.2, seed=0):
    if st.k != 'H' or not a: return p
    return p.cp(v=p.v + np.stack([vnoise(p.v, f, seed + k, 2) for k in range(3)], 1) * a)
def toon_(p, q=(1.10, .93, .06), drop=True):
    """squat, barrel-shaped version of a prop for the stylish set: wider, lower, fuller in the middle"""
    lo, hi = p.bb(); h = max(hi[2] - lo[2], .01); t = np.clip((p.v[:, 2] - lo[2]) / h, 0, 1); k = q[0] * (1 + q[2] * (4 * t * (1 - t) - .5)); c = (lo + hi) / 2; return p.cp(v=np.stack([c[0] + (p.v[:, 0] - c[0]) * k, c[1] + (p.v[:, 1] - c[1]) * k, lo[2] + (p.v[:, 2] - lo[2]) * q[1] if drop else p.v[:, 2] * q[1]], 1))
def fin(st, p, seed=1, bend=.0, tilt=(0, 0), f=1.1, amt=1., drop=True, mid_=False, dust=1., toon=(1.10, .93, .06), lean=1.7):
    """last step of every prop: clean, damage for horror, uneven colour, dust near the ground, foot on z=0"""
    p = weld(p, 1e-9); p0 = p; p = dent(st, p, bend * 1.4, f, seed)
    if st.k == 'H' and drop and len(p.v) and len(p.v) == len(p0.v): z = p0.v[:, 2] - p0.v[:, 2].min(); w = np.clip(z / .35, 0, 1); p = p.cp(v=np.c_[p.v[:, :2], p0.v[:, 2] + (p.v[:, 2] - p0.v[:, 2]) * w * w * (3 - 2 * w)])      # dents fade out near the ground: every foot stays down
    p = toon_(p, toon, drop) if st.k == 'S' and toon else p
    if st.k == 'H' and any(tilt):
        if lean: z = p.v[:, 2] - p.v[:, 2].min() if drop else p.v[:, 2]; a, b = [math.tan(math.radians(q * lean * (1 if abs(q) < 6 else .7))) for q in tilt]; p = p.cp(v=np.c_[p.v[:, 0] + b * z, p.v[:, 1] - a * z, p.v[:, 2]])      # racked over, feet stay down
        else: p = p.rot('x', tilt[0]).rot('y', tilt[1])
    lo, hi = p.bb(); h = max(hi[2] - lo[2], .05); p = p.mv(-(lo[0] + hi[0]) / 2 if mid_ else 0, -(lo[1] + hi[1]) / 2 if mid_ else 0, -lo[2] if drop else 0); z = (p.v[:, 2:] - p.v[:, 2].min()); p = rust(st, p, seed, amt)
    if st.k == 'S': t = np.clip(z / h, 0, 1); return p.tint(A3([[.88, .84, .98]]) * (1 - t) + A3([[1.02, 1., .99]]) * t)
    k = np.exp(-z / min(.35, h * .4)) * st.pick(.20, .42, 0) * dust; return p.tint(1 - k * A3([[.75, .9, 1.1]]))
def lampbulb(st, r=.03, on=True, m='glow'): return turn(st, [(.012, .055), (.014, .02), (r, -.01), (r * .8, -.035), (.002, -.05)][::-1], 10, m if on else 'ceramic', 0)
def bolt(st, r=.012, h=.01): return Part() if st.lod else loft([(r, 0), (r, h * .8), (r * .8, h)], 'poly6', m='steel', r=0)
def both(p): return p + p.sc(-1, 1, 1)
def soft(st, sx, sy, sz, r=.02, R=None, m='rubber', base=False, n=3, k=3):
    """cushion-like box: vertical corners R, top and bottom edges r"""
    r = min(r, sz * .49); R = max(R if R is not None else r * 1.4, r * 1.02); R = min(R, min(sx, sy) * .49); n, k = (n, n >> 1, 1)[st.lod] or 1, (k, 1, 1)[st.lod]; a = np.linspace(0, pi / 2, k + 1); row = [(r * (1 - sin(t)), -sz / 2 + r * (1 - cos(t))) for t in a] + [(r * (1 - cos(t)), sz / 2 - r * (1 - sin(t))) for t in a]; S = np.stack([np.c_[rr(sx - 2 * i, sy - 2 * i, max(R - i, .0005), n), np.full(4 * (n + 1), z)] for i, z in row]); g = orient(grid(S, m, wv=True)); p = g + agree(ngon(S[0], m), (0, 0, -1)) + agree(ngon(S[-1], m), (0, 0, 1)); return boxuv(p.mv(0, 0, sz / 2) if base else p)
def pillow(O, d, m='lens', rings=3, p=2.):
    """bulging face over the outline O (x, z), looking to -y"""
    O = A3(O, float); c = O.mean(0); s = np.linspace(.03, 1, rings + 1); P = np.stack([np.c_[c[0] + (O[:, 0] - c[0]) * q, np.full(len(O), -d * (1 - q ** p)), c[1] + (O[:, 1] - c[1]) * q] for q in s]); g = grid(P, m, np.stack([np.r_[r[:, [0, 2]], r[:1, [0, 2]]] for r in P]), wv=True); return agree(g, np.broadcast_to((0, -1., 0), P.shape))
def lampface(st, w, h, r=.02, c=(1, 1, 1), bez='steel', d=.012, dep=.02, rim=.010, bc=(1, 1, 1), m='lens', n=3):
    """lamp: bezel ring and bulging lens, centred, looking to -y, back at y=0"""
    O, I = rr(w, h, r, n), rr(w - 2 * rim, h - 2 * rim, max(r - rim, .003), n); k = len(O); R = [(O, 0), (O, -dep + .003), (O * .5 + I * .5, -dep - .004), (I, -dep), (I, -dep + .010)]; P = np.stack([np.c_[o[:, 0], np.full(k, y), o[:, 1]] for o, y in R]); g = grid(P, bez, wv=True); N = np.stack([np.c_[o[:, 0] * (i in (0, 1)), np.full(k, -1. * (i in (2, 3))), o[:, 1] * (i in (0, 1))] for i, (o, y) in enumerate(R)]); return agree(g, N).tint(bc) + pillow(I, d, m, 1 if st.lod else 3).tint(c).mv(0, -dep + .008, 0)
def basket(st, r, h, seed=0, m='weave', flare=.82, hoop=True, lid=False):
    """woven basket: tapered wall with inside, twisted rim and foot ring"""
    t = .008 * th(st, 1.6); f = flare; o = [lathe([(.002, .006), (r * f * .95, .006), (r * f, 0), (r * f * 1.01, .012), (r * (f + .72 * (1 - f)), h * .45), (r, h), (r - t, h), (r * (f + .72 * (1 - f)) - t, h * .45), (r * f - t, .02), (.002, .02)], max(9, st.n(26)), m, 0, False)]
    if hoop: o += [ringt(st, r - t * .3, t * .95, 'bamboo', 26, 6).mv(0, 0, h), ringt(st, r * f + t * .2, t * .7, 'bamboo', 26, 6).mv(0, 0, .012), ringt(st, r * (f + .72 * (1 - f)) + t * .1, t * .5, 'bamboo', 26, 5).mv(0, 0, h * .45)]
    return fine(join(o), dict(weave=1.8 if r > .16 else 2.6))
def khomlamp(st, r=.11, h=.22, on=True, c=(1.3, .95, .6), n=6):
    """small paper lantern on a bamboo frame, centred"""
    a = np.arange(n) * 2 * pi / n; o = [loft([(r * .55, -h / 2), (r, -h * .22), (r, h * .22), (r * .55, h / 2)], f'poly{n}', m='paper', r=0, cap=False).tint(c), cyl(r * .42, r * .42, h * .7, 9, 0, 'glow' if on else 'paper').mv(0, 0, -h * .35)]
    for i in range(n): b = a[i] + 0.; P = A3([(cos(b) * q / cos(pi / n), sin(b) * q / cos(pi / n), z) for q, z in ((r * .55, -h / 2), (r, -h * .22), (r, h * .22), (r * .55, h / 2))]); o.append(wire(P, .004 * th(st, 1.8), 4, 'bamboo'))
    o += [cyl(r * .5, r * .5, .008, 9, .001, 'bamboo').mv(0, 0, h / 2), cyl(r * .5, r * .5, .008, 9, .001, 'bamboo').mv(0, 0, -h / 2 - .008)]; return join(o)
def hull(st, S, n=20, m='carpaint', ends=(True, True), up=(0, 0, 1)):
    """body from cross sections along y: rows (y, z, half width, half height, exponent[, x])"""
    S = A3([list(s) + [0.] * (6 - len(s)) for s in S], float); k = max(4, len(S) * (3 if not st.lod else 1)); t = np.linspace(0, len(S) - 1, k + 1); I = [np.interp(t, np.arange(len(S)), S[:, 0])] + [spl(np.arange(len(S)), S[:, j])(t) for j in range(1, 6)]; n = st.n(n, 8); a = 2 * pi * (np.arange(n) + .5) / n; e = 2 / I[4][:, None]; c, s = cos(a)[None], sin(a)[None]; P = np.stack([I[5][:, None] + I[2][:, None] * np.sign(c) * np.abs(c) ** e, np.broadcast_to(I[0][:, None], (k + 1, n)), I[1][:, None] + I[3][:, None] * np.sign(s) * np.abs(s) ** e], -1); g = orient(grid(P, m, wv=True))
    for j, d, on in ((0, -1, ends[0]), (-1, 1, ends[1])):
        if on: q = ngon(P[j], m); g = g + agree(q, (0, d, 0))
    return g
# ------------------------------------------------------------------ wheels, pots, umbrella, bamboo
def squash(p, R, f, k=1.25):
    """flat tyre: the lowest f metres are pressed out sideways (axis along x, centre at origin)"""
    v = p.v.copy(); d = np.clip(-(v[:, 2] + R - f) / f, 0, 1); v[:, 0] *= 1 + (k - 1) * d ** .5; v[:, 2] = np.maximum(v[:, 2], -R + f); return p.cp(v=v)
def tyre(st, R, W, Rr, n=40, flat=0., grooves=True):
    """axis along x"""
    s = [(Rr, -.36), (Rr * 1.03, -.43), (Rr + (R - Rr) * .30, -.50), (Rr + (R - Rr) * .62, -.515), (R - (R - Rr) * .14, -.47), (R - (R - Rr) * .035, -.41)]; t = [(R - (R - Rr) * .035, -.41), (R, -.36)]; q = R - (R - Rr) * .12
    if grooves and not st.lod:
        for a in (-.18, 0., .18): t += [(R, a - .045), (q, a - .03), (q, a + .03), (R, a + .045)]
    t += [(R, .36), (R - (R - Rr) * .035, .41)]; f = lambda L: [(r, z * W) for r, z in L]; n = st.n(n); mk = lambda L, m: lathe(f(L), max(9, n), m, 0, False); p = mk(s, 'rubber') + mk(t, 'tyre') + mk([(r, -z) for r, z in s[::-1]], 'rubber'); p = p.rot('y', 90); return squash(p, R, flat) if flat and st.k == 'H' else p
def rim(st, Rr, W, holes=8, c=(1, 1, 1), cap='steel', capc=(1, 1, 1), n=40, nuts=5, m='carpaint'):
    """pressed steel wheel, outer face to +x"""
    n = max(9, st.n(n)); o = []; Z = spl([0, Rr * .20, Rr * .40, Rr * .52, Rr * .72, Rr * .84, Rr * .90], [W * .30, W * .30, W * .29, W * .24, W * .14, W * .13, W * .20])
    o.append(lathe([(Rr * .90, W * .20), (Rr * .93, W * .34), (Rr * .97, W * .37), (Rr * 1.045, W * .41), (Rr * 1.05, W * .40), (Rr * 1.0, W * .34), (Rr, -W * .34), (Rr * 1.05, -W * .40), (Rr * .96, -W * .38), (Rr * .90, -W * .30), (Rr * .88, W * .10)], n, m, 0, False).tint(c))
    if holes is None: pass
    elif st.lod or not holes: q = np.linspace(.01, .90, 7) * Rr; o.append(lathe([(r, float(Z(r))) for r in q[::-1]], n, m, 0, False).tint(c))
    else:
        r0, r1 = Rr * .58, Rr * .90; rm = (r0 + r1) / 2; a = 2 * pi / holes; O, I = rring((0, r0, a * rm, r1), (a * rm * .20, r0 + Rr * .075, a * rm * .80, r1 - Rr * .075), Rr * .07, 4, 2); f = lambda u, v: np.stack([v * cos(u / rm), v * sin(u / rm), Z(v)], -1); s = sheetring(O, I, f, .012, m, None, .004, 1, False, side=1); s = s if normals(s)[:, 2].sum() > 0 else s.flip(); o.append(arr(s, rots('z', np.arange(holes) * 360 / holes), np.zeros((holes, 3))).tint(c)); o.append(lathe([(r, float(Z(r))) for r in np.linspace(.58, .02, 6) * Rr], n, m, 0, False).tint(c)); o.append(lathe([(Rr * .91, -W * .02), (Rr * .3, W * .02)], n, 'rubber', 0, False).tint((.5, .5, .5)))
    if cap: h = W * .30; o.append(lathe([(Rr * .30, h - .004), (Rr * .30, h + .010), (Rr * .24, h + .024), (Rr * .12, h + .032), (.002, h + .034)], max(9, n // 2), cap, .003, False).tint(capc))
    if nuts and not st.lod: a = np.arange(nuts) * 2 * pi / nuts; o.append(arr(loft([(.010, 0), (.010, .012), (.007, .016)], 'poly6', m='steel', r=0), None, np.c_[cos(a) * Rr * .41, sin(a) * Rr * .41, np.full(nuts, W * .285)]))
    return join(o).rot('y', 90)
def wheel(st, R=.335, W=.19, Rr=None, holes=8, c=(1, 1, 1), flat=0., seed=0, **k): Rr = Rr or R * .60; a = RG(seed).random() * 360; return tyre(st, R, W, Rr) + rim(st, Rr, W, holes, c, **k).rot('x', a) if not (flat and st.k == 'H') else (tyre(st, R, W, Rr, flat=flat) + rim(st, Rr, W, holes, c, **k).rot('x', a)).mv(0, 0, -flat)
def spokewheel(st, R, r, hub=.02, hw=.06, n=36, rimm='steel', tc=(1, 1, 1), flat=0., tw=1., rc=(1, 1, 1), cross=True):
    """cycle wheel, axis x: tyre, rim, crossed wire spokes, hub"""
    s = st.pick(1, 1, 1.7); tr = wire(np.stack([0 * (a := 2 * pi * np.arange(st.n(44, 12)) / st.n(44, 12)), cos(a) * (R - r * s), sin(a) * (R - r * s)], 1), r * s, st.n(10, 5), 'rubber', closed=True).tint(tc); k = R - r * 2.05 * s; o = [tr, lathe([(k, -r * .95), (k + r * .35, -r * .9), (k + r * .35, r * .9), (k, r * .95), (k - r * .8, r * .35), (k - r * .8, -r * .35), (k, -r * .95)], max(9, st.n(44)), rimm, 0, False).rot('y', 90).tint(rc), lathe([(.002, -hw * .7), (hub * .5, -hw * .68), (hub * .5, -hw * .5), (hub, -hw * .48), (hub, -hw * .38), (hub * .6, -hw * .34), (hub * .6, hw * .34), (hub, hw * .38), (hub, hw * .48), (hub * .5, hw * .5), (hub * .5, hw * .68), (.002, hw * .7)], max(9, st.n(14)), 'steel', 0, False).rot('y', 90)]; n = st.pick(n, n, n // 2) // (1, 2, 3)[st.lod]; g = RG(3)
    for i in range(n):
        if st.k == 'H' and g.random() < .22: continue
        a = 2 * pi * i / n; b = a + (1 if (i // 2) % 2 else -1) * (.95 if cross else 0.); z = hw * .42 * (1 if i % 2 else -1); o.append(wire([(z, cos(b) * hub, sin(b) * hub), (0, cos(a) * (k - r * .5), sin(a) * (k - r * .5))], .0011 * s * tw, 3, 'steel', cap=False))
    p = join(o); return squash(p, R, flat, 1.8).mv(0, 0, -flat) if flat and st.k == 'H' else p
def prism_x(poly, d, b, m): return prism(poly, d, b, m).rot('z', 90)            # outline (y, z) extruded along x
def pot_(st, r, h, m='steel', lid=True, handles=True):
    t = .004; o = [lathe([(.002, 0), (r * .95, 0), (r, r * .06), (r, h - .008), (r + .012, h - .004), (r + .012, h + .002), (r - t, h + .001), (r - t, h * .5), (.002, h * .5)], max(9, st.n(24)), m, 0, False)]
    if lid: o.append(lathe([(r + .010, h + .003), (r + .012, h + .010), (r * .9, h + .022), (r * .3, h + .038), (.002, h + .040)], max(9, st.n(24)), m, 0, False)); o.append(lathe([(.008, h + .036), (.010, h + .052), (.022, h + .058), (.02, h + .068), (.002, h + .070)], 9, 'plastic', 0, False).tint((.15, .15, .15)))
    if handles: o += [pipe(st, [(s * r, -.04, h * .72), (s * (r + .045), -.04, h * .74), (s * (r + .045), .04, h * .74), (s * r, .04, h * .72)], .005 * th(st), .02, m, 7) for s in (-1, 1)]
    return join(o)
def bowlstack(st, r=.075, n=5, c=(1, 1, 1), seed=0, h=.05, m='ceramic'):
    b = bowl(st, r, h, m, 18); g = RG(seed); return join([b.rot('z', g.random() * 360).mv(g.normal() * .002, g.normal() * .002, i * h * .34).tint(c) for i in range(n)])
def bowl(st, r=.08, h=.06, m='ceramic', n=28, t=.004, foot=.45): return lathe([(.002, .004), (r * foot * .85, .004), (r * foot * .9, 0), (r * foot, 0), (r * foot, h * .12), (r * .74, h * .30), (r * .93, h * .62), (r, h - t * .5), (r - t * .4, h), (r - t * 1.1, h - t * .6), (r * .90, h * .62), (r * .70, h * .33), (r * foot * .8, h * .17), (.002, h * .15)], max(9, st.n(n)), m, 0, False)
def canopy(st, R, z, n=8, drop=.30, cols=((1, 1, 1),), m='cloth', val=.12, sag=.03, pole=.02, ribs=True, hole=None, seed=0, sub=4):
    """market umbrella: n panels between ribs, scalloped edge, frame and struts; the pole foot is at z=0"""
    sub = max(1, sub >> st.lod); a = 2 * pi * np.arange(n * sub) / (n * sub); f = (np.arange(n * sub) % sub) / sub; low = 4 * f * (1 - f); q = np.array([.03, .25, .5, .75, 1.]) if not st.lod else np.array([.03, .5, 1.]); r_ = cos(pi / n) / cos((f - .5) * 2 * pi / n) * 1.0
    P = np.stack([np.stack([R * t * r_ * cos(a), R * t * r_ * sin(a), z + drop * (1 - t ** 1.55) - sag * low * t * t * R], 1) for t in q], 1); E = P[:, -1:]; vl = E + [0, 0, -1] * (np.array([.55 + .45 * low])[0][:, None, None] * val) if val else E; Q = np.concatenate([P, vl], 1) if val else P; o = []; g = RG(seed)
    for i in range(n):
        ix = (i * sub + np.arange(sub + 1)) % (n * sub); S = Q[ix]
        if hole and i in hole: continue
        o.append(slab(S, .003 * th(st, 2.5), m).tint(cols[i % len(cols)]))
    o += [cyl(pole, pole * .92, z + drop + .02, 14, .003, 'steel' if m != 'bamboo' else 'bamboo', True), lathe([(.03, z + drop - .01), (.035, z + drop + .01), (.012, z + drop + .05), (.002, z + drop + .07)], 9, 'steel', 0, False), cyl(pole * 1.9, pole * 1.9, .06, 14, .006, 'steel').mv(0, 0, z - drop * .2)]
    if ribs:
        for i in range(n): b = 2 * pi * i / n; c_, s_ = cos(b), sin(b); L = A3([(R * t * c_, R * t * s_, z + drop * (1 - t ** 1.55) - .012) for t in (.03, .35, .7, .99)]); o += [wire(L, .006 * th(st, 1.8), st.n(5, 3), 'steel'), rod(st, (pole * 1.8 * c_, pole * 1.8 * s_, z - drop * .2 + .03), L[1] * .5 + L[2] * .5 - [0, 0, .003], .004 * th(st, 1.8), 'steel', 5)]
    return join(o)
def T_(P, i): return nz(P[min(i + 1, len(P) - 1)] - P[max(i - 1, 0)])
def bamboo(st, a, b, r, bow=0., n=9, seed=0, node=.34, m='bamboo', cut=True):
    """culm with its joints from a to b, bent by bow (vector)"""
    a, b = A3(a, float), A3(b, float); L = np.linalg.norm(b - a); g = RG(seed); k = max(2, int(L / node)); z = [0.]; rr_ = [1.]; e = .012 / L
    if not st.lod:
        for i in range(1, k): t = (i + (g.random() - .5) * .3) / k; z += [t - 2.2 * e, t - .6 * e, t, t + .6 * e, t + 2.2 * e]; rr_ += [.98, 1.09, 1.02, 1.09, .98]
    else: z += list(np.linspace(0, 1, 4)[1:-1]); rr_ += [1.] * 2
    z, rr_ = A3(z + [1.]), A3(rr_ + [.96]); P = a + (b - a) * z[:, None] + np.asarray(bow) * (4 * z * (1 - z))[:, None]; d = nz(b - a); c = Part()
    if cut and not st.lod: c = join([ringt(st, r * .80, r * .22, m, 12, 4).T(M4(frame(d), q)).tint((1.15, 1.1, .95)) + cyl(r * .72, r * .72, .004, 9, 0, m).tint((.30, .26, .2)).T(M4(frame(d), q - d * .004 * s)) for q, s in ((P[0], -1), (P[-1], 1))])
    w = wire(P, rr_ * r, st.n(n, 5), m, cap=st.lod > 0); return w + c
def lash(st, p, d, r, w=.04, n=3, m='weave', c=(.8, .7, .5)):
    """rope turns round an axis d at p"""
    return join([ringt(st, r + .005, .007 * th(st), m, 14, 4).T(M4(frame(d), A3(p) + nz(A3(d, float)) * (i - (n - 1) / 2) * w / n)) for i in range(n)]).tint(c) if not st.lod else Part()
# ------------------------------------------------------------------ power pole and cables
def cableset(st, seed=5):
    """where the wires hold on to a pole: (y, z below the top wire, radius, sag). shared by PowerPole and CableSpan"""
    g = RG(seed); n = st.pick(17, 15, 9); return [(-.17 - g.random() * .10 * (1 + i % 2), -i * .72 / n - g.random() * .02, st.pick(1, 1, 1.9) * (.007 + .012 * g.random() ** 2), .22 + .28 * g.random()) for i in range(n)]
def insulator(st, h=.16, r=.05, c=(1, 1, 1)):
    k = 3 if not st.lod else 1; p = [(.014, -.04), (.014, .02)]
    for i in range(k): z = .02 + i * (h - .05) / k; p += [(r * (1 - .1 * i), z + .006), (r * (1 - .1 * i), z + .014), (r * .48, z + (h - .05) / k)]
    return lathe(p + [(r * .5, h - .02), (r * .36, h - .012), (r * .44, h), (.002, h + .006)], max(9, st.n(14)), 'ceramic', 0, False).tint(c)
@asset('PowerPole', 'Street', 'เสาไฟฟ้า')
def powerpole(st):
    H, SS = st.k == 'H', st.k == 'S'; pk = st.pick; g = RG(101); Z = pk(9.0, 9.0, 7.8); o = []; w0, w1 = pk(.145, .145, .20), pk(.085, .085, .125); wz = lambda z: w0 + (w1 - w0) * z / Z; cc = col(st, '#6e2f1e', '#D9553F')
    o.append(loft([(wz(z), z) for z in np.linspace(0, Z, 6)], 'square', b=.022 * st.bev, m='concrete', r=0)); 
    for z in np.arange(1.2, Z - 1.4, .55 * (1 if not st.lod else 3)): o.append(cyl(.016, .016, .004, 9, 0, 'rubber').rot('x', 90).mv(0, -wz(z) + .003, z)) if not SS else None
    zt = Z - .28; arms = ((zt, 2.1), (zt - .85, 1.7))
    for i, (z, L) in enumerate(arms):
        a = [bx(st, L, .09 * th(st), .11 * th(st), .008, 'teak' if i else 'steel').tint((.8, .78, .75))]
        for j, x in enumerate(np.array([-.46, -.22, .30, .46] if i == 0 else [-.44, -.2, .2, .44]) * L): a.append(insulator(st, pk(.20, .20, .27), pk(.055, .055, .085), cc if i == 0 else col(st, '#d9d4c8', '#1F8A86')).mv(x, 0, .055))
        for s in (-1, 1): a.append(rod(st, (s * L * .30, .05, -.03), (s * .05, .05, -.42), .012 * th(st), 'steel', 7))
        a = join(a).mv(0, -wz(z) - .05, 0); o.append((a if not (H and i == 0) else a.rot('y', 17)).mv(0, 0, z))
    # primary wires through the top insulators and jumpers to the transformer
    tz = Z - 2.75; tr = [lathe([(.002, 0), (.20, 0), (.225, .02), (.225, .56), (.235, .57), (.235, .61), (.21, .64), (.06, .67), (.002, .67)], max(9, st.n(26)), 'carpaint', .004, False).tint(col(st, '#8b9290', '#1F8A86'))]
    tr += [bx(st, .11, .010, .40, .002, 'carpaint').tint(col(st, '#7f8684', '#1F8A86')).rot('z', 90).mv(.27, 0, .30).rot('z', a) for a in np.arange(-75, 76, 15 if not st.lod else 50)]; tr += [insulator(st, .19, .045, cc).rot('y', s * 14).mv(s * .10, 0, .64) for s in (-1, 1)]; tr = join(tr); o.append((tr if not H else tr.rot('x', 5)).mv(.0, wz(tz) + .30, tz)); o += [bx(st, .06, .52, .05, .005, 'steel').mv(s * .13, wz(tz) + .18, tz - .03) for s in (-1, 1)] + [ringt(st, .235, .012 * th(st), 'steel', 24, 5).mv(0, wz(tz) + .30, tz + z) for z in (.14, .46)]
    for s in (-1, 1): o.append(wire(catmull([(s * .13, wz(tz) + .30, tz + .84), (s * .28, .30, tz + 1.1), (s * .42, .02, zt - .95), (s * .37, -.15, zt - .72)], 6 >> st.lod), .007 * th(st, 1.8), st.n(6, 3), 'rubber'))
    fz = zt - 1.32; o += [bx(st, 1.10, .06, .07, .006, 'steel').mv(0, -wz(fz) - .035, fz)] + [join([cyl(.028, .028, .26, 12, .006, 'ceramic').tint(cc), cyl(.018, .018, .32, 9, .003, 'steel').mv(0, -.05, -.02)]).rot('x', 14).mv(x, -wz(fz) - .11, fz - .06) for x in (-.46, .46)] + [bx(st, .05, .10, .012, .002, 'steel').mv(x, -wz(fz) - .085, fz + .02) for x in (-.46, .46)] + [ringt(st, .031, .005, 'steel', 16, 5).rot('x', 14).mv(x, -wz(fz) - .125, fz + .02) for x in (-.46, .46)]
    # the bundle: straight wires, loops of spare cable, splice boxes
    zc = pk(5.75, 5.75, 5.3); cs = cableset(st); t = np.linspace(-1, 1, 11 if not st.lod else 5); bl = A3([.16, .16, .17])
    for i, (y, z, r, sg) in enumerate(cs):
        P = np.stack([t * 1.0, -wz(zc) + y + .05 * vnoise(np.c_[t * 1.6, t * 0 + i * 3.1, t * 0], 1, 7), zc + z - sg * .12 * t ** 2 + .035 * vnoise(np.c_[t * 1.6, t * 0 + i * 5.3, t * 0], 1, 9)], 1); c_ = bl * (2.6 + 2.5 * (i % 5 == 0)) if not SS else [col(st, '', '#6B3048'), col(st, '', '#1F8A86'), col(st, '', '#D8A23C')][i % 3]
        if H and i in (3, 8, 12): P = catmull([P[0], P[len(t) // 2], (.18 + .05 * i, P[-1, 1], zc + z - 1.2), (.26 + .04 * i, P[-1, 1] - .05, zc + z - 2.9 - .15 * i)], 6 >> st.lod)
        o.append(wire(P, r, st.n(6, 3), 'rubber' if not SS else 'plastic').tint(c_))
    o += [bx(st, .05, .34, .82, .006, 'steel').mv(0, -wz(zc) - .15, zc - .34) if not SS else Part(), rod(st, (-.03, -wz(zc), zc + .06), (-.03, -wz(zc) - .34, zc + .06), .014 * th(st), 'steel', 7), rod(st, (-.03, -wz(zc), zc - .76), (-.03, -wz(zc) - .34, zc - .76), .014 * th(st), 'steel', 7)]
    for j in range(pk(5, 5, 3)):
        s = -1 if j % 2 else 1; r = pk(.21, .21, .25) + .05 * g.random(); cx, cz = s * (.18 + .13 * (j // 2)), zc - .55 - .16 * g.random(); y = -wz(zc) - .20 - .05 * j; m = 6 if not SS else 3
        for q in range(m): a = np.linspace(0, 2 * pi, st.n(22, 10) + 1)[:-1]; e = 1 + .10 * (g.random() - .5); f_ = g.random() * 6; o.append(wire(np.stack([cx + r * e * cos(a) * .80 + .010 * (q - m / 2), y - .016 * q * th(st) + .012 * sin(a * 2 + f_), cz - .10 + r * e * sin(a) * (1.22 + .06 * g.random())], 1), .0065 * th(st, 1.9), st.n(5, 3), 'rubber' if not SS else 'plastic', closed=True).tint(bl * 2.6 if not SS else (col(st, '', '#6B3048'), col(st, '', '#D9553F'), col(st, '', '#1F8A86'))[j % 3]))
        o.append(bx(st, .05, .02 * m, .03, .003, 'plastic').tint(bl * 3).mv(cx, y - .008 * m, cz - .10 + r * 1.24))
    for x, z, w, h_ in ((-.34, zc - .10, .30, .13), (.40, zc - .34, .34, .12), (.12, zc - .92, .20, .28)): o.append(soft(st, w, .12, h_, .02 * st.bev, .03, 'plastic').tint(bl * 1.6 if not SS else col(st, '', '#F6E7CF')).rot('y', g.normal() * pk(2, 9, 1)).mv(x, -wz(zc) - .36, z))
    # low part: meters in boxes, conduit, danger plate, number
    for i, x in enumerate((-.0,)): zz = 1.9; o += [bx(st, .30, .05, .72, .006, 'teak').mv(0, -wz(zz) - .03, zz)] + [lathe([(.075, 0), (.08, .01), (.08, .05), (.07, .085), (.002, .095)], max(9, st.n(20)), 'glass', .004, False).rot('x', 90).mv(0, -wz(zz) - .055, zz + s * .17) for s in (-1, 1)] + [bx(st, .17, .05, .17, .01, 'metal').tint((.35, .36, .37)).mv(0, -wz(zz) - .07, zz + s * .17) for s in (-1, 1)] + [decal('meter', .125, .125).mv(0, -wz(zz) - .153, zz + s * .17) for s in (-1, 1)]
    o.append(pipe(st, [(.10, -wz(3) - .03, .0), (.10, -wz(3) - .035, 1.5)], .02 * th(st), 0, 'plastic').tint((.8, .75, .4))); o.append(wire(catmull([(.0, -wz(2.3) - .04, 2.26), (.07, -wz(3) - .02, 2.8), (.05, -wz(4) - .02, 4.0), (.0, -wz(zc) - .10, zc - .6)], 6 >> st.lod), .011 * th(st), st.n(6, 3), 'rubber')); o += [bx(st, wz(z) * 2 + .012, wz(z) * 2 + .012, .022 * th(st), .002, 'steel').mv(0, 0, z) for z in (2.35, 3.4, 4.5, zc + .06, zc - .76, tz - .03)]
    o += [bx(st, .22, .006, .24, .002, 'metal').mv(0, -wz(2.7) - .005, 2.66), decal('danger', .20, .20).mv(0, -wz(2.7) - .0095, 2.66)]; o += [bx(st, .42, .42, .06, .015, 'concrete').mv(0, 0, .02)]
    if H: o += [ivy2(st, [(.2, .1, 0), (.15, -.12, .9), (-.13, -.12, 1.8), (-.1, .13, 3.0), (.12, .1, 4.2), (.1, -.14, 5.2)], 21, .012, 26, .15, .03, spread=.12), tuft(st, .3, 34, .4, 11)]
    return fin(st, join([a for a in o if a is not None]), 21, .02, (0, 5.5), .5)
@asset('CableSpan', 'Street', 'สายไฟระหว่างเสา', hang=True)
def cablespan(st):
    """12 m along x, hangs down from the highest wire at z = 0; joins the bundle of PowerPole at x = +-6"""
    H, SS = st.k == 'H', st.k == 'S'; o = []; g = RG(102); t = np.linspace(-1, 1, 41 if not st.lod else 9); bl = A3([.16, .16, .17]); cs = cableset(st)
    for i, (y, z, r, sg) in enumerate(cs):
        sag = sg * st.pick(1.3, 2.3, 1.2) * (1 - t ** 2); P = np.stack([t * 6, y + .05 * vnoise(np.c_[t * 4, t * 0 + i * 3.1, t * 0], 1, 7) * (1 - t ** 8), z - sag + .03 * vnoise(np.c_[t * 5, t * 0 + i * 5.3, t * 0], 1, 9) * (1 - t ** 8)], 1); c = bl * (2.6 + 2.5 * (i % 5 == 0)) if not SS else [col(st, '', '#6B3048'), col(st, '', '#1F8A86'), col(st, '', '#D8A23C')][i % 3]
        if H and i in (4, 9): k = P[:24 if i == 4 else 15] if not st.lod else P[:5]; e = k[-1]; P = np.r_[k[:-1], catmull([e, e + [.25, .02, -.5], e + [.32, -.03, -1.5 - .1 * i]], 5 >> st.lod)]
        o.append(wire(P, r, st.n(5, 3), 'rubber' if not SS else 'plastic').tint(c))
    if not st.lod:                                                            # ties and a thin wire wound round the bundle
        a = np.linspace(0, 2 * pi * 13, 260); x = np.linspace(-5.6, 2.0, 260); zz = -.33 - .45 * (1 - (x / 6) ** 2) * st.pick(1., 1.6, .9); o.append(wire(np.stack([x, -.24 + .10 * cos(a), zz + .30 * sin(a)], 1), .0035 * th(st, 1.8), 4, 'rubber').tint(bl * 3))
    for x in (-3.4, 2.7): z = -.36 - .42 * (1 - (x / 6) ** 2) * st.pick(1, 1.6, .9); o.append(soft(st, .42, .11, .12, .02 * st.bev, .03, 'plastic').tint(bl * 1.6 if not SS else col(st, '', '#F6E7CF')).mv(x, -.30, z))
    p = weld(join(o)); p = p.mv(0, .24, 0); return rust(st, p, 3)
# ------------------------------------------------------------------ lamps
@asset('StreetLampLanna', 'Street', 'เสาไฟล้านนา')
def lamplanna(st):
    H, SS = st.k == 'H', st.k == 'S'; pk = st.pick; o = []; Z = pk(4.3, 4.3, 3.7); c = col(st, '#123c33', '#1F8A86', '#1b2a26'); k = pk(1, 1, 1.35); gd = 'gilt'; n = st.n(16, 9)
    o += [loft([(.30, 0), (.30, .10), (.26, .14), (.26, .42), (.28, .46), (.28, .52), (.17, .60)], 'oct', b=.01 * st.bev, m='concrete', r=.012 * st.bev)]; pr = [(.17, .58), (.17, .66), (.12, .74), (.085, .86), (.105, .90), (.105, .95), (.072, 1.0), (.060, 1.7), (.078, 1.74), (.078, 1.80), (.056, 1.85), (.046, Z - .75), (.066, Z - .71), (.066, Z - .64), (.042, Z - .58), (.036, Z)]; o.append(lathe([(r * k, z) for r, z in pr], n, 'carpaint', .006, False).tint(c))
    if not st.lod and not SS: a = np.arange(8) * 45; o.append(arr(bx(st, .016, .02, .62, .004, 'carpaint').tint(c).mv(0, -.062, 1.36), rots('z', a), np.zeros((8, 3))))
    lf = K.leaf(.26, .12, .018, gd, 0).rot('x', 14); a = np.arange(8) * 45; o.append(arr(lf.mv(0, -.115 * k, .60), rots('z', a), np.zeros((8, 3)))); o += [ringt(st, r * k, .014 * k, gd, 20, 6).mv(0, 0, z) for r, z in ((.108, .925), (.080, 1.77), (.068, Z - .675))]
    # two arms like the crossed gable ends (kalae), a lantern under each, a finial on top
    for s in (-1, 1):
        A = catmull([(0, 0, Z - .62), (s * .20, 0, Z - .52), (s * .42, 0, Z - .18), (s * .62, 0, Z - .10), (s * .80, 0, Z - .24)], 6 >> st.lod); arm = [wire(A, np.linspace(.030, .017, len(A)) * k, st.n(9, 4), 'carpaint').tint(c), K.horn(np.array([(s * .40, 0, Z - .20), (s * .46, 0, Z + .10), (s * .36, 0, Z + .30), (s * .50, 0, Z + .52)]), A3([.034, .046, .034, .004]) * k, gd, .5, up=(0, 1, 0)), K.horn(np.array([(s * .56, 0, Z - .10), (s * .70, 0, Z + .08), (s * .66, 0, Z + .24)]), A3([.026, .030, .004]) * k, gd, .5, up=(0, 1, 0)), K.horn(np.array([(s * .18, 0, Z - .54), (s * .34, 0, Z - .62), (s * .40, 0, Z - .50)]), A3([.022, .024, .004]) * k, gd, .5, up=(0, 1, 0))]
        lit = not H or s > 0; r, h = .135 * k, .34 * pk(1, 1, 1.12); L = []; b = np.radians(np.arange(8) * 45 + 22.5); L.append(loft([(r * .70, -h), (r * .98, -h * .16)], 'oct', b=.002, m='glowwhite' if lit and not SS else 'glow' if lit else 'glass', r=0)); 
        for q in b: L.append(rod(st, (r * .74 / cos(pi / 8) * cos(q), r * .74 / cos(pi / 8) * sin(q), -h - .005), (r * 1.02 / cos(pi / 8) * cos(q), r * 1.02 / cos(pi / 8) * sin(q), -h * .14), .008 * k, gd, 5))
        L += [loft([(r * 1.12, -h * .16), (r * 1.18, -h * .10), (r * 1.18, -h * .05), (r * .95, h * .02), (r * .52, h * .20), (r * .34, h * .36), (r * .12, h * .44), (r * .07, h * .56)], 'oct', b=.004, m='carpaint', r=.004).tint(c), loft([(r * .08, -h * 1.34), (r * .30, -h * 1.20), (r * .55, -h * 1.10), (r * .84, -h * 1.03), (r * .84, -h * .97)], 'oct', b=.004, m='carpaint', r=0).tint(c), ringt(st, .018, .005 * k, gd, 12, 5, ax='y').mv(0, 0, h * .60)]; L += [K.leaf(r * .8, r * .42, .010, gd, 0).rot('x', -28).mv(0, -r * 1.12, -h * .07).rot('z', q) for q in np.arange(8) * 45]
        L = join(L); L = L if not (H and s < 0) else L.rot('y', 24); arm.append(L.mv(s * .80, 0, Z - .24 - h * .60)); o.append(join(arm))
    o += [lathe([(.05 * k, Z - .02), (.075 * k, Z + .05), (.05 * k, Z + .12), (.03 * k, Z + .16), (.055 * k, Z + .22), (.02 * k, Z + .30), (.002, Z + .52)], n, gd, .004, False)] + [K.leaf(.20 * k, .11 * k, .016, gd, 0).rot('x', -30).mv(0, -.045 * k, Z + .02).rot('z', a_) for a_ in np.arange(6) * 60]
    return fin(st, join(o) + ivy2(st, [(.3, .0, 0), (.1, -.2, .5), (-.08, 0, 1.2), (.06, .05, 2.0), (-.05, -.05, 2.9)], 22, .008, 55, .09, .02) + tuft(st, .32, 40, .3, 12), 22, .008, (1.5, 5), .6)
@asset('StreetLampPlain', 'Street', 'เสาไฟถนน')
def lampplain(st):
    H, SS = st.k == 'H', st.k == 'S'; pk = st.pick; Z = pk(7.0, 7.0, 6.0); k = pk(1, 1, 1.5); c = (1, 1, 1) if not SS else hexc('#F6E7CF'); m = 'steel' if not SS else 'carpaint'; o = [bx(st, .36, .36, .10, .015, 'concrete', True), bx(st, .28, .28, .018, .004, 'steel').mv(0, 0, .11)]
    for x in (-.11, .11):
        for y in (-.11, .11): o.append(rod(st, (x, y, .10), (x, y, .17), .010, 'steel', 6)); o.append(bolt(st, .02, .018).mv(x, y, .118))
    o += [bx(st, .008, .085, .16, .002, 'steel').mv(0, -.105, .20).rot('z', a) for a in (45, 135, 225, 315)]; P = catmull([(0, 0, .11), (0, 0, 2.5), (0, 0, Z - 1.3), (0, -.16, Z - .45), (0, -.75, Z - .06), (0, -1.45, Z)], 7 >> st.lod); o.append(wire(P, np.linspace(.080, .032, len(P)) * k, st.n(14, 5), m).tint(c)); o += [bx(st, .10, .012, .34, .004, m).tint(np.array(c) * .85).mv(0, -.078 * k, .75), ringt(st, .072 * k, .006, 'steel', 16, 5).mv(0, 0, 1.6)]
    hd = [hull(st, [(-.34, 0, .05, .018, 2.4), (-.30, .004, .115, .034, 2.8), (-.02, .014, .135, .050, 3), (.18, .012, .085, .045, 2.6), (.30, .0, .040, .040, 2.2)], 18, 'carpaint').tint(col(st, '#b9bdbd', '#D9553F')), agree(grid(np.stack([np.stack([A3([-.10, .10]) * w, np.full(2, y), np.full(2, -.034)], 1) for y, w in ((-.30, .7), (-.02, 1.05))]), 'glowwhite' if not H else 'glass'), np.broadcast_to((0, 0, -1.), (2, 2, 3)))]; hd = join(hd); o.append((hd if not H else hd.rot('x', 35)).mv(0, -1.68, Z + .01)); return fin(st, join(o) + ivy2(st, [(.2, 0, 0), (.09, .0, .5), (-.07, .07, 1.4), (.06, -.06, 2.6)], 23, .007, 50, .09, .02) + tuft(st, .26, 30, .3, 13), 23, .01, (0, 2.5), .4)
# ------------------------------------------------------------------ street furniture
@asset('Bench', 'Street', 'ม้านั่ง')
def bench(st):
    H, SS = st.k == 'H', st.k == 'S'; pk = st.pick; g = RG(111); o = []; L = 1.6; k = pk(1, 1, 1.3); ic = col(st, '#1d3a30', '#6B3048', '#20251f'); xs = (-.62, .62) if SS else (-.66, 0, .66)
    for x in xs:                                                              # cast iron ends with scrolls
        t = lambda P, r=.018: sweep(np.c_[np.full(len(P), x), P], rr(.045 * k, r * 2 * k, .006 * k, 2), 'carpaint', up=(1, 0, 0)).tint(ic); cv = lambda q: catmull(A3(q, float), 6 >> st.lod); o += [t(cv([(-.28, .0), (-.25, .10), (-.17, .22), (-.23, .34), (-.27, .42)])), t(cv([(.22, .0), (.16, .12), (.15, .28), (.20, .42), (.27, .62), (.33, .86)])), t(A3([(-.27, .40), (0, .385), (.20, .41)])), t(cv([(-.20, .20), (-.06, .16), (.05, .22), (.0, .30), (-.06, .26)]), .011), t(cv([(.15, .22), (.05, .13), (-.04, .10)]), .011)]
        if x != 0: o += [t(cv([(.27, .64), (.10, .66), (-.12, .645), (-.25, .62), (-.29, .55), (-.24, .50), (-.20, .55)]), .015), t(cv([(-.24, .42), (-.21, .52), (-.24, .62)]), .013)]
        o += [bx(st, .06 * k, .07, .02, .005, 'carpaint').tint(ic).mv(x, y, .01) for y in (-.28, .22)]
    n = pk(5, 5, 3)
    for i in range(n):
        if H and i == 1: o.append(bx(st, .8, .075, .03, .006, 'teak').rot('y', 14).mv(-.35, -.10, .30)); continue
        w = .46 / n; o.append(bx(st, L, w - .014, .032 * k, .007, 'teak', grain=0).tint(st.tints(1, .12)[0]).mv(0, -.235 + (i + .5) * w, .425 + .012 * abs(i - n / 2 + .5)).rot('y', g.normal() * pk(0, .5, 0)))
    for i in range(pk(4, 4, 2)): z = .52 + i * pk(.092, .092, .19); w = pk(.075, .075, .15); o.append(bx(st, L, .030 * k, w, .007, 'teak', grain=0).tint(st.tints(1, .12)[0]).rot('x', -15).mv(0, .20 + (z - .42) * .29, z)) if not (H and i == 2) else None
    return fin(st, join([a for a in o if a is not None]) + tuft(st, .5, 40, .3, 14).sc(1.5, .7, 1), 31, .01, (0, 1.5), 2)
@asset('LitterBin', 'Street', 'ถังขยะ')
def litterbin(st):
    """three sorted plastic bins with swing lids in a steel frame"""
    H, SS = st.k == 'H', st.k == 'S'; pk = st.pick; o = []; g = RG(112); cs = [('#1f6a3a', '#1F8A86'), ('#c7a21c', '#D8A23C'), ('#1f4f8c', '#D9553F')]; W, D_, Hh = .40, .40, pk(.72, .72, .74)
    for i, c in enumerate(cs):
        c = col(st, *c); a = np.linspace(0, pi / 2, 4); rb = pk(.05, .05, .11); S = [np.c_[rr(W * f, D_ * f, rb, 4 if not st.lod else 1), np.full(4 * (5 if not st.lod else 2), z)] for f, z in ((.76, 0), (.80, .02), (.94, Hh - .10), (.94, Hh - .08), (1.0, Hh - .075), (1.0, Hh - .03), (.95, Hh - .03), (.90, Hh - .10), (.76, .05))]; b = orient(grid(np.stack(S), 'plastic', wv=True)); b = b + agree(ngon(S[0], 'plastic'), (0, 0, -1)) + agree(ngon(S[-1], 'plastic'), (0, 0, 1)); rib = [bx(st, W * .5, .012, .012, .003, 'plastic').mv(0, -D_ * (.40 + .06 * z / .7) - .003, z) for z in (.16, .20)] if not SS else []
        lid = []; t = np.linspace(-1, 1, 9 if not st.lod else 5); top = np.stack([np.stack([t * W * .5, np.full(len(t), y), Hh - .03 + (.20 if not SS else .24) * (1 - np.abs(t) ** pk(6, 6, 3)) ** .5 * f + 0 * t], 1) for y, f in ((-D_ * .49, .96), (-D_ * .46, 1.), (D_ * .46, 1.), (D_ * .49, .96))]); lid.append(slab(top, .012, 'plastic')); 
        for s in (-1, 1): e = np.stack([top[0 if s < 0 else 3], top[0 if s < 0 else 3] * [1, 1, 0] + [0, 0, Hh - .035]]); lid.append(slab(e, .010, 'plastic').mv(0, -s * .008, 0))
        fl = soft(st, W * .62, .014, .13, .005, .02, 'plastic').tint((.62, .62, .62)); lid.append(fl.rot('x', pk(6, 28, 6)).mv(0, -D_ * .49 - .004, Hh + .055)); lid = join(lid); lid = lid if not (H and i == 1) else lid.mv(0, -D_ / 2, -Hh).rot('x', -100).mv(0, D_ * .4, Hh + .0).mv(0, .02, 0)
        u = join([b] + rib).tint(c) + lid.tint(c * .82) + decal('bin', .26, .13).rot('x', -3.6).mv(0, -D_ * .445 - .004, .46); o.append((u if not (H and i == 2) else u.rot('x', 4).rot('z', 9)).mv((i - 1) * pk(.45, .47, .45), 0, .10))
    f = .72; k = th(st, 1.6); o += [pipe(st, [(-f, y, 0), (-f, y, .86 if y > 0 else .12), (f, y, .86 if y > 0 else .12), (f, y, 0)], .016 * k, .05) for y in (.26, -.26)] + [rod(st, (s * f, -.26, .10), (s * f, .26, .10), .014 * k) for s in (-1, 1)] + [rod(st, (-f, y, .085), (f, y, .085), .011 * k) for y in (-.12, .04, .18)]
    if H: o += [soft(st, .36, .30, .22, .07, .10, 'rubber', True, 3).map(lambda v: v + np.stack([vnoise(v, 9, k_, 2) for k_ in range(3)], 1) * .03).mv(.95, -.35, 0), tuft(st, .6, 40, .28, 15).sc(1.4, .7, 1)]
    return fin(st, join(o), 32, .008, (0, 0), 2)
@asset('TrafficSignals', 'Street', 'สัญญาณไฟจราจร')
def signals(st):
    H, SS = st.k == 'H', st.k == 'S'; pk = st.pick; k = pk(1, 1, 1.4); Z = pk(5.6, 5.6, 4.9); o = [bx(st, .5, .5, .12, .02, 'concrete', True), bx(st, .36, .36, .02, .004, 'steel').mv(0, 0, .13)]; m = 'carpaint'; c = col(st, '#c9c4b4', '#F6E7CF'); bk = A3([.10, .10, .11]) if not SS else hexc('#6B3048')
    o += [bolt(st, .022, .02).mv(x, y, .14) for x in (-.14, .14) for y in (-.14, .14)]; P = catmull([(0, 0, .13), (0, 0, 2.4), (0, 0, Z - .7), (.18, 0, Z - .15), (.9, 0, Z), (2.6, 0, Z + .10), (3.6, 0, Z + .14)], 7 >> st.lod); o.append(wire(P, np.linspace(.095, .045, len(P)) * k, st.n(14, 5), m).tint(c))
    for i in range(0 if SS else 7): o.append(cyl(.099 - i * .001, .099 - i * .001, .14, 14, 0, m).tint((.12, .12, .12) if i % 2 else (.9, .72, .1)).mv(0, 0, .5 + i * .14)) if not st.lod else None
    def head(lit, cd=True):
        q = [soft(st, .34 * pk(1, 1, 1.12), .18, 1.04, .02 * st.bev, .05 * st.bev, 'plastic').tint(bk)]; q.append(plate(rr(.56, 1.26, .07, 4), .012, .003, 'carpaint').rot('x', 90).tint(bk * (1.3 if not SS else 1)).mv(0, .06, 0)); ring = plate_ring(st, rr(.56, 1.26, .07, 4), rr(.51, 1.21, .05, 4)).tint(A3([.9, .88, .82]) if not SS else hexc('#D8A23C')).mv(0, .053, 0); q.append(ring)
        for j, (cl, gm) in enumerate((('#c01812', 'glowred'), ('#d8901a', 'glow'), ('#1a8a4a', 'glowcold'))):
            z = .33 - j * .33; r = .125 * pk(1, 1, 1.08); on = j == lit; n = max(9, st.n(20)); L = lathe([(r, 0), (r * .8, .018), (r * .4, .032), (.002, .036)], n, gm if on else 'lens', 0, False).rot('x', 90).mv(0, -.092, z); q.append(L if on else L.tint(hexc(cl) * .42)); q.append(ringt(st, r * 1.03, .010 * k, 'plastic', 20, 5, ax='y').tint(bk).mv(0, -.092, z)); a = np.radians(np.linspace(-20, 200, 12 if not st.lod else 5)); d = .20 * (.45 + .55 * np.clip(sin(a), 0, 1)); q.append(slab(np.stack([np.stack([cos(a) * r * 1.06, -.09 - d * t, z + sin(a) * r * 1.06 - .02 * t], 1) for t in (0, 1)]), .006 * k, 'plastic').tint(bk)) if not (H and j == 1) else None
        return join([a_ for a_ in q if a_ is not None])
    o += [head(0).mv(3.3, -.16, Z - .60), rod(st, (3.3, 0, Z + .13), (3.3, 0, Z - .30), .022 * k), bx(st, .09, .16, .05, .005, 'steel').mv(3.3, -.05, Z - .25)]; h2 = head(1 if H else 0); h2 = h2 if not H else h2.mv(0, 0, -.55).rot('y', 24).mv(0, 0, .55); o += [h2.mv(.36, -.10, 3.0)] + [bx(st, .26, .05, .03 * k, .005, 'steel').mv(.20, -.02, z) for z in ((3.30, 2.70) if not H else (3.30,))]
    o += [bx(st, .50, .045, .44, .012, 'plastic').tint(bk).mv(2.72, -.10, Z - .22), decal('speed', .40, .40).mv(2.72, -.126, Z - .22), rod(st, (2.72, -.05, Z - .1), (2.72, 0, Z + .10), .018 * k), soft(st, .16, .10, .22, .02, .02, 'plastic').tint(A3([.8, .62, .1]) if not SS else hexc('#D8A23C')).mv(0, -.13 * k, 1.15), cyl(.032, .032, .03, 12, .004, 'plastic').tint((.6, .08, .06)).rot('x', 90).mv(0, -.18 * k, 1.13)]
    return fin(st, join([a for a in o if a is not None]) + ivy2(st, [(.3, 0, 0), (.1, -.1, .6), (-.1, .03, 1.5), (.07, .09, 2.4), (.1, -.1, 3.2)], 24, .009, 60, .10, .02) + tuft(st, .4, 40, .32, 16), 33, .012, (0, 2), .5)
def plate_ring(st, O, I, t=.004):
    """flat ring between two outlines in x-z, looking to -y"""
    P = np.stack([np.c_[q[:, 0], np.full(len(q), -t), q[:, 1]] for q in (O, I)]); return agree(grid(P, 'carpaint', wv=True), np.broadcast_to((0, -1., 0), P.shape))
def signpost(st, h, r=.032, base=True, seed=0):
    k = th(st, 1.5); o = [cyl(r * k, r * k, h, 14, .004, 'steel' if st.k != 'S' else 'carpaint').tint(1 if st.k != 'S' else hexc('#F6E7CF')), lathe([(r * k * 1.05, h - .005), (r * k * 1.05, h + .010), (.002, h + .022)], 12, 'plastic', 0, False).tint((.3, .3, .3))]; o.append(bx(st, .22, .22, .07, .012, 'concrete', True)) if base else 0; return join(o)
def signplate(st, cell, kind, w, h, two=False):
    """traffic sign on its brackets: shape cut out of sheet metal with a folded rim, face to -y"""
    k = th(st, 1.8); n = 40 if not st.lod else 12; sh = {'round': circ(w / 2, n), 'oct': np.stack([cos(a := 2 * pi * (np.arange(8) + .5) / 8), sin(a)], 1) * w / 2 / cos(pi / 8), 'rect': rr(w, h, .03, 3), 'dia': rr(w, h, .04, 3)}[kind]; p = prism(sh, .010 * k, .002 * k, 'metal'); sq = decal(cell, w, h) if kind in ('rect', 'dia') else None
    if sq is None: O = sh * .985; uv = O / w + .5; c, u = O.mean(0), None; P = np.stack([np.zeros((len(O), 3)), np.c_[O[:, 0], np.zeros(len(O)), O[:, 1]]]); s = np.stack([np.full(len(O), .5), uv[:, 0]]); t = np.stack([np.full(len(O), .5), 1 - uv[:, 1]]); s, t = np.c_[s, s[:, :1]], np.c_[t, t[:, :1]]; sq = agree(grid(P, 'signs', cuv(cell, s, t), wv=True), np.broadcast_to((0, -1., 0), P.shape))
    p = p.tint((.62, .62, .6)) + sq.mv(0, -.005 * k - .0015, 0) + join([bx(st, .10, .03, .05, .004, 'steel').mv(0, .016, z) for z in (-h * .22, h * .22)]); return p if kind != 'dia' else p.rot('y', 45)
@asset('RoadSignSet', 'Street', 'ป้ายจราจร')
def roadsigns(st):
    H, SS = st.k == 'H', st.k == 'S'; pk = st.pick; o = []; tl = pk((0, 0, 0, 0, 0), (7, -11, 4, -5, 9), (0, 0, 0, 0, 0)); f = pk(1, 1, 1.15)
    def one(i, x, h, pl, z, rz=0): p = signpost(st, h) + pl.mv(0, -.034 * th(st, 1.5) - .02, z); o.append(p.rot('y', tl[i]).rot('z', rz).mv(x, 0, 0))
    one(0, -2.3, 2.55, signplate(st, 'stop', 'oct', .62 * f, .62 * f), 2.22); one(1, -1.45, 2.55, signplate(st, 'noentry', 'round', .60 * f, .60 * f), 2.22); one(2, -.6, 2.55, signplate(st, 'speed', 'round', .60 * f, .60 * f), 2.22); one(3, .3, 2.55, signplate(st, 'curve', 'dia', .56 * f, .56 * f), 2.15)
    w, h = 1.9, .475; b = bx(st, w, .03, h, .008, 'metal').tint((.62, .62, .6)) + decal('dist', w - .02, h - .02).mv(0, -.0165, 0) + join([bx(st, w * .9, .03, .04, .004, 'steel').mv(0, .03, z) for z in (-.12, .12)]); o.append((b.mv(0, 0, 0).rot('y', pk(0, 5, 0)).mv(2.0, -.055 * th(st, 1.4), 2.35) + join([signpost(st, 2.62).mv(x, 0, 0) for x in (1.4, 2.6)])).rot('x', pk(0, 3, 0)))
    return fin(st, join(o) + join([tuft(st, .16, 14, .3, 17 + i).mv(x, 0, 0) for i, x in enumerate((-2.3, -1.45, -.6, .3, 1.4, 2.6))]) + ivy2(st, [(2.7, 0, 0), (2.6, -.04, .8), (2.55, .04, 1.6), (2.4, -.05, 2.2), (1.9, -.09, 2.5)], 25, .007, 60, .09, .02), 34, .006, (0, 0), 1.2)
@asset('Bollard', 'Street', 'เสากั้นทางเท้า')
def bollard(st):
    pk = st.pick; k = pk(1, 1, 1.3); g = col(st, '#1a3a32', '#1F8A86', '#1f2a26'); o = [lathe([(.002, 0), (.115 * k, 0), (.115 * k, .05), (.095 * k, .075), (.095 * k, .16), (.075 * k, .19), (.066 * k, .24), (.060 * k, .70), (.078 * k, .715), (.078 * k, .755), (.058 * k, .77), (.058 * k, .80), (.074 * k, .84), (.066 * k, .90), (.030 * k, .935), (.018 * k, .95), (.026 * k, .965), (.018 * k, .985), (.002, 1.0)], st.n(28, 9), 'carpaint', .006, False).tint(g)]; o += [ringt(st, .062 * k, .010 * k, 'gilt', 24, 6).mv(0, 0, z) for z in (.27, .66)]
    lf = K.leaf(.13, .07, .010, 'gilt', 0); o.append(arr(lf.rot('x', 8).mv(0, -.062 * k, .285), rots('z', np.arange(6) * 60), np.zeros((6, 3)))); return fin(st, join(o) + tuft(st, .12, 26, .2, 23), 35, .006, (4, 7), 2)
@asset('Barrier', 'Street', 'แผงเหล็กกั้น')
def barrier(st):
    H, SS = st.k == 'H', st.k == 'S'; pk = st.pick; k = th(st, 1.6); W, Z = 1.0, 1.08; y_ = col(st, '#c8281e', '#D9553F'); wh = col(st, '#e8e4da', '#F6E7CF'); o = [pipe(st, [(-W, 0, .16), (-W, 0, Z), (W, 0, Z), (W, 0, .16), (-W, 0, .16)], .021 * k, .09, 'carpaint').tint(wh), rod(st, (-W, 0, .74), (W, 0, .74), .014 * k, 'carpaint').tint(wh), rod(st, (-W, 0, .42), (W, 0, .42), .014 * k, 'carpaint').tint(wh)]
    for x in np.linspace(-W, W, pk(13, 13, 8))[1:-1]: o += [rod(st, (x, 0, a), (x + (pk(0, .02, 0) if H else 0), 0, b), .008 * k, 'carpaint', 7).tint(wh) for a, b in ((.16, .42), (.74, Z))]
    o += [bx(st, 1.9, .010, .30, .003, 'metal').tint((.8, .8, .8)).mv(0, 0, .58)]; n = 9; w = 1.86 / n
    for i in range(n): c = y_ if i % 2 == 0 else wh; a, b = -.93 + i * w, -.93 + (i + 1) * w; sh = .09; P = A3([[(np.clip(a - sh, -.93, .93), 0, .445), (np.clip(a + sh, -.93, .93), 0, .715)], [(np.clip(b - sh, -.93, .93), 0, .445), (np.clip(b + sh, -.93, .93), 0, .715)]]); g_ = grid(P, 'carpaint'); o += [agree(g_, np.broadcast_to((0, -1., 0), P.shape)).mv(0, -.0065, 0).tint(c), agree(g_, np.broadcast_to((0, 1., 0), P.shape)).mv(0, .0065, 0).tint(c)]
    for s in (-1, 1): o += [bx(st, .05 * k, .62, .045 * k, .006, 'carpaint').tint(wh).mv(s * (W - .12), 0, .13), rod(st, (s * (W - .12), 0, .13), (s * (W - .12), 0, .18), .02 * k, 'steel')] + [cyl(.045, .045, .028, 14, .006, 'rubber').rot('y', 90).mv(s * (W - .12) - .014, t * .27, .048) for t in (-1, 1)] + [bx(st, .045, .05, .06, .004, 'steel').mv(s * (W - .12), t * .27, .095) for t in (-1, 1)]
    p = join(o); return fin(st, p + tuft(st, .5, 30, .24, 24).sc(1.8, .4, 1), 36, .015, (0, 2), 1.4) if not H else fin(st, p.rot('x', 0) + tuft(st, .5, 40, .3, 24).sc(1.9, .5, 1), 36, .03, (0, 1.5), 1.2)
@asset('Hydrant', 'Street', 'หัวดับเพลิง')
def hydrant(st):
    pk = st.pick; k = pk(1, 1, 1.22); r = col(st, '#a3151a', '#D9553F', '#5a1c18'); m = 'carpaint'; n = st.n(26, 9); o = [lathe([(.002, 0), (.17 * k, 0), (.17 * k, .035), (.10 * k, .04), (.095 * k, .10), (.095 * k, .50), (.125 * k, .515), (.125 * k, .545), (.10 * k, .56), (.10 * k, .70), (.128 * k, .71), (.128 * k, .74), (.105 * k, .77), (.07 * k, .83), (.03 * k, .855), (.002, .86)], n, m, .006, False).tint(r)]
    for a, z in ((0, .62), (90, .62), (-90, .62)): R = .062 * k if a == 0 else .045 * k; q = lathe([(R, 0), (R, .10 * k), (R * 1.28, .105 * k), (R * 1.28, .135 * k), (R * 1.05, .14 * k), (R * 1.05, .165 * k), (R * .4, .17 * k), (R * .4, .20 * k), (.002, .20 * k)], st.n(18, 9), m, .004, False).tint(r if a == 0 else col(st, '#d8d4c8', '#F6E7CF')).rot('x', 90).mv(0, -.05, z).rot('z', a); o.append(q)
    o += [arr(bolt(st, .012 * k, .014), None, np.c_[cos(a := np.arange(8) * pi / 4) * .14 * k, sin(a) * .14 * k, np.full(8, .035)]).tint(r), loft([(.024 * k, 0), (.020 * k, .05)], 'poly5', m=m, r=0).tint(col(st, '#d8d4c8', '#D8A23C')).mv(0, 0, .85)] if not st.lod else []; o += [ringt(st, .10 * k, .008 * k, 'steel', 20, 5, 10, 170, 'y').sc(1, 1, .6).mv(0, -.20 * k, .53)] if not st.lod else []; return fin(st, join(o) + tuft(st, .18, 36, .26, 25), 37, .004, (3, 4), 2)
@asset('PostBox', 'Street', 'ตู้ไปรษณีย์')
def postbox(st):
    H, SS = st.k == 'H', st.k == 'S'; pk = st.pick; r = col(st, '#a5131a', '#D9553F', '#5c1a18'); m = 'carpaint'; W, Dp = pk(.56, .56, .62), pk(.44, .44, .48); o = [bx(st, W + .06, Dp + .06, .08, .012, 'concrete', True)]; o += [bx(st, .05 * th(st), .05 * th(st), .34, .006, m).tint(r * .8).mv(x * (W / 2 - .05), y * (Dp / 2 - .05), .24) for x in (-1, 1) for y in (-1, 1)]; o.append(soft(st, W, Dp, .82, .012 * st.bev, .03 * st.bev, m).tint(r).mv(0, 0, .80))
    t = np.linspace(-1, 1, 13 if not st.lod else 5); P = np.stack([np.stack([t * (W / 2 + .035), np.full(len(t), y), 1.215 + pk(.10, .10, .16) * (1 - t ** 2)], 1) for y in (-Dp / 2 - .045, 0, Dp / 2 + .045)]); o.append(slab(P, .028 * th(st), m).tint(r)); g0 = np.c_[t * (W / 2 - .01), 1.20 + pk(.10, .10, .16) * (1 - t ** 2)]; o.append(prism(np.r_[g0, [[W / 2 - .01, 1.19], [-W / 2 + .01, 1.19]]], Dp - .03, .004, m).tint(r * .9))
    for s in (-1, 1): x = s * W * .235; o += [bx(st, .21, .012, .24, .004, m).tint(col(st, '#e8d9a8', '#F6E7CF')).mv(x, -Dp / 2 - .004, .72), bx(st, .20, .02, .035, .004, 'rubber').tint((.5, .5, .5)).mv(x, -Dp / 2 - .002, 1.06), slab(np.stack([np.stack([x + A3([-.11, .11]), np.full(2, -Dp / 2 - .0 - d), np.full(2, z)], 1) for d, z in ((0, 1.10), (.035, 1.085), (.042, 1.045))]), .006 * th(st), m).tint(r), cyl(.012, .012, .01, 12, .002, 'steel').rot('x', 90).mv(x + .07, -Dp / 2 - .008, .74)]
    o += [decal('post', .40, .13).mv(0, -Dp / 2 - .0035, .925), bx(st, .012, .010, .30, .002, m).tint(r * .6).mv(0, -Dp / 2 - .002, .70)]; o += [rod(st, (s * W * .235 - s * .108, -Dp / 2 - .010, z - .022), (s * W * .235 - s * .108, -Dp / 2 - .010, z + .022), .006 * th(st), m, 8).tint(r * .75) for s in (-1, 1) for z in (.64, .80)] + [ringt(st, .017, .0026 * th(st), 'steel', 16, 5, ax='y').mv(s * W * .235 + .07, -Dp / 2 - .011, .74) for s in (-1, 1)] + [bx(st, .085, .085, .012, .003, m).tint(r * .7).mv(x * (W / 2 - .05), y * (Dp / 2 - .05), .046) for x in (-1, 1) for y in (-1, 1)] + ([cyl(.009, .009, .012, 9, .002, 'steel').mv(x * (W / 2 - .05) + a * .032, y * (Dp / 2 - .05) + b * .032, .050) for x in (-1, 1) for y in (-1, 1) for a, b in ((-1, -1), (1, 1))] if not st.lod else []) + [bx(st, W + .02, .014, .022, .003, m).tint(r * .85).mv(0, s * (Dp / 2 + .004), .405) for s in (-1, 1)] + [bx(st, .014, Dp + .02, .022, .003, m).tint(r * .85).mv(s * (W / 2 + .004), 0, .405) for s in (-1, 1)] + [bx(st, .30, .010, .05, .003, m).tint(col(st, '#e8d9a8', '#F6E7CF')).mv(0, -Dp / 2 - .003, 1.155)]; o += [sweep(np.c_[A3([-1, 1, 1, -1]) * (W / 2 + .002), A3([-1, -1, 1, 1]) * (Dp / 2 + .002), np.full(4, z)], rect(.012, .03, .004), m, closed=True).tint(col(st, '#d9a63a', '#D8A23C')) for z in ()]
    return fin(st, join(o) + tuft(st, .4, 44, .3, 26) + ivy2(st, [(.35, -.1, 0), (.3, -.2, .6), (.2, -.23, 1.0), (-.05, -.25, 1.25), (-.25, .0, 1.32)], 26, .007, 60, .08, .02), 38, .008, (0, 4), 1.6)
@asset('PhoneBooth', 'Street', 'ตู้โทรศัพท์')
def phonebooth(st):
    H, SS = st.k == 'H', st.k == 'S'; pk = st.pick; c = col(st, '#1d4a86', '#1F8A86', '#22333f'); y_ = col(st, '#d9a63a', '#D8A23C'); W, D_, Z = .88, .88, 2.12; b = pk(.055, .055, .09); o = [bx(st, W + .10, D_ + .10, .10, .015, 'concrete', True)]; P4 = [(x * (W - b) / 2, y * (D_ - b) / 2) for x, y in ((-1, -1), (1, -1), (1, 1), (-1, 1))]; o += [bx(st, b, b, Z - .10, .010, 'carpaint').tint(c).mv(x, y, Z / 2 + .05) for x, y in P4]
    t = np.linspace(-1, 1, 13 if not st.lod else 5); e = pk(.20, .20, .30); top = np.stack([np.stack([t * (W / 2 + .05), np.full(len(t), s * (D_ / 2 + .05)), Z + .24 + e * .5 * (1 - np.abs(t) ** 2.4)], 1) for s in (-1, -.5, .5, 1)]); o += [slab(top, .03 * th(st), 'carpaint').tint(c)]; fa = np.r_[np.c_[t * (W / 2 + .02), Z + .23 + e * .5 * (1 - np.abs(t) ** 2.4)], [[W / 2 + .02, Z], [-W / 2 - .02, Z]]]; o.append(prism(fa, D_ + .04, .008, 'carpaint').tint(c)); o += [decal('phone', .74, .185).mv(0, -D_ / 2 - .0225, Z + .115), decal('phone', .74, .185).rot('z', 90).mv(W / 2 + .0225, 0, Z + .115), decal('phone', .74, .185).rot('z', -90).mv(-W / 2 - .0225, 0, Z + .115)]
    def side(broken=False): q = [bx(st, W - 2 * b, .03, h_, .004, 'carpaint').tint(c).mv(0, 0, z) for z, h_ in ((.20, .05), (.80, .04), (1.45, .04), (Z - .03, .05))]; q += [bx(st, W - 2 * b + .01, .006, h_, 0, 'glass').mv(0, 0, z) for z, h_ in (((.50, .58), (1.125, .62), (1.77, .60)) if not broken else ((.50, .58),))]; q += [bx(st, W - 2 * b, .02, .10, .003, 'carpaint').tint(y_).mv(0, 0, .70)] if not SS else []; return join(q)
    o += [side(H).rot('z', 90).mv(W / 2 - b / 2, 0, 0), side().rot('z', 90).mv(-W / 2 + b / 2, 0, 0), side().mv(0, D_ / 2 - b / 2, 0)]
    # the phone, shelf, tube light
    q = [bx(st, .5, .03, .75, .006, 'metal').tint(col(st, '#b9bdbd', '#F6E7CF')).mv(0, 0, 1.35), soft(st, .30, .15, .46, .02 * st.bev, .03, 'plastic').tint(y_).mv(-.02, -.09, 1.34), decal('buttons', .12, .12).mv(.04, -.1665, 1.28), bx(st, .12, .006, .05, .002, 'glass').mv(.03, -.166, 1.47), bx(st, .05, .010, .05, .003, 'steel').mv(.09, -.168, 1.40), bx(st, .56, .26, .025, .006, 'metal').tint(col(st, '#b9bdbd', '#F6E7CF')).mv(0, -.12, .96)]; hs = pipe(st, [(0, 0, .10), (0, -.035, .10), (0, -.045, .0), (0, -.035, -.10), (0, 0, -.10)], .017 * th(st), .03, 'plastic', 8).tint((.13, .13, .13)) + join([cyl(.030, .026, .03, 14, .004, 'plastic').rot('x', 90).tint((.13, .13, .13)).mv(0, .02, s * .10) for s in (-1, 1)]); cable = lambda a, b_, c_: wire(np.stack([(cc := catmull([a, c_, b_], 24 >> st.lod))[:, 0] + .010 * cos(h_ := np.linspace(0, 100, len(cc))), cc[:, 1] + .010 * sin(h_), cc[:, 2]], 1), .0035, 4, 'rubber')
    q += [hs.mv(-.13, -.185, 1.36), cable((-.13, -.21, 1.24), (-.06, -.16, 1.12), (-.12, -.22, 1.02))] if not H else [hs.rot('x', 14).mv(-.10, -.25, .55), wire(catmull([(-.10, -.25, .66), (-.12, -.24, .85), (-.10, -.2, 1.0), (-.06, -.16, 1.13)], 5), .005, 5, 'rubber')]; o.append(join(q).mv(0, D_ / 2 - .058, 0)); o.append(bx(st, .6, .05, .04, .008, 'glowwhite' if not SS else 'glow').mv(0, .1, Z - .03) if not H else bx(st, .6, .05, .04, .008, 'glowcold').rot('y', 20).mv(0, .1, Z - .13))
    return fin(st, join(o) + tuft(st, .55, 56, .34, 27) + ivy2(st, [(-.5, .3, 0), (-.46, .1, .9), (-.46, -.2, 1.7), (-.4, -.4, 2.2), (.1, -.42, 2.42), (.45, -.3, 2.2)], 27, .008, 60, .09, .02), 39, .012, (0, 3), 1.2)
# ------------------------------------------------------------------ offerings and small containers
def bottle(st, r=.03, h=.20, c=(1, 1, 1), cap=(.7, .1, .08), label=None, m='ceramic', neck=.36, fill=None):
    """drink bottle standing on z=0"""
    n = max(9, st.n(11)); q = [(.002, .002), (r * .85, 0), (r, r * .18), (r, h * .56), (r * .82, h * .68), (r * neck, h * .82), (r * neck, h * .95), (.002, h * .95)]
    if st.lod: return lathe([(r, 0), (r, h * .56), (r * neck, h * .82), (r * neck, h)], 9, m, 0, False).tint(c)
    o = [lathe(q, n, m, 0, False).tint(c), cyl(r * neck * 1.12, r * neck * 1.05, h * .07, 9, 0, 'plastic').tint(cap).mv(0, 0, h * .93)]
    if label: a = np.linspace(-pi, pi, n + 1); P = np.stack([np.stack([cos(a) * r * 1.012, sin(a) * r * 1.012, np.full(n + 1, h * z)], 1) for z in (.50, .22)], 1); s, t = np.meshgrid(np.linspace(0, 1, n + 1), (0, 1.), indexing='ij'); o.append(agree(grid(P, 'signs', cuv(label, s, t)), P * [1, 1, 0]))
    return join(o)
def incense(st, r=.05, h=.06, n=9, L=.22, m='ceramic', c=(1, 1, 1), lit=True, seed=0):
    """sand pot with joss sticks"""
    g = RG(seed + 3); o = [bowl(st, r, h, m, 18, .005).tint(c), cyl(r * .80, r * .80, .004, 12, 0, 'soil').tint((1.5, 1.4, 1.3)).mv(0, 0, h * .78)]
    for i in range(n): a = g.random() * 6.28; q = r * .55 * g.random() ** .5; b = A3([q * cos(a), q * sin(a), h * .7]); e = b + A3([cos(a) * .12 * q / r, sin(a) * .12 * q / r, 1]) * L * (.55 + .45 * g.random()); k = .0022 * th(st, 1.9); o += [wire([b, b + (e - b) * .30], k * .7, 4, 'plastic').tint((.75, .12, .12)), wire([b + (e - b) * .30, e], k, 4, 'crust').tint((.55, .42, .3) if st.k != 'S' else hexc('#D8A23C'))]; o.append(ball(st, k * 1.25, 'glowred', 6).mv(*e)) if lit and i % 2 == 0 and not st.lod else None
    return join(o)
def candle(st, r=.012, h=.12, c=(1.1, .95, .6), lit=True, seed=0):
    g = RG(seed); o = [lathe([(r * 1.1, 0), (r, h * .1), (r * .96, h * .94), (r * .8, h), (r * .3, h * .985), (.002, h * .98)], max(9, st.n(10)), 'ceramic', 0, False).tint(c), rod(st, (0, 0, h * .97), (0, .002, h + .010), .0012, 'rubber', 4)]; o += [wire(np.stack([A3([cos(a) * r * 1.02, sin(a) * r * 1.02, z]) for z in (h * .98, h * .75, h * (.75 - .4 * g.random()))]), [r * .16, r * .20, r * .28], 4, 'ceramic').tint(c) for a in g.random(2 if not st.lod else 0) * 6.28]
    if lit: o.append(flame(st, r * .55, r * 2.9).mv(0, .002, h + .008))
    return join(o)
def flame(st, r=.006, h=.03): return lathe([(.002, 0), (r * .75, h * .08), (r, h * .26), (r * .72, h * .52), (r * .32, h * .78), (.0006, h)], max(9, st.n(9)), 'glow', 0, False)
@asset('SpiritHouse', 'Street', 'ศาลพระภูมิ')
def spirithouse(st): return spirit(st)
def miniroof(st, W=.28, H=.35, secs=((-.36, -.17, 1), (-.17, .32, 0)), hole=False):
    """little temple roof in two steps: steep upper slope, low skirt, gilt boards with flames, horns at every end"""
    o = []; gd = 'gilt'; n = 7 if not st.lod else 4; k_ = st.pick(1, 1, 1.35); fl = lambda L, w, d=.007, b=.35: prism(A3([(-w / 2, 0), (w / 2, 0), (w * (.42 + b), L * .55), (w * b * 1.7, L), (w * (b * .6 - .30), L * .5)]), d, 0, gd)
    def curve(a, b, bow): t = np.linspace(0, 1, n)[:, None]; a, b = A3(a, float), A3(b, float); c = (a + b) / 2 - A3([bow * .6, bow]); return a * (1 - t) ** 2 + 2 * c * t * (1 - t) + b * t * t
    for i, (y0, y1, k) in enumerate(secs):
        w, h, e = W - k * .036, H - k * .062, -k * .014; za = e + (h - e) * .47; up, lo = curve((.0, h), (w * .53, za), .030), curve((w * .46, za - .034), (w, e + .004), .012); lo[-1, 1] += .010; lo[-2, 1] += .003
        for j, cv in enumerate((up, lo)):
            L = np.r_[0, np.cumsum(np.linalg.norm(np.diff(cv, axis=0), axis=1))]
            for sx in (1, -1):
                ys = [(y0, y1)] if not (hole and j == 1 and sx > 0 and k == 0) else [(y0 + .30, y1)]
                for a, b in ys: P = np.stack([np.stack([cv[:, 0] * sx, np.full(n, y), cv[:, 1]], 1) for y in (a, b)], 1); uv = np.stack([np.broadcast_to(A3([a, b])[None] * 5, (n, 2)), np.broadcast_to(-L[:, None] * 5, (n, 2))], -1); q = slab(P if sx > 0 else P[:, ::-1], .011 * k_, 'rooftile', 'teakdark', uv if sx > 0 else uv[:, ::-1], None); o.append(q)
                if len(ys) and ys[0][0] != y0: o += [wire(np.c_[cv[:, 0] * sx, np.full(n, y), cv[:, 1] - .010], .006, 4, 'teakdark') for y in np.arange(y0 + .03, y0 + .30, .07)]
                x, z = cv[-1]; o.append(bx(st, .012, y1 - y0, .026 * k_, 0, gd).mv(sx * (x - .004), (y0 + y1) / 2, z - .014)) if ys[0][0] == y0 or j == 0 else None
                for ye, f in ((y0, 1), (y1, -1)):                             # boards and flames on both ends
                    inner = (i == 0 and f < 0); 
                    if inner: continue
                    ye = ye - f * .006; o.append(sweep(np.c_[cv[:, 0] * sx, np.full(n, ye), cv[:, 1] + .004], rect(.012, .044 * k_, 0), gd)); m = (7 if j == 0 else 5) // (1, 2, 3)[st.lod]; s = (np.arange(m) + .7) / m * L[-1] * .92; X = np.stack([np.interp(s, L, cv[:, q]) for q in (0, 1)], 1); T = nz(np.stack([np.interp(s + .01, L, cv[:, q]) - np.interp(s - .01, L, cv[:, q]) for q in (0, 1)], 1)); lf = fl(.046 * k_, .030 * k_)
                    for p_, t_ in zip(X, T): o.append(lf.rot('y', -math.degrees(math.atan2(t_[1], t_[0]))).mv(p_[0] - t_[1] * .020, 0, p_[1] + t_[0] * .020).sc(sx, 1, 1).mv(0, ye, 0))
                    e_ = cv[-1]; o.append(K.horn(A3([(-.03, 0, .016), (.022, 0, -.002), (.052, 0, .020), (.040, 0, .058), (.062, 0, .100)]) * k_, A3([.014, .020, .017, .010, .001]) * k_, gd, .5, up=(0, 1, 0)).mv(e_[0] - .010, 0, e_[1]).sc(sx, 1, 1).mv(0, ye, 0)) if not (hole and sx > 0 and f > 0) else None
        o.append(sweep(A3([(0, y0, h + .012), (0, (y0 + y1) / 2, h + .008 - (.012 if hole else 0)), (0, y1, h + .012)]), rect(.026 * k_, .030 * k_, .004), gd)); m = int((y1 - y0) / .045) // (1, 2, 4)[st.lod]; o += [fl(.034 * k_, .024 * k_, .006, 0).rot('z', 90).mv(0, y0 + (r + .5) * (y1 - y0) / max(m, 1), h + .024) for r in range(m)]
        for ye, f in ((y0, 1), (y1, -1)):
            if i == 0 and f < 0: continue
            c = K.horn(A3([(0, .03, -.01), (0, -.012, .020), (0, -.036, .052), (0, -.026, .098), (0, .004, .142), (0, -.012, .205)]) * k_, A3([.020, .022, .018, .011, .007, .001]) * k_, gd, .55); o.append((c if f > 0 else c.rot('z', 180)).mv(0, ye - f * .010, h + .010)); yg = ye + f * (.045 if i == 0 or f < 0 else .015); zb = za - .040; xw = float(np.interp(-(zb + .012), -up[:, 1], up[:, 0])) if zb + .012 > up[-1, 1] else up[-1, 0]
            o.append(prism(np.r_[[(0, h - .012)], np.c_[up[1:, 0], up[1:, 1] - .010], [(w * .50, zb - .012), (-w * .50, zb - .012)], np.c_[-up[:0:-1, 0], up[:0:-1, 1] - .010]], .010, 0, 'kanok').mv(0, yg, 0)); fr = yg - f * .009; o += [bx(st, w * 1.0, .012, .016 * k_, .002, gd).mv(0, fr, zb - .004), lathe([(.030, 0), (.026, .005), (.010, .011), (.002, .012)], 12, gd, 0, False).rot('x', 90 * f).mv(0, fr, zb + .062)] + [fl(.046, .026, .006, .2).rot('y', a_).mv(sin(math.radians(a_)) * .030, fr, zb + .062 + cos(math.radians(a_)) * .030) for a_ in (-60, 0, 60)]; yl = yg + f * .02; o.append(prism(np.r_[np.c_[lo[:, 0], lo[:, 1] - .012], [(lo[-1, 0] - .02, e - .030), (-lo[-1, 0] + .02, e - .030)], np.c_[-lo[::-1, 0], lo[::-1, 1] - .012]], .010, 0, 'teakdark').mv(0, yl, 0))
    return join([a for a in o if a is not None])
def spirit(st, lean=False):
    """san phra phum: a little temple on one post, terrace with flowers, incense and drinks. No figures: the room is empty"""
    H, SS = st.k == 'H', st.k == 'S'; pk = st.pick; g = RG(121); wm = 'limewash'; gd = 'gilt'; pc = A3([1, 1, 1]) if not SS else A3([1, .95, .88]); acc = col(st, '#a3202a', '#D9553F'); o = []; f = pk(1, 1, 1.12)
    o += [K.base(st, .46, .46, .22, wm, .10, .008).tint(pc), loft([(.115 * f, .20), (.105 * f, .30), (.080 * f, .36), (.080 * f, .86), (.095 * f, .90), (.12 * f, .96), (.17 * f, 1.02)], 'redent', b=.004 * st.bev, step=.03, n=2, m=wm, r=.006).tint(pc)] + [sweep(np.c_[circ(1, 4) @ np.array([[cos(pi / 4), sin(pi / 4)], [-sin(pi / 4), cos(pi / 4)]]) * r * 1.414, np.full(4, z)], rect(.012 * f, .022 * f, .003), gd, closed=True) for r, z in ((.084 * f, .40), (.084 * f, .82))]
    zt = 1.02; T = pk(.92, .92, .98); o += [bx(st, T, T, .035, .006, wm).tint(pc).mv(0, 0, zt + .017), bx(st, T + .05, T + .05, .022, .005, gd).mv(0, 0, zt + .046), bx(st, T - .04, T - .04, .014, .003, wm).tint(acc).mv(0, 0, zt + .064)]; zf = zt + .072
    bl = loft([(.011 * f, 0), (.013 * f, .01), (.007 * f, .025), (.014 * f, .05), (.008 * f, .08), (.011 * f, .095)], 'poly6', m=wm, r=0, cap=False) if not st.lod else cyl(.011 * f, .011 * f, .095, 9, 0, wm); e = T / 2 - .03; pts = []
    for s in np.linspace(-e, e, pk(13, 13, 8)): pts += [(s, e), (-e, s), (e, s)] + ([(s, -e)] if abs(s) > .14 else [])
    pts = A3(pts); keep = g.random(len(pts)) > pk(0, .15, 0); o.append(arr(bl, None, np.c_[pts, np.full(len(pts), zf)][keep]).tint(pc)); rl = lambda a, b: beam((*a, zf + .102), (*b, zf + .102), .022 * f, .016 * f, .004, gd); o += [rl((-e, e), (e, e)), rl((-e, -e), (-e, e)), rl((e, -e), (e, e)), rl((-e, -e), (-.13, -e)), rl((.13, -e), (e, -e))]; o += [loft([(.014 * f, 0), (.014 * f, .11), (.020 * f, .125), (.008 * f, .16), (.001, .19)], 'square', b=.002, m=gd, r=0).mv(x * e, y * e, zf) for x in (-1, 1) for y in (-1, 1)]
    # room, columns, door arch, roof built with the temple roof at one fifth
    yo = .10; w, d, h = .34, .36, .30; o += [K.base(st, w + .06, d + .06, .06, wm, .03, .003).tint(pc).mv(0, yo, zf)]; zb = zf + .06
    for sx in (-1, 1): o.append(bx(st, .014, d, h, .003, wm).tint(pc).mv(sx * w / 2, yo, zb + h / 2))
    o += [bx(st, w, .014, h, .003, wm).tint(pc).mv(0, yo + d / 2, zb + h / 2), bx(st, w - .02, d - .02, .008, .001, wm).tint(acc).mv(0, yo, zb + .005)]; o += [bx(st, .075, .014, h, .003, wm).tint(pc).mv(s * (w / 2 - .035), yo - d / 2, zb + h / 2) for s in (-1, 1)] + [bx(st, w, .014, .06, .003, wm).tint(pc).mv(0, yo - d / 2, zb + h - .03)]; K.LOD[0] = max(1, st.lod); cr = K.crownarch(st, .9, .55, 'kanok', gd).sc(.21); K.LOD[0] = st.lod; cr = cr.mv(0, yo - d / 2 - .012, zb + h * .74); o.append(cr)
    for s in (-1, 1): o += [K.pillar(st, .14, 1.45, 'lacquer', gd).sc(.2, .2, .2 * 1.02).mv(s * .15, yo - d / 2 - .10, zb - .002)]
    rf = miniroof(st, hole=H); rf = rf if not H else rf.rot('y', 6); o.append(rf.mv(0, yo - .01, zb + h - .012)); o.append(prism(A3([(-w / 2, 0), (w / 2, 0), (0, .30)]), d - .02, .002, wm).tint(pc * .9).mv(0, yo, zb + h - .02))
    # offerings on the front of the terrace
    y0 = -.30; o.append(incense(st, .042, .05, pk(9, 5, 7), .17, 'ceramic', col(st, '#d9a63a', '#D8A23C'), not H, 1).mv(0, y0 - .06, zf))
    if not H:
        for i, (x, c) in enumerate(((-.17, '#b3121c'), (-.115, '#b3121c'), (.13, '#1f6a45'), (.185, '#c9681a'))): o += [bottle(st, .021 * f, .125, col(st, c, ('#D9553F', '#D9553F', '#6B3048', '#D8A23C')[i]), (.85, .8, .2), None).mv(x, y0 - .05 + .02 * (i % 2), zf), pipe(st, [(x, y0 - .05 + .02 * (i % 2), zf + .12), (x + .004, y0 - .05 + .02 * (i % 2), zf + .16), (x + .018, y0 - .055 + .02 * (i % 2), zf + .175)], .0028 * f, .008, 'plastic', 6).tint((.95, .9, .85))]
        for s in (-1, 1): a = np.arange(9) * 2 * pi / 9; o += [lathe([(.002, 0), (.02, 0), (.028, .035), (.020, .06), (.026, .08), (.002, .078)], 12, 'ceramic', 0, False).tint((1, 1, 1) if not SS else hexc('#E8694A')).mv(s * .31, y0 - .02, zf)] + [heads(st, np.c_[cos(a) * .035 * (i % 2 + .4), sin(a) * .035 * (i % 2 + .4), .125 + .028 * (np.arange(9) % 3)] + [s * .31, y0 - .02, zf], (0, 0, 1), .022, 1 + (s > 0), hexc('#f0a020') if s < 0 else hexc('#f2ead8'), 5, 8, .7, .7)] + [wire([(s * .31, y0 - .02, zf + .07), (s * .31 + cos(q) * .02, y0 - .02 + sin(q) * .02, zf + .13)], .0025, 4, 'bananaleaf') for q in a[::2]]
        o += [garland(st, catmull([(-.17, yo - d / 2 - .125, zb + h * .86), (-.09, yo - d / 2 - .145, zb + h * .62), (0, yo - d / 2 - .15, zb + h * .54), (.09, yo - d / 2 - .145, zb + h * .62), (.17, yo - d / 2 - .125, zb + h * .86)], 6), .013, '#f0a020', '#f4efe2', 2)] + [garland(st, [(s * .17, yo - d / 2 - .13, zb + h * .84), (s * .172, yo - d / 2 - .134, zb + h * .42)], .010, '#f4efe2', '#c8202a', 4) for s in (-1, 1)]; c_ = lambda x: catmull([(x - .05, -e - .02, zf + .10), (x, -e - .035, zf - .02), (x + .05, -e - .02, zf + .10)], 6); o += [garland(st, c_(x), .012, '#f0a020' if x < 0 else '#f4efe2', '#c8202a', 7) for x in (-.30, .30)]
        o += [lathe([(.002, .004), (.05, .0), (.06, .012), (.055, .016), (.002, .012)], 14, 'ceramic', 0, False).mv(.0, y0 + .06, zf)] + [ball(st, .017, 'rind', 9).tint(hexc('#f2902a')).mv(x, y0 + .06 + y, zf + .028 + z) for x, y, z in ((-.02, -.01, 0), (.02, -.01, 0), (0, .02, 0), (0, 0, .024))]
    else: o += [bottle(st, .021, .125, hexc('#5a2a22'), (.3, .3, .2)).rot('x', 90).rot('z', 40).mv(-.15, y0 - .02, zf + .022), bottle(st, .021, .125, hexc('#24382c'), (.3, .3, .2)).mv(.17, y0 - .05, zf), candle(st, .012, .07, hexc('#b8a070'), True, 5).mv(.06, y0 - .06, zf), garland(st, [(.14 + .035 * cos(a), y0 - .02 + .035 * sin(a), zf + .012) for a in np.linspace(0, 5.9, 8)], .012, '#f0a020', '#f4efe2', 6), garland(st, catmull([(-.30, -e, zf + .10), (-.31, -e - .03, zf - .1), (-.27, -e - .02, zf - .20)], 4), .011, '#4a3a1c', None, 5)]
    p = join(o) + ivy2(st, [(-.3, .1, 0), (-.12, -.12, .4), (.1, -.1, .8), (.35, -.2, 1.06), (.42, .1, 1.25), (.2, .2, 1.75)], 28, .006, 70, .07, .02) + tuft(st, .34, 46, .3, 28); return fin(st, p, 40, .008, (0, 3.5) if not lean else (6, 17), 1.6, drop=not lean)
# ------------------------------------------------------------------ appliances and yard things
@asset('VendingFridge', 'Street', 'ตู้แช่เครื่องดื่ม')
def fridge(st):
    H, SS = st.k == 'H', st.k == 'S'; pk = st.pick; g = RG(131); W, Dp, Z = pk(.62, .62, .68), .62, pk(1.86, 1.86, 1.78); c = col(st, '#b01a20', '#D9553F', '#5c2422'); wh = col(st, '#e6e6e2', '#F6E7CF'); t = .045; o = []; m = 'carpaint'; y0 = -Dp / 2
    o += [bx(st, t, Dp, Z - .12, .008, m).tint(c).mv(s * (W / 2 - t / 2), 0, Z / 2 + .02) for s in (-1, 1)] + [bx(st, W, .03, Z - .12, .006, m).tint(c).mv(0, Dp / 2 - .015, Z / 2 + .02), bx(st, W, Dp, .05, .008, m).tint(c).mv(0, 0, .10), bx(st, W - .01, Dp - .04, .20, .008, m).tint(c).mv(0, .01, .20), bx(st, W, Dp, .26, .012, m).tint(c).mv(0, 0, Z - .13)]; o += [bx(st, W - 2 * t, .010, Z - .56, .002, 'plastic').tint(wh).mv(0, Dp / 2 - .04, Z / 2 + .02), *[bx(st, .006, Dp - .1, Z - .56, 0, 'plastic').tint(wh).mv(s * (W / 2 - t - .004), .01, Z / 2 + .02) for s in (-1, 1)]]
    o += [decal('water', W - .06, .20).mv(0, y0 - .003, Z - .13)] + [bx(st, W - .08, .006, .012, .001, 'rubber').mv(0, y0 + .032, .15 + i * .026) for i in range(5)] + [cyl(.022, .022, .07, 10, .003, 'rubber').mv(x * (W / 2 - .07), y * (Dp / 2 - .07), 0) for x in (-1, 1) for y in (-1, 1)]
    zs = np.linspace(.34, Z - .60, 4); cs = [('#8a1218', 'labelB'), ('#c86a18', 'labelA'), ('#3f8a3a', 'labelB'), ('#dfe6e8', 'labelB')]; cS = ['#D9553F', '#D8A23C', '#1F8A86', '#F6E7CF']
    for j, z in enumerate(zs):
        o += [bx(st, W - 2 * t - .01, Dp - .14, .008, .001, 'steel').mv(0, .02, z), bx(st, W - 2 * t - .01, .006, .028, .001, 'plastic').tint(wh).mv(0, -Dp / 2 + .10, z + .010)]; n = pk(7, 7, 5); r = pk(.033, .033, .044); B = [bottle(st, r, .215, col(st, cs[k][0], cS[k]), (.8, .8, .78) if k else (.7, .1, .1), cs[k][1]) for k in range(4)]
        for i in range(n):
            for q in range(1):
                if H and g.random() < .62: continue
                b = B[(j + (i // 2)) % 4]; b = b if not (H and g.random() < .4) else b.rot('y', 86).mv(0, 0, .034); o.append(b.rot('z', g.random() * 360).mv((i - (n - 1) / 2) * (W - 2 * t - .06) / n, -Dp / 2 + .15 + q * .075, z + .004))
    fr = [bx(st, .04, .035, Z - .52, .006, 'plastic').tint((.9, .9, .88) if not SS else hexc('#D8A23C')).mv(s * (W / 2 - .02), 0, 0) for s in (-1, 1)] + [bx(st, W - .078, .035, .045, .006, 'plastic').tint((.9, .9, .88) if not SS else hexc('#D8A23C')).mv(0, 0, s * (Z - .565) / 2) for s in (-1, 1)] + [pipe(st, [(W / 2 - .03, -.015, -.22), (W / 2 - .03, -.05, -.20), (W / 2 - .03, -.05, .20), (W / 2 - .03, -.015, .22)], .009 * th(st), .02, 'steel')]; ge = [bx(st, W - .082, .004, .010, 0, 'ceramic').tint((.55, .85, .75)).mv(0, -.004, s * ((Z - .565) / 2 - .028)) for s in (-1, 1)] + [bx(st, .010, .004, Z - .63, 0, 'ceramic').tint((.55, .85, .75)).mv(s * (W / 2 - .046), -.004, 0) for s in (-1, 1)]
    dr = join(fr + ge); zc = .32 + (Z - .56) / 2; o.append((dr.mv(0, y0 - .020, zc)) if not H else dr.mv(W / 2, 0, 0).rot('z', -52).mv(-W / 2, y0 - .02, zc)); o += [bx(st, .03, .03, Z - .62, .006, 'glowwhite' if not H else 'glowcold').mv(-W / 2 + t + .022, y0 + .06, zc)] if not SS else [bx(st, .035, .03, Z - .62, .006, 'glow').mv(-W / 2 + t + .022, y0 + .06, zc)]
    return fin(st, join(o) + tuft(st, .4, 40, .3, 29) + ivy2(st, [(.36, -.1, 0), (.33, .0, .6), (.32, -.2, 1.2), (.1, -.32, 1.88), (-.2, -.1, 1.88)], 29, .007, 60, .08, .02), 41, .007, (0, 3), 1.4)
@asset('ACUnit', 'Street', 'คอมเพรสเซอร์แอร์')
def acunit(st):
    """outdoor unit on wall brackets; the wall is the plane y = 0, the unit hangs in front of it"""
    H, SS = st.k == 'H', st.k == 'S'; pk = st.pick; W, D_, Z = .80, .30, pk(.56, .56, .58); c = col(st, '#dcd8cc', '#F6E7CF', '#8d897c'); y = -.10 - D_ / 2; z0 = .10; o = []; f = y - D_ / 2; R = pk(.225, .225, .235); cx = -.13
    body = [soft(st, W, D_, Z, .010 * st.bev, .018 * st.bev, 'carpaint').tint(c).mv(0, y, z0 + Z / 2)] + [bx(st, .20, .008, Z - .08, .004, 'carpaint').tint(c * .94).mv(W / 2 - .125, f - .002, z0 + Z / 2), bx(st, W + .012, D_ + .012, .022, .006, 'carpaint').tint(c * .96).mv(0, y, z0 + Z - .008)]
    fan = [cyl(R, R, .010, st.n(32, 12), .0, 'rubber').tint((.5, .5, .5)).rot('x', 90).mv(cx, f - .003 + .005, z0 + Z / 2)] + [ringt(st, R + .004, .012 * th(st), 'carpaint', 36, 6).rot('x', 90).tint(c * .9).mv(cx, f - .008, z0 + Z / 2)]; P = [blade(1, .5, .2, 'plastic', 4, .1, tip=.8, base=.35, t=.006)]
    fan += [P[0].sc(R * .88, R * .62, R).rot('x', 28).rot('z', a).rot('x', 90).mv(cx, f - .020, z0 + Z / 2).tint((.42, .42, .42) if not SS else hexc('#6B3048')) for a in (0, 120, 240)] + [cyl(.045, .04, .025, 14, .004, 'plastic').rot('x', 90).tint((.4, .4, .4)).mv(cx, f - .005, z0 + Z / 2)]
    fan += [ringt(st, r, .0024 * th(st, 2.2), 'steel', 32, 4).rot('x', 90).mv(cx, f - .045 - .006 * (1 - (r / R) ** 2), z0 + Z / 2) for r in np.linspace(.05, R, pk(9, 5, 5) if not st.lod else 3)] + [wire([(cx + .03 * cos(a), f - .050, z0 + Z / 2 + .03 * sin(a)), (cx + R * cos(a), f - .040, z0 + Z / 2 + R * sin(a)), (cx + R * 1.03 * cos(a), f - .006, z0 + Z / 2 + R * 1.03 * sin(a))], .003 * th(st, 2), 4, 'steel') for a in np.arange(6) * pi / 3 + .2]
    fan += [bx(st, .004, D_ - .06, .010, .001, 'carpaint').tint(c * .7).mv(-W / 2 - .001, y, z0 + .08 + i * .026) for i in range(0 if st.lod else pk(16, 16, 8))]; u = join(body + fan); o.append(u if not H else u.mv(W / 2, 0, -z0).rot('y', -7).mv(-W / 2, 0, z0))
    for s in (-1, 1): x = s * .28; o += [bx(st, .035, .40, .035, .003, 'steel').mv(x, -.20, .055), bx(st, .035, .02, .30, .003, 'steel').mv(x, -.012, .0), rod(st, (x, -.36, .045), (x, -.02, -.13), .010, 'steel', 7), bx(st, .06, .05, .03, .006, 'rubber').mv(x, y + .09, .087), bx(st, .06, .05, .03, .006, 'rubber').mv(x, y - .09, .087)] if not (H and s < 0) else [bx(st, .035, .02, .30, .003, 'steel').mv(x, -.012, .0)]
    o += [pipe(st, [(W / 2 - .01, y + .06 + i * .03, z0 + .10 + i * .06), (W / 2 + .06, y + .06 + i * .03, z0 + .10 + i * .06), (W / 2 + .07, -.05 + i * .02, z0 + .05), (W / 2 + .07 + i * .012, -.028, -.30)], (.016, .011, .008)[i] * th(st), .05, 'plastic').tint(((.92, .9, .85), (.8, .8, .78), (.25, .25, .25))[i]) for i in range(3)]; p = weld(join(o)); p = p.mv(0, 0, .30); return fin(st, p + ivy2(st, [(-.5, -.03, .0), (-.4, -.1, .3), (-.36, -.42, .5), (.0, -.42, .7), (.3, -.38, .98)], 30, .006, 70, .07, .02), 42, .008, (0, 0), 1.5, drop=False)
@asset('WaterTank', 'Street', 'ถังเก็บน้ำสแตนเลส')
def watertank(st):
    H, SS = st.k == 'H', st.k == 'S'; pk = st.pick; R, Z = pk(.55, .55, .62), pk(1.35, 1.35, 1.20); z0 = .42; m = 'steel' if not SS else 'carpaint'; c = pk((1.25, 1.27, 1.3), (1, 1, 1), hexc('#dff3ee')); pr = [(.002, z0), (R * .96, z0), (R, z0 + .03)]; n = pk(7, 7, 4); h = Z / n
    for i in range(n): a = z0 + .04 + i * h; pr += [(R, a + h * .18), (R + .016 * pk(1, 1, 1.8), a + h * .34), (R + .016 * pk(1, 1, 1.8), a + h * .52), (R, a + h * .68)]
    zt = z0 + .04 + Z; pr += [(R, zt), (R * .97, zt + .03), (R * .80, zt + .10), (R * .42, zt + .165), (R * .40, zt + .168)]; o = [lathe(pr, st.n(40, 12), m, .006 if not st.lod else 0, False).tint(c), lathe([(R * .43, zt + .155), (R * .43, zt + .20), (R * .38, zt + .215), (R * .12, zt + .225), (.10, zt + .25), (.002, zt + .252)], st.n(28, 10), m, .004, False).tint(np.array(c) * .95), pipe(st, [(-.07, 0, zt + .24), (-.07, 0, zt + .29), (.07, 0, zt + .29), (.07, 0, zt + .24)], .008 * th(st), .02)]
    fr = R * .80; k = th(st, 1.5); lg = [(x * fr, y * fr) for x in (-1, 1) for y in (-1, 1)]; o += [bx(st, .05 * k, .05 * k, z0 - .02, .004, 'steel').tint((.55, .56, .55) if not SS else (.6, .7, 1)).mv(x, y, (z0 - .02) / 2) for x, y in lg] + [bx(st, 2 * fr + .05, .05 * k, .05 * k, .004, 'steel').tint((.55, .56, .55)).mv(0, y, z) for y in (-fr, 0, fr) for z in ((z0 - .03,) if y == 0 else (z0 - .03, .12))] + [bx(st, .05 * k, 2 * fr - .05, .05 * k, .004, 'steel').tint((.55, .56, .55)).mv(x, 0, z) for x in (-fr, fr) for z in (z0 - .031, .121)]
    o += [pipe(st, [(0, -R + .02, z0 + .12), (0, -R - .10, z0 + .12), (0, -R - .10, z0 - .20), (.35, -R - .10, z0 - .20), (.35, -R - .10, .02)], .018 * k, .035, 'plastic').tint(col(st, '#3a6fb0', '#6B3048')), lathe([(.028, 0), (.03, .02), (.03, .05), (.02, .06)], 10, 'steel', 0, False).rot('x', 90).mv(0, -R - .02, z0 + .12), bx(st, .07, .012, .016, .004, 'plastic').tint((.7, .1, .08)).mv(0, -R - .055, z0 + .165), pipe(st, [(.18, R * .9, .02), (.18, R + .06, .1), (.18, R + .06, zt - .06), (.18, R * .97, zt - .05)], .016 * k, .04, 'plastic').tint(col(st, '#3a6fb0', '#6B3048'))]
    return fin(st, join(o) + tuft(st, .6, 60, .36, 31) + ivy2(st, [(-.6, -.2, 0), (-.56, -.2, .5), (-.5, -.35, 1.1), (-.42, -.42, 1.7), (-.1, -.2, 2.0)], 31, .008, 60, .09, .02), 43, .014, (0, 4), 1.2)
@asset('SatelliteDish', 'Street', 'จานดาวเทียม')
def satdish(st):
    H, SS = st.k == 'H', st.k == 'S'; pk = st.pick; R = pk(.76, .76, .72); c = col(st, '#33383a', '#D9553F', '#2c2c2a'); n = pk(16, 16, 10); s = np.linspace(.12, 1, 8 if not st.lod else 4); z = lambda t: .42 * R * t * t; o = []; a = 2 * pi / n; g = RG(4)
    for i in range(n):                                                        # pressed mesh panels between ribs
        if H and i in (3, 4, 9): continue
        t = np.linspace(.012, 1 - .012, 4) * a + i * a; P = np.stack([np.stack([cos(q) * R * s, sin(q) * R * s, z(s)], 1) for q in t]); o.append(slab(P, .006 * th(st, 2), 'metal').tint(c * (1 + .10 * (i % 2))))
        L = A3([(cos(i * a) * R * q, sin(i * a) * R * q, z(q) - .008) for q in s]); o.append(wire(L, .009 * th(st, 1.6), st.n(5, 3), 'steel'))
    for q in (.40, .72, 1.0): o.append(ringt(st, R * q, .008 * th(st, 1.6) if q < 1 else .013 * th(st, 1.6), 'steel' if q < 1 else 'carpaint', 40, 5).tint(1 if q < 1 else c).mv(0, 0, z(q) - .008))
    o += [cyl(R * .125, R * .125, .03, 16, .004, 'steel').mv(0, 0, -.022)]; f = .80 * R; o += [wire([(cos(b) * R * .98, sin(b) * R * .98, z(1)), (cos(b) * .05, sin(b) * .05, f)], .008 * th(st, 1.6), 5, 'steel') for b in np.arange(3) * 2 * pi / 3 + .5] if not H else [wire([(cos(b) * R * .98, sin(b) * R * .98, z(1)), (cos(b) * .05 + .1, sin(b) * .05, f - .12)], .008, 5, 'steel') for b in (.5, 2.6)]
    lnb = join([cyl(.055, .055, .012, 16, .003, 'steel'), cyl(.030, .030, .07, 12, .004, 'steel').mv(0, 0, .01), soft(st, .06, .05, .09, .01, .012, 'plastic').tint((.85, .85, .8)).mv(0, 0, .115)]); o.append(lnb.mv(0, 0, f - .02) if not H else lnb.rot('x', 40).mv(.1, 0, f - .16)); d = join(o).rot('x', -90).rot('x', 0); d = d.rot('x', 90).rot('x', pk(48, 78, 48)); H0 = 1.20
    p = [d.mv(0, -.10, H0 + .06), cyl(.035 * th(st), .035 * th(st), H0, 14, .004, 'steel'), bx(st, .16, .20, .10, .01, 'steel').rot('x', 45).mv(0, -.03, H0 + .0), bx(st, .38, .38, .10, .015, 'concrete', True), bx(st, .22, .22, .014, .003, 'steel').mv(0, 0, .105), wire(catmull([(0, -.10, H0), (.05, .06, H0 - .15), (.04, .04, .7), (.04, .05, .16), (.2, .12, .11), (.30, .2, .01)], 6 >> st.lod), .006, 5, 'rubber')] + [rod(st, (cos(b) * .13, sin(b) * .13, .10), (cos(b) * .03, sin(b) * .03, .42), .011 * th(st), 'steel', 6) for b in np.arange(3) * 2 * pi / 3]
    return fin(st, join(p) + tuft(st, .25, 40, .3, 32) + ivy2(st, [(.2, .1, 0), (.05, .0, .5), (-.03, .04, 1.0), (-.2, -.1, 1.2), (-.5, -.2, 1.35)], 32, .006, 60, .08, .02), 44, .012, (0, 6), 1.5)
@asset('PlasticStool', 'Street', 'เก้าอี้พลาสติก')
def stool(st, c=None):
    p = stool_(st, c)
    if st.k == 'H': p = p.rot('z', -45).rot('y', 25).rot('z', 45); p = p.mv(0, 0, -p.v[:, 2].min())          # it leans on the stump of the broken leg
    return fin(st, p, 45, .006, (0, 0), 3, dust=.5)
def stool_(st, c=None, broken=True):
    """stacking stool: one moulded skin, four legs left standing between the arches, slot in the seat, bead round the edge"""
    H = st.k == 'H'; pk = st.pick; c = c if c is not None else col(st, '#c0161c', '#D9553F', '#6a2622'); h, a, b = pk(.44, .44, .42), pk(.128, .128, .150), pk(.178, .178, .200); t = .0045 * th(st, 2.2); o = []; m = 7 if not st.lod else 3
    f_ = np.linspace(0, pi, m + 2); s = np.r_[-1, -.93, -.80, -.64 * cos(f_), .80, .93] if not st.lod else np.r_[-1, -.84, -.64 * cos(f_), .84]; zb = np.r_[np.zeros(3 if not st.lod else 2), .315 * sin(f_) ** .62, np.zeros(2 if not st.lod else 1)]; S_ = np.concatenate([np.c_[s, 0 * s - 1] @ np.array([[cos(q), sin(q)], [-sin(q), cos(q)]]) for q in np.arange(4) * pi / 2]); Z_ = np.tile(np.clip(zb, 0, None), 4)
    def ring(r, q): p = S_ * np.asarray(r)[..., None]; k = np.clip(p, -(np.asarray(r) - q)[..., None], (np.asarray(r) - q)[..., None]); d = p - k; e = np.linalg.norm(d, axis=-1, keepdims=True); return k + d / np.maximum(e, 1e-9) * np.minimum(e, q)
    def skin(d):
        R = [np.c_[ring(np.full(len(S_), r - d), .034), np.full(len(S_), z - d)] for r, z in ((a - .013, h), (a - .003, h - .004), (a, h - .013), (a + .003, h - .062), (a + .009, h - .068))]
        for v in ((.12, .35, .65, 1.) if not st.lod else (.5, 1.)): z = h - .068 - (h - .068 - Z_) * v; r = b + (a + .009 - b) * (z / (h - .068)) - d; R.append(np.c_[ring(r, .034), z])
        return np.stack(R)
    O, I = skin(0), skin(t); go = agree(grid(O, 'plastic', wv=True), O - [0, 0, h * .6]); gi = agree(grid(I, 'plastic', wv=True), [0, 0, h * .6] - I).tint(.8)
    q = np.arctan2(S_[:, 1], S_[:, 0]); sl = np.c_[np.sign(cos(q)) * np.abs(cos(q)) ** .6 * .046, np.sign(sin(q)) * np.abs(sin(q)) ** .6 * .017]; top = np.stack([O[0], np.c_[(O[0][:, :2] + sl) / 2, np.full(len(q), h - .0025)], np.c_[sl * 1.12, np.full(len(q), h - .002)], np.c_[sl, np.full(len(q), h - .005)], np.c_[sl, np.full(len(q), h - .014)]]); gt = grid(top, 'plastic', wv=True); gt = gt if normals(gt)[:len(q), 2].sum() > 0 else gt.flip(); p = go + gi + gt; e = np.stack([O[-1], I[-1]]); ge = grid(e, 'plastic', wv=True); p = p + (ge if normals(ge)[:, 2].sum() < 0 else ge.flip())
    if H and broken: f = np.where(p.f < 0, p.f[:, [2]], p.f); X = p.v[f].mean(1); k = ~((X[:, 0] > .02) & (X[:, 1] > .02) & (X[:, 2] < .10 + .03 * sin(X[:, 0] * 90))); p = p.cp(f=p.f[k], uv=p.uv[k], m=p.m[k], v=np.c_[p.v[:, :2], np.where((p.v[:, 0] > .02) & (p.v[:, 1] > .02), np.maximum(p.v[:, 2], .10 + .03 * sin(p.v[:, 0] * 90)), p.v[:, 2])])
    if not st.lod: B = O[-1] + [0, 0, .004]; k = (B[:, 0] > .02) & (B[:, 1] > .02) & (B[:, 2] < .12); i = int(np.nonzero(k & ~np.roll(k, -1))[0][0]) + 1 if H and broken and k.any() else 0; B = np.roll(B, -i, 0)[~np.roll(k, -i)] if H and broken else B; o.append(wire(B, .0038 * th(st, 1.6), 5, 'plastic', closed=not (H and broken)))
    return (p + join(o) if o else p).tint(c)
@asset('PlasticTable', 'Street', 'โต๊ะพลาสติก')
def ptable(st):
    H, SS = st.k == 'H', st.k == 'S'; pk = st.pick; c = col(st, '#1f5f9a', '#1F8A86', '#2c4452'); W, h = pk(.80, .80, .84), .73; n = 6 if not st.lod else 2; S = [(W, .06, h), (W + .02, .07, h - .008), (W + .024, .07, h - .03), (W + .010, .066, h - .032), (W - .004, .06, h - .055), (W - .010, .05, h - .012)]; ring = np.stack([np.c_[rr(a, a, q, n), np.full(4 * (n + 1), z)] for a, q, z in S]); o = [orient(grid(ring, 'plastic', wv=True)), agree(ngon(ring[0], 'plastic'), (0, 0, 1.)), agree(ngon(ring[-1], 'plastic'), (0, 0, -1.))]
    for q in range(4): z = A3([h - .03, .36, .02, 0]); r = A3([W / 2 - .07, W / 2 - .035, W / 2 - .01, W / 2 - .01]); w = A3([.05, .042, .034, .032]) * pk(1, 1, 1.3); L = np.stack([np.stack([[a - e, a, zz], [a - e * .25, a, zz], [a, a - e * .25, zz], [a, a - e, zz], [a - e * .6, a - e * .6, zz]]) for a, e, zz in zip(r, w, z)]); leg = lambda a, b: (lambda K_: orient(grid(K_, 'plastic', wv=True)) + agree(ngon(K_[-1], 'plastic'), (0, 0, -1.)) + agree(ngon(K_[0], 'plastic'), (0, 0, 1.)))(np.stack([L[-1] + (L[0] - L[-1]) * f_ if f_ > .5 else np.array([[np.interp(f_ * L[0][0, 2], z[::-1], L[::-1, i_, j_]) for j_ in range(3)] for i_ in range(5)]) for f_ in np.linspace(a, b, 5)])); snap = H and q == 3; leg = orient(grid(L, 'plastic', wv=True)) + agree(ngon(L[-1], 'plastic'), (0, 0, -1.)) if not snap else leg(1., .43); o.append(leg.rot('z', 90 * q)); o.append(bx(st, W - .16, .012 * th(st), .05, .003, 'plastic').mv(0, -W / 2 + .075, h - .05).rot('z', 90 * q))
    o += [cyl(.022, .022, .003, 14, 0, 'rubber').mv(0, 0, h + .0005) if not SS else Part()]; p = join(o).tint(c)
    if not H: p = p + napkins(st).mv(.12, .18, h) + condiments(st).mv(-.14, .18, h)
    else:                                                                     # one leg has snapped: the table rests on the stump, its things lie beside it
        p = rest(p.rot('z', -45).rot('x', 29).rot('z', 45)); ln = .30; bit = loft([(.017, 0), (.018, ln * .5), (.020, ln - .03), (.011, ln)], 'square', b=.004, m='plastic', r=0).tint(c); p = p + rest(bit.rot('y', 88)).rot('z', 35).mv(.18, -.62, 0) + rest(napkins(st).rot('x', 90)).rot('z', 60).mv(.66, -.34, 0) + rest(cup_(st, .034, .07, hexc('#8f8a7c')).rot('y', 94)).rot('z', 200).mv(.44, -.70, 0) + candle(st, .013, .045, hexc('#c8b890'), True, 4).mv(.02, -.66, 0) + tuft(st, .42, 30, .22, 12)
    return fin(st, p, 46, .010, (0, 0), 2.2, drop=True)
def condiments(st):
    """four little pots of seasoning in a wire caddy"""
    k = th(st); o = [bx(st, .15, .15, .006, .002, 'steel').mv(0, 0, .004), pipe(st, [(0, -.075, .0), (0, -.075, .13), (0, .075, .13), (0, .075, 0)], .003 * k, .02)]
    for i, c in enumerate(('#a3200f', '#e8e4da', '#7a4a1e', '#c96a1a')): x, y = (i % 2 - .5) * .072, (i // 2 - .5) * .072; o += [lathe([(.002, .008), (.026, .008), (.031, .02), (.032, .055), (.029, .055), (.028, .044), (.002, .044)], max(9, st.n(14)), 'ceramic', 0, False).mv(x, y, 0), cyl(.0275, .0275, .003, 9, 0, 'crust').tint(col(st, c, ('#D9553F', '#F6E7CF', '#6B3048', '#D8A23C')[i])).mv(x, y, .043), rod(st, (x, y, .045), (x + .022, y + .016, .092), .0018 * k, 'steel', 4)]
    return join(o)
def napkins(st): return lathe([(.002, 0), (.05, 0), (.052, .01), (.05, .10), (.046, .10), (.045, .02)], max(9, st.n(16)), 'plastic', .003, False).tint(col(st, '#2f8a5a', '#D8A23C')) + lathe([(.038, .02), (.038, .115), (.012, .115), (.012, .03)], max(9, st.n(14)), 'paper', 0, False)
@asset('WoodStoolTable', 'Street', 'โต๊ะและม้านั่งไม้')
def woodset(st):
    H, SS = st.k == 'H', st.k == 'S'; pk = st.pick; k = th(st, 1.4); g = RG(151); o = []
    def tab(W, D_, h, n, leg, seed=0):
        q = []; w = W / n
        for i in range(n): q.append(bx(st, w - .006, D_, .034 * k, .006, 'teak', grain=1).tint(st.tints(1, .16)[0]).mv(-W / 2 + (i + .5) * w, g.normal() * pk(.002, .012, .001), h - .017 * k)) if not (H and seed == 1 and i == 1) else None
        lx, ly = W / 2 - .055, D_ / 2 - .06; q += [beam((x * (lx - .012), y * (ly - .012), h - .03), (x * lx, y * ly, 0), leg * k, leg * k, .006 * st.bev, 'teak').tint(st.tints(1, .1)[0]) for x in (-1, 1) for y in (-1, 1)]; q += [bx(st, 2 * lx, .026 * k, .06, .004, 'teak').mv(0, y * (ly - .008), h - .065 * k) for y in (-1, 1)] + [bx(st, .026 * k, 2 * ly, .06, .004, 'teak').mv(x * (lx - .008), 0, h - .066 * k) for x in (-1, 1)] + [bx(st, .022 * k, 2 * ly, .035, .004, 'teak').mv(x * (lx - .0), 0, h * .32) for x in (-1, 1)] + [bx(st, 2 * lx, .022 * k, .035, .004, 'teak').mv(0, 0, h * .32)]; return join([a for a in q if a is not None])
    o.append(tab(1.10, .62, .70, pk(6, 6, 4), .055)); s1, s2 = tab(.36, .30, .42, 3, .042, 0), tab(.36, .30, .42, 3, .042, 1); o += [s1.mv(-.28, -.62, 0), (s2.rot('z', 8).mv(.30, -.66, 0) if not H else s2.rot('y', 90).rot('z', 30).mv(.45, -.75, .16)), s2.rot('z', -4).mv(-.26, .60, 0), s1.mv(.30, .58, 0)]; T = .70
    o += [condiments(st).mv(.34, .12, T), cup_(st, .034, .07, col(st, '#cfe0d2', '#F6E7CF')).mv(-.20, -.10, T), cup_(st, .034, .07, col(st, '#cfe0d2', '#F6E7CF')).mv(-.33, .06, T)] if not H else [cup_(st, .034, .07).rot('y', 90).mv(-.2, -.1, T + .034)]; return fin(st, join(o) + tuft(st, .55, 40, .28, 33) + ivy2(st, [(.6, .3, 0), (.5, .28, .4), (.3, .2, .74), (-.1, .1, .73), (-.3, -.1, .74)], 33, .006, 60, .07, .01), 47, .008, (0, 0), 2)
def cup_(st, r=.035, h=.075, c=(1, 1, 1), m='ceramic', fill=None): 
    t = r * .09; o = [lathe([(.002, .004), (r * .60, 0), (r * .70, .003), (r * .92, h * .5), (r, h - t * .5), (r - t * .5, h), (r - t, h - t * .5), (r * .92 - t, h * .5), (r * .58, .008), (.002, .008)], max(9, st.n(18)), m, 0, False).tint(c)]; o.append(cyl(r * .90, r * .90, .002, 12, 0, 'ceramic').tint(fill).mv(0, 0, h * .78)) if fill is not None else 0; return join(o)
@asset('Parasol', 'Street', 'ร่มแม่ค้า')
def parasol(st):
    H, SS = st.k == 'H', st.k == 'S'; pk = st.pick; c = [col(st, q) for q in ('#b3221c', '#e6d9ba', '#20567e', '#e6d9ba', '#c98a1c', '#e6d9ba', '#1f6a45', '#e6d9ba')] if not SS else [hexc('#D9553F'), hexc('#F6E7CF')]; o = [canopy(st, pk(1.42, 1.42, 1.40), pk(2.02, 2.02, 1.92), 8, pk(.42, .42, .56), c, 'cloth', pk(.13, .13, .18), .05, .021 * th(st, 1.6), hole=(2, 3) if H else None, sub=6)]
    if H: a = np.linspace(0, 1, 6); o.append(slab(np.stack([np.stack([(.55 + .22 * b) * cos(1.4 + b * .3) + .02 * sin(a * 8), (.55 + .22 * b) * sin(1.4 + b * .3) + .03 * a, 2.22 - a * (.9 + .3 * b)], 1) for b in (0, .5, 1)]), .005, 'cloth').tint(c[2]))
    o += [lathe([(.002, 0), (.26, 0), (.27, .02), (.27, .10), (.24, .13), (.06, .15), (.045, .26), (.030, .26)], st.n(28, 10), 'concrete', .008 * st.bev, False), ringt(st, .034 * th(st, 1.4), .007, 'steel', 14, 5).mv(0, 0, .24), rod(st, (.03, 0, .21), (.085, 0, .21), .008, 'steel', 7)]; return fin(st, join(o) + tuft(st, .3, 44, .3, 34), 48, .012, (0, 7), 1.2)
def crate_(st, W=.52, D_=.36, h=.28, c=(1, 1, 1)):
    """plastic crate with slots"""
    pk = st.pick; t = .008 * th(st, 2); o = [bx(st, W - .02, D_ - .02, .010, .002, 'plastic').mv(0, 0, .012)]
    for w, off, rz in ((W, D_ / 2, 0), (D_, W / 2, 90)):
        for s in (0, 180):
            q = [bx(st, w - .004, t, .05, .002, 'plastic').mv(0, -off + t / 2, .025), bx(st, w, t * 1.8, .045, .003, 'plastic').mv(0, -off + t * .5, h - .0225)] + ([bx(st, w - .004, t * .9, .022, .002, 'plastic').mv(0, -off + t / 2, z) for z in np.linspace(.09, h - .08, pk(3, 3, 1))]) + [bx(st, .022 * th(st, 1.5), t * 1.5, h - .02, .002, 'plastic').mv(x, -off + t / 2, h / 2) for x in np.linspace(-w / 2 + .02, w / 2 - .02, pk(5, 5, 4) if w == W else pk(4, 4, 3))]; o.append(join(q).rot('z', rz + s))
    return join(o).tint(c)
@asset('CrateStack', 'Street', 'ลังซ้อนกัน')
def crates(st):
    H, SS = st.k == 'H', st.k == 'S'; pk = st.pick; g = RG(161); o = []; cs = [('#b3221c', '#D9553F'), ('#1f4f8c', '#1F8A86'), ('#c98a1c', '#D8A23C'), ('#1f6a45', '#6B3048')]; h = .28
    for i, (x, y, z, c, a) in enumerate(((-.42, 0, 0, 0, 2), (-.42, .0, 1, 1, -3), (-.41, .01, 2, 0, 5), (.20, .02, 0, 2, -4), (.21, .0, 1, 3, 3))): q = crate_(st, .52, .36, h, col(st, *cs[c])); q = q.rot('z', a) if not (H and i in (2, 4)) else q.rot('x', 72 if i == 2 else 0).rot('z', 35).mv(.3 if i == 2 else 0, -.55 if i == 2 else 0, -.56 + .19 if i == 2 else -.01); o.append(q.mv(x, y, z * (h - .004)))
    B = [bottle(st, .032, .25, col(st, '#4a2a14', '#6B3048'), (.8, .7, .2)), bottle(st, .032, .25, col(st, '#2a5a34', '#1F8A86'), (.8, .1, .1))]
    for i in range(6 if not st.lod else 3):
        for j in range(4 if not st.lod else 2):
            if g.random() < pk(.15, .5, .1): continue
            o.append(B[(i + j) % 2].mv(.21 + (i - 2.5) * .078 * (1 if not st.lod else 2), (j - 1.5) * .078, h + .012))
    q = []; w = .50                                                             # a wooden fruit box next to them
    for s in (-1, 1): q += [bx(st, w, .010 * th(st, 1.8), .075, .002, 'teak').tint(st.tints(1, .15)[0] * (1.5, 1.4, 1.2)).mv(0, s * .16, z) for z in (.05, .14, .23)] + [bx(st, .010 * th(st, 1.8), .32, .075, .002, 'teak').tint(st.tints(1, .15)[0] * (1.5, 1.4, 1.2)).mv(s * w / 2, 0, z) for z in (.05, .14, .23)] + [bx(st, .028, .028, .27, .003, 'teak').mv(s * (w / 2 - .02), t * .14, .135) for t in (-1, 1)]
    q += [bx(st, w, .072, .008, .001, 'teak').tint((1.4, 1.3, 1.1)).mv(0, y, .012) for y in (-.12, -.04, .04, .12)]; o.append(join(q).rot('z', -12).mv(.86, -.02, 0)); return fin(st, join(o) + tuft(st, .5, 40, .28, 35).sc(1.7, .7, 1), 49, .006, (0, 0), 2)
@asset('OilDrum', 'Street', 'ถังน้ำมัน 200 ลิตร')
def drum(st): return fin(st, drum_(st, col(st, '#1d4f74', '#1F8A86', '#33414a')) + tuft(st, .32, 40, .28, 36), 50, .022, (3, -4), 2.5)
def drum_(st, c, open_=False):
    pk = st.pick; R, Z = .29, pk(.88, .88, .82); k = pk(1, 1, 1.9); pr = [(.002, .012), (R * .95, .012), (R * .96, 0), (R + .008 * k, .0), (R + .008 * k, .018), (R, .026)]
    for z in (.33, .66): pr += [(R, Z * z - .03 * k), (R + .012 * k, Z * z - .008), (R + .012 * k, Z * z + .008), (R, Z * z + .03 * k)]
    pr += [(R, Z - .026), (R + .008 * k, Z - .018), (R + .008 * k, Z), (R * .96, Z), (R * .95, Z - .014)] + ([(.002, Z - .014)] if not open_ else [(R * .95, .03), (.002, .03)]); o = [lathe(pr, st.n(36, 10), 'carpaint', 0, False).tint(c)]
    if not open_: o += [cyl(.032, .032, .014, 12, .003, 'steel').mv(.17, .05, Z - .014), cyl(.018, .018, .012, 10, .003, 'steel').mv(-.18, -.06, Z - .014), ringt(st, .042, .004 * k, 'carpaint', 18, 5).tint(c).mv(.17, .05, Z - .013), ringt(st, .026, .004 * k, 'carpaint', 14, 5).tint(c).mv(-.18, -.06, Z - .013), bx(st, .05, .010, .012, .002, 'steel').mv(.17, .05, Z + .002)] + [rod(st, (-.10, y, Z - .013), (.10, y, Z - .013), .0035 * k, 'carpaint', 5).tint(c) for y in (-.12, .16)]
    w_ = col(st, '#e6dfcf', '#F6E7CF', '#8f8a7c'); n_ = st.n(36, 10); o += [lathe([(R + .0012, Z * .42), (R + .0014, Z * .43), (R + .0014, Z * .565), (R + .0012, Z * .575)], n_, 'carpaint', 0, False).tint(w_)]
    return join(o)
@asset('Pallet', 'Street', 'พาเลทไม้')
def pallet(st):
    H, SS = st.k == 'H', st.k == 'S'; pk = st.pick; g = RG(171); k = th(st, 1.5); o = []; n = pk(7, 7, 5); L, W = 1.2, 1.0; w = pk(.10, .10, .15); T = lambda: st.tints(1, .18)[0] * pk((1.35, 1.3, 1.2), (1, 1, 1), (1.3, 1.1, 1))
    for i in range(n):
        if H and i in (2,): continue
        x = -L / 2 + w / 2 + i * (L - w) / (n - 1); b = bx(st, w, W * (1 if not (H and i == 4) else .6), .020 * k, .004, 'teak', grain=1).uvm(1, o=tuple(g.random(2))).tint(T()); o.append(b.rot('z', g.normal() * pk(.2, 1.5, 0)).mv(x, 0 if not (H and i == 4) else -.2, .134 + .010 * (k - 1)))
    for y in (-W / 2 + .05, 0, W / 2 - .05): o += [bx(st, L, .095, .020 * k, .004, 'teak', grain=0).tint(T()).mv(0, y, .113), bx(st, L, .095, .020 * k, .004, 'teak', grain=0).tint(T()).mv(0, y, .010 * k)] + [bx(st, .13, .095, .085, .005, 'teak').tint(T()).mv(x, y, .061) for x in (-L / 2 + .065, 0, L / 2 - .065)]
    o += [arr(cyl(.004, .004, .002, 9, 0, 'steel'), None, A3([(-L / 2 + w / 2 + i * (L - w) / (n - 1) + d, y, .1445) for i in range(n) for y in (-W / 2 + .05, 0, W / 2 - .05) for d in (-.02, .02) if not (H and i in (2, 4))]))] if not st.lod and not SS else []; return fin(st, join(o) + tuft(st, .62, 40, .25, 37), 51, .008, (0, 0), 2)
@asset('FenceBamboo', 'Street', 'รั้วไม้ไผ่', module='2 m along x')
def fencebamboo(st):
    H, SS = st.k == 'H', st.k == 'S'; pk = st.pick; g = RG(181); o = []; k = pk(1, 1, 1.5); n = pk(18, 18, 11); r = .026 * k
    for x in (-.98, .02): o.append(bamboo(st, (x, .05 * k, 0), (x, .05 * k, 1.32), .042 * k, seed=int(x * 9) + 20, n=11).tint(st.tints(1, .12)[0]))
    for i in range(n):
        if H and g.random() < .16: continue
        x = -1 + (i + .5) * 2 / n; h = 1.12 + (.10 if i % 2 else 0) + g.normal() * pk(.02, .07, 0); o.append(bamboo(st, (x, -.0, .0), (x + g.normal() * pk(.006, .035, .002), 0, h - (.5 if H and i in (6, 7) else 0)), r * (1 + g.normal() * .08), seed=i, n=8).tint(st.tints(1, .18, .05)[0]))
    for z in (.30, .92): o.append(bamboo(st, (-1, .045 * k, z), (1, .045 * k, z + pk(0, .03, 0)), .024 * k, seed=int(z * 10) + 60).tint(st.tints(1, .12)[0]))
    if not st.lod:
        for i in range(n):
            for z in (.30, .92): x = -1 + (i + .5) * 2 / n; q = np.linspace(0, 2 * pi, 9)[:-1]; o.append(wire(np.stack([x + (.014 * k) * np.sign(cos(q)) * .8, .022 * k + .056 * k * sin(q), z + (.030 * k) * cos(q)], 1), .0035 * th(st, 1.8), 3, 'weave', closed=True).tint((.6, .5, .35))) if g.random() > pk(0, .4, 0) else None
    return fin(st, join([a for a in o if a is not None]) + tuft(st, .4, 60, .34, 38).sc(2.2, .5, 1) + ivy2(st, [(-.9, 0, 0), (-.7, -.03, .5), (-.4, -.03, .95), (.1, -.03, 1.1), (.5, -.03, 1.0)], 34, .007, 70, .08, .02), 52, .006, (2, 0), 1.6, mid_=False, toon=None)
@asset('FenceIron', 'Street', 'รั้วเหล็กดัด', module='2 m along x')
def fenceiron(st):
    H, SS = st.k == 'H', st.k == 'S'; pk = st.pick; c = col(st, '#17332c', '#6B3048', '#20251f'); k = pk(1, 1, 1.6); m = 'carpaint'; o = [bx(st, 2.0, .16, .22, .012, 'concrete', True)]; g = RG(191); n = pk(14, 14, 9); o += [bx(st, .06 * k, .06 * k, 1.42, .006, m).tint(c).mv(-.97, 0, .22 + .71), lathe([(.045 * k, 0), (.045 * k, .02), (.02 * k, .035), (.036 * k, .07), (.02 * k, .105), (.002, .13)], 12, 'gilt', 0, False).mv(-.97, 0, 1.64)]
    for z in (.34, 1.16, 1.36): o.append(bx(st, 2.0, .022 * k, .036 * k, .004, m).tint(c).mv(0, 0, z))
    for i in range(n):
        x = -1 + (i + 1) * 2 / (n + 1); hh = 1.50 + (.08 if i % 2 else 0)
        if H and i in (4, 9): continue
        b = bx(st, .016 * k, .016 * k, hh - .24, .002, m).mv(0, 0, .22 + (hh - .24) / 2).tint(c) + K.leaf(.13 * pk(1, 1, 1.2), .055 * k, .014 * k, 'gilt', 0).mv(0, 0, hh - .03); o.append(b.rot('y', pk(0, g.normal() * 2, 0)).mv(x, 0, 0))
        if i % 2 == 0 and i + 1 < n and not st.lod: w = 2 / (n + 1); o += [ringt(st, w * .36, .007 * k, m, 20, 5, ax='y').tint(c).mv(x + w / 2, 0, 1.26)]
    sc = lambda s, x: wire(np.c_[x + s * (a_ := np.linspace(0, 1, 26), .085 * (1 - a_ * .75) * cos(a_ * 8.5))[1] - s * .085, 0 * a_, .75 + .11 * (1 - a_ * .75) * sin(a_ * 8.5)], .007 * k, st.n(6, 3), m).tint(c); o += [sc(s, x) for x in np.linspace(-.6, .75, 3 if not st.lod else 0) for s in (-1, 1)] if not SS else []
    return fin(st, join(o) + tuft(st, .4, 60, .32, 39).sc(2.2, .5, 1) + ivy2(st, [(.9, 0, 0), (.7, -.03, .5), (.5, -.03, 1.0), (.1, -.03, 1.36), (-.5, -.03, 1.3)], 35, .007, 70, .09, .02), 53, .006, (1.5, 0), 1.2, toon=None)
@asset('PotLarge', 'Street', 'โอ่งมังกร')
def ong(st):
    """big glazed water jar with raised dragon band, wooden lid and dipper"""
    H, SS = st.k == 'H', st.k == 'S'; pk = st.pick; f = pk(1, 1, 1.12); Z = pk(.92, .92, .86); p = [(.002, .02), (.20, .0), (.215, .02), (.27, .16), (.345, .38), (.365, .54), (.335, .70), (.27, .80), (.245, .835), (.262, .86), (.285, .875), (.285, .905), (.262, .92), (.240, .905), (.238, .84), (.30, .70), (.33, .54), (.31, .38), (.19, .05), (.002, .05)]; q = A3(p); q = np.c_[q[:, 0] * f, q[:, 1] * Z / .92]; m = st.n(36, 12); lo = fillet(q, .03 if not st.lod else 0.001, 3 if not st.lod else 1); o = [lathe(lo, m, 'ceramic', 0, False).tint(lambda v: hexc(pk('#6b3a18', '#4a3a2a', '#F08A5D')) * np.clip(.75 + .55 * np.clip((v[:, 2:] - .1) / .5, 0, 1) + .22 * vnoise(np.c_[v[:, :2] * 6, v[:, 2:] * 1.2], 1, 5)[:, None], .4, 1.6))]
    yel = col(st, '#c79a44', '#D8A23C'); rad = lambda z: np.interp(z, q[4:9, 1], q[4:9, 0]); 
    for z in (.74, .36): r = float(np.interp(z * Z / .92, q[3:9, 1], q[3:9, 0])); o.append(ringt(st, r + .002, .008 * pk(1, 1, 1.6), 'ceramic', 44, 6).tint(yel).mv(0, 0, z * Z / .92))
    if not st.lod:                                                            # sprigged dragon: wave body, legs, head, clouds
        for s in range(2):
            t = np.linspace(0, 1, 44); a = s * pi + .3 + t * 2.4; z = (.55 + .055 * sin(t * 15)) * Z / .92; r = np.interp(z, q[3:9, 1], q[3:9, 0]) + .004; w = .017 * pk(1, 1, 1.3) * np.interp(t, [0, .1, .75, 1], [.7, 1.1, .9, .15]); o.append(wire(np.stack([cos(a) * r, sin(a) * r, z], 1), w, 7, 'ceramic').tint(yel)); lf = K.leaf(.045, .024, .010, 'ceramic', .4)
            for i in range(2, 42, 3): n_ = A3([cos(a[i]), sin(a[i]), 0]); X = nz(np.cross((0, 0, 1.), n_)); o.append(lf.rot('x', -20).T(M4(np.stack([X, n_, A3([0, 0, 1.])], 1), A3([cos(a[i]) * r[i], sin(a[i]) * r[i], z[i] + w[i] * .7]))).tint(yel))
            n_ = A3([cos(a[0]), sin(a[0]), 0]); hc = A3([cos(a[0] - .07) * (r[0] + .004), sin(a[0] - .07) * (r[0] + .004), z[0] + .012]); o += [ball(st, .026, 'ceramic', 10, .85).tint(yel).mv(*hc), *[K.horn(np.array([hc, hc + A3([0, 0, .03]) + n_ * .01, hc + A3([.02 * k_, .02 * k_, .062])]), A3([.007, .006, .001]), 'ceramic', .8).tint(yel) for k_ in (-1, 1)]]
    if not H: o += [cyl(.292 * f, .292 * f, .022, st.n(36, 10), .004, 'teak').mv(0, 0, .925 * Z / .92 + .0), bx(st, .05, .34, .022, .004, 'teak').mv(0, 0, .925 * Z / .92 + .033), (lathe([(.002, 0), (.055, .0), (.065, .02), (.070, .075), (.066, .075), (.060, .02), (.002, .006)], 16, 'steel', 0, False) + rod(st, (.065, 0, .06), (.23, 0, .085), .006 * th(st), 'teak', 7)).mv(-.10, .13, .925 * Z / .92 + .022)]
    else: o += [cyl(.235 * f, .235 * f, .004, st.n(30, 10), 0, 'water').mv(0, 0, .60), cyl(.292, .292, .022, st.n(36, 10), .004, 'teak').rot('x', 74).rot('z', 20).mv(.30, -.24, .29)]
    return fin(st, join(o) + tuft(st, .34, 50, .3, 40), 54, .006, (0, 5), 2)
def pot(st, r, h, m='clay', c=(1, 1, 1), rim=.10, soil_=True, n=26, belly=0., foot=.68):
    q = [(.002, .006), (r * foot * .9, 0), (r * foot, .01), (r * (foot + (1 - foot) * .55 + belly), h * .5), (r * .96, h * .82), (r * 1.06, h * .84), (r * 1.06, h), (r * .94, h), (r * .90, h * .84), (.002, h * .84)]; o = [lathe(q, max(9, st.n(n)), m, .004 * st.bev if not st.lod else 0, False).tint(c)]; o += [cyl(r * .90, r * .90, .006, 16, 0, 'soil').mv(0, 0, h * .84)] if soil_ else []; return join(o)
def plant(st, kind, s=1., seed=0):
    """pot plants from modelled leaves: 0 dracaena, 1 broad leaves, 2 fern, 3 bush with flowers, 4 snake plant"""
    H, SS = st.k == 'H', st.k == 'S'; g = RG(seed + 11); o = []; dead = H; gr = lambda: st.tints(1, .2, .06)[0] * (st.pick((1, 1, 1), (.9, .75, .5), (1, 1, 1))); q = (1, .5, .3)[st.lod]; k = st.pick(1, .55, .62) * q; dr = st.pick(0, 55, 0)
    if kind == 0:
        o.append(wire([(0, 0, 0), (.02, .01, .35 * s), (0, 0, .62 * s)], A3([.018, .015, .012]) * th(st, 1.6), st.n(8, 4), 'bark')); n = int(34 * k)
        for i in range(n): a = i * 137.5; L = s * (.42 - .12 * i / n); o.append(blade(L, .045 * s * st.pick(1, 1, 1.6), 1.1 + .5 * g.random(), n=6 >> st.lod, fold=.2, t=.003).tint(gr()).rot('y', -(28 + 45 * i / n) + dr).rot('z', a).mv(0, 0, (.42 + .20 * i / n) * s))
    if kind == 1:
        for i in range(int(13 * k)): a = i * 137.5; h = s * (.16 + .40 * i / 13 / k); r = .14 * s * (1 - .4 * i / 13 / k); p = A3([cos(np.radians(a)) * r, sin(np.radians(a)) * r, h]); o += [wire(catmull([(0, 0, 0), p * [.3, .3, .7], p], 4), .0045 * th(st, 1.8), 4, 'bananaleaf').tint(gr()), blade(.26 * s, .17 * s * st.pick(1, .7, 1.1), .9, n=7 >> st.lod, fold=.14, t=.003, base=.5).tint(gr()).rot('y', -18 + dr).rot('z', a).mv(*p)]
    if kind == 2:
        for i in range(int(16 * k)):
            a = g.random() * 360; L = s * (.34 + .16 * g.random()); c = catmull([(0, 0, 0), (L * .35, 0, L * .45), (L * .8, 0, L * .42), (L * 1.05, 0, L * .05)], 5); f = [wire(c, .0022 * th(st, 2), 3, 'bananaleaf')]; lf = blade(.075 * s, .022 * s * st.pick(1, 1, 1.7), .5, n=2, fold=.1, t=.002)
            for j in range(3, len(c) - 1, 1 if not SS else 2): e = 1.1 - .8 * j / len(c); f += [lf.sc(e).rot('z', s_ * 75).mv(*c[j]) for s_ in (-1, 1)]
            o.append(join(f).tint(gr()).rot('z', a))
    if kind == 3:
        n = int(90 * k); d = nz(g.normal(size=(n, 3)) + [0, 0, .5]); P = d * .17 * s * (.6 + .4 * g.random((n, 1))) + [0, 0, .24 * s]; lf = blade(1, .62, .7, n=3, fold=.2, t=.02); R = np.stack([frame(q_) @ rotm('y', -60) for q_ in d]); o += [arr(lf, R, P, np.full((n, 3), .075 * s * st.pick(1, .8, 1.5)), st.tints(n, .25, .08) * (st.pick((1, 1, 1), (.9, .75, .5), (1, 1, 1))))] + [wire([(0, 0, 0), P[i] * [.4, .4, .6], P[i]], .004 * th(st), 4, 'bark') for i in range(0, n, 6)]; m = int(26 * k); d = nz(g.normal(size=(m, 3)) + [0, -.3, .9]); o.append(heads(st, d * .20 * s + [0, 0, .24 * s], d, .026 * s * st.pick(1, .9, 1.6), 0, col(st, '#d0386a', '#E8694A', '#5a3a34'), seed))
    if kind == 4:
        for i in range(int(15 * k)): a = g.random() * 6.28; r = .05 * s * g.random() ** .5; o.append(blade(s * (.34 + .22 * g.random()), .055 * s * st.pick(1, 1, 1.4), .12 + .2 * g.random() + (1.2 if dead and i % 3 == 0 else 0), n=6 >> st.lod, fold=.35, t=.004, base=.7).tint(gr() * (.85, 1.0, .8)).rot('y', -80 + 14 * g.random()).rot('z', math.degrees(a)).mv(r * cos(a), r * sin(a), 0))
    return join(o)
@asset('PotPlants', 'Street', 'กระถางต้นไม้')
def potplants(st):
    H, SS = st.k == 'H', st.k == 'S'; L = [(-.78, .05, .16, .24, 'clay', '#ffffff', '#ffffff', 0, 1.), (-.30, -.12, .13, .18, 'ceramic', '#2c5a7a', '#1F8A86', 3, .95), (.14, .08, .19, .30, 'ceramic', '#6b3a1c', '#D9553F', 1, 1.25), (.60, -.10, .12, .17, 'clay', '#ffffff', '#ffffff', 2, .9), (.98, .06, .14, .22, 'concrete', '#ffffff', '#D8A23C', 4, 1.15)]; o = []
    for i, (x, y, r, h, m, c, cs, kd, s) in enumerate(L):
        p = pot(st, r * st.pick(1, 1, 1.1), h, m, col(st, c, cs, '#a09a90'), belly=.06 if m == 'ceramic' else 0); q = plant(st, kd, s, i).mv(0, 0, h * .84); q = q.cp(v=np.c_[q.v[:, :2], np.maximum(q.v[:, 2], .004)]); u = p + q + lathe([(.002, 0), (r * .95, 0), (r * 1.05, .02), (r * 1.0, .02), (r * .9, .008), (.002, .008)], max(9, st.n(20)), 'clay', 0, False); o.append(u.mv(x, y, 0) if not (H and i == 1) else rest(u.rot('x', 84).rot('z', 25)).mv(x, y - .05, 0))
    return fin(st, join(o) + tuft(st, .4, 50, .26, 41).sc(2.2, .5, 1), 55, 0, (0, 0))
# ------------------------------------------------------------------ fruit and vegetables
def orb(st, prof, n=10, m='rind', c=(1, 1, 1), c2=None, top=.7):
    """lathe fruit with the tint running from c (body) to c2 (at the stem)"""
    p = lathe(prof, max(6, n), m, 0, False); z = p.v[:, 2]; t = np.clip((z - z.min()) / max(np.ptp(z), 1e-6), 0, 1); return p.tint(c) if c2 is None else p.tint(lambda v: A3([c]) * (1 - sstep(top, 1, t))[:, None] + A3([c2]) * sstep(top, 1, t)[:, None])
def egg(r, h, k=.0, n=7): a = np.linspace(-pi / 2, pi / 2, n); q = np.stack([cos(a) * r * (1 - k * sin(a)), h / 2 + sin(a) * h / 2], 1); q[[0, -1], 0] = .0008; return q
def fruit(st, kind, lo=True):
    """one piece, foot at z=0. lo: cheap version for piles"""
    S = st.k == 'S'; H = st.k == 'H'; lo = lo or st.lod > 0; n, k = (7, 5) if lo else (18, 11); C_ = lambda a, b: col(st, a, b); g = RG(len(kind)); bad = .62 if H else 1.
    if kind == 'orange': return orb(st, egg(.036, .066, 0, k), n, 'rind', C_('#e8851c', '#F08A5D') * bad, C_('#c9a02c', '#D8A23C'), .85) + (cyl(.004, .003, .004, 9, 0, 'bark').mv(0, 0, .064) if not lo else Part())
    if kind == 'lime': return orb(st, egg(.024, .052, 0, k), n, 'rind', C_('#5f8f26', '#8fae4c') * bad, C_('#8fae3c', '#b4c870'))
    if kind == 'mangosteen': return orb(st, egg(.031, .054, 0, k), n, 'rind', C_('#3a1426', '#6B3048') * bad, C_('#6a8a3a', '#b4c870') if lo else None, .93) + join([] if lo else [blade(.022, .022, .8, 'rind', 2, .1, t=.002).tint(C_('#6a8a3a', '#b4c870') * bad).rot('y', -8).rot('z', a).mv(0, 0, .053) for a in (0, 90, 180, 270)])
    if kind == 'mango': p = orb(st, egg(.036, .108, .16, k + 2), n, 'rind', C_('#e0a21c', '#D8A23C') * bad, C_('#8a9a30', '#E8694A'), .55); z = p.v[:, 2]; p = p.cp(v=np.stack([p.v[:, 0] * .84 + .012 * (z / .108) ** 2, p.v[:, 1], z], 1)); return p.rot('y', 90).mv(-.054, 0, .031) + (wire([(.052, 0, .033), (.062, 0, .038)], .0025, 4, 'bark') if not lo else Part())
    if kind == 'melon': p = orb(st, egg(.12, .25, 0, k + 2), max(n, 12), 'rind', (1, 1, 1)); a = np.arctan2(p.v[:, 1], p.v[:, 0]); s = (np.floor(a / (2 * pi) * 12) % 2)[:, None]; return p.tint((C_('#2c5a2a', '#1F8A86')[None] * s + C_('#6f9440', '#b4c870')[None] * (1 - s)) * bad).rot('y', 90).mv(-.125, 0, .12)
    if kind == 'dragon':
        p = orb(st, egg(.044, .115, .05, k + 1), n, 'rind', C_('#c22a62', '#E8694A') * bad, C_('#d85a86', '#F08A5D')); m = 6 if lo else 22; o = [p]
        for i in range(m): t = (i + .7) / m; a = i * 137.5; r = .044 * sin(pi * np.clip(t * .92 + .06, 0, 1)) ** .8; o.append(blade(.034 if t < .8 else .05, .020, -.5, 'rind', 2, .2, t=.002, base=.9).tint(C_('#b8325a', '#D9553F') * .6 * bad + C_('#7f9a3a', '#b4c870') * .4).rot('y', -62 + 20 * t).rot('z', a).mv(cos(np.radians(a)) * r * .96, sin(np.radians(a)) * r * .96, .115 * t))
        return join(o)
    if kind == 'pineapple':
        h, r = .20, .062; o = [orb(st, egg(r * .95, h, .02, k + 1), n, 'rind', C_('#a8741c', '#D8A23C') * bad, C_('#7a7a2a', '#8fae4c'), .5)]; m = 40 if lo else 110; i = np.arange(m) + .5; z = i / m; a = i * 2.39996; rr_ = r * sin(pi * (z * .92 + .04)) ** .55; d = np.stack([cos(a), sin(a), 1.1 * (z - .5)], 1); P = np.stack([cos(a) * rr_, sin(a) * rr_, h * (.03 + .94 * z)], 1); s = .0125 * (1.55 if lo else 1.0) * st.pick(1, 1, 1.15)
        scale = Part(A3([(1, 0, 0), (0, 1, 0), (-1, 0, 0), (0, -1, 0), (0, 0, .62)]), np.array([(0, 1, 4, -1), (1, 2, 4, -1), (2, 3, 4, -1), (3, 0, 4, -1)]), None, None); scale = grid(np.stack([np.array([(1, 0, 0), (0, 1, 0), (-1, 0, 0), (0, -1, 0)], float), np.array([(.12, 0, .7), (0, .12, .7), (-.12, 0, .7), (0, -.12, .7)], float)]), 'rind', wv=True); scale = scale if normals(scale)[:, 2].sum() > 0 else scale.flip()
        o.append(arr(scale, np.stack([frame(q) for q in d]), P * [.96, .96, 1], np.full((m, 3), s), C_('#c08a24', '#D8A23C')[None] * bad * (.75 + .5 * g.random((m, 1))))); m = 10 if lo else 34
        for j in range(m): t = j / m; o.append(blade(.10 + .05 * t if not S else .12, .022 if not S else .034, .9 - 1.3 * t, 'bananaleaf', 2 if lo else 4, .35, t=.002, base=.8).tint(C_('#7d9a6a', '#b4c870') * (.6 if H else 1) * (.85 + .3 * g.random())).rot('y', -18 - 68 * t).rot('z', j * 137.5).mv(0, 0, h - .008 + .01 * t))
        return join(o)
    if kind == 'durian':
        h, r = .24, .092; o = [orb(st, egg(r, h, .06, k + 1), n + 2, 'rind', C_('#6a6a2a', '#8fae4c') * bad)]; m = 80 if lo else 200; i = np.arange(m) + .5; z = 1 - 2 * i / m; a = i * 2.39996; q = np.sqrt(1 - z * z); lob = 1 + .06 * cos(a * 5); d = np.stack([cos(a) * q / r, sin(a) * q / r, z / (h / 2)], 1); P = np.stack([cos(a) * q * r * lob, sin(a) * q * r * lob, h / 2 + z * h / 2], 1); c = grid(np.stack([circ(1, 4), circ(.06, 4)]) @ np.eye(2, 3) + A3([[[0, 0, 0]], [[0, 0, 1.5]]]), 'rind', wv=True); c = c if normals(c)[:, 2].sum() > 0 else c.flip()
        o.append(arr(c, np.stack([frame(q_) for q_ in d]), P * [.96, .96, .98] + [0, 0, .003], np.full((m, 3), .0155 * (1.45 if lo else 1) * st.pick(1, 1, 1.2)), C_('#86883a', '#b4c870')[None] * bad * (.8 + .4 * g.random((m, 1))))); o.append(wire([(0, 0, h - .01), (.004, 0, h + .02), (.012, 0, h + .05)], [.011, .008, .010], 6, 'bark')); return join(o)
    if kind == 'banana':
        m = 6 if lo else 9; o = []; sn = 5 if lo else 8; L = .17
        for j in range(m * (1 if lo else 2)):
            rw = j // m; a = ((j % m) - (m - 1) / 2) * (11 if not S else 14); t = np.linspace(0, 1, 5 if lo else 9); b = 1.5 * t - .35; x = np.cumsum(np.r_[0, sin(b[1:]) * L / (len(t) - 1)]); z = -np.cumsum(np.r_[0, cos(b[1:]) * L / (len(t) - 1)]); w = np.interp(t, [0, .12, .25, .8, .95, 1], [.006, .008, .0165, .0165, .007, .004]) * st.pick(1, 1, 1.25)
            c = C_('#d9b22c', '#D8A23C') * (.40 if H else 1) * (.9 + .2 * g.random()); p = wire(np.stack([x + .012 + .02 * rw, 0 * x, z - rw * .02], 1), w, sn, 'rind'); q = p.v[:, 2]; e = np.clip((q - q.min()) / np.ptp(q), 0, 1)[:, None]; p = p.tint(c * (e > .04) + A3([.12, .1, .06]) * (e <= .04)).tint(1 - sstep(.8, 1, e) * A3([[.35, .1, .3]])); o.append(p.rot('z', a))
        o.append(lathe([(.002, -.012), (.018, -.008), (.016, .02), (.011, .05), (.010, .062), (.002, .062)], 8, 'rind', 0, False).tint(C_('#8a8a34', '#8fae4c') * bad)); return join(o)
    if kind == 'cabbage':
        r = .085; o = [orb(st, egg(r * .84, r * 1.5, 0, k), n + 2, 'rind', C_('#b9cc84', '#b4c870') * bad)]; m = 6 if lo else 13
        for j in range(m):
            t = j / m; nu, nv = (4, 4) if lo else (7, 7); u = np.linspace(-1, 1, nu); v = np.linspace(0, 1, nv); U_, V_ = np.meshgrid(u, v, indexing='ij'); R_ = r * (.88 + .20 * t) * (1 + .07 * sin(U_ * 9 + j) * V_ ** 2 + .22 * t * V_ ** 3); el = -1.35 + V_ * (2.35 - .7 * t); az = U_ * (1.0 - .35 * V_ ** 3) * .95; P = np.stack([R_ * cos(el) * cos(az), R_ * cos(el) * sin(az), R_ * sin(el) * .92 + r * .80], -1); c = (C_('#5d8436', '#6f9c50') * t + C_('#a9c468', '#b4c870') * (1 - t)) * bad; o.append(slab(P, .003, 'rind').tint(c).rot('z', j * 137.5))
        return join(o)
    if kind == 'chilli':
        t = np.linspace(0, 1, 4 if lo else 7); p = wire(np.stack([.075 * t - .037, .012 * sin(t * 2.6), .006 + .004 * t], 1), np.interp(t, [0, .15, .6, 1], [.0045, .0065, .005, .0008]) * st.pick(1, 1, 1.5), 5 if lo else 8, 'rind').tint(C_('#b5161a', '#D9553F') * bad); return p + wire([(-.037, 0, .006), (-.046, -.002, .008), (-.052, .002, .012)], [.004, .002, .0018], 4, 'rind').tint(C_('#4f7a2c', '#8fae4c') * bad)
    if kind == 'tomato': return orb(st, egg(.032, .050, 0, k), n, 'rind', C_('#c0261a', '#D9553F') * bad, C_('#4f7a2c', '#8fae4c') if lo else None, .95) + join([] if lo else [blade(.020, .007, .6, 'rind', 2, .1, t=.0015).tint(C_('#4f7a2c', '#8fae4c') * bad).rot('y', -10).rot('z', a).mv(0, 0, .049) for a in range(0, 360, 72 if not lo else 120)])
    if kind == 'tangerine':                                                     # sai nam phueng: small, a little flat, loose skin, green shine at the stalk
        r = .029; q = orb(st, A3([(.0008, .003), (r * .45, .001), (r * .85, .009), (r, .022), (r * .90, .036), (r * .55, .0455), (r * .18, .0450), (.0008, .0435)]), n, 'rind', C_('#e87a16', '#F08A5D') * bad, C_('#a9a02e', '#D8A23C'), .82); return q if lo else q + cyl(.0035, .003, .004, 8, 0, 'bark').mv(0, 0, .0435)
    if kind == 'guava': return orb(st, A3([(.0008, .003), (.018, .001), (.034, .016), (.0375, .036), (.031, .058), (.017, .074), (.006, .077), (.0008, .075)]), n, 'rind', C_('#a8c25e', '#b4c870') * bad, C_('#8fae48', '#8fae4c'), .6)
    if kind == 'strawberry':
        if lo: return orb(st, A3([(.0008, 0), (.0090, .005), (.0155, .021), (.0125, .0310), (.0008, .0325)]), 6, 'rind', C_('#c4121c', '#D9553F') * bad, C_('#d8504e', '#E8694A'), .80) + (orb(st, A3([(.0118, .0300), (.0050, .0345), (.0008, .0350)]), 5, 'rind', C_('#4f8a30', '#8fae4c') * bad) if not st.lod else Part())
        p = orb(st, A3([(.0008, 0), (.0065, .003), (.0125, .012), (.0155, .022), (.0140, .0295), (.0060, .0325), (.0008, .0320)]), n, 'rind', C_('#c4121c', '#D9553F') * bad, C_('#d8504e', '#E8694A'), .80); m = 8
        o = [p] + [blade(.0125, .0060, .5, 'rind', 2, .1, t=.0008).tint(C_('#4f8a30', '#8fae4c') * bad).rot('y', -4).rot('z', a * 360 / m).mv(0, 0, .0322) for a in range(m)] if not st.lod else [p]
        if not lo: i = np.arange(46) + .5; z = i / 46; a = i * 2.39996; rr_ = np.interp(z, [0, .1, .38, .7, .92, 1], [.002, .0067, .0127, .0157, .0142, .010]); o.append(arr(ball(st, .0009, 'rind', 5, 1.5, 3), None, np.stack([cos(a) * rr_, sin(a) * rr_, z * .031], 1), None, np.repeat(C_('#e0b04a', '#F6E7CF')[None], 46, 0) * bad))
        return join(o)
    if kind == 'pumpkin':                                                       # fak thong: flat, ten ribs, dark green with pale spots and a bloom of wax
        a = np.linspace(0, 2 * pi, (41 if lo else 81) if not st.lod else 21); t = np.linspace(0, 1, 7 if lo else 13); el = -pi / 2 + pi * t; rb = 1 - .10 * np.abs(cos(a * 5)) ** 3; R_ = .125 * np.maximum(cos(el), .02)[None] * (1 - (1 - rb[:, None]) * np.maximum(cos(el), 0)[None] ** .4); Z = .080 + .074 * sin(el)[None] * (1 - .28 * np.exp(-(cos(el) / .35) ** 2))[None] + 0 * R_; P = np.stack([R_ * cos(a)[:, None], R_ * sin(a)[:, None], Z], -1); q = agree(grid(P, 'rind'), P - A3([0, 0, .08])); k = np.clip(vnoise(q.v * 26, 1, 3, 2) * 2.2 + .12, 0, 1)[:, None]; rib = np.tile(np.abs(cos(a * 5)) ** 3, (len(t), 1)).T.ravel()[:, None] if len(q.v) == P.shape[0] * P.shape[1] else 0
        return q.tint((C_('#3f5a34', '#8fae4c') * (1 - k) + C_('#94955a', '#D8A23C') * k) * bad * (1 - .35 * rib)) + wire([(0, 0, .128), (.003, 0, .146), (.012, .002, .162)], [.014, .009, .011], 7, 'bark')
    if kind == 'garlic': return orb(st, A3([(.0008, .002), (.018, 0), (.026, .012), (.022, .028), (.007, .04), (.004, .058), (.0008, .060)]), n, 'rind', C_('#ece4d6', '#F6E7CF') * bad, C_('#b98a86', '#D8A23C'), .6)
def pile(st, p, W, D_, sp, layers=2, seed=0, jit=.12, face=None, tint=.16, tilt=1.):
    """neat pile of one kind of fruit on a W x D tray, hexagonal layers. face: keep pieces upright, turned about z only"""
    g = RG(seed); sp = sp * (1, 1.5, 2.4)[st.lod]; P = []
    for l in range(layers if not st.lod else 1):
        ny = max(1, int((D_ - l * sp) / (sp * .87))); 
        for j in range(ny):
            nx = max(1, int((W - l * sp - (j % 2) * sp * .5) / sp)); P += [((i - (nx - 1) / 2) * sp, (j - (ny - 1) / 2) * sp * .87, l * sp * .74) for i in range(nx) if l >= layers - 1 or st.k == 'H' or i in (0, nx - 1) or j in (0, ny - 1)]        # buried fruit is left out
    P = A3(P); n = len(P); P = P + g.normal(size=(n, 3)) * sp * jit * [1, 1, .25]; H = st.k == 'H'
    if H: k = g.random(n) > .45; P = P[k]; n = len(P)
    if not n: return Part()
    c = p.bb(); ce = (c[0] + c[1]) / 2; q = p.mv(*-ce); R = np.stack([rotm('z', g.random() * 360) @ (np.eye(3) if face else rotm('x', g.normal() * 40 * tilt) @ rotm('y', g.normal() * 40 * tilt)) if face is None or face is True else rotm('z', face + g.normal() * 9) for _ in range(n)]); return arr(q, R, P + [0, 0, (c[1] - c[0])[2] / 2], None, 1 + (g.random((n, 1)) - .5) * 2 * tint + (g.random((n, 3)) - .5) * .08)
@asset('ProduceSet', 'Market', 'ผลไม้และผักรวม')
def produce(st):
    H = st.k == 'H'; o = []; g = RG(201); F = lambda k: fruit(st, k, False); T = lambda p, *a: p.mv(*a)
    o += [rest(F('mango')).rot('z', 20).mv(-.80, -.03, 0), rest(F('mango')).rot('z', 65).mv(-.72, .05, 0), rest(F('mango').rot('y', -14)).rot('z', -25).mv(-.76, .01, .052)]; o += [F('pineapple').mv(-.56, .03, 0) if not H else rest(F('pineapple').rot('y', 86)).mv(-.62, .03, 0), rest(F('durian').rot('x', 6)).mv(-.34, .03, 0)]; b = F('banana').rot('y', 58).rot('z', -90); o.append(rest(b).mv(-.10, .10, 0))
    o += [rest(F('dragon')).mv(.08, .06, 0), rest(F('dragon').rot('y', 84)).rot('z', 30).mv(.10, -.06, 0)]; o += [rest(F('cabbage')).mv(.30, .02, 0), rest(F('cabbage').sc(.82).rot('z', 70).rot('y', 14)).mv(.44, -.05, 0)]
    c = F('chilli'); n = max(4, 26 // (st.lod * 2 + 1)); o.append(rest(arr(c, rots('z', g.random(n) * 360) @ rots('y', g.normal(size=n) * 14), np.stack([.62 + g.normal(size=n) * .035, -.02 + g.normal(size=n) * .035, .004 + .013 * (np.arange(n) % 3)], 1), None, .8 + .4 * g.random((n, 1))))); o += [F('tomato').mv(.76, .0, 0), F('tomato').rot('z', 40).mv(.82, .05, 0), F('garlic').mv(.80, -.07, 0), F('lime').mv(.73, -.08, 0), F('orange').mv(.70, .08, 0), F('mangosteen').mv(.89, -.02, 0)]
    return fin(st, join(o), 60, .003, (0, 0), 6, .8, dust=.3)
# ------------------------------------------------------------------ market stall frame
def awning(st, W, D_, zf, zb, cols, n=9, val=.20, over=.30, sag=.06, lost=(), fall=0.):
    """striped canvas roof: every stripe is a closed sheet, scalloped valance in front; fall lets the right front corner drop"""
    o = []; sub = 4 >> min(st.lod, 1); w = (W + .36) / n; v = np.linspace(0, 1, 8 if not st.lod else 4); y0, y1 = -D_ / 2 - over, D_ / 2 + .12; puff = st.pick(0, 0, .16)
    for i in range(n):
        if i in lost: continue
        f = np.linspace(0, 1, sub + 1); x = -(W + .36) / 2 + (i + f) * w; X, V = np.meshgrid(x, v, indexing='ij'); Z = zf + (zb - zf) * V - sag * sin(pi * V) * (1 - .5 * np.abs(X / W * 2) ** 4) + puff * sin(pi * np.clip(V * 1.0, 0, 1)) ** .7 * (1 - np.abs(X / (W + .36) * 2) ** 3) - .012 * np.sin(np.pi * np.clip((X / W + .5) * 2, 0, 2)) ** 2
        Y = y0 + (y1 - y0) * V; P = np.stack([X, Y, Z], -1); sc = val * (.42 + .58 * np.sqrt(np.clip(1 - (2 * f - 1) ** 2, 0, 1))); lip = np.stack([np.stack([x, np.full(sub + 1, y0 - .012 * k), Z[:, 0] - sc * k], 1) for k in (1., .5)], 1); P = np.concatenate([lip, P], 1)
        if fall: d = np.exp(-((P[..., 0] - W / 2 - .1) / .95) ** 2 - ((P[..., 1] - y0) / 1.0) ** 2); P[..., 2] -= fall * d; P[..., 0] -= .22 * d; P[..., 2] += .03 * vnoise(P.reshape(-1, 3), 3, i, 2).reshape(P.shape[:2])
        o.append(slab(P, .004 * th(st, 3), 'cloth').tint(cols[i % len(cols)]))
    return join(o)
def skirt(st, W, h, m='fabricsin', c=(1, 1, 1), n=60, amp=.018, seed=0):
    """cloth hanging down in folds from z=h, face to -y, width W"""
    n = n // (1, 3, 6)[st.lod]; amp = amp * st.pick(1, 1.2, 1.8); x = np.linspace(-1, 1, n + 1); g = RG(seed); ph = x * W * st.pick(34, 34, 17) + g.random() * 6; hh = h * (1 - st.pick(0, .35, 0) * np.clip(vnoise(np.c_[x * 3, 0 * x, 0 * x], 1, seed, 3), 0, 1)); P = np.stack([np.stack([x * W / 2, -amp * (.25 + t) * (1 + sin(ph + .6 * sin(ph * .37))), h - hh * t], 1) for t in (0, .35, .7, 1.)], 1); uv = np.stack([np.stack([(x + 1) * W / 2 * 1.15, np.full(n + 1, h * t)], 1) for t in (0, .35, .7, 1.)], 1); return slab(P, .004 * th(st, 2), m, None, uv).tint(c)
def stallframe(st, W=2.4, D_=1.5, cols=None, sign=None, n=9, tz=.80, skm='fabricsin', skc=(1, 1, 1), table=True, seed=0, tdep=.80, ty=-.30, bulbs=5):
    """posts, canvas roof, name board, table with cloth and lamp cable. N: clamped steel pipes, H: lashed bamboo with a broken post, S: fat timber posts with gold knobs"""
    H, SS = st.k == 'H', st.k == 'S'; pk = st.pick; zf, zb = pk(2.12, 2.12, 2.05), pk(2.50, 2.42, 2.42); o = []; cols = cols or [col(st, '#a8231c', '#D9553F'), col(st, '#e9dfc4', '#F6E7CF')]; X, Y = W / 2, D_ / 2; fall = pk(0, .62, 0)
    def post(x, y, h):
        if SS: return [bx(st, .10, .10, h, .018, 'teak', True).mv(x, y, 0), lathe([(.002, 0), (.055, 0), (.06, .015), (.03, .035), (.055, .075), (.03, .115), (.002, .13)], 12, 'gilt', 0, False).mv(x, y, h), bx(st, .17, .17, .09, .02, 'teak', True).mv(x, y, 0)]
        if H: return [bamboo(st, (x, y, 0), (x, y, h), .030, seed=int(abs(x * 7 + y * 5)) + seed, node=.42), lash(st, (x, y, h - .10), (0, 0, 1), .031, .06, 4)]
        return [cyl(.021, .021, h, 14, .003, 'steel').mv(x, y, 0), cyl(.05, .05, .012, 14, .003, 'steel').mv(x, y, 0), cyl(.027, .027, .06, 12, .004, 'steel').mv(x, y, h - .06)]
    for x in (-X, X):
        for y, h in ((-Y, zf - .02), (Y, zb - .02)):
            if H and x > 0 and y < 0: o += [bamboo(st, (x, y, 0), (x + .06, y - .02, .95), .030, seed=5), bamboo(st, (x - .10, y - .05, 1.52), (x + .04, y - .02, .92), .030, seed=6)]; continue
            o += post(x, y, h)
    r = pk(.018, .026, .045); bar = (lambda a, b: rod(st, a, b, r, 'steel', 10)) if pk(1, 0, 0) else ((lambda a, b: bamboo(st, a, b, r, seed=int(abs(a[0] * 9 + a[2] * 5)))) if H else (lambda a, b: beam(a, b, .07, .09, .014, 'teak'))); fz = fall
    o += [bar((-X - .10, Y, zb - .05), (X + .10, Y, zb - .05)), bar((-X - .10, -Y, zf - .06), (X + .10, -Y, zf - .06 - fz * .95)), bar((-X, -Y, zf - .10), (-X, Y, zb - .10)), bar((X, -Y, zf - .10 - fz * .95), (X, Y, zb - .10)), bar((0, -Y, zf - .12 - fz * .3), (0, Y, zb - .12))]
    for s in (-1, 1): o.append(bar((s * X, -Y - .27, zf - .10 - (fz * 1. if s > 0 else 0)), (s * X, -Y + .02, zf - .09 - (fz * .9 if s > 0 else 0)))) if not SS else o.append(beam((s * X, -Y - .26, zf - .05), (s * X, -Y, zf - .34), .05, .05, .01, 'teak'))
    o.append(awning(st, W, D_, zf + .02, zb + .03, cols, n, pk(.17, .17, .26), lost=pk((), (n - 3,), ()), fall=fall))
    if sign: sb = signboard(st, sign, pk(1.10, 1.10, 1.25), pk(.275, .275, .31), pk(.025, .025, .05), 'teak', pk(.03, .03, .055)); o += [(sb if not H else sb.rot('y', -9)).mv(-.15 if H else 0, -Y - .06, zf - pk(.36, .42, .30))] + ([wire([(q, -Y - .04, zf - .20 + (.04 if H else 0)), (q, -Y - .02, zf - .02)], .004, 4, 'rubber') for q in (pk(-.45, -.6, -.45), .45)] if not H else [wire([(-.65, -Y - .04, zf - .22), (-.6, -Y - .02, zf - .02)], .004, 4, 'rubber')])
    if table:
        t = pk(.030, .030, .055); o += [bx(st, W - .16, tdep, t, .006, 'teak', grain=0).mv(0, ty, tz - t / 2)] + [rod(st, (x, ty + y, 0), (x, ty + y, tz - t), pk(.016, .016, .035), 'steel' if not SS else 'teak', 9) for x in (-X + .2, X - .2) for y in (-tdep / 2 + .06, tdep / 2 - .06)] + [rod(st, (x, ty - tdep / 2 + .06, .22), (x, ty + tdep / 2 - .06, .22), pk(.012, .012, .025), 'steel' if not SS else 'teak', 8) for x in (-X + .2, X - .2)]
        o += [skirt(st, W - .15, tz - pk(.05, .05, .04), skm, skc, 72, .016, seed + 1).mv(0, ty - tdep / 2 - .002, .0 + pk(.012, .012, .02))]; o += [skirt(st, tdep - .02, tz - .05, skm, skc, 24, .014, seed + 2 + s).rot('z', 90 * s).mv(s * ((W - .16) / 2 + .002), ty, .012) for s in (-1, 1)]
    if bulbs:
        P = catmull([(-X, -Y + .12, zf - .08), (-X * .5, -Y + .14, zf - .22), (0, -Y + .14, zf - .14 - fz * .2), (X * .5, -Y + .14, zf - .22 - fz * .35), (X, -Y + .12, zf - .08 - fz * .8)], 6 >> st.lod); o.append(wire(P, .005 * th(st, 1.6), 4, 'rubber')); f = np.linspace(.10, .90, bulbs)
        for i, t_ in enumerate(f): q = A3([np.interp(t_, np.linspace(0, 1, len(P)), P[:, k]) for k in range(3)]); lit = not H or i == 1; r_ = pk(.036, .036, .055); o += [lampbulb(st, r_, lit).mv(q[0], q[1], q[2] - .055), cyl(.016, .014, .035, 9, .002, 'rubber').mv(q[0], q[1], q[2] - .028)] if not (H and i == 3) else []
    return o
def cratebox(st, W, D_, h=.11, c=(1.4, 1.3, 1.15), t=.012):
    """open wooden fruit tray, floor at z=0"""
    t = t * th(st, 1.9); T = lambda: st.tints(1, .15)[0] * c; o = [bx(st, W, D_, .008, .001, 'teak').tint(T()).mv(0, 0, .004)]
    for s in (-1, 1): o += [bx(st, W, t, h, .003, 'teak', grain=0).tint(T()).mv(0, s * (D_ - t) / 2, h / 2), bx(st, t, D_ - 2 * t, h, .003, 'teak', grain=1).tint(T()).mv(s * (W - t) / 2, 0, h / 2)]
    return join(o)
def pricetag(st, i, seed=0): return (decal(('price20', 'price40')[i % 2], .11, .11).mv(0, -.004, .115) + bx(st, .115, .005, .115, .001, 'plastic').mv(0, 0, .115) + rod(st, (0, .003, 0), (0, .003, .07), .0025 * th(st, 2), 'bamboo', 4)).rot('x', -8)
@asset('StallFruit', 'Market', 'แผงผลไม้')
def stallfruit(st):
    H, SS = st.k == 'H', st.k == 'S'; pk = st.pick; g = RG(211); W, D_ = 2.6, 1.5; o = stallframe(st, W, D_, [col(st, '#1f6a3a', '#1F8A86', '#33453a'), col(st, '#e9dfc4', '#F6E7CF')], 'fruit', 11, .62, seed=1, skc=pk((1, 1, 1), (.7, .7, .7), (1, 1, 1))); tz = .62; n = pk(5, 5, 4); w = (W - .24) / n
    ks = [('orange', .070, 3), ('mango', .088, 2), ('mangosteen', .064, 3), ('dragon', .098, 2), ('lime', .052, 3)]; ks2 = [('mango', .088, 2), ('orange', .070, 3), ('tomato', .064, 3), ('lime', .052, 3), ('mangosteen', .064, 3)]
    for r, (y, z, a, kk) in enumerate(((-.50, tz + .05, 20, ks), (-.10, tz + .21, 24, ks2))):
        for i in range(n):
            if H and (r, i) in ((0, 3), (1, 1)): continue
            k, sp, l = kk[i % 5]; q = cratebox(st, w - .02, .40, .10) + pile(st, fruit(st, k), w - .07, .35, sp * st.pick(1, 1, 1.18), l if not H else 1, i + 10 * r, face=(8 if k == 'mango' else None) if k in ('mango',) else None).mv(0, 0, .008); q = q + pricetag(st, i + r).mv(.10 * (-1) ** i, -.17, .07) if not H or i == 0 else q; o.append(q.rot('x', a).mv(-(W - .24) / 2 + (i + .5) * w, y, z))
    o += [bx(st, W - .2, .03, .22, .004, 'teak').mv(0, -.28, tz + .10), bx(st, W - .2, .03, .36, .004, 'teak').mv(0, .10, tz + .17)]; bz = tz + .36; o.append(bx(st, W - .2, .34, .03, .005, 'teak').mv(0, .28, bz))
    P = fruit(st, 'pineapple'); Mn = fruit(st, 'melon'); o += [P.rot('z', i * 70).mv(-1.10 + i * .155, .24 + .10 * (i % 2), bz + .015) for i in range(pk(6, 2, 5))] + [Mn.rot('z', 80 + i * 9).mv(.22 + i * .26, .28, bz + .015) for i in range(pk(4, 2, 3))] + ([Mn.rot('z', 85).mv(.36, .28, bz + .215)] if not H else [])
    B = fruit(st, 'banana'); zr = pk(1.86, 1.80, 1.80); o += [B.sc(pk(1.25, 1.2, 1.35)).rot('z', 200 + 40 * i).mv(x, -.35, zr - .10) for i, x in enumerate(pk((-1.0, -.72, .74, 1.02), (-1.0,), (-.95, .95)))] + [wire([(x, -.35, zr - .04), (x, -.35, pk(2.24, 2.2, 2.2))], .004, 4, 'weave') for x in pk((-1.0, -.72, .74, 1.02), (-1.0,), (-.95, .95))]
    Du = fruit(st, 'durian').mv(0, 0, -.12); bk = basket(st, .27, .20, 1); o += [(bk + join([Du.rot('x', 60 + 20 * i).rot('z', i * 95).mv(.12 * cos(i * 1.6), .12 * sin(i * 1.6), .165) for i in range(pk(4, 2, 4))])).mv(-.75, -1.02, 0), (basket(st, .25, .18, 2) + pile(st, fruit(st, 'cabbage'), .40, .40, .165, 2, 5).mv(0, 0, .09)).mv(-.12, -1.05, 0), (crate_(st, .50, .36, .24, col(st, '#1f4f8c', '#6B3048')) + pile(st, fruit(st, 'orange'), .44, .30, .070, 1 if H else 2, 6).mv(0, 0, .15)).rot('z', 6).mv(.62, -1.05, 0)]
    if not H: sc_ = join([bx(st, .20, .18, .10, .012, 'carpaint').tint(col(st, '#b9bdbd', '#D9553F')).mv(0, 0, .05), cyl(.09, .09, .022, 24, .003, 'steel').rot('x', 90).mv(0, -.09, .20), decal('meter', .15, .15).mv(0, -.1135, .20), bx(st, .10, .10, .14, .01, 'carpaint').tint(col(st, '#b9bdbd', '#D9553F')).mv(0, -.03, .17), lathe([(.002, .26), (.12, .26), (.15, .30), (.147, .302), (.118, .266), (.002, .266)], 24, 'steel', 0, False)]); o.append(sc_.mv(1.02, .26, bz + .015))
    return fin(st, join(o) + tuft(st, 1.3, 70, .32, 60).sc(1, .8, 1) + ivy2(st, [(-1.3, .7, 0), (-1.28, .7, .9), (-1.3, .72, 1.8), (-1.1, .7, 2.45), (-.3, .5, 2.42)], 60, .008, 60, .10, .02), 61, .012, (0, 2), .8, toon=(1.04, .96, 0))
def bunch(st, kind, c, n=16, R=.16, h=.30, seed=0, r=.030, leaf=True, fresh=False):
    """cut flowers standing in a bucket: heads on a dome, stems and leaves; the bucket rim is at z=0"""
    g = RG(seed + 5); n = max(4, n // (1, 2, 4)[st.lod]); i = np.arange(n) + .5; q = np.sqrt(i / n); a = i * 2.39996; d = np.stack([cos(a) * q * .8, sin(a) * q * .8, 1.15 - .55 * q], 1); r = r * st.pick(1, .85, 1.35); P = np.stack([cos(a) * q * R, sin(a) * q * R, h * (1 - .32 * q ** 2) + g.normal(size=n) * .012], 1); H = st.k == 'H' and not fresh
    if H: P[:, 2] -= .10 * g.random(n) * (n > 6) + .05; d = d + g.normal(size=d.shape) * .5
    o = [heads(st, P, d, r, kind, c, seed, 8, .55 if kind else .8, .12, fresh)]; b = grid(np.stack([circ(1, 5) * .05, circ(1, 5) * .62]) @ np.eye(2, 3) + A3([[[0, 0, -.8]], [[0, 0, -.05]]]), 'bananaleaf', wv=True); b = agree(b, b.v.reshape(2, 5, 3) * [1, 1, 0]) if len(b.v) == 10 else orient(b)
    o.append(arr(b, np.stack([frame(k) for k in d]), P, np.full((n, 3), r * .9)).tint((.7, .85, .6))); o += [wire([(p[0] * .30, p[1] * .30, -.10), p * [.75, .75, .6], p - nz(e) * r * .5], .0028 * th(st, 2), 3, 'bananaleaf', cap=False).tint((.75, .9, .6)) for p, e in zip(P, d)]
    if leaf: lf = blade(.13, .052 * st.pick(1, 1, 1.4), .9, n=3, fold=.2, t=.002); m = n; a = g.random(m) * 360; o.append(arr(lf, rots('z', a) @ rots('y', -30 - g.random(m) * 40), np.stack([cos(np.radians(a)) * R * .55, sin(np.radians(a)) * R * .55, h * (.10 + .62 * g.random(m))], 1), .8 + .5 * g.random((m, 1)) @ np.ones((1, 3)), st.tints(m, .2) * (st.pick(1, (.9, .7, .45), 1) if not fresh else A3([1.1, 1.5, .8]))))
    return join(o)
def bucket(st, r=.13, h=.26, c=(.2, .2, .2), m='plastic'): t = .004 * th(st, 2); return lathe([(.002, .004), (r * .78, .004), (r * .78, 0), (r * .82, .008), (r, h - .016), (r + .008, h - .016), (r + .008, h), (r - t, h), (r * .80, .02), (.002, .02)], max(9, st.n(20)), m, 0, False).tint(c) + cyl(r * .92, r * .92, .002, 14, 0, 'water').mv(0, 0, h * .78)
@asset('StallFlowers', 'Market', 'แผงดอกไม้กาดหลวง')
def stallflowers(st):
    H, SS = st.k == 'H', st.k == 'S'; pk = st.pick; g = RG(221); W, D_ = 2.6, 1.5; o = stallframe(st, W, D_, [col(st, '#c98a9a', '#E8694A', '#5f4a4c'), col(st, '#e9dfc4', '#F6E7CF')], 'flower', 11, .50, 'cloth', col(st, '#6d2f46', '#6B3048', '#33232a'), seed=2)
    F = [(0, '#b5121c', '#D9553F'), (2, '#f2ead8', '#F6E7CF'), (0, '#e07a96', '#F08A5D'), (2, '#e6b422', '#D8A23C'), (0, '#f0e3cf', '#F6E7CF'), (3, '#9a3f94', '#6B3048'), (2, '#c98ac4', '#E8694A'), (1, '#ee9a1a', '#D8A23C'), (0, '#d8482c', '#D9553F'), (3, '#f3e9f0', '#F6E7CF')]; bc = [col(st, '#23262a', '#3A1A30'), col(st, '#7f8f96', '#1F8A86'), col(st, '#23262a', '#3A1A30')]
    k = 0
    for y, z, n, r, h in ((-1.10, .0, pk(6, 6, 5), .135, .25), (-.52, .50, pk(7, 7, 5), .125, .22), (-.12, .72, pk(7, 7, 5), .13, .24)):
        for i in range(n):
            k += 1; x = (i - (n - 1) / 2) * (W - .3) / n + g.normal() * .012
            fresh = H and y == -.52 and i == 3                                 # somebody still puts out one pot of fresh marigolds
            if H and g.random() < .30 and not fresh: continue
            kd, c, cs = F[(k * 3 + i) % 10] if not fresh else (1, '#ffb020', '#D8A23C'); q = bucket(st, r * pk(1, 1, 1.12), h, bc[k % 3]) + bunch(st, kd, col(st, c, cs) * (pk(1, .75, 1) if not fresh else 1.05), pk(24, 15, 12) if not fresh else 26, r * 1.62, .235 if kd else .215, k, .046 if kd else .037, fresh=fresh).mv(0, 0, h); o.append(q.mv(x, y, z) if not (H and k == 4) else q.rot('x', 82).rot('z', 40).mv(x, y - .1, z + r))
    o += [bx(st, W - .2, .32, .025, .004, 'teak').mv(0, -.12, .708), bx(st, W - .2, .02, .20, .004, 'teak').mv(0, -.27, .60)]; zr = pk(1.94, 1.88, 1.86); o.append(rod(st, (-W / 2, -.62, zr), (W / 2, -.62, zr - pk(0, .28, 0)), pk(.010, .010, .022), 'bamboo', 8)); ng = pk(17, 9, 11)
    for i in range(ng):                                                       # garlands on the rail
        x = -W / 2 + .14 + i * (W - .28) / (ng - 1); L = (.30, .42, .34)[i % 3] * pk(1, 1.1, 1); zz = zr - pk(0, .28, 0) * (x / W + .5); c, c2 = ((col(st, '#f0a020', '#D8A23C'), None), (col(st, '#f4efe2', '#F6E7CF'), col(st, '#c8202a', '#D9553F')), (col(st, '#e8761a', '#E8694A'), col(st, '#f4efe2', '#F6E7CF')))[i % 3]; f = pk(1, .45 if i != 6 else 1.2, 1); r = pk(.017, .015, .024); w = .045 * pk(1, 1, 1.2); P = catmull([(x - w * .3, -.62, zz + .008), (x - w, -.635, zz - L * .5), (x - w * .5, -.64, zz - L * .92), (x + w * .5, -.64, zz - L * .92), (x + w, -.635, zz - L * .5), (x + w * .3, -.62, zz + .008)], 4)
        if abs(x) < .60 and not H: continue                                                 # the name board hangs here
        o += [garland(st, P, r, c * f, None if c2 is None else c2 * f, i), wire([(x, -.64, zz - L * .92), (x, -.64, zz - L * 1.2)], .004, 4, 'weave'), heads(st, [(x, -.64, zz - L * 1.2)], (0, -.3, -1), .026, 0, col(st, '#b5121c', '#D9553F') * f, i, 8)]
    if not H: o += [garland(st, [(x + .06 * cos(a), .20 + .10 * sin(a), .7375) for a in np.linspace(0, 5.8, 9)], .017, ('#f0a020', '#f4efe2')[j % 2] if not SS else ('#D8A23C', '#F6E7CF')[j % 2], None, j) for j, x in enumerate((-.9, -.65, -.4))]
    return fin(st, join(o) + tuft(st, 1.35, 70, .32, 61).sc(1, .85, 1) + ivy2(st, [(1.3, .7, 0), (1.28, .7, .9), (1.3, .72, 1.8), (1.1, .7, 2.4), (.3, .5, 2.4)], 61, .008, 60, .10, .02), 62, .012, (0, 2), .8, toon=(1.04, .96, 0))
def saiua(st, r=.10, turns=3.2, w=.0145, seed=0):
    """northern sausage, one coil lying flat"""
    w = w * st.pick(1, 1, 1.35); n = int(turns * 22) >> st.lod; a = np.linspace(0, turns * 2 * pi, n); q = .016 + (r - .016) * a / a[-1]; g = RG(seed); p = wire(np.stack([q * cos(a), q * sin(a), np.full(n, w) + .002 * sin(a * 1.3)], 1), np.r_[w * .5, np.full(n - 2, w) * (1 + .06 * g.normal(size=n - 2)), w * .5], st.n(8, 5), 'crust'); return p.tint(col(st, '#9a3f17', '#D9553F', '#2c1a12')).tint(lambda v: .82 + .4 * np.clip(vnoise(v, 40, seed, 2), -.6, .6)[:, None])
def skewer(st, kind=0, seed=0):
    """stick with food along +y"""
    k = th(st, 1.35); o = [wire([(0, -.13, .010), (0, .11, .010)], .0018 * k, 4, 'bamboo')]; g = RG(seed)
    if kind == 0: o += [ball(st, .0145 * k, 'crust', 8).tint(col(st, '#b06a34', '#F08A5D', '#30221a') * (.85 + .3 * g.random())).mv(0, .085 - i * .0285 * k, .012) for i in range(5 if k == 1 else 4)]
    elif kind == 1: y = np.linspace(-.05, .10, 9); o.append(slab(np.stack([np.stack([np.full(9, s * .014 * k) + .003 * sin(y * 90), y, .012 + .005 * sin(y * 70 + s)], 1) for s in (-1, 0, 1)]), .008 * k, 'crust').tint(col(st, '#8a4a20', '#E8694A', '#221812')))
    else: o += [soft(st, .026 * k, .026 * k, .018 * k, .004, .006, 'crust').rot('y', g.normal() * 8).tint(col(st, ('#c98a3a', '#7f9a3a', '#b5301c')[i % 3], ('#D8A23C', '#8fae4c', '#D9553F')[i % 3]) * (1 if st.k != 'H' else .5)).mv(0, .08 - i * .032 * k, .013) for i in range(5 if k == 1 else 4)]
    return join(o)
@asset('StallFood', 'Market', 'แผงไส้อั่วและของย่าง')
def stallfood(st):
    H, SS = st.k == 'H', st.k == 'S'; pk = st.pick; g = RG(231); W, D_ = 2.6, 1.6; o = stallframe(st, W, D_, [col(st, '#a8231c', '#D9553F', '#4a201c'), col(st, '#e0a63a', '#D8A23C', '#7a6440')], 'saiua', 11, .80, 'cloth', col(st, '#7a1f1a', '#6B3048', '#33201c'), seed=3, tdep=.60, ty=.10)
    # charcoal grill on legs in front
    gx, gy, gz, gw, gd, gh = -.28, -.86, .70, 1.70, .46, .20; k = th(st, 1.7); wall = .012 * k; q = [bx(st, gw, wall, gh, .003, 'steel').mv(0, s * gd / 2, 0) for s in (-1, 1)] + [bx(st, wall, gd, gh, .003, 'steel').mv(s * gw / 2, 0, 0) for s in (-1, 1)] + [bx(st, gw, gd, .012, .002, 'steel').mv(0, 0, -gh / 2), bx(st, gw + .05, .035 * k, .012 * k, .003, 'steel').mv(0, -gd / 2, gh / 2), bx(st, gw + .05, .035 * k, .012 * k, .003, 'steel').mv(0, gd / 2, gh / 2)]
    nc = 110 // (1, 2, 5)[st.lod] if not SS else 46; cl = loft([(.5, -.5), (.7, 0), (.45, .5)], 'poly5', m='soil', r=0); X = np.c_[(g.random(nc) - .5) * (gw - .08), (g.random(nc) - .5) * (gd - .08), g.random(nc) * .02 - .065]; R = rots('x', g.random(nc) * 360) @ rots('z', g.random(nc) * 360); s_ = pk(.030, .030, .055) * (.7 + .6 * g.random((nc, 1))) @ np.ones((1, 3)); hot = g.random(nc) < pk(.38, .06, .45); o_ = [arr(cl, R[~hot], X[~hot], s_[~hot]).tint(pk((.45, .42, .40), (1.6, 1.55, 1.5), (.5, .3, .4)))]; gl = loft([(.5, -.5), (.7, 0), (.45, .5)], 'poly5', m='glowred', r=0); o_ += [arr(gl, R[hot], X[hot], s_[hot])] if hot.any() else []; q += o_
    zr = gh / 2 - .012; q += [rod(st, (x, -gd / 2, zr), (x, gd / 2, zr), .0025 * k, 'steel', 4) for x in np.linspace(-gw / 2 + .03, gw / 2 - .03, (46 if not SS else 24) // (1, 3, 8)[st.lod])] + [rod(st, (-gw / 2, y, zr), (gw / 2, y, zr), .003 * k, 'steel', 4) for y in (-.12, .12)]; zg = zr + .004
    q += [saiua(st, pk(.105, .10, .13), pk(3.4, 3.2, 3.), seed=i).mv(-gw / 2 + .14 + i * pk(.23, .23, .30), (.10 if i % 2 else -.10) * 1.0, zg) for i in range(pk(4, 2, 3))] + ([saiua(st, .10, 3.4, seed=9).mv(-gw / 2 + .26, .13, zg), saiua(st, .095, 3.2, seed=8).mv(-gw / 2 + .50, -.13, zg)] if not H and not SS else []); ns = pk(18, 6, 9); q += [skewer(st, (i // pk(6, 6, 3)) % 3, i).rot('z', g.normal() * 3).mv(.17 + i * pk(.036, .05, .070), -.02, zg) for i in range(ns)]
    q += [rod(st, (sx * (gw / 2 - .05), sy * (gd / 2 - .03), -gz), (sx * (gw / 2 - .05), sy * (gd / 2 - .03), -gh / 2), .014 * k, 'steel', 8) for sx in (-1, 1) for sy in (-1, 1)]; q = join(q); o.append(q.mv(gx, gy, gz) if not H else rest(q.rot('y', 2.5)).mv(gx, gy, 0))
    # table behind: banana leaf trays, more coils, sticky rice, sauces, board and knife
    T = .80; lf = lambda w, d_, s: slab(np.stack([np.stack([np.linspace(-w / 2, w / 2, 7), np.full(7, y), .004 + .005 * sin(np.linspace(0, 9, 7) + y * 20 + s)], 1) for y in (-d_ / 2, 0, d_ / 2)]), .002, 'bananaleaf').tint(col(st, '#ffffff', '#ffffff') if not H else (.7, .6, .4))
    for i, x in enumerate((-.95, -.45, .05)): o += [lathe([(.002, 0), (.20, 0), (.215, .022), (.21, .024), (.196, .006), (.002, .006)], max(9, st.n(26)), 'steel', 0, False).mv(x, .02, T), lf(.30, .26, i).mv(x, .02, T + .006)] + ([saiua(st, .085, 2.8, seed=20 + i).mv(x + .085 * dx, .02 + .03 * dx, T + .014 + .028 * j) for j, dx in enumerate((-1, 1))] if not (H and i == 1) and i < 2 else [skewer(st, 2, j).rot('z', 90 + j * 7 - 20).mv(x + .02, .02 + (j - 3) * .034, T + .014) for j in range(6 if not H else 2)])
    o += [kratip(st, .9).rot('z', 20 * i).mv(.46 + .19 * (i % 2), .22 - .20 * (i // 2), T) for i in range(pk(4, 2, 3))]; o += [bx(st, .30, .20, .03 * k, .008, 'teak').mv(.95, -.04, T + .015), (bx(st, .13, .036, .0025 * k, .0005, 'steel') + bx(st, .09, .022, .016 * k, .004, 'teak').mv(.11, 0, 0)).rot('z', 24).mv(.93, -.04, T + .032 * k + .004)] + [bottle(st, .026 * pk(1, 1, 1.25), .15, col(st, c, cs), (.8, .8, .75)).mv(.82 + i * .075, .26, T) for i, (c, cs) in enumerate((('#8a1f12', '#D9553F'), ('#3a1a0e', '#6B3048'), ('#c9a14a', '#D8A23C'), ('#8a1f12', '#D9553F')))]
    o += [join([cyl(.13, .15, .24, st.n(20), .008, 'clay', True), lathe([(.15, .24), (.16, .25), (.12, .30), (.06, .33), (.002, .335)], max(9, st.n(20)), 'clay', 0, False)]).mv(1.02, -.92, 0), lathe([(.002, .0), (.17, 0), (.18, .02), (.18, .15), (.17, .15), (.165, .02), (.002, .02)], max(9, st.n(24)), 'steel', 0, False).mv(.86, -.55, 0)]
    return fin(st, join(o) + tuft(st, 1.35, 70, .32, 62).sc(1, .85, 1) + ivy2(st, [(-1.3, .8, 0), (-1.28, .75, .9), (-1.3, .78, 1.8), (-1.1, .7, 2.45), (-.4, .4, 2.4)], 62, .008, 60, .10, .02), 63, .012, (0, -2), .9, toon=(1.04, .96, 0))
def kratip(st, s=1., lid=True, rice=False):
    """sticky rice basket"""
    k = st.pick(1, 1, 1.18); r = .062 * k; t = .004 * th(st, 1.8); n = max(9, st.n(26)); o = [lathe([(.002, .018), (r * .86, .018), (r * .92, .024), (r, .06), (r * .98, .115), (r * .95, .118), (r * .94, .06), (r * .84, .028), (.002, .028)], n, 'weave', 0, False), ringt(st, r * .87, .004 * k, 'weave', 26, 6).mv(0, 0, .022)] + [bx(st, r * 2.0, .014 * k, .018, .003, 'teak').rot('z', a).mv(0, 0, .009) for a in (45, 135)]
    ld = lathe([(r * 1.07, 0), (r * 1.09, .006), (r * 1.06, .045), (r * .96, .070), (r * .80, .078), (.002, .080), (.002, .074), (r * .78, .072), (r * .98, .042), (r * 1.02, .0)], n, 'weave', 0, False) + ringt(st, r * 1.08, .0045 * k, 'weave', 26, 6).mv(0, 0, .005) + ringt(st, r * .82, .0035 * k, 'weave', 26, 5).mv(0, 0, .078); o.append(ld.mv(0, 0, .092) if lid else ld.rot('x', 62).mv(r * 2.0, -.02, .062))
    if rice or not lid: b = ball(st, r * .86, 'rind', 14, .42); o.append(b.cp(v=b.v + np.stack([vnoise(b.v, 60, i, 2) for i in range(3)], 1) * .004).tint((.98, .96, .90) if st.k != 'H' else (.35, .36, .25)).mv(0, 0, .105))
    if lid: o.append(wire(catmull([(r * .99, 0, .085), (r * 1.18, 0, .10), (r * 1.12, 0, .16), (r * .5, 0, .22), (0, 0, .235), (-r * .5, 0, .22), (-r * 1.12, 0, .16), (-r * 1.18, 0, .10), (-r * .99, 0, .085)], 4 >> st.lod), .0025 * th(st, 1.8), 5, 'weave').tint((.85, .75, .6)))
    return fine(join(o).sc(s), dict(weave=3.6))
@asset('StickyRiceBasket', 'Market', 'กระติ๊บข้าวเหนียว')
def stickyrice(st): H = st.k == 'H'; return fin(st, kratip(st, 1.35) .mv(-.13, .03, 0) + kratip(st, 1.35, False).mv(.09, -.03, 0) if not H else kratip(st, 1.35).rot('x', 90).rot('z', 30).mv(-.12, .05, .10) + kratip(st, 1.35, False).mv(.09, -.03, 0), 64, .004, (0, 0), 5, dust=.3)
# ------------------------------------------------------------------ cloth goods
def garment(st, kind=0, seed=0, m='fabricstripe', c=(1, 1, 1)):
    """hanging clothes, hook at z=0, facing -y. 0 jacket, 1 tube skirt, 2 long tunic"""
    H = st.k == 'H'; g = RG(seed); k = st.pick(1, 1, 1.18); n = 16 >> st.lod; a = 2 * pi * np.arange(n) / n; o = []; el = lambda w, d, z, f=0.: np.stack([w * np.sign(cos(a)) * np.abs(cos(a)) ** .8, d * np.sign(sin(a)) * np.abs(sin(a)) ** .8 * (1 + f * sin(a * 7 + seed)), np.full(n, z)], 1)
    rows = {0: [(.05, .025, -.055), (.13, .035, -.085), (.215, .05, -.13), (.225, .06, -.26), (.22, .062, -.42), (.235, .07, -.60)], 1: [(.17, .012, -.05), (.18, .020, -.10), (.20, .035, -.45), (.215, .045, -.92)], 2: [(.05, .025, -.055), (.13, .035, -.085), (.205, .05, -.13), (.21, .06, -.30), (.23, .07, -.70), (.26, .085, -1.0)]}[kind]
    S = np.stack([el(w * k, d * k, z, .25 if i > 2 else 0) for i, (w, d, z) in enumerate(rows)]); L = np.r_[0, np.cumsum(np.abs(np.diff([r[2] for r in rows])))]; per = np.r_[0, np.cumsum(np.linalg.norm(np.diff(np.r_[S[2], S[2][:1]], axis=0), axis=1))]; uv = np.stack([np.stack([per, np.full(n + 1, l)], 1) for l in L]); p = grid(S, m, uv, wv=True); p = orient(p); o += [p.tint(c), p.flip().sc(.985, .9, 1).tint(A3(c) * .5)]
    if kind != 1:
        for s in (-1, 1): P = A3([(s * .185 * k, 0, -.125), (s * .27 * k, 0, -.25), (s * .315 * k, 0, -.42 - .06 * (kind == 2))]); r = A3([.060, .062, .072]) * k; b = np.stack([np.stack([P[i, 0] + cos(a) * r[i] * .9, sin(a) * r[i] * .75, P[i, 2] + cos(a) * r[i] * .4 * s], 1) for i in range(3)]); uv = np.stack([np.stack([np.arange(n + 1) / n * .4, np.full(n + 1, l)], 1) for l in (0, .15, .34)]); q = orient(grid(b, m, uv, wv=True)); o += [q.tint(c), q.flip().sc(1, .9, 1).tint(A3(c) * .4)]
        o += [bx(st, .035 * k, .006, .44 if kind == 0 else .60, .001, 'cloth').tint(col(st, '#b5121c', '#D9553F')).mv(s * .022 * k, -.066 * k, -.34 if kind == 0 else -.42).rot('x', -1.5) for s in (-1, 1)]; o += [ball(st, .008 * k, 'steel', 6).mv(0, -.070 * k, z) for z in np.linspace(-.17, -.5, 6)] if not st.lod else []
    o += [wire(catmull([(-.17 * k, 0, -.115), (0, 0, -.045), (.17 * k, 0, -.115)], 3), .006 * k, 5, 'teak'), wire(catmull([(0, 0, -.045), (0, 0, -.01), (.018, 0, .012), (.0, 0, .030), (-.016, 0, .016)], 3), .002 * th(st, 1.8), 4, 'steel')]; p = join(o); return p if not H else p.cp(v=p.v + np.stack([vnoise(p.v, 5, seed + j, 2) for j in range(3)], 1) * [[.02, .02, .03]])
def folded(st, W=.30, D_=.22, h=.03, m='fabricstripe', c=(1, 1, 1)): p = soft(st, W, D_, h * st.pick(1, 1, 1.3), h * .3, h * .48, m, True, 2, 2); return p.tint(c)
def stack_(st, n, W, D_, seed, ms=('fabricstripe', 'fabricsin', 'cloth')):
    g = RG(seed); o = []; z = 0; cs = ['#ffffff', '#ffffff', '#8c2a3a', '#ffffff', '#24324f', '#ffffff', '#c98a1c']; cS = ['#ffffff', '#ffffff', '#D9553F', '#ffffff', '#6B3048', '#ffffff', '#D8A23C']
    for i in range(n): h = .030 + .012 * g.random(); j = g.integers(7); m = ms[2] if cs[j] != '#ffffff' else ms[g.integers(2)]; p = folded(st, W * (1 - .05 * g.random()), D_, h, m, col(st, cs[j], cS[j]) * (.8 + .3 * g.random())).cp(); p.uv = p.uv + g.random(2); o.append(p.rot('z', g.normal() * st.pick(1.5, 7, 1)).mv(g.normal() * .005, g.normal() * .005, z)); z += h * st.pick(1, 1, 1.3) * .97
    return join(o)
def bag(st, seed=0):
    """shoulder bag with pompoms, strap top at z=0"""
    k = st.pick(1, 1, 1.25); p = pillow(rr(.24 * k, .26 * k, .03, 3), .045, 'fabricstripe', 3, 3.); p = p.rot('x', 0).mv(0, 0, -.62); g = RG(seed); o = [p + p.sc(1, -1, 1).mv(0, .002, 0)]; o.append(wire(catmull([(-.11 * k, 0, -.50), (-.10 * k, 0, -.25), (-.02, 0, 0), (.02, 0, 0), (.10 * k, 0, -.25), (.11 * k, 0, -.50)], 4), .010 * k, 5, 'fabricstripe')); cs = [col(st, a, b) for a, b in (('#c21f3a', '#D9553F'), ('#e8b930', '#D8A23C'), ('#1f7a56', '#1F8A86'), ('#d8568e', '#E8694A'))]
    for i in range(5 if not st.lod else 0): x = (i - 2) * .05 * k; o += [wire([(x, -.01, -.74 * 1.0), (x, -.01, -.79 - .02 * (i % 2))], .0015, 3, 'cloth'), ball(st, .017 * k, 'cloth', 8).tint(cs[i % 4]).mv(x, -.01, -.80 - .02 * (i % 2))]
    return join(o)
@asset('StallClothes', 'Market', 'แผงผ้าชาวเขา')
def stallclothes(st):
    H, SS = st.k == 'H', st.k == 'S'; pk = st.pick; g = RG(241); W, D_ = 2.6, 1.5; o = stallframe(st, W, D_, [col(st, '#24324f', '#6B3048', '#22262f'), col(st, '#b5662a', '#E8694A', '#57402c')], None, 9, .62, 'fabricstripe', seed=4)
    zr = pk(1.88, 1.86, 1.84); r = pk(.012, .012, .024); o += [rod(st, (-W / 2, -.55, zr), (W / 2, -.55, zr - pk(0, .42, 0)), r, 'steel', 9), rod(st, (-W / 2, .60, zr + .1), (W / 2, .60, zr + .1), r, 'steel', 9)]
    for i in range(pk(8, 5, 6)):                                             # front rail: jackets, skirts, tunics
        x = -W / 2 + .20 + i * (W - .40) / (pk(8, 5, 6) - 1); 
        kd = (0, 1, 0, 2)[i % 4]; q = garment(st, kd, i, ('fabricstripe', 'fabricsin', 'fabricstripe', 'cloth')[i % 4], (1, 1, 1) if i % 4 != 3 else col(st, '#1c1d26', '#3A1A30')); q = q if kd != 1 else q; sc = (.86, .72, .86, .78)[i % 4]; zz = zr - pk(0, .42, 0) * (x / W + .5); o.append(q.sc(sc).rot('z', pk(24, 40, 14) * (-1) ** i + g.normal() * 6).mv(x, -.55, zz - .015))
    for i in range(pk(6, 3, 4)): x = -W / 2 + .26 + i * (W - .52) / (pk(6, 3, 4) - 1); o.append(slab(np.stack([np.stack([x + np.linspace(-.17, .17, 7), .57 + .010 * sin(np.linspace(0, 12, 7) + z * 3 + i), np.full(7, z)], 1) for z in np.linspace(zr + .12, .75, 6)], 1), .004, ('fabricsin', 'fabricstripe')[i % 2]).tint(st.tints(1, .1)[0]))
    for i, x in enumerate(np.linspace(-1.0, 1.0, pk(6, 4, 5))): o.append(stack_(st, pk(6, 4, 4) - i % 3, .31, .25, i + 3).mv(x, -.42 + .01 * (i % 2), .62)); o.append(stack_(st, pk(4, 2, 3) + i % 2, .31, .25, i + 13).mv(x, -.12, .62)) if i % 2 == 0 or not H else None
    o += [bag(st, i).rot('z', s * 90).mv(s * (W / 2 + .05), y, 1.95 - (pk(0, .5, 0) if s > 0 else 0)) for i, (s, y) in enumerate(((-1, -.45), (-1, -.1), (1, -.1), (1, .25)))]; ht = lathe([(.002, .13), (.05, .12), (.085, .06), (.095, .0), (.088, .0), (.078, .055), (.045, .11), (.002, .12)], max(9, st.n(18)), 'fabricstripe', 0, False); o += [(ht + ball(st, .025, 'cloth', 8).tint(col(st, '#c21f3a', '#D9553F')).mv(0, 0, .15)).mv(x, .08, .62) for x in (-.72, -.40, .72)] if not H else [ht.mv(-.4, .08, .62)]
    return fin(st, join(o) + tuft(st, 1.3, 70, .32, 63).sc(1, .8, 1), 65, .012, (0, 2.5), .8, toon=(1.04, .96, 0))
def roll(st, L=.95, r=.055, m='fabricsin', c=(1, 1, 1), seed=0):
    """bolt of cloth along x with a loose end"""
    r = r * st.pick(1, 1, 1.2); n = max(9, st.n(18)); p = lathe([(.002, 0), (r * .98, 0), (r, .004), (r, L - .004), (r * .98, L), (.002, L)], n, m, 0, False).rot('y', 90).mv(-L / 2, 0, 0); e = [ringt(st, r * f, .0022, 'cloth', 16, 4, ax='x').tint((.55, .5, .45)).mv(s * L / 2, 0, 0) for f in (.3, .6, .85) for s in (-1, 1)] if not st.lod else []; t = np.linspace(0, 1, 5); fl = slab(np.stack([np.stack([np.linspace(-L / 2, L / 2, 9), np.full(9, -r - .004 - .012 * t_) + .004 * sin(np.linspace(0, 14, 9)), np.full(9, .0 - .16 * t_)], 1) for t_ in t], 1), .003, m); return join([p, fl] + e).tint(c)
@asset('StallTextile', 'Market', 'แผงผ้าซิ่นและผ้าทอ')
def stalltextile(st):
    H, SS = st.k == 'H', st.k == 'S'; pk = st.pick; g = RG(251); W, D_ = 2.6, 1.5; o = stallframe(st, W, D_, [col(st, '#6d1230', '#6B3048', '#33161f'), col(st, '#d2a344', '#D8A23C', '#6e5c38')], None, 9, .55, 'fabricsin', seed=5); r = pk(.012, .012, .024); zr = 1.93
    for i in range(pk(9, 5, 7)): x = -W / 2 + .17 + i * (W - .34) / (pk(9, 5, 7) - 1); L = (.95, .80, 1.05)[i % 3]; w = pk(.115, .115, .15); ph = i * 1.7; zz = zr - pk(0, .36, 0) * (x / W + .5); q = slab(np.stack([np.stack([np.linspace(-w, w, 9), .012 * sin(np.linspace(0, 11, 9) + ph + z * 2), np.full(9, z)], 1) for z in np.linspace(0, -L, 7)], 1), .003 * th(st, 2), ('fabricsin', 'fabricstripe', 'cloth')[i % 3]).tint(st.tints(1, .08)[0] * (1 if i % 3 != 2 else col(st, ('#a5562a', '#2f4f5a', '#7a2f4a')[i % 9 // 3], ('#D9553F', '#1F8A86', '#6B3048')[i % 9 // 3]))); fr = [wire([(u, 0, -L), (u + g.normal() * .004, 0, -L - .05)], .0016 * th(st, 2.2), 3, 'cloth', cap=False).tint((.9, .85, .7)) for u in np.linspace(-w, w, pk(13, 9, 7))] if not st.lod else []; o.append(join([q] + fr).rot('x', 0).mv(x, -.55 + .015 * (i % 2), zz)) if not (abs(x) < .0) else None
    o.append(rod(st, (-W / 2, -.55, zr + .004), (W / 2, -.55, zr + .004 - pk(0, .36, 0)), r, 'bamboo', 9)); T = .55; cs = [('fabricsin', '#ffffff', '#ffffff'), ('cloth', '#8c2a3a', '#D9553F'), ('fabricstripe', '#ffffff', '#ffffff'), ('cloth', '#2f4f5a', '#1F8A86'), ('fabricsin', '#e0d0c0', '#ffffff'), ('cloth', '#c98a1c', '#D8A23C'), ('cloth', '#5a2f5a', '#6B3048')]; k = 0; nn = pk(6, 6, 5); rd_ = pk(.055, .055, .066)
    for l in range(3):                                                        # stacked bolts
        for i in range(nn - l): k += 1; m, c, c_ = cs[k % 7]; o.append(roll(st, .95 + .1 * g.random(), .055, m, col(st, c, c_), k).mv(-.62 + g.normal() * .02, -.62 + (i + l * .5) * rd_ * 2.05 * (1 if not SS else 1.0) + rd_, T + rd_ + l * rd_ * 1.75)) if not (H and g.random() < .35) else None
    for i in range(pk(4, 3, 3)): o += [stack_(st, pk(7, 4, 5) - i % 2 * 2, .32, .26, 30 + i).mv(.16 + i * .345, -.46, T), stack_(st, pk(6, 3, 4), .32, .26, 40 + i).mv(.16 + i * .345, -.14, T)]
    o += [roll(st, .9, .055, cs[i % 7][0], col(st, cs[i % 7][1], cs[i % 7][2]), i).rot('y', -84).rot('z', 20 * i).mv(.2 + i * .15, .42, .46) for i in range(pk(6, 3, 4))]
    return fin(st, join(o) + tuft(st, 1.3, 70, .32, 64).sc(1, .8, 1) + ivy2(st, [(-1.3, .7, 0), (-1.28, .7, .9), (-1.3, .72, 1.8), (-1.1, .7, 2.45)], 64, .008, 60, .10, .02), 66, .012, (0, -2.5), .8, toon=(1.04, .96, 0))
# ------------------------------------------------------------------ paper lanterns
def cutsheet(P, strip=0, c=(1, 1, 1), t=.0015, w=None, m='tungcut'):
    """cut paper on the point grid P (along, across), pattern strip 0 stars 1 net 2 scallops 3 lace; seen from both sides"""
    P = np.asarray(P, float); n, k = P.shape[:2]; md = P[:, k // 2]; s = np.r_[0, np.cumsum(np.linalg.norm(np.diff(md, axis=0), axis=1))]; w = w or np.linalg.norm(np.diff(P[n // 2], axis=0), axis=1).sum(); u = .25 * (strip + .012 + .976 * np.linspace(0, 1, k)); uv = np.stack([np.broadcast_to(u, (n, k)), np.broadcast_to((1 - .25 * s / w)[:, None], (n, k))], -1); g = grid(P, m, uv); N = gnorm(P); return (agree(grid(P + N * t / 2, m, uv), N) + agree(grid(P - N * t / 2, m, uv), -N)).tint(c)
def tail(st, L, w, c, strip=2, seed=0, n=5, sway=.02):
    """paper streamer hanging from the origin, facing -y"""
    n = max(2, n >> st.lod); g = RG(seed); z = np.linspace(0, -L, n + 1); ph = g.random() * 6; x = sway * L * sin(z / L * 3 + ph) * (z / -L); y = sway * L * cos(z / L * 4 + ph) * (z / -L); return cutsheet(np.stack([np.stack([x + s * w / 2, y, z], 1) for s in (-1, 0, 1)], 1), strip, c)
def lcol(st, i): return [col(st, a, b, h) for a, b, h in (('#c8202a', '#D9553F', '#5a2420'), ('#f3e9d6', '#F6E7CF', '#8a8068'), ('#e8a21c', '#D8A23C', '#7a6030'), ('#d85a86', '#E8694A', '#5e3a40'), ('#6f9a3a', '#1F8A86', '#3a4630'), ('#7a3f8a', '#6B3048', '#34283a'))][i % 6]
def lant_oct(st, R=.18, c=0, c2=1, on=True, tails=True, seed=0, lost=(), n=8, squash_=1., tl=.38):
    """many-sided khom lantern, centred. The upright windows are cut paper in front of the light, slopes are coloured paper"""
    k = th(st, 1.9); g = RG(seed); lv = [(.50, .98), (1., .40), (1., -.40), (.50, -.98)] if st.k != 'S' else [(.56, .92), (1.06, .44), (1.06, -.44), (.56, -.92)]; a = (np.arange(n + 1) + .5) * 2 * pi / n; V = np.stack([np.stack([cos(a) * r * R, sin(a) * r * R, np.full(n + 1, z * R * squash_)], 1) for r, z in lv]); o = []; warm = (1.35, 1.05, .72) if on else (.62, .58, .52)
    for l in range(3):
        for i in range(n):
            if (l, i) in lost: continue
            A, B, C_, D0 = V[l, i], V[l, i + 1], V[l + 1, i + 1], V[l + 1, i]; m3 = 3 if st.lod < 2 else 2; q = np.linspace(0, 1, m3)[:, None, None]; s = np.linspace(0, 1, m3)[None, :, None]; P = (A * (1 - s) + B * s) * (1 - q) + (D0 * (1 - s) + C_ * s) * q; ct = P.reshape(-1, 3).mean(0); N = nz(np.cross(B - A, D0 - A)); N = N * np.sign((N * ct).sum()); P[1, 1] += N * R * .03 * (m3 > 2)
            if l == 1: o.append(cutsheet(P, 0, lcol(st, c2) * (1.1 if on else .8), .002))
            else: cl = lcol(st, c if (i + l) % 2 == 0 or n < 7 else c2); e = P + 0; o += [slab(P, .0022, 'paper').tint(np.minimum(cl * warm, 1.6)), cutsheet(P * [1, 1, 1] + N * .0035, 0 if l else 3, col(st, '#e2b04a', '#D8A23C') * (1.15 if on else .7), .0008)] if not st.lod else [agree(grid(P, 'paper'), np.broadcast_to(N, P.shape)).tint(np.minimum(cl * warm, 1.6))]
    core = lathe([(.002, -.62 * R * squash_), (.55 * R, -.60 * R * squash_), (.86 * R, -.38 * R * squash_), (.86 * R, .38 * R * squash_), (.55 * R, .60 * R * squash_), (.002, .62 * R * squash_)], n * 2, 'glow' if on else 'paper', 0, False); o.append(core if on else core.tint((.20, .18, .15)))
    for i in range(n if st.lod < 2 else 0): o.append(wire(V[:, i], .0042 * k * (R / .18) ** .5, st.n(5, 3), 'bamboo'))
    o += [wire(V[l, :n], .0046 * k * (R / .18) ** .5, st.n(5, 3), 'bamboo', closed=True) for l in (range(4) if st.lod < 2 else ())]; o += [cyl(lv[0][0] * R * .9, lv[0][0] * R * .9, .004, n, 0, 'bamboo').mv(0, 0, s * lv[0][1] * R * squash_ - .002) for s in (-1, 1)]
    if tails:
        for i in range(n):
            if g.random() < st.pick(0, .35, 0) or (st.k == 'S' and i % 2) or (st.lod == 2 and i % 2): continue
            o += [tail(st, tl * (R / .18) * (.9 + .2 * (i % 2)), .042 * k ** .5 * (R / .18), lcol(st, (c2, c)[i % 2]) * (1.05 if on else .8), 2, seed + i).rot('z', math.degrees(a[i]) + 90).mv(*V[2, i])]
        o.append(tail(st, tl * 1.35 * (R / .18), .085 * k ** .5 * (R / .18), lcol(st, c), 0, seed + 20).mv(0, 0, -.98 * R * squash_)); o += [ball(st, .012 * k, 'gilt', 8).mv(*V[1, i]) for i in range(n)] if not st.lod else []
    return join(o)
def lant_star(st, R=.24, c=0, c2=2, on=True, tails=True, seed=0, n=5, lost=()):
    """star lantern: five hollow points on a bamboo frame, light in the cut-paper heart"""
    k = th(st, 1.9); n = st.pick(n, n, n); a = pi / 2 + np.arange(2 * n + 1) * pi / n; ri = st.pick(.44, .44, .58); O = np.stack([cos(a) * np.where(np.arange(2 * n + 1) % 2 == 0, 1, ri) * R, 0 * a, sin(a) * np.where(np.arange(2 * n + 1) % 2 == 0, 1, ri) * R], 1); d = st.pick(.30, .30, .40) * R; o = []; warm = (1.35, 1.05, .72) if on else (.62, .58, .52); f = .46
    for sd in (-1, 1):
        C_ = A3([0, sd * d, 0])
        for i in range(2 * n):
            if (sd, i) in lost: continue
            A, B = O[i], O[i + 1]; a1, b1 = C_ + (A - C_) * f * (1 if i % 2 else .62), C_ + (B - C_) * f * (.62 if i % 2 else 1); P = np.stack([np.stack([a1, (a1 + b1) / 2, b1]), np.stack([(a1 + A) / 2, (a1 + b1 + A + B) / 4, (b1 + B) / 2]), np.stack([A, (A + B) / 2, B])]); o.append(slab(P, .0022, 'paper').tint(np.minimum(lcol(st, c if i % 2 else c2) * warm, 1.6)))
        q = np.stack([C_ + (O[i] - C_) * f * (1 if i % 2 else .62) for i in range(2 * n + 1)]); o.append(cutsheet(np.stack([np.broadcast_to(C_ * [1, .97, 1], q.shape), (q + C_) / 2, q]).transpose(1, 0, 2), 0, lcol(st, 1) * (1.1 if on else .7), .002, w=R * .35)); o += [wire([C_, O[i]], .0038 * k, st.n(5, 3), 'bamboo') for i in range(2 * n)]
    core = ball(st, R * .30, 'glow' if on else 'paper', 12, .62).rot('x', 0).sc(1, d / R / .36 * .55, 1.55); o.append(core if on else core.tint((.2, .18, .15))); o += [wire(O[:-1], .0052 * k, st.n(6, 3), 'bamboo', closed=True), wire(catmull(O[:-1] * 1.0, 1), .003 * k, 3, 'gilt', closed=True).mv(0, -.004 * k, 0)]
    if tails:
        for i in range(0, 2 * n, 2):
            if abs(O[i][2] - R) < 1e-6 or (st.k == 'H' and i == 4): continue
            o += [tail(st, .34 * R / .24 * (1.25 if O[i][2] < 0 else .9), .055 * k ** .5 * R / .24, lcol(st, (c2, c)[i // 2 % 2]), 2, seed + i).mv(*O[i]), ball(st, .013 * k, 'gilt', 8).mv(*O[i])]
        o.append(tail(st, .46 * R / .24, .10 * k ** .5 * R / .24, lcol(st, c), 0, seed + 9).mv(0, 0, O[n][2] if n % 2 else -R * ri))
    return join(o)
def lant_net(st, R=.15, on=True, seed=0, tiers=5):
    """tung sai mu: tiers of cut paper net under a hexagonal lantern head"""
    k = th(st, 1.9); n = st.n(24, 9); o = [lant_oct(st, R, 0, 1, on, False, seed, st.pick((), ((0, 1), (0, 2), (1, 2)), ()), 6)]; z = -.62 * R; g = RG(seed); H_ = st.pick(.20, .20, .24) * R / .15; tiers = tiers if st.k != 'S' else tiers - 1
    for t in range(tiers):
        if st.k == 'H' and t == 3: z -= H_; continue
        a = np.linspace(0, 2 * pi, n + 1); q = np.linspace(0, 1, 6 if not st.lod else 3); f = 1 - .10 * t; rr_ = R * f * (np.interp(q, [0, .15, .55, .85, 1.], [.50, .78, 1.02, .72, .50]) if st.k != 'S' else np.interp(q, [0, .2, .55, .85, 1.], [.5, 1.05, 1.22, 1.0, .5])); P = np.stack([np.stack([cos(a) * r * (1 + .06 * sin(a * 9 + t)), sin(a) * r * (1 + .06 * sin(a * 9 + t)), np.full(n + 1, z - H_ * s_)], 1) for r, s_ in zip(rr_, q)], 1); u = .25 + .25 * (.012 + .976 * np.abs(((np.arange(n + 1) / n * 6) % 2) - 1)); uv = np.stack([np.broadcast_to(u[:, None], P.shape[:2]), np.broadcast_to(.95 - q * .34, P.shape[:2])], -1); gs = grid(P, 'tungcut', uv); gs = agree(gs, (P - [0, 0, 0]) * [1, 1, 0]); o.append((gs + gs.flip().sc(.99, .99, 1)).tint(lcol(st, (1, 0, 2, 3, 1)[t % 5]))); o.append(ringt(st, R * f * .50, .004 * k, 'bamboo', 18, 5).mv(0, 0, z)); z -= H_
    o += [tail(st, .40 * R / .15, .036 * k ** .5 * R / .15, lcol(st, i % 3), 2, seed + i).rot('z', i * 60).mv(cos(i * pi / 3) * R * .4, sin(i * pi / 3) * R * .4, z) for i in range(6) if not (st.k == 'H' and i in (1, 4))]; return join(o)
def cord(st, h, z0=0.): return wire([(0, 0, z0), (0, 0, z0 + h)], .003 * th(st, 2), 5, 'weave').tint((.6, .5, .4)) + ringt(st, .012 * th(st, 1.6), .0025 * th(st, 1.6), 'steel', 12, 5, ax='y').mv(0, 0, z0 + h - .012)
def hung(st, p, seed, dust=.4): return fin(st, p.mv(0, 0, -p.bb()[1][2]), seed, .010, st.pick((0, 0), (4, 5), (0, 0)), 5, .8, drop=False, dust=0)
@asset('LannaLantern_A', 'Festival and craft', 'โคมดาวล้านนา', hang=True)
def lanterna(st): R = st.pick(.27, .27, .29); return hung(st, lant_star(st, R, 0, 2, True, True, 1, lost=st.pick((), ((-1, 3), (-1, 4), (1, 7)), ())) + cord(st, .22, R), 70)
@asset('LannaLantern_B', 'Festival and craft', 'โคมแปดเหลี่ยม', hang=True)
def lanternb(st): R = .20; return hung(st, lant_oct(st, R, 3, 1, True, True, 2, st.pick((), ((0, 6), (1, 5), (2, 5), (2, 6)), ())) + cord(st, .20, .98 * R), 71)
@asset('LannaLantern_C', 'Festival and craft', 'โคมตุงไส้หมู', hang=True)
def lanternc(st): R = .16; return hung(st, lant_net(st, R, True, 3) + cord(st, .18, .98 * R), 72)
@asset('LanternString', 'Festival and craft', 'สายโคมล้านนา', hang=True, module='6 m along x')
def lanternstring(st):
    H = st.k == 'H'; L = 6.; sag = st.pick(.32, .75, .42); n = st.pick(9, 9, 7); X = np.linspace(-L / 2, L / 2, 40 >> st.lod); zf = lambda x: -sag * (1 - (2 * x / L) ** 2) + st.pick(0, -.10 * sin(x * 2.1), 0); o = [wire(np.c_[X, 0 * X, zf(X)], .006 * th(st, 1.8), st.n(5, 3), 'rubber')]
    for i in range(n):
        x = -L / 2 + (i + .5) * L / n; lit = not H or i in (2, 6); c, c2 = ((0, 1), (2, 0), (1, 3), (4, 1), (3, 2))[i % 5]
        if H and i in (4, 7): o.append(wire([(x, 0, zf(x)), (x + .01, .01, zf(x) - .14)], .003, 4, 'weave')); continue
        q = lant_star(st, .185, c, c2, lit, True, i) if i % 3 == 1 else lant_oct(st, .135, c, c2, lit, True, i, ((0, 2), (1, 3)) if H and i % 2 else (), 6, 1., .30); r = .185 if i % 3 == 1 else .132; q = q.rot('z', i * 17 if i % 3 != 1 else 0) + wire([(0, 0, r), (0, 0, r + .10)], .003 * th(st, 2), 4, 'weave'); q = q.mv(0, 0, -r - .10); o.append(q.rot('y', st.pick(0, (i * 37 % 23) - 11, 0)).mv(x, 0, zf(x)))
    return fin(st, join(o), 73, 0, (0, 0), 2, .8, drop=False, dust=0, toon=None)
@asset('SkyLantern', 'Festival and craft', 'โคมลอย')
def skylantern(st):
    H, SS = st.k == 'H', st.k == 'S'; pk = st.pick; m = 48 // (1, 2, 4)[st.lod]; pr = catmull(pk([(.205, 0), (.235, .12), (.275, .34), (.300, .60), (.285, .78), (.215, .89), (.10, .935), (.012, .94)], [(.205, 0), (.235, .12), (.275, .34), (.300, .60), (.285, .78), (.215, .89), (.10, .935), (.012, .94)], [(.17, 0), (.27, .10), (.36, .30), (.395, .52), (.35, .72), (.23, .85), (.10, .90), (.012, .905)]), 3 if not st.lod else 1); a = np.linspace(0, 2 * pi, m + 1); sm = pk(4, 4, 8); q = np.abs(cos(a * sm / 2)); 
    r = pr[:, :1] * (1 + (pk(.035, .05, -.05) * (np.abs(sin(a * sm / 2)) - .6))[None]); P = np.stack([cos(a) * r, sin(a) * r, np.broadcast_to(pr[:, 1:], r.shape)], -1); w = np.stack([vnoise(P.reshape(-1, 3), 7, k, 2) for k in range(3)], 1).reshape(P.shape) * pk(.007, .022, 0) * np.clip(pr[:, 1:, None] / .1, 0, 1); w[:, -1] = w[:, 0]; P = P + w
    if H: P[..., 2] -= .20 * np.exp(-((P[..., 0] - .18) ** 2 + (P[..., 1] + .1) ** 2) / .04) * (P[..., 2] > .55); keep = lambda i, j: not (4 < i < 9 and 27 < j < 32) and not (12 < i < 16 and 6 < j < 9)
    t = (P[..., 2] / .94)[..., None]; warm = np.clip(A3(pk((1.55, 1.12, .62), (.95, .70, .42), (1.5, 1.05, .55))) * (1 - t) + A3(pk((1.12, .84, .54), (.42, .37, .30), (1.12, .72, .42))) * t, 0, 1.6)
    uv = np.stack(np.broadcast_arrays(a[None] * .3, pr[:, 1:]), -1); g = grid(P, 'paper', uv); g = agree(g, (P - [0, 0, .45])); 
    if len(g.v) == P.shape[0] * P.shape[1]: g = g.tint(warm.reshape(-1, 3))
    if H and not st.lod: nr, nc = P.shape[0] - 1, P.shape[1] - 1; I, J = np.divmod(np.arange(nr * nc), nc); k = np.array([keep(i, j) for i, j in zip(I, J)]); g = Part(g.v, g.f[k], g.uv[k], g.m[k], g.c) if len(g.f) == len(k) else g
    inn = g.flip().sc(.985, .985, .99); low = P[:max(3, len(P) // 3)] * [.97, .97, 1]; gi = agree(grid(low, 'glow' if not H else 'paper'), -(low - [0, 0, .45]) * [1, 1, 0]); o = [g, inn, gi if not H else gi.tint((.8, .5, .25))]
    k = th(st, 2.); r0 = pr[0, 0]; o += [ringt(st, r0, .0035 * k, 'steel' if not SS else 'bamboo', 40, 6), rod(st, (-r0, 0, 0), (r0, 0, 0), .0018 * k, 'steel', 5), rod(st, (0, -r0, .001), (0, r0, .001), .0018 * k, 'steel', 5), cyl(.040 * pk(1, 1, 1.3), .040 * pk(1, 1, 1.3), .022, 16, .003, 'crust').tint((1.1, .9, .6) if not H else (.3, .25, .2)).mv(0, 0, .002)]
    for i in range(3 if not H else 1): o.append(flame(st, .022 * pk(1, .7, 1.4), .12 * pk(1, .7, 1.2) * (1 - .22 * i)).mv(.016 * cos(i * 2.1) * (i > 0), .016 * sin(i * 2.1) * (i > 0), .022))
    if not st.lod: o += [wire(P[:, j] * [1.004, 1.004, 1], .0018 * k, 4, 'paper').tint(pk((1.2, .85, .5), (.4, .33, .25), hexc('#D9553F'))) for j in range(0, m, m // sm)]
    p = join(o); return fin(st, p, 74, 0, (9, 12), 1, .3, dust=0, toon=None)
# ------------------------------------------------------------------ krathong, flags
def krathong(st, kind=0):
    """banana-leaf float: trunk slice, rows of folded leaves, flowers, candle and three joss sticks"""
    H, SS = st.k == 'H', st.k == 'S'; pk = st.pick; g = RG(300 + kind); R = .115; k = pk(1, 1, 1.3); o = [cyl(R, R, .045, st.n(30, 10), .004, 'bananaleaf').tint((1.5, 1.45, 1.1) if not H else (.6, .5, .35))]; gr = lambda f=1.: st.tints(1, .14, .05)[0] * f * pk((.85, 1, .8), (.75, .55, .32), (1, 1, 1))
    def leafcone(L, w, t=.35):                                                # folded leaf: pointed, ridge outside
        s = A3([(-w / 2, 0, 0), (0, -w * t, .0), (w / 2, 0, 0)]); P = np.stack([s, s * [.92, .95, 1] + [0, 0, L * .35], s * [.55, .6, 1] + [0, 0, L * .72], s * [.02, .02, 1] + [0, .004, L]], 0); return slab(P, .0022 * th(st, 2), 'bananaleaf', uv=np.stack([P[..., 2], P[..., 0]], -1))
    rows = [(R + .004, .070, .055, 14, -34), (R + .001, .085, .058, 14, -20), (R - .010, .095, .055, 12, -8)] if kind == 0 else [(R + .008, .060, .050, 16, -58), (R + .004, .085, .052, 14, -30), (R - .012, .105, .052, 12, -14), (R - .035, .115, .048, 9, -5)]
    for j, (r, L, w, n, a) in enumerate(rows):
        n = pk(n, n, int(n * .62)); c = leafcone(L * pk(1, .9, 1.05), w * pk(1, 1, 1.55)); n = n // (1, 1, 2)[st.lod]
        for i in range(n):
            if H and g.random() < .22: continue
            o.append(c.rot('x', -a * -1 + g.normal() * pk(1.5, 9, 0)).tint(gr(.85 + .12 * j)).mv(0, -r, .012 + .010 * j).rot('z', (i + .5 * (j % 2)) * 360 / n))
    zt = .048; f = pk(1, .55, 1); ring = lambda n, r: np.stack([cos(a := np.arange(n) * 2 * pi / n + r * 40) * r, sin(a) * r, np.full(n, zt + .012)], 1); n1 = pk(14, 11, 9) // (1, 1, 2)[st.lod]
    P = ring(n1, R * .74); o.append(heads(st, P, P * [.5, .5, 0] + [0, 0, .08], .021 * k, 1, col(st, '#ee9a1a', '#D8A23C') * f, kind, 9, .75, .1)); n2 = pk(8, 5, 6); P = ring(n2, R * .42); o.append(heads(st, P + [0, 0, .014], P * [.4, .4, 0] + [0, 0, .08], .026 * k, 0 if kind == 0 else 3, col(st, ('#d8386a', '#8a3a96')[kind], ('#E8694A', '#6B3048')[kind]) * f, kind + 1, 10, .7, .1))
    if kind == 1: n3 = pk(7, 4, 5); P = ring(n3, R * 1.02); o.append(heads(st, P + [0, 0, .028], P * [1, 1, 0] + [0, 0, .10], .024 * k, 3, col(st, '#f3e9f0', '#F6E7CF') * f, 7, 10, .5, .1)); o += [garland(st, np.c_[cos(a := np.linspace(0, 2 * pi, 30)) * R * .98, sin(a) * R * .98, np.full(30, .050)], .0085 * k, col(st, '#f4efe2', '#F6E7CF') * f, col(st, '#c8202a', '#D9553F') * f, 3)]
    o += [candle(st, .0095 * k, .11 * pk(1, .7, 1), col(st, '#e8a21c', '#D8A23C') if not H else (.6, .55, .4), True, 1).mv(0, 0, zt)]; o += [join([wire([(0, 0, 0), (0, 0, .055)], .0011 * th(st, 2), 4, 'plastic').tint((.75, .12, .12)), wire([(0, 0, .055), (0, 0, .15)], .0017 * th(st, 2), 4, 'crust').tint(col(st, '#8a6a3a', '#D8A23C')), ball(st, .0022 * th(st, 2), 'glowred', 6).mv(0, 0, .15) if not H else Part()]).rot('x', 6 * cos(i * 2.1)).rot('y', 6 * sin(i * 2.1) + (40 if H and i == 1 else 0)).mv(.020 * cos(i * 2.1 + .6), .020 * sin(i * 2.1 + .6), zt) for i in range(3)]
    return fin(st, join(o), 75 + kind, .003, (5, 7), 8, .8, dust=.2)
@asset('Krathong_A', 'Festival and craft', 'กระทงใบตอง')
def krathonga(st): return krathong(st, 0)
@asset('Krathong_B', 'Festival and craft', 'กระทงดอกกล้วยไม้')
def krathongb(st): return krathong(st, 1)
def tung(st, L=3., w=.34, seed=0, segs=9):
    """long temple flag, top bar at z=0, facing -y: house-shaped head, panels of cut paper on coloured cloth between bamboo slats, tasselled tail"""
    H, SS = st.k == 'H', st.k == 'S'; pk = st.pick; k = th(st, 1.9); g = RG(seed); w = w * pk(1, 1, 1.35); segs = pk(segs, segs, 6); o = []; sway = lambda z: (.05 * sin(z * 1.7 + seed) * (-z) ** .5 * pk(1, 1.8, .8), .06 * sin(z * 1.3 + seed + 1) * (-z) ** .6 * pk(1, 2.0, .8)); hh = .34 * w / .34
    def strip(x0, x1, z0, z1, n=4, dy=0.): z = np.linspace(z0, z1, max(2, n >> st.lod) + 1); s = np.array([sway(q) for q in z]); return np.stack([np.stack([x + s[:, 0], s[:, 1] + dy + .010 * sin(x * 20 + z * 6), z], 1) for x in np.linspace(x0, x1, 4)], 1)
    hd = A3([(0, 0), (.5, -.62), (.5, -1.), (-.5, -1.), (-.5, -.62)]) * [w, hh]; o += [prism(hd, .006, .001, 'cloth').tint(lcol(st, 0)), wire([(0, 0, .0), (0, 0, .05)], .003 * k, 5, 'weave')]; o += [wire(np.c_[hd[:, 0], np.full(5, 0.), hd[:, 1]], .006 * k, 5, 'bamboo', closed=True)]; P = strip(-w * .42, w * .42, -hh * .60, -hh * .98, 2, -.008); o.append(cutsheet(P, 0, lcol(st, 2) * 1.15)); L2 = L - hh - .45; dz = L2 / segs; z = -hh
    for i in range(segs):
        z1 = z - dz; torn = H and i in (segs - 2,); cc = (1, 0, 2, 1, 3, 4)[i % 6]
        if not torn: o.append(slab(strip(-w / 2, w / 2, z, z1, 3), .003, 'cloth').tint(lcol(st, cc) * .95)); 
        for dy, s in ((-.007, 1), (.007, -1)):
            if H and g.random() < .3: continue
            o += [cutsheet(strip(-w * .30, w * .30, z - .012, z1 + .012, 3, dy), 0, lcol(st, 1 if cc != 1 else 0) * 1.08)] + [cutsheet(strip(a, b, z - .008, z1 + .008, 3, dy), 3, lcol(st, 2) * 1.1) for a, b in ((-w * .49, -w * .33), (w * .33, w * .49))]
        s = sway(z1); o.append(rod(st, (s[0] - w * .54, s[1], z1), (s[0] + w * .54, s[1], z1), .0065 * k, 'bamboo', 7)); o += [ball(st, .011 * k, 'gilt', 7).mv(s[0] + e * w * .55, s[1], z1) for e in (-1, 1)] if not st.lod else []; z = z1
    s = sway(z); o += [tail(st, .42 * (1 - .25 * abs(i - 2) / 2), w * .19, lcol(st, (0, 2, 1, 2, 0)[i]), 2, seed + i).mv(s[0] + (i - 2) * w * .21, s[1], z) for i in range(5) if not (H and i in (1, 3))]; return join(o)
@asset('TungFlag', 'Festival and craft', 'ตุงล้านนา', hang=True)
def tungflag(st): k = th(st, 1.8); p = tung(st, st.pick(3.0, 2.9, 2.6), .34, 4).mv(0, 0, -.12) + bamboo(st, (-.26, 0, -.02), (.26, 0, -.02), .012 * k, seed=3) + wire([(-.2, 0, -.02), (0, 0, -.10), (.2, 0, -.02)], .003 * k, 4, 'weave'); return fin(st, p, 77, .01, (0, 3), 3, .8, drop=False, dust=0, toon=None)
@asset('TungPole', 'Festival and craft', 'เสาตุง')
def tungpole(st):
    H, SS = st.k == 'H', st.k == 'S'; pk = st.pick; Z = pk(4.7, 4.4, 4.1); k = pk(1, 1, 1.6); P = catmull([(0, 0, 0), (0, 0, Z * .55), (.02, 0, Z * .85), (.22, 0, Z), (.62, 0, Z + .06), (.92, 0, Z - .12)] if not H else [(0, 0, 0), (0, 0, Z * .55), (.05, 0, Z * .85), (.35, 0, Z * .97), (.72, 0, Z * .90), (.92, 0, Z * .78)], 5); o = [wire(P, np.linspace(.038, .012, len(P)) * k, st.n(10, 5), 'bamboo')]
    if not st.lod: o += [ringt(st, r * k * 1.06, .004 * k, 'bamboo', 12, 5).T(M4(frame(T_(P, i)), P[i])) for i, r in zip(range(1, len(P) - 1, 2), np.linspace(.037, .014, len(P))[1:-1:2])]
    e = P[-1]; o += [tung(st, pk(3.3, 2.7, 2.8), .36, 7).mv(e[0], 0, e[2] - .09), wire([e, e - [0, 0, .06]], .004 * k, 5, 'weave')]; o += [lathe([(.002, 0), (.20, 0), (.205, .03), (.15, .06), (.13, .16), (.15, .20), (.10, .235), (.048 * k, .25), (.048 * k, .20), (.002, .20)], st.n(28, 10), 'teak', .004, False), ringt(st, .152, .010 * k, 'gilt', 28, 6).mv(0, 0, .20)]; h0 = .30
    o += [garland(st, [(.05 * k * cos(a) * 1.1, .05 * k * sin(a) * 1.1, 1.35 + .10 * a / 6.28) for a in np.linspace(0, 12.5, 24)], .017 * pk(1, 1, 1.3), col(st, '#ee9a1a', '#D8A23C') * pk(1, .4, 1), None, 3)] + [heads(st, [(.05 * k, -.05, 1.35), (-.04 * k, -.055, 1.42), (0, -.07, 1.38)], (0, -1, .2), .035 * k, 0, col(st, '#c8202a', '#D9553F') * pk(1, .4, 1), 4)] + [tail(st, .5, .05 * k, lcol(st, i), 2, i).mv((i - 1) * .05, -.06 * k, 1.32) for i in range(3)]
    if SS: o.append(ball(st, .055, 'gilt', 14).mv(*e))
    return fin(st, join(o) + tuft(st, .22, 40, .3, 65), 78, .012, (2, -5), 1.2, .8, toon=None)
# ------------------------------------------------------------------ Bo Sang umbrellas
def sa_umbrella(st, R=.55, op=1., cell=0, hl=.78, seed=0):
    """oiled paper umbrella, top at z=0, handle down. op 1 open .. 0 shut"""
    H, SS = st.k == 'H', st.k == 'S'; k = th(st, 1.9); n = st.pick(28, 28, 16) // (1, 2, 3)[st.lod]; ph = np.radians(10 + 66 * op); pl = .30 * (1 - op) + .012; az = np.linspace(0, 2 * pi, 2 * n + 1); T = A3([.03, .28, .55, .8, 1.]) if not st.lod else A3([.03, .5, 1.]); bul = st.pick(.05, .05, .16); rad = lambda t: R * t * sin(ph); zz = lambda t: -R * cos(ph) * (t * (1 - bul * 2) + t * t * bul * 2) - R * .02 * t * t; f = 1 - pl * (np.arange(2 * n + 1) % 2)
    P = np.stack([np.stack([rad(t) * f * cos(az), rad(t) * f * sin(az), np.full(2 * n + 1, zz(t)) + .01 * R * (1 - f)], 1) for t in T], 1); cu = A3([cell % 2 * .5 + .25, .75 - cell // 2 * .5]); tt = np.broadcast_to(T, P.shape[:2]); uv = np.stack([cu[0] + .244 * tt * cos(az)[:, None], cu[1] + .244 * tt * sin(az)[:, None]], -1); o = []; g = RG(seed); br = np.arange(0, 2 * n + 1, 2 * n // 7 if H else 2 * n)
    if H:
        gone = {2, 3} if not st.lod else set(); 
        for i in range(n):
            if i % 14 in gone: continue
            o.append(slab(P[2 * i:2 * i + 3][::-1], .0022, 'umbrella', 'paper', uv[2 * i:2 * i + 3][::-1], None).tint(1))
    else: o.append(slab(P[::-1], .0022 * k, 'umbrella', 'paper', uv[::-1], uv[::-1] * 2, edge=False))
    E = P[::2, -1][:-1]; o.append(wire(E, .0024 * k, 4, 'cloth', closed=True).tint(col(st, '#1c1a1e', '#3A1A30')))
    for i in range(n): a = az[2 * i]; c_, s_ = cos(a), sin(a); L = A3([(rad(t) * c_ * .99, rad(t) * s_ * .99, zz(t) - .006 * k) for t in (.05, .35, .7, .99)]); m_ = (L[1] + L[2]) / 2; o.append(wire(L, .0028 * k, 3, 'bamboo')); o.append(wire([(.018 * c_, .018 * s_, zz(.5) * .5 - R * (.62 - .30 * op)), m_], .0020 * k, 3, 'bamboo')) if not st.lod else 0
    sl = zz(.5) * .5 - R * (.62 - .30 * op); hub = lambda z, h, r: cyl(r * k ** .5, r * k ** .5, h, 14, .002, 'teak').tint(col(st, '#5a3a28', '#6B3048')).mv(0, 0, z); o += [hub(-.045, .04, .020), hub(sl - .02, .035, .022), rod(st, (0, 0, .01), (0, 0, -hl), .0085 * k, 'bamboo', 10), lathe([(.030 * k, -.012), (.024 * k, .004), (.012 * k, .016), (.010 * k, .034), (.002, .040)], 14, 'lacquer', 0, False).tint((.5, .4, .4) if not SS else hexc('#D8A23C')), cyl(.013 * k, .013 * k, .07, 12, .003, 'teak').mv(0, 0, -hl - .005)]
    return join(o)
def u_tilt(R, op, hl): ph = np.radians(10 + 66 * op); return math.degrees(math.atan2(hl - R * cos(ph) * 1.02, R * sin(ph)))
@asset('BoSangUmbrella_A', 'Festival and craft', 'ร่มบ่อสร้าง (กาง)')
def bosanga(st): R, hl = st.pick(.58, .58, .60), st.pick(.84, .84, .74); p = sa_umbrella(st, R, 1., 0, hl).rot('z', 20); return fin(st, p.rot('x', u_tilt(R, 1., hl + .07)), 79, .008, (0, 0), 3, .6, dust=.2, toon=None)
@asset('BoSangUmbrella_B', 'Festival and craft', 'ร่มบ่อสร้าง (หุบครึ่ง)')
def bosangb(st):
    k = th(st, 1.6); hl = .84; o = [sa_umbrella(st, .56, .42, 1, hl).mv(0, 0, hl + .10), lathe([(.002, 0), (.15, 0), (.155, .02), (.11, .045), (.045, .06), (.035, .15), (.040, .17), (.016, .172), (.016, .06), (.002, .06)], st.n(26, 10), 'teak', .003, False), ringt(st, .152, .006 * k, 'gilt', 28, 6).mv(0, 0, .022)]; return fin(st, join(o), 80, .006, (4, 9), 3, .6, dust=.3, toon=None)
@asset('BoSangUmbrella_C', 'Festival and craft', 'ร่มบ่อสร้างแขวน', hang=True)
def bosangc(st):
    k = th(st, 1.7); o = [bamboo(st, (-1.05, 0, -.03), (1.05, 0, -.03), .020 * k, seed=9), wire([(-.95, 0, -.03), (-.95, 0, .0)], .004, 4, 'weave'), wire([(.95, 0, -.03), (.95, 0, .0)], .004, 4, 'weave')]; S = [(-.78, .20, .34, 1., 1, 25), (-.28, .52, .40, 1., 0, -14), (.24, .22, .30, .45, 2, 0), (.62, .60, .38, 1., 3, 18), (.92, .16, .26, .9, 1, -20)]
    for i, (x, d, R, op, c, a) in enumerate(S):
        if st.k == 'H' and i == 2: continue
        o += [wire([(x, 0, -.05), (x, 0, -.05 - d - .04)], .0024 * th(st, 2), 4, 'weave'), sa_umbrella(st, R, op, c, R * 1.35, i).rot('x', a * .8).rot('y', a * st.pick(.3, 1.4, .3)).mv(x, 0, -.09 - d)]
    return fin(st, join(o), 81, .006, (0, 3), 3, .6, drop=False, dust=0, toon=None)
# ------------------------------------------------------------------ temple and craft pieces
def spinband(st, r, z, h, d, n, lobes, m='gilt', up=True, pw=.6):
    """ring of embossed petals on a round body: radius r (function of z or number)"""
    a = np.linspace(0, 2 * pi, n + 1); q = np.linspace(0, 1, 5 if not st.lod else 3); R = r if callable(r) else (lambda z_: r + 0 * z_); P = np.stack([np.stack([(R(z + h * t) + d * (np.abs(cos(a * lobes / 2)) ** pw) * sin(pi * min(max(t, .0), 1)) ** .6) * cos(a), (R(z + h * t) + d * (np.abs(cos(a * lobes / 2)) ** pw) * sin(pi * min(max(t, .0), 1)) ** .6) * sin(a), np.full(n + 1, z + h * t)], 1) for t in q]); return agree(grid(P, m, wv=False), P * [1, 1, 0])
def kanoktop(st, w, h, d=.03, m='gilt', m2='teak'):
    """carved crest board: flame leaves growing from the middle, foot at z=0"""
    o = [prism(np.r_[[(-w / 2, 0), (w / 2, 0)], [(w / 2 * cos(t), h * .16 + h * .42 * sin(t) ** .7) for t in np.linspace(.0, pi, 13)]], d, .004 * st.bev, m2)]; q = st.pick(1, 1, 1.3); n = 4 if not st.lod else 2
    for s in (-1, 1): o += [K.leaf(h * (.62 - .10 * i) * q, h * .22 * q, d * 1.5, m, .35 * s).rot('y', s * (12 + 20 * i)).mv(s * w * (.07 + .115 * i), 0, h * (.34 - .05 * i)) for i in range(n)]
    o.append(K.leaf(h * .80 * q, h * .30 * q, d * 1.8, m, 0).mv(0, 0, h * .34)); o += [lathe([(h * .13, 0), (h * .12, .008), (h * .04, .018), (.001, .02)], 14, m, 0, False).rot('x', s * 90).mv(0, -s * d / 2, h * .30) for s in (1, -1)]; return join(o)
@asset('Gong', 'Festival and craft', 'ฆ้อง')
def gong(st):
    H, SS = st.k == 'H', st.k == 'S'; pk = st.pick; k = pk(1, 1, 1.35); R = pk(.36, .36, .40); Z = pk(1.18, 1.18, 1.10); X = R + pk(.16, .16, .19); o = []; wd = pk((1, 1, 1), (.8, .8, .8), (1, 1, 1))
    for s in (-1, 1): 
        o += [loft([(.050 * k, .08), (.050 * k, .22), (.034 * k, .25), (.030 * k, .60), (.036 * k, .63), (.030 * k, .66), (.030 * k, Z - .06), (.046 * k, Z)], 'square', b=.006 * st.bev, m='teak', r=.003).mv(s * X, 0, 0).tint(wd), bx(st, .10 * k, .46, .09 * k, .014, 'teak').tint(wd).mv(s * X, 0, .045 * k)] + [bx(st, .115 * k, .10, .05 * k, .010, 'teak').tint(wd).mv(s * X, t * .19, .025 * k) for t in (-1, 1)]; o += [ringt(st, .052 * k, .006 * k, 'gilt', 4, 6).rot('z', 45).sc(1, 1, 1).mv(s * X, 0, z) for z in ()] + [K.leaf(.16 * k, .06 * k, .02 * k, 'gilt', .3 * s).rot('y', s * 24).mv(s * (X + .02), 0, Z + .05)]
    o += [bx(st, 2 * X + .20, .075 * k, .085 * k, .012, 'teak').tint(wd).mv(0, 0, Z + .035), bx(st, 2 * X, .05 * k, .05 * k, .008, 'teak').tint(wd).mv(0, 0, .18), kanoktop(st, X * 1.3, .26, .035 * k).mv(0, 0, Z + .075)]
    pr = [(.002, .010), (R * .15, .006), (R * .19, -.004), (R * .22, -.028), (R * .30, -.032), (R * .55, -.024), (R * .80, -.020), (R * .93, -.010), (R, .012), (R * .985, .075), (R * .96, .075), (R * .965, .016), (R * .9, .002), (R * .3, -.016), (.002, .0)]; b = A3(pk((.80, .72, .62), (.50, .48, .42), (1, 1, 1))); g_ = lathe([(max(r, .002), -z + .03) for r, z in [(q[0], -q[1]) for q in pr]][::1], st.n(48, 12), 'gilt', 0, False)
    face = lathe([(R * .96, -.075), (R * .985, -.075), (R, -.012), (R * .97, .010), (R * .90, .020), (R * .62, .024), (R * .34, .030), (R * .24, .030), (R * .21, .040), (R * .19, .066), (R * .13, .082), (.002, .086)], st.n(48, 12), 'gilt', 0, False); back = face.flip().sc(.985, .985, 1).mv(0, 0, -.006); g_ = (face + back).tint(b) + join([ringt(st, R * q, .0035 * k, 'gilt', 44, 5).tint(b * .7).mv(0, 0, z) for q, z in ((.42, .029), (.64, .024), (.86, .021))]); g_ = dent(st, g_, .012, 5, 3).rot('x', 90).mv(0, 0, Z - R - .13); o.append(g_ if not H else g_.rot('y', 7).mv(.05, 0, -.03)); h0 = Z - R - .13
    for s in (-1, 1): a = pi / 2 + s * .42; o.append(wire(catmull([(cos(a) * R * .96, .04, h0 + sin(a) * R * .96), (cos(a) * R * .9, .03, Z - .06), (s * .10, -.045 * k, Z + .05), (s * .12, .045 * k, Z + .05), (cos(a) * R * .96, .06, h0 + sin(a) * R * .96)], 3), .007 * k, 5, 'weave').tint(col(st, '#b5301c', '#D9553F'))) if not (H and s > 0) else None
    o += [rod(st, (X - .10, -.10, .19), (X - .26, -.13, .60), .012 * k, 'teak', 8), ball(st, .052 * k, 'cloth', 14, .95).tint(col(st, '#b5121c', '#D9553F')).mv(X - .275, -.133, .64)] if not H else [rod(st, (.1, -.35, .02), (.5, -.42, .02), .012, 'teak', 8), ball(st, .052, 'cloth', 14).tint(col(st, '#b5121c')).mv(.55, -.43, .052)]
    return fin(st, join([a for a in o if a is not None]) + tuft(st, .6, 40, .26, 66).sc(1, .5, 1), 82, .006, (0, 4), 2, .8, toon=None)
def drumbody(st, L, r0, r1, c, bands=4, m='lacquer'):
    """barrel along z from 0 to L with skins on both ends, nails and gold bands"""
    t = np.linspace(0, 1, 9 if not st.lod else 5); R = lambda z: r0 + (r1 - r0) * z / L + (.13 * r0) * 4 * (z / L) * (1 - z / L); n = st.n(40 if r0 > .2 else 20, 12); o = [lathe(np.c_[R(t * L), t * L], n, m, 0, False).tint(c)]; k = th(st, 1.8)
    for z, r, s in ((0, r0, -1), (L, r1, 1)):
        sk = lathe([(r * 1.012, -.05 * r0 / .4), (r * 1.018, .004), (r * .97, .014), (r * .5, .016), (.002, .016)], n, 'paper', 0, False).tint(st.pick((1.0, .88, .70), (.72, .62, .48), (1, .9, .74))); pt = cyl(r * .42, r * .42, .003, 24, 0, 'rubber').mv(0, 0, .016); q = sk + pt; o.append((q if s > 0 else q.rot('x', 180)).mv(0, 0, z))
        m_ = int(st.pick(32, 32, 18) * (1 if r0 > .2 else .5)) // (1, 2, 4)[st.lod]; a = 2 * pi * np.arange(m_) / m_; peg = cyl(.010 * k * r0 / .4, .008 * k * r0 / .4, .05 * r0 / .4, 9, 0, 'teak'); o.append(arr(peg, np.stack([frame(A3([cos(b), sin(b), s * .5])) for b in a]), np.stack([cos(a) * r * 1.0, sin(a) * r * 1.0, np.full(m_, z - s * .055 * r0 / .4)], 1))); o.append(ringt(st, r * 1.02, .008 * k * r0 / .4, 'weave', 40, 5).mv(0, 0, z - s * .055 * r0 / .4))
    for z in np.linspace(.16, .84, bands) * L: o += [ringt(st, R(z) + .001, .012 * k * r0 / .4, 'gilt', 40, 6).sc(1, 1, 1.0).mv(0, 0, z)]
    if not st.lod and r0 > .2: o += [spinband(st, R, L * a, L * .055, .010 * k * r0 / .4, 96 if st.k != 'S' else 60, 24 if st.k != 'S' else 12) for a in (.21, .735)]
    return join(o)
@asset('DrumPuJa', 'Festival and craft', 'กลองปูจา')
def drumpuja(st):
    H, SS = st.k == 'H', st.k == 'S'; pk = st.pick; k = pk(1, 1, 1.3); red = col(st, '#ffffff', '#ffffff', '#b0a090'); L, r = pk(1.55, 1.55, 1.35), pk(.40, .40, .46); Zc = pk(1.02, 1.02, 1.0); o = []; dr = drumbody(st, L, r, r * .94, red, 5).mv(0, 0, -L / 2).rot('x', 90); o.append(dr.mv(0, 0, Zc) if not H else dr.rot('x', 4).mv(.0, 0, Zc - .03))
    for y in (-.48, .48):                                                    # carved cradle trestles
        for s in (-1, 1): o.append(beam((s * .20, y, Zc - r * .78), (s * .44, y, .06), .085 * k, .085 * k, .012 * st.bev, 'teak')); 
        o += [bx(st, 1.06, .11 * k, .085 * k, .014, 'teak').mv(0, y, .045 * k), bx(st, .66, .07 * k, .09 * k, .010, 'teak').mv(0, y, .34)]; t = np.linspace(-1, 1, 15); o.append(prism(np.r_[[(x * .40, Zc - np.sqrt(max((r + .05) ** 2 - (x * .40) ** 2, 0))) for x in t], [(.36, Zc - r * .92), (.20, Zc - r * 1.40), (-.20, Zc - r * 1.40), (-.36, Zc - r * .92)]], .08 * k, .006, 'teak').mv(0, y, 0)); o += [K.leaf(.20 * k, .085 * k, .10 * k, 'gilt', .4 * s).rot('y', s * 16).mv(s * .37, y, Zc - r * .93) for s in (-1, 1)]
    o += [bx(st, .07 * k, 1.2, .07 * k, .010, 'teak').mv(s * .46, 0, .13) for s in (-1, 1)] + [bx(st, .06 * k, 1.0, .05 * k, .008, 'teak').mv(0, 0, .34)]
    for i in range(3):                                                       # three small drums on a side stand
        if H and i == 1: continue
        d = drumbody(st, .34, .115 * pk(1, 1, 1.15), .108 * pk(1, 1, 1.15), red, 2).rot('x', 90).mv(0, .17, 0); o.append(d.mv(.86, -.34 + i * .02, .42 + i * .27))
    o += [bx(st, .06 * k, .06 * k, 1.16, .008, 'teak').mv(x, -.34, .60) for x in (.70, 1.02)] + [bx(st, .46, .34, .05 * k, .010, 'teak').mv(.86, -.34, .025)] + [bx(st, .34, .05, .04 * k, .006, 'teak').mv(.86, -.34, z) for z in (.28, .555, .825, 1.10)] + [kanoktop(st, .40, .16, .03).mv(.86, -.34, 1.18)]
    o += [join([rod(st, (0, 0, 0), (0, .02, .42), .014 * k, 'teak', 8), ball(st, .038 * k, 'cloth', 12).tint(col(st, '#b5121c', '#D9553F')).mv(0, .02, .43)]).rot('x', 90).rot('z', s * 8).mv(-.05 + s * .07, -.42, .40) for s in ((-1, 1) if not H else (1,))]; o += [garland(st, [(cos(a) * r * 1.05, -L / 2 + .16, Zc + sin(a) * r * 1.05) for a in np.linspace(.35, pi - .35, 12)] , .020 * k, col(st, '#ee9a1a', '#D8A23C') * pk(1, .4, 1), col(st, '#f4efe2', '#F6E7CF'), 3)] if not H else []
    return fin(st, join(o) + tuft(st, .9, 60, .3, 67) + ivy2(st, [(-.5, .5, 0), (-.42, .5, .6), (-.36, .2, 1.1), (.0, -.1, 1.45), (.2, -.4, 1.4)], 67, .007, 60, .08, .02), 83, .006, (0, 2.5), 1.2, .9, toon=None)
@asset('LongDrum', 'Festival and craft', 'กลองยาว')
def longdrum(st):
    H, SS = st.k == 'H', st.k == 'S'; pk = st.pick; k = pk(1, 1, 1.3); Z = pk(.98, .98, .88); n = st.n(36, 10); q = lambda z: z * Z / .98; pr = [(.115 * k ** .4, 0), (.120 * k ** .4, .02), (.095 * k ** .5, .10), (.055 * k, .26), (.050 * k, .40), (.062 * k, .50), (.066 * k, .515), (.062 * k, .53), (.10 * k ** .5, .62), (.135 * k ** .5, .78), (.138 * k ** .5, .86), (.122 * k ** .5, .955)]; o = [lathe([(r, q(z)) for r, z in pr] + [(.10, q(.955)), (.002, q(.94))], n, 'lacquer', .004 if not st.lod else 0, False)]; rt = .122 * k ** .5
    o += [lathe([(rt * 1.05, q(.915)), (rt * 1.06, q(.955)), (rt * 1.0, q(.968)), (.05, q(.970)), (.002, q(.970))], n, 'paper', 0, False).tint(pk((1, .88, .7), (.7, .6, .46), (1, .9, .74))), cyl(rt * .40, rt * .40, .003, 20, 0, 'rubber').mv(0, 0, q(.970))]
    o += [ringt(st, r + .001, .006 * k, 'gilt', 34, 6).mv(0, 0, q(z)) for r, z in ((.120 * k ** .4, .02), (.053 * k, .30), (.053 * k, .44), (.066 * k, .515))]; m_ = pk(18, 18, 12) // (1, 2, 3)[st.lod]
    for i in range(m_): a = 2 * pi * i / m_; o.append(wire([(cos(a) * r_, sin(a) * r_, q(z)) for r_, z in ((rt * 1.06, .925), (.142 * k ** .5, .82), (.112 * k ** .5, .645), (.066 * k, .53))], .003 * k, 3, 'weave').tint((1.1, 1, .8)))
    if not H or True:                                                         # ruffled skirt under the head
        a = np.linspace(0, 2 * pi, (73 if not st.lod else 19)); P = np.stack([np.stack([cos(a) * (r_ + w * sin(a * pk(18, 18, 9))), sin(a) * (r_ + w * sin(a * pk(18, 18, 9))), np.full(len(a), q(z)) - w * .5 * cos(a * 5)], 1) for r_, z, w in ((rt * 1.07, .905, 0), (.158 * k ** .5, .82, .006), (.172 * k ** .5, .72, .013))], 1); g_ = grid(P, 'fabricsin', np.stack(np.broadcast_arrays((a * .16)[:, None], A3([0, .1, .2])[None]), -1)); g_ = agree(g_, P * [1, 1, 0]); o.append((g_ + g_.flip().sc(.985, .985, 1)).tint(pk((1, 1, 1), (.75, .7, .65), (1, 1, 1)))); o.append(wire(P[:, -1], .004 * k, 4, 'gilt'))
    st_ = [beam((cos(a) * .20, sin(a) * .20, .0), (cos(a) * .06, sin(a) * .06, q(.46)), .024 * k, .024 * k, .004, 'teak') for a in np.arange(3) * 2 * pi / 3 + .5] + [ringt(st, .075 * k, .010 * k, 'teak', 20, 6).mv(0, 0, q(.45))]; p = join(o); return fin(st, (p.mv(0, 0, .05) + join(st_)) if not H else rest(p.rot('x', 90).rot('z', 35)) + rest(join(st_).rot('x', 101)).rot('z', -20).mv(.38, .30, 0), 84, .004, (0, 0), 3, .8, toon=None)
@asset('OfferingTree', 'Festival and craft', 'ต้นผึ้งและต้นเงิน')
def offeringtree(st):
    """money and wax-flower tree: branches carry folded paper notes (plain ornament) and wax flowers"""
    H, SS = st.k == 'H', st.k == 'S'; pk = st.pick; g = RG(331); k = pk(1, 1, 1.45); Z = pk(1.55, 1.5, 1.40); o = [silverbowl(st, .19, .17, 72).mv(0, 0, .09), lathe([(.002, 0), (.15, 0), (.155, .015), (.09, .035), (.07, .06), (.10, .09), (.002, .09)], st.n(28, 10), 'gilt', .002, False), cyl(.172, .172, .01, 20, 0, 'soil').tint((1.5, 1.4, 1.2)).mv(0, 0, .235), wire([(0, 0, .1), (0, 0, Z)], [.016 * k, .010 * k], st.n(8, 4), 'gilt')]
    nc = [col(st, a, b) for a, b in (('#7fa05a', '#1F8A86'), ('#b5483a', '#D9553F'), ('#5a78b0', '#6B3048'), ('#d8a24a', '#D8A23C'))]; T_n = pk(6, 6, 4)
    def note(c): x = np.linspace(-1, 1, 5); return slab(np.stack([np.stack([x * .042 * k * (1 if z else .45), .007 * (np.arange(5) % 2) - .003, np.full(5, z)], 1) for z in (0, .040 * k)], 1), .0012 * th(st, 2), 'paper').tint(c)
    for t in range(T_n):
        z = .42 + (Z - .62) * t / (T_n - 1); R = (.36 - .23 * t / (T_n - 1)) * pk(1, 1, 1.1); n = pk(9, 9, 6) - t // 2
        for i in range(n // (1, 1, 2)[st.lod]):
            if H and g.random() < .35: continue
            a = (i + .5 * (t % 2)) * 2 * pi / n; d = A3([cos(a), sin(a), 0]); e = d * R + [0, 0, z + .10 + (-.12 * g.random() if H else 0)]; o.append(wire(catmull([(0, 0, z), d * R * .55 + [0, 0, z + .02], e], 3 if not st.lod else 1), .0035 * k, 4, 'gilt')); q = note(nc[(i + t) % 4] * (1 if not H else .7)); o.append(q.rot('z', math.degrees(a) + 90).mv(*(e - d * .01)))
            if i % 2 == 0: o.append(heads(st, d * R * .62 + [0, 0, z + .055], d * .5 + [0, 0, 1], .024 * k, 2, col(st, '#e8b03a', '#D8A23C') * pk(1, .5, 1), t * 9 + i, 8, .7, .2))
    o += [chatra(st, .085 * k, 3).mv(0, 0, Z - .04)] if not H else [chatra(st, .085, 2).rot('y', 20).mv(0, 0, Z - .04)]; a = np.arange(pk(7, 4, 5)) * 2 * pi / pk(7, 4, 5); o.append(heads(st, np.c_[cos(a) * .12, sin(a) * .12, np.full(len(a), .27)], np.c_[cos(a), sin(a), 1 + 0 * a], .034 * k, 1, col(st, '#ee9a1a', '#D8A23C') * pk(1, .45, 1), 8)); o += [candle(st, .010 * k, .12, col(st, '#e8a21c', '#D8A23C'), i == 0 or not H, i).mv(.13 * cos(b), .13 * sin(b), .238) for i, b in enumerate((-2.2, -1.57, -.94))]
    return fin(st, join(o) + tuft(st, .25, 24, .2, 68), 85, .008, (3, 7), 3, .8, dust=.3, toon=None)
def chatra(st, r, n=3):
    """little tiered parasol of gilt metal, foot at z=0"""
    o = [rod(st, (0, 0, -.08), (0, 0, .07 * n * r / .085 + .05), .004 * th(st, 1.8), 'gilt', 6)]
    for i in range(n): q = r * (1 - .27 * i); z = i * .075 * r / .085; o += [lathe([(q, z - q * .22), (q * 1.03, z), (q * .6, z + q * .16), (.004, z + q * .30)], st.n(20, 8), 'gilt', 0, False), lathe([(.004, z + q * .28), (q * .6, z + q * .14), (q * .99, z - .002), (q * .97, z - q * .22)], st.n(20, 8), 'gilt', 0, False)] + ([arr(K.leaf(q * .28, q * .2, .002, 'gilt', 0).rot('x', 180), rots('z', np.arange(10) * 36), np.stack([sin(np.radians(-np.arange(10) * 36)) * -q * -1.0, cos(np.arange(10) * pi / 5) * -q, np.full(10, z - q * .20)], 1))] if not st.lod and st.k != 'S' else [])
    return join(o)
@asset('CandleRack', 'Festival and craft', 'ราวเทียน')
def candlerack(st):
    H, SS = st.k == 'H', st.k == 'S'; pk = st.pick; g = RG(341); k = th(st, 1.8); W = 1.10; ic = col(st, '#2a2422', '#6B3048', '#241d18'); o = []
    for i, (y, z) in enumerate(((-.20, .62), (.0, .76), (.20, .90))):         # stepped sand trays
        o += [bx(st, W, .16, .012 * k, .002, 'carpaint').tint(ic).mv(0, y, z)] + [bx(st, W, .008 * k, .055, .002, 'carpaint').tint(ic).mv(0, y + s * .08, z + .025) for s in (-1, 1)] + [bx(st, .008 * k, .16, .055, .002, 'carpaint').tint(ic).mv(s * W / 2, y, z + .025) for s in (-1, 1)] + [bx(st, W - .02, .145, .03, .0, 'soil').tint((1.8, 1.7, 1.5)).mv(0, y, z + .022)]; n = pk(11, 11, 7) // (1, 2, 3)[st.lod]
        for j in range(n):
            if H and g.random() < .45: continue
            h = pk(.05, .03, .09) + pk(.13, .09, .09) * g.random(); lit = g.random() < pk(.75, .16, .9); c = (col(st, '#e8a21c', '#D8A23C'), col(st, '#f0e6cf', '#F6E7CF'), col(st, '#e8a21c', '#E8694A'))[(i + j) % 3]; o.append(candle(st, .010 * pk(1, 1, 1.7), h, c * pk(1.05, .8, 1), lit or (H and i == 1 and j == 5), i * 20 + j).rot('y', g.normal() * pk(1.5, 7, 0)).mv(-W / 2 + (j + .5) * W / n + g.normal() * .008, y + g.normal() * .02, z + .035))
        for j in range(pk(7, 9, 0) if not st.lod else 0): x = (g.random() - .5) * W * .95; o.append(wire([(x, y - .085 - .004 * k, z + .05), (x, y - .088 - .004 * k, z + .02 - .05 * g.random()), (x, y - .088 - .004 * k, z - .02 - .06 * g.random())], [.004, .006, .003], 5, 'ceramic').tint(col(st, '#e8c878', '#D8A23C')))
    for s in (-1, 1): x = s * (W / 2 - .04); o += [bx(st, .028 * k, .028 * k, z_, .003, 'carpaint').tint(ic).mv(x, y, z_ / 2) for y, z_ in ((-.27, .62), (.27, .92))] + [beam((x, -.27, .60), (x, .27, .88), .022 * k, .022 * k, .002, 'carpaint').tint(ic), bx(st, .02 * k, .54, .022 * k, .002, 'carpaint').tint(ic).mv(x, 0, .16)]
    o += [bx(st, W - .08, .02 * k, .022 * k, .002, 'carpaint').tint(ic).mv(0, y, .16) for y in (-.27, .27)]
    if not st.lod: o += [wire(np.c_[s * (.07 + a_ * .40), np.full(24, -.285), .50 + .055 * np.sin(a_ * 15) * (1 - a_ * .5)], .006 * k, 5, 'gilt') for a_ in (np.linspace(0, 1, 24),) for s in (-1, 1)] + [bx(st, W - .06, .012 * k, .016 * k, .002, 'carpaint').tint(ic).mv(0, -.283, z) for z in (.43, .585)]
    return fin(st, join(o) + tuft(st, .5, 40, .28, 69).sc(1, .6, 1), 86, .008, (0, 3.5), 2, .8, dust=.4, toon=None)
@asset('IncenseBurner', 'Festival and craft', 'กระถางธูป')
def incenseburner(st):
    H, SS = st.k == 'H', st.k == 'S'; pk = st.pick; g = RG(351); k = pk(1, 1, 1.3); n = st.n(44, 12); b = A3(pk((.92, .88, .82), (.55, .54, .50), (1, 1, 1))); o = []; z0 = .20; pr = [(.002, z0 - .02), (.16, z0 - .015), (.27, z0 + .06), (.315, z0 + .16), (.30, z0 + .24), (.265, z0 + .285), (.262, z0 + .31), (.31, z0 + .325), (.318, z0 + .345), (.31, z0 + .36), (.268, z0 + .36), (.25, z0 + .33), (.002, z0 + .32)]; o.append(lathe(fillet(A3(pr), .012 * st.bev ** .5, 2) if not st.lod else pr, n, 'gilt', 0, False).tint(b)); Rz = lambda z: np.interp(z, [q[1] for q in pr[1:6]], [q[0] for q in pr[1:6]])
    o += [spinband(st, Rz, z0 + .012, .10, .016 * k, 128 if not SS else 64, 16 if not SS else 10).tint(b * 1.08), ringt(st, .316, .008 * k, 'gilt', 48, 6).tint(b).mv(0, 0, z0 + .165), ringt(st, .268, .009 * k, 'gilt', 44, 6).tint(b).mv(0, 0, z0 + .295)]; m_ = pk(20, 20, 12); a = np.arange(m_) * 2 * pi / m_; o.append(arr(ball(st, .013 * k, 'gilt', 8), None, np.stack([cos(a) * .309, sin(a) * .309, np.full(m_, z0 + .205)], 1)).tint(b)) if not st.lod else 0
    for a in (np.arange(3) * 2 * pi / 3 - pi / 2):                            # cabriole feet
        d = A3([cos(a), sin(a), 0]); o.append(wire(catmull([d * .20 + [0, 0, z0 + .06], d * .27 + [0, 0, z0 - .02], d * .25 + [0, 0, .09], d * .27 + [0, 0, .03], d * .30 + [0, 0, .022]], 4), np.interp(np.linspace(0, 1, 17), [0, .3, .7, 1], [.075, .055, .032, .042]) * k ** .6 if not st.lod else .045, st.n(12, 5), 'gilt').tint(b))
    for s in (-1, 1): o += [wire(catmull([(s * .29, 0, z0 + .33), (s * .37, 0, z0 + .36), (s * .40, 0, z0 + .46), (s * .36, 0, z0 + .56), (s * .30, 0, z0 + .53), (s * .32, 0, z0 + .47)], 4), np.interp(np.linspace(0, 1, 21), [0, .4, 1], [.022, .018, .010]) * k if not st.lod else .016, st.n(9, 4), 'gilt').tint(b)]
    o.append(cyl(.255, .255, .02, 24, 0, 'soil').tint((1.9, 1.8, 1.6) if not H else (1.0, .95, .85)).mv(0, 0, z0 + .325)); zt = z0 + .343; m_ = pk(46, 16, 20) // (1, 2, 4)[st.lod]
    for i in range(m_): r = .20 * g.random() ** .5; a = g.random() * 6.28; p = A3([r * cos(a), r * sin(a), 0]); L = (.10 + .24 * g.random()) * pk(1, .8, 1); d = nz(A3([p[0] * .5 + g.normal() * pk(.03, .08, .02), p[1] * .5 + g.normal() * pk(.03, .08, .02), 1])); kk = .0021 * th(st, 2.4); o += [wire([p + [0, 0, zt - .01], p + [0, 0, zt] + d * .09], kk * .7, 4, 'plastic').tint((.75, .12, .12)), wire([p + [0, 0, zt] + d * .09, p + [0, 0, zt] + d * (.09 + L)], kk, 4, 'crust').tint(col(st, '#8a6238', '#D8A23C'))]; o += [ball(st, kk * 1.3, 'glowred', 6).mv(*(p + [0, 0, zt] + d * (.09 + L)))] if (i % 3 and not H or (H and i == 2)) and not st.lod else []
    o += [candle(st, .013 * k, .15, col(st, '#c8202a', '#D9553F'), not H or s < 0, 3 + s).mv(s * .10, -.17, zt) for s in (-1, 1)]; return fin(st, join(o) + tuft(st, .36, 36, .26, 70), 87, .006, (3, 5), 3, .8, dust=.4, toon=None)
def silverbowl(st, R=.15, H_=.13, seg=84):
    """repousse bowl: hammered relief raised from the inside - lotus petals below, rosettes in a band, beaded rim"""
    SS = st.k == 'S'; n = seg // (1, 3, 8)[st.lod] if not SS else int(seg * .67) // (1, 2, 5)[st.lod]; z = A3([.0, .03, .10, .18, .26, .34, .42, .48, .53, .58, .64, .70, .76, .82, .86, .91, .96, 1.]) if not st.lod else A3([0, .2, .5, .8, 1.]); r = np.interp(z, [0, .03, .15, .40, .70, .90, 1.], [.45, .52, .80, .985, 1.02, .97, .985]); a = np.linspace(0, 2 * pi, n + 1); L = 12 if not SS else 8; d = np.zeros((len(z), n + 1)); lo = np.clip((z - .02) / .42, 0, 1)[:, None]; hi = np.clip((z - .52) / .32, 0, 1)[:, None]; q = np.abs(((a * L / (2 * pi)) % 1) * 2 - 1)[None]; env = sin(pi * lo) ** .6; d += np.where((z < .45)[:, None], env * np.clip(1 - (q / np.maximum(1 - lo * .75, .05)) ** 2, 0, 1) ** .5, 0) * .050; w = ((a * L * 1. / (2 * pi) + .5) % 1 - .5)[None]; rr_ = np.sqrt((w * 2 * pi / L * 1.0 / .16) ** 2 + ((hi - .5) * 2) ** 2); ros = np.clip(1 - rr_, 0, 1) ** .5 * (.7 + .3 * cos(np.arctan2(hi - .5, w * 3) * 6)); d += np.where(((z > .50) & (z < .86))[:, None], ros, 0) * .045
    P = np.stack([(r[:, None] + d) * cos(a) * R, (r[:, None] + d) * sin(a) * R, np.broadcast_to(z[:, None] * H_, d.shape)], -1); o = [agree(grid(P, 'silver'), P * [1, 1, 0] + [0, 0, -.001]), lathe([(.002, H_ * .05), (.44 * R, H_ * .06), (.78 * R, H_ * .17), (.955 * R, H_ * .42), (.985 * R, H_ * .7), (.945 * R, H_ * .92), (.96 * R, H_)], st.n(36, 12), 'silver', 0, False), ringt(st, .985 * R, R * .022 * th(st, 1.6), 'silver', 36, 5).mv(0, 0, H_), ringt(st, 1.0 * R, R * .012 * th(st, 1.6), 'silver', 32, 4).mv(0, 0, H_ * .47)]; m_ = 36 if not SS else 20; b = np.arange(m_) * 2 * pi / m_
    if not st.lod: o.append(arr(ball(st, R * .028 * th(st, 1.7), 'silver', 5, 1., 3), None, np.stack([cos(b) * R * 1.0, sin(b) * R * 1.0, np.full(m_, H_ * .90)], 1)))
    return join(o) + cyl(.46 * R, .44 * R, H_ * .03, st.n(24, 9), 0, 'silver')
@asset('Silverware', 'Festival and craft', 'สลุงเงินวัวลาย')
def silverware(st):
    H = st.k == 'H'; pk = st.pick; k = th(st, 1.6); n = st.n(30, 12); ph = lathe([(.002, 0), (.105, 0), (.110, .008), (.085, .025), (.045, .045), (.036, .075), (.044, .095), (.09, .108), (.150, .118), (.158, .130), (.150, .134), (.08, .122), (.002, .120)], n, 'silver', .002, False) + spinband(st, lambda z: np.interp(z, [.008, .025, .045], [.110, .085, .045]), .010, .030, .006 * k, 64, 16, 'silver') + ringt(st, .157, .0045 * k, 'silver', 44, 6).mv(0, 0, .131)
    b = silverbowl(st, .135, .115); o = [ph.mv(-.13, .02, 0), b.mv(-.13, .02, .122)] if not H else [ph.mv(-.13, .02, 0), b.rot('x', 100).rot('z', 25).mv(-.02, -.16, .135)]; o += [silverbowl(st, .080, .070, 60).mv(.13, -.02, 0)]; lid = lathe([(.05, 0), (.052, .004), (.045, .022), (.028, .036), (.010, .042), (.008, .050), (.012, .058), (.006, .070), (.002, .076)], n, 'silver', 0, False); jr = lathe([(.002, 0), (.034, 0), (.036, .006), (.030, .012), (.052, .045), (.050, .078), (.047, .082)], n, 'silver', 0, False); o += [(jr + spinband(st, lambda z: np.interp(z, [.012, .045, .078], [.030, .052, .050]), .016, .050, .005 * k, 48, 12, 'silver') + lid.mv(0, 0, .080)).mv(.24, .10, 0)]
    o += [join([rod(st, (0, 0, .006), (.16, 0, .022), .0035 * k, 'silver', 7), bowl(st, .030, .020, 'silver', 16).mv(-.028, 0, .0)]).rot('z', -28).mv(.17, -.145, 0)]; return fin(st, join(o).tint(pk((1, 1, 1), (.62, .60, .55), (1, 1, 1))), 88, .005, (0, 0), 6, .6, dust=.2)
@asset('WoodElephant', 'Festival and craft', 'ช้างไม้แกะสลัก')
def woodelephant(st):
    """carved teak souvenir, trunk up, on a plinth; faces -y"""
    H, SS = st.k == 'H', st.k == 'S'; pk = st.pick; f = pk(1, 1, 1.16); hs = pk(1, 1, 1.18); s = .125; mr = D.mirx
    body = [D.ell((0, .12, 1.02), (.43 * f, .74, .50 * f)), D.ell((0, .60, 1.0), (.37 * f, .36, .46 * f)), D.ell((0, -.40, 1.08), (.34 * f, .34, .42 * f))]; hd = [D.ell((0, -.80, 1.36 * (1 if not SS else 1.02)), (.30 * hs, .32 * hs, .34 * hs)), D.ell((0, -.92, 1.52), (.22 * hs, .20 * hs, .20 * hs))]
    tr = D.chain([(0, -1.02, 1.28), (0, -1.24, 1.16), (0, -1.44, 1.26), (0, -1.52, 1.52), (0, -1.42, 1.78), (0, -1.28, 1.92)], A3([.185, .155, .125, .10, .08, .07]) * f)
    if H: jag_ = lambda p: .16 * vnoise(p * [1, .12, 1], 13, 4, 2) - .02; raw = lambda v, w: np.where(np.abs(-1.33 - v[:, 1] + .35 * (v[:, 2] - 1.2) + jag_(v)) < w, 3.2, 1.)[:, None] * A3([1.0, .92, .80]) ** (np.abs(-1.33 - v[:, 1] + .35 * (v[:, 2] - 1.2)) < w + .05)[:, None]; trunk, tr = tr, lambda p: np.maximum(trunk(p), -1.33 - p[:, 1] + .35 * (p[:, 2] - 1.2) + jag_(p))      # snapped trunk
    lg = mr(lambda p, a=D.chain([(.24 * f, -.34, .85), (.25 * f, -.38, .42), (.25 * f, -.36, .06)], A3([.20, .155, .165]) * f), b=D.chain([(.24 * f, .62, .85), (.25 * f, .58, .42), (.25 * f, .66, .06)], A3([.22, .155, .165]) * f): np.minimum(a(p), b(p)))
    tl = D.chain([(0, .94, 1.20), (0, 1.06, .95), (0, 1.03, .62), (0, 1.06, .48)], [.06, .038, .03, .055]); mth = D.ell((0, -1.02, 1.08), (.13 * hs, .16, .10)); vox = pk(.066, .066, .076) * (1, 1.8, 3)[st.lod]; q = D.mesh(D.U([(g_, .14) for g_ in body + hd] + [(tr, .10), (lg, .12), (tl, .03), (mth, .08)], .1), (-.95, -1.8, -.12), (.95, 1.2, 2.15), vox, 'teak', .0); q = q if not H else q.tint(raw(q.v, .05)); o = [q.tint(pk((1.05, 1, .95), (.62, .58, .55), (1.05, 1, 1)))]
    # ears: thin curved flaps, thick at the root, the lower lobe drawn out to a point
    eu, ev = np.linspace(0, 1, 8 if not st.lod else 4), np.linspace(0, 1, 9 if not st.lod else 5); top_, bot_ = np.interp(eu, [0, .25, .6, 1], [.20, .30, .27, .02]), np.interp(eu, [0, .3, .6, .85, 1], [-.20, -.44, -.36, -.14, -.02]); EP = np.stack([np.stack([.10 * sin(eu * 2.2) + .05 * eu * 0 + .030 * sin(eu * 9) * v, .50 * eu, bot_ + (top_ - bot_) * v], 1) for v in ev], 1)
    for e in (-1, 1):
        if H and e > 0: EQ = EP[:max(3, len(eu) // 2)].copy(); EQ[-1, :, 1] += (np.arange(len(ev)) % 2 - .5) * .10 + .05 * sin(np.arange(len(ev)) * 1.9); EQ[-2, :, 1] = (EQ[-1, :, 1] + EQ[-3, :, 1]) * .5      # torn along the grain
        else: EQ = EP
        er = slab(EQ * hs, .040 * f, 'teak').rot('z', -34).mv(.255 * hs, -.80, 1.40); o.append((er if e > 0 else er.sc(-1, 1, 1)).tint(pk((1.12, 1.05, 1), (.62, .58, .55), (1.05, 1, 1))))
    a = np.linspace(-1.25, 1.25, 15 if not st.lod else 7); ys = np.linspace(-.22, .60, 7 if not st.lod else 3); el = lambda e: np.stack([np.stack([sin(t) * .43 * f * e * np.sqrt(np.clip(1 - ((ys - .12) / .78) ** 2, .05, 1)), ys, 1.02 + cos(t) * .50 * f * e * np.sqrt(np.clip(1 - ((ys - .12) / .78) ** 2, .05, 1))], 1) for t in a]); P = el(1.10); o.append(slab(P, .035, 'lacquer' if not SS else 'fabricsin').tint((1, 1, 1))); o += [wire(P[:, j], .024 * f, 6, 'gilt') for j in (0, -1)] + [wire(P[i], .024 * f, 6, 'gilt') for i in (0, -1)]; b = P[::2, 1]; o += [ball(st, .030 * f, 'gilt', 8).mv(*p_) for j in (len(ys) // 2,) for p_ in P[1::2, j]] if not st.lod else []; o += [wire(P[i, [0, -1]][k_:k_ + 1].repeat(2, 0) + [[0, 0, 0], [0, 0, -.16]], .018 * f, 5, 'gilt') for i in (0, -1) for k_ in (0, 1)]
    for e in (-1, 1): o += [ball(st, .036 * f, 'rubber', 10).mv(e * .245 * hs, -.96, 1.42), wire(catmull([(e * .14 * hs, -1.04, 1.14), (e * .20 * hs, -1.24, 1.06), (e * .19 * hs, -1.44, 1.14)], 4), np.linspace(.058, .012, 9) * f, st.n(8, 5), 'ceramic').tint((1, .93, .8) if not H else (.6, .55, .45))] if not (H and e > 0) else [ball(st, .036, 'rubber', 10).mv(.245, -.96, 1.42)]; 
    o += [arr(ball(st, .022 * f, 'ceramic', 6, .5), None, A3([(e * (.17 + .075 * i) * f, y - (.150 - .03 * abs(i - 1)) * f, .015) for e in (1, -1) for y in (-.38, .64) for i in range(3)])).tint((1, .93, .8))] if not st.lod else []
    p = join(o).sc(s); lost = Part()
    if H:                                                                     # the trunk lies beside the split plinth; somebody still hangs a fresh garland on it
        bit = D.mesh(lambda p: np.maximum(trunk(p), 1.37 + p[:, 1] - .35 * (p[:, 2] - 1.2) - jag_(p)), (-.3, -1.8, .9), (.3, -1.0, 2.2), .045 * (1, 1.6, 2.4)[st.lod], 'teak', .0); bit = bit.tint(raw(bit.v, .05)).tint((.62, .58, .55)).sc(s); lost += rest(bit.mv(0, 1.44 * s, -1.5 * s).rot('y', 86).rot('z', 62)).mv(1.22 * s, -1.02 * s, 0); t_ = np.linspace(0, 2 * pi, 31); lost += garland(st, A3(np.c_[.40 * sin(t_), -.62 - .16 * (1 - cos(t_)) / 2, 1.10 + .47 * cos(t_)]) * s + [0, 0, .23 * s], .0062, '#f0a020', '#f4efe2', 5)
    base = pk([(1.0, 0), (1.02, .02), (.94, .10), (.90, .13)], [(1.0, 0), (1.02, .02), (.94, .10), (.90, .13)], [(1.0, 0), (1.06, .04), (1.0, .17), (.90, .20)]); n = st.n(36, 12); B = np.stack([np.stack([.66 * r * np.sign(cos(t_ := 2 * pi * np.arange(n) / n)) * np.abs(cos(t_)) ** .8, 1.12 * r * np.sign(sin(t_)) * np.abs(sin(t_)) ** .8 - .02, np.full(n, z)], 1) for r, z in base])
    if H: cut_ = B[..., 0] * .62 - B[..., 1] * .78 - .80 - .03 * sin(np.arange(n) * 2.4); B[..., :2] -= np.maximum(cut_, 0)[..., None] * [.62, -.78]; lost += rest(prism(A3([(-.30, 0), (.26, .02), (.16, .15), (-.02, .22), (-.20, .16)]) * s, .12 * s, .001, 'teak')).tint((.46, .42, .40)).rot('z', 40).mv(.52 * s, -1.42 * s, 0)
    bs = orient(grid(B, 'teak', wv=True)) + agree(ngon(B[0], 'teak'), (0, 0, -1.)) + agree(ngon(B[-1], 'teak'), (0, 0, 1.)); zb = base[-1][1]; return fin(st, p.mv(0, 0, (zb + .10) * s) + bs.sc(s).tint((.75, .7, .66)) + lost, 89, .003, (2, 3), 12, .8, dust=.15, toon=None)
@asset('LacquerBox', 'Festival and craft', 'กล่องเครื่องเขิน')
def lacquerbox(st):
    H, SS = st.k == 'H', st.k == 'S'; pk = st.pick; k = th(st, 1.7); n = st.n(32, 14); blk = pk((.22, .16, .15), (.22, .19, .17), (1, 1, 1))
    def rbox(R, h, open_=False):
        o = [lathe([(.002, 0), (R * .93, 0), (R * .96, .006), (R * .96, h * .10), (R, h * .13), (R, h * .60), (R * .97, h * .60), (R * .95, h * .10), (.002, h * .09)] if open_ else [(.002, 0), (R * .93, 0), (R * .96, .006), (R * .96, h * .10), (R, h * .13), (R, h * .60)], n, 'lacquer', 0, False).tint(blk), lathe([(R * 1.006, h * .18), (R * 1.010, h * .19), (R * 1.010, h * .53), (R * 1.006, h * .54)], n, 'kanok', 0, False)] + [ringt(st, R * 1.008, .0028 * k, 'gilt', 32, 4).mv(0, 0, h * z) for z in (.13, .175, .545, .60)]; lid = lathe([(R * .985, h * .60), (R * 1.03, h * .60), (R * 1.03, h * .70), (R * .98, h * .80), (R * .70, h * .93), (R * .30, h * .985), (.002, h * 1.0)], n, 'lacquer', .002, False).tint(blk) + lathe([(R * 1.02, h * .601), (R * .97, h * .69), (R * .6, h * .90), (.002, h * .97)], n, 'lacquer', 0, False).flip()
        a = np.arange(10 if not SS else 6) * 2 * pi / (10 if not SS else 6); lf = K.leaf(R * .42, R * .24 * pk(1, 1, 1.2), .003 * k, 'gilt', 0, .5); lid = lid + join([ringt(st, R * 1.032, .0030 * k, 'gilt', 32, 4).mv(0, 0, h * z) for z in (.62, .69)]) + arr(lf.rot('x', -73), rots('z', np.degrees(a)), np.stack([-sin(a) * R * .38 * -1 * -1, cos(a) * R * .38, np.full(len(a), h * .972)], 1)) + ball(st, R * .10 * k ** .5, 'gilt', 12, .8).mv(0, 0, h * 1.03); return join(o), lid
    b, l = rbox(.115, .125); b2, l2 = rbox(.075, .085, True); o = [b.mv(-.09, .03, 0), l.mv(-.09, .03, 0) if not H else rest(l.mv(0, 0, -.125 * .6).rot('x', -64)).mv(-.06, -.12, 0), b2.mv(.12, -.02, 0), l2.mv(0, 0, -.085 * .6).rot('x', 58).mv(.12, -.02 + .125, .058) if not H else Part()]
    if H: o.append(cutsheet(np.stack([np.stack([np.linspace(-.03, .03, 3), np.full(3, y), .002 + .010 * np.abs(np.linspace(-1, 1, 3))], 1) for y in (-.05, 0, .05)]), 3, (.6, .5, .3)).mv(.25, -.08, 0))
    return fin(st, join(o), 90, .003, (0, 0), 8, .7, dust=.2)
# ------------------------------------------------------------------ food and table sets
def dish(st, r=.09, h=.016, m='ceramic', c=(1, 1, 1), n=30): t = .003 * th(st, 2); return lathe([(.002, .003), (r * .52, .003), (r * .55, 0), (r * .60, 0), (r * .64, h * .35), (r, h - t * .4), (r - t * .3, h), (r * .66, h * .35 + t), (r * .5, h * .30), (.002, h * .30)], max(9, st.n(n)), m, 0, False).tint(c)
def strands(st, n, R, z, h, r, c, seed, loops=2.2, m='crust', sides=4, c0=(0, 0)):
    """tangle of noodles: curls on a dome of radius R and height h"""
    g = RG(seed); n = max(3, n // (1, 3, 8)[st.lod]); o = []
    for i in range(n): k = 13 >> st.lod; t = np.linspace(0, 1, k); a = g.random() * 6.28 + t * loops * (1 + g.random()) * (1 if i % 2 else -1) * 2; q = R * (.25 + .70 * g.random()) * (1 + .25 * sin(t * 7 + i)); cx, cy = (g.random(2) - .5) * R * .7; x, y = cx + q * cos(a) * .8, cy + q * sin(a) * .8; d = np.minimum(np.hypot(x, y) / R, 1); e = np.hypot(x, y); s = np.where(e > R, R / np.maximum(e, 1e-6), 1); o.append(wire(np.stack([c0[0] + x * s, c0[1] + y * s, z + h * (1 - d ** 2) * (.35 + .65 * g.random()) + r * 1.2 * sin(t * 9 + i * 2)], 1), r, sides if not st.lod else 3, m).tint(c * (.82 + .36 * g.random())))
    return join(o)
def soupspoon(st, L=.13, c=(1, 1, 1), m='ceramic'):
    t = np.linspace(0, 1, 13 if not st.lod else 6); w = np.interp(t, [0, .06, .2, .36, .46, .55, 1.], [.006, .018, .0235, .019, .0085, .0065, .0085]) * st.pick(1, 1, 1.25); d = np.interp(t, [0, .06, .2, .36, .46, .55, 1], [.002, .010, .0135, .009, .004, .002, .001]); z = np.interp(t, [0, .2, .46, .6, 1.], [.014, .014, .016, .026, .058]); s = np.linspace(-1, 1, 7 if not st.lod else 4); P = np.stack([np.stack([t * L, w * q, z - d * (1 - q * q) ** .5 * 1.0], 1) for q in s], 1); return slab(P, .0028 * th(st, 1.7), m).tint(c)
def herb(st, n, R, z, c, seed, s=.012, c0=(0, 0)):
    """coriander: three-lobed leaves on thin stalks"""
    g = RG(seed); lf = join([blade(1, .8, .4, 'bananaleaf', 2, .12, t=.05, base=.4).rot('z', a) for a in (-55, 0, 55)]); a = g.random(n) * 6.28; q = R * g.random(n) ** .5; P = np.stack([c0[0] + q * cos(a), c0[1] + q * sin(a), z + .006 * g.random(n)], 1); o = [arr(lf, rots('z', g.random(n) * 360) @ rots('x', g.normal(size=n) * 25) @ rots('y', -20 + g.normal(size=n) * 20), P, np.full((n, 3), s * st.pick(1, .8, 1.5)), A3([c]) * (.8 + .4 * g.random((n, 1))))]; return join(o + [wire([p, p + A3([cos(b), sin(b), -.2]) * s * 1.8], .0007 * th(st, 2.5), 3, 'bananaleaf').tint(c) for p, b in zip(P[::2], a)])
@asset('KhaoSoiBowl', 'Market', 'ข้าวซอยไก่')
def khaosoi(st):
    """curry noodle bowl on a woven mat: broth, egg noodles, drumstick, crisp noodles, herbs; side dish with lime, shallot, pickled greens"""
    H, SS = st.k == 'H', st.k == 'S'; pk = st.pick; k = th(st, 1.6); g = RG(401); f = pk(1, .55, 1); o = []; R, h = .105, pk(.072, .072, .082); wh = col(st, '#f1efe8', '#F6E7CF', '#9a978a'); n = st.n(44, 12); zb = .006; o.append(lathe([(.002, 0), (.215, 0), (.218, .003), (.215, .006), (.002, .006)], st.n(36, 12), 'weave', 0, False)); o.append(ringt(st, .215, .0035 * k, 'weave', 44, 5).tint((.8, .6, .45)).mv(0, 0, .003)); B = [bowl(st, R, h, 'ceramic', 44, .0042 * k, .50).tint(wh)]
    rz = lambda z: np.interp(z / h, [0, .12, .30, .62, 1], [.50, .50, .74, .93, 1.]) * R; bl = col(st, '#2f5f9a', '#D9553F', '#33424f')
    B += [lathe([(rz(a * h) + .0006, a * h), (rz(b * h) + .0007, b * h)], n, 'ceramic', 0, False).tint(bl) for a, b in ((.90, .955), (.83, .85))] + [ringt(st, R - .0018, .0022 * k, 'ceramic', 44, 5).tint(bl).mv(0, 0, h - .0008)]
    if not st.lod:                                                            # painted petals round the belly
        for i in range(12 if not SS else 8): a = i * 2 * pi / (12 if not SS else 8); t = np.linspace(0, 1, 5); z = h * (.40 + .36 * t); w = .011 * pk(1, 1, 1.5) * sin(pi * t) ** .8 + .0004; P = np.stack([np.stack([(rz(z) + .0008) * cos(a + s * w / R), (rz(z) + .0008) * sin(a + s * w / R), z], 1) for s in (-1, 0, 1)], 1); B.append(agree(grid(P, 'ceramic'), P * [1, 1, 0]).tint(bl if i % 2 else col(st, '#4f8a5a', '#D8A23C')))
    zs = h * .74; Ri = R * .945; q = st.n(30, 10); aa = 2 * pi * np.arange(q) / q; bd = np.stack([np.c_[cos(aa) * Ri * s, sin(aa) * Ri * s, zs + (.0012 * s ** 6) + .0005 * sin(aa * 5) * s] for s in (1, .7, .35, .02)]); B.append(agree(orient(grid(bd, 'broth', wv=True)), np.broadcast_to((0, 0, 1.), bd.shape)))
    nd = col(st, '#ecc255', '#D8A23C') * f; B.append(strands(st, pk(34, 20, 18), .078, zs - .003, .012, .0021 * pk(1, 1, 1.45), nd, 3)); B.append(strands(st, pk(44, 14, 20), .044, zs + .012, .036, .0014 * pk(1, 1, 1.6), col(st, '#d9962c', '#D8A23C') * f, 4, 3.2, sides=4, c0=(.022, .022)))
    leg = catmull([(-.050, -.030, zs + .010), (-.030, -.034, zs + .015), (.0, -.040, zs + .017), (.030, -.046, zs + .020), (.050, -.050, zs + .026)], 5); m_ = len(leg); L = wire(leg, np.interp(np.linspace(0, 1, m_), [0, .12, .35, .6, .8, .95, 1], [.008, .0205, .0235, .017, .0095, .008, .006]) * pk(1, .9, 1.15), st.n(14, 6), 'crust'); L = L.cp(v=L.v + np.stack([vnoise(L.v, 60, i, 2) for i in range(3)], 1) * .0018).tint(col(st, '#b8722c', '#E8694A') * f).tint(lambda v: .8 + .35 * np.clip(vnoise(v, 45, 5, 2) + .4, 0, 1)[:, None]); B += [L, ball(st, .0075 * k ** .5, 'ceramic', 10).tint((1, .94, .82)).mv(.056, -.050, zs + .028), wire([(.047, -.049, zs + .025), (.056, -.050, zs + .028)], .0045 * k ** .5, 7, 'ceramic').tint((1, .92, .8))]
    B += [herb(st, pk(12, 5, 7), .030, zs + .040, col(st, '#5f9a36', '#8fae4c') * f, 6, .0095, (.018, .015)), herb(st, pk(6, 2, 4), .020, zs + .020, col(st, '#5f9a36', '#8fae4c') * f, 7, .0085, (-.05, .03))]; B += [ringt(st, .0085 + .003 * (i % 3), .0011 * k, 'rind', 14, 4).tint(col(st, '#a8486a', '#6B3048') * f).rot('x', g.normal() * 25).mv(-.045 + .022 * cos(i * 2.2), .030 + .020 * sin(i * 2.2), zs + .015) for i in range(pk(7, 3, 5))]; ch = cyl(.0042 * k, .0042 * k, .0016, 9, 0, 'rind').tint(col(st, '#c0201a', '#D9553F') * f); B += [ch.rot('x', g.normal() * 30).mv(-.012 + g.normal() * .022, .046 + g.normal() * .012, zs + .012) for _ in range(pk(6, 3, 4))]
    if not H: B.append(soupspoon(st, .135, wh).rot('y', -24).rot('z', 148).mv(-.018, .010, zs + .008))
    b = join(B); o.append(b.mv(-.045, 0, zb) if not H else b.rot('y', 5).mv(-.045, 0, zb + .004))
    d = (.150, -.015); o.append(dish(st, .062, .016, 'ceramic', wh).mv(*d, zb)); zz = zb + .007
    lm = orb(st, egg(.017, .034, 0, 9), 14, 'rind', col(st, '#5f8f26', '#8fae4c') * f); lm = join([lm.rot('y', 90).mv(-.017, 0, 0)]); 
    for i in range(3 if not H else 1): w = prism(np.r_[[(.018 * cos(t), .018 * sin(t)) for t in np.linspace(0, pi, 9)]], .013, .0015, 'rind').tint(col(st, '#6f9f30', '#8fae4c') * f); o.append((w + prism(np.r_[[(.0155 * cos(t), .0155 * sin(t)) for t in np.linspace(0, pi, 9)]], .0142, .001, 'rind').tint(col(st, '#cfe08a', '#F6E7CF') * f)).rot('x', -28 + 10 * i).rot('z', 35 * i - 20).mv(d[0] - .026 + .012 * i, d[1] - .020 + .020 * i, zz + .001))
    o += [ringt(st, .007 + .0025 * (i % 4), .0013 * k, 'rind', 14, 4).tint(col(st, '#b04a72', '#6B3048') * f).rot('x', g.normal() * 28).mv(d[0] + .022 + g.normal() * .008, d[1] - .018 + g.normal() * .008, zz + .003 + i * .0016) for i in range(pk(12, 4, 7))]; pg = col(st, '#8a8a34', '#D8A23C') * f
    for i in range(pk(12, 5, 7)): x = np.linspace(0, .024, 4); o.append(slab(np.stack([np.c_[x, np.full(4, s * .0045 * k), .003 * sin(x * 300 + i) + .002 * s] for s in (-1, 1)]), .0016 * k, 'bananaleaf').tint(pg * (.8 + .5 * g.random())).rot('z', g.random() * 360).mv(d[0] + .010 + g.normal() * .008, d[1] + .024 + g.normal() * .006, zz + .003 + i * .0014))
    o += [rod(st, (-.10, -.135 + s * .006, zb + .004), (.12 + (-.06 if H and s > 0 else 0), -.150 + s * .008, zb + .005), .0020 * k, 'teak', 6, .0032 * k).tint(col(st, '#ffffff', '#6B3048')) for s in (-1, 1)]
    return fin(st, join(o), 91, .0015, (0, 0), 20, .6, dust=.1, toon=(1.05, 1., 0))
@asset('KhantokeTray', 'Market', 'ขันโตก')
def khantoke(st):
    """low round lacquer table with a northern dinner"""
    H, SS = st.k == 'H', st.k == 'S'; pk = st.pick; k = th(st, 1.5); f = pk(1, .5, 1); g = RG(411); R = .27; zt = pk(.17, .17, .16); n = st.n(48, 14); o = [lathe([(.002, zt - .012), (R * .92, zt - .012), (R * .99, zt - .004), (R, zt + .030), (R * .985, zt + .034), (R * .965, zt + .030), (R * .955, zt + .004), (.002, zt)], n, 'lacquer', 0, False), ringt(st, R * .998, .0035 * k, 'gilt', 48, 5).mv(0, 0, zt + .032), ringt(st, R * .985, .003 * k, 'gilt', 48, 5).mv(0, 0, zt + .006), lathe([(R * .78, 0), (R * .86, 0), (R * .87, .010), (R * .84, .022), (R * .76, .022), (R * .75, .008)], n, 'lacquer', 0, False).tint(1) + lathe([(R * .75, .008), (R * .78, 0)], n, 'lacquer', 0, False)]
    leg = turn(st, [(.002, 0), (.013, 0), (.014, .02), (.008, .035), (.016, .065), (.018, .075), (.016, .085), (.008, .115), (.014, .13), (.014, zt - .030), (.002, zt - .030)], 12, 'lacquer', .001).sc(k ** .8, k ** .8, 1); m_ = pk(8, 8, 6); a = np.arange(m_) * 2 * pi / m_ + .2; P = np.stack([cos(a) * R * .80, sin(a) * R * .80, np.full(m_, .020)], 1); o.append(arr(leg, None, P if not H else P[1:])); wh = col(st, '#eceae0', '#F6E7CF', '#8f8c80'); Bs = bowl(st, .050, .032, 'ceramic', 26, .003 * k, .55).tint(wh) + ringt(st, .049, .0014 * k, 'ceramic', 26, 4).tint(col(st, '#2f5f9a', '#D9553F')).mv(0, 0, .032); ps = [(cos(b) * .175, sin(b) * .175) for b in np.arange(6) * pi / 3 - pi / 2]
    def fill(c, m='broth', r=.043, z=.022): return cyl(r, r, .003, 18, 0, m).tint(c).mv(0, 0, z)
    chunk = lambda n_, c, r=.034, z=.026, s=.010, sd=0, m='crust': (lambda G: arr(soft(st, 1, .8, .6, .2, .28, m, n=1, k=1), rots('z', G.random(n_) * 360) @ rots('x', G.normal(size=n_) * 25), np.stack([(q := r * G.random(n_) ** .5) * cos(b := G.random(n_) * 6.28), q * sin(b), z + .006 * G.random(n_)], 1), np.full((n_, 3), s * pk(1, .9, 1.3)), A3([c]) * (.8 + .4 * G.random((n_, 1)))))(RG(sd))
    d = [Bs + fill((1.0, .45, .25) if not H else (.4, .3, .25)) + chunk(pk(14, 6, 8), col(st, '#b5321a', '#D9553F') * f, sd=1, s=.008) + herb(st, 4, .018, .030, col(st, '#5f9a36', '#8fae4c') * f, 1, .009), Bs + fill(col(st, '#6f8a34', '#8fae4c') * f, 'crust') + strands(st, pk(12, 6, 7), .036, .022, .008, .0022 * k, col(st, '#9aae4a', '#8fae4c') * f, 5), Bs + fill((.75, .45, .3)) + chunk(pk(9, 4, 6), col(st, '#6a3414', '#6B3048') * f, sd=2, s=.017) + strands(st, 6 if not H else 2, .02, .032, .006, .0009 * k, col(st, '#e8c05a', '#D8A23C') * f, 2, 1.0)]
    o += [q.mv(ps[i * 2][0], ps[i * 2][1], zt) if not (H and i == 1) else q.rot('x', 60).mv(ps[i * 2][0], ps[i * 2][1], zt + .03) for i, q in enumerate(d)]; pl = dish(st, .060, .012, 'ceramic', wh, 26)
    ck = [ball(st, .015, 'crust', 7, .55).tint(col(st, '#d9a24a', '#D8A23C') * f * (.85 + .3 * g.random())).cp() for _ in range(3)]; cap = join([ck[i % 3].sc(1.3, .7, 1.4).rot('x', g.normal() * 40).rot('z', g.random() * 360).mv((q := .034 * g.random() ** .5) * cos(b := g.random() * 6.28), q * sin(b), .012 + .004 * i * (.5 if i > 6 else .3)) for i in range(pk(13, 5, 7) // (1, 2, 3)[st.lod])]); o.append((pl + cap).mv(*ps[1], zt))
    vg = join([wire(catmull([(-.035, (i - 3) * .007, .014), (0, (i - 3) * .008 + .002, .020), (.035, (i - 3) * .006, .014)], 2), .0032 * k ** .5, 6, 'rind').tint(col(st, '#4f7f2c', '#8fae4c') * f * (.85 + .3 * g.random())) for i in range(pk(7, 3, 5))]) + join([cyl(.013, .013, .004, 14, .001, 'rind').tint(col(st, '#e4ead0', '#F6E7CF') * f).rot('x', 20).mv(-.02 + i * .014, .030, .014 + .002 * i) for i in range(pk(4, 2, 3))]) + blade(.06, .045, .6, 'bananaleaf', 5, .1, t=.0015).tint((1.1, 1.3, .8) if not H else (.6, .5, .3)).mv(-.01, -.03, .012); o.append((pl + vg).mv(*ps[3], zt))
    su = join([(cyl(.0125 * k ** .5, .0125 * k ** .5, .009, 12, .002, 'crust').tint(col(st, '#8e3d18', '#D9553F') * f) + cyl(.010 * k ** .5, .010 * k ** .5, .0006, 10, 0, 'crust').tint(col(st, '#c87840', '#F08A5D') * f).mv(0, 0, .009)).rot('x', 62).rot('z', i * 32).mv(.026 * cos(i * .57), .026 * sin(i * .57), .016) for i in range(pk(11, 5, 7))]) + herb(st, 4, .010, .018, col(st, '#5f9a36', '#8fae4c') * f, 9, .009); o.append((pl + su).mv(*ps[5], zt)); o.append(kratip(st, .92, not H, H).mv(0, 0, zt) if not H else kratip(st, .92, False).mv(-.02, 0, zt))
    return fin(st, join(o), 92, .003, (4, -4), 8, .6, dust=.1, toon=(1.06, .98, 0))
@asset('TeaSet', 'Market', 'ชุดน้ำชา')
def teaset(st):
    H, SS = st.k == 'H', st.k == 'S'; pk = st.pick; k = th(st, 1.6); ce = col(st, '#9dbfa6', '#1F8A86', '#5c6a5c'); f = pk(1, 1, 1.12); o = []; n = st.n(38, 12); W, D_ = .40, .26; o += [bx(st, W, D_, .010 * k, .002, 'teak').mv(0, 0, .012)] + [bx(st, W, .010 * k, .026, .002, 'teak', grain=0).mv(0, s * (D_ / 2 - .004), .018) for s in (-1, 1)] + [bx(st, .010 * k, D_, .026, .002, 'teak', grain=1).mv(s * (W / 2 - .004), 0, .018) for s in (-1, 1)] + [bx(st, .03, D_ - .04, .008, .001, 'teak').mv(s * .13, 0, .004) for s in (-1, 1)]; zt = .012 + .005 * k
    B = lathe([(.002, .002), (.036 * f, 0), (.038 * f, .005), (.058 * f, .022), (.066 * f, .046), (.058 * f, .070), (.040 * f, .084), (.034 * f, .086), (.034 * f, .080)], n, 'ceramic', 0, False) + ringt(st, .036 * f, .0022 * k, 'ceramic', 30, 5).mv(0, 0, .0865); lid = lathe([(.036 * f, .0), (.034 * f, .006), (.018, .014), (.006, .017), (.005, .021), (.010, .027), (.008, .033), (.002, .035)], n, 'ceramic', 0, False); sp = wire(catmull([(.050 * f, 0, .036), (.078 * f, 0, .046), (.090 * f, 0, .066), (.106 * f, 0, .084)], 4), np.linspace(.0145, .0062, 13) * f if not st.lod else .010, st.n(12, 5), 'ceramic') + cyl(.0045 * f, .0045 * f, .001, 9, 0, 'rubber').rot('y', 38).mv(.1062 * f, 0, .0845); hd = wire(catmull([(-.052 * f, 0, .068), (-.082 * f, 0, .076), (-.092 * f, 0, .050), (-.076 * f, 0, .028), (-.054 * f, 0, .028)], 4), .0052 * k, st.n(9, 4), 'ceramic')
    pt = join([B, sp, hd] + ([lid.mv(0, 0, .086)] if not H else [])).tint(ce); pt = pt + (join([K.leaf(.034 * f, .012 * f, .0016, 'ceramic', .5 * (-1) ** i).rot('x', -8).mv(0, -.0605 * f, .030).rot('z', a) for i, a in enumerate((-38, -14, 12, 36, 150, 200))]).tint(ce * pk(.72, .7, 1.3)) if not st.lod else Part()); o.append(pt.rot('z', 24).mv(-.075, .035, zt)); cp = cup_(st, .030 * f, .040, ce); cp = cp + cyl(.0268 * f, .0268 * f, .0015, 16, 0, 'ceramic').tint(col(st, '#a8782a', '#D8A23C')).mv(0, 0, .031); sc_ = dish(st, .044 * f, .008, 'ceramic', ce, 24)
    for i, (x, y) in enumerate(((.065, -.062), (.142, -.040), (.090, .052), (-.03, -.080))): o.append((sc_ + (cp.mv(0, 0, .003) if not (H and i == 1) else cup_(st, .030, .040, ce).rot('x', 84).mv(0, .02, .030))).rot('z', i * 40).mv(x, y, zt)) if not (H and i == 2) else o.append(sc_.mv(x, y, zt))
    if H: o += [prism(A3([(0, 0), (.026, .004), (.018, .024), (.004, .018)]), .003, .0004, 'ceramic').tint(ce).rot('x', 80).rot('z', a).mv(x, y, zt + .002) for x, y, a in ((.09, .02, 20), (.03, .06, 140), (.12, .09, 250))] + [lid.tint(ce).rot('x', 150).mv(.02, -.02, zt + .034)]
    else: o += [(bowl(st, .034 * f, .026, 'ceramic', 22).tint(ce) + arr(soft(st, 1, .35, .22, .1, .1, 'bananaleaf', n=1, k=1), rots('z', np.arange(26) * 71.) @ rots('x', np.arange(26) * 23.), np.stack([.022 * np.sqrt((np.arange(26) + .5) / 26) * cos(np.arange(26) * 2.4), .022 * np.sqrt((np.arange(26) + .5) / 26) * sin(np.arange(26) * 2.4), np.full(26, .019)], 1), np.full((26, 3), .013), np.full((26, 3), .42))).mv(-.155, -.070, zt)]
    return fin(st, join(o), 93, .002, (0, 0), 12, .6, dust=.1, toon=(1.06, .98, 0))
@asset('CoffeeSet', 'Market', 'ชุดกาแฟโบราณ')
def coffeeset(st):
    """old-style coffee: enamel pot, cloth filter on its stand, glass with milk layer, cup, condensed milk tin, beans"""
    H, SS = st.k == 'H', st.k == 'S'; pk = st.pick; k = th(st, 1.6); g = RG(421); o = []; f = pk(1, 1, 1.12); n = st.n(34, 12); en = col(st, '#2d5a86', '#D9553F', '#33424c'); wh = col(st, '#efece2', '#F6E7CF', '#8f8c80'); o += [lathe([(.002, 0), (.215, 0), (.225, .012), (.222, .016), (.212, .006), (.002, .006)], st.n(44, 12), 'ceramic' if not SS else 'teak', 0, False).tint(wh * pk(.93, .8, 1)), ringt(st, .224, .0034 * k, 'ceramic', 48, 6).tint(en).mv(0, 0, .0145)]; z0 = .006
    P_ = lathe([(.002, 0), (.058 * f, 0), (.060 * f, .006), (.050 * f, .075), (.040 * f, .115), (.042 * f, .122), (.038 * f, .122), (.036 * f, .113), (.045 * f, .07), (.002, .07)], n, 'ceramic', 0, False).tint(en) + ringt(st, .041 * f, .0024 * k, 'ceramic', 28, 5).tint(col(st, '#1a1c22', '#6B3048')).mv(0, 0, .122) + (wire(catmull([(.048 * f, 0, .050), (.074 * f, 0, .075), (.088 * f, 0, .112), (.100 * f, 0, .124)], 4), np.linspace(.012, .005, 13) * f if not st.lod else .008, st.n(10, 5), 'ceramic') + wire(catmull([(-.040 * f, 0, .110), (-.075 * f, 0, .112), (-.082 * f, 0, .070), (-.054 * f, 0, .040)], 4), .0052 * k, 8, 'ceramic')).tint(en); lid = (lathe([(.043 * f, 0), (.038 * f, .010), (.012, .018), (.006, .020), (.009, .028), (.002, .031)], n, 'ceramic', 0, False)).tint(en); o.append((P_ + lid.mv(0, 0, .122)).rot('z', 150).mv(-.10, .075, z0) if not H else P_.rot('x', 88).rot('z', 30).mv(-.10, .02, z0 + .058))
    sx, sy = .055, .095; o += [rod(st, (sx, sy, z0), (sx, sy, z0 + .27), .004 * k, 'steel', 8), cyl(.042, .042, .006 * k, 18, .002, 'teak').mv(sx, sy, z0), rod(st, (sx, sy, z0 + .255), (sx, sy - .045, z0 + .255), .0032 * k, 'steel', 6), ringt(st, .036 * f, .003 * k, 'steel', 26, 6).mv(sx, sy - .080, z0 + .255)]; a = np.linspace(0, 2 * pi, 19); sk = np.stack([np.stack([sx + cos(a) * r * (1 + .05 * sin(a * 5 + z * 90)), sy - .080 + sin(a) * r * (1 + .05 * sin(a * 5 + z * 90)), np.full(19, z0 + z)], 1) for r, z in ((.036 * f, .257), (.034 * f, .225), (.026 * f, .180), (.013 * f, .150), (.002, .143))]); q = agree(grid(sk, 'cloth'), sk - [sx, sy - .08, z0 + .23]); o += [(q + q.flip().sc(1, 1, 1)).tint(col(st, '#8a5a34', '#F6E7CF', '#4a3a2c'))]
    gl = join([lathe([(.002, 0), (.026 * f, 0), (.0275 * f, .004), (.0285 * f, .022)], n, 'ceramic', 0, False).tint(col(st, '#f3e6c8', '#F6E7CF') * pk(1, .7, 1)), lathe([(.0285 * f, .022), (.0318 * f, .068), (.002, .068)], n, 'ceramic', 0, False).tint(col(st, '#4a2410', '#6B3048')), lathe([(.0322 * f, .068), (.0338 * f, .090), (.0325 * f, .091), (.0305 * f, .068)], n, 'glass', 0, False), ringt(st, .0332 * f, .0012 * k, 'ceramic', 26, 4).tint(col(st, '#cfe4dc', '#ffffff')).mv(0, 0, .0905)]); o.append(gl.mv(sx, sy - .080, z0))
    cu = cup_(st, .038 * f, .056, wh) + cyl(.0345 * f, .0345 * f, .0015, 20, 0, 'ceramic').tint(col(st, '#5a2f14', '#6B3048')).mv(0, 0, .046) + wire(catmull([(-.034 * f, 0, .046), (-.056 * f, 0, .046), (-.058 * f, 0, .026), (-.030 * f, 0, .016)], 4), .0036 * k, 7, 'ceramic').tint(wh) + ringt(st, .0372 * f, .0013 * k, 'ceramic', 28, 4).tint(en).mv(0, 0, .0555); o.append((dish(st, .066 * f, .011, 'ceramic', wh) + cu.mv(0, 0, .003) + (join([rod(st, (0, 0, 0), (.075, 0, .004), .0018 * k, 'steel', 6), ball(st, .009 * k ** .5, 'steel', 8, .3).sc(1.4, 1, 1).mv(-.010, 0, 0)]).rot('z', 70).mv(.050, -.030, .010))).rot('z', 20).mv(-.055, -.075, z0))
    t = (.125, -.055); o += [cyl(.034 * f, .034 * f, .074, 26, .002, 'steel').mv(*t, z0), lathe([(.0345 * f, .008), (.0346 * f, .064)], n, 'ceramic', 0, False).tint(col(st, '#e6ddc8', '#F6E7CF')).mv(*t, z0), lathe([(.0350 * f, .022), (.0351 * f, .050)], n, 'ceramic', 0, False).tint(col(st, '#3a6a9a', '#E8694A')).mv(*t, z0)] + [ringt(st, .0342 * f, .0016 * k, 'steel', 28, 5).mv(t[0], t[1], z0 + z) for z in (.002, .073)] + [cyl(.0315 * f, .0315 * f, .0012, 20, 0, 'ceramic').tint((1, .95, .82) if not H else (.4, .36, .28)).mv(t[0], t[1], z0 + .0745), cyl(.034 * f, .034 * f, .0014, 20, .0004, 'steel').rot('x', 68).mv(t[0], t[1] + .040, z0 + .102)]
    m_ = pk(46, 20, 22) // (1, 2, 5)[st.lod]; b = ball(st, 1, 'rind', 7, .62).sc(1.35, 1, 1) + bx(st, 2.2, .18, .10, 0, 'rubber').mv(0, 0, .60); X = np.c_[g.normal(size=m_) * .030 + .05, g.normal(size=m_) * .012 - .165, np.full(m_, .004)]; X[:, 2] += np.where(np.hypot(X[:, 0] - .05, (X[:, 1] + .165) * 2) < .026, .005, 0); o.append(arr(b, rots('z', g.random(m_) * 360) @ rots('x', g.normal(size=m_) * 25), X, np.full((m_, 3), .0046 * pk(1, 1, 1.5)), col(st, '#4a2612', '#6B3048')[None] * (.8 + .5 * g.random((m_, 1)))))
    return fin(st, join(o), 94, .002, (0, 0), 12, .6, dust=.1, toon=(1.05, 1., 0))
@asset('ClayPots', 'Market', 'หม้อดินเผา')
def claypots(st):
    H, SS = st.k == 'H', st.k == 'S'; pk = st.pick; k = th(st, 1.6); f = pk(1, 1, 1.12); n = st.n(30, 12); o = []; L = lambda p, r=.004: lathe(fillet(A3(p), r * st.bev ** .5, 1) if not st.lod else p, n, 'clay', 0, False)
    khon = L([(.002, .0), (.055, 0), (.062, .012), (.098 * f, .070), (.108 * f, .115), (.092 * f, .160), (.050, .190), (.026, .215), (.022, .255), (.034, .278), (.048 * f, .300), (.050 * f, .310), (.043, .308), (.028, .28), (.016, .25), (.002, .25)]) + join([ringt(st, r * f if r > .06 else r, .0035 * k, 'clay', 40, 5).tint(.85).mv(0, 0, z) for r, z in ((.1075, .125), (.099, .145), (.030, .207), (.0225, .235))]) + (spinband(st, lambda z: np.interp(z, [.05, .070, .115], [.088, .098, .108]) * f, .062, .042, .006 * k, 120 if not SS else 60, 20 if not SS else 10, 'clay').tint(1.08) if not st.lod else Part()) + L([(.052 * f, .309), (.048 * f, .316), (.030, .326), (.010, .332), (.009, .340), (.016, .350), (.012, .364), (.002, .372)], .002).tint(1.05)
    cook = L([(.002, 0), (.06, .002), (.10 * f, .030), (.118 * f, .070), (.108 * f, .105), (.092 * f, .120), (.104 * f, .136), (.110 * f, .142), (.100 * f, .142), (.086 * f, .121), (.10 * f, .10), (.105 * f, .07), (.002, .02)]) + L([(.098 * f, .139), (.094 * f, .146), (.055, .165), (.016, .173), (.012, .182), (.022, .192), (.002, .198)], .002).tint(.94); jar = L([(.002, 0), (.07, 0), (.075, .01), (.115 * f, .10), (.120 * f, .16), (.095 * f, .215), (.080 * f, .228), (.088 * f, .240), (.094 * f, .246), (.084 * f, .248), (.072 * f, .228), (.10 * f, .15), (.002, .05)]); tn = L([(.002, 0), (.030, 0), (.034, .008), (.050 * f, .030), (.056 * f, .05), (.048 * f, .068), (.052 * f, .078), (.045 * f, .078), (.04, .06), (.002, .04)], .002)
    p = [khon.mv(-.24, .02, 0), cook.mv(.02, -.05, 0), jar.tint((1.05, .95, .9)).mv(.29, .05, 0), tn.mv(-.10, -.13, 0), tn.tint(.85).sc(1.15).mv(.18, -.15, 0), tn.rot('x', 86).rot('z', 40).tint(1.1).mv(.42, -.12, .052 * f)]
    if H: J = jar.v; keep = ~((J[jar.f.clip(0)].mean(1)[:, 2] > .10 + .05 * sin(np.arctan2(*J[jar.f.clip(0)].mean(1)[:, 1::-1].T) * 3)) & (J[jar.f.clip(0)].mean(1)[:, 1] < .02)); jb = Part(jar.v, jar.f[keep], jar.uv[keep], jar.m[keep], jar.c); jb = jb + jb.flip().sc(.985, .985, 1); p[2] = jb.mv(.29, .05, 0); p += [rest(slab(np.stack([np.stack([.12 * cos(np.linspace(-.35, .35, 5) * s), .12 * sin(np.linspace(-.35, .35, 5) * s), np.full(5, z)], 1) for z, s in ((0, 1.), (.05, .8), (.09, .3))]), .007, 'clay').rot('y', 78).rot('z', a)).mv(x, y, 0) for x, y, a in ((.26, -.16, 20), (.38, -.02, 130), (.14, -.22, 250))]
    else: p[2] = p[2] + cyl(.075, .075, .004, 20, 0, 'water').mv(.29, .05, .18)
    return fin(st, join(p) + tuft(st, .3, 30, .16, 71).sc(1.4, .8, 1), 95, .004, (0, 0), 6, .9, dust=.4, toon=(1.06, .98, .03))
@asset('BasketSet', 'Market', 'เครื่องจักสาน')
def basketset(st):
    H, SS = st.k == 'H', st.k == 'S'; pk = st.pick; k = th(st, 1.5); g = RG(431); o = []; n = st.n(34, 10); warm = pk((1, 1, 1), (.75, .7, .65), (1, 1, 1))
    big = basket(st, .21, .26, 1, flare=.70); o += [big.mv(-.52, .10, 0)] + [pipe(st, [(-.52 + s * .21, .10 - .05, .255), (-.52 + s * .26, .10 - .05, .30), (-.52 + s * .26, .10 + .05, .30), (-.52 + s * .21, .10 + .05, .255)], .008 * k, .03, 'bamboo', 7) for s in (-1, 1)]
    hb = basket(st, .15, .13, 2, flare=.84); arc = np.linspace(0, pi, 19); o.append((hb + wire(np.c_[cos(arc) * .15, 0 * arc, .125 + sin(arc) * .20], .0095 * k, st.n(8, 4), 'bamboo') + (wire(np.c_[cos(arc) * .15, 0 * arc + .012, .125 + sin(arc) * .20], .004 * k, 4, 'weave'))).rot('z', 25).mv(-.10, -.10, 0) if not H else (hb).rot('x', 80).mv(-.10, -.12, .13))
    td = catmull([(.11, 0), (.125, .015), (.15, .10), (.145, .20), (.11, .27), (.075, .29)], 3); o.append((lathe([(.002, 0)] + [tuple(q) for q in td], n, 'weave', 0, False).cp() + lathe([(.082, .286), (.084, .300), (.060, .325), (.02, .338), (.002, .340)], n, 'weave', 0, False) + ringt(st, .083, .006 * k, 'bamboo', 30, 6).mv(0, 0, .290) + ringt(st, .112, .006 * k, 'bamboo', 30, 6).mv(0, 0, .006) + ringt(st, .152, .004 * k, 'bamboo', 34, 5).mv(0, 0, .12) + ringt(st, .014 * k, .004 * k, 'bamboo', 12, 5, ax='y').mv(0, 0, .350)).mv(.24, .06, 0))   # lidded rice basket
    tr = lathe([(.002, .004), (.20, .004), (.235, .035), (.238, .040), (.231, .040), (.197, .010), (.002, .010)], st.n(44, 12), 'weave', 0, False) + ringt(st, .236, .0065 * k, 'bamboo', 44, 6).mv(0, 0, .038); o.append(tr.rot('x', 72 if not H else 66).rot('z', -14).mv(.62, .13, .225)); o.append(lathe([(.002, .0), (.13, 0), (.15, .022), (.147, .024), (.126, .006), (.002, .006)], n, 'weave', 0, False).mv(.56, -.20, 0) + (join([ball(st, .02, 'rind', 7, 1.2).tint(col(st, '#e8dcc0', '#F6E7CF') * pk(1, .5, 1)).mv(.56 + .07 * cos(i * 2.4) * (i / 9) ** .5, -.20 + .07 * sin(i * 2.4) * (i / 9) ** .5, .024) for i in range(9)]) if not H else Part()))
    ys = np.linspace(0, .42, 9 if not st.lod else 5); rr_ = np.interp(ys, [0, .06, .22, .36, .42], [.055, .075, .062, .030, .012]); ft = [ringt(st, r, .0042 * k, 'bamboo', 18, 5).mv(0, 0, y) for r, y in zip(rr_, ys)] + [wire(np.stack([cos(a) * rr_, sin(a) * rr_, ys], 1), .0026 * k, 4, 'bamboo') for a in np.arange(pk(16, 16, 10) // (1, 2, 3)[st.lod]) * 2 * pi / (pk(16, 16, 10) // (1, 2, 3)[st.lod])]; o.append(join(ft).rot('y', 90).rot('z', 18).mv(-.44, -.24, .078))   # fish trap
    return fin(st, join(o).tint(warm) + tuft(st, .5, 40, .2, 72).sc(1.4, .7, 1), 96, .006, (0, 0), 4, .9, dust=.4, toon=(1.06, .96, .03))
@asset('StallLantern', 'Market', 'แผงโคมล้านนา')
def stalllantern(st):
    H, SS = st.k == 'H', st.k == 'S'; pk = st.pick; g = RG(441); W, D_ = 2.6, 1.5; o = stallframe(st, W, D_, [col(st, '#7a2f4a', '#6B3048', '#33202a'), col(st, '#e8a24a', '#D8A23C', '#6e5836')], 'lantern', 9, .60, 'cloth', col(st, '#5a2438', '#D9553F', '#2c1c22'), seed=6, bulbs=0); zt = pk(2.02, 1.98, 1.96); k = 0
    for y, zz, n in ((-.62, zt, pk(6, 4, 4)), (-.15, zt + .08, pk(6, 4, 4)), (.36, zt + .16, pk(5, 3, 4))):
        o.append(rod(st, (-W / 2, y, zz), (W / 2, y, zz - pk(0, .34, 0) * (y < 0)), pk(.010, .012, .020), 'bamboo', 8))
        for i in range(n):
            k += 1; x = -W / 2 + .22 + (i + .25 * (k % 2)) * (W - .5) / (n - .7); z0 = zz - pk(0, .34, 0) * (y < 0) * (x / W + .5); dr = (.10, .30, .18, .40)[(i * 3 + k) % 4]
            if abs(x) < .62 and y < -.5: dr += .30
            if H and g.random() < .25: o.append(wire([(x, y, z0), (x + .01, y, z0 - dr - .1)], .003, 3, 'weave')); continue
            lit = not H or k in (3, 8); c, c2 = ((0, 1), (2, 0), (3, 1), (1, 3), (5, 2), (4, 1))[k % 6]; kd = k % 3; q = lant_star(st, .20, c, c2, lit, not (y < -.5 and abs(x) < .7), k) if kd == 1 else lant_oct(st, (.135, .155)[k % 2], c, c2, lit, True, k, ((0, 1), (1, 1)) if H else (), (8, 6)[k % 2], 1., .26); r = .20 if kd == 1 else (.135, .155)[k % 2]; o += [q.rot('z', 10 * (k % 5) - 20).mv(x, y, z0 - dr - r), wire([(x, y, z0), (x, y, z0 - dr)], .003 * th(st, 2), 3, 'weave')]
    T = .60
    for i in range(pk(6, 3, 5)): x = -1.0 + i * 2.0 / (pk(6, 3, 5) - 1); r = (.11, .085, .125)[i % 3] * pk(1, 1, 1.1); o.append(lant_oct(st, r, i % 5, (i + 1) % 3, not H or i == 1, False, i, (), 6 if i % 2 else 8).rot('z', 13 * i).mv(x, -.40, T + r * .98 * 1.0)); o.append(khomlamp(st, .075 * pk(1, 1, 1.2), .15 * pk(1, 1, 1.2), not H, lcol(st, i) * 1.2).mv(x + .17, -.12, T + .078 * pk(1, 1, 1.2))) if not H or i % 2 else None
    o += [roll(st, .55, .022, 'paper', lcol(st, i), i).rot('z', 90).mv(-.85 + i * .30, .02, T + .024) for i in range(0)]
    return fin(st, join([a for a in o if a is not None]) + tuft(st, 1.3, 70, .32, 73).sc(1, .8, 1), 97, .012, (0, 2.5), .8, toon=(1.04, .96, 0))
# ------------------------------------------------------------------ horror
@asset('PaperTalisman', 'Horror', 'ยันต์กระดาษ')
def talisman(st):
    """three slips of yellow paper with made-up scribbles on a weathered door plank; the wall is behind (y=0)"""
    H, SS = st.k == 'H', st.k == 'S'; pk = st.pick; k = th(st, 1.7); g = RG(501); o = []; W = .62; Z = .78
    for i in range(3): w = W / 3; h = Z + (.02, -.03, .01)[i] * pk(1, 1.6, 1); o.append(bx(st, w - .006, .024 * k, h, .005, 'teak', grain=2).tint(st.tints(1, .2)[0] * pk(1, .8, 1)).mv((i - 1) * w, -.014 * k, h / 2 + (.01 if i == 1 else 0)))
    o += [bx(st, W + .04, .022 * k, .075, .005, 'teak', grain=0).tint(.85).mv(0, -.037 * k, z) for z in (.10, .68)]
    def slip(cell, w, h, curl, tear=0., seed=0):
        nx, nz_ = (7, 13) if not st.lod else (4, 5); s = np.linspace(0, 1, nx); t = np.linspace(0, 1 - tear, nz_); S, T__ = np.meshgrid(s, t, indexing='ij'); d = np.clip((S * .5 + T__ - (.95 - curl * .55)) / .6, 0, 1); y = -.003 - curl * .16 * d ** 1.7 - .0025 * vnoise(np.c_[S.ravel() * 4, T__.ravel() * 6, 0 * S.ravel()], 1, seed, 2).reshape(S.shape); z = -h * T__ + curl * h * .42 * d ** 2; x = (S - .5) * w * (1 - .12 * d); 
        if tear: z[:, -1] += .035 * h * sin(s * 17 + seed) 
        P = np.stack([x, y, z], -1); N = gnorm(P); f = agree(grid(P, 'signs', cuv(cell, S, T__)), np.broadcast_to((0, -1., 0), P.shape)); b = agree(grid(P + [0, .0014 * k, 0], 'paper'), np.broadcast_to((0, 1., 0), P.shape)).tint(col(st, '#d9a93a', '#D8A23C', '#8a6a30')); return f + b
    y0 = -.049 * k; L = [(-.19, .60, .125, .25, pk(.35, .55, .3), 0., 'talismanA', -3), (.02, .64, .145, .29, pk(.12, .75, .15), 0., 'talismanB', 2), (.20, .57, .115, .23, pk(.55, .30, .4), pk(0, .42, 0), 'talismanA', 7)]
    for i, (x, z, w, h, c, tr, cell, a) in enumerate(L):
        f = pk(1, 1, 1.25); o.append(slip(cell, w * f, h * f, c, tr, i).rot('y', a * pk(1, 2, 1)).mv(x, y0 - .001, z)); o.append(cyl(.0055 * k, .0055 * k, .004, 9, .001, 'steel' if not SS else 'gilt').rot('x', 90).mv(x, y0 - .003, z - .012))
        if i == 1: q = (x, y0 - .010, z - .008); o += [garland(st, catmull([(-.20, y0 - .004, .655), (-.09, y0 - .012, .615), (x, y0 - .014, .625), (.13, y0 - .012, .612), (.24, y0 - .004, .655)], 5), .0105 * pk(1, .9, 1.4), col(st, '#ee9a1a', '#D8A23C') * pk(1, .30, 1), None if H else col(st, '#c8202a', '#D9553F'), 4)]
    o += [wire([(s * .24, y0 - .004, .655), (s * .245, y0 - .008, .655 - .09), (s * .235, y0 - .006, .655 - pk(.17, .24, .16))], .0035 * k, 5, 'cloth').tint(col(st, '#b5121c', '#D9553F')) for s in (-1, 1)]; o += [bx(st, .50, .09, .018 * k, .004, 'teak').mv(0, -.075 * k ** .5, .155), candle(st, .011 * k, pk(.07, .035, .07), col(st, '#c8202a', '#D9553F'), True, 2).mv(-.15, -.08 * k ** .5, .164), candle(st, .011 * k, pk(.05, .06, .05), col(st, '#c8202a', '#D9553F'), not H, 4).mv(.15, -.08 * k ** .5, .164), incense(st, .026, .034, 5, .11, 'ceramic', col(st, '#cfc6b0', '#D8A23C'), not H, 3).mv(0, -.08 * k ** .5, .164)]
    return fin(st, join(o) + ivy2(st, [(-.30, -.03, 0), (-.28, -.05, .3), (-.30, -.04, .6), (-.10, -.04, .80)], 80, .004, 60, .05, .01), 100, .004, (0, 0), 5, .8, dust=.4, toon=None)
@asset('TiltedSpiritHouse', 'Horror', 'ศาลพระภูมิร้าง')
def tiltedspirit(st):
    """forgotten spirit house sinking into the ground, wrapped with cloth; one candle still burns"""
    H, SS = st.k == 'H', st.k == 'S'; pk = st.pick; g = RG(511); p = spirit(st, True); p = p.mv(0, 0, -p.bb()[0][2]); a, b = pk((5, 10), (3, 8), (4, 9)); p = p.rot('x', a).rot('y', b).mv(0, 0, -pk(.06, .10, .06)); q = p.v[:, 2]; o = [p]; m = np.linspace(0, 2 * pi, 25); r = np.linspace(.03, 1, 5); S = np.stack([np.stack([cos(m) * .62 * t * (1 + .10 * sin(m * 3)), sin(m) * .58 * t * (1 + .10 * cos(m * 2)), (.115 * (1 - t ** 2.2) + .012 * vnoise(np.c_[cos(m) * t * 3, sin(m) * t * 3, 0 * m], 1, 3, 2)) * (t < 1)], 1) for t in r]); S[:, -1] = S[:, 0]; g_ = grid(S, 'ground' if not SS else 'soil'); o.append(agree(g_, np.broadcast_to((0, 0, 1.), S.shape)))
    n = pk(10, 14, 7); th_ = g.random(n) * 6.28; stn = [soft(st, .09, .07, .05, .02, .025, 'stone' if not SS else 'limewash').sc(.6 + .8 * g.random()).rot('z', g.random() * 360).mv(.50 * cos(t) * (.8 + .3 * g.random()), .48 * sin(t) * (.8 + .3 * g.random()), .045) for t in th_]; o += stn
    cz = [(.082 * pk(1, 1, 1.15) * 1.35 * cos(t), .082 * pk(1, 1, 1.15) * 1.35 * sin(t), .62 + .05 * sin(t)) for t in np.linspace(0, 2 * pi, 13)[:-1]]; sash = join([slab(np.stack([np.stack([.094 * pk(1, 1, 1.15) * 1.18 * cos(m) * (1.0 + .10 * (abs(cos(2 * m)) < .5)), .094 * pk(1, 1, 1.15) * 1.18 * sin(m) * (1.0 + .10 * (abs(cos(2 * m)) < .5)), np.full(25, z) + .012 * sin(m * 2 + z * 40)], 1) for z in (zz, zz + .035, zz + .07)], 1), .006 * th(st, 1.6), 'cloth').tint(c) for zz, c in ((.52, col(st, '#c8202a', '#D9553F', '#6a2420')), (.60, col(st, '#e8b03a', '#D8A23C', '#7a6030')))] + [tail(st, .30, .055, col(st, '#c8202a', '#D9553F', '#6a2420'), 2, 5).mv(.03, -.125, .56)]); o.append(sash.rot('x', a).rot('y', b).mv(0, 0, -.06))
    o += [candle(st, .014 * th(st, 1.5), .10, col(st, '#c8202a', '#D9553F'), True, 7).mv(-.30, -.42, .055), candle(st, .013 * th(st, 1.5), .05, col(st, '#e8d8b0', '#F6E7CF'), False, 8).mv(-.24, -.46, .05), incense(st, .035, .045, 5, .14, 'ceramic', col(st, '#cfc6b0', '#D8A23C'), False, 4).rot('y', 14).mv(-.10, -.48, .045), bottle(st, .022, .13, col(st, '#b3121c', '#D9553F', '#5a2a22'), (.8, .8, .7)).rot('x', 88).rot('z', 60).mv(.18, -.46, .070)]; o += [spirit_chip(st).rot('z', 50).mv(.42, -.22, .05)]
    return fin(st, join(o) + tuft(st, .55, 80, .40, 81), 101, .006, (0, 0), 2, .9, drop=False, dust=.6, toon=None)
def spirit_chip(st): return K.leaf(.16, .06, .02, 'gilt', .3).rot('x', 84) + K.leaf(.11, .05, .02, 'gilt', -.3).rot('x', 80).rot('z', 70).mv(.08, .03, 0)
@asset('BrokenLantern', 'Horror', 'โคมแตก')
def brokenlantern(st):
    """fallen lantern: crushed frame, torn paper, one last flicker inside"""
    H, SS = st.k == 'H', st.k == 'S'; pk = st.pick; g = RG(521); R = .21; k = th(st, 1.8); p = lant_oct(st, R, 0, 1, True, False, 5, pk(((0, 1), (1, 1), (1, 2), (2, 5)), ((0, 1), (1, 1), (1, 2), (2, 5), (0, 5), (1, 6), (0, 6), (2, 1)), ((0, 1), (1, 1))), 8); q = p.rot('x', 62).rot('z', 24).rot('y', 14); z = q.v[:, 2]; lo = z.min(); q = q.cp(v=q.v * [1, 1, 1] - [0, 0, lo]); v = q.v; fl = pk(.055, .085, .04); v = np.c_[v[:, 0] * (1 + .12 * np.exp(-v[:, 2] / .1)), v[:, 1] * (1 + .12 * np.exp(-v[:, 2] / .1)), np.where(v[:, 2] < fl * 2, v[:, 2] * .5 + 0, v[:, 2] - fl) .clip(.001)]; v = v + np.stack([vnoise(v, 7, i, 2) for i in range(3)], 1) * pk(.012, .022, .006) * np.clip(v[:, 2:] / .05, 0, 1); o = [q.cp(v=v)]
    for i in range(pk(9, 13, 6)): a = g.random() * 6.28; d = .16 + .24 * g.random(); w = .05 + .05 * g.random(); s = np.linspace(-1, 1, 4); P = np.stack([np.stack([s * w / 2 * (1 - .3 * t), np.full(4, t * w * 1.3), .004 + .016 * (s * t) ** 2 + .010 * t * g.random()], 1) for t in (0, .5, 1.)]); o.append((slab(P, .0018, 'paper').tint(lcol(st, i % 4) * pk(1, .9, 1)) if i % 2 else cutsheet(P, 0, lcol(st, 1))).rot('z', math.degrees(a) + 90).mv(cos(a) * d, sin(a) * d, 0))
    for i in range(pk(6, 8, 4)): a = i * 1.1 + g.random(); d = .20 + .12 * g.random(); L = .12 + .12 * g.random(); b = g.random() * 6.28; o.append(wire([(cos(a) * d, sin(a) * d, .005), (cos(a) * d + cos(b) * L * .6, sin(a) * d + sin(b) * L * .6, .006 + (.03 if i % 3 == 0 else 0)), (cos(a) * d + cos(b) * L, sin(a) * d + sin(b) * L, .008)], .004 * k, 5, 'bamboo'))
    for i in range(5): a = 2.4 + i * .35; L = .30 + .1 * g.random(); t = np.linspace(0, 1, 7); w = .040 * k ** .5; c = np.stack([cos(a) * (.17 + L * t) , sin(a) * (.17 + L * t), .004 + .010 * np.abs(sin(t * 7 + i))], 1); n_ = A3([-sin(a), cos(a), 0]); o.append(cutsheet(np.stack([c + n_ * w / 2 * s + [.02 * sin(i), 0, 0] for s in (-1, 0, 1)], 1), 2, lcol(st, i % 3)))
    o += [wire(catmull([(.0, .12, .22), (.12, .22, .10), (.26, .20, .006), (.40, .30, .005), (.42, .12, .005), (.52, .05, .005)], 4), .003 * k, 4, 'weave'), candle(st, .013 * k, .03, col(st, '#e8d8b0', '#F6E7CF'), not H, 3).mv(.30, -.22, 0)]
    return fin(st, join(o), 102, 0, (0, 0), 4, .8, dust=.5, toon=None)
@asset('OverturnedCart', 'Horror', 'รถเข็นคว่ำ')
def overturnedcart(st):
    from .a_vehicles import cart_, gasbottle
    H, SS = st.k == 'H', st.k == 'S'; pk = st.pick; g = RG(531); c = cart_(st, False); c = c.rot('x', 96).rot('z', 14); c = c.mv(0, 0, -np.quantile(c.v[:, 2], .02)); c = c.cp(v=np.c_[c.v[:, :2], np.maximum(c.v[:, 2], .002 + .004 * (c.v[:, 0] % .1))]); o = [c]; cs = [col(st, '#c33a22', '#D9553F'), col(st, '#efe2c2', '#F6E7CF')]
    pr = canopy(st, 1.05, 1.30, 8, .32, cs, 'cloth', .12, hole=(2, 5) if H else (3,), pole=.018 * th(st, 1.5), sub=(4, 6, 16)[st.lod]); pr = pr.rot('x', 104).rot('z', -52); pr = pr.mv(1.45, .55, -pr.bb()[0][2]); v = pr.v.copy(); lowz = np.clip(1 - v[:, 2] / .5, 0, 1); pr = pr.cp(v=np.c_[v[:, 0] + .10 * lowz * sin(v[:, 1] * 5), v[:, 1], (lambda h, fl: np.where(h > fl, h, fl + .02 * (h - fl)))(v[:, 2] - .16, .004 + .012 * np.abs(sin(v[:, 0] * 9)))]); o.append(pr)      # pressed on the ground, but the cloth keeps its two sides apart
    gz = gasbottle(st).rot('x', 90).rot('z', 62); o.append(gz.mv(-1.12, .30, -gz.bb()[0][2])); o.append(wire(catmull([(-.86, .22, .12), (-.62, .10, .02), (-.50, .30, .015), (-.30, .16, .05)], 5), .008 * th(st), 6, 'rubber').tint((.9, .35, .25)))
    b = bowl(st, .072, .05, 'ceramic', 20).tint(col(st, '#e8efe6', '#F6E7CF')); nc = pk(9, 9, 6)
    for i in range(nc): a = -2.5 + 2.0 * g.random(); d = .55 + .55 * g.random(); q = b.rot('x', (0, 180, 105)[i % 3]); q = q.mv(0, 0, -q.bb()[0][2]); o.append(q.rot('z', g.random() * 360).mv(cos(a) * d * 1.2 - .1, sin(a) * d - .25, 0)) if i % 4 else o.append(prism(A3([(0, 0), (.05, .01), (.035, .05), (.0, .035)]), .004, .0005, 'ceramic').tint(col(st, '#e8efe6', '#F6E7CF')).rot('x', 84).rot('z', a * 60).mv(cos(a) * d - .1, sin(a) * d - .25, .004))
    pt = pot_(st, .15, .24, 'steel', False).rot('x', 82).rot('z', 30); o.append(pt.mv(-.75, -.85, -pt.bb()[0][2])); lid = lathe([(.16, 0), (.15, .014), (.05, .032), (.002, .034)], 24, 'steel', 0, False); o.append((lid + lid.flip().sc(.98, .98, .95)).rot('x', 8).mv(-.35, -1.15, .012)); m = np.linspace(0, 2 * pi, 25); S = np.stack([np.stack([cos(m) * r * .42 * (1 + .22 * sin(m * 3) + .1 * sin(m * 5)), sin(m) * r * .28 * (1 + .22 * sin(m * 3) + .1 * sin(m * 5)), np.full(25, .006 * (1 - r ** 4) + .0005)], 1) for r in (.05, .5, .85, 1.)]); S[:, -1] = S[:, 0]; o.append(agree(grid(S, 'broth'), np.broadcast_to((0, 0, 1.), S.shape)).tint(pk((1, 1, 1), (.35, .30, .28), (1, 1, 1))).mv(-.45, -.95, 0)); o.append(strands(st, pk(22, 14, 10), .16, .008, .02, .0035 * th(st, 1.6), col(st, '#e9c35a', '#D8A23C') * pk(1, .5, 1), 6).sc(1.3, .9, 1).mv(-.42, -.98, 0))
    o += [lampbulb(st, .035, True).mv(.52, -.62, .055), lathe([(.02, .02), (.10, -.035), (.102, -.04), (.02, .012)], 18, 'metal', 0, False).tint(col(st, '#2b6b4a', '#6B3048')).rot('x', 30).mv(.55, -.60, .09), wire(catmull([(.55, -.58, .12), (.40, -.40, .05), (.30, -.2, .1), (.2, .0, .3)], 4), .004 * th(st), 5, 'rubber')]
    return fin(st, join(o) + tuft(st, .85, 60, .3, 82), 103, .006, (0, 0), 1.5, 1, drop=True, toon=None)
@asset('GhostlySwing', 'Horror', 'ชิงช้าร้าง')
def swing(st):
    """timber swing in mid-move with nobody on it"""
    H, SS = st.k == 'H', st.k == 'S'; pk = st.pick; k = pk(1, 1, 1.45); g = RG(541); Z, X = pk(2.55, 2.55, 2.35), 1.25; o = []; wd = pk((.95, .92, .9), (.62, .60, .58), (1, 1, 1)); r = .055 * k; pl = lambda a, b, r0, r1: wire(np.linspace(a, b, 7) + (np.stack([vnoise(np.linspace(a, b, 7) * 1.3, 1, i, 2) for i in range(3)], 1) * pk(.012, .05, 0)), np.linspace(r0, r1, 7), st.n(12, 5), 'bark' if not SS else 'teak').tint(wd)
    for s in (-1, 1): o += [pl((s * (X + .16), -.62, 0), (s * X, .03, Z + .16), r * 1.1, r * .8), pl((s * (X + .16), .62, 0), (s * X, -.03, Z + .16), r * 1.1, r * .8), pl((s * (X + .10), -.40, .80), (s * (X + .10), .40, .80), r * .7, r * .6), lash(st, (s * X, 0, Z), (0, 0, 1), r * 1.5, .12, 5)]
    tb = pl((-X - .35, 0, Z), (X + .35, 0, Z - pk(0, .06, 0)), r * 1.15, r * .95); o.append(tb); sw = math.radians(pk(16, 24, 18)); L = Z - .62; sx = .27; pv = lambda x, d, yaw=0.: A3([x, -sin(sw) * d, Z - cos(sw) * d]); dr = pk(0, .16, 0)
    for s in (-1, 1):
        a, b = pv(s * sx, .05), pv(s * sx + (.02 if H and s > 0 else 0), L + (dr if s > 0 else 0)); n = int(L / (.045 * k)); o.append(lash(st, (s * sx, 0, Z), (1, 0, 0), r * 1.12, .07, 4))
        if H or SS: o.append(wire(np.linspace(a, b, 9) + (np.c_[.01 * sin(np.linspace(0, 9, 9)), 0 * np.arange(9), 0 * np.arange(9)]), .0125 * k ** .5, st.n(7, 4), 'weave').tint((.8, .7, .55)))
        else:
            d = nz(b - a); M = frame(d); lk = ringt(st, 1, .28, 'steel', 10, 4, ax='x').sc(1, .62, 1.12); m_ = n if not st.lod else 1; o.append(arr(lk, np.stack([M @ rotm('z', 90 * (i % 2)) for i in range(n)]), a + (b - a) * ((np.arange(n) + .5) / n)[:, None], np.full((n, 3), .0225))) if not st.lod else o.append(wire([a, b], .008, 4, 'steel'))
    e = (pv(-sx, L) + pv(sx, L + dr)) / 2; seat = bx(st, .72, .24, .036 * k, .008, 'teak').tint(wd) + join([bx(st, .05 * k, .25, .03 * k, .004, 'teak').tint(wd).mv(s * sx, 0, -.030 * k) for s in (-1, 1)]) + join([ringt(st, .020 * k, .006 * k, 'steel', 12, 5, ax='y').mv(s * sx, 0, .030 * k) for s in (-1, 1)]); o.append(seat.rot('y', math.degrees(math.atan2(dr, 2 * sx))).rot('x', -math.degrees(sw)).mv(*(e - [0, 0, .015])))
    q = catmull([pv(-sx, .25) + [0, -.02, 0], pv(-sx, .7) + [.03, -.04, 0], pv(-sx, 1.15) + [0, -.02, 0]], 6); o.append(garland(st, q, .021 * pk(1, .9, 1.35), col(st, '#ee9a1a', '#D8A23C') * pk(1, .35, 1), col(st, '#f4efe2', '#F6E7CF'), 6)); o += [slab(np.stack([np.stack([X * .55 + np.linspace(-.10, .10, 6), .04 + .02 * sin(np.linspace(0, 9, 6) + t * 6) - .06 * k - .20 * t ** 2, np.full(6, Z - .03 - t * .85)], 1) for t in np.linspace(0, 1, 7)], 1), .004 * th(st, 2), 'cloth').tint(col(st, '#e8e2d2', '#D9553F', '#8a8374'))]
    o += [khomlamp(st, .10 * k ** .5, .20 * k ** .5, True).mv(-X * .72, 0, Z - .42), wire([(-X * .72, 0, Z - .02), (-X * .72, 0, Z - .32)], .003 * k, 4, 'weave')]
    m = np.linspace(0, 2 * pi, 21); S = np.stack([np.stack([cos(m) * r_ * .55, -.25 + sin(m) * r_ * .75, np.full(21, z)], 1) for r_, z in ((.03, .008), (.6, .007), (1., .0))]); S[:, -1] = S[:, 0]; o.append(agree(grid(S, 'soil'), np.broadcast_to((0, 0, 1.), S.shape)).tint((1.3, 1.2, 1.1)))
    return fin(st, join(o) + tuft(st, .9, 80, .36, 83).sc(1.6, .8, 1) + ivy2(st, [(-1.42, -.62, 0), (-1.36, -.45, .7), (-1.30, -.2, 1.6), (-1.24, 0, 2.5), (-.7, 0, 2.62), (-.3, .0, 2.55)], 84, .008, 60, .09, .02), 104, .004, (0, 0), 1.2, .9, dust=.6, toon=None)
@asset('AbandonedStall', 'Horror', 'แผงร้าง')
def abandonedstall(st):
    H, SS = st.k == 'H', st.k == 'S'; pk = st.pick; g = RG(551); W, D_ = 2.4, 1.4; o = stallframe(st, W, D_, [col(st, '#4f6a5a', '#1F8A86', '#38423a'), col(st, '#cfc6ac', '#F6E7CF', '#7a7462')], 'market', pk(9, 9, 7), .78, 'cloth', pk((.62, .56, .48), (.40, .36, .32), hexc('#6B3048')), seed=8, bulbs=3); T = .78
    o += [cratebox(st, .52, .38, .14).rot('x', 180).mv(0, 0, .14).rot('z', 12).mv(-.70, -.32, T), rest(cratebox(st, .52, .38, .14).rot('x', 76)).rot('z', -30).mv(-.75, -1.02, 0), cratebox(st, .52, .38, .14).rot('z', 40).mv(.15, -1.10, 0), rest(basket(st, .22, .20, 4).rot('x', 98)).rot('z', 50).mv(.95, -.98, 0), basket(st, .17, .15, 5).mv(.05, -.35, T)]; o += [fruit(st, ('orange', 'mango', 'cabbage')[i % 3]).tint(pk((.72, .62, .5), (.55, .45, .40), (1, 1, 1))).rot('z', g.random() * 360).mv(.15 + g.normal() * .28, -1.0 + g.normal() * .22, .012) for i in range(pk(8, 7, 5))]
    sh = slab(np.stack([np.stack([np.linspace(.40, 1.10, 9), np.full(9, -.30 - .28 * min(t * 2, 1) - .12 * (t > .5) * 0) + .012 * sin(np.linspace(0, 12, 9) + t * 4), T + .012 + .010 * sin(np.linspace(0, 10, 9)) - max(t - .5, 0) * 1.25], 1) for t in np.linspace(0, 1, 9)], 1), .005, 'cloth').tint(col(st, '#8a7f6a', '#D9553F', '#4f493e')); o.append(sh.mv(0, -.12, 0)); o += [stool_(st, col(st, '#c0161c', '#D9553F', '#6a2622')).rot('x', 88).rot('z', 25).mv(-1.35, -.75, .178), khomlamp(st, .10 * pk(1, 1, 1.25), .20 * pk(1, 1, 1.25), True).mv(-.95, -.45, 1.62), wire([(-.95, -.45, 1.72), (-.95, -.45, 2.2)], .003, 4, 'weave'), candle(st, .013 * th(st, 1.5), .06, col(st, '#c8202a', '#D9553F'), True, 3).mv(-.25, -.45, T)]
    if not H: o += [tuft_n(st, 1.15, 26, 9)]
    return fin(st, join([a for a in o if a is not None]) + tuft(st, 1.3, 120, .42, 85).sc(1, .8, 1) + ivy2(st, [(1.2, .7, 0), (1.2, .7, .9), (1.2, .7, 1.9), (.7, .65, 2.45), (-.1, .4, 2.38), (-.7, .1, 2.3)], 85, .010, 70, .12, .03) + ivy2(st, [(-1.2, -.7, 0), (-1.2, -.7, .8), (-1.18, -.7, 1.6), (-1.0, -.9, 2.1)], 86, .008, 60, .10, .02), 105, .014, (0, 3.5), .8, 1.2, toon=(1.04, .96, 0))
def tuft_n(st, r, n, seed):
    """a few weeds that every style may have"""
    g = RG(seed); l = blade(1., .10 * st.pick(1, 1, 2), .6, n=3, fold=.1, t=.004); n = n // (1, 2, 4)[st.lod]; cl = g.random(5) * 360; a = cl[np.arange(n) % 5] + g.normal(size=n) * 7; q = r * (.95 + .10 * g.random(n)); s = .16 + .16 * g.random(n); return arr(l, rots('z', g.random(n) * 360) @ rots('y', -55 - g.random(n) * 25), np.c_[cos(np.radians(a)) * q, sin(np.radians(a)) * q * .85, 0 * a], np.stack([s, s, s], 1), st.tints(n, .2))
@asset('RustyWheelchair', 'Horror', 'รถเข็นคนไข้เก่า')
def wheelchair(st):
    H, SS = st.k == 'H', st.k == 'S'; pk = st.pick; k = th(st, 1.55); fr = 'steel' if not SS else 'carpaint'; fc = pk((1, 1, 1), (.62, .42, .32), hexc('#F6E7CF')); up = col(st, '#1c1e22', '#6B3048', '#2c211c'); X, R = .245, pk(.30, .30, .29); o = []; P = lambda q, r=.0112, b=.05: pipe(st, q, r * k, b, fr, 10).tint(fc); hz = R
    for s in (-1, 1):
        x = s * X; o += [P([(x, .30, .20), (x, .28, .50), (x, .30, .92), (x, .42, .955)]), P([(x, .285, .48), (x, -.22, .48), (x, -.26, .22)]), P([(x, .30, .22), (x, -.26, .22)]), P([(x, .275, .69), (x, -.10, .69), (x, -.13, .655), (x, -.13, .48)], .0100, .05), P([(x, -.20, .45), (x, -.30, .30), (x, -.40, .10), (x, -.44, .085)], .0095, .05)]
        o += [pipe(st, [(x, .345, .935), (x, .455, .968)], .0165 * k, 0, 'rubber', 10), soft(st, .05 * k, .26, .030, .010, .014, 'rubber').tint(up * 2.2).mv(x, .06, .708)]; skg = bx(st, .006 * k, .34, .16, .002, 'metal').tint(col(st, '#6a7074', '#E8694A', '#4a3a30')).mv(x - s * .012, .08, .585); o.append(skg) if not (H and s > 0) else None
        w = spokewheel(st, R, .0155 * k, .024, .055, 24 if not SS else 12, flat=pk(0, .02, 0)) + ringt(st, R * .86, .0065 * k, fr, 44, 6, ax='x').tint(fc).mv(.045, 0, 0) + join([rod(st, (.0, cos(a) * R * .86, sin(a) * R * .86), (.045, cos(a) * R * .86, sin(a) * R * .86), .004 * k, fr, 5) for a in np.arange(6) * pi / 3]); w = w if s > 0 else w.sc(-1, 1, 1); w = w if not (H and s < 0) else w.rot('y', 9); o.append(w.mv(s * (X + .055 + (.015 if H and s < 0 else 0)), .19, R))
        cw = tyre(st, .085, .026 * k, .055, 20, grooves=False).tint(1) + cyl(.055, .055, .012, 14, .003, 'plastic').rot('y', 90).mv(-.006, 0, 0).tint((.5, .5, .5)) + cyl(.014, .014, .04, 10, .003, 'steel').rot('y', 90).mv(-.02, 0, 0); a = pk(12, 50, 12) * s; fk = join([bx(st, .004 * k, .034, .11, .001, 'steel').rot('x', 18).mv(e * .021 * k, .018, .125) for e in (-1, 1)] + [bx(st, .050 * k, .036, .008 * k, .001, 'steel').mv(0, .032, .178), rod(st, (0, .034, .175), (0, .034, .225), .010 * k, 'steel', 9)]); o.append((cw.mv(0, 0, .085) + fk).rot('z', a).mv(x, -.27, 0))
        fp = bx(st, .15, .115, .010 * k, .003, 'metal').tint(col(st, '#3a3d40', '#6B3048', '#3a2a22')).rot('x', 14); o.append(fp.mv(x - s * .085, -.44, .095)) if not (H and s < 0) else o.append(fp.rot('y', 74).mv(x - s * .02, -.42, .14))
    o += [P([(-X, .10, .235), (X, -.10, .46)], .009, 0), P([(X, .10, .235), (-X, -.10, .46)], .009, 0), rod(st, (-X - .05, .19, R), (X + .05, .19, R), .008 * k, 'steel', 8)]; t = np.linspace(0, 1, 9 if not st.lod else 4); u = np.linspace(-1, 1, 9 if not st.lod else 4); T__, U_ = np.meshgrid(t, u, indexing='ij'); seat = np.stack([U_ * X * .97, -.215 + .47 * T__, .492 - pk(.022, .055, .02) * (1 - U_ ** 2) * sin(pi * np.clip(T__ * .9 + .05, 0, 1)) ** .5], -1); o.append(slab(seat, .012 * k, 'rubber' if not SS else 'fabricsin', None, None).tint(up * (1.6 if not SS else 1) if not SS else (1, 1, 1))); bk = np.stack([U_ * X * .97, .287 + .02 * T__ + pk(.02, .045, .02) * (1 - U_ ** 2) * sin(pi * T__) ** .5, .53 + .36 * T__], -1)
    if H: bk[..., 2] -= .10 * np.exp(-((U_ - .5) / .3) ** 2) * (T__ > .7)
    o.append(slab(bk, .010 * k, 'rubber' if not SS else 'fabricsin').tint(up * 1.6 if not SS else (1, 1, 1))); o += [rod(st, (s * X * .98, .285, z), (s * X * .98, .293, z), .006, 'steel', 6) for s in (-1, 1) for z in (.58, .70, .82)] if not st.lod else []
    if H: o += [slab(np.stack([np.stack([.02 + np.linspace(-.13, .13, 7) + .02 * t_, np.full(7, .12 - .42 * min(t_, .72)), .485 - .02 * (1 - (np.linspace(-1, 1, 7)) ** 2) - max(t_ - .72, 0) * .9 + .006 * sin(np.linspace(0, 9, 7) + t_ * 9)], 1) for t_ in np.linspace(0, 1, 9)], 1), .005, 'cloth').tint((.55, .52, .44)), khomlamp(st, .055, .11, True).mv(.02, .10, .54)]
    else: o += [folded(st, .34, .26, .05, 'fabricstripe').mv(0, .05, .475)]
    p = join([a for a in o if a is not None]); return fin(st, p.rot('z', -14) + tuft(st, .42, 60, .32, 87) + ivy2(st, [(.32, .2, 0), (.30, .1, .3), (.26, .0, .7), (.1, .3, .75), (-.1, .3, .9)], 87, .005, 60, .06, .015), 106, .006, (0, 2), 3, 1, dust=.5, toon=None)
@asset('OldTV', 'Horror', 'โทรทัศน์เก่า')
def oldtv(st):
    """wooden tube television on splayed legs"""
    H, SS = st.k == 'H', st.k == 'S'; pk = st.pick; k = th(st, 1.5); W, D_, h = .66, .40, pk(.46, .46, .50); z0 = pk(.34, .34, .28); o = []; wd = A3(pk((1, 1, 1), (.62, .58, .54), hexc('#E8694A'))); wm = 'teak' if not SS else 'carpaint'; f = -D_ / 2; zc = z0 + h / 2
    o += [soft(st, W, D_, h, .012 * st.bev, .022 * st.bev, wm).tint(wd).mv(0, 0, zc), bx(st, W - .035, .012, h - .035, .004, 'plastic').tint(pk((.75, .70, .60), (.40, .37, .32), hexc('#6B3048'))).mv(0, f - .002, zc)]; sw, sh, sx = .40, .32, -.085; cell = 'ghosttv' if H else 'tv'; r_ = rr(sw + .035, sh + .035, .06, 5); q = rr(sw, sh, .05, 5); P = np.stack([np.c_[a[:, 0] + sx, np.full(len(a), y), a[:, 1] + zc] for a, y in ((r_, f - .008), (r_ * .985, f - .022), (q * 1.01, f - .016), (q, f - .004))]); o.append(orient(grid(P, 'plastic', wv=True)).tint((.10, .10, .11) if not SS else hexc('#3A1A30')))
    s, t = np.meshgrid(np.linspace(0, 1, 9 if not st.lod else 4), np.linspace(0, 1, 7 if not st.lod else 4), indexing='ij'); bul = -.020 * (1 - (2 * s - 1) ** 2) * (1 - (2 * t - 1) ** 2); S = np.stack([sx + (s - .5) * sw, f - .003 + bul, zc + (.5 - t) * sh], -1); o.append(agree(grid(S, 'signs', cuv(cell, s, t)), np.broadcast_to((0, -1., 0), S.shape)))
    if H: g = RG(5); o += [wire([(sx + .07, f - .018, zc + .05), (sx + .07 + cos(a) * L * .5, f - .019 + .004 * (L > .1), zc + .05 + sin(a) * L * .5 + .006), (sx + .07 + cos(a) * L, f - .012, zc + .05 + sin(a) * L)], .0011, 3, 'ceramic').tint((.8, .85, .85)) for a, L in zip(np.arange(9) * .72, .06 + .08 * g.random(9))]
    o += [bx(st, .115, .006, h - .09, .002, 'plastic').tint(pk((.55, .52, .46), (.32, .30, .26), hexc('#F6E7CF'))).mv(.235, f - .010, zc)]; kb = lambda r, c: lathe([(r, 0), (r, .006), (r * .86, .010), (r * .80, .026), (.002, .027)], max(9, st.n(20)), 'plastic', 0, False).tint(c).rot('x', 90) + bx(st, r * .22, .020, r * 1.7, .002, 'plastic').tint(np.array(c) * 1.6).mv(0, -.022, 0); c = (.16, .15, .15) if not SS else hexc('#D8A23C'); o += [kb(.036, c).rot('y', 30).mv(.235, f - .012, zc + .125), (kb(.036, c).rot('y', -50).mv(.235, f - .012, zc + .035) if not H else cyl(.006, .006, .02, 9, .001, 'steel').rot('x', 90).mv(.235, f - .012, zc + .035))] + [kb(.012, c).mv(.205 + i * .030, f - .012, zc - .035) for i in range(3)] + [bx(st, .095, .006, .005, .001, 'plastic').tint((.12, .12, .12)).mv(.235, f - .013, zc - .070 - i * .014) for i in range(pk(8, 8, 5))]
    o += [wire(np.c_[r2[:, 0], np.full(len(r2), f - .006), r2[:, 1] + zc], .0045 * k, 5, 'gilt' if not H else 'steel', closed=True) for r2 in (rr(W - .03, h - .03, .012, 2),)]
    for sx_ in (-1, 1):
        for sy in (-1, 1): a, b = A3([sx_ * (W / 2 - .09), sy * (D_ / 2 - .07), z0 + .005]), A3([sx_ * (W / 2 - .02), sy * (D_ / 2 - .01), 0]); b = b if not (H and sx_ > 0 and sy < 0) else b + [.05, -.02, .10]; o += [rod(st, a, b, .017 * k, 'teak', 10, .009 * k).tint(wd if not SS else hexc('#D8A23C')), cyl(.0105 * k, .0105 * k, .018, 9, .002, 'gilt').mv(b[0], b[1], b[2])]
    o += [bx(st, W - .12, D_ - .10, .020 * k, .004, wm).tint(wd * .8).mv(0, 0, z0 - .004), soft(st, .34, .14, .26, .03, .05, 'plastic').tint((.14, .13, .13)).mv(-.03, D_ / 2 + .05, zc)] + [bx(st, .30, .004, .006, .001, 'rubber').mv(-.03, D_ / 2 + .121, zc - .09 + i * .022) for i in range(8 if not st.lod else 0)]; zt = z0 + h; o += [lathe([(.002, 0), (.048, 0), (.050, .006), (.030, .020), (.016, .026), (.002, .027)], 18, 'plastic', 0, False).tint((.14, .13, .13) if not SS else hexc('#6B3048')).mv(-.05, .05, zt)] + [join([rod(st, (0, 0, 0), (s_ * L * .55, .02, L * .84), .0030 * k, 'steel', 6, .0018 * k), ball(st, .0055 * k, 'steel', 7).mv(s_ * L * .55, .02, L * .84)]).mv(-.05, .05, zt + .02) for s_, L in ((-1, .46), (1, .50 if not H else .20))]
    o += [wire(catmull([(-.10, D_ / 2 + .10, z0 + .10), (-.14, D_ / 2 + .16, .10), (.05, D_ / 2 + .18, .006), (.30, D_ / 2 + .10, .005), (.44, D_ / 2 - .10, .005), (.52, -.06, .006)], 5), .0038 * k, 5, 'rubber'), soft(st, .035, .025, .02, .005, .006, 'rubber').mv(.535, -.075, .012), slab(np.stack([np.stack([.16 + np.linspace(-.12, .12, 9), np.full(9, y), zt + .004 + .002 * sin(np.linspace(0, 9, 9))], 1) for y in np.linspace(-.12, .12, 5)]), .003, 'fabricstripe') if not H else Part(), cup_(st, .024, .07, col(st, '#cfe0d2', '#F6E7CF')).mv(.20, .02, zt + .006), candle(st, .012 * k, .05, col(st, '#c8202a', '#D9553F'), True, 3).mv(.26 if H else .27, .06, zt + .004) if H else plant(st, 4, .30, 3).mv(.20, .02, zt + .06)]
    return fin(st, join(o) + tuft(st, .42, 40, .24, 88), 107, .006, (0, 3), 3, 1, dust=.4, toon=None)
