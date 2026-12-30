"""form kit of the stylish set (see STYLISH.md): petals, lanterns, umbrellas, ribbons. Metres, front -Y, Z up"""
import numpy as np, math
from .geo import *
from . import sdf as D
NIGHT, PLUM, CORAL, BLUSH, CREAM, CELADON, TEAL, DEEP, GOLD, LIGHT = [hexc(x) for x in ('#3b1e3f', '#6b3048', '#e8694a', '#f4a98a', '#f8ead2', '#8fc7ae', '#1f8a86', '#0f4c55', '#e0a83c', '#ffc670')]
RED, LACQ, SAFF, CORE, AMBER, INDIGO, IVORY, FERN = [hexc(x) for x in ('#d92b28', '#8e1f2b', '#f28c1e', '#ffe2a0', '#f08a3c', '#3e5a9a', '#fff4dc', '#dde8c4')]
GLOWC = tuple(np.asarray(c, float) * f ** (1 / 2.2) for c, f in ((AMBER, .42), (LIGHT, .55), (CORE, .85), (LIGHT, .55), (AMBER, .42)))                                                   # the one light of the city: pale gold in the middle, amber at the ends
def lin(c): return np.asarray(c, float) ** 2.2                               # tints multiply linear colour, so paints are given in linear
def paint(p, *stops, by=None, axis=2, pw=1.):
    """gradient over the part: colours from low to high along an axis, or by(v) -> 0..1"""
    t = by(p.v) if callable(by) else (np.asarray(by) if by is not None else (p.v[:, axis] - p.v[:, axis].min()) / max(1e-9, np.ptp(p.v[:, axis]))); t = np.clip(t, 0, 1) ** pw; c = np.array([lin(s) for s in stops]); k = np.linspace(0, 1, len(c)); return p.cp(c=np.stack([np.interp(t, k, c[:, i]) for i in range(3)], 1))
def spline(pts, n=24): return resample(catmull(np.asarray(pts, float), 12), n)
def table(v, n):
    """smooth interpolation of a few control numbers over n steps"""
    v = np.atleast_1d(np.asarray(v, float)); return np.full(n, v[0]) if len(v) == 1 else np.clip(resample2(v, n), v.min(), v.max())
def resample2(v, n): q = catmull(np.c_[np.arange(len(v)), v, 0 * v], 12); return np.interp(np.linspace(0, len(v) - 1, n), q[:, 0], q[:, 1])
def lod():
    from .kit import LOD; return LOD[0]
def smoothline(q, closed=False, tol=.003, most=4):
    """the same line with more points where it bends, so that a chord stays closer than tol metres to the curve; also the place of every new point on the old line"""
    q = np.asarray(q, float); n = len(q)
    if n < 4: return q, np.arange(n, dtype=float)
    d = (np.roll(q, -1, 0) - q) if closed else np.diff(q, axis=0); L = np.linalg.norm(d, axis=1); T = nz(d); an = lambda a, b: np.degrees(np.arccos(np.clip((a * b).sum(1), -1, 1))); m = len(T); a = an(T, np.roll(T, 1, 0)) if closed else np.r_[0, an(T[1:], T[:-1]), 0]; a0, a1 = (a, np.roll(a, -1)) if closed else (a[:-1], a[1:]); k = np.clip(np.ceil(np.sqrt(L * np.radians(np.maximum(a0, a1)) / 8 / tol)), 1, most).astype(int); k = np.where(L < 1e-5, 1, k)
    if k.max() == 1: return q, np.arange(n, dtype=float)
    V = nz(T + np.roll(T, 1, 0)) if closed else nz(np.r_[T[:1], T[1:] + T[:-1], T[-1:]]); c = np.r_[0, k.cumsum()[:-1]]; i = np.repeat(np.arange(m), k); f = ((np.arange(k.sum()) - np.repeat(c, k)) / np.repeat(k, k))[:, None]; j = (i + 1) % n; l = L[i][:, None]; a, b = q[i], q[j]; Q = (2 * f ** 3 - 3 * f ** 2 + 1) * a + (f ** 3 - 2 * f ** 2 + f) * V[i] * l + (3 * f ** 2 - 2 * f ** 3) * b + (f ** 3 - f ** 2) * V[j] * l
    return (Q, i + f[:, 0]) if closed else (np.r_[Q, q[-1:]], np.r_[i + f[:, 0], n - 1.])
def rimtube(q, r, m='aurum', closed=False, taper=False, inn=None, rn=None, caps=True):
    """rolled gold rim: follows the line without corners, both ends run out round, the side towards the shell (inn) lies in brown shade"""
    q0 = np.asarray(q, float); q, w = smoothline(q0, closed, min(max(r * .07, .0010), .007)); rn = rn or (12 if r > .11 else 10 if r > .07 else 8 if r > .036 else 6); L = np.r_[0, np.linalg.norm(np.diff(q, axis=0), axis=1).cumsum()]; k = np.ones(len(q))
    if not closed and caps and L[-1] > 5 * r:                                   # round ends
        e = np.array([0, .12, .45, 1.]) * r; mid_ = L[(L > e[-1] * 1.2) & (L < L[-1] - e[-1] * 1.2)]; t = np.r_[e, mid_, L[-1] - e[::-1]]; q = np.stack([np.interp(t, L, q[:, i]) for i in range(3)], 1); w = np.interp(t, L, w); d = np.minimum(t, t[-1] - t) / r; k = np.where(d < 1, np.sqrt(np.clip(1 - (1 - np.clip(d, 0, 1)) ** 2, .0025, 1)), 1.); L = t
    if taper: k = k * np.interp(L / max(L[-1], 1e-9), [0, .22], [.22, 1])
    d_ = np.zeros(1) if closed or len(q) < 3 else nz(np.gradient(q, axis=0))[:, 2]; g = sweep(q, circ(1, rn), m, up=rmf(q)[1] if (np.abs(d_) > .93).any() and np.ptp(d_) > .02 else (.0123, .0345, 1), scale=np.stack([r * k, r * k], 1), closed=closed)
    if inn is not None: n = len(q); I = np.asarray(inn, float); a = w.astype(int); b = (a + 1) % len(I) if closed else np.minimum(a + 1, len(I) - 1); f = (w - a)[:, None]; D = nz(I[a] * (1 - f) + I[b] * f); o = nz(g.v[:n * rn].reshape(n, rn, 3) - q[:, None]); h = sstep(-.15, .95, (o * D[:, None]).sum(2)).ravel()[:, None]; c = g.c.copy(); c[:n * rn] = 1 - h * (1 - np.array([.40, .22, .10])); g = g.cp(c=c)
    return g
PAPER = [1.1]                                                                   # shells larger than this are lined with mulberry paper, unless told otherwise
def sheet(P, t=.08, out_=(CORAL, BLUSH), in_=(CREAM, CREAM), m='glaze', mi=None, rim=.05, rm='aurum', closed=False, along='u', edges='uv', rn=None, taper=False):
    """thick shell from a point grid P (nu, nv, 3): outer face, inner face at distance t, rolled rims.
    edges: which borders get a rim ('u0' start, 'u1' end, 'v' both sides). The outer side is where the grid normal points"""
    nu, nv = P.shape[:2]; du, dv = np.gradient(P, axis=0), (np.gradient(P, axis=1) if not closed else (np.roll(P, -1, 1) - np.roll(P, 1, 1)) / 2); N = nz(np.cross(du, dv)); L = np.r_[0, np.linalg.norm(np.diff(P[:, nv // 2], axis=0), axis=1).cumsum()]; W = np.linalg.norm(np.diff(P, axis=1), axis=2).mean(0).cumsum(); uv = np.stack(np.meshgrid(L, np.r_[0, W] if not closed else np.r_[0, W, W[-1] + W[0]], indexing='ij'), -1); Q = P - N * t; o = []
    big = float(np.linalg.norm(np.ptp(P.reshape(-1, 3), axis=0))); mi = mi or ('sapaper' if m in ('glaze', 'crackle') and big > PAPER[0] else m); m = 'crackle' if m == 'glaze' and big > 3.2 else m
    par = np.repeat(np.linspace(0, 1, nu)[:, None], nv, 1) if along == 'u' else np.repeat(np.abs(np.linspace(-1, 1, nv))[None], nu, 0)
    a = grid(P, m, uv, wv=closed); a = a if ((normals(a).reshape(nu, nv, 3) * N).sum() > 0) else a.flip(); b = grid(Q, mi or m, uv, wv=closed); b = b if ((normals(b).reshape(nu, nv, 3) * N).sum() < 0) else b.flip(); o += [paint(a, *out_, by=par.ravel()), paint(b, *in_, by=par.ravel())]; M = P - N * t * .5; r = max(rim, t * .62)
    if 'u0' in edges or 'uv' in edges: o.append(rimtube(M[0], r, rm, closed, inn=M[1] - M[0], rn=rn))
    if 'u1' in edges or 'uv' in edges:
        if np.linalg.norm(np.ptp(M[-1], axis=0)) > r * 2: o.append(rimtube(M[-1], r, rm, closed, inn=M[-2] - M[-1], rn=rn))
    if ('v' in edges.replace('uv', 'v')) and not closed: o += ([] if edges == 'v1' else [rimtube(M[:, 0], r, rm, taper=taper, inn=M[:, 1] - M[:, 0], rn=rn)]) + [rimtube(M[:, -1], r, rm, taper=taper, inn=M[:, -2] - M[:, -1], rn=rn)]
    return join(o)
def petalgrid(spine, width, cup=35., side=(1, 0, 0), nu=30, nv=15, flute=.035, folds=3, roll=0.):
    S = spline(spine, nu); T = nz(np.gradient(S, axis=0)); X = np.broadcast_to(np.asarray(side, float), S.shape); X = nz(X - T * (X * T).sum(1, keepdims=True)); N = np.cross(X, T); c, s_ = math.cos(math.radians(roll)), math.sin(math.radians(roll)); X, N = X * c + N * s_, N * c - X * s_; w = np.maximum(table(width, nu), .004); a = np.radians(table(cup, nu)); a = np.where(np.abs(a) < .02, .02, a); v = np.linspace(-1, 1, nv); r = w / np.sin(np.minimum(np.abs(a), 1.5)); th = v[None] * a[:, None]; P = S[:, None] + X[:, None] * (np.sin(th) * np.sign(a)[:, None] * r[:, None])[..., None] - N[:, None] * ((1 - np.cos(th)) * r[:, None] * np.sign(a)[:, None])[..., None]
    if flute and w.max() > .12:                                                 # shallow flutes that run into the tip, with a sharper rib in the middle
        e = flute * (np.cos(v * np.pi * folds) * .5 + .9 * np.exp(-(v / .09) ** 2)) * (1 - np.abs(v) ** 6); P = P + (N * w[:, None])[:, None] * e[None, :, None] * np.clip(np.linspace(0, 1, nu) * 5, 0, 1)[:, None, None]
    return P, S, T, N, w
def petal(spine, width, cup=35., side=(1, 0, 0), nu=30, nv=15, flute=.035, folds=3, bead=True, roll=0., vein=0., deco=None, fine=True, **k):
    """petal along a 3D spine. width: half widths over the length; cup: opening angle of the cross section in degrees over the length (positive = hollow at the back of side x tangent); roll: turn about the spine, so that neighbours overlap instead of cutting"""
    P, S, T, N, w = petalgrid(spine, width, cup, side, nu, nv, flute, folds, roll); k.setdefault('taper', True)
    if np.linalg.norm(np.ptp(S, axis=0)) > 1.4 and nu < 64 and fine and not lod():
        e = nz(np.diff(P[:-2, 0], axis=0)); a = np.degrees(np.arccos(np.clip((e[1:] * e[:-1]).sum(1), -1, 1))).max()
        if a > 6: P, S, T, N, w = petalgrid(spine, width, cup, side, int(min(64, nu * min(1.9, a / 5))), nv, flute, folds, roll)
    o = sheet(P[:, ::-1], **k); o = o + veins(P[:, ::-1], vein, vein * .4) if vein else o; o = o + deco(P[:, ::-1]) if deco and not lod() else o; r = max(k.get('rim', .05), k.get('t', .08) * .62)
    if bead and w[-1] < .05: q = S[-1] - N[-1] * k.get('t', .08) * .5; o = o + horn2([q - T[-1] * r * 2.5, q, q + T[-1] * r * 2.6, q + T[-1] * r * 5.5 + N[-1] * r * .8], [r * 1.1, r * 1.45, r * .75, r * .06], k.get('rm', 'aurum'), 8)
    return o
def veins(P, r=.05, off=.02, n=9, lift=.16, reach=.84, top=.92, m='aurum', start=.05):
    """gilt inlay on the outer face of a sheet P (as given to sheet()): a midrib and curved side veins that run out before the edge"""
    nu, nv = P.shape[:2]; N = nz(np.cross(np.gradient(P, axis=0), np.gradient(P, axis=1))); Q = P + N * off; c = (nv - 1) / 2
    def at(i, j): i, j = np.clip(i, 0, nu - 1.001), np.clip(j, 0, nv - 1.001); a, b = i.astype(int), j.astype(int); e, f = (i - a)[:, None], (j - b)[:, None]; return (Q[a, b] * (1 - e) + Q[a + 1, b] * e) * (1 - f) + (Q[a, b + 1] * (1 - e) + Q[a + 1, b + 1] * e) * f
    i = np.linspace(start * nu, top * nu, 30); o = [tube(at(i, np.full(30, c)), np.linspace(r * 1.7, r * .35, 30), 6, m)]; h = np.linspace(0, 1, 16)
    for k in range(n):
        i0 = nu * (start + (top - .16 - start) * k / (n - 1))
        for d in (-1, 1): o.append(tube(at(i0 + nu * lift * h ** 1.3, c + d * c * reach * h), np.linspace(r, r * .22, 16), 5, m))
    return join(o)
# ------------------------------------------------------------------ second and third level of detail, laid on any sheet
def laid(P):
    """places on a sheet grid P (as given to sheet()): at(u, v) with u 0 foot .. 1 tip and v -1 .. 1 across gives points and outward normals; half(u) half width, L length in metres"""
    P = np.asarray(P, float); nu, nv = P.shape[:2]; N = nz(np.cross(np.gradient(P, axis=0), np.gradient(P, axis=1))); W = np.linalg.norm(np.diff(P, axis=1), axis=2).sum(1) / 2; L = np.linalg.norm(np.diff(P[:, nv // 2], axis=0), axis=1).sum()
    def at(u, v): i, j = np.clip(np.asarray(u, float) * (nu - 1), 0, nu - 1.001), np.clip((np.asarray(v, float) + 1) / 2 * (nv - 1), 0, nv - 1.001); a, b = i.astype(int), j.astype(int); e, f = (i - a)[..., None], (j - b)[..., None]; g = lambda A: (A[a, b] * (1 - e) + A[a + 1, b] * e) * (1 - f) + (A[a, b + 1] * (1 - e) + A[a + 1, b + 1] * e) * f; return g(P), nz(g(N))
    return at, (lambda u: np.interp(u, np.linspace(0, 1, nu), W)), L
def flame(n=9, bend=.16):
    """lai Thai lotus bud: a pointed ogee between two sepals that curl out at its foot, its middle at the origin"""
    s = [resample(catmull(np.c_[np.array(q, float), np.zeros(len(q))], 6), k)[:, :2] for q, k in (([(0, -.50), (.14, -.47), (.28, -.39), (.40, -.24), (.45, -.02)], 6), ([(.45, -.02), (.37, -.12), (.25, -.17)], 3), ([(.25, -.17), (.285, -.01), (.24, .16), (.13, .34), (.05, .47), (0, .60)], 8))]; r = np.r_[s[0], s[1][1:], s[2][1:]]; r[0, 0] = r[-1, 0] = 0
    return np.r_[r, r[::-1][1:-1] * [-1, 1]]
def rosette(k=8, n=5, deep=.34): a = np.linspace(0, 2 * np.pi, k * n, endpoint=False); r = .5 * (1 - deep * (1 - np.abs(np.cos(a * k / 2)) ** .7)); return np.c_[np.cos(a) * r, np.sin(a) * r]
LEAF = dict(m='glaze', tint=lin(hexc('#f4bd55')))                               # gold leaf for surfaces that look at the sky: real metal turns black there
florets = rosette                                                               # s_place has a flower of its own called rosette
def dropshape(n=14): a = np.linspace(0, 2 * np.pi, n, endpoint=False); return np.c_[np.sin(a) * .28 * (1 + .55 * np.cos(a)) , .5 - .5 * np.cos(a)][::-1]
def emboss(P, shape, where, h=.02, off=.004, m='aurum', tint=(1, 1, 1), core=None):
    """raised ornament on a sheet: `shape` (closed outline around its middle) at every (u, v, size, turn in degrees); domed, h high"""
    at, half, L = laid(P); q = np.asarray(shape, float); k = len(q); c0 = q.mean(0); R = [(.0, 1.), (.55, .80), (1., .0)]; o = []; wh = np.asarray(where, float).reshape(-1, 4)
    if m == 'aurum' and len(wh) and wh[:, 2].max() >= .22 and np.ndim(tint) == 1 and np.allclose(tint, 1): m, tint = LEAF['m'], LEAF['tint']      # larger ornaments are gold leaf: warm from every side
    if not len(wh): return Part()
    rd = np.linalg.norm(q - c0, axis=1); pk = rd[(rd >= np.roll(rd, 1) - 1e-9) & (rd >= np.roll(rd, -1) - 1e-9)]; star = len(pk) >= 3 and pk.std() < .06 * pk.mean() and (rd.max() - rd.min()) > .08 * rd.max()
    T_ = np.arange(k); T1 = (T_ + 1) % k; F_ = np.r_[np.c_[np.zeros(k, int), 1 + T_, 1 + T1, np.full(k, -1)], np.c_[1 + T_, 1 + k + T_, 1 + k + T1, 1 + T1]]; V, C = [], []
    for u, v, s, t in wh:
        a = math.radians(t); X = np.concatenate([c0[None]] + ([c0 + (q - c0) * r for r, _ in R[1:]] if star else [np.c_[q[:, 0] * .34, c0[1] + (q[:, 1] - c0[1]) * .80], q])) * s; X = np.c_[X[:, 0] * math.cos(a) - X[:, 1] * math.sin(a), X[:, 0] * math.sin(a) + X[:, 1] * math.cos(a)]; uu = u + X[:, 1] / L; p, n = at(uu, v + X[:, 0] / np.maximum(half(uu), 1e-3)); hh = np.r_[1., np.full(k, .80), np.zeros(k)] * h; V.append(p + n * (off + hh)[:, None]); C.append(np.r_[1., np.full(k, .95), np.full(k, .45)])
    n_ = 2 * k + 1
    if star: gv = (rd - rd.min()) / (np.ptp(rd) + 1e-9); V = [np.concatenate([v[:1] + (v[1 + k:1 + 2 * k].mean(0) - v[:1]) * .30, v[1:1 + k] - (v[:1] - v[1 + k:1 + 2 * k].mean(0)) * (.52 * (1 - gv))[:, None], v[1 + k:]]) for v in V]; C = [np.concatenate([c[:1] * .7, c[1:1 + k] * (.55 + .45 * gv), c[1 + k:]]) for c in C]        # flowers: petals with a groove between them round a sunken heart
    V = np.concatenate(V); f = (F_[None] + np.arange(len(wh))[:, None, None] * n_).reshape(-1, 4); f[np.tile(F_[:, 3] < 0, len(wh)), 3] = -1; i = np.where(f < 0, f[:, [2]], f); g = Part(V, f, m=mid(m)); _, nn = laid(P)[0](wh[0, 0], wh[0, 1]); g = boxuv(g); e = f[:k]; c = np.cross(V[e[:, 1]] - V[e[:, 0]], V[e[:, 2]] - V[e[:, 0]]).sum(0); g = g if c @ np.ravel(nn) > 0 else g.flip(); g = g.cp(c=np.concatenate(C)[:, None] * np.asarray(tint, float)[None])
    if star and wh[:, 2].max() >= .26: b = wh[wh[:, 2] >= .26]; p, n = at(b[:, 0], b[:, 1]); g = g + studs(p + n * (off + h * .55), n, b[:, 2] * .12, 'glaze', lin(RED if core is None else core))
    return g
def inside(P, t):
    """the inner face of a sheet of thickness t as a grid of its own, for ornament on that side"""
    N = nz(np.cross(np.gradient(P, axis=0), np.gradient(P, axis=1))); return (P - N * t)[:, ::-1]
def around(prof, shape, az, z, size, turn=0., h=.03, m='aurum', tint=(1, 1, 1), sy=1., n=96):
    """raised ornaments on a round wall. prof: (radius, z) like revolve; az: degrees from the front (-y) towards +x; z, size, turn: numbers or one per ornament"""
    q = np.asarray(prof, float); q = resample(np.c_[q[:, 0], 0 * q[:, 0], q[:, 1]], 30); a = np.linspace(np.pi, -np.pi, n + 1); P = np.stack([np.c_[np.sin(a) * r, -np.cos(a) * r * sy, np.full(n + 1, z_)] for r, _, z_ in q]); az = (np.asarray(az, float) + 180.) % 360. - 180.; k = len(az); u = np.interp(np.broadcast_to(z, (k,)), q[:, 2], np.linspace(0, 1, 30)); return emboss(P, shape, np.c_[u, -az / 180., np.broadcast_to(size, (k,)), np.broadcast_to(turn, (k,))], h, m=m, tint=tint)
def innerline(P, inset=.3, r=.014, m='aurum', u0=.03, off=.4, n=None, close=True):
    """second gold line that follows the rim inside at a fixed distance and closes in a point below the tip"""
    at, half, L = laid(P); u = np.linspace(u0, 1, 240); w = half(u); ok = w > inset; i = np.flatnonzero(ok); i1 = i.max() if len(i) else 0
    if i1 < 24: return Part()
    n = n or int(np.clip(L * 5, 14, 56)); u = np.linspace(u0, u[i1], n); v = np.clip(1 - inset / np.maximum(half(u), 1e-6), 0, 1); v[-1] = 0 if close else v[-1]; a, na = at(u, v); b, nb = at(u, -v)
    if not close: return rimtube(a + na * r * off, r, m, rn=6 if r > .016 else 4) + rimtube(b + nb * r * off, r, m, rn=6 if r > .016 else 4)
    return rimtube(np.r_[(a + na * r * off), (b + nb * r * off)[::-1][1:]], r, m, rn=6 if r > .016 else 4)
def beads(P, inset, step, r, u0=.05, u1=.97, m='aurum', tint=(1, 1, 1)):
    """row of small studs along both sides"""
    at, half, L = laid(P); u = np.linspace(u0, u1, max(3, int(L * (u1 - u0) / step))); u = u[half(u) > inset * 1.5]; u = np.r_[u, u]; v = 1 - inset / half(u); v[len(v) // 2:] *= -1; p, n = at(u, v); return studs(p, n, r, m, tint)
_ST = {}
def studs(p, n, r, m='aurum', tint=(1, 1, 1), k=8):
    """half balls at points p with normals n; r a number or one per point"""
    if not len(p): return Part()
    if (k, m) not in _ST: a = np.linspace(0, 2 * np.pi, k, endpoint=False); V = np.r_[[[0, 0, .8]], np.c_[np.cos(a) * .66, np.sin(a) * .66, np.full(k, .56)], np.c_[np.cos(a), np.sin(a), np.full(k, -.15)]]; T = np.arange(k); T1 = (T + 1) % k; _ST[(k, m)] = Part(V, np.r_[np.c_[np.zeros(k, int), 1 + T, 1 + T1, np.full(k, -1)], np.c_[1 + T, 1 + k + T, 1 + k + T1, 1 + T1]], m=mid(m), c=np.r_[np.ones((k + 1, 3)), np.full((k, 3), .5)])
    R = np.stack([frame(x) for x in np.asarray(n, float)]); return arr(_ST[(k, m)].tint(tint), R, p, np.repeat(np.broadcast_to(np.asarray(r, float), (len(p),))[:, None], 3, 1))
def tilescales(P, size=.4, u0=.0, u1=.5, col=(CORAL, BLUSH), t=.16, m='glaze', gold='aurum', edge=.022, seed=3, fade=.5, inset=.2, lift=None, tone=.10, vee=.0):
    """relief tiles like the scales of an artichoke, tips up, each row over the feet of the next; they grow smaller and thin out over the last part (fade), so that the wall above stays calm. vee: how far the middle runs ahead of the sides"""
    if lod() > 1: return Part()
    at, half, L = laid(P); g = np.random.default_rng(seed); o = []; dy = size * .58 / L; rows = max(1, int((u1 - u0) / dy)); s = np.linspace(0, 1, 6); w = np.array([.42, .52, .53, .42, .22, .015]); x = np.array([-1., -.5, 0, .5, 1.]); cx = 1 - .30 * x ** 2; V, C, E = [], [], []
    for i in range(rows, -1, -1):
        u = u0 + i * dy; W = float(half(u)) - inset
        if W < size * .3: continue
        n = max(1, int(round(2 * W / (size * .98)))); n = n + (i % 2) * (1 if n > 1 else 0); xs = (np.arange(n) - (n - 1) / 2) * size * .98
        for xx in xs:
            if abs(xx) > W + size * .05: continue
            q = (u - u0) / max(u1 - u0, 1e-6) + vee * (abs(xx) / max(W, 1e-6)) - vee * .5; f = 1 if q < 1 - fade else np.clip((1 - q) / fade, 0, 1)
            if f < .30: continue
            k = .45 + .55 * f; uu = u + (s[:, None] * size * 1.12 * k) / L; vv = (xx + x[None] * w[:, None] * size * k) / np.maximum(half(uu), 1e-3); uu = np.broadcast_to(uu, (6, 5)); p, nn = at(uu, np.clip(vv, -.985, .985)); h = (t if lift is None else lift) * size * k * (.10 + .90 * s[:, None] ** 1.1) * cx[None]; p = p + nn * h[..., None]; tn = 1 + tone * g.uniform(-1, 1); V.append(p); C.append(np.repeat((.30 + .78 * s ** .8)[:, None], 5, 1) * tn); E.append((p[:, 0], p[:, -1], k))
    if not V: return Part()
    c0, c1 = lin(col[0]), lin(col[-1]); n = len(V); V = np.stack(V); C = np.stack(C); G = grid(V[0], m); f = (G.f[None] + np.arange(n)[:, None, None] * 30).reshape(-1, 4); uv = np.tile(G.uv, (n, 1, 1)) + g.uniform(0, 2, (n, 1, 2)).repeat(len(G.f), 0); T = np.repeat(s[None, :, None], n, 0) ** 1.2; c = (c0 * (1 - T[..., None]) + c1 * T[..., None]) * C[..., None]; r = Part(V.reshape(-1, 3), f, uv, mid(m), c.reshape(-1, 3)); nn = at(np.array([.5 * (u0 + u1)]), np.array([0.]))[1][0]; i = r.f[len(G.f) // 2]; fn = np.cross(r.v[i[2]] - r.v[i[0]], r.v[i[3]] - r.v[i[1]]); r = r if fn @ at(np.array([u0 + rows * dy]), np.array([0.]))[1][0] > 0 else r.flip(); o = [r]
    if gold and lod() < 1:
        for a, b, k in E: q = np.r_[a, b[::-1][1:]]; o.append(sweep(q[1:-1] if len(q) > 9 else q, circ(edge * size * k, 3), gold, up=(.0123, .0345, 1), cap=False))
    return join(o)
def lotusband(C, h, w=None, col=(PLUM, CORAL), out=None, m='glaze', down=False, t=.35, gold='aurum', closed=True, edge=.045, two=True, r=None):
    """bua: a moulding of overlapping lotus petals round a foot. C: the line of its lower edge (k, 3); out: middle of the ring or outward normals"""
    C = np.asarray(C, float); Q = np.r_[C, C[:1]] if closed else C; L = np.r_[0, np.linalg.norm(np.diff(Q, axis=0), axis=1).cumsum()]; w = w or h * .75; n = max(3, int(round(L[-1] / w))); o = []; mm = C.mean(0) if out is None or np.ndim(out) == 1 and len(np.shape(out)) == 1 and out is not None and len(out) == 3 and out is not C else None; mm = np.asarray(out, float) if out is not None and np.ndim(out) == 1 else mm; at = lambda x: np.stack([np.interp(x % L[-1] if closed else np.clip(x, 0, L[-1]), L, Q[:, i]) for i in range(3)], -1); s = np.linspace(0, 1, 6); wd = np.array([.44, .52, .53, .43, .22, .01]); x = np.array([-1., -.5, 0, .5, 1.])
    for lay in ((1, .5, .0), (0, 0, .30)) if two else ((0, 0, .15),):
        k, ph, d = lay; V, S_, E = [], [], []; hh = h * (1. if k else .80)
        for i in range(n):
            c = L[-1] * (i + ph) / n; X = at(c + x[None] * wd[:, None] * w); e = nz(at(c + w * .3) - at(c - w * .3)); nrm = np.cross(e, [0, 0, 1.]); nrm = nz(nrm); nrm = nrm if mm is None or nrm @ ((at(c) - mm) * [1, 1, 0]) > 0 else -nrm; b = t * h * (.55 * np.sin(np.pi * s ** .8)[:, None] * (1 - .55 * x[None] ** 2) + .75 * s[:, None] ** 3 + d); p = X + nrm * b[..., None]; p[..., 2] += hh * (s if not down else 1 - s)[:, None] + (0 if not down else h - hh); V.append(p); E.append(np.r_[p[:, 0], p[::-1, -1][1:]]); S_.append(nrm)
        c0, c1 = lin(col[0]), lin(col[-1]); G = grid(V[0], m); g = Part(np.concatenate([v.reshape(-1, 3) for v in V]), (G.f[None] + np.arange(n)[:, None, None] * 30).reshape(-1, 4), np.tile(G.uv, (n, 1, 1)), mid(m), np.tile(np.repeat(c0 * (1 - s[:, None]) + c1 * s[:, None], 5, 0) * (.62 if k else 1.), (n, 1))); fn = normals(Part(V[0].reshape(-1, 3), G.f, G.uv, mid(m))).mean(0); g = g if fn @ S_[0] > 0 else g.flip(); o.append(g)
        if gold and not lod(): o += [sweep(q, circ(edge * h, 5), gold, up=(.0123, .0345, 1), cap=False) for q in E]
    return join(o)
def kintsugi(P, seed=0, n=3, reach=.42, r=.06, m='aurum', top=.995):
    """gold in the breaks: from the broken lip (u = 1) jagged seams run down, fork and die away"""
    at, half, L = laid(P); g = np.random.default_rng(seed); o = []
    def run(u, v, ln, r0, dep, tilt):
        k = max(4, int(ln * L / .55)); du = ln / k; U_, V_ = [u], [v]
        for i in range(k): tilt = .55 * tilt + g.uniform(-1.15, 1.15); U_.append(U_[-1] - du * g.uniform(.6, 1.3)); V_.append(np.clip(V_[-1] + tilt * du * L / max(float(half(U_[-1])), .3) * .75, -.88, .88))
        U_, V_ = np.array(U_), np.array(V_); f = np.linspace(0, len(U_) - 1, (len(U_) - 1) * 3 + 1); p, nn = at(np.interp(f, np.arange(len(U_)), U_), np.interp(f, np.arange(len(U_)), V_)); o.append(tube(p + nn * r0 * .25, np.linspace(r0, r0 * .12, len(p)), 6, m))
        if dep:
            for q in (int(k * .3), int(k * .62)): run(U_[q], V_[q], ln * g.uniform(.30, .48), r0 * (1 - q / k) * .75, dep - 1, float(g.choice((-2.2, 2.2))))
    for i in range(n): run(top, -.62 + 1.24 * (i + .5) / n + g.uniform(-.12, .12), reach * g.uniform(.6, 1.), r * g.uniform(.8, 1.15), 1, g.uniform(-.6, .6))
    return join(o)
def runner(steps, w, col=(LACQ, LACQ), off=.012, m='brocadesilk', edge=.022):
    """cloth laid down a stair; steps: (y, z) of the profile from the lowest point upwards"""
    q = np.asarray(steps, float); x = np.linspace(-w, w, 7); P = np.stack([np.c_[np.full(len(q), a), q[:, 0], q[:, 1] + 0 * a] for a in x], 1); t = np.gradient(q, axis=0); nn = nz(np.c_[-t[:, 1], t[:, 0]]); nn = nn * np.sign(nn[:, 1:] + 1e-9); P[:, :, 1:] += nn[:, None] * off; g = grid(P, m); g = g if normals(g)[:, 2].sum() > 0 else g.flip(); return paint(g, *col) + join([sweep(P[:, j] + [0, 0, 0], circ(edge, 6), 'aurum') for j in (0, -1)])
def rehang(p, log=None, reach=4., trim=True):
    """gold cords (thin, upright, by themselves) go on up to the first thing above them, so that no lantern hangs in the air"""
    gi = [i for i, n in enumerate(MATS) if n == 'aurum']; f = np.where(p.f < 0, p.f[:, :1], p.f); fi = np.flatnonzero(np.isin(p.m, gi))
    if not len(fi): return p
    F = f[fi]; L = np.arange(len(p.v)); soft = np.isin(p.m, [i for i, n in enumerate(MATS) if n in ('lumen', 'silk')])
    while True:
        L2 = L.copy(); np.minimum.at(L2, F.ravel(), np.repeat(L[F].min(1), 4)); L2 = L2[L2]
        if (L2 == L).all(): break
        L = L2
    lab = L[F[:, 0]]; ids, k = np.unique(lab, return_inverse=True); Z = p.v[F]; lo = np.full((len(ids), 3), 9e9); hi = -lo; np.minimum.at(lo, k, Z.min(1)); np.maximum.at(hi, k, Z.max(1)); e = hi - lo; C = np.flatnonzero((e[:, 2] > .45) & (e[:, 2] < 7) & (e[:, :2].max(1) < .10) & (e[:, 2] > 9 * e[:, :2].max(1)))
    if not len(C): return p
    v = p.v.copy(); q = p.v[f]; bl, bh = q.min(1), q.max(1)
    for c in C:
        x, y = (lo[c, :2] + hi[c, :2]) / 2; top = hi[c, 2]; mid = (lo[c, 2] + top) / 2; own = np.zeros(len(f), bool); own[fi[k == c]] = True
        j = np.flatnonzero((bl[:, 0] <= x) & (bh[:, 0] >= x) & (bl[:, 1] <= y) & (bh[:, 1] >= y) & (bh[:, 2] > mid) & ~own); H = []; W_ = []
        for t in ((0, 1, 2), (0, 2, 3)):
            a, b, d = (q[j][:, i] for i in t); D = (b[:, 0] - a[:, 0]) * (d[:, 1] - a[:, 1]) - (d[:, 0] - a[:, 0]) * (b[:, 1] - a[:, 1]); ok = np.abs(D) > 1e-9; D = np.where(ok, D, 1); u = ((x - a[:, 0]) * (d[:, 1] - a[:, 1]) - (d[:, 0] - a[:, 0]) * (y - a[:, 1])) / D; w = ((b[:, 0] - a[:, 0]) * (y - a[:, 1]) - (x - a[:, 0]) * (b[:, 1] - a[:, 1])) / D; h = a[:, 2] + u * (b[:, 2] - a[:, 2]) + w * (d[:, 2] - a[:, 2]); ok = ok & (u >= -1e-6) & (w >= -1e-6) & (u + w <= 1 + 1e-6) & (h > mid); H += list(h[ok]); W_ += list(soft[j][ok])
        d_ = min(H) - top if H else 0.; do = H and (.03 < d_ < reach or (trim and d_ < -.03 and W_[int(np.argmin(H))]))      # too short, or through the cloth
        if log is not None and (do or not H): log.append((float(round(x, 2)), float(round(y, 2)), float(round(top, 2)), float(round(d_, 2)) if H else None))
        if do: i = np.unique(F[k == c]); i = i[p.v[i, 2] > top - .05 * e[c, 2]]; v[i, 2] += min(H) - top + .02
    return p.cp(v=v)
def awn(spine, width, cup=35., side=(1, 0, 0), **k):
    """petal used as a roof or awning: the outside (out_) looks up, the edges hang down, whatever the sign of cup; paths run towards the front"""
    return petal(spine, width, abs(cup) if np.ndim(cup) == 0 else np.abs(cup), side=tuple(-np.asarray(side, float)), **k)
def ring_of(p, n, off=0.): return join([p.rot('z', off + i * 360. / n) for i in range(n)])
def thin(q, rows=24):
    """a smooth profile without the points that a straight line would hit anyway; never fewer than about `rows` for the whole height"""
    L = np.r_[0, np.linalg.norm(np.diff(q, axis=0), axis=1).cumsum()]; tol = max(.0006, np.abs(q[:, 0]).max() * .0011); gap = L[-1] / rows; keep = [0]; st_ = [(0, len(q) - 1)]; out = {0, len(q) - 1}
    while st_:
        a, b = st_.pop()
        if b - a < 2: continue
        d = q[b] - q[a]; l = np.hypot(*d); m = np.arange(a + 1, b); e = np.abs(d[0] * (q[m, 1] - q[a, 1]) - d[1] * (q[m, 0] - q[a, 0])) / l if l > 1e-9 else np.hypot(*(q[m] - q[a]).T)
        if e.max() > tol: i = int(m[e.argmax()])
        elif L[b] - L[a] > gap: i = int(np.clip(np.searchsorted(L, (L[a] + L[b]) / 2), a + 1, b - 1))
        else: continue
        out.add(i); st_ += [(a, i), (i, b)]
    return q[sorted(out)]
def revolve(prof, n=64, lobes=0, depth=0., twist=0., m='glaze', r=0., pw=1., cap=True):
    """turned body with optional flutes that twist on the way up. prof (r, z) from bottom to top; depth relative"""
    q = thin(catmull(np.c_[np.asarray(prof, float), np.zeros(len(prof))], 8)[:, :2], 40 if lobes and twist else 24) if r == 0. else fillet(prof, r, 3); a = np.linspace(0, 2 * np.pi, n, endpoint=False); L = np.linspace(0, 1, len(q)); f = 1 + depth * (np.abs(np.cos((a[None] + twist * L[:, None]) * lobes / 2)) ** pw - .5) if lobes else np.ones((len(q), n)); R = np.maximum(q[:, 0], .001)[:, None] * f; P = np.stack([R * np.cos(a), R * np.sin(a), np.broadcast_to(q[:, 1:], R.shape)], -1); g = grid(P, m, wv=True); g = g if (normals(g)[:, :2] * g.v[:, :2]).sum() > 0 else g.flip()
    if cap: g = g + ngon(P[0], m, True) + ngon(P[-1], m, False)
    return g
def hoop(r, z, t, m='aurum', n=64, sy=1.): a = np.linspace(0, 2 * np.pi, n, endpoint=False); return sweep(np.c_[np.cos(a) * r, np.sin(a) * r * sy, np.full(n, z)], circ(t, 8), m, closed=True)
def pod(r, h, ribs=12, col=(LIGHT, CREAM), pinch=.42, rib=.022, belly=.52, cap=True, tassel=False, m='lumen', shape=None, n=None):
    """khom: glowing paper body between gold ribs, standing on z=0"""
    t = np.linspace(0, 1, 17); R = r * (pinch + (1 - pinch) * np.sin(np.pi * np.clip(t, 0, 1) ** (math.log(.5) / math.log(belly))) ** .8) if shape is None else r * table(shape, 17); n = n or ribs * 4; a = np.linspace(0, 2 * np.pi, n, endpoint=False); f = 1 - .055 * np.abs(np.sin(a * ribs / 2)) ** 1.2; P = np.stack([R[:, None] * f * np.cos(a), R[:, None] * f * np.sin(a), np.broadcast_to((t * h)[:, None], (17, n))], -1); g = grid(P, m, wv=True); g = g if (normals(g)[:, :2] * g.v[:, :2]).sum() > 0 else g.flip(); o = [paint(g, col[0], col[-1], col[0])]
    q = np.c_[R * 1.012, 0 * R, t * h]; o.append(ring_of(sweep(q, circ(rib, 6), 'aurum', up=(0, 1, 0)), ribs)); o += [hoop(R[0] * 1.02, 0, rib * 1.7, n=n), hoop(R[-1] * 1.02, h, rib * 1.7, n=n)]
    if cap: o += [revolve([(R[-1] * 1.05, h), (R[-1] * .72, h + r * .12), (r * .10, h + r * .20), (r * .05, h + r * .42), (.004, h + r * .60)], 24, m='aurum'), revolve([(.02, -r * .18), (r * .20, -r * .12), (R[0] * 1.0, .0)], 24, m='aurum')]
    if tassel: o.append(tassel_(r * .16, h * .7).mv(0, 0, -r * .16))
    return join(o)
def tassel_old(r, L, col=CORAL):
    """hanging tung ribbon bundle"""
    o = [revolve([(.004, 0), (r * .6, -r * .3), (r * .5, -r * 1.0), (r * .85, -r * 1.2)][::-1], 14, m='aurum')]
    for i in range(6): a = i * 60; o.append(paint(sheet(np.stack([np.c_[np.full(7, x) * (1 + .3 * np.linspace(0, 1, 7)), np.full(7, r * .5) + .25 * r * np.sin(np.linspace(0, 5, 7) + i), -np.linspace(r, L, 7)] for x in np.linspace(-r * .3, r * .3, 3)], 1), .006, m='silk', rim=0.004, edges='u1', rn=4), BLUSH, col).rot('z', a))
    return join(o)
_K = {}
def khom(r, h, col=GLOWC, tails=5, L=None, cut=True, rib=None, top=True):
    """eight-sided khom of Lanna: folded sa paper on a bamboo frame, gold paper-cut corners, paper tails. Stands on z=0, tails hang below"""
    rib = rib or max(.005, r * .030); a8 = np.radians(np.arange(8) * 45 + 22.5); lv = [(.50, 0), (1., .27), (1., .73), (.50, 1.)]; V = np.array([[(q * r * math.cos(a), q * r * math.sin(a), z * h) for a in a8] for q, z in lv]); o = []; g = []
    for i in range(3):                                                          # flat facets, each split for the glow
        for j in range(8):
            A, B, C, D_ = V[i, j], V[i, (j + 1) % 8], V[i + 1, (j + 1) % 8], V[i + 1, j]; u = np.linspace(0, 1, 4)[:, None, None]; w = np.linspace(0, 1, 4)[None, :, None]; P = (A * (1 - w) + B * w) * (1 - u) + (D_ * (1 - w) + C * w) * u; q = grid(P, 'lumen'); c_ = P.mean((0, 1)) - [0, 0, h / 2]; g.append(q if (normals(q) @ c_).sum() > 0 else q.flip())
    g = join(g); z = np.clip(g.v[:, 2] / h, 0, 1); o.append(paint(g, *col, by=z)); E = [(V[i, j], V[i, (j + 1) % 8]) for i in range(4) for j in range(8)] + [(V[i, j], V[i + 1, j]) for i in range(3) for j in range(8)]; o += [tube([A, B], rib, 5, 'aurum') for A, B in E]
    if cut and r > .08:                                                         # paper-cut corners: a gold leaf in every corner of the belt
        s_ = r * .30
        for j in range(8):
            for i, dz in ((1, 1), (2, -1)): d = V[i, j] / np.linalg.norm(V[i, j][:2]) * [1, 1, 0]; t = np.array([-d[1], d[0], 0]); p0 = V[i, j] + d * rib * .8; pts = np.array([p0, p0 + t * s_ * .55 + [0, 0, dz * s_ * .10], p0 + t * s_ * .22 + [0, 0, dz * s_ * .34], p0 + [0, 0, dz * s_], p0 - t * s_ * .22 + [0, 0, dz * s_ * .34], p0 - t * s_ * .55 + [0, 0, dz * s_ * .10]]); q = ngon(pts, 'aurum'); q = q if (normals(q) @ d).sum() > 0 else q.flip(); o.append(q)
    if top: o += [loft([(r * .52, h), (r * .30, h + r * .10), (r * .06, h + r * .16), (r * .035, h + r * .46)], 'oct', b=.0, m='aurum', r=0), hoop(r * .07, h + r * .50, r * .018, n=14).rot('x', 90) if False else Part()]
    if tails: o.append(tails_(r, L or h * 1.0, tails))
    return join(o)
def tails_(r, L, n=5):
    """cut paper tails under a khom, the middle one longest"""
    o = []; w = r * .20
    for i in range(n):
        x = (i - (n - 1) / 2) * r * .30; l = L * (1 - .16 * abs(i - (n - 1) / 2)); z = np.linspace(0, -l, 9); y = r * .05 * np.sin(z / max(l, .01) * 7 + i * 1.7) * np.linspace(0, 1, 9); P = np.stack([np.c_[np.full(9, x) + k * w * .5, y, z] for k in (-1, 0, 1)], 1); P[-1, 1, 2] += w * .6; g = grid(P, 'silk'); c = [(CREAM, BLUSH), (CORAL, BLUSH), (CREAM, GOLD)][i % 3]; g = paint(g, c[1], c[0]); o += [g, g.flip().mv(0, .002, 0)]
    return join(o)
def lantern(r, h, ribs=8, col=None, pinch=.5, rib=None, belly=.5, cap=True, tassel=False, m='lumen', shape=None, n=None):
    """hanging lamp of the family (a khom); own tails come with tassel_()"""
    key = (round(r, 4), round(h, 4), cap); 
    if key not in _K: _K[key] = khom(r, h, tails=0, top=cap, rib=rib)
    return _K[key]
def tassel_(r, L, col=None): return tails_(r * 4.2, L, 5)
def tung(L=3.2, w=.34, col=(CORAL, CREAM), m='silk', seed=0):
    """festive woven tung flag (tung chai: cream with saffron, blush and celadon bands; never plain red, that is for deaths on the road) hanging from z=0: bamboo sticks every 45 cm, stripes, cut tail"""
    n = max(5, int(L / .09)); z = -np.linspace(0, L, n); y = .05 * np.sin(z * 2.1 + seed) * np.linspace(0, 1, n); u = np.linspace(-.5, .5, 7); P = np.stack([np.c_[np.full(n, x * w), y, z] for x in u], 1); P[-1, :, 2] += np.abs(u) * -w * .8 + w * .4; g = grid(P, m); t = np.repeat(-z / L, 7); v_ = np.repeat(-z, 7) / .45; st_ = v_ % 1; bands = [col[0]] + [c for c in (SAFF, BLUSH, CELADON) if not np.allclose(c, col[0])] if not np.allclose(col[0], CREAM) else [SAFF, BLUSH, CELADON]; bands = [SAFF if np.allclose(c, LACQ) or np.allclose(c, RED) else hexc('#f2a28c') if np.allclose(c, CORAL) else c for c in bands]; b = np.array([lin(c) for c in bands])[(v_.astype(int) % len(bands))]; mix_ = ((st_ > .22) & (st_ < .46)) | ((st_ > .56) & (st_ < .66)); c = np.where(mix_[:, None], b, lin(CREAM)); g = g.cp(c=c); o = [g, g.flip().mv(0, .004, 0)]
    for k in np.arange(0, L, .45): yy = np.interp(k, -z, y); o.append(tube([(-w * .56, yy, -k), (w * .56, yy, -k)], .011, 6, 'aurum')); o += [revolve([(.001, -.03), (.016, 0), (.001, .03)], 8, m='aurum').mv(s * w * .60, yy, -k) for s in (-1, 1)]
    return join(o)
def tungpole(h=5.2, L=3.4, col=(CORAL, CREAM), seed=0, lean=.9):
    """bamboo pole bent like a fishing rod with a tung at its tip; foot at the origin, leans to -y"""
    P = [(0, 0, 0), (0, .02, h * .45), (0, -.12 * lean, h * .82), (0, -.55 * lean, h), (0, -.95 * lean, h * .97)]; return swell(P, [.045, .040, .030, .018, .009], (PLUM, CORAL), n=34, k=10) + tung(L, .34, col, seed=seed).mv(0, -.95 * lean, h * .97)
SPIRE = [True]
def umbrella(r, h, ribs=16, col=(CORAL, BLUSH), under=(CREAM, BLUSH), sag=.10, scallop=.10, t=.05, rim=.035, stem=True, bend=1.0, finial=1., z0=0., lip=.0, m='silk', nr=14, rib=True, mi=None, stretch=0, ribm='aurum', ribc=(1, 1, 1), keel=0.):
    """Bo Sang umbrella as a roof: apex at z=0+h, rim at z=0. Panels sag between the ribs, the rim is scalloped. keel > 0, for a very large roof seen from below: the ribs are upright blades that start inside the paper and reach `keel` metres below its lowest fold, from the hub to the rim; the struts end under them"""
    n = ribs * (4 if r < 1 else 6 if r < 5 else 10 if r < 9 else 16); a = np.linspace(0, 2 * np.pi, n, endpoint=False); s = np.linspace(.03, 1, nr); c = np.abs(np.cos(a * ribs / 2)); z = h * (1 - s ** (1.25 * bend)); z = z + lip * r * np.clip((s - .72) / .28, 0, 1) ** 2; dip = sag * r * (np.sin(s * np.pi * .5) ** 2)[:, None] * (1 - c) ** 1.0 * .5; R = r * s[:, None] * (1 - scallop * (s[:, None] ** 4) * (1 - c) ** 1.2); P = np.stack([R * np.cos(a), R * np.sin(a), z[:, None] - dip], -1); o = [sheet(P, t, col, under, m=m, mi=mi, rim=rim, closed=True, edges='u1')]
    if r >= 3.5 and not lod():                                                  # large ones are painted like the umbrellas of Bo Sang: a flower in every panel between two gold lines
        w = 2 * np.pi * r * .80 / ribs; o += [rimtube(P[int(round((q - .03) / .97 * (nr - 1)))] + [0, 0, rim * .1], rim * k, 'aurum', closed=True) for q, k in ((.70, .28), (.90, .36))]; Pc = np.concatenate([P, P[:, :1]], 1); o.append(emboss(Pc, rosette(8, 3) if w > .5 else rosette(6, 2), [((.80 - .03) / .97, (2 * i + 1) / ribs - 1, min(w * .62, r * .15), 0) for i in range(ribs)], r * .008, **LEAF))
    if rib and keel:
        lowest = lambda q: np.interp(q, s, z) - t * 1.15 - sag * r * np.sin(q * np.pi * .5) ** 2 * .5; q = np.r_[.045, s[s > .06]]; q[-1] = 1 - rim * .6 / r; top = np.interp(q, s, z) - t * .45; bot = np.minimum(top - .05, lowest(q) - keel); bot = top + (bot - top) * (1 - .62 * sstep(.90, 1., q)); w = max(.03, t * .62) * (1 - .35 * q); X = r * q
        g = grid(np.stack([np.c_[X, w * a_, top * (1 - b_) + bot * b_] for a_, b_ in ((-1, 0), (-1, .80), (-.62, 1.), (.62, 1.), (1, .80), (1, 0))], 1), ribm); g = g if (normals(g)[:, 1] * g.v[:, 1]).sum() > 0 else g.flip(); e = ngon(g.v[-6:], ribm); g = g + (e if normals(e)[:, 0].sum() > 0 else e.flip()); o.append(ring_of(g, ribs).tint(ribc)); qe = .46; ze = float(np.interp(qe, q, bot)); u_ = np.linspace(0, 1, 9); st_ = np.c_[r * (.045 + (qe - .045) * u_), 0 * u_, h * .55 + (ze - h * .55) * u_]
        o += [ring_of(tube(st_, stretch, 8, ribm).tint(ribc), ribs), ring_of(ball(stretch * 1.7, 8, 5, 'aurum').mv(r * qe, 0, ze), ribs), revolve([(r * .05, h * .50), (r * .065, h * .55), (r * .05, h * .62)], 18, m='aurum')] if stretch else []; q = np.c_[r * s, 0 * s, z + t * .15]; o.append(ring_of(sweep(q, circ(t * .32, 6), 'aurum', up=(0, 0, 1)), ribs))
    elif rib:
        L = np.c_[r * s, 0 * s, z - t * 1.6]; o.append(ring_of(sweep(L, rect(max(.012, t * .9), max(.018, t * 1.3), .004) if r >= 1 else circ(max(.010, t * .6), 4), ribm, up=(0, 0, 1)).tint(ribc), ribs)); o += [ring_of(tube([(r * .045, 0, h * .55), (r * .55, 0, np.interp(.55, s, z) - t * 1.6)], stretch, 6, ribm).tint(ribc), ribs), revolve([(r * .05, h * .50), (r * .065, h * .55), (r * .05, h * .62)], 18, m='aurum')] if stretch else []; q = np.c_[r * s, 0 * s, z + t * .15]; o.append(ring_of(sweep(q, circ(t * .32, 6 if r >= 1 else 4), 'aurum', up=(0, 0, 1)), ribs))
    f = r * .09 * finial
    if not SPIRE[0]: o.append(paint(revolve([(f * 1.5, h - f * .5), (f * 1.2, h + f * .1), (f * .65, h + f * .45), (f * 1.25, h + f * 1.0), (f * 1.35, h + f * 1.6), (f * .85, h + f * 2.3), (.004, h + f * 2.8)], 28, 7, .05, .3, 'aurum'), IVORY, IVORY)); return join(o)     # a short lotus bud; the tall needle belongs to temples and kings
    o.append(revolve([(f * 1.6, h - f * .5), (f * 1.3, h + f * .1), (f * .6, h + f * .5), (f * .95, h + f * 1.3), (f * .35, h + f * 2.1), (f * .5, h + f * 2.6), (f * .12, h + f * 4.), (.004, h + f * 6)], 24, m='aurum')); return join(o)
def ribbon(path, w, t=.05, col=(CORAL, BLUSH), in_=None, up=(0, 0, 1), rim=.03, m='glaze', cap=True, n=None, twist=None):
    """flat band along a path; w half width (list allowed)"""
    P = spline(path, n or max(24, len(path) * 10)); k = len(P); T = nz(np.gradient(P, axis=0)); U = np.broadcast_to(np.asarray(up, float), P.shape); U = rmf(P, up)[1] if (np.abs(T @ nz(np.asarray(up, float))) > .95).any() else U; X = nz(np.cross(T, U)); 
    if twist is not None: a = np.radians(table(twist, k))[:, None]; Y = np.cross(X, T); X = X * np.cos(a) + Y * np.sin(a)
    W = table(w, k)[:, None, None]; v = np.linspace(-1, 1, 5)[None, :, None]; return sheet((P[:, None] + X[:, None] * W * v)[:, ::-1], t, col, in_ or col, m=m, rim=rim)
def swell(path, rad, col=(TEAL, CELADON), n=60, k=20, m='glaze', flat_=1., up=(0, 0, 1), ribs=0, by=None, belly=None, raw=False):
    """soft body along a path with changing thickness (naga, trunk, handle); ends are rounded. belly: colour of the underside; raw: the path is already the finished curve of n points"""
    P = np.asarray(path, float) if raw else spline(path, n); r = table(rad, n); a = np.linspace(0, 2 * np.pi, k, endpoint=False); e = np.minimum(np.arange(n), np.arange(n)[::-1]); r = np.where(e == 0, r * .55, np.where(e == 1, r * .93, r)); T, B, S = rmf(P, up); f = 1 - .10 * np.abs(np.sin(a * ribs / 2)) if ribs else np.ones(k); Q = P[:, None] + S[:, None] * (np.cos(a) * f)[None, :, None] * r[:, None, None] + B[:, None] * (np.sin(a) * f)[None, :, None] * (r * flat_)[:, None, None]; L = np.r_[0, np.linalg.norm(np.diff(P, axis=0), axis=1).cumsum()]; uv = np.stack(np.meshgrid(L, np.arange(k + 1) / k * 2 * np.pi * r.mean(), indexing='ij'), -1); g = grid(Q, m, uv, wv=True); fl = ((normals(g).reshape(n, k, 3) * (Q - P[:, None])).sum() < 0); g = g.flip() if fl else g; g = paint(g, *col, by=np.repeat(np.linspace(0, 1, n), k))
    if belly is not None: w = np.repeat(sstep(.35, .75, -np.sin(a))[None], n, 0).ravel()[:, None]; g = g.cp(c=g.c * (1 - w) + lin(belly) * w)
    for i, s_ in ((0, -1), (-1, 1)): c = ngon(Q[i], m); c = c if (normals(c) @ (T[i] * s_)).sum() > 0 else c.flip(); g = g + paint(c, col[0 if i == 0 else -1], col[0 if i == 0 else -1])
    return g
def podfoot(rx, ry=None, reach=3.6, col=(DEEP, TEAL, CELADON), z=.03):
    """the green cup and stem from which a pod house grows out of any slope: closed below, foot `reach` metres under the origin. rx, ry: half size of the deck above"""
    k = reach / 3.6; q = [(.44, -3.6), (.37, -3.38), (.32, -3.0), (.35, -2.55), (.50, -1.95), (.73, -1.30), (.91, -.66), (.975, -.22), (.93, 0)]; p = revolve([(a * rx, b * k + (z if i == len(q) - 1 else 0)) for i, (a, b) in enumerate(q)], 48, 12, .055, 0, 'scaleglaze'); p = paint(p, *col).sc(1, (ry or rx) / rx, 1); a = np.linspace(0, 2 * np.pi, 48, endpoint=False); f = .982 * (1 + .055 * (np.abs(np.cos(a * 6)) - .5)); return p + sweep(np.c_[np.cos(a) * rx * f, np.sin(a) * (ry or rx) * f, np.full(48, -.20 * k)], circ(.026, 4), 'aurum', closed=True)      # the ring follows the lobes, else they swallow it in every bulge
FOOT = [0]
def foot(kind, r, h, col, sy):
    """what a thing stands on: 1 lotus leaves, 2 a draped cloth, 3 a ring of river stones, 4 a plain worn stone. Top at z = h, about r wide"""
    n = max(40, int(r * 40) if r < 3 else 144, 12 * int(9 * r ** .5) if kind == 2 else 0); a = np.linspace(0, 2 * np.pi, n, endpoint=False); ring = lambda q, m, f=None: (lambda P: (lambda g: g if (normals(g)[:, :2] * g.v[:, :2]).sum() + normals(g)[:, 2].sum() > 0 else g.flip())(grid(P, m, wv=True)))(np.stack([np.c_[np.cos(a) * r * k * (1 if f is None else f(a, i)), np.sin(a) * r * k * sy * (1 if f is None else f(a, i)), np.full(n, z)] for i, (k, z) in enumerate(q)])); top = lambda k, m='glaze', f=1.: paint(ngon(np.c_[np.cos(a) * r * k * f, np.sin(a) * r * k * sy * f, np.full(n, h)], m), col[-1], col[-1])
    if kind == 4: return join([paint(ring(((.985, 0), (1.0, h * .30), (.995, h * .72), (.975, h * .94), (.95, h)), 'rawclay'), *col), top(.95, 'rawclay')])
    if kind == 2:
        k = max(9, int(9 * r ** .5)) if r < 6 else 17; f = lambda b, i: 1 + (0, .012, .030, .046)[i] * (np.sin(b * k + .9 * np.sin(b * 3)) + .24 * np.cos(2 * (b * k + .9 * np.sin(b * 3)))); q = ((.93, h), (.99, h * .86), (1.02, h * .40), (1.07, .012)); g = ring(q, 'silk', f); e = np.c_[np.cos(a) * r * 1.07 * f(a, 3), np.sin(a) * r * 1.07 * sy * f(a, 3), np.full(n, .014)]; return join([paint(g, col[-1], col[0], by=np.repeat([0, .2, .7, 1.], n)), top(.93, 'silk'), sweep(e, circ(max(.006, h * .07), 6), 'aurum', closed=True)])
    if kind == 3:                                                               # river stones laid round a worn slab
        o = [paint(ring(((.93, 0), (.95, h * .5), (.93, h * .9), (.90, h)), 'rawclay'), *col), top(.90, 'rawclay')]; g_ = np.random.default_rng(int(r * 1000) + 7); m = int(np.clip(2 * np.pi * r / (max(h * 1.5, r * .20)), 10, 44)); w = 2 * np.pi * r / m * .60
        for i in range(m): b = 2 * np.pi * (i + .3 * g_.uniform(-1, 1)) / m; q = g_.uniform(.80, 1.22); c = np.array(col[0]) * (1 - (i % 3) * .3) + np.array(col[-1]) * (i % 3) * .3; o.append(paint(ball(1., 10, 7, 'rawclay').sc(w * q, w * q * .82, h * .62 * q).rot('z', math.degrees(b) + 90 + 20 * g_.uniform(-1, 1)), c, c * .5 + np.array(col[-1]) * .5).mv(math.cos(b) * r * .99, math.sin(b) * r * .99 * sy, h * .34))
        return join(o)
    m = int(np.clip(round(r * 3.2), 9, 26)); w = np.pi * r * max(1, sy) / m * 1.16; o = [paint(ring(((.90, 0), (.94, h * .55), (.93, h * .9), (.90, h)), 'glaze'), *col), top(.90)]; t = float(np.clip(h * .16, .008, .07))
    for i in range(m): b = 360. * i / m; q = petal([(0, -r * .86, h * .80), (0, -r * .97, h * .92), (0, -r * 1.06, h * .55), (0, -r * 1.18, t * .9)], [w * .62, w, w * .80, .004], -14, side=(-1, 0, 0), nu=14 if r > .8 else 9, nv=9 if r > .8 else 7, t=t, out_=(col[0], col[-1]), in_=(col[0], col[0]), rim=t * .5, bead=False, rn=5 if r < .8 else None).rot('z', b); o.append(q.cp(v=q.v * [1, sy, 1]))
    return join(o)
def lobeline(r, z, lobes, depth=.12, n=None, sy=1.): n = n or lobes * 14; a = np.linspace(0, 2 * np.pi, n, endpoint=False); f = r * (1 - depth * (1 - np.abs(np.cos(a * lobes / 2)) ** .7)); return np.c_[np.cos(a) * f, np.sin(a) * f * sy, np.full(n, z)]
def scalloped(r, z0, z1, lobes, depth=.12, col=(PLUM, CORAL), n=None, m=None, lip=.06, gold=True, sy=1.):
    """flower-shaped terrace slab with a soft edge; what lies on the ground is raw clay, the tiers above are glazed"""
    m = m or ('rawclay' if z0 == 0 and r > .8 and r != 1 else 'glaze')
    if z0 == 0 and FOOT[0]:
        k, FOOT[0] = FOOT[0], 0
        if r != 1 and z1 > .02: return foot(k, r, z1, col, sy)
    n = n or lobes * (14 if r > .6 else 10); a = np.linspace(0, 2 * np.pi, n, endpoint=False); f = 1 - depth * (1 - np.abs(np.cos(a * lobes / 2)) ** .7); h = z1 - z0; pr = np.array([(.985, 0), (1.0, .18), (1.0, .70), (.992, .92), (.975, 1.0)]); P = np.stack([np.stack([np.cos(a) * r * f * (p - lip * 0), np.sin(a) * r * f * p * sy, np.full(n, z0 + h * q)], 1) for p, q in pr]); g = grid(P, m, wv=True); g = g if (normals(g)[:, :2] * g.v[:, :2]).sum() > 0 else g.flip(); o = [paint(g, *col), paint(ngon(P[-1], m), col[-1], col[-1]), paint(ngon(P[0], m, True), col[0], col[0])]
    if gold: o.append(sweep(P[3] * [1.002, 1.002, 1] + [0, 0, 0], circ(max(.02, h * .05), 6), 'aurum', closed=True))
    return join(o)
def inlay(r, z, n, size=.5, col=(CREAM, GOLD), sy=1., h=.010, m='glaze', skip=()):
    """ornament let into a terrace near its edge, flat enough to walk on: flowers and leaf points by turns between two fine gold lines, evenly spaced also on an oval. skip: (from, to) in degrees from the front (-y) towards +x that stay free"""
    if lod(): return Part()
    a = np.linspace(0, 2 * np.pi, 721); E = np.c_[np.sin(a) * r, -np.cos(a) * r * sy]; L = np.r_[0, np.linalg.norm(np.diff(E, axis=0), axis=1).cumsum()]; at = np.interp((np.arange(n * 2) + .5) / (n * 2) * L[-1], L, a); fl = grid(np.stack([np.c_[[-1, 0, 1], np.full(3, y), np.zeros(3)] for y in (-1., 0, 1.)]), m).v.reshape(3, 3, 3); fl = fl if np.cross(fl[1, 0] - fl[0, 0], fl[0, 1] - fl[0, 0])[2] > 0 else fl[:, ::-1]
    A = emboss(fl, florets(8, 4), [(.5, 0, size, 0)], h, m=m, tint=lin(col[0]), core=col[1]); B = emboss(fl, flame(), [(.5, 0, size * .95, 0)], h, m=m, tint=lin(col[1])); o = []
    for i, q in enumerate(at):
        d = math.degrees(q)
        if any(lo <= (d - 360 if d > 180 else d) <= hi for lo, hi in skip): continue
        nr = math.degrees(math.atan2(math.sin(q) * sy, math.cos(q))); o.append((A if i % 2 else B).rot('z', nr + (0 if i % 2 else 180)).mv(math.sin(q) * r, -math.cos(q) * r * sy, z))
    k = max(96, int(L[-1] / .35)); s_ = np.interp(np.linspace(0, L[-1], k, endpoint=False), L, a); n_ = nz(np.c_[np.sin(s_) * sy, -np.cos(s_)])
    for d, t in ((size * .80, .014), (size * .92, .006), (-size * .80, .014)): o.append(rimtube(np.c_[np.sin(s_) * r, -np.cos(s_) * r * sy, np.full(k, z)] + np.c_[n_ * d, np.zeros(k)], t, 'glaze', closed=True, rn=4).tint(lin(GOLD)))
    return join(o)
_EL = {}
def elephant(H=1.7, col=(PLUM, BLUSH), rug=TEAL, seed=0, vox=.022, earsize=1., dress=False, m='glaze', lite=False):
    """ceramic elephant: one bean-shaped body, trunk raised into a curl, ears like fans, nails on every foot. dress: brocade over the back, brow piece, bells on the breast band and rings on the tusks"""
    B = [(D.ell((0, .10, .60), (.34, .50, .37)), .10), (D.ell((0, -.42, .80), (.235, .235, .25)), .12), (D.ell((0, -.44, .97), (.150, .150, .10)), .10), (D.chain([(0, -.60, .72), (0, -.74, .54), (0, -.88, .455), (0, -.99, .50), (0, -1.065, .64), (0, -1.05, .80), (0, -.97, .91)], [.130, .108, .090, .078, .066, .055, .043]), .07), (D.chain([(0, .56, .74), (0, .66, .56), (0, .665, .38)], [.040, .022, .016]), .06)]; X = [(D.chain([(.19, -.20, .36), (.20, -.20, .10), (.20, -.205, .03)], [.135, .116, .130]), .06), (D.chain([(.19, .36, .36), (.20, .38, .10), (.20, .378, .03)], [.14, .120, .132]), .06), (D.ell((.115, -.63, .66), (.060, .075, .055)), .05)]; f, h = D.U(B, .1), D.U(X, .06)
    def fn(p): q = np.stack([np.abs(p[:, 0]), p[:, 1], p[:, 2]], 1); return np.maximum(D.smin(f(p), h(q), .06), -p[:, 2])
    def snap(P, off=0.):                                                        # brings points to the skin
        P = np.asarray(P, float).copy(); e = 1e-3
        for _ in range(6): d = fn(P.astype(np.float32)).astype(float); G = np.stack([fn((P + np.eye(3)[i] * e).astype(np.float32)) - fn((P - np.eye(3)[i] * e).astype(np.float32)) for i in range(3)], 1).astype(float); G = nz(G); P = P - G * d[:, None] * .9
        return P + G * off, G
    v_ = .042 if lite else max(vox, .024); key = (round(v_, 4), m)
    if key not in _EL: _EL[key] = D.mesh(fn, (-.62, -1.2, -.02), (.62, .74, 1.14), v_, m, 0., 3)
    g = _EL[key]; g = g.cp(uv=g.uv * 2.1); o = [paint(g, *col)]; fold = lin(np.asarray(col[0], float) * .72)
    if m == 'glaze': o[0] = o[0].cp(c=o[0].c * (1 - .22 * (sstep(-.62, -.95, o[0].v[:, 1]) * (.5 + .5 * np.sin(np.arctan2(o[0].v[:, 2] - .72, o[0].v[:, 1] + .74) * 34)))[:, None]))
    for s in (-1, 1): o += [paint(horn2([(s * .10, -.60, .66), (s * .17, -.78, .58), (s * .15, -.90, .66)], [.036, .030, .004], n=14), CREAM, IVORY), revolve([(.001, -.012), (.030, 0), (.001, .012)], 16, m='glaze').tint(lin(NIGHT)).sc(1, .62, 1).rot('x', 90).rot('z', s * 38).mv(s * .163, -.578, .86), tube([(s * .132, -.606, .868), (s * .160, -.594, .884), (s * .188, -.560, .872)], .0065, 6, 'aurum'), tube([(s * .134, -.606, .852), (s * .164, -.594, .842), (s * .188, -.560, .856)], .0040, 6, 'aurum')]
    a = np.radians([-58, -20, 20, 58]); q = np.concatenate([np.c_[sx * .20 + np.sin(a) * .14, y - np.cos(a) * .14, np.full(4, .040)] for sx in (-1, 1) for y in (-.205, .378)]); q, n = snap(q, -.004); n = nz(n * [1, 1, 0]); nail = ball(1., 7 if lite else 10, 4 if lite else 6, 'glaze').sc(.030, .016, .034); o.append(arr(nail.tint(lin(CREAM)), np.stack([np.stack([nz(np.cross([0, 0, 1.], -x)), -x, [0, 0, 1.]], 1) for x in n]), q))      # toenails
    ear = petal([(.12, -.32, .90), (.27, -.21, .92), (.405, -.10, .81), (.445, -.08, .60), (.405, -.14, .41)], [.07, .18, .215, .15, .005], 16, side=(-.6, 0, -.8), nu=26 if not lite else 15, nv=15 if not lite else 9, t=.022, out_=(col[-1], col[-1], CREAM), in_=(CORAL, BLUSH), rim=.008, flute=.05, folds=5, bead=False, taper=True); ear = ear if earsize == 1 else ear.mv(-.12, .32, -.90).sc(earsize).mv(.12, -.32, .90); o += [ear, mirror(ear)]
    if not dress:
        a = np.linspace(-1.9, 1.9, 41); Y = np.linspace(-.17, .37, 9); P = np.stack([np.c_[np.sin(a) * .36, np.full(41, y), .60 + np.cos(a) * .40] for y in Y], 1); P = snap(P.reshape(-1, 3), .014)[0].reshape(P.shape); c = grid(P, 'brocadesilk'); c = c if normals(c)[len(c.v) // 2, 2] > 0 else c.flip(); o += [c.tint(lin(rug)), c.flip().tint(lin(rug))] + [rimtube(np.r_[P[:, 0], P[-1, 1:], P[::-1, -1][1:], P[0, ::-1][1:-1]], .016, 'aurum', closed=True)]; return join(o).sc(H / 1.12)
    a = np.linspace(-2.02, 2.02, 45); Y = np.linspace(-.20, .40, 13); wv = lambda y: 1 + .05 * np.cos((y - .10) / .30 * np.pi); P = np.stack([np.c_[np.sin(a * wv(y)) * .36, np.full(45, y), .60 + np.cos(a * wv(y)) * .40] for y in Y], 1); P = snap(P.reshape(-1, 3), .016)[0].reshape(P.shape); lo_ = np.clip((np.abs(a) - 1.35) / .67, 0, 1)[:, None]; P[:, :, 0] += np.sign(a)[:, None] * lo_ * .012 * np.sin(Y * 60)[None]
    c = grid(P, 'brocadesilk'); c = c if normals(c)[len(c.v) // 2, 2] > 0 else c.flip(); o += [c.tint(lin(rug)), c.flip().tint(lin(rug)), rimtube(np.r_[P[:, 0], P[-1, 1:], P[::-1, -1][1:], P[0, ::-1][1:-1]], .015, 'aurum', closed=True)]; i = np.arange(3, 42); o += [rimtube(P[i, j] + nz(P[i, j] - [0, 0, .5]) * .004, .006, 'aurum') for j in (2, 10)]
    fr = np.concatenate([P[e, 1:-1:2] for e in (0, -1)]); o.append(arr(tassel1(.011, .075), None, fr[::2] if lite else fr))                                           # fringe
    b = np.linspace(-2.35, 2.35, 45)
    for y0, t0, r_, bell in ((-.235, .10, .013, 0), (-.27, .26, .010, 1)): q = np.c_[np.sin(b) * .36, y0 - t0 * (1 - np.cos(b)) * .5, .62 + np.cos(b) * .40]; q, n = snap(q, r_ * .6); o.append(rimtube(q, r_, 'aurum')); o.append(studs(q[4:-4:3] + n[4:-4:3] * r_ * .8, n[4:-4:3], r_ * 1.0, 'glaze', lin(RED)) if not bell else arr(bell_(.022) if not lite else ball(.020, 7, 5, 'aurum', 1.3).mv(0, 0, -.022), None, q[6:-6:4] + n[6:-6:4] * .014))
    q = np.array([[(0 + x * w, y, z) for x in np.linspace(-1, 1, 9)] for y, z, w in ((-.36, 1.09, .050), (-.46, 1.09, .085), (-.55, 1.04, .098), (-.615, .97, .085), (-.66, .885, .058), (-.69, .80, .024), (-.71, .755, .003))]); q = snap(q.reshape(-1, 3), .010)[0].reshape(q.shape); c = grid(q, 'brocadesilk'); c = c if normals(c)[len(c.v) // 2, 1] < 0 else c.flip(); o += [c.tint(lin(rug)), rimtube(np.r_[q[:, 0], q[::-1, -1][1:]], .008, 'aurum')]; k, n = snap([(0, -.60, .985), (0, -.655, .895), (0, -.685, .815)], .010); o.append(studs(k, n, [.030, .020, .013], 'aurum')); o.append(studs(k + n * .016, n, [.015, .010, .006], 'glaze', lin(RED)))
    bd = np.linspace(-1.15, 1.15, 21); q, n = snap(np.c_[np.sin(bd) * .235, -.47 - .10 * np.cos(bd), .98 - .16 * (1 - np.cos(bd))], .006); o.append(rimtube(q, .009, 'aurum'))
    for s in (-1, 1): o += [hoop(.034, 0, .007, n=20).rot('x', 62).mv(s * .139, -.692, .622), hoop(.031, 0, .005, n=20).rot('x', 80).mv(s * .158, -.735, .602)]
    return join(o).sc(H / 1.12)
def tassel1(r, L):
    """one tassel of a fringe: knot and skirt, hangs from the origin"""
    return paint(revolve([(r * .9, -L), (r * .8, -L * .6), (r * .45, -L * .34), (r * .75, -L * .22), (r * .3, 0)], 6, m='silk', r=.0001, cap=False), CORAL, SAFF, IVORY)
def bell_(r): return revolve([(r * 1.05, -r * 2.2), (r * .85, -r * 1.9), (r * .72, -r * 1.1), (r * .45, -r * .55), (r * .14, -r * .35), (r * .14, 0)], 12, m='aurum') + ball(r * .30, 8, 5, 'aurum').mv(0, 0, -r * 2.25)
def horn2(path, r, m='glaze', n=10): q = catmull(np.array(path, float), 6); rr = np.interp(np.linspace(0, 1, len(q)), np.linspace(0, 1, len(r)), r); return tube(q, rr, n, m)
def dim(c, f): return np.asarray(c, float) * f ** (1 / 2.2)                     # same colour with f times the light (for lit paper)
def ringpetals(n, off, r0, sp, w, cup, col, in_, t, folds=3, bad=(), rim=.045, nu=34, nv=25, roll=9., twist=0., m='glaze', mi=None, ws=None, scale=None, flute=.035, vein=0., deco=None):
    """ring of petals round the z axis, each rolled a little so that one edge lies over and one under its neighbour. sp: (outwards from r0, z) along the petal; twist: degrees the tips turn round the axis; bad: indices left out; scale: size per index"""
    o = []; q = np.asarray(sp, float); k = len(q); f = np.radians(twist) * np.linspace(0, 1, k) ** 1.4; W = np.array(ws or [.55, .86, 1., 1.02, .86, .50, .02]) * w; made = {}
    for i in range(n):
        if i in bad: continue
        s = 1. if scale is None else scale[i]
        if s not in made: R = r0 + q[:, 0]; P = np.c_[np.sin(f) * R, -np.cos(f) * R, q[0, 1] + (q[:, 1] - q[0, 1]) * s]; g = f.mean(); made[s] = petal(P, W * (.6 + .4 * s), cup, side=(math.cos(g), math.sin(g), 0), t=t, out_=col, in_=in_, rim=rim, nu=nu, nv=nv, folds=folds, roll=roll, m=m, mi=mi, flute=flute, vein=vein, deco=deco)
        o.append(made[s].rot('z', off + i * 360. / n))
    return join(o)
def collar(r, z, h, n=14, col=(PLUM, CORAL)):
    """calyx: low ring of small overlapping sepals with a rolled lip, hides the feet of petals or posts"""
    return paint(revolve([(r * 1.10, z), (r * 1.13, z + h * .18), (r * 1.02, z + h * .55), (r * 1.06, z + h * .88), (r * 1.01, z + h), (r * .93, z + h * .9)], n * 6, n, .055, 0, 'glaze', cap=False), *col) + hoop(r * 1.035, z + h * .97, h * .07, n=n * 4)
def sill(L, n, y0, y1, h, col=(NIGHT, PLUM), depth=.12):
    """long base slab with a scalloped front and back"""
    x = np.linspace(-L / 2, L / 2, n * 12 + 1); lob = depth * np.abs(np.sin((x / L + .5) * n * np.pi)) ** .8; pr = [(1., 0), (1.02, .06), (1.0, .7), (.97, .92), (.93, 1.)]; ym = (y0 + y1) / 2; hw = (y1 - y0) / 2; o = []; F = np.stack([np.c_[x, ym - (hw - depth + lob) * p, np.full(len(x), z * h)] for p, z in pr], 1); B = np.stack([np.c_[x, ym + (hw - depth + lob) * p, np.full(len(x), z * h)] for p, z in pr], 1); top = np.stack([F[:, -1], B[:, -1]], 1)
    for P, d in ((F, (0, -1, 0)), (B, (0, 1, 0)), (top, (0, 0, 1))): g = grid(P, 'rawclay'); o.append(g if (normals(g) @ np.array(d, float)).sum() > 0 else g.flip())
    e = [ngon(np.r_[F[i], B[i][::-1]], 'rawclay') for i in (0, -1)]; e = [q if (normals(q)[:, 0].sum() * s) > 0 else q.flip() for q, s in zip(e, (-1, 1))]; g = join(o + e); return paint(g, *col) + sweep(F[:, 3] + [0, -.004, 0], circ(.022, 6), 'aurum') + sweep(B[:, 3] + [0, .004, 0], circ(.022, 6), 'aurum')
def bench(path, w=.24, h=.44, col=(TEAL, CELADON)):
    """ribbon bench: the band rises from the ground, runs level as a seat and dives again"""
    P = np.asarray(path, float); a, b = nz(P[1] - P[0]), nz(P[-1] - P[-2]); Q = np.r_[[P[0] - a * .30 + [0, 0, .0], P[0] - a * .16 + [0, 0, h * .55]], P + [0, 0, h], [P[-1] + b * .16 + [0, 0, h * .55], P[-1] + b * .30]]; return ribbon(Q, w, .07, col, rim=.028, n=90)
def mirror(p): return p.cp(v=p.v * [-1, 1, 1]).flip()                         # exact left-right copy, so that both sides keep their inside and outside
def flutes(SP, n, turn, gold=.6, bulge=.16, rows=96, cols=9, lit=None, bead=.018, m='aurum', col=None):
    """seed of metal: n gilt flutes that climb round it, light only from the slits between them. SP: (radius, z); turn: degrees"""
    q = resample(catmull(np.c_[[p[0] for p in SP], np.zeros(len(SP)), [p[1] for p in SP]], 10), rows); R, z = q[:, 0], q[:, 2]; u = (z - z[0]) / (z[-1] - z[0]); f = np.radians(turn) * u; da = np.pi / n; k = np.linspace(-1, 1, cols); a = f[:, None] + k[None] * da * gold; r = R[:, None] * (1 + bulge * (np.cos(k * np.pi / 2) ** .8)[None]); P = np.stack([r * np.sin(a), -r * np.cos(a), np.repeat(z[:, None], cols, 1)], -1); g = grid(P, m); g = g if (normals(g) * (g.v * [1, 1, 0])).sum() > 0 else g.flip(); o = [paint(g, *(col or (IVORY, IVORY)))]
    for e in (0, -1): o.append(sweep(P[:, e], circ(1, 6), 'aurum', up=(.01, .02, 1), scale=np.repeat(np.clip(R * bead, .008, .06)[:, None], 2, 1)))
    k2 = np.linspace(-1, 1, 4); a = f[:, None] + da + k2[None] * da * (1 - gold) * 1.12; r = R[:, None] * .965; P = np.stack([r * np.sin(a), -r * np.cos(a), np.repeat(z[:, None], 4, 1)], -1); g = grid(P, 'lumen'); g = g if (normals(g) * (g.v * [1, 1, 0])).sum() > 0 else g.flip(); o.append(paint(g, *(lit or (dim(AMBER, .7), dim(CORE, .9), dim(CORE, .8), dim(AMBER, .6)))))
    return ring_of(join(o), n)
_BL = {}
def _up(p, d): return p if (normals(p) @ np.asarray(d, float)).sum() > 0 else p.flip()
def ball(q, n=10, k=6, m='glaze', sz=1.):
    """light round thing for heaps, about 100 triangles"""
    if (n, k, m) not in _BL: a = np.linspace(0, 2 * np.pi, n, endpoint=False); e_ = min(.12, 1.2 / k); b = np.linspace(-np.pi / 2 + e_, np.pi / 2 - e_, k); g = grid(np.stack([np.c_[np.cos(a) * math.cos(t), np.sin(a) * math.cos(t), np.full(n, math.sin(t))] for t in b]), m, wv=True); g = g if (normals(g) * g.v).sum() > 0 else g.flip(); cp_ = [_up(ngon(np.c_[np.cos(a) * math.cos(t), np.sin(a) * math.cos(t), np.full(n, math.sin(t))], m), (0, 0, math.sin(t))) for t in b[[0, -1]]]; _BL[(n, k, m)] = weld(join([g] + cp_))
    return _BL[(n, k, m)].sc(q, q, q * sz)
