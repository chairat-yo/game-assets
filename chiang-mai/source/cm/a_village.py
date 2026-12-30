"""mountain villages, Lanna houses and countryside: Mae Kampong, Mon Jam, teak houses, rice fields, the forest of Wat Umong"""
import numpy as np, math, json, os
from contextlib import contextmanager
from .geo import *
from . import kit as K, sdf as D
from .assets import asset
# ================================================================== workshop: many chamfered boxes at once, in nested local frames
_T = box(2, 2, 2, .2, 'oldwood'); TF = _T.f; TS = np.repeat(np.array(list(np.ndindex(2, 2, 2))) * 2 - 1, 3, 0).astype(float); TE = np.tile(np.eye(3), (8, 1)); TI = np.where(TF < 0, TF[:, [2]], TF); _P = _T.v[TI]; _N = np.abs(np.cross(_P[:, 2] - _P[:, 0], _P[:, 3] - _P[:, 1]) + np.cross(_P[:, 1] - _P[:, 0], _P[:, 2] - _P[:, 0]) * .01); TA = _N.argmax(1)
ONX = np.array([[0, 0, 1.], [0, 1, 0], [-1, 0, 0]])                            # turns a box that is long in z so that it lies along x
def boxes(C, S, R, B, T, m, uvo, cut=None):
    """n chamfered boxes: centre, size, rotation, bevel, tint. cut (n,2): slope of the top and the bottom end along local x"""
    n = len(C); h = S / 2; B = np.minimum(B, h.min(1) * .7); V = TS[None] * (h[:, None] - B[:, None, None] * (1 - TE[None]))
    if cut is not None and np.any(cut): V[..., 2] += V[..., 0] / h[:, None, 0] * np.where(V[..., 2] > 0, cut[:, None, 0], cut[:, None, 1]) / 2
    q = slice(0, 6) if B.max() < 1e-6 else slice(None); F, I, A = TF[q], TI[q], TA[q]; P = V[:, I]; g = S.argmax(1); uv = np.zeros((n, len(F), 4, 2))
    for a in range(3):
        k = np.flatnonzero(g == a)
        if not len(k): continue
        for ax in range(3):
            f = np.flatnonzero(A == ax); o = [x for x in range(3) if x != ax]
            if o[1] == a: o = o[::-1]
            uv[np.ix_(k, f)] = P[np.ix_(k, f)][..., o]
    uv = uv + uvo[:, None, None]; V = np.einsum('nij,nvj->nvi', R, V) + C[:, None]; k = np.arange(n)[:, None, None] * 24
    return Part(V.reshape(-1, 3), np.where(F[None] < 0, -1, F[None] + k).reshape(-1, 4), uv.reshape(-1, 4, 2), mid(m), np.repeat(T, 24, 0))
OX = np.array([[1, -1, 0], [1, 1, 0], [1, 1, 1], [-1, 1, 1], [-1, 1, 0], [-1, -1, 0], [-1, -1, 1], [1, -1, 1]], float)  # octagon: sign x, sign y, which axis is inset (0: y, 1: x)
OP = np.concatenate([np.c_[OX, np.full(8, z)] for z in (-1, 1)] * 2); OF = np.array([[i, (i + 1) % 8, 8 + (i + 1) % 8, 8 + i] for i in range(8)] + [[16 + a for a in q][::-1] for q in ((0, 1, 2, 3), (0, 3, 4, 7), (4, 5, 6, 7))] + [[24 + a for a in q] for q in ((0, 1, 2, 3), (0, 3, 4, 7), (4, 5, 6, 7))]); OA = np.array([0, 0, 1, 1, 0, 0, 1, 1] + [2] * 6)
PERM = {0: np.array([[0, 0, 1.], [1, 0, 0], [0, 1, 0]]), 1: np.array([[0, 1., 0], [0, 0, 1], [1, 0, 0]]), 2: np.eye(3)}
def bars_(C, S, R, B, T, m, uvo, cut):
    """long members: chamfers only along the grain, 28 triangles instead of 44"""
    n = len(C); g = np.where(np.any(cut != 0, 1), 2, S.argmax(1)); R = np.einsum('nij,njk->nik', R, np.stack([PERM[a] for a in g])); S = np.stack([S[np.arange(n), (g + 1) % 3], S[np.arange(n), (g + 2) % 3], S[np.arange(n), g]], 1); h = S / 2; B = np.minimum(B, h[:, :2].min(1) * .7)
    x = OP[None, :, 0] * (h[:, None, 0] - B[:, None] * (OP[None, :, 2] == 1)); y = OP[None, :, 1] * (h[:, None, 1] - B[:, None] * (OP[None, :, 2] == 0)); z = OP[None, :, 3] * h[:, None, 2]; z = z + x / h[:, None, 0] * np.where(OP[None, :, 3] > 0, cut[:, None, 0], cut[:, None, 1]) / 2; V = np.stack([x, y, z], -1); P = V[:, OF]; uv = np.zeros((n, 14, 4, 2))
    for ax, o in ((0, [2, 1]), (1, [2, 0]), (2, [0, 1])): f = np.flatnonzero(OA == ax); uv[:, f] = P[:, f][..., o]
    V = np.einsum('nij,nvj->nvi', R, V) + C[:, None]; k = np.arange(n)[:, None, None] * 32; return Part(V.reshape(-1, 3), (OF[None] + k).reshape(-1, 4), (uv + uvo[:, None, None]).reshape(-1, 4, 2), mid(m), np.repeat(T, 32, 0))
STYLE = ['N']
class W:
    def __init__(s, st, seed=1, m='oldwood', t=(1, 1, 1)):
        s.st = st; s.k = st.k; s.m = m; s.t0 = np.array(t, float); s.g = np.random.default_rng(seed * 10 + st.pick(1, 2, 3)); s.B = {}; s.P = []; s.M = [np.eye(4)]; s.th = st.pick(1, 1, 1.3); s.lod = st.lod; s.rf = []; s.nl = 0; STYLE[0] = st.k; s.bv = st.pick(.006, .006, .016) if not st.lod else 0.
    @contextmanager
    def at(s, x=0, y=0, z=0, rz=0, rx=0, ry=0):
        s.M.append(s.M[-1] @ M4(rotm('z', rz) @ rotm('x', rx) @ rotm('y', ry), (x, y, z)))
        try: yield s
        finally: s.M.pop()
    def side(s, k, hx, hy, z=0, rx=0):
        """frame of an outer wall: x runs along it, y goes into the house. 0 front, 1 right, 2 back, 3 left"""
        return s.at(*((0, -hy), (hx, 0), (0, hy), (-hx, 0))[k], z, (0, 90, 180, -90)[k], rx)
    def tn(s, n, j, t):
        g = s.g; v = 1 + (g.random(n) - .5) * 2 * j * s.st.pick(1, 1.2, .75); return np.clip(v[:, None] * (1 + (g.random((n, 3)) - .5) * j * .35) * np.asarray(t) * s.t0, .1, 2.)
    def boxn(s, C, S, R=None, m=None, t=(1, 1, 1), b=None, j=.16, cut=None):
        C = np.asarray(C, float).reshape(-1, 3); n = len(C)
        if n == 0: return
        S = np.broadcast_to(np.asarray(S, float), (n, 3)); R = np.broadcast_to(np.eye(3) if R is None else np.asarray(R, float), (n, 3, 3)); A = s.M[-1]; m = m or s.m; b = s.bv if b is None else (0. if s.lod else b)
        s.B.setdefault((m, b > 0), []).append((C @ A[:3, :3].T + A[:3, 3], S.copy(), np.einsum('ij,njk->nik', A[:3, :3], R), np.full(n, float(b)), s.tn(n, j, t if m in ('oldwood', 'woodcarve') else np.asarray(t) / s.t0), s.g.random((n, 2)) * 3, np.zeros((n, 2)) if cut is None else np.broadcast_to(cut, (n, 2))))
    def box(s, c, d, R=None, **k): s.boxn([c], [d], None if R is None else [R], **k)
    def beam(s, p0, p1, wd, h, ext=0., up=(0, 0, 1), roll=0, **k):
        a, b = np.array(p0, float), np.array(p1, float); L = np.linalg.norm(b - a); R = frame(b - a, up)
        s.boxn([(a + b) / 2], [(wd, h, L + 2 * ext)], [R @ rotm('z', roll) if roll else R], **k)
    def run(s, p0, p1, wd, h, **k):
        """long member that has to follow a swept or sagging roof: cut into short pieces in those styles"""
        a, b = np.array(p0, float), np.array(p1, float); n = 1 if s.k == 'N' or s.lod else max(1, math.ceil(np.linalg.norm(b - a) / .85))
        if n == 1: return s.beam(a, b, wd, h, **k)
        k.setdefault('b', 0); ext = k.pop('ext', 0); up = k.pop('up', (0, 0, 1)); L = np.linalg.norm(b - a); q = (np.arange(n) + .5)[:, None] / n; j = k.pop('j', .12); t = s.tn(1, j, k.pop('t', (1, 1, 1))) / s.t0; s.boxn(a + (b - a) * q, (wd, h, (L + 2 * ext) / n + .02), frame(b - a, up)[None].repeat(n, 0), t=t, j=0, **k)
    def add(s, *ps):
        for p in ps:
            if p is not None and len(p.f): s.P.append(p.T(s.M[-1]) if len(s.M) > 1 else p)
    def out(s):
        o = list(s.P)
        for (m, b), L in s.B.items():
            C, S, R, B, T, U, X = (np.concatenate([q[i] for q in L]) for i in range(7)); 
            if not b: o.append(boxes(C, S, R, B, T, m, U, X)); continue
            q = np.sort(S, 1); k = (q[:, 2] > 2.4 * q[:, 1]) | np.any(X != 0, 1)
            for e, f in ((k, bars_), (~k, boxes)): o.append(f(C[e], S[e], R[e], B[e], T[e], m, U[e], X[e])) if e.any() else None
        return join(o)
    def mk(s, q): return s.st.lod <= q                                          # detail only up to this level
def ridge_(w, y0, y1, hw, ze, zr, rl=None): w.rf.append((w.M[-1].copy(), y0, y1, hw, ze, zr, rl or (y1 - y0) / 2))
SOFT = ('glow', 'glowcold', 'glowred', 'glowwhite', 'villetter', 'villeaf', 'paper', 'water', 'vilfilm', 'glass', 'plastic', 'mossmat', 'ceramic')
def sweep_roofs(w, v):
    """silhouette of the roofs: ridges of the stylish set rise to the ends and the corners flick up, those of the horror set sag between the posts"""
    if w.k == 'N': return v
    for M, y0, y1, hw, ze, zr, rl in w.rf:
        q = (v - M[:3, 3]) @ M[:3, :3]; s = (q[:, 1] - (y0 + y1) / 2) / ((y1 - y0) / 2); L = y1 - y0; z = q[:, 2]; k = (np.abs(q[:, 0]) < hw + .3) & (np.abs(s) < 1 + .8 / L); up = sstep(ze + .12 * (zr - ze), zr, z)
        if w.k == 'S': u = np.abs(q[:, 0]) / hw; d = np.clip(.075 * L, .18, .52) * np.abs(s) ** 2.4 * up + .20 * np.abs(s) ** 5 * sstep(.55, 1., u) * sstep(ze - .9, ze - .15, z)
        else:                                                                  # one off-centre dip on a short ridge; on a long one uneven bays, one of them giving way more than the rest
            Lr = 2 * rl; sr = np.clip(s * L / Lr, -1, 1); r = np.random.default_rng(int(L * 100) + 7); n = 1 if Lr < 5.6 else max(2, round(Lr / 3.1)); e = np.r_[0, (.72 + .56 * r.random(n)).cumsum()]; e /= e[-1]; u = (sr + 1) / 2; i = np.clip(np.searchsorted(e, u, 'right') - 1, 0, n - 1); A = .07 + .07 * r.random(n); A[r.integers(0, n)] = .24 if n > 1 else np.clip(.042 * Lr, .10, .22); f = (u - e[i]) / (e[i + 1] - e[i]); f = np.clip(f, 0, 1) ** (.8 if r.random() < .5 else 1.25)
            d = -(A[i] * (.5 - .5 * np.cos(2 * np.pi * f)) + .008 * Lr * (1 - sr ** 2)) * up - .05 * (1 + np.sin(s * 5 + 1)) * sstep(ze - .4, ze, z) * sstep(.5, 1, np.abs(q[:, 0]) / hw)
        v = v + np.where(k, d, 0)[:, None] * M[:3, 2]
    return v
def fin(w, wob=None, lean=(0, 0), sag=0., H=6., col=None, floor=0., age=1.):
    """hand-made irregularity; the horror version leans, sags and gives way at one corner: col = (x, y, radius, drop). then slow drifts of tone, damp feet in the horror set"""
    from .a_chedi import weather
    p = weld(w.out()); st = w.st; v = sweep_roofs(w, p.v); a = st.pick(.006, .030, 0) if wob is None else wob * st.pick(1, 3, 0); k = sstep(.02, .8, v[:, 2])[:, None]
    if a: v = v + k * a * np.stack([vnoise(v, .42, 90 + i, 2) for i in range(3)], 1) * 1.6
    if st.k == 'H':
        ln = math.hypot(*lean); lean = np.array(lean) * (max(ln, .027) / ln if ln > 1e-6 else 0); z = np.maximum(v[:, 2], 0); q = z / H; v = v + np.stack([lean[0] * z, lean[1] * z, -sag * .6 * sstep(.25, .9, q) * np.exp(-(v[:, 0] ** 2 + v[:, 1] ** 2) / (H * .55) ** 2)], 1)
        if col is not None:
            cx, cy, r, d = col; e = np.hypot(v[:, 0] - cx, v[:, 1] - cy) / r; s = np.clip(1 - e, 0, 1) ** 1.35; z = v[:, 2]; v = v + np.stack([np.sign(cx) * s * d * .22 * q, np.sign(cy) * s * d * .22 * q, -s * d * sstep(.10, .55, z / H)], 1)
    v[:, 2] = np.maximum(v[:, 2], floor); p = weld(p.cp(v=v))
    if not age or st.k == 'S': return p
    f = np.where(p.f < 0, p.f[:, [2]], p.f); hard = np.ones(len(p.v), bool); hard[f[np.isin(p.m, [mid(m) for m in SOFT])]] = False; z = p.v[:, 2]; q = weather(p, st, 7, .75 * age, st.pick(.30, .22, 0), .19); c = q.c / np.maximum(p.c, 1e-6)
    if st.k == 'H': c = c * (.88 - .42 * (1 - sstep(.12, .72, z + .22 * vnoise(p.v, .9, 5, 2))))[:, None]
    if st.k == 'H': u = np.ones(len(p.v)); u[f[np.isin(p.m, [mid('bamboo'), mid('weave')])]] = 1.5; c = c * u[:, None]      # the shared bamboo sheets are much darker in the horror set than the wood beside them
    return p.tint(np.where(hard[:, None], c, 1.))
LET = json.load(open(os.path.join(os.path.dirname(os.path.abspath(__file__)), 'data', 'vil_letters.json'), encoding='utf8'))
def word(w, t, h, x=0, z=0, y=0, tint=(1, 1, 1)):
    """painted sign word, h metres high, centred at x, z on a board whose face lies at y"""
    a, b, c, d, r = LET[t]; q = h * r / 2; P = np.array([[x - q, y - .003, z - h / 2], [x + q, y - .003, z - h / 2], [x + q, y - .003, z + h / 2], [x - q, y - .003, z + h / 2]]); w.add(Part(P, [[0, 1, 2, 3]], [[[a, b], [c, b], [c, d], [a, d]]], mid('villetter'), np.tile(np.asarray(tint, float), (4, 1))))
    return 2 * q
# ================================================================== natural pieces
_R = {}
def cubesphere(n):
    if n in _R: return _R[n]
    t = np.tan(np.linspace(-1, 1, n + 1) * np.pi / 4); o = []
    for a in range(3):
        for s in (-1, 1): A, B = np.meshgrid(t, t, indexing='ij'); P = np.stack([np.full(A.shape, float(s)), A, B], -1); P = np.roll(P, a, -1); g = grid(P, 'rock'); o.append(g)
    p = join(o); u, inv = np.unique(np.round(p.v, 6), axis=0, return_inverse=True); f = inv.ravel()[p.f]; v = nz(u); p = Part(v, f, p.uv, p.m); c = p.v[f].mean(1); e = np.cross(p.v[f[:, 2]] - p.v[f[:, 0]], p.v[f[:, 3]] - p.v[f[:, 1]]); fl = (e * c).sum(1) < 0; f = np.where(fl[:, None], f[:, ::-1], f); _R[n] = Part(v, f, None, p.m); return _R[n]
def rock(seed, n=4, sq=.75, rough=.16, m='riverstone', dim=(1, 1, 1)):
    """stone of about radius .5; sq < 1 makes it blocky. uv by projection"""
    c = cubesphere(n); v = np.sign(c.v) * np.abs(c.v) ** sq; v = v / np.abs(v).max() * .5; g = np.random.default_rng(seed); v = v * (1 + rough * vnoise(c.v, 1.1, seed, 2)[:, None] * 1.6 + rough * .4 * vnoise(c.v, 3.1, seed + 5, 1)[:, None])
    for k in range(3): d = nz(g.normal(size=3)); q = v @ d; m0 = .40 + .1 * g.random(); v = v - np.maximum(q - m0, 0)[:, None] * d * .85
    return boxuv(Part(v * np.asarray(dim), c.f, m=mid(m)), 0)
def stones(w, C, S, m='riverstone', t=(1, 1, 1), n=None, sq=.75, j=.22, seed=0, spin=True, rough=.16):
    """many stones: centres and sizes (n,3)"""
    C = np.asarray(C, float).reshape(-1, 3); N = len(C)
    if not N: return
    S = np.broadcast_to(np.asarray(S, float).reshape(len(np.atleast_1d(S)), -1), (N, 3)) if np.ndim(S) else np.full((N, 3), float(S)); n = n or (3, 2, 1)[w.lod]; g = w.g; q = g.integers(0, 6, N); az = g.random(N) * 360 if spin else g.integers(0, 2, N) * 180. + g.normal(size=N) * 3
    for k in range(6): i = np.flatnonzero(q == k); w.add(arr(rock(seed + k * 7 + 1, n, sq, rough, m), rots('z', az[i]), C[i], S[i], w.tn(len(i), j, np.asarray(t) / w.t0), g.random((len(i), 2)) * 3))
def strands(P, r, m='bark', n=5, t=None):
    """many thin tubes at once: paths (N,k,3), radii (k,) or (N,k)"""
    P = np.asarray(P, float); N, k = P.shape[:2]; r = np.broadcast_to(np.asarray(r, float), (N, k)); T = nz(np.gradient(P, axis=1)); X = nz(np.cross(T, np.array([.13, .31, .94]) + 0 * T)); Y = np.cross(T, X); a = 2 * np.pi * np.arange(n + 1) / n; Q = P[:, :, None] + (X[:, :, None] * np.cos(a)[None, None, :, None] + Y[:, :, None] * np.sin(a)[None, None, :, None]) * r[:, :, None, None]
    L = np.concatenate([np.zeros((N, 1)), np.linalg.norm(np.diff(P, axis=1), axis=2).cumsum(1)], 1); uv = np.stack([np.broadcast_to(L[:, :, None], (N, k, n + 1)), np.broadcast_to(np.arange(n + 1) / n * .12, (N, k, n + 1))], -1); i, j = [q.ravel() for q in np.meshgrid(np.arange(k - 1), np.arange(n), indexing='ij')]; b = np.arange(N)[:, None] * k * (n + 1); f = np.stack([b + i * (n + 1) + j, b + i * (n + 1) + j + 1, b + (i + 1) * (n + 1) + j + 1, b + (i + 1) * (n + 1) + j], -1); V = Q.reshape(-1, 3); F = f.reshape(-1, 4); p = Part(V, F, uv.reshape(-1, 2)[F], mid(m), None if t is None else np.repeat(np.broadcast_to(np.asarray(t, float), (N, 3)), k * (n + 1), 0)); return p
def roots(w, C, L, r=.012, m='bark', t=(.7, .66, .6), kink=.12):
    """hanging roots and creepers from the points C, of lengths L"""
    C = np.asarray(C, float).reshape(-1, 3); N = len(C)
    if not N: return
    L = np.broadcast_to(L, (N,)); k = (9, 5, 3)[w.lod]; s = np.linspace(0, 1, k); g = w.g; P = C[:, None] + np.stack([0 * s, 0 * s, -s], 1)[None] * L[:, None, None]; e = np.cumsum(g.normal(size=(N, k, 2)) * kink * L[:, None, None] / k, 1) * s[None, :, None]; P[..., :2] += e; w.add(strands(P, r * np.linspace(1, .25, k)[None] * (.5 + g.random((N, 1))), m, (5, 4, 3)[w.lod], w.tn(N, .25, np.asarray(t) / w.t0)))
def leafp(L=.2, wd=.09, droop=.7, fold=.25, n=3, tip=1., m='villeaf', two=True):
    """leaf growing along +x from the origin, bending down; two faces"""
    if n == 1:                                                                 # cheapest leaf: one kite-shaped face
        c = math.cos(droop * .5); z = -math.sin(droop * .5) * L; p = Part([(0, 0, 0), (.42 * L * c, -wd * .46, z * .22 + wd * fold * .4), (L * c, 0, z), (.42 * L * c, wd * .46, z * .22 + wd * fold * .4)], [[0, 1, 2, 3]], [[[0, .5], [.42, 0], [1, .5], [.42, 1]]], mid(m)); return p + p.mv(0, 0, -.012 * L).flip() if two else p
    t = np.linspace(0, 1, n + 1); a = -droop * t; d = np.stack([np.cos(a), np.sin(a)], 1); q = np.r_[[[0, 0]], np.cumsum((d[1:] + d[:-1]) / 2 / n, 0)] * L; hw = wd / 2 * np.clip(np.sin(np.pi * np.clip(t, .06, .985) ** .72), .05, 1) ** .8; N = np.stack([-d[:, 1], d[:, 0]], 1); P = np.stack([np.stack([q[:, 0] + N[:, 0] * hw * fold * abs(s), s * hw, q[:, 1] + N[:, 1] * hw * fold * abs(s)], 1) for s in (-1, 0, 1)], 1); u = np.stack(np.meshgrid(t, [0., .5, 1.], indexing='ij'), -1); p = grid(P, m, u); p = p if normals(p)[:, 2].sum() > 0 else p.flip(); return p + p.mv(0, 0, -.0012).flip() if two else p
def leaves(w, C, az, el, s, base, t=(.62, .72, .5), j=.25):
    C = np.asarray(C, float).reshape(-1, 3); n = len(C)
    if n: w.add(arr(base, np.einsum('nij,njk->nik', rots('z', np.broadcast_to(az, (n,))), rots('y', -np.broadcast_to(el, (n,)))), C, np.repeat(np.broadcast_to(s, (n,)).astype(float)[:, None], 3, 1), w.tn(n, j, np.asarray(t) / w.t0)))
GREEN = [(.55, .72, .45), (.75, .85, .45), (.45, .62, .42), (.85, .80, .45)]
def plant(w, kind='bush', s=.4, t=None):
    """small plant standing at the origin of the current frame"""
    if w.lod > 1 and s < .5: return
    g = w.g; t = t or GREEN[g.integers(0, 4)]; q = w.lod; fat = w.st.pick(1, .8, 1.45)
    if w.k == 'H' and g.random() < .55:                                         # dead: bare twigs
        n = 7; k = 5; a = g.random(n) * 6.28; u = np.linspace(0, 1, k); P = np.stack([np.outer(np.cos(a), u ** 1.3) * s * .5, np.outer(np.sin(a), u ** 1.3) * s * .5, np.outer(.6 + .6 * g.random(n), u) * s], -1); w.add(strands(P, .006 * np.linspace(1, .3, k), 'bark', 4, (.5, .45, .4))); return
    if kind == 'bush':
        n = int((34, 18, 8)[q] * w.st.pick(1, .6, .6)); h = g.random(n); az = g.random(n) * 360; r = s * .28 * np.sqrt(g.random(n)); C = np.c_[np.cos(np.radians(az)) * r, np.sin(np.radians(az)) * r, s * (.15 + .75 * h)]; leaves(w, C, az, 5 + h * 60, s * (.30 + .16 * g.random(n)) * fat, leafp(1, .52, .9, .3, (2, 1, 1)[q]), t)
        a = g.random(5) * 6.28; u = np.linspace(0, 1, 3); w.add(strands(np.stack([np.outer(np.cos(a), u) * s * .2, np.outer(np.sin(a), u) * s * .2, np.outer(np.full(5, .8), u) * s], -1), .007 * fat, 'bark', 4))
    elif kind == 'fern':
        n = (8, 6, 4)[q]; m = (5, 4, 3)[q]; az = np.arange(n) * 360 / n + g.random(n) * 25; C, A, E, Z = [], [], [], []
        for a in az:
            c, d = math.cos(math.radians(a)), math.sin(math.radians(a)); L = s * (1.0 + .4 * g.random()); u = np.linspace(.12, 1, m); x = L * .85 * u; z = L * (.95 * u - .95 * u * u) + .02
            for sd in (-1, 1): C.append(np.c_[c * x, d * x, z]); A.append(a + sd * (72 - 30 * u)); E.append(10 - 40 * u); Z.append(L * .30 * np.sin(np.pi * (u * .85 + .1)) * fat ** .5)
        leaves(w, np.concatenate(C), np.concatenate(A), np.concatenate(E), np.concatenate(Z), leafp(1, .52, .5, .15, (2, 1, 1)[q]), t)
    elif kind == 'blade':
        n = (16, 9, 5)[q]; az = g.random(n) * 360; leaves(w, np.c_[np.cos(np.radians(az)), np.sin(np.radians(az)), 0 * az] * s * .10, az, 62 + 24 * g.random(n), s * (.7 + .5 * g.random(n)), leafp(1, .13 * fat, .55, .35, (4, 2, 1)[q]), t)
    elif kind == 'taro':
        n = (8, 5, 3)[q]; az = np.arange(n) * 137.5; h = s * (.55 + .5 * g.random(n)); c, d = np.cos(np.radians(az)), np.sin(np.radians(az)); r = s * (.18 + .26 * g.random(n)); u = np.linspace(0, 1, 5); P = np.stack([np.outer(c * r, u ** 1.6), np.outer(d * r, u ** 1.6), np.outer(h, u ** .8)], -1); w.add(strands(P, .009 * np.linspace(1.2, .7, 5) * fat, 'villeaf', 4, np.asarray(t) * .8)); leaves(w, P[:, -1], az, -18 - 30 * g.random(n), s * (.42 + .2 * g.random(n)), leafp(1, .78, .6, .18, (4, 3, 2)[q]), t)
    if kind == 'bush' and w.mk(0) and g.random() < .5 and w.k != 'H':           # flowers
        n = 7; a = g.random(n) * 6.28; r = s * .34; c = [(.95, .25, .22), (.98, .72, .2), (.93, .45, .62), (1, .95, .9)][g.integers(0, 4)]; w.add(arr(rock(3, 2, 1, .05, 'paper'), None, np.c_[np.cos(a) * r * g.random(n), np.sin(a) * r * g.random(n), s * (.85 + .3 * g.random(n))], np.full((n, 3), .05 * fat), np.tile(c, (n, 1))))
def pot(w, x, y, z, s=.4, kind=None, pk=None):
    """potted plant: old can, clay pot or cement bowl"""
    g = w.g; kind = kind or ('bush', 'fern', 'bush', 'blade')[g.integers(0, 4)]; pk = g.integers(0, 3) if pk is None else pk; r = s * .30; h = s * .46; n = (14, 9, 6)[w.lod]
    with w.at(x, y, z, g.random() * 360):
        if pk == 0: q = lathe([(r * .80, 0), (r * .82, .01), (r * .82, h), (r * .74, h), (r * .74, h * .86)], n, 'metal').tint([(.85, .32, .22), (.32, .55, .62), (.82, .76, .55)][g.integers(0, 3)])
        elif pk == 1: q = lathe([(r * .62, 0), (r * .66, .01), (r * .95, h * .82), (r * 1.08, h * .84), (r * 1.08, h), (r * .92, h), (r * .88, h * .86)], n, 'clayjar').tint(w.tn(1, .2, 1 / w.t0)[0])
        else: q = lathe([(r * .7, 0), (r * 1.02, h * .35), (r * 1.10, h * .7), (r * 1.0, h), (r * .88, h), (r * .86, h * .86)], n, 'concrete')
        w.add(q)
        with w.at(0, 0, h * .84): plant(w, kind, s)
def tojoint(w, C, k, yc, hl):
    """moss on a coping slab gathers at its two end joints and thins out along the slab"""
    m = int(k.sum()); C[k, 1] = yc + np.where(w.g.random(m) < .6, 1, -1) * (hl - np.minimum(np.abs(w.g.normal(size=m)) * .13, hl)); return C
def moss(w, C, s=.12, t=(1, 1, 1), flat=.35):
    """cushions of moss at points C"""
    C = np.asarray(C, float).reshape(-1, 3); n = len(C)
    if n and w.lod < 2 and w.k != 'S': z = s * (.5 + 1.0 * w.g.random(n)); stones(w, C, np.c_[z, z * (.7 + .5 * w.g.random(n)), z * flat], 'mossmat', t, (2, 2, 1)[w.lod], 1., .2, 40, rough=.22)
# ================================================================== boards, openings, rails, stairs
def boards(w, x0, x1, z0, top, ops=(), bw=.19, th=.022, y=0., m=None, t=(1, 1, 1), lose=None, gap=.005, batten=False):
    """vertical boards with the outer face at y. top: height or function of x. ops: holes (xa, xb, za, zb)"""
    g = w.g; st = w.st; bw = bw * st.pick(1, 1, 1.55) * (1, 1.6, 4)[w.lod]; th = th * w.th; n = max(1, round((x1 - x0) / bw)); e = np.linspace(x0, x1, n + 1); e[1:-1] += (g.random(n - 1) - .5) * bw * .28; f = top if callable(top) else (lambda x: top); lose = st.pick(0, .07, 0) if lose is None else lose * st.pick(0, 1, 0)
    cuts = [q for o in ops for q in o[:2] if x0 < q < x1]; e = np.array([x for x in e if all(abs(x - c) > .05 for c in cuts)] + cuts); e = np.sort(e); C, S, R, X = [], [], [], []
    for a, b in zip(e[:-1], e[1:]):
        c = (a + b) / 2; zt = (f(a) + f(b)) / 2; I = [(z0, zt)]
        for o in ops:
            if o[0] < c < o[1]: I = [q for lo, hi in I for q in ((lo, min(hi, o[2])), (max(lo, o[3]), hi)) if q[1] - q[0] > .02]
        for lo, hi in I:
            if hi - lo < .02 or b - a < .012 or g.random() < lose: continue
            r = g.normal() * st.pick(.10, .5, 0); s = 0
            if st.k == 'H' and g.random() < .07 and hi - lo > .8: lo = lo + (hi - lo) * (.15 + .4 * g.random())
            if st.k == 'H' and g.random() < .05: r += g.choice([-1, 1]) * (2 + 5 * g.random()); s = -.02
            C.append((c, y + th / 2 + g.normal() * st.pick(.0012, .003, 0) + s, (lo + hi) / 2)); S.append((b - a - gap, th, hi - lo)); R.append(rotm('y', r)); X.append((f(b) - f(a) if hi == zt else 0, 0))
    if C: cx = np.array(C)[:, 0]; new = (vnoise(np.c_[cx * .8, 0 * cx + y * 3, 0 * cx + g.random() * 50], 1., 3, 2) > .40)[:, None] if st.k == 'N' else np.zeros((len(cx), 1), bool); T_ = w.tn(len(cx), .16, t) * np.where(new, [1.42, 1.28, 1.08], 1.) / w.t0; w.boxn(C, S, np.array(R), m=m, t=T_, j=0, cut=np.array(X), b=w.bv * .7)
    if batten:                                                                 # cover strips on the joints
        q = [(c, l, h) for c in e[1:-1:1] for l, h in [(z0, f(c))] if not any(o[0] - .03 < c < o[1] + .03 for o in ops)]
        if q and w.mk(1): q = np.array(q); w.boxn(np.c_[q[:, 0], np.full(len(q), y - .008 * w.th), (q[:, 1] + q[:, 2]) / 2], np.c_[np.full(len(q), .035 * w.th), np.full(len(q), .016 * w.th), q[:, 2] - q[:, 1]], m=m, t=t)
def lap(w, x0, x1, z0, z1, ops=(), ex=.15, th=.016, y=0., m=None, t=(1, 1, 1), clip=None, lose=None):
    """overlapping weatherboards. clip(z) -> (xa, xb) limits the length, for gables; the ends are cut on the slope"""
    g = w.g; st = w.st; ex = ex * st.pick(1, 1, 1.5) * (1, 1.6, 4)[w.lod]; n = max(1, round((z1 - z0) / ex)); ex = (z1 - z0) / n; lose = st.pick(0, .06, 0) if lose is None else lose * st.pick(0, 1, 0); hb = ex + .025; tilt = math.degrees(math.atan2(th * w.th * 1.05, ex)); C, S, R, X = [], [], [], []
    for i in range(n):
        zc = z0 + (i + .5) * ex + .0125; a, b = (x0, x1); ca = cb = 0.
        if clip: a, b = clip(zc); a1, b1 = clip(zc - hb / 2); a2, b2 = clip(zc + hb / 2); ca, cb = a1 - a2, b1 - b2
        if b - a < .08: continue
        I = [(a, b)]
        for o in ops:
            if o[2] < zc < o[3]: I = [q for lo, hi in I for q in ((lo, min(hi, o[0])), (max(lo, o[1]), hi)) if q[1] - q[0] > .02]
        J = []
        for lo, hi in I:                                                       # butt joints
            if hi - lo > 3.4: q = lo + (hi - lo) * (.35 + .3 * g.random()); J += [(lo, q - .002), (q + .002, hi)]
            else: J.append((lo, hi))
        for lo, hi in J:
            if g.random() < lose: continue
            r = g.normal() * st.pick(.05, .3, 0)
            if st.k == 'H' and g.random() < .05: r += g.choice([-1, 1]) * (1 + 2.5 * g.random())
            C.append(((lo + hi) / 2, y + th * w.th * .9, zc)); S.append((hb, th * w.th, hi - lo)); R.append(rotm('x', tilt) @ rotm('y', r) @ ONX); X.append((cb if hi == b else 0, ca if lo == a else 0))
    if C: w.boxn(C, S, np.array(R), m=m, t=t, cut=np.array(X), b=w.bv * .6)
def leafd(w, lw, h, kind='board', out=1, t=(1, 1, 1), m=None):
    """one shutter or door leaf, x 0..lw, z 0..h, its middle plane at y=0; ledges on the side `out`"""
    th = .024 * w.th
    if kind == 'louver':
        f = .055 * w.th; w.boxn([(f / 2, 0, h / 2), (lw - f / 2, 0, h / 2)], (f, .034, h), m=m, t=t); w.boxn([(lw / 2, 0, z) for z in (f / 2, h - f / 2, h * .45)], (lw - 2 * f, .030, f), m=m, t=t); n = int(h / w.st.pick(.052, .052, .10) / (1, 2, 6)[w.lod]); z = f * 1.2 + (np.arange(n) + .5) / n * (h - 2.4 * f); z = z[np.abs(z - h * .45) > f * .6]; w.boxn(np.c_[np.full(len(z), lw / 2), 0 * z, z], (lw - 2 * f, .008 * w.th, .050 * w.th), rotm('x', 38), m=m, t=t, b=0)
    elif kind == 'panel':
        f = .075 * w.th; w.boxn([(f / 2, 0, h / 2), (lw - f / 2, 0, h / 2)], (f, .036, h), m=m, t=t); zs = [f / 2, h * .36, h * .70, h - f / 2] if h > 1.3 else [f / 2, h * .5, h - f / 2]; w.boxn([(lw / 2, 0, z) for z in zs], (lw - 2 * f, .034, f), m=m, t=t)
        for a, b in zip(zs[:-1], zs[1:]): w.box((lw / 2, .002, (a + b) / 2), (lw - 2 * f + .01, .014, b - a - f + .01), m=m, t=np.asarray(t) * .92); w.box((lw / 2, -.004 * out + .002, (a + b) / 2), (lw - 3.6 * f, .022, b - a - 2.6 * f), m=m, t=t, b=.008)
    else:
        n = max(2, round(lw / .15 / w.st.pick(1, 1, 1.5))); e = np.linspace(0, lw, n + 1); w.boxn([((a + b) / 2, 0, h / 2) for a, b in zip(e[:-1], e[1:])], (lw / n - .004, th, h), m=m, t=t); zz = [h * .16, h * .84] + ([h * .5] if h > 1.5 else []); w.boxn([(lw / 2, out * (th * .5 + .010), z) for z in zz], (lw * .94, .022 * w.th, .07 * w.th), m=m, t=np.asarray(t) * .9)
        if w.mk(0): a = (lw * .06, out * (th * .5 + .008), h * .20); b = (lw * .94, out * (th * .5 + .008), h * .80 if h < 1.5 else h * .47); w.beam(a, b, .016 * w.th, .055 * w.th, up=(1, 0, 0), roll=90, m=m, t=np.asarray(t) * .9)
    if w.mk(0): w.boxn([(lw * .20, -out * (th * .5 + .003), z) for z in (h * .16, h * .84)], (lw * .40, .006, .030 * w.th), m='steel', t=(.55, .5, .48), b=.001); w.boxn([(0, -out * th * .5, z) for z in (h * .16, h * .84)], (.018, .024, .09), m='steel', t=(.5, .45, .42), b=.002); w.box((lw * .90, -out * (th * .5 + .012), h * .5), (.014, .022, .09), m='steel', t=(.6, .55, .5), b=.002)
def frame_(w, xa, xb, za, zb, d=.10, f=.075, sill=True, m=None, t=(1, 1, 1)):
    f = f * w.th; w.boxn([(xa - f * .30, .012, (za + zb) / 2), (xb + f * .30, .012, (za + zb) / 2)], (f, d, zb - za), m=m, t=t); w.box(((xa + xb) / 2, .010, zb + f * .35), (xb - xa + f * 2.0, d + .02, f), m=m, t=t)
    if sill: w.box(((xa + xb) / 2, -.008, za - f * .30), (xb - xa + f * 2.4, d + .06, f * .8), m=m, t=t)
def warm(w, xa, xb, za, zb, y=.30, dark=False):
    """what one sees through a window: lamp-lit cloth in the stylish set, darkness in the horror set, a half curtain in daylight"""
    if w.k == 'S': w.box(((xa + xb) / 2, y, (za + zb) / 2), (xb - xa + .16, .02, zb - za + .16), m='glow', b=0, j=0)
    elif w.k == 'H': w.box(((xa + xb) / 2, y, (za + zb) / 2), (xb - xa + .5, .02, zb - za + .5), t=(.12, .11, .11), b=0)
    if w.k != 'H' and w.mk(1):
        c = [(.80, .30, .24), (.35, .50, .52), (.85, .78, .62), (.72, .55, .32)][w.g.integers(0, 4)] if w.k == 'N' else (.95, .55, .42); n = 14; u = np.linspace(0, 1, n * 2 + 1); a = xa + .02 + (xb - xa) * u * .42; yy = y - .06 + .014 * np.sin(u * n * np.pi); P = np.stack([np.stack([a, yy, np.full(len(a), z)], 1) for z in (zb - .04, za + .06)], 1); q = grid(P, 'cloth'); q = q if normals(q)[:, 1].sum() < 0 else q.flip(); w.add(q.tint(c), q.mv(0, .002, 0).flip().tint(c)); w.box(((xa + xb) / 2, y - .06, zb - .03), (xb - xa, .012, .012), b=0)
def window(w, xa, xb, za, zb, ang=(105, 110), shut='board', bars=5, t=(1, 1, 1), st_=None, m=None, inside=True, ledge=False):
    """framed window with a pair of shutters, in a wall whose outer face is y=0. ang: opening angles, None = no leaf"""
    frame_(w, xa, xb, za, zb, t=t, m=m); lw = (xb - xa) / 2 - .004; h = zb - za - .012; H = w.k == 'H'
    for i, a in enumerate(ang):
        if a is None: continue
        if H: a = a * (.2 + .9 * w.g.random()); 
        if H and w.g.random() < .22: continue
        with w.at(xa + .004 if i == 0 else xb - .004, -.052, za + .006, -a if i == 0 else 180 + a, 0, (w.g.normal() * 5 if H and w.g.random() < .4 else 0)): leafd(w, lw, h, shut, 1 if i == 0 else -1, st_ or t, m)
    if bars and w.mk(1):
        n = bars if w.k != 'S' else max(2, round(bars * .6)); x = xa + (np.arange(n) + 1) / (n + 1) * (xb - xa); k = np.ones(n, bool) if not H else w.g.random(n) > .25; w.boxn(np.c_[x, np.full(n, .02), np.full(n, (za + zb) / 2)][k], (.022 * w.th, .022 * w.th, zb - za), rotm('z', 45), m=m, t=t); w.box(((xa + xb) / 2, .02, za + (zb - za) * .5), (xb - xa, .014, .03 * w.th), m=m, t=t)
    if inside: warm(w, xa, xb, za, zb)
def door(w, xa, xb, z0, z1, ang=(95, 95), kind='panel', t=(1, 1, 1), m=None, inside=True, lt=None):
    frame_(w, xa, xb, z0, z1, .12, .09, False, m=m, t=t); w.box(((xa + xb) / 2, .0, z0 + .03), (xb - xa + .1, .16, .06), m=m, t=t); lw = (xb - xa) / (2 if len(ang) > 1 else 1) - .004
    for i, a in enumerate(ang):
        if a is None: continue
        a = a * (1 if w.k != 'H' else .3 + .6 * w.g.random())
        with w.at(xa + .004 if i == 0 else xb - .004, .03, z0 + .065, a if i == 0 else 180 - a, 0, w.g.normal() * 1.5 if w.k == 'H' else 0): leafd(w, lw, z1 - z0 - .075, kind, -1 if i == 0 else 1, lt or t, m)
    if inside and w.k != 'N': warm(w, xa, xb, z0 + .06, z1, 1.4) if w.k == 'S' else w.box(((xa + xb) / 2, 1.2, (z0 + z1) / 2), (xb - xa + 1.2, .02, z1 - z0 + .4), t=(.10, .10, .10), b=0)
def rail(w, a, b, h=.85, kind='x', post=1.6, t=(1, 1, 1), ends=(True, True), m=None, low=.10, pw=.08):
    """railing from a to b (points on the floor)"""
    a, b = np.array(a, float), np.array(b, float); L = np.linalg.norm(b - a); az = math.degrees(math.atan2(b[1] - a[1], b[0] - a[0])); sl = math.degrees(math.asin(np.clip((b[2] - a[2]) / L, -1, 1))); g = w.g; H = w.k == 'H'; k = w.th; n = max(1, round(L / post)); X = np.linspace(0, L, n + 1)
    with w.at(*a, az, 0, -sl):
        X_ = X[(0 if ends[0] else 1):(len(X) if ends[1] else -1)]; w.boxn(np.c_[X_, 0 * X_, np.full(len(X_), h / 2 + .02)], (pw * k, pw * k, h + .06), None if not sl else rotm('y', sl), m=m, t=t); w.box((L / 2, 0, h), (L + .06, .09 * k, .045 * k), m=m, t=t); w.box((L / 2, 0, low), (L, .045 * k, .055 * k), m=m, t=t); z0, z1 = low + .03 * k, h - .025 * k; q = z1 - z0
        if kind == 'x':                                                        # crossed laths, as on the balconies of the village street
            sp = w.st.pick(.24, .24, .42) * (1, 1.5, 3)[w.lod]; N = max(1, round(L / sp)); c = (np.arange(N) + .5) / N * L
            for s in (-1, 1): r = math.atan2(q, sp * 1.0) ; kp = np.ones(N, bool) if not H else g.random(N) > .16; w.boxn(np.c_[c, np.full(N, s * .008 * k), np.full(N, (z0 + z1) / 2)][kp], (math.hypot(q, sp * .92), .013 * k, .036 * k), rotm('y', -s * math.degrees(r)), m=m, t=t, b=w.bv * .4)
        elif kind in ('bal', 'turned', 'slat'):
            sp = {'bal': .115, 'turned': .16, 'slat': .15}[kind] * w.st.pick(1, 1, 1.5) * (1, 2, 5)[w.lod]; N = max(1, round(L / sp)); c = (np.arange(N) + .5) / N * L; kp = np.ones(N, bool) if not H else g.random(N) > .2; c = c[kp]; c = c[np.min(np.abs(c[:, None] - X[None]), 1) > .045 * k]
            if kind == 'turned' and w.mk(1): r = .017 * k; u = loft([(r, 0), (r, q * .14), (r * 1.6, q * .18), (r * .8, q * .24), (r * 1.7, q * .42), (r * .9, q * .60), (r * 1.5, q * .74), (r * .8, q * .80), (r, q * .86), (r, q)], 'circle', n=(9, 9)[w.lod > 0], m=m or w.m, r=0, cap=False).uvswap(); w.add(arr(u, None, np.c_[c, 0 * c, np.full(len(c), z0)], None, w.tn(len(c), .15, t)))
            else: w.boxn(np.c_[c, 0 * c, np.full(len(c), (z0 + z1) / 2)], ((.030 if kind == 'bal' else .095) * k, (.030 if kind == 'bal' else .018) * k, q), m=m, t=t, b=w.bv * .5)
        elif kind in ('bars', 'mid'): w.boxn([(L / 2, 0, z0 + q * f) for f in ((.33, .66) if kind == 'bars' else (.45,))], (L, .03 * k, .05 * k), m=m, t=t)
        elif kind == 'cut':                                                    # sawn boards with a waisted outline
            sp = .17 * w.st.pick(1, 1, 1.4) * (1, 2, 4)[w.lod]; N = max(1, round(L / sp)); c = (np.arange(N) + .5) / N * L; hw = sp * .47; zz = np.linspace(0, 1, 13); ww = hw * (1 - .55 * np.exp(-((zz - .30) / .09) ** 2) - .55 * np.exp(-((zz - .70) / .09) ** 2)); u = prism(np.r_[np.c_[ww, z0 + zz * q], np.c_[-ww, z0 + zz * q][::-1]], .018 * k, .003, m or w.m).uvswap(); kp = np.ones(N, bool) if not H else g.random(N) > .15; c = c[kp]; w.add(arr(u, None, np.c_[c, 0 * c, 0 * c], None, w.tn(len(c), .16, t), g.random((len(c), 2))))
def deck(w, x0, x1, y0, y1, z, bw=.16, th=.03, along='x', joist=.55, beam=1.8, jh=.11, bh=.18, t=(1, 1, 1), m=None, under=True, skip=None, lose=None):
    """floor whose top lies at z: single boards on joists on beams. skip(x, y) -> True leaves a board out"""
    k = w.th; bw = bw * w.st.pick(1, 1, 1.5) * (1, 1.8, 6)[w.lod]; ax = along == 'x'; u0, u1, v0, v1 = (x0, x1, y0, y1) if ax else (y0, y1, x0, x1); n = max(1, round((v1 - v0) / bw)); b = (v1 - v0) / n; g = w.g; C, S = [], []; lose = w.st.pick(0, .06, 0) if lose is None else lose * w.st.pick(0, 1, 0)
    for i in range(n):
        v = v0 + (i + .5) * b; cuts = [u0, u1] if u1 - u0 < 3.2 else [u0, u0 + (u1 - u0) * (.35 + .3 * ((i * .618) % 1)), u1]
        for a, c in zip(cuts[:-1], cuts[1:]):
            if g.random() < lose or (skip and skip(*((a + c) / 2, v) if ax else (v, (a + c) / 2))): continue
            e = .012 * g.random(); u = (a + c) / 2; C.append((u, v, z - th * k / 2 + g.normal() * w.st.pick(.001, .004, 0)) if ax else (v, u, z - th * k / 2 + g.normal() * w.st.pick(.001, .004, 0))); S.append((c - a - .004 + e, b - .006, th * k) if ax else (b - .006, c - a - .004 + e, th * k))
    if C: w.boxn(C, S, m=m, t=t)
    if under:
        N = max(2, round((u1 - u0) / joist) + 1); q = np.linspace(u0 + .06, u1 - .06, N); zc = z - th * k - jh * k / 2; w.boxn([(a, (v0 + v1) / 2, zc) if ax else ((v0 + v1) / 2, a, zc) for a in q], (.05 * k, v1 - v0 + .04, jh * k) if ax else (v1 - v0 + .04, .05 * k, jh * k), m=m, t=np.asarray(t) * .9)
        if beam: N = max(2, round((v1 - v0) / beam) + 1); q = np.linspace(v0 + .10, v1 - .10, N); zc = z - th * k - jh * k - bh * k / 2; w.boxn([((u0 + u1) / 2, a, zc) if ax else (a, (u0 + u1) / 2, zc) for a in q], (u1 - u0 + .24, .12 * k, bh * k) if ax else (.12 * k, u1 - u0 + .24, bh * k), m=m, t=np.asarray(t) * .9)
def post(w, x, y, z0, z1, s=.17, rnd=False, pad=True, t=(1, 1, 1), m=None):
    s = s * w.st.pick(1, 1, 1.22)
    if pad: ph = .20 if z0 < .02 else 0.; q = loft([(s * .98, 0), (s * .98, .04), (s * .78, ph - .02), (s * .74, ph)], 'square', b=.03, m='concrete', r=0).tint((.80, .78, .74)) if ph else None; w.add(None if q is None else q.rot('z', w.g.normal() * 3).mv(x, y, z0)); z0 = z0 + ph - .01
    if rnd: r = s / 2; n = (14, 9, 9)[w.lod]; h = z1 - z0; q = loft([(r * 1.06, 0), (r * 1.02, h * .35), (r * .96, h * .7), (r * .92, h)], 'circle', n=n, m=m or w.m, r=0).uvswap().tint(w.tn(1, .15, t)[0]); q = q.map(lambda v: v + np.c_[vnoise(v * [0, 0, 1] + [x * 9, y * 9, 0], .8, 3, 1), vnoise(v * [0, 0, 1] + [x * 9, y * 9, 0], .8, 4, 1), 0 * v[:, 0]] * w.st.pick(.02, .035, .0)); w.add(q.mv(x, y, z0))
    else: w.box((x, y, (z0 + z1) / 2), (s, s, z1 - z0), t=t, m=m, b=.014 * w.st.bev, j=.12)
def stair(w, wd, z0, z1, run, rails=(True, True), kind='bars', t=(1, 1, 1), h=.8, n=None, m=None, closed=False):
    """open wooden stair rising towards +y from the origin of the frame"""
    k = w.th; H = z1 - z0; n = n or max(2, round(H / .19)); r = H / n
    for s in (-1, 1): w.beam((s * (wd / 2 - .025), -.10, z0 + .02), (s * (wd / 2 - .025), run + .04, z1 - .05), .05 * k, .21 * k, m=m, t=t)
    i = np.arange(n - 1) + 1; q = np.c_[0 * i, run * i / n + run / n * .5 - .03, z0 + r * i - .02 * k]; kp = np.ones(len(i), bool) if w.k != 'H' else w.g.random(len(i)) > .18; w.boxn(q[kp], (wd - .06, max(run / n + .03, .24), .038 * k), m=m, t=t, j=.2)
    if closed: q[:, 1] += run / n * .5 + .02; q[:, 2] -= r / 2; w.boxn(q, (wd - .1, .02, r), m=m, t=np.asarray(t) * .8)
    for s, on in zip((-1, 1), rails):
        if on: rail(w, (s * (wd / 2 + .0), run * .06, z0 + H * .06), (s * (wd / 2 + .0), run * .97, z0 + H * .97), h, kind, 1.7, t, m=m, low=.38)
# ================================================================== roofs
class Slope:
    """one roof plane: profile cv (k,2: x outward, z) from the ridge to the eave, y between lo(x) and hi(x)"""
    def __init__(s, w, cv, lo, hi, seed=0, holes=None):
        s.cv = np.asarray(cv, float); f = lambda q: q if callable(q) else (lambda x: np.full(np.shape(x), float(q))); s.lo, s.hi = f(lo), f(hi); s.l = np.r_[0, np.linalg.norm(np.diff(s.cv, axis=0), axis=1).cumsum()]; s.L = s.l[-1]; s.seed = seed; s.H = w.k == 'H'; s.thr = .30 if holes is None else holes
    def at(s, q): return np.stack([np.interp(q, s.l, s.cv[:, 0]), np.interp(q, s.l, s.cv[:, 1])], -1)
    def T(s, q): e = min(.12, s.L * .1); return nz(s.at(np.clip(np.asarray(q) + e, 0, s.L)) - s.at(np.clip(np.asarray(q) - e, 0, s.L)))
    def P(s, q, y, n=0.): """point at arc length q, along-eave y, n above the surface"""; p = s.at(q); t = s.T(q); return np.stack([p[..., 0] - t[..., 1] * n, np.broadcast_to(y, p[..., 0].shape), p[..., 1] + t[..., 0] * n], -1)
    def hole(s, x, y): return vnoise(np.stack([x * .5, y * .5, 0 * x + s.seed * 3.7], 1), 1., s.seed + 11, 2) > s.thr if s.H else np.zeros(len(x), bool)
    def R(s, q):
        t = s.T(q); R = np.zeros(t.shape[:-1] + (3, 3)); R[..., 1, 0] = -1; R[..., 0, 1] = t[..., 0]; R[..., 2, 1] = t[..., 1]; R[..., 0, 2] = -t[..., 1]; R[..., 2, 2] = t[..., 0]; return R
    def clip(s, y, n=60): q = np.linspace(0, s.L, n); x = s.at(q)[:, 0]; k = (s.lo(x) <= y + 1e-6) & (s.hi(x) >= y - 1e-6); return (q[k][0], q[k][-1]) if k.any() else None
def tileunit(shape, w, l, th, m, ex):
    if shape == 'dia': b = np.array([[-w, l - ex * .55], [-w * .5, l - ex * .20], [0, l + ex * .10], [w * .5, l - ex * .20], [w, l - ex * .55]])
    elif shape == 'rnd': a = np.linspace(-1, 1, 7); b = np.stack([a * w, l - ex * .30 + (1 - np.abs(a) ** 2.3) * ex * .36], 1)
    else: b = np.array([[-w, l], [w * .1, l + .004], [w, l - .001]])
    k = len(b); lift = th * 1.2; c = th * .4; V = np.concatenate([np.c_[b[:, 0], np.full(k, -l * 1.55), np.zeros(k)], np.c_[b[:, 0] * .97, b[:, 1] - c, np.full(k, lift)], np.c_[b, np.full(k, lift - c)], np.c_[b, np.full(k, lift - th)]]); F = [[a * k + i, (a + 1) * k + i, (a + 1) * k + i + 1, a * k + i + 1] for a in range(3) for i in range(k - 1)] + [[0, 3 * k, 2 * k, k], [k - 1, 2 * k - 1, 3 * k - 1, 4 * k - 1]]; p = Part(V, F, m=mid(m)); p = p.cp(uv=V[np.array(F)][..., [1, 0]] + V[np.array(F)][..., [2, 2]] * [1, 0]); n = normals(p)[k:2 * k, 2].sum(); return p if n > 0 else p.flip()
def covertile(w, S, m='cementtile', size=(.225, .25, .016), shape='sq', t=(1, 1, 1), under=True, mossy=.3):
    st = w.st; g = w.g; tw, ex, th = size if st.k != 'S' else (.40, .42, .045); shape = shape if st.k != 'S' else 'rnd'
    if w.lod: k = (9, 5)[w.lod - 1]; q = np.linspace(0, S.L, k); x = S.at(q)[:, 0]; P = np.stack([S.P(q, S.lo(x), .02), S.P(q, S.hi(x), .02)], 1); u = np.stack([np.stack([q, S.lo(x)], 1), np.stack([q, S.hi(x)], 1)], 1); p = grid(P, m, u).tint(t); p = p if normals(p)[:, 2].sum() > 0 else p.flip(); w.add(p, p.mv(0, 0, -.045).flip().tint((.6, .6, .6))); return
    nr = max(2, round(S.L / ex)); ex = S.L / nr; Q, Y, I = [], [], []
    for r in range(nr):
        q = (r + .5) * ex; x = S.at(q)[0]; a, b = float(S.lo(x)), float(S.hi(x))
        if b - a < tw * .5: continue
        n = max(1, round((b - a) / tw)); y = a + (np.arange(n + (r % 2)) + (.5 if r % 2 == 0 else 0)) * (b - a) / n; y = np.clip(y, a + tw * .30, b - tw * .30); Q.append(np.full(len(y), q)); Y.append(y); I.append(np.full(len(y), r))
    Q, Y, I = map(np.concatenate, (Q, Y, I)); n = len(Q); P = S.P(Q, Y); lost = (S.hole(P[:, 0], P[:, 1]) | (g.random(n) < .02)) if S.H else np.zeros(n, bool); sl = np.abs(g.normal(size=n)) * st.pick(.006, .025, .003); yaw = g.normal(size=n) * st.pick(.7, 2.2, .3); big = g.random(n) < st.pick(.004, .05, 0); yaw[big] *= 7; sl[big] += st.pick(.01, .06, 0)
    P = S.P(Q + sl, Y, g.random(n) * st.pick(.004, .010, .0)); R = S.R(Q) @ rots('z', yaw) @ rots('x', g.normal(size=n) * st.pick(.5, 1.6, .2)); col = w.tn(n, .24, np.asarray(t) / w.t0) * (1 + .22 * vnoise(np.stack([Y * .9, Q * .22, 0 * Q + S.seed], 1), 1., 5, 2))[:, None]; dk = g.random(n) < .10; col[dk] *= st.pick(.66, .66, .92); k = ~lost; pn = vnoise(np.stack([Y * .55, Q * .55, 0 * Q + S.seed * 1.7], 1), 1., 9, 2) + .10 * g.random(n)
    if st.k == 'N': col[pn > .47] *= [1.34, 1.24, 1.14]                          # patches of newer tiles
    if st.k == 'S': col[g.random(n) < .07] *= [.79, .60, 1.15]
    w.add(arr(tileunit(shape, tw * .488, ex * .5, th, m, ex), R[k], P[k], None, col[k], g.random((n, 2))[k] * 3))
    if under:                                                                  # what one sees from below, open where tiles are gone
        nc = max(2, round((S.hi(S.cv[-1, 0]) - S.lo(S.cv[-1, 0])) / .5)); q = np.linspace(0, S.L, max(3, nr // 2 + 1)); x = S.at(q)[:, 0]; f = np.linspace(0, 1, nc + 1); G = np.stack([S.P(q, S.lo(x) + (S.hi(x) - S.lo(x)) * a, -.006) for a in f], 1); u = np.stack(np.meshgrid(q, f * (S.hi(S.cv[-1, 0]) - S.lo(S.cv[-1, 0])), indexing='ij'), -1); p = grid(G, m, u); p = p if normals(p)[:, 2].sum() < 0 else p.flip(); c = p.v[p.f].mean(1); h = ~S.hole(c[:, 0], c[:, 1]); w.add(p.cp(f=p.f[h], uv=p.uv[h], m=p.m[h]).tint((.62, .58, .54)))
    if mossy and w.k != 'S':
        n = int(S.L * (S.hi(S.cv[-1, 0]) - S.lo(S.cv[-1, 0])) * mossy * st.pick(2.4, 4.0, 0)); q = np.where(g.random(n) < .6, S.L - .55 * g.random(n) ** 1.6, S.L * g.random(n)); q = (np.floor(q / ex) + .98) * ex; q = np.minimum(q, S.L - .01); x = S.at(q)[:, 0]; y = S.lo(x) + (S.hi(x) - S.lo(x)) * g.random(n); h = ~S.hole(x, y) & (vnoise(np.stack([y * .5, q * .35, 0 * q + S.seed], 1), 1., 21, 2) > .14); moss(w, S.P(q, y, .012)[h], .085, flat=.26)
def coverzinc(w, S, t=(1, 1, 1), len_=2.0, wide=.72, m='zinc'):
    """corrugated sheets with waves, laps, screws, rust; the horror version curls up and loses sheets"""
    st = w.st; g = w.g; pit = st.pick(.076, .076, .17); amp = st.pick(.0095, .0095, .024); a0, a1 = float(S.lo(S.cv[-1, 0])), float(S.hi(S.cv[-1, 0])); nc = max(1, round((a1 - a0) / wide)); wd = (a1 - a0) / nc; nr = max(1, round(S.L / len_)); ln = S.L / nr; ny = max(2, int(round(wd / pit)) * (4, 2, 0)[w.lod] + 1); ny = max(ny, 2); curve = len(S.cv) > 2
    for j in range(nc):
        for i in range(nr):
            qa, qb = i * ln - (.14 if i else 0), (i + 1) * ln; qa = max(qa, 0); y0, y1 = a0 + j * wd - .03, a0 + (j + 1) * wd + .035; y0, y1 = max(y0, a0 - .03), min(y1, a1 + .03); yc, qc = (y0 + y1) / 2, (qa + qb) / 2; pc = S.P(np.array([qc]), yc)
            if S.H and (S.hole(pc[:, 0], pc[:, 1])[0] or g.random() < .05): continue
            q = np.linspace(qa, qb, (4 if not S.H else 6) if curve or S.H else 3) if w.lod == 0 else np.array([qa, qb]); y = np.linspace(y0, y1, ny); x = S.at(q)[:, 0]; Y = np.clip(y[None], S.lo(x)[:, None] - .03, S.hi(x)[:, None] + .03); h = amp * np.cos(2 * np.pi * (y - a0) / pit)[None] * (1 if w.lod < 2 else 0) + .004 + .004 * (j % 2) + np.linspace(.0, .012, len(q))[:, None] * (1 if nr > 1 else .3); s, ro = g.normal() * st.pick(.012, .05, 0), g.normal() * st.pick(.002, .012, 0)
            if S.H and g.random() < .5: e = g.choice([-1, 1]); u = np.clip((e * (y - yc) / (y1 - y0) + .5), 0, 1)[None] * np.linspace(0, 1, len(q))[:, None]; h = h + u ** 2.5 * (.10 + .28 * g.random())
            Q2 = np.clip(q + s, 0, S.L + .06); G = np.stack([S.P(Q2 + ro * (yy - yc), Y[:, a], h[:, a]) for a, yy in enumerate(y)], 1); uv = np.stack(np.broadcast_arrays(q[:, None], y[None] * 1.), -1) + g.random(2) * 2; up = grid(G, m, uv); up = up if normals(up)[:, 2].sum() > 0 else up.flip(); tc = w.tn(1, .16, np.asarray(t) / w.t0)[0]; tc = tc * (np.array([.78, .60, .48]) if g.random() < st.pick(.16, .4, 0) else 1); G2 = G - np.array([0, 0, .0035 * w.th ** 3]); dn = grid(G2, m, uv); dn = dn.flip() if normals(dn)[:, 2].sum() > 0 else dn; w.add(up.tint(tc), dn.tint(tc * .7))
            if w.mk(0):
                for e in (0, -1): E = grid(np.stack([G[e], G2[e]], 0), m, np.stack([uv[e], uv[e] + [.004, 0]], 0)); E = E if (normals(E)[:, 0].sum() > 0) == (e == -1) else E.flip(); w.add(E.tint(tc))
    if w.mk(0):                                                                # screws with caps on the wave tops above each batten
        a_ = np.arange(6) * np.pi / 3; cap = grid(np.stack([np.stack([np.cos(a_) * r_, np.sin(a_) * r_, np.full(6, z_)], 1) for r_, z_ in ((.013, 0), (.007, .006), (.0055, .013))], 1), 'steel', wu=True) + ngon(np.stack([np.cos(a_) * .0055, np.sin(a_) * .0055, np.full(6, .013)], 1), 'steel'); q = S.L - np.arange(.12, S.L, .82); y = np.arange(a0 + pit * 2, a1, pit * st.pick(4, 4, 2)); QQ, YY = [e.ravel() for e in np.meshgrid(q, y, indexing='ij')]; x = S.at(QQ)[:, 0]; k = (S.lo(x) < YY) & (S.hi(x) > YY) & ~S.hole(x, YY); QQ, YY = QQ[k], YY[k]; w.add(arr(cap.sc(w.th), S.R(QQ), S.P(QQ, YY, amp + .010), None, np.tile((.7, .62, .55), (len(QQ), 1))))
def coverthatch(w, S, t=(1, 1, 1), thick=.13, dens=1.):
    """grass thatch: rows of overlapping bundles with loose stalks at the edge"""
    st = w.st; g = w.g; ex = st.pick(.17, .20, .30) * (1, 1.6, 3.5)[w.lod] / dens; L = ex * st.pick(3.4, 3.0, 1.9); wd = st.pick(.085, .095, .30) * (1, 1.8, 4)[w.lod] / dens ** .5
    def tuft(seed):
        q = np.random.default_rng(seed); k = 4 if w.lod == 0 else 2; a = np.linspace(-1, 1, k); hw = wd * .72; z = .012 + thick * .16 * (1 - a * a)
        if st.k == 'S': k = 7; a = np.linspace(-1, 1, k); e = np.stack([a * hw * .98, L * (1 - .42 * np.abs(a) ** 2.2), .055 * (1 - .5 * a * a)], 1); top = np.c_[a * hw * .9, np.zeros(k), 0 * a]; md = np.c_[a * hw, np.full(k, L * .5), .05 * (1 - .4 * a * a)]; lo = e - [0, .01, .05]; P = np.stack([top, md, e, lo], 0); return grid(P, 'straw', np.stack([P[..., 1], P[..., 0]], -1)).tint((1, 1, 1))
        top = np.c_[a * hw * .8, np.zeros(k), 0 * a]; md = np.c_[a * hw, np.full(k, L * .62), z]; e = np.c_[a * hw * (1.0 + .10 * q.random(k)), L * (.90 + .16 * q.random(k)), z * .8]; P = np.stack([top, md, e], 0); p = grid(P, 'straw', np.stack([P[..., 1], P[..., 0]], -1)); T = []
        if w.lod == 0:
            for i in range(5): x = (q.random() * 2 - 1) * hw; l = L * (.13 + .22 * q.random()); d = (q.random() - .5) * .06; b = .006 + .006 * q.random(); T.append(Part([(x - b, L * .86, z.mean() * .9), (x + b, L * .86, z.mean() * .9), (x + d, L * .9 + l, z.mean() * (.2 + .9 * q.random()))], [[0, 1, 2, -1]], [[[0, 0], [.012, 0], [.006, l], [0, 0]]], mid('straw')))
        return join([p] + [e if normals(e)[0, 2] > 0 else e.flip() for e in T])
    U = [(lambda p: p if normals(p)[:, 2].sum() > 0 else p.flip())(tuft(i)) for i in range(4)]; nr = max(2, round((S.L - L * .55) / ex)); Q, Y, N = [], [], []; q0 = np.linspace(0, S.L - L * .93, nr)
    for r, q in enumerate(np.r_[q0, [S.L - L * .97] * (0 if w.lod or st.k == 'S' else 2)]):
        x = S.at(q + L * .6)[0]; a, b = float(S.lo(x)), float(S.hi(x)); n = max(1, round((b - a) / wd)); y = a + (np.arange(n) + .5 + (g.random(n) - .5) * st.pick(.9, 1.4, .1)) * (b - a) / n; Q.append(q + g.normal(size=n) * ex * st.pick(.13, .3, .0)); Y.append(np.clip(y, a, b)); N.append(np.full(n, .0 if r < nr else -.035 * (r - nr + 1)))
    Q, Y, N = map(np.concatenate, (Q, Y, N)); Q = np.clip(Q, 0, S.L); n = len(Q); P = S.P(Q, Y, N); x = P[:, 0]; k = ~S.hole(x, Y) if S.H else np.ones(n, bool); R = S.R(np.clip(Q + L * .4, 0, S.L)) @ rots('z', g.normal(size=n) * st.pick(4, 9, 1)) @ rots('x', 2 + g.normal(size=n) * st.pick(1.5, 4, .2)); c = w.tn(n, .24, np.asarray(t) / w.t0) * (1 + .18 * vnoise(np.stack([Y, Q * .5, 0 * Q], 1), 1.2, 6, 2))[:, None]; v = g.integers(0, 4, n)
    for i in range(4): e = k & (v == i); w.add(arr(U[i], R[e], P[e], None, c[e], g.random((n, 2))[e]))
    q = np.linspace(0, S.L - .05, 9 if not w.lod else 4); nc = max(2, round((S.hi(S.cv[-1, 0]) - S.lo(S.cv[-1, 0])) / .45)) if S.H else 2; f = np.linspace(0, 1, nc + 1); x = S.at(q)[:, 0]
    for off, up in ((.0, True), (-thick * .35, False)):                        # body of the thatch, closed above and below
        G = np.stack([S.P(q, S.lo(x) + (S.hi(x) - S.lo(x)) * a, off) for a in f], 1); u = np.stack(np.broadcast_arrays(q[:, None], (f * 6)[None]), -1); p = grid(G, 'straw', u); p = p if (normals(p)[:, 2].sum() > 0) == up else p.flip(); c = p.v[p.f].mean(1); h = ~S.hole(c[:, 0], c[:, 1]); w.add(p.cp(f=p.f[h], uv=p.uv[h], m=p.m[h]).tint(np.asarray(t) * (.75 if up else .55)))
    for e in (0, 1):                                                           # finished gable edges: a rolled bundle
        q = np.linspace(.02, S.L - .04, 10 if not w.lod else 4); x = S.at(q)[:, 0]; y = (S.lo, S.hi)[e](x); w.add(tube(S.P(q, y + (.02 if e == 0 else -.02), -.012), thick * .30, (8, 5, 4)[w.lod], 'straw').tint(np.asarray(t) * .85))
def underroof(w, S, raf=.65, rs=(.05, .10), bat=.24, bs=(.035, .025), off=.012, purl=(), ps=(.09, .13), t=(.92, .9, .88), m=None, round_=False):
    """battens, rafters and purlins, seen from below and at the eaves"""
    k = w.th; g = w.g; y0, y1 = float(np.min(S.lo(S.cv[:, 0]))), float(np.max(S.hi(S.cv[:, 0]))); d1 = off + bs[1] * k / 2; d2 = off + bs[1] * k + rs[1] * k / 2; d3 = off + bs[1] * k + rs[1] * k + ps[1] * k / 2
    if w.mk(1):
        n = max(2, round((S.L - .08) / (bat * w.st.pick(1, 1, 1.7) * (1, 2)[w.lod > 0]))); q = np.linspace(.05, S.L - .05, n + 1)
        for a in q:
            x = S.at(a)[0]; lo, hi = float(S.lo(x)) + .02, float(S.hi(x)) - .02
            if hi - lo > .1 and not (S.H and g.random() < .10):
                if round_: w.add(pole((*S.P(a, lo, -d1),), (*S.P(a, hi, -d1),), bs[0] * k / 2, 6, 0, w.lod).tint(w.tn(1, .2, (1, 1, 1))[0]))
                else: w.run(S.P(a, lo, -d1), S.P(a, hi, -d1), bs[0] * k, bs[1] * k, b=0, t=t, m=m, up=(-S.T(a)[1], 0, S.T(a)[0]))
    n = max(1, round((y1 - y0 - .12) / (raf * w.st.pick(1, 1, 1.35)))); ns = 1 if len(S.cv) < 3 else (5, 3, 2)[w.lod]
    for y in np.linspace(y0 + .06, y1 - .06, n + 1):
        c = S.clip(y)
        if c is None or c[1] - c[0] < .25 or (S.H and g.random() < .06): continue
        q = np.linspace(c[0], c[1] - .03, ns + 1); P = S.P(q, y, -d2)
        if round_: w.add(pole(P[0], P[-1], rs[0] * k / 2, 8, .5, w.lod).tint(w.tn(1, .2, (1, 1, 1))[0]))
        else:
            for a, b in zip(P[:-1], P[1:]): w.beam(a, b, rs[0] * k, rs[1] * k, ext=.006 if ns > 1 else 0, t=t, m=m, **({'b': 0} if ns > 1 else {}))
    for a in purl:
        x = S.at(a)[0]; lo, hi = float(S.lo(x)) + .03, float(S.hi(x)) - .03
        if hi - lo > .2:
            if round_: w.add(pole(S.P(a, lo, -d3), S.P(a, hi, -d3), ps[0] * k / 2, 9, .5, w.lod).tint(w.tn(1, .2, (1, 1, 1))[0]))
            else: w.run(S.P(a, lo, -d3), S.P(a, hi, -d3), ps[0] * k, ps[1] * k, t=t, m=m)
    return d3 + ps[1] * k / 2
def fascia(w, S, h=.16, th=.024, drop=.03, t=(1, 1, 1), m=None):
    x = S.cv[-1, 0]; w.run(S.P(S.L, float(S.lo(x)), 0) + [th * .3, 0, -h / 2 - drop + .03], S.P(S.L, float(S.hi(x)), 0) + [th * .3, 0, -h / 2 - drop + .03], th * w.th, h * w.st.pick(1, 1, 1.15), t=t, m=m)
def barge(w, S, y, face=-1, h=.20, th=.030, lift=.045, t=(1, 1, 1), cap=True, m=None, ext=.05, a0=0.):
    """bargeboard along the slope at the gable plane y; face -1 looks to -y"""
    n = 1 if len(S.cv) < 3 else (8, 4, 2)[w.lod]; q = np.linspace(a0, S.L, n + 1); h = h * w.st.pick(1, 1, 1.25); P = S.P(q, y + face * th * w.th / 2, lift - h / 2); P[-1] += (P[-1] - P[-2]) / np.linalg.norm(P[-1] - P[-2]) * ext
    if n == 1: w.beam(P[0], P[1], th * w.th, h, t=t, m=m)
    else: w.add(sweep(P, rect(th * w.th, h, w.bv), m or w.m, up=(0, 0, 1)).tint(w.tn(1, .1, t)[0]))
    if cap: Q = P + (S.P(q, 0, h / 2 + .012 * w.th) - S.P(q, 0, 0)) * [1, 0, 1]; w.add(sweep(Q + [0, -face * .02, 0], rect(.09 * w.th, .022 * w.th, w.bv * .7), m or w.m, up=(0, 0, 1)).tint(w.tn(1, .1, np.asarray(t) * .9)[0]))
def ridgecap(w, a, b, kind='cementtile', r=.10, t=(1, 1, 1), sag=0.):
    """caps over a ridge or hip line from a to b"""
    a, b = np.array(a, float), np.array(b, float); L = np.linalg.norm(b - a); d = (b - a) / L; g = w.g; r = r * w.st.pick(1, 1, 1.5); X = nz(np.cross(d, (0, 0, 1.))); Z = np.cross(X, d)
    if kind == 'zinc': c = r * 1.9; pr = np.array([[-c, -c * .55], [-r * .5, .0], [0, .022], [r * .5, .0], [c, -c * .55]]); pr = np.r_[pr, (pr - [0, .008])[::-1]]; w.add(sweep(np.linspace(a, b, 4 if w.k == 'N' or w.lod else max(4, math.ceil(L / .5))), pr, 'zinc').tint(t)); return
    if kind == 'straw':
        ns = 7 if w.lod else max(7, math.ceil(L / .45)); w.add(sweep(np.linspace(a, b, ns) + Z * (.02 + .012 * w.st.pick(1, 1, 0) * g.normal(size=(ns, 1))), np.array([[-r * 2.6, -r * 1.5], [-r * 1.7, -r * .1], [-r * .7, r * .62], [r * .7, r * .62], [r * 1.7, -r * .1], [r * 2.6, -r * 1.5], [r * 2.3, -r * 1.75], [0, -r * .3], [-r * 2.3, -r * 1.75]]), 'straw').uvswap().tint(np.asarray(t) * .92)); return
    ln = w.st.pick(.32, .32, .50); n = max(1, round(L / ln)); 
    if w.lod: n = max(1, n // 4)
    ln = L / n; k = 7 if w.lod == 0 else 3; an = np.linspace(-1.25, 1.25, k); P = []
    for y, s in ((0, .92), (ln * .97, 1.06)): P.append(np.stack([np.sin(an) * r * s, np.full(k, y), np.cos(an) * r * s - r * .35 + (s - .92) * .05], 1))
    th = .014 * w.th; P.append(np.stack([np.sin(an) * (r * 1.06 - th), np.full(k, ln * .97), np.cos(an) * (r * 1.06 - th) - r * .35], 1)); u = grid(np.array(P), kind, np.stack(np.meshgrid([0, ln, ln + .02], np.arange(k) * r * .4, indexing='ij'), -1)); u = u if normals(u)[:k, 2].sum() > 0 else u.flip(); R = np.stack([X, d, Z], 1); i = np.arange(n); kp = np.ones(n, bool) if w.k != 'H' else g.random(n) > .14; w.add(arr(u, np.broadcast_to(R, (n, 3, 3))[kp] @ rots('z', g.normal(size=n)[kp] * w.st.pick(.8, 3, 0)), (a + d * ln * i[:, None] + Z * .012)[kp], None, w.tn(n, .2, np.asarray(t) / w.t0)[kp], g.random((n, 2))[kp] * 2))
    if kind != 'zinc' and w.lod == 0: w.run(a - Z * r * .30, b - Z * r * .30, r * 1.0, r * .5, m='concrete', t=(.7, .68, .64), b=.01)
def curved(p0, p1, bow, n=9):
    """roof profile from ridge to eave; the stylish set sweeps in a deep curve and flicks up at the eave"""
    if not bow: return np.array([p0, p1], float)
    q = K.curve(p0, p1, bow, n)
    if STYLE[0] == 'S': q[:, 1] += .36 * min(1.15, abs(p1[0] - p0[0]) / 2.6) * sstep(.50, 1.05, np.linspace(0, 1, n)) ** 1.5
    return q
COVER = dict(tile=covertile, zinc=coverzinc, thatch=coverthatch)
def cover(w, S, kind, **k): COVER[kind](w, S, **k)
def blade(w, P, a, b, th=.045, m='woodcarve', t=(1, 1, 1), y=0.):
    """flat carved plank along the curve P (x, z), half widths a and b on either side, thickness th along y"""
    P = np.asarray(P, float); n = len(P); T = nz(np.gradient(P, axis=0)); N = np.c_[-T[:, 1], T[:, 0]]; a = np.broadcast_to(a, (n,)); b = np.broadcast_to(b, (n,)); c = np.minimum(th * .28, np.minimum(a, b) * .5); h = th / 2; L = np.r_[0, np.linalg.norm(np.diff(P, axis=0), axis=1).cumsum()]
    O = np.stack([a, a, a - c, -b + c, -b, -b, -b + c, a - c], 0); Y = np.stack([0 * a + h - c, 0 * a - h + c, 0 * a - h, 0 * a - h, 0 * a - h + c, 0 * a + h - c, 0 * a + h, 0 * a + h], 0); G = np.stack([P[:, 0] + N[:, 0] * O, Y, P[:, 1] + N[:, 1] * O], -1); o = []; ax = np.stack([P[:, 0], 0 * P[:, 0], P[:, 1]], 1)
    for i in range(8): j = (i + 1) % 8; q = grid(np.stack([G[i], G[j]]), m, np.stack([np.stack([L, O[i] + Y[i]], 1), np.stack([L, O[j] + Y[j] + (.002 if i % 2 else 0)], 1)])); d = (G[i] + G[j]) / 2 - ax; o.append(q if (normals(q) * np.r_[d, d]).sum() > 0 else q.flip())
    for i in (0, n - 1): e = ngon(G[:, i], m); d = T[i] * (-1 if i == 0 else 1); nn = normals(e).mean(0); o.append(e if nn[0] * d[0] + nn[2] * d[1] > 0 else e.flip())
    w.add(join(o).mv(0, y, 0).tint(w.tn(1, .10, t)[0]))
def horn(w, x, y, z, f=-1, s=1.):
    """curled ridge finial of the stylish set, in the plane of the ridge"""
    q = catmull(np.array([(-.55, .0), (-.10, .04), (.20, .20), (.36, .46), (.30, .70), (.12, .74), (.07, .60)]) * s * 1.1, 6 if not w.lod else 2); wd = np.interp(np.linspace(0, 1, len(q)), [0, .3, .7, 1], [.075, .115, .075, .035]) * s
    with w.at(x, y, z, 90 * f): blade(w, q, wd, wd, .10 * s, 'woodcarve')
    w.add(rock(3, (4, 2, 1)[w.lod], 1., 0, 'gilt', (.17 * s, .17 * s, .17 * s)).mv(x, y + f * .08 * s, z + .60 * s))
def gableroof(w, hl, hr, zr, el, er, y0, y1, kind='zinc', bow=0., purl=.9, raf=.42, h=.20, seed=3, t=(1, 1, 1), bt=(1, 1, 1), ridge=True, ends=(True, True), wall=None, ck={}, fas=True, m=None, fin_=True):
    """pitched roof, ridge along y. hl, hr: half widths left and right; el, er: eave heights. returns height functions of the underside for |x|"""
    ridge_(w, y0, y1, max(hl, hr), min(el, er), zr); b = bow + w.st.pick(0, 0, .55 if bow or kind != 'zinc' else .38); o = []; bat = dict(tile=.235, zinc=.82, thatch=.33)[kind]; rk = dict(tile='cementtile', zinc='zinc', thatch='straw')[kind]; rk = ck.get('m', rk) if kind == 'tile' else rk
    for rz, hw, e in ((0, hr, er), (180, hl, el)):
        S = Slope(w, curved((0, zr), (hw, e), b), y0 if rz == 0 else -y1, y1 if rz == 0 else -y0, seed + rz // 90, None if kind != 'zinc' else .36)
        with w.at(rz=rz):
            cover(w, S, kind, t=t, **ck); q = np.arange(S.L - .5, .3, -max(purl, .5)) if purl else []; d = underroof(w, S, raf, bat=bat, bs=(.035, .025) if kind == 'tile' else (.05, .035), off=.012 if kind != 'thatch' else .055, purl=q, m=m)
            if fas and kind != 'thatch': fascia(w, S, .15 if kind == 'tile' else .13, t=bt, m=m)
            for f, on in zip((-1, 1), ends):
                if on: barge(w, S, (y0 if rz == 0 else -y1) if f < 0 else (y1 if rz == 0 else -y0), f, h, t=bt, m=m, lift=.05 if kind == 'tile' else .035)
        o.append((S, d))
    if ridge: ridgecap(w, (0, y0 - .02, zr + (.02 if kind != 'zinc' else .012)), (0, y1 + .02, zr + (.02 if kind != 'zinc' else .012)), rk, .10 if kind != 'thatch' else .15, t=t)
    w.run((0, y0 + .04, zr - .17 * w.th), (0, y1 - .04, zr - .17 * w.th), .07 * w.th, .15 * w.th, t=(.9, .9, .9), m=m)                     # ridge beam
    if w.k == 'S' and fin_:
        for y, f in ((y0, -1), (y1, 1)): horn(w, 0, y, zr + .06, f)
    def under(x):
        """underside of the rafters at x (signed)"""
        S, d = o[0] if x >= 0 else o[1]; return float(np.interp(abs(x), S.cv[:, 0], S.cv[:, 1])) - .17 * w.th
    return under
def hipgable(w, hx, hy, zr, zb, ze, xb, ry, rg, kind='tile', bow=.12, seed=5, t=(1, 1, 1), bt=(1, 1, 1), purl=.9, raf=.42, ck={}, gab='lap', step=.0, m=None):
    """hipped roof with a small gable on top (ridge along y, length 2 rg): steep upper part to (xb, zb), skirt on four sides down to (hx, hy, ze)"""
    ridge_(w, -hy, hy, hx, ze, zr, rg); b = bow + w.st.pick(0, 0, .45); rk = ck.get('m', 'cementtile') if kind == 'tile' else {'zinc': 'zinc', 'thatch': 'straw'}[kind]; bat = dict(tile=.235, zinc=.82, thatch=.33)[kind]; kw = dict(bs=(.035, .025) if kind == 'tile' else (.05, .035), off=.012 if kind != 'thatch' else .055, m=m); up = xb > .05
    for rz in (0, 180):
        with w.at(rz=rz):
            if up:
                S = Slope(w, curved((0, zr), (xb + step, zb - .02 + step * .0), b * .6, 6), -rg, rg, seed + rz // 90); cover(w, S, kind, t=t, **ck); underroof(w, S, raf, bat=bat, purl=[S.L * .55], **kw)
                for f in (-1, 1): barge(w, S, f * rg, f, .17, t=bt, m=m)
            x0 = max(xb - .08, 0); s = Slope(w, curved((x0, zb - (0 if up else 0) - step * .6 + .03 * (step > 0)), (hx, ze), b), lambda x: -(ry + (hy - ry) * np.clip((x - xb) / (hx - xb), 0, 1)), lambda x: ry + (hy - ry) * np.clip((x - xb) / (hx - xb), 0, 1), seed + 1 + rz // 90); cover(w, s, kind, t=t, **ck); underroof(w, s, raf, bat=bat, purl=np.arange(s.L - .55, .4, -purl), **kw); fascia(w, s, .15, t=bt, m=m)
    dy = hy - ry; cv = s.cv.copy()
    for rz in (90, -90):                                                       # end slopes share the profile of the side slopes, so the hips meet
        with w.at(rz=rz):
            c = np.c_[ry + (cv[:, 0] - x0) / (hx - x0) * dy, cv[:, 1]]; e = Slope(w, c, lambda x: -(xb + (hx - xb) * np.clip((x - ry) / dy, 0, 1)), lambda x: xb + (hx - xb) * np.clip((x - ry) / dy, 0, 1), seed + 7 + rz); cover(w, e, kind, t=t, **ck); underroof(w, e, raf, bat=bat, purl=np.arange(e.L - .55, .4, -purl), **kw); fascia(w, e, .15, t=bt, m=m)
    for sx in (-1, 1):
        for sy in (-1, 1):
            q = np.linspace(0, 1, 7 if (b and w.lod == 0) else 2); P = np.c_[sx * (xb + (hx - xb) * q), sy * (ry + dy * q), np.interp(x0 + (hx - x0) * q, cv[:, 0], cv[:, 1]) + .03]
            for A, B in zip(P[:-1], P[1:]): ridgecap(w, A, B, rk, .095 if kind != 'thatch' else .165, t=t)
            for A, B in zip(P[:-1], P[1:]): w.beam(A - [0, 0, .20], B - [0, 0, .20], .06 * w.th, .14 * w.th, t=(.9, .9, .9), m=m)
    if w.k == 'S':
        for y, f in ((-rg, -1), (rg, 1)): horn(w, 0, y, zr + .06, f, 1.15)
    if up or True: ridgecap(w, (0, -rg - .02, zr + .02), (0, rg + .02, zr + .02), rk, .10 if kind != 'thatch' else .15, t=t); w.run((0, -rg, zr - .16), (0, rg, zr - .16), .07 * w.th, .14 * w.th, m=m)
    if up:                                                                     # the small gable
        yg = min(ry + .02, rg - .12); sl = (zr - zb) / xb
        for rz in (0, 180):
            with w.at(0, 0, 0, rz):
                with w.at(0, -yg, 0):
                    cl = lambda z: (-(zr - .10 - z) / sl, (zr - .10 - z) / sl)
                    if gab == 'lap': lap(w, -xb, xb, zb - .12, zr - .16, clip=cl, ex=.13, m=m)
                    elif gab == 'carve': z = np.array([zb - .1, zr - .14]); w.add(prism([(cl(z[0])[0], z[0]), (cl(z[0])[1], z[0]), (0, z[1])], .05, .005, 'woodcarve').tint(w.t0))
                    else: boards(w, cl(zb - .12)[0] + .02, cl(zb - .12)[1] - .02, zb - .12, lambda x: zr - .14 - abs(x) * sl, m=m)
    return lambda x, y: float(np.interp(max(abs(x), x0 + (hx - x0) * np.clip((abs(y) - ry) / dy, 0, 1)), cv[:, 0], cv[:, 1])) - .17 * w.th if max((abs(x) - xb) / (hx - xb), (abs(y) - ry) / dy) > 0 else zb
# ================================================================== bamboo
def pole(a, b, r=.04, n=9, node=.38, lod=0, m='bamboo', taper=.88, bend=0.):
    """bamboo pole with rings at the nodes and hollow ends; node 0 = plain stick"""
    a, b = np.array(a, float), np.array(b, float); L = np.linalg.norm(b - a); n = (n, 6, 4)[lod]; k = max(1, int(round(L / node))) if node and lod == 0 else 0; s, f = [0.], [1.]
    for i in range(k): q = (i + .5 + .12 * math.sin(i * 2.7 + L * 9)) / k * L; w = .012 + r * .12; s += [q - w, q - w * .25, q + w * .25, q + w]; f += [.985, 1.10, 1.10, .985]
    s.append(L); f.append(1.); s = np.array(s); f = np.array(f) * r * np.interp(s, [0, L], [1, taper]); P = a + (b - a) * (s / L)[:, None]
    if bend: P = P + np.array([0, 0, -bend]) * (4 * (s / L) * (1 - s / L))[:, None]
    p = sweep(P, circ(1, n), m, up=(.013, .034, 1) if abs((b - a)[2]) < L * .95 else (1, .03, .01), scale=np.stack([f, f], 1), cap=lod > 0 or not node)
    if node and lod == 0:                                                      # hollow ends
        d = (b - a) / L; F = frame(d); c = circ(1, n)
        for e, s_, q in ((a, 1, r), (b, -1, r * taper)): R = np.stack([e + (c * k_ * q) @ F[:, :2].T + d * s_ * z for k_, z in ((1., 0), (.72, 0), (.70, .05))], 0); g = grid(R, m, wv=True); g = g if (np.einsum('ij,j->i', normals(g)[:n], d).sum() * s_ < 0) else g.flip(); cap = ngon(R[2], m).tint((.25, .22, .2)); cap = cap if (normals(cap)[0] @ d) * s_ < 0 else cap.flip(); p = p + g + cap
    return p
def bam(w, a, b, r=.04, j=.16, t=(1, 1, 1), n=8, node=.44, **k): w.add(pole(a, b, r * w.st.pick(1, 1, 1.35), n, node, w.lod, **k).tint(w.tn(1, j, np.asarray(t) / w.t0)[0]))
def lash(w, c, d, r, t=(.62, .50, .36)):
    """rope or split-cane binding round a pole joint: axis d"""
    if not w.mk(0): return
    r = r * w.st.pick(1, 1, 1.35); q = .011 * w.th; pr = []
    for i in range(3): z = (i - 1) * q * 1.9; pr += [(r + q * .2, z - q * .8), (r + q, z), (r + q * .2, z + q * .8)]
    w.add(lathe(pr, 8, 'straw', cap=False).tint(t).T(M4(frame(d), c)))
def posttop(top, x, y, d=.13):
    """height at which a post of half width d still stays under a hipped roof"""
    return min(top(x + a * d, y + b * d) for a in (-1, 1) for b in (-1, 1)) - .01
def matwall(w, x0, x1, z0, top, ops=(), y=0., t=(1, 1, 1), m='weave', r=.018, step=.9):
    """plaited bamboo panel held between bamboo strips, seen from both sides"""
    f = top if callable(top) else (lambda x: top); e = np.unique(np.r_[np.linspace(x0, x1, max(2, round((x1 - x0) / .45)) + 1), [q for o in ops for q in o[:2]]]); g = w.g
    for a, b in zip(e[:-1], e[1:]):
        c = (a + b) / 2; I = [(z0, None)]
        for o in ops:
            if o[0] < c < o[1]: I = ([(z0, o[2])] if o[2] > z0 + .02 else []) + [(o[3], None)]
        for lo, hi in I:
            za, zb_ = (f(a), f(b)) if hi is None else (hi, hi)
            if w.k == 'H' and g.random() < .10: continue
            bow = .012 * g.normal() * w.st.pick(1, 2.5, 0); P = np.array([[[a, y, lo], [a, y + bow, (lo + za) / 2], [a, y, za]], [[b, y, lo], [b, y + bow, (lo + zb_) / 2], [b, y, zb_]]]); q = grid(P, m, P[..., [0, 2]]); q = q if normals(q)[:, 1].sum() < 0 else q.flip(); w.add(q.tint(t), q.mv(0, .012, 0).flip().tint(t))
    if w.mk(1):
        n = max(1, round((x1 - x0) / step)); X = np.linspace(x0, x1, n + 1)
        for x in X:
            if any(o[0] < x < o[1] for o in ops): continue
            for s in (-1, 1): w.add(pole((x, y + .006 + s * (.006 + r * .8), z0), (x, y + .006 + s * (.006 + r * .8), f(x)), r * w.th, 6, .4, w.lod))
        zt = min(f(x0 + .01), f(x1 - .01))
        for z in np.linspace(z0 + r, zt - r, 3):
            q = [x0] + sorted([v for o in ops if o[2] < z < o[3] for v in o[:2]]) + [x1]
            for a, b in zip(q[::2], q[1::2]): w.add(pole((a, y - .006 - r * 2.2, z), (b, y - .006 - r * 2.2, z), r * w.th, 6, .4, w.lod))
# ================================================================== things people leave about
def bulb(w, x, y, z, drop=.5, lit=None, shade=True):
    """lamp on a cord hanging from (x, y, z)"""
    H = w.k == 'H'; lit = (not H) if lit is None else lit; lit = lit and not (H and w.nl); w.nl += bool(lit); m = ('glowcold' if H else 'glow') if lit else 'glass'; k = w.st.pick(1, 1, 1.5); zb = z - drop; w.add(strands([[(x, y, z), (x + .004, y, z - drop * .5), (x, y, zb)]], .004, 'rubber', 4))
    if w.lod < 2: w.add(lathe([(.012 * k, .0), (.020 * k, -.012), (.018 * k, -.055), (.012 * k, -.058)][::-1], 9, 'plastic', cap=True).tint((.2, .19, .18)).mv(x, y, zb))
    w.add(lathe([(.001, -.125 * k), (.020 * k, -.118 * k), (.030 * k, -.098 * k), (.026 * k, -.072 * k), (.013 * k, -.052 * k)], (12, 9, 9)[w.lod], m, cap=False).mv(x, y, zb))
    if shade: n = (18, 10, 9)[w.lod]; pr = [(.020, .0), (.045, -.010), (.12, -.055), (.150, -.085)]; q = lathe([(a * k, b * k) for a, b in pr][::-1], n, 'metal', cap=False).tint((.45, .62, .52) if w.k != 'S' else (.95, .45, .35)); w.add(q.mv(x, y, zb), q.flip().mv(0, 0, -.003).tint((1.6, 1.5, 1.5)).mv(x, y, zb))
def lantern(w, x, y, z, r=.15, lit=True, c=None, drop=.12):
    """red paper lantern hanging from (x, y, z)"""
    c = c or w.st.pick((.86, .10, .07), (.42, .07, .06), (1., .30, .22)); k = w.st.pick(1, 1, 1.25); r *= k; n = (16, 10, 6)[w.lod]; h = r * 1.55; zc = z - drop - h / 2; H = w.k == 'H'; g = w.g; lit = lit and not (H and w.nl); w.nl += bool(lit); w.add(strands([[(x, y, z), (x, y, z - drop * .5), (x, y, z - drop)]], .003, 'rubber', 3)); m = 9 if w.lod == 0 else 4; t = np.linspace(-1, 1, m); pr = [(r * (.52 + .48 * math.sqrt(max(0, 1 - a * a))), a * h / 2) for a in t]
    if w.lod == 0: pr = [q for a, b in zip(pr[:-1], pr[1:]) for q in (a, ((a[0] + b[0]) / 2 - r * .02, (a[1] + b[1]) / 2))] + [pr[-1]]
    p = lathe(pr, n, 'paper', cap=False); tl = (g.normal() * w.st.pick(3, 11, 0), g.normal() * w.st.pick(3, 11, 0))
    if H and lit: c = (.95, .62, .30)                                           # the one lamp somebody still looks after
    elif H: e = p.v[p.f].mean(1); kp = vnoise(e * 6, 1, int(g.integers(0, 99)), 1) < .34; p = p.cp(f=p.f[kp], uv=p.uv[kp], m=p.m[kp]); p = p + p.sc(.985).flip().tint((.4, .4, .4))
    q = [p.tint(c)]
    if not H or lit: q.append(lathe([(.001, -h * .30), (r * .34, -h * .2), (r * .34, h * .2), (.001, h * .30)], 9, 'glow' if lit else 'plastic', cap=False))
    for s in (-1, 1): q.append(lathe([(r * .30, s * h / 2 - .012), (r * .56, s * h / 2 - .012), (r * .56, s * h / 2 + .012), (r * .30, s * h / 2 + .012)], n, 'gilt'))
    q.append(lathe([(r * .10, -h / 2 - r * .95), (r * .13, -h / 2 - r * .5), (r * .03, -h / 2 - r * .12), (r * .03, -h / 2)], 9, 'cloth').tint((.95, .72, .18) if w.k != 'H' else (.35, .27, .12))); w.add(join(q).rot('x', tl[0]).rot('y', tl[1]).mv(x, y, zc))
def lanternrow(w, a, b, n, r=.14, sag=.10):
    a, b = np.array(a, float), np.array(b, float); n = n if w.k != 'S' else max(3, round(n * .7)); u = np.linspace(0, 1, 13); P = a + (b - a) * u[:, None] - np.array([0, 0, sag]) * (4 * u * (1 - u))[:, None]; w.add(strands([P], .005, 'rubber', 4)); sick = w.g.integers(0, n)
    for i in range(n):
        if w.k == 'H' and w.g.random() < .35 and i != sick: continue
        q = (i + .5) / n; c = a + (b - a) * q - np.array([0, 0, sag * 4 * q * (1 - q)]); lantern(w, *c, r, w.k != 'H' or i == sick)
def jar(w, x, y, z, r=.17, h=.34, lid=True, t=(1, 1, 1)):
    """round-bellied clay water jar with a wooden lid and a dipper"""
    n = (26, 14, 8)[w.lod]; k = w.st.pick(1, 1, 1.12); r *= k; w.add(lathe([(r * .48, 0), (r * .52, .008), (r * .86, h * .24), (r, h * .46), (r * .90, h * .68), (r * .60, h * .86), (r * .54, h * .92), (r * .66, h * .985), (r * .66, h), (r * .56, h), (r * .48, h * .93)], n, 'clayjar', r=.006).tint(w.tn(1, .2, np.asarray(t) / w.t0)[0]).mv(x, y, z))
    if w.mk(0): w.add(lathe([(r * .86, h * .700), (r * .885, h * .705), (r * .885, h * .725), (r * .84, h * .735)], n, 'clayjar', cap=False).tint((.8, .8, .8)).mv(x, y, z))
    if lid: w.add(lathe([(r * .70, h + .002), (r * .72, h + .012), (r * .66, h + .024), (r * .16, h + .026), (r * .12, h + .045), (r * .17, h + .062), (.002, h + .068)], (18, 10, 8)[w.lod], w.m).tint(w.t0).mv(x, y, z))
def dipper(w, x, y, z, rz=0):
    if w.lod < 2:
        with w.at(x, y, z, rz, 0, -8): q = lathe([(.018, 0), (.048, .014), (.062, .045), (.0605, .062), (.0565, .060), (.044, .020), (.014, .008)], 12, w.m, cap=True); w.add(q.tint((.55, .45, .4)), pole((.05, 0, .045), (.40, 0, .13), .010, 6, 0, w.lod, w.m))
def basket(w, x, y, z, r=.2, h=.26, fill=None, t=(1, 1, 1), flare=1.2):
    n = (20, 12, 8)[w.lod]; pr = [(r * .72 * u + r * (1 - u) * .0 + 0, 0) for u in (.02, 1)] + [(r * (.72 + (.28 * flare) * u ** .8), h * u) for u in (.15, .4, .7, 1)]; q = lathe(pr, n, 'weave', cap=False); q = q if normals(q)[-n:, 2].sum() * 0 + (normals(q)[:, :2] * q.v[:, :2]).sum() > 0 else q.flip(); tc = w.tn(1, .2, np.asarray(t) / w.t0)[0]; R = pr[-1][0]; a = np.linspace(0, 2 * np.pi, n + 1); w.add(q.tint(tc).mv(x, y, z), q.sc(.965, .965, .98).flip().tint(tc * .65).mv(x, y, z + .008), sweep(np.c_[np.cos(a) * R + x, np.sin(a) * R + y, 0 * a + z + h][:-1], circ(.013 * w.th, 6), 'bamboo', closed=True).tint(tc * .8))
    if fill:
        k = (22, 10, 0)[w.lod]; g = w.g; e = g.random(k) * 6.28; q = r * .86 * np.sqrt(g.random(k))
        if k: stones(w, np.c_[x + np.cos(e) * q, y + np.sin(e) * q, z + h * .80 + .12 * r * g.random(k)], r * .34 * (.8 + .4 * g.random((k, 1))) * [1, 1, .85], fill[0], fill[1], 2, 1., .25, rough=.05)
def broom(w, a, b):
    """grass broom from the handle end a to the brush tip b"""
    a, b = np.array(a, float), np.array(b, float); c = a + (b - a) * .62; w.add(pole(a, c + (b - a) * .06, .013 * w.th, 7, .2, w.lod)); 
    if w.lod < 2: n = (26, 10)[w.lod]; g = w.g; F = frame(b - a); L = np.linalg.norm(b - c); x = (np.arange(n) / (n - 1) - .5); u = np.linspace(0, 1, 4); P = c + np.stack([np.outer(x, .04 + .32 * u ** 1.4), g.normal(size=(n, 1)) * .018 * u, np.outer(1 - .25 * np.abs(x) * 2, u) * L], -1) @ F.T; w.add(strands(P, .010 * np.array([1, 1.1, .8, .2]) * w.th, 'straw', 4, w.tn(n, .2, (.9, .85, .8) / w.t0))); w.add(tube([c - (b - a) * .02, c + (b - a) * .05], .026 * w.th, 8, 'cloth').tint((.8, .2, .2)))
def sandals(w, x, y, z, rz=0, n=1, spread=.3):
    if w.lod > 1: return
    a = np.linspace(0, 2 * np.pi, 15)[:-1]; o = np.c_[(.042 + .008 * np.sin(a)) * np.cos(a) + .004 * np.sin(a), .13 * np.sin(a)]; s = prism(o, .016 * w.th, .004, 'rubber').rot('x', 90); s = s if s.v[:, 2].max() > .001 else s; e = np.linspace(-1, 1, 7); g = w.g
    for i in range(n):
        c = [(.55, .8, 1.), (1.6, .6, .5), (2., 1.9, 1.7), (.9, .9, .9), (.6, 1.4, 1.)][g.integers(0, 5)]; c = np.array(c) * 1.6
        with w.at(x + i * spread, y + g.normal() * .02, z, rz + g.normal() * 8):
            for d in (-1, 1):
                if w.k == 'H' and g.random() < .3: continue
                with w.at(d * .055, g.normal() * .025, 0, g.normal() * 7): w.add(s.mv(0, 0, .009 * w.th).tint(c), sweep(np.c_[e * .042, .045 - .03 * (1 - np.abs(e)), .016 + .034 * np.sqrt(1 - e * e * .98)], rect(.022, .005, .001), 'rubber').tint(c * .7))
def cloth_(w, x, z, h, hw, y=0, c=(.8, .8, .8), folds=5., seed=0, m='cloth', rag=0.):
    """hanging cloth: hw(v) half width along the height (v 0 top .. 1 bottom), top edge at z"""
    nu, nv = (15, 9) if w.lod == 0 else (5, 3); u = np.linspace(-1, 1, nu); v = np.linspace(0, 1, nv); U, V = np.meshgrid(u, v, indexing='ij'); H_ = np.vectorize(hw)(V); a = w.st.pick(1, 1.1, .7); Y = .022 * a * np.sin(U * folds + seed) * (.25 + V) + .012 * a * np.sin(U * folds * 2.3 + seed * 3 + V * 2); X = U * H_ * (1 - .05 * V); Z = z - V * h + .010 * np.cos(U * 3.1) * V
    if w.k == 'H': Z = z - V * h * (1 - rag * (.5 + .5 * np.sin(U * 13 + seed)) * V ** 2)
    P = np.stack([x + X, y + Y, Z], -1); q = grid(P, m, np.stack([X, Z], -1)); q = q if normals(q)[:, 1].sum() < 0 else q.flip(); w.add(q.tint(c), q.mv(0, .003, 0).flip().tint(np.asarray(c) * .9))
def washing(w, a, b, n=5):
    """washing line in the frame's x direction from a to b"""
    a, b = np.array(a, float), np.array(b, float); d = b - a; L = np.linalg.norm(d[:2]); g = w.g
    with w.at(*a, math.degrees(math.atan2(d[1], d[0]))):
        u = np.linspace(0, 1, 15); s = lambda q: -.09 * 4 * q * (1 - q) + d[2] * q; w.add(strands([np.c_[u * L, 0 * u, s(u)]], .004, 'plastic', 4, (.3, .5, .8))); x = L * .08; i = 0; pal = w.st.pick([(.85, .82, .76), (.25, .35, .55), (.72, .22, .20), (.55, .62, .50), (.88, .70, .32), (.40, .30, .28)], [(.5, .48, .42), (.25, .26, .28), (.36, .16, .14)], [(1., .55, .45), (.25, .70, .68), (1, .92, .8), (1., .78, .35)])
        while x < L * .92 and i < n:
            ty = g.integers(0, 3); c = pal[g.integers(0, len(pal))]; k = w.st.pick(1, 1, 1.15)
            if ty == 0: hw = lambda v: (.36 if v < .30 else .22) * k; wd, h = .74 * k, .66 * k
            elif ty == 1: W2 = .30 + .22 * g.random(); hw = lambda v, W2=W2: W2 * k; wd, h = 2 * W2 * k, .85 * k
            else: hw = lambda v: (.20 + .02 * v) * k; wd, h = .44 * k, .92 * k
            if x + wd > L * .97: break
            if not (w.k == 'H' and g.random() < .35): cloth_(w, x + wd / 2, s((x + wd / 2) / L) - .002, h, hw, 0, c, 4 + 3 * g.random(), i * 1.7, rag=.7)
            x += wd + .06; i += 1
def logunit(kind, seed=0, lod=0):
    """1 m log along y (y -.5...5) with radius .5: 0 round, 1 half, 2 quarter"""
    n = (11, 8, 6)[lod]; g = np.random.default_rng(seed); a = {0: np.arange(n) / n * 2 * np.pi, 1: np.linspace(0, np.pi, n // 2 + 2), 2: np.linspace(0, np.pi / 2, max(3, n // 3 + 1))}[kind]; r = .5 * (1 + .07 * g.normal(size=len(a))); q = np.c_[np.cos(a) * r, np.sin(a) * r]; q = q if kind < 2 else np.r_[q, [[0, 0]]]; k = len(q); o = q.mean(0) if kind else 0; P = np.stack([np.c_[q[:, 0], np.full(k, y), q[:, 1]] for y in (-.5, .5)], 0); p = Part()
    for i in range(k):
        j = (i + 1) % k; flat_ = (kind == 1 and i == k - 1) or (kind == 2 and i >= k - 2); V = np.array([P[0, i], P[0, j], P[1, j], P[1, i]]); L = np.linalg.norm(q[j] - q[i]); p = p + Part(V, [[0, 1, 2, 3]], [[[0, i * .1], [0, i * .1 + L * .15], [1, i * .1 + L * .15], [1, i * .1]]], mid('oldwood' if flat_ else 'bark')).tint((1.5, 1.35, 1.15) if flat_ else (1, 1, 1))
    for e, f in ((0, False), (1, True)): c = ngon(P[e], 'logend', f); i = np.where(c.f < 0, c.f[:, [2]], c.f); c = c.cp(uv=c.v[i][..., [0, 2]] * .90 + .5); p = p + (c if (normals(c)[0, 1] < 0) == (e == 0) else c.flip())
    c = p.v[p.f].mean(1) - np.array([o[0] if kind else 0, 0, o[1] if kind else 0]); nn = np.cross(p.v[np.where(p.f < 0, p.f[:, [2]], p.f)[:, 2]] - p.v[p.f[:, 0]], p.v[np.where(p.f < 0, p.f[:, [2]], p.f)[:, 3]] - p.v[p.f[:, 1]]); side = np.arange(len(p.f)) < k; bad = side & ((nn * c).sum(1) < 0); f = p.f.copy(); uv = p.uv.copy(); f[bad] = f[bad][:, ::-1]; uv[bad] = uv[bad][:, ::-1]; return p.cp(f=f, uv=uv, v=p.v - [0, 0, 0] if kind == 0 else p.v - [o[0], 0, o[1]])
def firewood(w, L=1.6, H=.9, dep=.42, r=.055, sticks=True):
    """stack of split firewood, front at y=0, x -L/2..L/2; the ends look to -y"""
    g = w.g; r = r * w.st.pick(1, 1, 1.7) * (1, 1.5, 3)[w.lod]; nr = max(1, round(H / (r * 1.66))); C, S, Z, K_ = [], [], [], []
    for i in range(nr):
        n = max(1, round(L / (2.02 * r))); x = (np.arange(n - i % 2) + .5 + .5 * (i % 2)) / n * L - L / 2; keep = np.ones(len(x), bool) if w.k != 'H' else g.random(len(x)) > .10 + .45 * sstep(.0, L / 2, x) * i / nr; x = x[keep]; m = len(x); C.append(np.c_[x + g.normal(size=m) * r * .12, dep / 2 + g.normal(size=m) * .030, np.full(m, r * .95 + i * r * 1.66) + g.normal(size=m) * r * .08])
    C = np.concatenate(C); n = len(C); k = g.integers(0, 4, n); s = r * 2 * (.90 + .20 * g.random(n)); s = np.where(k == 0, s * .94, np.where(k == 1, s * 1.28, np.where(k == 2, s * 1.42, s * 1.1))); S = np.c_[s, dep * (.92 + .16 * g.random(n)), s]; R = rots('y', g.random(n) * 360) @ rots('z', g.normal(size=n) * 1.5); col = w.tn(n, .30, 1 / w.t0)
    for q in range(4): e = np.flatnonzero(k == q); w.add(arr(logunit((0, 1, 2, 0)[q], q, w.lod), R[e], C[e], S[e], col[e]))
    if sticks:
        for s in (-1, 1):
            for y in (.08, dep - .08): w.add(pole((s * (L / 2 + r * .9), y, 0), (s * (L / 2 + r * (1.1 if w.k != 'H' else 3)), y, H + .16), .024 * w.th, 7, .4, w.lod))
def bench(w, L=1.4, h=.42, d=.32, back=False, t=(1, 1, 1)):
    k = w.th; n = max(2, round(d / .12)); w.boxn([(0, (i + .5) / n * d - d / 2, h - .02 * k) for i in range(n)], (L, d / n - .006, .036 * k), t=t)
    for s in (-1, 1): w.boxn([(s * (L / 2 - .14), y, (h - .04 * k) / 2) for y in (-d / 2 + .05, d / 2 - .05)], (.055 * k, .055 * k, h - .04 * k), t=t); w.box((s * (L / 2 - .14), 0, h - .07 * k), (.05 * k, d - .04, .07 * k), t=t); w.box((s * (L / 2 - .14), 0, .12), (.03 * k, d - .1, .05 * k), t=t)
    w.box((0, 0, .13), (L - .3, .03 * k, .06 * k), t=t)
    if back:
        for s in (-1, 1): w.beam((s * (L / 2 - .14), d / 2 - .03, h), (s * (L / 2 - .14), d / 2 + .06, h + .42), .05 * k, .04 * k, t=t)
        for z, y in ((h + .20, d / 2), (h + .36, d / 2 + .035)): w.box((0, y, z), (L, .024 * k, .10 * k), rotm('x', -12), t=t)
def table(w, L=1.1, d=.7, h=.72, t=(1, 1, 1), low=False):
    k = w.th; n = max(2, round(d / .16)); w.boxn([(0, (i + .5) / n * d - d / 2, h - .018 * k) for i in range(n)], (L, d / n - .005, .034 * k), t=t); q = np.array([(a * (L / 2 - .08), b * (d / 2 - .07), (h - .035 * k) / 2) for a in (-1, 1) for b in (-1, 1)]); w.boxn(q, (.06 * k, .06 * k, h - .035 * k), t=t)
    for b in (-1, 1): w.box((0, b * (d / 2 - .07), h - .035 * k - .045), (L - .16, .026 * k, .08), t=t); w.box((b * (L / 2 - .08), 0, h - .035 * k - .045), (.026 * k, d - .16, .08), t=t)
def stool(w, x, y, z=0, r=.16, h=.42, t=(1, 1, 1)):
    k = w.th; w.add(lathe([(r - .01, h - .045 * k), (r, h - .038 * k), (r, h - .008), (r - .01, h)], (16, 10, 8)[w.lod], w.m).tint(w.tn(1, .2, t)[0]).mv(x, y, z))
    for a in range(4): c, s = math.cos(a * 1.571 + .8), math.sin(a * 1.571 + .8); w.beam((x + c * r * 1.02, y + s * r * 1.02, z), (x + c * r * .6, y + s * r * .6, z + h - .04 * k), .036 * k, .036 * k, t=t)
    w.box((x, y, z + h * .35), (r * 1.5, .022 * k, .022 * k), rotm('z', 45), t=t); w.box((x, y, z + h * .35 + .024 * k), (r * 1.5, .022 * k, .022 * k), rotm('z', -45), t=t)
def cup(w, x, y, z, c=(1, 1, 1), s=1.):
    if w.lod > 1: return
    n = 12; w.add(lathe([(.022, 0), (.026, .004), (.036, .040), (.038, .062), (.034, .062), (.031, .046), (.002, .046)], n, 'plastic', cap=True).sc(s).tint(c).mv(x, y, z), lathe([(.055, .0), (.062, .008), (.045, .005), (.002, .004)], n, 'plastic').sc(s).tint(c).mv(x, y, z - .001), lathe([(.031, .047), (.001, .0475)], n, 'soil', cap=False).sc(s).tint((.5, .35, .25)).mv(x, y, z)); a = np.linspace(-1.4, 1.4, 6); w.add(tube(np.c_[x + s * (.036 + .018 * np.cos(a)), y + 0 * a, z + s * (.036 + .018 * np.sin(a))], .0045 * s, 5, 'plastic').tint(c))
def glassjar(w, x, y, z, r=.06, h=.16, c=(.7, .5, .3)):
    if w.lod > 1: return
    w.add(lathe([(r * .92, 0), (r, .01), (r, h * .80), (r * .8, h * .9), (r * .8, h * .94)], 12, 'plastic', cap=True).tint(np.asarray(c)).mv(x, y, z), lathe([(r * .86, h * .92), (r * .88, h * .93), (r * .88, h), (r * .84, h + .004)], 12, 'metal').tint((.85, .25, .2) if w.g.random() < .5 else (.9, .75, .3)).mv(x, y, z))
def sign(w, t, W_=1.2, H_=.34, h=None, c=(1, 1, 1), bt=(1, 1, 1), lc=(1, .96, .88), boards_=2, frame=True, second=None, th=.03):
    """wooden sign centred at the origin of the frame, looking to -y"""
    k = w.th; n = max(1, boards_ if w.k != 'S' else 1); w.boxn([(0, 0, (i + .5) / n * H_ - H_ / 2) for i in range(n)], (W_, th * k, H_ / n - .004), t=bt, j=.12)
    if frame: w.boxn([(0, -.006, s * H_ / 2) for s in (-1, 1)], (W_ + .05, (th + .02) * k, .035 * k), t=np.asarray(bt) * .75); w.boxn([(s * W_ / 2, -.006, 0) for s in (-1, 1)], (.035 * k, (th + .02) * k, H_), t=np.asarray(bt) * .75)
    r = LET[t][4]; h = h or min(H_ * .66, W_ * .86 / r); y = -th * k / 2 - .0015
    if second: word(w, t, h * .72, 0, H_ * .14, y, lc); word(w, second, min(H_ * .24, W_ * .7 / LET[second][4]), 0, -H_ * .28, y, lc)
    else: word(w, t, h, 0, 0, y, lc)
def dish(w, x, y, z, rz=0, r=.35):
    """satellite dish on a short arm"""
    if w.lod > 1: return
    n = 24; pr = np.array([(r * u, r * .36 * u * u) for u in np.linspace(.03, 1, 6)])
    with w.at(x, y, z, rz): w.add(pole((0, 0, -.35), (0, 0, .05), .018, 8, 0, w.lod, 'steel')); q = lathe(pr, n, 'metal', cap=False); q = q if normals(q)[:, 2].sum() > 0 else q.flip(); q = (q + q.mv(0, 0, -.006).flip()).tint((.92, .45, .16) if w.k == 'N' else (.6, .5, .42) if w.k == 'H' else (.25, .7, .68)).rot('x', 48).mv(0, -.05, .05); w.add(q); f = np.array([0, 0, r * .95]) @ rotm('x', 48).T + [0, -.05, .05]; w.add(tube([(0, -.1, -.02 - r * .3), (0, -.28 - r * .3, .0), f], .009, 6, 'steel'), box(.05, .05, .09, .01, 'plastic').rot('x', 48).mv(f))
def bike(w): pass
def growth(w, C, L=(.3, 1.2), leaf=.5, r=.010):
    """horror: creepers hanging from points C, some with leaves"""
    if w.k != 'H': return
    C = np.asarray(C, float).reshape(-1, 3); n = len(C); g = w.g; l = L[0] + (L[1] - L[0]) * g.random(n) ** 1.6; roots(w, C, l, r)
    if w.lod < 2 and leaf:
        q = C[g.random(n) < leaf]; m = len(q); k = (7, 3)[w.lod]
        if m: z = np.repeat(q, k, 0) - np.c_[np.zeros(m * k), np.zeros(m * k), g.random(m * k) * .7] + g.normal(size=(m * k, 3)) * [.05, .05, 0]; leaves(w, z, g.random(m * k) * 360, -30 - 40 * g.random(m * k), .07 + .06 * g.random(m * k), leafp(1, .7, .5, .2, 2), (.75, .8, .6))
def debris(w, x, y, n=9, r=1.2, m=None):
    """fallen boards"""
    if w.k != 'H': return
    g = w.g; a = g.random(n) * 6.28; q = r * np.sqrt(g.random(n)); L = .5 + 1.1 * g.random(n); R = rots('z', g.random(n) * 180) @ rots('y', g.normal(size=n) * 6) @ rots('x', g.normal(size=n) * 10); w.boxn(np.c_[x + np.cos(a) * q, y + np.sin(a) * q, .05 + .05 * np.arange(n) / n * 3], np.c_[L, .14 + .06 * g.random(n), np.full(n, .024)], R, m=m)
# ================================================================== stone walls and streams
def stonewall(w, L, h, dep=.35, sz=.26, t=(1, 1, 1), batter=6., cap=False, seed=0, m='riverstone', back=True, ends=False):
    """dry rubble wall, x -L/2..L/2, face near y=0 leaning back by `batter` degrees; stones fitted in courses, dark joints behind"""
    g = w.g; sz = sz * w.st.pick(1, 1, 1.45) * (1, 1.6, 3)[w.lod]; nr = max(1, round(h / (sz * .74))); z = 0.; C, S = [], []; hs = sz * .74 * (1 + .25 * (g.random(nr) - .5)); hs *= h / hs.sum(); tb = math.tan(math.radians(batter))
    for i in range(nr):
        n = max(1, round(L / (sz * 1.18))); wd = .55 + .9 * g.random(n); wd *= L / wd.sum(); x = np.r_[0, wd.cumsum()] - L / 2
        for a, b in zip(x[:-1], x[1:]):
            if w.k == 'H' and i == nr - 1 and g.random() < .3: continue
            f = 1.10 if w.k != 'S' else 1.02; C.append(((a + b) / 2, .11 * sz + (z + hs[i] / 2) * tb + g.normal() * .012 * w.st.pick(1, 2.2, .5), z + hs[i] / 2)); S.append(((b - a) * f, sz * .95, hs[i] * (f + .04)))
        z += hs[i]
    with w.at(0, 0, 0): stones(w, C, S, m, t, (3, 2, 1)[w.lod], .62 if w.k != 'S' else .72, .26, seed, False, .13)
    if back: P = np.array([[-L / 2 + .02, .10 * sz], [L / 2 - .02, .10 * sz]]); q = prism([(-dep, 0), (-.12 * sz, 0), (-.12 * sz - h * tb * .9, h - .03), (-dep - h * tb * .5, h - .03)], L - (.03 if not ends else .1), .0, 'soil').rot('z', -90); q = q if q.v[:, 1].max() > .1 else q.rot('z', 180); w.add(q.tint((.55, .52, .5)))
    if cap: n = max(1, round(L / .5)); e = np.linspace(-L / 2, L / 2, n + 1); stones(w, [((a + b) / 2, dep * .5 + h * tb, h + .03) for a, b in zip(e[:-1], e[1:])], [((b - a) * 1.04, dep * 1.1, .11) for a, b in zip(e[:-1], e[1:])], 'concrete' if m != 'brick' else m, (.85, .83, .78), (3, 2, 1)[w.lod], .4, .15, seed + 3, False, .04)
def ferns(w, C, s=.35, kinds=('fern', 'bush', 'taro')):
    for i, c in enumerate(C):
        with w.at(*c, w.g.random() * 360): plant(w, kinds[w.g.integers(0, len(kinds))], s * (.75 + .5 * w.g.random()))
# ================================================================== village houses
def gabfill(w, hw, zp, top, style='lap', y=0., t=(1, 1, 1), ops=(), m=None, vent=True):
    """fills the triangle over a wall: plate at zp, roof underside top(x)"""
    X = np.linspace(-hw, hw, 61); Z = np.array([top(x) for x in X]); X1, Z1 = X[X >= 0], Z[X >= 0]; X0, Z0 = X[X <= 0], Z[X <= 0]; cl = lambda z: (float(np.interp(z, Z0, X0)) + .03, float(np.interp(-z, -Z1, X1)) - .03); zt = min(Z1.max(), Z0.max())
    w.box((0, y + .01, zp), (2 * hw + .06, .10 * w.th, .15), t=t, m=m)
    if style == 'lap': lap(w, -hw, hw, zp + .07, zt - .10, ops, clip=cl, y=y, t=t, m=m)
    elif style == 'sun':                                                       # radiating laths
        n = w.st.pick(11, 11, 7); a = np.linspace(8, 172, n)
        for q in a:
            c, s = math.cos(math.radians(q)), math.sin(math.radians(q)); r = np.linspace(.1, hw * 1.6, 60); k = np.array([zp + .08 + s * u < top(c * u) - .05 and abs(c * u) < hw for u in r]); r1 = r[k][-1] if k.any() else .2; w.beam((c * .05, y + .02, zp + .09 + s * .05), (c * r1, y + .02, zp + .09 + s * r1), .03 * w.th, .06 * w.th, t=t, m=m)
        boards(w, -hw + .05, hw - .05, zp + .08, lambda x: top(x) - .01, y=y + .05, t=np.asarray(t) * .75, m=m)
    else: boards(w, -hw + .02, hw - .02, zp + .07, lambda x: top(x) - .01, ops, y=y, t=t, m=m)
def mkhouse(st, seed=1, W_=6.0, D_=6.6, z1=2.35, hw=2.2, rise=1.7, ov=.85, gov=.7, bal=1.5, kind='zinc', ridge='y', rk='x', t=(1, 1, 1), rt=(1, 1, 1), style='board', front=None, sidew=None, backw=None, nx=4, gst='lap', bow=0., ck={}, skirt=.28):
    """raised two-storey timber house of the stream village; the balcony lies in front under the main roof. returns (workshop, dict of levels)"""
    w = W(st, seed, t=t); hx, hy = W_ / 2, D_ / 2; ps = .17; yf = -hy + bal; z2 = z1 + hw; k = w.th; w.hx, w.hy, w.z1, w.yf, w.z2 = hx, hy, z1, yf, z2
    if ridge == 'y': zr = z2 + rise; e = zr - rise * (hx + ov) / hx; un = gableroof(w, hx + ov, hx + ov, zr + .17 * k, e + .17 * k, e + .17 * k, -hy - gov, hy + gov * .8, kind, bow, seed=seed, t=rt, ck=ck); top = lambda x, y: un(x)
    else:
        zr = z2 + rise; e = zr - rise * (hy + ov) / hy
        with w.at(rz=90): un = gableroof(w, hy + ov, hy + ov * .8, zr + .17 * k, e + .17 * k, zr - rise * (hy + ov * .8) / hy + .17 * k, -hx - gov, hx + gov, kind, bow, seed=seed, t=rt, ck=ck)
        top = lambda x, y: un(y)
    w.top = top; xs = np.linspace(-hx + .09, hx - .09, nx); ny = max(2, round((hy - yf) / 2.3) + 1); ys = np.r_[-hy + .10, np.linspace(yf + .09, hy - .09, ny)]; w.xs, w.ys = xs, ys
    for i, x in enumerate(xs):
        for j, y in enumerate(ys):
            edge = i in (0, nx - 1) or j in (0, len(ys) - 1); post(w, x, y, 0, top(x, y) - .02 if edge else z1 - .20, ps)
    deck(w, -hx, hx, -hy, hy, z1, .17, .028, 'x', .55, None, t=(.95, .92, .9)); q = z1 - .028 * k - .11 * k - .10 * k
    for y in ys: w.beam((-hx - .22, y, q), (hx + .22, y, q), .10 * k, .20 * k, t=(.95, .95, .95))               # floor beams run through the posts
    for x in (xs[0], xs[-1]): w.beam((x, -hy - .1, q - .16 * k), (x, hy + .15, q - .16 * k), .08 * k, .14 * k)
    for x in (xs[0], xs[-1]): zt = top(x, 0) if ridge == 'y' else None; w.beam((x, -hy - .12, zt - .06), (x, hy + .12, zt - .06), .09 * k, .14 * k) if zt else None
    if ridge == 'x':
        for y in (ys[0], ys[-1]): w.beam((-hx - .12, y, top(0, y) - .06), (hx + .12, y, top(0, y) - .06), .09 * k, .14 * k)
    fn = (lambda *a, **q_: boards(w, *a, **q_)) if style == 'board' else (lambda x0, x1, z0, tp, ops=(), **q_: lap(w, x0, x1, z0, tp, ops, **q_))
    front = front or dict(door=(-.75, .75), win=[(-hx + .55, -hx + 1.65), (hx - 1.65, hx - .55)]); wz = (.85, 1.85)
    with w.at(0, yf, z1):                                                      # front wall under the balcony roof
        zt = (lambda x: top(x, yf) - z1 - .02); zp = min(zt(hx), hw + .3) if ridge == 'y' else zt(0); d = front.get('door'); ops = [(a, b, *(wz)) for a, b in front['win']] + ([(d[0], d[1], 0, 2.0)] if d else []); fn(-hx, hx, .0, zp, ops, t=t); w.box((0, .0, .05), (W_, .07, .10), t=t)
        for i, (a, b) in enumerate(front['win']): window(w, a, b, *wz, front.get('ang', (150, 155)), front.get('shut', 'board'), 5, t=t)
        if d: door(w, d[0], d[1], 0, 2.0, (100, 80), 'panel', t=t)
        if ridge == 'y': gabfill(w, hx - .02, zp, zt, gst, t=t)
        w.box((0, .0, zp - .07), (W_, .08, .13), t=t)
    for s, sd in ((1, 1), (3, 3)):
        with w.side(s, hx, hy, z1):                                            # side walls; x runs front to back on the right side, back to front on the left
            a, b = (yf, hy) if s == 1 else (-hy, -yf); q = (lambda x: x) if s == 1 else (lambda x: -x); wn = (sidew or {}).get(s, [(.0, 1.1), (2.2, 3.3)]); wn = [(q(yf + .55 + u), q(yf + .55 + v)) for u, v in wn if yf + .55 + v < hy - .3]; wn = [(min(o), max(o)) for o in wn]; zt = (lambda x: top(hx, q(x)) - z1 - .02); zp = zt(0) if ridge == 'y' else min(zt(hy), zt(-hy)); fn(a, b, .0, zp, [(u, v, *wz) for u, v in wn], t=t); w.box(((a + b) / 2, .0, .05), (b - a, .07, .10), t=t)
            for u, v in wn: window(w, u, v, *wz, (100 + 60 * w.g.random(), 95 + 60 * w.g.random()), front.get('shut', 'board'), 5, t=t)
            if ridge == 'x':
                with w.at(0, 0, 0): gabfill(w, hy - .02, zp, zt, gst, t=t)
    with w.side(2, hx, hy, z1):
        zt = (lambda x: top(-x, hy) - z1 - .02); zp = zt(hx) if ridge == 'y' else zt(0); wn = backw if backw is not None else [(-1.9, -.9), (.9, 1.9)]; fn(-hx, hx, .0, zp, [(u, v, *wz) for u, v in wn], t=t); w.box((0, .0, .05), (W_, .07, .10), t=t)
        for u, v in wn: window(w, u, v, *wz, (130, 140), front.get('shut', 'board'), 5, t=t)
        if ridge == 'y': gabfill(w, hx - .02, zp, zt, gst, t=t)
    return w
def balcony(w, rk='x', gap=None, sides=(1, 1), h=.86, x0=None, x1=None):
    """rail round the front balcony; gap (xa, xb) stays open for the stair"""
    hx, hy, z = w.hx, w.hy, w.z1; y = -hy + .08; x0 = -hx + .06 if x0 is None else x0; x1 = hx - .06 if x1 is None else x1
    if gap:
        if gap[0] - x0 > .3: rail(w, (x0, y, z), (gap[0], y, z), h, rk)
        if x1 - gap[1] > .3: rail(w, (gap[1], y, z), (x1, y, z), h, rk)
    else: rail(w, (x0, y, z), (x1, y, z), h, rk)
    for s, x in zip(sides, (-hx + .06, hx - .06)):
        if s: rail(w, (x, y, z), (x, w.yf, z), h, rk, ends=(False, True))
def pots(w, a, b, n, z, s=(.32, .5), kind=None, j=.03):
    """row of potted plants from a to b (x, y)"""
    a, b = np.array(a, float), np.array(b, float)
    for i in range(n):
        p = a + (b - a) * ((i + .5) / n) + w.g.normal(size=2) * j; pot(w, p[0], p[1], z, s[0] + (s[1] - s[0]) * w.g.random(), kind)
def shelfrail(w, x0, x1, y, z, d=.24):
    """plank on the outside of the balcony rail for pots"""
    w.box(((x0 + x1) / 2, y - d / 2 - .05, z), (x1 - x0, d, .028 * w.th)); 
    for x in np.arange(x0 + .2, x1, 1.1): w.beam((x, y - .04, z - .26), (x, y - d - .02, z - .02), .03 * w.th, .04 * w.th)
def pipe(w, P, r=.017, c=(.18, .38, .75)):
    """blue water pipe, as seen on every house of the village"""
    if w.lod < 2: w.add(tube(fillet(np.array(P, float), .06, 2), r * w.th, 8, 'plastic').tint(c if w.k != 'H' else (.22, .28, .36)))
def growhouse(w, n=26):
    """horror growth along the eaves, moss at the feet"""
    if w.k != 'H': return
    g = w.g; hx, hy = w.hx + .8, w.hy + .5; a = g.random(n); e = g.integers(0, 4, n); C = np.array([((q * 2 - 1) * hx, -hy, 0) if k == 0 else (hx, (q * 2 - 1) * hy, 0) if k == 1 else ((q * 2 - 1) * hx, hy, 0) if k == 2 else (-hx, (q * 2 - 1) * hy, 0) for q, k in zip(a, e)]); C[:, 2] = [w.top(np.clip(x, -w.hx, w.hx), np.clip(y, -w.hy, w.hy)) - .30 for x, y, _ in C]; growth(w, C, (.4, 1.9)); C = np.c_[(g.random(24) * 2 - 1) * w.hx * 1.05, (g.random(24) * 2 - 1) * w.hy * 1.05, np.zeros(24)]; moss(w, C, .30, flat=.28)
@asset('MaeKampong_House_A', 'Mae Kampong', 'บ้านไม้แม่กำปอง แบบ 1')
def mkA(st):
    """gable to the street, crossed-lath balcony with lanterns, open undercroft with firewood"""
    w = mkhouse(st, 1, 5.8, 6.8, 2.45, 2.15, st.pick(1.75, 1.65, 2.2), .85, .75, 1.55, 'zinc', 'y', t=(1, .97, .94)); hx, hy, z1 = w.hx, w.hy, w.z1; run = 2.35
    balcony(w, 'x', (hx - 1.25, hx - .22)); lanternrow(w, (-hx - .1, -hy - .30, w.top(hx, 0) - .02), (hx + .1, -hy - .30, w.top(hx, 0) - .02), 9, .125, .06)
    with w.at(hx - .74, -hy - run, 0): stair(w, .95, .04, z1, run, (True, True), 'bars'); w.add(box(1.2, .55, .10, .02, 'concrete', True).mv(0, -.18, 0))
    shelfrail(w, -hx + .1, hx - 1.4, -hy + .04, z1 + .84); pots(w, (-hx + .2, -hy - .12), (hx - 1.5, -hy - .12), 7, z1 + .856, (.26, .40)); pots(w, (-hx + .35, -hy + .42), (-hx + .35, w.yf - .3), 2, z1, (.4, .55))
    # undercroft: back half boarded in on a stone footing, front half open
    yb = .2
    for s in (1, 3):
        with w.side(s, hx, hy): a, b = (yb, hy) if s == 1 else (-hy, -yb); q = (a + b) / 2; w.box((q, .10, .20), (b - a, .16, .40), m='concrete', t=(.8, .78, .74), b=.015); boards(w, a, b, .40, z1 - .34, [(q - .5, q + .5, 1.05, 1.75)] if s == 1 else [], y=.02); window(w, q - .5, q + .5, 1.05, 1.75, (120, 140)) if s == 1 else None
    with w.side(2, hx, hy): w.box((0, .10, .20), (2 * hx, .16, .40), m='concrete', t=(.8, .78, .74), b=.015); boards(w, -hx, hx, .40, z1 - .34, y=.02)
    with w.at(0, yb, 0): w.box((0, .10, .20), (2 * hx, .16, .40), m='concrete', t=(.8, .78, .74), b=.015); boards(w, -hx, hx, .40, z1 - .34, [(-.45, .45, .40, z1 - .5)], y=.02); door(w, -.45, .45, .40, z1 - .5, (70,), 'board')
    with w.at(-hx + 1.15, yb - .52, 0): firewood(w, 1.75, 1.15, .42)
    with w.at(hx - 1.15, yb - .35, 0): bench(w, 1.5)
    bulb(w, 0, -hy + 1.6, z1 - .30, .35, lit=w.k != 'H'); bulb(w, -.2, -hy + .8, w.top(0, 0) - .45, .9, lit=True); sandals(w, hx - .75, w.yf - .32, z1, 0, 2, -.32); sandals(w, hx - 1.1, -hy - run - .1, .10, 20, 1); jar(w, -hx + .42, yb - .95, 0, .24, .5); dipper(w, -hx + .42, yb - .95, .56, 30)
    with w.at(hx - 1.6, yb - .02, 0): broom(w, (0, -.05, 1.35), (.12, -.22, .03))
    basket(w, hx - .7, yb - .35, .42, .16, .2, ('paper', (.9, .45, .15))); 
    with w.side(3, hx, hy): washing(w, (-hy + .3, -.45, z1 + 1.55), (hy - bal_(w) - .2, -.45, z1 + 1.55), 5)
    for y in (-w.hy + 1.7, w.hy - .35): w.beam((-w.hx, y, z1 + 1.58), (-w.hx - .5, y, z1 + 1.56), .04 * w.th, .05 * w.th)
    pipe(w, [(hx + .06, hy - .4, .1), (hx + .06, hy - .4, z1 - .5), (hx + .06, w.yf + .3, z1 - .5), (hx + .06, w.yf + .3, z1 + .8)]); dish(w, hx + .32, hy - .3, z1 + 1.7, 40); w.beam((hx, hy - .3, z1 + 1.35), (hx + .34, hy - .3, z1 + 1.35), .04, .04, m='steel')
    growhouse(w); debris(w, -hx - .5, -hy - .4, 8, 1.0); return fin(w, lean=(.028, -.012), sag=.20, H=6.3, col=(-hx - .8, -hy - .7, 3.4, 1.15))
def bal_(w): return w.yf + w.hy
TEAL = np.array([.125, .56, .54])
def leanto(w, x0, x1, zh, zl, out, kind='zinc', posts=True, y=0., t=(1, 1, 1), zp=0., poles='wood', bars=2.2, brace=False):
    """awning or lean-to in a wall frame: leaves the wall at zh, reaches `out` metres to -y at zl"""
    L = x1 - x0; ck = dict(m='paint', t=TEAL / w.t0) if w.k == 'S' and kind == 'zinc' else dict(t=t)      # one large teal area on the stylish houses
    with w.at((x0 + x1) / 2, y, 0, -90):
        S = Slope(w, curved((0, zh), (out, zl), w.st.pick(0, 0, .35)), -L / 2, L / 2, 21, .33); cover(w, S, kind, **ck); underroof(w, S, .55, (.045, .08), bat=.8 if kind == 'zinc' else .235, bs=(.045, .03) if kind == 'zinc' else (.035, .025)); fascia(w, S, .10); xe = out - .16; ze = float(np.interp(xe, S.cv[:, 0], S.cv[:, 1])) - .16 * w.th; w.beam((xe, -L / 2 + .05, ze - .04), (xe, L / 2 - .05, ze - .04), .06 * w.th, .10 * w.th)
        n = max(1, round(L / bars))
        for q in np.linspace(-L / 2 + .12, L / 2 - .12, n + 1):
            if posts: post(w, xe, q, zp, ze - .08, .085, t=(.95, .95, .95))
            elif brace: w.beam((xe, q, ze - .06), (.04, q, zh - .85), .05 * w.th, .06 * w.th)
def watersheet(w, x0, x1, y0, y1, z, seed=0, fall=None, nx=None, t=(1, 1, 1), edge=None):
    """still or running water with a soft uneven surface; edge(x, y) -> 0..1 calms it at the rim"""
    nx = nx or max(2, int((x1 - x0) / (.16, .4, 1)[w.lod])); ny = max(2, int((y1 - y0) / (.16, .4, 1)[w.lod])); X, Y = np.meshgrid(np.linspace(x0, x1, nx + 1), np.linspace(y0, y1, ny + 1), indexing='ij'); q = np.c_[X.ravel(), Y.ravel() * .55, 0 * X.ravel()]; a = w.st.pick(.022, .010, .016); Z = z + a * vnoise(q, 2.2, seed, 2).reshape(X.shape) + a * .4 * vnoise(q, 7., seed + 1, 1).reshape(X.shape); p = grid(np.stack([X, Y, Z], -1), 'water', np.stack([X, Y], -1)); p = p if normals(p)[:, 2].sum() > 0 else p.flip(); w.add(p.tint(t))
def pool(w, cx, cy, rx, ry, z, seed=0, t=(1, 1, 1)):
    """natural pool with an uneven shore, closed down to the ground and ringed with stones"""
    g = np.random.default_rng(seed + 31); n = (56, 28, 14)[w.lod]; m = (9, 4, 2)[w.lod]; a = np.arange(n) / n * 2 * np.pi; f = 1 + .34 * vnoise(np.c_[np.cos(a), np.sin(a), 0 * a + seed], 1.4, seed + 2, 2); o = np.c_[np.cos(a) * rx * f, np.sin(a) * ry * f]; q = np.r_[np.linspace(0, 1, m + 1)[1:], 1.03]
    P = np.stack([np.c_[cx + o[:, 0] * u, cy + o[:, 1] * u, np.zeros(n)] for u in q], 1); P[..., 2] = z + w.st.pick(.014, .006, .010) * vnoise(P.reshape(-1, 3), 2.2, seed, 2).reshape(P.shape[:2]); P[:, -1, 2] = .002; P = np.concatenate([P, P[:1]]); p = grid(P, 'water', P[..., :2]); w.add((p if normals(p)[:, 2].sum() > 0 else p.flip()).tint(t))
    c = P[0:1, 0]; fan = ngon(P[:-1, 0], 'water'); w.add((fan if normals(fan)[0, 2] > 0 else fan.flip()).tint(t))
    k = round((rx + ry) * 5.2); b = (np.arange(k) + .5 * g.random(k)) / k * 2 * np.pi; r = np.stack([np.interp(b % (2 * np.pi), np.r_[a, 2 * np.pi], np.r_[o[:, j], o[0, j]]) for j in (0, 1)], 1); e = .24 + .26 * g.random(k); stones(w, np.c_[cx + r[:, 0] * 1.02, cy + r[:, 1] * 1.02, e * .18], np.c_[e * 1.3, e, e * .72], sq=.88, n=(2, 2, 1)[w.lod])
def foam(w, C, s=.10, n=None):
    """white water: small flat blobs"""
    C = np.asarray(C, float).reshape(-1, 3)
    if len(C) and w.lod < 2 and w.k != 'H': z = s * (.5 + w.g.random(len(C))); stones(w, C, np.c_[z * 1.35, z * (.7 + .8 * w.g.random(len(C))), z * .11], 'cloth', (.56, .66, .62) if w.k == 'N' else (1.1, 1.15, 1.2), 2, 1., .1, 60, rough=.3)
def waterfall(w, x0, x1, y, zt, zb, seed=0, out=.18):
    """little fall over a stone step, running to -y: a thin clear sheet, two veils of white streaks in front of it, froth where it lands"""
    from .a_nature import flowsheet, foamcards
    st, g = w.st, w.g; k = (12, 6, 4)[w.lod]; t = np.linspace(0, 1, k); dz = zt - zb; W = x1 - x0; xc = (x0 + x1) / 2; nx = max(3, int(W / (.09, .22, .5)[w.lod])); a = np.c_[0 * t, np.linspace(y + .42, y + .10, k), np.full(k, zt + .012)][:-1]; f = np.c_[0 * t, y + .10 - .05 - (out + .10) * t ** .62, zt + .008 - (dz + .03) * t ** 1.9]; P = np.r_[a, f]; wd = np.r_[np.linspace(W * 1.04, W, k - 1), W * np.linspace(1., .93, k)]
    w.add(flowsheet(P, wd, xc, 'water', nx, seed, .016).tint(st.pick((2.3, 2.5, 2.35), (1.5, 1.6, 1.55), (1.2, 1.4, 1.5))))
    c = st.pick((.92, .98, .98), (.42, .47, .46), (1., 1., 1.)); w.add(flowsheet(P[k - 3:], wd[k - 3:] * .97, xc, 'foam', nx, seed + 3, .016, .012, sc=1.15).tint(np.array(c) * (.60, .68, .68)))
    if w.lod < 2:
        w.add(flowsheet(P[k - 1:], wd[k - 1:] * .86, xc + .02, 'foam', nx, seed + 8, .030, .034, sc=1.7).tint(c)); m = max(5, int(W * (46, 14)[w.lod])); u = g.uniform(-.50, .50, m) * W; yy = f[-1, 1] - .05 + g.normal(-.03, .05, m); sz = g.uniform(.05, .13, m); c = np.array(c) * (.80, .86, .85)
        w.add(foamcards(np.stack([xc + u, yy, zb + .012 + g.random(m) * .012], 1), nz(np.stack([g.normal(0, .5, m), -np.ones(m), 0 * u], 1)), np.array([0, 0, 1.]), sz * 1.25, g).tint(c)); n = m // 2; w.add(foamcards(np.stack([xc + u[:n], yy[:n] + .05, np.full(n, zb - .015)], 1), nz(np.stack([g.normal(0, .3, n), g.normal(-.3, .2, n), np.ones(n)], 1)), np.stack([g.normal(0, .3, n), -np.ones(n), 0 * u[:n] + .2], 1), sz[:n] * .62, g).tint(c))
@asset('MaeKampong_House_B', 'Mae Kampong', 'บ้านไม้แม่กำปอง แบบ 2')
def mkB(st):
    """long side to the street, mossy cement tiles, closed ground floor, washing on the balcony"""
    w = mkhouse(st, 2, 7.4, 6.2, 2.55, 2.1, st.pick(1.95, 1.8, 2.5), .95, .65, 1.45, 'tile', 'x', t=(1.02, .96, .92), style='lap', front=dict(door=(.6, 2.0), win=[(-2.9, -1.8), (-1.2, -.1)], ang=(160, 160)), sidew={1: [(.9, 2.1)], 3: [(.3, 1.4), (2.3, 3.4)]}, backw=[(-2.4, -1.3), (1.2, 2.3)], gst='board', bow=.10, ck=dict(shape='dia', size=(.255, .235, .015))); hx, hy, z1 = w.hx, w.hy, w.z1
    balcony(w, 'slat', None, (0, 1)); g0 = -hx + .06; rail(w, (g0, -hy + .08, z1), (g0, -hy + .30, z1), .86, 'slat'); yk = -hy + .02
    with w.at(-hx - 2.4, w.yf - .62, 0, -90): stair(w, .95, .04, z1, 2.4, (False, True), 'bars', closed=False); w.add(box(1.2, .6, .10, .02, 'concrete', True).mv(0, -.2, 0))
    w.box((0, 0, .09), (w.hx * 2 + .3, hy * 2 + .2, .18), m='concrete', t=(.82, .8, .76), b=.02)
    with w.side(0, hx, hy):
        with w.at(0, .15, 0): ops = [(-2.7, -1.1, .95, 2.0), (-.5, 1.3, .18, 2.15), (2.0, 3.0, .95, 1.9)]; boards(w, -hx, hx, .18, z1 - .34, ops, bw=.22); window(w, *ops[0], (150, 150), 'panel', 6); door(w, *ops[1], (100, 104), 'board'); window(w, *ops[2], (120, 60), 'panel', 5); word(w, 'บ้านไม้', .001, 0, -9) if False else None
    for s in (1, 2, 3):
        with w.side(s, hx, hy): q = hy if s != 2 else hx; boards(w, -q, q, .18, z1 - .34, [(-.6, .5, 1.0, 1.9)] if s != 2 else [], y=.04, bw=.22); window(w, -.6, .5, 1.0, 1.9, (140, 120), 'panel') if s != 2 else None
    with w.side(1, hx, hy): leanto(w, -.4, 3.0, 2.0, 1.55, 1.45, 'zinc', True); w.box((1.3, -.9, .06), (3.2, 1.7, .12), m='concrete', t=(.75, .73, .7), b=.02)
    with w.at(hx + .62, 1.9, .12, 90): firewood(w, 1.9, .95, .40)
    jar(w, hx + .55, .55, .12, .25, .52); dipper(w, hx + .55, .55, .70, 200); jar(w, hx + 1.1, .35, .12, .20, .40, False); basket(w, hx + 1.0, .95, .12, .22, .3)
    pots(w, (-hx + .3, -hy - .28), (-.8, -hy - .28), 5, 0, (.35, .6)); pots(w, (1.6, -hy - .30), (hx - .1, -hy - .30), 4, 0, (.3, .55)); shelfrail(w, -.6, hx - .2, -hy + .04, z1 + .84); pots(w, (-.5, -hy - .12), (hx - .3, -hy - .12), 7, z1 + .856, (.24, .38))
    washing(w, (-hx + .3, -hy + .42, z1 + 1.72), (.4, -hy + .42, z1 + 1.72), 4); lanternrow(w, (.7, -hy - .22, w.top(0, -hy) + .02), (hx, -hy - .22, w.top(0, -hy) + .02), 5, .13, .04); bulb(w, .4, -hy + .55, z1 - .30, .25, lit=w.k != 'H'); bulb(w, 1.3, w.yf - .5, w.top(0, w.yf - .5) - .02, .45, lit=True)
    with w.at(-1.9, -hy - .75, 0): bench(w, 1.4, back=True)
    sandals(w, .1, -hy - .10, .18, 0, 2); sandals(w, -hx + .5, w.yf - .25, z1, 90, 1)
    with w.at(1.55, -hy + .10, .18): broom(w, (0, -.03, 1.3), (.10, -.18, .02))
    with w.at(hx - .5, -hy - .02, 1.98): sign(w, 'ใบชา', .75, .26)
    pipe(w, [(-hx - .06, hy - .5, .1), (-hx - .06, hy - .5, z1 - .6), (-hx - .06, .2, z1 - .6), (-hx - .06, .2, z1 + .6)]); dish(w, -hx - .3, hy - .6, z1 + 1.4, -60); growhouse(w, 30); debris(w, hx + .6, -hy - .5, 9, 1.1); return fin(w, lean=(-.022, -.018), sag=.24, H=6.4, col=(hx + .7, -hy - .9, 3.6, 1.25))
@asset('MaeKampong_House_C', 'Mae Kampong', 'บ้านไม้แม่กำปอง แบบ 3')
def mkC(st):
    """small house on a stone retaining base, tiled gable with a lower kitchen roof of old iron at the side"""
    w = mkhouse(st, 3, 4.8, 6.0, 2.15, 2.0, st.pick(1.75, 1.7, 2.3), .75, .70, 1.35, 'tile', 'y', t=(.96, .96, .96), style='board', front=dict(door=(.5, 1.6), win=[(-1.7, -.5)], ang=(155, 150), shut='board'), sidew={1: [(.2, 1.2), (2.2, 3.2)], 3: [(2.4, 3.3)]}, backw=[(-.6, .6)], nx=3, gst='sun', bow=.10); hx, hy, z1 = w.hx, w.hy, w.z1; hs = 1.05
    for s, L in ((0, 2 * hx + .5), (1, 2 * hy + .4), (2, 2 * hx + .5), (3, 2 * hy + .4)):
        with w.side(s, hx + .22, hy + .20):
            if s == 0: w.M[-1] = w.M[-1] @ M4(t=(-.55, 0, 0)); stonewall(w, 2 * hx - .6, hs, .4, .29, seed=1)
            else: stonewall(w, L, hs, .4, .31, seed=s + 1)
    w.box((-.55, 0, hs - .08), (2 * hx - .8, 2 * hy - .1, .12), m='concrete', t=(.7, .68, .64), b=.01)
    balcony(w, 'bal', (hx - 1.05, hx - .12)); 
    with w.at(hx - .58, -hy - 2.05, 0): stair(w, .9, .04, z1, 2.05, (True, True), 'bars')
    with w.side(3, hx, hy, 0): leanto(w, -hy + 1.4, .9, z1 + 1.15, z1 + .72, 1.75, 'zinc', True, zp=0); xa, xb = -hy + 1.45, .85
    with w.at(-hx - .80, (hy - 1.45 - .85) / 2 + .0, 0): Lk = 3.6; deck(w, -.80, .72, -Lk / 2, Lk / 2, 1.30, .16, .026, 'y', .6, 1.4)
    with w.side(3, hx + 1.55, hy, 1.30): boards(w, -hy + 1.45, .80, 0, z1 - 1.30 + .55, [(-1.5, -.5, .5, 1.15)], bw=.2); window(w, -1.5, -.5, .5, 1.15, (130, 130))
    jar(w, -hx - .45, -1.1, 1.30, .20, .42); dipper(w, -hx - .45, -1.1, 1.78, 0); basket(w, -hx - 1.0, -1.0, 1.30, .19, .25, ('paper', (.75, .2, .12)))
    lanternrow(w, (-hx + .1, -hy - .28, w.top(hx, 0) - .02), (hx - .1, -hy - .28, w.top(hx, 0) - .02), 6, .125, .05); shelfrail(w, -hx + .1, hx - 1.2, -hy + .04, z1 + .84); pots(w, (-hx + .2, -hy - .12), (hx - 1.3, -hy - .12), 6, z1 + .856, (.26, .4)); bulb(w, -.9, -hy + .8, w.top(-.9, 0) - .05, .55, lit=True); sandals(w, hx - .6, w.yf - .3, z1, 0, 2, -.3); pots(w, (-hx + .2, -hy - .75), (hx - 1.7, -hy - .75), 4, 0, (.4, .65), 'fern')
    ferns(w, [(-hx + .4 * i, -hy - .34, .35 + .4 * (i % 2)) for i in range(5)], .28, ('fern',))
    with w.at(hx + .72, .9, 0, 90): firewood(w, 1.8, 1.0, .40)
    with w.side(1, hx, hy): washing(w, (-hy + .2, -.42, z1 + 1.5), (.9, -.42, z1 + 1.5), 4)
    for y in (-hy + .2, .9): w.beam((hx, y, z1 + 1.53), (hx + .47, y, z1 + 1.51), .04 * w.th, .05 * w.th)
    pipe(w, [(-hx + .3, hy + .28, .1), (-hx + .3, hy + .28, z1 + .4), (-hx + .3, hy + .06, z1 + .5)]); C = np.c_[(w.g.random(26) * 2 - 1) * (hx + .3), np.full(26, -hy - .22), hs * w.g.random(26)]; moss(w, C, .14, flat=.5); growhouse(w, 24); debris(w, -hx - 1.2, -hy - .2, 8, 1.); return fin(w, lean=(.02, .02), sag=.22, H=6., col=(-hx - 1.2, -hy - .3, 3.4, 1.1))
def shelf(w, L, z, d=.26, jars=8, y=0):
    """wall shelf with snack jars, tins and cups"""
    w.box((0, y - d / 2, z), (L, d, .026 * w.th)); 
    for x in np.arange(-L / 2 + .15, L / 2, .8): w.beam((x, y - .01, z - .2), (x, y - d + .04, z - .02), .025, .035)
    g = w.g; x = -L / 2 + .12
    while x < L / 2 - .1 and w.lod < 2:
        r = .045 + .03 * g.random()
        if w.k == 'H' and g.random() < .5: x += .2; continue
        glassjar(w, x, y - d / 2, z + .014 * w.th, r * w.st.pick(1, 1, 1.25), .11 + .10 * g.random(), [(.62, .40, .22), (.85, .62, .28), (.45, .50, .28), (.75, .28, .20), (.9, .86, .78)][g.integers(0, 5)]); x += 2 * r + .03 + .05 * g.random() + (0 if w.k != 'S' else .06)
def espresso(w, x, y, z, rz=0):
    with w.at(x, y, z, rz):
        w.box((0, 0, .22), (.62, .42, .30), m='metal', t=(.80, .82, .84) if w.k != 'S' else (.95, .45, .38), b=.03); w.box((0, 0, .04), (.66, .50, .06), m='steel', b=.01); w.box((0, 0, .39), (.60, .38, .03), m='steel', b=.006)
        for a in (-.16, .16): w.add(cyl(.035, .035, .06, 12, .005, 'steel').mv(a, -.24, .20)); w.beam((a, -.26, .22), (a, -.42, .21), .022, .022, m='rubber')
        for i in range(5): cup(w, -.22 + i * .11, 0, .405)
        w.add(tube([(.27, -.22, .30), (.29, -.27, .24), (.29, -.27, .10)], .007, 6, 'steel'), cyl(.028, .028, .012, 12, .003, 'plastic').rot('x', 90).tint((.1, .1, .1)).mv(0, -.21, .28))
def menu(w, W_=.62, H_=.80):
    """chalk board"""
    w.box((0, 0, 0), (W_, .02, H_), m='paint', t=(.10, .13, .12), b=.002, j=0); w.boxn([(0, -.004, s * H_ / 2) for s in (-1, 1)], (W_ + .06, .035, .045)); w.boxn([(s * W_ / 2, -.004, 0) for s in (-1, 1)], (.045, .035, H_)); r = LET['menu'][4]; word(w, 'menu', min(H_ * .82, W_ * .86 / r), 0, 0, -.0115, (.95, .93, .86))
def propshutter(w, x0, x1, z, h, ang=62):
    """top-hung shutter held up by a stick"""
    with w.at(x0, -.05, z, 0, -ang if w.k != 'H' else -ang * .45, w.g.normal() * 3 if w.k == 'H' else 0): w.M[-1] = w.M[-1] @ M4(t=(0, 0, -h)); leafd(w, x1 - x0, h, 'board', 1)
    if w.k != 'H':
        a = math.radians(ang); y, zz = -.05 - math.sin(a) * h * .93, z - math.cos(a) * h * .93
        for x in (x0 + .12, x1 - .12): w.beam((x, -.06, z - h * .98), (x, y, zz - .02), .03 * w.th, .035 * w.th)
@asset('MaeKampong_ShopHouse', 'Mae Kampong', 'ร้านกาแฟแม่กำปอง')
def mkshop(st):
    """open coffee and snack shop below, crossed-lath balcony and lanterns above, tin awning over the lane"""
    w = mkhouse(st, 4, 7.8, 6.0, 2.85, 2.05, st.pick(1.7, 1.55, 2.2), .9, .65, 1.25, 'zinc', 'x', t=(1.02, .98, .94), style='board', front=dict(door=(-.7, .7), win=[(-3.2, -2.1), (2.1, 3.2)], ang=(160, 150)), sidew={1: [(.9, 2.0), (2.8, 3.8)], 3: [(.9, 2.0), (2.8, 3.8)]}, backw=[(-2.2, -1.1), (1.1, 2.2)]); hx, hy, z1 = w.hx, w.hy, w.z1
    balcony(w, 'x'); lanternrow(w, (-hx - .1, -hy - .30, w.top(0, -hy) - .02), (hx + .1, -hy - .30, w.top(0, -hy) - .02), 11, .13, .07); w.box((0, .0, .08), (2 * hx + .2, 2 * hy + .1, .16), m='concrete', t=(.78, .76, .72), b=.02); zf = .16
    with w.at(0, -hy - .18, z1 + .40): sign(w, 'แม่กำปอง', 2.5, .56, second='COFFEE', lc=st.pick((1, .95, .82), (.8, .75, .65), (1, .95, .85)))
    with w.side(0, hx, hy): leanto(w, -hx - .1, hx + .1, z1 - .30, z1 - .74, 1.55, 'zinc', True, y=.05, t=st.pick((1, 1, 1), (1, 1, 1), (.35, .95, .95)))
    yc = -hy + .22                                                              # counter, open bay, boarded bay with goods
    with w.at(0, yc, zf):
        boards(w, -hx + .1, .75, 0, .92, bw=.17); w.box((-hx / 2 + .4, -.02, .945), (hx + .72, .46, .045)); H = z1 - .5 - zf; boards(w, 2.15, hx, 0, H, [(2.45, 3.45, .95, 1.80)], bw=.17); frame_(w, 2.45, 3.45, .95, 1.80); propshutter(w, 2.46, 3.44, 1.80, .84); boards(w, -hx + .1, hx, H - .30, H, bw=.2); w.box((.75, .0, H / 2), (.10, .10, H)); w.box((2.12, .0, H / 2), (.10, .10, H)); 
        for a in np.linspace(-hx + .1, .75, 4)[:-1]: propshutter(w, a + .05, a + (hx + .65) / 3 - .05, H - .30, .92, 70)
        for x in np.linspace(-hx + .1, .75, 4)[1:-1]: w.box((x, .02, .92 + (H - 1.2) / 2), (.07, .07, H - 1.2))
        espresso(w, -2.7, .02, .97); [cup(w, -1.9 + .16 * i, -.08 + .05 * (i % 2), .97, (1, 1, 1), 1.15) for i in range(3)]; [glassjar(w, -1.2 + i * .19, -.04, .97, .075, .20, c) for i, c in enumerate(((.55, .33, .18), (.85, .6, .25), (.42, .5, .25), (.8, .3, .2), (.9, .85, .7), (.5, .3, .2)))]; basket(w, .35, -.02, .97, .15, .14, ('paper', (.95, .62, .2)))
    for s in (1, 3):
        with w.side(s, hx, hy): boards(w, -hy, hy, zf, z1 - .34, [(-1.2, .0, 1.0, 1.9)], y=.03, bw=.2); window(w, -1.2, .0, 1.0, 1.9, (150, 140))
    with w.side(2, hx, hy): boards(w, -hx, hx, zf, z1 - .34, y=.03, bw=.2)
    with w.at(-1.4, hy - .10, 0): [shelf(w, 3.6, z) for z in (1.05, 1.45, 1.85)]; 
    with w.at(2.4, hy - .10, 1.65): menu(w, .95, 1.1)
    with w.at(2.8, yc - .06, zf + 2.02): sign(w, 'ร้านค้า', .95, .26)
    with w.at(1.45, 1.0, zf): table(w, 1.1, .7); [stool(w, a, b) for a, b in ((-.75, 0), (.75, .1), (0, -.62))]; cup(w, .2, .1, .72); cup(w, -.25, -.08, .72)
    with w.at(-2.0, -hy - .55, 0): bench(w, 1.9)
    for x in (-.4, .15): stool(w, x, -hy - .45, 0, .15, .46)
    with w.at(1.45, -hy - 1.55, z1 - .98): w.add(strands([[(s * .28, 0, .30), (s * .28, 0, .12)] for s in (-1, 1)], .005, 'steel', 4)); sign(w, 'กาแฟ', .78, .34, bt=(.9, .85, .8))
    with w.at(hx + .18, -hy + .3, 1.95): w.beam((-.2, 0, .32), (.42, 0, .32), .035, .035); w.add(lathe([(.001, -.018), (.24, -.018), (.255, -.010), (.255, .010), (.24, .018), (.001, .018)], 28, 'oldwood', cap=False).tint((1.1, 1.05, 1)).rot('x', 90).mv(.14, 0, 0)); word(w, 'cup', .30, .14, 0, -.0185, (1, .93, .8))
    pots(w, (-hx + .25, -hy - .28), (-3.2, -hy - .28), 1, 0, (.5, .6)); pots(w, (2.2, -hy - .25), (hx - .1, -hy - .25), 4, 0, (.35, .6)); basket(w, 2.4, -hy - .75, 0, .24, .26, ('paper', (.80, .55, .25))); basket(w, 3.0, -hy - .78, 0, .22, .22, ('villeaf', (.7, .85, .5))); [bulb(w, x, -hy + .9, z1 - .30, .45, lit=(w.k != 'H' or x == -.6)) for x in (-2.6, -.6, 1.5)]; bulb(w, 2., w.yf - .5, w.top(0, w.yf - .5) - .02, .4, lit=w.k != 'H'); bulb(w, 1.4, 1.0, z1 - .30, .6, lit=w.k != 'H')
    with w.at(2.8, yc - .09, zf): w.boxn([(x, -.02, .55 + .28 * (i % 2)) for i, x in enumerate((-.45, -.15, .15, .45))], (.22, .012, .26), m='paper', t=(.95, .9, .8)); 
    pipe(w, [(hx + .06, hy - .4, .1), (hx + .06, hy - .4, z1 - .5), (hx + .06, -hy + .2, z1 - .5), (hx + .06, -hy + .2, z1 + 1.9)], .02); dish(w, hx + .42, .6, z1 + 1.2, 60); w.beam((hx, .6, z1 + .85), (hx + .44, .6, z1 + .85), .04, .04, m='steel'); growhouse(w, 30); debris(w, 2.4, -hy - 1.4, 9, 1.0); return fin(w, lean=(.016, -.02), sag=.22, H=6.5, col=(hx + .8, -hy - 1.4, 3.7, 1.2))
def string(w, P, n, r=.028, lit=True):
    """festoon of small bulbs along the polyline P"""
    P = resample(catmull(P, 6), 4 * n + 1); w.add(strands([P], .005, 'rubber', 4))
    for i in range(n):
        q = P[4 * i + 2]
        if w.k == 'H' and w.g.random() < .5: continue
        on = lit and not (w.k == 'H' and w.nl); w.nl += bool(on)
        if w.lod < 2: w.add(lathe([(.012, 0), (.014, -.035)][::-1], 9, 'rubber').mv(*q))
        r_ = r * w.st.pick(1, 1, 1.4); w.add(lathe([(.001, -.035 - 2 * r_), (r_ * .8, -.035 - 1.65 * r_), (r_, -.035 - r_), (r_ * .7, -.035 - r_ * .3), (.012, -.033)], 9, ('glowcold' if w.k == 'H' else 'glow') if on else 'glass', cap=False).mv(*q))
def cushion(w, x, y, z, s=.42, c=(.8, .3, .25), rz=0, h=.10):
    """square floor cushion"""
    p = rock(5, (5, 3, 2)[w.lod], .42, .02, 'cloth', (s, s, h * w.st.pick(1, 1, 1.3))); w.add(p.rot('z', rz + 45 * 0).tint(np.asarray(c) * w.st.pick(1, .55, 1)).mv(x, y, z + h * .46))
@asset('MaeKampong_CoffeeDeck', 'Mae Kampong', 'ลานกาแฟริมห้วย')
def mkdeck(st):
    """terrace on tall posts over the stream: bar rail with stools towards the water, low tables, half a roof, lamps on a line"""
    w = W(st, 5, t=(1.05, 1., .95)); hx, hy, z = 3.8, 2.4, 2.05; g = w.g
    for i, x in enumerate(np.linspace(-hx + .15, hx - .15, 4)):
        for j, y in enumerate((-hy + .15, .1, hy - .15)): post(w, x, y, 0, z - .30 if j else z + (.0 if i % 3 else 0) - .30, .17, True); 
    for i, x in enumerate(np.linspace(-hx + .15, hx - .15, 4)[:-1]):
        for y, s in ((-hy + .15, 1), (hy - .15, -1)): w.beam((x, y, .45 if s > 0 else z - .5), (x + 2.45, y, z - .5 if s > 0 else .45), .05 * w.th, .09 * w.th)
    stones(w, np.c_[(g.random(26) * 2 - 1) * hx, (g.random(26) * 2 - 1) * hy, np.full(26, .12)], np.c_[.35 + .55 * g.random(26), .35 + .4 * g.random(26), .25 + .35 * g.random(26)], sq=.9, n=4)
    deck(w, -hx, hx, -hy, hy, z, .15, .032, 'y', .55, 2.1); rail(w, (-hx + .06, -hy + .07, z), (hx - .06, -hy + .07, z), .95, 'x', 1.85); rail(w, (-hx + .06, -hy + .07, z), (-hx + .06, hy - .9, z), .95, 'x', 1.6, ends=(False, True)); rail(w, (hx - .06, -hy + .07, z), (hx - .06, hy - .06, z), .95, 'x', 1.6, ends=(False, True))
    w.box((-.6, -hy + .16, z + 1.0), (5.6, .34, .045)); [stool(w, x, -hy + .62, z, .16, .62) for x in np.arange(-3.0, 1.9, .72)]; [cup(w, x, -hy + .2, z + 1.022, (1, 1, 1), 1.15) for x in (-2.9, -1.4, .1)]; pots(w, (.9, -hy + .15), (2.1, -hy + .15), 3, z + 1.022, (.24, .34))
    with w.at(0, 0, z):                                                        # roofed half: four posts and an iron roof
        x0, x1, y0, y1 = -.2, hx - .25, -.7, hy - .2; n = 2
        for x in (x0, x1):
            for y, h in ((y0, 2.55), (y1, 2.05)): post(w, x, y, 0, h, .11, True, False)
        with w.at((x0 + x1) / 2, y0 - .55, 0, 90): S = Slope(w, np.array([(0, 2.78), (y1 - y0 + 1.05, 2.05)]), -(x1 - x0) / 2 - .45, (x1 - x0) / 2 + .45, 8, .36); cover(w, S, 'zinc'); underroof(w, S, .9, (.05, .09), .82, (.05, .035)); fascia(w, S, .11); [barge(w, S, s * ((x1 - x0) / 2 + .45), s, .14) for s in (-1, 1)]
        for y, h in ((y0, 2.52), (y1, 2.02)): w.beam((x0 - .3, y, h - .02), (x1 + .3, y, h - .02), .07 * w.th, .11 * w.th)
        bulb(w, 1.6, .5, 2.28, .55, lit=True); lanternrow(w, (x0 - .2, y0 - .06, 2.44), (x1 + .2, y0 - .06, 2.44), 5, .13, .03)
        with w.at(1.55, .45, 0): table(w, 1.1, .75, .36); cup(w, .2, .1, .36, s=1.15); cup(w, -.3, -.1, .36, s=1.15); [cushion(w, a, b, 0, .46, c) for a, b, c in ((-.85, 0, (.75, .2, .16)), (.85, .05, (.25, .42, .5)), (0, .72, (.85, .62, .3)), (.1, -.72, (.5, .55, .3)))]
        with w.at(-2.4, .3, 0): table(w, 1.0, .65, .70); [stool(w, a, b) for a, b in ((-.72, 0), (.72, 0))]; cup(w, .15, 0, .70); cup(w, -.2, .12, .70)
        with w.at(-1.6, hy - .45, 0): bench(w, 1.7, back=True)
    P = [(-hx + .1, -hy + .1, z + 2.35), (-1.6, -hy + .2, z + 2.0), (-.2, -.7, z + 2.4), (-1.6, .6, z + 2.05), (-hx + .1, hy - 1.0, z + 2.35)]; string(w, P, 13)
    for x, y in ((-hx + .1, -hy + .1), (-hx + .1, hy - 1.)): w.add(pole((x, y, z), (x, y, z + 2.4), .035 * w.th, 8, .4, w.lod))
    with w.at(-hx + .5, -hy + .02, z + .55): sign(w, 'กาแฟ', .8, .36)
    pots(w, (-3.4, hy - .3), (-2.8, hy - .3), 1, z, (.6, .7), 'taro'); pots(w, (hx - .35, .2), (hx - .35, hy - .4), 3, z, (.4, .6)); moss(w, np.c_[(g.random(20) * 2 - 1) * hx, (g.random(20) * 2 - 1) * hy, .2 + 0 * g.random(20)], .22); ferns(w, [((-1) ** i * (1.2 + .5 * i), -hy + .4 * i, .1) for i in range(5)], .5)
    growth(w, np.c_[(g.random(18) * 2 - 1) * hx, np.full(18, -hy), np.full(18, z - .1)], (.4, 1.7)); debris(w, -hx + .5, -hy - .3, 7, .9); return fin(w, lean=(.0, -.02), sag=.12, H=5, col=(-hx - .2, -hy - .2, 3.2, .85))
@asset('MaeKampong_Homestay', 'Mae Kampong', 'โฮมสเตย์แม่กำปอง')
def mkhome(st):
    """larger guest house: hipped roof with small gables, gallery on two sides, sawn balusters, sign at the stair"""
    w = W(st, 6, t=(1.06, 1., .93)); g = w.g; hx, hy, z1, h = 4.7, 3.4, 2.5, 2.25; gx, gy = 1.3, 1.45; k = w.th; ze = z1 + h - .22; zr = ze + st.pick(2.75, 2.6, 3.3); xb = 1.25; zb = zr - 1.15
    with w.at(rz=90): un = hipgable(w, hy + .85, hx + .85, zr, zb, ze, xb, hx - 1.05, hx - .65, 'tile', .10, 7, ck=dict(size=(.24, .27, .016)))
    top = lambda x, y: un(y, x) - .02; w.top, w.hx, w.hy, w.z1, w.yf = top, hx, hy, z1, -hy + gy
    xs = np.linspace(-hx + .09, hx - .09, 5); ys = np.array([-hy + .09, -hy + gy + .09, .75, hy - .09])
    for x in xs:
        for y in ys: post(w, x, y, 0, min(top(x, y), z1 + h + .15) if (x in (xs[0], xs[-1]) or y in (ys[0], ys[-1])) else z1 - .2, .18)
    deck(w, -hx, hx, -hy, hy, z1, .17, .028, 'x', .55, None)
    for y in ys: w.beam((-hx - .2, y, z1 - .24 * k), (hx + .2, y, z1 - .24 * k), .10 * k, .20 * k)
    for a, b in (((-hx, ys[0]), (hx, ys[0])), ((-hx, ys[-1]), (hx, ys[-1])), ((xs[0], -hy), (xs[0], hy)), ((xs[-1], -hy), (xs[-1], hy))): zt = min(top(*a), top(*b), top((a[0] + b[0]) / 2, (a[1] + b[1]) / 2)) - .05; w.beam((*a, zt), (*b, zt), .10 * k, .15 * k, ext=.1)
    x0, x1, y0, y1 = -hx + gx, hx, -hy + gy, hy; H = h + .02; wz = (.8, 1.9)       # rooms, gallery in front and on the left
    def zt(x, y): return top(x, y) - z1 - .03
    with w.at(0, y0, z1):
        D_ = [(-2.6, -1.5), (1.6, 2.7)]; N_ = [(-.9, .1), (.5, 1.2), (3.2, 4.2)]; lap(w, x0, x1, .05, H, [(a, b, 0, 2.05) for a, b in D_] + [(a, b, *wz) for a, b in N_], ex=.16)
        for a, b in D_: door(w, a, b, 0, 2.05, (95, 80), 'panel')
        for a, b in N_: window(w, a, b, *wz, (160, 155) if b - a > .8 else (160, 150), 'louver', 5)
        w.box(((x0 + x1) / 2, .02, H + .05), (x1 - x0, .09, .14)); boards(w, x0, x1, H + .1, lambda x: min(zt(x, y0), 9), bw=.2)
    with w.at(x0, 0, z1, -90): lap(w, -y1, -y0, .05, H, [(-1.6, -.5, *wz)], ex=.16); window(w, -1.6, -.5, *wz, (150, 150), 'louver', 5); w.box((-(y0 + y1) / 2, .02, H + .05), (y1 - y0, .09, .14))
    with w.side(1, hx, hy, z1): lap(w, y0, y1, .05, zt(hx, 0), [(-.7, .5, *wz)], ex=.16); window(w, -.7, .5, *wz, (120, 130), 'louver', 5)
    with w.side(2, hx, hy, z1): W2 = [(-3.6, -2.5), (-.6, .5), (2.0, 3.0)]; lap(w, -x1, -x0, .05, zt(0, hy), [(a, b, *wz) for a, b in W2], ex=.16); [window(w, a, b, *wz, (140, 150), 'louver', 5) for a, b in W2]
    yk = -hy + .07; rail(w, (-hx + .07, yk, z1), (.2, yk, z1), .88, 'cut'); rail(w, (1.45, yk, z1), (hx - .07, yk, z1), .88, 'cut'); rail(w, (-hx + .07, yk, z1), (-hx + .07, hy - .1, z1), .88, 'cut', ends=(False, True)); rail(w, (hx - .07, yk, z1), (hx - .07, y0, z1), .88, 'cut', ends=(False, True))
    with w.at(.82, -hy - 2.3, 0): stair(w, 1.15, .04, z1, 2.3, (True, True), 'mid'); w.add(box(1.5, .7, .10, .02, 'concrete', True).mv(0, -.22, 0))
    w.box((.6, .55, .08), (hx * 2 - 1., 2 * hy - 1.0, .16), m='concrete', t=(.8, .78, .74), b=.02)     # rooms below
    with w.at(0, y0 + .55, .16): O = [(-2.9, -1.7, .85, 1.85), (-.9, .4, 0, 2.0), (2.0, 3.4, .85, 1.85)]; boards(w, x0, x1, 0, z1 - .5, O); window(w, *O[0], (155, 150), 'panel', 6); door(w, O[1][0], O[1][1], 0, 2.0, (95, 95), 'panel'); window(w, *O[2], (155, 150), 'panel', 6)
    for s, a, b in ((1, y0 + .55, hy), (2, -hx, -x0), (3, -hy, -y0 - .55)):
        with w.side(s, hx if s != 3 else -x0, hy, .16): boards(w, a, b, 0, z1 - .5, [((a + b) / 2 - .5, (a + b) / 2 + .5, .85, 1.85)]); window(w, (a + b) / 2 - .5, (a + b) / 2 + .5, .85, 1.85, (140, 150), 'panel')
    with w.at(-2.3, -hy - .22, z1 + .50): sign(w, 'โฮมสเตย์', 2.3, .52, second='HOMESTAY')
    with w.at(3.3, y0 + .1, 0): bench(w, 1.6, back=True)
    with w.at(-2.6, y0 - .5, 0): table(w, 1.3, .8); [stool(w, a, b) for a, b in ((-.9, 0), (.9, 0), (0, -.65), (0.1, .7))]; cup(w, .3, .1, .72); cup(w, -.3, -.1, .72)
    zl = top(0, -hy) - .02; lanternrow(w, (-hx, -hy - .3, zl - .08), (hx, -hy - .3, zl - .08), 11, .135, .05); pots(w, (-hx + .3, -hy - .35), (-.2, -hy - .35), 6, 0, (.4, .7)); pots(w, (1.9, -hy - .35), (hx, -hy - .35), 5, 0, (.4, .7)); shelfrail(w, 1.6, hx - .2, -hy + .03, z1 + .86); pots(w, (1.7, -hy - .13), (hx - .3, -hy - .13), 6, z1 + .876, (.26, .4)); [bulb(w, x, -hy + .8, top(x, -hy + .8) - .05, .4, lit=(w.k != 'H' or x == -1.)) for x in (-3.4, -1., 2.6)]; bulb(w, -.2, y0 - .2, z1 - .35, .3, lit=w.k != 'H')
    sandals(w, .4, y0 - .3, z1, 0, 3, .3); sandals(w, .3, y0 + .3, .08, 0, 2); jar(w, hx - .4, y0 + .1, 0, .24, .5); dipper(w, hx - .4, y0 + .1, .56, 10); washing(w, (-hx + .25, y0 + .3, z1 + 1.75), (-hx + .25, hy - .3, z1 + 1.75), 4); w.hx, w.hy = hx, hy; growhouse(w, 34); debris(w, hx + .4, -hy - .7, 10, 1.2); return fin(w, lean=(-.015, -.015), sag=.26, H=7, col=(hx + .9, -hy - .9, 4.2, 1.35))
@asset('MaeKampong_Footbridge', 'Mae Kampong', 'สะพานไม้ข้ามห้วย')
def mkbridge(st):
    """5.4 m foot bridge along x: two trunks on stone abutments, planks, crossed-lath rails"""
    w = W(st, 7); g = w.g; L, wd, z = 5.4, 1.35, .95; arch = lambda x: .16 * st.pick(1, .55, 2.2) * (1 - (x / (L / 2)) ** 2)
    for s in (-1, 1):
        with w.at(s * (L / 2 - .02), 0, 0, -90 * s): stonewall(w, wd + .9, z - .32, .55, .26, seed=3 + s, ends=True, batter=4)
        stones(w, [(s * (L / 2 + .30), y, .07 + .0 * y) for y in (-.95, 1.0)] + [(s * (L / 2 - .35), y, .1) for y in (-.9, .2, .85)], np.c_[[.5, .42, .45, .36, .5], [.42, .5, .4, .4, .4], [.5, .45, .3, .26, .32]], sq=.85, n=4); w.box((s * (L / 2 + .36), 0, z - .16), (.75, wd + .35, .20), m='concrete', t=(.78, .76, .72), b=.02)
    u = np.linspace(-L / 2 - .25, L / 2 + .25, 13 if not w.lod else 5)
    for y in (-.42, .42): r = .12 * w.st.pick(1, 1, 1.2); w.add(tube(np.c_[u, y + .02 * np.sin(u * 2 + y * 5) * st.pick(1, 2, 0), z - .17 + arch(u)], r * np.interp(u, [-L / 2, L / 2], [1.08, .9]), (12, 8, 6)[w.lod], 'oldwood').tint((.9, .85, .8)))
    n = max(3, round((L + .5) / (.17 * st.pick(1, 1, 1.5) * (1, 1.8, 5)[w.lod]))); x = np.linspace(-L / 2 - .25, L / 2 + .25, n); keep = np.ones(n, bool) if st.k != 'H' else ~((np.abs(x - .7) < .33) | (g.random(n) < .10)); sl = -np.degrees(np.arctan(-.32 * st.pick(1, .55, 2.2) * x / (L / 2) ** 2)); R = rots('y', sl) @ rots('z', g.normal(size=n) * st.pick(.6, 3, 0)) @ rots('x', g.normal(size=n) * st.pick(.3, 2.5, 0)); w.boxn(np.c_[x, g.normal(size=n) * .012, z - .03 + arch(x)][keep], np.c_[np.full(n, (L + .5) / n - .012), wd + .04 * g.random(n), np.full(n, .042 * w.th)][keep], R[keep], j=.24)
    for s in (-1, 1):                                                          # rails follow the arch in three straight lengths
        y = s * (wd / 2 - .03); X = np.linspace(-L / 2, L / 2, 4)
        for i in range(3): rail(w, (X[i], y, z - .01 + arch(X[i])), (X[i + 1], y, z - .01 + arch(X[i + 1])), .92, 'x', 1.9, ends=(i == 0, True))
        for q in X[1:3]: w.beam((q, y + s * .32, z - .10 + arch(q)), (q, y + s * .03, z + .62 + arch(q)), .05 * w.th, .05 * w.th); w.box((q, s * .55, z - .10 + arch(q)), (.09 * w.th, .75, .09 * w.th))
    moss(w, np.c_[(g.random(26) * 2 - 1) * L / 2, g.choice([-1, 1], 26) * (.4 + .25 * g.random(26)), np.zeros(26)] + np.c_[np.zeros((26, 2)), np.full(26, z - .01)], .10, flat=.3); pots(w, (-L / 2 - .4, -wd / 2 - .12), (-L / 2 + .1, -wd / 2 - .12), 1, z - .06, (.35, .4)); ferns(w, [(s * (L / 2 - .15), y, .32) for s in (-1, 1) for y in (-1.0, 1.05)], .38, ('fern', 'taro')); growth(w, np.c_[(g.random(16) * 2 - 1) * L / 2, g.choice([-1, 1], 16) * .62, np.full(16, z - .05)], (.3, .8)); return fin(w, sag=.0, H=3, col=(.9, -.9, 1.7, .22))
def stream(w, L=6., wd=2.2, rise=.9, steps=3, hwall=.85, seed=0, rocks=30):
    """stepped stream bed running down towards -y, centred; the upper end lies `rise` higher"""
    g = w.g; k = w.st.pick(1, 1, 1.25)
    for i in range(steps):
        y0, y1 = -L / 2 + L * i / steps, -L / 2 + L * (i + 1) / steps; zb = rise * i / steps; zw = zb + .20
        w.box((0, (y0 + y1) / 2, zb + .03), (wd + .5, y1 - y0 + .0, .06), m='riverstone', t=(.45, .45, .42), b=0); watersheet(w, -wd / 2 - .12, wd / 2 + .12, y0 + (.0 if i else 0), y1 + .06, zw, seed + i)
        n = int(30 * wd / 2.2 * w.st.pick(1, 1, .5)); C = np.c_[(g.random(n) * 2 - 1) * wd / 2, y0 + .1 + (y1 - y0 - .3) * g.random(n), np.full(n, zb + .08)]; s = .14 + .22 * g.random(n) ** 2; stones(w, C, np.c_[s * 1.15, s, s * .7], t=(.8, .8, .76), sq=.95, seed=2, n=(2, 2, 1)[w.lod]); e = np.abs(C[:, 0]) > wd * .30; big = C[e][:6]; stones(w, big + [0, 0, .10], np.c_[.42 + .2 * g.random(len(big)), .40 + .2 * g.random(len(big)), .32 + .16 * g.random(len(big))], sq=.88, n=4, seed=5); moss(w, big + [0, 0, .24], .20)
        if i or True:                                                          # stone sill at the upper end of the step, water runs over it
            zt = zb + rise / steps; m = max(3, round(wd / (.42 * k))); e = np.linspace(-wd / 2 - .1, wd / 2 + .1, m + 1); mid_ = np.abs((e[1:] + e[:-1]) / 2) < wd * .30; stones(w, np.c_[(e[1:] + e[:-1]) / 2, y1 - .10 + g.normal(size=m) * .03, zb + (zt - zb) * .5 + .07 + np.where(mid_, .0, .07)], np.c_[(e[1:] - e[:-1]) * 1.12, np.full(m, .40), (zt - zb) + .16 + np.where(mid_, 0, .10)], sq=.72, n=(4, 2, 1)[w.lod], seed=9, spin=False)
            waterfall(w, -wd * .27, wd * .27, y1 - .30, zt + .20, zw, seed + i * 3, .14)
@asset('MaeKampong_StreamChannel', 'Mae Kampong', 'ลำห้วยแม่กำปอง')
def mkstream(st):
    """6 m module along y, stone-lined, three steps; the next module upstream (+y) sits 0.9 m higher"""
    w = W(st, 8); g = w.g; L, wd, rise = 6., 2.3, .9; stream(w, L, wd, rise)
    for s in (-1, 1):
        for i in range(3):
            y = -L / 2 + L * (i + .5) / 3; zb = rise * i / 3
            with w.at(s * (wd / 2 + .02), y, zb, -90 * s): stonewall(w, L / 3, .95, .42, .30, seed=i * 2 + (s > 0), batter=7)
            w.box((s * (wd / 2 + .40), y, zb + 1.0), (.46, L / 3 - .004, .10), m='concrete', t=(.72, .71, .66), b=.012); C = np.c_[s * (wd / 2 + .06 + .3 * g.random(16)), y + (g.random(16) - .5) * L / 3.1, zb + np.where(g.random(16) < .5, 1.04, .15 + .8 * g.random(16))]; C[:, 0] = np.where(C[:, 2] < zb + 1., s * (wd / 2 + .04 + .1 * (C[:, 2] - zb)), C[:, 0]); moss(w, tojoint(w, C, C[:, 2] >= zb + 1., y, L / 6), .15, flat=.38); ferns(w, [(s * (wd / 2 + .05), y + (g.random() - .5) * 1.5, zb + .35 + .45 * g.random()) for _ in range(1)] + [(s * (wd / 2 - .12), y + (g.random() - .5) * 1.6, zb + .16)], .36, ('fern', 'fern', 'taro'))
    if w.k == 'H': m = 26; y = (g.random(m) - .5) * L; growth(w, np.c_[g.choice([-1, 1], m) * (wd / 2 + .10), y, .95 + rise / 3 * np.clip(np.floor((y / L + .5) * 3), 0, 2)], (.3, .9)); u = np.linspace(-1, 1, 8); w.add(tube(np.c_[u * 1.5, .4 + .3 * u, .75 + .22 * u + .08 * np.sin(u * 5)], .10 * np.linspace(1.1, .6, 8), 9, 'bark')); debris(w, .1, -1.8, 5, .7)
    return fin(w, wob=0)
@asset('MaeKampong_LaneModule', 'Mae Kampong', 'ทางเดินในหมู่บ้านแม่กำปอง')
def mklane(st):
    """6 m of steep village lane along y (rises 0.9 m towards +y): cement slabs with a cobbled middle, drain, stone retaining wall with ferns"""
    w = W(st, 9); g = w.g; L, rise = 6., .9; sl = rise / L; zf = lambda y: (y + L / 2) * sl
    def strip(x0, x1, m, crown=.03, rough=.006, t=(1, 1, 1), z0=.10, gapn=0):
        """surface between x0 and x1 with its two side faces"""
        nx, ny = max(2, int((x1 - x0) / (.12, .3, .8)[w.lod])), (60, 24, 8)[w.lod]; X = np.linspace(x0, x1, nx + 1); Y = np.linspace(-L / 2, L / 2, ny + 1); XX, YY = np.meshgrid(X, Y, indexing='ij'); Z = zf(YY) + z0 + crown * (1 - ((XX - (x0 + x1) / 2) / ((x1 - x0) / 2)) ** 2) + rough * vnoise(np.c_[XX.ravel(), YY.ravel(), 0 * YY.ravel()], 1.6, 4, 3).reshape(XX.shape); P = np.stack([XX, YY, Z], -1); P = np.concatenate([P[:1] * [1, 1, 0] + [0, 0, 0], P, P[-1:] * [1, 1, 0]], 0); p = grid(P, m, np.stack([np.concatenate([XX[:1] - .3, XX, XX[-1:] + .3]), np.concatenate([YY[:1], YY, YY[-1:]])], -1)); p = p if normals(p)[:, 2].sum() > 0 else p.flip(); w.add(p.tint(t))
    n = 3 if st.k != 'S' else 2                                                   # tyre strips are separate slabs with open joints
    strip(-.42, .42, 'cobble', .03, .012)
    for s in (-1, 1):
        for i in range(4):
            y0, y1 = -L / 2 + L * i / 4, -L / 2 + L * (i + 1) / 4; yc = (y0 + y1) / 2; a = math.degrees(math.atan(sl)); t = w.tn(1, .10, (.80, .79, .74) / w.t0)[0]; w.box((s * .925, yc, zf(yc) + .07 + g.normal() * st.pick(.002, .010, 0)), (.98, (y1 - y0) * math.hypot(1, sl) - .02, .12), rotm('x', a) @ rotm('y', g.normal() * st.pick(.2, 1.0, 0)), m='concrete', t=t, b=.012 * st.bev)
    strip(1.42, 1.85, 'cobble', .02, .02, z0=.09); strip(-1.60, -1.42, 'concrete', .0, .002, z0=.12)
    xd = -1.80                                                                  # drain with running water and a few covers
    for x in (xd - .19, xd + .19): w.beam((x, -L / 2, zf(-L / 2) + .06), (x, L / 2, zf(L / 2) + .06), .06, .14, m='concrete', t=(.7, .69, .65))
    P = np.array([[[x, y, zf(y) + z] for y in np.linspace(-L / 2, L / 2, 40 if not w.lod else 8)] for x, z in ((xd - .17, .035), (xd, .035), (xd + .17, .035))]); P[..., 2] += .006 * np.sin(P[..., 1] * 11 + P[..., 0] * 9); q = grid(P, 'water', P[..., :2]); q = q if normals(q)[:, 2].sum() > 0 else q.flip(); w.add(q.tint((1.2, 1.3, 1.3)))
    for y in (-2.2, -.4, 1.6, 2.1): w.box((xd, y, zf(y) + .155), (.46, .42, .045), rotm('x', math.degrees(math.atan(sl))) @ rotm('z', g.normal() * 2), m='concrete', t=(.75, .73, .7), b=.008)
    for i in range(3):                                                         # retaining wall in three stepped lengths
        y = -L / 2 + L * (i + .5) / 3; z = zf(y - L / 6)
        with w.at(-2.06, y, z, 90 * -1 + 180): stonewall(w, L / 3, 1.25 + .0, .45, .29, seed=i + 11, batter=8)
        w.box((-2.46, y, z + 1.29), (.50, L / 3 - .004, .10), m='concrete', t=(.72, .71, .66), b=.012); C = np.c_[-2.10 - .28 * g.random(18), y + (g.random(18) - .5) * L / 3.2, z + 1.33 + 0 * g.random(18)]; k = g.random(18) < .6; C[k, 2] = z + 1.1 * g.random(k.sum()); C[k, 0] = -2.02 - .14 * (C[k, 2] - z); moss(w, tojoint(w, C, ~k, y, L / 6), .15, flat=.38); ferns(w, [(-2.05, y + (g.random() - .5) * 1.6, z + .3 + .8 * g.random()) for _ in range(3)] + [(-2.5, y + (g.random() - .5) * 1.4, z + 1.33) for _ in range(2)], .36)
    for y in (-2.4, -.8, .8, 2.4): post(w, 1.72, y, zf(y) + .02, zf(y) + .95, .09, True, False); 
    for z in (.45, .82): w.add(tube([(1.72, y, zf(y) + z + .02 * math.sin(y * 3)) for y in np.linspace(-L / 2, L / 2, 9)], .032 * w.th, (9, 6, 4)[w.lod], 'oldwood'))
    stones(w, [(1.80, y, zf(y) + .10) for y in np.linspace(-2.75, 2.75, 12)], np.c_[.22 + .1 * g.random(12), .30 + .14 * g.random(12), .22 + .08 * g.random(12)]); ferns(w, [(1.92, y, zf(y) + .05) for y in (-2.1, -.2, 1.4)], .4)
    if st.k == 'H':                                                              # thin puddles
        for x, y, r in ((.85, -1.2, .40), (-.85, .9, .36)): a = np.linspace(0, 2 * np.pi, 33)[:-1]; rr = r * .62 * (1 + .75 * vnoise(np.c_[np.cos(a) * 1.4 + x, np.sin(a) * 1.4 + y, 0 * a], 1.5, 3, 3)); P = np.c_[x + np.cos(a) * rr * .7, y + np.sin(a) * rr * 2.1, 0 * a]; P[:, 2] = zf(P[:, 1]) + .136 + (.0 if abs(x) < .4 else 0); w.add(ngon(P, 'water').tint((1.7, 1.55, 1.4)))
    growth(w, np.c_[np.full(20, -2.12), (g.random(20) - .5) * L, np.zeros(20)] + np.c_[np.zeros((20, 2)), 1.3 + zf((np.arange(20) / 20 - .5) * L * .8)], (.4, 1.1)); return fin(w, wob=0)
# ------------------------------------------------------------------ the wooden temple of Mae Kampong
def zroof(st, R, k, x):
    """underside height of the stepped temple roof at |x| in a section with step k"""
    a, b = K.slopes(st, R, k); x = abs(x); return float(np.interp(x, a[:, 0], a[:, 1]) if x < b[0, 0] else np.interp(x, b[:, 0], b[:, 1]))
def tcol(w, x, y, z, h, r, base='stone'):
    """round teak column: stone foot, swelling shaft, turned capital with a ring of leaves"""
    n = (16, 10, 9)[w.lod]; r = r * w.st.pick(1, 1, 1.15); w.add(loft([(r * 1.7, 0), (r * 1.7, .08), (r * 1.35, .14), (r * 1.25, .19)], 'circle', n=n, m=base, r=0).mv(x, y, z), loft([(r * 1.04, .18), (r, h * .5), (r * .88, h - r * 2.6)], 'circle', n=n, m='oldwood', r=0, cap=False).uvswap().tint(w.tn(1, .12, (1, 1, 1))[0]).mv(x, y, z), loft([(r * .88, h - r * 2.7), (r * 1.08, h - r * 2.6), (r * 1.08, h - r * 2.35), (r * .90, h - r * 2.2), (r * 1.0, h - r * 1.6), (r * 1.45, h - r * .6), (r * 1.6, h - r * .5), (r * 1.6, h)], 'circle', n=n, m='woodcarve', r=0).mv(x, y, z))
    if w.mk(0): a = np.arange(8) * 45.; b = np.radians(a); leaves(w, np.c_[x + np.cos(b) * r * .9, y + np.sin(b) * r * .9, np.full(8, z + h - r * 2.3)], a, np.full(8, 66.), r * 2.3, leafp(1, .52, -.7, .2, 2, m='woodcarve', two=False), (1.2, 1.15, 1.1), .1)
def woodhall(w, W_, H, E, secs, bh, base='stone', bay=2.0, colr=.13, doorw=1.3, seed=0, tint=(1, 1, 1), dz=.55, dw=.32, front=-1, plinth=True, altar=True):
    """small viharn of unpainted carved teak. secs as in kit.roof; the first section is the open porch"""
    st = w.st; R = K.RoofSpec(W_, H, E, secs, .52, .26, dz, dw, tint, 'woodcarve', 'oldwood', 'woodcarve', 'cementtile', None, .78); lod_, K.LOD[0] = K.LOD[0], max(K.LOD[0], 1); lose_ = st.lose; st.lose = lose_ * .28; p = K.roof(st, R, seed); K.LOD[0] = lod_; st.lose = lose_; lw = p.m[:, None] == mid('limewash'); c = p.c.copy(); c[np.unique(p.f[lw[:, 0]][p.f[lw[:, 0]] >= 0])] *= st.pick(.62, .55, .95); xo, xi = W_ - .78, W_ * .52 - .16; y0, y1 = secs[0][0], secs[-1][1]; yf = secs[1][0] + .25; yb = y1 - .55; k = w.th
    with w.at(0, 0, bh):
        w.add(p.cp(c=c))
        for (a, b, s) in secs:                                                 # rafters and purlins under the tiles
            for cv in K.slopes(st, R, s):
                for rz in (0, 180):
                    with w.at(rz=rz): underroof(w, Slope(w, cv, a if rz == 0 else -b, b if rz == 0 else -a, 3), .55, (.05, .08), .30, (.03, .03), .03, purl=[.45] if cv[0, 0] < .1 else [])
    if plinth: w.add(K.base(st, 2 * xo + .7, y1 - y0 - .7, bh, base, .14, .02).mv(0, (y0 + y1) / 2 + .05, 0))
    w.add(box(2 * xo + .6, y1 - y0 - .8, .04, .008, 'oldwood').tint((.9, .85, .8)).mv(0, (y0 + y1) / 2 + .05, bh + .015)); kk = lambda y: [s for a, b, s in secs if a - .01 <= y <= b + .01][0]
    n = max(1, round((yb - yf) / bay)); L = [yf + (yb - yf) * i / n for i in range(n + 1)]; ya = y0 + .55; A = [ya] + L
    for y in A:
        s = kk(y); X, Y = xo - s * dw * .9, xi - s * dw * .5; ho, hi = zroof(st, R, s, X) - .14, zroof(st, R, s, Y) - .14
        for q in (-1, 1):
            tcol(w, q * X, y, bh, ho, colr, base)
            if y in (ya, L[0], L[-1]) or altar: tcol(w, q * Y, y, bh, hi, colr * 1.12, base)
            dp = ho - (zroof(st, R, s, X + .62) - .20); w.add(K.bracket(st, min(.80, ho * .34), .50, 'woodcarve', 'oldwood', dp).rot('z', 90 * q).mv(q * (X + .10), y, bh + ho - .02)); w.beam((q * Y, y, bh + ho - .06), (q * (X + .12), y, bh + ho - .06), .11 * k, .15 * k)
        w.beam((-Y - .1, y, bh + hi - .10), (Y + .1, y, bh + hi - .10), .13 * k, .19 * k)
    s = kk(ya); X, Y = xo - s * dw * .9, xi - s * dw * .5; up, lo = K.slopes(st, R, s); zm = max(up[-1, 1] - .25, lo[-1, 1] + .85); yg = secs[0][0] + .42; wm = 2 * Y - 2 * colr
    w.add(K.pelmet(st, wm, min(1.0, wm * .42), 'woodcarve', 'oldwood', .06).mv(0, yg, bh + zm - .10))
    for q in (-1, 1): w2 = X - Y - 2 * colr; w.add(K.pelmet(st, w2, min(.6, w2 * .55), 'woodcarve', 'oldwood', .06).mv(q * (X + Y) / 2, yg, bh + lo[-1, 1] + .30)); w.box((q * (X + Y) / 2, yg, bh + lo[-1, 1] + .34), (X - Y, .08, .10))
    w.box((0, yg, bh + zm - .06), (2 * Y + .2, .09, .12))
    for a, b in zip(L[:-1], L[1:]):                                            # panelled side walls with baluster windows
        s = max(kk(a + .05), kk(b - .05)); X = xo - s * dw * .9; h = zroof(st, R, s, X) - .16
        for q in (1, -1):
            with w.at(q * X, (a + b) / 2, bh, 90 * q):
                hw = (b - a) / 2; o = min(.42, hw - .35); za, zb_ = h * .36, h * .80; boards(w, -hw, hw, .06, h, [(-o, o, za, zb_)], bw=.21, th=.03); frame_(w, -o, o, za, zb_, .13, .07); 
                for z, d in ((.09, .16), (h * .30, .10), (h - .07, .12)): w.box((0, .0, z), (2 * hw, .09 * k, d * k))
                w.add(prism([(-o - .12, zb_ + .06), (o + .12, zb_ + .06), (o + .12, zb_ + .10), (.0, h - .16), (-o - .12, zb_ + .10)], .05, .006, 'woodcarve').tint(w.t0).mv(0, -.02, 0)); m = 5 if st.k != 'S' else 3; r = .020 * k; u = loft([(r, 0), (r, (zb_ - za) * .2), (r * 1.7, (zb_ - za) * .26), (r * .8, (zb_ - za) * .34), (r * 1.8, (zb_ - za) * .5), (r * .8, (zb_ - za) * .66), (r * 1.7, (zb_ - za) * .74), (r, (zb_ - za) * .8), (r, zb_ - za)], 'circle', n=9, m='oldwood', r=0, cap=False).uvswap(); xs = (np.arange(m) + 1) / (m + 1) * 2 * o - o; w.add(arr(u, None, np.c_[xs, np.full(m, .03), np.full(m, za)], None, w.tn(m, .2, (1, 1, 1)))); warm(w, -o, o, za, zb_, .22) if w.k != 'N' else None
                for j in (-1, 1): w.box((j * (o + (hw - o) / 2), -.012, h * .56), ((hw - o) * .52, .03, h * .30), m='woodcarve')
    for y, f in ((L[0], 0), (L[-1], 180)):                                    # end walls up to the roof
        s = kk(y); X = xo - s * dw * .9
        with w.at(0, y, bh, f):
            D_ = [(-doorw / 2, doorw / 2, 0, 2.05)] if f == 0 else []; boards(w, -X, X, .04, lambda x: zroof(st, R, s, x) - .13, D_, bw=.22, th=.032); w.box((0, .0, .10), (2 * X, .09, .18)) if f else [w.box((q * (X + doorw / 2) / 2, .0, .10), (X - doorw / 2, .09, .18)) for q in (-1, 1)]
            if f == 0:
                door(w, -doorw / 2, doorw / 2, 0, 2.05, (72, 72), 'panel', lt=st.pick((1.25, .62, .55), (.9, .5, .45), (1.3, .9, .8))); w.add(K.crownarch(st, doorw + .5, .85, 'woodcarve', 'oldwood').mv(0, -.05, 2.16))
                for q in (-1, 1): w.box((q * (X + doorw / 2 + .1) / 2, -.02, 1.35), ((X - doorw / 2) * .55, .035, .9), m='woodcarve'); w.box((q * (X + doorw / 2 + .1) / 2, -.03, .85), ((X - doorw / 2) * .62, .05, .06)); w.box((q * (X + doorw / 2 + .1) / 2, -.03, 1.85), ((X - doorw / 2) * .62, .05, .06))
    if altar: [w.add(box(1.6 - .4 * i, .8 - .2 * i, .28, .02 * st.bev, 'woodcarve', True).mv(0, yb - .8, bh + .03 + .28 * i)) for i in range(3)]; pots(w, (-.7, yb - 1.35), (.7, yb - 1.35), 3, bh + .04, (.26, .34), 'bush')
    (lantern(w, 0, (ya + L[0]) / 2 - .2, bh + zm - .55, .16, True, (.95, .72, .35), .25) if st.k == 'H' else bulb(w, 0, (ya + L[0]) / 2, bh + zm + .1, .45, lit=True)); w.hx, w.hy = W_, (y1 - y0) / 2; w.ys_ = (y0, y1); return R, L, ya
@asset('MaeKampong_ViharnWood', 'Mae Kampong', 'วิหารไม้ วัดคันธาพฤกษา')
def mkviharn(st):
    """Wat Khantha Phrueksa: small viharn completely of carved unpainted teak under a mossy roof; empty inside"""
    w = W(st, 10, t=(1.08, 1.0, .90)); bh = .62; g = w.g; secs = ((-4.9, -3.3, 1), (-3.3, 3.4, 0), (3.4, 4.7, 1)); woodhall(w, 3.35, st.pick(6.0, 5.9, 6.7), 2.45, secs, bh, tint=(1.0, .92, .84))
    n = 4; w.add(K.stairs(st, 1.9, bh, 1.25, 'stone', n).mv(0, -4.62 - 1.25, 0))
    for s in (-1, 1): w.add(prism([(-1.35, 0), (.1, 0), (.1, bh + .10), (-.10, bh + .10), (-1.2, .22), (-1.35, .20)], .26, .03 * st.bev, 'stone').rot('z', 90).mv(s * 1.10, -4.62, 0)); pot(w, s * 1.10, -5.72, .20, .55, 'bush', 1)
    for s in (-1, 1): pots(w, (s * 2.7, -4.2), (s * 2.9, 3.6), 4, 0, (.45, .75))
    sandals(w, .6, -4.95, bh * .5 + .0, 0, 1); ferns(w, [(s * (2.95), y, .0) for s in (-1, 1) for y in (-3.1, -.6, 1.9)], .5, ('fern',))
    if st.k == 'H': m = 34; y = (g.random(m) - .5) * 9; s = g.choice([-1, 1], m); growth(w, np.c_[s * (3.15), y, np.full(m, bh + 2.35)], (.4, 1.9)); moss(w, np.c_[s * (2.5 + .6 * g.random(m)), y, np.full(m, .02)], .3); debris(w, 3.2, -4.4, 8, 1.)
    return fin(w, .004 if st.k == 'N' else None, lean=(.012, -.008), sag=.24, H=6.6, col=(3.4, -4.9, 3.1, .85))
@asset('MaeKampong_WaterChapel', 'Mae Kampong', 'โบสถ์กลางน้ำ วัดคันธาพฤกษา')
def mkwater(st):
    """ordination hall in the middle of a stream pond; the water is its sacred boundary"""
    w = W(st, 11, t=(1.05, .98, .90)); g = w.g; bh = 1.12; zw = .42; px, py = 5.0, 5.9; secs = ((-2.95, -1.95, 1), (-1.95, 2.0, 0), (2.0, 2.95, 1)); woodhall(w, 2.55, st.pick(4.55, 4.45, 5.2), 2.05, secs, bh, 'concrete', 1.9, .105, 1.0, 5, (1., .92, .84), .45, .26, altar=False)
    out = lambda a, s=1.: np.stack([px * s * np.sign(np.cos(a)) * np.abs(np.cos(a)) ** .62, py * s * np.sign(np.sin(a)) * np.abs(np.sin(a)) ** .62], -1); a = np.linspace(0, 2 * np.pi, 65)[:-1]; m = 14 if not w.lod else 5; r = np.linspace(0, 1.03, m); P = np.stack([np.c_[out(a, q), np.zeros(64)] for q in r[1:]], 1); P[..., 2] = zw + st.pick(.014, .006, .010) * vnoise(P.reshape(-1, 3), 1.8, 4, 2).reshape(P.shape[:2]); P = np.concatenate([P, P[:1]]); q = grid(P, 'water', P[..., :2]); q = q if normals(q)[:, 2].sum() > 0 else q.flip(); w.add(q)
    B = P.copy(); B[..., 2] = .04; q = grid(B, 'riverstone', B[..., :2]); w.add((q if normals(q)[:, 2].sum() > 0 else q.flip()).tint((.4, .42, .38)))
    n = int(58 * st.pick(1, 1, .7)); a = np.arange(n) / n * 2 * np.pi; o = out(a, 1.03); L = 2 * np.pi * 5.6 / n; stones(w, np.c_[o, .17 + .10 * g.random(n)], np.c_[L * (.95 + .35 * g.random(n)), L * (.9 + .4 * g.random(n)), .46 + .22 * g.random(n)], sq=.8, n=(4, 2, 1)[w.lod]); b = a + .05; o = out(b, 1.10); stones(w, np.c_[o, .10 + 0 * b], np.c_[L * (.8 + .4 * g.random(n)), L * (.8 + .4 * g.random(n)), .26 + .14 * g.random(n)], sq=.85); o = out(g.random(60) * 6.28, 1.03); moss(w, np.c_[o + g.normal(size=o.shape) * .1, .38 + .1 * g.random(60)], .22)
    b = g.random(9) * 6.28; ferns(w, np.c_[out(b, 1.02), np.full(9, .42)], .55, ('fern', 'taro', 'fern')); s = np.concatenate([out(g.random(12) * 6.28, .8), out(g.random(8) * 6.28, .72)]); stones(w, np.c_[s, np.full(20, .16)], np.c_[.3 + .35 * g.random(20), .3 + .3 * g.random(20), .3 + .3 * g.random(20)], sq=.95)
    if w.lod < 2:                                                              # lotus pads
        c = np.array([[-3.7, -2.2], [-3.3, -3.3], [3.8, 2.3], [3.5, 3.4], [-3.9, 2.9]]); 
        for q in c: m = 7; e = q + g.normal(size=(m, 2)) * .42; an = np.linspace(.25, 6.0, 12); pad = ngon(np.r_[[[0, 0, 0]], np.c_[np.cos(an), np.sin(an), 0 * an]], 'villeaf'); pad = pad.cp(uv=pad.uv * .5 + .5); pad = pad if normals(pad)[0, 2] > 0 else pad.flip(); z = .10 + .12 * g.random(m); w.add(arr(pad, rots('z', g.random(m) * 360), np.c_[e, zw + .022 + .004 * np.arange(m)], np.c_[z, z, z], w.tn(m, .25, (.75, .9, .7) / w.t0)))
    y0, y1 = -py - .35, -2.55; L_ = y1 - y0; k = w.th                             # plank bridge from the bank
    for x in (-.32, .32): w.beam((x, y0, bh - .16), (x, y1, bh - .16), .10 * k, .14 * k)
    n = round(L_ / (.17 * st.pick(1, 1, 1.5) * (1, 1.6, 4)[w.lod])); y = y0 + (np.arange(n) + .5) / n * L_; kp = np.ones(n, bool) if st.k != 'H' else g.random(n) > .16; w.boxn(np.c_[0 * y, y, np.full(n, bh - .07)][kp], (.95, L_ / n - .01, .036 * k), rots('z', g.normal(size=n) * st.pick(.6, 3, 0))[kp], j=.22)
    for y in (y0 + .35, (y0 + y1) / 2, y1 - .3): [post(w, x, y, .02, bh - .22, .11, True, False) for x in (-.36, .36)]
    for s in (-1, 1): rail(w, (s * .46, y0 + .1, bh - .05), (s * .46, y1 - .1, bh - .05), .72, 'mid', 1.6)
    with w.at(0, y0 - .02, 0): [w.add(rock(i, (4, 2, 1)[w.lod], .5, .06, 'riverstone', (1.15 - .1 * i, .42, .34)).mv(0, -.36 + .30 * i, .15 + .28 * i)) for i in range(3)]
    for s in (-1, 1):
        for y in (-2.3, 2.3): lantern(w, s * 2.3, y, bh + 1.86, .11, w.k != 'H' or (s > 0 and y > 0), st.pick((.95, .85, .6), (.4, .34, .22), (1., .75, .35)))
    waterfall(w, -.9, .9, py * 1.0, .80, zw, 3, .22); stones(w, [(-1.2, py + .15, .45), (1.2, py + .12, .42), (0, py + .32, .36), (-.5, py + .5, .4), (.6, py + .5, .4)], [(.6, .6, .8), (.7, .6, .75), (1.9, .55, .62), (.7, .6, .7), (.7, .6, .7)], n=4)
    if st.k == 'H': m = 26; y = (g.random(m) - .5) * 5.4; growth(w, np.c_[g.choice([-1, 1], m) * 2.4, y, np.full(m, bh + 1.95)], (.3, 1.5)); debris(w, 3.0, -1.5, 5, .7)
    return fin(w, .003 if st.k == 'N' else None, lean=(.014, .0), sag=.16, H=5.4, col=(-2.6, -3.0, 2.4, .6))
def tray(w, x, y, z, r=.45, c=(.45, .50, .28), fill=True, tilt=0):
    """round plaited tray (kradong) with drying leaves"""
    n = (20, 12, 8)[w.lod]; q = lathe([(.001, .0), (r * .90, .004), (r * .98, .035), (r, .05)], n, 'weave', cap=False); q = q if normals(q)[:, 2].sum() > 0 else q.flip(); a = np.linspace(0, 2 * np.pi, n + 1)[:-1]; o = q + q.mv(0, 0, -.007).flip().tint((.7, .7, .7)) + sweep(np.c_[np.cos(a) * r, np.sin(a) * r, 0 * a + .05], circ(.012 * w.th, 6), 'bamboo', closed=True)
    with w.at(x, y, z, w.g.random() * 360, tilt):
        w.add(o.tint(w.tn(1, .15, 1 / w.t0)[0]))
        if fill:
            g = w.g; m = int((84, 34, 12)[w.lod] * (r / .45) ** 2 * w.st.pick(1, .5, .45)); q_ = r * .84 * np.sqrt(g.random(m)); a = g.random(m) * 6.28; leaves(w, np.c_[np.cos(a) * q_, np.sin(a) * q_, .010 + .022 * g.random(m)], g.random(m) * 360, g.normal(size=m) * 14, (.062 + .042 * g.random(m)) * w.st.pick(1, 1, 1.6), leafp(1, .42, .9, .5, 2, two=False), c, .5)
            d = lathe([(r * .86, .006), (r * .7, .016), (.001, .022)], n, 'villeaf', cap=False); w.add((d if normals(d)[:, 2].sum() > 0 else d.flip()).tint(np.asarray(c) * .7))
@asset('TeaDryingRack', 'Mae Kampong', 'แคร่ตากใบชา')
def tearack(st):
    """bamboo rack with trays of tea leaves on two levels, baskets of fresh miang below"""
    w = W(st, 12); L, D_ = 2.5, 1.05
    for x in (-L / 2, 0, L / 2):
        for y in (-D_ / 2, D_ / 2): bam(w, (x, y, 0), (x + (.0 if st.k != 'H' else .05), y, 1.32 if y > 0 else 1.12), .030)
    for h in (.62, 1.0):
        for y in (-D_ / 2, D_ / 2): z = h + (.16 if y > 0 else 0); bam(w, (-L / 2 - .15, y - .055 * np.sign(y), z), (L / 2 + .15, y - .055 * np.sign(y), z), .026); [lash(w, (x, y - .02 * np.sign(y), z), (0, .4, .9), .036) for x in (-L / 2, 0, L / 2)]
        for x in np.linspace(-L / 2 - .05, L / 2 + .05, (13, 8, 4)[w.lod] if st.k != 'S' else 9): w.add(pole((x, -D_ / 2 - .05, h + .035), (x, D_ / 2 + .05, h + .20), .013 * w.th, 5, 0, w.lod))
        for i, x in enumerate((-.78, .02, .80)):
            if st.k == 'H' and (i + (h > .8)) % 3 == 0: continue
            tray(w, x, .0, h + .145, .40, [(.42, .50, .26), (.34, .30, .18), (.52, .56, .30)][(i + (h > .8)) % 3], tilt=9)
    basket(w, -.75, .05, 0, .24, .32, ('villeaf', (.55, .72, .35))); basket(w, .1, .1, 0, .22, .28, ('villeaf', (.5, .62, .32))); basket(w, .85, .0, 0, .20, .24)
    with w.at(L / 2 + .22, .1, 0): broom(w, (0, .15, 1.05), (.05, -.10, .02))
    with w.at(-.45, -D_ / 2 - .06, .84): sign(w, 'เมี่ยง', .52, .22)
    if st.k == 'H': tray(w, .5, -1.0, .02, .40, fill=False, tilt=0); moss(w, np.c_[w.g.normal(size=(14, 2)) * [.9, .4], 0 * np.arange(14)], .16); growth(w, np.c_[(w.g.random(10) - .5) * L, np.full(10, -.5), np.full(10, 1.0)], (.2, .7), r=.006)
    return fin(w, .003 if st.k == 'N' else None, lean=(.05, 0), H=2, col=(-1.4, -.6, 1.3, .32))
@asset('FirewoodStack', 'Mae Kampong', 'กองฟืน')
def firestack(st):
    """split firewood under a small iron roof, chopping block and axe"""
    w = W(st, 13); L = 2.3; k = w.th
    for x in (-L / 2 - .16, L / 2 + .16):
        for y, h in ((.0, 1.62), (.62, 1.40)): post(w, x, y, 0, h, .075, True, False)
    for y, h in ((.0, 1.60), (.62, 1.38)): w.beam((-L / 2 - .4, y, h), (L / 2 + .4, y, h), .055 * k, .075 * k)
    with w.at(0, -.35, 0, 90): S = Slope(w, np.array([(0, 1.80), (1.45, 1.30)]), -L / 2 - .42, L / 2 + .42, 4, .40); cover(w, S, 'zinc', wide=.62); underroof(w, S, .9, (.04, .06), .7, (.04, .03))
    w.boxn([(0, y, .07) for y in (.12, .50)], (L, .08, .08)); 
    with w.at(0, .02, .11): firewood(w, L - .02, 1.12, .58, .062, False)
    w.add(logunit(0, 5, w.lod).rot('x', 90).sc(.46, .46, .40).mv(-.35, -.95, .20))
    if st.k != 'H': w.add(pole((-.30, -.95, .52), (.16, -1.12, .86), .017 * k, 8, 0, w.lod, 'oldwood').tint((1.5, 1.35, 1.1)), prism([(-.09, -.055), (.05, -.035), (.07, -.03), (.07, .03), (.05, .035), (-.09, .055)], .035, .006, 'steel').rot('y', 62).mv(-.31, -.95, .47))
    g = w.g; n = 9; i = g.integers(0, 3, n)
    for q in range(3): e = np.flatnonzero(i == q); w.add(arr(logunit(q, q + 3, w.lod), rots('z', g.random(n)[e] * 180) @ rots('y', g.random(n)[e] * 360), np.c_[.3 + .75 * g.random(n), -.85 + .4 * g.random(n), np.full(n, .05)][e], np.tile([.11, .42, .11], (len(e), 1)), w.tn(len(e), .25, (1, 1, 1))))
    basket(w, -1.1, -.55, 0, .20, .24); moss(w, np.c_[(g.random(14) - .5) * L, .1 + .5 * g.random(14), np.full(14, .03)], .14); growth(w, np.c_[(g.random(12) - .5) * L * 1.1, np.full(12, -.33), np.full(12, 1.70)], (.2, 1.0), r=.007); return fin(w, .003 if st.k == 'N' else None, lean=(-.05, 0), H=2, col=(1.4, .3, 1.5, .4))
# ================================================================== Mon Jam: huts, terraces and tents on the ridge
RED, BLU, YEL, GRN = (.78, .20, .16), (.22, .40, .52), (.90, .66, .28), (.46, .56, .32)
def cush(w, i): return w.st.pick([RED, BLU, YEL, GRN, (.85, .80, .70)], [(.7, .35, .3), (.4, .5, .55), (.7, .6, .4), (.5, .55, .4), (.7, .7, .65)], [(1., .48, .40), (.20, .68, .66), (1., .80, .38), (1., .93, .84), (.62, .32, .52)])[i % 5]
def bdeck(w, x0, x1, y0, y1, z, along='x', r=.042, posts=None, t=(1, 1, 1)):
    """bamboo platform: posts, round beams, joists and a floor of split bamboo; top at z"""
    k = w.st.pick(1, 1, 1.35); ax = along == 'x'; g = w.g; n = max(2, round((x1 - x0) / 1.55) + 1); m = max(2, round((y1 - y0) / 1.5) + 1); X, Y = np.linspace(x0 + .10, x1 - .10, n), np.linspace(y0 + .10, y1 - .10, m); zb = z - .03 - 2 * .032 * k - r * k
    if posts is not False:
        for x in X:
            for y in Y: p = posts(x, y) if posts else None; bam(w, (x, y, 0), (x, y, p or zb), r * 1.12, t=(.95, .9, .85)); w.add(loft([(.13, 0), (.13, .05), (.10, .16), (.09, .17)], 'square', b=.03, m='concrete', r=0).tint((.8, .78, .74)).mv(x, y, 0)); lash(w, (x, y, zb - .01), (0, 0, 1), r * 1.12 * k)
    for y in Y: bam(w, (x0 - .14, y - r * 2.1 * k, zb), (x1 + .14, y - r * 2.1 * k, zb), r)
    N = max(3, round((x1 - x0) / .42) + 1)
    for x in np.linspace(x0 + .05, x1 - .05, N): w.add(pole((x, y0 - .06, z - .03 - .032 * k), (x, y1 + .06, z - .03 - .032 * k), .030 * k, 7, .45, w.lod).tint(w.tn(1, .2, 1 / w.t0)[0]))
    b = w.st.pick(.075, .075, .15) * (1, 2.2, 6)[w.lod]; n = max(2, round((y1 - y0) / b)); y = y0 + (np.arange(n) + .5) / n * (y1 - y0); kp = np.ones(n, bool) if w.k != 'H' else g.random(n) > .12; L = (x1 - x0) + .06 * g.random(n); w.boxn(np.c_[np.full(n, (x0 + x1) / 2) + g.normal(size=n) * .015, y, z - .011 + g.normal(size=n) * w.st.pick(.002, .006, 0)][kp], np.c_[L, np.full(n, (y1 - y0) / n - .006), np.full(n, .020 * k)][kp], rots('z', g.normal(size=n) * w.st.pick(.12, .7, 0))[kp], m='bamboo', t=np.asarray(t) / w.t0, j=.26)
def brail(w, a, b, h=.75, n=2, post=1.4, x=False, r=.030):
    """bamboo railing with lashed joints"""
    a, b = np.array(a, float), np.array(b, float); L = np.linalg.norm(b - a); q = max(1, round(L / post)); k = w.st.pick(1, 1, 1.35); up = np.array([0, 0, 1.])
    for i in range(q + 1): p = a + (b - a) * i / q; bam(w, p, p + up * (h + .08), r * 1.1)
    for j in range(n):
        z = h * (j + 1) / n - .02; bam(w, a + up * z - (b - a) / L * .1, b + up * z + (b - a) / L * .1, r)
        for i in range(q + 1): lash(w, a + (b - a) * i / q + up * z, (b - a) / L + up, r * 1.15) if j == n - 1 else None
    if x:
        for i in range(q): p, e = a + (b - a) * i / q, a + (b - a) * (i + 1) / q; bam(w, p + up * .06, e + up * (h - .05), r * .75); bam(w, e + up * .06, p + up * (h - .05), r * .75)
def lowtable(w, L=1.0, d=.6, h=.32, things=True):
    table(w, L, d, h, low=True)
    if things: cup(w, .22 * L, .05, h, s=1.2); cup(w, -.25 * L, -.06, h, s=1.2); w.add(lathe([(.03, 0), (.055, .01), (.06, .06), (.045, .11), (.025, .12), (.028, .135)], 12, 'metal').tint((.55, .62, .60) if w.k != 'S' else (1, .5, .4)).mv(.0, .08, h)); w.add(tube([(.05, .08, h + .05), (.085, .08, h + .08), (.10, .08, h + .12)], .008, 6, 'metal')) if w.lod < 2 else None
@asset('MonJam_BambooHut_A', 'Mon Jam', 'ซุ้มไม้ไผ่ม่อนแจ่ม แบบ 1')
def mjA(st):
    """open bamboo sala: gabled grass roof, plaited back wall, floor cushions round a low table"""
    w = W(st, 21); s, z, h = 1.75, .95, 2.05; k = st.pick(1, 1, 1.35); ov = .62; zr = z + h + st.pick(1.35, 1.25, 1.75); ze = z + h - .30; bdeck(w, -s, s, -s, s, z, posts=None); un = lambda x: zr - (zr - ze) * abs(x) / (s + ov) - .20
    for x in (-s + .10, s - .10):
        for y in (-s + .10, s - .10): bam(w, (x, y, z - .1), (x, y, un(x) - .02), .050); lash(w, (x, y, un(x) - .10), (0, 0, 1), .050)
        bam(w, (x, -s - .45, un(x) - .02), (x, s + .45, un(x) - .02), .042)
    for y in (-s + .10, s - .10): zt = un(s - .1) - .10 * k; bam(w, (-s - .25, y + .08 * np.sign(y), zt), (s + .25, y + .08 * np.sign(y), zt), .042); bam(w, (0, y, zt), (0, y, zr - .16), .038); [bam(w, (q * (s - .3), y - .03 * np.sign(y), zt + .04), (q * .1, y - .03 * np.sign(y), zr - .45), .026) for q in (-1, 1)]
    ridge_(w, -s - .62, s + .62, s + ov, ze, zr); bam(w, (0, -s - .5, zr - .15), (0, s + .5, zr - .15), .042)
    for rz in (0, 180):
        with w.at(rz=rz): S = Slope(w, curved((0, zr), (s + ov, ze), st.pick(.10, .16, .5)), -s - .62, s + .62, 5 + rz // 90, .30); coverthatch(w, S, thick=st.pick(.13, .11, .20)); underroof(w, S, .60, (.045, .045), .34, (.028, .028), .06, round_=True)
    ridgecap(w, (0, -s - .68, zr + .03), (0, s + .68, zr + .03), 'straw', .15 * k)
    for y in np.linspace(-s - .3, s + .3, 6): [bam(w, (q * .34, y - .05 * q, zr - .22), (-q * .16, y + .05 * q, zr + .34), .017, node=0) for q in (-1, 1)]       # crossed pins hold the ridge
    with w.side(2, s - .1, s - .16, z): matwall(w, -s + .2, s - .2, .04, 1.02, step=.8)
    for a, b in (((-s + .1, -s + .15), (-s + .1, s - .1)), ((s - .1, -s + .15), (s - .1, s - .1))): brail(w, (*a, z), (*b, z), .62, 2, 1.6)
    with w.at(0, .10, z): w.box((0, 0, .008), (2.5, 2.3, .012), m='weave', t=(.95, .8, .65), b=.002); lowtable(w, 1.05, .7, .32); [cushion(w, a, b, .014, .46, cush(w, i), i * 7) for i, (a, b) in enumerate(((-.95, .1), (.95, -.1), (-.1, .85), (.2, -.85)))]; [cushion(w, a, 1.25, .014, .42, cush(w, i + 2), 0, .30) for i, a in enumerate((-1.1, 1.05))]
    with w.at(.55, -s - .72, 0): stair(w, .85, .02, z, .72, (False, False), n=4)
    bulb(w, 0, 0, zr - .20, .75, lit=True); lantern(w, -s - .05, -s - .35, un(s) - .02, .12); lantern(w, s + .05, -s - .35, un(s) - .02, .12, w.k != 'H'); sandals(w, .35, -s - 1.0, 0, 5, 2, .3); pots(w, (-s + .1, -s - .30), (-.3, -s - .30), 3, 0, (.4, .6)); pots(w, (s - .1, -s - .4), (s, -s - .3), 1, 0, (.5, .6))
    g = w.g; growth(w, np.c_[g.choice([-1, 1], 18) * (s + ov - .1), (g.random(18) - .5) * 4, np.full(18, ze)], (.3, 1.3), r=.007); debris(w, -1.9, -2., 6, .7, 'bamboo'); return fin(w, .004 if st.k == 'N' else None, lean=(.05, -.02), sag=.14, H=4.2, col=(-2.3, -2.3, 2.5, .95))
@asset('MonJam_BambooHut_B', 'Mon Jam', 'ซุ้มไม้ไผ่ม่อนแจ่ม แบบ 2')
def mjB(st):
    """A-frame hut: the grass roof comes down to the platform, open towards the view with a porch"""
    w = W(st, 22); hx, z, H = 1.75, .75, st.pick(3.05, 2.9, 3.35); y0, y1 = -1.35, 1.85; k = st.pick(1, 1, 1.35); bdeck(w, -hx, hx, -2.45, y1, z); xe = hx + .28; ze = z + .06; zr = z + H
    for y in (y0 + .1, .3, y1 - .12):
        for q in (-1, 1): bam(w, (q * (hx - .02), y, z - .06), (-q * .16, y + .05 * q, zr + st.pick(.42, .42, .55)), .046)
        lash(w, (0, y, zr - .12), (0, 1, 0), .085); zc = z + 1.95; xc = (zr - zc) / H * hx; bam(w, (-xc - .15, y + .07, zc), (xc + .15, y + .07, zc), .034)
    ridge_(w, y0 - .42, y1 + .3, xe, ze, zr); bam(w, (0, y0 - .5, zr - .10), (0, y1 + .4, zr - .10), .042)
    for rz in (0, 180):
        with w.at(rz=rz): a, b = (y0 - .42, y1 + .30) if rz == 0 else (-y1 - .30, -y0 + .42); S = Slope(w, curved((0, zr), (xe, ze), st.pick(.05, .10, .30)), a, b, 7 + rz // 90, .30); coverthatch(w, S, thick=st.pick(.13, .11, .2)); underroof(w, S, 3., (.04, .04), .36, (.026, .026), .06, round_=True)
    ridgecap(w, (0, y0 - .48, zr + .03), (0, y1 + .36, zr + .03), 'straw', .15 * k)
    with w.side(2, hx, y1 - .16, z): top = lambda x: max(.06, (H - .28) * (1 - abs(x) / (hx - .06))); matwall(w, -hx + .10, hx - .10, .03, top, [(-.38, .38, .75, 1.35)], step=.7); frame_(w, -.38, .38, .75, 1.35, m='bamboo')
    for q in (-1, 1): brail(w, (q * (hx - .08), -2.36, z), (q * (hx - .08), y0 - .25, z), .60, 2, 1.1); 
    brail(w, (-hx + .08, -2.36, z), (.25, -2.36, z), .60, 2, 1.1, True); 
    with w.at(.85, -2.45 - .62, 0): stair(w, .9, .02, z, .62, (False, False), n=4)
    with w.at(0, .35, z): w.box((0, 0, .008), (2.3, 2.4, .012), m='weave', t=(.9, .72, .6), b=.002); w.add(rock(5, 6 if not w.lod else 3, .32, .02, 'cloth', (1.5, 1.9, .20)).tint(cush(w, 4)).mv(0, .15, .11)); [cushion(w, a, .85, .20, .48, cush(w, i), 0, .16) for i, a in enumerate((-.38, .38))]; q = rock(6, 5 if not w.lod else 3, .32, .03, 'cloth', (1.56, 1.0, .10)); w.add(q.tint(cush(w, 0)).mv(0, -.38, .215))
    with w.at(-.75, -1.85, z): lowtable(w, .7, .5, .30); cushion(w, .62, .1, 0, .42, cush(w, 1)); cushion(w, -.55, .0, 0, .42, cush(w, 2))
    bulb(w, 0, -.3, zr - .25, .8, lit=True); lanternrow(w, (-.95, y0 - .5, z + 1.55), (.95, y0 - .5, z + 1.55), 4, .10, .05); pots(w, (-hx, -2.75), (-.3, -2.75), 4, 0, (.4, .6)); sandals(w, .7, -3.3, 0, 0, 2, .3)
    g = w.g; growth(w, np.c_[g.choice([-1, 1], 14) * (xe - .1), (g.random(14) - .5) * 3.4, np.full(14, ze + .3)], (.2, .7), r=.007); return fin(w, .004 if st.k == 'N' else None, lean=(-.045, .02), sag=.2, H=4, col=(1.9, -1.9, 2.4, .8))
@asset('MonJam_Terrace', 'Mon Jam', 'ลานชมวิวม่อนแจ่ม')
def mjterr(st):
    """long dining deck on the slope: raking posts, low tables with cushions along the open rail, grass parasols"""
    w = W(st, 23, t=(1.12, 1.08, 1.02)); hx, y0, y1, z = 4.6, -1.7, 1.7, 1.9; g = w.g; deck(w, -hx, hx, y0, y1, z, .145, .032, 'x', .6, 1.55)
    for x in np.linspace(-hx + .15, hx - .15, 6):
        for y in (y0 + .12, 0, y1 - .12): post(w, x, y, 0, z - .30, .14, True)
        w.beam((x, y0 + .12, .55), (x, y1 - .3, z - .35), .05 * w.th, .10 * w.th)
    for y in (y0 + .12,): [w.beam((x, y - .07, .5 + (i % 2) * (z - .95)), (x + 1.86, y - .07, .5 + ((i + 1) % 2) * (z - .95)), .045 * w.th, .09 * w.th) for i, x in enumerate(np.linspace(-hx + .15, hx - .15, 6)[:-1])]
    w.box((0, y0 + .02, z + .015), (2 * hx, .10, .05)); brail(w, (-hx + .08, y0 + .08, z), (hx - .08, y0 + .08, z), .72, 2, 1.5); [brail(w, (q * (hx - .08), y0 + .1, z), (q * (hx - .08), y1 - .1, z), .72, 2, 1.5) for q in (-1, 1)]
    for i, x in enumerate((-3.1, 0., 3.1)):
        with w.at(x, -.45, z): lowtable(w, 1.7, .72, .34); [cushion(w, a, b, 0, .44, cush(w, i + j), j * 5) for j, (a, b) in enumerate(((-.5, .68), (.45, .70), (-.45, -.66), (.5, -.66)))]; w.box((0, 0, .004), (2.3, 1.95, .008), m='weave', t=(.9, .78, .65), b=0)
        with w.at(x, .55, z):                                                  # grass parasol
            zt = 2.65; bam(w, (0, 0, 0), (0, 0, zt), .042); w.add(cyl(.22, .18, .10, 16, .02, 'concrete')); n = 9 if st.k != 'S' else 7; R_ = st.pick(1.25, 1.2, 1.45)
            for a in range(n):
                with w.at(0, 0, 0, a * 360 / n):
                    if st.k == 'H' and (a + i) % 4 == 1: continue
                    ha = math.pi / n; S = Slope(w, curved((.02, zt + .12), (R_, zt - .62), st.pick(.05, .2, .35), 4), lambda x: -x * math.tan(ha) - .01, lambda x: x * math.tan(ha) + .01, a, 9); coverthatch(w, S, thick=.08, dens=.72); w.add(pole((.03, 0, zt - .02), (R_ - .12, 0, zt - .66), .016 * w.th, 6, .4, w.lod))
            w.add(lathe([(.20, zt + .02), (.17, zt + .14), (.06, zt + .28), (.03, zt + .42), (.001, zt + .44)], 12, 'straw', cap=False))
    string(w, [(-hx + .1, y0 + .1, z + 2.3), (-2.3, y0 + .15, z + 1.95), (0, y0 + .1, z + 2.3), (2.3, y0 + .15, z + 1.95), (hx - .1, y0 + .1, z + 2.3)], 18); [bam(w, (x, y0 + .08, z), (x, y0 + .08, z + 2.35), .034) for x in (-hx + .08, 0, hx - .08)]; pots(w, (-hx + .4, y1 - .22), (hx - 1.8, y1 - .22), 8, z, (.35, .6))
    with w.at(hx - .85, y1 + .02, z): w.box((0, .35, -.09), (1.2, .7, .05)); w.box((0, .75, -.28), (1.2, .5, .05)); [w.beam((q * .55, .0, -.12), (q * .55, 1.0, -.46), .05, .16) for q in (-1, 1)]; sandals(w, -.3, -.28, 0, 180, 3, .28)
    stones(w, np.c_[(g.random(14) - .5) * 2 * hx, (g.random(14) - .5) * 3, np.full(14, .08)], np.c_[.3 + .4 * g.random(14), .3 + .3 * g.random(14), .2 + .3 * g.random(14)]); growth(w, np.c_[(g.random(20) - .5) * 2 * hx, np.full(20, y0), np.full(20, z - .1)], (.3, 1.5)); debris(w, 3.4, y0 - .5, 8, .9); return fin(w, .004 if st.k == 'N' else None, lean=(0, -.02), sag=.1, H=4, col=(hx + .2, y0 - .2, 3.2, .9))
def icodome(f=3):
    """geodesic sphere of radius 1: verts, triangles"""
    t = (1 + 5 ** .5) / 2; V = nz(np.array([(-1, t, 0), (1, t, 0), (-1, -t, 0), (1, -t, 0), (0, -1, t), (0, 1, t), (0, -1, -t), (0, 1, -t), (t, 0, -1), (t, 0, 1), (-t, 0, -1), (-t, 0, 1)], float)); F = [(0, 11, 5), (0, 5, 1), (0, 1, 7), (0, 7, 10), (0, 10, 11), (1, 5, 9), (5, 11, 4), (11, 10, 2), (10, 7, 6), (7, 1, 8), (3, 9, 4), (3, 4, 2), (3, 2, 6), (3, 6, 8), (3, 8, 9), (4, 9, 5), (2, 4, 11), (6, 2, 10), (8, 6, 7), (9, 8, 1)]; P, T = [], []
    for a, b, c in F:
        o = len(P); ix = {}
        for i in range(f + 1):
            for j in range(f + 1 - i): ix[i, j] = len(P) - o; P.append((V[a] * (f - i - j) + V[b] * i + V[c] * j) / f)
        for i in range(f):
            for j in range(f - i):
                T.append([o + ix[i, j], o + ix[i + 1, j], o + ix[i, j + 1]])
                if j < f - i - 1: T.append([o + ix[i + 1, j], o + ix[i + 1, j + 1], o + ix[i, j + 1]])
    P = nz(np.array(P)); u, inv = np.unique(np.round(P, 5), axis=0, return_inverse=True); return u, inv.ravel()[np.array(T)]
@asset('MonJam_Tent', 'Mon Jam', 'เต็นท์โดมม่อนแจ่ม')
def mjtent(st):
    """white geodesic dome on a timber platform, clear front bay, bed and lamp inside"""
    w = W(st, 24, t=(1.15, 1.1, 1.05)); z, R = .55, 2.25; s = 2.75; g = w.g; deck(w, -s, s, -s - .9, s, z, .145, .032, 'x', .6, 1.8)
    for x in np.linspace(-s + .12, s - .12, 4):
        for y in np.linspace(-s - .78, s - .12, 4): post(w, x, y, 0, z - .28, .13)
    V, T = icodome(3); A = rotm('x', 31.7) if False else rotm('z', 0); V = V @ rotm('x', 90 - 58.28).T; f = st.pick(1, 1, 1.06); V = V * [R, R, R * f]; cz = z + .62; keep = V[:, 2] > -.75; C = V[T].mean(1); k = keep[T].all(1); T = T[k]; C = C[k]; v = V.copy(); low = v[:, 2] < -.35; v[low, 2] = -.60; v[low, :2] *= (R * .985 / np.linalg.norm(v[low, :2], axis=1))[:, None] * .97
    win = (C[:, 1] < -.52 * R) & (C[:, 2] < .72 * R) & (np.abs(C[:, 0]) < .80 * R); dr = win & (np.abs(C[:, 0]) < .42 * R) & (C[:, 2] < .52 * R); H = st.k == 'H'; o = []
    for tri, c, a, b in zip(T, C, win, dr):
        if b: continue
        P = v[tri]; nn = nz(np.cross(P[1] - P[0], P[2] - P[0])); 
        if nn @ c < 0: P = P[::-1]; nn = -nn
        if H and vnoise(c[None] * .9, 1, 4, 2)[0] > .22: continue
        m = (5, 3, 1)[w.lod]; bg = st.pick(.045, -.11, .10) * (1 if not a else .3); Q, ix, F, U = [], {}, [], []
        for i in range(m + 1):
            for j in range(m + 1 - i): u, r = i / m, j / m; q = 1 - u - r; ix[i, j] = len(Q); Q.append(P[0] * q + P[1] * u + P[2] * r + nn * bg * 27 * q * u * r); U.append((u, r))
        for i in range(m):
            for j in range(m - i):
                F.append([ix[i, j], ix[i + 1, j], ix[i, j + 1], -1])
                if j < m - i - 1: F.append([ix[i + 1, j], ix[i + 1, j + 1], ix[i, j + 1], -1])
        Q, U, F = np.array(Q), np.array(U), np.array(F); mat = 'vilfilm' if a else 'cloth'; uv = np.where(F < 0, F[:, [2]], F); uv = U[uv] * (1 if a else 1.4); e = Part(Q, F, uv, mid(mat)); e = e if a else e.tint(w.tn(1, .05, np.asarray(st.pick((1.05, 1.04, 1.0), (.75, .74, .68), (1.05, 1.0, .95))) / w.t0)[0]); o += [e, e.mv(-nn * .012).flip()] if not a else [e]
    w.add(join(o).mv(0, 0, cz)); E = np.unique(np.sort(np.concatenate([T[:, [0, 1]], T[:, [1, 2]], T[:, [2, 0]]]), 1), axis=0); inner = np.zeros(len(E), bool); de = {tuple(sorted(q)) for t_, b in zip(T, dr) if b for q in ((t_[0], t_[1]), (t_[1], t_[2]), (t_[2], t_[0]))}; oe = {tuple(sorted(q)) for t_, b in zip(T, dr) if not b for q in ((t_[0], t_[1]), (t_[1], t_[2]), (t_[2], t_[0]))}
    for a, b in E:
        if tuple((a, b)) in de and tuple((a, b)) not in oe: continue
        p, q = v[a] * .985 + [0, 0, cz], v[b] * .985 + [0, 0, cz]; w.add(pole(p, q, .017 * w.th, 7, 0, w.lod, 'metal').tint((.92, .92, .9))) if w.lod < 2 else None
        if w.mk(0): p, q = v[a] * 1.004 + [0, 0, cz], v[b] * 1.004 + [0, 0, cz]; w.beam(p, q, .055 * w.th, .008, m='cloth', t=(.92, .91, .87) if st.k != 'S' else (1., .52, .42), b=0, up=(p + q) / 2 - [0, 0, cz], j=.05)
    a = np.linspace(0, np.pi, 13); xw = .72; hd = 1.95                           # porch arch with the rolled door
    for y in (-R - .42, -R * .82): w.add(tube(np.c_[np.cos(a) * xw, np.full(13, y), z + hd - .62 + np.sin(a) * .62], .030 * w.th, 9, 'metal').tint((.95, .95, .93))); [w.add(pole((q * xw, y, z), (q * xw, y, z + hd - .61), .030 * w.th, 9, 0, w.lod, 'metal').tint((.95, .95, .93))) for q in (-1, 1)]
    a = np.linspace(-.18, np.pi + .18, 15); P = np.stack([np.c_[np.cos(a) * (xw + .03), np.full(15, y), z + hd - .62 + np.sin(a) * .65] for y in np.linspace(-R - .45, -R * .78, 5)], 1); P[..., 2] -= .03 * np.sin(np.linspace(0, np.pi, 5))[None]; q = grid(P, 'cloth'); q = q if normals(q)[:, 2].sum() > 0 else q.flip(); w.add(q.tint(st.pick((1.02, 1, .96), (.7, .68, .6), (1., .55, .45))), q.mv(0, 0, -.012).flip().tint((.95, .94, .9)))
    for q in (-1, 1): w.add(tube([(q * .62, -R - .36, z + .02), (q * .64, -R - .37, z + .7), (q * .60, -R - .36, z + 1.35)], np.array([.10, .055, .11]) * w.th, 9, 'cloth').tint((.95, .93, .88) if not H else (.6, .57, .5)))
    a = np.linspace(0, 2 * np.pi, 41)[:-1]; w.add(sweep(np.c_[np.cos(a) * R * .965, np.sin(a) * R * .965, np.full(40, z + .02)], rect(.10, .05, .01), 'cloth', closed=True).tint((.85, .83, .78)))
    with w.at(0, .55, z): w.box((0, 0, .16), (1.7, 2.0, .20), t=(1.1, 1, .9)); w.add(rock(5, 6 if not w.lod else 3, .30, .015, 'cloth', (1.66, 1.96, .24)).tint((1.05, 1.03, .98)).mv(0, 0, .36)); w.add(rock(7, 5 if not w.lod else 3, .30, .03, 'cloth', (1.74, 1.15, .13)).tint(cush(w, 0)).mv(0, -.42, .46)); [cushion(w, a_, .68, .46, .55, (1, .98, .94), 0, .16) for a_ in (-.40, .40)]
    w.box((0, -.9, z + .006), (2.2, 1.0, .010), m='weave', t=(.95, .8, .65), b=0); bulb(w, 0, .1, cz + R * .93, .75, lit=True); 
    for q in (-1, 1):
        with w.at(q * 1.75, -s - .35, z): w.boxn([(0, .03, .40)], (.62, .56, .035), t=(1, .9, .8)); w.box((0, .30, .68), (.62, .03, .50), rotm('x', -14)); [w.beam((a_ * .28, -.22 + .52 * b_, 0), (a_ * .28, .22 - .40 * b_, .42), .035 * w.th, .035 * w.th) for a_ in (-1, 1) for b_ in (0, 1)]; cushion(w, 0, .02, .42, .46, cush(w, 1), 0, .09)
    pots(w, (-s + .3, -s - .7), (-1.3, -s - .7), 1, z, (.5, .6)); pots(w, (s - .3, .9), (s - .3, 2.2), 2, z, (.45, .6)); sandals(w, .3, -s + .25, z, 0, 2, .3)
    with w.at(0, -s - .9 - .52, 0): stair(w, 1.3, .02, z, .5, (False, False), n=3)
    string(w, [(-s + .1, -s - .75, z + 2.0), (-1, -s - .75, z + 1.72), (0, -R - .46, z + hd + .12), (1, -s - .75, z + 1.72), (s - .1, -s - .75, z + 2.0)], 12); [bam(w, (q * (s - .1), -s - .78, z), (q * (s - .1), -s - .78, z + 2.05), .030) for q in (-1, 1)]; growth(w, np.c_[g.normal(size=(12, 2)) * .9, np.full(12, cz + R * .9)], (.3, 1.2), r=.006); return fin(w, .003 if st.k == 'N' else None, lean=(.0, .02), sag=.25, H=4, col=(1.6, -.8, 1.9, .85))
def cabbage(w, C, s=.22, t=(.62, .85, .50), kind=0):
    """rows of cabbages or lettuces"""
    C = np.asarray(C, float).reshape(-1, 3); n = len(C); 
    if not n: return
    if w.k == 'H': k = w.g.random(n) < .45; C = C[k]; n = len(C); t = (.62, .58, .40)
    if not n: return
    m = (9, 5, 3)[w.lod]; b = leafp(1, .95, 1.3, .55, (3, 2, 1)[w.lod], two=w.lod == 0); u = join([b.sc(.62 if i < 5 else .45).rot('y', -(12 if i < 5 else 48)).rot('z', i * 137.5).mv(0, 0, .03) for i in range(m)]).cp(); w.add(arr(u, rots('z', w.g.random(n) * 360), C, np.repeat((s * (.8 + .4 * w.g.random(n)))[:, None], 3, 1), w.tn(n, .22, np.asarray(t) / w.t0))); w.add(arr(rock(3, (3, 2, 1)[w.lod], 1, .08, 'villeaf', (.62, .62, .55)), rots('z', w.g.random(n) * 360), C + [0, 0, s * .30], np.full((n, 3), s), w.tn(n, .15, np.asarray(t) * 1.25 / w.t0))) if kind == 0 else None
def crate(w, x, y, z, rz=0, c=(.85, .25, .2), fill=True, L=.52, d=.36, h=.28):
    """plastic farm crate"""
    with w.at(x, y, z, rz):
        k = w.th; w.boxn([(0, 0, .012)], (L, d, .022), m='plastic', t=c, b=.004, j=.05); w.boxn([(0, s * (d / 2 - .010), z_) for s in (-1, 1) for z_ in (.05, .13, .21, h - .02)], (L, .018 * k, .045), m='plastic', t=c, b=.004, j=.05); w.boxn([(s * (L / 2 - .010), 0, z_) for s in (-1, 1) for z_ in (.05, .13, .21, h - .02)], (.018 * k, d, .045), m='plastic', t=c, b=.004, j=.05); w.boxn([(a * (L / 2 - .012), b * (d / 2 - .012), h / 2) for a in (-1, 1) for b in (-1, 1)], (.034, .034, h), m='plastic', t=c, b=.004, j=.05)
        if fill: cabbage(w, [(a, b, h - .10) for a in (-.15, .02, .17) for b in (-.08, .09)], .19)
@asset('MonJam_FarmShed', 'Mon Jam', 'เพิงสวนผักม่อนแจ่ม')
def mjshed(st):
    """packing shed of the vegetable growers: round posts, iron roof, crates of cabbages, tools"""
    w = W(st, 25); hx, hy = 2.6, 1.75; g = w.g; zt = lambda y: 2.95 - (y + hy) * .24; w.box((0, 0, .035), (2 * hx + .2, 2 * hy + .1, .07), m='concrete', t=(.7, .67, .62), b=.015)
    for x in (-hx + .1, 0, hx - .1):
        for y in (-hy + .1, hy - .1): post(w, x, y, 0, zt(y) - .13, .13, True)
        w.beam((x, -hy - .3, zt(-hy - .3) - .10), (x, hy + .3, zt(hy + .3) - .10), .07 * w.th, .11 * w.th)
    with w.at(0, -hy - .55, 0, 90): S = Slope(w, np.array([(0, zt(-hy - .55) + .14), (2 * hy + 1.05, zt(hy + .5) + .14)]), -hx - .5, hx + .5, 6, .36); cover(w, S, 'zinc'); underroof(w, S, 1.3, (.05, .07), .8, (.06, .04)); [barge(w, S, s * (hx + .5), s, .13) for s in (-1, 1)]
    with w.side(2, hx, hy - .06, .07): matwall(w, -hx + .15, hx - .15, .05, 1.55, step=1.0)
    with w.side(3, hx - .06, hy, .07): boards(w, -hy + .15, hy - .15, .05, 1.25, bw=.16, gap=.03)
    with w.at(-.75, .35, .07): table(w, 2.0, .95, .78); cabbage(w, [(-.8 + .24 * i, .25 - .24 * j, .80) for i in range(5) for j in range(3)], .24); basket(w, .72, .0, .78, .20, .18, ('paper', (.9, .35, .18)))
    C_ = st.pick([(.80, .22, .18), (.20, .42, .68), (.25, .55, .35)], [(.5, .25, .2), (.3, .36, .42), (.34, .4, .3)], [(1., .5, .4), (.2, .7, .68), (1., .82, .4)])
    for i, (x, y, z, r) in enumerate(((1.25, .95, .07, 4), (1.85, .98, .07, -5), (1.27, .96, .36, -3), (1.86, .97, .36, 6), (1.5, .95, .65, 10), (.95, -1.25, .07, 15), (1.55, -1.35, .07, -8))): crate(w, x, y, z, r, C_[i % 3], i > 1 or i > 4)
    basket(w, -2.05, -1.15, .07, .28, .42, ('villeaf', (.6, .75, .4)), flare=1.35); basket(w, -1.4, -1.35, .07, .24, .30, ('paper', (.92, .50, .18)))
    for i in range(3): w.add(rock(20 + i, (5, 3, 2)[w.lod], .55, .10, 'cloth', (.62, .42, .24)).rot('z', i * 14 - 10).tint((.92, .88, .75) if st.k != 'H' else (.55, .5, .42)).mv(-1.95, .95, .19 + .21 * i))
    for i, x in enumerate((-.3, .0, .3)):                                       # hoes
        a, b = np.array([x + hx - .75, hy - .42, .08]), np.array([x + hx - .70, hy - .14, 1.62]); w.add(pole(b, a, .017 * w.th, 7, 0, w.lod, 'oldwood').tint((1.5, 1.35, 1.15))); w.box(a + [0, -.07, .04], (.17, .18, .012), rotm('x', 35), m='steel', b=.002) if i < 2 else [w.box(a + [q, -.10, .04], (.014, .16, .012), rotm('x', 25), m='steel', b=.002) for q in (-.06, -.02, .02, .06)]
    w.add(lathe([(.14, 0), (.15, .02), (.15, .38), (.12, .44), (.05, .46), (.05, .50)], 16, 'plastic').tint((.25, .45, .75) if st.k == 'N' else (.3, .32, .3) if st.k == 'H' else (.2, .72, .7)).sc(1.25, .85, 1).mv(.35, 1.35, .07)); w.add(tube([(.35, 1.25, .15), (.6, 1.1, .3), (.75, 1.2, .1), (1.0, 1.35, .1)], .009, 6, 'rubber'))
    bulb(w, 0, -.3, zt(-.3) - .1, .55, lit=True); stool(w, -1.1, -.75, .07, .16, .36); sandals(w, .2, -1.45, .07, 10, 1); growth(w, np.c_[(g.random(20) - .5) * 2 * hx, np.full(20, -hy - .5), np.full(20, 3.05)], (.3, 1.6)); debris(w, -1.5, -2.3, 6, .8); return fin(w, lean=(-.04, -.02), sag=.18, H=3.4, col=(-hx - .4, -hy - .4, 2.8, .85))
@asset('MonJam_ViewSwing', 'Mon Jam', 'ชิงช้าชมวิวม่อนแจ่ม')
def mjswing(st):
    """tall swing of peeled logs at the edge of the ridge, flowers on the beam, plank seat on ropes"""
    w = W(st, 26, t=(1.2, 1.12, 1.02)); g = w.g; H = 3.7; hx = 1.55; r = .085 * w.th; lg = lambda a, b, r, **k: w.add(tube(np.linspace(a, b, 5) + g.normal(size=(5, 3)) * .012 * st.pick(1, 2, 0) * np.array([0, 1, 1, 1, 0])[:, None], r * np.linspace(1.1, .88, 5), (12, 8, 6)[w.lod], 'oldwood').tint(w.tn(1, .15, (1, 1, 1))[0]))
    for s in (-1, 1):
        lg((s * (hx + .30), -.95, .0), (s * hx, .10, H + .22), r); lg((s * (hx + .30), .95, .0), (s * hx, -.10, H + .22), r); lash(w, (s * hx, 0, H - .02), (0, 0, 1), r * 1.7 / w.st.pick(1, 1, 1.35)); lg((s * (hx + .22), -.70, .85), (s * (hx + .22), .70, .85), r * .6); [stones(w, [(s * (hx + .30), y, .06)], [(.42, .40, .24)], n=4) for y in (-.98, .98)]
    lg((-hx - .55, 0, H + .02), (hx + .55, 0, H + .02), r * 1.15); w.beam((-hx - .45, .0, H - .32), (-.75, 0, H - .05), .05, .05); w.beam((hx + .45, 0, H - .32), (.75, 0, H - .05), .05, .05)
    sw = np.array([.05, -.28, .52]) if st.k != 'H' else np.array([.02, .0, .55]); br = st.k == 'H'
    if st.k == 'S':                                                              # round nest seat instead of the plank
        a = np.linspace(0, 2 * np.pi, 41)[:-1]; R = .78; c = np.array([0, 0, 1.45]); w.add(sweep(np.c_[np.cos(a) * R, 0 * a, np.sin(a) * R] + c, circ(.055, 9), 'bamboo', closed=True, up=(0, 1, .01)), sweep(np.c_[np.cos(a) * R, 0 * a + .30, np.sin(a) * R * .96] + c, circ(.04, 8), 'bamboo', closed=True, up=(0, 1, .01))); 
        for q in np.linspace(-1.25, 1.25, 15): p = np.array([math.sin(q) * R * .95, 0, -math.cos(q) * R * .95]) + c; w.add(tube([p, p + [0, .14, -.05], p + [0, .32, .01]], .022, 6, 'bamboo'))
        cushion(w, 0, .14, .74, .80, cush(w, 0), 0, .14); cushion(w, .3, .3, .9, .42, cush(w, 2), 0, .3); w.add(strands([[(s * .25, .02, H - .05), (s * .22, .06, 2.9), (s * .18, .1, 2.2)] for s in (-1, 1)], .018, 'cloth', 6, (1., .93, .82)))
    else:
        for s in (-1, 1):
            e = np.array([s * .42, 0, 0]) + sw; top = np.array([s * .46, 0, H - .06]); e = e if not (br and s > 0) else np.array([.55, .1, .9]); w.add(strands([np.linspace(top, e, 9) + np.c_[0 * np.arange(9), 0 * np.arange(9), -.0 * np.arange(9)]], .020, 'straw', 7, (1.25, 1.1, .85))); lash(w, top + [0, 0, .07], (1, 0, 0), r * 1.1); w.add(rock(3, 2, 1, .1, 'straw', (.05, .05, .07)).mv(e - [0, 0, .05]))
        if br: w.box((-.30, -.05, .32), (.95, .28, .04), rotm('y', 52))
        else: w.box(sw, (1.15, .36, .055), t=(1.25, 1.15, 1.05)); w.boxn([sw + [s * .42, 0, -.035] for s in (-1, 1)], (.05, .30, .03))
    n = 90 if w.lod == 0 else 30; u = (g.random(n) * 2 - 1); x = u * (hx + .4); a = g.random(n) * 6.28; C = np.c_[x, np.cos(a) * r * 1.3, H + .02 + np.sin(a) * r * 1.3]; leaves(w, C, g.random(n) * 360, -30 + 80 * g.random(n), .12 + .09 * g.random(n), leafp(1, .5, .9, .3, 2), GREEN[0]) if st.k != 'H' else growth(w, C[:30], (.2, 1.3), .7)
    if w.lod < 2 and st.k != 'H':
        i = g.random(n) < .40; m = i.sum(); fl = join([leafp(1, .75, .8, .3, 1, m='paper', two=False).rot('y', -28).rot('z', 72 * j) for j in range(5)]); fl = fl + fl.mv(0, 0, -.01).flip(); col = np.array([(1.0, .30, .28), (1., .62, .70), (1., .78, .25), (1, .97, .92)])[g.integers(0, 4, m)]; w.add(arr(fl, rots('z', g.random(m) * 360) @ rots('x', g.normal(size=m) * 50), C[i] * [1, 1.35, 1] + [0, 0, .03], np.full((m, 3), .055 * st.pick(1, 1, 1.5)), col))
    w.box((0, -.15, .05), (2.0, 1.9, .06), t=(.9, .85, .8)) if False else deck(w, -.95, .95, -1.05, .95, .12, .15, .03, 'x', .6, None); [post(w, x, y, 0, .08, .12, False, False) for x in (-.8, .8) for y in (-.9, .8)]
    with w.at(-hx - .75, -1.05, 0): post(w, 0, 0, 0, 1.2, .08, True, False); w.M[-1] = w.M[-1] @ M4(t=(0, -.07, 1.0)); sign(w, 'ม่อนแจ่ม', .85, .30)
    ferns(w, [(-hx - .4, .9, 0), (hx + .5, -.8, 0), (hx + .4, 1.05, 0)], .5, ('bush', 'fern')); return fin(w, .004 if st.k == 'N' else None, lean=(.05, .02), H=4)
def woodwheel(w, x, y, r, wd, tread=True):
    """solid wheel cut from planks, tyre tread nailed on, axis along x"""
    n = (28, 16, 9)[w.lod]; k = w.st.pick(1, 1, 1.2); p = lathe([(.001, -wd / 2), (r * .30, -wd / 2 - .018), (r * .34, -wd / 2), (r - .012, -wd / 2), (r - .004, -wd / 2 + .008), (r - .004, wd / 2 - .008), (r - .012, wd / 2), (r * .34, wd / 2), (r * .30, wd / 2 + .018), (.001, wd / 2)], n, 'oldwood', cap=False).tint((1.25, 1.12, 1.0)); t = lathe([(r - .005, -wd / 2 + .004), (r + .010 * k, -wd / 2 + .004), (r + .014 * k, 0), (r + .010 * k, wd / 2 - .004), (r - .005, wd / 2 - .004)], n, 'rubber', cap=False)
    q = p + t + lathe([(.001, -wd / 2 - .055), (.024 * k, -wd / 2 - .05), (.024 * k, wd / 2 + .05), (.001, wd / 2 + .055)], 9, 'steel', cap=False); q = q.rot('z', w.g.random() * 360).rot('y', 90).mv(x, y, r + .012); w.add(q)
    if w.mk(0): [w.box((x + s * (wd / 2 + .006), y + r * .55 * a, r + .012), (.016, .05 * k, r * 1.35), rotm('x', 0), t=(1.0, .9, .8)) for s in (-1, 1) for a in (-1, 1)]
@asset('MonJam_WoodCart', 'Mon Jam', 'รถไม้ฟอร์มูล่าม้ง')
def mjcart(st):
    """the three-wheeled timber racing cart of the Hmong: long spine, steering bar with rope, foot brake, plank seat. Front looks to -y"""
    w = W(st, 27, t=(1.25, 1.12, .98)); k = w.th; r = .165; w.beam((0, -.86, .30), (0, .72, .255), .085 * k, .10 * k); [w.beam((s * .20, -.28, .275), (s * .30, .80, .255), .06 * k, .075 * k) for s in (-1, 1)]; ya = .56
    w.box((0, ya, r + .012), (1.02, .075 * k, .075 * k)); [woodwheel(w, s * .50, ya, r, .075 * k) for s in (-1, 1)]; w.boxn([(s * .26, ya, .235) for s in (-1, 1)], (.07, .12, .07)); w.boxn([(0, y, .31) for y in (.02, .20, .38, .56, .72)], (.56, .155, .028 * k), j=.25); w.box((0, .76, .46), (.54, .028 * k, .30), rotm('x', -12)); w.box((0, -.26, .30), (.48, .06, .05))
    yf = -.80                                                                    # steering fork
    with w.at(0, yf, 0, st.pick(12, 28, 10)): woodwheel(w, 0, 0, r * .92, .07 * k); [w.box((s * .085 * k, 0, .235), (.034 * k, .075, .33)) for s in (-1, 1)]; w.box((0, 0, .405), (.26 * k, .12, .055 * k)); w.add(cyl(.016, .016, .20, 9, .003, 'steel').mv(0, 0, .30)); w.box((0, .02, .455), (.86, .055 * k, .05 * k)); [w.add(cyl(.026, .026, .15, 10, .005, 'rubber').rot('y', 90).mv(s * .36 - .075, .02, .455)) for s in (-1, 1)]; w.add(strands([[(-.40, .02, .47), (-.25, .35, .50), (0, .52, .47), (.25, .35, .50), (.40, .02, .47)]], .008, 'plastic', 5, (.95, .75, .2)))
    [w.beam((s * .44, ya - .30, .10), (s * .44, ya - .06, .52), .036 * k, .036 * k) for s in (-1, 1)]; [w.box((s * .47, ya - .235, .19), (.10, .05, .13), rotm('x', 25), m='rubber', b=.006) for s in (-1, 1)]; w.box((0, ya - .15, .36), (.95, .03, .03))
    with w.at(0, .795, .47, 180, 12): word(w, 'ม่อนแจ่ม', .085, 0, .02, 0, (.95, .9, .8) if st.k != 'S' else (1, .95, .8))
    if st.k == 'S': cushion(w, 0, .32, .325, .50, cush(w, 0), 0, .07)
    if st.k == 'H': moss(w, np.c_[w.g.normal(size=(10, 2)) * [.2, .4], np.full(10, .33)], .09); growth(w, [(.2, .3, .3), (-.2, .1, .3), (.0, .8, .6)], (.1, .28))
    return fin(w, .001 if st.k == 'N' else None, lean=(.03, 0), H=1)
@asset('MonJam_Greenhouse', 'Mon Jam', 'โรงเรือนผักม่อนแจ่ม')
def mjgreen(st):
    """plastic tunnel over rows of lettuce: hoops, film with folds, open end with a frame door"""
    w = W(st, 28); g = w.g; L, hx, H, z0 = 8., 2.2, 2.55, .85; n = 7 if st.k != 'S' else 5; a = np.linspace(0, np.pi, 25 if not w.lod else 11); ct = st.pick(1, 1, 1.25); sec = np.c_[np.cos(a) * hx, z0 + np.sin(a) * (H - z0)]; sec = np.r_[[[hx, 0]], sec, [[-hx, 0]]]; H_ = st.k == 'H'
    for i, y in enumerate(np.linspace(-L / 2, L / 2, n)):
        if H_ and i == 2: continue
        w.add(tube(np.c_[sec[:, 0], np.full(len(sec), y), sec[:, 1]], .022 * w.th, (8, 5, 4)[w.lod], 'steel' if st.k != 'S' else 'bamboo'))
    for q, z in ((0, H + .02), (hx * .72, z0 + (H - z0) * .70), (-hx * .72, z0 + (H - z0) * .70), (hx, z0), (-hx, z0)): w.add(pole((q * .985, -L / 2, z - .02), (q * .985, L / 2, z - .02), .017 * w.th, 7, 0, w.lod, 'steel' if st.k != 'S' else 'bamboo'))
    ny = 40 if not w.lod else 12; Y = np.linspace(-L / 2 - .06, L / 2 + .06, ny + 1); S = resample(sec[1:-1], 33 if not w.lod else 13); u = np.linspace(0, 1, len(S)); hp = np.abs(np.sin((Y + L / 2) / L * np.pi * (n - 1))); P = np.stack([np.stack([S[:, 0] * (1.012 - .030 * h), np.full(len(S), y), S[:, 1] * (1.012 - .030 * h) + (0 if not H_ else -.16 * h * np.sin(u * np.pi))], 1) for y, h in zip(Y, hp)], 1); uv = np.stack(np.broadcast_arrays((Y / 2.7)[None], u[:, None] * 2.), -1); p = grid(P, 'vilfilm', uv); nn = normals(p); p = p if (nn[:, 2]).sum() > 0 else p.flip(); w.add(p)
    for q in (-1, 1): m = ny * 2; y = np.linspace(-L / 2, L / 2, 25); w.add(tube(np.c_[np.full(25, q * (hx + .05)), y, z0 - .10 + .03 * np.sin(y * 3 + q)], .06 * w.th, 8, 'plastic').tint((.85, .92, .88) if not H_ else (.5, .52, .45))); w.box((q * (hx + .02), 0, .10), (.05, L, .22))
    for y, f in ((-L / 2, 0), (L / 2, 180)):
        with w.at(0, y, 0, f):
            for x in (-.62, .62): w.box((x, 0, (z0 + (H - z0) * .92) / 2), (.07 * w.th, .07 * w.th, z0 + (H - z0) * .92))
            w.box((0, 0, 1.98), (1.3, .06 * w.th, .07 * w.th)); 
            for s in (-1, 1):                                                 # film on both sides of the door
                x = np.linspace(.62, hx * .985, 9); top = z0 + (H - z0) * np.sqrt(np.clip(1 - (x / hx) ** 2, 0, 1)); G = np.stack([np.c_[s * x, 0 * x + .01, 0 * x + .05], np.c_[s * x, 0 * x - .01, top * .5], np.c_[s * x, 0 * x + .01, top]], 1); q = grid(G, 'vilfilm', np.stack([np.broadcast_to(x[:, None] / 2.7, (9, 3)), np.stack([0 * x, top / 4, top / 2], 1)], -1)); w.add(q if normals(q)[:, 1].sum() < 0 else q.flip())
            if f == 0:
                with w.at(-.58, -.05, .05, -st.pick(75, 50, 80)): w.boxn([(.03, 0, .95), (1.10, 0, .95)], (.055 * w.th, .04, 1.9)); w.boxn([(.565, 0, z) for z in (.04, .95, 1.86)], (1.08, .04, .055 * w.th)); q = grid(np.array([[[.05, .0, .05], [.05, .0, 1.85]], [[1.08, .0, .05], [1.08, .0, 1.85]]]), 'vilfilm', np.array([[[0, 0], [0, .7]], [[.4, 0], [.4, .7]]])); w.add(q)
    for i, x in enumerate((-1.45, 0, 1.45)):                                    # beds
        x_ = np.linspace(-.52, .52, 9); y = np.linspace(-L / 2 + .3, L / 2 - .3, 33 if not w.lod else 9); X, Yy = np.meshgrid(x_, y, indexing='ij'); Z = .24 * np.clip(1 - (np.abs(X) / .52) ** 4, 0, 1) + .02 * vnoise(np.c_[X.ravel() + i * 5, Yy.ravel(), 0 * X.ravel()], 3, 5, 2).reshape(X.shape) * (np.abs(X) < .5); q = grid(np.stack([X + x, Yy, np.maximum(Z, 0) + .002], -1), 'soil', np.stack([X, Yy], -1)); w.add(q if normals(q)[:, 2].sum() > 0 else q.flip()); sp = st.pick(.36, .36, .52); yy = np.arange(-L / 2 + .55, L / 2 - .4, sp); C = np.array([(x + s, v + (.09 if s > 0 else 0), .235) for v in yy for s in (-.24, .24)]); cabbage(w, C + g.normal(size=C.shape) * [.02, .03, .0], st.pick(.30, .30, .40), [(.62, .88, .42), (.55, .80, .45), (.72, .42, .42)][i] if st.k != 'S' else [(.7, 1., .75), (1., .62, .6), (.6, .95, .95)][i], 1); w.add(pole((x, -L / 2 + .2, .255), (x, L / 2 - .2, .255), .009, 5, 0, w.lod, 'rubber'))
    with w.at(-1.2, -L / 2 - .45, 0): crate(w, 0, 0, 0, 12, st.pick((.2, .42, .68), (.3, .34, .4), (1, .5, .4))); 
    basket(w, 1.3, -L / 2 - .5, 0, .24, .34, ('villeaf', (.6, .8, .4)), flare=1.3); w.add(lathe([(.10, 0), (.13, .01), (.14, .22), (.12, .24)], 14, 'metal').tint((.35, .6, .5)).mv(.85, -L / 2 - .3, 0)); bulb(w, 0, -1., H - .08, .3, lit=True, shade=False)
    if H_: m = 40; C = np.c_[(g.random(m) - .5) * 3.8, (g.random(m) - .5) * L, np.full(m, .05)]; leaves(w, C, g.random(m) * 360, 55 + 30 * g.random(m), .4 + .5 * g.random(m), leafp(1, .10, .8, .3, 3), (.7, .68, .45)); growth(w, np.c_[(g.random(16) - .5) * 3, (g.random(16) - .5) * L, np.full(16, 2.2)], (.4, 1.4), r=.007)
    return fin(w, .004 if st.k == 'N' else None, lean=(.05, 0), sag=.2, H=2.6, col=(1.6, 1.2, 2.2, .7))
def bigword(w, W_, d, y, z, m='oldwood', t=(1, 1, 1)):
    """the word Mon Jam as solid letters, W_ metres wide, standing at height z"""
    a = np.load(os.path.join(os.path.dirname(os.path.abspath(__file__)), 'data', 'vil_big.npy')).astype(np.float32) / 255; h, n = a.shape; px = W_ / n; A = np.pad(a, 8); H, N = A.shape
    def edt(f):                                                               # exact squared distance to the set f, in pixels
        g_ = np.where(f, 0., 1e6); i = np.arange(H); g_ = np.min(g_[None] + ((i[:, None] - i[None]) ** 2)[..., None], 1); j = np.arange(N); return np.sqrt(np.min(g_[:, None, :] + ((j[:, None] - j[None]) ** 2)[None], 2))
    sd = (edt(A > .5) - edt(A <= .5)) * px; vox = (.013, .024, .05)[w.lod] * W_ / 3.; ro = w.st.pick(.004, .006, .03) * W_ / 3
    def f(p):
        u = np.clip((p[:, 0] + W_ / 2) / px + 7.5, 0, N - 1.001); v = np.clip(H - 8.5 - p[:, 2] / px, 0, H - 1.001); i, j = u.astype(int), v.astype(int); a_, b_ = u - i, v - j; e = (sd[j, i] * (1 - a_) + sd[j, i + 1] * a_) * (1 - b_) + (sd[j + 1, i] * (1 - a_) + sd[j + 1, i + 1] * a_) * b_ + ro - w.st.pick(0, 0, .010); q = np.abs(p[:, 1]) - d / 2 + ro; return np.minimum(np.maximum(e, q), 0) + np.hypot(np.maximum(e, 0), np.maximum(q, 0)) - ro
    p = D.mesh(f, (-W_ / 2 - .04, -d / 2 - .02, -.04), (W_ / 2 + .04, d / 2 + .02, h * px + .04), vox, m, .55, 1); w.add(p.tint(np.asarray(t) * w.t0 if m == 'oldwood' else t).mv(0, y, z)); return h * px
@asset('MonJam_SignFrame', 'Mon Jam', 'กรอบชมวิวม่อนแจ่ม')
def mjsign(st):
    """photo frame at the viewpoint: heavy timber frame on a small deck, the name in solid letters on top, height above the sea below"""
    w = W(st, 29, t=(1.15, 1.08, 1.0)); g = w.g; hx, z0, H = 1.75, .55, 2.15; k = w.th; deck(w, -2.4, 2.4, -.85, .75, .28, .15, .032, 'x', .6, None); [post(w, x, y, 0, .15, .13, False, False) for x in np.linspace(-2.2, 2.2, 4) for y in (-.7, .6)]
    f = .20 * k; w.boxn([(s * (hx + f / 2), 0, .28 + (H + .55) / 2) for s in (-1, 1)], (f, .18 * k, H + .55), b=.012 * st.bev); w.boxn([(0, 0, z0 + f / 2 - .02), (0, 0, z0 + H + f / 2 - .22)], (2 * hx + 2 * f + .36, .16 * k, f), b=.012 * st.bev); zt = z0 + H + f - .22
    for sx in (-1, 1):
        for sz in (-1, 1): w.beam((sx * hx, 0, z0 + H / 2 - .02 + sz * (H / 2 - .62)), (sx * (hx - .42), 0, z0 + H / 2 - .02 + sz * (H / 2 - .20)), .07 * k, .09 * k, up=(0, 1, 0))
        w.beam((sx * (hx + .10), .10, zt - .9), (sx * (hx + .18), .95, .05), .07 * k, .09 * k)
        w.boxn([(sx * (hx + f / 2), -.095 * k, z) for z in (z0 + f / 2 - .02, z0 + H + f / 2 - .22)], (.05, .02, .05), m='steel', b=.006)
    bigword(w, 3.15, .11 * k, 0, zt - .015, 'oldwood' if st.k == 'H' else 'paint', st.pick((.96, .93, .86), (1., .95, .9), (1., .50, .40)))
    with w.at(0, -.085 * k, z0 + f / 2 - .02): word(w, '1,350 m', .12, .95, 0, 0, (1, .95, .85)); word(w, 'MON JAM', .12, -.6, 0, 0, (1, .95, .85))
    n = 120 if w.lod == 0 else 40; u = g.random(n); C = np.where(u[:, None] < .5, np.c_[-hx - f * .5 + g.normal(size=n) * .10, -.12 + .0 * u, .3 + u * 2 * H * .95], np.c_[-hx + (u - .5) * 2 * 1.5, np.full(n, -.06), zt - .15 + g.normal(size=n) * .06])
    if st.k != 'H':
        leaves(w, C, g.random(n) * 360, -30 + 80 * g.random(n), .11 + .08 * g.random(n), leafp(1, .5, .9, .3, 2), GREEN[0]); i = g.random(n) < .35; m = i.sum(); fl = join([leafp(1, .75, .8, .3, 1, m='paper', two=False).rot('y', -28).rot('z', 72 * j) for j in range(5)]); fl = fl + fl.mv(0, 0, -.01).flip(); col = np.array([(1.0, .32, .30), (.72, .42, .85), (1., .78, .25), (1, .97, .92)])[g.integers(0, 4, m)]; w.add(arr(fl, rots('x', 60 + g.normal(size=m) * 25) @ rots('z', g.random(m) * 72), C[i] - [0, .06, 0], np.full((m, 3), .055 * st.pick(1, 1, 1.5)), col)) if w.lod < 2 else None
    else: growth(w, C[:46], (.2, 1.2), .6)
    pots(w, (.9, -.58), (2.2, -.58), 3, .28, (.4, .6)); pots(w, (-2.2, -.58), (-1.7, -.58), 1, .28, (.45, .6))
    with w.at(0, .42, .28): bench(w, 1.8, .42, .34)
    return fin(w, .003 if st.k == 'N' else None, lean=(.04, .03), H=3.4)
# ================================================================== Lanna houses
SHING = dict(m='oldwood', size=(.185, .245, .014), mossy=.12)                   # split teak shingles
def shing(w): return SHING if w.k != 'S' else dict(size=(.4, .42, .045))       # the stylish set has coral tiles instead
def kalae(w, x, y, z, s=1., pitch=47., f=-1, broken=False):
    """crossed, carved ends of the bargeboards: two flat blades with flame leaves along the outer edge and a curled tip"""
    st = w.st; q = np.linspace(0, 1, (22, 9, 4)[w.lod]); c, d = math.cos(math.radians(pitch)), math.sin(math.radians(pitch)); fat = st.pick(1., 1., 1.75); s = s * st.pick(1, 1, 1.32)
    for i, sx in enumerate((-1, 1)):
        K_ = np.array([(-.42 * c, -.42 * d), (0, 0), (.22, .27), (.39, .56), (.48, .86), (.47, 1.12), (.38, 1.30)] if st.k != 'S' else [(-.42 * c, -.42 * d), (0, 0), (.24, .26), (.44, .54), (.50, .84), (.36, 1.06), (.14, 1.08), (.06, .92)]) * s; e = catmull(K_, 8); e = resample(e, len(q)); end = .52 if (broken and i) else 1.; k = q <= end; e = e[k] * [sx, 1]; u = q[k]; wd = np.interp(u, [0, .25, .5, .72, .90, 1.], [.094, .102, .128, .118, .078, .016]) * s * fat; yy = y + f * .030 * (1 if i else -.6)
        blade(w, e + [x, z], wd, wd, .042 * w.th, 'oldwood', y=yy, t=(1.35, 1.25, 1.12))
        if w.lod < 2 and st.k != 'S':                                         # flame leaves on the outer edge
            T = nz(np.gradient(e, axis=0)); N = np.c_[-T[:, 1], T[:, 0]] * -sx
            for v in np.arange(.30, .95 * end, .062 if w.lod == 0 else .15): j = min(int(np.searchsorted(u, v)), len(e) - 1); p0 = e[j] + N[j] * wd[j] * .70; r = .098 * s * (1.15 - .5 * v); L = np.array([p0 - T[j] * r * .2, p0 + N[j] * r * .32 + T[j] * r * .30, p0 + N[j] * r * .52 + T[j] * r * .90, p0 + N[j] * r * .34 + T[j] * r * 1.45]); h_ = np.array([.42, .42, .26, .03]) * r; blade(w, L + [x, z], h_, h_, .030, 'oldwood', y=yy, t=(1.5, 1.36, 1.2))
            for v in (.36, .52, .68):
                j = min(int(v * (len(q) - 1)), len(e) - 1)
                if v < end: w.add(lathe([(.001, -.036), (.022 * s, -.034), (.030 * s, -.026), (.030 * s, .026), (.022 * s, .034), (.001, .036)], 10, 'woodcarve').rot('x', 90).tint((1.2, 1.1, 1.)).mv(e[j][0] + x, yy, e[j][1] + z))
    w.add(lathe([(.001, -.075), (.055, -.07), (.075, -.05), (.075, .05), (.055, .07), (.001, .075)], (16, 9, 6)[w.lod], 'gilt' if st.k == 'S' else 'woodcarve').rot('x', 90).sc(fat ** .6).mv(x, y, z + .02))
def hamyon(w, x, y, z, W_=1.3, h=.42):
    """carved lintel over the bedroom door"""
    n = (25, 9, 5)[w.lod]; u = np.linspace(-1, 1, n); lo = -.30 * h * np.abs(np.sin(u * math.pi)) ** .7; hi = h * (.72 + .22 * np.cos(u * math.pi * .5)); P = np.concatenate([np.c_[u * W_ / 2, lo], np.c_[u[::-1] * W_ / 2, hi[::-1]]]); w.add(prism(P, .045 * w.th, .006, 'woodcarve').tint((1.15, 1.08, 1.0)).mv(x, y, z)); w.box((x, y, z + h * .96), (W_ * .9, .07, .05)); w.box((x, y, z - .02 * h), (W_ + .1, .06, .035))
def finial_(w, x, y, z, h=.3): w.add(lathe([(.05, 0), (.05, .03), (.025, .06), (.055, .12), (.03, .19), (.012, .24), (.001, h)], 12, 'woodcarve').sc(w.st.pick(1, 1, 1.35)).mv(x, y, z))
def loom(w):
    """hand loom under the house: frame, warp and a finished end of cloth"""
    L, wd, h = 1.9, 1.15, 1.55
    for x in (-wd / 2, wd / 2):
        for y in (-L / 2, L / 2): w.box((x, y, h / 2), (.07, .07, h))
        for z in (.22, .80, h - .04): w.box((x, 0, z), (.05, L + .1, .07))
    for y, z in ((-L / 2, .30), (L / 2, .30), (-L / 2, h - .04), (L / 2, h - .04)): w.box((0, y, z), (wd + .12, .05, .07))
    for y, z in ((-.62, .84), (L / 2 - .08, .90)): w.add(pole((-wd / 2 - .06, y, z), (wd / 2 + .06, y, z), .035, 9, 0, w.lod, 'oldwood'))
    c = w.st.pick((.72, .20, .22), (.36, .16, .16), (.98, .48, .42)); P = np.array([[[x, y, z] for y, z in ((-.62, .876), (-.30, .872), (.10, .87))] for x in np.linspace(-.42, .42, 5)]); q = grid(P, 'cloth'); q = q if normals(q)[:, 2].sum() > 0 else q.flip(); w.add(q.tint(c), q.mv(0, 0, -.004).flip().tint(c)); [w.box((0, y, .878), (.84, .035, .004), m='cloth', t=(.95, .8, .35), b=0) for y in (-.5, -.3, -.1)]
    n = (22, 9, 4)[w.lod]; w.add(strands([[(x, .10, .871), (x, L / 2 - .08, .935)] for x in np.linspace(-.42, .42, n)], .003, 'cloth', 4, (.95, .9, .8))); [w.box((0, y, z), (.95, .02, .30), t=(1.3, 1.2, 1.)) for y, z in ((.18, .93), (.42, .95), (.54, .95))]; w.add(strands([[(s * .4, y, 1.10), (s * .4, y, h - .06)] for s in (-1, 1) for y in (.42, .54)], .004, 'cloth', 4))
    with w.at(0, -L / 2 - .1, 0): bench(w, 1.0, .48, .26)
def khantoke(w, x, y, z, r=.30):
    """round footed tray with bowls and a sticky rice basket"""
    k = w.st.pick(1, 1, 1.15); w.add(lathe([(r * .62, 0), (r * .60, .03), (r * .34, .09), (r * .40, .15), (r * .95, .185), (r, .215), (r * .96, .215), (r * .90, .196), (.001, .196)], (24, 12, 8)[w.lod], w.st.pick('lacquer', 'oldwood', 'lacquer'), cap=False).sc(k, k, 1).mv(x, y, z))
    for i in range(4 if w.lod < 2 else 0): a = i * 1.57 + .4; q = (x + math.cos(a) * r * .56, y + math.sin(a) * r * .56, z + .197); w.add(lathe([(.03, 0), (.055, .022), (.062, .045), (.056, .045), (.045, .028), (.001, .026)], 12, 'ceramic', cap=False).mv(*q), lathe([(.050, .036), (.001, .040)], 10, 'crust', cap=False).tint([(.8, .3, .2), (.5, .7, .3), (.9, .75, .4), (.6, .4, .25)][i]).mv(*q))
    basket(w, x + .02, y, z + .196, .055, .11)
def tricush(w, x, y, z, rz=0, c=None):
    """triangular Lanna cushion"""
    c = c or w.st.pick((.75, .18, .20), (.38, .16, .16), (1., .48, .42)); w.add(prism([(-.20, 0), (.20, 0), (0, .33)], .50, .035 * w.st.pick(1, 1, 1.4), 'cloth').tint(c).rot('z', rz).mv(x, y, z)); 
    if w.lod < 2: w.add(*[prism([(-.202, -.002), (.202, -.002), (0, .333)], .035, .004, 'cloth').tint((.95, .78, .35)).mv(0, q, 0).rot('z', rz).mv(x, y, z) for q in (-.2, 0, .2)])
def jarshelf(w, roof=True):
    """water shelf for guests: two cooled clay jars under their own small roof, coconut dippers. Kept clean and lit in every style"""
    k = w.th; wd, d, h = 1.15, .55, .78
    for x in (-wd / 2, wd / 2):
        for y in (-d / 2, d / 2): w.box((x, y, (h + (1.0 if roof else .05)) / 2), (.075 * k, .075 * k, h + (1.0 if roof else .05)))
    w.boxn([(0, y, h) for y in (-.19, 0, .19)], (wd + .16, .175, .032 * k)); w.box((0, -d / 2 - .02, h - .06), (wd + .1, .025, .12), m='woodcarve'); w.box((0, 0, .25), (wd, d - .1, .03))
    jar(w, -.27, 0, h + .015, .17, .33); jar(w, .27, 0, h + .015, .17, .33); dipper(w, -.27, -.02, h + .37, 40); dipper(w, .27, -.02, h + .37, 110)
    if roof:
        with w.at(rz=90): gableroof(w, .52, .52, h + 1.52, h + .98, h + .98, -wd / 2 - .28, wd / 2 + .28, 'tile', .02, purl=0, raf=.45, h=.10, seed=9, ck=dict(m='oldwood' if w.k != 'S' else 'cementtile', size=(.13, .15, .010), mossy=0), fas=False, fin_=False)
        for s in (-1, 1): w.box((s * wd / 2, 0, h + 1.02), (.07 * k, d + .3, .07 * k))
def hangpot(w, x, y, z, d=.45, s=.4):
    """orchid or fern in a coconut husk on strings"""
    if w.lod < 2: w.add(strands([[(x, y, z), (x + a, y + b, z - d)] for a, b in ((.07, .04), (-.07, .04), (0, -.08))], .003, 'rubber', 3))
    w.add(lathe([(.03, 0), (.075, .03), (.09, .09), (.08, .10), (.05, .09), (.001, .085)], 12, 'bark', cap=False).mv(x, y, z - d - .09))
    with w.at(x, y, z - d - .01, w.g.random() * 360): plant(w, 'fern', s)
def gablecarve(w, hw, zp, top, y=0.):
    """Lanna gable: horizontal registers of carved panels between plain rails, boards behind"""
    X = np.linspace(-hw, hw, 41); Z = np.array([top(x) for x in X]); boards(w, -hw + .02, hw - .02, zp, lambda x: top(x) - .01, y=y + .035, bw=.20); zt = Z.max(); k = w.th; z = zp + .06; w.box((0, y, zp + .02), (2 * hw + .1, .09 * k, .16)); hw_ = lambda q: float(max(0., np.abs(X)[Z < q].min() - .02)) if (Z < q).any() else hw
    while z < zt - .45:
        h = .50; a = hw_(z + h + .10)
        if a < .18: break
        n = max(1, round(2 * a / .62)); e = np.linspace(-a, a, n + 1); w.boxn(np.c_[(e[1:] + e[:-1]) / 2, np.full(n, y - .002), np.full(n, z + .04 + h / 2)], (2 * a / n - .07, .035, h - .06), m='woodcarve', t=(1.1, 1.04, .98), j=.1); w.boxn(np.c_[e, np.full(n + 1, y - .010), np.full(n + 1, z + .04 + h / 2)], (.06 * k, .05 * k, h)); z += h + .06; b = hw_(z + .06); w.box((0, y - .010, z + .02), (2 * b, .065 * k, .075))
def _spans(a, b, ops, z):
    """pieces of a..b that are free of openings at height z"""
    E = [(a, b)]
    for o in ops:
        if o[2] - .02 < z < o[3] + .02: E = [q for e, f in E for q in ((e, min(f, o[0])), (max(e, o[1]), f)) if q[1] - q[0] > .06]
    return E
def girts(w, a, b, zs, ops=(), y=-.022, d=.085, th=.045):
    """horizontal rails on the outside of a board wall, cut at the openings"""
    for z in zs: S_ = _spans(a, b, ops, z); w.boxn([((e + f) / 2, y, z) for e, f in S_], [(f - e, th * w.th, d * w.th) for e, f in S_]) if S_ else None
@asset('KalaeHouse', 'Lanna Houses', 'เรือนกาแล')
def mkkalae(st):
    """twin-gable teak house of the old Lanna gentry: crossed carved kalae on the gables, walls leaning outward, water shelf on the open terrace, valley gutter between the two roofs"""
    w = W(st, 41, t=(1.04, 1., .95)); g = w.g; k = w.th; z1 = 2.05; zT = z1 - .14; p = st.pick(1.06, 1.0, 1.24); xv = -.12; zv = z1 + 2.0; xL, xR = -2.65, 1.98; yT, yF, yW, yB = -6.4, -3.35, -.55, 4.75
    zL, zR = zv + (xv - .10 - xL) * p, zv + (xR - xv - .10) * p; oL, oR = 3.02, 2.62; y0, y1 = yF - .62, yB + .75
    with w.at(xL, 0, 0): uL = gableroof(w, oL, xv - .10 - xL, zL, zL - oL * p, zv, y0, y1, 'tile', .05, .85, .42, .24, 11, ck=shing(w), fin_=False)
    with w.at(xR, 0, 0): uR = gableroof(w, xR - xv - .10, oR, zR, zv, zR - oR * p, y0, y1, 'tile', .05, .85, .42, .24, 15, ck=shing(w), fin_=False)
    kalae(w, xL, y0 - .05, zL + .05, 1.18); kalae(w, xR, y0 - .05, zR + .05, 1.02, broken=st.k == 'H'); kalae(w, xL, y1 + .05, zL + .05, 1.18, f=1); kalae(w, xR, y1 + .05, zR + .05, 1.02, f=1)
    gz = zv + st.pick(.02, .02, .10); w.box((xv, (y0 + y1) / 2 - .1, gz - .13), (.36, y1 - y0 + .7, .05), b=.01); w.boxn([(xv + s * .165, (y0 + y1) / 2 - .1, gz - .04) for s in (-1, 1)], (.035, y1 - y0 + .7, .22))        # hollowed gutter beam
    top = lambda x, y=0: uL(x - xL) if x < xv else uR(x - xR); w.top, w.hx, w.hy, w.z1, w.yf = top, 4.8, 5.5, z1, yW
    bx = (-4.72, -.72); sx_ = (.42, 3.78); xs = np.array([-4.55, -2.65, -.86, .56, 2.1, 3.64]); ys = np.array([yF + .10, yW + .08, 1.2, 3.0, yB - .10])
    for x in xs:                                                               # many posts, on stone pads
        for y in ys: edge = x in (xs[0], xs[2], xs[3], xs[5]) or y in (ys[0], ys[-1]); post(w, x, y, 0, top(x) - .03 if edge else z1 - .2, .21, st.k == 'S' or y == ys[0])
        for y in (yT + .12, (yT + yF) / 2): post(w, x, y, 0, zT - .28, .19)
        w.beam((x, yF - .05, z1 - .40), (x, yB + .15, z1 - .40), .10 * k, .17 * k)
    deck(w, -4.8, 3.9, yF, yB, z1, .19, .030, 'x', .55, None); deck(w, -4.8, 3.9, yT, yF - .01, zT, .17, .032, 'x', .55, None, t=(1.12, 1.1, 1.08))
    for y in ys: w.beam((-5.0, y, z1 - .24 * k), (4.1, y, z1 - .24 * k), .10 * k, .20 * k)
    for y in (yT + .12, (yT + yF) / 2): w.beam((-5.0, y, zT - .24 * k), (4.1, y, zT - .24 * k), .10 * k, .20 * k)
    for x0_, x1_ in ((xs[0], xs[2]), (xs[3], xs[5])):                          # tie beams
        for y in (ys[0], ys[1], ys[2], ys[-1]): zt = min(top(x0_), top(x1_)) - .06; w.beam((x0_ - .15, y, zt), (x1_ + .15, y, zt), .12 * k, .19 * k)
    for x in (xs[0], xs[2], xs[3], xs[5]): w.beam((x, y0 + .2, top(x) - .03), (x, y1 - .2, top(x) - .03), .12 * k, .16 * k)
    lean = st.pick(7.5, 7.5, 10.); tl = math.tan(math.radians(lean)); wz = (.75, 1.45)
    for (x, sd, W2) in ((bx[0], 3, [(1.0, 1.75), (3.0, 3.75)]), (sx_[1], 1, [(1.0, 1.75), (3.0, 3.75)]), (bx[1], 1, [(1.8, 2.5)]), (sx_[0], 3, [])):      # side walls, the outer ones lean out
        o = sd == 3 and x < xv or sd == 1 and x > xv; zt = top(x) - z1; h = zt - (p * tl * zt * .92 if o else 0)
        with w.at(x, 0, z1, 90 if sd == 1 else -90, lean if o else 0):
            u0, u1 = (yW, yB) if sd == 1 else (-yB, -yW); ops = [((c, d) if sd == 1 else (-d, -c)) + wz for c, d in W2]; boards(w, u0, u1, .03, h - .02, ops, bw=.24, th=.026); girts(w, u0, u1, (.07, .62, 1.55, h - .10), ops)
            for u in np.linspace(u0 + .05, u1 - .05, 6): 
                if not any(e - .1 < u < f + .1 for e, f, *_ in ops): w.box((u, -.022, h / 2), (.075 * k, .06 * k, h))
            for e, f, *_ in ops: window(w, e, f, *wz, (135, 140), 'board', 3)
    for x0_, x1_, xc, D_ in ((bx[0], bx[1], xL, (-.2, .75)), (sx_[0], sx_[1], xR, (-.75, .15))):     # front walls of the rooms, gables
        with w.at(xc, yW, z1):
            tp = lambda u: top(u + xc) - z1 - .02; a, b = x0_ - xc, x1_ - xc; o = [(D_[0], D_[1], .0, 1.78)]; boards(w, a, b, .03, tp, o, bw=.25, th=.028); girts(w, a, b, (.07, 2.42), o); door(w, D_[0], D_[1], 0, 1.78, (95, 88), 'panel'); hamyon(w, sum(D_) / 2, -.05, 1.86, D_[1] - D_[0] + .42, .42)
            for u in (a + .5, b - .5): w.box((u, -.02, 1.2), (.08 * k, .05, 2.35))
        with w.at((x0_ + x1_) / 2, yF + .10, z1): hh = (x1_ - x0_) / 2; xm = (x0_ + x1_) / 2; e = min(top(x0_ + .16) - z1, top(x1_ - .14) - z1); gablecarve(w, hh - .12, max(e - .02, 1.95), lambda u: top(np.clip(u, -hh + .1, hh - .1) + xm) - z1 - .02); w.box((0, 0, max(e - .14, 1.84)), (2 * hh - .44, .05, .16), m='woodcarve')
        with w.at(xc, yB, z1, 180): o = [(-.4, .4, .8, 1.6)]; boards(w, -(x1_ - xc), xc - x0_, .03, lambda u: top(xc - u) - z1 - .02, o, bw=.25, th=.028); window(w, -.4, .4, .8, 1.6, (120, 130), 'board', 3); girts(w, -(x1_ - xc) + .05, xc - x0_ - .05, (.07, .66, 1.72, 2.4), o)
    rail(w, (-4.68, yT + .08, zT), (1.75, yT + .08, zT), .80, 'turned', 1.7); rail(w, (3.10, yT + .08, zT), (3.80, yT + .08, zT), .80, 'turned', 1.7); rail(w, (-4.68, yT + .08, zT), (-4.68, yF, zT), .80, 'turned', 1.7, ends=(False, True)); rail(w, (3.80, yT + .08, zT), (3.80, yF, zT), .80, 'turned', 1.7, ends=(False, True))
    for s, a, b in ((3, -yW, -yF - .1), (1, yF + .1, yW)):                  # half walls of the verandah with slats above
        with w.side(s, 4.74 if s == 3 else 3.84, 0, z1): a, b = min(a, b), max(a, b); boards(w, a, b, .03, .95, bw=.22); w.box(((a + b) / 2, -.02, .98), (b - a, .10 * k, .06)); rail(w, (a, .02, .95), (b, .02, .95), .55, 'slat', 9.)
    with w.at(2.42, yT - 2.05, 0): stair(w, 1.25, .03, zT, 2.05, (True, True), 'turned'); w.add(rock(3, (4, 3, 1)[w.lod], .5, .05, 'stone', (1.5, .75, .20)).mv(0, -.40, .07)); [finial_(w, s * .625, .10, 1.10, .26) for s in (-1, 1)]
    with w.at(-3.75, yT + .62, zT): jarshelf(w)
    with w.at(-2.75, -1.75, z1): w.box((0, 0, .20), (2.0, 1.25, .05)); w.boxn([(a_ * .9, b_ * .52, .09) for a_ in (-1, 1) for b_ in (-1, 1)], (.09, .09, .18)); w.box((0, 0, .235), (1.85, 1.1, .02), m='weave', t=(1, .9, .8)); tricush(w, -.62, .25, .245, 80); cushion(w, .35, .25, .245, .42, cush(w, 0))
    khantoke(w, 1.4, -1.9, z1); [cushion(w, 1.4 + a_, -1.9 + b_, z1, .42, cush(w, i), i * 20, .08) for i, (a_, b_) in enumerate(((-.68, .05), (.70, -.1), (.05, .66)))]; w.box((1.4, -1.9, z1 + .004), (2.1, 1.9, .008), m='weave', t=(.95, .82, .7), b=0)
    for x in (-3.9, -1.6, 1.0, 2.9): hangpot(w, x, y0 + .30, top(x) - .02, .40, .38)
    lc = st.pick((.95, .9, .78), (.95, .72, .35), (1., .8, .4)); lantern(w, xL, y0 + .28, z1 + 2.18, .15, w.k != 'H', lc, .5); lantern(w, xR, y0 + .28, z1 + 2.18, .15, True, lc, .5); bulb(w, xL, yF + 1.4, top(xL) - .3, 1.3, lit=w.k != 'H'); bulb(w, xR, yF + 1.4, top(xR) - .3, 1.1, lit=w.k != 'H')
    with w.at(-3.2, .4, 0): loom(w)                                          # life under the house
    with w.at(2.7, 2.9, 0): firewood(w, 1.7, 1.0, .45, .06)
    with w.at(-.1, 1.6, 0): w.box((0, 0, .42), (2.0, 1.3, .05)); w.boxn([(a_ * .85, b_ * .5, .2) for a_ in (-1, 1) for b_ in (-1, 1)], (.09, .09, .40)); basket(w, .5, .2, .445, .22, .20); basket(w, -.5, -.1, .445, .26, .16, ('straw', (1.2, 1.1, .8)))
    basket(w, 2.9, -.2, 0, .27, .36); basket(w, 3.3, .3, 0, .22, .28); jar(w, -4.2, -6.75, 0, .30, .55); dipper(w, -4.2, -6.75, .62, 20)
    if w.k != 'H': bulb(w, -1.0, -.2, z1 - .42, .35, lit=True)
    with w.at(3.35, yF + .35, z1): broom(w, (.35, -.2, 1.2), (.2, -.42, .02))
    sandals(w, 2.1, yT - 2.7, .0, 10, 3, .3); pots(w, (-3.6, yT - .35), (1.2, yT - .35), 8, 0, (.42, .75)); pots(w, (-1.9, yT + .32), (1.5, yT + .32), 6, zT, (.32, .5))
    w.hx, w.hy = 4.9, 5.2; growhouse(w, 40); growth(w, np.c_[xv + g.normal(size=14) * .15, y0 + (y1 - y0) * g.random(14), np.full(14, zv - .1)], (.4, 1.8)); debris(w, 4.4, yT - .8, 14, 1.4); return fin(w, lean=(-.018, .012), sag=.30, H=8.5, col=(5.0, yF - .4, 5.2, 1.7))
@asset('TaiLueHouse', 'Lanna Houses', 'เรือนไทลื้อ')
def mktailue(st):
    """Tai Lue house: one great hipped-gable roof reaching low over the walls, stair going up under the eave"""
    w = W(st, 42, t=(1., .97, .93)); g = w.g; k = w.th; z1 = 1.95; ex, ey = 5.0, 5.4; ze = z1 + .52; xb = 1.75; zb = ze + st.pick(3.15, 2.95, 3.45); zr = zb + st.pick(1.95, 1.8, 2.3); un = hipgable(w, ex, ey, zr, zb, ze, xb, 2.55, 3.1, 'tile', .30, 23, ck=shing(w)); top = lambda x, y: un(x, y) - .03; hx, hy = 3.55, 3.95; w.top, w.hx, w.hy, w.z1, w.yf = top, 3.7, 4.0, z1, -2.0
    xs = np.linspace(-hx + .1, hx - .1, 5); ys = np.linspace(-hy + .1, hy - .1, 5)
    for i, x in enumerate(xs):
        for j, y in enumerate(ys): inner = i in (1, 3) and j in (1, 2, 3); post(w, x, y, 0, min(top(x, y), z1 + 3.0) if (inner or i in (0, 4) or j in (0, 4)) else z1 - .2, .22 if inner else .19, True)
        w.beam((x, -hy, z1 - .42), (x, hy, z1 - .42), .10 * k, .17 * k)
    for y in ys: w.beam((-hx - .2, y, z1 - .24 * k), (hx + .2, y, z1 - .24 * k), .10 * k, .20 * k)
    ya = -2.55; deck(w, -hx, hx, ya, hy, z1, .18, .030, 'x', .55, None); deck(w, -hx, .75, -hy, ya - .01, z1, .18, .030, 'x', .55, None); deck(w, 2.45, hx, -hy, ya - .01, z1, .18, .030, 'x', .55, None)
    for i in (1, 3): zt = min(z1 + 2.95, top(xs[i], 0) - .1); w.beam((xs[i], ys[1] - .3, zt), (xs[i], ys[3] + .3, zt), .12 * k, .20 * k)
    for j in (1, 2, 3): zt = min(z1 + 2.80, top(xs[1], ys[j]) - .1); w.beam((xs[1] - .3, ys[j], zt), (xs[3] + .3, ys[j], zt), .12 * k, .20 * k); w.beam((0, ys[j], zt), (0, ys[j], top(0, ys[j]) - .2), .12 * k, .12 * k, up=(0, 1, 0))
    with w.at(1.6, ya - 2.55, 0): stair(w, 1.45, .03, z1, 2.52, (True, True), 'mid'); w.add(rock(3, (4, 3, 1)[w.lod], .5, .05, 'stone', (1.6, .75, .20)).mv(0, -.42, .07))
    for s in (1, 3):                                                           # low side walls under the eaves
        with w.side(s, hx, hy, z1): W_ = top(hx, 0) - z1; o = [(a, a + .7, .42, .95) for a in (-2.2, .6, 2.4)]; boards(w, -hy, hy, .03, W_ - .02, o, bw=.22); girts(w, -hy, hy, (.07, W_ - .08)); [(frame_(w, *q), warm(w, *q)) for q in o]
    with w.side(2, hx, hy, z1): W_ = top(0, hy) - z1; o = [(-.5, .5, .42, .95)]; boards(w, -hx, hx, .03, W_ - .02, o, bw=.22); frame_(w, *o[0]); warm(w, *o[0]); girts(w, -hx, hx, (.07, W_ - .08))
    with w.at(0, -.85, z1): tp = lambda x: min(top(x, -.85), z1 + 2.9) - z1 - .02; o = [(a, b, 0, 1.85) for a, b in ((-2.0, -1.0), (1.0, 2.0))]; boards(w, -hx + .05, hx - .05, .03, tp, o, bw=.23); [door(w, a, b, 0, 1.85, (92, 92), 'panel') for a, b, *_ in o]; [hamyon(w, (a + b) / 2, -.05, 1.92, 1.35, .36) for a, b, *_ in o]; girts(w, -hx + .1, hx - .1, (.07,), o); girts(w, -hx + .9, hx - .9, (2.44,))
    rail(w, (-hx + .08, -hy + .08, z1), (.70, -hy + .08, z1), .50, 'slat', 1.6); rail(w, (.70, -hy + .08, z1), (.70, ya, z1), .62, 'slat', 1.6, ends=(False, True)); rail(w, (2.50, -hy + .08, z1), (2.50, ya, z1), .62, 'slat', 1.6); rail(w, (2.50, -hy + .08, z1), (hx - .08, -hy + .08, z1), .50, 'slat', 1.6, ends=(False, True))
    with w.at(-1.6, -2.45, z1): w.box((0, 0, .007), (2.4, 1.7, .018), m='weave', t=(.95, .82, .7), b=0); khantoke(w, 0, 0, .008); [cushion(w, a, b, .008, .42, cush(w, i), i * 25, .08) for i, (a, b) in enumerate(((-.75, 0), (.75, .1), (0, .62)))]; tricush(w, 1.05, .75, .008, 20)
    with w.at(3.0, -1.35, z1, 90): jarshelf(w, False)
    lc = st.pick((.95, .9, .78), (.95, .72, .35), (1., .8, .4)); lantern(w, .2, -3.35, top(.2, -3.35) - .05, .13, w.k != 'H', lc); lantern(w, 2.9, -3.35, top(2.9, -3.35) - .05, .13, True, lc)
    if w.k != 'H': bulb(w, -.4, -2.1, z1 + 2.6, .55, lit=True)
    with w.at(-1.9, 1.4, 0, 90): loom(w)
    with w.at(2.2, 2.6, 0): firewood(w, 1.8, 1.05, .45, .06)
    basket(w, .4, .6, 0, .28, .38); basket(w, .9, 1.0, 0, .22, .28, ('straw', (1.2, 1.1, .8))); basket(w, .1, 1.2, 0, .30, .14); jar(w, 2.75, -4.7, 0, .28, .52); dipper(w, 2.75, -4.7, .58, 30); pots(w, (-4.2, -5.0), (.2, -5.0), 7, 0, (.45, .75)); sandals(w, 1.3, -5.6, 0, 0, 3, .32)
    if st.k == 'H': m = 46; a = g.random(m); e = g.integers(0, 4, m); C = np.array([((q * 2 - 1) * ex, -ey, ze) if i == 0 else (ex, (q * 2 - 1) * ey, ze) if i == 1 else ((q * 2 - 1) * ex, ey, ze) if i == 2 else (-ex, (q * 2 - 1) * ey, ze) for q, i in zip(a, e)]); growth(w, C - [0, 0, .1], (.3, 1.7)); moss(w, np.c_[C[:, :2] * 1.0, 0 * a], .3); debris(w, -3.6, -5.6, 12, 1.4)
    return fin(w, lean=(.012, -.014), sag=.34, H=7.5, col=(-4.8, -5.0, 5.0, 1.35))
@asset('RiceBarn', 'Lanna Houses', 'หลองข้าว')
def mkbarn(st):
    """Lanna rice barn: eight heavy posts, a chest of leaning boards with an open gallery round it, broad shingle roof with carved gables"""
    w = W(st, 43, t=(1.02, .98, .92)); g = w.g; k = w.th; z1 = 1.75; hx, hy = 1.95, 2.95; gal = .75; zr = z1 + st.pick(4.15, 4.0, 4.8); ov = 1.05; pz = st.pick(.98, .94, 1.17); y0, y1 = -hy - gal - .55, hy + gal + .55; xo = hx + ov; un = gableroof(w, xo, xo, zr, zr - xo * pz, zr - xo * pz, y0, y1, 'tile', .10, .85, .42, .24, 31, ck=shing(w), fin_=False); top = lambda x, y=0: un(x); w.top, w.hx, w.hy, w.z1, w.yf = top, hx + .6, hy + gal, z1, -hy
    [kalae(w, 0, y, zr + .05, .95, 45, f) for y, f in ((y0 - .05, -1), (y1 + .05, 1))]; ys = np.linspace(-hy, hy, 4)
    for x in (-hx, hx):
        for y in ys: post(w, x + np.sign(x) * .10, y, 0, top(hx) - .06, .30, True)
        w.beam((x, y0 + .25, top(hx) - .08), (x, y1 - .25, top(hx) - .08), .15 * k, .21 * k)
    for y in ys: w.beam((-hx - .72, y, z1 - .26), (hx + .72, y, z1 - .26), .15 * k, .24 * k); zt = top(hx) - .05; w.beam((-hx - .25, y, zt), (hx + .25, y, zt), .13 * k, .20 * k); w.box((0, y, (zt + top(0)) / 2 - .1), (.13 * k, .13 * k, top(0) - zt - .2))
    deck(w, -hx - .62, hx + .62, -hy - gal, hy + gal, z1, .20, .036, 'y', .6, None, jh=.12); lean = 6.; h = top(hx) - z1 - .16
    for s in (1, 3):
        with w.side(s, hx - .30, hy, z1, lean): boards(w, -hy + .1, hy - .1, .02, h - .02, bw=.27, th=.034); girts(w, -hy + .08, hy - .08, (.08, h * .5, h - .12), y=-.03, d=.12, th=.06); [w.box((x, -.055, h / 2), (.09 * k, .05 * k, h)) for x in np.linspace(-hy + .15, hy - .15, 5)]
    for f, y in ((0, -hy + .1), (180, hy - .1)):
        with w.at(0, y, z1, f):
            a = hx - .28; o = [(-.45, .45, .35, 1.45)] if f == 0 else []; boards(w, -a, a, .02, h, o, bw=.27, th=.034); girts(w, -a, a, (.08, h * .5, h - .05), o, y=-.03, d=.12, th=.06)
            if f == 0: frame_(w, -.45, .45, .35, 1.45, .12, .09); w.boxn([(0, .05, .35 + .155 * i + .08) for i in range(6 if w.k == 'N' else 4)], (.96, .035, .15), t=(1.1, 1.05, 1.)); w.box((0, .5, .9), (1.2, .02, 1.3), t=(.12, .11, .10), b=0) if w.k != 'S' else None       # loose door boards
    for f, y in ((0, -hy - gal + .18), (180, hy + gal - .18)):
        with w.at(0, y, z1, f): gablecarve(w, hx + .05, h + .12, lambda u: top(u) - z1 - .02); w.box((0, 0, h - .06), (2 * hx + .1, .05, .20), m='woodcarve'); [w.beam((s * hx, 0, h - .05), (s * hx, .85, h - .05), .10 * k, .12 * k) for s in (-1, 1)]; [w.beam((s * (hx - .75), .0, h - .02), (s * hx, .04, h - .72), .08 * k, .10 * k) for s in (-1, 1)]; [w.box((s * hx, 0, h / 2), (.12 * k, .12 * k, h)) for s in (-1, 1)]
    for s in (-1, 1): rail(w, (s * (hx + .55), -hy - gal + .07, z1), (s * (hx + .55), hy + gal - .07, z1), .55, 'slat', 1.9)
    rail(w, (-hx - .55, -hy - gal + .07, z1), (-.55, -hy - gal + .07, z1), .55, 'slat', 1.6); rail(w, (.55, -hy - gal + .07, z1), (hx + .55, -hy - gal + .07, z1), .55, 'slat', 1.6); rail(w, (-hx - .55, hy + gal - .07, z1), (hx + .55, hy + gal - .07, z1), .55, 'slat', 1.6)
    with w.at(0, -hy - gal - .85, 0): a = math.degrees(math.atan2(.88, z1 + .25)); [w.beam((s * .24, 0, 0), (s * .24, .88, z1 + .25), .06 * k, .08 * k) for s in (-1, 1)]; w.boxn([(0, .88 * i / 7 * (z1 / (z1 + .25)), i * z1 / 7) for i in range(1, 7)], (.52, .05 * k, .05 * k), rotm('x', -a))      # ladder
    for i, (x, y, r) in enumerate(((-.9, -1.6, .34), (-.3, -1.9, .26), (-1.1, -.8, .30), (.9, 1.4, .32))): basket(w, x, y, 0, r, r * 1.1, ('straw', (1.35, 1.2, .75)) if i != 2 else None, flare=1.4)
    w.add(lathe([(.23, 0), (.26, .05), (.22, .16), (.20, .26), (.28, .46), (.30, .55), (.26, .55), (.20, .42), (.001, .36)], (20, 12, 8)[w.lod], 'oldwood', cap=False).mv(.75, -1.5, 0)); w.add(pole((.70, -1.5, .42), (1.05, -1.75, 1.35), .035 * k, 9, 0, w.lod, 'oldwood').tint((1.3, 1.2, 1.05)))        # mortar and pestle
    with w.at(.4, 1.2, 0): w.beam((-1.2, 0, .55), (.5, 0, .28), .07, .09); w.beam((.5, 0, .28), (.75, 0, 1.0), .05, .07); w.beam((.42, 0, .30), (.95, 0, .05), .08, .10); w.box((1.02, 0, .08), (.28, .12, .04), rotm('y', 25), m='steel')                       # wooden plough
    lantern(w, .9, -hy - gal + .1, z1 + h - .1, .12, True, st.pick((.95, .9, .78), (.95, .72, .35), (1., .8, .4))); pots(w, (-2.2, -4.6), (-1.0, -4.6), 2, 0, (.5, .7)); w.hx, w.hy = hx + .6, hy + .6; growhouse(w, 26); debris(w, 2.1, -4.2, 9, 1.1); return fin(w, lean=(.02, -.012), sag=.24, H=6.5, col=(2.9, -4.4, 4.8, 1.25))
@asset('TeakHouse_City', 'Lanna Houses', 'บ้านไม้สักสองชั้นในเมืองเก่า')
def mkcity(st):
    """old-town house about 1930: plastered ground floor, teak upper floor with louvred shutters, fretwork vents and a long balcony, hipped cement-tile roof"""
    w = W(st, 44, t=(1.08, 1.02, .96)); g = w.g; k = w.th; z1, h = 2.95, 2.75; hx, hy = 4.3, 3.7; bal = 1.55; ze = z1 + h - .12; zr = ze + st.pick(2.35, 2.3, 3.0); wl = np.array(st.pick((.98, .95, .86), (.52, .50, .44), (.98, .90, .80))); pa = np.array(st.pick((.50, .68, .60), (.30, .35, .30), tuple(TEAL))); vs = dict(m='paint', t=pa / w.t0)
    with w.at(rz=90): un = hipgable(w, hy + .85, hx + .85, zr, zr - .62, ze, .72, hx - 2.75, hx - 2.35, 'tile', .10, 33, ck=dict(size=(.25, .25, .015), shape='dia'))
    top = lambda x, y: un(y, x) - .02; y0 = -hy + bal; w.top, w.hx, w.hy, w.z1, w.yf = top, hx, hy, z1, y0
    w.box((0, 0, .11), (2 * hx + .5, 2 * hy + .3, .22), m='concrete', t=(.86, .84, .8), b=.03); w.box((0, y0 + (hy - y0) / 2, .24), (2 * hx, hy - y0, .04), m='concrete', b=.01)
    def mwall(x0, x1, h0, ops):                                              # plastered wall with openings
        E = np.unique(np.r_[x0, x1, [q for o in ops for q in o[:2]]])
        for a, b in zip(E[:-1], E[1:]):
            o = [q for q in ops if q[0] <= (a + b) / 2 <= q[1]]
            for za, zb in (((0, h0),) if not o else ((0, o[0][2]), (o[0][3], h0))):
                if zb - za > .02: w.box(((a + b) / 2, .09, (za + zb) / 2), (b - a, .18, zb - za), m='plaster', t=wl / w.t0, b=0, j=0)
        w.box(((x0 + x1) / 2, -.012, .16), (x1 - x0, .03, .32), m='plaster', t=wl * .82 / w.t0, b=.006, j=0) if not any(o[2] < .1 for o in ops) else None
    H0 = z1 - .42; D1 = [(-3.55, -1.85, 0, 2.15), (-.85, .85, 0, 2.15), (1.85, 3.55, 0, 2.15)]; pk = dict(m='paint', t=vs['t'])
    with w.at(0, y0, .26): mwall(-hx, hx, H0, D1); [door(w, a, b, 0, 2.15, st.pick((100, 95), (70, 100), (95, 95)), 'panel', **pk) for a, b, *_ in D1]; [w.box(((a + b) / 2, -.03, 2.36), (b - a + .3, .10, .16), m='plaster', t=wl * 1.05 / w.t0) for a, b, *_ in D1]
    for s in (1, 3):
        with w.side(s, hx, hy, .26): a, b = (y0, hy) if s == 1 else (-hy, -y0); O = [(a + .8, a + 1.9, .85, 1.95), (b - 1.9, b - .8, .85, 1.95)]; mwall(a, b, H0, O); [window(w, *o, (150, 145), 'louver', 4, **pk) for o in O]
    with w.side(2, hx, hy, .26): O = [(-3.2, -2.1, .85, 1.95), (-.5, .5, 0, 2.05), (2.1, 3.2, .85, 1.95)]; mwall(-hx, hx, H0, O); [window(w, *o, (150, 145), 'louver', 4, **pk) for o in (O[0], O[2])]; door(w, -.5, .5, 0, 2.05, (90, 90), 'panel', **pk)
    yp = -hy + .17; zl = top(0, yp) - .05
    for x in np.linspace(-hx + .15, hx - .15, 5): w.add(loft([(.20, 0), (.20, .10), (.15, .16), (.15, 2.35), (.20, 2.42), (.20, 2.52)], 'square', b=.02, m='plaster', r=0).tint(wl).mv(x, yp, .20)); w.box((x, yp, (z1 + zl + .05) / 2), (.13 * k, .13 * k, zl + .05 - z1))
    deck(w, -hx, hx, -hy, hy, z1, .15, .030, 'x', .5, None); [w.beam((-hx - .05, y, z1 - .24), (hx + .05, y, z1 - .24), .11 * k, .20 * k) for y in (yp, y0 + .08, .9, hy - .1)]; w.box((0, -hy - .015, z1 - .10), (2 * hx + .1, .035, .24), **vs); wz = (.75, 2.0); vz = (2.12, 2.45)
    def upper(a, b, ops, zt, drs=(), clip=None, ze_=None):
        vents = [(p_ + .06, q_ - .06, *vz) for p_, q_, *_ in ops + list(drs)]; lap(w, a, b, .03, zt, ops + list(drs) + vents, ex=.15, clip=clip); [window(w, *o, (155, 150), 'louver', 0, **pk) for o in ops]; [door(w, o[0], o[1], 0, o[3], (95, 95), 'panel', **pk) for o in drs]
        for p_, q_, r_, s_ in vents:                                          # fretwork over the openings
            frame_(w, p_, q_, r_, s_, .07, .05); n = max(2, round((q_ - p_) / .16))
            if w.lod < 2: x = p_ + (np.arange(n) + .5) / n * (q_ - p_); w.boxn(np.r_[np.c_[x, 0 * x + .02, 0 * x + (r_ + s_) / 2], np.c_[x, 0 * x + .02, 0 * x + (r_ + s_) / 2]], ((s_ - r_) * 1.30, .018, .030 * k), np.concatenate([np.repeat(rotm('y', 52)[None], n, 0), np.repeat(rotm('y', -52)[None], n, 0)]), **vs)
        for x in (a + .04, b - .04): w.box((x, -.01, (ze_ or zt) / 2), (.10 * k, .06 * k, ze_ or zt), **vs)
    xq = np.linspace(0, hx, 80); hq = np.array([top(x, y0) for x in xq]) - z1 - .05; xm = lambda z: float(xq[hq >= z].max()) if (hq >= z).any() else .1        # the hips cut the top corners of the front wall
    with w.at(0, y0, z1): upper(-hx, hx, [(-3.7, -2.6, *wz), (2.6, 3.7, *wz)], top(0, y0) - z1 - .03, [(-1.7, -.5, 0, 2.0), (.5, 1.7, 0, 2.0)], lambda z: (-xm(z + .14), xm(z + .14)), hq[-1] - .03)
    for s in (1, 3):
        with w.side(s, hx, hy, z1): a, b = (y0, hy) if s == 1 else (-hy, -y0); upper(a, b, [(a + .8, a + 1.9, *wz), (b - 1.9, b - .8, *wz)], top(hx, 0) - z1 - .03)
    with w.side(2, hx, hy, z1): upper(-hx, hx, [(-3.4, -2.3, *wz), (-.55, .55, *wz), (2.3, 3.4, *wz)], top(0, hy) - z1 - .03)
    rail(w, (-hx + .10, -hy + .12, z1), (hx - .10, -hy + .12, z1), .92, 'cut', 2.0, **pk); [rail(w, (s * (hx - .10), -hy + .12, z1), (s * (hx - .10), y0, z1), .92, 'cut', 2., ends=(False, True), **pk) for s in (-1, 1)]
    X = np.linspace(-hx + .15, hx - .15, 5); br = np.array([(0, 0), (.50, 0), (.44, -.07), (.28, -.10), (.16, -.20), (.10, -.36), (.07, -.48), (0, -.50)])                             # fretted brackets between the balcony posts
    for a, b in zip(X[:-1], X[1:]): w.box(((a + b) / 2, yp, zl - .05), (b - a, .06 * k, .12), **vs); [w.add(prism(br if q > 0 else (br * [-1, 1])[::-1], .035, .004, 'paint').tint(pa).mv(e, yp, zl - .11)) for q, e in ((1, a + .06), (-1, b - .06))]
    if st.k != 'H':
        with w.at(0, -hy - .05, z1 - .10): sign(w, 'บ้านไม้', 1.5, .34)
    lc = st.pick((.95, .9, .78), (.95, .72, .35), (1., .8, .4)); [lantern(w, x, -hy + .75, z1 - .36, .15, (x == 0) if w.k == 'H' else True, lc) for x in (-2.7, 0, 2.7)]
    if w.k != 'H': [bulb(w, x, -hy + .8, top(x, -hy + .8) - .05, .35, lit=True) for x in (-2., 2.)]
    w.box((0, -hy - .36, .07), (2.6, .42, .14), m='concrete', t=(.86, .84, .8), b=.02)
    for x in (-2.7, 2.7):
        with w.at(x, y0 - .30, .24): bench(w, 1.5, back=True)
    pots(w, (-hx + .2, -hy - .45), (-1.5, -hy - .45), 5, 0, (.5, .95)); pots(w, (1.5, -hy - .45), (hx - .2, -hy - .45), 5, 0, (.5, .95)); pots(w, (-3.9, -hy + .42), (-2.2, -hy + .42), 3, z1, (.35, .55)); pipe(w, [(hx + .04, hy - .3, .1), (hx + .04, hy - .3, z1 + 2.2)], c=(.8, .82, .8)); growhouse(w, 34); debris(w, -4.8, -4.4, 10, 1.2); return fin(w, lean=(-.010, .008), sag=.24, H=8, col=(-5.1, -4.5, 5.6, 1.45))
def litter(w, C, s=.10):
    """fallen leaves lying flat"""
    C = np.asarray(C, float).reshape(-1, 3); n = len(C)
    if not n or w.lod == 2: return
    g = w.g; pal = np.array([(1.35, .95, .45), (1.2, .70, .38), (1.0, .80, .50), (.85, .95, .5)]) * w.st.pick(1, .55, 1.15); q = leafp(1, .55, .35, .25, 1, two=False); w.add(arr(q, rots('z', g.random(n) * 360) @ rots('x', g.normal(size=n) * 12), C, np.repeat((s * (.6 + .8 * g.random(n)))[:, None], 3, 1) * w.st.pick(1, 1, 1.5), pal[g.integers(0, 4, n)]))
LAMP = lambda w: w.st.pick((.95, .9, .78), (.95, .72, .35), (1., .8, .4))
@asset('WoodShop_OldTown', 'Lanna Houses', 'ร้านไม้แกะสลักเมืองเก่า')
def mkwoodshop(st):
    """old-town wooden shop: folding doors stand open, carved panels and bowls on show, awning over the footpath, loft with a small balcony window"""
    w = W(st, 45, t=(1.04, 1., .95)); g = w.g; k = w.th; hx, hy = 2.75, 3.6; H = 4.35; f0 = .22; zr = H + st.pick(1.75, 1.7, 2.3); ov = .6; p = (zr - H) / hx; un = gableroof(w, hx + ov, hx + ov, zr, H - ov * p, H - ov * p, -hy - .55, hy + .5, 'tile', .03, .85, .42, .20, 41); top = lambda x, y=0: un(x) - .02; w.top, w.hx, w.hy, w.z1, w.yf = top, hx, hy, 2.8, -hy
    w.box((0, 0, f0 / 2), (2 * hx + .1, 2 * hy + .1, f0), m='concrete', t=(.84, .82, .78), b=.02); w.box((0, -hy - .38, .06), (2 * hx, .60, .12), m='concrete', t=(.8, .78, .74), b=.02)
    ys = np.linspace(-hy + .08, hy - .08, 4)
    for x in (-hx + .08, hx - .08):
        for y in ys: post(w, x, y, f0 - .02, top(hx) - .03, .16, False, False)
        w.beam((x, -hy - .4, top(hx) - .06), (x, hy + .35, top(hx) - .06), .10 * k, .15 * k)
    for y in ys: w.beam((-hx, y, 2.72), (hx, y, 2.72), .10 * k, .18 * k)
    deck(w, -hx + .1, hx - .1, -hy + .1, hy - .1, 2.90, .18, .028, 'x', .6, None)
    with w.at(0, -hy, 0):                                                      # shop front
        w.box((0, 0, 2.62), (2 * hx, .12 * k, .24)); w.boxn([(s * (hx - .10), -.01, 1.4) for s in (-1, 1)], (.18 * k, .13 * k, 2.4)); n = 4                      # folded leaves at both sides
        for s in (-1, 1):
            for i in range(n):
                with w.at(s * (hx - .24 - .070 * i), -.02, f0 + .02, 90 + (12 if i % 2 else -12) * s): leafd(w, .56, 2.24, 'panel', 1, (1.05, 1., .95), None)
        zt = lambda x: top(x) - .02; o = [(-.75, .75, 3.15, 4.15)]; boards(w, -hx + .05, hx - .05, 2.76, zt, o, bw=.17); window(w, *o[0], (150, 155), 'louver', 4); rail(w, (-1.0, -.42, 2.98), (1.0, -.42, 2.98), .62, 'turned', 2.); w.box((0, -.22, 2.96), (2.1, .50, .05)); [w.beam((s * .85, -.02, 2.55), (s * .85, -.42, 2.92), .06 * k, .07 * k) for s in (-1, 1)]; [rail(w, (s * 1.0, -.42, 2.98), (s * 1.0, -.02, 2.98), .62, 'turned', 2., ends=(False, False)) for s in (-1, 1)]; pots(w, (-.8, -.27), (.8, -.27), 4, 2.985, (.28, .4))
        leanto(w, -hx - .05, hx + .05, 2.62, 2.18, 1.25, 'zinc', True, zp=.0, bars=2.6)
        with w.at(0, -1.30, 2.30): sign(w, 'งานไม้แกะสลัก', 2.5, .42)
        with w.at(hx - .30, -.80, 1.96): sign(w, 'ไม้สัก', .62, .26); w.add(strands([[(s * .22, 0, .13), (s * .22, 0, .32)] for s in (-1, 1)], .004, 'steel', 4))
    for s in (1, 3):
        with w.side(s, hx, hy, 0): o = [(-1.4, -.5, 1.0, 1.95), (1.2, 2.1, 1.0, 1.95), (-.3, .5, 3.2, 4.0)]; lap(w, -hy, hy, f0, top(hx) - .03, o, ex=.17); [window(w, *q, (150, 145), 'board', 4) for q in o]
    with w.side(2, hx, hy, 0): o = [(-.5, .5, f0, 2.2), (1.2, 2.0, 1.1, 1.95)]; boards(w, -hx, hx, f0, zt, o, bw=.2); door(w, *o[0], (85, 90), 'board'); window(w, *o[1], (130, 140), 'board', 4)
    def carving(x, y, z, W_, H_, rx=0):
        with w.at(x, y, z, 0, rx): w.box((0, 0, 0), (W_, .030, H_), m='woodcarve', t=(1.2, 1.1, 1.0), j=.12); w.boxn([(0, -.008, q * H_ / 2) for q in (-1, 1)], (W_ + .06, .05, .05 * k), t=(1.2, 1.1, 1.)); w.boxn([(q * W_ / 2, -.008, 0) for q in (-1, 1)], (.05 * k, .05, H_ + .05), t=(1.2, 1.1, 1.))
    for i, (x, y, z, a, b) in enumerate(((-1.75, 1.2, 1.5, .9, 1.7), (-.55, 1.2, 1.55, .8, 1.3), (.5, 1.2, 1.45, .8, 1.5), (1.65, 1.2, 1.55, .9, 1.2))): carving(x, y, z, a, b, -4)
    carving(-1.62, -hy - .78, .74, .62, 1.05, -14); carving(1.75, -hy - .72, .62, .72, .80, -14)
    with w.at(-1.45, -1.9, f0): table(w, 1.7, .75, .74); [w.add(lathe([(r * .35, 0), (r * .8, .04), (r, .10), (r * .97, .11), (r * .7, .05), (.001, .03)], (18, 10, 7)[w.lod], 'oldwood', cap=False).tint((1.5, 1.35, 1.1)).mv(x, y, .74 + z)) for x, y, z, r in ((-.55, .1, 0, .19), (-.10, -.12, 0, .15), (-.10, -.12, .055, .14), (.32, .12, 0, .17), (.64, -.12, 0, .13))]
    with w.at(1.45, -1.8, f0): table(w, 1.5, .7, .74); [finial_(w, x, .1, .74, h) for x, h in ((-.5, .5), (-.25, .42), (0, .55), (.25, .38))]; jar(w, .52, .0, .74, .11, .20)
    with w.at(.1, -.5, f0): stool(w, 0, 0, 0, .18, .40); w.box((.55, 0, .28), (.55, .42, .50)); w.box((.55, 0, .56), (.5, .34, .045), m='woodcarve', t=(1.3, 1.2, 1.05)); w.add(pole((.42, -.1, .60), (.62, .05, .61), .011, 6, 0, w.lod, 'steel')); m = 26; litter(w, np.c_[g.normal(size=(m, 2)) * .35 + [.3, -.1], np.full(m, .006)], .05)
    bulb(w, -1.2, -1.6, 2.6, .55, lit=True); 
    if w.k != 'H': bulb(w, 1.3, -1.6, 2.6, .55, lit=True)
    lantern(w, -hx + .35, -hy - .85, 2.2, .14, w.k != 'H', LAMP(w)); lantern(w, hx - 1.05, -hy - .85, 2.2, .14, w.k != 'H', LAMP(w)); pots(w, (-.9, -hy - 1.0), (-.4, -hy - 1.0), 1, 0, (.7, .8)); pots(w, (.9, -hy - 1.0), (1.2, -hy - 1.0), 1, 0, (.5, .6)); w.hx, w.hy = hx, hy; growhouse(w, 26); debris(w, -2.2, -5.1, 7, .8); return fin(w, lean=(.02, .012), sag=.2, H=6, col=(3.4, -4.6, 3.8, .85))
@asset('SalaRest', 'Lanna Houses', 'ศาลาริมทาง')
def mksala(st):
    """roadside rest pavilion: raised floor, benches on three sides, tiled hipped-gable roof, drinking water for travellers"""
    w = W(st, 46, t=(1.08, 1.02, .96)); g = w.g; k = w.th; hx, hy, z1 = 1.95, 1.45, .42; h = 2.15; ze = z1 + h - .22; zr = ze + st.pick(1.85, 1.75, 2.3)
    with w.at(rz=90): un = hipgable(w, hy + .78, hx + .78, zr, zr - .85, ze, .72, hx - .62, hx - .32, 'tile', .14, 51)
    top = lambda x, y: un(y, x) - .02; w.box((0, 0, z1 / 2 - .05), (2 * hx + .5, 2 * hy + .5, z1 - .1), m='brick', t=(.9, .86, .82), b=.02); w.box((0, 0, z1 - .05), (2 * hx + .62, 2 * hy + .62, .10), m='concrete', t=(.86, .84, .8), b=.02); w.box((0, -hy - .52, .11), (1.5, .42, .22), m='brick', b=.02)
    for x in (-hx + .1, 0, hx - .1):
        for y in (-hy + .1, hy - .1):
            if x or y > 0: tcol(w, x, y, z1, top(x, y) - z1 - .02, .085, 'concrete')
    for y in (-hy + .1, hy - .1): w.beam((-hx, y, top(0, y) - .09), (hx, y, top(0, y) - .09), .10 * k, .15 * k)
    for x in (-hx + .1, hx - .1): w.beam((x, -hy, top(x, 0) - .09), (x, hy, top(x, 0) - .09), .10 * k, .15 * k)
    for a, b in (((-hx + .1, hy - .18), (hx - .1, hy - .18)), ((-hx + .18, -hy + .1), (-hx + .18, hy - .1)), ((hx - .18, -hy + .1), (hx - .18, hy - .1))):
        a, b = np.array(a), np.array(b); c = (a + b) / 2; L = np.linalg.norm(b - a); r = 0 if abs(b[1] - a[1]) < .1 else 90 if a[0] < 0 else -90
        with w.at(c[0], c[1], z1, r): w.boxn([(0, y, .43) for y in (-.27, -.15, -.03)], (L, .112, .04 * k)); w.boxn([(x, -.15, .21) for x in np.linspace(-L / 2 + .25, L / 2 - .25, 3)], (.06 * k, .30, .42)); w.box((0, .09, .80), (L, .035 * k, .10 * k), rotm('x', -10)); w.boxn([(x, .05, .62) for x in np.linspace(-L / 2 + .25, L / 2 - .25, 4)], (.05 * k, .035, .42), rotm('x', -10))
    for x in (-hx + .1, hx - .1):
        for s in (-1, 1): w.beam((x, s * (hy - .16), top(x, hy) - .62), (x, s * (hy - .62), top(x, hy) - .10), .06 * k, .07 * k)
    with w.at(hx + .62, -.2, 0, -90): bench(w, .7, .55, .34); jar(w, 0, 0, .55, .15, .30); dipper(w, .0, .0, .87, 60); cup(w, .26, 0, .55, st.pick((.7, .8, .9), (.5, .55, .5), (1, .6, .5)), 1.2)
    with w.at(0, -hy + .06, top(0, -hy) - .34): sign(w, 'ยินดีต้อนรับ', 1.3, .28)
    lantern(w, 0, 0, top(0, 0) - .7, .14, True, LAMP(w)); w.add(strands([[(0, 0, top(0, 0) - .1), (0, 0, top(0, 0) - .72)]], .005, 'steel', 4)); pots(w, (-hx - .1, -hy - .55), (-.95, -hy - .55), 2, 0, (.5, .8)); pots(w, (.95, -hy - .55), (hx + .1, -hy - .55), 2, 0, (.5, .8))
    with w.at(-hx + .55, -.4, z1): broom(w, (-.42, .0, 1.25), (-.15, -.1, .02))
    a = g.random(18); growth(w, np.c_[(a - .5) * 2 * (hx + .7), g.choice([-1, 1], 18) * (hy + .7), np.full(18, ze - .05)], (.2, 1.1)); debris(w, 1.9, -2.4, 5, .6); return fin(w, lean=(.02, .01), sag=.14, H=4.3, col=(-2.7, -2.2, 2.6, .75))
@asset('WellSala', 'Lanna Houses', 'ศาลาบ่อน้ำ')
def mkwell(st):
    """village well: brick ring with a stone lip under a small tiled roof, windlass, rope and bucket, wet paving"""
    w = W(st, 47, t=(1.06, 1.01, .95)); g = w.g; k = w.th; r = .62; h = .78; n = (40, 20, 10)[w.lod]; hx = 1.12; zr = st.pick(3.35, 3.3, 3.75); p = st.pick(.80, .78, 1.0); xo = hx + .62; un = gableroof(w, xo, xo, zr, zr - xo * p, zr - xo * p, -1.55, 1.55, 'tile', .06, .8, .42, .15, 61); top = lambda x: un(x) - .02
    w.box((0, 0, .06), (3.5, 3.5, .12), m='concrete', t=(.8, .78, .73), b=.03); w.box((0, 0, .15), (2.7, 2.7, .08), m='brick', t=(.85, .82, .8), b=.02); w.add(lathe([(r - .02, .06), (r - .02, h), (r + .17, h), (r + .17, .15)][::-1] if False else [(r + .17, .15), (r + .15, h - .05), (r - .0, h - .05), (r - .0, .05)], n, 'brick', cap=False)); m = st.pick(12, 11, 8); a = np.arange(m) * 360 / m; b = np.radians(a); rm = r + .085; w.boxn(np.c_[np.cos(b) * rm, np.sin(b) * rm, np.full(m, h)], (.24, 2 * np.pi * rm / m - .01, .11), rots('z', a), m='stone', b=.018 * st.bev, j=.12)
    d = np.linspace(0, 2 * np.pi, 25)[:-1]; w.add(ngon(np.c_[np.cos(d) * r, np.sin(d) * r, np.full(24, .24)], 'water').tint((.6, .65, .65)))
    for x in (-hx, hx):
        for y in (-1.02, 1.02): post(w, x, y, .11, top(hx) - .03, .13, st.k == 'S', True)
        w.beam((x, -1.45, top(hx) - .05), (x, 1.45, top(hx) - .05), .09 * k, .13 * k); w.box((x * .86, 0, .95), (.11 * k, .13 * k, 1.75)); [w.beam((x * .86, s * .42, .20), (x * .86, s * .05, .95), .06 * k, .06 * k) for s in (-1, 1)]
    for y in (-1.02, 1.02): w.beam((-hx - .2, y, top(hx) - .06), (hx + .2, y, top(hx) - .06), .09 * k, .13 * k); w.box((0, y, (top(0) + top(hx)) / 2 - .06), (.08 * k, .08 * k, top(0) - top(hx) - .1))
    zw = 1.66; w.add(pole((-hx - .02, 0, zw), (hx + .02, 0, zw), .062 * k, 12, 0, w.lod, 'oldwood')); w.add(tube([(hx + .02, 0, zw), (hx + .16, 0, zw), (hx + .17, 0, zw - .26), (hx + .36, 0, zw - .26)], .016 * k, 8, 'steel')); q = np.linspace(0, 1, 60 if not w.lod else 14); w.add(tube(np.c_[-.20 + .38 * q, .074 * k * np.cos(q * 45), zw + .074 * k * np.sin(q * 45)], .011, 5, 'straw')); xb = .10; w.add(strands([[(xb, -.074, zw), (xb, -.074, h + .55)]], .011, 'straw', 5))
    B = lathe([(.115, 0), (.135, .02), (.155, .27), (.150, .27), (.13, .04), (.001, .03)], (18, 10, 7)[w.lod], 'oldwood', cap=False).tint((1.3, 1.2, 1.05)); w.add(B.mv(xb, -.074, h + .06)); [w.add(lathe([(q_, z), (q_ + .006, z), (q_ + .006, z + .025), (q_, z + .025)], (18, 10, 7)[w.lod], 'steel', cap=False).mv(xb, -.074, h + .06)) for q_, z in ((.137, .04), (.153, .20))]; a = np.linspace(0, np.pi, 11); w.add(tube(np.c_[xb + np.cos(a) * .15, np.full(11, -.074), h + .32 + np.sin(a) * .20], .007, 6, 'steel'))
    w.add(B.mv(-.85, -1.25, .12)); jar(w, .95, -1.35, .12, .20, .38); dipper(w, .95, -1.35, .54, 25); jar(w, 1.35, -1.0, .12, .16, .30); lantern(w, 0, -1.40, top(.0) - .12, .11, True, LAMP(w)); ferns(w, [(1.65, .9, .1), (-1.65, 1.2, .1), (-1.6, -.4, .1)], .42, ('fern', 'taro')); moss(w, np.c_[1.36 * np.sign(g.random(20) - .5), (g.random(20) - .5) * 2.7, np.full(20, .16)], .10, flat=.3)
    growth(w, np.c_[g.choice([-1, 1], 16) * (xo - .1), (g.random(16) - .5) * 3, np.full(16, zr - xo * p)], (.2, .9)); return fin(w, lean=(-.025, .01), sag=.1, H=3.4, col=(1.8, 1.6, 2.0, .6))
@asset('BambooHouse_Hill', 'Lanna Houses', 'บ้านไม้ไผ่บนดอย')
def mkhill(st):
    """hill house of bamboo: plaited walls, deep grass roof, open drying terrace, maize hanging from the eaves"""
    w = W(st, 48, t=(1., .96, .9)); g = w.g; k = st.pick(1, 1, 1.35); hx, hy, z1 = 2.5, 2.2, 1.25; H = 1.95; ex, ey = hx + .85, hy + .75; ze = z1 + H - .62; zr = ze + st.pick(2.85, 2.7, 3.3); xb = .85; zb = zr - .98
    with w.at(rz=90): un = hipgable(w, ey, ex, zr, zb, ze, xb, hx - .85, hx - .45, 'thatch', .12, 71, raf=.45, m='bamboo', ck=dict(dens=.72))
    top = lambda x, y: un(y, x) - .06; w.top, w.hx, w.hy, w.z1, w.yf = top, hx, hy, z1, -hy; P_ = lambda x, y: posttop(top, x, y, .07) if (abs(x) > hx - .3 or abs(y) > hy - .3) else None; bdeck(w, -hx, hx, -hy, hy, z1, posts=P_); bdeck(w, -hx - .1, .6, -hy - 1.9, -hy - .02, z1 - .10)
    for y in (-hy + .1, hy - .1): bam(w, (-hx + .02, y, top(0, y) - .06), (hx - .02, y, top(0, y) - .06), .045)
    for x in (-hx + .1, hx - .1): bam(w, (x, -hy + .02, top(x, 0) - .06), (x, hy - .02, top(x, 0) - .06), .045)
    zt = top(0, -hy) - z1 - .02
    with w.at(0, -hy + .06, z1): o = [(-.55, .30, .02, 1.62), (1.1, 1.75, .75, 1.25)]; matwall(w, -hx + .08, hx - .08, .03, zt, o); frame_(w, *o[0], .07, .06, False, m='bamboo'); frame_(w, *o[1], .07, .05, m='bamboo'); w.box((-.12, .9, .85), (1.6, .02, 1.7), t=(.13, .12, .11), b=0) if st.k != 'S' else warm(w, *o[0], .9)
    with w.at(-1.42, -hy - .045, z1 + (.02 if st.k != 'H' else .07), 0, 0, 0 if st.k != 'H' else 7): matwall(w, .02, .84, .0, 1.58, step=.8)          # sliding door panel, pushed open
    for s in (1, 3):
        with w.side(s, hx - .06, hy, z1): matwall(w, -hy + .08, hy - .08, .03, top(hx, 0) - z1 - .02, [(-.3, .3, .75, 1.2)]); frame_(w, -.3, .3, .75, 1.2, .07, .05, m='bamboo')
    with w.side(2, hx, hy - .06, z1): matwall(w, -hx + .08, hx - .08, .03, zt)
    brail(w, (-hx, -hy - 1.82, z1 - .10), (.5, -hy - 1.82, z1 - .10), .66, 2, 1.4); brail(w, (-hx - .02, -hy - 1.8, z1 - .10), (-hx - .02, -hy - .1, z1 - .10), .66, 2, 1.6)
    with w.at(-.0 + 1.42, -hy - .95, 0, 90): stair(w, .85, .02, z1 - .10, .80, (False, False), n=5)
    m = st.pick(26, 14, 12); x = np.linspace(-hx - .3, hx + .3, m); cob = lathe([(.001, 0), (.020, .01), (.027, .06), (.022, .15), (.008, .19)], 9, 'straw'); w.add(arr(cob, rots('x', 180 + g.normal(size=m) * 8), np.c_[x, np.full(m, -ey + .30), top(0, -ey + .30) - .10 + 0 * x], np.full((m, 3), st.pick(1, 1, 1.5)), w.tn(m, .2, np.array((1.55, 1.05, .35)) * st.pick(1, .45, 1) / w.t0))) if w.lod < 2 else None; bam(w, (-hx - .30, -ey + .30, top(0, -ey + .30) - .08), (hx + .30, -ey + .30, top(0, -ey + .30) - .08), .022)
    tray(w, -1.6, -hy - .95, z1 - .07, .46, (.95, .35, .20) if st.k != 'H' else (.4, .2, .15)); tray(w, -.55, -hy - 1.15, z1 - .07, .42, (.75, .65, .35)); basket(w, -2.2, -hy - .4, z1 - .10, .20, .36, flare=1.35); basket(w, .25, -hy - .35, z1 - .10, .17, .26)
    with w.at(1.1, .4, 0): firewood(w, 1.9, .85, .45, .055)
    with w.at(-1.4, .2, 0): w.add(lathe([(.23, 0), (.26, .05), (.20, .22), (.28, .46), (.30, .52), (.26, .52), (.20, .40), (.001, .36)], (18, 11, 8)[w.lod], 'oldwood', cap=False)); w.add(pole((-.05, 0, .42), (.35, .2, 1.05), .034, 8, 0, w.lod, 'oldwood').tint((1.3, 1.2, 1.05)))
    basket(w, -.5, .9, 0, .25, .2); sandals(w, 1.0, -hy - 1.3, 0, -80, 1); lantern(w, -.9, -hy - .30, top(0, -hy) - .15, .11, True, LAMP(w)); washing(w, (-hx - .1, -hy - 1.7, z1 + 1.35), (-hx - .1, hy * .0 - .4 - hy, z1 + 1.35), 0) if False else None; a = g.random(24); growth(w, np.c_[(a - .5) * 2 * ex, g.choice([-1, 1], 24) * ey, np.full(24, ze - .05)], (.2, 1.0), r=.007); debris(w, 2.4, -3.2, 7, .8, 'bamboo'); return fin(w, .004 if st.k == 'N' else None, lean=(.04, -.02), sag=.2, H=5, col=(3.2, -2.6, 3.0, 1.05))
@asset('BuffaloShed', 'Lanna Houses', 'คอกควาย')
def mkbuff(st):
    """buffalo shed: forked round posts, grass roof, rails, trough and straw; the animals are out in the field"""
    w = W(st, 49); g = w.g; k = w.th; hx, hy = 2.2, 1.7; H = 2.0; ov = .6; zr = H + st.pick(1.15, 1.1, 1.5); xo = hy + ov; ze = H - .28; hs = np.array([.38, .85, 1.25])
    with w.at(rz=90): un = gableroof(w, xo, xo, zr, ze, ze, -hx - .55, hx + .55, 'thatch', .08, .9, .50, seed=81, ck=dict(dens=.85), fas=False, fin_=False)
    top = lambda y: un(y) - .02; lg = lambda a, b, r: w.add(tube(np.linspace(a, b, 5) + g.normal(size=(5, 3)) * st.pick(.018, .03, 0) * np.array([0, 1, 1, 1, 0])[:, None], r * np.linspace(1.1, .9, 5) * w.st.pick(1, 1, 1.3), (9, 6, 4)[w.lod], 'oldwood').tint(w.tn(1, .2, (1, 1, 1))[0]))
    for x in (-hx, 0, hx):
        for y in (-hy, hy): lg((x, y, 0), (x, y, top(hy)), .072)
        lg((x, -hy - .4, top(hy) - .02), (x, hy + .4, top(hy) - .02), .055); lg((x, 0, top(hy)), (x, 0, top(0)), .05)
    for y in (-hy, hy): lg((-hx - .4, y, top(hy) + .05), (hx + .4, y, top(hy) + .05), .058)
    for z in hs: lg((-hx - .2, hy + .07, z), (hx + .2, hy + .07, z + .02), .042); lg((-hx - .07, -hy - .2, z), (-hx - .07, hy + .2, z + .02), .042); lg((hx + .07, -hy - .2, z), (hx + .07, hy + .2, z), .042); lg((-hx - .2, -hy - .07, z), (.15, -hy - .07, z), .042)
    for z in hs[:2 if st.k != 'H' else 1]: lg((-.1, -hy - .10, z + .05), (hx + .25, -hy - .10, z), .038)
    w.add(grid(np.stack([np.stack([X, Y, .03 + .05 * vnoise(np.c_[X, Y, 0 * X], 1.2, 5, 3) * (np.abs(X) < hx) * (np.abs(Y) < hy) - .03 * ((np.abs(X) > hx + .1) | (np.abs(Y) > hy + .1))], 1) for X, Y in ((np.full(15, x), np.linspace(-hy - .3, hy + .3, 15)) for x in np.linspace(-hx - .3, hx + .3, 19))]), 'mudbank', np.stack(np.meshgrid(np.linspace(0, 5, 19), np.linspace(0, 4, 15), indexing='ij'), -1)).map(lambda v: np.c_[v[:, :2], np.maximum(v[:, 2], 0)]))
    with w.at(-.4, hy - .45, .04): L = 1.9; w.box((0, 0, .32), (L, .50, .05)); [w.box((0, s * .25, .46), (L, .05 * k, .30)) for s in (-1, 1)]; [w.box((s * L / 2, 0, .42), (.05 * k, .55, .38)) for s in (-1, 1)]; [w.box((s * .7, 0, .15), (.09, .5, .30)) for s in (-1, 1)]; n = (150, 50, 12)[w.lod]; C = np.c_[(g.random(n) - .5) * L * .9, (g.random(n) - .5) * .42, .44 + .12 * g.random(n)]; q = np.c_[g.normal(size=(n, 2)), .35 * g.normal(size=n)] * .16; w.add(strands(np.stack([C - q, C + [0, 0, .04], C + q], 1), .006 * st.pick(1, 1, 2), 'straw', 3))
    n = (260, 80, 16)[w.lod]; C = np.c_[(g.random(n) - .5) * 3.6, (g.random(n) - .5) * 2.4, .06 + .05 * g.random(n)]; q = np.c_[g.normal(size=(n, 2)) * .14, g.normal(size=n) * .02]; w.add(strands(np.stack([C - q, C + [0, 0, .015], C + q], 1), .005 * st.pick(1, 1, 2.2), 'straw', 3)); w.add(lathe([(.42, 0), (.46, .1), (.40, .5), (.22, .75), (.03, .92), (.001, .95)], (14, 9, 6)[w.lod], 'straw').mv(hx - .55, hy - .6, .03))
    w.add(tube(catmull(np.array([(hx, -hy + .02, 1.0), (hx - .12, -hy - .10, .7), (hx - .05, -hy - .16, .5), (hx + .1, -hy - .14, .72), (hx + .02, -hy - .08, 1.0)]), 5), .013, 6, 'straw')); w.add(lathe([(.05, 0), (.075, .02), (.065, .12), (.03, .16), (.001, .165)], 12, 'oldwood', cap=False).tint((1.4, 1.2, .95)).mv(hx - .02, -hy - .16, .36)); basket(w, -hx - .5, -hy - .3, 0, .26, .34, ('villeaf', (.7, .85, .45)))
    lantern(w, 0, -hy - .2, top(hy) - .04, .10, True, LAMP(w)); growth(w, np.c_[(g.random(16) - .5) * 5, np.full(16, -xo + .1), np.full(16, ze)], (.2, .9), r=.007); return fin(w, .006 if st.k == 'N' else None, lean=(-.05, .02), sag=.1, H=3.2, col=(-2.7, -2.2, 2.4, .7))
@asset('LannaGate', 'Lanna Houses', 'ซุ้มประตูบ้านล้านนา')
def mkgate(st):
    """house gate: two heavy posts, small tiled roof along the lane, double board doors, lamp and flowers"""
    w = W(st, 50, t=(1.08, 1.02, .95)); g = w.g; k = w.th; hw = 1.15; H = 2.55; zr = H + st.pick(.92, .88, 1.15); xo = .92; p = st.pick(.80, .78, .95)
    with w.at(rz=90): un = gableroof(w, xo, xo, zr, zr - xo * p, zr - xo * p, -hw - .85, hw + .85, 'tile', .05, 0, .42, .14, 91, ck=dict(size=(.18, .20, .014)))
    top = lambda y: un(y) - .02
    for s in (-1, 1): post(w, s * hw, 0, 0, top(0) - .12, .22, st.k == 'S', True); [post(w, s * hw, y, 0, top(.52) - .05, .12, False, True) for y in (-.52, .52)]; w.beam((s * hw, -.85, top(.55) - .07), (s * hw, .85, top(.55) - .07), .10 * k, .13 * k); [w.beam((s * hw, y * .50, 1.6), (s * hw, y * .10, 2.05), .06 * k, .08 * k) for y in (-1, 1)]; [w.box((s * hw, 0, z), (.07 * k, 1.05, .10 * k)) for z in (.45, 1.25)]; kalae(w, 0, 0, 0, .01) if False else None
    for y in (-.52, .52): w.beam((-hw - .6, y, top(.52) - .04), (hw + .6, y, top(.52) - .04), .09 * k, .12 * k)
    w.beam((-hw - .75, 0, top(0) - .10), (hw + .75, 0, top(0) - .10), .11 * k, .15 * k); w.box((0, 0, 2.18), (2 * hw + .5, .13 * k, .18 * k)); w.add(K.pelmet(st, 2 * hw - .24, .34, 'woodcarve', 'oldwood', .05).tint(w.t0).mv(0, -.03, 2.08)); w.box((0, 0, .06), (2 * hw - .2, .14, .10))
    for i, (x, a) in enumerate(((-hw + .115, st.pick(68, 40, 72)), (hw - .115, 180 - st.pick(74, 95, 72)))):
        with w.at(x, 0, .13, a): leafd(w, hw - .12, 1.92, 'board', -1 if i == 0 else 1, (1.05, 1., .95), None)
    with w.at(0, -.60, 2.36): sign(w, 'ยินดีต้อนรับ', 1.35, .28)
    for s in (-1, 1): lantern(w, s * (hw - .32), -.62, top(.62) - .02, .13, s > 0 or w.k != 'H', LAMP(w)); pot(w, s * (hw + .52), -.55, 0, .75, 'bush'); rail(w, (s * (hw + .11), 0, 0), (s * (hw + .85), 0, 0), 1.15, 'slat', 9., ends=(False, True))
    w.add(rock(3, (4, 3, 1)[w.lod], .5, .05, 'stone', (1.9, .8, .12)).mv(0, -.55, .04)); growth(w, np.c_[(g.random(16) - .5) * 3.6, g.choice([-1, 1], 16) * .85, np.full(16, zr - .75)], (.2, .9)); return fin(w, .004 if st.k == 'N' else None, lean=(.045, .02), sag=.08, H=3.4, col=(1.7, -.4, 1.6, .35))
@asset('FenceTeak', 'Lanna Houses', 'รั้วไม้สัก')
def mkfence(st):
    """3 m of fence along x: pointed teak pickets on two rails, a post at the left end (the next module brings the other)"""
    w = W(st, 51, t=(1.05, 1., .95)); g = w.g; k = w.th; L = 3.; h = 1.25
    for x in (-L / 2, 0): post(w, x, .03, 0, h + .08, .13, st.k == 'S', True); w.add(lathe([(.075, 0), (.085, .03), (.05, .06), (.065, .10), (.001, .17)], 10, 'oldwood').sc(k).mv(x, .03, h + .07))
    for z in (.30, .95): w.box((0, 0, z), (L, .045 * k, .085 * k))
    sp = st.pick(.125, .125, .21) * (1, 1.5, 3)[w.lod]; n = round(L / sp); x = -L / 2 + (np.arange(n) + .5) / n * L; hw = L / n * .42; kp = np.ones(n, bool) if st.k != 'H' else g.random(n) > .17; H_ = h * (1 + g.normal(size=n) * st.pick(.008, .035, 0)); u = prism([(-hw, 0), (hw, 0), (hw, .90), (hw * .55, .955), (0, 1.), (-hw * .55, .955), (-hw, .90)], .022 * k, .004, 'oldwood').uvswap(); w.add(arr(u, rots('y', g.normal(size=n) * st.pick(.5, 4, 0))[kp], np.c_[x, np.full(n, -.036 * k), np.full(n, .10)][kp], np.c_[np.ones((n, 2)), H_][kp], w.tn(n, .20, (1, 1, 1))[kp], g.random((n, 2))[kp]))
    pot(w, .72, -.32, 0, .55, 'bush') if st.k != 'H' else None; m = 12; a = (g.random(m) - .5) * L; ferns(w, [(-.9, .12, 0), (1.1, .10, 0)], .34, ('fern', 'bush')); moss(w, np.c_[a, -.04 + 0 * a, np.full(m, .11)], .07, flat=.5); growth(w, np.c_[(g.random(10) - .5) * L, np.full(10, -.05), np.full(10, h)], (.2, .9), .8, r=.007); return fin(w, .002 if st.k == 'N' else None, lean=(0, .05), H=1.4)
@asset('StairWood', 'Lanna Houses', 'บันไดไม้')
def mkstairw(st):
    """free-standing house stair 1.2 m wide and 2.1 m high with a landing on posts, turned balusters, washing jar at the foot"""
    w = W(st, 52, t=(1.06, 1., .95)); z = 2.1; k = w.th
    with w.at(0, -1.55, 0): stair(w, 1.2, .03, z, 2.3, (True, True), 'turned'); w.add(rock(3, (4, 3, 1)[w.lod], .5, .05, 'stone', (1.45, .7, .18)).mv(0, -.40, .06)); [finial_(w, s * .60, .10, 1.08, .26) for s in (-1, 1)]
    deck(w, -.75, .75, .75, 1.85, z, .16, .032, 'x', .5, None); [post(w, x, y, 0, z - .28, .16) for x in (-.62, .62) for y in (.87, 1.73)]; [w.beam((-.85, y, z - .24 * k), (.85, y, z - .24 * k), .10 * k, .18 * k) for y in (.87, 1.73)]; [rail(w, (s * .69, .80, z), (s * .69, 1.80, z), .82, 'turned', 2.) for s in (-1, 1)]
    for s in (-1, 1): w.beam((s * .62, .90, .5), (s * .62, 1.70, z - .5), .05 * k, .09 * k)
    jar(w, -.95, -1.75, 0, .21, .42); dipper(w, -.95, -1.75, .48, 40); sandals(w, .25, -2.25, 0, 5, 2, .3); pot(w, .95, -1.65, 0, .6); pot(w, .95, -1.15, 0, .45); growth(w, [(-.6, .2, 1.5), (.6, -.3, 1.2), (.6, 1.2, 2.0), (-.5, 1.7, 1.9)], (.3, 1.2)); debris(w, .9, .2, 4, .5); return fin(w, .003 if st.k == 'N' else None, lean=(.05, 0), H=3, col=(-.9, .3, 1.5, .3))
@asset('WoodBridgeSmall', 'Lanna Houses', 'สะพานไม้เล็ก')
def mkbridges(st):
    """3.4 m garden bridge along x: two sawn beams on sills, cross planks, turned railing with lamp posts"""
    w = W(st, 53, t=(1.06, 1., .95)); g = w.g; k = w.th; L, wd, z = 3.4, 1.5, .62; ar = st.pick(.10, .02, .42); arch = lambda x: ar * (1 - (x / (L / 2)) ** 2); X = np.linspace(-L / 2, L / 2, 7)
    for y in (-.55, .55): [w.beam((a, y, z - .16 + arch(a)), (b, y, z - .16 + arch(b)), .13 * k, .22 * k, ext=.012) for a, b in zip(X[:-1], X[1:])]
    for s in (-1, 1): w.box((s * (L / 2 - .12), 0, (z - .27) / 2), (.42, wd + .25, z - .27), m='stone', b=.03 * st.bev); w.box((s * (L / 2 + .26), 0, .13), (.5, wd, .26), m='stone', b=.03 * st.bev)
    n = max(3, round((L + .1) / (.155 * st.pick(1, 1, 1.6) * (1, 1.8, 5)[w.lod]))); x = np.linspace(-L / 2, L / 2, n); kp = np.ones(n, bool) if st.k != 'H' else (g.random(n) > .14) & (np.abs(x + .5) > .22); w.boxn(np.c_[x, 0 * x, z - .03 + arch(x)][kp], (L / (n - 1) - .010, wd, .045 * k), rots('y', np.degrees(np.arctan(2 * ar * x / (L / 2) ** 2)))[kp] @ rots('z', g.normal(size=n)[kp] * st.pick(.4, 2.5, 0)), j=.2)
    for s in (-1, 1):
        y = s * (wd / 2 - .06); Q = np.linspace(-L / 2 + .08, L / 2 - .08, 4)
        for i in range(3): rail(w, (Q[i], y, z - .02 + arch(Q[i])), (Q[i + 1], y, z - .02 + arch(Q[i + 1])), .84, 'turned', 1.9, ends=(i == 0, True))
        for q in (0, 3): w.add(lathe([(.075, 0), (.085, .03), (.05, .06), (.065, .10), (.001, .17)], 10, 'oldwood').sc(k).mv(Q[q], y, z + .86 + arch(Q[q])))
    with w.at(-L / 2 + .08, -wd / 2 + .06, z + .88): w.add(pole((0, 0, 0), (0, 0, .75), .028 * k, 9, 0, w.lod, 'oldwood')); w.beam((0, 0, .72), (0, -.34, .72), .035 * k, .045 * k); lantern(w, 0, -.32, .70, .10, True, LAMP(w), .05)
    ferns(w, [(s * (L / 2 + .1), y, .02) for s in (-1, 1) for y in (-1.0, .98)], .42, ('fern', 'taro')); growth(w, np.c_[(g.random(12) - .5) * L, g.choice([-1, 1], 12) * .7, np.full(12, z)], (.2, .55)); moss(w, np.c_[(g.random(14) - .5) * L, g.choice([-1, 1], 14) * .72, np.full(14, z)], .06, flat=.3); return fin(w, .002 if st.k == 'N' else None, lean=(.0, .03), H=2, col=(.6, .9, 1.2, .16))
# ================================================================== countryside
def paddy(w, C, h=.42, t=(.62, .92, .38), blades=7, wd=.012):
    """clumps of rice at the points C: arching blades"""
    C = np.asarray(C, float).reshape(-1, 3); n = len(C); g = w.g
    if not n: return
    nb = max(3, int(blades * (1, .6, .45)[w.lod] * w.st.pick(1, .75, .75))); wd = wd * w.st.pick(1, 1, 2.1) * (1, 1.6, 2.8)[w.lod]; k = 2
    def clump(sd):
        q = np.random.default_rng(sd); o = []
        for i in range(nb):
            a = i * 2.4 + q.random(); r = .5 + .7 * q.random(); u = np.linspace(0, 1, k + 1); d = np.array([math.cos(a), math.sin(a)]); s_ = np.array([-d[1], d[0]]); ln = .75 + .35 * q.random(); c = np.c_[d[None] * (.03 + .42 * r * u[:, None] ** 1.8), ln * (u - .28 * r * u ** 3)]; ww = wd * np.array([1., .95, .70, .05])[np.linspace(0, 3, k + 1).astype(int)]; P = np.stack([c + np.r_[s_, 0] * ww[:, None], c - np.r_[s_, 0] * ww[:, None]], 1); p = grid(P, 'villeaf', np.stack([np.stack([u * .9 + .05, 0 * u + .40], 1), np.stack([u * .9 + .05, 0 * u + .60], 1)], 1)); o += [p, p.flip()]
        return join(o)
    v = g.integers(0, 4, n)
    for i in range(4): e = v == i; w.add(arr(clump(i), rots('z', g.random(n)[e] * 360) @ rots('x', g.normal(size=n)[e] * w.st.pick(4, 16, 2)), C[e], (h * (.8 + .4 * g.random(n)))[e, None] * np.ones((1, 3)), w.tn(n, .22, np.asarray(t) / w.t0)[e])) if e.any() else None
def ground(w, X, Y, Z, m='mudbank', t=(1, 1, 1), skirt=True):
    """height field with walls down to the ground on its rim"""
    if skirt: P = np.pad(np.stack([X, Y, Z], -1), ((1, 1), (1, 1), (0, 0)), 'edge'); P[[0, -1], :, 2] = 0; P[:, [0, -1], 2] = 0
    else: P = np.stack([X, Y, Z], -1)
    uv = P[..., :2].copy(); uv[..., 1] = np.concatenate([np.zeros((len(P), 1)), np.linalg.norm(np.diff(P, axis=1), axis=2).cumsum(1)], 1).mean(0)[None]
    if skirt: uv[0, :, 0] -= P[1, :, 2]; uv[-1, :, 0] += P[-2, :, 2]
    q = grid(P, m, uv); q = q if normals(q)[:, 2].sum() > 0 else q.flip(); w.add(q.tint(t))
RICE = lambda st: st.pick([(.52, .80, .32), (.72, .86, .36), (1.25, .98, .38)], [(.36, .34, .20), (.44, .38, .22), (.50, .40, .24)], [(.55, .95, .55), (.85, 1.0, .45), (1.30, .95, .40)])
@asset('RiceTerrace_A', 'Countryside', 'นาขั้นบันได แบบ 1')
def mkterrace(st):
    """8 x 8 m of rice terrace rising 2.1 m towards +y in three curved paddies. The bank lines meet at the left and right edge, so modules repeat sideways; the next row starts 2.1 m higher"""
    w = W(st, 61); g = w.g; S_ = 8.; dz = .70; nl = 3; amp = st.pick(.62, .62, .95); c = lambda i, x: -S_ / 2 + S_ * i / nl + amp * (1 - np.cos((x / S_ + .5) * 2 * np.pi)) * .5 * (1 if i % 2 else -.55) * (0 < i) + (0 if i == 0 else .22 * np.sin((x / S_ + .5) * 4 * np.pi) * (1 if i == 1 else -.7)); n = (60, 40, 18)[w.lod]; X, Y = np.meshgrid(np.linspace(-S_ / 2, S_ / 2, n + 1), np.linspace(-S_ / 2, S_ / 2, int(n * 1.5) + 1), indexing='ij'); D0 = [Y - c(i, X) for i in range(nl)]; ed = np.clip((S_ / 2 - np.abs(X)) / .8, 0, 1); no = vnoise(np.c_[X.ravel(), Y.ravel(), 0 * X.ravel()], 1.1, 6, 3).reshape(X.shape) * ed
    if w.lod == 0:                                                             # pull grid rows towards the steep faces
        for i in range(1, nl): d = Y - c(i, X); Y = Y - .55 * d * np.exp(-(d / .55) ** 2)
        D0 = [Y - c(i, X) for i in range(nl)]
    f = st.pick(.16, .20, .22); Z = np.zeros_like(X) + .10; berm = np.zeros_like(X)
    for i in range(1, nl): Z += dz * sstep(-f, f * .4, D0[i] + .07 * no); berm = np.maximum(berm, .22 * np.exp(-(np.clip(np.abs(D0[i] - .18) - .10, 0, 9) / .13) ** 2))
    berm = np.maximum(berm, .22 * np.exp(-(np.clip(np.abs(Y + S_ / 2 - .20) - .10, 0, 9) / .13) ** 2)); Z = Z + berm * (1 + .35 * no) + .035 * no; ground(w, X, Y, Z, 'mudbank', st.pick((1., 1., .92), (1, 1, 1), (1, 1, 1)))
    zw = [.10 + dz * i + .09 for i in range(nl)]; xs = np.linspace(-S_ / 2, S_ / 2, (33, 17, 9)[w.lod]); lv = lambda i, x: np.where(x < 99, c(i, x), 0)
    for i in range(nl):                                                        # water between the banks
        a = c(i, xs) + (.05 if i else .05); b = c(i + 1, xs) - .02 if i < nl - 1 else np.full(len(xs), S_ / 2); v = np.linspace(0, 1, 9 if not w.lod else 3)[None]; P = np.stack([np.broadcast_to(xs[:, None], (len(xs), v.shape[1])), a[:, None] * (1 - v) + b[:, None] * v, 0 * v + np.full((len(xs), 1), zw[i])], -1); P[..., 2] += st.pick(.004, .002, .004) * np.sin(P[..., 0] * 7 + P[..., 1] * 5); q = grid(P, 'water', P[..., :2]); q = q if normals(q)[:, 2].sum() > 0 else q.flip(); w.add(q.tint(st.pick((1.35, 1.4, 1.35), (.7, .7, .65), (1., 1.1, 1.1))))
        sp = st.pick((.30, .29, .28)[i], .36, .48) * (1, 1.6, 2.8)[w.lod]; gx, gy = [q.ravel() for q in np.meshgrid(np.arange(-S_ / 2 + sp / 2, S_ / 2, sp), np.arange(-S_ / 2, S_ / 2, sp), indexing='ij')]; gy = gy + c(i, gx) + S_ / 2 + .50; hi = c(i + 1, gx) if i < nl - 1 else S_ / 2 + .28; k = (gy < hi - .28); gx, gy = gx[k], gy[k]; m = len(gx); k = g.random(m) > st.pick(.02, .42, .0); C = np.c_[gx + g.normal(size=m) * .02, gy + g.normal(size=m) * .02, np.full(m, zw[i] - .03)][k]; paddy(w, C, st.pick((.40, .52, .66)[i], (.26, .42, .5)[i], (.34, .52, .66)[i]), RICE(st)[i], (4, 5, 5)[i], .030)
    m = (300, 150, 0)[w.lod]; j = g.integers(0, nl, m); x = (g.random(m) - .5) * S_ * .99; y = c(0, x) * 0 + np.choose(j, [c(i, x) for i in range(nl)]) - .10 + .40 * g.random(m); k = np.abs(y) < S_ / 2 - .03; x, y, j = x[k], y[k], j[k]
    if len(x): ix = np.clip(((x + S_ / 2) / S_ * n).astype(int), 0, n); zg = np.array([np.interp(yy, Y[a], Z[a]) for a, yy in zip(ix, y)]); paddy(w, np.c_[x, y, zg - .03], .20, st.pick((.60, .78, .38), (.38, .36, .20), (.6, .95, .6)), 4, .024)       # grass on the banks
    for i in range(1, nl): x = (-1.6, 1.9)[i - 1]; y = float(c(i, x)); w.add(pole((x, y + .55, zw[i] + .02), (x + .03, y - .45, zw[i] - .10), .050 * w.th, 9, .4, w.lod)); q = np.linspace(0, 1, 6); P = np.stack([np.c_[np.full(6, x + s), y - .47 - .20 * q ** .6, zw[i] - .10 - (dz - .10) * q ** 1.6] for s in (-.035, 0, .045)], 1); e = grid(P, 'water'); w.add(e.tint((3, 3, 3)), e.mv(0, .006, 0).flip().tint((3, 3, 3)))          # bamboo spouts from step to step
    return fin(w, 0, age=.6)
@asset('RiceField_Bank', 'Countryside', 'คันนา')
def mkbank(st):
    """4 m of paddy bank along x with grass, a worn path on top and rice standing in water on both sides"""
    w = W(st, 62); g = w.g; L = 4.; hy = 1.5; nx, ny = ((48, 40), (18, 18), (6, 10))[w.lod]; X, Y = np.meshgrid(np.linspace(-L / 2, L / 2, nx + 1), np.linspace(-hy, hy, ny + 1), indexing='ij'); ed = np.clip((L / 2 - np.abs(X)) / .5, 0, 1); no = vnoise(np.c_[X.ravel(), Y.ravel(), 0 * X.ravel()], 1.4, 6, 3).reshape(X.shape) * ed; Z = .06 + .40 * sstep(.56, .24, np.abs(Y + .05 * no)) * (1 - .10 * np.exp(-(Y / .10) ** 2)) + .05 * no; ground(w, X, Y, Z, 'mudbank', (1., .97, .9))
    for s in (-1, 1): P = np.stack([*np.meshgrid(np.linspace(-L / 2, L / 2, 9), [s * .40, s * hy], indexing='ij'), np.full((9, 2), .17)], -1); q = grid(P, 'water', P[..., :2]); w.add((q if normals(q)[:, 2].sum() > 0 else q.flip()).tint(st.pick((1.35, 1.4, 1.35), (.7, .7, .65), (1., 1.1, 1.1)))); sp = st.pick(.26, .34, .44) * (1, 1.6, 2.8)[w.lod]; gx, gy = [q.ravel() for q in np.meshgrid(np.arange(-L / 2 + sp / 2, L / 2, sp), np.arange(.68, hy, sp), indexing='ij')]; k = g.random(len(gx)) > st.pick(.02, .4, 0); paddy(w, np.c_[gx, s * gy, np.full(len(gx), .13)][k], .48, RICE(st)[1], 7)
    m = (260, 90, 14)[w.lod]; x = (g.random(m) - .5) * L * .98; y = np.where(g.random(m) < .5, -1, 1) * (.17 + .33 * g.random(m)); zg = .06 + .40 * sstep(.56, .24, np.abs(y)); paddy(w, np.c_[x, y, zg - .02], .20, st.pick((.60, .78, .38), (.38, .36, .20), (.6, .95, .6)), 5, .010)
    w.add(pole((.6, -.62, .20), (.6, .62, .26), .055 * w.th, 9, .4, w.lod)); stones(w, [(-1.2, .42, .20), (-1.35, .50, .16), (1.4, -.45, .18)], [(.22, .18, .15), (.16, .14, .12), (.2, .2, .14)]); bam(w, (-1.0, -.12, .35), (-1.02, -.10, 1.25), .020); q = Part([(-1.02, -.10, 1.24), (-1.01, -.10, 1.02), (-.68, -.12, 1.10)], [[0, 1, 2, -1]], [[[0, 0], [.2, 0], [.1, .3], [0, 0]]], mid('cloth')).tint(st.pick((.9, .3, .25), (.45, .2, .18), (1, .5, .4))); w.add(q, q.mv(0, .002, 0).flip()); return fin(w, 0, age=.6)
@asset('ScarecrowBamboo', 'Countryside', 'หุ่นไล่กาไม้ไผ่')
def mkscare(st):
    """bamboo cross in an old farm shirt and a palm-leaf hat, tins on strings that rattle in the wind"""
    w = W(st, 63); g = w.g; k = w.th; bam(w, (0, 0, 0), (.02, 0, 1.92), .028); bam(w, (-.78, 0, 1.38), (.78, .02, 1.42), .020); lash(w, (.015, 0, 1.40), (.7, 0, .7), .034); bam(w, (-.35, .15, 0), (0, .02, .8), .018); c = st.pick((.32, .42, .58), (.26, .28, .30), (.20, .68, .66))
    n, m = (22, 12) if not w.lod else (10, 5); a = np.linspace(0, 2 * np.pi, n + 1); v = np.linspace(0, 1, m + 1); H = st.k == 'H'; R = np.interp(v, [0, .08, .25, .6, 1], [.09, .20, .23, .20, .25]); P = np.stack([np.stack([np.cos(a) * r * 1.15, np.sin(a) * r * .62, np.full(n + 1, 1.50 - .72 * u) + (.03 * np.sin(a * 5) + (.10 * np.abs(np.sin(a * 7)) if H else 0)) * u ** 4], 1) + np.array([.03 * math.sin(u * 5), 0, 0]) for u, r in zip(v, R)], 1); P[..., 0] += .018 * np.sin(a * 4)[:, None] * v[None]; q = grid(P, 'cloth', np.stack(np.broadcast_arrays(a[:, None] * .2, v[None] * .8), -1)); q = q if (normals(q) * np.c_[q.v[:, :2], 0 * q.v[:, 0]]).sum() > 0 else q.flip(); w.add(q.tint(c), q.sc(.985, .985, 1).flip().tint(np.asarray(c) * .7))
    for s in (-1, 1): u = np.linspace(0, 1, 8); w.add(tube(np.c_[s * (.16 + .50 * u), 0 * u, 1.45 - .06 * u - .10 * u ** 2], np.linspace(.095, .080, 8) * (1 + .08 * np.sin(u * 14)), (12, 8, 6)[w.lod], 'cloth').tint(c)); q = np.c_[np.full(9, s * .68), (g.random(9) - .5) * .10, 1.32 + (g.random(9) - .5) * .06]; w.add(strands(np.stack([q, q + np.c_[np.full(9, s * .12), g.normal(size=(9, 2)) * .03], q + np.c_[np.full(9, s * .22), g.normal(size=9) * .05, -.05 - .10 * g.random(9)]], 1), .007 * k, 'straw', 4))
    w.boxn([(.0, -.150, 1.38 - .13 * i) for i in range(4)], (.018, .006, .018), m='plastic', t=(.95, .92, .85), b=.003); w.add(rock(5, (5, 3, 2)[w.lod], .95, .06, 'straw', (.24, .24, .28)).mv(.02, 0, 1.66)); w.add(lathe([(.34 * st.pick(1, 1, 1.25), 1.70), (.33 * st.pick(1, 1, 1.25), 1.715), (.16, 1.83), (.05, 1.92), (.001, 1.94)], (24, 14, 8)[w.lod], 'weave', cap=False).rot('y', st.pick(4, 13, 6)).tint((1.15, 1., .8)), lathe([(.001, 1.92), (.05, 1.90), (.16, 1.81), (.335 * st.pick(1, 1, 1.25), 1.70)], (24, 14, 8)[w.lod], 'weave', cap=False).rot('y', st.pick(4, 13, 6)).tint((.6, .5, .4))); w.add(tube(catmull(np.array([(-.17, -.10, 1.56), (0, -.17, 1.50), (.18, -.10, 1.56), (.12, -.17, 1.40)]), 5), .026 * k, 7, 'cloth').tint(st.pick((.80, .22, .18), (.36, .14, .12), (1., .48, .40))))
    for s, z in ((-1, 1.38), (1, 1.42)): w.add(strands([[(s * .74, 0, z), (s * .74, .0, z - .42)]], .003, 'straw', 3)); w.add(lathe([(.034, 0), (.036, .003), (.036, .10), (.034, .103), (.031, .10), (.031, .01), (.001, .01)], 12, 'metal').mv(s * .74, 0, z - .52))
    n = 46 if not w.lod else 12; a = g.random(n) * 6.28; r = .05 + .32 * g.random(n); paddy(w, np.c_[np.cos(a) * r, np.sin(a) * r, 0 * a], .30, RICE(st)[1], 6); growth(w, [(.5, 0, 1.4), (-.4, 0, 1.38), (.1, 0, 1.0)], (.2, .6), r=.006); return fin(w, .002 if st.k == 'N' else None, lean=(.07, .03), H=2)
@asset('WaterWheel', 'Countryside', 'หลุกวิดน้ำไม้ไผ่')
def mkwheel(st):
    """noria of bamboo, 4.4 m across: crossed spokes, plaited paddles, slanted bamboo tubes that empty into a high trough"""
    w = W(st, 64); g = w.g; k = st.pick(1, 1, 1.35); R = 2.2; zc = 2.42; n = st.pick(20, 20, 12); wd = .62; ja = st.k == 'H'; miss = lambda i: ja and i % 7 in (2, 3); A = np.arange(n) * 2 * np.pi / n + .1; pt = lambda a, r, x: (x, math.cos(a) * r, zc + math.sin(a) * r)
    w.add(pole((-.95, 0, zc), (.95, 0, zc), .085 * k, 14, 0, w.lod, 'oldwood')); [w.add(lathe([(.10 * k, -.05), (.17 * k, -.04), (.17 * k, .04), (.10 * k, .05)], 14, 'oldwood').rot('y', 90).mv(x, 0, zc)) for x in (-wd / 2 + .02, wd / 2 - .02)]
    for i, a in enumerate(A):
        if miss(i): continue
        for s in (-1, 1): w.add(pole(pt(a + .22 * s, .16, s * (wd / 2 - .05)), pt(a, R + .12, s * .06), .021 * k, 7, .45, w.lod))
    for x, r in ((-.17, R * .62), (.17, R * .62), (-.30, R), (.30, R), (0, R * .985)):
        a = np.linspace(0, 2 * np.pi, 49)[:-1]
        if ja: a = np.linspace(.9, 2 * np.pi * .93, 40)
        w.add(sweep(np.c_[np.full(len(a), x), np.cos(a) * r, zc + np.sin(a) * r], circ(.019 * k, 6), 'bamboo', closed=not ja, up=(1, 0, .01)).uvswap())
    for i, a in enumerate(A):
        if miss(i): continue
        T = np.array([0, -math.sin(a), math.cos(a)]); N = np.array([0, math.cos(a), math.sin(a)]); c = np.array(pt(a, R - .16, 0)); M = np.stack([[1, 0, 0], N, T], 1); [w.add(pole(c + N * q - [.40, 0, 0], c + N * q + [.40, 0, 0], .012 * k, 6, 0, w.lod)) for q in (-.20, .20)]; w.boxn([c], [(.74, .40, .014)], [M], m='weave', t=(1, .9, .75), b=.002)
        b = np.array(pt(a + .11, R + .03, 0)); d = nz(np.array([.86, 0, 0]) + T * .30 + N * .10); w.add(pole(b - d * .30, b + d * .30, .045 * k, 9, .28, w.lod))       # water tubes, open at the trough side
    for s in (-1, 1):                                                          # frames that carry the axle
        x = s * .78
        for y in (-.62, .62): bam(w, (x + s * .10, y * 1.5, 0), (x, y * .12, zc + .55), .062)
        bam(w, (x, -1.0, .75), (x, 1.0, .75), .045); bam(w, (x - s * .12, -.45, zc - .10), (x - s * .12, .45, zc - .10), .055); lash(w, (x, 0, zc + .30), (0, 0, 1), .10); bam(w, (x + s * .95, .0, 0), (x, 0, zc), .045); lash(w, (x, .35, zc - .1), (0, 0, 1), .07)
    zt = zc + R - .42; yT = -.62; [bam(w, (.55, y, 0), (.55, y, zt + .12), .045) for y in (-1.25, .25)]; bam(w, (.55, -1.35, zt - .10), (.55, .35, zt - .10), .04); u = np.linspace(0, np.pi, 9)     # trough, half a big bamboo, leads away along +x
    for f, r in ((1, .13 * k), (-1, .115 * k)): P = np.stack([np.c_[np.full(9, x), yT + np.cos(u) * r, zt + .06 - np.sin(u) * r - (x - .4) * .06] for x in np.linspace(.40, 3.6, 5)], 1); q = grid(P, 'bamboo', np.stack(np.broadcast_arrays(np.linspace(0, 3.2, 5)[None], u[:, None] * .12), -1)); d = (normals(q) * np.c_[0 * q.v[:, :2], -np.ones(len(q.v))]).sum() * f; w.add(q if d > 0 else q.flip())
    P = np.array([[[x, yT + s * .10 * k, zt + .035 - (x - .4) * .06] for s in (-1, 1)] for x in np.linspace(.45, 3.58, 6)]); q = grid(P, 'water'); w.add((q if normals(q)[:, 2].sum() > 0 else q.flip()).tint((1.6, 1.7, 1.7))) if not ja else None
    for x in (1.7, 3.2): bam(w, (x, yT - .45, 0), (x, yT + .12, zt - .02), .04); bam(w, (x, yT + .45, 0), (x, yT - .12, zt - .02), .04); lash(w, (x, yT, zt - .16), (0, 0, 1), .07)
    m = 26; C = np.c_[g.normal(size=(m, 2)) * [1.0, 1.3], .06 + .06 * g.random(m)]; s = .18 + .32 * g.random(m) ** 1.6; stones(w, C, np.c_[s * 1.2, s, s * .65], sq=.95); [bam(w, (x, y, 0), (x, y + .03, .75 + .2 * g.random()), .028) for x in (-1.25, 1.25) for y in np.linspace(-2.0, 2.0, 7)]; bam(w, (-1.25, -2.1, .62), (-1.25, 2.1, .62), .022); bam(w, (1.25, -2.1, .62), (1.25, 2.1, .62), .022)
    growth(w, [pt(a, R * .9, .1 * (-1) ** i) for i, a in enumerate(A[1:9])], (.3, 1.4), r=.008); moss(w, np.c_[g.normal(size=(16, 2)) * [1, 1.2], np.full(16, .18)], .12); return fin(w, .004 if st.k == 'N' else None, lean=(.05, .03), H=4.6)
@asset('IrrigationSluice', 'Countryside', 'ประตูน้ำเหมืองฝาย')
def mksluice(st):
    """sluice of a village irrigation channel (mueang fai) along y: concrete piers, board gate on a screw, water falling to the lower side"""
    w = W(st, 65); g = w.g; k = w.th; ch = 1.5; L = 3.6; zh, zl = .62, .20; ct = (.86, .85, .80)
    for s in (-1, 1): w.box((s * (ch / 2 + .16), 0, .48), (.32, L, .96), m='concrete', t=ct, b=.02 * st.bev); w.box((s * (ch / 2 + .19), 0, .98), (.42, L + .04, .09), m='concrete', t=np.array(ct) * 1.05, b=.015 * st.bev); w.box((s * (ch / 2 + .14), 0, 1.05), (.34, .46, 2.1), m='concrete', t=ct, b=.025 * st.bev); w.box((s * (ch / 2 - .035), -.055, 1.05), (.05, .05, 1.9), m='steel'); w.box((s * (ch / 2 - .035), .085, 1.05), (.05, .05, 1.9), m='steel')
    w.box((0, 0, .04), (ch, L, .08), m='concrete', t=(.6, .6, .55), b=0); w.box((0, 0, .11), (ch, .5, .14), m='concrete', t=(.7, .7, .64), b=.01); w.boxn([(0, y, 2.14) for y in (-.13, .13)], (ch + 1.0, .10 * k, .15 * k)); w.box((0, 0, 2.225), (.42, .42, .03), m='steel')
    up = st.pick(.16, .46, .14); w.boxn([(0, .015, .18 + up + .205 * i + .10) for i in range(5)], (ch - .05, .06 * k, .198), rotm('y', st.pick(0, 3, 0)), j=.16); w.boxn([(s * .5, -.035, .18 + up + .52) for s in (-1, 1)], (.07, .03, 1.02), m='steel'); w.box((0, -.04, 1.02 + up), (ch - .1, .05, .09), m='steel'); w.add(pole((0, -.03, 1.02 + up), (0, 0, 2.72), .024, 10, 0, w.lod, 'steel')); m = 26 if not w.lod else 6; w.add(arr(lathe([(.024, -.006), (.030, 0), (.024, .006)], 10, 'steel', cap=False), None, np.c_[np.zeros((m, 2)), np.linspace(2.28, 2.7, m)]))
    a = np.linspace(0, 2 * np.pi, 29)[:-1]; w.add(sweep(np.c_[np.cos(a) * .30, np.sin(a) * .30, np.full(28, 2.52)], circ(.018 * k, 8), 'paint', closed=True).tint(st.pick((.75, .16, .12), (.36, .12, .09), tuple(TEAL)))); [w.add(pole((0, 0, 2.52), (math.cos(q) * .30, math.sin(q) * .30, 2.52), .013 * k, 7, 0, w.lod, 'paint').tint(st.pick((.75, .16, .12), (.36, .12, .09), tuple(TEAL)))) for q in (0, 2.09, 4.19)]; w.add(lathe([(.05, 2.44), (.05, 2.60)], 12, 'steel'))
    watersheet(w, -ch / 2, ch / 2, .05, L / 2, zh, 3); watersheet(w, -ch / 2, ch / 2, -L / 2, -.02, zl, 5); waterfall(w, -ch / 2 + .06, ch / 2 - .06, -.02, .40 if st.k != 'H' else .5, zl, 7, .32); n = 16; C = np.c_[(g.random(n) - .5) * ch * .9, -L / 2 + (L / 2 - .4) * g.random(n), np.full(n, .10)]; s = .12 + .16 * g.random(n); stones(w, C, np.c_[s * 1.2, s, s * .8])
    for s in (-1, 1): stones(w, np.c_[s * (ch / 2 + .62 + .10 * g.random(9)), np.linspace(-L / 2 + .2, L / 2 - .2, 9), np.full(9, .18)], np.c_[.4 + .2 * g.random(9), .42 + .1 * g.random(9), .4 + .25 * g.random(9)], sq=.85); m = 26; paddy(w, np.c_[s * (ch / 2 + .40 + .45 * g.random(m)), (g.random(m) - .5) * L, .18 + .25 * g.random(m)], .28, st.pick((.60, .80, .40), (.38, .36, .20), (.6, .95, .6)), 5); moss(w, np.c_[np.full(12, s * (ch / 2 + .0)), (g.random(12) - .5) * L, .25 + .2 * g.random(12)], .08, flat=.6)
    w.boxn([(0, .62 + .20 * i, 1.06) for i in range(3)], (ch + .9, .185, .045 * k), j=.2)                 # foot planks
    w.box((ch / 2 + .30, -.26, 1.55), (.03, .02, .02)) if False else None; word(w, '1,300 m', .001, 0, 0, 0) if False else None; growth(w, np.c_[(g.random(10) - .5) * 2.2, np.full(10, -.1), np.full(10, 2.1)], (.3, 1.3), r=.008)
    if st.k == 'H': lantern(w, ch / 2 + .14, -.36, 2.02, .10, True, LAMP(w)); w.beam((ch / 2 + .14, -.1, 2.06), (ch / 2 + .14, -.42, 2.06), .04, .04)
    return fin(w, 0, lean=(.0, .0), H=0) if st.k != 'H' else fin(w, .004)
@asset('ElephantCampSala', 'Countryside', 'ศาลาปางช้าง')
def mkcamp(st):
    """feeding platform of a kind elephant camp: log posts, grass roof, broad counter at trunk height with bananas and sugar cane; no riding seats"""
    w = W(st, 66, t=(1.08, 1.02, .95)); g = w.g; k = w.th; hx, hy, z1 = 2.7, 1.9, 1.75; h = 2.25; ex, ey = hx + .85, hy + .85; ze = z1 + h - .45; zr = ze + st.pick(2.35, 2.25, 2.9)
    with w.at(rz=90): un = hipgable(w, ey, ex, zr, zr - .9, ze, .80, hx - .9, hx - .5, 'thatch', .14, 101, raf=.5, ck=dict(dens=.78))
    top = lambda x, y: un(y, x) - .04; w.top, w.hx, w.hy, w.z1, w.yf = top, hx, hy, z1, -hy
    for x in (-hx + .15, 0, hx - .15):
        for y in (-hy + .15, hy - .15): post(w, x, y, 0, posttop(top, x, y, .15), .24, True)
        w.beam((x, -hy - .1, z1 - .27), (x, hy + .1, z1 - .27), .13 * k, .20 * k); [w.beam((x, s * (hy - .15), .7), (x, s * .3, z1 - .40), .08 * k, .10 * k) for s in (-1, 1)]
    for y in (-hy + .15, hy - .15): w.beam((-hx + .02, y, top(0, y) - .10), (hx - .02, y, top(0, y) - .10), .12 * k, .16 * k)
    for x in (-hx + .15, hx - .15): w.beam((x, -hy + .02, top(x, 0) - .10), (x, hy - .02, top(x, 0) - .10), .12 * k, .16 * k)
    deck(w, -hx, hx, -hy, hy, z1, .20, .04, 'x', .6, None); lg = lambda a, b, r: w.add(tube(np.linspace(a, b, 4), r * w.st.pick(1, 1, 1.3), (12, 8, 5)[w.lod], 'oldwood').tint(w.tn(1, .15, (1.1, 1.05, 1))[0]))
    for z in (.5, 1.0): lg((-hx, -hy + .15, z1 + z), (hx, -hy + .15, z1 + z), .055); [lg((s * (hx - .15), -hy, z1 + z), (s * (hx - .15), hy, z1 + z), .055) for s in (-1, 1)]; lg((-hx, hy - .15, z1 + z), (.8, hy - .15, z1 + z), .055)
    w.boxn([(0, -hy - .12 - .17 * i, z1 + .84) for i in range(3)], (2 * hx - .3, .16, .05 * k)); [w.beam((x, -hy + .10, z1 + .35), (x, -hy - .5, z1 + .80), .06 * k, .08 * k) for x in np.linspace(-hx + .35, hx - .35, 5)]
    def bunch(x, y, z, rz=0):
        n = (26, 9, 4)[w.lod] if st.k != 'S' else (12, 7, 4)[w.lod]; a = np.linspace(0, 1, 5); f = tube(np.c_[.075 * np.sin(a * 2.1), 0 * a, .16 * a], np.array([.010, .019, .021, .017, .004]) * st.pick(1, 1, 1.5), 6, 'plastic'); r = np.arange(n) // 9; R = rots('z', np.arange(n) * 40 + r * 14 + rz) @ rots('y', 34 + 6 * g.random(n)); w.add(arr(f, R, np.c_[np.full((n, 1), x), np.full(n, y), z + .02 + .075 * r], np.full((n, 3), st.pick(1, 1, 1.25)), w.tn(n, .10, np.array(st.pick((.95, .78, .22), (.34, .27, .12), (1., .85, .3))) / w.t0))); w.add(pole((x, y, z), (x, y, z + .30), .016, 6, 0, w.lod, 'bark'))
    for x in (-1.9, -1.45, -.95): bunch(x, -hy - .28, z1 + .87, x * 90)
    n = 14; w.add(*[pole((.1 + .02 * g.normal(), -hy - .42 + .028 * (i % 6), z1 + .89 + .03 * (i // 6)), (1.5 + .06 * g.normal(), -hy - .42 + .028 * (i % 6), z1 + .89 + .03 * (i // 6)), .015 * st.pick(1, 1, 1.4), 7, .12, w.lod).tint(st.pick((.62, .80, .42), (.4, .36, .25), (.65, 1., .6))) for i in range(n)]); basket(w, 2.0, -hy - .28, z1 + .87, .20, .22, ('villeaf', (.7, .9, .45))); basket(w, -2.1, -1.2, z1, .30, .42, ('villeaf', (.7, .9, .45)), flare=1.35); [bunch(-1.45 + .4 * i, -1.35, z1, 50 * i) for i in range(2)]
    with w.at(1.7, hy - 2.7 + 2.6, 0): stair(w, 1.1, .03, z1, 0, (False, False)) if False else None
    with w.at(1.7, hy + 1.75, 0, 180): stair(w, 1.35, .03, z1, 1.75, (True, True), 'mid')
    with w.at(-.6, 1.15, z1): bench(w, 2.4, back=True)
    with w.at(hx - .5, -.2, z1, -90): bench(w, 1.6)
    with w.at(0, -hy + .02, top(0, -hy) - .42): sign(w, 'ยินดีต้อนรับ', 1.5, .30)
    lantern(w, -1.2, 0, top(-1.2, 0) - .5, .15, True, LAMP(w), .4); lantern(w, 1.2, 0, top(1.2, 0) - .5, .15, w.k != 'H', LAMP(w), .4); m = 12; stones(w, np.c_[(g.random(m) - .5) * 5, (g.random(m) - .5) * 3, np.full(m, .07)], np.c_[.3 + .3 * g.random(m), .3 + .2 * g.random(m), .2 + .2 * g.random(m)]); pots(w, (-hx - .1, hy + .4), (.4, hy + .4), 4, 0, (.5, .8)); a = g.random(26); growth(w, np.c_[(a - .5) * 2 * ex, g.choice([-1, 1], 26) * ey, np.full(26, ze - .05)], (.2, 1.2)); debris(w, -2.6, -2.9, 8, .9); return fin(w, lean=(.02, .012), sag=.18, H=5.5, col=(-3.5, -2.8, 3.4, 1.05))
@asset('WaterfallDeck', 'Countryside', 'ลานไม้ชมน้ำตก')
def mkwfdeck(st):
    """viewing deck beside a stream fall: planks round a boulder, log rail, two steps, bench, spray-wet moss"""
    w = W(st, 67, t=(1.05, 1.02, .97)); g = w.g; k = w.th; hx, hy, z1 = 2.6, 1.7, 1.05
    def skip(x, y): return False
    deck(w, -hx, hx, -hy, hy, z1, .15, .036, 'x', .55, 1.6); [post(w, x, y, 0, z1 - .30, .16, True) for x in np.linspace(-hx + .15, hx - .15, 4) for y in (-hy + .15, 0, hy - .15)]; lg = lambda a, b, r: w.add(tube(np.linspace(a, b, 5) + g.normal(size=(5, 3)) * st.pick(.010, .02, 0) * np.array([0, 1, 1, 1, 0])[:, None], r * w.st.pick(1, 1, 1.35), (11, 7, 5)[w.lod], 'oldwood').tint(w.tn(1, .16, (1.05, 1, .95))[0]))
    for a, b in (((-hx + .1, -hy + .1), (hx - .1, -hy + .1)), ((hx - .1, -hy + .1), (hx - .1, hy - .1)), ((-hx + .1, -hy + .1), (-hx + .1, hy - .1))):
        a, b = np.array(a), np.array(b); n = round(np.linalg.norm(b - a) / 1.25); q = [a + (b - a) * i / n for i in range(n + 1)]
        for i, e in enumerate(q): lg((*e, z1 - .25), (*e, z1 + 1.02), .058)
        for i, (e, f) in enumerate(zip(q[:-1], q[1:])):
            lg((*e, z1 + .95), (*f, z1 + .95), .050); lg((*e, z1 + .16), (*f, z1 + .16), .040)
            if not (st.k == 'H' and g.random() < .3): lg((*e, z1 + .20), (*f, z1 + .90), .032); lg((*e, z1 + .90), (*f, z1 + .20), .032)
    with w.at(.3, hy + .72, 0, 180): stair(w, 1.5, .03, z1, .72, (False, False), n=5)
    with w.at(-1.3, .55, z1, 180): bench(w, 1.7, back=True)
    with w.at(hx - .75, hy - .30, z1): sign(w, 'ฟังเสียงป่า', .001, .001) if False else None; [post(w, x, 0, 0, .72, .06, False, False) for x in (-.35, .35)]
    with w.at(hx - .75, hy - .36, z1 + .92, 0, -22): sign(w, 'ฟังเสียงป่า', 1.05, .34)
    R_ = [(-1.9, -2.6, .55, 1.5, 1.1, 1.2), (-.4, -2.8, .45, 1.4, 1.0, .95), (1.2, -2.7, .55, 1.7, 1.1, 1.25), (2.7, -2.4, .40, 1.1, 1.0, .9), (-3.0, -1.6, .35, .9, 1.0, .8), (3.05, -.9, .35, .8, 1.1, .8), (.4, -3.5, .22, 1.0, .8, .5), (-1.4, -3.6, .22, .9, .8, .5), (2.1, -3.4, .2, .8, .7, .45)]; [w.add(rock(80 + i, (7, 4, 2)[w.lod] if a > 1. else (5, 3, 2)[w.lod], .86, .20, 'riverstone', (a, b, c)).mv(x, y, z)) for i, (x, y, z, a, b, c) in enumerate(R_)]
    waterfall(w, -.98, -.52, -2.55, 1.0, .12, 4, .55); waterfall(w, .12, .55, -2.6, .95, .12, 5, .6); pool(w, .05, -3.45, 2.75, 1.0, .13, 6); m = 7; s = .15 + .2 * g.random(m); stones(w, np.c_[(g.random(m) - .5) * 5, -4.0 + .9 * g.random(m), np.full(m, .1)], np.c_[s * 1.2, s, s * .7])
    moss(w, [(x + g.normal() * .25, y + g.normal() * .2, z + c * .47) for x, y, z, a, b, c in R_ for _ in range(4)], .20, flat=.3); ferns(w, [(-2.6, -2.2, .5), (.5, -2.2, .7), (2.0, -2.1, .5), (3.0, -1.6, .3), (-2.9, .6, 0), (2.95, .7, 0)], .5, ('fern', 'fern', 'taro')); lantern(w, -hx + .1, -hy + .02, z1 + 1.55, .10, True, LAMP(w)); lg((-hx + .1, -hy + .1, z1 + 1.0), (-hx + .1, -hy + .1, z1 + 1.62), .035); w.beam((-hx + .1, -hy + .16, z1 + 1.58), (-hx + .1, -hy - .10, z1 + 1.58), .035, .035)
    growth(w, np.c_[(g.random(16) - .5) * 2 * hx, np.full(16, -hy), np.full(16, z1)], (.2, .8)); debris(w, 2.0, 2.6, 5, .5); return fin(w, .004 if st.k == 'N' else None, lean=(.0, -.02), H=2.4, col=(2.8, -1.9, 1.9, .5))
# ================================================================== the forest monastery of Wat Umong (respectful: huts, boards and paths only)
def tree(w, x, y, h=4.2, r=.16, seed=0, crown=True, leanx=.0):
    """slim forest tree: bark trunk with root flare, a few boughs and leaf sprays"""
    g = np.random.default_rng(seed + 50); n = (11, 6, 4)[w.lod]; u = np.linspace(0, 1, n); k = w.st.pick(1, 1, 1.25); P = np.c_[x + leanx * u + .10 * np.sin(u * 4 + seed), y + .08 * np.sin(u * 3 + seed * 2), u * h]; R = r * k * np.interp(u, [0, .06, .16, .6, 1], [1.75, 1.25, 1., .72, .16]); w.add(tube(P, R, (14, 8, 5)[w.lod], 'bark'))
    for a in range(5): b = a * 1.26 + seed; w.add(tube([(x + math.cos(b) * r * .6, y + math.sin(b) * r * .6, .30), (x + math.cos(b) * r * 1.9, y + math.sin(b) * r * 1.9, .07), (x + math.cos(b) * r * 3.6, y + math.sin(b) * r * 3.6, .0)], np.array([.45, .32, .08]) * r * k, 7, 'bark')) if w.lod < 2 else None
    if not crown: return P
    B = []; m = w.st.pick(10, 7, 5)
    for i in range(m):                                                          # boughs that fork into twigs; the leaves sit in sprays at the twig ends
        t = .50 + .48 * i / (m - 1); p = np.array([np.interp(t, u, P[:, j]) for j in range(3)]); a = i * 2.4 + seed; L = (1.30 - .75 * (t - .5)) * (.8 + .4 * g.random()); d = np.array([math.cos(a), math.sin(a), .55]); tip = p + d * L * [1, 1, .85]; mid_ = p + d * L * .5 + [0, 0, .03]; q = np.array([p, mid_, tip]); w.add(tube(catmull(q, 3), np.linspace(.30, .10, 7) * r * k, 6, 'bark') if w.lod < 2 else tube(q, np.array([.3, .2, .1]) * r, 4, 'bark')); B.append(tip)
        for o, sd in ((mid_, 1), (mid_, -1), (p + d * L * .78, 1), (p + d * L * .78, -1))[:4 if w.lod < 2 else 2]:
            c_ = np.array([math.cos(a + sd * .85), math.sin(a + sd * .85), .35 + .4 * g.random()]) * L * (.30 + .18 * g.random()); e = o + c_; B.append(e)
            if w.lod < 2: w.add(tube([o, o + c_ * .55 + [0, 0, .03], e], np.array([.13, .09, .04]) * r * k, 4, 'bark', cap=False))
    B += [P[-1], P[-1] + [.1, .05, .22], P[-1] + [-.12, .06, .10]]; B = np.array(B); c = (30, 10, 5)[w.lod]; C = np.repeat(B, c, 0) + g.normal(size=(len(B) * c, 3)) * [.17, .17, .13]; n = len(C)
    if w.k == 'H': e = g.random(n) < .22; C = C[e]; n = len(C)
    if n: leaves(w, C, g.random(n) * 360, -50 + 70 * g.random(n), (.15 + .09 * g.random(n)) * w.st.pick(1, 1, 1.7) * (1, 1.7, 2.7)[w.lod], leafp(1, .52, .8, .35, 1), w.st.pick((.55, .70, .42), (.52, .46, .32), (.75, 1.0, .72)))
    return P
@asset('ForestMeditationHut', 'Wat Umong', 'กุฏิไม้ในป่า วัดอุโมงค์')
def mkkuti(st):
    """kuti of the forest monastery: one small room on posts, porch to sit on, a mat, an umbrella, a water jar, a swept yard"""
    w = W(st, 71, t=(1.05, 1., .94)); g = w.g; k = w.th; z1 = 1.25; hx, hy, yf = 1.45, 1.95, -.65; zr = z1 + st.pick(3.55, 3.5, 3.95); p = st.pick(.80, .78, .98); xo = hx + .72; un = gableroof(w, xo, xo, zr, zr - xo * p, zr - xo * p, -hy - .62, hy + .55, 'tile', .06, .8, .42, .18, 5); top = lambda x, y=0: un(x) - .02; w.top, w.hx, w.hy, w.z1, w.yf = top, hx, hy, z1, yf
    xs, ys = (-hx + .09, 0, hx - .09), (-hy + .09, yf + .08, hy - .09)
    for x in xs:
        for y in ys: post(w, x, y, 0, top(x) - .02 if x else (z1 - .2 if y > -hy + .2 else z1 - .2), .16, True)
    deck(w, -hx, hx, -hy, hy, z1, .15, .028, 'x', .5, None); [w.beam((-hx - .15, y, z1 - .23), (hx + .15, y, z1 - .23), .09 * k, .17 * k) for y in ys]; [w.beam((x, -hy - .45, top(x) - .05), (x, hy + .4, top(x) - .05), .09 * k, .13 * k) for x in (xs[0], xs[2])]; [w.beam((-hx - .1, y, top(hx) - .06), (hx + .1, y, top(hx) - .06), .08 * k, .13 * k) for y in ys]
    zt = lambda x: top(x) - z1 - .02; D_ = (-.10, .75)
    with w.at(0, yf, z1): boards(w, -hx, hx, .02, zt, [(D_[0], D_[1], 0, 1.85), (-1.1, -.45, .8, 1.5)], bw=.17); door(w, *D_, 0, 1.85, (80,), 'board'); window(w, -1.1, -.45, .8, 1.5, (120, 125), 'board', 3); w.box((0, -.02, top(hx) - z1 - .05), (2 * hx, .05, .10))
    for s in (1, 3):
        with w.side(s, hx, hy, z1): a, b = (yf, hy) if s == 1 else (-hy, -yf); c = (a + b) / 2; boards(w, a, b, .02, zt(hx), [(c - .45, c + .45, .8, 1.5)], bw=.17); window(w, c - .45, c + .45, .8, 1.5, (115, 120), 'board', 4); w.box((c, -.02, .07), (b - a, .05, .10))
    with w.side(2, hx, hy, z1): boards(w, -hx, hx, .02, zt, [(-.4, .4, .8, 1.5)], bw=.17); window(w, -.4, .4, .8, 1.5, (120, 125), 'board', 3)
    with w.at(0, -hy + .09, z1): gabfill(w, hx - .1, top(hx) - z1, zt, 'sun')
    for x in (-hx + .07, hx - .07): rail(w, (x, -hy + .08, z1), (x, yf, z1), .55, 'mid', 1.4, ends=(False, True))
    rail(w, (-hx + .07, -hy + .08, z1), (.10, -hy + .08, z1), .55, 'mid', 1.4)
    with w.at(.75, -hy - .95, 0): stair(w, .85, .02, z1, .95, (False, True), 'mid')
    with w.at(-.75, -1.28, z1): w.box((0, 0, .004), (1.15, .75, .008), m='weave', t=(1, .85, .7), b=0); cushion(w, 0, 0, .008, .42, st.pick((.72, .42, .16), (.42, .28, .14), (.95, .62, .25)), 0, .07)
    jar(w, -hx - .35, -hy + .35, 0, .24, .46); dipper(w, -hx - .35, -hy + .35, .52, 30); lantern(w, .95, -hy - .15, top(.95) - .05, .11, True, st.pick((.95, .9, .78), (.95, .72, .35), (1., .8, .45))); sandals(w, .75, -hy - 1.35, 0, 0, 1)
    with w.at(hx + .02, -.2, 0): broom(w, (.03, .1, 1.35), (.28, -.05, .02))
    w.add(pole((-1.25, -hy + .16, z1 + .02), (-1.32, -hy + .20, z1 + 1.05), .012, 6, 0, w.lod, 'oldwood'), lathe([(.014, 0), (.045, .10), (.040, .55), (.010, .72)], 10, 'cloth').tint(st.pick((.75, .42, .18), (.4, .27, .15), (.95, .6, .25))).mv(-1.30, -hy + .19, z1 + .18))
    m = 46; a = g.random(m) * 6.28; r = 2.0 + 1.6 * g.random(m); litter(w, np.c_[np.cos(a) * r, np.sin(a) * r * 1.2, np.full(m, .012)], .11); ferns(w, [(-1.9, 1.4, 0), (1.95, 1.0, 0), (-1.2, 2.3, 0), (1.1, 2.4, 0)], .5, ('fern',)); growhouse(w, 22); debris(w, 1.9, -2.6, 5, .6); return fin(w, lean=(.02, -.01), sag=.16, H=5, col=(-2.1, 2.2, 2.4, .7))
@asset('ForestSignBoards', 'Wat Umong', 'ป้ายคติธรรมในป่า')
def mksigns(st):
    """hand-lettered boards on two trees and a stake along the forest path"""
    w = W(st, 72, t=(1.1, 1.05, .98)); g = w.g; H = st.k == 'H'; P1 = tree(w, -1.35, .25, 4.3, .17, 1, leanx=.10); P2 = tree(w, 1.25, .45, 3.9, .14, 4, leanx=-.12); at = lambda P, z: (np.interp(z, P[:, 2], P[:, 0]), np.interp(z, P[:, 2], P[:, 1])); lc = st.pick((1, .97, .88), (.95, .9, .78), (1., .95, .84))
    def board(P, z, t, L, h, r, tilt, off=0.):
        x, y = at(P, z)
        with w.at(x + off, y - r * st.pick(1, 1, 1.3) - .030 * w.th, z, w.g.normal() * 4, 0, tilt):
            n = 25 if not w.lod else 7; u = np.linspace(-1, 1, n); e = .10 * h; q = np.random.default_rng(int(z * 100)); top = h / 2 + e * vnoise(np.c_[u * 3, 0 * u, 0 * u + z], 1., 3, 2) * st.pick(1, 1.6, .3); bot = -h / 2 + e * vnoise(np.c_[u * 3, 0 * u + 9, 0 * u + z], 1., 3, 2) * st.pick(1, 1.6, .3); w.add(prism(np.r_[np.c_[u * L / 2, bot], np.c_[u * L / 2, top][::-1]], .034 * w.th, .006 * st.bev, 'oldwood').uvswap().tint(w.tn(1, .15, (1.25, 1.12, .98))[0]))    # one sawn slab with waney edges
            word(w, t, min(h * .60, L * .82 / LET[t][4]), 0, 0, -.017 * w.th - .0025, lc); [w.add(lathe([(.010, 0), (.009, .005), (.001, .008)], 7, 'steel', cap=False).rot('x', 90).mv(s * .06, -.017 * w.th, h * .30)) for s in (-1, 1)] if w.mk(0) else None
        a = np.linspace(0, 2 * np.pi, 13)[:-1]
        for dz in (-.05, .06): w.add(sweep(np.c_[x + np.cos(a) * r * 1.08 * st.pick(1, 1, 1.25), y + np.sin(a) * r * 1.08 * st.pick(1, 1, 1.25), z + dz + .012 * np.sin(a * 2)], circ(.008, 5), 'straw', closed=True))
    board(P1, 2.12, 'ใจสงบ', 1.05, .36, .165, 2.0); board(P1, 1.62, 'หายใจ', .92, .30, .17, -3., .06); board(P2, 1.86, 'ปล่อยวาง', 1.12, .34, .135, -2. if not H else 11., -.04)
    for x in (-.52, .52): w.add(pole((x * .8, -.42, 0), (x * .8, -.42, 1.12), .042 * w.th, 9, 0, w.lod, 'oldwood').tint((.9, .86, .8)))
    with w.at(0, -.42 - .07 * w.th, .88, 0, -8): sign(w, 'เดินช้า ๆ', 1.15, .34, frame=False, boards_=1, lc=lc)
    with w.at(0, -.42 - .06 * w.th, .47, 0, -8): sign(w, 'ฟังเสียงป่า', 1.0, .26, frame=False, boards_=1, lc=lc)
    stones(w, [(-.42, -.45, .05), (.42, -.46, .05), (-.95, -.25, .06), (1.7, .1, .08), (-1.9, .0, .07)], [(.26, .22, .16), (.24, .22, .15), (.35, .3, .2), (.45, .35, .26), (.4, .34, .22)], n=4); ferns(w, [(-1.75, .55, 0), (1.65, .75, 0), (-.95, .6, 0), (.75, .3, 0)], .45, ('fern', 'fern', 'taro')); m = 60; litter(w, np.c_[(g.random(m) - .5) * 4.2, (g.random(m) - .5) * 2.0, np.full(m, .012)], .10); moss(w, np.c_[at(P1, .3)[0] + g.normal(size=16) * .16, at(P1, .3)[1] - .16 + 0 * g.random(16), .1 + .5 * g.random(16)], .08)
    lantern(w, at(P2, 2.55)[0] - .42, at(P2, 2.55)[1] - .25, 2.42, .10, True, st.pick((.95, .9, .78), (.95, .72, .35), (1., .8, .45))); w.add(tube([(at(P2, 2.6)[0], at(P2, 2.6)[1], 2.66), (at(P2, 2.6)[0] - .25, .25, 2.62), (at(P2, 2.6)[0] - .44, .18, 2.56)], .016, 6, 'bark'))
    growth(w, np.c_[g.normal(size=(12, 2)) * [1.1, .2] + [0, .3], np.full(12, 3.2)], (.4, 1.6), r=.008); return fin(w, .003, H=5, age=.6)
@asset('ForestPathModule', 'Wat Umong', 'ทางเดินอิฐในป่า วัดอุโมงค์')
def mkpath(st):
    """6 m of old brick path along y: herringbone field heaved by roots, soldier edge, stone kerb, leaves. Ends meet the next module"""
    w = W(st, 73); g = w.g; L, hw = 6., .84; H = st.k == 'H'; bl, bw, bh = (.225, .108, .07) if st.k != 'S' else (.40, .195, .09); e_ = lambda y: np.clip(1 - (np.abs(y) / 3.) ** 6, 0, 1); gz = lambda x, y: .045 + e_(y) * (st.pick(.030, .075, .012) * vnoise(np.stack([np.ravel(x), np.ravel(y), 0. * np.ravel(x)], -1), .9, 3, 3).reshape(np.shape(x))) - .020 * (x / hw) ** 2
    if w.lod == 2: w.box((0, 0, .04), (2 * hw, L, .08), m='brick')
    else:
        U = bw + .008; C, A = [], []                                           # herringbone: pairs of bricks on a stepped lattice
        for i in range(-60, 60):
            for j in range(-14, 14):
                for q in (0, 1): u, v = (i + j * 2 + .0) * U, (i - j * 2) * U; x, y = (u + U, v + U * .5) if q == 0 else (u + U * .5 - U * 0, v + U * 2.0); C.append((x, y)); A.append(0 if q == 0 else 90)
        C = np.array(C); A = np.array(A, float); c45, s45 = math.cos(math.radians(45)), math.sin(math.radians(45)); C = C @ np.array([[c45, s45], [-s45, c45]]); A += 45; k = (np.abs(C[:, 0]) < hw - .10) & (np.abs(C[:, 1]) < L / 2 - bw * .55); C, A = C[k], A[k]; _, u = np.unique(np.round(C, 3), axis=0, return_index=True); C, A = C[u], A[u]
        if w.lod: C, A = C[::2], A[::2]
        n = len(C); no = vnoise(np.c_[C * .9, 0 * C[:, 0]], 1., 12, 2); k = no < st.pick(.52, .26, 9.); C, A, n = C[k], A[k], k.sum(); d = 1e-2; zx, zy = [(gz(C[:, 0] + d * a, C[:, 1] + d * b) - gz(C[:, 0], C[:, 1])) / d for a, b in ((1, 0), (0, 1))]; w.boxn(np.c_[C, gz(C[:, 0], C[:, 1]) + g.normal(size=n) * st.pick(.003, .009, .001) - bh * .25], (bl, bw, bh), rots('x', np.degrees(np.arctan(zy))) @ rots('y', -np.degrees(np.arctan(zx))) @ rots('z', A + g.normal(size=n) * st.pick(1.2, 4, .3)), m='brick', t=(.95, .92, .9), b=.007 * st.bev, j=.26)
    nx, ny = (12, 36) if not w.lod else (4, 10); X, Y = np.meshgrid(np.linspace(-1.55, 1.55, nx + 1), np.linspace(-L / 2, L / 2, ny + 1), indexing='ij'); Z = np.where(np.abs(X) < hw, gz(X, Y) + .004 - .022, .055 + .05 * e_(Y) * vnoise(np.stack([X, Y, 0 * X], -1).reshape(-1, 3), 1.1, 8, 3).reshape(X.shape) + .03) ; Z[[0, -1]] = 0.; q = grid(np.stack([X, Y, np.maximum(Z, 0)], -1), 'soil', np.stack([X, Y], -1)); w.add((q if normals(q)[:, 2].sum() > 0 else q.flip()).tint((.85, .82, .72)))
    y = np.arange(-L / 2 + .06, L / 2 - .02, bw + .012)
    for s in (-1, 1):
        if w.lod < 2: kp = np.ones(len(y), bool) if not H else g.random(len(y)) > .18; w.boxn(np.c_[np.full(len(y), s * (hw - .03)), y, np.full(len(y), .055)][kp], (bl, bw, bh), rots('z', g.normal(size=len(y)) * st.pick(1., 5, .2))[kp], m='brick', t=(.8, .78, .76), b=.007 * st.bev, j=.22)
        n = st.pick(17, 15, 10); e = np.linspace(-L / 2, L / 2, n + 1); c = (e[1:] + e[:-1]) / 2; stones(w, np.c_[s * (hw + .20) + g.normal(size=n) * .015, c, np.full(n, .085)], np.c_[.20 + .06 * g.random(n), (e[1:] - e[:-1]) * .99, .16 + .07 * g.random(n)], sq=.72, spin=False, rough=.10, n=(4, 2, 1)[w.lod]); C = np.c_[s * (hw + .08 + .05 * g.random(22)), (g.random(22) - .5) * L * .96, np.full(22, .085)]; moss(w, C, .085, flat=.3); ferns(w, [(s * (1.22 + .15 * g.random()), v + g.normal() * .3, .07) for v in (-2.0, -.4, 1.5)], .36, ('fern', 'fern', 'bush'))
    m = 170 if not w.lod else 40; x = g.normal(size=m) * .9; k = np.abs(x) < 1.45; x = x[k]; v = (g.random(m)[k] - .5) * L * .98; litter(w, np.c_[x, v, np.where(np.abs(x) < hw + .05, gz(x, v) + .030, np.where(np.abs(x) < hw + .33, .20, .115))], .095)
    if st.k != 'S': u = np.linspace(-1, 1, 14); w.add(tube(np.c_[u * 1.45, .9 + .5 * u + .15 * np.sin(u * 5), .085 + .035 * np.cos(u * 3) - .06 * np.abs(u) ** 3], st.pick(.030, .055, 0) * np.linspace(1.3, .5, 14), 8, 'bark')); w.add(tube(np.c_[u * -1.4, -1.5 + .35 * u + .1 * np.sin(u * 6), .08 + .03 * np.cos(u * 3) - .06 * np.abs(u) ** 3], st.pick(.022, .045, 0) * np.linspace(1.2, .4, 14), 8, 'bark'))
    if H: w.add(lathe([(.05, 0), (.05, .02), (.035, .035), (.035, .10), (.05, .12)], 10, 'clayjar').mv(1.12, -.9, .16), lathe([(.012, .12), (.017, .145), (.001, .19)], 8, 'glow').mv(1.12, -.9, .16))
    else:
        for y_ in (-1.6, 1.6): w.add(lathe([(.055, 0), (.055, .30), (.075, .32), (.075, .35), (.001, .42)], 10, 'concrete').mv(-1.25, y_, .05), lathe([(.050, .335), (.05, .345)], 10, 'glow' if st.k == 'S' else 'glass', cap=False).mv(-1.25, y_, .05))
    return fin(w, 0, age=.8)
