"""trees and plants rebuilt from photographs. The skeleton tools (scaffold, space colonisation, pipe model, bole, cloth) come from a_nature.py;
new here: crowns built of boughs -> domes -> twigs, foliage as whole sprays at true leaf scale (t_naturer.py), clump cards for the far levels,
light worked out from the real leaf area above every card."""
import numpy as np, math, os
from .geo import *
from .assets import asset, REG
from .a_nature import *
from .a_nature import L3, lerp, cramp, ortho, cards, ribbons, sheetleaf, bendy, place, ptube, smooth, wander, hermite, Tree, softwood, snag, openness, barktint, leafspots, near, inlobes, hangers, hang, ferns, bole, robe, rootrun, ring, spine, breaks, epiphytes, shelf, broad, props, strands, skinof, fallen, petals, raceme, UP, SUN, GR, tile
from . import a_nature as AN
from . import t_naturer as TN
from . import sdf as SDF
from .a_nature import solid, barkuv, trunkskin
from . import foam as WF
from .t_nature import CELL
rng = np.random.default_rng
def crownof(g, n, z0, z1, prof, r, flat=.62, ja=.35, inner=.35, jz=.02, a0=0.):
    """n boughs on a spiral between the heights z0 and z1 (share of the tree); prof: (share of the crown height, radius of the crown); some sit inside"""
    k = np.arange(n) + .5; u = (k / n) ** .92; a = a0 + k * 2.39996 + g.uniform(-ja, ja, n); R = np.interp(u, *zip(*prof)) - r * .62; R = np.maximum(R, 0) * np.where(g.random(n) < inner, g.uniform(.25, .62, n), g.uniform(.82, 1.12, n)); s = r * g.uniform(.74, 1.24, n); return np.stack([np.cos(a) * R, np.sin(a) * R, z0 + (z1 - z0) * u + g.uniform(-jz, jz, n), s, s * g.uniform(.82, 1.12, n), s * flat * g.uniform(.85, 1.2, n)], 1)
# ------------------------------------------------------------------ crown: boughs, domes, twigs
def domes(g, B, n, r, flat=.5, up=.35, spread=.85, jr=.22, low=-.15):
    """every bough B (x, y, z, rx, ry, rz) carries n shallow domes of leaves on its upper side"""
    o = []
    for b in B:
        m = max(2, int(round(n * (b[3] * b[4]) / np.mean(B[:, 3] * B[:, 4])))); k = np.arange(m) + .5; z = 1 - (1 - low) * k / m; a = k * 2.39996 + g.uniform(0, 6.28); s = np.sqrt(np.maximum(1 - z * z, 0)); d = np.stack([s * np.cos(a), s * np.sin(a), z], 1) + g.normal(0, .13, (m, 3)); q = b[:3] + d * b[3:6] * spread; rr = r * g.uniform(1 - jr, 1 + jr, m); o.append(np.c_[q, rr, rr * g.uniform(.85, 1.15, m), rr * flat * g.uniform(.85, 1.2, m)])
    return np.concatenate(o)
def shellpts(g, C, dens, low=.05, thick=.25):
    """growth targets in the upper shell of every dome"""
    o = []
    for c in C: n = max(5, int(dens * c[3] * c[4])); d = nz(g.normal(0, 1, (n * 3, 3))); d = d[d[:, 2] > low - .25 * g.random(len(d))][:n]; o.append(c[:3] + d * (1 - thick * g.random((len(d), 1))) * c[3:6])
    return np.concatenate(o)
def light(pos, area, vox=.9, k=.5):
    """0..1 light at every card: open sky and sun, both dimmed by the leaf area above"""
    q = np.array(pos, float); out = 0
    for s, w in ((None, .45), (SUN, .55)):
        p = q.copy()
        if s is not None: p[:, :2] -= p[:, 2:] * (s[:2] / s[2])
        lo = p.min(0) - vox; i = ((p - lo) / vox).astype(int); n = i.max(0) + 2; C = np.zeros(n); np.add.at(C, tuple(i.T), np.broadcast_to(area, (len(q),)) / vox ** 2); S = np.zeros(n)
        for z in range(n[2] - 2, -1, -1): a = S[:, :, z + 1] + C[:, :, z + 1]; b = np.pad(a, 1); S[:, :, z] = .6 * a + .1 * (b[:-2, 1:-1] + b[2:, 1:-1] + b[1:-1, :-2] + b[1:-1, 2:])
        out = out + w * np.exp(-k * (S + C * .3)[tuple(i.T)])
    return out / max(np.quantile(out, .98), 1e-3)
def tone(st, g, pos, area, seed, vox=.9, lo=(.40, .48, .44), hi=(1.12, 1.08, .90), k=.55, var=.045, warm=.18, yellow=.14, clump=1., gamma=.8):
    """tint of a card: deep in the crown dark and cool, outside light and warm; slow drifts of colour from bough to bough"""
    if len(pos) == 0: return np.ones((0, 3))
    if st.k == 'H': lo, hi, yellow = np.asarray(lo) * 1.1, np.asarray(hi) * .95, 0
    l = np.clip(light(pos, area, vox, k), 0, 1) ** gamma; c = np.asarray(lo) + (np.asarray(hi) - np.asarray(lo)) * l[:, None]; a, b = vnoise(pos, .22, seed + 5, 2), vnoise(pos, .75, seed + 9, 2); c = c * (1 + (a * warm + b * warm * .6)[:, None] * np.array([1.1, .55, -.1]) * clump) * (1 + g.normal(0, var, len(pos)))[:, None]; y = yellow * sstep(.35, .9, a * .6 + b * .8); return np.clip(c * (1 + y[:, None] * np.array([1.2, .45, -.5])), .05, 1.35)
def sprays(st, T, C, near_, far, n, seed=0, up=.25, outw=.55, wild=.40, face=(.85, .60, .34), droop=.24, arch=.26, rmax=.03, jit=.25, tipw=3., fill=.5, skip=None, far1=.80, n1=.30, n2=.125, far2=1.12, s0=1., tap=(.55, 1, 1), dark=.86, res=None, low=None, coh=.80, inner=.55, under=.62, big=1., kite=None, jn=.45, **tk):
    """whole twigs at true scale on the thin wood. near_: cells for level 0, far: clump cell for the levels 1 and 2 (fewer, larger pictures, same leaf area). skip: (x, y, z, r) of dead boughs that stay bare"""
    g = rng(seed + 77); cells_ = near_ if st.lod == 0 else (far if isinstance(far, list) else [far]); m = int(n * L3(st, 1, n1, n2)); p, d = leafspots(T, rmax * L3(st, 1, 1.6, 2.6), m, jit=jit * L3(st, 1, 1.4, 2.), tipw=tipw)
    if len(p) == 0: return Part()
    if low is not None: k = p[:, 2] > low; p, d = p[k], d[k]
    if skip is not None and len(skip): k = (np.linalg.norm(p[:, None] - skip[None, :, :3], axis=2) > skip[None, :, 3]).all(1); p, d = p[k], d[k]
    bg = 1.
    if big > 1: z0_, z1_ = np.quantile(C[:, 2], [.10, .42]); bg = 1 + (big - 1) * (1 - sstep(z0_, z1_, p[:, 2])); k = g.random(len(p)) < bg ** -1.7; p, d, bg = p[k], d[k], bg[k]      # lowest clouds: larger leaves, fewer of them
    _, o, dn = near(p, C); k = g.integers(0, len(cells_), len(p)); M0 = np.array([TN.SIZE[c] for c in cells_])[k] * L3(st, s0, s0 * far1, s0 * far2); z = M0 * g.uniform(.78, 1.16, len(p)) * bg; cc = np.array([*np.median(C[:, :2], 0), np.quantile(C[:, 2], .15)]); oc = nz((p - cc) * [1, 1, 1.2] + 1e-6); y = nz(d * .75 + o * outw + UP * up + g.normal(0, wild, (len(p), 3)) * .7); nr = nz(UP * face[0] + (o * .5 + oc * .5) * face[1] * 1.15 + g.normal(0, face[2] * jn, (len(p), 3))); ch = np.where(g.random(len(p)) < .86, coh, .15)[:, None]; y = nz(y - nr * (y * nr).sum(1, keepdims=True) * ch + nr * .12); q = p - y * z[:, None] * .22; t = tone(st, g, q + y * z[:, None] * .5, z * z * fill * st.pick(1, .5, 1), seed, **tk) * L3(st, 1, .96, .86); a_, b_ = st.pick(inner, .5 + .5 * inner, 1), st.pick(under, .5 + .5 * under, 1); t = t * ((a_ + (1 - a_) * sstep(.45, 1.0, dn)) * (b_ + (1 - b_) * sstep(-.45, .45, o[:, 2])))[:, None]; r = res or L3(st, (3, 3), (3, 2), (2, 2))   # few large cards shade each other less
    if kite: return join([kites(st, c, p[k == i] - y[k == i] * z[k == i][:, None] * .10, y[k == i], nr[k == i], z[k == i], t[k == i], g, dark=dark, **kite) for i, c in enumerate(cells_)])
    return join([cards(st, c, q[k == i], y[k == i], nr[k == i], z[k == i], t[k == i], g, droop * L3(st, 1, 1.3, 1.4), arch * L3(st, 1, 1.3, 1.), tap=tap, dark=dark, res=r, sad=L3(st, .17, .30, .30) if r == (2, 2) else 0.) for i, c in enumerate(cells_)])
def inwind(g, p, link, least):
    """blossom for a crown: takes single cards away that hang in the air beside it (groups with less than `least` of all cards and no other card within `link` metres), then crosses every card with a second one round the same twig, so that no
    twig turns into a line or a flat plate from any side. p: cards of two triangles"""
    V = p.v.reshape(-1, 4, 3); n = len(V); c = V.mean(1); D = ((c[:, None] - c[None]) ** 2).sum(2) < link ** 2; lab = np.arange(n)
    while True:
        m = np.where(D, lab[None], n).min(1)
        if (m == lab).all(): break
        lab = m
    k = np.bincount(lab, minlength=n)[lab] >= max(3, least * n); V = V[k]; n = len(V); q = p.cp(); C = p.c.reshape(-1, 4, 3)[k]; F = np.arange(n * 4).reshape(-1, 4)[:, p.f[0] % 4]; U = p.uv.reshape(-1, 4, 2)[k]
    b, t = (V[:, 0] + V[:, 2]) / 2, (V[:, 1] + V[:, 3]) / 2; y = nz(t - b); a = np.radians(g.uniform(66, 114, n))[:, None]; tw = lambda w: w * np.cos(a) + np.cross(y, w) * np.sin(a); w0, w1 = tw((V[:, 2] - V[:, 0]) / 2), tw((V[:, 3] - V[:, 1]) / 2); X = np.stack([b - w0, t - w1, b + w0, t + w1], 1)
    return Part(np.r_[V, X].reshape(-1, 3), np.r_[F, F + n * 4], np.r_[U, U], p.m[0], np.r_[C, C].reshape(-1, 3))
FINE = dict(res=(2, 2), far1=.85, n1=.30, far2=1.92, n2=.058)                    # small sprays: many flat cards near, sprays of twice and four times the size far away
MIST = dict(res=(2, 2), far1=.85, n1=.22, far2=1.85, n2=.052)                    # the same for cards of .36 m; far cells .74 m
def kites(st, cell, pos, dr, nr, side, tint, g, fold=.42, droop=.22, dark=.80, slim=(.80, 1.12)):
    """small sprays that stand on a corner of their picture: foot, two wings, tip. The wings hang from the middle line like the two halves of a real frond, so a card is never flat, has no
    straight cut edge and does not turn into a line from any side. Two triangles, each with its own light. side: length of the side of the cell in m"""
    n = len(pos)
    if n == 0: return Part()
    sh, x0, y0, w, h = CELL[cell]; y0 = 1 - y0 - h; e = .004 * w; Y = nz(np.broadcast_to(dr, (n, 3)) + 1e-9); Z = ortho(np.broadcast_to(nr, (n, 3)) + g.normal(0, 1e-3, (n, 3)), Y); X = np.cross(Y, Z); L = np.broadcast_to(side, (n,)) * 1.414; W = L * .5 * g.uniform(*slim, n); f = fold * g.uniform(.5, 1.6, n); d = droop * g.uniform(.2, 1.7, n); fl = g.random(n) < .5
    at_ = lambda a, b, c: pos + X * np.reshape(a, (-1, 1)) + Y * np.reshape(b, (-1, 1)) + Z * np.reshape(c, (-1, 1)); c_, s_ = np.cos(f) * W, np.sin(f) * W; r = [g.uniform(.44, .58, n) for _ in (0, 1)]
    V = np.stack([at_(0 * L, 0 * L, 0 * L), at_(c_, r[0] * L, -s_ - d * L * .25), at_(0 * L, L * (1 - d * d * .4), -d * L), at_(-c_, r[1] * L, -s_ - d * L * .25)], 1); u0, u1 = x0 + e, x0 + w - e; v0, v1 = y0 + e, y0 + h - e; R_, L_ = np.array([u1, v0]), np.array([u0, v1]); A, B = np.where(fl[:, None], L_, R_), np.where(fl[:, None], R_, L_); O = np.broadcast_to([u0, v0], (n, 2)); T_ = np.broadcast_to([u1, v1], (n, 2))
    i = np.arange(n)[:, None] * 4; F = np.stack([i + [0, 1, 2, -9], i + [0, 2, 3, -9]], 1).reshape(-1, 4); F[:, 3] = -1; U = np.stack([np.stack([O, A, T_, T_], 1), np.stack([O, T_, B, B], 1)], 1).reshape(-1, 4, 2)
    return Part(V.reshape(-1, 3), F, U, mid(sh), (np.broadcast_to(tint, (n, 3))[:, None] * np.array([dark, 1., 1., 1.])[None, :, None]).reshape(-1, 3).copy())
def bare(st, T, n, size, seed, rlo=.004, rhi=.03, tint=(1, 1, 1), up=.2, zmin=2.):
    """dead twigs that stick out of the crown"""
    n = int(n * L3(st, 1, .3, 0)); g = rng(seed + 5); p, d = leafspots(T, rhi, n * 2, jit=.05, tipw=6.)
    if not len(p): return Part()
    p, d = p[p[:, 2] > zmin][:n], d[p[:, 2] > zmin][:n]; m = len(p); return cards(st, 'twigs', p, nz(d + UP * up + g.normal(0, .35, (m, 3))), g.normal(0, 1, (m, 3)), size * g.uniform(.6, 1.2, m), np.asarray(tint) * g.uniform(.7, 1.1, m)[:, None], g, .05, .05, tap=(1, 1, 1), dark=1.)
def many(st, cells_, pos, dr, nr, size, tint, g, *a, **k):
    """cards that take turns with several pictures"""
    c = g.integers(0, len(cells_), len(pos)); return join([cards(st, n, pos[c == i], dr[c == i], nr[c == i], np.broadcast_to(size, (len(pos),))[c == i], tint[c == i], g, *a, **k) for i, n in enumerate(cells_)])
def forks(T, C, zmin, trunk=0, step=.8, rise=.75, bal=.15, kink=.10, up=.12, enter=.6, ang=(52, 14), fork=34, only=None):
    """boughs to the clouds C (x, y, z, rx, ry, rz): leave the trunk at 40 to 65 degrees, run nearly straight with small kinks and divide by forking. A bough that would have to turn
    back is taken from another place instead, so no loops and no S-curves come up"""
    g = T.g; C = np.asarray(C, float); o = np.argsort(np.linalg.norm(C[:, :2] - T.P[0, :2], axis=1) * .6 - C[:, 2] * .15)
    for c in C[o]:
        t = c[:3] - UP * c[5] * enter; d = t - T.P; L = np.linalg.norm(d, axis=1) + 1e-6; h = np.linalg.norm(d[:, :2], axis=1); u = T.dirs(); an = np.degrees(np.arccos(np.clip((d * u).sum(1) / L, -1, 1))); tr = np.arange(len(L)) < trunk; pen = np.where(tr, np.maximum(np.abs(an - ang[0]) - ang[1], 0) / 14, np.maximum(an - fork, 0) / 14)
        cost = L * (1 + .30 * pen + .22 * pen ** 2) + bal * T.plen() + 5 * np.maximum(rise * h - d[:, 2], 0) + 50 * (T.P[:, 2] < zmin) + 100 * (L < step * .8); cost = cost if only is None else cost + 1e3 * ~np.isin(np.arange(len(L)), only); i = int(np.argmin(cost)); a, e, l = T.P[i], d[i], L[i]; n = max(2, int(round(l / step))); s = np.linspace(0, 1, n + 1); w = g.normal(0, kink * l / n, (n + 1, 3)) * [1, 1, .7]; w[0] = w[-1] = 0
        q = a + e * s[:, None] + UP * (up * l * (s * s - s))[:, None] + w; q[1] += u[i] * l / n * .22 * (n > 2); T.path(q[1:], i)
def limbs(T, m, st, r0=.013, tint=None): return T.tubes(m, L3(st, r0, r0 * 2.0, r0 * 4.5), first=False, nseg=lambda r: int(np.clip(round((3.2 + 34 * r) / (1, 1.5, 2.2)[st.lod]), 3, 24)), tint=tint, sub=st.lod == 0)
# ------------------------------------------------------------------ nothing hangs in the air
_AL = {}
def opaque(k, n):
    """alpha of a cut-out sheet at a quarter of its size, or None for a solid material"""
    if (k, n) not in _AL:
        _AL[k, n] = None; f = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), 'work', 'tex', k, f'T_CM_{k}_{n}_BC.png')
        try:
            if os.path.exists(f):
                import OpenImageIO as oi
                a = oi.ImageBuf(f).get_pixels(oi.FLOAT); q = max(1, a.shape[0] // 1024); _AL[k, n] = a[: a.shape[0] // q * q, : a.shape[1] // q * q, 3].reshape(a.shape[0] // q, q, a.shape[1] // q, q).mean((1, 3)) > .4 if a.ndim == 3 and a.shape[2] == 4 else None
        except Exception: pass
    return _AL[k, n]
def seen(p, k, step):
    """points on everything the eye sees: solid faces everywhere, pictures only where they are opaque. Returns places and face numbers"""
    f = np.where(p.f < 0, p.f[:, [2]], p.f); Q = p.v[f].astype(np.float32); U = p.uv.astype(np.float32).copy(); t3 = (p.f < 0).any(1); U[t3, 3] = U[t3, 2]; n = np.clip(np.ceil(np.maximum(np.linalg.norm(Q[:, 1] - Q[:, 0], axis=1), np.linalg.norm(Q[:, 2] - Q[:, 1], axis=1)) / step).astype(int), 1, 48); X, J = [], []
    for m in np.unique(n):
        j = np.flatnonzero(n == m); t = np.linspace(0, 1, m + 1) if m < 4 else (np.arange(m) + .5) / m; u, v = [q.ravel().astype(np.float32) for q in np.meshgrid(t, t, indexing='ij')]; w = np.stack([(1 - u) * (1 - v), u * (1 - v), u * v, (1 - u) * v], 1)
        for c in np.array_split(j, len(j) * len(w) // 1500000 + 1):
            ok = np.ones((len(c), len(w)), bool)
            for mi in np.unique(p.m[c]):
                a = opaque(k, MATS[mi])
                if a is not None: e = p.m[c] == mi; uv = np.einsum('kc,fcd->fkd', w, U[c[e]]); ok[e] = a[np.clip(((1 - uv[..., 1]) * a.shape[0]).astype(int), 0, a.shape[0] - 1), np.clip((uv[..., 0] * a.shape[1]).astype(int), 0, a.shape[1] - 1)]
            X.append(np.einsum('kc,fcd->fkd', w, Q[c])[ok]); J.append(np.repeat(c, len(w)).reshape(ok.shape)[ok])
    return np.concatenate(X), np.concatenate(J)
class Cells:
    """places sorted into cubes; cubes that touch belong together"""
    def __init__(s, X, cell):
        s.lo = X.min(0) - 2 * cell; s.c = cell; s.N = ((X.max(0) - s.lo) / cell).astype(np.int64) + 4; key = s.key(X); s.k, s.inv = np.unique(key, return_inverse=True); A, B = [], []
        for d in [(x, y, z) for x in (0, 1) for y in (-1, 0, 1) for z in (-1, 0, 1) if (x, y, z) > (0, 0, 0)]: q = s.k + (d[0] * s.N[1] + d[1]) * s.N[2] + d[2]; i = np.searchsorted(s.k, q); i[i >= len(s.k)] = 0; ok = s.k[i] == q; A.append(np.flatnonzero(ok)); B.append(i[ok])
        a, b = np.concatenate(A), np.concatenate(B); L = np.arange(len(s.k))
        while True:
            m = np.minimum(L[a], L[b]); M = L.copy(); np.minimum.at(M, L[a], m); np.minimum.at(M, L[b], m); np.minimum.at(M, a, m); np.minimum.at(M, b, m); M = M[M]
            if (M == L).all(): break
            L = M
        s.L = L
    def key(s, X): q = np.clip(((X - s.lo) / s.c).astype(np.int64), 1, s.N - 2); return (q[:, 0] * s.N[1] + q[:, 1]) * s.N[2] + q[:, 2]
    def at(s, X):
        """number of the body at a place (or beside it), -1 in empty air"""
        o = np.full(len(X), -1)
        for d in [(0, 0, 0)] + [(x, y, z) for x in (-1, 0, 1) for y in (-1, 0, 1) for z in (-1, 0, 1) if (x, y, z) != (0, 0, 0)]: q = s.key(X + np.array(d) * s.c); i = np.minimum(np.searchsorted(s.k, q), len(s.k) - 1); w = (o < 0) & (s.k[i] == q); o[w] = s.L[i[w]]
        return o
def moor(st, T, o, m, tint=(.8, .8, .8), crumb=None, cell=None, rmin=None, most=900):
    """last step of every tree. What hangs in the air is looked for in what the eye really sees (the opaque part of the pictures): a cluster gets the thin branch that carries it, along the skeleton of the
    tree down to wood that is modelled; crumbs are left out"""
    p = join(o); cell = cell or L3(st, .052, .11, .22); crumb = crumb or L3(st, .20, .5, 1.1); rmin = rmin or L3(st, .0045, .009, .020); X, J = seen(p, st.k, cell * .75); C = Cells(X, cell); lab = C.L[C.inv]; base = np.unique(lab[X[:, 2] < .08]); fly = ~np.isin(lab, base)
    if not fly.any(): return p
    u, inv, cnt = np.unique(lab[fly], return_inverse=True, return_counts=True); Y, F_ = X[fly], J[fly]; lo, hi = np.full((len(u), 3), 1e9), np.full((len(u), 3), -1e9); np.minimum.at(lo, inv, Y); np.maximum.at(hi, inv, Y); ext = np.linalg.norm(hi - lo, axis=1); big = np.argsort(-ext); big = big[ext[big] > crumb][:most]
    own = np.isin(C.at(T.P), base) | (T.r > .06); done = own.copy(); ties = []; od = np.argsort(inv, kind='stable'); st_ = np.r_[0, np.cumsum(cnt)]; sel = np.zeros(len(u), bool)
    for q in big:
        Z = Y[od[st_[q]:st_[q + 1]]]; Z = Z[:: max(1, len(Z) // 60)]; c = Z.mean(0); near_ = np.argsort(np.linalg.norm(T.P - c, axis=1))[:60]; D = np.linalg.norm(T.P[near_][:, None] - Z[None], axis=2); a, b = np.unravel_index(D.argmin(), D.shape); i = int(near_[a]); way = [i]
        if D[a, b] > 1.2: continue
        while not done[way[-1]] and T.par[way[-1]] >= 0 and len(way) < 90: way.append(int(T.par[way[-1]]))
        if not done[way[-1]] and T.par[way[-1]] >= 0: continue
        if own[way[-1]] and T.par[way[-1]] >= 0: way.append(int(T.par[way[-1]]))      # one step further, into the wood
        way = np.array(way); way = way[np.unique(np.r_[np.arange(0, len(way), L3(st, 1, 2, 3)), max(len(way) - 2, 0), len(way) - 1])]
        sel[q] = True; done[way] = True; P = T.P[way]; r = np.maximum(T.r[way], rmin) * np.linspace(.7, 1.1, len(way)); e = Z[b]
        if D[a, b] > .02: P = np.r_[[e], P]; r = np.r_[rmin * .6, r]
        if len(P) < 2: P = np.r_[P, [P[0] - UP * .05]]; r = np.r_[r, r[-1]]
        ties.append(ptube(P[::-1], np.minimum(r, .05)[::-1], 3, m, np.tile(np.asarray(tint, float), (len(P), 1))))
    free = np.zeros(len(p.f), bool); free[F_[~sel[inv]]] = True; held = np.zeros(len(p.f), bool); held[J[~fly]] = True; held[F_[sel[inv]]] = True; held |= ~np.array([opaque(st.k, n_) is not None for n_ in MATS])[p.m]; i4 = np.where(p.f < 0, p.f[:, [2]], p.f); w = np.arange(len(p.v))
    while True:                                                                # a card goes as a whole or not at all
        w2 = w.copy(); np.minimum.at(w2, i4.ravel(), np.repeat(w[i4].min(1), 4)); w2 = w2[w2]
        if (w2 == w).all(): break
        w = w2
    g_ = w[i4[:, 0]]; bad = np.isin(g_, np.setdiff1d(g_[free], g_[held]))
    if bad.any(): f = p.f[~bad]; us, iv = np.unique(f[f >= 0], return_inverse=True); h = f.copy(); h[f >= 0] = iv; p = Part(p.v[us], h, p.uv[~bad], p.m[~bad], p.c[us])
    return join([p] + ties)
# ------------------------------------------------------------------ climbers: a tree in the valley that nobody cuts goes green, it does not grow beards
def facespots(g, w, n, zlo, zhi):
    """n points on the skin of the part w between two heights, even by area: place, outward normal"""
    f = np.where(w.f < 0, w.f[:, [2]], w.f); c = w.v[f].mean(1); k = np.flatnonzero((c[:, 2] > zlo) & (c[:, 2] < zhi)); v = w.v[f[k]]; q = np.cross(v[:, 2] - v[:, 0], v[:, 3] - v[:, 1]); a = np.linalg.norm(q, axis=1) + 1e-12
    if not len(k): return np.zeros((0, 3)), np.zeros((0, 3))
    j = g.choice(len(k), n, p=a / a.sum()); u = g.random((n, 2)); return v[j, 0] + (v[j, 1] - v[j, 0]) * u[:, :1] + (v[j, 3] - v[j, 0]) * u[:, 1:], q[j] / a[j][:, None]
CLIMB = dict(lo=(.40, .38, .33), hi=(1.02, .94, .78))      # olive: the moonlight of H turns a pure green to mint
def cloak(st, w, T, n, seed, zhi, rmin=.10, zlo=.15, size=.50, gap=-.10, lift=(.03, .30), torn=.45, **tk):
    """sleeve of leaves on the trunk and on the foot of the limbs: closed below, torn into tongues towards zhi. gap: the higher, the more bare bark shows"""
    g = rng(seed + 501); n = int(n * .86 * L3(st, 1, .34, .11)); gap = gap + .20; p, d = facespots(g, w, n * 7, zlo, zhi)
    if not len(p): return Part()
    big = np.flatnonzero(T.r > rmin * .7); q = p[:, None].astype(np.float32) - T.P[big][None].astype(np.float32); e = np.linalg.norm(q, axis=2); j = e.argmin(1); r = T.r[big][j]; m = vnoise(p * [1, 1, .42], .55, seed + 7, 2); ok = (r > rmin) & (e.min(1) < r * 2.4 + .5) & (m > gap + torn * sstep(.45, 1., (p[:, 2] - zlo) / (zhi - zlo)) * 1.6 - .10); ok &= (zlo < .6) | (p[:, 2] > zlo + 1.5 * (.5 + .5 * vnoise(p, .45, seed + 13, 2)) - .25); p, d = p[ok][:n], d[ok][:n]; m = len(p)      # over a sash the lower edge is torn too
    if not m: return Part()
    s = size * L3(st, 1, 1.75, 3.0) * g.uniform(.72, 1.18, m); up_ = nz(ortho(np.tile([0, 0, 1.], (m, 1)) + g.normal(0, .02, (m, 3)), d) + np.cross(d, UP) * g.normal(0, .55, (m, 1))); nr = nz(d + UP * .30 + g.normal(0, .42, (m, 3))); h = lift[0] + (lift[1] - lift[0]) * (.25 + .75 * sstep(-.5, .5, vnoise(p, 1.3, seed + 9, 2)[:m])) * g.random(m) ** 1.2; o = p + d * h[:, None] - up_ * s[:, None] * .5; o[:, 2] = np.maximum(o[:, 2], .02); c = tone(st, g, p + d * .3, s * s * .5, seed + 3, .5, yellow=.05, var=.10, **{**CLIMB, **tk}) * (.52 + .48 * sstep(lift[0], lift[1] * .7, h))[:, None]
    return many(st, TN.names('cliS' if st.lod < 2 else 'cliB'), o, up_, nr, s, np.clip(c * 1.15, 0, 1.5), g, -.10, .16, tap=(1, 1, 1), res=(2, 3) if st.lod == 0 else (2, 2), dark=.86)
def drape(st, cell, p, along, s, g, tint, W=.62):
    """curtains at true leaf size: the upper edge is fixed, a short one shows only the lower, thinner end of the picture"""
    n = len(p); sh, x0, y0, w, h = CELL[cell]; y1 = 1 - y0 - h; na, nb = L3(st, (3, 5), (2, 3), (2, 2)); A, B = np.meshgrid(np.linspace(-1, 1, na), np.linspace(0, 1, nb), indexing='ij'); full = W * h / w; W_ = np.maximum(W, s * w / h)[:, None, None]; fr = np.minimum(s / full, 1)[:, None, None]; f = g.choice([-1., 1.], n)[:, None, None]; o = np.cross(along, UP); sw = g.normal(0, .07, n)[:, None, None]; S_ = s[:, None, None]
    V = p[:, None, None] + along[:, None, None] * (A * W_ / 2)[..., None] - UP * (B[None] * S_)[..., None] + o[:, None, None] * ((np.abs(A) ** 2 * W_ * .16 * f + np.sin(B * 2.3) * sw * S_ + np.sin(B * 5 + f) * .03))[..., None]; U = np.stack([x0 + w * (.5 + .4985 * A * f), y1 + h * (.9985 - .997 * (1 - fr + fr * B))], -1); i, j = np.meshgrid(np.arange(na - 1), np.arange(nb - 1), indexing='ij'); i, j = i.ravel(), j.ravel(); q = np.stack([i * nb + j, i * nb + j + 1, (i + 1) * nb + j + 1, (i + 1) * nb + j], 1); c = np.broadcast_to(tint, (n, 3))[:, None, None] * (1.04 - .20 * B)[None, ..., None]
    return Part(V.reshape(-1, 3), (q[None] + (np.arange(n) * na * nb)[:, None, None]).reshape(-1, 4), np.broadcast_to(U, (n, na, nb, 2)).reshape(n, -1, 2)[:, q].reshape(-1, 4, 2), mid(sh), c.reshape(-1, 3).copy())
def curtains(st, T, n, seed, L=(1., 4.), rlo=.03, rhi=.45, zmin=3., run=(.8, 2.8), part=1.5, clear=1.0, **tk):
    """n curtains of climber: each follows a bough for 1 to 3 m, longest in the middle, torn below, with a cushion of leaves on top of the bough"""
    g = rng(seed + 601); D = T.dirs(); i = np.flatnonzero((T.par >= 0) & (T.r >= rlo) & (T.r <= rhi) & (T.P[:, 2] > zmin) & (np.abs(D[:, 2]) < .80)); K = []
    for j in g.permutation(i):
        if len(K) >= n: break
        if all(np.linalg.norm(T.P[j] - T.P[k]) > part for k in K): K.append(j)
    P, H, S, Q = [], [], [], []
    for j in K:
        h = nz(D[j] * [1, 1, 0] + [1e-4, 0, 0]); l = g.uniform(*run); q = T.P[i] - T.P[j]; a = q @ h; off = np.linalg.norm(q - a[:, None] * h, axis=1); c = i[(np.abs(a) < l * .6) & (off < .45)]; ca = (T.P[c] - T.P[j]) @ h; top = min(g.uniform(*L), T.P[j, 2] - clear); k = max(1, int(round(l / .40)))
        for u in (np.arange(k) + .5 + g.uniform(-.25, .25, k)) / k * 2 - 1:
            x = u * l / 2; b = c[np.argmin(np.abs(ca - x))]; z = max(top * (1 - .62 * abs(u) ** 1.6) * g.uniform(.66, 1.08), .45); o = T.P[b] + h * np.clip(x - (T.P[b] - T.P[j]) @ h, -.3, .3); y = np.cross(h, UP)
            for lay in range(L3(st, 2, 1, 1)): P.append(o + y * g.normal(0, .09) - UP * T.r[b] * .5); H.append(nz(h + g.normal(0, .22, 3) * [1, 1, 0])); S.append(min(z * (1, .66)[lay], o[2] - clear * .6))
            Q.append((*(o + UP * T.r[b] * .6), *h, z))
    if not P: return Part()
    P, H, S, Q = np.array(P), np.array(H), np.array(S), np.array(Q); m = len(P); lod2 = st.lod == 2
    if lod2: k = np.arange(m) % 2 == 0; P, H, S = P[k], H[k], S[k] * 1.05; m = len(P)
    c = tone(st, g, P - UP * S[:, None] * .4, S * .3, seed + 4, .7, yellow=.05, var=.12, **{**CLIMB, **tk}); cell = g.integers(0, 4, m); o = [drape(st, f'cliC{q + 1}', P[cell == q], H[cell == q], S[cell == q], g, c[cell == q], .62 * (1.7 if lod2 else 1.)) for q in range(4) if (cell == q).any()]
    k = np.repeat(np.arange(len(Q)), L3(st, 3, 1, 1))[::L3(st, 1, 1, 3)]; m = len(k); h = Q[k, 3:6]; y = np.cross(h, UP) * g.choice([-1., 1.], (m, 1)); s = .50 * L3(st, 1, 1.5, 2.4) * g.uniform(.75, 1.15, m); dr = nz(-UP * g.uniform(-.2, 1., (m, 1)) + y * g.uniform(.4, 1., (m, 1)) + h * g.normal(0, .4, (m, 1))); q = Q[k, :3] + h * g.uniform(-.2, .2, (m, 1)) + UP * g.uniform(.02, .16, (m, 1)); nr = nz(UP + y * .6 + g.normal(0, .3, (m, 3))); c = tone(st, g, q, s * s * .4, seed + 5, .7, yellow=.05, var=.10, **{**CLIMB, **tk}); o.append(many(st, TN.names('cliS' if st.lod < 2 else 'cliB'), q - dr * s[:, None] * .35, -dr * -1, nr, s, c, g, .22, .20, tap=(1, 1, 1), res=(2, 3) if st.lod == 0 else (2, 2), dark=.92)); return join(o)
def deadboughs(st, T, B, idx, seed, size=.9, grow_=1.2):
    """boughs that have died in a living crown: no leaves within them, grey twigs on the wood that is there. Returns the spheres to leave out and the twigs"""
    g = rng(seed + 701); X = np.c_[B[idx, :3], grow_ * np.maximum(B[idx, 3], B[idx, 4])]; i = np.flatnonzero((T.r < .06) & (T.par >= 0)); i = i[(np.linalg.norm(T.P[i][:, None] - X[None, :, :3], axis=2) < X[None, :, 3] * .95).any(1)]; m = min(len(i), int(34 * len(idx) * L3(st, 1, .4, 0)))
    if not m: return X, Part()
    j = g.choice(i, m, replace=False); return X, cards(st, 'twigs', T.P[j], nz(T.dirs()[j] + UP * .15 + g.normal(0, .35, (m, 3))), g.normal(0, 1, (m, 3)), size * L3(st, 1, 1.4, 1.9) * g.uniform(.6, 1.15, m), np.array((1.15, 1.12, 1.05)) * g.uniform(.75, 1.1, (m, 1)), g, .05, .05, tap=(1, 1, 1), res=(2, 2), dark=1.)
def rimboughs(B, g, n):
    """n boughs from the outer third of the crown, far from each other"""
    q = np.hypot(*(B[:, :2] - B[:, :2].mean(0)).T) + .6 * (B[:, 2] - B[:, 2].mean()); c = np.argsort(-q)[:max(n, len(B) // 2)]; K = [int(g.choice(c))]
    while len(K) < min(n, len(c)): e = np.linalg.norm(B[c, None, :3] - B[K][None, :, :3], axis=2).min(1); K.append(int(c[np.argmax(e)]))
    return np.array(K)
# ------------------------------------------------------------------ yang na: Chiang Mai photographs (Wat Pa Daet, city pillar tree of Wat Chedi Luang)
"""What the photographs show: a straight grey-brown column without a branch for 55 to 60 % of the height, 1.4 to 1.8 m thick, hardly tapering, low round root
swellings (no planks); then 6 to 9 sinuous dark limbs that leave the top of the bole like the ribs of a parasol, bend up and fork 3 to 4 times; leaves only as
thin caps (2 to 4 m wide, half as high) over the ends of the forks, so that from below all ribs are seen and the sky shows between the caps; one or two caps
stand apart from the crown; old crowns are taller and denser with many small tops. Leaves 10 to 16 cm in rosettes, yellow-green #8b9a48 in the sun, #2e3d18 in
the shade. Bark #9a8a7c, flaking in small plates, worm-like cross ridges; foot brown and damp. On the Lamphun road: orange cloth at breast height and a number plate."""
def yangtint(st, seed, own):
    """colour of the bole over 0.5 to 2 m: pale, brown and dark areas, rain streaks along the trunk, grey-green lichen on the side away from the sun, a dark foot with a tongue that climbs up"""
    side = nz(SUN * [1, 1, 0]); az = rng(seed + 70).uniform(0, 6.28)
    def f(v, n=None):
        n = np.zeros_like(v) if n is None or np.ndim(n) < 2 else n; q = v * [1, 1, .42]; N3 = lambda f_, k, o=2: vnoise(q, f_, seed + k, o); c = np.asarray(own) * (1 + .15 * N3(.55, 1) + .09 * vnoise(v * [1, 1, .06], 3.4, seed + 2, 2))[:, None]; k_ = st.pick(1., .55, 0)
        for w, t in ((sstep(.02, .42, N3(.95, 5)), (.96, .915, .86)), (sstep(.06, .46, N3(.80, 9)), (.72, .72, .725)), (sstep(.04, .42, N3(1.25, 13)), (1.16, 1.155, 1.14)), (sstep(-.15, .75, -(n @ side) + .7 * N3(1.1, 17)), st.pick((.82, .93, .76), (.80, .92, .74), 1))): c = c * (1 + (np.array(t) - 1) * (w * k_)[:, None])
        z = v[:, 2]; a = np.arctan2(n[:, 1], n[:, 0]); up_ = 1.1 + 1.9 * np.clip(np.cos(a - az), 0, 1) ** 6; ft = sstep(1.15, .25, z / up_ + .35 * N3(2.2, 21)); c = c * (1 - ft[:, None] * np.array(st.pick((.46, .50, .54), (.34, .35, .38), 0))); mo = sstep(.55, .0, z + .4 * N3(2.6, 25)) * .45; c = c * (1 + (np.array((.62, .80, .42)) - 1) * mo[:, None]); return np.clip(c, .08, 1.32)
    return f
def flutes(st, T, n, p, seed, r0):
    """the bole is no turned column: shallow hollows run up from between the roots, one or two seams go on to 6 or 8 m, the skin is rough near the ground; everything goes inwards, so cloth and signs still lie on it"""
    g = rng(seed + 80); C_ = T.P[:n]; o = np.argsort(C_[:, 2]); v = p.v; z = v[:, 2]; c = np.stack([np.interp(z, C_[o, 2], C_[o, i]) for i in (0, 1)], 1); d = v[:, :2] - c; r = np.linalg.norm(d, axis=1); a = np.arctan2(d[:, 1], d[:, 0]); zz = np.maximum(z, 0); m = int(g.integers(5, 8)); f0 = g.uniform(0, 6.28); cut = .062 * (.5 - .5 * np.cos(m * a + f0 + .8 * np.sin(a * 2 + 1) + .12 * zz)) ** 1.4 * np.exp(-(zz / 3.4) ** 1.3)
    for i in range(3): a0 = g.uniform(0, 6.28); hh = g.uniform(4.5, 9.5); w = g.uniform(.10, .17); cut = cut + g.uniform(.035, .06) * np.exp(-(np.angle(np.exp(1j * (a - a0 - .10 * np.sin(zz * .8 + i)))) / w) ** 2) * sstep(hh, hh * .45, zz)
    k = np.maximum(r * (1 - cut) - .016 * sstep(2.6, .4, zz) * np.clip(vnoise(v * [1, 1, .45], 5.5, seed + 3, 2) + .3, 0, 1) * (st.lod == 0), .01); p.v = np.c_[c + d * (k / np.maximum(r, 1e-6))[:, None], z]; return p
def knot(st, sf, z, a, R, bt, hollow=False):
    """scar of a lost branch: a low swollen collar round a sunken eye, a little taller than wide"""
    n = L3(st, 16, 8, 6); t = np.array([.10, .34, .52, .74, 1.04]) if st.lod == 0 else np.array([.12, .60, 1.04]); h = (np.array([-.16 if not hollow else -.62, -.06, .22, .17, -.22]) if st.lod == 0 else np.array([-.12, .22, -.22])) * R; q = 2 * np.pi * np.arange(n) / n; r_ = np.linalg.norm(sf(np.array([z]), np.array([a]), np.array([0.]))[0][:2] - sf(np.array([z]), np.array([a + np.pi]), np.array([0.]))[0][:2]) / 2; S, Q_ = np.meshgrid(t, q, indexing='ij'); wob = 1 + .10 * np.sin(Q_ * 2 + a * 7) + .07 * np.sin(Q_ * 3 + z)
    dz_, da = np.sin(Q_) * S * R * 1.28 * wob, np.cos(Q_) * S * R * wob / r_; V = sf((z + dz_).ravel(), (a + da).ravel(), np.repeat(h, n)); U = np.stack([z + dz_, da * r_], -1).reshape(-1, 2); i, j = np.meshgrid(np.arange(len(t) - 1), np.arange(n), indexing='ij'); i, j = i.ravel(), j.ravel(); J = (j + 1) % n; f = np.stack([i * n + j, (i + 1) * n + j, (i + 1) * n + J, i * n + J], 1); p = Part(V, f, U[f], mid('barkyangna')); e = ngon(V[:n], 'barkyangna')
    k = np.interp(t, [.1, .34, .52, .8, 1.04], [.30 if hollow else .52, .62, .98, 1., 1.]); out = nz(V - sf(np.array([z]), np.array([a]), np.array([-1.]))[0]); p.c = bt(V, out) * np.repeat(k, n)[:, None] * np.array((1.02, .96, .90)); e.c = np.ones((len(e.v), 3)) * bt(V[:1], out[:1]) * k[0] * .9; return p + e
def columnbole(T, n0, m, st, seed, seg=88, ribs=7, reach=(.5, 1.6), hump=(.20, .46), swell=.26, burls=(), lump=.02, zmax=None):
    """a big trunk that grows out of its roots, one skin from the soil to the crown: uneven ribs run down from 1 to 3 m, spread, and go out over the ground as roots of different length; shallow hollows and one or two seams
    between them. Returns the part, a function (z, angle, offset) -> points on exactly this skin, and the ribs (angle, reach, height)"""
    g = rng(seed + 300); P0, r_ = T.P[:n0], T.r[:n0]; o = np.argsort(P0[:, 2]); Z0 = P0[o, 2]; k = L3(st, 1, 2.0, 5.); top = float(Z0[-1]); f0 = g.uniform(0, 6.28); A = f0 + 2 * np.pi * (np.arange(ribs) + g.uniform(-.34, .34, ribs)) / ribs; big = g.permutation(ribs); L = np.interp(big / max(ribs - 1, 1), [0, .3, .7, 1], [reach[0], .5 * reach[0] + .5 * reach[1] * .6, .72 * reach[1], reach[1]]); h = np.interp(L, reach, hump) * g.uniform(.8, 1.2, ribs); w = g.uniform(.10, .16, ribs) * (1 + .2 * (L - L.mean())); hi = g.uniform(.8, 2.0, ribs); sw = swell * g.uniform(.45, 1.35, ribs); tw = g.uniform(-.35, .35, ribs); rb = float(np.interp(1., Z0, r_[o]))
    s3 = [(g.uniform(0, 6.28), g.uniform(4.5, 9.5), g.uniform(.09, .15), g.uniform(.035, .06)) for _ in range(3)]; wr = lambda x: np.angle(np.exp(1j * x))
    def ctr(z): return np.stack([np.interp(z, Z0, P0[o, 0]), np.interp(z, Z0, P0[o, 1])], -1)
    def R(z, a):
        z, a = np.broadcast_arrays(np.asarray(z, float), np.asarray(a, float)); zz = np.maximum(z, -.16); r = np.interp(z, Z0, r_[o]); q = np.zeros(z.shape); hollow = 1.
        for a_, L_, h_, w_, H_, s_, t_ in zip(A, L, h, w, hi, sw, tw):
            d = wr(a - a_ - t_ * np.exp(-zz / .9)); e = L_ * np.exp(-zz / h_); q = q + e * np.exp(-(np.abs(d) / (w_ * (.8 + .55 * np.exp(-np.maximum(zz - .25, 0) / .5)) / (rb + e * .5) * 1.25)) ** 1.5) + rb * s_ * np.exp(-(np.maximum(zz, 0) / H_) ** 1.15) * np.exp(-(d / .30) ** 2)
        c = .085 * rb * np.exp(-(np.maximum(zz, 0) / 3.6) ** 1.3) * (.5 - .5 * np.cos(ribs * a + f0 * 3 + .9 * np.sin(2 * a + 1)))
        for a0, hh, w_, d_ in s3: c = c + d_ * r * np.exp(-(wr(a - a0 - .10 * np.sin(zz * .8 + a0)) / w_) ** 2) * sstep(hh, hh * .45, zz)
        for zb, t, b, hb in burls: q = q + hb * np.exp(-(((z - zb) / b) ** 2 + (wr(a - t) * r / b) ** 2))
        pr = np.stack([np.cos(a) * r, np.sin(a) * r, z], -1).reshape(-1, 3); q = q - c + (vnoise(pr, .8, seed, 2).reshape(z.shape) * lump * 2 + vnoise(pr * [1, 1, .5], 3.1, seed + 1, 2).reshape(z.shape) * lump) * np.clip(r / rb, .3, 1); return np.maximum(r * 1.02 + q, .02)
    def sf(z, a, off=0.): a = np.asarray(a, float); z = np.asarray(z, float); q = (R(z, a) + off)[..., None]; return np.concatenate([ctr(z) + np.stack([np.cos(a), np.sin(a)], -1) * q, np.broadcast_to(z, q.shape[:-1])[..., None]], -1)
    n = L3(st, seg, 40, 14); u = np.linspace(0, 2 * np.pi, 1441); dn = 1 + sum(2.6 * np.exp(-(wr(u - a_) / .20) ** 2) for a_ in A) if st.lod < 2 else 1 + u * 0; cu = np.r_[0, np.cumsum((dn[1:] + dn[:-1]) / 2)]; a = np.interp(np.arange(n) / n * cu[-1], cu, u); low = np.array([-.35, -.10, -.02, .03, .07, .115, .17, .235, .31, .40, .51, .64, .80, 1.0, 1.24, 1.52, 1.85]) if st.lod == 0 else (np.array([-.30, 0., .08, .20, .40, .70, 1.15, 1.8]) if st.lod == 1 else np.array([-.25, .12, .5, 1.5])); z = list(low); d = .34 * k ** .6
    while z[-1] < top - .3: z.append(min(z[-1] + d, top)); d = min(d * L3(st, 1.07, 1.16, 1.4), L3(st, 1.05, 2.2, 5.))
    z = np.array(z); z[-1] = top; Zg, Ag = np.meshgrid(z, a, indexing='ij'); V = sf(Zg, Ag); tl = tile(m); nv = max(1, round(2 * np.pi * float(np.interp(3., Z0, r_[o])) / tl)); K = len(z); i0 = int(np.argmin(np.abs(z - 2.6))); s = np.linalg.norm(np.diff(V, axis=0), axis=2); U = np.zeros((K, n)); U[i0 + 1:] = np.cumsum(np.broadcast_to(s[i0:].mean(1, keepdims=True), (K - 1 - i0, n)), 0); U[:i0] = -np.cumsum(s[:i0][::-1], 0)[::-1]
    i, j = np.meshgrid(np.arange(K - 1), np.arange(n), indexing='ij'); i, j = i.ravel(), j.ravel(); J = (j + 1) % n; f = np.stack([i * n + j, i * n + J, (i + 1) * n + J, (i + 1) * n + j], 1); v = np.r_[a, 2 * np.pi] / (2 * np.pi) * nv * tl; uv = np.stack([np.stack([U[i, j], v[j]], 1), np.stack([U[i, J], v[j + 1]], 1), np.stack([U[i + 1, J], v[j + 1]], 1), np.stack([U[i + 1, j], v[j]], 1)], 1); return Part(V.reshape(-1, 3), f, uv, mid(m)), sf, list(zip(A + tw, L, h))
def hullof(P):
    """outline that a cloth pulled tight would take: convex hull of the ring P (n,2) as distance from its middle, at the same angles"""
    c = P.mean(0); q = P - c; o = sorted(range(len(q)), key=lambda i: (q[i, 0], q[i, 1])); H = []
    for run in (o, o[::-1]):
        s = []
        for i in run:
            while len(s) > 1 and (q[s[-1], 0] - q[s[-2], 0]) * (q[i, 1] - q[s[-2], 1]) - (q[s[-1], 1] - q[s[-2], 1]) * (q[i, 0] - q[s[-2], 0]) <= 0: s.pop()
            s.append(i)
        H += s[:-1]
    h = q[H]; h2 = np.roll(h, -1, 0); d = q / np.linalg.norm(q, axis=1)[:, None]; e = h2 - h; nrm = np.stack([e[:, 1], -e[:, 0]], 1); k = (nrm * h).sum(1); den = d @ nrm.T; t = np.where(den > 1e-9, k[None] / np.maximum(den, 1e-9), 1e9).min(1); return c + d * t[:, None]
def sash(st, sf, z0, z1, g, front=-1.57, tint=None, tails=2, slope=.03, knots=True):
    """ordination cloth (a monk's robe wound round a tree): pulled tight over the ribs of the trunk, straight hems that go in to the bark, thin folds that run together at the knot, two flat tails that hang along the trunk"""
    na, nb = L3(st, (100, 31), (36, 7), (14, 3)); a = 2 * np.pi * np.arange(na) / na; b = np.linspace(0, 1, nb); h = z1 - z0; zc = (z0 + z1) / 2; sg = int(g.integers(1000)); pin = np.exp(-((np.angle(np.exp(1j * (a - front)))) / .16) ** 2) * (.20 if knots else 0); ph = g.uniform(0, 6.28)
    base = {}
    for z in (z0, zc, z1): p = sf(np.full(na, z), a); base[z] = hullof(p[:, :2])
    B, A = np.meshgrid(b, a, indexing='ij'); Z = zc + (B - .5) * h * (1 - pin) + slope * np.cos(A - ph) + .012 * np.sin(2 * A + ph); t = (Z - z0) / h; t = np.clip(t, 0, 1)[..., None]; H0 = np.where(t < .5, base[z0][None] * (1 - 2 * t) + base[zc][None] * 2 * t, base[zc][None] * (2 - 2 * t) + base[z1][None] * (2 * t - 1)); c = np.mean([base[z].mean(0) for z in base], 0); D = H0 - c; r = np.linalg.norm(D, axis=2); D = D / r[..., None]; arc = np.stack([np.cos(A) * r, np.sin(A) * r], -1).reshape(-1, 2)
    y = ((B - .5) * h + .05 * np.sin(A * 1.0 + ph) + .03 * np.sin(A * 3 + 1)).ravel(); n1 = vnoise(np.c_[arc * .75, y * 10.], 1., sg, 1).reshape(A.shape); n2 = vnoise(np.c_[arc * 1.3 + 7, y * 21], 1., sg + 1, 1).reshape(A.shape); fo = (1 - np.minimum(np.abs(n1) * 3.4, 1)) ** 1.4 * .015 + (1 - np.minimum(np.abs(n2) * 3.0, 1)) * .007; fo = fo * (.75 + 1.2 * pin[None]) * (.25 + .75 * sstep(0, .07, np.minimum(B, 1 - B) * h)); lap = sstep(-.02, .02, B - (.50 + .30 * np.sin(A * .5 + ph)))
    r1 = r + .004 + fo + .007 * lap + .010 * pin[None]; hem = np.minimum(B, 1 - B) * h; r1 = r1 + .003 * np.exp(-(hem / .012) ** 2); V = np.concatenate([c + D * r1[..., None], Z[..., None]], 2); edge = lambda q, dz: np.concatenate([(lambda s: s[:, :2])(sf(Z[q] + dz, A[q], -.03)), (Z[q] + dz)[:, None]], 1); V = np.concatenate([edge(0, .006)[None], V, edge(-1, -.006)[None]]); per = 2 * np.pi * float(r.mean()); u = np.linspace(0, per, na + 1); w = np.r_[-.03, b * h, h + .03]
    q = grid(np.concatenate([V, V[:, :1]], 1), 'cloth', np.stack(np.broadcast_arrays(u[None], w[:, None]), -1)); q = q.flip() if ((normals(q) * (q.v - [*c, 0]))[:, :2].sum() < 0) else q; col = np.asarray(tint if tint is not None else st.pick((1., .41, .055), (.46, .25, .11), (1., .50, .12)), float); sh = .60 + 30 * (fo - .004) + .06 * lap; fade = 1 + .10 * vnoise(np.c_[arc * 1.1, Z.ravel() * 2.], 1., sg + 5, 2).reshape(A.shape) - .14 * sstep(.25, 0, B); c_ = np.clip(sh * fade, .45, 1.12)[..., None] * col; c_ = np.concatenate([c_[:1] * .5, c_, c_[-1:] * .6]); c_ = np.concatenate([c_, c_[:, :1]], 1); q.c = c_.reshape(-1, 3); o = [q]
    if not knots: return join(o)
    j = int(np.argmin(np.abs(np.angle(np.exp(1j * (a - front)))))); N = np.r_[D[nb // 2, j], 0.]; S_ = np.cross(UP, N); K = np.r_[V[nb // 2 + 1, j, :2], Z[nb // 2, j]] + N * .030; s = st.pick(1., 1., 1.5)
    for q0, sz, tl_ in (((0, 0, 0), (.066, .046, .078), .35), ((.052, -.012, .012), (.050, .034, .060), -.5), ((-.050, -.014, -.010), (.052, .034, .056), .9)):      # knot: one turn over two loops
        v, fa = ico(L3(st, 3, 1, 1)); x_ = v[:, 0] * math.cos(tl_) + v[:, 2] * math.sin(tl_); fd = 1 + .11 * np.sin(x_ * 11 + sg) * L3(st, 1, 0, 0); e = v * fd[:, None] * np.array(sz) * s; pt = boxuv(Part(K + (e[:, :1] + q0[0] * s) * S_ + (e[:, 1:2] + q0[1] * s) * N + (e[:, 2:] + q0[2] * s) * UP, fa, m=mid('cloth')).flip()); pt.c = np.clip((.80 + 2.2 * (fd - 1))[:, None], .5, 1.1) * col; o.append(pt)
    for k in range(tails):                                                     # tails: narrow pleats, they lie on the trunk below the cloth and never stand off
        sd = (-1, 1)[k]; L = (.60, .43)[k] * s * st.pick(1, 1.25, 1.1); nt, nx = L3(st, (15, 9), (6, 3), (3, 2)); t = np.linspace(0, 1, nt); x = np.linspace(-1, 1, nx); T_, X1 = np.meshgrid(t, x, indexing='ij'); wd = (.030 + .060 * T_ ** .6) * s; dx = sd * (.030 + .085 * T_ ** .8 * s) + X1 * wd + .010 * np.sin(T_ * 6 + k); z = K[2] - T_ * L - .02 * X1 * sd * T_ - (st.pick(0, .05, 0) * np.abs(np.sin(X1 * 6 + k)) * sstep(.8, 1, T_)); an = math.atan2(N[1], N[0]) + dx / float(np.linalg.norm(K[:2] - c)); inn = sf(z, an, .0); ho = np.interp(z.ravel(), [z0 - .06, z0 + .02], [0, 1]).reshape(z.shape); rr = np.maximum(np.linalg.norm(inn[..., :2] - c, axis=2) + .012, np.interp(an % (2 * np.pi), np.r_[a, 2 * np.pi], np.r_[r[nb // 4], r[nb // 4][0]]) * ho + .030 * ho); rr = np.maximum(rr, np.linalg.norm(K[:2] - c) * (T_ < .08)); pl = .010 * np.sin(X1 * math.pi * 2.2 + k + T_ * 1.5) * (.6 + .6 * T_)
        Q = np.concatenate([c + np.stack([np.cos(an), np.sin(an)], -1) * (rr + .014 + pl)[..., None], z[..., None]], 2); q = grid(Q, 'cloth', np.stack([dx, -T_ * L], -1)); q.c = np.clip(.84 + 16 * pl, .55, 1.1).reshape(-1, 1) * col; q = q.flip() if normals(q).mean(0) @ N < 0 else q; e = q.flip().mv(*(-N * .005)); e.c = e.c * .7; o += [q, e]
    return join(o)
def foothill(st, sf, ribs, seed, r, leaf=('dead1', 'dead2', 'dead4'), n=230, tufts=46, soil=(.62, .62, .58), wide=(.35, 1.15), hump=.15, size=.17, roots=.8):
    """what lies round the foot of an old tree: low heap of soil between the ribs, a ring of its own dry leaves that thins outwards, grass that creeps in over the edge, the thin ends of the roots"""
    g = rng(seed + 320); o = []; na, nr_ = L3(st, (52, 9), (24, 4), (10, 3)); f1, f2 = g.uniform(0, 6.28, 2); edge = lambda a: r + wide[0] + (wide[1] - wide[0]) * (.5 + .24 * np.sin(2 * a + f1) + .20 * np.sin(3 * a + f2) + .30 * vnoise(np.stack([np.cos(a), np.sin(a), a * 0], -1).reshape(-1, 3) * 1.9, 1.6, seed + 4, 3).reshape(np.shape(a))); hz = lambda x, y: (lambda q, a: hump * np.clip(1 - np.maximum(q - r * .9, 0) / (edge(a) - r * .9), 0, 1) ** 1.35 * (1 + .25 * np.sin(5 * a + f1)) + .020 * vnoise(np.stack([x, y, x * 0], -1).reshape(-1, 3), 2.2, seed, 2).reshape(x.shape))(np.hypot(x, y), np.arctan2(y, x)); c0 = sf(np.array([0.]), np.array([0.]))[0, :2] * 0 + (sf(np.zeros(8), np.arange(8) * np.pi / 4, 0.)[:, :2]).mean(0) * 0
    a = 2 * np.pi * np.arange(na + 1) / na; s = np.linspace(0, 1, nr_); A, S_ = np.meshgrid(a, s, indexing='ij'); q = r * .72 + (edge(A) - r * .72) * S_; x, y = np.cos(A) * q, np.sin(A) * q; z = hz(x, y) - .055 * sstep(.86, 1., S_); p = grid(np.stack([x, y, z], -1), 'soil', np.stack([x, y], -1)); p = p.flip() if normals(p)[:, 2].mean() < 0 else p; d = 1 + .22 * vnoise(p.v, 1.6, seed + 2, 2); p.c = np.asarray(soil) * np.clip(d * np.interp(np.hypot(p.v[:, 0], p.v[:, 1]), [r, r + .5, r + 1.3], [.62, .95, 1.08]), .3, 1.3)[:, None]; o.append(p)
    if st.lod < 2:                                                             # root ends: go on from the ribs, thinner, half in the ground, and dive
        for a_, L, h in ribs:
            if L < .5 * max(q_[1] for q_ in ribs) or g.random() > .85: continue
            k = 7; t = np.linspace(0, 1, k); l = L * g.uniform(.45, .85) * roots / .6; an = a_ + np.cumsum(g.normal(0, .06, k)) * t; q = r + L * .62 + t * l; r0_ = g.uniform(.045, .065); P = np.stack([np.cos(an) * q, np.sin(an) * q, .03 - t ** 1.6 * .13], 1); P[:, 2] += hz(P[:, 0], P[:, 1]) * (1 - t); o.append(ptube(P, r0_ * (1 - .55 * t), L3(st, 8, 5, 3), 'barkyangna' if roots else 'bark', np.array((.60, .52, .46))))
        m = int(n * L3(st, 1, .35, 0)); a = g.uniform(0, 6.28, m); e = edge(a); q = r * .95 + (e + .5 - r * .95) * g.beta(1.5, 2.1, m); x, y = np.cos(a) * q, np.sin(a) * q; b = g.uniform(0, 6.28, m); P = np.stack([x, y, np.maximum(hz(x, y), 0) + .010 + .02 * g.random(m)], 1); D = np.stack([np.cos(b), np.sin(b), g.normal(.02, .10, m)], 1); nr = nz(UP + g.normal(0, .22, (m, 3))); c = np.array(st.pick((.80, .70, .60), (.62, .54, .46), 1)) * g.uniform(.5, 1.05, (m, 1)); ci = g.integers(0, len(leaf), m); o += [cards(st, cl, P[ci == i], D[ci == i], nr[ci == i], size * L3(st, 1, 1.5, 2) * g.uniform(.6, 1.25, (ci == i).sum()), c[ci == i], g, -.14, -.16, tap=(1, 1, 1), res=L3(st, (3, 3), (2, 2), (2, 2)), dark=1.) for i, cl in enumerate(leaf)]
        m = int(46 * L3(st, 1, .4, 0)); a = g.uniform(0, 6.28, m); e = edge(a); q = np.where(np.arange(m) % 3 == 0, r + .1 + (e - r) * g.random(m), e + g.normal(-.12, .22, m)); x, y = np.cos(a) * q, np.sin(a) * q; b = g.uniform(0, 6.28, m); d = np.stack([np.cos(b), np.sin(b), b * 0], 1); s_ = g.uniform(.34, .60, m) * L3(st, 1, 1.4, 1); P = np.stack([x, y, np.maximum(hz(x, y), 0) + .006 + .004 * g.random(m)], 1); o.append(cards(st, 'strewn', P - d * s_[:, None] * .5, d, UP + np.stack([x, y, x * 0], 1) / np.maximum(q, .1)[:, None] * .06, s_, np.array(st.pick((.62, .54, .46), (.50, .44, .38), 1)) * g.uniform(.6, 1.1, (m, 1)), g, 0., 0., tap=(1, 1, 1), res=(2, 2), dark=1))      # crumbs of old leaves blur the rim of the soil
        m = int(tufts * L3(st, 1, .5, 0)); a = g.uniform(0, 6.28, m); e = edge(a); q = np.where(g.random(m) < .30, r + .15 + .5 * g.random(m), e + g.normal(-.05, .20, m)); bl = L3(st, 15, 6, 0); k = np.repeat(np.arange(m), bl); x, y = np.cos(a) * q, np.sin(a) * q; P = np.stack([x, y, x * 0], 1)[k] + g.normal(0, .045, (m * bl, 3)) * [1, 1, 0]; P[:, 2] = np.maximum(hz(P[:, 0], P[:, 1]), 0) - .015; o.append(grassblades(st, g, P, np.repeat(g.uniform(.10, .26, m), bl) * g.uniform(.6, 1.2, m * bl), st.pick(.0065, .006, .02) * L3(st, 1, 2., 3.), .45, .55, L3(st, 4, 3, 3), st.pick(.22, .16, .1)))
    return join(o)
def guests(st, sf, seed, r0, top):
    """H: what settles on an old trunk that nobody cleans: roots of a young strangler fig that run down the bark, cross and grow together, pothos stems as thick as a finger that climb from the ground,
    lianas that hang free, bird's nest and small ferns in the hollows of the bark. sf(z, angle, offset) -> points on the trunk"""
    if st.lod > 1: return Part()
    g = rng(seed + 811); o = []; one = lambda z, a, k: np.stack([sf(np.array([x]), np.array([y]), np.array([w]))[0] for x, y, w in zip(z, a, k)]); K = L3(st, 26, 11, 2); a0 = g.uniform(0, 6.28); foot = lambda z, r: np.where((z > 1.45) & (z < 2.45), -r * .86, -r * .25)      # flat behind the sash
    for i in range(7):
        zt = g.uniform(5.2, 9.5) if i else 11.; t = np.linspace(0, 1, K); z = zt * (1 - t) - .08 * t; a = a0 + g.normal(0, .85) + np.cumsum(g.normal(0, .34 / math.sqrt(K), K)) + .30 * np.sin(z * g.uniform(.5, 1.1) + g.uniform(0, 6)); r = np.interp(t, [0, .15, .8, 1], [.010, .026, .044, .066]) * g.uniform(.55, 1.25); P = one(z, a, foot(z, r)); o.append(ptube(P, r, L3(st, 8, 4, 3), 'barkfig', np.array((.86, .84, .78)) * g.uniform(.80, 1.05)))
        for _ in range(L3(st, 3, 1, 0)):                                       # side roots that leave the main one and join the next
            j = int(g.integers(3, K - 6)); m = L3(st, 8, 4, 2); u = np.linspace(0, 1, m); zz = z[j] - u * g.uniform(.7, 1.9); aa = a[j] + g.choice([-1, 1]) * g.uniform(.25, .7) * u ** .8 + .05 * np.sin(u * 7); rr = r[j] * np.interp(u, [0, .2, 1], [.7, .5, .22]); k = zz > .05; o.append(ptube(one(zz[k], aa[k], foot(zz[k], rr[k])), rr[k], L3(st, 6, 3, 3), 'barkfig', np.array((.80, .78, .72)) * g.uniform(.85, 1.05))) if k.sum() > 2 else None
    for i in range(L3(st, 14, 6, 0)): zt = g.uniform(2.8, 7.); t = np.linspace(0, 1, K); z = zt * t - .05; a = g.uniform(0, 6.28) + np.cumsum(g.normal(0, .22 / math.sqrt(K), K)); r = np.linspace(.011, .005, K) * L3(st, 1, 1.4, 1); o.append(ptube(one(z, a, foot(z, r * .4)), r, L3(st, 5, 3, 3), 'barkfig', np.array((.62, .70, .44)) * g.uniform(.7, 1.05)))
    for i in range(L3(st, 8, 5, 0)):                                           # free stems, no two alike: loops that sag from one hollow of the trunk to another, stems that end torn in the air, a pair that has twisted together and leans on the roots
        kind = ('loop', 'torn', 'pair', 'loop', 'torn', 'loop', 'torn', 'pair')[i]; zt = top * g.uniform(.34, .80); a = g.uniform(0, 6.28); p = one([zt], [a], [.02])[0]; d = nz((p - one([zt], [a], [-.3])[0]) * [1, 1, 0]); e = np.cross(d, UP); m = L3(st, 46, 22, 2); u = np.linspace(0, 1, m)
        sway = lambda A, f: (np.cumsum(g.normal(0, 1, m)) / math.sqrt(m) * A + A * .6 * np.sin(u * f + g.uniform(0, 6))) * np.sin(np.pi * np.clip(u, 0, 1)) ** .6
        if kind == 'loop':
            a2 = a + g.choice([-1, 1]) * g.uniform(.5, 1.6); z2 = zt * g.uniform(.45, .95); q = one([z2], [a2], [.02])[0]; dip = min(zt, z2) * g.uniform(.25, .72); Q = p + (q - p) * u[:, None]; Q[:, 2] -= dip * (4 * u * (1 - u)) ** 1.15; Q += (d * (.95 * np.sin(np.pi * u) ** .7)[:, None]) + e * sway(.30, 5)[:, None] + d * sway(.18, 7)[:, None]; S_ = [Q]
        elif kind == 'torn': ze = zt * g.uniform(.28, .72); Q = p + d * (g.uniform(.3, .9) * np.sin(u * 1.4))[:, None] + e * (np.cumsum(g.normal(0, 1, m)) / math.sqrt(m) * .55 * u + .16 * np.sin(u * g.uniform(6, 11)) * u)[:, None]; Q[:, 2] = zt + (ze - zt) * u; Q[-(m // 7):] += (e * .10 + UP * .14) * (np.linspace(0, 1, m // 7) ** 2)[:, None] * g.uniform(.5, 1.6); S_ = [Q]
        else: q = p + d * g.uniform(.5, 1.3) + e * g.uniform(-1.3, 1.3); q[2] = -.05; Q = p + (q - p) * u[:, None] ** [1.3, 1.3, 1.]; Q += d * (.55 * np.sin(np.pi * u))[:, None] + e * sway(.42, 6)[:, None]; w = u * zt * 2.4; S_ = [Q + (e * np.cos(w)[:, None] + d * np.sin(w)[:, None]) * .028, Q - (e * np.cos(w)[:, None] + d * np.sin(w)[:, None]) * .026]
        for Q in S_:
            r = g.uniform(.011, .024) * (1 + .30 * vnoise(np.c_[u * 9, 0 * u, 0 * u + i], 1., seed + i, 2)) * np.interp(u, [0, .85, 1], [1.15, .85, .45 if kind == 'torn' else .9]); o.append(ptube(Q, r * L3(st, 1, 1.25, 1), L3(st, 6, 3, 3), 'barkfig', np.array((.66, .60, .50)) * g.uniform(.62, 1.0)))
        if kind != 'pair' and i % 3 != 1:                                      # a few leaves hold on to it
            n_ = L3(st, 16, 7, 0); j_ = np.sort(g.integers(m // 6, m - 1, n_)); y = nz(g.normal(0, 1, (n_, 3)) * [1, 1, .3] - UP * .6); o.append(many(st, TN.names('cliS'), S_[0][j_], y, nz(UP + g.normal(0, .5, (n_, 3))), g.uniform(.20, .42, n_), np.array((.70, .76, .50)) * g.uniform(.7, 1.1, (n_, 1)), g, .2, .2, tap=(1, 1, 1), res=(2, 2), dark=.9))
    n = L3(st, 17, 9, 0); z = 2.6 + (min(top, 13.) - 2.6) * g.random(n) ** 1.3; a = np.where(g.random(n) < .6, a0 + g.normal(0, .8, n), g.uniform(0, 6.28, n)); P = one(z, a, z * 0 - .01); N = nz((one(z, a, z * 0 + .3) - P) * [1, 1, 0] + UP * .35); o.append(ferns(st, P, N, g.uniform(.24, .62, n), g, 8)); return join(o)
def mossy(p, seed, z1, k=.55, side=None):
    """green bloom of moss on the side of a stem that the sun does not reach, strongest near the ground, torn at its rim, faint above z1"""
    s = -nz(SUN * [1, 1, 0]) if side is None else side; n = normals(p); v = p.v; a = (n @ s) * .75 + .55 * vnoise(v * [1, 1, .45], 1.3, seed + 61, 3) + .30 * vnoise(v * [1, 1, .6], 4.5, seed + 62, 2); w = sstep(.25, 1.0, a) * sstep(z1, z1 * .15, v[:, 2]) * k; return p.cp(c=p.c * (1 + (np.array((.68, .78, .48)) - 1) * w[:, None]))
def heavy(T, g, n, M, H, r0):
    """the big limbs of an old yang na. M: (height on the stem, end height (shares of the tree), direction in degrees, reach in m, size of its cloud, thickness at the foot). A limb leaves the stem at 40 to 60 degrees, or the end of
    the stem as one of its forks, bends two or three times as if it had looked for the light, and gives off side limbs from its outer half. Returns the clouds and the thickness that the wood must have at least"""
    B, F = [], []
    for z0, z1, az, R, rc, rf in M:
        a = math.radians(az); d = np.array([math.cos(a), math.sin(a), 0]); s = np.array([-d[1], d[0], 0]); j = int(np.argmin(np.abs(T.P[:n, 2] - z0 * H))); p0 = T.P[j]; e = np.array([*(T.P[n - 1, :2] * .5 + d[:2] * R), z1 * H]) if z0 < .66 else np.array([*(p0[:2] + d[:2] * R), z1 * H]); L = np.linalg.norm(e - p0); k = max(6, int(round(L / .62))); t = np.linspace(0, 1, k + 1)
        top = z0 > .66; q = hermite(p0, (d * (.9 if top else 1.25) * R + UP * (e[2] - p0[2]) * (.75 if top else .25)), e, d * R * .35 + UP * (e[2] - p0[2]) * 1.25, k + 1); w = g.uniform(.55, 1.) * .075 * L; f = g.uniform(1.5, 2.3); ph = g.uniform(0, 6.28); env = np.sin(np.pi * np.minimum(t * 1.15, 1)) ** .8; q = q + s * (w * np.sin(t * np.pi * f + ph) * env)[:, None] + UP * (.6 * w * np.sin(t * np.pi * f * 1.3 + ph + 1.7) * env)[:, None] + np.cumsum(g.normal(0, .035, (k + 1, 3)), 0) * env[:, None]
        i = T.path(q[1:], j); F.append((i, rf * r0 * (1 - .72 * t[1:] ** .85))); B.append([*(e + UP * rc * .15), rc, rc * g.uniform(.88, 1.08), rc * .52]); sg = g.choice([-1., 1.])
        for u, l in ((.74, 1.), (.50, .85)) + (((.33, .8),) if L > 5.5 else ()):
            x = np.array([np.interp(u, t, q[:, c]) for c in range(3)]); sg = -sg; r = rc * l * g.uniform(.60, .80); m = r + rc * .72 + g.uniform(.1, .6); y = x + nz(s * sg + d * g.uniform(.05, .5)) * m * .92 + UP * g.uniform(.35, .62) * m; k2 = max(3, int(round(m / .5))); t2 = np.linspace(0, 1, k2 + 1); q2 = x + (y - x) * t2[:, None] + UP * (.16 * m * (t2 * t2 - t2))[:, None] + s * (.10 * m * np.sin(t2 * 5 + ph) * t2 * (1 - t2) * 2)[:, None]; h = i[int(np.clip(round(u * k) - 1, 0, k - 1))]; i2 = T.path(q2[1:], h); F.append((i2, rf * r0 * (1 - .72 * u ** .85) * .62 * (1 - .7 * t2[1:]))); B.append([*(y + UP * r * .1), r, r * g.uniform(.88, 1.1), r * .54])
    return np.array(B), F
def yangna(st, seed, H, r0, lean, M, nd, rd, zb, cardsn, flat=.44, own=(1., .98, .95), stubs=4, dens=5.2, fill=.28, s0=.95, dead=(), rise=.75, zt=.17, **tk):
    """M: list of the heavy limbs, see heavy()"""
    g = rng(seed); T = Tree(st, seed); n = 46; top = H * (zb + zt); sp = spine(st, top, n, lean, st.pick(.10, .22, 1), seed); sp[:, :2] += wander(g, n, st.pick(.10, .25, .1))[:, :2]; T.path(sp); dead = np.array(dead, float).reshape(-1, 3) * [1, 1, H] + [*sp[-1, :2], 0]
    B, F = heavy(T, rng(seed + 6), n, M, H, r0); C = domes(g, B, nd, rd, flat, jr=.28, spread=.84, low=-.20); forks(T, C, H * zb, n, .55, .35, .10, .12, .10, .7, (52, 20), 46, only=np.arange(n, len(T.P))); lim = np.arange(n, len(T.P))
    T.colonise(shellpts(g, C, st.pick(dens, dens * .85, 1) * L3(st, 1, .40, .15), low=-.15, thick=.85), .42 * L3(st, 1, 1.7, 2.6), .50 * L3(st, 1, 1.6, 2.4), .10, .13, lim)
    for x in dead: m = len(T.P); forks(T, np.array([[*x, .5, .5, .3]]), H * zb, n, .9, rise * .6); T.colonise(x + g.normal(0, 1, (L3(st, 26, 9, 4), 3)) * [1.0, 1.0, .8], .42 * L3(st, 1, 1.6, 2.4), .42, .1, .22, np.arange(m, len(T.P)))
    T.radii(st.pick(.0095, .012, 1), r0); T.relax(1, n); z = T.P[:n, 2]; T.r[:n] = r0 * np.interp(z / H, [0, zb * .9, zb + .03, zb + zt], [1.04, .77, .66, .36]) * (1 + .10 * np.exp(-z / 2.4))
    for i, r in F: T.r[i] = np.maximum(T.r[i], r)
    if st.k == 'H': T.cut(np.r_[breaks(T, g, 3, .05, .11, H * .5)].astype(int))
    bt = yangtint(st, seed, st.pick(own, (.84, .83, .81), 1)); bu = [(g.uniform(3, H * zb), g.uniform(0, 6.28), g.uniform(.14, .32), g.uniform(.03, .11)) for _ in range(st.pick(9, 14, 1))]; sh_ = rng(seed + 71).uniform(0, 2, 2)
    tr, sf, ribs = columnbole(T, n, 'barkyangna', st, seed, 88, int(rng(seed + 3).integers(6, 9)), (.35, 1.35), (.20, .42), .34, bu, st.pick(.018, .026, 1)); tr.uv = tr.uv + sh_; tr.c = tr.c * bt(tr.v, normals(tr)); tr = mossy(tr, seed, H * zb * .8, st.pick(.46, .75, 0)); br = st.pick(np.array((.66, .60, .54)), np.array((.52, .49, .46)), 1); o = [tr, limbs(T, 'barkyangna', st, .015, lambda P, r: br * np.clip(.72 + 1.6 * r, .72, 1.18)[:, None])]
    if st.lod < 2: gk = rng(seed + 90); o += [knot(st, sf, 3.2 + (H * zb - 4.5) * ((i + gk.random()) / 8) ** 1.15, gk.uniform(0, 6.28), gk.uniform(.10, .24), bt, st.k == 'H' and i % 3 == 0) for i in range(8)]
    for i in range(stubs):                                                    # pruned limbs left as short stumps
        z_, a_ = g.uniform(H * .3, H * zb), g.uniform(0, 6.28); q, e = [sf(np.array([z_]), np.array([a_]), np.array([v]))[0] for v in (-.1, .9)]; d = nz(nz(e - q) + UP * .45); L = g.uniform(.12, .55) * st.pick(1, 2.2, 1); rr = g.uniform(.07, .14); t = np.linspace(0, 1, 5); P = q + d * (t * L)[:, None] + UP * (t ** 2 * L * .15)[:, None]; o += [ptube(P, rr * (1 + .5 * np.exp(-t * 6)) * (1 - .15 * t), st.n(9, 5), 'barkyangna'), snag(P[-1], d, rr * .85, g, 'barkyangna', st)]
    o.append(sash(st, sf, 1.62, st.pick(2.26, 2.18, 2.5), g, slope=st.pick(.03, .07, .03))); o.append(foothill(st, sf, ribs, seed, r0 * 1.15, soil=st.pick((.60, .60, .56), (.50, .48, .46), 1)))
    if st.lod < 2: q = sf(np.array([2.9]), np.array([-1.35]), np.array([.035]))[0]; e = sf(np.array([2.9]), np.array([-1.35]), np.array([1.]))[0]; d = nz((e - q) * [1, 1, 0]); o.append(box(.20, .012, .15, .003, 'metal').tint(st.pick((.10, .34, .20), (.12, .20, .15), 1)).rot('z', math.degrees(math.atan2(d[1], d[0])) + 90).mv(*q)); o.append(box(.15, .014, .025, .002, 'metal').tint(st.pick((.95, .95, .9), (.5, .5, .45), 1)).rot('z', math.degrees(math.atan2(d[1], d[0])) + 90).mv(*(q + d * .002 + [0, 0, .02])))
    sk_ = np.r_[np.c_[dead, np.full(len(dead), 2.5)], np.c_[dead * [1.28, 1.28, 1.02], np.full(len(dead), 2.7)]] if len(dead) else None
    if st.k == 'H': X, q = deadboughs(st, T, B, rimboughs(B, rng(seed + 5), 3), seed, 1.0, 1.15); sk_ = X if sk_ is None else np.r_[sk_, X]; o.append(q)
    o.append(sprays(st, T, C, TN.names('yang'), TN.names('yangC'), cardsn * st.pick(1, .62, 1), seed, big=1.35, fill=fill, s0=s0, wild=.62, face=(.72, .50, .85), coh=.66, jit=.38, tipw=2., var=.13, **{**dict(hi=(1.02, 1.05, .90), lo=(.40, .45, .42), yellow=.08, warm=.12, vox=.9), **tk}, skip=sk_, **{**MIST, 'far2': 1.50, 'n2': .056})); o.append(bare(st, T, st.pick(110, 150, 1), 1.0, seed)); q = []
    for x in dead:                                                             # dead boughs: twigs grow on the wood that is there
        j = np.flatnonzero((np.linalg.norm(T.P - x, axis=1) < 2.6) & (T.r < .05) & (T.r > .010)); m = min(len(j), L3(st, 22, 8, 0))
        if m: j = g.choice(j, m, replace=False); q.append(cards(st, 'twigs', T.P[j], nz(T.dirs()[j] + g.normal(0, .35, (m, 3))), g.normal(0, 1, (m, 3)), g.uniform(.5, 1.0, m), np.ones(3) * g.uniform(.8, 1.1, (m, 1)), g, .05, .05, tap=(1, 1, 1), res=(2, 2), dark=1.))
    o += q
    if st.k == 'N': o.append(epiphytes(st, T, g, 8, .10, .5, H * .5))
    else: o += [cloak(st, tr, T, 520, seed, H * (zb + .04), r0 * .25, 2.5, .56, .02, (.015, .16), .62), curtains(st, T, 16, seed, (1.6, 4.4), .035, .30, H * zb), shelf(st, sf, g, 10, 1., 8.), guests(st, sf, seed, r0, H * zb)]
    return moor(st, T, o, 'barkyangna')
@asset('YangNa_A', GR, 'ต้นยางนา ถนนเชียงใหม่-ลำพูน ต้นที่ 1')
def yang_a(st):
    M = [(.515, .650, 25, 5.5, 1.40, .34), (.550, .700, 205, 5.8, 1.45, .36), (.590, .765, 115, 5.1, 1.40, .36), (.625, .800, 300, 5.4, 1.45, .38),                 # shape of the tree at Wat Pa Daet: limbs one above the other, each with its own cloud, sky between them
         (.695, .890, 70, 3.7, 1.45, .44), (.700, .865, 165, 4.3, 1.40, .42), (.700, .910, 245, 3.2, 1.40, .42), (.700, .960, 350, .9, 1.45, .46)]
    return yangna(st, 11, 32., .54, (.5, -.3), M, 6, .98, .50, 23000, .48, zt=.20, dens=6.2, own=(1.03, 1.03, 1.02), hi=(1.24, 1.22, .92))
@asset('YangNa_B', GR, 'ต้นยางนา ถนนเชียงใหม่-ลำพูน ต้นที่ 2')
def yang_b(st):
    M = [(.452, .535, 208, 5.0, 1.35, .27), (.530, .650, 75, 5.6, 1.45, .34), (.560, .695, 330, 5.9, 1.50, .36), (.600, .750, 165, 5.5, 1.50, .36), (.640, .800, 255, 5.7, 1.50, .38),      # the older tree by the city pillar: taller, one limb far below the others, more and smaller tops
         (.690, .865, 20, 4.8, 1.50, .42), (.695, .885, 120, 4.1, 1.45, .40), (.700, .905, 215, 3.6, 1.45, .40), (.700, .925, 300, 3.0, 1.40, .38), (.700, .964, 90, .7, 1.45, .44)]
    return yangna(st, 47, 35., .66, (-1.0, .5), M, 6, 1.02, .46, 30000, .56, stubs=6, zt=.24, dens=6., own=(.94, .935, .92), yellow=.16, hi=(1.20, 1.19, .92))
# ------------------------------------------------------------------ wide trees whose limbs are looked at from below
def spread(st, seed, sp, B, nd, rd, m, r0, zmin, tip, vox, dens=5., step=.42, kill=.50, flat=.42, up=.10, wob=.24, bw=.08, rise=.30, bal=.10, roots=(), lump=.05, moss=(.35, .8), base=(1, 1, 1), cuts=(7, .05, .16), low=.05, rmin=.12, lim0=.013, lift=.8, k=.6, thick=.25, hd=.62, order2=.25, extra=None, prim=None, prise=.5, fat=None):
    """trunk line sp; limbs to the boughs B, branches to their domes, twigs to the shell of the domes; near wood is one soft body"""
    g = rng(seed); T = Tree(st, seed); n = len(sp); T.path(sp); B = np.asarray(B, float)
    if prim is not None: T.scaffold(prim, zmin, .6, .1, prise, bw * 1.1, .9, trunk=n)
    T.scaffold(B, zmin, .7, bal, rise, bw, lift, enter=.6); C = domes(g, B, nd, rd, flat); T.scaffold(C, zmin, .5, .30, order2, .085, lift * .8, enter=.5); lim = np.arange(n, len(T.P)); T.colonise(shellpts(g, C, dens * st.pick(1, hd, 1) * L3(st, 1, .42, .16), low, thick), step * L3(st, 1, 1.7, 2.6), kill * L3(st, 1, 1.6, 2.4), up, wob, lim); T.radii(tip * st.pick(1, 1.1, 1), r0) if fat is None else fatten(T, tip * st.pick(1, 1.1, 1), r0, *fat); T.relax(2, n)
    if extra: extra(T, n)
    if st.k == 'H': T.cut(breaks(T, g, cuts[0], cuts[1], cuts[2], zmin))
    v = vox * L3(st, 1, 2.1, 5.2); rm = max(rmin, v * .8); bt = barktint(st, seed, st.pick(*moss, 1), 1.6, base); w = T.wood(rm, v, m, k, roots, bt, lump * L3(st, 1, .7, .3)); b_ = np.asarray(base) * .92; return T, C, w + T.tubes(m, L3(st, lim0, lim0 * 2, lim0 * 4.5), rm, nseg=lambda r: int(np.clip(round((3.2 + 34 * r) / (1, 1.5, 2.2)[st.lod]), 3, 24)), tint=lambda P, r: b_ * np.clip(.74 + 1.6 * r, .74, 1.1)[:, None], sub=st.lod == 0)
def fatten(T, tip, base, top=.40, at=.42):
    """limb sizes as in old broad trees: the big limbs keep their thickness (r ~ load^top), the last twigs taper fast"""
    N = len(T.P); c = np.zeros(N); leaf = np.ones(N, bool); leaf[T.par[T.par >= 0]] = False; c[leaf] = 1
    for i in range(N - 1, 0, -1):
        if T.par[i] >= 0: c[T.par[i]] += c[i]
    L = math.log(max(c[0], 3)); T.r = np.exp(np.interp(np.log(np.maximum(c, 1)) / L, [0, at, 1], [math.log(tip), math.log(base) - top * (1 - at) * L, math.log(base)])); return T.r
def fan(g, n, r, z, a0=0., jr=.12, jz=.4): a = a0 + 2 * np.pi * (np.arange(n) + g.uniform(-.24, .24, n)) / n; q = r * g.uniform(1 - jr, 1 + jr, n); return np.stack([np.cos(a) * q, np.sin(a) * q, z + g.uniform(-jz, jz, n)], 1)
def parasol(g, rings, zc, drop, r, flat, jz=.35, a0=0., e=2., sq=(1, 1)):
    """boughs on a wide dome: rings of (count, radius); z falls from zc by `drop` at the radius of the last ring"""
    o = []; R = rings[-1][1]
    for i, (n, q) in enumerate(rings): a = a0 + i * 1.1 + 2 * np.pi * (np.arange(n) + g.uniform(-.28, .28, n)) / max(n, 1); d = q * g.uniform(.88, 1.12, n); s = r * g.uniform(.8, 1.2, n); o.append(np.stack([np.cos(a) * d * sq[0], np.sin(a) * d * sq[1], zc - drop * (d / R) ** e + g.uniform(-jz, jz, n), s, s * g.uniform(.85, 1.1, n), s * flat], 1))
    return np.concatenate(o)
def wild(st, T, w, seed, sleeve=520, zs=5.2, rs=.10, n=16, L=(1., 4.), rlo=.035, rhi=.40, zmin=3., roots=0, clear=1.0, **k):
    """what the climbers do to a tree of the town that nobody cuts: sleeve up the trunk and the first limbs, curtains from the boughs; thin roots only on figs"""
    return [cloak(st, w, T, sleeve, seed, zs, rs, **k), curtains(st, T, n, seed, L, rlo, rhi, zmin, clear=clear)] + ([hangers(st, T, roots, 2.6, 'rootlets', .05, .4, zmin + 1, seed + 1)] if roots else [])
"""rain tree, photographs from the Mekong (Si Phan Don) and Hawaii: trunk 1.3 m thick, 2 to 3 m high, then 6 to 8 heavy limbs like a bowl that go
out and up and lie down level at the ends; crown 26 m wide and 15 m high, a shallow dome; all leaves in a thin skin (1.5 to 2.5 m) of small flat
layers on top, below it a net of bare dark branches; skin #8a9438 in the sun, #3c4a1c in the shade; bark dark grey-brown, rough, ferns on the limbs."""
@asset('RainTree', GR, 'ต้นจามจุรี (ฉำฉา)')
def raintree(st):
    def rise_(T, n):
        """no limb leaves the trunk below the crotch or sags towards the ground: heavy limbs start at 2.3 m and climb"""
        q = np.hypot(T.P[:, 0] - .2, T.P[:, 1]); i = np.arange(len(q)) >= n; z = np.where(T.r > .04, 2.35 + .42 * np.minimum(q, 4.5), 2.6 + .30 * np.minimum(q, 6.)); low = i & (T.P[:, 2] < z + .5); u = T.P[low, 2] - z[low]; T.P[low, 2] = z[low] + .5 * np.exp((np.minimum(u, .5) - .5) / .9); f = i & (T.par < n) & (T.P[T.par, 2] < 2.2); T.par[f] = n - 2
    seed = 21; g = rng(seed); sp = spine(st, 2.9, 6, (.35, .2), st.pick(.08, .2, 1), 1.); B = parasol(g, [(3, 2.4), (9, 6.0), (15, 10.0), (22, 14.2)], 12.6, 4.4, 2.55, .24, .40, .3, 2.2, (1.05, .97)); B[:, 3:6] *= 1 - .26 * (np.hypot(B[:, 0], B[:, 1])[:, None] / 14.6) ** 3; pr = fan(g, 9, 5.2, 7.2, .2, .18, .6)
    T, C, w = spread(st, seed, sp, B, 6, 1.12, 'barkrain', .90, 2.0, .0095, .132, 4.6, .46, .52, .30, .02, .24, .10, .20, .08, rootrun(g, .85, 9, 3.2, 1.0, .34), .07, (.80, .9), st.pick((.74, .72, .66), (.66, .65, .62), 1), (3, .06, .12), order2=.18, lift=.55, low=.2, hd=.85, prim=pr, prise=.9, fat=(.48, .42), extra=rise_); o = [w]; X, q = deadboughs(st, T, B, rimboughs(B, rng(3), 5), seed) if st.k == 'H' else (None, Part()); o.append(q)
    o.append(sprays(st, T, C, TN.names('rain'), TN.names('rainC'), st.pick(50000, 38000, 1), seed, .0, .6, .50, (1.0, .40, .75), s0=1.0, fill=.20, vox=.8, lo=np.array(st.pick((.38, .43, .36), (.44, .50, .44), 1)) * L3(st, 1, .90, .95), hi=np.array(st.pick((.98, .96, .74), (1.02, 1.02, .82), 1)) * L3(st, 1, .90, .95), var=.07, coh=.75, warm=.12, yellow=.03, jit=.42, skip=X, kite=dict(fold=.24, droop=.20), n1=.305, far1=.92, n2=.060, far2=1.72)); o.append(bare(st, T, st.pick(140, 150, 1), 1.0, seed, up=0))
    if st.k == 'N': o.append(epiphytes(st, T, g, 34, .10, .5, 3., .5))
    else: o += wild(st, T, w, seed, 900, 6.8, .12, 38, (1.6, 4.4), .035, .45, 4.8, gap=-.14) + [epiphytes(st, T, g, 12, .12, .5, 3.2, .6)]
    return moor(st, T, o, 'barkrain')
"""bodhi, photographs from Don Det (Laos, whole tree at golden hour) and Bihar: trunk of fused stems and ribs, 1.4 m thick, pale grey; opens at 3 m into
5 to 7 steep limbs; crown as high as wide (15 m), rounded, made of upright pointed tufts, dense, outline prickly from single hanging leaves; leaves
#7f9a3e against the light, #2f4218 inside. In a wat: orange and yellow cloth round the trunk, forked poles that hold up the limbs."""
@asset('BodhiTree', GR, 'ต้นศรีมหาโพธิ์กับไม้ค้ำ')
def bodhi(st):
    seed = 33; g = rng(seed); sp = spine(st, 4.2, 8, (.3, -.2), st.pick(.10, .25, 1), 2.); B = crownof(rng(12), 25, 6.0, 15.4, [(0, 6.2), (.25, 7.9), (.55, 7.6), (.82, 5.4), (1, 2.2)], 2.3, .85, inner=.30, jz=.4, a0=.8)
    T, C, w = spread(st, seed, sp, B, 6, 1.18, 'barkfig', .70, 2.9, .0085, .094, 5.6, .40, .48, .72, .14, .24, .08, .55, .25, strands(g, .60, 9, 3.9) + rootrun(g, .85, 11, 3.4, .8, .24, .2), .05, (.35, .85), st.pick((.95, .92, .86), (.95, .95, .95), 1), (3, .05, .10), order2=.5, low=-.1, hd=.85, fat=(.42, .40)); X, q = deadboughs(st, T, B, rimboughs(B, rng(4), 3), seed) if st.k == 'H' else (None, Part()); o = [w, q, props(st, T, g, st.pick(9, 8, 6), (2.0, 5.2), (3.4, 7.6))]
    sk = skinof(w, sp, 1.3, 2.2, pad=.01); o.append(robe(st, sk, 1.36, st.pick(1.86, 1.80, 2.0), g, -1.57, st.pick((1., .52, .05), (.60, .34, .12), 1)))
    if st.k == 'N': o.append(robe(st, sk, 1.90, 2.16, g, -.9, (1, .78, .20), True, 1))
    o.append(sprays(st, T, C, TN.names('bod'), TN.names('bodC'), st.pick(19000, 14000, 1), seed, .10, .55, .52, (.65, .62, .80), s0=.96, fill=.12, vox=.8, lo=(.42, .50, .42), hi=(1.02, 1.05, .88), var=.13, coh=.62, yellow=.08, warm=.12, jit=.42, skip=X, **MIST)); o.append(bare(st, T, st.pick(60, 110, 1), 1.1, seed))
    if st.k == 'N': o.append(sprays(st, T, C, TN.names('bod'), TN.names('bodC'), 1500, seed + 40, .30, .9, .40, (.65, .62, .80), rmax=.012, s0=.80, fill=.12, vox=.8, lo=(.95, .98, .42), hi=(1.35, 1.30, .56), var=.12, yellow=0, warm=.10, jit=.10, inner=.8, under=.8, tipw=6., **MIST))
    if st.k == 'H': o += wild(st, T, w, seed, 560, 6.6, .11, 15, (1., 3.2), .035, .32, 4.4, 20, zlo=2.0)
    if st.lod == 0 and st.k == 'N': o.append(fallen(st, g, 70, 1.2, 6., ['heart', 'dead3'], .13))
    return moor(st, T, o, 'barkfig')
"""banyan (Ficus benghalensis / ไทรย้อย), photographs from Andhra Pradesh (roadside tree) and Coimbatore: low dense dark crown, wider than high, of
thick rounded masses, leaves in glossy rosettes; the trunk is a cage of smooth pale grey roots grown together, 2.5 m through; below every big limb
hang bundles of thin brown roots, the ones that reached the ground have become pillars that split into fans of roots at the foot."""
@asset('BanyanTree', GR, 'ต้นไทรย้อย')
def banyan(st):
    seed = 58; g = rng(seed); gg = rng(5); sp = spine(st, 4.2, 8, (.2, .3), st.pick(.10, .25, 1), .6); B = parasol(g, [(3, 2.4), (8, 5.6), (13, 8.8), (15, 10.8)], 13.8, 6.2, 2.45, .55, .5, .3, 1.8, (1.03, 1.08)); pr = fan(g, 8, 4.6, 7.2, .5, .2, .9); R = strands(g, .95, 13, 4.6, 1.1, .30) + strands(g, 1.15, 11, 4.0, .7, .17) + rootrun(g, 1.25, 17, 3.7, .75, .20, .1, wig=.7, seg=11); thin = []
    def pillars(T, n):
        big = np.flatnonzero((T.r > .085) & (T.P[:, 2] > 3.2)); N = st.pick(27, 24, 1)
        for i in range(N):
            a = 2 * np.pi * i / N + gg.uniform(-.25, .25); d = gg.uniform(2.6, 9.4); t = np.linspace(0, 1, 9); x = np.array([math.cos(a) * d, math.sin(a) * d]); w = wander(gg, 9, .16); rr = gg.uniform(.04, .10) if i % 3 else gg.uniform(.12, .20); j = big[np.argmin(np.linalg.norm(T.P[big, :2] - x, axis=1))]; top = T.P[j]; b = np.array([top[0] + gg.normal(0, .3), top[1] + gg.normal(0, .3), -.15]); P = b + (top - b) * t[:, None] + w; P[:, 2] = b[2] + (top[2] - b[2]) * t; q = rr * (1 + 1.1 * np.exp(-t * 9) + .35 * np.exp(-(1 - t) * 10)); R.append((P, q))
            if rr > .08: R.extend([(a_ + [b[0], b[1], 0], b_) for a_, b_ in rootrun(gg, rr * 1.9, 6, 3.6, .30, .28, gg.random(), .06, .5, 6)])
            for _ in range(st.pick(5, 6, 1)): s = gg.normal(0, .12, 2); thin.append((P + np.stack([s[0] * np.sin(t * np.pi * gg.uniform(.6, 1.4)) * 1.6, s[1] * np.cos(t * 3) * 1.4, t * 0], 1), rr * gg.uniform(.16, .42) + .004))
    bs = st.pick((.66, .56, .44), (.95, .95, .95), 1); T, C, w = spread(st, seed, sp, B, 7, 1.22, 'barkfig', .95, 2.6, .0100, .185, 4.6, .42, .50, .56, .06, .26, .09, .25, .25, R, .055, (.35, .85), bs, (3, .05, .11), low=-.25, prim=pr, prise=.7, fat=(.42, .40), extra=pillars, k=.45, rmin=.13, hd=.85); X, q = deadboughs(st, T, B, rimboughs(B, rng(6), 4), seed) if st.k == 'H' else (None, Part()); o = [w, q]
    if st.lod < 2: o += [ptube(P, np.full(len(P), r), L3(st, 5, 3, 3), 'barkfig', np.array(bs) * gg.uniform(.78, .98)) for P, r in thin[::L3(st, 1, 3, 9)]]
    big = np.flatnonzero((T.r > .05) & (T.P[:, 2] > 3.2)); t = np.linspace(0, 1, 5); col = np.array(st.pick((.56, .42, .30), (.7, .62, .55), 1))
    for i in range(int(st.pick(112, 120, 1) * L3(st, 1, .35, .14))):          # curtains: 3 to 9 roots side by side below a limb
        j = big[gg.integers(len(big))]; p = T.P[j]; dr = T.dirs()[j]; L0 = min(gg.uniform(1.0, 5.2), p[2] - .5)
        for q in range(L3(st, gg.integers(3, 9), 2, 1)): L = L0 * gg.uniform(.45, 1.05); r0 = gg.uniform(.005, .016) * L3(st, 1, 1.7, 3.2); b = p + dr * gg.uniform(-.35, .35) + gg.normal(0, .05, 3); s = gg.normal(0, .12, 2); o.append(ptube(b + np.stack([wander(gg, 5, .06)[:, 0] + s[0] * t, wander(gg, 5, .06)[:, 1] + s[1] * t, -L * t], 1), r0 * (1 - .7 * t), 3, 'barkfig', col * gg.uniform(.75, 1.15)))
    o.append(hangers(st, T, st.pick(280, 330, 1), st.pick(2.1, 2.8, 1), 'rootlets', .05, .5, 3.4, seed))
    o.append(sprays(st, T, C, TN.names('fic'), TN.names('ficC'), st.pick(30500, 22500, 1), seed, .10, .6, .50, (.70, .62, .80), s0=1.02, fill=.22, vox=.8, lo=(.38, .46, .42), hi=(1.00, 1.04, .90), var=.13, coh=.62, yellow=.06, warm=.12, jit=.45, skip=X, jn=L3(st, .45, .80, .80), **{**MIST, 'n1': .19, 'n2': .040})); o.append(bare(st, T, st.pick(40, 110, 1), 1.1, seed))
    if st.k == 'N': o.append(epiphytes(st, T, g, 26, .10, .5, 3., .5))
    else: o += wild(st, T, w, seed, 620, 6.0, .12, 15, (1., 3.4), .04, .40, 4.2)
    if st.lod == 0 and st.k == 'N': o.append(fallen(st, g, 60, 1.6, 6., ['dead3', 'dead2'], .15))
    return moor(st, T, o, 'barkfig')
def ends(T, q, rmax, zmin=0., flat=1., skip=None):
    """tips of the thinnest wood, thinned to one per cube of q metres: node numbers. The leaves of every level stand on the same boughs, so nothing pops"""
    leaf = np.ones(len(T.P), bool); leaf[T.par[T.par >= 0]] = False; i = np.flatnonzero(leaf & (T.r <= rmax) & (T.P[:, 2] > zmin)); p = T.P[i]
    if skip is not None and len(skip): k = (np.linalg.norm(p[:, None] - skip[None, :, :3], axis=2) > skip[None, :, 3]).all(1); i, p = i[k], p[k]
    return i[np.sort(np.unique(np.floor(p / q * [1, 1, flat]).astype(int), axis=0, return_index=True)[1])]
"""teak, photographs teak2 (Gujarat) and Tectona grandis on Commons (falling leaves, plantation in the dry season): one straight pale grey-brown stem that goes on to the top; limbs in turns round it, the lower ones nearly level and long,
the upper ones steep and short; leaves stand in crossed pairs at the ends of thick twigs only, 25 to 45 cm, hang at the tip; so the crown is a loose pile of leaf clouds with limbs and sky between them. In December a third of the
leaves is straw or brown, some twigs are already bare, and the dry panicles of the last rains stand stiff on the outermost twigs of the upper crown, their stalks go on from the wood."""
@asset('TeakTree', GR, 'ต้นสัก')
def teak(st):
    seed = 71; g = rng(seed); H = 21.8; T = Tree(st, seed); n = 34; sp = spine(st, H * .93, n, (.3, .5), st.pick(.12, .3, 1), .4); T.path(sp); at_ = lambda z: np.array([np.interp(z, sp[:, 2], sp[:, i]) for i in (0, 1)]); B, K = [], []
    m = 23; z0 = H * (.335 + .575 * ((np.arange(m) + .5) / m) ** .92) + g.uniform(-.25, .25, m); az = 1.1 + np.arange(m) * 2.39996 + g.uniform(-.30, .30, m); R = np.interp(z0 / H, [.33, .42, .52, .66, .78, .88, .95], [3.8, 5.6, 5.9, 5.2, 4.1, 2.8, 1.5]) * np.where(np.arange(m) % 5 == 3, .62, 1.) * g.uniform(.84, 1.10, m); up_ = np.interp(z0 / H, [.33, .5, .7, .95], [.26, .42, .66, 1.05]) * g.uniform(.8, 1.2, m)
    for i in range(m):                                                         # limb: leaves the stem at 40 to 60 degrees, soon more level, the end lifts again
        k = max(5, int(round(R[i] / .55))); t = np.linspace(0, 1, k + 1); c, s = math.cos(az[i]), math.sin(az[i]); a = np.append(at_(z0[i]), z0[i]); q = a + np.stack([c * R[i] * t, s * R[i] * t, R[i] * up_[i] * (1.35 * t - .75 * t ** 2 + .40 * t ** 3)], 1); q[1:] += np.cumsum(g.normal(0, .055, (k, 3)) * [1, 1, .6], 0); j = int(np.argmin(np.abs(T.P[:n, 2] - z0[i]))); L_ = T.path(q[1:], j); K.append(L_); side = np.array([-s, c, 0])
        for u, f in ((1., 0.), (.80, 1.), (.62, -1.), (.44, 1.), (.28, -1.)):
            l = R[i] * (1 - u) * .52 + .55; e = q[0] + 0; x = np.array([np.interp(u, t, q[:, d]) for d in range(3)]); r = np.interp(R[i], [1.4, 5.], [.72, 1.04]) * g.uniform(.80, 1.18)
            if u < .5 and (R[i] < 3.2 or g.random() < .35): continue
            B.append(np.r_[x + side * f * g.choice([1, 1, 1, -1]) * l * g.uniform(.8, 1.15) + np.array([c, s, 0]) * .25 * l * (f != 0) + UP * g.uniform(.22, .55), r * 1.10, r * 1.10, r * .62])
    B = np.array(B + [np.r_[sp[-1] + UP * .55, 1.0, 1.0, .85], np.r_[sp[-4] + [.8, -.5, .4], .85, .85, .6], np.r_[sp[-5] + [-.8, .4, .3], .85, .85, .6]]); forks(T, B, H * .30, n, .45, .10, .12, .07, .08, .55, (50, 24), 50)
    lim = np.arange(n - 4, len(T.P)); T.colonise(shellpts(g, B, 58. * st.pick(1, .8, 1) * L3(st, 1, .40, .16), -.60, .80), .25 * L3(st, 1, 1.6, 2.4), .27 * L3(st, 1, 1.6, 2.4), .16, .16, lim); T.radii(st.pick(.0125, .0125, 1), .255); T.relax(1, n); T.r[:n] *= 1 + .2 * (1 - np.clip(T.P[:n, 2] / (H * .4), 0, 1)); T.r[:n] = np.maximum(T.r[:n], .235 * np.interp(T.P[:n, 2] / H, [0, .33, .93], [1.1, .82, .16]))
    if st.k == 'H': T.cut(np.r_[breaks(T, g, 7, .03, .09, 6), [int(np.argmin(np.abs(T.P[:n, 2] - H * .87)))]].astype(int))
    bs = np.array(st.pick((1.02, .98, .92), (.9, .9, .9), 1)); tr, sf = bole(T, 'barkteak', st, 56, 3.6, .07, st.pick((.45, .7, 7, 7.), (.55, .9, 7, 7.), 1), .012, .03, [(g.uniform(2.4, 6), g.uniform(0, 6.28), .12, .05) for _ in range(4)], barktint(st, seed, st.pick(.10, .7, 1), 1.4, bs), seed); o = [tr, T.tubes('barkteak', L3(st, .009, .013, .019), first=False, tint=lambda P, r: bs * np.clip(.78 + 2.4 * r, .78, 1.05)[:, None], sub=st.lod == 0, nseg=lambda r: int(np.clip(round((3.2 + 34 * r) / (1, 1.7, 2.6)[st.lod]), 3, 20)))]
    i = ends(T, L3(st, .17, .46, .80), .06, H * .26); p, d = T.P[i], T.dirs()[i]; g = rng(seed + 77); m = len(i); _, ou, dn = near(p, B); cx = np.stack([np.interp(p[:, 2], sp[:, 2], sp[:, j]) for j in (0, 1)], 1); oh = nz(np.c_[p[:, :2] - cx, np.zeros(m)] + 1e-6); rel = np.hypot(p[:, 0] - cx[:, 0], p[:, 1] - cx[:, 1]) / 5.; hr = np.clip((p[:, 2] / H - .33) / .62, 0, 1)
    old_ = vnoise(p, .30, seed + 9, 2) * 1.2 + .5 * vnoise(p, .9, seed + 10, 2) + .30 * (hr - .5) + .25 * (rel - .5); bare_ = np.zeros(m, bool); q_ = np.quantile(old_, st.pick((.50, .68, .82, .94), (0, .1, .3, st.pick(1, .50, 1)), (0, 1, 1, 1))); bare_ = (old_ > q_[3])      # autumn comes bough by bough: green, yellow-green, straw, brown, bare
    if st.lod == 0:
        Q, D, Nn, Z, C_ = [], [], [], [], []; ax = nz(d * .8 + ou * .35 + UP * .30 + g.normal(0, .18, (m, 3))); u_ = ortho(np.tile([.31, .95, .05], (m, 1)), ax); v_ = np.cross(ax, u_); ph = g.uniform(0, 6.28, m)
        for q in range(3):                                                     # crossed pairs: the youngest small and steep, the oldest large and hanging
            for sg in (-1, 1): f = ph + q * np.pi / 2 + g.normal(0, .22, m); sd = (np.cos(f)[:, None] * u_ + np.sin(f)[:, None] * v_) * sg; ld = nz(sd * (.7, 1., 1.)[q] + ax * (.75, .30, .05)[q] - UP * (np.array((.10, .35, .60))[q] * g.uniform(.4, 1.9, (m, 1)))); k = ~bare_ & (g.random(m) < (.55, .97, .72)[q] * st.pick(1, .8, 1)); Q.append((p - ax * (.0 + .085 * q) + sd * .012)[k]); D.append(ld[k]); Nn.append(nz(UP * .85 + sd * .10 + ax * .35 + g.normal(0, .24, (m, 3)))[k]); Z.append(((.17, .27, .33)[q] * g.uniform(.80, 1.28, m))[k]); C_.append((old_ + (0, .02, .12)[q] + g.normal(0, .09, m))[k])
        Q, D, Nn, Z, C_ = [np.concatenate(q) for q in (Q, D, Nn, Z, C_)]; Z = Z / .90; r = (g.random(len(Q)) * 1000).astype(int); cl = np.where(C_ < q_[0], np.array([0, 1, 2, 0, 1])[r % 5], np.where(C_ < q_[1], np.array([3, 1, 3])[r % 3], np.where(C_ < q_[2], np.array([4, 3, 4, 6])[r % 4], np.array([6, 7, 7])[r % 3]))); cl = np.where((r % 17 == 0) & (cl < 4), 5, cl)
        t = tone(st, g, Q + D * Z[:, None] * .5, Z ** 2 * .42, seed, .8, st.pick((.52, .58, .50), (.6, .6, .55), 1), st.pick((1.22, 1.20, 1.0), (1.10, 1.08, .95), 1), var=.10, yellow=.03, warm=.06, k=.45); fine_ = np.arange(len(Q)) % 5 < 2
        for i in range(8):
            for w, rs in (((cl == i) & fine_, (3, 3)), ((cl == i) & ~fine_, (2, 3))): o.append(cards(st, f'teak_{i + 1}', Q[w], D[w], Nn[w], Z[w], t[w], g, .30, .26, tap=(1, 1, 1), res=rs, dark=.92) if w.any() else Part())
    else:
        k = ~bare_ | (g.random(m) < .2); p, d, ou, old2 = p[k], d[k], ou[k], (old_ + g.normal(0, .10, m))[k]; m = len(p); s = L3(st, 0, .95, 1.5 * 1.10) * g.uniform(.80, 1.12, m)
        for c_ in range(2):                                                    # two pictures through one another: no side from which a bough is a line
            y = nz(d * .5 + ou * .6 + UP * .12 + g.normal(0, .35, (m, 3)) - UP * .30 * c_); nr = nz(UP * .8 + ou * .35 + g.normal(0, .45, (m, 3))) if c_ == 0 else nz(np.cross(y, UP) + UP * .35 + g.normal(0, .25, (m, 3))); t = tone(st, g, p, s * s * .25, seed, .8, st.pick((.50, .56, .48), (.6, .6, .55), 1), st.pick((1.12, 1.10, .94), (1.05, 1.03, .92), 1), var=.10, yellow=.03, warm=.06, k=.45)
            cn = np.where(old2 < q_[0], 0, np.where(old2 < q_[1], 1, np.where(old2 < q_[2], 2, 3))); C4 = ['teakB1', 'teakB1', 'teakB2', 'teakC4'] if st.lod == 1 else ['teakC1', 'teakC2', 'teakC3', 'teakC4']; o += [cards(st, C4[j], (p - y * s[:, None] * .42)[cn == j], y[cn == j], nr[cn == j], s[cn == j], t[cn == j], g, .34, .26, tap=(1, 1, 1), res=L3(st, 0, (2, 3), (2, 2)), dark=.88) for j in range(4) if (cn == j).any()]
    o.append(bare(st, T, st.pick(40, 160, 1), .7, seed))
    if st.k == 'N':                                                            # last summer's panicles
        i = ends(T, L3(st, .42, .7, 1.3), .06, H * .50, .5); q = T.P[i]; cx = np.stack([np.interp(q[:, 2], sp[:, 2], sp[:, j]) for j in (0, 1)], 1); hr = (q[:, 2] / H - .5) / .48; e = np.hypot(np.hypot(*(q[:, :2] - cx).T) / 4.6, np.maximum(hr, 0)); _, ou, dn = near(q, B); w = e + .35 * ou[:, 2] + .5 * vnoise(q, .35, seed + 21, 2); m = min(L3(st, 120, 56, 16), len(i)); i = i[np.argsort(-w)[:m]]; m = len(i); P = T.P[i]; dr = nz(T.dirs()[i] * .5 + UP * .9 + g.normal(0, .16, (m, 3))); s = g.uniform(.42, .78, m) * L3(st, 1, 1.12, 1.35); c = np.array((1.10, 1.02, .92)) * g.uniform(.80, 1.12, (m, 1)); f = nz(np.cross(dr, g.normal(0, 1, (m, 3))))
        for c_ in range(L3(st, 2, 2, 1)): o.append(many(st, TN.names('teakP'), P - dr * .02, dr, f if c_ == 0 else np.cross(dr, f), s, c, g, .04, .10, tap=(1, 1, 1), res=(2, 2), dark=.95))
        if st.lod < 2: o += [ptube(np.stack([P[j] - dr[j] * .06, P[j] + dr[j] * s[j] * .32, P[j] + dr[j] * s[j] * .62]), np.array([.0085, .0062, .0035]) * L3(st, 1, 1.5, 1), 3, 'barkteak', np.array((.80, .68, .52))) for j in range(m)]
    else: o += [cloak(st, tr, T, 760, seed, H * .70, .06, .1, .50, -.30, (.03, .26)), curtains(st, T, 15, seed, (1., 4.), .025, .20, H * .30, (.7, 2.0), 1.4), shelf(st, sf, g, 7, .8, 5., .11)]
    if st.lod == 0: o.append(fallen(st, g, 130, .5, 5.6, ['teakD', 'teakE', 'teak_8'] if st.k == 'N' else ['teakD', 'teakE', 'dead2'], .38))
    return moor(st, T, o, 'barkteak')
def arms(T, g, n, z0, az, R, up_, jit=.055, step=.55, curve=(1.35, -.75, .40)):
    """limbs that leave a straight stem (its nodes are the first n) at the heights z0 towards az, R long, rising by R * up_; near the stem steeper, then nearly level, the end lifts again. Returns (points, share along) of each"""
    o = []
    for z, a_, r, u in zip(z0, az, R, up_): k = max(4, int(round(r / step))); t = np.linspace(0, 1, k + 1); j = int(np.argmin(np.abs(T.P[:n, 2] - z))); q = T.P[j] + np.stack([math.cos(a_) * r * t, math.sin(a_) * r * t, r * u * (curve[0] * t + curve[1] * t ** 2 + curve[2] * t ** 3)], 1); q[1:] += np.cumsum(g.normal(0, jit, (k, 3)) * [1, 1, .6], 0); T.path(q[1:], j); o.append((q, t))
    return o
def tufted(st, g, pos, ax, up_, size, tint, W, L, side, ends=None, at_=.60, off=.42, droop=.0):
    """needle tufts: two pictures from the side crossed along the twig and one star across it, so that a tuft is round from everywhere; the bare foot of the picture lies on the twig"""
    o = []; k = g.integers(0, len(side), len(pos)); P0 = pos - ax * (size * L * off)[:, None]
    for v in range(len(side)):
        q = k == v; P = []
        if not q.any(): continue
        for j in range(2): sh, x0, y0, w, h = CELL[side[(v + 2 * j) % len(side)]]; f = math.pi * (j / 2 + .13 * v); A, B = np.meshgrid([-1., 1.], [0., .55, 1.] if droop else [0., 1.], indexing='ij'); P.append(grid(np.stack([A * W / 2 * math.cos(f), B * L, A * W / 2 * math.sin(f) - droop * L * B ** 2], -1), sh, np.stack([x0 + w * (.5 + .4985 * A * (-1) ** (v + j)), 1 - y0 - h + h * (.002 + .996 * B)], -1)).tint(1.))
        if ends: sh, x0, y0, w, h = CELL[ends[v % len(ends)]]; e = W * .47; A, B = np.meshgrid([-1., 1.], [-1., 1.], indexing='ij'); P.append(grid(np.stack([A * e, A * 0 + at_ * L, B * e], -1), sh, np.stack([x0 + w * (.5 + .4985 * A), 1 - y0 - h * (.5 - .4985 * B)], -1)).tint(1.))
        o.append(place(join(P), P0[q], ax[q], up_[q], size[q], tint[q]))
    return join(o)
"""khasi pine, photographs pine1 (Bukidnon), pine2 (needles from close by) and Pinus kesiya on Commons (Da Lat): a slightly bent stem, clear for half its height or more, plates of grey-brown bark below, thin orange-brown flakes
above; limbs of very different length, level or climbing, bare inside; needles only in tufts at the twig ends, which gather to loose clouds with sky and dark branches between them; an uneven, domed top."""
@asset('KhasiPine', GR, 'สนสามใบ ม่อนแจ่มและดอยอินทนนท์')
def pine(st):
    seed = 83; g = rng(seed); H = 22.; T = Tree(st, seed); n = 36; sp = spine(st, H * .945, n, (1.3, .5), st.pick(.42, .6, 1), .2); T.path(sp); m = 28; f = (np.arange(m) + .5) / m
    z0 = H * (.475 + .445 * f ** .94) + g.uniform(-.55, .55, m); az = .6 + np.arange(m) * 2.39996 + g.uniform(-.45, .45, m); R = np.interp(z0 / H, [.47, .56, .68, .80, .92], [3.2, 4.7, 4.8, 3.9, 2.2]) * np.where(np.arange(m) % 4 == 2, .50, 1.) * g.uniform(.70, 1.16, m); up_ = np.interp(z0 / H, [.47, .65, .80, .93], [.14, .30, .55, 1.0]) * g.uniform(.35, 1.7, m); B = []
    for i, (q, t) in enumerate(arms(T, g, n, z0, az, R, up_, .075, .50, (1.0, -.60, .60))):
        c, s = math.cos(az[i]), math.sin(az[i]); side = np.array([-s, c, 0]); z_ = g.choice([-1., 1.])
        for u, f_ in ((1., 0.), (.86, 1.), (.72, -1.), (.55, 1.)):
            if u < .6 and (R[i] < 3. or g.random() < .5) or u < .8 and g.random() < .15: continue
            l = R[i] * (1 - u) * .60 + .62; x = np.array([np.interp(u, t, q[:, d]) for d in range(3)]); r = np.interp(R[i], [1.2, 4.4], [.62, .92]) * g.uniform(.74, 1.24); B.append(np.r_[x + side * f_ * z_ * l * g.uniform(.8, 1.2) + np.array([c, s, 0]) * .30 * l * abs(f_) + UP * g.uniform(-.10, 1.05), r * 1.24, r * 1.24, r * .92])
            if u > .6 and g.random() < st.pick(.55, .25, 1): h_ = B[-1]; B.append(np.r_[h_[:3] - np.array([c, s, 0]) * r * g.uniform(.5, 1.1) + side * g.uniform(-.7, .7) * r + UP * r * g.uniform(.55, 1.15), h_[3:] * g.uniform(.68, .92)])      # second head above the first, so the layers run together
    B = np.array(B + [np.r_[sp[-1] + UP * .50, .80, .80, .80], np.r_[sp[-3] + [.75, .3, .45], .75, .75, .5], np.r_[sp[-3] + [-.6, -.6, .4], .75, .75, .5], np.r_[sp[-5] + [-.7, .8, .4], .8, .8, .5]]); forks(T, B, H * .47, n, .42, .10, .12, .08, .08, .55, (56, 28), 52); m0 = len(T.P); par0 = np.array(T.par[:m0])
    T.colonise(shellpts(g, B, 72. * st.pick(1, .8, 1) * L3(st, 1, .42, .16), -.45, .65), .20 * L3(st, 1, 1.7, 2.6), .215 * L3(st, 1, 1.7, 2.6), .30, .20, np.arange(n - 4, len(T.P))); T.radii(st.pick(.0075, .0080, 1), .235); T.relax(1, n); T.r[:n] = np.maximum(T.r[:n], .225 * np.interp(T.P[:n, 2] / H, [0, .47, .945], [1., .74, .13])); T.r[:n] *= 1 + .22 * (1 - np.clip(T.P[:n, 2] / (H * .45), 0, 1))
    if st.k == 'H':                                                            # broken boughs are chosen among the main boughs, which are the same at every level, by how much hangs on them: so the crown keeps its shape from near to far
        w_ = np.ones(m0, int)
        for i in range(m0 - 1, 0, -1): w_[par0[i]] += w_[i] if par0[i] >= 0 else 0
        k_ = np.flatnonzero((w_[n:] >= 4) & (w_[n:] <= 16)) + n; T.cut(np.r_[rng(seed + 5).choice(k_, 7, replace=False), [int(np.argmin(np.abs(T.P[:n, 2] - H * .87)))]].astype(int))
    og = np.array(st.pick((1.40, 1.06, .82), (1.10, .92, .78), 1)); tw_ = st.pick(np.array((1.22, 1.06, .92)), np.ones(3), 1); tr, sf = bole(T, 'barkkhasi', st, 56, 4., .065, st.pick((.30, .45, 5, 4.), (.4, .6, 5, 4.), 1), st.pick(.024, .028, 1), .02, (), barktint(st, seed, st.pick(.10, .6, 1), 1.2), seed, 1.6); zz = tr.v[:, 2] / H + .06 * vnoise(tr.v * [1, 1, .5], .8, seed + 6, 2)
    o = [tr.tint(lerp((1, 1, 1), og, sstep(.34, .66, zz))), T.tubes('barkkhasi', L3(st, .0070, .011, .018), first=False, tint=lambda P, r: tw_ * np.clip(.74 + 4. * r, .74, 1.)[:, None], sub=st.lod == 0, nseg=lambda r: int(np.clip(round((3.2 + 40 * r) / (1, 1.7, 2.4)[st.lod]), 3, 16)))]
    for i in range(L3(st, st.pick(20, 34, 1), 8, 0)):                         # dead whorl stumps and thin dry branches below the crown
        z = g.uniform(H * .22, H * .48); a_ = g.uniform(0, 6.28); q, e = [sf(np.array([z]), np.array([a_]), np.array([v]))[0] for v in (-.05, .6)]; d = nz(nz(e - q) + UP * g.uniform(-.2, .3)); L = g.uniform(.2, 1.7) ** 1.3 * st.pick(1, 1.4, 1); t = np.linspace(0, 1, 6); P = q + d * (t * L)[:, None] + wander(g, 6, .05 * L) - UP * (t ** 2 * L * .12)[:, None]; r = g.uniform(.010, .026); o.append(ptube(P, r * (1.4 - 1.1 * t), st.n(5, 3), 'barkkhasi', np.full(3, .80)))
    i = ends(T, L3(st, .135, .40, .72), .05, H * .45); p, d = T.P[i], T.dirs()[i]; g = rng(seed + 77); m = len(i); _, ou, dn = near(p, B); cx = np.stack([np.interp(p[:, 2], sp[:, 2], sp[:, j]) for j in (0, 1)], 1); oh = nz(np.c_[p[:, :2] - cx, np.zeros(m)] + 1e-6)
    ax = nz(d * .55 + ou * [.45, .45, .25] + oh * .30 + UP * .42 + g.normal(0, .20, (m, 3))); un = nz(np.cross(ax, g.normal(0, 1, (m, 3)))); z = g.uniform(.84, 1.16, m) * L3(st, 1., 1.0, 1.62)
    if st.lod == 0:                                                            # a shoot ends in a whorl: one tuft straight on, two or three beside it on short side twigs of their own
        k = np.r_[np.arange(m), np.repeat(np.arange(m), 3)[g.random(3 * m) < st.pick(.74, .50, 1)]]; w = np.arange(len(k)) >= m; b = g.uniform(0, 6.28, len(k)); v_ = np.cross(ax, un)[k]; sd = un[k] * np.cos(b)[:, None] + v_ * np.sin(b)[:, None]; p = p[k] - d[k] * (w * g.uniform(.04, .26, len(k)))[:, None]; ax = np.where(w[:, None], nz(ax[k] * .60 + sd * .85 + UP * .22), ax[k]); un = nz(np.cross(ax, g.normal(0, 1, (len(k), 3)))); z = z[k] * np.where(w, g.uniform(.74, 1.02, len(k)), 1); ou = ou[k]; m = len(k)
    t = tone(st, g, p + ax * .2, z * z * L3(st, .10, .40, .40), seed, .7, st.pick((.62, .70, .64), (.44, .50, .46), 1), st.pick((1.12, 1.12, .94), (.70, .74, .68), 1), var=.08, yellow=.03, warm=.08, k=.55) * (.62 + .38 * sstep(-.6, .35, ou[:, 2]))[:, None]
    if st.k == 'H': dry_ = vnoise(p, .42, seed + 31, 2) > .16; t[dry_] = t[dry_] * np.array((1.25, .92, .66)); kp = ~dry_ | (g.random(m) < .55); p, ax, un, z, t = p[kp], ax[kp], un[kp], z[kp], t[kp]        # some boughs have turned brown and lost half their needles; most stay dark green
    o.append(tufted(st, g, p, ax, un, z, t, .47, .47, TN.names('pine'), TN.names('pineE'), .60, .46) if st.lod == 0 else tufted(st, g, p, ax, un, z, t, .62, 1.24, TN.names('pineC'), None, 0, .66, L3(st, 0, .10, 0)))
    o.append(bare(st, T, st.pick(50, 200, 1), .6, seed, up=0, zmin=9))
    if st.lod == 0: o.append(cones(st, T, g, st.pick(70, 50, 1)))
    if st.k == 'H': o += [hangers(st, T, 40, .62, 'beard', .02, .3, 8., seed, (.62, .66, .56)), shelf(st, sf, g, 8, .8, 6., .10)]
    return moor(st, T, o, 'barkkhasi')
"""wild himalayan cherry (phaya suea khrong), photograph of the pond on Doi Inthanon and close ups from Chiang Mai: slender trunk that forks low, limbs rise steeply
like a vase and arch out at the ends; no leaves in January, every twig coated with mauve-pink flowers of 3 cm; crown is a see-through cloud with
the dark branches drawn in it, longer than wide, outline of feathery plumes; bark brown-black with rings; pink petals on the ground."""
@asset('CherryBlossom', GR, 'นางพญาเสือโคร่ง')
def cherry(st):
    seed = 95; g = rng(seed); sp = spine(st, 1.9, 6, (.12, .05), st.pick(.04, .1, 1), 1.); B = crownof(rng(4), 26, 3.9, 9.0, [(0, 3.0), (.3, 4.4), (.6, 4.7), (.85, 3.9), (1, 2.6)], 1.15, 1.25, inner=.30, jz=.35, a0=.4); pr = fan(g, 7, 1.25, 4.0, .3, .25, .4)
    T, C, w = spread(st, seed, sp, B, 4, .80, 'barkcherry', .20, 1.2, L3(st, .0034, .0050, .0070), .034, 13., .25, .29, 1.25, .40, .17, .08, .9, .25, rootrun(g, .20, 7, 3., .34, .34), .014, (.15, .7), st.pick((.92, .86, .84), (.80, .76, .74), 1), (8, .02, .06), low=-.8, rmin=.036, lim0=L3(st, .0030, .0021, .0018), prim=pr, prise=1.6, fat=(.44, .42), hd=.7, order2=.9, thick=.9); o = [w]
    if st.k == 'N': fl = sprays(st, T, C, TN.names('prun'), TN.names('prunC') if st.lod > 1 else TN.names('prun'), 2050, seed, .95, .15, .38, (.12, .55, .9), s0=.90, coh=.25, fill=.10, rmax=.010, jit=.05, vox=.45, k=.07, lo=(1.23, 1.17, 1.15), hi=(1.25, 1.20, 1.18), yellow=0, warm=.04, var=.04, dark=.97, inner=1., under=1., **{**FINE, 'far1': 1.14, 'n1': .66}); o.append(inwind(g, fl, (.80, .85, 1.7)[st.lod], .016))
    else: o.append(sprays(st, T, C, TN.names('prun'), TN.names('prunC'), st.pick(3000, 700, 1), seed, .95, .15, .38, (.12, .55, .9), s0=.90, coh=.25, fill=.10, rmax=.010, jit=.05, vox=.45, k=.18, lo=(1.16, 1.06, 1.04), hi=(1.20, 1.15, 1.12), yellow=0, warm=.04, var=.05, dark=.95, inner=.9, under=.9, **{**FINE, 'n1': .25}))
    if st.k == 'N' and st.lod < 2: o.append(bare(st, T, L3(st, 420, 140, 0), .62, seed, tint=(.50, .42, .38), up=.7, zmin=2.2))                  # dark fine twigs in the veil
    if st.k == 'H': o += [bare(st, T, 200, .7, seed, zmin=1.5), hangers(st, T, 34, .40, 'beard', .012, .1, 2.2, seed, (.62, .66, .56))]
    if st.lod == 0: o.append(petals(st, g, st.pick(340, 130, 1), 4.2, st.pick((1.0, .80, .80), (.42, .32, .30), 1)))
    return sunk(moor(st, T, o, 'barkcherry'), ('barkcherry',), .40, 0., .42)
"""golden shower (khun / ratchaphruek), photographs from Thailand (row by a pond) and close ups: thin pale trunk, often forked, crown loose, vase to round, 8 to 10 m
high; in April the crown is almost only flowers: chains of 30 to 60 cm hang straight down in sheets from every branch, lemon to deep yellow, round buds at the
end; a few fresh leaves at the tips; black pods like sticks, 40 cm; yellow carpet below."""
@asset('GoldenShower', GR, 'ต้นราชพฤกษ์ (คูน)')
def golden(st):
    seed = 107; g = rng(seed); sp = spine(st, 2.5, 6, (.15, -.1), st.pick(.05, .1, 1), 0.); B = crownof(rng(6), 20, 4.2, 9.1, [(0, 3.7), (.3, 4.7), (.6, 4.4), (.85, 3.2), (1, 1.6)], 1.15, .66, inner=.25, jz=.2, a0=1.); pr = fan(g, 5, 1.5, 4.0, .3, .2, .4)
    T, C, w = spread(st, seed, sp, B, 5, .66, 'barkfig', .17, 1.6, .0060, .034, 9., .26, .31, .55, .10, .22, .08, .7, .25, rootrun(g, .19, 6, 3., .30, .34), .012, (.3, .7), st.pick((1.0, .95, .86), (.9, .9, .9), 1), (6, .022, .07), low=0, rmin=.036, lim0=.006, prim=pr, prise=1.1, fat=(.44, .42), hd=.7, order2=.5); o = [w]
    n = int(st.pick(2060, 230, 1) * L3(st, 1, .40, .17)); p, d = leafspots(T, .03, n, jit=.10, tipw=1.); p = p[p[:, 2] > 2.4]; m = len(p); a = g.uniform(0, 6.28, m); al = np.stack([np.cos(a), np.sin(a), a * 0], 1); s = TN.SIZE['goldA' if st.lod == 0 else 'goldC'] * L3(st, .94, .80, 1.05) * g.uniform(.75, 1.2, m); t = tone(st, g, p - UP * s[:, None] * .4, s * s * .3, seed, .5, st.pick((.84, .82, .66), (.5, .45, .4), 1), st.pick((1.12, 1.12, 1.02), (.8, .75, .7), 1), k=.4, var=.05, warm=0, yellow=0); o.append(cards(st, 'goldA' if st.lod == 0 else 'goldC', p, nz(-UP + g.normal(0, .07, (m, 3))), al, s, t, g, .05, .22, tap=(1, 1, .9), res=L3(st, (3, 2), (3, 2), (2, 2)), dark=.95))
    o.append(sprays(st, T, C, ['goldL'], 'goldM', st.pick(480, 300, 1), seed, .30, .5, .5, (.7, .5, .5), .20, .2, s0=.92, fill=.2, rmax=.016, vox=.5, lo=(.74, .82, .62), hi=(1.30, 1.28, 1.0), yellow=.1, n1=.28, n2=.12, res=L3(st, (3, 2), (3, 2), (2, 2))))
    if st.k == 'H': o += [bare(st, T, 160, .7, seed, zmin=2), *wild(st, T, w, seed, 300, 4.6, .035, 12, (.8, 2.4), .015, .14, 3.0, clear=.9, gap=-.25)]
    if st.lod < 2: pn = int(st.pick(34, 60, 1) * L3(st, 1, .5, 0)); i = np.flatnonzero((T.r < .035) & (T.r > .008) & (T.P[:, 2] > 3)); j = g.choice(i, min(pn, len(i)), replace=False); o += [ptube(T.P[k] + np.stack([wander(g, 5, .02)[:, 0], wander(g, 5, .02)[:, 1], -np.linspace(0, g.uniform(.3, .55), 5)], 1), np.array([.004, .011, .012, .011, .004]), L3(st, 6, 4, 3), 'barkfig', np.array(st.pick((.30, .20, .14), (.4, .34, .3), 1))) for k in j]
    if st.lod == 0 and st.k == 'N': o.append(petals(st, g, 380, 3.8, (.96, .84, .16), .024))
    return moor(st, T, o, 'barkfig')
"""flame tree (hang nok yung farang), photographs from Tel Aviv, Hawaii and Australia: short smooth grey trunk with low buttresses, limbs go out nearly level, crown a
flat umbrella twice as wide as high, thin as a plate; fern-like leaves of 40 cm in layers, fresh green; scarlet-orange flowers stand in bunches on top of the
layers, patchy, not everywhere; long flat brown pods hang all year; red petals on the ground."""
@asset('FlameTree', GR, 'ต้นหางนกยูงฝรั่ง')
def flame(st):
    seed = 119; g = rng(seed); sp = spine(st, 2.1, 6, (.3, .1), st.pick(.08, .14, 1), .8); B = parasol(g, [(3, 1.6), (7, 3.9), (12, 6.3)], 8.2, 2.7, 1.55, .32, .25, .3, 2., (1.05, 1.)); pr = fan(g, 6, 2.6, 4.4, .3, .2, .4)
    T, C, w = spread(st, seed, sp, B, 6, .78, 'barkfig', .30, 1.4, .0065, .050, 9., .28, .34, .34, .05, .22, .10, .45, .15, rootrun(g, .34, 8, 3.2, .50, .30), .022, (.25, .75), st.pick((.98, .93, .86), (.9, .9, .9), 1), (8, .025, .1), low=.1, rmin=.045, lim0=.007, prim=pr, prise=.7, fat=(.45, .42), order2=.3); o = [w]
    o.append(sprays(st, T, C, TN.names('flame'), TN.names('flame'), st.pick(17000, 6000, 1), seed, .02, .60, .44, (1.0, .42, .70), s0=.96, fill=.20, rmax=.02, vox=.55, lo=(.36, .44, .36), hi=(.92, .96, .74), var=.08, coh=.75, warm=.12, yellow=.03, jit=.34, kite=dict(fold=.24, droop=.34), n1=.33, far1=1.25, n2=.075, far2=2.4))
    p, d = leafspots(T, .012, int(st.pick(9800, 1300, 1) * L3(st, 1, .28, .09)), jit=.16, tipw=6.); q, ou, dd = near(p, C); f = vnoise(p, .55, 31, 2) + .5 * ou[:, 2]; k = (ou[:, 2] > -.1) & (f > -.04); p, ou = p[k], ou[k]; m = len(p); s = TN.SIZE['flamF1'] * L3(st, .78, 1.30, 2.0) * g.uniform(.75, 1.2, m); y = nz(UP * .75 + ou * .8 + g.normal(0, .35, (m, 3))); nr = nz(UP * .6 + ou * .3 + g.normal(0, .5, (m, 3))); o.append(many(st, TN.names('flamF'), p - y * .12, y, nr, s, tone(st, g, p, s * s * .4, seed + 2, .55, (.86, .74, .70), (1.35, 1.20, 1.05), yellow=0, warm=.03), g, .18, .24, tap=(.8, 1, 1), res=(2, 2), dark=.9))
    if st.lod < 2: n = int(st.pick(110, 150, 1) * L3(st, 1, .5, 0)); p, d = leafspots(T, .05, n, jit=.05, tipw=1.); n = len(p); L_ = g.uniform(.32, .58, n); a = g.uniform(0, 6.28, n); t_ = np.linspace(0, 1, 5); sd = np.stack([np.cos(a), np.sin(a), a * 0], 1); Q = p[:, None] - UP * (t_[None] * L_[:, None])[..., None] + sd[:, None] * ((t_ ** 2)[None] * L_[:, None] * .16)[..., None]; o.append(ribbons('strapdry', Q, np.cross(sd, UP), .046 * np.array([.35, .9, 1., .95, .3])[None] * L3(st, 1, 1.5, 1), np.array(st.pick((.24, .16, .11), (.14, .11, .09), 1)) * g.uniform(.7, 1.3, (n, 1))))        # last year's pods
    if st.k == 'H': o += [bare(st, T, 220, .9, seed), *wild(st, T, w, seed, 460, 5.2, .05, 20, (.9, 3.2), .02, .20, 3.6, clear=.9, gap=-.22)]
    if st.lod < 2: i = np.flatnonzero((T.r < .035) & (T.r > .007) & (T.P[:, 2] > 3)); j = g.choice(i, min(int(st.pick(70, 90, 1) * L3(st, 1, .4, 0)), len(i)), replace=False); pd = grid(np.stack([np.stack([np.linspace(-.026, .026, 3) * w_, np.array([0, .010, 0]) * w_ - .04 * t ** 2, np.full(3, -t * .46)], 1) for t, w_ in zip(np.linspace(0, 1, L3(st, 6, 4, 3)), L3(st, (.3, 1, 1.05, 1, .9, .2), (.4, 1, 1, .3), (.4, 1, .3)))]), 'barkfig'); pd = pd + pd.flip().mv(0, -.004, 0); o.append(arr(pd, rots('z', g.uniform(0, 360, len(j))), T.P[j], g.uniform(.7, 1.15, (len(j), 1)), np.array(st.pick((.26, .17, .12), (.35, .30, .26), 1))[None] * np.ones((len(j), 1))))
    if st.lod == 0 and st.k == 'N': o.append(petals(st, g, 260, 4.4, (.92, .24, .12), .03))
    return moor(st, T, o, 'barkfig')
"""pai sang (Dendrocalamus strictus, photograph bamsang1 from India) as round every village: 25 to 40 culms of 8 to 12 m, straight and close together at the foot, bare in the lowest third except for
thin dry side twigs, arching over only in the upper third into feathery plumes; taller than wide, about 10 by 6 to 7 m; green when young, straw-yellow when old, grey when dead, pale ring and dark fork at every
node, brown sheaths near the ground; thin wiry branches in bundles at the nodes; leaves tiny for the size of the clump, 10 to 17 cm long and 2 cm wide, hanging; litter of dry sheaths and leaves."""
@asset('BambooClump', GR, 'กอไผ่')
def bamboo_(st):
    seed = 181; g = rng(seed); o = []; N = st.pick(33, 32, 1); sel_ = np.unique(np.linspace(0, N - 1, L3(st, N, 27, 18)).round().astype(int)); k = np.arange(N); qr = np.sqrt((k + .5) / N); a = k * 2.39996 + g.normal(0, .20, N); rr = .64 * qr * g.uniform(.84, 1.18, N); LP, LD, LS, CU = [], [], [], []; fatr = L3(st, 1, 1.15, 1.6)
    for i in sel_:                                                             # the same culms at every level, the far ones leave some out
        g = rng(seed * 1000 + int(i))
        #                                                      # every culm: its own lean (2 to 5 degrees inside, 12 to 20 outside), straight for the first 60 %, then a long arch, the tip hangs outwards
        q_ = qr[i]; az = a[i] + g.normal(0, .20); dead = g.random() < st.pick(.13, .50, 1); t = np.linspace(0, 1, 40); lean = math.radians(float(np.interp(q_, [0, .4, .75, 1], [2., 5., 11.5, 18.]))) * g.uniform(.78, 1.2) + (g.uniform(.05, .22) if dead and st.k == 'H' and i % 3 == 0 else 0); bend = math.radians(g.uniform(52, 96)) * (.80 + .25 * q_); th = lean * (.55 + .45 * np.minimum(t / .25, 1)) + bend * np.clip((t - .42) / .58, 0, 1) ** 1.8; m_ = (th[1:] + th[:-1]) / 2; x = np.r_[0, np.sin(m_).cumsum()] / 39; z = np.r_[0, np.cos(m_).cumsum()] / 39; top = (g.uniform(9.3, 11.2) - 2.7 * q_ ** 2 * g.uniform(.25, 1.)) * (.70 if i % 8 == 5 else 1); H = top / z.max(); r0 = g.uniform(.024, .046) * fatr; tw_ = g.normal(0, .25) * t ** 2
        P = np.stack([math.cos(a[i]) * rr[i] + np.cos(az + tw_) * x * H, math.sin(a[i]) * rr[i] + np.sin(az + tw_) * x * H, z * H - .06], 1)
        if dead: e = int(g.integers(12, 26)); P, t = P[:e], t[:e]
        S = np.r_[0, np.linalg.norm(np.diff(P, axis=0), axis=1).cumsum()]; s = [0.]; nd = g.uniform(.30, .44)
        while s[-1] < S[-1] - .2: s.append(s[-1] + (nd * (.55 + .45 * min(1, s[-1] / 1.6)) if st.lod == 0 else L3(st, 1, 1.0, 2.4) * (1 if s[-1] < .45 * S[-1] else L3(st, 1, .62, .36))))
        s = np.array(s); s = s[s <= S[-1]]; s = np.r_[s, S[-1]]; m = len(s); Q = np.stack([np.interp(s, S, P[:, j]) for j in range(3)], 1); q = r0 * (1 - .93 * (s / S[-1]) ** 1.35).clip(L3(st, .055, .07, .10)); hue = [(.27, .60, .58), (.37, .72, .62), (.22, .50, .46), (.56, .80, .52)] if st.k == 'N' else [(.42, .40, .26), (.55, .46, .28), (.34, .34, .24), (.6, .5, .3)]; base = np.array(hue[int(g.random() ** 1.2 * 4)]) if not dead else np.array(st.pick((.98, 1.02, 1.2) if i % 3 == 0 else (.68, .88, 1.9), (.75, .66, .5), 1)); base = base * g.uniform(.82, 1.1)
        if st.lod == 0:                                                        # ring at every node up to the leaves, then plain
            w_ = Q[:, 2] < 4.6; T = nz(np.gradient(Q, axis=0)); Q2, q2, c = [], [], []
            for j in range(m):
                if w_[j] and 0 < j < m - 1: Q2 += [Q[j] - T[j] * .022, Q[j], Q[j] + T[j] * .016]; q2 += [q[j], q[j] * 1.20, q[j] * .97]; c += [base * .98, base * .62, base * 1.18]
                elif j % 2 == 0 or j == m - 1 or w_[j] or s[j] > .58 * S[-1]: Q2.append(Q[j]); q2.append(q[j]); c.append(base)
            Q2, q2, c = np.array(Q2), np.array(q2), np.array(c)
        else: Q2, q2, c = Q, q, np.broadcast_to(base, (m, 3))
        low = np.clip(1 - Q2[:, 2:] / 1.2, 0, 1); o.append(ptube(Q2, q2, L3(st, 6, 4, 3), 'bamboo', np.clip(c * (1 - .35 * low), 0, 1.2)))
        if st.lod == 0 and not dead:                                           # dry sheaths hugging the lowest nodes
            for j in range(1, min(4, m - 1)):
                if g.random() < .5: b = g.uniform(0, 6.28); th = np.linspace(-1.5, 1.5, 4); zz = np.linspace(0, .16, 3); F_ = frame(nz(Q[j + 1] - Q[j])); o.append(grid(np.stack([np.stack([Q[j] + F_ @ np.array([math.cos(b + y * (1 - 2.6 * z_)) * (q[j] * 1.12 + z_ * .12), math.sin(b + y * (1 - 2.6 * z_)) * (q[j] * 1.12 + z_ * .12), z_]) for z_ in zz]) for y in th]), 'bamboo').tint((.80, .62, .40)))
        if dead and st.k == 'H': o.append(snag(Q[-1], Q[-1] - Q[-2], float(q[-1]), g, 'bamboo', st)); continue
        if dead: continue
        step = g.uniform(.27, .40) * L3(st, 1, 1.15, 1.75) * st.pick(1, 1.42, 1); CU.append(P); e = np.arange(S[-1] * g.uniform(.36, .45), S[-1] * .90, step); e = np.r_[e, np.arange(S[-1] * .90, S[-1] - .02, step * L3(st, .52, .62, .60)), S[-1] - .01]; m_ = len(e)          # a bundle of side twigs at the nodes, one side then the other
        if not m_: continue
        Z = np.stack([np.interp(e, S, P[:, j]) for j in range(3)], 1); D = nz(np.stack([np.interp(e, S, np.gradient(P[:, j], S)) for j in range(3)], 1)); u = e / S[-1]
        for c_ in range(3):
            b = g.uniform(0, 6.28) + np.pi * (np.arange(m_) + c_) + g.normal(0, .55, m_); F_ = np.stack([np.cos(b), np.sin(b), b * 0], 1); F_ = nz(F_ - D * (F_ * D).sum(1)[:, None] * .7); LP.append(Z); LD.append(nz(F_ + D * g.uniform(.3, 1.1, m_)[:, None])); LS.append(np.interp(u, [.38, .50, .78, .92, 1], [.75, 1.10, 1.0, .62, .34]) * g.uniform(.45, 1.15, m_))
    if LP:
        P, D, S = np.concatenate(LP), np.concatenate(LD), np.concatenate(LS); at = lambda t: P + D * (S * t)[:, None] - UP * (.80 * S * t ** 2)[:, None]; R = []
        for t in L3(st, (.25, .45, .65, .85, 1.), (.35, .65, .95), (.22, .82)):
            d = nz(D - UP * (1.7 * t + .3) + g.normal(0, .22, P.shape)); R.append((at(t - .10) + g.normal(0, .03, P.shape), d))
        p, d = (np.concatenate([r[j] for r in R]) for j in (0, 1)); n = len(p); s = TN.SIZE['bam1' if st.lod == 0 else 'bamC1'] * L3(st, .98, 1.02, 1.24) * g.uniform(.70, 1.20, n); F_ = nz(d * [1, 1, 0] + 1e-6); nr = nz(UP * .55 + F_ * .55 + g.normal(0, .50, (n, 3))); q = p + d * s[:, None] * .5; cs = TN.names('bam' if st.lod == 0 else 'bamC'); k_ = g.integers(0, len(cs), n); tn_ = tone(st, g, q, s * s * .24, seed, .7, st.pick((.46, .58, .42), (.30, .34, .26), 1), st.pick((1.02, 1.12, .78), (.56, .59, .41), 1), var=.12, yellow=.07, warm=.10)
        o += [kites(st, c_, p[k_ == i], d[k_ == i], nr[k_ == i], s[k_ == i], tn_[k_ == i], g, .55, .40, .82) for i, c_ in enumerate(cs)]      # hands of leaves on hanging twig ends
        if st.lod == 0: X_ = np.stack([at(t) for t in (0, .33, .66, 1.)], 1); o.append(join([ptube(x, np.array([.0050, .0038, .0026, .0014]), 3, 'bamboo', np.array(st.pick((.62, .60, .30), (.5, .42, .3), 1))) for x in X_]))
        else: k = S > np.quantile(S, L3(st, 0, 0, .45)); r0 = L3(st, 0, .0042, .0085); o.append(join([ptube(np.stack([a, b]), np.array([r0, r0 * .5]), 3, 'bamboo', np.array(st.pick((.62, .60, .30), (.5, .42, .3), 1))) for a, b in zip(at(0)[k], at(.9)[k])]))      # far: one straight twig, so that no hand of leaves hangs in the air
    if st.lod == 0:
        m = 46; a_ = np.arange(m) * 2.39996; r_ = 2.05 * np.sqrt((np.arange(m) + .5) / m) * g.uniform(.75, 1.2, m) * (1 + .22 * np.sin(2 * a_ + 1)); b_ = g.uniform(0, 6.28, m); dr_ = np.stack([np.cos(b_), np.sin(b_), b_ * 0 + .01], 1); z_ = g.uniform(.80, 1.20, m); q = np.stack([np.cos(a_) * r_, np.sin(a_) * r_, .010 + .0011 * np.arange(m)], 1) - dr_ * z_[:, None] * .5; o += [many(st, TN.names('bamL'), q, dr_, UP + g.normal(0, .03, (m, 3)), z_, np.ones(3) * g.uniform(.86, 1.10, (m, 1)), g, 0, 0, tap=(1, 1, 1), res=(2, 2), dark=1.), fallen(st, g, st.pick(120, 90, 1), .9, 3.0, ['dead4'], .15).tint(np.array((.9, .96, 1.15)))]
        for i in range(st.pick(210, 170, 1)):                                  # tangle of bare thorny twigs from the nodes of the lower half (photograph bamsang1), zigzag, every second one forked
            P = CU[int(g.integers(len(CU)))]; j = int(g.integers(3, 13)); p = P[j] + (P[j + 1] - P[j]) * g.random(); b = g.uniform(0, 6.28); L = g.uniform(.25, 1.15) * (1.15 - .05 * j); d = nz(np.array([math.cos(b), math.sin(b), g.uniform(-.15, .75)])); t = np.linspace(0, 1, 5); X = p + d * (t * L)[:, None] - UP * (t ** 2 * L * g.uniform(-.1, .4))[:, None]; X[1:-1] += g.normal(0, .035 * L + .008, (3, 3)); c_ = np.array((.60, .76, 1.05) if i % 3 else (.50, .74, .66)) * g.uniform(.7, 1.1); o.append(ptube(X, np.linspace(.0062, .0020, 5), 3, 'bamboo', c_))
            if i % 2: e = nz(d + g.normal(0, .6, 3)); o.append(ptube(X[2] + e * (np.linspace(0, 1, 3) * L * .5)[:, None], np.linspace(.0036, .0014, 3), 3, 'bamboo', c_))
        for i in range(2): b = g.uniform(0, 6.28); c = np.array([math.cos(b), math.sin(b), 0]); d = np.array([-math.sin(b + .5), math.cos(b + .5), 0]); t = np.linspace(-1, 1, 7); o.append(ptube(c * (1.0 + .3 * i) + d * (t * g.uniform(1.1, 1.9))[:, None] + UP * (.035 + .02 * t ** 2)[:, None], np.linspace(.030, .018, 7), 6, 'bamboo', np.array((.62, .82, 1.8)), cap=True))
    return join(o)
# ------------------------------------------------------------------ banana, dead tree, small plants
"""banana (kluai nam wa), photographs from Maui (wet garden) and the draft: clump of 3 to 5 false stems of different age, green-yellow with brown-black flakes, dry
sheaths peeling off; leaves 2 to 2.5 m long and 55 cm wide, paler and bluish below, strong pale midrib; the youngest stands up rolled like a cigar, the
next are whole, the older the more torn: wind splits them along the side veins into hanging strips to the midrib; edges yellow then brown; the oldest hang
dead round the stem like brown paper."""
def tornleaf(st, P, W, cell='banana', na=5, tint=(1, 1, 1), v=.22, wave=.03, seed=0, prof=None, under=(.92, 1.02, .95)):
    """banana blade in strips: every strip is torn from the rim to the midrib and hangs by its own weight"""
    if cell != 'banana' or st.lod == 2 or W < .30: return _bigleaf(st, P, W, cell, na, tint, v, wave, seed, prof, under)
    g = rng(int(seed * 977 + 13)); P = np.asarray(P, float); T, X, N = pframe(P); S = np.r_[0, np.linalg.norm(np.diff(P, axis=0), axis=1).cumsum()]; S /= S[-1]; sh, x0, y0, w, h = CELL[cell]; y0 = 1 - y0 - h; age = float(np.clip(((seed % 9) + 1) / 7., 0, 1)); o = []; ev = lambda Q, b: np.stack([np.interp(b, S, Q[:, j]) for j in range(3)], -1); c0 = np.asarray(tint, float)
    for sg in (-1., 1.):
        m = max(2, int(L3(st, 22, 11, 1) * (.25 + .75 * age))); cut = np.sort(np.r_[0, np.clip((np.arange(1, m) + g.uniform(-.42, .42, m - 1)) / m, .03, .97), 1.]); a = np.linspace(0, 1, L3(st, 5, 3, 3))
        for i, (b0, b1) in enumerate(zip(cut[:-1], cut[1:])):
            nb = max(2, int(np.ceil((b1 - b0) * L3(st, 16, 8, 4))) + 1); A, B = np.meshgrid(a, np.linspace(0, 1, nb), indexing='ij'); gap = (.004 + .020 * age * g.random()) * A ** .7; b_ = np.clip(b0 + gap / 2 + (b1 - b0 - gap).clip(.004) * B, 0, 1); dr = age * g.uniform(.1, 1.15) + g.normal(0, .06); r = W / 2 * A; th = v - (dr + .35) * A ** 1.2 - .10; cr = np.cumsum(np.r_[np.zeros((1, nb)), np.cos((th[1:] + th[:-1]) / 2) * np.diff(r, axis=0)], 0); sr = np.cumsum(np.r_[np.zeros((1, nb)), np.sin((th[1:] + th[:-1]) / 2) * np.diff(r, axis=0)], 0); tw = g.normal(0, .22 * age) * A * (B - .5) * W * .5 + wave * .5 * np.sin(b_ * 26 + seed + sg) * A * W
            q = ev(P, b_) + ev(X, b_) * (sg * cr)[..., None] + ev(N, b_) * (sr + tw)[..., None] + ev(T, b_) * (.05 * W * A)[..., None]; U = np.stack([x0 + w * (.5 + sg * .4985 * A), y0 + h * (.002 + .996 * b_)], -1); f = grid(q, sh, U); f = f.flip() if (normals(f) * ev(N, b_).reshape(-1, 3)).sum() < 0 else f; f.c = np.broadcast_to(c0 * g.uniform(.88, 1.06), (len(f.v), 3)) * (.80 + .20 * b_.reshape(-1, 1)) * (1 - .10 * (1 - A.reshape(-1, 1)) ** 3); o.append(f)
    return join(o)
def sunk(p, mats, depth=.40, flare=0., steep=.40, c=(0, 0)):
    """the foot of a trunk goes on below the ground, deeper further out, so that no flat cut shows on a slope of 20 degrees; flare widens it on the way down"""
    i = np.unique(p.f[np.isin(p.m, [mid(x) for x in mats])]); i = i[i >= 0]; i = i[p.v[i, 2] < -.02]
    if not len(i): return p
    v = p.v.copy(); q = v[i] - [c[0], c[1], 0]; k = np.clip(-q[:, 2] / max(-q[:, 2].min(), 1e-6), 0, 1); d = np.maximum(depth, .14 + steep * np.hypot(q[:, 0], q[:, 1])); q[:, 2] = -np.maximum(-q[:, 2], np.minimum(d, -q[:, 2] * 5)); q[:, :2] *= 1 + flare * k[:, None]; v[i] = q + [c[0], c[1], 0]; return p.cp(v=v)
def bananafoot(st, g, x, y, r):
    """photograph (banana1): the stem stands in a skirt of old leaf sheaths, brown to black, rotten, split, standing off like peeled paper; the stool below spreads and goes into the soil"""
    F_ = lambda z: r * np.interp(z, [-.42, -.14, 0, .10, .22, .5], [2.9, 2.5, 1.95, 1.48, 1.20, 1.10]); sh, x0, y0, w_, h_ = CELL['strapdry']; c = np.array(st.pick((.40, .44, .56), (.27, .29, .36), 1)); n = L3(st, 24, 12, 8); a = np.arange(n) * 2 * np.pi / n; top = np.where(np.arange(n) % 2, .20, .05) + g.uniform(-.05, .05, n); t = np.linspace(0, 1, L3(st, 6, 4, 3))[:, None]; Z = -.42 + (top + .42) * t ** .8; R = F_(Z) * (1 + g.normal(0, .035, n)) + .003; Q = np.stack([x + R * np.cos(a), y + R * np.sin(a), Z], -1)
    u = np.abs((np.arange(n + 1) / n * 8 + 1) % 2 - 1); U = np.stack([np.broadcast_to(x0 + w_ * (.06 + .88 * u), (len(t), n + 1)), np.broadcast_to(1 - y0 - h_ + h_ * (.10 + .5 * t), (len(t), n + 1))], -1); p = grid(Q, sh, U, wv=True); p = p if (normals(p)[:, :2] * (p.v[:, :2] - [x, y])).sum() > 0 else p.flip(); p.c = np.repeat(np.interp(t[:, 0], [0, .6, 1], [.5, .8, 1.15]), n)[:, None] * c; o = [p]
    for i in range(L3(st, st.pick(13, 15, 1), 6, 0)):
        a = i * 2.39996 + g.normal(0, .25); h = g.uniform(.12, .55) * min(1., r / .09); B, T = np.meshgrid(np.linspace(-1, 1, L3(st, 5, 3, 2)), np.linspace(0, 1, L3(st, 6, 3, 2)), indexing='ij'); Z = -.40 + (.40 + h) * T; wd = g.uniform(.35, .85) * (1 - .86 * T ** 2.2); R = F_(Z) + .008 + g.uniform(.0, .075) * T ** 2.4 + .008 * i / 13; an = a + B * wd + g.normal(0, .16) * T; f = grid(np.stack([x + np.cos(an) * R, y + np.sin(an) * R, Z], -1), sh, np.stack([x0 + w_ * (.5 + .46 * B), 1 - y0 - h_ + h_ * (.08 + .62 * T)], -1)); f = f if (normals(f)[:, :2] * (f.v[:, :2] - [x, y])).sum() > 0 else f.flip(); f.c = np.outer(np.interp(T.ravel(), [0, .4, 1], [.45, .85, 1.15]) * g.uniform(.5, 1.3), c * (1.08, 1, .92)); o.append(f)
    return join(o)
def falsestem(st, P, r, n, tint, patch=.5, seed=1):
    """false stem of a banana: overlapping leaf sheaths, pale green to straw, with brown-black flakes and a dark foot; brown all over in H"""
    P = np.asarray(P, float); H_ = st.k == 'H'; p = ptube(P, r, n, 'barkpalm' if H_ else 'banstem'); U = p.uv.copy(); k = max(1, round(2 * np.pi * float(np.mean(r)) / .12)); p.uv = U if H_ else np.stack([U[..., 1] / max(U[..., 1].max(), 1e-9) * k * .12, U[..., 0]], -1); q = p.v * [1, 1, .34]; w = sstep(.10, .34, vnoise(q, 4.2, seed, 2) + patch * .5 - .2) * .72; z = np.clip(p.v[:, 2] / .5, 0, 1); c = np.asarray(tint, float) * (1 + .16 * vnoise(p.v * [1, 1, .1], 13., seed + 2, 1))[:, None]; dk = np.array(st.pick((.34, .27, .20), (.42, .38, .36), 1)); c = c * ([1.0, .84, .62] if H_ else 1.); p.c = np.clip(c * (1 - w[:, None]) + c * dk * w[:, None], 0, 1.3) * (.55 + .45 * z)[:, None]; return p
def sheathflaps(st, g, P, r, n, tint):
    """dry sheaths that have come loose: long strips, fast at the foot, the upper end leans out and curls"""
    o = []; sh, x0, y0, w_, h_ = CELL['strapdry']; H = P[-1, 2] - P[0, 2]; L_ = np.r_[0, np.cumsum(np.linalg.norm(np.diff(P, axis=0), axis=1))]
    for i in range(n):
        a = g.uniform(0, 6.28); s0 = g.uniform(.05, .55) * L_[-1]; l = g.uniform(.25, .55) * L_[-1] * .8; q = np.linspace(0, 1, L3(st, 6, 4, 3)); s = np.minimum(s0 + q * l, L_[-1]); c = np.stack([np.interp(s, L_, P[:, j]) for j in range(3)], 1); rad = np.interp(s, L_, r); wd = g.uniform(.35, .7); b = np.linspace(-1, 1, L3(st, 4, 3, 2)); an = a + b[:, None] * wd * (1 - .8 * q[None] ** 2); R = rad[None] * 1.03 + .004 + g.uniform(.03, .11) * q[None] ** 3
        Q = np.stack([c[None, :, 0] + np.cos(an) * R, c[None, :, 1] + np.sin(an) * R, np.broadcast_to(c[None, :, 2], an.shape) - .05 * q[None] ** 4], -1); U = np.stack(np.meshgrid(x0 + w_ * (.05 + .9 * np.linspace(0, 1, len(b))), .1 + .6 * q, indexing='ij'), -1); f = grid(Q, sh, U); o.append(f.tint(np.asarray(tint) * g.uniform(.6, 1.15)))
    return join(o)
def bananaleaf(st, g, p, W, c, v, wave, age, rib):
    """one leaf: stalk that comes out of the stem, blade torn the more the older it is"""
    j = 3; n = len(p); o = [ptube(p[:j + 1], np.linspace(.034, .016, j + 1) * rib, L3(st, 7, 4, 3), 'banstem', np.asarray(c) * st.pick((1.05, 1.0, .85), (.9, .85, .8), 1))]; lf = p[j:] if st.lod == 0 else p[j:][:: L3(st, 1, 2, 5)]; lf = lf if len(lf) > 2 else p[[j, (n + j) // 2, -1]]; o.append(tornleaf(st, lf, W, 'banana', L3(st, 7, 3, 3), c, v, wave, age))
    if st.lod == 0: o.append(ptube(lf[:-1] - pframe(lf[:-1])[2] * .006, np.linspace(.015, .004, len(lf) - 1) * rib, 5, 'banstem', np.asarray(c) * st.pick((1.1, 1.05, .8), (.8, .74, .68), 1)))
    return join(o)
def bananas(st, seed, stems, bunch=None):
    """clump of a banana. stems: (x, y, height, radius, leaves, kind). Kinds: 'live'; 'sucker' = young, whole broad leaves; 'skirt' = stands, but its leaves hang down dead round the stem, two torn ribs stand up; 'snap' = rotted
    through at half height, the upper part has folded over and lies on the ground; 'stump' = cut off after the harvest; 'down' = lies"""
    g = rng(seed); o = []; dry = np.array(st.pick((.62, .42, .28), (.40, .35, .31), 1))
    for i_, (x, y, h, r, n, kind) in enumerate(stems):
        k = L3(st, 12, 7, 4); t = np.linspace(0, 1, k); lean = g.normal(0, .07, 2); base = np.array([x, y, 0.]); tint = np.array(st.pick([(.66, .72, .48), (.80, .78, .56), (.60, .70, .46)][i_ % 3], [(.62, .60, .58), (.50, .48, .46), (.72, .68, .62)][i_ % 3], 1)); ns = L3(st, 16, 9, 5); prof = np.interp(t, [0, .08, .5, 1], [1.22, 1.05, .84, .52]) * r
        if kind in ('live', 'sucker', 'skirt'): P = np.stack([x + lean[0] * h * t ** 2, y + lean[1] * h * t ** 2, h * t - .08], 1)
        elif kind == 'snap':                                                   # up to the rotten place, over in a tight bend, down to the soil
            a = g.uniform(0, 6.28); d = np.array([math.cos(a), math.sin(a), 0]); hb = h * .52; m1 = np.array([0, .30, .54, .59, .62, .76, .90, 1.]); X = np.array([0, .05, .12, .155, .20, .42, .68, .92]) * h * .62; Z = np.array([-.08, hb * .60, hb * 1.0, hb * 1.035, hb * .985, hb * .52, .10, .045]); q = catmull(np.c_[X, Z, m1], 3); s = np.linspace(0, 1, L3(st, 22, 11, 6)) * (len(q) - 1); q = np.stack([np.interp(s, np.arange(len(q)), q[:, j]) for j in range(3)], 1); P = base + d * q[:, :1] + UP * q[:, 1:2]; t = q[:, 2]; prof = np.interp(t, [0, .08, .5, .60, .70, 1], [1.22, 1.05, .86, .60, .74, .50]) * r
        elif kind == 'down': a = g.uniform(0, 6.28); d = np.array([math.cos(a), math.sin(a), 0]); P = base + d * (t * h)[:, None] + UP * (r * .62 + .10 * np.sin(t * 3.) * r)[:, None] + np.cross(d, UP) * (.10 * h * np.sin(t * 2.4))[:, None]
        else: P = np.stack([x + t * 0, y + t * 0, h * t - .08], 1); prof = r * np.interp(t, [0, .2, 1], [1.2, 1.06, .96])
        if kind == 'snap' and st.lod < 2:                                      # torn fibres stand up at the break
            jb = P[int(np.argmax(P[:, 2]))]; m_ = L3(st, 11, 4, 0); a_ = g.uniform(0, 6.28, m_); fw = lambda i: np.stack([np.cos(a_[i]) * r * .75 * np.array([.8, .95, 1.1 + .5 * g.random()]), np.sin(a_[i]) * r * .75 * np.array([.8, .95, 1.1 + .5 * g.random()]), np.array([-.16, 0., g.uniform(.05, .20)])], 1) + jb; o += [ptube(fw(i), np.array([.012, .009, .002]), 4, 'banstem', dry * g.uniform(.7, 1.3)) for i in range(m_)]
        o.append(falsestem(st, P, prof, ns, tint, st.pick(.35, .8, 1) + (.5 if kind == 'stump' else 0), seed + i_)); T_ = nz(P[-1] - P[-2])
        if kind in ('stump', 'down'): c_ = ngon(ptube(P[-2:], prof[-2:], ns, 'banstem').v[ns:], 'banstem'); o.append(c_.tint(np.array(st.pick((1.1, 1., .8), (.5, .44, .38), 1))))
        if st.lod < 2 and kind != 'sucker': o.append(sheathflaps(st, g, P if kind != 'snap' else P[: len(P) // 2], prof if kind != 'snap' else prof[: len(P) // 2], L3(st, st.pick(5, 8, 1), 2, 0), dry * st.pick(1.3, 1.1, 1)))
        if kind not in ('down',): o.append(bananafoot(st, g, x, y, r))
        top = P[-1]; a0 = g.uniform(0, 6.28); m = 15
        for i in range(n):
            q = i / max(n - 1, 1); a0 += 2.39996 + g.normal(0, .2); L = (1.0 + .36 * min(h, 2.6)) * g.uniform(.84, 1.08); W = .42 + .11 * min(h, 2.6); foot = top - T_ * (.02 + .07 * h * q)
            if kind in ('live', 'sucker'):
                whole = kind == 'sucker'; dead = not whole and q > .80; e0, bend = 1.44 - (.85 if not whole else .55) * q, (.62 if whole else .72) + (.8 if whole else 1.15) * q
                if dead: e0, bend = .3, 2.7
                if i == 0: e0, bend = 1.50, .12
                if st.k == 'H': e0, bend, dead = e0 - .3, bend + .9, True
                p = arcpath(foot, a0, e0, bend, L * (1.22 if not whole else 1.05), m, 1.7, g.normal(0, .18)); c = lerp((.62, .74, .50), (.96, .98, .70), 1 - q) * g.uniform(.88, 1.04) if not dead else dry * g.uniform(.75, 1.25) * st.pick(1.25, 1, 1); c = c * np.array((1.35, 1.05, .55)) if not dead and not whole and q > .62 and g.random() < .6 else c; age = 0 if i == 0 else ((1 if whole else 1 + int(7 * q)) if not dead else 7 + i % 2); o.append(bananaleaf(st, g, p, W * (.32 if i == 0 else .45 if dead else 1.12 if whole else 1), c, st.pick(.28, -.4, 1) - (1. if dead and st.k == 'N' else 0), .03 if not dead else .08, age, .72 if whole else 1.))
            elif kind == 'skirt':
                if i < 3: p = arcpath(foot, a0, 1.35 - .25 * i, 1.0 + .75 * i, L * (.95, 1.0, .8)[i], m, 1.5, g.normal(0, .3)); o.append(bananaleaf(st, g, p, W * (.30, .55, .42)[i], dry * g.uniform(.9, 1.3), -.7, .10, 8, 1.))      # what the wind has left on the ribs that still stand
                else: p = arcpath(foot - UP * g.uniform(0, .12), a0, .55, 2.6 + g.uniform(0, .25), L * g.uniform(.62, 1.02), m, .55, g.normal(0, .2)); p[:, 2] = np.maximum(p[:, 2], .03); o.append(bananaleaf(st, g, p, W * g.uniform(.28, .5), dry * g.uniform(.6, 1.15), -1.0, .10, 8, .9))      # skirt of dead leaves close round the stem
            elif kind in ('snap', 'down'):
                az = math.atan2(T_[1], T_[0]) + (q - .5) * 3.4 + g.normal(0, .2); p = arcpath(foot + UP * .02, az, g.uniform(.15, .6), .6 + .7 * g.random(), L * g.uniform(.34, .80), m, .8, g.normal(0, .8)); p[:, 2] = np.maximum(p[:, 2], .022 + .03 * g.random()); o.append(bananaleaf(st, g, p, W * g.uniform(.45, .75), dry * g.uniform(.6, 1.2), .04, .07, 8, .9))      # crown spread out on the ground
        if bunch == i_ and st.lod < 2:
            b = arcpath(top, g.uniform(-1.6, -.8), 1.1, 3.0, 1.35, 12, .8); o.append(ptube(b, np.linspace(.034, .018, 12), 7, 'banstem', tint * 1.05)); fk = L3(st, 14, 9, 0); f = arcpath(np.zeros(3), 0, -.35, -1.25, .15, 5)[::L3(st, 1, 2, 2)]; fg = ptube(f, np.array([.008, .017, .019, .016, .004])[::L3(st, 1, 2, 2)], L3(st, 6, 3, 3), 'plastic')
            for i in range(6): u = 5.0 + i * .62; c = np.array([np.interp(u, np.arange(12), b[:, j]) for j in range(3)]); al = np.linspace(-1.5, 1.5, fk) + i * 2.2; o.append(arr(fg, rots('z', np.degrees(al)), c + np.stack([np.cos(al) * .028, np.sin(al) * .028, g.normal(0, .008, fk)], 1), g.uniform(.85, 1.1, (fk, 1)) * (1 - .06 * i), np.array(st.pick((.40, .55, .10), (.10, .085, .06), 1))[None] * g.uniform(.75, 1.1, (fk, 1))))
            d = nz(b[-1] - b[-2]); bud = lathe([(.012, 0), (.050, .03), (.062, .085), (.045, .16), (.018, .21), (.002, .23)], 12, 'plastic', cap=False).tint(st.pick((.25, .04, .10), (.07, .03, .04), 1)); o.append(bud.T(M4(frame(d), b[-1] - d * .02))); o.append(_bigleaf(st, np.array([b[-1] + d * .02, b[-1] + d * .10 + [.05, 0, .02], b[-1] + d * .16 + [.12, 0, .06]]), .11, 'petal', 3, st.pick((.35, .06, .12), (.1, .05, .05), 1), .3, 0))
    if st.lod == 0: o.append(fallen(st, g, st.pick(12, 20, 1), .25, 1.4, ['dead2', 'dead3'], .28))
    return join(o)
_banana, _bigleaf = AN.banana, AN.bigleaf
@asset('BananaPlant', GR, 'ต้นกล้วย')
def banana(st):
    """N: a clump in leaf with a bunch and its purple bud. H: one stem stands with its dead leaves hanging round it, the second has rotted through and folded over, the third is a stump"""
    if st.k == 'S': return _banana(st)
    if st.k == 'H': return bananas(st, 737, [(0, 0, 2.55, .100, 13, 'skirt'), (.62, .30, 2.15, .088, 8, 'snap'), (-.48, .50, .42, .085, 0, 'stump')])
    return bananas(st, 733, [(0, 0, 2.7, .105, 9, 'live'), (.62, .35, 2.0, .085, 8, 'live'), (-.45, .52, 1.35, .065, 7, 'live'), (.2, -.6, .55, .035, 4, 'sucker')], 0)
@asset('BananaPlant_B', GR, 'ต้นกล้วย กอที่ 2')
def banana_b(st):
    """second clump, so that a row is no row of clones. N: tall slim stem without fruit, two young ones with whole broad leaves, the cut stump of the last harvest. H: the big stem lies, a withered sucker and a stump stand"""
    if st.k == 'S': return _banana(st)
    if st.k == 'H': return bananas(st, 752, [(.55, .10, 1.95, .098, 9, 'down'), (.45, -.25, 1.45, .070, 9, 'skirt'), (-.42, .42, .70, .090, 0, 'stump'), (.70, .50, .75, .045, 5, 'live')])
    return bananas(st, 747, [(-.12, .05, 3.15, .092, 10, 'live'), (.55, -.30, 1.05, .055, 6, 'sucker'), (-.62, -.28, 1.55, .068, 7, 'sucker'), (.34, .46, .48, .095, 0, 'stump'), (.05, -.72, .42, .030, 4, 'sucker')])
"""standing dead tree, photograph from a village in Nigeria (same dry savanna climate; none from Chiang Mai found): silver-grey pole without bark, pale at the foot and
darker above, burrs at old forks; limbs leave steeply, elbowed, never round, with short dead spurs on both sides, and end in blunt snapped points; almost
no fine twigs are left, only a few brushes near the top; bracket fungus on the shady side; drying cracks along the grain."""
@asset('DeadTree_A', GR, 'ต้นไม้ตายยืนต้น 1')
def dead_a(st):
    seed = 203; g = rng(seed); sp = spine(st, 3.4, 8, (.5, -.2), st.pick(.12, .28, 1), .3); B = crownof(rng(9), 13, 4.4, 9.4, [(0, 2.7), (.3, 3.7), (.6, 3.4), (.85, 2.3), (1, 1.1)], .85, .8, inner=.25, jz=.2, a0=.6); pr = fan(g, 5, 1.2, 4.6, .3, .25, .5)
    T, C, w = spread(st, seed, sp, B, 4, .52, 'barkfig', .31, 1.9, .0050, .040, 8., .28, .34, .5, .10, st.pick(.26, .38, 1), .08, .7, .25, rootrun(g, .36, 8, 3.4, .55, .32, wig=.6), .02, st.pick((.12, .5), (.4, .5), 1), st.pick((1., .97, .90), (.74, .72, .68), 1), (9, .03, .12), low=-.2, rmin=.036, lim0=.005, prim=pr, prise=1.2, fat=(.44, .42), order2=.4); o = [w]
    if st.k == 'N': T.broken = []
    o.append(bare(st, T, st.pick(260, 300, 1), .55, seed, rlo=.002, rhi=.02, tint=st.pick((1.3, 1.24, 1.14), (1, 1, 1), 1), up=.25, zmin=3.4))
    if st.k == 'H': o += wild(st, T, w, seed, 260, 3.6, .06, 9, (.8, 2.6), .02, .2, 3.0, clear=.8, gap=.02)
    q = moor(st, T, o, 'barkfig', st.pick((.9, .87, .8), (.55, .53, .5), 1)); return join([q, shelf(st, skinof(w, sp, .6, 2.6, pad=-.02), g, st.pick(8, 14, 1), .5, 2.4, st.pick(.10, .13, 1))])
"""bougainvillea, photograph from Nicosia: a mound of long arching shoots, as high as a man and a half, that falls to the ground like a wave; magenta bracts in threes
with a tiny cream flower, 3 to 4 cm, packed at the ends of the shoots; small dark leaves between and mostly inside; woody stems below; fallen bracts."""
@asset('Bougainvillea', GR, 'เฟื่องฟ้าพาดกำแพง')
def bougain(st):
    """dome that spills over, photograph boug1: about a hundred round heads of bracts, the lower ones lie on the ground; flowers sit in patches where the sun comes, two fifths are green leaves; a dozen long shoots
    grow up through it, bend over in an arc of one to two metres and hang, leafy at the foot and full of bracts towards the tip"""
    seed = 347; g = rng(seed); o = []; K = 104; k = np.arange(K); u = 1 - ((k + .5) / K) ** .92 * .94; a = k * 2.39996 + g.normal(0, .12, K); hz = np.where(u > .34, np.sqrt(np.maximum(1 - (np.maximum(u - .34, 0) / .66) ** 2.2, 0)), .90 + .10 * u / .34); lump = 1 + .13 * np.sin(2 * a + .7) + .10 * np.sin(3 * a + 2.) + .07 * np.sin(5 * a + 4 * u) + g.normal(0, .10, K); top = 2.72 * (1 - .12 * np.cos(a - 2.6) * hz)
    c = np.stack([np.cos(a) * hz * 1.92 * lump, np.sin(a) * hz * 1.42 * lump, .10 + u * top], 1); R = g.uniform(.33, .60, K) * (.86 + .2 * hz); c[:, 2] = np.where(u < .16, .16 + .5 * u, c[:, 2]); rz = R * np.where(u < .5, 1.34, .92); cc = np.array([0, 0, .75]); D0 = nz((c - cc) / [2.1, 1.42, 1.5]); fl_ = vnoise(c, .62, seed + 8, 2) + .22 * (D0 @ SUN) + .30 * (u - .5) + rng(5).normal(0, .10, K); bare_ = (fl_ < np.quantile(fl_, st.pick(.30, .50, 1))) | ((u < .10) & (k % 3 == 0)); bark = np.array((.78, .70, .58))
    def canes(n, lod_):
        for i in range(n):
            j = int(i * K / n); f = np.array([g.normal(0, .16), g.normal(.02, .09), 0]); e = c[j] - D0[j] * R[j] * .5; t = np.linspace(0, 1, 9)[:, None]; m1 = f + (e - f) * [.25, .25, 0] + UP * max(e[2] * .9, .8); m2 = f + (e - f) * [.72, .72, 0] + UP * max(e[2] * 1.08, 1.0 - .3 * u[j]); m2[2] = min(m2[2], 2.5); p = f * (1 - t) ** 3 + m1 * 3 * t * (1 - t) ** 2 + m2 * 3 * t * t * (1 - t) + e * t ** 3 + wander(g, 9, .04) * t; p[1:, 2] = np.maximum(p[1:, 2], .04); o.append(ptube(p[::lod_], np.linspace(.020 * g.uniform(.6, 1.2), .004, 9)[::lod_], L3(st, 5, 4, 3), 'barkfig', bark * g.uniform(.8, 1.1)))
    canes(L3(st, 38, 24, 12), L3(st, 1, 2, 4))
    def spots(n, sel, rin, rout): w = R ** 2 * sel; j = g.choice(K, n, p=w / w.sum()); d = nz(g.normal(0, 1, (n, 3)) + D0[j] * .9); ok = (d * D0[j]).sum(1) > -.12; j, d = j[ok], d[ok]; q = c[j] + d * np.stack([R[j], R[j], rz[j]], 1) * g.uniform(rin, rout, len(j))[:, None]; q[:, 2] = np.maximum(q[:, 2], .04 + .07 * g.random(len(j))); return j, d, q, nz(d * .8 + D0[j] * .35 + UP * .12), .82 + .24 * vnoise(q, .9, seed + 5, 2) + .20 * np.clip((d * D0[j]).sum(1), 0, 1)
    sc = L3(st, 1, 1.6, 2.9); full = np.where(bare_, .10, np.clip(.55 + 1.4 * (fl_ - np.quantile(fl_, .3)), .5, 1.1))
    # bracts: three small bent pictures stand like a tripod round every shoot end, each leaning 40 degrees to another side: from no side a flat flake, never an edge alone
    j, d, q, ou, dl = spots(int(st.pick(3000, 1000, 1) * L3(st, 1, .38, .12)), full, .78, 1.10); n = len(j); z = .235 * sc * g.uniform(.78, 1.15, n); u_ = ortho(np.tile([.31, .95, .05], (n, 1)), ou); v_ = np.cross(ou, u_); ph = g.uniform(0, 6.28, n); t = tone(st, g, q, z * z * .55, seed, .30, st.pick((.86, .80, .86), (.6, .55, .5), 1), st.pick((1.42, 1.06, 1.34), (.95, .9, .85), 1), warm=0, yellow=0, var=.08) * dl[:, None]
    for k_ in range(L3(st, 3, 2, 1)): f = ph + k_ * 2 * np.pi / 3; sd = np.cos(f)[:, None] * u_ + np.sin(f)[:, None] * v_; nr = nz(ou + sd * g.uniform(.6, 1.0, (n, 1)) * L3(st, 1, .8, .2)); y = nz(np.cross(nr, sd) * g.choice([-1, 1], n)[:, None] + g.normal(0, .5, (n, 3)) + ou * .25 - UP * .30); o.append(many(st, TN.names('bract'), q - y * z[:, None] * .5, y, nr, z * g.uniform(.85, 1.1, n), t * g.uniform(.90, 1.10, (n, 1)), g, .22, .30, tap=(1, 1, 1), res=L3(st, (3, 2), (2, 2), (2, 2)), dark=1.))
    j, d, q, ou, dl = spots(int(st.pick(5200, 620, 1) * L3(st, 1, .32, .12)), np.where(bare_, 2.6, .9), .62, 1.09); n = len(j); z = .17 * sc * g.uniform(.75, 1.2, n); y = nz(g.normal(0, .8, (n, 3)) + ou * .5 - UP * .2); o.append(many(st, ['small'], q - y * z[:, None] * .4, y, nz(ou + g.normal(0, .45, (n, 3))), z, tone(st, g, q, z * z * .35, seed, .30, (.56, .66, .46), (1.10, 1.18, .78), yellow=.04, var=.14) * dl[:, None], g, .15, .2, tap=(1, 1, 1), res=(2, 2), dark=1.))
    if st.lod < 2:                                                             # shoots with small leaves at the outline: many short ones, a few long thin ones that stand out above and bend over
        m = L3(st, 64, 26, 0); j = g.choice(np.flatnonzero(u > .2), m); lg = np.arange(m) < L3(st, 15, 7, 0); j[lg] = g.choice(np.flatnonzero(u > .62), lg.sum()); d = nz(D0[j] * np.where(lg, .5, 1)[:, None] + UP * np.where(lg, 1.1, .45)[:, None] + g.normal(0, .30, (m, 3))); L = np.where(lg, g.uniform(.38, .80, m), g.uniform(.06, .20, m)); p0 = c[j] + D0[j] * R[j][:, None] * .85; t = np.linspace(0, 1, 6)
        for i in range(m):
            side = nz(D0[j[i]] * [1, 1, 0] + g.normal(0, .3, 3) * [1, 1, 0]); p = p0[i] + d[i] * (t * (L[i] + .12))[:, None] + side * (t ** 2.2 * L[i] * .45)[:, None] - UP * (t ** 2.4 * L[i] * .42)[:, None]; o.append(ptube(p, np.linspace(.0036, .0012, 6), 3, 'barkfig', bark * .9)); k_ = np.array([.35, .5, .65, .8, .95]) if lg[i] else np.array([.45, .8]); q = np.stack([np.interp(k_, t, p[:, c_]) for c_ in range(3)], 1); n = len(q); o.append(cards(st, 'small', q, nz(nz(p[-1] - p[0]) + g.normal(0, .7, (n, 3))), nz(D0[j[i]] + UP * .4 + g.normal(0, .4, (n, 3))), g.uniform(.08, .13, n) if lg[i] else .16, np.ones((n, 3)) * g.uniform(.8, 1.1, (n, 1)), g, .1, .1, tap=(1, 1, 1), res=(2, 2)))
            if lg[i] and i % 3 == 0: o.append(cards(st, 'bract4', p[-2][None], nz(p[-1] - p[-2])[None], nz(UP + g.normal(0, .3, 3))[None], .16, np.ones((1, 3)), g, .1, .2, tap=(1, 1, 1), res=(2, 2)))
    m = 14; top_ = np.flatnonzero(u > .22)                # the long shoots, the same ones at every level
    for i in range(m):
        ga = rng(seed + 60 + i); w_ = np.abs((a[top_] - 2.39996 * i - .5 + np.pi) % (2 * np.pi) - np.pi) + .8 * np.abs(u[top_] - ga.uniform(.25, .95)); j = top_[np.argmin(w_)]; o_ = nz(D0[j] * [1, 1, 0] + ga.normal(0, .30, 3) * [1, 1, 0]); L = ga.uniform(1.2, 2.6); t = np.linspace(0, 1, 13); th = math.radians(ga.uniform(12, 38)) + math.radians(ga.uniform(80, 132)) * t ** 1.25; p = c[j] + D0[j] * R[j] * .35 + np.r_[[(0, 0, 0)], np.cumsum((o_ * np.sin(th[1:])[:, None] + UP * np.cos(th[1:])[:, None]) * L / 12, 0)] + np.cross(o_, UP) * (ga.normal(0, .22) * L * t ** 2)[:, None] + wander(ga, 13, .03) * t[:, None]; p[:, 2] = np.maximum(p[:, 2], .05)
        o.append(ptube(p[::L3(st, 1, 2, 3)], np.linspace(.0080, .0018, 13)[::L3(st, 1, 2, 3)] * L3(st, 1, 1.4, 2.4), L3(st, 5, 3, 3), 'barkfig', bark * np.array((.95, 1.0, .85))))
        for w_, cell, s_, st_, t0, k_ in ((0, ['small'], .12, .030, .04, 1.), (1, TN.names('bract'), .215, .080, ga.uniform(.25, .60), st.pick(1., .5, 1))):
            n = max(2, int(L * (1 - t0) / (st_ * L3(st, 1, 1.9, 3.6)) * k_)); q_ = t0 + (1 - t0) * (np.arange(n) + ga.random(n) * .8) / n; q = np.stack([np.interp(q_, t, p[:, e]) for e in range(3)], 1); d = nz(np.stack([np.interp(q_, t, np.gradient(p[:, e])) for e in range(3)], 1)); b_ = np.arange(n) * 2.4 + ga.normal(0, .4, n); x_ = ortho(np.tile(o_ + [.01, .02, .03], (n, 1)), d); y_ = np.cross(d, x_); sd = np.cos(b_)[:, None] * x_ + np.sin(b_)[:, None] * y_; dr_ = nz(d * .55 + sd * .85 - UP * .25 * w_); z = s_ * L3(st, 1, 1.45, 2.3) * ga.uniform(.70, 1.15, n) * (1.08 - .35 * q_); lit_ = ga.uniform(.82, 1.12, (n, 1)); o.append(many(st, cell, q, dr_, nz(UP * .6 + sd * .5 + ga.normal(0, .35, (n, 3))), z, (np.array((1.0, 1.08, .74)) if w_ == 0 else np.array(st.pick((1.32, 1.0, 1.24), (.9, .85, .8), 1))) * lit_, ga, .18, .24, tap=(1, 1, 1), res=(2, 2), dark=1.))
    if st.k == 'H': j = g.integers(0, K, 90); d = nz(D0[j] + g.normal(0, .5, (90, 3))); o.append(cards(st, 'deadtwig', c[j] + d * R[j][:, None] * .5, d, g.normal(0, 1, (90, 3)), .42, np.ones(3) * .9, g, .1, .1, res=(2, 2)))
    if st.lod == 0: a = g.uniform(0, 6.28, 150); r = g.uniform(.85, 1.25, 150); o.append(cards(st, 'bougain', np.stack([np.cos(a) * r * 2.3, np.sin(a) * r * 1.65, np.full(150, .012)], 1), g.normal(0, 1, (150, 3)) * [1, 1, .02], UP + g.normal(0, .1, (150, 3)), .06, np.ones(3) * st.pick(.8, .5, 1), g, 0, .1, res=(2, 2)))
    return join(o)
"""strawberry beds of Samoeng and Mon Jam, photograph (Samoeng Tai Area, 2014): raised rows of red-brown soil, both flanks shingled with big dry leaves of tong tueng: round, 40 cm, thin
as paper, ribs like a fan, stalk up under the plants, every leaf lying flat over the edge of the next one and the lower row under the upper, rims curled, the last ones over the path;
dark glossy plants in two staggered lines on the crown of the bed, leaves in threes held level on 10 cm stalks and nearly touching; white flowers; the red fruit hangs over the dry leaves,
clean. No plastic film."""
FLANK = np.array([[.05, .172], [.13, .166], [.215, .138], [.285, .082], [.335, .028], [.40, .010], [.50, .008]])
def shingles(st, g, sd, rows, tint):
    """flat dry leaves on the flank of the bed. The flank is one smooth curve; every leaf follows it, its right edge a few mm higher than its left one, so that it lies over its neighbour"""
    C = catmull(FLANK, 6); S = np.r_[0, np.linalg.norm(np.diff(C, axis=0), axis=1).cumsum()]; T = nz(np.gradient(C, axis=0)); M = np.stack([-T[:, 1], T[:, 0]], 1); o = []; na, nb = L3(st, (6, 8), (3, 5), (2, 4))
    for r, (n, s0, L, W, lift) in enumerate(rows):
        for i in range(n):
            x0 = -1 + (i + .5 + .5 * (r % 2)) * 2 / n + g.normal(0, .045); x0 = (x0 + 1) % 2 - 1; k_ = g.uniform(.66, 1.30); hem = .5 + .5 * math.sin(x0 * 5.3 + 2.1 * sd + r) * math.cos(x0 * 9.1 - sd)      # the leaves lie loose: here and there the soil shows, and no two reach equally far down
            if g.random() < (.10 + .42 * hem if r == 0 else .05 + .10 * hem): continue
            W_, L_ = W * k_ * g.uniform(.92, 1.08), L * k_ * g.uniform(.80, 1.08) * (1.06 - .26 * hem); turn = float(np.clip(g.normal(0, .46), -.85, .85)); lo, hi = np.clip((np.array([-1.13, 1.13]) - x0) / (W_ / 2), -1, 1); A, B = np.meshgrid(np.linspace(lo, hi, na), np.linspace(0, 1, nb), indexing='ij'); s = s0 + g.normal(0, .016) + B * L_ - turn * A * W_ / 2; x = x0 + A * W_ / 2 + turn * (B - .3) * L_; x = np.clip(x, -1.13, 1.13); ph = g.uniform(0, 6); cu = g.uniform(.6, 3.4)
            z = lift + .011 * (.5 + .5 * A) + .0042 * np.sin(A * 5.5 + ph) * np.sin(B * 5 + ph * 2) * (.3 + .7 * B) + cu * (.007 * np.abs(A) ** 5 + .016 * np.clip(B - .72, 0, 1) ** 1.6 * (1 + .6 * np.sin(A * 4 + ph))); q = lambda V: np.interp(s, S, V)
            P = np.stack([x, sd * (q(C[:, 0]) + q(M[:, 0]) * z), q(C[:, 1]) + q(M[:, 1]) * z], -1); P[..., 2] = np.maximum(P[..., 2], .006 + .004 * (.5 + .5 * A)); sh, u0, v0, w, h = CELL['teakE' if g.random() < .09 and st.lod < 2 else ('tungA', 'tungB')[int(g.integers(2))]]; v0 = 1 - v0 - h; fl = -1. if g.random() < .5 else 1.; B_ = B if g.random() < .62 else 1 - B; f = grid(P, sh, np.stack([u0 + w * (.5 + .495 * A * fl), v0 + h * (.003 + .994 * B_)], -1)); f = f if normals(f)[:, 2].sum() > 0 else f.flip(); o.append(f.tint(np.asarray(tint) * g.uniform(.66, 1.02) * (1 + g.normal(0, .03, 3))))
    return join(o)
@asset('StrawberryRow', GR, 'แถวสตรอว์เบอร์รี สะเมิง 2 เมตร')
def strawberry(st):
    g = rng(3971); o = [AN.ridge(st, 2., .66, .165, 'soil', 7, .010).tint(st.pick((.80, .60, .46), (.7, .68, .66), 1))]; top = lambda y: .172 * np.clip(1 - np.abs(np.asarray(y) / .33) ** 2.6, 0, 1) ** .8 - .02
    for sd in (-1., 1.): o.append(shingles(st, g, sd, L3(st, [(10, .10, .335, .40, .006), (10, .010, .285, .40, .024)], [(8, .10, .335, .46, .006), (8, .010, .285, .46, .024)], [(6, .03, .40, .52, .012)]), st.pick((1.02, .92, .86), (.62, .55, .50), 1)))
    N = 12; berry = ptube(np.array([[0, 0, z] for z in (0, .10, .32, .68, .94, 1.)])[::L3(st, 1, 2, 2)], np.array([.02, .42, .56, .44, .18, .01])[::L3(st, 1, 2, 2)], L3(st, 8, 5, 4), 'plastic'); Q, D, S, W = [], [], [], []
    for i in range(N):                                                         # two staggered lines of plants
        c = np.array([-1 + (i + .5) * 2. / N, (.115 if i % 2 else -.115) + g.normal(0, .022), .140]); K = L3(st, st.pick(27, 9, 1), st.pick(17, 6, 1), st.pick(9, 5, 1))
        for j in range(K):
            a = j * 2.39996 + g.normal(0, .25); hang = j % 5 > 1; e = (g.uniform(.10, .70) if hang else g.uniform(.6, 1.35)) - st.pick(0, .5, 0); L = g.uniform(.19, .37) if hang else g.uniform(.11, .215); a = math.atan2(math.sin(a) * (1.6 if hang else 1.), math.cos(a)); p = arcpath(c, a, e, 1.15 if hang else .5, L, 4); p[:, 2] = np.maximum(p[:, 2], np.interp(np.abs(p[:, 1]), FLANK[:, 0], FLANK[:, 1]) + .040 + .03 * (j % 3)); p[:, 0] = np.clip(p[:, 0], -1.05, 1.05); Q.append(p[-1]); D.append([math.cos(a), math.sin(a), .10 - st.pick(0, .5, 0)]); S.append(st.pick(.152, .085, 1) * g.uniform(.72, 1.18) * L3(st, 1, 1.20, 1.6)); W.append(berrytone_(st, g, j / K)); o.append(AN.cellube(p[::L3(st, 1, 3, 3)], np.full(len(p[::L3(st, 1, 3, 3)]), .0020), 3, 'strap', 1, (.85, .95, .6)) if st.lod < 2 else Part())
        for j in range(L3(st, st.pick(3, 1, 1), st.pick(2, 1, 1), 1)):         # fruit hangs over the dry leaves
            a = (np.pi / 2 if i % 2 else -np.pi / 2) + g.normal(0, .6); R = g.uniform(.13, .20); e = np.array([c[0] + math.cos(a) * R, c[1] + math.sin(a) * R, 0]); e[0] = np.clip(e[0], -.96, .96); e[2] = float(np.interp(abs(e[1]), FLANK[:, 0], FLANK[:, 1])) + .058; s = st.pick(.036, .028, 1) * g.uniform(.75, 1.15) * L3(st, 1, 1, 1.3); d = nz(np.array([math.cos(a), math.sin(a), -.45])); o.append(AN.cellube(hermite(c, UP * .12, e, d * .1, 5), np.full(5, .0015), 3, 'strap', 1, (.8, .9, .55)) if st.lod == 0 else Part()); r = g.random(); o.append(berry.sc(s).T(M4(frame(d), e)).tint(np.array(st.pick((.72, .03, .02) if r < .75 else (.85, .72, .48), (.20, .06, .05), 1))))
            if st.lod == 0: k = 6; b = np.arange(k) * 2 * np.pi / k; F_ = frame(d); o.append(place(sheetleaf('gen1', 1., .4, 2, 2), np.repeat(e[None], k, 0) - d * s * .02, (F_ @ np.stack([np.cos(b), np.sin(b), b * 0 + .25])).T, np.repeat(-d[None], k, 0), np.full(k, s * .55), np.array(st.pick((.8, 1, .55), (.5, .45, .35), 1))))
        if i % 2 == 0 and st.lod < 2 and st.k == 'N': a = g.uniform(0, 6.28); e = c + np.array([math.cos(a) * .06, math.sin(a) * .06, g.uniform(.12, .16)]); o += [AN.cellube(np.array([c, (c + e) / 2 + [0, 0, .02], e]), np.full(3, .0015), 3, 'strap', 1, (.8, .9, .6)), AN.head(st, 'frangiF', .014, -.3, 3).T(M4(frame(nz(np.array([math.cos(a) * .5, math.sin(a) * .5, 1.]))), e))]
    n = len(Q); o.append(place(sheetleaf('straw', 1., 1., *L3(st, (3, 4), (3, 2), (2, 2)), lambda A, B: .10 * np.abs(A) + .06 * np.sin(B * 5) - .12 * B ** 2).mv(0, -.36, 0), np.array(Q), nz(np.array(D, float)), UP + g.normal(0, .25, (n, 3)), np.array(S), np.array(W))); q = join(o); return q
def berrytone_(st, g, u):
    """leaf tint of a low plant: the inner young leaves light, the outer old ones dark, some dry"""
    if st.k == 'H': return np.array((.62, .52, .38)) * g.uniform(.6, 1.1)
    if g.random() < .05: return np.array((1.1, .80, .42)) * g.uniform(.8, 1.)
    return lerp(np.array((1.0, 1.06, .74)), np.array((.60, .72, .56)), np.clip(u + g.normal(0, .15), 0, 1)) * g.uniform(.9, 1.05)
if os.environ.get('CM_NATLOD'):                                               # previews of the lower levels: "N YangNa_A.1"
    from .style import S as _S
    for _n in list(REG):
        for _l in (1, 2):
            def _f(st, n=_n, l=_l): from . import kit; kit.LOD[0] = l; return REG[n]['fn'](_S(st.k, l))
            REG[f'{_n}.{_l}'] = dict(fn=_f, group='', thai='')
# ------------------------------------------------------------------ waterfall
"""Mae Kampong, photographs from the village (Mae_Kum_Pong_02) and of Huay Kaew in the same hills: a rock face that leans back, 45 to 55 degrees, in low steps; the stream comes in
narrow at the top, spreads like a fan to twice the width at the foot and is split into two or three strands by big dark slabs; gneiss, grey-brown, black where it is wet; a bare rock
shoulder at the right foot, a fallen log that leans in the stream, low dense shrubs and ferns down to the stone, wild bananas above; shallow brown pool with foam at the foot."""
def rockface(st, seed, HX, steps, top, y0, nblk=17):
    """the leaning face as a grid (across, up): risers and treads that wander, broken into blocks; returns points, joint depth and the path length"""
    g = rng(seed); nx, ns = L3(st, 105, 53, 23), L3(st, 156, 78, 34); x = np.linspace(-HX, HX, nx); V = [(0, -.30)]; y, z = 0., -.30
    for h, d in steps: y += .30 * h; z += h; V.append((y, z)); y += d; z += .10 * d; V.append((y, z))
    V.append((y + top, z + .16)); V = np.array(V); m = len(V); sh = np.zeros((nx, m, 2))
    for j in range(1, m): k = (j + 1) // 2; q = np.stack([x * .55, x * 0 + k * 3.7, x * 0], 1); r = np.stack([x * 1.7, x * 0 + k * 5.1, x * 0], 1); sh[:, j, 0] = .55 * vnoise(q, 1., seed, 2) + .20 * vnoise(r, 1., seed + 1, 1); sh[:, j, 1] = .26 * vnoise(q, 1., seed + 2, 2)
    K = V[None] + sh * np.interp(np.arange(m), [0, 1, m - 2, m - 1], [.3, 1, 1, .3])[None, :, None]; sl = np.r_[0, np.linalg.norm(np.diff(V, axis=0), axis=1).cumsum()]; s = np.linspace(0, sl[-1], ns); j = np.clip(np.searchsorted(sl, s, 'right') - 1, 0, m - 2); f = ((s - sl[j]) / (sl[j + 1] - sl[j]))[None, :, None]; Q = K[:, j] * (1 - f) + K[:, j + 1] * f
    for _ in range(L3(st, 2, 1, 0)): Q[:, 1:-1] = (Q[:, :-2] + 2 * Q[:, 1:-1] + Q[:, 2:]) / 4
    X, S = np.meshgrid(x, s, indexing='ij'); q = np.stack([X, S, X * 0], -1).reshape(-1, 3); nn = lambda f_, sd, o_=2: vnoise(q, f_, sd, o_).reshape(X.shape); sd = np.stack([g.uniform(-HX, HX, nblk), (np.arange(nblk) + g.random(nblk)) / nblk * sl[-1]], 1); of = g.uniform(-.24, .34, nblk); tx, ts = g.normal(0, .17, nblk), g.normal(0, .13, nblk)
    wx, ws = X + .12 * nn(1.2, seed + 7), S + .12 * nn(1.2, seed + 8) + .10 * X; f1, f2, i = cells2(wx, ws, 40., sd, .85, 1.25); ck = 1 - sstep(0, .10, f2 - f1); rel = (of[i] + tx[i] * (wx - sd[i, 0]) + ts[i] * (ws - sd[i, 1])) * (1 - .7 * ck) - ck * .07 + .10 * nn(.8, seed + 3, 3) + .028 * nn(4.2, seed + 4, 2) * (st.lod < 2) + .030 * np.abs(((ws * 4.2 + X * .7 + .8 * nn(.7, seed + 5)) % 1) - .5) * (st.lod < 2)
    N = np.array([0, -.74, .67]); P = np.stack([X, y0 + Q[..., 0], Q[..., 1]], -1) + N * (rel * np.minimum(1, S / .8))[..., None]; return P, ck, S, x, sl
def wildbanana(st, g, p, h, L=1.9):
    """wild banana of the ravines: slim stem, five to eight broad leaves, one or two yellow, dry brown ones hanging along the stem"""
    p = np.asarray(p, float); l = g.normal(0, .10, 2); t = np.linspace(0, 1, 5)[:, None]; P = p + np.array([l[0], l[1], 1.]) * t * h - UP * .2 * (1 - t); o = [cellube(P, np.array([.10, .085, .075, .062, .045]), st.n(9, 4), 'strap', 2, np.array(st.pick((.62, .60, .40), (.34, .28, .20), 1)))]; n = st.pick(7, 4, 1); a0 = g.uniform(0, 6.28)
    for i in range(n): u = i / max(n - 1, 1); a = a0 + i * 2.39996; e = .55 + .85 * u; q = arcpath(P[-1], a, e, g.uniform(.9, 1.6), L * g.uniform(.75, 1.1), L3(st, 9, 5, 4), 1.5, g.normal(0, .2)); c = np.array(st.pick((.62, .78, .44), (.52, .40, .24), 1)) * g.uniform(.8, 1.15); c = c * (1.9, 1.15, .5) if st.k == 'N' and i in (1, 4) and g.random() < .6 else c; o.append(bigleaf(st, q, .46 * g.uniform(.8, 1.1), 'banana', L3(st, 5, 3, 3), c, .30, .05, i))
    for i in range(L3(st, 4, 2, 0)): a = g.uniform(0, 6.28); q = arcpath(P[-1] - UP * g.uniform(.05, .4), a, .2, 2.3, L * g.uniform(.4, .6), 6, .5); o.append(bigleaf(st, q, .24, 'banana', 3, np.array((.62, .36, .20)) * g.uniform(.6, 1.1), -.6, .10, i))
    return join(o)
def puff(st, c, r, h, seed, n):
    """a small burst of spray on a step: only the standing cards of foam.splash, nothing lying flat"""
    g = rng(seed); o = []; k = np.linspace(-1, 1, 3); z = np.array([0, .5, 1.])
    for i in range(n):
        a = g.uniform(-.75, .75); q = g.uniform(-.4, .4, 2) * r; w = r * g.uniform(.8, 1.2); hh = h * g.uniform(.6, 1.2); s = (k + 1) / 2; s = 1 - s if i % 2 else s; X = np.stack([np.broadcast_to(c[0] + q[0] + k[:, None] * w * math.cos(a), (3, 3)), np.broadcast_to(c[1] + q[1] * .4 + k[:, None] * w * math.sin(a) - .10 * z[None] * hh, (3, 3)), np.broadcast_to(c[2] - .03 + z[None] * hh, (3, 3))], -1); o.append(grid(X, 'mistveil', np.stack(np.broadcast_arrays(*WF.A_(3, s[:, None], (.505 + .49 * z)[None])), -1)).tint(st.pick((1.12, 1.13, 1.14), (.95, 1., .98), (1., 1.05, 1.08))))
    return join(o)
@asset('WaterfallMaeKampong', GR, 'น้ำตกแม่กำปอง')
def waterfall(st):
    seed = 621; g = rng(seed); HX = 3.7; steps = [(1.35, .35), (.80, .65), (1.10, .30), (.70, .65), (1.05, .35), (.85, .40)]; P, ck, S, x, sl = rockface(st, seed, HX, steps, 1.9, -1.45); nx, ns = P.shape[:2]; o = []; H_ = st.k == 'H'; dn = 1 - S[0] / sl[-1]; ax = np.abs(x) / HX; yl = 3.0
    P = P + np.array([0, .35, 1.])[None, None] * (-.45 * np.exp(-((x - .3) / 1.2) ** 2)[:, None] * np.linspace(.35, 1.25, ns)[None])[..., None]; yb, zb = P[nx // 2, :, 1], P[nx // 2, :, 2]; so = np.argsort(yb); Yb, Zb = yb[so], np.maximum.accumulate(zb[so])
    # the hillside: one closed rounded form with a hollow in which the rock lies; two broad shoulders come forward, the top is higher than the lip, all sides run down to the ground
    def hill(X, Y):
        q = np.stack([X, Y, X * 0], -1).reshape(-1, 3); nn = lambda f, sd: vnoise(q, f, sd, 3).reshape(X.shape); A = np.abs(X); n1, n2 = nn(.33, 71), nn(.9, 72); yf = -1.15 - 1.75 * sstep(1.7, 4.0, A) + 1.5 * sstep(5.0, 7.5, A) + .55 * n1 + .15 * n2; u = np.clip((Y - yf) / (3.5 + .5 * n1), 0, 1); top = 6.55 + .55 * sstep(1.4, 3.6, A) + .95 * nn(.42, 73) + .34 * nn(1.1, 74) - .55 * sstep(-.6, 1.2, X)
        sd = np.clip((A + .7 * n1 + .3 * n2 - 3.0) / 4.5, 0, 1); bk = np.clip((Y + .7 * n1 + .3 * n2 - 3.9) / 3.7, 0, 1); hb = top * (1 - (1 - u) ** 2.1) * (1 - np.clip(sd ** 3.2 + bk ** 3.2, 0, 1)) ** .74 * (1 - .16 * sd - .12 * bk); hw = np.interp(Y, [-1.6, yl], [2.65, 1.05]) + .30 * nn(.7, 75) + .14 * nn(2.2, 76); w = np.maximum(sstep(0, .95, A - hw), sstep(yl + .75, yl + 1.6, Y)); w = np.where(Y < -1.2, sstep(1.9, 2.7, A), w); h = (np.interp(Y, Yb, Zb) - .55) * (1 - w) + hb * w; h = h * (hb > .02); return h - .35 * (1 - sstep(0, .4, h)), w, hb
    f = np.broadcast_to(np.minimum(1, sstep(.70, 1., ax))[:, None], (nx, ns)); hz, _, _ = hill(P[..., 0], P[..., 1]); P[..., 2] = P[..., 2] - np.maximum(P[..., 2] - (hz - .25), 0) * np.maximum(f, sstep(yl + 1.0, yl + 1.7, P[..., 1])); P[..., 2] -= .8 * f ** 2 * sstep(.3, 1.2, P[..., 2])
    ST = [((.55, .40, -.15, -.80, -1.30), (.95, 1.05, 1.75, 2.45, 3.0), .050, 0), ((.60, .45, .10, -.30, -.70), (.75, .90, 1.35, 1.75, 2.1), .095, 0), ((.60, .62, 1.18, 1.68, 2.20), (.55, .52, .68, .84, 1.05), .060, 0), ((.55, .55, .92, 1.12, 1.25), (.40, .40, .46, .52, .58), .080, 0), ((.40, -.05, -1.0, -1.95, -2.70), (.40, .42, .66, .90, 1.15), .070, 0),
          ((.55, .40, -.10, -.70, -1.15), (.95, 1.1, 1.8, 2.5, 3.1), .150, 1), ((.60, .62, 1.15, 1.62, 2.12), (.60, .6, .8, 1.0, 1.3), .120, 1), ((.45, .1, -.8, -1.6, -2.25), (.6, .7, .9, 1.2, 1.5), .130, 1)]
    ST = ST if not H_ else [(ST[1][0], tuple(np.array(ST[1][1]) * .52), .06, 0), (ST[2][0], tuple(np.array(ST[2][1]) * .5), .06, 0), ST[5], ST[6]]; wet = np.zeros((nx, ns))
    for X_, W_, _, k in ST: c = np.interp(dn, np.linspace(0, 1, 5), X_); w = np.interp(dn, np.linspace(0, 1, 5), W_); wet = np.maximum(wet, 1 - sstep(.40, .95, np.abs(x[:, None] - c) / (w + .25)))
    # rock: dark wet grey, ochre-brown patches, black beside the water
    dk = st.pick(1., .42, 1); base = np.array(st.pick((1.06, .99, .90), (.95, .95, .92), 1)) * dk
    def rock(v, n, moss=.5, wt=0., sd=0):
        c = stonetint(st, seed + sd, moss, .3, .35, base)(v, n); k = sstep(.12, .55, vnoise(v, .8, seed + 50, 3)) * (1 - .6 * sstep(.4, .9, n[:, 2])); c = c * (1 + k[:, None] * np.array(st.pick((.62, .16, -.34), (.10, .05, -.05), 1))); s_ = sstep(.15, .6, vnoise(v * [2.2, 2.2, .5], 1., seed + 51, 2)); c = c * (1 - .32 * s_)[:, None]; return np.clip(c * (1 - .58 * np.broadcast_to(wt, (len(v),)))[:, None], 0, 1.2)
    r = grid(P, 'wetrock', wv=False); r = boxuv(r if normals(r)[(nx // 2) * ns + ns // 2, 1] < 0 else r.flip()); r.c = rock(r.v, normals(r), .7, wet.reshape(-1)) * (1 - .35 * ck.reshape(-1))[:, None]; o.append(r)
    def water_x(z): return np.interp(z, zb, np.interp(dn, np.linspace(0, 1, 5), ST[0][0]))
    def stones(L, lo, hi, vox, sd, k=.10, moss=.55): m = stone(st, [chunk(c, r_, sd + i, m_, .045, rotm('z', a_) @ rotm('x', b_), .74) for i, (c, r_, a_, b_, m_) in enumerate(L)], lo, hi, vox, sd, 'wetrock', .055, .9, k, st.pick(1.3, 1.3, 0), .6, None, -.30); m.c = rock(m.v, normals(m), moss, np.exp(-(np.abs(m.v[:, 0] - water_x(m.v[:, 2])) / 1.7) ** 4) * (m.v[:, 1] < 3.) * .8, sd); return m
    B = [stones([((3.55, -2.05, .85), (1.65, 1.20, 1.75), 20, -12, 13), ((5.05, -2.05, .35), (1.25, 1.0, 1.05), -14, -8, 12), ((2.75, -2.75, .05), (.85, .65, .50), 10, 0, 11), ((3.05, -.75, 2.35), (1.15, 1.15, 1.25), 36, -14, 12)], (1.2, -4.1, -.3), (6.6, .9, 4.0), .108, 641), stones([((-3.55, -2.10, .42), (1.45, 1.05, 1.05), -16, -10, 12), ((-4.95, -2.35, .20), (1.15, .85, .80), 24, -6, 12), ((-2.75, -2.75, -.02), (.75, .60, .42), 0, 0, 11), ((-3.15, -.85, 1.65), (1.05, 1.05, 1.05), 12, -12, 12)], (-6.5, -3.9, -.3), (-1.4, .7, 3.1), .108, 651)]
    def on(x_, dq): i = int(np.argmin(np.abs(x - x_))); j = int(np.argmin(np.abs(dn - dq))); return P[i, j]
    sp = [(.78, .52, (.62, .55, .62)), (.62, .66, (.72, .62, .66)), (.70, .82, (.62, .52, .55)), (1.62, .36, (.62, .55, .55)), (-1.30, .42, (.70, .55, .55)), (-2.05, .60, (.62, .55, .50)), (-.45, .30, (.42, .40, .36))]; B.append(stones([(on(a_, d_) + [0, .16, -.02], r_, g.uniform(-30, 30), g.uniform(-26, -8), 11) for a_, d_, r_ in sp], (-3.0, -2.6, -.3), (2.7, 3.6, 6.2), .098, 661, .12, .35)); o += B
    # pool sunk into the ground: soft uneven shore, a few half buried stones, clear brown water
    m = L3(st, 65, 33, 17); a = np.linspace(0, 2 * np.pi, m); rn = 1 + .09 * np.sin(2 * a + 1) + .07 * np.sin(3 * a) + .04 * np.sin(5 * a + 1) + .02 * np.sin(9 * a); el = lambda k, z: np.stack([.05 + np.cos(a) * rn * 4.15 * k, -3.25 + np.sin(a) * rn * np.where(np.sin(a) > 0, 2.9, 2.05) * k, np.broadcast_to(z, a.shape)], -1); rr = [0, .35, .7, .90, 1.02]; ptint = np.array(st.pick((1.0, .90, .74), (.62, .66, .62), 1)); po = np.stack([el(k, .045) for k in rr], 1); po = grid(po, 'brookwater', po[..., :2]); po.c = np.clip(ptint * np.repeat(np.array([[.86, .90, 1., .95, .55]]), m, 0).reshape(-1, 1), 0, 1.2); o.append(po if normals(po)[4, 2] > 0 else po.flip())
    kk = np.array([.94, 1.0, 1.06, 1.16, 1.32, 1.52]); zz = np.array([-.08, .055, .13, .15, .08, -.08]); sh = np.stack([el(k, 0.) for k in kk], 1); nr_ = vnoise(sh.reshape(-1, 3), 1.1, 91, 3).reshape(m, 6); nr_[-1] = nr_[0]; sh[..., 2] = zz + nr_ * np.array([0, .02, .07, .09, .05, 0]); sh[..., :2] += (sh[..., :2] - [.05, -3.25]) * (.05 * nr_)[..., None] * np.array([0, 0, .5, 1, 1.4, 1.6])[None, :, None]; e2 = grid(sh, 'soil', sh[..., :2]); e2 = e2 if normals(e2)[2, 2] > 0 else e2.flip(); e2.c = np.clip(np.array(st.pick((.30, .44, .50), (.3, .34, .36), 1)) * np.repeat(np.array([[.35, .45, .75, .95, 1.05, 1.1]]), m, 0).reshape(-1, 1) * (1 + .25 * nr_.reshape(-1, 1)), 0, 1.2); o.append(e2)
    F = [(3.55, 1.10, .46), (3.75, 1.02, .24), (4.05, 1.16, .17), (4.55, 1.05, .20), (5.15, 1.08, .52), (5.32, 1.20, .22), (5.50, 1.00, .30), (5.95, 1.14, .30), (4.35, .55, .26), (5.45, .50, .20), (3.65, .66, .30), (4.9, .80, .14)]; pb = [riverstone(st, 900 + i, L3(st, 3 if r_ > .28 else 2, 2, 1), 'wetrock', .62).sc(r_ * 1.5).rot('z', g.uniform(0, 360)).mv(.05 + math.cos(a_) * 4.15 * k_, -3.25 + math.sin(a_) * 2.05 * k_, r_ * .12) for i, (a_, k_, r_) in enumerate(F)]
    for q in pb: q.c = rock(q.v, normals(q), .5, .55 * (q.v[:, 2] < .16) + .15, 7)
    o += pb
    # earth and leaves of the hillside
    a_, b_ = L3(st, 77, 39, 19), L3(st, 67, 33, 17); X, Y = np.meshgrid(np.linspace(-8.1, 8.1, a_), np.linspace(-4.0, 8.1, b_), indexing='ij'); Z, w, hb = hill(X, Y); Z[0] = Z[-1] = -.35; Z[:, 0] = Z[:, -1] = -.35; e = grid(np.stack([X, Y, Z], -1), 'mossbed', wv=False); e = boxuv(e if normals(e)[(a_ // 5) * b_ + b_ // 2, 2] > 0 else e.flip()); en = normals(e); e.c = np.clip(np.array(st.pick((.30, .36, .24), (.34, .32, .26), 1)) * (1 + .35 * vnoise(e.v, 1.3, 75, 3))[:, None], 0, 1.2); o.append(e)
    ok = np.flatnonzero((Z.ravel() > .02) & (w.ravel() > .12)); area = 1 / np.maximum(en[ok, 2], .16); pr = area / area.sum(); step = np.array([X[1, 0] - X[0, 0], Y[0, 1] - Y[0, 0], 0])
    def spots(n, out=.0): j = g.choice(ok, n, p=pr); u = g.uniform(-.5, .5, (n, 3)) * step; N_ = en[j]; u[:, 2] = -(u[:, 0] * N_[:, 0] + u[:, 1] * N_[:, 1]) / np.maximum(N_[:, 2], .16); return e.v[j] + u + N_ * out, N_
    lf = L3(st, 1, .30, .07); sz = L3(st, 1, 1.55, 2.9); down = lambda N_: nz(np.stack([N_[:, 0] * .6, N_[:, 1] * .6, -np.ones(len(N_))], 1)); cell = TN.names('bod') + TN.names('fic')
    n = int(st.pick(4300, 3000, 1) * lf); p, N_ = spots(n, .03); d = nz(np.cross(N_, g.normal(0, 1, (n, 3)))); z_ = sz * g.uniform(.55, .85, n); lo, hi = (st.pick((.20, .27, .20), (.30, .28, .24), 1), st.pick((.55, .62, .42), (.62, .58, .50), 1)); o.append(many(st, cell, p, d, nz(N_ + g.normal(0, .18, (n, 3))), z_, tone(st, g, p, z_ ** 2 * .3, seed, .6, lo, hi, var=.12, yellow=.03, warm=.05), g, .10, .10, tap=(1, 1, 1), res=(2, 2), dark=.9))
    n = int(st.pick(5400, 2000, 1) * lf); p, N_ = spots(n); mo = .5 + .5 * vnoise(p, .8, 77, 2); p = p + N_ * (.10 + .32 * mo * g.random(n))[:, None]; bc, bn = spots(34); br = rng(5).uniform(.45, 1.30, 34) ** 1.2; bk_ = rng(6).choice(34, n2 := int(st.pick(3000, 800, 1) * lf), p=br ** 2 / (br ** 2).sum()); bd = nz(g.normal(0, 1, (n2, 3)) + bn[bk_] * 1.1 + UP * .5); p = np.concatenate([p, bc[bk_] + bn[bk_] * (.35 * br[bk_])[:, None] + bd * (br[bk_] * g.uniform(.55, 1.05, n2))[:, None]]); N_ = np.concatenate([N_, bd]); mo = np.r_[mo, np.full(n2, .6)]; n = n + n2; d = nz(N_ * .6 + down(N_) * g.uniform(-.5, .9, (n, 1)) + g.normal(0, .40, (n, 3))); z_ = sz * g.uniform(.26, .52, n) * (.7 + .6 * mo); o.append(many(st, cell + TN.names('yang'), p, d, nz(N_ + UP * .6 + g.normal(0, .5, (n, 3))), z_, tone(st, g, p + d * z_[:, None] * .5, z_ ** 2 * .4, seed + 1, .5, (.34, .44, .32), (.96, 1.02, .70), var=.14, yellow=.07, warm=.08), g, .35, .15, tap=(.9, 1, 1), res=(2, 2), dark=.6))
    if st.lod < 2:                                                             # climbers with large single leaves, ferns, hanging roots
        n = int(st.pick(1500, 260, 1) * L3(st, 1, .35, 0)); p, N_ = spots(n); p = p + N_ * g.uniform(.12, .40, (n, 1)); c = g.integers(0, 5, n); d = nz(down(N_) + N_ * .5 + g.normal(0, .35, (n, 3))); t = np.array(st.pick((.42, .60, .44), (.6, .6, .55), 1)) * g.uniform(.6, 1.25, (n, 1)); z_ = g.uniform(.20, .40, n) * L3(st, 1, 1.5, 1); o += [cards(st, f'teak_{i + 1}', p[c == i], d[c == i], nz(N_ + UP * .4 + g.normal(0, .3, (n, 3)))[c == i], z_[c == i], t[c == i], g, .30, .2, tap=(1, 1, 1), res=(2, 3), dark=.85) for i in range(5)]
        q = (e.v[ok, 1] < 2.6) * (np.abs(e.v[ok, 0]) < 5.4) * pr + 1e-9; m = st.pick(44, 30, 1) // L3(st, 1, 2, 2); j = g.choice(ok, m, p=q / q.sum()); o.append(ferns(st, e.v[j] + en[j] * .12, nz(en[j] + UP + g.normal(0, .2, (m, 3))), g.uniform(.40, .95, m), g, 9)); V = np.concatenate([b.v for b in B[:2]]); M = np.concatenate([normals(b) for b in B[:2]]); i = np.flatnonzero((M[:, 2] > .5) & (V[:, 2] > .3)); m = 14; j = g.choice(i, m); o.append(ferns(st, V[j], nz(M[j] + UP), g.uniform(.22, .48, m), g, 7)); o += [topmoss(st, b, g, st.pick(200, 240, 1), (.05, .11), seed=q_, zmin=.25) for b, q_ in zip(B[:2], (641, 651))]
        i = np.flatnonzero((w.ravel() > .35) & (w.ravel() < .97) & (Z.ravel() > 2.6) & (Y.ravel() < yl + .4)); m = min(L3(st, 46, 18, 1), len(i))
        for j in g.choice(i, m, replace=False): L_ = min(g.uniform(.5, 1.9), Z.ravel()[j] - .8); b = e.v[j] + en[j] * .22 + np.array([0, -.10, .05]); t = np.linspace(0, 1, 5); o.append(ptube(np.stack([b[0] + wander(g, 5, .04)[:, 0], b[1] - .10 * t + wander(g, 5, .04)[:, 1], b[2] - L_ * t], 1), g.uniform(.006, .016) * (1 - .6 * t) * L3(st, 1, 1.6, 2), 3, 'bark', np.array((.55, .46, .36)) * g.uniform(.6, 1.1)))
    for bx, by, bh in ((2.15, 2.5, 1.5), (3.55, 1.6, 1.15), (-1.95, 3.1, 1.3), (-3.6, 1.9, .95), (.6, 5.0, .7)): z_, _, _ = hill(np.array([[bx]]), np.array([[by]])); o.append(wildbanana(st, g, (bx, by, float(z_[0, 0])), bh * st.pick(1, .8, 1)))
    # water: sheets on the smoothed face a few cm apart; what sticks out of the rock divides them
    Pw = P.copy()
    for _ in range(L3(st, 7, 3, 1)): Pw[1:-1] = (Pw[:-2] + 2 * Pw[1:-1] + Pw[2:]) / 4
    for _ in range(L3(st, 5, 2, 1)): Pw[:, 1:-1] = (Pw[:, :-2] + 2 * Pw[:, 1:-1] + Pw[:, 2:]) / 4
    N = np.array([0, -.74, .67]); cl_ = np.linspace(0, 1, 5); LT = sl[-1]; gw = rng(seed + 9); side = (1., 0, 0); hillmask = w.ravel()
    def line(X_, W_, off, d0, d1, n, ph, lift=.05):
        """line of the water on the smoothed face between two depths d (0 = lip, 1 = foot); where the rock steps back it falls clear of it"""
        d = np.linspace(d0, d1, n); w = np.interp(d, cl_, W_); xx = np.interp(d, cl_, X_) + off * w + .035 * np.sin(d * 37 + ph); fi = np.clip((xx + HX) / (2 * HX) * (nx - 1), 0, nx - 1.001); i0 = fi.astype(int); f = (fi - i0)[:, None]; sj = np.clip(1 - d, 0, 1) * (ns - 1); j0 = np.minimum(sj.astype(int), ns - 2); h = (sj - j0)[:, None]; V = (Pw[i0, j0] * (1 - f) + Pw[i0 + 1, j0] * f) * (1 - h) + (Pw[i0, j0 + 1] * (1 - f) + Pw[i0 + 1, j0 + 1] * f) * h; V[:, 1] = np.minimum.accumulate(V[:, 1]); V = V + N * lift; V[:, 2] = np.maximum(V[:, 2], .06); return V, w
    # soft white water (cm/foam.py): strands that run from the lip to the pool, fan out as the rock gets broader and bend over every step; laid in lengths of about two metres that begin at different heights,
    # so that no step shows as a shelf; wet black rock and boulders between them; small puffs of spray where a strand breaks on a tread
    main = [(ST[0], 5, .24), (ST[2], 2, .52), (ST[3], 1, .85), (ST[4], 2, .50)] if not H_ else [(ST[0], 2, .30), (ST[1], 1, .8)]; land = []
    for si, ((X_, W_, _, _), K_, wd_) in enumerate(main):
        K_ = max(1, K_ - (st.lod == 2) * (K_ // 2))
        for k in range(K_):
            off = ((k + .5 + gw.uniform(-.16, .16)) / K_ - .5) * (1 if K_ > 1 else 0); d0 = 0. if k < 2 else gw.uniform(.0, .12); q0 = gw.uniform(.17, .27); ww0 = wd_ * gw.uniform(.78, 1.18) * (1.7 if st.lod == 2 and K_ > 1 else 1)
            while d0 < .97:
                d1 = min(d0 + q0, 1.); d1 = 1. if d1 > .90 else d1; V, wt_ = line(X_, W_, off, d0, d1, 30, k * 2.1 + si, 0.); Vs = V.copy()
                for _ in range(4): Vs[1:-1] = (Vs[:-2] + 2 * Vs[1:-1] + Vs[2:]) / 4
                Vs = Vs + N * (np.maximum(((V - Vs) * N).sum(1), 0) + .055)[:, None]; pw = wt_ * ww0 * (1 + .16 * np.sin(np.linspace(0, 5, 30) + k * 1.7 + si + d0 * 9)); o.append(WF.fall(st, Vs, pw[::6], side, seed + si * 97 + k * 13 + int(d0 * 50), st.pick(gw.uniform(.62, 1.), gw.uniform(.40, .62), 1), (0, -1., .5)))
                if d1 >= 1.: land.append((Vs[-1], float(pw[-1]))); break
                if st.lod < 2 and gw.random() < .7: o.append(puff(st, Vs[-3] + N * .04, .10 + .30 * float(pw[-1]), st.pick(.20, .10, 1) * gw.uniform(.7, 1.3), seed + si * 31 + k + int(d1 * 60), L3(st, 3, 2, 1)))
                d0 = d1 - q0 * gw.uniform(.25, .42); q0 = gw.uniform(.17, .29)
    # where the water strikes the pool: spray along the foot, then foam patches that drift away, smaller and rarer towards the outlet; brown water between them
    def inpool(x_, y_, k=.90): b_ = 2.9 if y_ > -3.25 else 2.05; r_ = math.hypot((x_ - .05) / 4.15, (y_ + 3.25) / b_); return (x_, y_) if r_ < k else (.05 + (x_ - .05) * k / r_, -3.25 + (y_ + 3.25) * k / r_)
    for k, (c, w) in enumerate(land): x_, y_ = inpool(c[0], min(c[1] - .10, -1.0)); o.append(WF.splash(st, (x_, y_, .055), .26 + .42 * w, st.pick(.30, .16, 1) * (.7 + .5 * w) * gw.uniform(.8, 1.3), seed + 400 + k))
    m = int(st.pick(26, 8, 1) * L3(st, 1, .5, .25))
    for k in range(m):
        c, w = land[int(gw.integers(len(land)))]; q = gw.random() ** 1.7; dist = .20 + 2.7 * q; x_, y_ = inpool(c[0] + gw.normal(0, .25 + .7 * q), -1.35 - dist * gw.uniform(.6, 1.)); r_ = (.92 - .62 * q) * gw.uniform(.7, 1.2) * st.pick(1, .7, 1); o.append(WF.drift(st, (x_, y_, .053 + .0011 * k), r_ * gw.uniform(1., 1.6), r_ * gw.uniform(.55, .9), gw.uniform(-35, 35), seed + k, bool(k % 2)))
    # log in the stream, grass, leaves and small plants of the shore
    a_ = on(1.12, .46) + [0, -.12, .34]; b_ = np.array([2.35, -2.55, .02]); t_ = np.linspace(0, 1, 5)[:, None]; Lg = a_ + (b_ - a_) * t_ + np.array([.08, 0, .14]) * np.sin(np.pi * t_); Lg = catmull(Lg, 4); o.append(ptube(Lg + wander(g, len(Lg), .03), np.linspace(.10, .18, len(Lg)) * (1 + .10 * np.sin(np.arange(len(Lg)) * 1.9)), L3(st, 12, 8, 5), 'bark', np.array((.36, .31, .27)) * st.pick(1, .6, 1), cap=True))
    n = int(st.pick(620, 260, 1) * L3(st, 1, .35, .08)); t = g.uniform(math.pi * .92, math.pi * 2.08, n); k_ = g.uniform(1.10, 1.46, n); cl = np.sin(t * 7 + 1) + np.sin(t * 17); q = cl > -.5; p = np.stack([.05 + np.cos(t) * 4.15 * k_, -3.25 + np.sin(t) * 2.05 * k_, np.interp(k_, kk, zz) - .02], 1)[q]; o.append(grassblades(st, g, p, .30 * g.uniform(.3, 1.2, len(p)), .010 * L3(st, 1, 1.9, 3.4), .5, .5, 3, .15))
    if st.lod < 2:
        m = L3(st, 130, 40, 0); t = g.uniform(math.pi * .95, math.pi * 2.05, m); k_ = g.uniform(1.04, 1.46, m); a = g.uniform(0, 6.28, m); p = np.stack([.05 + np.cos(t) * 4.15 * k_, -3.25 + np.sin(t) * 2.05 * k_, np.interp(k_, kk, zz) + .045], 1); o.append(many(st, ['dead2', 'dead3', 'teak_8', 'teakE'], p, np.stack([np.cos(a), np.sin(a), a * 0 + .1], 1), UP + g.normal(0, .25, (m, 3)), g.uniform(.10, .26, m), np.ones((m, 3)) * g.uniform(.5, .95, (m, 1)), g, -.1, -.1, tap=(1, 1, 1), res=(2, 2), dark=1.)); m = L3(st, 16, 8, 0); t = g.uniform(math.pi, 2 * math.pi, m); p = np.stack([.05 + np.cos(t) * 4.15 * 1.18, -3.25 + np.sin(t) * 2.05 * 1.18, t * 0 + .10], 1); o.append(ferns(st, p, nz(UP + g.normal(0, .2, (m, 3))), g.uniform(.18, .42, m), g, 7))
    if H_: i = np.flatnonzero((hillmask > .3) & (hillmask < .98) & (Z.ravel() > 1.5)); m = L3(st, 60, 30, 10); j = g.choice(i, m); o += [cards(st, 'beard', e.v[j] + UP * .25 + np.array([0, -.15, 0]), np.tile(-UP, (m, 1)) + g.normal(0, .1, (m, 3)), g.normal(0, 1, (m, 3)) * [1, .4, .1], g.uniform(.4, .9, m), np.ones(3) * g.uniform(.7, 1.05, (m, 1)), g, .05, .05, tap=(1, 1, 1), res=(2, 2), dark=1.), cards(st, 'dead1', r.v[g.choice(len(r.v), 150)] + UP * .03 + N * .02, nz(g.normal(0, 1, (150, 3)) * [1, 1, .3]), N + g.normal(0, .2, (150, 3)), .16, np.ones(3) * .85, g, -.1, -.2, tap=(1, 1, 1), res=(2, 2))]
    return join([q for q in o if q is not None and len(q.v)]).mv(0, -.6, 0)
# ------------------------------------------------------------------ palms, tree fern, frangipani
from . import a_nature as A_
from .a_nature import palmtrunk, arcpath, pinnate, pframe, fan as palmfan, leafribs, sheetleaf, flower5, pebble, wettint, stone, chunk, stonetint, topmoss, footgrass, surfcards
def greyish(p, st, tint=(.66, .74, .92)):
    """dead fronds hang for years: weathered grey-brown, not orange"""
    k = p.m == mid('strapdry'); i = np.unique(p.f[k]); i = i[i >= 0]; c = p.c.copy(); c[i] = c[i] * tint; p.c = c; return p
"""sugar palm (tal tanot), photograph from a hill near Chiang Mai: round head of stiff fan leaves on a straight dark trunk; two or three withered fans hang below it, grey-brown"""
def talfan(st, g, R, n, span=312, split=.50, cup=.16, close=0., tint=(1, 1, 1), cell='strap', droop=.05, lose=0.):
    """one fan of the sugar palm: stiff, almost a full round, n narrow ribs grown together for half their length and free to the needle point; hub at the origin, middle along +y, upper
    side +z. close 0 = open, 1 = shut like an umbrella (dead fans). Far level: every rib is one kite, so the ragged round outline stays without any alpha"""
    n = L3(st, n, int(n * .55), 25); da = math.radians(span) / n; a = (np.arange(n) + .5 - n / 2) * da + g.normal(0, .10 * da, n); far = st.lod == 2; keep = g.random(n) >= lose; a = a[keep]; n = len(a); q = np.abs(a) / math.pi
    th = close * g.uniform(.10, .52, n)
    def dirs(b): f = np.stack([np.sin(b), np.cos(b), b * 0 + cup * (np.abs(b) / 2.6) ** 2], 1); c = np.stack([np.sin(b) * np.sin(th), np.cos(th), np.cos(b) * np.sin(th)], 1); return nz(f * (1 - close) + c * close)
    dm, dl, dr = dirs(a), dirs(a - da / 2), dirs(a + da / 2); l = R * (1 - .20 * q ** 2) * g.uniform(.90, 1.04, n); up = nz(np.cross(dl, dr) * -1. + 1e-9); up = np.where((up[:, 2:] < 0) & (close < .5), -up, up); sp = split * R * g.uniform(.90, 1.08, n); dp = droop * R * g.uniform(.2, 2.2, n) + close * .05; bend = g.normal(0, .035 + .05 * close, n); sh, x0, y0, w, h = CELL[cell]; y0 = 1 - y0 - h; fo = .22 * (1 - .4 * close)
    rad = [.03 * R, sp, l] if st.lod else [.03 * R, .55 * sp, sp, sp + (l - sp) * .52, l]; wd = [1., 1., 0.] if st.lod else [1., 1., 1., .60, 0.]; V, U = [], []
    for r, k in zip(rad, wd):
        r = np.broadcast_to(r, (n,)); f = np.clip((r - sp) / np.maximum(l - sp, 1e-6), 0, 1); hw = np.minimum(r, sp) * da / 2 * k; sd = nz(dr - dl + 1e-9); c = dm * r[:, None] + sd * (bend * R * f ** 1.5)[:, None] - UP * (dp * f ** 1.6)[:, None]; e = up * (hw * fo * 2)[:, None]
        L_, R_ = (dl * r[:, None], dr * r[:, None]) if k == 1. else (c - sd * hw[:, None], c + sd * hw[:, None]); V.append(np.stack([L_, c + e, R_], 1)); U.append(np.stack([np.stack([np.full(n, x0 + w * b), y0 + h * (.04 + .93 * r / R / 1.05)], 1) for b in (.05, .5, .95)], 1))
    V, U = np.stack(V, 1), np.stack(U, 1); m = len(rad); b = np.arange(n)[:, None] * (3 * m)
    if far: idx = np.array([[0 * 3 + 1, 1 * 3 + 0, 2 * 3 + 1, -1], [0 * 3 + 1, 2 * 3 + 1, 1 * 3 + 2, -1]])
    else: idx = np.array([[i * 3 + j, (i + 1) * 3 + j, (i + 1) * 3 + j + 1, i * 3 + j + 1] for i in range(m - 2) for j in (0, 1)] + [[(m - 2) * 3 + j, (m - 1) * 3 + 1, (m - 2) * 3 + j + 1, -1] for j in (0, 1)])
    F_ = np.where(idx[None] < 0, -1, idx[None] + b[..., None]).reshape(-1, 4); uv = U.reshape(n, -1, 2)[:, np.where(idx < 0, idx[:, [2]], idx)].reshape(-1, 4, 2); c = np.asarray(tint, float) * (g.uniform(.84, 1.08, (n, 1, 1, 1)) * np.interp(np.linspace(0, 1, m), [0, .5, 1], [.62, .92, 1.04])[None, :, None, None] * np.array([.90, 1.06, .90])[None, None, :, None]) * np.ones(3)
    p = Part(V.reshape(-1, 3), F_, uv, mid(sh), c.reshape(-1, 3).copy()); return p if close > .5 or normals(p)[:, 2].sum() > 0 else p.flip()
@asset('SugarPalm', GR, 'ต้นตาลโตนด')
def sugarpalm(st):
    if st.k == 'S': return A_.sugarpalm(st)
    g = rng(151); H = 12.9; z = np.array([-.50, -.12, .05, .30, .9, 2.4, 5.2, 8.6, 10.6, 12.2, H]); t = np.clip(z / H, 0, 1); P = np.stack([st.pick(.10, .34, 1) * np.sin(t * 2.2), st.pick(.12, .1, 1) * t, z], 1); r = np.array([.56, .50, .44, .365, .30, .262, .238, .262, .275, .235, .215]); o = [palmtrunk(st, P, r, st.pick((.235, .225, .225), (.30, .30, .29), 1), .10, 22)]; top = P[-1]; N = st.pick(29, 22, 1); nd = st.pick(9, 24, 1)
    if st.lod == 0:                                                            # the rings: a dark groove and a pale lip every 12 to 20 cm
        c = [.35]
        while c[-1] < H - .8: c.append(c[-1] + g.uniform(.11, .20))
        c = np.array(c); C = np.stack([np.interp(c, z, P[:, j]) for j in (0, 1)] + [c], 1); rr = catmull(np.c_[P, r], 8); rr = np.interp(c, rr[:, 2], rr[:, 3]); o += [ptube(np.array([q + UP * a for a in (-.022, -.004, .012)]), b * np.array([1.0, 1.045, 1.0]), 16, 'barkpalm', np.array([[.09, .085, .085], [.33, .325, .32], [.20, .195, .19]]) * st.pick(1, 1.1, 1)) for q, b in zip(C, rr)]
    a = 2 * np.pi * np.arange(L3(st, 54, 18, 0)) / max(L3(st, 54, 18, 0), 1); o += [ptube(np.array([[P[1, 0] + math.cos(x) * e, P[1, 1] + math.sin(x) * e, y] for e, y in ((.37, u), (.50, u * .45), (.66 + v, -.04), (.80 + v, -.42))]), np.array([.026, .022, .018, .012]) * L3(st, 1, 1.6, 1), 4, 'barkpalm', np.array((.20, .19, .185))) for x, u, v in zip(a + g.normal(0, .04, len(a)), g.uniform(.10, .34, len(a)), g.uniform(-.06, .10, len(a)))]      # cone of thin roots, runs below the ground
    a0 = 0.
    for i in range(N + nd):
        dead = i >= N; q = (i + .5) / N if not dead else 1.; a0 += 2.39996 + g.normal(0, .10); L = g.uniform(1.02, 1.20) * st.pick(1, .76, 1)
        if dead: j = (i - N + .5) / nd; e0, bd = (g.uniform(-.15, .10) - .35 * j, g.uniform(1.0, 1.35)) if st.k == 'N' else (g.uniform(-.75, -.25) - .45 * j, g.uniform(.45, .85)); foot = top + [math.cos(a0) * .19, math.sin(a0) * .19, -.42 - st.pick(.50, .95, 1) * j]; L *= g.uniform(.72, .98)
        else: e0 = math.asin(1 - st.pick(1.66, 1.38, 1) * q ** .92) + g.normal(0, .06); e0 = min(e0, 1.48); bd = st.pick(.10, .34, 1) + .20 * q; foot = top + [math.cos(a0) * .13, math.sin(a0) * .13, .20 - .60 * q]
        p = arcpath(foot, a0, e0, bd, L, L3(st, 6, 4, 3)); d = nz(p[-1] - p[-2]); sh = 'strapdry' if dead else 'strap'; c = np.array(st.pick((.30, .42, .74), (1.00, .95, 1.00), 1)) * g.uniform(.66, 1.12) if dead else np.asarray(st.pick(lerp((.86, .76, .66), (.46, .48, .54), min(q * 1.1, 1)), lerp((.40, .68, .56), (.30, .50, .44), q) * (g.uniform(.84, 1.08) if st.k == 'H' else 1), 1)) * g.uniform(.90, 1.06)
        o.append(cellube(p, np.interp(np.linspace(0, 1, len(p)), [0, .15, .4, 1], [.075, .046, .034, .026]), L3(st, 7, 4, 3), sh, 1, c * (np.array((1.10, 1.02, .80)) if not dead else .9)))
        if not dead: f = talfan(st, g, g.uniform(1.02, 1.17) * st.pick(1, .80, 1), int(g.integers(54, 67)), g.uniform(296, 330), g.uniform(.46, .54), g.uniform(.10, .42), 0., c, sh, st.pick(.045, .16, 1), st.pick(0, .16, 1)); roll = (-1.) ** i * g.uniform(.25, 1.35)
        else: f = talfan(st, g, g.uniform(.95, 1.12), 44, 300, .52, .2, g.uniform(.70, .96), c, sh, .10, .10); roll = g.uniform(-.5, .5)
        u = np.array([-math.sin(a0), math.cos(a0), 0]); nn = nz(np.cross(u, d)); nn = nn if nn[2] > 0 else -nn; nn = np.array([math.cos(a0), math.sin(a0), .2]) if dead else nn; nn = ortho(nn, d); nn = nn * math.cos(roll) + np.cross(d, nn) * math.sin(roll); o.append(place(f, p[-1:] - d * .03, d[None], nn[None], [1.]))
    if st.lod < 2:                                                             # fruit: black-brown, as big as a fist, close together on short thick stalks between the lowest leaf stalks
        v_, f_ = ico(L3(st, 1, 0, 0)); nut = boxuv(Part(v_ * [.072, .072, .068], f_, m=mid('plastic')))
        for s in range(st.pick(5, 3, 1)):
            a1 = 1.25 * s + .5; b = arcpath(top + [math.cos(a1) * .16, math.sin(a1) * .16, -.22], a1, .15, 1.3, .92, 6); k = st.pick(9, 6, 1); u = np.linspace(.42, 1, k); w_ = np.arange(k) * 2.39996; q = np.stack([np.interp(u * 5, np.arange(6), b[:, j]) for j in range(3)], 1) + np.stack([np.cos(w_), np.sin(w_), .5 * np.sin(w_ * 1.7)], 1) * .070; o += [cellube(b, .024, 5, 'strapdry', 1, (.5, .55, .6)), arr(nut, rots('x', g.uniform(0, 180, k)), q, g.uniform(.85, 1.12, (k, 1)), np.array(st.pick((.085, .055, .050), (.05, .045, .04), 1))[None] * g.uniform(.7, 1.5, (k, 1)))]
        n = L3(st, 60, 20, 0); a = np.arange(n) * 2.39996; zz = np.linspace(-1.15, .10, n); b = np.stack([np.interp(H + zz, z, P[:, 0]) + np.cos(a) * .20, np.interp(H + zz, z, P[:, 1]) + np.sin(a) * .20, H + zz], 1); sp_ = lathe([(.062, 0), (.042, .15), (.032, .28), (.005, .31)], 5, 'barkpalm', cap=False).sc(1, .5, 1); o.append(arr(sp_, rots('z', np.degrees(a) + 90) @ rots('x', np.full(n, 26.)), b, g.uniform(.7, 1.2, (n, 1)), np.array(st.pick((.40, .35, .30), (.40, .37, .33), 1))[None] * g.uniform(.6, 1.1, (n, 1))))      # feet of the old stalks
    return join(o)
"""areca palm (mak), photograph of a palm at a rice field: the head is almost as long as the bare stem; eight to ten fronds that go up steeply and arch over; broad ribbed leaflets, held up in
a V and drooping at the tips; below them a smooth green shaft, 1 m long, thicker than the stem; stem as thick as a fist and a half, pale grey, a ring every 15 to 20 cm; nuts under the shaft."""
@asset('ArecaPalm', GR, 'ต้นหมาก')
def areca(st):
    if st.k == 'S': return A_.areca(st)
    g = rng(161); H = 7.3; t = np.linspace(0, 1, 9); P = np.stack([st.pick(.14, .45, 1) * np.sin(t * 2.6 + .2), st.pick(.10, .2, 1) * t ** 2, H * t - .1], 1); P[:, 0] -= P[0, 0]; r = np.interp(t, [0, .02, .07, 1], [.135, .108, .088, .070]); o = [palmtrunk(st, P, r, st.pick((1.12, 1.14, 1.10), (.80, .82, .78), 1), .17, 14)]; top = P[-1]
    if st.lod == 0:                                                            # dark leaf scars
        z = np.arange(.25, H - .1, .175); c = np.stack([np.interp(z, P[:, 2], P[:, j]) for j in (0, 1)] + [z], 1); rr = np.interp(z, P[:, 2], r) * 1.035; o += [ptube(np.array([q - [0, 0, .009], q + [0, 0, .009]]), [b, b * .985], 14, 'barkpalm', np.array((.55, .54, .48))) for q, b in zip(c, rr)]
    cs = np.stack([top + [0, 0, z] for z in (-.03, .10, .40, .80, 1.05, 1.18)]); o.append(cellube(cs, np.array([.070, .108, .104, .080, .056, .034]), st.n(14, 6), 'strap', 2, st.pick((.90, 1.06, .74), (.7, .7, .6), 1))); NF = st.pick(10, 7, 1); a0 = 0; Lv, Ld = [], []
    for i in range(NF):
        q = i / (NF - 1); a0 += 2.39996 + g.normal(0, .12); dead = i >= NF - st.pick(1, 4, 1); p = arcpath(cs[-1] + [0, 0, -.10 - .22 * q], a0, st.pick(1.50 - .72 * q, 1.2 - 1.4 * q, 1) - .75 * dead, st.pick(1.55, 1.3, 1) + .35 * dead, st.pick(2.75, 2.4, 1) * g.uniform(.90, 1.06) * (.72 if i == 0 else 1), 12, 1.55, g.normal(0, .14)); c = st.pick(lerp((.66, .78, .62), (1.02, 1.02, .78), 1 - q), (.85, .85, .8), 1); c = np.array((.52, .64, .90)) if dead else c; sh = 'strapdry' if dead else 'strap'
        o.append(cellube(p, np.interp(np.linspace(0, 1, 12), [0, .2, 1], [.032, .019, .004]), st.n(6, 4), sh, 1, np.asarray(c) * (1, 1, .85))); (Ld if dead else Lv).append(pinnate(st, p, st.pick(38, 28, 1) * L3(st, 1, .42, .2), st.pick(.80, .70, 1), st.pick(.070, .056, 1) * L3(st, 1, 1.7, 2.8), g, .13, (60, 14), .72 * (1 - .7 * dead), st.pick(.46, .9, 1), tint=c, seg=L3(st, 4, 3, 2), miss=st.pick(0, .2, 0), jag=.40))
    for l, c in ((Lv, 'strap'), (Ld, 'strapdry')):
        if l: o.append(leafribs(l, c, .22 if st.lod == 0 else 0))
    if st.lod < 2:                                                            # nuts under the shaft
        v_, f_ = ico(0); nut = boxuv(Part(v_ * [.021, .021, .027] + [0, 0, .026], f_, m=mid('plastic')))
        for s in range(st.pick(3, 2, 1)):
            a1 = 2.1 * s + .4; b = arcpath(top + [math.cos(a1) * .06, math.sin(a1) * .06, -.03], a1, .5, 2.3, .55, 7); n = L3(st, st.pick(46, 18, 1), 18, 0); u = g.uniform(.35, 1, n); q = np.stack([np.interp(u * 6, np.arange(7), b[:, j]) for j in range(3)], 1) + g.normal(0, .045, (n, 3)); o += [cellube(b, .012, 5, 'strap', 1, (.9, .9, .5)), arr(nut, rots('x', g.uniform(0, 180, n)), q, g.uniform(.85, 1.2, (n, 1)), np.array(st.pick((.78, .36, .06), (.28, .13, .06), 1) if s else st.pick((.24, .36, .10), (.2, .15, .08), 1))[None] * g.uniform(.75, 1.1, (n, 1)))]
    a = 2 * np.pi * np.arange(L3(st, 30, 12, 0)) / 30 * L3(st, 1, 30 / 12, 1); o += [ptube(np.array([[math.cos(x) * e, math.sin(x) * e, y] for e, y in ((.10, u), (.150, u * .45), (.21 + v, -.03), (.28 + v, -.34))]), np.array([.011, .010, .008, .006]) * L3(st, 1, 1.7, 1), 4, 'barkpalm', np.array((.62, .56, .48)) * st.pick(1, .8, 1)) for x, u, v in zip(a + g.normal(0, .07, len(a)), g.uniform(.05, .17, len(a)), g.uniform(-.03, .05, len(a)))]      # short prop roots
    return sunk(join(o), ('barkpalm',), .42, .45)
"""tree fern, photographs from the hill forest (Australia; none found from Doi Inthanon): one flat umbrella, all fronds leave the top like spokes, rise a little and hang at the tips; every
frond 2 m long, twice to three times divided, so fine that the sky shines through; rolled young tips in the middle; trunk nearly black, a coat of fibres and cut stalks, thicker at the foot."""
@asset('TreeFern', GR, 'ต้นเฟิร์นยักษ์ ดอยอินทนนท์')
def treefern(st):
    if st.k == 'S': return A_.treefern(st)
    g = rng(191); H = 3.55; t = np.linspace(0, 1, 9); P = np.stack([st.pick(.10, .25, 1) * np.sin(t * 2.4), .08 * t, H * t - .1], 1); r = np.interp(t, [0, .06, .3, .8, 1], [.24, .17, .115, .105, .135]); Q = catmull(P, 5); o = [ptube(Q, np.interp(np.linspace(0, 1, len(Q)), t, r) * (1 + .05 * np.sin(np.arange(len(Q)) * 2.1)), st.n(16, 6), 'bark').tint(st.pick((.24, .21, .19), (.32, .30, .28), 1))]; top = P[-1]
    n = int(st.pick(520, 460, 1) * L3(st, 1, .22, .06)); a = g.uniform(0, 6.28, n); z = H * g.uniform(.05, 1.0, n); c = np.stack([np.interp(z, P[:, 2], P[:, j]) for j in (0, 1)], 1); q = np.interp(z, P[:, 2], r) * .93; ou = np.stack([np.cos(a), np.sin(a), a * 0], 1); o.append(cards(st, 'rootlets', np.c_[c + ou[:, :2] * q[:, None], z], nz(ou * .30 - UP + g.normal(0, .16, (n, 3))), ou, g.uniform(.14, .46, n), np.array(st.pick((.19, .18, .18), (.26, .26, .26), 1)) * g.uniform(.5, 1.25, (n, 1)), g, .1, .2, tap=(1, 1, .7), res=(2, 2), dark=.75))        # fibres
    m = L3(st, 90, 26, 0); a = np.arange(m) * 2.39996; z = np.linspace(H * .42, H - .04, m) if m else a; c = np.stack([np.interp(z, P[:, 2], P[:, j]) for j in (0, 1)], 1); q = np.interp(z, P[:, 2], r) * .9
    if m: stub = lathe([(.017, 0), (.013, .06), (.011, .12), (.010, .15)], 5, 'bark', cap=True); o.append(arr(stub, rots('z', np.degrees(a) + 90) @ rots('x', np.full(m, 28.)), np.stack([c[:, 0] + np.cos(a) * q, c[:, 1] + np.sin(a) * q, z], 1), g.uniform(.7, 1.3, (m, 1)), np.array(st.pick((.34, .26, .19), (.40, .36, .30), 1))[None] * g.uniform(.6, 1.1, (m, 1))))
    N = st.pick(27, 19, 1); nd = st.pick(6, 8, 1); cl = TN.names('tfp')
    for i in range(N):                                                         # age 0 = youngest, short and steep, light green; old ones long, low and dull, the oldest brown and hanging along the trunk
        dead = i >= N - nd; age = (i + .5) / (N - nd); half = not dead and st.k == 'N' and age > .82 and i % 2 == 0; a0 = i * 2.39996 + g.normal(0, .24); L = st.pick(2.35, 2.05, 1) * (np.interp(age, [0, .15, .45, 1], [.52, .84, 1.06, .96]) * g.uniform(.76, 1.10) if not dead else g.uniform(.50, .84)); e0 = np.interp(age, [0, .3, 1], st.pick((1.34, 1.06, .44), (1.0, .66, .30), 1)) + g.normal(0, .13) if not dead else g.uniform(-1.36, -.86); bd = np.interp(age, [0, 1], st.pick((1.10, 1.95), (1.05, 1.6), 1)) + g.normal(0, .26) if not dead else g.uniform(.05, .32); lay = age
        p = arcpath(top + [math.cos(a0) * .07, math.sin(a0) * .07, .03 - .09 * min(age, 1.2)], a0, e0, bd, L, 12, st.pick(1.15, 1.35, 1) * g.uniform(.85, 1.35), g.normal(0, .20)); c = np.asarray(st.pick(lerp((1.02, 1.05, .80), (.62, .72, .58), np.clip(age * .85 + g.normal(0, .12), 0, 1)), (.85, .82, .75), 1), float) * ((1.35, .98, .62) if half else (1, 1, 1))
        c = np.array(st.pick((1.10, .50, .46), (.62, .46, .38), 1)) * g.uniform(.75, 1.05) if dead else c
        if st.k == 'H' and not dead and i % 5 != 3: c = lerp((.52, 1.22, .62), (.40, .88, .48), age) * g.uniform(.85, 1.1)      # the leaf picture is withered: the tint brings the living dark green back; one frond in five stays brown
        o.append(cellube(p, np.linspace(.019, .003, 12), st.n(5, 3), 'strapdry', 1, st.pick((.40, .33, .22), (.45, .40, .34), 1))); k = L3(st, st.pick(27, 21, 1), 13, 7); u = np.tile(np.linspace(.10, .99, k), 2); sg = np.repeat([-1., 1.], k); T, X, Y = pframe(p); x = u * 11; b, T, X, Y = [np.stack([np.interp(x, np.arange(12), v[:, j]) for j in range(3)], 1) for v in (p, T, X, Y)]
        l = L * .275 * np.interp(u, [.1, .3, .5, .8, 1], [.50, .92, 1., .60, .12]) * g.uniform(.9, 1.08, 2 * k) + .02; ph = np.radians(80 - 30 * u ** 2); d = T * np.cos(ph)[:, None] + X * (sg * np.sin(ph))[:, None] + Y * .06; tt = c * (g.uniform(.82, 1.08, 2 * k) * (.84 + .16 * u))[:, None]; ce = g.integers(0, len(cl), 2 * k)
        for j, n_ in enumerate(cl): h = ce == j; o.append(cards(st, n_, b[h], d[h], Y[h], l[h], tt[h], g, .26 + .5 * dead, .06, L3(st, 1.0, 1.8, 2.9), (1, 1, 1), L3(st, (2, 4), (2, 3), (2, 2)), .86))
    for i in range(L3(st, st.pick(6, 3, 1), 3, 0)):                           # rolled young fronds
        b = 1.05 * i + .5; th = np.linspace(0, 1, 26); R = g.uniform(.055, .085); s0 = g.uniform(.22, .62); q = np.concatenate([np.stack([.02 * np.sin(np.linspace(0, 2, 6)), np.linspace(0, s0, 6)], 1), np.stack([R - R * (1 - .85 * th) * np.cos(th * 11) + .02, s0 + R * (1 - .85 * th) * np.sin(th * 11)], 1)[1:]]); pt = np.stack([math.cos(b) * (.05 + q[:, 0]), math.sin(b) * (.05 + q[:, 0]), q[:, 1]], 1) + top; o.append(cellube(pt, np.linspace(.017, .006, len(q)), 6, 'strapdry', 1, st.pick((.52, .46, .26), (.5, .42, .34), 1)))
    a = 2 * np.pi * np.arange(L3(st, 40, 14, 0)) / 40 * L3(st, 1, 40 / 14, 1); o += [ptube(np.array([[math.cos(x) * e, math.sin(x) * e, y] for e, y in ((.17, u), (.25, u * .45), (.35 + v, -.05), (.44 + v, -.36))]), np.array([.017, .015, .012, .008]) * L3(st, 1, 1.7, 1), 4, 'bark', np.array(st.pick((.20, .175, .16), (.28, .26, .25), 1))) for x, u, v in zip(a + g.normal(0, .06, len(a)), g.uniform(.12, .40, len(a)), g.uniform(-.04, .08, len(a)))]      # wiry black roots at the foot
    return sunk(join(o), ('bark',), .42, .55)
"""frangipani in a temple yard: old, broad, forked again and again into thick grey fingers; every finger ends in a rosette of long leaves with a head of white and yellow flowers"""
@asset('Frangipani', GR, 'ต้นลีลาวดี (ลั่นทม)')
def frangipani(st):
    if st.k == 'S': return A_.frangipani(st)
    g = rng(131); T = Tree(st, 131); T.R = []; T.ends = []; sp = spine(st, 1.0, 4, (.12, .05), st.pick(.03, .06, .12), .5); T.path(sp); T.R += [.155] * 4
    for j in range(4): a = 2 * np.pi * (j + g.uniform(-.15, .15)) / 4; A_.forks(T, g, sp[-1], nz(np.array([math.cos(a) * .85, math.sin(a) * .85, .62])), .090, .84, 4, 3, st)
    if st.k == 'N': rr = np.hypot(T.P[:, 0], T.P[:, 1]); T.P[:, 2] += (.42 - .80 * (rr / rr.max()) ** 2) * sstep(1.3, T.P[:, 2].max(), T.P[:, 2])                      # the crown is a dome: middle higher, rim lower
    T.r = np.array(T.R); mk_ = np.zeros(len(T.P), bool); mk_[T.ends] = True; bs = st.pick((.95, .92, .86), (.95, .95, .95), 1); T.mk = mk_
    if st.k == 'H': T.cut(breaks(T, g, 3, .03, .06, 1.4))
    v = .042 * L3(st, 1, 1.9, 3.0); rm = max(.030, v * .8); w = T.wood(rm, v, 'barkfig', .7, rootrun(g, .16, 7, 2.6, .22, .36), barktint(st, 131, st.pick(.3, .7, 1), .6, bs), .010) + T.tubes('barkfig', 0, rm, tipf=.9); o = [w]; leaf = np.ones(len(T.P), bool); leaf[T.par[T.par >= 0]] = False; leaf[T.broken] = False; E = np.flatnonzero(leaf); D = T.dirs()[E]; P_ = T.P[E]
    o.append(boxuv(join([Part(p + v_ * T.r[E].mean() * .95, f_, m=mid('barkfig')) for p in P_ for v_, f_ in [ico(L3(st, 1, 0, 0))]])).tint(bs)); k = L3(st, st.pick(18, 13, 1), st.pick(9, 7, 1), st.pick(5, 4, 1)); L, W = st.pick((.34, .085), (.32, .080), 1); q = bendy(sheetleaf('frangi', 1., W / L * 1.05 * L3(st, 1, 1.4, 1.9), 3, L3(st, 3, 3, 2), lambda a, b: .10 * a ** 2 * b * (1 - b) * 2 + .02 * b), .75); ps, ds, ns, ss, ts = [], [], [], [], []
    for p, d in zip(P_, D):
        F_ = frame(d); a = np.arange(k) * 2.39996 + g.uniform(0, 6); e = np.linspace(-.35, 1.05, k) + g.normal(0, .12, k) - st.pick(0, .30, 0); y = np.stack([np.cos(a) * np.cos(e), np.sin(a) * np.cos(e), np.sin(e)], 1) @ F_.T; z = np.stack([-np.cos(a) * np.sin(e), -np.sin(a) * np.sin(e), np.cos(e)], 1) @ F_.T; ps.append(p + y * .02); ds.append(y); ns.append(z + (0 if st.k != 'H' else g.normal(0, .2, z.shape))); ss.append(L * g.uniform(.65, 1.15, k)); ts.append(np.where((g.random(k) < st.pick(0, .13, 0))[:, None], (1., .86, .62), lerp(st.pick((.56, .64, .56), (.30, .78, .46), 1), st.pick((1.04, 1, .82), (.56, 1.30, .72), 1), np.clip((e + .3) / 1.4 + g.normal(0, .14, k), 0, 1))))      # H: the leaf picture is withered brown, the tint brings the dark green back; one leaf in eight stays brown
    if len(ps): o.append(place(q, np.concatenate(ps), np.concatenate(ds), np.concatenate(ns), np.concatenate(ss), np.concatenate(ts)))
    m = g.random(len(P_)) < st.pick(.74, .10, 1); n = L3(st, st.pick(8, 4, 1), 4, 3); fp, fd = [], []
    for p, d in zip(P_[m], D[m]): F_ = frame(d); a = g.uniform(0, 6.28, n); e = g.uniform(.25, 1.35, n); y = np.stack([np.cos(a) * np.cos(e), np.sin(a) * np.cos(e), np.sin(e)], 1) @ F_.T; fp.append(p + d * .07 + y * g.uniform(.10, .21, (n, 1))); fd.append(y)
    if len(fp) and st.lod < 2: fp, fd = np.concatenate(fp), np.concatenate(fd); fl = flower5(st, 'frangiF'); o.append(place(fl.mv(0, -.5, 0), fp, ortho(g.normal(0, 1, fd.shape), fd), fd, st.pick(.085, .075, 1) * g.uniform(.8, 1.15, len(fp)), np.ones(3) * g.uniform(.86, 1, (len(fp), 1))))
    if st.k == 'H': o += [*wild(st, T, w, 131, 200, 2.4, .035, 8, (.5, 1.4), .02, .10, 1.7, clear=.5, size=.34, gap=-.12, lift=(.02, .10)), fallen(st, g, 40, .4, 2.6, ['dead4', 'dead1'], .22)]
    elif st.lod == 0: a, r = g.uniform(0, 6.28, 26), g.uniform(.4, 2.4, 26); o.append(place(flower5(st, 'frangiF').mv(0, -.5, 0), np.stack([np.cos(a) * r, np.sin(a) * r, np.full(26, .02)], 1), g.normal(0, 1, (26, 3)) * [1, 1, .1], UP + g.normal(0, .2, (26, 3)), .085)); o.append(fallen(st, g, 22, .4, 2.4, ['frangi'], .26))
    return moor(st, T, o, 'barkfig', (.7, .7, .7)) if st.k == 'H' else join(o)
# ------------------------------------------------------------------ stones and hedge
def riverstone(st, seed, n, m, flat):
    """gneiss worn by the stream: broad, flat, with dull edges and two or three plane sides, none a ball"""
    g = rng(seed); v, f = ico(n); d = chunk((0, 0, 0), (.56 * g.uniform(.9, 1.15), .38 * g.uniform(.85, 1.2), .5 * flat), seed, 9, .085, rotm('y', g.uniform(-9, 9)), lo=.62, up=(g.normal(0, .15), g.normal(0, .15), 1)); t = np.full(len(v), .15)
    for _ in range(16): t = t - d(v * t[:, None]) * .9
    v = v * t[:, None]; v = v * (1 + .035 * vnoise(v, 3.2, seed, 2) + .012 * vnoise(v, 11., seed + 1, 2))[:, None]; return boxuv(Part(v, f, m=mid(m)))
@asset('StreamRocks', GR, 'หินในลำธาร ช่วง 3 เมตร')
def streamrocks(st):
    """3 m strip along x of wet river stones; water about 0.12 m deep looks right"""
    if st.k == 'S': return A_.streamrocks(st)
    g = rng(511); o = []; Q = [riverstone(st, 80 + i, L3(st, 3, 2, 1), 'wetrock' if i % 5 < 2 else 'rock', (.52, .40, .62, .46, .34)[i % 5]) for i in range(8)]; q1 = [riverstone(st, 90 + i, L3(st, 1, 0, 0), 'wetrock', .48) for i in range(4)]; big = st.pick([.74, .60, .50, .45, .42, .38, .34, .32, .30, .28, .27, .26, .24, .23, .22, .20, .19, .18], [.70, .56, .48, .42, .36, .34, .30, .27, .24, .22], 1); pts = []
    for z in big:
        for _ in range(300):
            x, y = g.uniform(-1.35, 1.35), g.uniform(-.60, .60)
            if all(math.hypot(x - a, y - b) > (z + c) * .46 for a, b, c in pts): break
        pts.append((x, y, z)); q = Q[len(pts) % 8].sc(z).rot('x', g.uniform(-14, 14)).rot('y', g.uniform(-10, 10)).rot('z', g.uniform(0, 360)).mv(x, y, z * g.uniform(.05, .15)); q.c = wettint(st, 511 + len(pts), g)(q.v, normals(q)); o.append(q)
    n = int(st.pick(190, 150, 1) * L3(st, 1, .5, .15))
    for i in range(4): m = n // 4; z = g.uniform(.04, .16, m); a = g.uniform(0, 360, m); R = np.stack([rotm('z', b) for b in a]); o.append(arr(q1[i], R, np.stack([g.uniform(-1.47, 1.47, m), g.uniform(-.78, .78, m), z * .12], 1), z[:, None] * np.ones((1, 3)), np.ones(3) * g.uniform(.5, 1.05, (m, 1)) * np.array(st.pick((1, .97, .92), (1, 1, 1), 1))))
    r = join(o); o = [r, topmoss(st, r, g, st.pick(60, 110, 1), (.02, .05), zmin=.12, seed=511)]
    if st.k == 'H': o += [fallen(st, g, 40, .1, .95, ['dead1', 'dead4'], .11, .10), cards(st, 'deadtwig', [(-.7, .2, .16), (.6, -.3, .14)], [(1, .3, .12), (-1, .6, .1)], UP, [.7, .55], (1, 1, 1), g)]
    return join(o)
@asset('RockCluster', GR, 'กลุ่มหิน')
def rockcluster(st):
    if st.k == 'S': return A_.rockcluster(st)
    g = rng(507); s = 507; k = .075; fs = [chunk((-.35, .25, .30), (.98, .78, .98), s, 13, k, rotm('z', 20), .72), chunk((.85, -.12, .24), (.70, .58, .48), s + 1, 12, k, rotm('z', -30) @ rotm('y', st.pick(8, 28, 1)), .72), chunk((-1.10, -.50, .12), (.52, .44, .32), s + 2, 11, k, None, .74), chunk((.20, -.86, .06), (.42, .34, .24), s + 3, 11, k, None, .76)]
    p = stone(st, fs, (-1.8, -1.4, -.24), (1.7, 1.2, 1.5), .054, s, amp=.024, fr=1.5, k=.02, strata=st.pick(2.4, 2.4, 0), cracks=.6); n = int(st.pick(38, 40, 1) * L3(st, 1, .5, .2)); o = [p, topmoss(st, p, g, st.pick(130, 170, 1), seed=s)]; Q = [riverstone(st, 60 + i, L3(st, 2, 1, 1), 'rock', .8) for i in range(4)]
    for i in range(n): a = g.uniform(0, 6.28); r = g.uniform(.95, 1.30); z = g.uniform(.06, .24); q = Q[i % 4].sc(z).rot('z', g.uniform(0, 360)).mv(math.cos(a) * 1.35 * r, math.sin(a) * .92 * r - .1, z * .10); q.c = stonetint(st, s + i, .3, base=np.ones(3) * g.uniform(.75, 1.1))(q.v, normals(q)); o.append(q)
    o += [footgrass(st, g, st.pick(200, 150, 1), 1.55, 1.05, .22), ferns(st, [(.28, .30, .02), (-.70, -.72, .02), (1.3, .35, .02)], UP, np.array([.52, .38, .42]), g, 9)]
    if st.k == 'H': o.append(fallen(st, g, 40, .9, 1.7, ['dead1', 'dead4', 'dead2'], .13))
    return join(o)
@asset('HedgeSegment', GR, 'รั้วต้นไม้ ช่วง 2 เมตร')
def hedge(st):
    """clipped garden hedge: flat top, straight sides, dark and closed, only the last shoots stand off by a finger; grey-green inside, thin stems at the foot"""
    if st.k == 'S': return A_.hedge(st)
    g = rng(353); L, D, H = 2.0, .62, 1.05; n = int(st.pick(2600, 620, 1) * L3(st, 1, .34, .11)); s = st.pick(.135, .19, 1) * L3(st, 1, 1.65, 2.8); A = np.array([D, H * .92, H * .92]); fc = g.choice(3, n, p=A / A.sum()); u = g.uniform(-1, 1, n); v = g.random(n) ** .92; q = v * 2 - 1; P = np.stack([u * L / 2, np.where(fc == 0, q * D / 2, np.where(fc == 1, -D / 2, D / 2)), np.where(fc == 0, H, .06 + v * (H - .06))], 1); N = np.stack([u * 0, np.where(fc == 0, 0, np.where(fc == 1, -1., 1.)), np.where(fc == 0, 1., 0)], 1)
    P = P + N * (vnoise(P, 2.6, 5, 2) * st.pick(.012, .06, 1) - .030)[:, None]; keep = np.ones(n, bool) if st.k != 'H' else vnoise(P, 1.1, 9, 2) > -.12; P, N, fc = P[keep], N[keep], fc[keep]; n = len(P); t = np.clip(.10 + .34 * (P[:, 2] / H) ** 1.6 + .30 * (fc == 0) + .12 * (N @ SUN) + .16 * vnoise(P, 3.0, 3, 2) + g.normal(0, .10, n), 0, 1); o = [surfcards(st, 'small', P, nz(N + g.normal(0, .22, (n, 3))), s * g.uniform(.75, 1.15, n), g, tone_(st, g, n, t) * st.pick((.42, .46, .56), 1, 1), .22 if st.k != 'H' else .6, .15, res=L3(st, (3, 2), (2, 2), (2, 2)))]
    e_ = int(st.pick(380, 60, 1) * L3(st, 1, .4, .2)); sg = np.where(np.arange(e_) % 2, 1., -1.); Q = np.stack([sg * (L / 2 + .005), g.uniform(-D / 2 + .03, D / 2 - .03, e_), g.uniform(.08, H - .03, e_)], 1); o.append(surfcards(st, 'small', Q, np.stack([sg, sg * 0, sg * 0 + .1], 1), s * .85, g, tone_(st, g, e_, np.full(e_, .22)) * st.pick((.42, .46, .56), 1, 1), .10, res=(2, 2)))
    if st.k != 'H': o.append(box(L * .93, D - .10, H - .12, .05, 'mossbed').mv(0, 0, (H - .12) / 2 + .06).tint((.10, .13, .09)))
    k = st.pick(9, 11, 1)
    for i in range(k):
        p = np.array([-.9 + 1.8 * (i + .5) / k, g.normal(0, .05), -.05])
        for j in range(L3(st, st.pick(3, 5, 1), 1, 0)): e = p + np.array([g.normal(0, st.pick(.14, .24, 1)), g.normal(0, .16), st.pick(.55, .95, 1) * g.uniform(.7, 1.05)]); o.append(ptube(hermite(p, UP * .4, e, nz(e - p) * .4, 6), np.linspace(.013, .005, 6) * g.uniform(.6, 1.1), st.n(5, 3), 'barkfig', np.full(3, .7)))
    if st.k == 'H': o.append(cards(st, 'deadtwig', np.stack([g.uniform(-.9, .9, 70), g.normal(0, .12, 70), g.uniform(.3, .8, 70)], 1), nz(g.normal(0, 1, (70, 3)) + UP * .8), g.normal(0, 1, (70, 3)), .38, g.uniform(.7, 1, (70, 1)) * np.ones(3), g))
    return join(o)
def tone_(st, g, n, t): return A_.tone(st, g, n, t=t)
# ------------------------------------------------------------------ garden and water plants
from .a_nature import cellube, ear, grassblades, bigleaf, tone as gtone
def bed(st, L, w, h, seed, clods=70, tint=(.80, .82, .84), weeds=8):
    """raised bed along x that runs out flat into the ground, crumbly, with clods and a few weeds; the relief repeats every L"""
    g = rng(seed + 900); nx, ny = L3(st, 57, 21, 9), L3(st, 19, 9, 5); x = np.linspace(-L / 2, L / 2, nx); v = np.linspace(-1, 1, ny); X, V = np.meshgrid(x, v, indexing='ij'); th = X / L * 2 * np.pi; q = np.stack([np.cos(th) * L * .6, np.sin(th) * L * .6, V * w * 1.3], -1).reshape(-1, 3); r = vnoise(q, 2.6, seed, 3).reshape(X.shape); f = vnoise(q, 11., seed + 1, 2).reshape(X.shape) * (st.lod < 2); pf = np.cos(np.pi / 2 * np.abs(V) ** 1.5) ** 1.15; Z = -.035 + (h + .035) * pf + r * .020 * (.35 + pf) + f * .009; Y = V * w * .66 + .03 * r; p = grid(np.stack([X, Y, Z], -1), 'soil'); p = p if normals(p)[:, 2].sum() > 0 else p.flip(); p.c = np.clip(np.asarray(tint) * (1 + .20 * r.reshape(-1, 1) - .10 * (1 - pf.reshape(-1, 1))), 0, 1.2); o = [p]
    n = int(clods * L3(st, 1, .35, 0))
    if n:
        v_, f_ = ico(1); c = boxuv(Part(v_ * (1 + .22 * vnoise(v_ * 1.7, 1., seed, 2))[:, None] * [1, .85, .62], f_, m=mid('soil'))); u, w_ = g.uniform(-.49, .49, n) * L, g.uniform(-1, 1, n) * w * .60; z = h * np.cos(np.pi / 2 * np.abs(w_ / (w * .66)) ** 1.5); k = g.uniform(.008, .026, n); o.append(arr(c, rots('z', g.uniform(0, 360, n)), np.stack([u, w_, z], 1), k[:, None], np.asarray(tint) * g.uniform(.75, 1.15, (n, 1))))
        m = max(weeds, 1); a = g.uniform(-.48, .48, m) * L; b = np.where(np.arange(m) % 2, 1, -1) * g.uniform(.42, .62, m) * w; o.append(cards(st, 'weed', np.stack([a, b, np.full(m, .0)], 1), nz(UP + g.normal(0, .3, (m, 3))), g.normal(0, 1, (m, 3)) * [1, 1, .1], g.uniform(.05, .10, m), np.ones(3) * st.pick(.8, .6, 1), g, .2, .1, res=(2, 2)))
    return join(o)
@asset('CabbageRow', GR, 'แถวกะหล่ำปลี 2 เมตร')
def cabbage(st):
    """cabbage of the hill fields, photograph from Mon Cham above Mae Rim: deep green blistered leaves as large as plates stand up like funnels and close the row, the inner ones light
    yellow-green round a loose ball, pale ribs, wavy rims, a few old leaves lie on the red-brown earth"""
    if st.k == 'S': return A_.cabbage(st)
    g = rng(383); o = [bed(st, 2., .62, .13, 3)]
    for i in range(6):
        c = np.array([-1 + (i + .5) / 3 + g.normal(0, .012), g.normal(0, .03), .118]); s = st.pick(1, .86, 1) * g.uniform(.90, 1.10); s = s * (.7 if st.k == 'H' and i == 1 else 1)
        for q_, (m, e, L, cv) in enumerate(((3, .14, .24, -.35), (6, .72, .30, -.45), (6, 1.00, .30, -.25), (5, 1.20, .25, .55), (5, 1.36, .20, 1.75))):
            m = m if st.lod == 0 else max(3, m - 3); a0 = g.uniform(0, 6.28); nn = L3(st, (7, 6), (5, 4), (3, 3))
            for j in range(m):
                if st.lod == 2 and q_ > 2: continue
                if st.k == 'H' and (g.random() < .30 or (i == 3 and q_ > 0)): continue
                a = a0 + 2 * np.pi * (j + g.uniform(-.18, .18)) / m; ph = g.uniform(0, 6); wv = .055 - .010 * q_; q = sheetleaf('cabbage', L, L * 1.18, *nn, lambda A, B: L * (.20 * A ** 2 * (.3 + B) + wv * np.sin(A * 7 + ph) * B ** 2 + wv * .8 * np.abs(A) * np.sin(B * 14 + ph) * B)); q = bendy(q, -cv if q_ else .45 + st.pick(0, .5, 1)); q = q.rot('x', math.degrees(e + g.normal(0, .07))).rot('z', math.degrees(a) - 90).sc(s * g.uniform(.88, 1.1)).mv(*(c + np.array([math.cos(a), math.sin(a), 0]) * .012 * s)); k = q_ / 4; t = st.pick(lerp((1.05, .94, 1.50), (1.45, 1.42, 1.0), k ** 1.5) * (np.array((1.5, 1.1, .6)) if q_ == 0 and j == 1 else 1), (.56, .53, .44), 1); o.append(q.tint(np.clip(np.asarray(t) * g.uniform(.82, 1.08), 0, st.pick(2., 1.05, 1))))
        if st.k == 'H' and i in (0, 4): h = .42 + .16 * (i > 0); q = hermite(c + [0, 0, .02], UP * .3, c + [.10 - .05 * i, .06, h], UP * .1 + [.12, 0, 0], 7); o.append(cellube(q, np.linspace(.013, .004, 7), st.n(6, 3), 'strapdry', 1, (.6, .56, .5)))
        if st.k == 'H' and i == 3: continue
        v, f = ico(L3(st, 2, 1, 1)); o.append(boxuv(Part(c + [0, 0, .085 * s] + v * np.array([.080, .080, .085]) * s, f, m=mid('plastic'))).tint(st.pick((.50, .62, .27), (.30, .28, .18), 1)))
    return join(o)
@asset('LettuceRow', GR, 'แถวผักกาดหอม 2 เมตร')
def lettuce(st):
    """loose-leaf lettuce, plant beside plant: 25 cm wide, crinkled rims, light green, every third one dark red at the rims"""
    if st.k == 'S': return A_.lettuce(st)
    g = rng(389); o = [bed(st, 2., .55, .11, 5)]; pal = st.pick([(.84, .92, .74), (.92, .98, .80), (.62, .40, .36), (.86, .95, .72), (.95, 1., .80)], [(.72, .70, .60)], 1)
    for i in range(8):
        c = np.array([-1 + (i + .5) * .25 + g.normal(0, .012), g.normal(0, .02), .098]); s = g.uniform(.95, 1.25) * st.pick(1.18, .9, 1); cl = np.array(pal[i % len(pal)]); K = int(L3(st, 24, 10, 5) * st.pick(1, .7, 1)) + 1
        for j in range(K): u = j / K; a = j * 2.39996 + g.normal(0, .16); e = .16 + 1.15 * u ** .85 + g.normal(0, .06); L = .150 * (1 - .40 * u) * g.uniform(.88, 1.1); ph = g.uniform(0, 6); q = sheetleaf('lettuce', L, L * 1.05, *L3(st, (7, 6), (5, 4), (3, 3)), lambda A, B: L * (.30 * A ** 2 * (.25 + B) + .10 * np.sin(A * 11 + ph) * B ** 2.2 + .07 * np.cos(B * 12 + A * 5 + ph) * B ** 2)); q = bendy(q, .60 - .9 * u + st.pick(0, .6, 1)).rot('x', math.degrees(e)).rot('z', math.degrees(a) - 90).sc(s).mv(*(c + np.array([math.cos(a), math.sin(a), 0]) * .010)); o.append(q.tint(np.clip(cl * (.58 + .44 * (1 - u) if i % len(pal) == 2 else .70 + .34 * u) * g.uniform(.88, 1.06), 0, 1.05)))
    return join(o)
def panicle(st, g, b, w, x0=.60):
    """ripe panicle from the sheet riceears along the end of the stalk b (from x0 to the tip): two crossed strips near by, one farther off"""
    n = L3(st, 6, 4, 3); x = np.linspace(x0, 1., n) * (len(b) - 1); P = np.stack([np.interp(x, np.arange(len(b)), b[:, j]) for j in range(3)], 1); a = g.uniform(0, 3.14); k = L3(st, 2, 1, 1); s = np.array([[math.cos(a + q * np.pi / 2), math.sin(a + q * np.pi / 2), .2] for q in range(k)]); return ribbons('ear_%d' % (1 + int(g.random() * 4)), np.repeat(P[None], k, 0), s, np.full((k, n), w * L3(st, 1, 1.2, 1.7)), np.ones((k, 3)) * g.uniform(.84, 1.04))
@asset('RiceSheaf', GR, 'ฟ่อนข้าว')
def sheaf(st):
    """hand sheaf of the harvest, tied with twisted straw: dull straw stalks, a thick brush of thin nodding ears, each 18 cm long and no wider than two fingers"""
    if st.k == 'S': return A_.sheaf(st)
    g = rng(373); n = int(st.pick(820, 560, 1) * L3(st, 1, .30, .09)); a, q = g.uniform(0, 6.28, n), np.sqrt(g.random(n)); H = st.pick(.90, .84, 1) * g.uniform(.80, 1.08, n); t = np.linspace(0, 1, L3(st, 6, 5, 4)); sq = st.pick(.12, .5, 1); R = np.interp(t, [0, .46, .52, .75, 1], [.215, .072, .070, .16, .27]); tw = np.interp(t, [0, .5, 1], [-.35, 0, .55]); P = np.stack([np.cos(a[:, None] + tw) * R * q[:, None], np.sin(a[:, None] + tw) * R * q[:, None], t[None] * H[:, None]], -1); P[..., 2] -= .16 * (t ** 5)[None] * q[:, None]; P[..., 0] += sq * .25 * t ** 2; P[..., :2] += g.normal(0, .030, (n, 1, 2)) * (np.abs(t - .49) * 2)[None, :, None] ** 1.3; c = np.array(st.pick((.96, 1.02, 1.12), (.74, .70, .62), 1))[None] * g.uniform(.55, 1.12, (n, 1)); o = [ribbons('strapdry', P, nz(np.stack([-np.sin(a), np.cos(a), a * 0], 1) + g.normal(0, .5, (n, 3))), .0042 * L3(st, 1, 2.3, 4.6) * np.interp(t, [0, .8, 1], [1, .8, .3])[None], c)]; o[0] = ripe(st, o[0], .9, (.80, .94, .56), (1.16, 1.04, .84), .02, .26); E = []
    for i in range(int(st.pick(150, 70, 1) * L3(st, 1, .34, .16))): e = P[i, -1]; d = nz(e * [1, 1, 0] + g.normal(0, .06, 3) * [1, 1, 0] + 1e-6); L = g.uniform(.10, .19); x = np.linspace(-.6, 1, 8); b = e + d * (x * L * .62)[:, None]; b[:, 2] = e[2] + np.interp(x, [-.6, 0, .5, 1], [-.03, .012, -.02, -L * g.uniform(.45, .85)]); E.append((ear(st, g, b, .021 * L3(st, 1, 1.5, 2.2)) if st.k == 'S' else panicle(st, g, b, .034 * L3(st, 1, 1.2, 1.5))).tint(np.array(st.pick((1.30, 1.18, 1.0), (.80, .78, .74), 1)) * g.uniform(.70, 1.05)))
    o += E
    for z in (0, .014, .028, .042): b = 2 * np.pi * np.arange(st.n(26, 8) + 1) / st.n(26, 8); o.append(cellube(np.stack([np.cos(b) * .092 + sq * .055, np.sin(b) * .092, .42 + z + .010 * np.sin(b * 2 + z * 90)], 1), .0085, st.n(6, 3), 'strapdry', 1, (.55, .52, .46)))
    o.append(cellube(np.array([[.04, -.08, .45], [.07, -.115, .46], [.10, -.125, .41], [.11, -.12, .33]]), np.array([.012, .010, .008, .004]), 5, 'strapdry', 1, (.60, .56, .48))); return join(o)
@asset('WaterHyacinth', GR, 'ผักตบชวา')
def hyacinth(st):
    """floating patch, water level z = 0: glossy round leaves on swollen stalks, not all upright, some eaten or yellow; flower spikes of eight to twelve thin lilac flowers"""
    if st.k == 'S': return A_.hyacinth(st)
    g = rng(419); o = []; N = st.pick(19, 14, 1); a = np.arange(N) * 2.39996; r = .55 * np.sqrt((np.arange(N) + .4) / N); kf = L3(st, st.pick(4, 5, 1), 3, 3); fl = [sheetleaf('hyF%d' % (q + 1), 1., 1., kf, kf, lambda a, b: .30 * np.hypot(a, b * 2 - 1) ** 1.5 - .05).mv(0, -.46, 0) for q in (0, 1)]; fp, fd, fs = [], [], []
    for i in range(N):
        c = np.array([math.cos(a[i]) * r[i], math.sin(a[i]) * r[i], 0]); K = L3(st, st.pick(8, 6, 1), 4, 3); b0 = g.uniform(0, 6.28)
        for j in range(K):
            b = b0 + 2 * np.pi * j / K + g.normal(0, .25); e = g.uniform(.45, 1.40); L = g.uniform(.09, .24); p = arcpath(c - [0, 0, .02], b, e, .35, L, 7)[[0, 2, 3, 4, 6]]; rr = np.array([.009, .020, .017, .009, .004]); t = np.ones(3) * g.uniform(.72, 1.06); old = g.random() < .14; o.append(cellube(p if st.lod < 2 else p[::2], (rr if st.lod < 2 else rr[::2]) * .82, L3(st, 5, 3, 3), 'strap', 1, t * st.pick((.62, .80, .50), (.55, .50, .40), 1))); d = nz(nz(p[-1] - p[-2]) + UP * .1 + g.normal(0, .15, 3)); s = g.uniform(.075, .135); sd = np.array([-math.cos(b), -math.sin(b), 0]); cu = g.uniform(.14, .42); o.append(place(sheetleaf('hyL2' if old else 'hyL1', 1.08, 1.06, *L3(st, (4, 4), (3, 2), (3, 2)), lambda A, B: cu * A ** 2 - .18 * B ** 2 + .05 * A * B + .04), p[-1:] - d * s * .04, d[None], (UP * g.uniform(.4, .9) + sd * .5 + g.normal(0, .15, 3))[None], [s], t))
        if (i % 3 == 0 and st.k != 'H') or i == (4 if st.k == 'H' else 7):
            h = g.uniform(.23, .33); tip = c + [g.normal(0, .02), g.normal(0, .02), h]; o.append(cellube(np.array([c, (c + tip) / 2 + [.004, 0, 0], tip]), .0042, 5, 'strap', 1, (.62, .78, .46))); m = L3(st, int(g.integers(8, 11)) * st.pick(2, 1, 1), st.pick(10, 6, 1), st.pick(6, 4, 1)); u = np.arange(m) / m; b = np.arange(m) * 2.39996; ou = np.stack([np.cos(b), np.sin(b), .25 + .9 * u ** 2], 1); fp.append(tip + UP * st.pick(.02, 0, 1) - UP * (st.pick(.145, .095, 1) * (1 - u))[:, None] + ou * st.pick(.021, .018, 1) * (1.1 - .5 * u)[:, None]); fd.append(nz(ou)); fs.append(.068 * L3(st, 1, 1.3, 1.6) * (1.06 - .22 * u))
    if fp: fp, fd, fs = np.concatenate(fp), np.concatenate(fd), np.concatenate(fs); w_ = np.arange(len(fs)) % 2; up_ = ortho(UP + g.normal(0, .16, fd.shape), fd); o += [place(fl[q], fp[w_ == q], up_[w_ == q], fd[w_ == q], fs[w_ == q] * g.uniform(.85, 1.1, (w_ == q).sum()), np.array(st.pick((1.45, 1.40, 1.90), (1, 1, 1), 1)) * g.uniform(.86, 1.06, ((w_ == q).sum(), 1))) for q in (0, 1)]
    n = int(40 * L3(st, 1, .4, 0)); b = g.uniform(0, 6.28, n); q = .6 * np.sqrt(g.random(n)); o.append(cards(st, 'rootlets', np.stack([np.cos(b) * q, np.sin(b) * q, b * 0 - .15], 1), UP + g.normal(0, .2, (n, 3)), np.stack([np.cos(b), np.sin(b), b * 0], 1), .14, np.full(3, .5), g, res=(2, 2))); return join(o)
@asset('HyacinthRaft', GR, 'แพผักตบชวา ยาว 5 เมตร')
def hyacinthraft(st):
    """raft of water hyacinth as it drifts on the Ping, 5 m long and 3 m wide, water level z = 0: plants shoulder to shoulder, 20 to 30 cm high in the middle and flat at the rim, two bays, single plants that come loose, a dark mat of
    roots below, a few lilac spikes. H: the middle has rotted to a brown mat, only patches still stand"""
    g = rng(423); H_ = st.k == 'H'; rim = lambda a: 1 / np.sqrt((np.cos(a) / 2.55) ** 2 + (np.sin(a) / 1.45) ** 2) * (1 + .13 * np.sin(2 * a + .6) + .11 * np.sin(3 * a + 2.1) + .07 * np.sin(5 * a + 1) - .30 * np.exp(-(np.angle(np.exp(1j * (a - 4.2))) / .26) ** 2) - .22 * np.exp(-(np.angle(np.exp(1j * (a - .95))) / .20) ** 2)); o = []
    d = L3(st, .180, .250, .42); X, Y = np.meshgrid(np.arange(-3.1, 3.1, d), np.arange(-2.1, 2.1, d * .87)); X = X + (np.arange(len(X)) % 2)[:, None] * d / 2; c = np.stack([X.ravel(), Y.ravel()], 1) + g.normal(0, d * .20, (X.size, 2)); q = np.hypot(*c.T) / rim(np.arctan2(c[:, 1], c[:, 0])); e = vnoise(np.c_[c, c[:, 0] * 0], 1.3, 8, 2); ok = (q < 1) | (q < 1.16) & (g.random(len(q)) < .10); c, q, e = c[ok], q[ok], e[ok]; n = len(c)
    dead = np.clip(.22 + 2.8 * vnoise(np.c_[c, c[:, 0] * 0 + 3], .85, 11, 2) + .10 * g.normal(size=n), 0, 1) if H_ else np.clip(vnoise(np.c_[c, c[:, 0] * 0 + 3], .85, 11, 2) * 1.2 - .10, 0, 1); tall = (.105 + .165 * np.clip(1 - q, 0, .55) / .55 + .05 * e) * (1 - (.72 if H_ else .45) * dead)
    K = L3(st, 5, 4, 3); k = np.repeat(np.arange(n), K); m = len(k); b = np.tile(np.arange(K) * 2 * np.pi / K, n) + np.repeat(g.uniform(0, 6.28, n), K) + g.normal(0, .3, m); D = np.stack([np.cos(b), np.sin(b), b * 0], 1); r_ = d * g.uniform(.16, .42, m); h = tall[k] * g.uniform(.45, 1.12, m) + .012; s = L3(st, .136, .195, .36) * g.uniform(.72, 1.2, m) * (1 - .22 * dead[k]); el = g.uniform(.05, .75, m) * (1 - .8 * dead[k]); dr = nz(D * np.cos(el)[:, None] + UP * np.sin(el)[:, None]); nr = nz(UP * (.85 + g.random((m, 1)) * .4) - D * np.sin(el)[:, None] * .8 + g.normal(0, .26, (m, 3))); P = np.c_[c[k] + D[:, :2] * r_[:, None], h]; old = g.random(m) < dead[k] * (.95 if H_ else .8) + (.10 if H_ else .03)
    gr, br = np.array(st.pick((.86, .95, .74), (.66, .76, .54), 1)), np.array(st.pick((1.05, .86, .60), (.74, .57, .42), 1)); mixd = np.clip(dead[k] * (1.15 if H_ else .6) + g.normal(0, .12, m), 0, 1)[:, None]; t = (gr + (br - gr) * mixd) * g.uniform(.72, 1.10, (m, 1)) * (.62 + .38 * np.clip(h / .22, 0, 1))[:, None]
    for nm, w, cu in (('hyL1', ~old, .26), ('hyL2', old, .40)):
        for w_, rs in ((w & (q[k] > .80), L3(st, (3, 3), (2, 3), (2, 2))), (w & (q[k] <= .80), L3(st, (2, 3), (2, 2), (2, 2)))):
            if w_.any(): o.append(place(sheetleaf(nm, 1.08, 1.06, *rs, lambda A, B: cu * A ** 2 - .16 * B ** 2 + .05 * A * B + .03), P[w_] - dr[w_] * s[w_, None] * .10, dr[w_], nr[w_], s[w_], t[w_]))
    if st.lod < 2:                                                             # swollen stalks: only where one can look in, at the rim and in the bays; every one starts in the mat
        w = np.flatnonzero((q[k] > .80) | (g.random(m) < .06)); w = w[:: L3(st, 1, 3, 1)]
        for j in w: a_, z_ = np.r_[c[k[j]], -.015], P[j] - dr[j] * s[j] * .06; mid_ = a_ * .45 + z_ * .55 + D[j] * .010; o.append(ptube(np.stack([a_, a_ * .62 + mid_ * .38, z_]), np.array([.008, .0145, .0035]), 3, 'banstem', t[j] * st.pick((.80, .95, .55), (.72, .66, .55), 1)))
    na, nr_ = L3(st, (72, 7), (36, 4), (16, 3)); A, R = np.meshgrid(np.arange(na + 1) * 2 * np.pi / na, np.linspace(.04, .985, nr_), indexing='ij'); q_ = rim(A) * R; V = np.stack([np.cos(A) * q_, np.sin(A) * q_, .016 + .012 * vnoise(np.stack([np.cos(A) * q_, np.sin(A) * q_, A * 0], -1).reshape(-1, 3), 3.4, 2, 2).reshape(A.shape) - .05 * sstep(.90, 1, R)], -1); p = grid(V, 'mudbank', V[..., :2]); p = p if normals(p)[:, 2].sum() > 0 else p.flip(); p.c = np.array(st.pick((.50, .56, .34), (.46, .40, .34), 1)) * np.clip(1 + .5 * vnoise(p.v, 2.6, 5, 2), .5, 1.4)[:, None]; o.append(p)          # mat of roots and rotting leaves
    if st.lod < 2:
        m_ = L3(st, 90, 34, 0); a = g.uniform(0, 6.28, m_); rr = rim(a) * .985; o.append(cards(st, 'rootlets', np.stack([np.cos(a) * rr, np.sin(a) * rr, a * 0 - .17], 1), UP + g.normal(0, .15, (m_, 3)), np.stack([np.cos(a), np.sin(a), a * 0], 1), .18 * L3(st, 1, 1.5, 1), np.full(3, st.pick(.5, .32, 1)), g, res=(2, 2)))
        fl = [sheetleaf('hyF%d' % (z + 1), 1., 1., 3, 3, lambda a, b: .30 * np.hypot(a, b * 2 - 1) ** 1.5 - .05).mv(0, -.46, 0) for z in (0, 1)]; live = np.flatnonzero((dead < .25) & (q < .95)); ns = min(len(live), st.pick(15, 3, 1)); fp, fd, fs = [], [], []
        for i in g.choice(live, ns, replace=False): h_ = tall[i] + g.uniform(.07, .15); f0 = np.r_[c[i], 0.]; tip = f0 + [g.normal(0, .02), g.normal(0, .02), h_]; o.append(ptube(np.array([f0, (f0 + tip) / 2 + [.004, 0, 0], tip]), .0045, 4, 'banstem', (.62, .78, .46))); m_ = L3(st, 9, 5, 0); u = np.arange(m_) / m_; b = np.arange(m_) * 2.39996; ou = np.stack([np.cos(b), np.sin(b), .25 + .9 * u ** 2], 1); fp.append(tip + UP * .02 - UP * (.13 * (1 - u))[:, None] + ou * (.024 * (1.1 - .5 * u))[:, None]); fd.append(nz(ou)); fs.append(.070 * L3(st, 1, 1.4, 1) * (1.06 - .22 * u))
        if fp: fp, fd, fs = np.concatenate(fp), np.concatenate(fd), np.concatenate(fs); up_ = ortho(UP + g.normal(0, .16, fd.shape), fd); o.append(place(fl[0], fp, up_, fd, fs, np.array(st.pick((1.40, 1.35, 1.85), (.9, .85, .95), 1)) * g.uniform(.86, 1.06, (len(fs), 1))))
    return join(o)
@asset('CannaBed', GR, 'แปลงพุทธรักษา')
def canna(st):
    if st.k == 'S': return A_.canna(st)
    g = rng(337); o = []; X, Y = np.meshgrid(np.linspace(-1, 1, L3(st, 33, 13, 7)), np.linspace(-1, 1, L3(st, 17, 7, 5)), indexing='ij'); e = np.clip(1 - np.maximum(np.abs(X), np.hypot(np.maximum(np.abs(X) - .55, 0) / .45, Y)), 0, 1); w_ = np.stack([X * 2.2, Y, X * 0], -1).reshape(-1, 3); nz_ = vnoise(w_, 2.4, 3, 3).reshape(X.shape); Z = -.05 + .15 * sstep(0, .55, e) + .024 * nz_ * sstep(0, .3, e); s = grid(np.stack([X * 1.02 * (1 + .03 * nz_), Y * .52 * (1 + .07 * nz_), Z], -1), 'soil'); s = s if normals(s)[:, 2].sum() > 0 else s.flip(); s.c = np.clip(np.array((.78, .80, .82)) * (1 + .22 * nz_.reshape(-1, 1)), 0, 1.2); o.append(s); N = int(st.pick(21, 14, 1) * L3(st, 1, .75, .5)); o.append(footgrass(st, g, 90, .98, .50, .10))
    for i in range(N):
        f = np.array([-.78 + 1.56 * (i + .5) / N + g.normal(0, .05), (-.18 if i % 2 else .16) + g.normal(0, .07), .05]); H = st.pick(.92, .8, 1) * g.uniform(.55, 1.18); l = g.normal(0, .09, 2) + st.pick(0, 1, 1) * g.normal(0, .16, 2); fl_ = g.random() < st.pick(.62, .3, 1); t = np.linspace(0, 1, 6)[:, None]; P = f + np.array([l[0], l[1], 1]) * t * H * (1 if fl_ else .80); o.append(cellube(P, np.linspace(.015, .006, 6), st.n(7, 3), 'strap', 1, gtone(st, g, 1)[0] * .85)); n = L3(st, st.pick(7, 5, 1), 4, 2); a0 = g.uniform(0, 6.28); red = i % 5 == 2 and st.k == 'N'
        for j in range(n): u = .06 + .72 * j / n; b = P[0] + (P[-1] - P[0]) * u; a = a0 + j * 2.7 + g.normal(0, .25); L = st.pick(.48, .44, 1) * (1.05 - .45 * u) * g.uniform(.75, 1.12); p = arcpath(b, a, st.pick(1.25, .9, 1) - .3 * g.random(), st.pick(1.05, 1.9, 1) * g.uniform(.5, 1.4), L, L3(st, 9, 5, 3), 1.6, g.normal(0, .15)); c = gtone(st, g, 1, t=[u * .7 + .05])[0] * g.uniform(.78, 1.0); c = c * (.75, .42, .45) if red else c * (1.35, .95, .5) if g.random() < .06 else c; o.append(bigleaf(st, p, L * st.pick(.38, .36, 1), 'canna', L3(st, 5, 3, 3), c, .34, .045, i + j))
        if fl_:
            e = nz(P[-1] - P[-2]); m = L3(st, 5, 3, 2); b = np.arange(m) * 2.4 + g.uniform(0, 3); h = np.linspace(-.10, .05, m); o.append(cards(st, 'cannaF', P[-1] + e * h[:, None], nz(e + np.stack([np.cos(b), np.sin(b), b * 0], 1) * .55), nz(np.stack([np.cos(b), np.sin(b), b * 0 + .3], 1)), .155 * L3(st, 1, 1.3, 1.7) * g.uniform(.75, 1.15, m), np.array((1, .94, .94) if i % 3 != 1 else (1.0, 1.3, .7)) * g.uniform(.75, .98, (m, 1)), g, .15, .35, tap=(.7, 1, 1), dark=.9))
    return join(o)
@asset('MarigoldPot', GR, 'กระถางดาวเรือง')
def marigold(st):
    """clay pot with African marigolds: full round heads of 6 to 7 cm made of crinkled petals, orange and a few yellow, buds between them"""
    if st.k == 'S': return A_.marigold(st)
    g = rng(331); R = .155; o = [lathe([(R * .62, 0), (R * .70, .012), (R * .90, .20), (R * .92, .205), (R * 1.04, .21), (R * 1.06, .222), (R * 1.06, .25), (R * 1.03, .262), (R * .93, .262), (R * .90, .24), (R * .88, .215)], L3(st, 36, 12, 9), 'plaster', r=.004 * st.bev, cap=True).tint(lambda v: np.array(st.pick((.50, .24, .15), (.34, .22, .17), 1)) * (.62 + .55 * sstep(-.35, .45, vnoise(v, 9., 6, 3)) + .25 * sstep(.0, .22, v[:, 2]) - .10)[:, None])]; b = np.arange(24) / 24 * 6.2832; o.append(ngon(np.stack([np.cos(b) * R * .9, np.sin(b) * R * .9, np.full(24, .222)], 1), 'soil')); n = st.pick(19, 9, 1); a = np.arange(n) * 2.39996; rr = .185 * np.sqrt((np.arange(n) + .3) / n); hs, ds = [], []
    for i in range(n): H = st.pick(.25, .24, 1) * g.uniform(.62, 1.15) - rr[i] * .35; f = np.array([math.cos(a[i]) * .03, math.sin(a[i]) * .03, .21]); e = np.array([math.cos(a[i]) * rr[i], math.sin(a[i]) * rr[i], .23 + H]); d = nz(np.array([math.cos(a[i]) * rr[i] * 3.2, math.sin(a[i]) * rr[i] * 3.2, 1]) + g.normal(0, .15, 3)); d = nz(d - UP * st.pick(0, g.uniform(.2, 1.8), 1)); o.append(cellube(hermite(f, UP * .15, e, d * .12, 5), .0042, st.n(5, 3), 'strap', 1, gtone(st, g, 1)[0] * .85)); hs.append(e); ds.append(d)
    m = int(st.pick(230, 90, 1) * L3(st, 1, .45, .15)); b_ = g.uniform(0, 6.28, m); e = g.uniform(-.35, 1.2, m); d = np.stack([np.cos(b_) * np.cos(e), np.sin(b_) * np.cos(e), np.sin(e)], 1); p = np.array([0, 0, .25]) + d * g.uniform(.02, .08, (m, 1)) + UP * g.uniform(-.02, .15, (m, 1)); o.append(cards(st, 'margL', p, d, nz(UP + g.normal(0, .5, (m, 3))), g.uniform(.09, .165, m), np.array(st.pick((1.75, 1.62, 1.10), (1, 1, 1), 1)) * (.62 + .45 * np.clip(e, 0, 1))[:, None] * g.uniform(.85, 1.1, (m, 1)), g, .35, .12, 1., (1, 1, 1), res=L3(st, (3, 3), (2, 2), (2, 2)))); K = L3(st, 26, 9, 4); fl = sheetleaf('marig', 1., 1., *L3(st, (3, 3), (2, 2), (2, 2)), lambda A, B: .18 * np.maximum(np.abs(A), np.abs(B * 2 - 1))).mv(0, -.5, 0)
    for i in range(n):
        bud = i % 6 == 5; r = (.032 if not bud else .012) * g.uniform(.70, 1.12)
        if st.k == 'N':
            r = r * 1.22; K2 = L3(st, 58 if not bud else 14, 18, 8); k = np.arange(K2) + .5; z = 1 - 1.62 * k / K2; w = k * 2.39996; q = np.sqrt(np.maximum(1 - z * z, 0)); D_ = ds[i]; u = nz(np.stack([q * np.cos(w), q * np.sin(w), z], 1) @ frame(D_).T + g.normal(0, .07, (K2, 3))); dn = nz(u * (u @ D_)[:, None] - D_ + 1e-4); mid_ = sstep(.50, .80, z)[:, None]; y = nz(u * (.72 + .5 * mid_) + dn * .66 * (1 - mid_) + g.normal(0, .12, (K2, 3)) + g.normal(0, .30, (K2, 3)) * mid_); ft = u * (.56 - .30 * mid_) - dn * .30 * (1 - mid_); c = np.array((1.95, 1.28, .85) if i % 4 != 3 else (1.95, 1.85, 1.05)); o.append(many(st, TN.names('mgr'), hs[i] + ft * r * [1, 1, .92], y, nz(u * .62 * (1 - mid_) - dn * .80 + g.normal(0, .16, (K2, 3)) + g.normal(0, .8, (K2, 3)) * mid_), r * L3(st, .62, 1.10, 1.55) * g.uniform(.85, 1.12, K2), c * (.62 + .38 * (z[:, None] * .5 + .5)) * g.uniform(.86, 1.06, (K2, 1)), g, .30, .25, tap=(1, 1, 1), res=(2, 3) if st.lod == 0 else (2, 2), dark=.85)); o.append(cellube(np.array([hs[i] - ds[i] * r * 1.5, hs[i] - ds[i] * r * .3]), np.array([.30, .62]) * r, st.n(8, 4), 'strap', 1, .9 * gtone(st, g, 1)[0])); continue
        k = np.arange(K) + .5; z = 1 - 1.55 * k / K; w = k * 2.39996; q = np.sqrt(np.maximum(1 - z * z, 0)); u = np.stack([q * np.cos(w), q * np.sin(w), z], 1) @ frame(ds[i]).T; c = np.array(st.pick((1., .92, .80) if i % 4 != 3 else (1.0, 1.35, .55), (.55, .48, .40), 1)); o.append(place(fl, hs[i] + u * r * [1, 1, .85], ortho(g.normal(0, 1, u.shape), u), nz(u + g.normal(0, .22, u.shape)), r * L3(st, 1.05, 1.5, 2.0) * g.uniform(.85, 1.15, K), np.clip(c * (.55 + .45 * (z[:, None] * .5 + .5)) * g.uniform(.82, 1.05, (K, 1)), 0, 1.3))); o.append(cellube(np.array([hs[i] - ds[i] * r * 1.5, hs[i] - ds[i] * r * .3]), np.array([.30, .62]) * r, st.n(8, 4), 'strap', 1, .7 * gtone(st, g, 1)[0]))
    if st.k == 'H': o.append(fallen(st, g, 14, .02, .13, ['dead1', 'dead4'], .06, .225))
    return join(o)
def lotusbloom(st, g, s=1., open_=1.):
    """sacred lotus, photograph of a pond in flower: broad pointed petals like spoons, 10 to 12 cm, the outer ones lie open, the inner ones stand; rose pink at the tips, pale at the foot;
    yellow seed head with a ring of stamens. Centre at the origin, opens to +z"""
    o = []; W = [(st.pick(5, 4, 1), st.pick(.62, .22, 1), st.pick(.62, 1.00, 1), .098), (st.pick(6, 5, 1), st.pick(.96, .50, 1), st.pick(.58, .90, 1), .112), (st.pick(7, 6, 1), st.pick(1.24, .86, 1), st.pick(.50, .72, 1), .124), (st.pick(7, 6, 1), st.pick(1.46, 1.22, 1), st.pick(.40, .50, 1), .120)]
    for k, (n, tilt, cup, L) in enumerate(W):
        for i in range(n if st.lod == 0 else max(3, n - 3)):
            if st.k == 'H' and g.random() < .40: continue
            a = 2 * np.pi * (i + .5 * (k % 2) + g.uniform(-.14, .14)) / n; q = sheetleaf('loP%d' % (1 + (i + k) % 2), L, L * 1.02, *L3(st, (5, 7), (3, 4), (3, 3)), lambda A, B: L * (.42 * A ** 2 * np.sin(np.pi * np.clip(B * .85 + .12, 0, 1)))); q = bendy(q, -cup * 1.1); e = 90 - math.degrees(tilt * open_) + g.normal(0, 4) - st.pick(0, 40 + 60 * g.random(), 0); q = q + q.flip().map(lambda v: v - [0, 0, .0010]); o.append(q.rot('x', e).rot('z', math.degrees(a) - 90).mv(math.cos(a) * .012, math.sin(a) * .012, .0).tint(np.array(st.pick((1.85, 1.62, 1.95), (.85, .78, .72), 1)) * g.uniform(.86, 1.04)))
    o.append(lathe([(.008, -.012), (.017, .004), (.022, .026), (.020, .030), (.002, .030)], st.n(14, 6), 'plastic', cap=False).sc(st.pick(1.3, 1, 1)).tint(st.pick((1.5, 1.30, .30), (.28, .24, .12), 1))); n = L3(st, st.pick(84, 26, 1), 14, 0)
    if n: a = np.arange(n) * 2.39996; r = st.pick(1.35, 1, 1) * (.020 + .013 * g.random(n)); h = st.pick(1.3, 1, 1) * (.026 + .014 * g.random(n)); P = np.stack([np.stack([np.cos(a) * .015, np.sin(a) * .015, a * 0 + .003], 1), np.stack([np.cos(a) * r, np.sin(a) * r, h * .7], 1), np.stack([np.cos(a) * r * 1.3, np.sin(a) * r * 1.3, h], 1)], 1); o.append(ribbons('strapdry', P, np.stack([-np.sin(a), np.cos(a), a * 0], 1), np.array([[.0010, .0014, .0026]]) * st.pick(1.3, 1, 1), np.array(st.pick((2., 1.55, .40), (.8, .6, .3), 1))))
    return join(o).sc(s)
@asset('LotusFlower', GR, 'ดอกบัวหลวง')
def lotus(st):
    """one flower fully open, half a metre away a pointed bud, on the other side a seed head after the bloom, one leaf flat on the water; thin green stalks with fine prickles"""
    if st.k == 'S': return A_.lotus(st)
    g = rng(401); t = np.linspace(0, 1, 9)[:, None]; col = np.array(st.pick((.30, .40, .17), (.20, .18, .10), 1)); o = []
    def stalk(f, e, bow, r):
        P = np.array([*f, -.05]) + (np.array(e) - np.array([*f, -.05])) * t + np.array([[*bow, 0]]) * np.sin(t * 3.0) + wander(g, 9, .004) * np.minimum(t * 3, 1); o.append(ptube(P[::L3(st, 1, 2, 4)], np.linspace(r, r * .72, 9)[::L3(st, 1, 2, 4)], st.n(8, 4), 'plastic', col * g.uniform(.85, 1.15)))
        if st.lod == 0: m = 26; u = g.uniform(.08, .97, m); b = g.uniform(0, 6.28, m); q = np.stack([np.interp(u, t[:, 0], P[:, c]) for c in range(3)], 1); d = np.stack([np.cos(b), np.sin(b), b * 0 + .3], 1); o.append(ribbons('strap', np.stack([q + d * r * .7, q + d * (r + .0035)], 1), nz(np.cross(d, UP)), np.array([[.0016, .0002]]), np.full(3, .55)))
        return P
    P = stalk((.02, 0), (.06, .02, .56), (.03, 0), .0066); o.append(lotusbloom(st, g, 1.05, 1.).T(M4(rotm('x', 14 + st.pick(0, 46, 0)) @ rotm('y', 6), P[-1] + [0, 0, .010])))
    B = stalk((-.46, .20), (-.52, .24, .36), (-.04, 0), .0056); n = st.n(18, 8); z = np.linspace(0, 1, L3(st, 11, 6, 4)); a = np.linspace(0, 2 * np.pi, n + 1)[:-1]; R = .026 * np.interp(z, [0, .10, .32, .62, .85, 1], [.45, .86, 1.0, .74, .34, .02]); G_ = np.stack([np.stack([np.cos(a) * r * (1 + .075 * np.abs(np.sin(a * 2.5 + h * 2.2))), np.sin(a) * r * (1 + .075 * np.abs(np.sin(a * 2.5 + h * 2.2))), 0 * a + h * .098], 1) for r, h in zip(R, z)]); b = grid(G_, 'limewash', wv=True); b = b if (normals(b) * b.v * [1, 1, 0]).sum() > 0 else b.flip()
    pk = st.pick([(0, '#7f9a50'), (.16, '#f0d4d0'), (.5, '#f0a0c4'), (1, '#dc5c96')], [(0, '#3a3420'), (.5, '#5c463a'), (1, '#3c2c26')], [(0, '#ffffff'), (1, '#ffffff')]); h = b.v[:, 2] / .098; b.c = cramp(h, pk) ** 1.9 * (1 - .22 * np.abs(np.sin(np.arctan2(b.v[:, 1], b.v[:, 0]) * 2.5 + h * 2.2)) ** 6)[:, None]; o.append(b.T(M4(frame(nz(B[-1] - B[-2])), B[-1] - [0, 0, .002])))
    S = stalk((.40, -.34), (.46, -.38, .30), (.02, -.02), .0056); sh = lathe([(.006, 0), (.012, .010), (.030, .040), (.033, .046), (.030, .049), (.001, .047)], st.n(16, 8), 'plastic', cap=False).tint(st.pick((.46, .56, .24), (.24, .19, .12), 1)); m = L3(st, 15, 0, 0)
    if m: v, f = ico(0); c = np.arange(m) * 2.39996; rr = .026 * np.sqrt((np.arange(m) + .3) / m); sh = sh + arr(Part(v * .0032, f, m=mid('plastic')), None, np.stack([np.cos(c) * rr, np.sin(c) * rr, np.full(m, .0475)], 1)).tint(st.pick((.20, .28, .10), (.10, .08, .06), 1))
    o.append(sh.rot('x', 24).rot('z', 40).mv(*S[-1])); L = np.array([[.22, .46, .012]]); k = L3(st, 11, 5, 3); r = .170; q = sheetleaf('pad', 2 * r, 2 * r, k, k, lambda A, B: r * (.05 * np.hypot(A, B * 2 - 1) ** 4 + .014 * np.sin(np.arctan2(A, B * 2 - 1) * 3 + 1))).mv(0, -r, 0);
    if st.k == 'N': from .b_x_new import shield; q = shield(st, g, r, .03, 1., .02, eye=0.)      # a full round leaf
    o.append(q.rot('z', 70).mv(*L[-1]).tint(st.pick((.52, .72, .52), (.6, .48, .34), 1))); return join(o)
@asset('LotusPads', GR, 'ใบบัวลอยน้ำ')
def pads(st):
    """lotus on open water, 3.3 m across: about forty leaves of 20 to 60 cm lie flat on the water (z = 0) with strips of water between them, some yellow; six stand a hand or two above it, each alone; three flowers, more than a
    metre from each other"""
    if st.k == 'S': return A_.pads(st)
    g = rng(409); o = []; k = L3(st, 7, 4, 3); pts = []; stalk = np.array(st.pick((.26, .36, .15), (.20, .18, .10), 1)); R = 1.62; n = st.pick(40, 26, 1)
    rs = np.sort(np.where(np.arange(n) % 5 == 0, g.uniform(.09, .14, n), g.uniform(.16, .31, n)))[::-1]
    for r in rs:                                                               # the big leaves first, small ones fill in; every leaf keeps a strip of water round it, some water stays open
        for _ in range(60):
            a = g.uniform(0, 6.28); q = (R - r) * math.sqrt(g.random()); c = np.array([math.cos(a) * q * 1.06, math.sin(a) * q * .94])
            if vnoise(np.array([[*c, 0.]]), .9, 12, 1)[0] > -.30 and all(np.linalg.norm(c - p[:2]) > (r + p[2]) * 1.0 + .02 for p in pts): pts.append(np.array([*c, r])); break
    for i, (x, y, r) in enumerate(pts):
        old = i % 6 == 4 or (st.k == 'H' and i % 3); cu = st.pick(.05, .10, 1); q = sheetleaf('pad', 2 * r, 2 * r, k, k, lambda A, B, i=i: r * (cu * np.clip(np.hypot(A, B * 2 - 1), 0, 1) ** 5 * (1 + st.pick(.8, 2.0, 1) * np.sin(np.arctan2(A, B * 2 - 1) * 3 + i)) + .010 * np.sin(A * 4 + i))).mv(0, -r, 0); c = np.array(st.pick((.58, .74, .58), (.50, .52, .40), 1)) * g.uniform(.74, 1.14); o.append(q.rot('z', g.uniform(0, 360)).mv(x, y, .008 + .003 * (i % 3)).tint(c * (st.pick((1.55, 1.10, .58), (1.25, .92, .62), 1) if old else (1, 1, 1))))
    two = lambda q: q + (q.flip().mv(0, 0, -.003) if st.lod == 0 else Part()); N = st.pick(6, 5, 1); fl = np.array([(.62, -.50), (-.78, .34), (.30, .92)])
    for i in range(N):                                                         # a few leaves stand above the water, each alone
        a = i * 2.39996 + .8 + g.normal(0, .25); q_ = (.45, 1.25, .95, 1.35, .75, 1.15)[i]; b = np.array([math.cos(a) * q_, math.sin(a) * q_, -.12]); H = (.34, .20, .42, .15, .26, .36)[i] * st.pick(1, .75, 1); young = st.k == 'N' and i in (1, 3); dry = st.k == 'H'; e = b + np.array([g.normal(0, .05), g.normal(0, .05), H + .12]); P = hermite(b, UP * .3, e, UP * .3, 7)[::L3(st, 1, 2, 3)]; r = (.22, .15, .27, .13, .24, .20)[i]; o.append(ptube(P, .0062, st.n(6, 3), 'plastic', stalk * g.uniform(.8, 1.2)))
        f = .60 if young else (-.62 if dry else g.uniform(.08, .26)); w = g.uniform(.05, .11) * (1.8 if dry else 1); m_ = int(g.integers(2, 5)); ph = g.uniform(0, 6); q = sheetleaf('pad', 2 * r, 2 * r, k + 1, k + 1, lambda A, B: r * (f * np.clip(np.hypot(A, B * 2 - 1), 0, 1.2) ** 2 + w * np.sin(np.arctan2(A, B * 2 - 1) * m_ + ph) * np.hypot(A, B * 2 - 1) ** 1.6 + (.42 * np.abs(A) ** 1.5 if young else 0))).mv(0, -r, 0); tl = 11; c = np.array((.98, 1.0, .52)) if young else np.array((.62, .50, .32)) if dry else lerp(np.array((.42, .62, .50)), np.array((.62, .82, .56)), g.random()); o.append(two(q).rot('z', g.uniform(0, 360)).rot('x', g.normal(0, tl)).rot('y', g.normal(0, tl)).mv(*P[-1]).tint(c * g.uniform(.85, 1.1)))
    for (x, y), h, op in zip(fl[:st.pick(3, 1, 1)], (.44, .32, .37), st.pick((1., .68, .85), (1.1,), 1)): P = hermite(np.array([x, y, -.12]), UP * .2, np.array([x + .03, y, h]), UP * .2, 6); o += [ptube(P, .0062, st.n(6, 3), 'plastic', stalk), lotusbloom(st, g, st.pick(.95, .85, 1), op).rot('x', st.pick(8, 70, 1)).mv(*P[-1])]
    return join(o)
@asset('VerbenaPatch', GR, 'ทุ่งดอกเวอร์บีน่า ม่อนแจ่ม')
def verbena(st):
    """2 x 2 m of a verbena field, photograph of Verbena bonariensis: thin dark stiff stalks 60 to 100 cm, two or three times forked, small domed lilac heads of 3 to 4 cm that float above green grass"""
    if st.k == 'S': return A_.verbena(st)
    g = rng(317); N = int(st.pick(96, 70, 1) * L3(st, 1, .5, .26)); m = int(math.ceil(math.sqrt(N))); xy = (np.stack(np.meshgrid(np.arange(m), np.arange(m)), -1).reshape(-1, 2)[:N] + .5 + g.uniform(-.48, .48, (N, 2))) / m * 2 - 1; o = []; hp, hd, hs = [], [], []; t = np.linspace(0, 1, 4)[:, None]; sc_ = np.array(st.pick((.42, .50, .30), (.5, .45, .35), 1))
    for x, y in xy:
        H = st.pick(.86, .74, 1) * g.uniform(.62, 1.18); l = g.normal(0, .09, 2) + st.pick(0, 1, 1) * g.normal(0, .14, 2); P = np.array([x, y, -.02]) + np.array([l[0], l[1], 1]) * t * H + np.stack([np.sin(t[:, 0] * 3 + x * 9), np.cos(t[:, 0] * 3 + y * 7), t[:, 0] * 0], 1) * .012; o.append(cellube(P, np.linspace(.0036, .0020, 4), L3(st, 4, 3, 3), 'strap', 1, sc_ * g.uniform(.8, 1.2)) if st.lod < 2 else Part()); hp.append(P[-1]); hd.append(UP + g.normal(0, .15, 3)); hs.append(1.)
        for s in range(L3(st, 3, 2, 0)):
            u = g.uniform(.55, .88); b = P[0] + (P[-1] - P[0]) * u; a = g.uniform(0, 6.28); L = g.uniform(.10, .26); e = b + np.array([math.cos(a) * L * .5, math.sin(a) * L * .5, L])
            if st.lod == 0: o.append(cellube(np.array([b, (b + e) / 2 + [math.cos(a) * L * .10, math.sin(a) * L * .10, 0], e]), .0018, 3, 'strap', 1, sc_))
            hp.append(e); hd.append(np.array([math.cos(a) * .4, math.sin(a) * .4, 1])); hs.append(g.uniform(.45, .95))
    hp, hd, hs = np.array(hp), nz(np.array(hd)), np.array(hs) * st.pick(.0385, .036, 1) * L3(st, 1, 1.4, 2.4); n = len(hp); v = g.uniform(.72, 1.0, n)[:, None] * np.array(st.pick((1.80, 1.80, 2.0), (.55, .5, .5), 1)); keep = g.random(n) > st.pick(0, .35, 1); hp, hd, hs, v = hp[keep], hd[keep], hs[keep], v[keep]; n = len(hp); a = g.uniform(0, 6.28, n)
    for q in range(L3(st, st.pick(3, 2, 2), 2, 1)): b = a + q * np.pi / L3(st, st.pick(3, 2, 2), 2, 2); o.append(cards(st, st.pick('vbn1', 'verbena', 'verbena'), hp - hd * hs[:, None] * .55, hd, np.stack([np.cos(b), np.sin(b), b * 0], 1), hs * 1.6, v, g, .0, .0, tap=(1, 1, 1), res=(2, 2), dark=.8))
    if st.lod < 2: o.append(cards(st, st.pick('vbn2', 'verbena', 'verbena'), hp - np.stack([np.cos(a), np.sin(a), a * 0], 1) * hs[:, None] * .8 + hd * hs[:, None] * .20, np.stack([np.cos(a), np.sin(a), a * 0 + .05], 1), hd, hs * 1.6, v, g, .12, .10, tap=(1, 1, 1), res=L3(st, st.pick((2, 2), (3, 3), (3, 3)), (2, 2), (2, 2)), dark=1))
    m = int(st.pick(480, 360, 1) * L3(st, 1, .36, .10)); p = np.c_[g.uniform(-1.02, 1.02, (m, 2)), np.full(m, -.02)]; hh = .5 + .5 * vnoise(p, 1.4, 3, 2); o.append(grassblades(st, g, p, .56 * g.uniform(.35, 1.1, m) * (.55 + .7 * hh), .010 * L3(st, 1, 2., 4.), .25, .32, 3, .06, np.full(m, .25))); return join(o)
@asset('Mushrooms', GR, 'เห็ดโคน')
def mushrooms(st):
    """termite mushrooms (het khon) in the rains: grey-brown caps with a dark pointed boss, pale silky rim that splits when the cap opens, long white stems, young ones like small spears;
    they come in a loose troop out of bare red soil among dead leaves and tufts of moss"""
    if st.k == 'S': return A_.mushrooms(st)
    g = rng(439); o = []; n = L3(st, st.pick(13, 13, 1), 9, 6); k = L3(st, 22, 11, 6); x = np.linspace(-1, 1, k); X, Y = np.meshgrid(x, x, indexing='ij'); a = np.arctan2(Y, X); m = np.maximum(np.abs(X), np.abs(Y)); ra = .235 * (1 + .22 * vnoise(np.stack([np.cos(a), np.sin(a), a * 0], -1).reshape(-1, 3), 1.6, 3, 2).reshape(X.shape)); q = np.stack([m * np.cos(a) * ra, m * np.sin(a) * ra, m * 0], -1); hz = lambda p: .020 * vnoise(np.asarray(p) * [1, 1, 0], 9., 4, 3) + .006
    Z = np.where(m > .98, -.012, hz(q.reshape(-1, 3)).reshape(X.shape) * np.clip((1 - m) * 4, 0, 1) + .002); b = grid(np.dstack([q[..., :2], Z]), 'soil'); b = b if normals(b)[:, 2].sum() > 0 else b.flip(); o.append(b.tint(lambda v: (.62 + 9 * np.clip(v[:, 2], -.02, .03))[:, None] * np.ones(3)))
    for i in range(n):
        a = i * 2.39996 + g.normal(0, .3); d = .165 * math.sqrt((i + .15) / n) * g.uniform(.8, 1.15); p = np.array([math.cos(a) * d, math.sin(a) * d, 0]); s = g.uniform(.5, 1.1) if i else 1.25; young = i % 4 == 2; old = i % 5 == 3; r = .034 * s * (.42 if young else 1.12 if old else 1); h = .092 * s * (.72 if young else 1); ns = L3(st, 26, 12, 7)
        cap = [(.002, .52), (.07, .47), (.17, .34), (.38, .24), (.66, .13), (.90, .02), (1., -.05), (.95, -.08)] if not young else [(.002, 1.7), (.18, 1.45), (.50, .95), (.82, .35), (1., -.25), (.86, -.45)]
        if old: cap = [(u, w - .22 * u ** 2 + .30 * u ** 5) for u, w in cap]
        if st.lod: cap = cap[::2] + cap[-1:]
        c_ = np.linspace(0, 2 * np.pi, ns + 1)[:-1]; ph = g.uniform(0, 6); wob = 1 + .05 * np.sin(c_ * 2 + ph) + .03 * np.sin(c_ * 5 + ph * 2); sl = np.zeros(ns)
        if not young and st.lod == 0: sl[g.choice(ns, 3 if old else 2, replace=False)] = 1
        G_ = np.stack([np.stack([np.cos(c_) * u * r * (1 + (wob - 1) * u) * (1 - sl * .30 * (u > .6)), np.sin(c_) * u * r * (1 + (wob - 1) * u) * (1 - sl * .30 * (u > .6)), (w + .05 * u * np.sin(c_ * 3 + ph)) * r], 1) for u, w in cap]); c = grid(G_, 'limewash', wv=True); c = c if normals(c)[np.argmax(c.v[:, 2]), 2] > 0 else c.flip(); u = np.clip(np.hypot(c.v[:, 0], c.v[:, 1]) / r, 0, 1.1); an = np.arctan2(c.v[:, 1], c.v[:, 0]); c.c = cramp(u, st.pick([(0, '#3a2f28'), (.12, '#5b4a3e'), (.40, '#8d7a68'), (.82, '#bcab95'), (1, '#d9ccb8')], [(0, '#2a201b'), (.4, '#4c3e34'), (1, '#7c6d5c')], [(0, '#ffffff'), (1, '#ffffff')])) ** 2. * (1 + .13 * np.sin(an * 17 + ph) * (u > .2) + .08 * np.sin(an * 7 + ph))[:, None]
        mg = L3(st, 32, 10, 6); f = np.linspace(0, 2 * np.pi, mg + 1)[:-1]; fr = np.where(np.arange(mg) % 2, .0, .06) * r; zr = -.05 if not young else -.42; gi = grid(np.stack([np.stack([np.cos(f) * r * u_, np.sin(f) * r * u_, z_ * r - fr * e_], 1) for u_, z_, e_ in ((.93, zr, .3), (.55, zr + .07, 1), (.14, zr + .12, .6))]), 'limewash', wv=True); gi = gi if normals(gi)[:, 2].sum() < 0 else gi.flip(); gi = gi.tint(st.pick((.52, .42, .32), (.18, .13, .10), 1)); tilt = g.normal(0, 7, 2) + (st.pick(0, 16, 0) * g.normal(0, 1, 2)); z0 = float(hz(p[None])[0])
        t = np.linspace(0, 1, L3(st, 7, 4, 3)); bend = g.normal(0, .10, 2) * h; S = p + np.stack([bend[0] * (1 - t) ** 2, bend[1] * (1 - t) ** 2, z0 - .012 + t * (h + .012)], 1); o.append(ptube(S, r / (.42 if young else 1) * np.interp(t, [0, .15, .5, 1], [.22, .19, .145, .16]) * (.95 + .1 * g.random()), st.n(10, 5), 'limewash', np.array(st.pick((.66, .59, .47), (.30, .25, .19), 1)) * np.interp(t, [0, .25, 1], [.45, .85, 1])[:, None])); o.append((c + gi).rot('x', tilt[0]).rot('y', tilt[1]).mv(*(S[-1] - [0, 0, .02 * r])))
    m = int(120 * L3(st, 1, .4, 0)); a, r = g.uniform(0, 6.28, m), .245 * np.where(np.arange(m) % 3, g.uniform(.84, 1.06, m), np.sqrt(g.random(m))); q = np.stack([np.cos(a) * r, np.sin(a) * r, a * 0], 1); q[:, 2] = hz(q) - .002; o.append(cards(st, 'tuft', q, nz(UP + g.normal(0, .35, (m, 3))), g.normal(0, 1, (m, 3)) * [1, 1, .1], g.uniform(.022, .050, m), gtone(st, g, m), g, res=(2, 2), tap=(1, 1, 1)))
    o += [fallen(st, g, 34, .05, .27, ['dead1', 'dead4', 'dead3'], .058, .012), fallen(st, g, 5, .14, .25, ['dead2'], .10, .014)]; return join(o)
@asset('MossPatch', GR, 'มอสส์')
def mosspatch(st):
    """cushions of moss on the floor of the cloud forest: round pads of different height that flow together, frayed outline of single shoots, yellow-green crowns, dark hollows, dead leaves, little ferns"""
    if st.k == 'S': return A_.mosspatch(st)
    g = rng(433); k = L3(st, 48, 22, 10); x = np.linspace(-1, 1, k); X, Y = np.meshgrid(x, x, indexing='ij'); a = np.arctan2(Y, X); m = np.maximum(np.abs(X), np.abs(Y)); cs = np.stack([np.cos(a), np.sin(a), a * 0], -1).reshape(-1, 3); rim = (.78 + .34 * vnoise(cs, 1.5, 3, 2) + .10 * vnoise(cs, 6., 8, 2)).reshape(X.shape); S = rim[..., None] * np.stack([m * np.cos(a), m * np.sin(a)], -1) * np.array([.66, .52]); f = np.zeros(X.shape); N = 44; cu = np.stack([g.uniform(-.62, .62, N), g.uniform(-.48, .48, N)], 1); cr = g.uniform(.06, .17, N); ch = cr * g.uniform(.28, .50, N)
    for c, r, h in zip(cu, cr, ch): f = np.maximum(f, h * np.sqrt(np.clip(1 - (np.hypot(S[..., 0] - c[0], S[..., 1] - c[1]) / r) ** 2, 0, 1)))
    q = np.dstack([S, S[..., :1] * 0]).reshape(-1, 3); f = f + .012 * vnoise(q, 11., 5, 3).reshape(X.shape) + .006 * vnoise(q, 34., 6, 2).reshape(X.shape); Z = np.where(m > .985, -.02, (f + .010) * np.clip((1 - m) * 5, 0, 1) - .004); p = grid(np.dstack([S, Z]), 'mossbed'); p = p if normals(p)[:, 2].sum() > 0 else p.flip(); hh = np.clip(p.v[:, 2] / .065, 0, 1); pt = vnoise(p.v * [1, 1, 0], 3.2, 7, 2).reshape(-1, 1); p.c = p.c * st.pick(lerp((.44, .50, .40), (1.06, 1.06, .74), hh) * (1 + .18 * pt), lerp((.40, .36, .30), (.92, .84, .66), hh), 1); o = [p]
    n = int(st.pick(420, 200, 1) * L3(st, 1, .3, 0))
    if n: i = g.choice(np.flatnonzero(p.v[:, 2] > .006), n); z = p.v[i, 2] / .065; o.append(cards(st, 'tuft', p.v[i] - UP * .004, nz(UP + g.normal(0, .35, (n, 3))), g.normal(0, 1, (n, 3)) * [1, 1, .1], g.uniform(.022, .050, n), gtone(st, g, n) * (.70 + .45 * np.clip(z, 0, 1))[:, None], g, .1, .1, tap=(1, 1, 1), res=(2, 2)))
    n = int(st.pick(190, 130, 1) * L3(st, 1, .35, 0))                          # single shoots creep over the edge
    if n: b = g.uniform(0, 6.28, n); rr = .78 + .34 * vnoise(np.stack([np.cos(b), np.sin(b), b * 0], 1), 1.5, 3, 2); e = np.stack([np.cos(b) * .66 * rr, np.sin(b) * .52 * rr, b * 0], 1) * g.uniform(.86, 1.05, n)[:, None]; o.append(cards(st, 'tuft', e + [0, 0, .001], nz(nz(e) * .9 + UP * .55 + g.normal(0, .3, (n, 3))), UP + g.normal(0, .5, (n, 3)), g.uniform(.030, .065, n), gtone(st, g, n) * .8, g, .1, .1, tap=(1, 1, 1), res=(2, 2)))
    o.append(fallen(st, g, 16, .05, .55, ['dead1', 'dead4', 'dead3'], .075, .045))
    if st.lod == 0: b = np.array([[.16, .08], [-.28, -.14], [.34, -.20], [-.05, .30]]); o.append(ferns(st, np.c_[b, np.full(4, .02)], UP, st.pick(.15, .13, 1), g, 6))
    return join(o)
def ripe(st, q, H, foot=(.62, .86, .40), top=(1.34, 1.18, .86), z0=.10, z1=.50):
    """ripe rice dries from the head down: straw gold above, a last green only near the foot"""
    z = q.v[:, 2] / H + .10 * vnoise(q.v, 3.1, 5, 2); a, b = st.pick(foot, (.52, .58, .40), 1), st.pick(top, (.92, .86, .74), 1); q.c = np.clip(q.c * lerp(a, b, sstep(z0, z1, z)), 0, 1.6); return q
@asset('RicePatch', GR, 'ข้าวในนา 1x1 เมตร')
def rice(st):
    """1 x 1 m of ripening paddy: 5 x 5 clumps, upright narrow blades that turn yellow from below, thin golden panicles of 18 to 24 cm that nod over in one direction, no thicker than a finger"""
    if st.k == 'S': return A_.rice(st)
    g = rng(367); m = 5; X, Y = np.meshgrid(np.arange(m), np.arange(m)); c = (np.stack([X, Y], -1).reshape(-1, 2) + .5) / m - .5 + g.normal(0, .014, (m * m, 2)); q = int(st.pick(26, 22, 1) * L3(st, 1, .36, .14)); n = len(c) * q; f = np.repeat(c, q, 0); a = g.uniform(0, 6.28, n); r = g.uniform(0, .034, n); p = np.c_[f + np.stack([np.cos(a) * r, np.sin(a) * r], 1), np.full(n, -.02)]; H = st.pick(.78, .72, 1)
    o = [grassblades(st, g, p, H * np.where(np.arange(n) % 8 == 3, g.uniform(1.06, 1.22, n), g.uniform(.5, 1.04, n)), st.pick(.0105, .0095, 1) * L3(st, 1, 2., 4.), .16, st.pick(.34, .55, 1), L3(st, 4, 3, 3), 1., None, a + g.normal(0, .4, n))]; o[0] = ripe(st, o[0], H); k = int(len(c) * st.pick(9, 5, 1) * L3(st, 1, .45, .2)); i = g.integers(0, len(c), k); a = np.where(g.random(k) < .65, g.normal(.6, .7, k), g.uniform(0, 6.28, k)); L = H * g.uniform(.86, 1.08, k); gold = np.array(st.pick((1.42, 1.28, 1.08), (.86, .84, .80), 1))
    for j in range(k):
        b = arcpath(np.r_[c[i[j]] + [math.cos(a[j]) * .02, math.sin(a[j]) * .02], 0.], a[j], 1.48, st.pick(1.75, 2.3, 1) * g.uniform(.8, 1.2), L[j] * 1.18, 9, 3.4)
        if st.lod < 2: o.append(ripe(st, ribbons('strapdry', b[None, ::2], np.array([[-math.sin(a[j]), math.cos(a[j]), 0]]), .0046, np.ones((1, 3)) * g.uniform(.9, 1.1)), H))
        o.append(panicle(st, g, b, .040 * L3(st, 1, 1.25, 1.7), .66).tint(gold * g.uniform(.76, 1.06)))
    return join(o)
@asset('RootsCreeping', GR, 'รากไม้เลื้อยคลุมพื้น')
def creeping(st):
    """surface roots of the big trees at Wat Umong: eight separate roots, 6 to 18 cm thick at the tree (back edge, y = +1.6) and 2 cm at the end, winding forward over 2.5 to 4 m; they fork, climb over each other,
    dive under the earth for a hand's breadth and come up again; dry leaves lie caught against them"""
    if st.k == 'S': return A_.creeping(st)
    seed = 443; g = rng(seed); R = []; N = st.pick(8, 9, 1); step = L3(st, .080, .16, .34); r0s = np.array([.088, .046, .066, .034, .078, .052, .030, .060, .042])[:N]; ordr = np.argsort(-r0s); xs = np.linspace(-1.05, 1.05, N)[rng(3).permutation(N)]
    def run(p, a0, L, r, r1, depth, zs=None):
        """one root: heading that swings in two slow waves, radius with knots, height: half in the earth, one or two dives, over the roots that lie there already"""
        n = max(5, int(round(L / .05))); s_ = np.linspace(0, L, n); w1, w2 = g.uniform(1.1, 2.0), g.uniform(.45, .8); a = a0 + g.uniform(.32, .62) * np.sin(s_ * 2 * np.pi / w1 + g.uniform(0, 6.28)) + g.uniform(.12, .30) * np.sin(s_ * 2 * np.pi / w2 + g.uniform(0, 6.28)); a = a - (a[0] - a0) * np.exp(-s_ / .2); a = np.clip(a, -np.pi / 2 - 1.35, -np.pi / 2 + 1.35); d = L / (n - 1); q = np.zeros((n, 3)); q[:, :2] = p[:2] + np.r_[[[0, 0]], np.cumsum(np.stack([np.cos(a[1:]), np.sin(a[1:])], 1) * d, 0)]; t = s_ / L; rr = r + (r1 - r) * t ** .8; rr = rr * (1 + .10 * np.sin(s_ * 9 + g.uniform(0, 6)) + .06 * np.sin(s_ * 23 + g.uniform(0, 6)))
        z = rr * (.34 + .30 * np.sin(s_ * 4.1 + g.uniform(0, 6)))
        for _ in range(int(g.integers(1, 3)) if L > 1.2 else 0): c = g.uniform(.30, .92) * L; z = z - (rr * 2.1 + .012) * np.exp(-((s_ - c) / g.uniform(.08, .17)) ** 4)
        z = z - 2.4 * r * np.clip(1 - s_ / .16, 0, 1) ** 1.5 if zs is None else zs + (z - zs) * sstep(0, .22, s_); z = z - (rr * 1.6 + .01) * sstep(.90, 1., t)
        for Q, W in R if zs is None or depth < 3 else []:                     # climbs over what lies in its way
            dd = np.linalg.norm(q[:, None, :2] - Q[None, :, :2], axis=2); j = dd.argmin(1); d_ = dd[np.arange(n), j]; reach = W[j] + rr; h = (Q[j, 2] + (W[j] + rr) * .80) * (1 - sstep(.55, 2.3, d_ / reach)); k = (h > z) & (Q[j, 2] > -W[j]) & (s_ > (.12 if zs is None else .20)); z = np.where(k, np.minimum(h, 1.5 * rr + .055), z)
        for _ in range(3): z[1:-1] = (z[:-2] + 2 * z[1:-1] + z[2:]) / 4
        q[:, 2] = z; R.append((q, rr)); me = len(R) - 1
        if depth < 2 and st.lod < 2 or depth < 1:
            for _ in range((3 if r > .05 else 2) if depth == 0 else int(g.integers(0, 2))):
                j = int(g.uniform(.22, .74) * n); b = a[j] + g.choice([-1, 1]) * g.uniform(.45, .95); run(q[j], np.clip(b, -np.pi / 2 - 1.3, -np.pi / 2 + 1.3), (L - s_[j]) * g.uniform(.45, .85) + .15, rr[j] * g.uniform(.45, .66), .008, depth + 1, z[j])
    for i in ordr: run(np.array([xs[i], 1.62, 0.]), -np.pi / 2 - xs[i] * .28 + g.normal(0, .30), 2.5 + 1.35 * (r0s[i] - .03) / .058 * g.uniform(.8, 1.05), r0s[i] * g.uniform(.95, 1.08), .011, 0)
    o = []; hi, lo = np.array(st.pick((1.12, .92, .78), (.62, .60, .56), 1)), np.array(st.pick((.62, .49, .39), (.30, .28, .26), 1))
    for i, (q, rr) in enumerate(R):
        if st.lod == 2 and rr[0] < .022: continue
        L = np.r_[0, np.linalg.norm(np.diff(q, axis=0), axis=1).cumsum()]; m = max(4, int(round(L[-1] / (step * (1 if rr[0] > .03 else .8))))); u = np.linspace(0, L[-1], m); P = np.stack([np.interp(u, L, q[:, c]) for c in range(3)], 1); r_ = np.interp(u, L, rr); ns = int(np.clip(round((5 + 85 * rr[0]) / (1, 1.6, 2.6)[st.lod]), 3, 12)); th = np.arange(ns) / ns * 2 * np.pi; ph = g.uniform(0, 6.28); rel = 1 + .11 * np.sin(2 * th[None] + ph + 2.2 * u[:, None]) + .07 * np.sin(3 * th[None] + 5 * u[:, None]) + g.normal(0, .025, (m, ns)); t_ = np.clip(.52 + .60 * vnoise(P, 2.1, seed + i, 3) + g.normal(0, .06), 0, 1)[:, None]; pt = ptube(P, r_[:, None] * rel, ns, 'barkfig', lo + (hi - lo) * t_); up_ = np.clip((pt.v[:, 2] + .01) / .06, 0, 1); pt.c = pt.c * (.58 + .42 * up_)[:, None]; mo = sstep(.15, .55, vnoise(pt.v, 1.6, seed + 60, 2)) * up_ * st.pick(.35, .20, 1); pt.c = pt.c * (1 - mo[:, None] * (1 - np.array((.72, 1.02, .55)))); o.append(pt)
    if st.lod < 2:
        A = [(q, rr) for q, rr in R if rr[0] > .018]; n = L3(st, st.pick(90, 110, 1), 34, 0); j = g.integers(0, len(A), n); P, D = [], []
        for a in j: q, rr = A[a]; k = int(g.uniform(.08, .92) * (len(q) - 1)); sd = nz(np.cross(q[k + 1] - q[k], UP)) * g.choice([-1, 1]); P.append(q[k] * [1, 1, 0] + sd * (rr[k] + g.uniform(.01, .05)) + UP * g.uniform(.008, .030)); D.append(sd)
        P, D = np.array(P), np.array(D); b = g.uniform(0, 6.28, n); dr = np.stack([np.cos(b), np.sin(b), g.uniform(0, .25, n)], 1); z = g.uniform(.08, .17, n); o.append(many(st, ['dead1', 'dead2', 'dead3', 'dead4', 'teak_8'], P - dr * z[:, None] * .5 + UP * .004, dr, nz(UP + D * g.uniform(.1, .7, (n, 1)) + g.normal(0, .12, (n, 3))), z, np.ones((n, 3)) * g.uniform(.55, .95, (n, 1)), g, -.15, -.15, tap=(1, 1, 1), res=L3(st, (3, 2), (2, 2), (2, 2)), dark=1.))
        m = L3(st, st.pick(9, 5, 1), 4, 0); Q = np.array([A[a][0][int(g.uniform(.1, .8) * len(A[a][0]))] for a in g.integers(0, len(A), m)]) * [1, 1, 0] + g.normal(0, .10, (m, 3)) * [1, 1, 0]; o.append(ferns(st, Q[:3] + UP * .01, UP, st.pick(.24, .18, 1), g, 6)); o.append(cards(st, 'tuft', Q[3:], nz(UP + g.normal(0, .2, (m - 3, 3))), g.normal(0, 1, (m - 3, 3)) * [1, 1, .1], g.uniform(.06, .12, m - 3), gtone(st, g, m - 3), g, tap=(1, 1, 1)))
    return join(o)
@asset('IvyWall', GR, 'ไม้เลื้อยเกาะกำแพง 2x2 เมตร')
def ivywall(st):
    """pothos and creeping fig on an old wall (plane y = 0, plant in front of it): three to five stems come up out of the ground, bare and woody at the foot, fork and climb, each to its own height, and
    hold their leaves one by one; the rim is made of single shoot tips, thin and open; one bough has died, its leaves are brown and half of them gone. Every copy inside one model is another plant
    (the count is kept in st), so two patches on the same wall never have the same outline"""
    if st.k == 'S': return A_.ivy(st)
    nr_ = st.__dict__.get('ivy_', 0); st.__dict__['ivy_'] = nr_ + 1; g = rng(359 + 31 * nr_); H_ = st.k == 'H'; W = []; bad = -1
    def climb(x, z, a, l, r, o, d, k=.22):
        """one shoot: x, z foot, a angle from upright, l length, r thickness, o order, d dead or not"""
        m = max(4, int(l / .10)); t = np.linspace(0, 1, m); b = a + np.cumsum(g.normal(0, k / math.sqrt(m), m)) - a * .55 * t; s = l / (m - 1); X = x + np.r_[0, np.cumsum(np.sin(b[1:]) * s)]; Z = z + np.r_[0, np.cumsum(np.cos(b[1:]) * s)]; ok = (np.abs(X) < g.uniform(.95, 1.24)) & (Z < g.uniform(2.10, 2.33)); m = max(int(np.argmin(ok)) if not ok.all() else m, 3); X, Z, b = np.clip(X[:m], -1.24, 1.24), np.minimum(Z[:m], 2.33), b[:m]; W.append((np.stack([X, np.full(m, -.006) - .010 * (3 - o) - r * .5, Z], 1), np.linspace(r, r * (.45 if o < 2 else .3), m), o, d)); return X, Z, b
    n0 = int(g.integers(3, 6)); xs = np.sort(g.uniform(-1.02, 1.02, n0)); hs = g.permutation(np.linspace(.80, 2.55, n0)) * g.uniform(.86, 1.06, n0); bad = int(g.integers(0, n0))
    for i, (x, h) in enumerate(zip(xs, hs)):
        X, Z, b = climb(x, -.05, (g.choice([-1, 1]) if abs(x) < .50 else -np.sign(x)) * g.uniform(.15, .75), h, g.uniform(.006, .012), 0, False, .75); q = int(h / .12)
        for j in range(q):
            e = min(len(X) - 1, 1 + int((len(X) - 1) * (.07 + .93 * (j + g.random() * .6) / q))); sg = 1 if (i + j) % 2 else -1; f = 1 - .55 * e / len(X); d2 = i == bad and j % 5 in (1, 2, 3); X2, Z2, b2 = climb(X[e], Z[e], b[e] + sg * g.uniform(.65, 1.55), g.uniform(.25, .95) * f * (.6 + .3 * h), .0040, 1, d2, .5)
            for c in range(int(g.integers(1, 4))): e2 = int(g.integers(1, len(X2))); climb(X2[e2], Z2[e2], b2[e2] + g.choice([-1, 1]) * g.uniform(.4, 1.1), g.uniform(.12, .38) * f, .0024, 2, d2 or (H_ and g.random() < .10))
    o = []; bk = np.array(st.pick((.52, .43, .32), (.52, .44, .36), 1))
    for P, r, k, d in W:
        if k > L3(st, 2, 1, 0): continue
        o.append(ptube(P[::L3(st, 1, 2, 3)] if len(P) > 5 else P, (r[::L3(st, 1, 2, 3)] if len(P) > 5 else r) * L3(st, 1, 1.3, 2), L3(st, (6, 4, 3)[k], 3, 3), 'barkfig', bk * g.uniform(.75, 1.05) * (1.25 if d else 1)))
    F, D, S_, C_, N_ = [], [], [], [], []                                       # leaves left and right of every shoot, large ones low and inside, small ones at the tips
    for P, r, k, d in W:
        l = np.linalg.norm(np.diff(P, axis=0), axis=1).sum(); step = st.pick(.0180, .0265, 1) * L3(st, 1, 2.2, 6) * (2.2 if d else 1); n = int(l / step + g.random()); t = np.sort(g.random(n)); t = t[(P[0, 2] + t * l > .04 + .20 * g.random(n)) | (k > 0)]; n = len(t)
        if not n: continue
        c = np.stack([np.interp(t * (len(P) - 1), np.arange(len(P)), P[:, j]) for j in range(3)], 1); sd = np.where(np.arange(n) % 2, 1., -1.); a = sd * g.uniform(.0, 1.7, n); z = g.uniform(.030, .068, n) * (1.25 - .60 * t * (k > 0)) * (1 + .6 * (g.random(n) < .08)) * L3(st, 1, 1.5, 2.6) * (.8 if d else 1); F.append(c + np.stack([sd * g.uniform(.2, .8, n) * z * .5, -g.uniform(.004, .034, n), g.uniform(-.1, .5, n) * z], 1)); D.append(np.stack([np.sin(a), -g.uniform(.10, .55, n), -np.cos(a)], 1)); S_.append(z)
        u = np.clip(.5 + .8 * vnoise(c, 1.4, 7, 2) + g.normal(0, .18, n), 0, 1); C_.append((np.array(st.pick((1.20, .86, .58), (.98, .74, .54), 1)) if d else lerp(st.pick((.46, .60, .44), (.46, .60, .46), 1), st.pick((1.02, 1.06, .80), (.80, .98, .70), 1), u)) * g.uniform(.72, 1.12, (n, 1)) * np.ones(3)); N_.append(np.stack([g.normal(0, .30, n), np.full(n, -1.), g.uniform(.05, .75, n)], 1))
    F, D, S_, C_, N_ = [np.concatenate(q) for q in (F, D, S_, C_, N_)]; low = np.clip(F[:, 2] / .5, .55, 1)[:, None]; F[:, 0] = np.clip(F[:, 0], -1.27, 1.27); o.append(cards(st, 'heart', F, nz(D), nz(N_), S_, C_ * low, g, .16, -.12, 1., (1, 1, 1), res=(2, 2), dark=.80, sad=.10)); p = join(o); p.v[:, 1] = np.minimum(p.v[:, 1], -.003 - .003 * g.random(len(p.v))); return p
@asset('GrassTuft_B', GR, 'กอหญ้าคา')
def cogon(st):
    """tuft of cogon grass (ya kha), photographs kha1 to kha4 (kha3 from the botanic garden in Mae Rim): long upright blades, dry ones at the foot; two or three shoots flower: a thin stalk with a slim
    feathery straw-coloured head of 10 to 14 cm, hardly a centimetre wide, bending over with the wind. The plume is three crossed strips near by, one farther off, none in the distance"""
    if st.k == 'S': return A_.grass_b(st)
    g = rng(307); n = int(st.pick(430, 400, 1) * L3(st, 1, .38, .17)); a, r = g.uniform(0, 6.28, n), st.pick(.17, .21, 1) * np.sqrt(g.random(n)); p = np.stack([np.cos(a) * r, np.sin(a) * r * .85, np.full(n, -.012)], 1); h = st.pick(.70, .74, 1) * g.beta(2.2, 1.6, n) * (1.12 - .45 * r / .17) + .10
    old = g.random(n) < st.pick(.17, .62, 1); az_ = a + g.normal(0, .7, n); W = st.pick(.0098, .0090, 1) * L3(st, 1, 1.75, 2.7); o = []; H_ = st.k == 'H'
    for k, dry, tt in ((~old, 0, st.pick((.90, 1.14, .70), (.62, .92, .84), 1)), (old, 1, st.pick((1.00, 1.04, .88), (1.10, 1.28, 1.80), 1))): q = grassblades(st, g, p[k], h[k] * (.66 if dry else 1), W, (.20 if not H_ else .30) if not dry else .55, st.pick(.44, .74, 1), L3(st, 6, 4, 3), dry * (not H_), None, az_[k]); q.c = np.clip(q.c * np.array(tt) * (st.pick(.55, .72, 1) + st.pick(.45, .28, 0) * np.clip(q.v[:, 2] / .22, 0, 1))[:, None], 0, st.pick(1.4, 2.4, 1)); o.append(q)          # upright fresh blades, straw-coloured dead ones low between them, dark at the foot
    if H_: g = rng(309); m = int(120 * L3(st, 1, .4, .25)); a = g.uniform(0, 6.28, m); r = .10 + .17 * g.random(m) ** .8; q = grassblades(st, g, np.stack([np.cos(a) * r, np.sin(a) * r, np.full(m, -.012)], 1), g.uniform(.14, .34, m), W, .95, .9, L3(st, 4, 3, 3), 0, None, a + g.normal(0, .8, m)); q.c = np.clip(q.c * np.array((1.0, 1.16, 1.6)) * g.uniform(.6, 1.1), 0, 2.2); q.v[:, 2] = np.maximum(q.v[:, 2], -.012 + .02 * g.random(len(q.v)) * (q.v[:, 2] < 0)); o.append(q)      # fallen thatch round the foot, so that the tuft does not stand on a point
    if st.lod == 2: return join(o)
    g = rng(312); K = L3(st, 8, 5, 3); wind = .7                                # two flower heads of different height on straws of 4 mm: the taller just clears the blades, the lower sits among them
    for i, (H, L) in enumerate(((.93, .150), (.70, .105))[:L3(st, 2, 1, 0)]):
        b = g.uniform(0, 6.28); r0 = .10 * math.sqrt(g.random()); f = np.array([math.cos(b) * r0, math.sin(b) * r0, -.01]); H = H * g.uniform(.95, 1.05); az = wind + g.normal(0, .55); e0 = math.radians(g.uniform(72, 84)); P = arcpath(f, b, e0, .16, H * .55, 3); d = P[-1] - P[-2]; e1 = math.atan2(d[2], math.hypot(d[0], d[1])); Q_ = arcpath(P[-1], az, max(e1, 1.30), g.uniform(.45, .8), H * .45, K, 1.7); S = np.concatenate([P[:-1], Q_])
        o.append(cellube(S, np.linspace(.0024, .0014, len(S)) * L3(st, 1, 1.8, 1), L3(st, 5, 3, 3), 'strapdry', 1, np.array(st.pick((1.15, 1.22, .95), (.82, .80, .70), 1)) * g.uniform(.92, 1.02)))
        t = Q_[-1] - Q_[-2]; q = arcpath(Q_[-1] - nz(t) * .012, az, math.atan2(t[2], math.hypot(t[0], t[1])), g.uniform(.45, .80), L, L3(st, 7, 3, 2), 1.3); c = 'kha3'; T = nz(q[-1] - q[0]); X = ortho(np.array([[math.cos(b * 3), math.sin(b * 3), .1]]), T[None])[0]; Y = np.cross(T, X); w = st.pick(.040, .023, 1) * L / .15
        for k in range(L3(st, 3, 1, 0)): u = b + k * math.pi / 3; o.append(ribbons(c, q[None], (X * math.cos(u) + Y * math.sin(u))[None], w * L3(st, 1, 1.3, 1), np.ones((1, 3)) * np.array(st.pick((1.10, 1.04, .94), (.58, .55, .48), 1)) * g.uniform(.94, 1.04), ur=(1, -1)[(i + k) % 2] * 1.06))
    return join(o)
# ------------------------------------------------------------------ dead wood and leaves on the ground
@asset('DeadTree_B', GR, 'ต้นไม้ตายหักโค่น')
def snagged(st):
    """trunk that broke in a storm: solid, no hollow, one short stub, the break slanting and splintered; the broken top lies beside it"""
    if st.k == 'S': return A_.dead_b(st)
    seed = 217; g = rng(seed); H = st.pick(3.5, 3.9, 1); sp = spine(st, H, 9, (.42, .18), st.pick(.07, .12, 1), 1.2); vx = st.pick(.045, .050, 1) * L3(st, 1, 2.2, 4.6); t = np.linspace(0, 1, 9); runs = [(sp, .40 * np.interp(t, [0, .2, 1], [1.16, .95, .74]))] + rootrun(g, .46, 9, st.pick(3.4, 4.2, 1), .60, .30, wig=.7, seg=10) + [(sp[5] + np.array([[0, 0, 0], [.32, -.16, .10], [.58, -.30, .30]]), np.array([.16, .125, .105]))]; M = [(np.float32(P), np.float32(r)) for P, r in runs]; kk = [max(.5 * float(np.max(r)), vx * 1.2) for _, r in runs]; ax_ = sp[-1, :2]
    def f(p):
        d = np.full(len(p), 9., np.float32)
        for (P, r), k in zip(M, kk):
            j = np.flatnonzero(((p > (P - r[:, None]).min(0) - vx * 8 - k) & (p < (P + r[:, None]).max(0) + vx * 8 + k)).all(1))
            if not len(j): continue
            q = p[j]; e = np.full(len(q), 9., np.float32)
            for a, b, ra, rb in zip(P[:-1], P[1:], r[:-1], r[1:]): ba = b - a; l = float(ba @ ba) + 1e-9; pa = q - a; u = np.clip(pa @ ba / l, 0, 1); e = np.minimum(e, np.sqrt(((pa - u[:, None] * ba) ** 2).sum(1)) - (ra + (rb - ra) * u))
            d[j] = SDF.smin(d[j], e, k)
        x, y = p[:, 0] - ax_[0], p[:, 1] - ax_[1]; spl = np.abs(((x * 5.2 + y * 2.1 + .6 * np.sin(y * 9)) % 1) - .5) + .6 * np.abs(((y * 6.1 - x * 1.7) % 1) - .5); rim = H - .62 - 1.15 * x + .35 * y + .42 * (spl - .35); return np.maximum(np.maximum(d, p[:, 2] - rim), -.12 - p[:, 2]).astype(np.float32)       # the break falls away to one side, long splinters stand along the grain
    lo, hi = np.array((-2.6, -2.6, -.15)), np.array((2.6, 2.6, H + .8)); w = solid(SDF.mesh(f, lo, hi, vx, 'barkfig')); w = barkuv(w, runs, 'barkfig', .035 * L3(st, 1, .6, .2), 9, barktint(st, seed, st.pick(.35, .8, 1), 1.6, st.pick((.92, .86, .78), (.85, .85, .85), 1))); n = normals(w); top = sstep(.35, .75, n[:, 2]) * sstep(H - 1.5, H - .9, w.v[:, 2]); w.c = w.c * lerp(np.ones(3), np.array(st.pick((1.10, .90, .66), (.80, .66, .52), 1)), top); o = [w]; P, r = runs[-1]; o.append(snag(P[-1], P[-1] - P[-2], r[-1] * .97, g, 'barkfig', st))
    lg = np.array([[-2.9, -1.5, .20], [-1.7, -1.7, .24], [-.3, -1.65, .25], [1.0, -1.45, .20], [2.0, -1.0, .13], [2.7, -.5, .22]]); lp = catmull(np.c_[lg, np.linspace(.27, .10, 6)], 5); bc = np.array(st.pick((.80, .76, .68), (.72, .70, .66), 1)); o += [ptube(lp[:, :3], lp[:, 3] * (1 + .10 * vnoise(lp[:, :3], 1.1, 4, 2)), st.n(18, 6), 'barkfig', bc), snag(lp[0, :3], lp[0, :3] - lp[1, :3], lp[0, 3], g, 'barkfig', st), snag(lp[-1, :3], lp[-1, :3] - lp[-2, :3], lp[-1, 3], g, 'barkfig', st)]
    for i in range(st.pick(5, 7, 1)): k = int(g.integers(4, len(lp) - 3)); d = nz(np.array([g.normal(0, .5), g.normal(0, .8), g.uniform(.35, 1)])); L = g.uniform(.4, 1.3); u = np.linspace(0, 1, 6)[:, None]; q = lp[k, :3] + d * u * L + wander(g, 6, .08 * L); o += [ptube(q, lp[k, 3] * np.linspace(.42, .20, 6), st.n(7, 4), 'barkfig', bc), snag(q[-1], q[-1] - q[-2], lp[k, 3] * .2, g, 'barkfig', st)]
    o.append(shelf(st, trunkskin(sp, lambda z, a: a * 0 + .40), g, st.pick(8, 14, 1), .5, H - 1.6, st.pick(.12, .13, 1))); k = np.linspace(4, len(lp) - 6, st.pick(5, 9, 1)).astype(int); o.append(ferns(st, lp[k, :3] + UP * (lp[k, 3] * .85)[:, None], UP, .42, g, 7)); a = g.uniform(0, 6.28, 7); o.append(ferns(st, np.stack([np.cos(a) * .95, np.sin(a) * .95, a * 0], 1), UP, .55, g, 7))
    if st.k == 'H': T = Tree(st, 1); T.path(sp); T.r = np.asarray(runs[0][1]); T.broken = []; o.append(cloak(st, w, T, 190, seed, H - .9, .1, .1, .42, .06, (.02, .13)))
    if st.lod == 0: o.append(fallen(st, g, 60, .8, 2.8, ['dead1', 'dead2', 'dead4'], .15))
    return join(o)
@asset('LeafLitter', GR, 'ใบไม้ร่วง 2x2 เมตร')
def leafbed(st):
    """dry leaves as they lie: flat on the ground, close in the middle, towards the rim one by one; nothing higher than 3 cm but a few curled ones"""
    if st.k == 'S': return A_.litter_(st)
    g = rng(431); n = int(st.pick(430, 520, 1) * L3(st, 1, .36, .10)); a = g.uniform(0, 6.28, n); ring_ = np.stack([np.cos(a), np.sin(a), a * 0], 1); q = 1.12 * (1 + .30 * vnoise(ring_, 1.1, 5, 2)) * np.where(np.arange(n) % 5 == 0, g.uniform(.62, 1.12, n), g.random(n) ** .66 * .86); P = ring_ * q[:, None]; P[:, :2] = np.clip(P[:, :2], -1.22, 1.22); cs = ['dead1', 'dead2', 'dead3', 'dead4']; k = g.choice(4, n, p=st.pick((.40, .18, .17, .25), (.42, .22, .16, .20), 1)); z = np.array([.12, .17, .12, .13])[k] * g.uniform(.6, 1.2, n) * L3(st, 1, 1.45, 2.3); P[:, 2] = .003 + .013 * g.random(n) * np.clip(1.25 - q, .1, 1); b = g.uniform(0, 6.28, n); d = np.stack([np.cos(b), np.sin(b), a * 0], 1); nr = nz(UP + g.normal(0, .055, (n, 3))); c = np.ones(3) * g.uniform(.60, 1.05, (n, 1)) * (1 + g.normal(0, .06, (n, 3))); o = []
    for i, nm in enumerate(cs): j = k == i; o.append(cards(st, nm, (P - d * z[:, None] * .5)[j], d[j], nr[j] * g.choice([-1., 1.], (j.sum(), 1)), z[j], c[j], g, .035, .05, tap=(1, 1, 1), res=L3(st, (3, 3), (2, 2), (2, 2)), dark=.95))
    m = L3(st, st.pick(16, 24, 1), 9, 3); b = g.uniform(0, 6.28, m); r = .70 * np.sqrt(g.random(m)); o.append(cards(st, 'strewn', np.stack([np.cos(b) * r, np.sin(b) * r, .003 + .002 * g.random(m)], 1), np.stack([-np.sin(b), np.cos(b), b * 0], 1), UP + g.normal(0, .01, (m, 3)), g.uniform(.24, .36, m), np.ones(3) * g.uniform(.6, .95, (m, 1)), g, .0, .0, tap=(1, 1, 1), res=(2, 2), dark=1)); q = join(o); q.v[:, 2] = .028 * np.tanh(np.maximum(q.v[:, 2], .002) / .028); o = [q]
    m = L3(st, st.pick(15, 24, 1), 5, 0); b = g.uniform(0, 6.28, m); r = 1.0 * np.sqrt(g.random(m)); e = g.uniform(0, 6.28, m)
    if m: o.append(many(st, cs, np.stack([np.cos(b) * r, np.sin(b) * r, b * 0 + .008], 1), np.stack([np.cos(e), np.sin(e), b * 0 + .10], 1), nz(UP + g.normal(0, .10, (m, 3))), g.uniform(.09, .14, m), np.ones(3) * g.uniform(.8, 1.1, (m, 1)), g, -.22, -.42, tap=(1, 1, 1), res=L3(st, (4, 4), (3, 3), (2, 2)), dark=.9))         # curled up at the rims
    for i in range(st.pick(7, 13, 1) if st.lod == 0 else 0): a = g.uniform(0, 6.28); c = np.r_[g.uniform(-.75, .75, 2), .010]; L = g.uniform(.15, .45); q = c + np.array([math.cos(a), math.sin(a), 0]) * np.linspace(-.5, .5, 6)[:, None] * L + wander(g, 6, .02) * [1, 1, .1]; q[:, 2] = np.clip(q[:, 2], .006, .018); o.append(ptube(q, np.linspace(.005, .0025, 6), 5, 'barkfig', np.full(3, .6)))
    q = join(o); q.v[:, 2] = np.maximum(q.v[:, 2], .002); return q
"""thong kwao (Butea monosperma), the flower of Chiang Mai province and of its university; photographs from Commons: a small crooked tree, trunk bent like an S, grey-brown and finely cracked, forks at 2 m into gnarled limbs that
open like a vase; from January to March without a leaf, the outer twigs set with dense clusters of orange-vermilion claw flowers in dark brown velvet cups; the inner limbs stay bare and dark; flowers lie on the ground"""
@asset('ThongKwao', GR, 'ต้นทองกวาว')
def thongkwao(st):
    if st.k == 'S': return A_.flame(st)                                         # stand-in until the stylish one is drawn
    seed = 151; g = rng(seed); sp = catmull(np.array([(0, 0, -.12), (.05, .02, .30), (.21, .06, .78), (.33, .03, 1.22), (.24, -.07, 1.66), (.05, -.08, 2.04), (-.04, -.02, 2.42)]) * [st.pick(1, 1.25, 1), 1, 1], 2); B = crownof(rng(24), 25, 3.9, 9.6, [(0, 2.5), (.3, 3.7), (.6, 4.0), (.85, 3.2), (1, 1.7)], 1.10, .92, inner=.22, jz=.3, a0=1.1); pr = fan(g, 5, 1.35, 4.3, .5, .28, .5)
    T, C, w = spread(st, seed, sp, B, 5, .62, 'barkteak', .235, 1.7, .0050, .036, 13., .23, .27, .70, .20, .46, .17, .8, .30, rootrun(g, .26, 7, 3., .34, .34), .022, (.12, .7), st.pick((.58, .54, .51), (.66, .64, .62), 1), (4, .022, .07), low=-.35, rmin=.036, lim0=L3(st, .0030, .0024, .0020), prim=pr, prise=1.25, fat=(.45, .42), hd=.8, order2=.6); o = [w]; X, q = deadboughs(st, T, B, rimboughs(B, rng(9), 4), seed, .7) if st.k == 'H' else (None, Part()); o.append(q)
    p, d = leafspots(T, .012, st.pick(26000, 22000, 1), jit=.05, tipw=9.); kp = np.sort(np.unique(np.floor(p / L3(st, .135, .42, .64)).astype(int), axis=0, return_index=True)[1]); p, d = p[kp], d[kp]; _, ou, dn = near(p, C); g = rng(seed + 77); cx = np.array([*np.median(C[:, :2], 0), 5.4]); rel = np.linalg.norm((p - cx) / [4.4, 4.4, 4.6], axis=1); ok = (rel > .52 + .16 * g.random(len(p))) & (dn > .45)
    if X is not None: ok &= (np.linalg.norm(p[:, None] - X[None, :, :3], axis=2) > X[None, :, 3]).all(1)
    if st.lod == 0:                                                            # no cluster without a twig: the drawn wood must pass near its foot
        q = w.f[w.f[:, 0] >= 0]; a = w.v[q[:, 0]].astype(np.float32); b = (w.v[q].mean(1) * 2 - a).astype(np.float32); W_ = np.concatenate([a, b, (a + b) / 2]); W_ = W_[W_[:, 2] > 1.5]; W_ = W_[np.unique(np.floor(W_ / .07).astype(int), axis=0, return_index=True)[1]]; far0 = np.array([np.sqrt(((W_ - x) ** 2).sum(1).min()) for x in p.astype(np.float32)]); ok &= far0 < .24
    p, d, ou = p[ok], d[ok], ou[ok]; n = len(p); fl = vnoise(p, .55, seed + 2, 2) + g.normal(0, .12, n) > st.pick(-.34, .22, 1); lf = ~fl & (g.random(n) < st.pick(-1, .72, 0)); y = nz(UP * .80 + ou * .60 + d * .55 + g.normal(0, .26, (n, 3))); s = .36 * L3(st, 1, 1.95, 3.20) * g.uniform(.66, 1.26, n); c = tone(st, g, p, s * s * .3, seed, .6, st.pick((1.10, 1.04, 1.0), (.72, .66, .62), 1), st.pick((1.32, 1.24, 1.18), (1.0, .92, .86), 1), k=.35, var=.10, yellow=0, warm=.05); far_ = TN.names('buC') if st.lod else [f'buF{q}' for q in st.pick((1, 1, 2, 2, 3, 3, 4, 4, 4), (1, 2, 3, 4), 1)]; ph = g.uniform(0, 3.14, n)      # a third of the twig ends is still in bud
    for i in range(L3(st, 2, 2, 1)): u_ = ortho(np.tile([.31, .95, .05], (n, 1)), y); v_ = np.cross(y, u_); f = ph + i * np.pi / L3(st, 2, 2, 1); nr = np.cos(f)[:, None] * u_ + np.sin(f)[:, None] * v_; o.append(many(st, far_, (p - y * s[:, None] * L3(st, .45, .40, .40))[fl], y[fl], nr[fl], s[fl], c[fl], g, .02, .06, tap=(1, 1, 1), res=(2, 2), dark=.96))
    if lf.any(): z = .52 * L3(st, 1, 1.5, 2.3) * g.uniform(.8, 1.15, n); q = nz(ou * .7 + d * .5 + UP * .1 + g.normal(0, .4, (n, 3))); o.append(many(st, TN.names('buL'), (p - q * z[:, None] * .3)[lf], q[lf], nz(UP + ou * .5 + g.normal(0, .3, (n, 3)))[lf], z[lf], c[lf] * (1.0, 1.05, .95), g, .26, .2, tap=(1, 1, 1), res=L3(st, (3, 3), (2, 2), (2, 2)), dark=.9))
    o.append(bare(st, T, st.pick(360, 240, 1), .34, seed, rlo=.002, rhi=.014, tint=(.70, .64, .60), up=.35, zmin=2.6))
    if st.k == 'H': o += wild(st, T, w, seed, 370, 4.6, .05, 13, (.8, 2.8), .02, .17, 3.2, clear=.8, gap=-.18)
    if st.lod == 0: m = st.pick(120, 60, 1); a = g.uniform(0, 6.28, m); r = 3.6 * g.random(m) ** .62; b = g.uniform(0, 6.28, m); o.append(many(st, TN.names('buD'), np.stack([np.cos(a) * r, np.sin(a) * r, a * 0 + .012], 1), np.stack([np.cos(b), np.sin(b), b * 0], 1), nz(UP + g.normal(0, .12, (m, 3))), .085 * g.uniform(.85, 1.15, m), np.ones(3) * g.uniform(.75, 1.1, (m, 1)), g, -.06, -.10, tap=(1, 1, 1), res=(3, 3), dark=1.))
    return moor(st, T, o, 'barkteak')
