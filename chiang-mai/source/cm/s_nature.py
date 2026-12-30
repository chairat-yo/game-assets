"""stylish set: trees, plants, stones and water, own designs (STYLISH.md): parasols, lanterns, ribbons and folded leaves instead of foliage"""
import numpy as np, math
from .geo import *
from .neo import *
from . import sdf as D
from .assets import neo
from .a_chedi import orientto
from .s_place import sprig, xyz, path3, ball, greens, TERRA
from .s_old import crack, cutgrid
GR = (DEEP, TEAL, CELADON); PK = (hexc('#d9628a'), hexc('#f5a3bf'), hexc('#ffe3ea')); YL = (hexc('#f0a51c'), hexc('#ffd21f'), hexc('#fff0a8')); FL = (LACQ, RED, hexc('#ff8a4a')); LV = (hexc('#5a3a80'), hexc('#8d6bb5'), hexc('#d9c8ea')); BK = (PLUM, hexc('#8a3f5c'), CORAL)
UL = (dim(AMBER, .22), dim(FERN, .30), dim(FERN, .26))
def lf(spine, w, cup=20., side=(1, 0, 0), nu=8, nv=5, col=GR, m='celadon', back=None, roll=0.):
    """light leaf: two skins, no rim"""
    P, S, T, N, W = petalgrid(spine, w, cup, side, nu, nv, 0, 3, roll); g = grid(P, m); t = np.repeat(np.linspace(0, 1, nu), nv); a = paint(g, *col, by=t); b = paint(g.flip().mv(*(-N.mean(0) * .004)), *(back or col[::-1]), by=t); return a + b
def canopy(r, h, ribs, col, under, sag=.10, scallop=.10, lip=.02, finial=1., m='silk', mi='lumen', ribc=PLUM, ribm='glaze'):
    """umbrella of a tree that the thinning of the export cannot tear. Few, large faces: cloth, ribs, gold cords and rim use the same rows. The two skins stand apart along the normal, so none comes
    through the other; a rib is an open channel under the cloth (open borders are held by the thinning), deep enough to stay in sight from the hub to the rim. The cloth is taut like oiled paper and sags between the ribs only near the rim: folds deeper than the ribs would hide them from a flat angle. Apex at z = h, rim at z = 0"""
    s = np.array([.03, .12, .22, .34, .46, .57, .66, .74, .81, .87, .92, .965, 1.] if r > 9 else [.03, .16, .34, .56, .72, .82, .91, 1.] if r > 4 else [.03, .20, .45, .70, .86, 1.]); k = len(s); w = r * .0034 + .006; d = max(.040, r * .0165); rm = max(.013, r * .0064); q = 14 if r > 9 else 6 if r > 4 else 4; n = ribs * q; A = 2 * np.pi * np.arange(n) / n; c = np.abs(np.cos(A * ribs / 2))[None]; S = s[:, None]; e = np.interp(s, [.03, .12, .9, 1], [.5, 1, .85, .35])
    H = h * (1 - S ** 1.25) + lip * r * np.clip((S - .72) / .28, 0, 1) ** 2; R = r * S * (1 - scallop * S ** 4 * (1 - c) ** 1.2); P = np.stack([R * np.cos(A), R * np.sin(A), H - sag * r * S ** (5 if r > 4 else 3.4) * (1 - c) * .5], -1); T = nz(np.gradient(P, axis=0)); B = np.roll(P, -1, 1) - np.roll(P, 1, 1); N = nz(np.cross(T, B)); N = N * np.sign(N[..., 2:]); gap = (r * np.interp(s, [0, .8, 1], [.018, .014, .008]))[:, None, None]; o = []; L = np.repeat(np.r_[0, np.linalg.norm(np.diff(P[:, 0], axis=0), axis=1).cumsum()][:, None], n + 1, 1); uv = np.stack([L, np.broadcast_to(np.arange(n + 1) * 2 * np.pi * r * .6 / n, L.shape)], -1); t = np.repeat(s, n)
    for V, mt, cl, up in ((P, m, col, 1), (P - N * gap, mi, under, -1)): g = grid(V, mt, uv, wv=True); g = g if normals(g)[:, 2].sum() * up > 0 else g.flip(); o.append(paint(g, *cl, by=t))
    p0, n0, x = P[:, 0], N[:, 0], np.array([0, 1., 0]); g0 = gap[:, 0]; W = np.minimum(w * e, r * s * np.pi / ribs * .5)[:, None]; D = (d * e)[:, None]; a, b_ = p0 - n0 * g0 * .75, p0 - n0 * (g0 + D); g = grid(np.stack([a - x * W, b_ - x * W * .8, b_ + x * W * .8, a + x * W], 1), ribm); g = g if (normals(g).reshape(k, 4, 3)[:, 1:3] * n0[:, None]).sum() < 0 else g.flip(); o.append(ring_of(g.tint(lin(ribc)), ribs))
    M = P[-1] - N[-1] * gap[-1] * .5; o.append(sweep(M, circ(rm * 1.1, 5), 'aurum', up=(.0123, .0345, 1), closed=True)); o.append(ring_of(sweep(p0 + n0 * rm * .12, circ(max(.008, rm * .62), 4), 'aurum'), ribs))
    j = 3 if r > 4 else 2; u = max(.012, r * .0048); o += [ring_of(sweep(np.array([[r * .045, 0, h * .52], b_[j] + n0[j] * D[j] * .4]), circ(u, 4), ribm).tint(lin(ribc)), ribs), revolve([(r * .05, h * .47), (r * .068, h * .53), (r * .05, h * .60)], 16, m='aurum')]; f = r * .09 * finial
    if not SPIRE[0]: o.append(paint(revolve([(f * 1.5, h - f * .5), (f * 1.2, h + f * .1), (f * .65, h + f * .45), (f * 1.25, h + f * 1.0), (f * 1.35, h + f * 1.6), (f * .85, h + f * 2.3), (.004, h + f * 2.8)], 28, 7, .05, .3, 'aurum'), IVORY, IVORY)); return join(o)
    o.append(revolve([(f * 1.6, h - f * .5), (f * 1.3, h + f * .1), (f * .6, h + f * .5), (f * .95, h + f * 1.3), (f * .35, h + f * 2.1), (f * .5, h + f * 2.6), (f * .12, h + f * 4.), (.004, h + f * 6)], 24, m='aurum')); return join(o)
def par(x, y, z, r, tilt=6, az=0, col=GR, under=UL, ribs=18, h=.36, k=0., fin=.45, m='silk'): return canopy(r, r * h, ribs, col, under, lip=r * .02, finial=fin, m=m).rot('y', tilt).rot('z', az).mv(x, y, z)
def roots(r, n, L, col=(PLUM, NIGHT), h=1.0, seed=0):
    """root flares; every one dives on below the ground, deep enough for a slope of 20 degrees"""
    g = np.random.default_rng(seed); return join([swell([xyz(a := i * 360 / n + g.uniform(-9, 9), r * .55, h * 1.5), xyz(a, r * .95, h * .6), xyz(a + 6, r * 1.0 + L * .45, h * .16), xyz(a + 14, e := r + L * g.uniform(.8, 1.15), -.08), xyz(a + 17, e * 1.06, -np.clip(.365 * e + .03, .42, 1.36))], [r * .18, r * .34, r * .24, max(.05, r * .12), .03], col, n=26, k=10, ribs=3) for i in range(n)])
def deep(f):
    """the feet of the trunks go on below the ground, for places on a slope: .35 m and more, the further out the deeper"""
    import functools
    @functools.wraps(f)
    def q(st): p = f(st); i = np.unique(p.f[np.isin(p.m, [j for j, n in enumerate(MATS) if n in ('glaze', 'celadon', 'lumen')])]); i = i[i >= 0]; i = i[p.v[i, 2] < -.005]; v = p.v.copy(); d = np.clip(.06 + .345 * np.hypot(v[i, 0], v[i, 1]), .42, 1.36); v[i, 2] = -np.maximum(-v[i, 2], np.minimum(d, -v[i, 2] * 6)); return p.cp(v=v)
    return q
# ------------------------------------------------------------------ one skin: trunk, boughs and roots grow out of each other (no part begins with a flat end on another)
def carved(runs, vox, col, thin=None, flute=5, deepf=.10, twist=.55, k=.55, floor=-1.15, gold=(), m='barkcarve', hz=None):
    """soft union of runs (path, radii) as one mesh with carved bark. Where a run is thinner than `thin` it goes on as a tube that starts inside the body. Every run has to start and end inside another one, in the ground or in a point.
    flute: broad hollows that turn round the trunk; the strands of the bark texture lie along every run. col: colours from the soil to the top. gold: (run, start angle) of a gold thread laid in a hollow"""
    from .a_nature import softwood, ptube, frames
    thin = thin or vox * 2.3; R, T_, S_ = [], [], []
    for P, r in runs:
        P = np.asarray(P, float); L = float(np.linalg.norm(np.diff(P, axis=0), axis=1).sum()); n = max(6, int(L / max(.35, vox * 3.2)) + 1); q = spline(P, n); rr = table(np.asarray(r, float), n); S_.append((q, rr)); big = rr >= thin
        if big.any(): i0, i1 = int(np.argmax(big)), int(n - np.argmax(big[::-1])); R.append((q[i0:i1], rr[i0:i1])) if i1 - i0 > 1 else None
        for a, b, rev in (((n - int(np.argmax(big[::-1])) - 2, n, False), (0, int(np.argmax(big)) + 2, True)) if big.any() else ((0, n, False),)):
            a = max(a, 0)
            if b - a < 3: continue
            m_ = max(4, int((b - a) * 1.6)); f = np.linspace(a, b - 1, m_); w = np.stack([np.interp(f, np.arange(n), q[:, j]) for j in range(3)], 1); s = np.minimum(np.interp(f, np.arange(n), rr), thin * .97); s[-1 if not rev else 0] *= .35; e_ = (np.linspace(0, 1, m_) if not rev else np.linspace(1, 0, m_)) * (b - a - 1); s = s * (np.interp(e_, [0, 1, 2.2], [.70, .86, 1.]) if big.any() else 1.); T_.append((w, s))      # the foot of a thin run is thinner than the body it comes out of: no collar
    g = np.random.default_rng(1); b = softwood(R, vox, m, k, None, 0., g, floor); i4 = np.where(b.f < 0, b.f[:, [2]], b.f)
    A = [np.concatenate([x[i] for x in [(P[:-1], np.diff(P, axis=0), r[:-1], r[1:], frames(P)[1][:-1], np.r_[0, np.linalg.norm(np.diff(P, axis=0), axis=1).cumsum()][:-1]) for P, r in R]]) for i in range(6)]; ll = (A[1] ** 2).sum(1) + 1e-9; best, tt = np.empty(len(b.v), int), np.empty(len(b.v))
    for a in range(0, len(b.v), 3000): q = b.v[a:a + 3000, None] - A[0][None]; t = np.clip((q * A[1][None]).sum(2) / ll[None], 0, 1); d = np.sqrt(((q - t[..., None] * A[1][None]) ** 2).sum(2)) - (A[2] + (A[3] - A[2]) * t); j = d.argmin(1); best[a:a + 3000] = j; tt[a:a + 3000] = t[np.arange(len(j)), j]
    T = nz(A[1][best]); X = nz(A[4][best] - (A[4][best] * T).sum(1)[:, None] * T); e = b.v - A[0][best]; ax = (e * T).sum(1); e = e - ax[:, None] * T; th = np.arctan2((e * np.cross(T, X)).sum(1), (e * X).sum(1)); rr = A[2][best] + (A[3][best] - A[2][best]) * tt; ph = flute * th + twist * (A[5][best] + ax) / np.maximum(rr, .15) * .6; v_ = np.abs(np.sin(ph / 2)) ** .55; b = b.cp(v=b.v - normals(b) * (deepf * rr * (1 - v_) * sstep(thin * .8, thin * 1.5, rr))[:, None])
    H = hz or max(P[:, 2].max() for P, _ in S_); base = np.array([lin(c) for c in col]); u = lambda z: np.clip(z / H, 0, 1) ** .8 * (len(base) - 1); tint = lambda v: np.stack([np.interp(u(v[:, 2]), np.arange(len(base)), base[:, i]) for i in range(3)], 1); foot = lambda v: (.62 + .38 * sstep(-.1, 1.1, v[:, 2]))[:, None]; dr = 1 + .10 * vnoise(b.v, .7, 3, 2)
    b.c = np.clip(tint(b.v) * (.56 + .52 * v_)[:, None] * foot(b.v) * dr[:, None], 0, 2); o = [b]
    for w, s in T_: c = tint(w) * foot(w); o.append(ptube(w, s, int(np.clip(7 + 40 * s.max(), 8, 16)), m, c))
    for i, a0 in gold:                                                         # gold thread in the bottom of a hollow
        q, r = S_[i]; F, X, Y = frames(q); L = np.r_[0, np.linalg.norm(np.diff(q, axis=0), axis=1).cumsum()]; f = np.linspace(0, len(q) - 1, len(q) * 4); I = lambda z: np.stack([np.interp(f, np.arange(len(q)), z[:, j]) for j in range(z.shape[1])], 1); r_ = np.interp(f, np.arange(len(q)), r); th = a0 - twist * np.interp(f, np.arange(len(q)), L) / np.maximum(r_, .15) * .6 / flute; w = I(q) + (I(X) * np.cos(th)[:, None] + I(Y) * np.sin(th)[:, None]) * (r_ * (1 - deepf * .85))[:, None]; ok = (r_ > thin * 1.4) & (w[:, 2] > .3); w = w[ok]; o.append(tube(w, max(.012, float(r_.max()) * .022), 5, 'aurum')) if len(w) > 4 else None
    return join(o)
def rootruns(r, n, L, h=1., seed=0, thick=.30, inner=.35):
    """roots for carved(): start deep inside the trunk, leave it as ribs, wind over the ground and dive"""
    g = np.random.default_rng(seed); o = []
    for i in range(n):
        a = i * 360 / n + g.uniform(-.3, .3) * 360 / n; l = L * g.uniform(.62, 1.25); s = g.choice([-1, 1]) * g.uniform(6, 20); t = r * thick * g.uniform(.8, 1.25); e = r + l
        o.append(([xyz(a, r * inner, h * 1.9), xyz(a, r * .80, h * .95), xyz(a + s * .3, r * 1.12, h * .42), xyz(a + s, r + l * .45, t * .35), xyz(a - s * .6, r + l * .80, -t * .10), xyz(a + s * .5, e, -t * .9), xyz(a + s * .7, e * 1.05, -np.clip(.36 * e + .1, .5, 1.3))], [t * .9, t * 1.25, t * 1.25, t * .92, t * .66, t * .42, t * .22]))
    return o
def hang(p, r, L, tails=5): p = np.asarray(p, float); return khom(r, r * 2.0, tails=tails, L=r * 1.4).mv(*(p - [0, 0, L + r * 2.4])) + tube([p - [0, 0, L], p], max(.006, r * .03), 5, 'aurum')
def bough(a, b, r0, r1, col=BK, up=.35, sw=.0, n=30, k=12):
    a, b = np.asarray(a, float), np.asarray(b, float); d = b - a; s = nz(np.cross(d, [0, 0, 1.])) * np.linalg.norm(d) * sw; return swell([a, a + d * .33 + [0, 0, d[2] * -.12 + abs(d[2]) * up * .2] + s, a + d * .7 + [0, 0, np.linalg.norm(d) * up * .18] + s * .6, b], [r0, r0 * .78 + r1 * .22, r0 * .35 + r1 * .65, r1], col, n=n, k=k, ribs=3 if r0 > .15 else 0)
def tightring(v, z, n=96, dz=.16):
    """outline of a cloth pulled tight round the points v at height z: (n, 2) on the convex hull"""
    q = v[np.abs(v[:, 2] - z) < dz][:, :2]; c = q.mean(0); a = np.linspace(0, 2 * np.pi, n, endpoint=False); u = np.stack([np.cos(a), np.sin(a)], 1); h = ((q - c) @ u.T).max(0); d = np.cos(a[:, None] - a[None]); r = np.where(d > .2, h[None] / np.maximum(d, .2), 9e9).min(1); return c + u * r[:, None], u
def wrapcloth(b, z0, dz, front=-.07, knot=1., tails=2.75, out=.05, seed=0):
    """saffron sash pulled tight round the skin b between z0 and z0 + dz: soft folds, straight hems that tuck in, a knot and two long tails in front"""
    SC = (SAFF, hexc('#ffa030'), hexc('#ffc469')); rows = []; m = 40; n_ = max(3, round(dz / .19))
    for i, v in enumerate(np.linspace(0, 1, m)): z = z0 + dz * v; q, u = tightring(b.v, z, dz=max(.10, dz * .10)); q = q + u * (.012 + out * max(0, math.sin(v * math.pi)) ** .5 + out * .85 * abs(math.sin(v * n_ * math.pi)) * min(1, 6 * v, 6 * (1 - v)) - out * 1.4 * (i in (0, m - 1))); t = np.arctan2(u[:, 1], u[:, 0]); rows.append(np.c_[q, z + out * (1.5 * np.sin(t * 3 + 1) + .4 * np.sin(t * 7 + seed))])
    P = np.stack(rows); g = sheet(P[:, ::-1], .03, SC, (SAFF, SAFF), m='silk', rm='silk', rim=.02 * min(1, dz), closed=True); fix = lambda q: q.cp(c=np.where((q.c == 1).all(1)[:, None], lin(SAFF), q.c)); o = [fix(g)]; f = P[int(m * .7)]; K = f[np.argmin(f[:, 1])] + [0, front, 0]; w = knot; h = tails; so = dict(m='silk', rm='silk', out_=SC, in_=(SAFF, SAFF), t=.03 * w, rim=.018 * w, bead=False, taper=False)
    for p_, w_ in (([(.04 * w, .02, 0), (.20 * w, -.14 * w, -h * .18), (.12 * w, -.16 * w, -h * .55), (.34 * w, -.36 * w, -h)], [.10, .26, .30, .30]), ([(-.06 * w, .02, 0), (-.36 * w, -.12 * w, -h * .16), (-.42 * w, -.14 * w, -h * .51), (-.66 * w, -.32 * w, -h * .96)], [.10, .25, .29, .28])): o.append(fix(petal([K + x_ for x_ in p_], np.array(w_) * w, 24, folds=5, flute=.10, nv=15, nu=26, **so)))
    o.append(paint(revolve([(.004, -.24), (.20, -.14), (.24, .02), (.16, .18), (.004, .24)], 24, 6, .12, .8, 'silk'), *SC).sc(w).rot('x', 70).mv(*(K + [0, -.04 * w, 0]))); return join(o)
def boughrun(a, b, r0, r1, up=.35, sw=.0):
    a, b = np.asarray(a, float), np.asarray(b, float); d = b - a; s = nz(np.cross(d, [0, 0, 1.])) * np.linalg.norm(d) * sw; return [a, a + d * .33 + [0, 0, d[2] * -.12 + abs(d[2]) * up * .2] + s, a + d * .7 + [0, 0, np.linalg.norm(d) * up * .18] + s * .6, b], [r0, r0 * .78 + r1 * .22, r0 * .35 + r1 * .65, r1]
@neo('YangNa_B', 'Nature', 'ต้นยางนา แบบ ข')
def s_yb(st):
    """the leaning one: two braided trunks, three parasols on one side, one still furled"""
    o = []; W = []; Z = np.array([-.3, 1.2, 4.5, 9, 14, 19, 23.]); E = []
    for k in range(2):
        a = np.radians(k * 180 + 40 + Z * 17); R = np.array([1.5, .85, .55, .50, .48, .46, .62]); P = [np.array([math.cos(q) * r + .0022 * z * z, math.sin(q) * r, z]) for q, r, z in zip(a, R, Z)]; E.append(P)
    U = ((3.6, -1.0, 32.5, 5.8, 9, 0), (-3.2, 2.2, 27.8, 3.7, 14, 1), (7.4, 1.8, 27.0, 3.0, 18, 0))
    for i, (x, y, z, r, t, k) in enumerate(U): P = E[k]; e = P[-1]; go = [e + (np.array([x, y, z]) - e) * [.35, .35, .30], np.array([x, y, z]) - (np.array([x, y, z]) - e) * [.06, .06, .32], np.array([x, y, z]), np.array([x, y, z + r * .30])]; W.append((P + go, [1.05, .85, .72, .66, .60, .52, .46, .34, .22, .14, .07]) if i < 2 else (P[-2:] + go, [.36, .40, .32, .20, .12, .06])); o.append(par(x, y, z, r, t, math.degrees(math.atan2(y, x)), ribs=22))
    e = E[1][-1]; q_ = E[1][-2] * .5 + e * .5; W.append(([q_, q_ + (np.array([-1.0, -4.0, 28.6]) - q_) * [.45, .45, .35], [-1.0, -4.0, 27.0], [-1.0, -4.0, 28.7]], [.34, .24, .14, .10])); o += [carved(W + rootruns(1.55, 8, 2.3, 1.15, 4, .30), .125, (PLUM, hexc('#8a3f5c'), hexc('#b85a5c'), CORAL), k=.42, gold=((0, .4), (1, 2.6))), revolve([(.05, 0), (.34, .5), (.42, 1.4), (.20, 3.0), (.03, 4.0)], 56, 14, .22, .8, 'silk').cp(c=None) if False else paint(revolve([(.05, 0), (.34, .5), (.42, 1.4), (.20, 3.0), (.03, 4.0)], 56, 14, .22, .8, 'silk'), *GR).mv(-1.0, -4.0, 28.2)]; o += [hang((5.0, -2.8, 32.6), .30, 1.4), hang((-4.6, 3.0, 28.0), .24, 1.0)]; return join(o)
@neo('RainTree', 'Nature', 'ต้นจามจุรี')
def s_rain(st):
    """one vast parasol, wide enough for a festival; five ribs of trunk open under it like a hand; lanterns hang in the shade"""
    o = [par(0, 0, 9.6, 11.0, 4, 30, (DEEP, TEAL, hexc('#5fae97')), ribs=36, h=.24, fin=.25)]; g = np.random.default_rng(3); b = np.array([.4, 0, 3.4]); W = []
    for i in range(6): a = i * 60 + 12; q = xyz(a, 6.2 if i % 2 else 5.2, 10.3 if i % 2 else 10.6); W.append(([b * [1, 1, 0] + xyz(a, .5, -.6), b * [1, 1, 0] + xyz(a + 14, .55, 1.6), b + xyz(a + 26, .70, .6), b + xyz(a + 8, 2.4, 3.6), b * .3 + q * .7 + [0, 0, .25], q], [.66, .46, .40, .29, .18, .08]))
    cl = lambda q: 9.6 + 11 * .24 * (1 - (math.hypot(q[0], q[1]) / 11) ** 1.25) + .22 * min(max((math.hypot(q[0], q[1]) / 11 - .72) / .28, 0), 1) ** 2 - (q[0] * math.cos(math.radians(30)) + q[1] * math.sin(math.radians(30))) * math.sin(math.radians(4)) - .13; o += [hang(xyz(a, r, cl(xyz(a, r, 0))), s, l + cl(xyz(a, r, 0)) - 10) for a, r, s, l in ((10, 6.4, .42, 2.2), (75, 7.6, .34, 1.6), (140, 6.0, .46, 2.6), (200, 7.8, .36, 1.9), (262, 6.6, .40, 2.8), (320, 7.7, .32, 1.5))]
    for i, (a, r) in enumerate(((40, 9.4), (170, 9.0), (290, 9.6))): o.append(par(*xyz(a, r, 7.6 + .5 * i), 2.6, 14, a - 90, (TEAL, CELADON, CREAM), ribs=18)); W.append(boughrun(b + xyz((12, 192, 312)[i] + 9, 2.1, 3.3), xyz(a, r, 7.9 + .5 * i), .24, .06))      # each side bough grows out of the nearest limb
    o.append(carved(W + rootruns(1.15, 10, 3.0, 1.0, 1, .30), .105, (PLUM, hexc('#8a3f5c'), hexc('#b0585a'), CORAL), k=.5, hz=9.5)); return join(o)
def heart(r, col, rim=True):
    """bodhi leaf: heart with a long drip tip, stem end at the origin, hangs towards -z"""
    u = np.linspace(0, 1, 13); w = r * np.array([.30, .78, .98, 1.0, .94, .84, .70, .53, .34, .17, .08, .04, .004]); z = -r * np.array([-.16, .02, .30, .55, .80, 1.05, 1.30, 1.52, 1.72, 1.92, 2.15, 2.40, 2.70]); v = np.linspace(-1, 1, 9); P = np.stack([np.c_[w * q, -.12 * r * (1 - q * q) * np.sin(u * 3) + .10 * r * np.sin(u * 4), z - .16 * r * abs(q) * (u < .15)] for q in v], 1); return sheet(P, r * .03, col, (dim(FERN, .5), dim(CORE, .6)), mi='lumen', m='celadon', rim=r * .022, taper=False, rn=4)
@neo('BodhiTree', 'Nature', 'ต้นโพธิ์')
def s_bodhi(st):
    """heart leaves as big as doors hang in three rings from bowed boughs and glow through; a saffron sash for respect"""
    W = [([(0, 0, -.6), (.12, 0, 1.2), (.15, 0, 2.4), (-.2, .1, 5.0), (.1, 0, 8.5), (0, 0, 11.0)], [1.05, .84, .78, .64, .44, .12])] + rootruns(1.10, 9, 2.5, .72, 9, .30); o = []; H = [heart(1.15, GR), heart(1.15, (TEAL, CELADON, CREAM)), heart(1.15, (hexc('#0f4c55'), TEAL))]
    for zz, n, R, s, off in ((5.6, 9, 6.0, 1.15, 0), (8.0, 8, 4.6, 1.0, 20), (10.2, 6, 2.9, .85, 5)):
        for i in range(n): a = off + i * 360 / n; tip = xyz(a, R, zz + .9 + .3 * math.sin(i * 2.3)); W.append(([(0, 0, zz - 1.4), xyz(a, R * .35, zz + .6), xyz(a, R * .75, zz + 1.35), tip], [.27 * s, .18 * s, .10 * s, .04])); o += [H[(i + j) % 3].sc(s * f).rot('x', t_).rot('z', a + w).mv(*(xyz(a + w * .25, R * f2, zz + .95 + .25 * f2))) for j, (f, f2, w, t_) in enumerate(((1.0, 1.0, 0, 14), (.78, .74, 32, 6), (.78, .72, -34, 6)))]
    o.append(paint(ring_of(H[0].sc(.9).rot('x', 40), 5), IVORY, IVORY).mv(0, 0, 12.3) if False else ring_of(H[1].sc(.8).rot('x', 38).mv(0, -.3, 0), 5).mv(0, 0, 11.9)); o += [ringpetals(6, 0, .05, ((0, 0), (.05, .03), (.07, .10), (.10, .17)), .055, 34, (LACQ, CORAL), (CREAM, CREAM), .007, rim=.004, nu=10, nv=7).mv(x, y, 0) + khom(.07, .15, tails=0, rib=.004, top=False).mv(x, y, .04) for x, y in ((-1.2, -3.9), (0, -4.1), (1.2, -3.9))]; b = carved(W, .105, (PLUM, hexc('#8a3f5c'), hexc('#b0585a'), CORAL), k=.45, hz=11.); o += [b, wrapcloth(b, 1.45, .80, -.04, .55, 1.15, .032)]; return join(o)
@neo('BanyanTree', 'Nature', 'ต้นไทร')
def s_ban(st):
    """parasols that let their ribbons down: long silk roots fall from the crowns and take hold of the ground"""
    o = []; W = rootruns(1.5, 11, 2.7, 1.2, 6, .24); g = np.random.default_rng(5); C = [(0, 0, 11.6, 5.4, 4, 0), (-5.2, 1.4, 9.2, 3.9, 10, 170), (5.0, -1.8, 9.8, 4.1, 10, -20), (1.2, 5.0, 8.6, 3.4, 12, 75), (-1.6, -4.8, 8.0, 3.2, 12, 250)]
    for i in range(7): a = i * 360 / 7; W.append(([xyz(a, 1.15, -.6), xyz(a + 30, .85, 2.6), xyz(a + 62, .62, 5.4), xyz(a + 74, .30, 6.4)], [.55, .42, .32, .20]))
    for x, y, z, r, t, az in C: o.append(par(x, y, z, r, t, az, ribs=22)); W.append(([(x * .06, y * .06, 4.2), (x * .30, y * .30, 6.0), (x * .85, y * .85, z - 1.2), (x, y, z), (x, y, z + r * .28)], [.46, .36, .23, .14, .07]))
    for i in range(34):
        x, y, z, r, *_ = C[i % 5]; a = g.uniform(0, 360); q = np.array([x, y, 0]) + xyz(a, r * g.uniform(.45, .92), 0); zt = z + .1; full = i % 3 == 0; zb = -.05 if full else g.uniform(1.6, 4.5); w = g.uniform(.06, .14) if not full else .16; t = np.linspace(0, 1, 16); sw = g.uniform(.1, .35); v_ = o[i % 5].v; zt = float(np.sort(v_[np.argsort(np.hypot(*(v_[:, :2] - q[:2] - [sw * math.sin(i), sw * math.cos(i)]).T))[:6], 2])[:3].mean()) + .03; P = np.c_[q[0] + sw * np.sin(t * 5 + i), q[1] + sw * np.cos(t * 4 + i), zt + (zb - zt) * t]; c = [(CELADON, BLUSH, CORAL), (CREAM, CORAL, PLUM), (TEAL, CELADON, CREAM)][i % 3]
        if full: W.append((np.concatenate([P[::3], [P[-1] + [0, 0, -.55]]]), [.06, .075, .09, .12, .17, .215]))
        else: G = np.stack([P + [w * math.cos(i) * v, w * math.sin(i) * v, 0] for v in (-1, 0, 1)], 1); s = grid(G, 'silk'); s = paint(s, *c, by=np.repeat(t, 3)); o += [s, s.flip().mv(.003, .003, 0)]
    o += [hang((2.4, -3.4, 9.6), .36, 2.8), hang((-3.4, -1.6, 8.8), .30, 2.4), hang((3.0, 2.6, 8.6), .28, 2.0)]; o.append(carved(W, .105, (PLUM, hexc('#8a3f5c'), hexc('#b0585a'), CORAL), k=.40, hz=11.5)); return join(o)
@neo('TeakTree', 'Nature', 'ต้นสัก')
def s_teak(st):
    """a straight mast that sets one pair of huge folded leaves above the other, turning as it climbs"""
    o = [carved([([(0, 0, -.6), (0, 0, 1.6), (.1, 0, 8), (-.1, 0, 15), (0, 0, 20.5)], [.66, .46, .34, .20, .05])] + rootruns(.66, 7, 1.6, .75, 2, .34), .088, (PLUM, hexc('#8a3f5c'), CORAL), hz=20.)]
    for i in range(13):
        z = 6.4 + i * 1.08; L = 4.3 * (1 - .60 * (i / 12) ** 1.3); a = i * 74
        for s in (0, 180): o.append(petal([(0, -.12, z), (0, -L * .32, z + L * .22), (0, -L * .70, z + L * .16), (0, -L * 1.02, z - L * .16)], np.array([.10, .62, 1., .80, .02]) * L * .30, 34, nu=26, nv=17, t=.035, out_=GR if i % 3 else (TEAL, CELADON, CREAM), in_=(CORAL, BLUSH), mi='silk', m='celadon', rim=.018, folds=7, flute=.05, bead=False).rot('z', a + s + 6 * math.sin(i)))
    o.append(paint(revolve([(.05, 0), (.22, .3), (.26, .8), (.10, 1.7), (.01, 2.2)], 40, 6, .2, .9, 'celadon'), *GR).mv(0, 0, 20.2)); return join(o)
@neo('KhasiPine', 'Nature', 'ต้นสนสามใบ')
def s_pine(st):
    """folded paper fans on a bent mast, wide below and small above, all open to the same wind"""
    o = []; W = [([(0, 0, -.2), (.1, 0, 1.4), (.7, .2, 7), (.3, 0, 13), (1.1, .1, 18.5)], [.52, .36, .27, .16, .04])] + rootruns(.52, 7, 1.5, .62, 8, .34); S_ = spline([(0, 0, -.2), (.1, 0, 1.4), (.7, .2, 7), (.3, 0, 13), (1.1, .1, 18.5)], 100)
    for i in range(16):
        u = i / 15; z = 6.0 + 12.4 * u; c = S_[np.argmin(abs(S_[:, 2] - z))]; L = 3.7 * (1 - .68 * u); a = i * 137.5; n = 11; th = np.radians(np.linspace(-72, 72, 2 * n + 1)); rr = np.linspace(.08, 1, 7); pl = np.where(np.arange(2 * n + 1) % 2, .05, -.05); P = np.stack([np.c_[np.sin(th) * L * r, -np.cos(th) * L * r, z * 0 + L * (.30 * r - .34 * r * r) + pl * L * r * .9 - .10 * L * np.abs(np.sin(th)) * r] for r in rr]); P[-1, ::2, :2] *= .93; g = grid(P, 'silk'); t = np.repeat(rr, 2 * n + 1); g = g if normals(g)[:, 2].sum() > 0 else g.flip(); o.append((paint(g, *((DEEP, TEAL, hexc('#5fae97')) if i % 2 else (DEEP, TEAL, CELADON)), by=t) + paint(g.flip().mv(0, 0, -.012), dim(FERN, .7), CELADON, by=t) + sweep(P[-1], circ(max(.010, L * .004), 5), 'aurum') + ball(.09).mv(0, 0, 0).cp()).rot('z', a).mv(c[0], c[1], z)); W.append(boughrun(c - [0, 0, .1], c + xyz(a, L * .55, L * .08), .07 * (1.4 - u), .02))
    o += [hang(S_[60] + [1.4, -1.2, .3], .20, .7), hang(S_[45] + [-1.8, -.6, .2], .24, .9)]; o.append(carved(W, .078, (PLUM, hexc('#8a3f5c'), CORAL), hz=18.)); return join(o)
def flower5(r, col, eye=GOLD, cup=26, n=5, up=.35):
    """light five-petal flower, opens towards +z"""
    q = lf([(0, -r * .06, 0), (0, -r * .5, r * up * .7), (0, -r, r * up)], np.array([.16, .42, .50, .16]) * r, cup, nu=6, nv=5, col=col, m='silk', roll=8); return ring_of(q, n) + paint(ball(r * .13, 8, 5, 'glaze'), eye, eye).mv(0, 0, r * .10)
def bloomtree(seed, H, spread, nb, cols, fr, per, bark=BK, lift=.4, glow=4, r0=.36, ball_=0.):
    """curling boughs with clusters of large flowers along the outer half"""
    g = np.random.default_rng(seed); o = []; W = [([(0, 0, -.3), (.18, 0, H * .10), (-.16, .1, H * .28), (.05, 0, H * .46)], [r0 * 1.5, r0 * 1.05, r0 * .85, r0 * .62])] + rootruns(r0 * 1.45, 7, r0 * 3.3, r0 * 1.5, seed, .32); F = [flower5(1., c) for c in cols]
    for i in range(nb):
        a = i * 360 / nb + g.uniform(-12, 12); L = spread * g.uniform(.72, 1.05); z0 = H * g.uniform(.36, .46); z1 = H * g.uniform(.62, 1.0); P = spline([(0, 0, z0), xyz(a, L * .30, z0 + (z1 - z0) * .55), xyz(a + 12, L * .72, z1), xyz(a + 20, L, z1 - H * .03 + lift * .3), xyz(a + 30, L * 1.02, z1 + H * .05)], 40); W.append((np.r_[P[::4], P[-1:]], np.linspace(r0 * .52, .022, 11)))
        for j in range(per): u = .38 + .62 * (j / max(1, per - 1)) ** .9; c = P[int(u * 39)]; s = fr * g.uniform(.75, 1.2) * (.8 + .4 * u); d = nz(g.normal(size=3) + [0, 0, .9]); q = c + d * s * .55; R = frame(d) if False else None; f = F[int(g.integers(len(F)))].sc(s).rot('x', g.uniform(-38, 38)).rot('y', g.uniform(-38, 38)).rot('z', g.uniform(0, 360)); o.append(f.mv(*q))
        if i < glow: o.append(hang(P[int(.66 * 39)], .16 + .05 * (i % 2), .45, 3))
    o.append(carved(W, r0 * .165, bark, k=.45)); return join(o)
@neo('CherryBlossom', 'Nature', 'นางพญาเสือโคร่ง')
def s_cherry(st):
    """curled boughs strung with paper blossoms as wide as plates"""
    return bloomtree(11, 6.4, 3.7, 9, (PK, (PK[1], PK[2], CREAM), (hexc('#c84a78'), PK[1], PK[2])), .42, 22, (NIGHT, PLUM, hexc('#8a3f5c')))
@neo('Frangipani', 'Nature', 'ต้นลีลาวดี')
def s_fran(st):
    """thick forked arms, each ends in a ruff of leaves and white pinwheels"""
    g = np.random.default_rng(4); o = []; A_ = rootruns(.36, 7, .95, .42, 3, .34); W = flower5(.34, (hexc('#ffc94a'), IVORY, IVORY), YL[1], 18, 5, .25); W = W.cp(c=np.clip(W.c * [1.62, 1.72, 1.95], 0, 2)); W2 = flower5(.34, (hexc('#ffc94a'), IVORY, hexc('#ffb9b4')), YL[1], 18, 5, .25); W2 = W2.cp(c=np.clip(W2.c * [1.62, 1.72, 1.95], 0, 2))      # they stand in their own shade most of the time: keep them white
    def arm(p, d, l, r, k, pd=np.zeros(3)):
        e = p + d * l; A_.append(([p - pd * r * 1.2, p + pd * l * .10 + d * l * .10, p + d * l * .55 + [0, 0, -.05 * l], e], [r * .94, r * .97, r * .86, r * .80]))
        if k == 0:
            o.append(ring_of(lf([(0, -.05, 0), (0, -.45, .22), (0, -.95, .10)], [.05, .17, .15, .01], 26, nu=8, nv=5, col=GR), 7, g.uniform(0, 50)).mv(*e)); o.extend([(W, W2)[j % 3 == 1].rot('x', g.uniform(-30, 30)).rot('y', g.uniform(-30, 30)).mv(*(e + [g.uniform(-.28, .28), g.uniform(-.28, .28), .30 + .1 * j])) for j in range(5)]); return
        a0 = g.uniform(0, 360); m = 3 if k > 1 else 2
        for i in range(m): h = xyz(a0 + i * 360 / m, 1, 0); arm(e, nz(d * .75 + h * .72 + [0, 0, .28]), l * g.uniform(.70, .86), r * .80, k - 1, d)
    arm(np.array([0, 0, -.3]), nz(np.array([.08, 0, 1.])), 1.7, .23, 4); o.append(carved(A_, .052, (hexc('#7a5a70'), hexc('#a98892'), hexc('#c7a9a8')), thin=.075, k=.55, deepf=.05, flute=4)); return join(o)
@neo('GoldenShower', 'Nature', 'ต้นราชพฤกษ์')
def s_gold(st):
    """a fountain of light: chains of yellow paper lamps fall from high thin boughs"""
    g = np.random.default_rng(2); H = 7.6; o = []; W = [([(0, 0, -.3), (.1, 0, 1.2), (-.12, 0, 3.0), (0, 0, 4.4)], [.44, .30, .25, .18])] + rootruns(.45, 7, 1.2, .55, 5, .34); b = paint(ball(1., 8, 6, 'lumen', 1.25), dim(YL[0], .8), dim(YL[1], .95), dim(YL[2], .9)); cap = lf([(0, 0, .1), (0, -.7, .5), (0, -1.25, 1.0)], [.3, .75, .55, .02], 40, nu=5, nv=5, col=YL, m='silk')
    for i in range(12):
        a = i * 30 + g.uniform(-8, 8); L = 3.4 * g.uniform(.7, 1.05); z1 = H * g.uniform(.80, 1.02); P = spline([(0, 0, 3.6), xyz(a, L * .28, z1 * .82), xyz(a, L * .65, z1), xyz(a, L, z1 - .7), xyz(a, L * 1.12, z1 - 1.5)], 40); W.append((np.r_[P[::4], P[-1:]], np.linspace(.14, .016, 11)))
        for j, u in enumerate((.42, .56, .70, .84, .98)):
            p = P[int(u * 39)]; n = 9 - (j % 2) * 2; o.append(tube([p, p - [0, 0, .20 * n]], .006, 4, 'aurum'))
            for k in range(n): s = .125 * (1 - .62 * k / n); f = g.uniform(0, 6.28); q = p + [math.cos(f) * s * .7, math.sin(f) * s * .7, -.16 - .185 * k]; o.append(b.sc(s).mv(*q)); 
            for k in range(3): o.append(ring_of(cap.sc(.11), 5, k * 24).rot('x', g.uniform(-25, 25)).mv(*(p + [g.uniform(-.1, .1), g.uniform(-.1, .1), -.22 * k])))
        o += [lf([p_, p_ + xyz(a + w, .35, .12), p_ + xyz(a + w, .72, -.12)], [.04, .17, .14, .01], 20, side=np.cross(xyz(a + w, 1, 0), [0, 0, 1.]), nu=7, nv=5) for u in (.35, .5, .62, .78) for p_ in (P[int(u * 39)],) for w in (-60, 55, 170)]
    o.append(carved(W, .062, BK, k=.42)); return join(o)
@neo('FlameTree', 'Nature', 'ต้นหางนกยูง')
def s_flame(st):
    """flat clouds of flame petals carried on flying ribbons of wood"""
    g = np.random.default_rng(7); o = []; W = [([(0, 0, -.5), (.2, 0, 1.0), (-.2, .1, 2.6), (.05, 0, 3.6)], [.72, .48, .42, .34])] + rootruns(.72, 8, 1.8, .75, 7, .32); Q = [petal([(0, 0, 0), (0, -.10, .42), (0, .05, .85), (0, -.14, 1.25)], np.array([.5, 1., .72, .02]) * .30, 34, nu=8, nv=5, rn=3, edges='v', t=.02, out_=c, in_=(hexc('#ff8a4a'), LIGHT), rim=.012, bead=False, m='silk', folds=1) for c in (FL, (LACQ, CORAL, SAFF), (RED, hexc('#ff8a4a'), LIGHT))]
    for i in range(7):
        a = i * 360 / 7 + g.uniform(-10, 10); L = 5.6 * g.uniform(.72, 1.05); z1 = 5.8 + g.uniform(-.5, 1.1); e = xyz(a, L, z1); W.append(([(0, 0, 3.0), xyz(a, L * .28, 4.1), xyz(a + 8, L * .68, z1 - .75), e], [.30, .21, .12, .045])); R = 2.1 * g.uniform(.85, 1.15); o.append(par(e[0], e[1], e[2] - .32, R, 3, a, (DEEP, TEAL, CELADON), ribs=14, h=.20, fin=.01))
        for j in range(34): t = math.sqrt((j + .5) / 34); f = j * 137.5; p = e + xyz(f, t * R * .96, .16 + R * .20 * (1 - t * t) - .30); o.append(Q[int(g.integers(3))].sc(g.uniform(.6, .95) * (1.1 - .35 * t)).rot('x', -8 - 38 * t).rot('z', f + g.uniform(-20, 20)).mv(*p))
        if i % 2 == 0: o.append(hang(e - [0, 0, .2], .24, .8))
    o.append(carved(W, .078, BK, k=.42)); return join(o)
def palm(P, r, crown, col=(PLUM, hexc('#8a3f5c'), CORAL), rings=22):
    S = spline(P, 100); o = [swell(P, [r * 1.7, r * 1.1, r * .92, r * .80, r * .74][:len(P)], col, n=80, k=16)]
    for i in np.linspace(4, 97, rings).astype(int): T = nz(S[min(99, i + 1)] - S[max(0, i - 1)]); rr = np.interp(i / 99, np.linspace(0, 1, 5), [r * 1.7, r * 1.1, r * .92, r * .80, r * .74]); o.append(hoop(rr * 1.03, 0, r * .07, n=18).T(M4(frame(T), S[i])))
    return join(o + [crown.mv(*S[-1])])
def frond(L, w, n, col=GR, droop=.55, back=(CELADON, CREAM)):
    """palm frond: a gold rib with paired folded ribbons, looks to -y"""
    S = spline([(0, 0, 0), (0, -L * .30, L * .26), (0, -L * .68, L * .16), (0, -L, -L * droop * .45)], 40); T = nz(np.gradient(S, axis=0)); o = [tube(S, np.linspace(L * .011, L * .003, 40), 6, 'aurum')]
    for j in range(n):
        u = .10 + .89 * j / (n - 1); i = int(u * 39); l = w * math.sin(min(1, u * 1.15 + .12) * math.pi) ** .6 * (1 if u < .9 else .7) + .03 * w; N = np.cross([1., 0, 0], T[i])
        for s in (-1, 1): d = nz(np.array([s * 1., 0, 0]) + T[i] * .75); o.append(lf([S[i], S[i] + d * l * .5 - N * (-.05) * l, S[i] + d * l + [0, 0, -.28 * l]], [.012 * L, .020 * L, .014 * L, .001], 30, side=np.cross(d, N), nu=5, nv=3, col=col, back=back))
    return join(o)
@neo('CoconutPalm', 'Nature', 'ต้นมะพร้าว')
def s_coco(st):
    """a slow curve of a trunk, ribbon fronds, coconuts that are lamps"""
    f, f2 = frond(4.2, 1.15, 24), frond(3.8, 1.05, 22, (TEAL, CELADON, CREAM), .9); c = [f.rot('x', -12 + 10 * (i % 3)).rot('z', i * 360 / 9) for i in range(9)] + [f2.rot('x', 22).rot('z', i * 60 + 20) for i in range(6)]; c += [khom(.17, .30, (dim(AMBER, .9), CORE, dim(AMBER, .8)), tails=0, rib=.007).mv(*xyz(i * 72 + 10, .42, -.62)) for i in range(5)]; return palm([(0, 0, -.2), (.5, 0, 2.2), (1.3, 0, 6.0), (1.7, 0, 9.6), (1.75, 0, 12.2)], .19, join(c), rings=26)
@neo('SugarPalm', 'Nature', 'ต้นตาล')
def s_sugar(st):
    """a tall post with a ball of round pleated fans"""
    n = 13; th = np.radians(np.linspace(-118, 118, 2 * n + 1)); rr = np.linspace(.06, 1, 6); pl = np.where(np.arange(2 * n + 1) % 2, .055, -.055); P = np.stack([np.c_[np.sin(th) * r, -np.cos(th) * r - .75, .10 * r + pl * r - .20 * r * r] for r in rr]); P[-1, 1::2, :2] = (P[-1, 1::2, :2] + [0, .75]) * 1.10 - [0, .75]; g = grid(P, 'silk'); g = g if normals(g)[:, 2].sum() > 0 else g.flip(); t = np.repeat(rr, 2 * n + 1); F = [paint(g, *c, by=t) + paint(g.flip().mv(0, 0, -.01), CELADON, CREAM, by=t) + tube([(0, 0, 0), (0, -.75, .04)], .018, 6, 'aurum') + sweep(P[-1], circ(.008, 4), 'aurum') for c in (GR, (TEAL, CELADON, CREAM))]; c = []
    for i in range(26): u = (i + .5) / 26; el = 82 - 128 * u; c.append(F[i % 2].sc(1.35).rot('x', -el).rot('z', i * 137.5))
    c += [paint(ball(.17, 12, 8, 'glaze'), PLUM, hexc('#5a3a80')).mv(*xyz(i * 60, .30, -.38)) for i in range(6)]; return palm([(0, 0, -.2), (.1, 0, 3), (0, 0, 8), (.15, 0, 12.6), (.15, 0, 15)], .24, join(c), rings=30)
@neo('ArecaPalm', 'Nature', 'ต้นหมาก')
def s_areca(st):
    """slim, striped, with a jade collar and one spray of orange lamps"""
    f = frond(2.1, .75, 15, GR, .8); c = [f.rot('x', -18 + 14 * (i % 2)).rot('z', i * 51.4) for i in range(7)] + [paint(revolve([(.10, -1.1), (.13, -.8), (.12, -.3), (.05, .1)], 24, m='celadon'), TEAL, CELADON)]; c += [khom(.055, .10, (AMBER, CORE, AMBER), tails=0, rib=.003, top=False).mv(*xyz(i * 47, .20 + .05 * (i % 3), -1.35 - .11 * i)) for i in range(9)]; return palm([(0, 0, -.1), (.05, 0, 2.5), (-.05, 0, 5.4), (0, 0, 8.2), (0, 0, 9.4)], .085, join(c), rings=34)
@neo('BananaPlant', 'Nature', 'ต้นกล้วย')
def s_ban2(st):
    """nine sails of green silk around a rolled stem, one crimson bud on a bent neck"""
    g = np.random.default_rng(1); o = [paint(revolve([(.26, -.1), (.20, .3), (.17, 1.4), (.12, 2.2)], 40, 5, .10, 1.6, 'celadon'), CELADON, hexc('#c8dc78'))]
    for i in range(9): a = i * 137.5; L = 2.7 * g.uniform(.75, 1.1); up = 1.05 - .55 * (i / 9); o.append(petal([(0, -.05, 1.9), (0, -.30, 2.3 + L * .30 * up), (0, -L * .45, 2.2 + L * .62 * up), (0, -L * .86, 2.1 + L * .46 * up), (0, -L * 1.05, 2.0 + L * .14 * up)], [.05, .10, .36, .40, .30, .02], 38, nu=30, nv=13, t=.016, out_=GR if i % 3 else (TEAL, CELADON, CREAM), in_=(CELADON, CREAM), rim=.010, folds=9, flute=.05, bead=False, m='silk', mi='silk').rot('z', a))
    n = path3([(0, 0, 2.0), (.10, -.35, 2.7), (.18, -.85, 2.65), (.20, -1.05, 2.0), (.20, -1.05, 1.55)], 30); o += [tube(n, np.linspace(.06, .035, 30), 8, 'celadon').tint(lin(TEAL)), ringpetals(5, 0, .02, ((0, 0), (.10, -.10), (.11, -.32), (.0, -.52)), .12, 40, (LACQ, hexc('#7a2440')), (CORAL, CORAL), .010, rim=.006, nu=12, nv=9).mv(.20, -1.05, 1.55)] + [join([lf([(0, 0, 0), (0, -.09, .02), (0, -.15, .11)], [.025, .034, .026, .006], -60, nu=5, nv=5, col=YL, m='silk').rot('z', j * 30) for j in range(12)]).mv(.20, -1.05, 2.02 + .17 * k) for k in range(3)]; return join(o)
@neo('BambooClump', 'Nature', 'กอไผ่')
def s_bam(st):
    """lit canes: each joint a small gold ring, long folded leaves in threes, the whole clump bowing outwards"""
    g = np.random.default_rng(9); o = []; Lf = lf([(0, 0, 0), (0, -.30, .03), (0, -.62, -.10)], [.02, .062, .05, .002], 26, nu=6, nv=3, col=GR)
    for i in range(16):
        a = g.uniform(0, 360); r = .75 * math.sqrt(g.random()); H = g.uniform(6.2, 9.4); b = xyz(a, r, -.1); o_ = g.uniform(.8, 2.2) * (.4 + r); P = spline([b, b + xyz(a, o_ * .06, H * .35), b + xyz(a, o_ * .35, H * .74), b + xyz(a, o_ * 1.0, H)], 70); R = np.linspace(.066, .018, 70); lit = i % 4 == 0; t = tube(P, R, 9, 'lumen' if lit else 'celadon'); o.append(paint(t, dim(FERN, .5), dim(FERN, .6)) if lit else paint(t, *((DEEP, TEAL, CELADON) if i % 2 else (TEAL, CELADON, hexc('#c8dc78')))))
        for j in range(3, 68, 5): T = nz(P[j + 1] - P[j - 1]); o.append(hoop(R[j] * 1.05, 0, .008, n=9).T(M4(frame(T), P[j])))
        for j in range(28, 70, 4):
            for q in range(2): az = g.uniform(0, 360); o += [Lf.sc(g.uniform(.8, 1.2)).rot('x', g.uniform(-10, 25)).rot('z', az + w).mv(*P[j]) for w in (-24, 0, 24)]
    o.append(sprig(.8, 3, 6).mv(1.2, -.5, 0)); return join(o)
@neo('TreeFern', 'Nature', 'เฟินต้น')
def s_fern(st):
    """a parasol of ribbons, half of them still rolled up like shepherds' crooks"""
    f = frond(1.9, .42, 22, GR, .75); c = [f.rot('x', -16 + 8 * (i % 3)).rot('z', i * 40) for i in range(9)]
    for i in range(5): t = np.linspace(0, 1, 60); a = t ** 1.6 * 2 * np.pi * 1.6; r = .24 * (1 - t) + .03; Q = np.r_[spline([(0, 0, 0), (0, -.10, .55), (0, -.12, 1.0)], 20), np.c_[0 * t, -.12 - r[0] + np.cos(a) * r, 1.0 + np.sin(a) * r][1:]]; c.append(swell(Q[::3], np.linspace(.045, .012, len(Q[::3])), (TEAL, CELADON, CORAL), n=70, k=9, m='celadon').rot('z', i * 72 + 12))
    return palm([(0, 0, -.1), (.1, 0, .9), (0, 0, 2.0), (.1, 0, 3.0)], .15, join(c), (NIGHT, PLUM), 12)
def dead(seed, H, cols):
    """bare tree, broken and mended with gold; one small lamp still burns"""
    g = np.random.default_rng(seed); o = []; W = rootruns(.50, 8, 1.4, .62, seed, .34); T_ = []
    def arm(p, d, l, r, k, s):
        q = nz(np.cross(d, [0, 0, 1.]) + 1e-3); e = p + d * l; P = [p, p + d * l * .35 + q * l * .08 * s, p + d * l * .7 - q * l * .05 * s, e]; W.append(([p - d * r * .8] + P[1:] if k < 4 else P, [r, r * .84, r * .72, r * .60])); S = spline(P, 26); i = 9 + int(g.integers(8)); o.append(hoop(1., 0, .10, n=20).sc(1, 1, .5).sc(np.interp(i, [0, 25], [r, r * .6]) * 1.03).rot('x', g.uniform(-25, 25)).T(M4(frame(nz(S[i + 1] - S[i])), S[i])))
        if k == 0 or g.random() < .16: o.append(horn2([e - d * .02, e + d * r * 1.2, e + d * r * 3.2], [r * .60, r * .42, .003], 'aurum', 8)); T_.append(e); return
        for j in range(2 if k > 1 else 3): h = xyz(g.uniform(0, 360), 1, 0); arm(e, nz(d * .8 + h * g.uniform(.5, .9) + [0, 0, .18]), l * g.uniform(.62, .82), r * g.uniform(.52, .62), k - 1, -s)
    arm(np.array([0, 0, -.1]), nz(np.array([.05, .03, 1.])), H * .34, .40, 4, 1); p = min(T_, key=lambda q: abs(q[2] - H * .55) - .3 * np.hypot(q[0], q[1])); o.append(hang(p, .17, .4)); o.append(carved(W, .066, cols, k=.42)); return join(o)
@neo('DeadTree_A', 'Nature', 'ต้นไม้แห้ง แบบ ก')
def s_da(st): return dead(21, 8.5, (NIGHT, PLUM, hexc('#8a6a8c')))
@neo('DeadTree_B', 'Nature', 'ต้นไม้แห้ง แบบ ข')
def s_db(st): return dead(33, 6.4, (NIGHT, DEEP, hexc('#7d9aa0')))
@neo('ThongKwao', 'Nature', 'ต้นทองกวาว')
def s_kwao(st):
    """the flower of Chiang Mai as a candle tree: a bare trunk turns once about itself and opens into nine arms like a temple candle rack; every arm ends in a bowl of flames, orange claws round a warm light"""
    g = np.random.default_rng(12); FO = (hexc('#c23a16'), hexc('#ff6a1c'), hexc('#ffc06a')); DK = (NIGHT, PLUM, hexc('#a14a4a')); o = []; W = rootruns(.52, 8, 1.5, .62, 6, .30)
    for k in range(3): a = np.radians(k * 120 + np.array([0, 25, 70, 120, 150.])); R = np.array([.42, .24, .20, .22, .42]); Z = np.array([-.1, .8, 1.7, 2.6, 3.3]); W.append((np.c_[np.cos(a) * R, np.sin(a) * R, Z], [.36, .25, .21, .19, .15]))
    claw = petal([(0, 0, 0), (0, -.38, .06), (0, -.82, .40), (0, -.98, .98), (0, -.70, 1.42)], [.07, .17, .20, .13, .004], 40, nu=11, nv=5, rn=3, edges='v', fine=False, t=.030, out_=FO, in_=(hexc('#ffc06a'), CREAM), rim=.012, m='silk', mi='silk'); cup_ = revolve([(.02, -.16), (.13, -.10), (.19, .02), (.21, .12)], 20, 5, .10); cup_ = paint(cup_, NIGHT, PLUM); lit = paint(ball(1., 12, 8, 'lumen', 1.5), dim(AMBER, .8), dim(CORE, 1.), dim(CORE, .9))
    def bloom(p, s, t, az): return (ring_of(claw, 7, 0) + ring_of(claw.rot('x', -26).sc(.84), 5, 20).mv(0, 0, .05) + cup_ + lit.sc(.20).mv(0, 0, .40)).sc(s * .92).rot('y', t).rot('z', az).mv(*p)
    for i in range(9):
        a = i * 40 + g.uniform(-6, 6); up = (6.9, 5.4, 6.1)[i % 3]; r = (1.7, 3.5, 2.7)[i % 3]; b = xyz(a - 40, .38, 3.1); e = xyz(a, r, up); P = [b, b * [.6, .6, 0] + e * [.42, .42, 0] + [0, 0, 3.55 + .06 * (up - 3)], e * [.88, .88, 0] + [0, 0, 3.75 + .30 * (up - 3.4)], e * [1.03, 1.03, 0] + [0, 0, 3.6 + .72 * (up - 3.4)], e]; W.append((P, [.17, .14, .11, .09, .065])); o.append(bloom(e, (1.05, .82, .92)[i % 3], 5, a))
        for j, (u, d) in enumerate(((.50, 34), (.74, -30))): S = spline(P, 40); q = S[int(u * 39)]; e2 = q + xyz(a + d, .85, .75 + .25 * j); W.append(([q, q * .4 + e2 * .6 - [0, 0, .20], e2], [.06, .05, .035])); o.append(bloom(e2, .50 + .08 * (i % 2), 8, a + d))
    o.append(bloom((0, 0, 4.1), .72, 0, 0)); W.append(([(0, 0, 2.8), (.05, 0, 3.6), (0, 0, 4.1)], [.18, .12, .07])); o.append(carved(W, .066, DK, k=.42))
    for i in range(16): p = xyz(g.uniform(0, 360), g.uniform(.9, 3.4), .05); o.append(claw.sc(g.uniform(.24, .34)).rot('x', 78).rot('z', g.uniform(0, 360)).mv(*p))      # fallen claws
    return join(o)
# ------------------------------------------------------------------ new designs of this file that take the place of older ones (both files are loaded first, so that these stay)
from . import s_hero as _h, s_small as _s
from .assets import NEO as _N
if 'RicePatch' not in _N:                                                     # s_small is only half loaded when it was the one that called this file: its old rice may not come after the one below
    _s.neo = lambda name, *a, _f=_s.neo, **k: (lambda f: f) if name == 'RicePatch' else _f(name, *a, **k)
def wound(b, z0, seed=0):
    """saffron cloth wound three times round the trunk b, lowest edge near z0: it lies on the bark, bridges the hollows, follows the swell of the trunk; each turn climbs a little and covers the upper edge of the one below; lowest and
    highest hem are tucked in; a flat knot in front and two short tails that lie on the wood"""
    SC = (SAFF, hexc('#ffa030'), hexc('#ffc469')); fix = lambda q: q.cp(c=np.where((q.c == 1).all(1)[:, None], lin(SAFF), q.c)); v = b.v[(b.v[:, 2] > z0 - 1.9) & (b.v[:, 2] < z0 + 2.2)]; n = 96; zs = np.linspace(z0 - 1.7, z0 + 1.9, 37); C = np.stack([v[np.abs(v[:, 2] - z) < .12][:, :2].mean(0) for z in zs]); cx = np.array([np.convolve(np.pad(C[:, i], 4, 'edge'), np.ones(9) / 9, 'valid') for i in (0, 1)]).T; a = np.linspace(0, 2 * np.pi, n, endpoint=False); R = []
    for z, c in zip(zs, cx):
        q = v[np.abs(v[:, 2] - z) < .10][:, :2] - c; an, ra = np.arctan2(q[:, 1], q[:, 0]), np.hypot(*q.T); d = np.angle(np.exp(1j * (a[:, None] - an[None]))); act = np.where(np.abs(d) < .075, ra[None] * np.cos(d), 0).max(1); u = np.stack([np.cos(a), np.sin(a)], 1); h = (q @ u.T).max(0); k = np.cos(a[:, None] - a[None]); hull = np.where(k > .2, h[None] / np.maximum(k, .2), 9e9).min(1); R.append(np.stack([act, np.maximum(hull - act, 0)]))
    R = np.array(R); R[:, 0] = (R[:, 0] + np.roll(R[:, 0], 1, 1) + np.roll(R[:, 0], -1, 1)) / 3
    def at_(ang, z, span=.5):
        """radius of the cloth and centre there"""
        i = np.clip((z - zs[0]) / (zs[1] - zs[0]), 0, len(zs) - 1.001); i0 = i.astype(int); f = i - i0; Q = R[:, 0] + span * R[:, 1]; j = (ang % (2 * np.pi)) / (2 * np.pi) * n; j0 = j.astype(int) % n; e = j - np.floor(j); r = (Q[i0, j0] * (1 - e) + Q[i0, (j0 + 1) % n] * e) * (1 - f) + (Q[i0 + 1, j0] * (1 - e) + Q[i0 + 1, (j0 + 1) % n] * e) * f; return r, cx[i0] * (1 - f)[..., None] + cx[i0 + 1] * f[..., None]
    o = []; m = 11; hb = .42
    for t in range(3):
        rows = []; ph = 2.2 * t + .5
        for i, w in enumerate(np.linspace(0, 1, m)):
            z = z0 + .30 * t + hb * w + (.05 + .035 * t) * np.sin(a - 1.9 - .5 * t) + .020 * np.sin(3 * a + ph); lo, hi = 1 - min(1, w * 5), max(0, 1 - (1 - w) * 5); r, c = at_(a, z, .55 * (1 - .85 * lo * (t == 0)) * (1 - .85 * hi * (t == 2))); hem = (-.035 if t == 0 else .012) * lo - .035 * hi; fold = .009 * np.sin(2 * np.pi * (w * 3.2 + .22 * np.sin(2 * a + ph) + .10 * np.sin(5 * a + ph))) * min(1, 5 * w, 5 * (1 - w)); r = r + .020 + .010 * math.sin(math.pi * w) + hem + fold; rows.append(np.c_[c + np.stack([np.cos(a), np.sin(a)], 1) * r[:, None], z])
        o.append(fix(sheet(np.stack(rows)[:, ::-1], .012, SC, (SAFF, SAFF), m='silk', rm='silk', rim=.008, closed=True)))
    fr = -np.pi / 2 + .06; on = lambda da, z, lift: (lambda r, c: np.array([c[0, 0] + math.cos(fr + da) * (r[0] + lift), c[0, 1] + math.sin(fr + da) * (r[0] + lift), z]))(*at_(np.array([fr + da]), np.array([z]))); zk = z0 + .62; so = dict(m='silk', rm='silk', out_=SC, in_=(SAFF, SAFF), t=.014, rim=.009, bead=False, taper=False)
    for da, L, wd in ((.10, 1.15, .13), (-.13, 1.40, .15)): sp = [on(da * k_, zk - L * f_, li) for k_, f_, li in ((.15, 0, .075), (.6, .22, .075), (.9, .60, .065), (1.25, 1., .075))]; o.append(fix(petal(sp, np.array([.45, .85, 1., 1.05]) * wd, 16, folds=4, flute=.10, nv=11, nu=20, **so)))
    K = on(0, zk, .055); o.append(paint(revolve([(.004, -.15), (.10, -.10), (.125, .0), (.10, .10), (.004, .15)], 18, 6, .14, .8, 'silk'), *SC).sc(1, .62, 1).rot('y', 84).mv(*K)); return join(o)
@neo('YangNa_A', 'Nature', 'ต้นยางนา')
def s_yanga(st):
    """parasol giant with one slow bend: three trunks twisted like cloth and grown into one skin, one after the other lets go at a different height and becomes the handle of an umbrella; roots, boughs and trunk are one carved piece"""
    o = []; TC = (TEAL, TEAL, CELADON); lit = (dim(AMBER, .20), dim(FERN, .30), dim(FERN, .26)); cx = lambda z: np.array([1.7 * np.sin(np.pi * np.clip(z, 0, 34) / 30), .5 * np.sin(np.pi * np.clip(z, 0, 34) / 22), 0]); W = []
    def strand(k, zt): Z = np.r_[-.9, .6, 2.4, np.arange(6.0, zt + .1, 3.6)]; Rr = np.interp(Z, [-.9, .6, 2.4, 6, 20, 30], [1.25, .92, .70, .62, .54, .36]); a = np.radians(k * 120 + 100 + Z * 20); return [cx(z) + [math.cos(q) * r, math.sin(q) * r, z] for q, r, z in zip(a, Rr, Z)]
    U = [(.4, .6, 35.6, 7.2, 5, 0, 29.0), (-7.9, 2.4, 27.6, 4.3, 14, 1, 20.6), (8.6, -2.4, 30.4, 4.1, 17, 2, 24.4), (-3.4, -6.0, 23.6, 2.5, 20, 1, 14.0), (6.2, 9.2, 28.6, 2.4, 22, 2, 18.0)]
    for i, (x, y, z, r, ti, k, zl) in enumerate(U):
        S_ = strand(k, zl); e = S_[-1]; top = np.array([x, y, z + r * .30]); q3 = np.array([x, y, z]); d = q3 - e; ax = math.degrees(math.atan2(y - e[1], x - e[0])); go = [e + d * [.30, .30, .34], e + d * [.78, .78, .66], q3, top]
        W.append((S_ + go, np.r_[1.00, .84, .76, np.interp(np.arange(len(S_) - 3), [0, max(1, len(S_) - 4)], [.70, .56 - .06 * i]), .42, .28, .16, .08]) if i < 3 else ([S_[-2] * .5 + e * .5, e] + go, [.34, .36, .28, .18, .11, .06]))
        o.append(canopy(r, r * .36, 24, TC, lit, lip=.08, finial=.45).rot('y', ti * .75 if i else ti).rot('z', ax).mv(x, y, z)); d = np.array([math.cos(math.radians(ax + 60)), math.sin(math.radians(ax + 60)), 0]) * r * .45; s_ = .16 * r ** .5 + .10; o += [khom(s_, s_ * 2.0, tails=5, L=s_ * 1.7).mv(x + d[0], y + d[1], z - s_ * 3.6), tube([(x + d[0], y + d[1], z - s_ * 1.1), (x + d[0], y + d[1], z + r * .22)], .014, 5, 'aurum')]
    b = carved(W + rootruns(1.55, 9, 2.6, 1.05, 14, .27), .128, (hexc('#5f3436'), hexc('#8a5048'), hexc('#a4655a'), hexc('#bd8272'), hexc('#d6a591')), k=.45, hz=34., gold=((0, .8), (1, 2.9), (2, 5.0))); o.append(b)
    o.append(wound(b, 2.72)); return join(o)
GOLD5 = ((hexc('#c98a2a'), hexc('#ffe08a')), (hexc('#8fae4a'), hexc('#dfe59a')), (hexc('#b8652a'), hexc('#ffc06a')), (hexc('#d9a0a0'), hexc('#fff0d8')), (hexc('#7a4a5a'), hexc('#e0a070')))
def grain(l=.022, w=.0052, aw=0.):
    """one grain: an almond of six faces, with a bristle if aw > 0"""
    a = np.arange(3) * np.pi / 1.5; V = np.r_[[[0, 0, 0]], np.stack([np.cos(a) * w, np.full(3, l * .42), np.sin(a) * w * .9], 1), [[0, l, 0]]]; F = [(0, 1 + i, 1 + (i + 1) % 3) for i in range(3)] + [(4, 1 + (i + 1) % 3, 1 + i) for i in range(3)]; p = Part(V, np.c_[np.array(F), np.full(6, -1)], m=mid('silk')); p = p if (normals(p) * (V - V.mean(0))).sum() > 0 else p.flip(); return p if not aw else p + tube([(0, l * .9, 0), (0, l + aw, .004)], .0008, 3, 'silk', cap=False)
def ricehead(kind, seed, L=.30):
    """five heads of rice, from the end of the stem (0, 0, 0), leaning to -Y. 0 heavy arch, 1 young upright spear, 2 fan of side ears, 3 pale with bristles, 4 old copper head that hangs like a plait"""
    from .a_nature import place
    g = np.random.default_rng(seed); S = np.array([[(0, 0, 0), (0, -.20, .16), (0, -.56, .10), (0, -.74, -.36)], [(0, 0, 0), (0, -.05, .34), (0, -.15, .68), (0, -.34, .95)], [(0, 0, 0), (0, -.14, .28), (0, -.42, .38), (0, -.72, .16)], [(0, 0, 0), (0, -.12, .32), (0, -.36, .56), (0, -.70, .58)], [(0, 0, 0), (0, -.18, .08), (0, -.32, -.24), (0, -.36, -.72)]][kind]) * L; ax = [spline(S, 24)]; thin_ = lambda q, k: q[np.linspace(0, len(q) - 1, k).round().astype(int)]
    if kind == 2: ax += [spline([ax[0][i], ax[0][i] + np.array([s * .16, -.10, .10]) * L * 1.3, ax[0][i] + np.array([s * .30, -.26, -.10]) * L * 1.3], 16) for i, s in ((3, 1), (6, -1), (9, 1), (12, -1))]
    o = [tube(thin_(ax[0], 8), np.linspace(.0030, .0010, 8), 3, 'celadon', cap=False).tint(lin(hexc('#c9cf8a')))] + [tube(thin_(q, 5), .0010, 3, 'celadon', cap=False).tint(lin(hexc('#c9cf8a'))) for q in ax[1:]]; n = (34, 22, 15, 24, 40)[kind]; P, D, N, C = [], [], [], []; c0, c1 = [lin(c) for c in GOLD5[kind]]
    for j, q in enumerate(ax): m = n if j == 0 else 11; u = np.linspace(.12, 1, m); f = u * (len(q) - 1); w = np.stack([np.interp(f, np.arange(len(q)), q[:, i]) for i in range(3)], 1); T = nz(np.gradient(w, axis=0)); b = np.arange(m) * 2.39996 + j; s = nz(np.cross(T, [1., .01, 0])); r = nz(np.cross(T, s)); d = np.cos(b)[:, None] * r + np.sin(b)[:, None] * s; P.append(w + d * .002); D.append(nz(T * 1.25 + d * (.75 if kind != 1 else .35) - [0, 0, .25 if kind in (0, 2, 4) else 0])); N.append(d); C.append(c0 + (c1 - c0) * np.clip(g.normal(.5, .28, (m, 1)), 0, 1))
    P, D, N, C = [np.concatenate(x) for x in (P, D, N, C)]; return join(o + [place(grain(aw=.045 if kind == 3 else 0), P, D, N, g.uniform(.85, 1.2, len(P)) * (1.25 if kind == 4 else 1.1), C)])
def glowhead(seed, L=.30, n=26):
    """a heavy ripe head from the end of the stem (0, 0, 0), bows over to -Y and hangs: large grains in one gold that glows from inside, brighter towards the tip"""
    from .a_nature import place
    g = np.random.default_rng(seed); a = spline(np.array([(0, 0, 0), (0, -.20, .15), (0, -.52, .02), (0, -.66, -.44)]) * L, 24); u = np.linspace(.16, 1, n); f = u * (len(a) - 1); w = np.stack([np.interp(f, np.arange(len(a)), a[:, i]) for i in range(3)], 1); T = nz(np.gradient(w, axis=0)); b = np.arange(n) * 2.39996; s = nz(np.cross(T, [1., .01, 0])); r = nz(np.cross(T, s)); d = np.cos(b)[:, None] * r + np.sin(b)[:, None] * s
    q = grain(.034, .0085); q = q.cp(m=np.full(len(q.f), mid('lumen'))); c = np.array([lin(dim(hexc('#f08a24'), .24)), lin(dim(hexc('#ffc24a'), .40))]); return tube(a[np.linspace(0, 23, 7).round().astype(int)], np.linspace(.0036, .0012, 7), 3, 'celadon', cap=False).tint(lin(hexc('#c9cf8a'))) + place(q, w + d * .003, nz(T * 1.2 + d * .6 - [0, 0, .3]), d, g.uniform(.9, 1.2, n) * np.interp(u, [.16, .4, 1], [.8, 1.1, .85]), c[0] + (c[1] - c[0]) * (u[:, None] * .7 + .3 * g.random((n, 1))))
@neo('RicePatch')
def s_rice(st):
    """a square of rice in the wind, 1.42 m: two straight rows of five tussocks along y, 71 cm apart, so that the water shines between them and the rows run on from square to square; one clean teal-to-cream silk for all blades, all heads
    heavy, gold and lit from inside, bowed the same way"""
    g = np.random.default_rng(10); o = []; H = [glowhead(60 + v) for v in range(4)]; col = (TEAL, CELADON, hexc('#cfe0b4'))
    for r_ in (-1, 1):
        for j in range(5):
            x, y = r_ * .355 + g.normal(0, .012), (j - 2) * .284 + g.normal(0, .02); big = g.uniform(.88, 1.10)
            for i in range(9): a = i * 40 + g.uniform(-14, 14); l, le = g.uniform(.44, .62) * big, g.uniform(.10, .26); o.append(lf([(0, 0, 0), (0, -le * .22, l * .5), (0, -le * .66, l * .88), (0, -le * 1.35, l * .92)], np.array([.55, 1., .72, .03]) * g.uniform(.016, .023), 24, nu=6, nv=3, col=col).rot('z', a).mv(x + g.normal(0, .014), y + g.normal(0, .014), 0))
            for i in range(4): a = g.normal(-60, 26); h = g.uniform(.56, .74) * big; ln = g.uniform(.04, .11); p0 = np.array([x + g.normal(0, .02), y + g.normal(0, .02), 0]); e = p0 + xyz(a - 90, ln, h); o += [tube(np.array([p0, p0 * .4 + e * .6 + [0, 0, h * .06] - xyz(a - 90, ln * .35, 0), e]), .0036, 3, 'celadon', cap=False).tint(lin(hexc('#a9bf6e'))), H[(i + j) % 4].sc(g.uniform(.95, 1.25)).rot('z', a).mv(*e)]
    return join(o)
@neo('BananaPlant_B', 'Nature', 'ต้นกล้วย แบบ ข')
def s_ban3(st):
    """a family of three rolled stems: mother, daughter and a sprout that is still a rolled candle; few broad sails, two torn into ribbons, and a hand of gold fruit in the arm of the mother"""
    g = np.random.default_rng(6); o = []
    def stem(x, y, h, r, tx, ty): P = [(x, y, -.25), (x, y, .1), (x + tx * .3, y + ty * .3, h * .5), (x + tx, y + ty, h)]; o.append(swell(P, [r * 1.25, r * 1.2, r * .86, r * .52], (hexc('#5a7a4a'), CELADON, hexc('#d8dc90')), n=30, k=18, m='celadon', ribs=3)); return np.array(P[-1])
    def sail(p, a, L, up, w, col, torn=0): q = petal([(0, 0, -.12), (0, -L * .10, L * .20 * up), (0, -L * .42, L * .50 * up), (0, -L * .80, L * .42 * up), (0, -L * 1.02, L * (.12 * up - .10))], [.04, .07, w, w * 1.05, .02], 34, nu=26, nv=11, t=.014, out_=col, in_=(CELADON, CREAM), rim=.0, folds=7, flute=.05, bead=False, m='silk', mi='silk'); o.append(q.rot('z', a).mv(*p))
    a, b, c = stem(-.18, .05, 1.70, .19, -.16, .05), stem(.36, -.12, 1.05, .14, .16, -.06), np.array([-.05, -.48, 0.])
    for i in range(5): sail(a, 40 + i * 137.5, 1.95 * g.uniform(.82, 1.08), (1.35, .95, .70, 1.1, .5)[i], .33, (GR, (TEAL, CELADON, CREAM), (hexc('#4f7a4a'), hexc('#9dbb5a'), YL[2]))[i % 3])
    for i in range(4): sail(b, 100 + i * 130, 1.30 * g.uniform(.8, 1.1), (1.3, .8, .55, 1.0)[i], .24, ((TEAL, CELADON, CREAM), GR)[i % 2])
    for p, L, w, s in ((a, 1.5, .10, 1), (b, 1.0, .08, 2)):                     # a sail torn into ribbons along its rib
        z0 = 215 * s; r = path3([(0, 0, 0), (0, -L * .35, L * .30), (0, -L * .80, L * .10), (0, -L * 1.0, -L * .25)], 20); o.append(tube(r, np.linspace(.020, .006, 20), 6, 'celadon').tint(lin(CELADON)).rot('z', z0).mv(*p))
        for j in range(7): q = r[4 + j * 2]; e = 1 - abs(j - 3) * .13; [o.append(lf([(0, 0, 0), (sg * .10 * e, -.05, .01), (sg * .24 * e, -.12, -.09 - .02 * j), (sg * .30 * e, -.15, -.24 * e)], [.05, .07, .05, .008], 14, side=(0, 1, 0), nu=6, nv=3, col=(CELADON, hexc('#c8c070'), hexc('#d99a5a')), m='silk').mv(*q).rot('z', z0).mv(*p)) for sg in (-1, 1)]
    o.append(swell([c - [0, 0, .2], c + [0, 0, .2], c + [.03, -.02, .7], c + [.10, -.06, 1.15]], [.07, .075, .055, .008], (TEAL, CELADON, CREAM), n=26, k=12, m='celadon', ribs=2))      # rolled sprout
    n = path3([a + [0, 0, -.12], a + [-.10, -.28, .28], a + [-.16, -.52, .06], a + [-.16, -.56, -.36]], 24); o.append(tube(n, np.linspace(.040, .022, 24), 8, 'celadon').tint(lin(TEAL))); o.append(ringpetals(5, 0, .015, ((0, 0), (.07, -.07), (.075, -.22), (.0, -.36)), .085, 40, (LACQ, hexc('#7a2440')), (CORAL, CORAL), .008, rim=.005, nu=10, nv=7).mv(*n[-1]))
    for k in range(3): o.append(join([lf([(0, 0, 0), (0, -.075, .015), (0, -.12, .10)], [.022, .030, .023, .005], -60, nu=5, nv=5, col=YL, m='silk').rot('z', j * 40 + 20 * k) for j in range(9)]).mv(*(n[13 + 3 * k])))
    return join(o)
@neo('HyacinthRaft', 'Nature', 'แพผักตบชวา ยาว 5 เมตร')
def s_raft(st):
    """a drifting garden, 5 m long: rosettes of spoon leaves on celadon floats in three sizes, close in the middle and loose at the rim, lilac candles of different height, a few glowing buds"""
    from .a_nature import place
    g = np.random.default_rng(31); rim = lambda a: 1 / np.sqrt((np.cos(a) / 2.5) ** 2 + (np.sin(a) / 1.4) ** 2) * (1 + .14 * np.sin(2 * a + .4) + .10 * np.sin(3 * a + 1.8) - .30 * np.exp(-(np.angle(np.exp(1j * (a - 4.4))) / .24) ** 2)); C = []
    for r in (.30, .22, .155):                                                 # discs that do not overlap, large ones first
        for _ in range(900):
            x, y = g.uniform(-3, 3), g.uniform(-2, 2); q = math.hypot(x, y) / rim(math.atan2(y, x))
            if q < 1.02 and all((x - a) ** 2 + (y - b) ** 2 > (.80 * (r + s)) ** 2 for a, b, s, _ in C): C.append((x, y, r, q))
    PAL = (GR, (TEAL, CELADON, CREAM), (hexc('#3f7a5a'), hexc('#8fbf7a'), hexc('#e8e6a0')), (TEAL, hexc('#6fae9a'), LV[-1])); U = []
    for c in PAL:                                                              # a rosette: seven spoons, floats, a cushion below that covers the water
        for s in (0, 1): h = np.random.default_rng(70 + s); U.append(join([paint(ball(1., 6, 4, 'celadon').sc(.17, .17, .26).rot('x', 20).mv(0, -.22, .12), TEAL, CELADON, CREAM).rot('z', a) for a in range(0, 360, 120)] + [lf([(0, -.16, .16), (0, -.36, .46 * k), (0, -.66, .66 * k), (0, -1.0, .60 * k), (0, -1.14, .50 * k)], [.05, .14, .38, .32, .02], 26, nu=6, nv=3, col=c).rot('z', a + h.uniform(-9, 9)) for i, a in enumerate(np.arange(6) * 60 + 25 * s) for k in (h.uniform(.45, 1.05),)] + [paint(revolve([(.02, .10), (.40, .07), (.70, -.04)], 9, 3, .05, 0, 'celadon', cap=False), hexc('#2a4a4a'), TEAL)]))
    fl = join([lf([(0, 0, 0), (0, -.022, .010), (0, -.040, .006)], [.004, .015, .003], 20, nu=4, nv=3, col=(LV[0], hexc('#d8b8ea'), CREAM), m='silk').rot('z', a) for a in range(0, 360, 72)] + [paint(ball(.007, 5, 3, 'glaze'), AMBER, YL[1]).mv(0, 0, .006)]); cd = join([fl.rot('x', 62).sc(1.25 - .055 * k).mv(0, -.018, k * .019).rot('z', k * 137.5) for k in range(9)]); o = []
    for i, (x, y, r, q) in enumerate(C):
        o.append(U[int(g.integers(len(U)))].sc(r * 1.12).rot('z', g.uniform(0, 360)).rot('x', g.uniform(-5, 5)).mv(x, y, .012))
        if r > .2 and g.random() < .34: h = g.uniform(.20, .40); e = np.array([x + g.normal(0, .02), y + g.normal(0, .02), h]); o += [tube(np.array([(x, y, 0), (x + .01, y, h * .5), e]), .0065, 5, 'celadon').tint(lin(CELADON)), cd.sc(g.uniform(.85, 1.25)).mv(*e)]
        elif r > .2 and g.random() < .10: o.append(paint(ball(1., 10, 7, 'lumen').sc(.030, .030, .045).mv(x, y, .13), dim(AMBER, .5), dim(CORE, .8)) + tube([(x, y, 0), (x, y, .11)], .006, 5, 'celadon').tint(lin(CELADON)))
    return join(o)
from .assets import NEO
for _n in ('YangNa_B', 'RainTree', 'BodhiTree', 'BanyanTree', 'TeakTree', 'KhasiPine', 'CherryBlossom', 'Frangipani', 'GoldenShower', 'FlameTree', 'CoconutPalm', 'SugarPalm', 'ArecaPalm', 'BananaPlant', 'BananaPlant_B', 'BambooClump', 'TreeFern', 'DeadTree_A', 'DeadTree_B', 'ThongKwao'): NEO[_n] = deep(NEO[_n])
