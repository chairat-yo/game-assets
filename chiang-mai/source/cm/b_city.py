"""The modern city rebuilt from photographs (Wikimedia Commons, December 2026). Takes the place of the first drafts of a_city.py for N and H.
Walls are built flat as in a_city.py (x across, z up, front looks to -y) and set in place with edge, at and bend."""
import numpy as np, math, os
from .geo import *
from . import kit as K, t_city as T, a_city as A, sdf as D
from .kit import horn
from .a_city import *
from .a_city import _t, _npz
A._npz('city_text').update({k: v for k, v in np.load(os.path.join(T.DATA, 'cityr_text.npz')).items()})
_text = text
tw = tc                                                                        # plain factor: for wood, brick, stone and concrete, whose sheets have a colour of their own
# ---- far detail levels: whole small parts go first (most triangles for the least area seen), so that the exporter need not crush walls and frames
FULL = dict(KadSuanKaew=110, KadSuanKaew_Entrance=111, SuanDokHospital=397, CMU_Gate=253, CMU_SalaTham=194, CMU_ClockTower=43, CMU_Faculty=163, AngKaew_Pavilion=17.4, AngKaew_Embankment=132, WarorotMarket=335, WarorotMarket_Atrium=310, LamyaiFootbridge=73, SanPaKhoiMarket=284, SanPaKhoi_WoodShops=105, RailwayStation=114,
            NimmanCafe=114, NimmanMall=75, ColonialHouse=98, CondoBlock=112, NightBazaarArcade=120, OldCinema=46, GasStation=61, WatergateTower=14, IronBridge=33, IronBridge_End=6.2, NawaratBridge=35, NawaratBridge_End=25)   # thousands of triangles, detail 0
def tris(p):
    """cuts all quads along one diagonal: the back of a creased sheet, made from this copy, then runs parallel to its front and cannot poke through"""
    k = p.f[:, 3] >= 0; f, u = p.f, p.uv; g = np.concatenate([np.c_[f[:, :3], np.full(len(f), -1)], np.c_[f[k][:, [0, 2, 3]], np.full(k.sum(), -1)]]); return p.cp(f=g, uv=np.concatenate([u[:, [0, 1, 2, 2]], u[k][:, [0, 2, 3, 3]]]), m=np.concatenate([p.m, p.m[k]]))
def slim(p, budget, seed=0, hold=None):
    """hold: a material whose parts all stay (the bars and hands of a clock)"""
    F = np.where(p.f < 0, p.f[:, [2]], p.f); tr = np.where(p.f[:, 3] < 0, 1, 2)
    if tr.sum() <= budget: return p
    _, w = np.unique(np.round(p.v, 3), axis=0, return_inverse=True); G = w.ravel()[F]; lab = np.arange(G.max() + 1)
    while True:
        new = lab.copy(); np.minimum.at(new, G.ravel(), np.repeat(lab[G].min(1), 4)); new = new[new]
        if (new == lab).all(): break
        lab = new
    _, c = np.unique(lab[G[:, 0]], return_inverse=True); n = c.max() + 1; lo, hi = np.full((n, 3), 1e9), np.full((n, 3), -1e9); i = np.repeat(c, 4); V = p.v[F.ravel()]; np.minimum.at(lo, i, V); np.maximum.at(hi, i, V); e = np.sort(hi - lo, 1) + .01; t = np.bincount(c, tr)
    leaf = np.bincount(c, np.isin(p.m, [mid(x) for x in ('leaf', 'cityleaf', 'grass')])) > 0; area = e[:, 2] * e[:, 1] + .06 * e[:, 2]; val = area / t * np.exp(RNG(seed + 3).normal(size=n) * .45) * np.where(leaf, 6., 1.); val = np.where(area > e[:, 2].max() ** 2 * .02, 1e6 + area, val)
    if hold: val = np.where(np.bincount(c, p.m == mid(hold)) > 0, 1e7, val)
    o = np.argsort(-val); k = np.zeros(n, bool); k[o[np.cumsum(t[o]) <= max(budget, t[o[0]])]] = True; k |= val >= 1e6; return p.cp(f=p.f[k[c]], m=p.m[k[c]], uv=p.uv[k[c]])
_asset = asset
def asset(name, group, thai, **k):
    def d(f):
        def g(st): p = f(st); return slim(p, max(FULL[name] * 1000 * (1, .25, dict(CondoBlock=.17, OldCinema=.13, KadSuanKaew=.12).get(name, .07))[st.lod], 3500), hold=dict(CMU_ClockTower='metal').get(name)) if st.lod and st.k != 'S' and name in FULL else p
        g.__name__, g.__doc__ = f.__name__, f.__doc__; _asset(name, group, thai, **k)(g); return f
    return d
def lin(c): c = np.asarray(c, float); return np.where(c <= .04045, c / 12.92, ((c + .055) / 1.055) ** 2.4)
def tc(st, n, s=None, h=None):
    """paint on the near white sheets (enamel, render, cloth): tints are multiplied in linear light, so a dark or strong colour typed as #rrggbb came out far too pale. In N it is now the colour one sees; pale tones stay plain factors"""
    c = tw(st, n, s, h)
    if st.k != 'N': return c
    v = c.max(); k = max(sstep(.28, .45, (v - c.min()) / max(v, 1e-6)), sstep(-.85, -.55, -v)); return c * (1 - k) + k * lin(c) / .79
def seen(st, m, n, h=None):
    """factor that makes material m look like the colour n in N (mean of its sheet, linear)"""
    M = dict(cityrender=(.765, .748, .664), rooftile=(.349, .122, .045), tilepale=(.466, .468, .468), kadbrick=(.31, .165, .114), silverwood=(.217, .185, .15), kingmarble=(.65, .642, .607), citycrete=(.426, .404, .349), enamel=(.80, .793, .761), concrete=(.328, .316, .273), brickwall=(.291, .14, .08), brick=(.352, .147, .078), paint=(.765, .748, .664)); return lin(hexc(n)) / ar(*M[m]) if st.k == 'N' else hexc(h or n)
def text(st, key, h, d=.05, m='metal', tint=None, back=False, w=None):
    """raised word; with w it shrinks until it fits that width"""
    if w is not None: L = A._npz('city_text')[key + '_l']; h = min(h, w / float(L[:, 0].max() - L[:, 0].min()))
    return _text(st, key, h, d, m, tint, back)
def grooves(x0, x1, Z, y=0., t=.022, tint=(.42, .42, .41)):
    """shadow joints across a rendered wall"""
    return bars([(x0, z - t / 2, x1, z + t / 2) for z in Z], y - .003, .01, 0, 'concrete', tint)
def vjoints(X, z0, z1, y=0., t=.022, tint=(.42, .42, .41)): return bars([(x - t / 2, z0, x + t / 2, z1) for x in X], y - .003, .01, 0, 'concrete', tint)
def grille(st, H, y=-.05, sp=.13, tint=None, hz=3, r=.012):
    """white window bars welded to a frame, in front of the openings H"""
    if st.lod: return Part()
    t = tc(st, '#dfe1dd', CREAM) if tint is None else tint; A_, B_ = [], []; V = []
    for a, b, c, e in np.asarray(H, float).reshape(-1, 4):
        n = max(2, round((c - a) / sp)); X = np.linspace(a, c, n + 1); V += [(x - r * .6, b, x + r * .6, e) for x in X]; V += [(a, z - r, c, z + r) for z in np.linspace(b + .02, e - .02, hz)]
    return bars(V, y, .012, 0, 'metal', t)
def rot3(p, k, n=3): return p.rot('z', 360 / n * k)
# ------------------------------------------------------------------ Suan Dok hospital
# Photographs: Commons "Maharaj Nakorn Chiang Mai Hospital 2.jpg", "... 3.jpg" and the aerial view "Maharaj Nakorn Chiang Mai Hospital.jpg".
# - Sujinno building: plan is a triangle whose three sides are hollow curves and whose three tips are cut off by blank walls about 15 m wide, turned 60 degrees outwards.
# - Every curve: 7 bays between columns, 4 windows a bay, 12 storeys of 3.3 m over a two-storey foot; chord about 38 m, hollow about 6.5 m deep, height 50 m (measured from the convergence of the photo).
# - Storey: white parapet band 1.95 m, folded: its lower half stands upright, the upper half leans back; a thin joint runs along the fold. Window strip 1.4 m, set back .5 m, sliding sashes, green curtains, white grilles on the lower eight storeys.
# - Crown: a curved beam on posts at the bay lines with open slots under it; the tips rise 1 m higher. Tip walls: level joints at every storey, one upright slot with small windows in the middle, gold name near the top.
# - Foot from below: dark recess with plants, white corrugated cladding, a dark strip window, a pale green trough with hanging creepers.
# - In front: two flights of black granite steps, lamp posts with dark lotus buds, trellis hedges, flower beds. (The statue stays away: a flower basin takes its place.)
# - Sriphat building to the right: 11 bright parapet bands that stand out 1.8 m with sharp corners over a pink foot: small square windows, two white stripes, mustard beam, buttresses in turn mustard and brown.
HS = dict(R=30.7, L=40.8, b=40.4, a=15.0, fl=3.35, z0=7.8, n=12, top=50.4)
def hedge(st, w, d, h, seed=0, size=.24, kind=(0, 0, 1), dens=1.):
    """clipped hedge standing at the origin, w along x: dense small leaves over a dark core"""
    g = RNG(seed + 5); o = []; size = size * (1, 1.9, 4)[st.lod]; n = max(8, int((2 * (w + d) * h + w * d) / size ** 2 * 1.25 * dens / st.pick(1, 1.6, 2))); A_ = ar(w * h, d * h, w * h, d * h, w * d); f = g.choice(5, n, p=A_ / A_.sum()); a, b = g.random(n) - .5, g.random(n); z = b * h; x, y, yaw, el = np.zeros(n), np.zeros(n), np.zeros(n), g.normal(size=n) * 22 - 14
    for i, (X, Y, r) in enumerate(((a * w, 0 * a - d / 2, 0), (0 * a + w / 2, a * d, 90), (a * w, 0 * a + d / 2, 180), (0 * a - w / 2, a * d, -90), (a * w, (b - .5) * d, 0))): k = f == i; x[k], y[k], yaw[k] = X[k], Y[k], r
    k = f == 4; z[k] = h; el[k] = -75 + g.normal(size=k.sum()) * 15; bump = .07 * vnoise(np.c_[x, y, z] * .9, 1., seed, 2)[:, None]; C = np.c_[x, y, np.maximum(z, size * .4)] + bump
    o.append(cards(C, g.choice(kind, n), np.c_[g.normal(size=n) * 60, el, yaw + g.normal(size=n) * 24], size * (.8 + .7 * g.random(n)), g).tint(lambda v: (.62 + .38 * np.clip(v[:, 2] / h, 0, 1))[:, None] * np.ones(3)))
    if st.lod < 2: o.append(boxes([[0, 0, h / 2 - .02]], [[w - .12, d - .12, h - .08]], .03, 'cloth', tc(st, '#26331a', None, '#0f120b')))
    return join(o)
def creeper(st, w, h, seed=0, size=.075, tint=None, y=-.05, thin=.75):
    """curtain of thin hanging shoots from an edge: x 0..w, top at z = 0. Every shoot is a string of small leaves; most are short, a few hang far down, in tufts with gaps between"""
    g = RNG(seed + 55); s_ = size * (1, 2.2, 5.)[st.lod]; n = max(6, int(w / .055 * thin / (1, 2.6, 8)[st.lod] / st.pick(1, 1.4, 2))); x = g.random(n * 3) * w; nz_ = vnoise(np.c_[x * .55, 0 * x, np.full(len(x), seed)], 1., 3, 2) + .5; x = x[g.random(len(x)) < np.clip(1.7 * nz_ - .30, .04, 1)][:n]; nz_ = vnoise(np.c_[x * .55, 0 * x, np.full(len(x), seed)], 1., 3, 2) + .5; L = h * np.clip(.10 + .62 * nz_ * g.random(len(x)) ** 1.1 + .55 * (g.random(len(x)) < .10) * g.random(len(x)), .06, 1.15); m = np.maximum(1, (L / (s_ * .82)).astype(int)); I = np.repeat(np.arange(len(x)), m); j = np.concatenate([np.arange(k) for k in m] or [np.zeros(0, int)]); f = j / m[I]; sw = g.normal(size=len(x)) * .10
    C = np.c_[x[I] + sw[I] * f + g.normal(size=len(I)) * s_ * .30, y - .05 - .10 * g.random(len(x))[I] * (1 - .6 * f) + g.normal(size=len(I)) * .012, -j * s_ * .82 - s_ * .3]; S_ = s_ * (1.35 - .55 * f) * (.75 + .5 * g.random(len(I))); k = int(w / s_ * 1.6 * thin); e = g.random(k) * w; C = np.r_[C, np.c_[e, y - .06 + g.normal(size=k) * .07, -.03 + g.random(k) * .13 + .10 * vnoise(np.c_[e * .8, 0 * e, 0 * e], 1., seed + 4, 2)]]; S_ = np.r_[S_, s_ * (1.0 + .7 * g.random(k))]; n = len(C); return cards(C, g.integers(0, 2, n), np.c_[180 + g.normal(size=n) * 34, g.normal(size=n) * 16 - 8, g.normal(size=n) * 34], S_, g, tint)
def awnpanes(st, H, g, share=.4, tint=None, y=-.02):
    """top-hung glass panes that stand open at different angles in front of the openings H, two panes to a window"""
    if st.lod > 1 or not len(H): return Part()
    H = np.asarray(H, float); C, S, R = [], [], []
    for a, b, c, e in H:
        for j in (0, 1):
            if g.random() < share: w = (c - a) / 2; C.append((a + w * (j + .5), y, e - .04 - (.0 if g.random() < .7 else .42) * (e - b))); S.append((w * .92, 1, (e - b) * .56)); R.append(-(12 + 26 * g.random()))
    if not C: return Part()
    f = .045; fr = boxes([[0, 0, -.02], [0, 0, -.98], [-.5 + f / 2, 0, -.5], [.5 - f / 2, 0, -.5]], [[1, .03, .05], [1, .03, .05], [f, .03, .92], [f, .03, .92]], 0, 'metal', tint); q = rq([(-.46, -.96, .46, -.04)], 0.); gl = quads(q, 'glass', None, (.62, .74, .72)) + quads(q[:, ::-1], 'glass', None, (.5, .6, .6))
    return arr(fr + gl, rots('x', R), ar(*C), ar(*S))
def hospbanner(st, w=1.9, h=7.2, seed=0):
    """long cloth hung between two floors: white head, sea-green field that darkens downwards, a gold lotus of petals; words lie along it"""
    g = RNG(seed); n = 14; Z = -np.linspace(0, h, n + 1); X = np.linspace(-w / 2, w / 2, 5); P = np.stack([np.stack([x + 0 * Z, -.10 - .10 * np.sin(-Z / h * 3 + x) - .03 * g.normal(size=n + 1).cumsum() / 3, Z], 1) for x in X], 0); p = grid(P, 'cloth'); p = p if normals(p)[:, 1].sum() < 0 else p.flip()
    k = np.clip(-p.v[:, 2] / h, 0, 1)[:, None]; c = np.where(k < .22, st.pick(ar(1, 1, .97), ar(.55, .55, .5), 1.), ar(.10, .60, .60) * (1.05 - k * .75) * st.pick(1, .6, 1)); p = p.cp(c=p.c * 0 + c); q = p + p.flip().mv(0, .012, 0) + rods([(-w / 2 - .1, -.10, 0), (-w / 2 - .1, -.12, -h)], [(w / 2 + .1, -.10, 0), (w / 2 + .1, -.12, -h)], .03, 6, 'metal', (.7, .7, .7))
    for a in (-62, -31, 0, 31, 62): q = q + prism([(0, 0), (.13, .30), (0, .62), (-.13, .30)], .02, 0, 'plastic').tint((.86, .62, .20) if a % 2 == 0 else (.93, .74, .34)).rot('y', a).mv(0, -.20, -1.35)
    if st.k == 'S': return q + text(st, 'welcome', .52, .012, 'plastic', (.95, .97, .95)).rot('y', 90).mv(-.16, -.27, -4.35)
    gd, wh_ = ar(.80, .57, .20), ar(.88, .90, .86); dm = lambda s, x, z, c, d=.012: prism([(0, -s), (s * .62, 0), (0, s), (-s * .62, 0)], d, 0, 'plastic').tint(c).mv(x, -.215 - .035 * np.sin(-z / h * 3), z); q = q + bars([(-w / 2 + .10, z, w / 2 - .10, z + .05) for z in (-1.86, -2.02, -6.72, -6.88)], -.225, .012, 0, 'plastic', gd)      # no words: gold bands and a woven pattern of diamonds that thins out downwards
    for i, z in enumerate(np.arange(-2.55, -6.4, -.62)): f = 1 - .10 * i; q = q + dm(.27 * f, 0, z, wh_ * (1 - .05 * i)) + dm(.13 * f, 0, z, ar(.10, .42, .42), .020) + join([dm(.11 * f, s * .52, z + .31, gd) for s in (-1, 1)]) + (join([dm(.11, s * .52, z - .31, gd) for s in (-1, 1)]) if i == 6 else Part())
    return q
def _hosp_curve(st, front, seed):
    R, L, fl, z0, n = (HS[k] for k in ('R', 'L', 'fl', 'z0', 'n')); h = L / 2; bay = L / 7; g = RNG(seed); o = []; W = tc(st, '#f3f1ea', None, '#8f8d82'); hw = 1.42
    xs = [(-h + i * bay + .32 + j * (bay - .64) / 4 + .11, -h + i * bay + .32 + (j + 1) * (bay - .64) / 4 - .11) for i in range(7) for j in range(4)]
    for f in range(n):
        zs = z0 + f * fl; H = [(a, zs + .06, c, zs + hw) for a, c in xs]; dk_ = f in (3, 7, 10); o.append(wall(st, L, hw + .10, H, 'paint', .26, W * ((.62, .56, .50) if dk_ else (.84, .84, .82)), seg=1.45, x0=-h, z0=zs, dirt=.5, seed=seed + f, bottom=False))
        ut = g.integers(0, 4, 7); ft = tc(st, '#7a6256' if dk_ else '#c9ceca', None, '#6f716a')     # every ward dresses its bay in its own way: curtains, blinds, dark rooms; some sliding lights pushed aside, some panes papered over
        for q in range(4):
            I_ = [i for i in range(28) if ut[i // 4] == q]
            if I_: o.append(wins(st, [H[i] for i in I_], .20, 2, (.68,) if q == 2 else (), .04, .05, seed=seed * 7 + f * 5 + q, kind=('ward', 'office', 'home', 'ward')[q], tint=ft * (1, .92, 1.04, .85)[q], lit=(int(g.integers(len(I_))),) if g.random() < st.pick(.09, .05, 0) else (), glow=glows(st), open_=.30, board=st.pick(0, .08, 0), gl=tc(st, ('#dfe8e0', '#e8e8e4', '#f2efe4', '#c4d0cc')[q]) * (.92 + .16 * g.random())))
        if front:
            kd = np.repeat(g.random(7) < (.45 if f < 5 else .12), 4); o.append(grille(st, [H[i] for i in range(28) if kd[i] and g.random() > st.pick(.0, .25, 0)], -.02, .20, tc(st, '#c6cbc6', None, '#7a7c74'), 2, .010))
            o.append(awnpanes(st, [H[i] for i in range(28) if not kd[i]], g, st.pick(.42, .5, .3), tc(st, '#7a6256' if dk_ else '#dfe4df', None, '#74766e')))
    # columns between the bays, a little in front of the window piers
    X = -h + np.arange(1, 7) * bay; o.append(boxes([[x, .0, z0 + f * fl + .7] for f in range(n) for x in X], [.50, .30, hw + .10], .02, 'paint', W * .98))
    for f in range(n + 1):
        zb = z0 + (f - 1) * fl + hw + .04 if f else 6.8; zt = z0 + f * fl if f < n else z0 + n * fl - .15; m = zb + (zt - zb) * .47
        P = [(0, zb), (.69, zb), (.72, zb + .03), (.72, m - .02), (.695, m - .012), (.695, m + .012), (.72, m + .02), (.46, zt - .03), (.43, zt), (-.02, zt + .02)] if f else [(0, zb), (.22, zb), (.22, zt), (-.02, zt)]
        P = P if not st.lod else [(0, zb), (.72, zb), (.72, m), (.45, zt), (-.02, zt)]; o.append(ledge(st, P, -h, h, 'paint', W, .012, .95, .8, ends=False))
    # crown
    zt = z0 + n * fl - .15; tp = zt + 2.15; o.append(boxes([[s_ * (h - 1.0), .05, zt + 1.35] for s_ in (-1, 1)], [2.1, .7, 2.9], .03, 'paint', W)); o.append(ledge(st, [(-.05, zt + .62), (.34, zt + .62), (.34, tp), (-.05, tp), (-.05, zt + .62)], -h, h, 'paint', W, .012, .95, .6)); o.append(boxes([[x, .14 - .30, zt + 1.05] for x in np.r_[X, -h + .3, h - .3]], [.46, .52, 2.35], .02, 'paint', W)); o += [grooves(a, b_, [zt + 1.42], -.30) for a, b_ in zip(np.linspace(-h, h, 43)[:-1], np.linspace(-h, h, 43)[1:])] if not st.lod else []
    # foot
    P = [(0, 5.2), (.95, 5.2), (1.0, 5.25), (1.0, 6.75), (.92, 6.80), (0, 6.80)]; o.append(ledge(st, P, -h, h, 'paint', tc(st, '#bcd3c6', None, '#5d6a60'), .015, .95, 1.6, ends=False))
    X2 = -h + np.arange(0, 8) * bay; o.append(boxes([[x, -.12, 2.6] for x in X2], [.55, .62, 5.2], .025, 'paint', W * .97)); sw = [(X2[i] + .3 + j * (bay - .6) / 3, 4.52, X2[i] + .3 + (j + 1) * (bay - .6) / 3, 5.18) for i in range(7) for j in range(3)]; o.append(wins(st, sw, .02, 2, (), .05, .05, seed=seed + 90, kind='office', tint=tc(st, '#b9bdb8', None, '#5a5c56'), gl=.85))
    x = np.linspace(-h, h, int(L / .11 / (1, 3, 10)[st.lod]) * 2 + 1); yy = np.where((np.arange(len(x)) // 2) % 2, .045, 0) - .02; P = np.stack([np.c_[x, yy, np.full(len(x), z)] for z in (2.5, 3.5, 4.5)], 1); p = grid(P, 'metal'); p = p if normals(p)[:, 1].sum() < 0 else p.flip(); o.append(weather(st, p.tint(tc(st, '#ecebe4', None, '#85837a')), 1.3, seed, 2.5, 4.5))
    o.append(ledge(st, [(-2.4, 2.38), (.06, 2.38), (.06, 2.50), (-.05, 2.50)], -h, h, 'paint', W * .85, 0, .95, ends=False)); q = wall(st, L, 2.5, [(x0 + .8, .1, x0 + 2.4, 2.1) for x0 in X2[1:-1:2]], 'paint', .1, W * .62, seg=1.5, x0=-h, dirt=1., seed=seed + 3).mv(0, 2.3, 0); o += [q, bars([(x0 + .8, .1, x0 + 2.4, 2.1) for x0 in X2[1:-1:2]], 2.38, .03, 0, 'metal', tc(st, '#454a48')), wall(st, L, 2.5, (), 'paint', .1, W * .62, seg=1.5, x0=-h, dirt=0, seed=1).flip().mv(0, 2.45, 0)]   # the wall has a back: one sees it through the hollow middle
    if front:
        o += [hospbanner(st, seed=seed + i).mv(x, -.80, z0 + 7 * fl + 2.0) for i, x in enumerate((-5.6, 4.7))] if st.k != 'H' else []; [o.append(bush(st, 1.7, .9, 1.4 + .5 * g.random(), seed + i, (0, 1), .40).mv(X2[i] + 1.6 + g.random() * 2, .9, 0)) for i in (0, 1, 5, 6)]
        [o.append(bush(st, 2.6, .8, .75, seed + 20 + i, (2, 2, 0), .34, 1.2).mv(X2[i] + bay / 2, -.75, 0)) for i in (0, 1, 5, 6)]; o.append(boxes([[x, -.62, 13.9] for x in (-9.4, 9.1)], [.34, .20, .24], .02, 'metal', (.25, .25, .25)))
    if st.lod < 2: o += ([ac(st, i).rot('z', 90 * s_).mv(s_ * (h - .02), -.62, z0 + f * fl + .02) for i, (f, s_) in enumerate([(f, (-1, 1)[f % 2]) for f in range(0, n, 3)])])
    p = join(o)
    if front:                                                                  # planters of cement on the ledge over the entrance: the creepers grow from here
        for i in range(7):
            for x in (X2[i] + bay * .28, X2[i] + bay * .72):
                w_ = bay * .40; q = boxes([[0, -.70, 6.98], [0, -.95, 7.17], [0, -.45, 7.17], [-w_ / 2 + .03, -.70, 7.17], [w_ / 2 - .03, -.70, 7.17]], [[w_, .56, .38], [w_ + .06, .08, .07], [w_ + .06, .08, .07], [.08, .5, .07], [.08, .5, .07]], .012, 'concrete', tw(st, '#cfcabd', None, '#6f6d60'), grain=0) + boxes([[0, -.70, 7.15]], [[w_ - .08, .46, .05]], 0, 'soil')
                q = q + bush(st, w_ * .84, .42, .34 + .2 * g.random(), seed + int(x * 7) + 200, (0, 1, 2), .20, 1.2 if st.k != 'H' else .8).mv(0, -.66, 7.14) + creeper(st, w_ - .35, 1.7, seed + int(x * 3), .085, tc(st, '#d8bf86', None, '#a8a07c'), thin=1.15 * st.pick(1, .5, 1)).mv(-w_ / 2 + .175, -.95, 7.21); p = p + q.mv(x, 0, 0)
    if st.k == 'H':                                                             # strands: from the planters up the fronts and down over the entrance, and from the earth on a few window ledges
        cr = lambda f: z0 + (f - 1) * fl + hw + .04 + (fl - hw - .19) * .47
        p = p + vines(st, L - 1.5, 21, 5, seed + 2, dens=.9, size=.78).mv(-h + .75, -.72, 7.1) + vines(st, L - 1.5, 4.8, 13, seed + 3, True, dens=1., size=.62).mv(-h + .75, -.93, 7.18 - 4.8)
        for i, (f, x0, w_, h_, n_) in enumerate(((4, -h + 1.5, 9., 9., 3), (6, 3., 12., 12., 4), (9, -9., 8., 10., 2), (11, 9., 9., 14., 3))): p = p + vines(st, w_, h_, n_, seed + 11 + i, True, dens=.9, size=.72).mv(x0, -.72, cr(f) - h_)
    return bend(p, R)
def _hosp_tip(st, name, seed):
    """blank end wall 15 m wide with its two front edges; x across, outer face at y = 0"""
    a, H, fl, z0 = HS['a'], HS['top'], HS['fl'], HS['z0']; W = tc(st, '#f1efe9', None, '#8d8b80'); Z = z0 + np.arange(-1, 13) * fl - .5; sl = (a / 2 - .75, 3.2, a / 2 + .75, z0 + 12 * fl - .2); o = [wall(st, a, H, [sl], 'paint', .75, W, seg=2.2, dirt=.8, seed=seed)]; o.append(grooves(.02, sl[0], Z)); o.append(grooves(sl[2], a - .02, Z))
    wz = [(sl[0] + .12, z0 + f * fl + .1, sl[2] - .12, z0 + f * fl + 1.45) for f in range(-1, 12)]; o.append(wall(st, 1.5, sl[3] - sl[1], wz, 'paint', .12, W * .80, x0=sl[0], z0=sl[1], dirt=1.2, seed=seed + 1).mv(0, .75, 0)); o.append(wins(st, wz, .82, 2, (.5,), .05, .05, seed=seed + 2, kind='office', tint=tc(st, '#8f9893')))
    o.append(boxes([[a / 2, .55, z0 + f * fl - .35] for f in range(-1, 13)], [1.5, .5, .16], .01, 'paint', W * .9)); g_ = RNG(seed + 31); o += [ac(st, seed + f).mv(a / 2 + (.28 if g_.random() < .5 else -.28), .80, z0 + f * fl - .26) for f in range(-1, 12) if g_.random() < .62]; go = tc(st, '#c99a35', None, '#5f5230')
    if name: o.append(text(st, 'sujin', 1.05, .10, 'metal', go).mv(a * .77, -.02, H - 4.2))
    for x in (.5, a - .5): o.append(rods([(x, .5, H)], [(x, .5, H + 2.6)], .03, 6, 'steel')); o.append(pipe(st, a - .9, 0, H - 4, .07, tint=W * .9)) if x < 1 else None
    if st.k == 'H': o.append(vines(st, a, 22, 5, seed, dens=.8, size=.8))
    return join(o)
def _rack(st, w, d, n):
    """row of slanting solar panels on legs"""
    o = []; pn = boxes([[(i + .5) * w / n - w / 2, 0, 0] for i in range(n)], [w / n - .03, d, .04], .004, 'metal', tc(st, '#26384f', None, '#23282b')).rot('x', 14).mv(0, 0, 1.0); o.append(pn); o.append(rods([(x, s * d * .42, 0) for x in np.linspace(-w / 2 + .3, w / 2 - .3, 3) for s in (-1, 1)], [(x, s * d * .42, 1.0 + s * d * .42 * .24) for x in np.linspace(-w / 2 + .3, w / 2 - .3, 3) for s in (-1, 1)], .03, 5, 'steel')); return join(o)
def _box(st, x0, y0, x1, y1, z0, z1, tint, H=(), m='paint', seed=0, cap=.14, **k):
    """plain rendered block: four walls, coping and flat roof; H = {side: openings} for front 0, right 1, back 2, left 3 (x from the left corner of that side)"""
    P = rectp(x0, y0, x1, y1); o = []; H = dict(H) if H else {}
    for i in range(4): a, b = P[i], P[(i + 1) % 4]; L = np.linalg.norm(b - a); h = H.get(i, ()); o.append(edge(wall(st, L, z1 - z0, h, m, k.get('d', .14), tint, seed=seed + i, dirt=k.get('dirt', 1.), seg=k.get('seg', 2.4)) + (wins(st, h, .08, k.get('nx', 2), k.get('tz', ()), seed=seed + 9 + i, kind=k.get('kind', 'office'), tint=k.get('ft')) if len(h) else Part()), a, b, z0))
    if cap: o.append(ring(st, P, [(-.25, z1), (.05, z1), (.05, z1 + cap), (-.25, z1 + cap), (-.25, z1 - .5)], 'paint', .01, .01, tint=tint * .95, dirt=.6)); o.append(slab(off(P, -.2), z1 - .45, 'concrete', (.72, .71, .68)))
    else: o.append(slab(P, z1, 'concrete', (.72, .71, .68)))
    return join(o)
def _sriphat(st, W=30., D=30.):
    """pink foot, eleven white bands; x 0..W, y 0..D (front of the bands at y = 0)"""
    ov = 1.7; pk, wh, mu, br = tw(st, '#dba6ac', None, '#7c6664'), tc(st, '#f4f3ee', None, '#918f86'), tc(st, '#d9a04e', None, '#6e5d41'), tc(st, '#94532f', None, '#51392a'); g = RNG(61); o = []; z1, z2, z3 = 4.1, 7.9, 17.0; fl = 3.4; P = rectp(ov, ov, W - ov, D - ov); w, d = W - 2 * ov, D - 2 * ov; dk = tc(st, '#3a403f')
    # foot, front: two storeys of wide windows between buttresses, mustard beam, two rows of small square windows, a row right under the bands
    n = 6; bx = np.linspace(0, w, n + 1); big = [(bx[i] + .75, z1 + 1.35, bx[i + 1] - .75, z1 + 3.3) for i in range(n)]; gr = [(bx[i] + .75, .75, bx[i + 1] - .75, 3.0) for i in range(n)]; gr[4] = (bx[4] + .6, .06, bx[5] - .6, 3.0); sm = lambda L, k, z, s=1.15, h=1.25: [((i + .5) * L / k - s / 2, z, (i + .5) * L / k + s / 2, z + h) for i in range(k)]
    def face(L, k, front, sd):
        H = sm(L, k, 10.35) + sm(L, k, 13.6) + sm(L, k + k // 2, 16.0, 1.2, .85) + (big + gr if front else sm(L, k, z1 + 1.5, 1.6, 1.4)); q = [wall(st, L, z3, H, 'paint', .30, pk, seed=sd, dirt=1.2)]; q.append(wins(st, H, .20, 2, (), .05, .05, seed=sd + 1, kind='office', tint=dk, broken=st.pick(0, .25, 0), gl=.8)); q.append(sills(st, H[:2 * k], 'paint', pk * .9, .03, .04, .05))
        for z in (10.95, 12.60, 14.2): q += [bars([(a, z, b, z + .26)], -.012, .02, 0, 'paint', wh) for a, b in _gaps(L, [(h[0], h[2]) for h in H if h[1] < z + .26 and h[3] > z])]
        q.append(bars([(0, z2 - .1, L, z2 + 1.5)], -.10, .12, .01, 'paint', mu)); q.append(drip(st, g.random(20) * L, np.full(20, z2 + 1.45), .4 + g.random(20), .1 + .15 * g.random(20), 'paint', seed=sd).mv(0, -.10, 0)); q.append(Part())
        for x in (L * .335, L * .67): q.append(bars([(x - .35, z2 + 1.5, x + .35, z3)], -.22, .24, .01, 'paint', pk * .90))
        return join(q)
    o.append(edge(face(w, 7, True, 70), P[0], P[1])); [o.append(edge(face(L, 7, False, 80 + i), P[i], P[(i + 1) % 4])) for i, L in ((1, d), (2, w), (3, d))]
    for i, x in enumerate(bx):                                                  # slanting buttresses
        c = mu if i % 2 else br; o.append(prism([(0, 0), (-1.25, 0), (-.30, z2), (0, z2)], .85 if 0 < i < n else 1.0, .02, 'paint').rot('z', 90).tint(c).mv(ov + np.clip(x, .5, w - .5), ov, 0))
    o.append(edge(ledge(st, [(0, z1 - .1), (.12, z1 - .1), (.12, z1 + .5), (0, z1 + .5)], 0, w, 'paint', wh * .95, .01, dirt=1.), P[0], P[1]))
    # stair tower on the left side, up to the bands
    o.append(_box(st, ov - 1.5, 8.5, ov, 14.0, 0, z3 + .2, pk * .97, {3: [(2.4, 5 + 3.3 * i, 3.1, 6.1 + 3.3 * i) for i in range(4)]}, cap=0, seed=66)); [o.append(boxes([[ov - .76, 11.25, z + .13]], [[1.53, 5.53, .26]], 0, 'paint', wh)) for z in (10.95, 12.60, 14.2)]
    # entrance on the left side with a porch
    o += [boxes([[ov - 2.6, 19.5, 4.2]], [[5.2, 9.0, 1.1]], .03, 'paint', pk * .98), boxes([[ov - 4.8, y, 1.85] for y in (15.6, 23.4)], [.6, .6, 3.7], .02, 'paint', mu), text(st, 'sriphat', .42, .05, 'metal', tc(st, '#4a4440')).rot('z', -90).mv(ov - 5.21, 19.5, 4.05)]
    # bands: the storeys above
    Q = rectp(0, 0, W, D)
    for f in range(11):
        z = z3 + .1 + f * fl; hb = 1.35 if f < 10 else 1.7; o.append(ring(st, Q, [(-.9, z), (0, z), (0, z + .10), (-.035, z + .10), (-.035, z + .15), (0, z + .15), (0, z + hb), (-.16, z + hb), (-.16, z + .30)] if not st.lod else [(-.9, z), (0, z), (0, z + hb), (-.16, z + hb), (-.16, z + .3)], 'paint', .015, 0, 3., wh * (.985 + .03 * g.random()), 1.5, seed=90 + f)); o.append(slab(off(Q, -.1), z + .30, 'concrete', (.7, .69, .66))); o.append(slab(off(Q, -.02), z + .001, 'paint', wh * .72, False))
        if f == 10: break
        for i, L in enumerate((w, d, w, d)):
            k = round(L / 3.35); H = [(j * L / k + .55, z + 1.2, (j + 1) * L / k - .55, z + fl - .35) for j in range(k)]; bl = (f * 5 + i * 3) % 7; H = [h for j, h in enumerate(H) if (j + bl) % 7]; o.append(edge(wall(st, L, fl - .3, H, 'paint', .10, (pk * .4 + wh * .6) * .86, seg=9, z0=z + .3, dirt=0, seed=f * 4 + i) + wins(st, H, .06, 2, (), .05, .05, seed=200 + f * 7 + i, kind='ward', tint=dk, broken=st.pick(0, .2, 0), gl=.75), P[i], P[(i + 1) % 4]))
    # air conditioners and linen behind the parapets, a broken row of letters as on the photograph
    zt = z3 + .1 + 10 * fl; [o.append(ac(st, i).mv(4 + 3.1 * i + g.random(), 1.6, z3 + .4 + fl * int(g.integers(10)))) for i in range(7)]
    o.append(_box(st, 7, 8, 21, 20, zt + .3, zt + 5.6, wh * .95, {0: [(1.5 + 2.6 * i, 1.4, 3.1 + 2.6 * i, 2.7) for i in range(4)]}, seed=68)); [o.append(tank(st, .9, 2.0).mv(x, 23.5, zt + .3)) for x in (9, 11.4, 13.8)]; [o.append(_rack(st, 7, 2.0, 6).mv(25, 6 + 3.2 * i, zt + .4)) for i in range(5)]; o.append(rods([(14, 14, zt + 5.7)], [(14, 14, zt + 11.5)], .05, 6, 'steel'))
    if st.k == 'H':
        bt = lambda f: z3 + .1 + f * fl + 1.36                                   # top of the parapet of storey f
        o += [edge(vines(st, w, 15, 6, 5, dens=.9, size=.8), P[0], P[1]), edge(vines(st, d, 12, 5, 7, dens=.9, size=.8), P[3], P[0])]
        for i, (a, b, f, h_, n_) in enumerate((((1., -.02), (13., -.02), 5, 11., 4), ((17., -.02), (29., -.02), 8, 16., 4), ((14., -.02), (23., -.02), 2, 7., 3), ((-.02, 22.), (-.02, 6.), 6, 12., 4), ((-.02, 12.), (-.02, 2.), 9, 9., 3))): o.append(edge(vines(st, math.dist(a, b), h_, n_, 40 + i, True, dens=.9, size=.74), a, b, bt(f) - h_))
    return join(o)
def _gaps(L, I):
    o, x = [], 0.
    for a, b in sorted(I):
        if a > x: o.append((x, a))
        x = max(x, b)
    return o + ([(x, L)] if x < L else [])
def _hosp_steps(st):
    """terrace in the hollow of the front: steps of black granite, flower basin, lamps, trellis hedges. y = 0 on the line between the tips, the street lies at -y"""
    o = []; bk = tc(st, '#4c4d51', None, '#2b2b29'); wh = tc(st, '#e9e7e0', None, '#807e74'); H = 2.25; h1 = 1.02
    def flight(w, z0, z1, y1, n):                                              # upper edge at y1, comes forward; slabs of dark granite with a worn lighter nosing
        r = .36; z = z0 + np.arange(1, n + 1) * (z1 - z0) / n; ya = y1 - r * (n - np.arange(n)); g = RNG(n); q = [boxes(np.c_[np.zeros(n), (ya + y1 + .4) / 2, z - (z1 - z0) / n / 2], np.c_[np.full(n, w), y1 + .4 - ya, np.full(n, (z1 - z0) / n)], .012, 'concrete', bk * (.90 + .2 * g.random(n))[:, None], grain=0)]
        if st.lod == 0: X = np.arange(-w / 2 + 1.2, w / 2 - .3, 1.2); q.append(boxes([[x + .3 * (i % 2), ya[i] - .0015, z[i] - (z1 - z0) / n / 2] for i in range(n) for x in X], [.012, .01, (z1 - z0) / n * .96], 0, 'concrete', (.16, .16, .17))); q.append(boxes(np.c_[np.zeros(n), ya + .02, z + .0015], [w - .05, .05, .004], 0, 'concrete', tw(st, '#7d7e80', None, '#474742')))
        return join(q)
    pv = (.80, .79, .77); o += [flight(15.6, 0, h1, -6.6, 6), boxes([[0, -5.0, h1 / 2 - .005]], [[15.6, 3.4, h1 - .01]], .01, 'concrete', bk * 1.12), flight(13.6, h1, H, -1.3, 7), boxes([[0, 2.2, H / 2]], [[19, 7.2, H]], .01, 'concrete', pv), boxes([[0, .2, H + .01]], [[13.6, 3.2, .04]], .005, 'concrete', bk * 1.1)]
    o += [boxes([[0, -10.6, .03]], [[34, 3.4, .06]], .01, 'paver', (.95, .95, .95)), boxes(np.c_[np.arange(-17, 17, 1.) + .5, np.full(34, -12.42), np.full(34, .07)], [.99, .22, .20], .025, 'paint', np.array([tc(st, '#b8362c', None, '#5e322a') if i % 2 else tc(st, '#e6e3da', None, '#85827a') for i in range(34)]))]
    for s in (-1, 1):
        o += [boxes([[s * 12.4, -5.9, .55]], [[8.6, .28, 1.1]], .02, 'paint', wh), boxes([[s * 7.98, -5.2, .65], [s * 7.98, -2.0, 1.15]], [[.30, 4.2, 1.3], [.30, 2.6, 2.3]], .02, 'paint', wh), quads([[(s * 12.4 - 4.3, -5.8, .75), (s * 12.4 + 4.3, -5.8, .75), (s * 12.4 + 4.3, .6, 1.25), (s * 12.4 - 4.3, .6, 1.25)]], 'soil'), hedge(st, 8.1, 2.6, .62, 31 + s, .13).mv(s * 12.4, -4.2, .80), bush(st, 8.2, 1.7, .95, 51 + s, (0, 2, 2), .17, .9).mv(s * 12.4, -1.7, 1.0), bush(st, 5.5, 1.0, .95, 41 + s, (2, 2, 0), .17, 1.).mv(s * 11.2, -6.9, .02)]
        o += [boxes([[s * 2.6, .55, H + .75]], [[.5, .5, 1.5]], .02, 'stone', tw(st, '#c4c3bf', None, '#77756c')), lathe([(.10, 0), (.20, .05), (.09, .14), (.13, .20), (.27, .42), (.29, .55), (.20, .78), (.09, .98), (.05, 1.10), (.004, 1.35)], 16, 'metal', r=.01).tint((.13, .12, .11)).mv(s * 2.6, .55, H + 1.5)]
        o += [hedge(st, 6.4, .55, 2.35, 51 + s, .125, (0, 1)).tint((1.1, 1.08, .80)).mv(s * 6.5, 1.6, H), rods([(s * x, 1.6, H) for x in (3.3, 6.4, 9.5)], [(s * x, 1.6, H + 2.65) for x in (3.3, 6.4, 9.5)], .03, 6, 'metal', (.18, .19, .18)), rods([(s * 3.3, 1.6, H + 2.62)], [(s * 9.5, 1.6, H + 2.62)], .025, 6, 'metal', (.18, .19, .18))]
    gr = tc(st, '#c9c8c4', None, '#7b7a71'); o += [loft([(1.75, 0), (1.75, .55), (1.45, .65), (1.45, 1.05), (1.2, 1.15), (1.05, 2.5), (1.15, 2.6), (1.15, 2.8), (.95, 2.82)], 'square', b=.03, m='paint', r=.02).tint(gr).mv(0, .9, H), bush(st, 1.9, 1.9, 1.15, 77, (2, 2, 0), .40, 1.6).mv(0, .9, H + 2.76)]
    return join(o)
def _outline(Q):
    """convex outline of points (n, 2), counter-clockwise"""
    Q = np.unique(np.round(Q, 2), axis=0); X = lambda o, a, b: (a[0] - o[0]) * (b[1] - o[1]) - (a[1] - o[1]) * (b[0] - o[0]); H = []
    for S_ in (Q, Q[::-1]):
        h = []
        for q in S_:
            while len(h) > 1 and X(h[-2], h[-1], q) <= 1e-9: h.pop()
            h.append(q)
        H += h[:-1]
    return np.array(H)
def _apron(st, parts, bb):
    """concrete strip round the foot of the buildings, 1.3 m wide, its edge goes 35 cm into the ground, so that no wall and no planter can hover over a floor that lies lower; a line of drain covers along the front"""
    o = []; lo, hi = np.asarray(bb[0])[:2], np.asarray(bb[1])[:2]; c = tc(st, '#a9a498', None, '#5f5d53')
    for i, p in enumerate(parts):
        v = p.v[p.v[:, 2] < .5][:, :2]; P = _outline(v); P = off(P, 1.3); P = np.clip(P, lo + .02, hi - .02); P = _outline(P); z = .040 - .004 * i
        for a, b in zip(P, np.roll(P, -1, 0)):
            L = np.linalg.norm(b - a); n = max(1, round(L / (2.2, 6, 30)[st.lod])); q = a + (b - a) * np.linspace(0, 1, n + 1)[:, None]; e = np.stack([np.c_[q, np.full(n + 1, k)] for k in (-.35, z - .012)] + [np.c_[q + nz(np.array([[-(b - a)[1], (b - a)[0]]])) * .012, np.full(n + 1, z)]], 1); e = grid(e, 'concrete'); m = (P.mean(0) - (a + b) / 2); e = e if (normals(e)[:, :2] @ m).sum() < 0 else e.flip(); o.append(e.tint(c * .72))
        o.append(slab(P, z, 'concrete', c * (1., .97, .94)[i]))
        k = int(np.argmin([(a + b)[1] + 1e3 * (abs((b - a)[1]) > 1.) for a, b in zip(P, np.roll(P, -1, 0))])); a, b = P[k], P[(k + 1) % len(P)]
        if st.lod < 2 and np.linalg.norm(b - a) > 4:
            L = np.linalg.norm(b - a); d = (b - a) / L; n = int((L - 1) / .62); t = .5 + .62 * np.arange(n) + .31; g = RNG(400 + i); an = math.degrees(math.atan2(d[1], d[0])); C_ = a + d * t[:, None] + np.array([-d[1], d[0]]) * .42; o.append(boxes(np.c_[C_, np.full(n, z + .004)], [.60, .42, .03], .004 if st.lod == 0 else 0, 'concrete', st.tints(n, .14, .02) * c * .86, rots('z', np.full(n, an)), grain=0)); o.append(boxes(np.c_[C_, np.full(n, z + .0195)], [.16, .035, .003], 0, 'concrete', (.05, .05, .045), rots('z', np.full(n, an)), grain=0)) if st.lod == 0 else None
    return join(o)
@asset('SuanDokHospital', 'Suan Dok Hospital', 'โรงพยาบาลมหาราชนครเชียงใหม่ (สวนดอก)', keep=(), deep=.35)
def suandok(st):
    """Sujinno building with its three hollow fronts, and the pink Sriphat building beside it"""
    a, b, H = HS['a'], HS['b'], HS['top']; s = b + 2 * a; db = s / (2 * 3 ** .5); da = s / 3 ** .5 - a * 3 ** .5 / 2; R, L = HS['R'], HS['L']; hc = R * math.sin(L / 2 / R); sg = R * (1 - math.cos(L / 2 / R)); W = tc(st, '#f1efe9', None, '#8d8b80'); o = []; ye = -db + 1.35   # the ends of the curve stand a little behind the edges of the tips
    for k in range(3): o.append(rot3(_hosp_curve(st, k == 0, 100 + 40 * k).mv(0, ye + sg, 0), k))
    tip = lambda k: rot3(_hosp_tip(st, k == 0 or k == 2, 300 + 7 * k).mv(-a / 2, 0, 0).mv(0, -da, 0), k)
    for k in range(3): o.append(tip(k).rot('z', 60))
    # front edges of the tips beside the curves, their reveals and top
    for k in range(3):
        for sx in (-1, 1):
            x0, x1 = sorted((sx * (hc + .02), sx * b / 2)); e = wall(st, x1 - x0, H, (), 'paint', tint=W, seg=1.7, dirt=.7, seed=k * 5 + sx) + grooves(.0, x1 - x0, HS['z0'] + np.arange(-1, 13) * HS['fl'] - .5); o.append(rot3(e.mv(x0, -db, 0), k)); i = edge(wall(st, 2.6, H, (), 'paint', tint=W * .97, seg=1.3, dirt=.6, seed=k + 9), (0, 0), (0, 2.6)) if sx < 0 else edge(wall(st, 2.6, H, (), 'paint', tint=W * .97, seg=1.3, dirt=.6, seed=k + 9), (0, 2.6), (0, 0)); o.append(rot3(i.mv(sx * (hc + .02), -db, 0), k))
        M = rotm('z', 120 * k)[:2, :2]; M2 = rotm('z', 120 * (k + 1))[:2, :2]                  # raised roof of each tip: a slab over the corner block
        p1, p2 = M @ [b / 2, -db], M2 @ [-b / 2, -db]; q1, q2 = M @ [hc + .02, -db], M2 @ [-hc - .02, -db]; r1, r2 = M @ [hc + .02, -db + 5.0], M2 @ [-hc - .02, -db + 5.0]; P = np.array([q1, p1, p2, q2, r2, r1]); P = P if area(P) > 0 else P[::-1]; o.append(slab(P, H - .5, 'concrete', (.74, .73, .70))); o.append(edge(wall(st, np.linalg.norm(r1 - r2), 4.0, (), 'paint', tint=W * .95, z0=H - 4.0, seed=k), r2, r1)); o.append(edge(wall(st, np.linalg.norm(r1 - r2), 4.0, (), 'paint', tint=W * .95, z0=H - 4.0, seed=k), r1, r2)); [o.append(edge(wall(st, 5.0, 4.0, (), 'paint', tint=W * .95, z0=H - 4., seed=k), u, v)) for u, v in ((r1, q1), (q2, r2), (q1, r1), (r2, q2))]
    # roof deck inside the three curves, machine rooms, tanks
    t = np.linspace(-L / 2, L / 2, 15) / R; arc_ = np.c_[(R - .1) * np.sin(t), (R - .1) * np.cos(t) - R + ye + sg + .1]; arc_[:, 1] = R * np.cos(t) - R + ye + sg + .12; P = []
    for k in range(3): M = rotm('z', 120 * k)[:2, :2]; P += list(arc_ @ M.T); q = rotm('z', 120 * k)[:2, :2] @ [b / 2 - .05, -db + .05]; P.append(q); P.append(rotm('z', 120 * (k + 1))[:2, :2] @ [-b / 2 + .05, -db + .05])
    P = np.array(P); zr = HS['z0'] + 12 * HS['fl'] - .3; o.append(slab(P, zr, 'concrete', (.74, .73, .70)))
    o.append(_box(st, -5.5, -5, 5.5, 5, zr, zr + 4.6, W * .95, {0: [(1.4 + 2.8 * i, 1.2, 3.2 + 2.8 * i, 2.4) for i in range(3)]}, seed=8)); o += [tank(st, 1.0, 2.2).mv(x, 1, zr + 4.2) for x in (-3, -.6, 1.8)]; o += [rot3(_rack(st, 9, 2.2, 8).mv(0, -8.2, zr), k) for k in range(3)] + [rods([(0, 3.5, zr + 4.4)], [(0, 3.5, zr + 9.5)], .06, 6, 'steel')]
    o.append(_hosp_steps(st).mv(0, -db + 1.0, 0)); g_ = tc(st, '#efede6', None, '#87857b')
    for s in (-1, 1): e = boxes([[0, 0, 1.55]], [[4.6, .22, 3.1]], .02, 'paint', g_); e = e + join([text(st, 'bsujin', .42, .05, 'metal', tc(st, '#c99a35', None, '#5f5230')).mv(0, -.11, 1.95), text(st, 'sujin', .62, .05, 'metal', tc(st, '#c99a35', None, '#5f5230')).mv(0, -.11, .85)]) if s > 0 else e; o.append(e.rot('z', s * 28).mv(s * 16.2, ye + 1.0, 0))
    tw = join(o)
    # low trauma wing between and behind the two buildings
    cr = tc(st, '#e6d3b0', None, '#7a6c52'); lk = [_box(st, 0, 0, 21, 11, 0, 9.6, cr, {0: [(1 + 3.4 * i, 5.4, 3.7 + 3.4 * i, 7.6) for i in range(6)], 2: [(1 + 3.4 * i, 5.4, 3.7 + 3.4 * i, 7.6) for i in range(6)]}, seed=21, nx=3), boxes([[10.5, -2.6, 3.9]], [[17, 5.4, .9]], .03, 'paint', tc(st, '#f0efe9', None, '#8a887e')), boxes([[x, -4.8, 1.75] for x in (2.6, 7.8, 13.2, 18.4)], [.5, .5, 3.5], .02, 'paint', W), quads(rq([(1.2, .1, 19.8, 3.3)], -.03), 'cityroom', cuv([T.cell(5)]), ar(.8, .8, .8)), bars([(x, .1, x + .08, 3.3) for x in np.linspace(1.2, 19.7, 8)], -.06, .05, 0, 'metal', tc(st, '#7d8a84')), text(st, 'trauma', .52, .06, 'metal', tc(st, '#24518c', None, '#2a3640')).mv(5.6, -5.32, 3.68), text(st, 'traumaen', .40, .06, 'metal', tc(st, '#b3241c', None, '#4d2620')).mv(14.0, -5.32, 3.72)]
    sp = _sriphat(st); p = join([tw.mv(-17.2, 0, 0), join(lk).mv(1.5, 14.5, 0), sp.mv(13.6, -14.5, 0)])
    if st.k != 'S': p = p + _apron(st, [tw.mv(-17.2, 0, 0), join(lk).mv(1.5, 14.5, 0), sp.mv(13.6, -14.5, 0)], p.bb())
    if st.k == 'H': g = RNG(9); C = np.c_[-17 + g.normal(size=60) * 9, -24 + g.normal(size=60) * 1.6, .06 + 0 * g.random(60)]; p = p + boxes(C, np.c_[.2 + .5 * g.random(60), .15 + .4 * g.random(60), .05 + .10 * g.random(60)], .01, 'concrete', st.tints(60, .3), rots('z', g.random(60) * 180))
    lo, hi = p.bb(); return p.mv(-(lo[0] + hi[0]) / 2, -(lo[1] + hi[1]) / 2, 0)
# ------------------------------------------------------------------ Kad Suan Kaew
# Photographs: Commons "อุทยานการค้ากาดสวนแก้ว.jpg", "Kad Suan Kaew (20260424132117).jpg", "... (20260424132010).jpg", "เซ็นทรัล กาดสวนแก้ว ... (1).jpg", "Kad Suan Kaew Shopping Centre ... (6967844064).jpg".
# - Everything is clad in thin mixed bricks (cream, orange, plum). Every band ends in a course of bricks on edge, top and bottom.
# - Office tower: long octagon, bands 2.15 m high and 3.4 m apart, dark window strips 1.2 m set back; flat front 27 m, 45 degree sides. A slot 4.6 m wide with set back bands splits the front.
# - The second band from the top bridges the slot: stepped twice, then bulging as a balcony; the top band is broken over it and a steep gabled Lanna pavilion (cross roof, spikes) stands in the gap.
# - Podium in front: a blank brick box 5.6 m high, flat front 19 m, corners cut at 45 degrees, hovering 7 m above the terrace on round brick columns; dark slatted underside; the name in teal letters on its right part, three tall posters in the middle, a cut glass corner on the right.
# - Under it a wide flight of steps to a terrace, a brick cheek wall with a white roller door on the left, glass front behind, now closed off with black cloth.
# - To the right a hollow courtyard with bands and tall glass that fold in and out, coloured glass arches above, two little grey gables at the foot; then the second tower with a dead screen.
# - Behind on the left the unfinished concrete shaft with starter bars and blue netting.
KB = lambda st: st.pick(ar(.72, .79, .82), ar(.86, .80, .74), ar(1., 1., 1.))
def soldier(st, P, z, h=.21, out=.03, tint=(.86, .82, .80), closed=True, both=False):
    """course of bricks on edge along the outline P"""
    P = np.asarray(P, float); Q = off(P, out) if closed else P; R = off(P, -.25) if closed else P; o, U = [], []; n = len(P) if closed else len(P) - 1; s0 = 0
    for i in range(n):
        a, b, c, d = Q[i], Q[(i + 1) % len(P)], R[(i + 1) % len(P)], R[i]; L = np.linalg.norm(b - a); k = max(1, int(L / 6)); t = np.linspace(0, 1, k + 1)
        for u, w in zip(t[:-1], t[1:]):
            p, q, r, s = a + (b - a) * u, a + (b - a) * w, d + (c - d) * w, d + (c - d) * u; e, f = s0 + L * u, s0 + L * w
            o += [[(*p, z), (*q, z), (*q, z + h), (*p, z + h)], [(*p, z + h), (*q, z + h), (*r, z + h), (*s, z + h)], [(*s, z), (*r, z), (*q, z), (*p, z)]]; U += [[(.004, e), (.004, f), (.103, f), (.103, e)], [(.110, e), (.110, f), (.205, f), (.205, e)], [(.110, e), (.110, f), (.205, f), (.205, e)]]
        s0 += L
    return quads(o, 'kadbrick', np.array(U)).tint(np.asarray(tint) * KB(st))
def sill(st, p, z1, z0, k=None):
    """soot that the rain washes down from a sill or a parapet: darkest at z1, gone at z0"""
    k = st.pick(.34, .52, 0) if k is None else k; f = np.clip((p.v[:, 2] - z0) / (z1 - z0), 0, 1) ** 1.5 * k; return p.cp(c=p.c * (1 - f[:, None] * ar(.92, 1., 1.04)))
def kband(st, P, z, h=2.15, tint=1., seed=0, soff=True, dep=.9, up=True):
    """brick parapet band all round P with both edge courses, underside and top"""
    t = KB(st) * tint; o = [ring(st, P, [(0, z + .20), (0, z + h - .20)] if not st.lod else [(0, z), (0, z + h)], 'kadbrick', .012, 0, 3., t, .9, seed)]
    if not st.lod: o[0] = sill(st, ring(st, P, [(0, z + .20), (0, z + h - .85), (0, z + h - .50), (0, z + h - .20)], 'kadbrick', .012, 0, 3., t, .9, seed), z + h - .20, z + h - .85); o += [soldier(st, P, z, tint=(.74, .70, .68)), soldier(st, P, z + h - .21, tint=(.62, .60, .58))]
    else: o.append(ring(st, P, [(0, z + h), (-.3, z + h)], 'kadbrick', .012, 0, 9., t * .85, 0))
    if up: o.append(ring(st, off(P, -.24), [(0, z + h), (0, z + h - .5)], 'concrete', .01, 0, 6., (.55, .53, .50), 0)); o.append(slab(off(P, -.2), z + h - .5, 'concrete', (.60, .58, .55)))
    if soff: o.append(slab(P, z + .002, 'concrete', (.42, .40, .38), False))
    return join(o)
def kglass(st, P, z0, z1, back=.55, pw=1.35, seed=0, skip=(), lit=0, gl=.8, kind='office', tz=()):
    return ribbon(st, off(P, -back), [(z0, z1)], pw, 0, skip, seed, kind, lit, glows(st), fw=.05, fd=.05, tint=tc(st, '#2a2d2f', None, '#262622'), gl=ar(.80, 1.45, 1.80) * gl, broken=st.pick(0, .20, 0), tz=tz)
def ADC(i):
    """sheet cell of poster i"""
    R = [(0, .625, .25, 1), (.25, .625, .5, 1), (.5, .625, .75, 1), (.75, .625, 1, 1), (0, .375, .5, .625), (.5, .375, 1, .625), (0, .1875, .333, .375), (.333, .1875, .6665, .375), (.6665, .1875, 1, .375), (0, 0, .25, .1875), (.25, 0, .5, .1875), (.5, 0, .75, .1875), (.75, 0, 1, .1875)][i]; e = .0016; return (R[0] + e, R[1] + e, R[2] - e, R[3] - e)
def adq(st, i, x0, z0, x1, z1, y=-.12, frame_=True, crop=None):
    """poster i of the sheet cityrads on a thin frame"""
    R = ADC(i)
    n = max(1, round((x1 - x0) / 1.2)) if st.k == 'H' and not st.lod else 1; X = np.linspace(0, 1, n + 1); g = RNG(i * 7 + 3); q = []; c = []
    for a, b in zip(X[:-1], X[1:]):
        if st.k == 'H' and g.random() < .22: continue
        zb = z0 + (z1 - z0) * (g.random() ** 3 * .6 if st.k == 'H' else 0); q.append((x0 + (x1 - x0) * a, zb, x0 + (x1 - x0) * b, z1)); c.append((R[0] + (R[2] - R[0]) * a, R[1] + (R[3] - R[1]) * (zb - z0) / (z1 - z0), R[0] + (R[2] - R[0]) * b, R[3]))
    o = [quads(rq(q, y), 'cityrads', cuv(c))] if q else []
    if frame_: t = .07; o += [bars([(x0 - t, z0 - t, x1 + t, z0), (x0 - t, z1, x1 + t, z1 + t), (x0 - t, z0, x0, z1), (x1, z0, x1 + t, z1)], y - .02, abs(y) + .01, .01, 'metal', tc(st, '#4a4d50')), bars([(x0, z0, x1, z1)], y + .012, max(abs(y) - .02, .01), 0, 'metal', (.4, .4, .4))]
    return join(o)
def fret(w, h, n=5, t=.035, d=.05, tint='#8d8168'):
    """pierced timber panel: lozenge lattice in a frame; x 0..w, z 0..h, front at y = 0"""
    k = max(2, round(w / (h / max(1, n // 2)) )); o = [bars([(0, 0, w, t * 1.6), (0, h - t * 1.6, w, h)], 0, d, .005, 'silverwood', tint)]; s = h / max(1, n // 2) * .5; A_, B_ = [], []
    for i in range(int(w / s) + 2):
        for sg in (1, -1):
            x0, x1 = i * s, i * s + sg * h; a, b = max(0, min(w, x0)), max(0, min(w, x1)); za = abs(a - x0); zb = abs(b - x0)
            if zb - za > .05: A_.append((a, d / 2, za)); B_.append((b, d / 2, zb))
    if A_: o.append(beams(A_, B_, t * .8, d * .7, 0, 'silverwood', tint, up=(0, 1, 0)))
    return join(o)
def _lace(st, f, x0, x1, z0, z1, r=.115, d=.04, tint='#b99a5e', m='paint'):
    """pierced scrollwork: rings of two sizes packed where f(x, z) is true (also at their rims); front at y = 0"""
    if st.lod > 1: return Part()
    r = r * (1, 2.4)[st.lod]; X, Z = np.meshgrid(np.arange(x0, x1 + r, r * 1.9), np.arange(z0, z1 + r, r * 1.66)); X = X + (np.arange(len(X)) % 2)[:, None] * r * .95; C = np.c_[X.ravel(), Z.ravel()]; a = np.arange(8) * np.pi / 4; k = np.all([f(C[:, 0] + r * .9 * np.cos(q), C[:, 1] + r * .9 * np.sin(q)) for q in a[::2]], 0); g = RNG(9); k2 = ~k & f(C[:, 0], C[:, 1]); n = st.n(8, 6); a = np.arange(n + 1) / n * 2 * np.pi; O, I = np.c_[np.cos(a), np.sin(a)], np.c_[np.cos(a), np.sin(a)] * .60; q = lambda P, Q, y0_, y1_: [[(P[i][0], y0_, P[i][1]), (P[i + 1][0], y0_, P[i + 1][1]), (Q[i + 1][0], y1_, Q[i + 1][1]), (Q[i][0], y1_, Q[i][1])] for i in range(n)]
    e = quads([w[::-1] for w in q(O, I, 0, 0)] + q(O, I, d / r, d / r) + q(I, I, 0, d / r), m); o = []
    for K_, s_ in ((k, r), (k2, r * .62)):
        if K_.sum(): o.append(arr(e, rots('y', g.random(K_.sum()) * 90), np.c_[C[K_, 0], np.zeros(K_.sum()), C[K_, 1]], np.full((K_.sum(), 3), s_), st.tints(int(K_.sum()), .10, .02)))
    return join(o).tint(tint) if o else Part()
def _wave(st, x0, x1, z):
    """small woven border under the name: two crossing wave lines of terracotta"""
    n = st.n(40, 10); x = np.linspace(x0, x1, n + 1); o = []
    for s in (1, -1): zz = z + s * .10 * np.sin((x - x0) / (x1 - x0) * np.pi * 12); o.append(beams(np.c_[x[:-1], np.full(n, -.05), zz[:-1]], np.c_[x[1:], np.full(n, -.05), zz[1:]], .06, .06, 0, 'metal', tc(st, '#c8683a', None, '#5d3a28')))
    return join(o) + bars([(x0, z - .22, x1, z - .16), (x0, z + .16, x1, z + .22)], -.06, .05, .005, 'metal', tc(st, '#c8683a', None, '#5d3a28'))
def barrier(st, w=3.2, h=1.05, board=True):
    """steel crowd barrier, red and white"""
    R, Wh = tc(st, '#b5392f', None, '#6b3a2c'), tc(st, '#eceae4', None, '#8f8a7e'); r = .15; P = np.array([(0, 0, .18), (0, 0, h - r), (r * .3, 0, h - r * .3), (r, 0, h), (w - r, 0, h), (w - r * .3, 0, h - r * .3), (w, 0, h - r), (w, 0, .18)]); P = np.concatenate([a + (b - a) * np.linspace(0, 1, max(2, int(np.linalg.norm(b - a) / .5) + 1))[:-1, None] for a, b in zip(P[:-1], P[1:])] + [P[-1:]]); n = len(P) - 1; o = [rods(P[:-1], P[1:], .024, 7, 'metal', np.array([R if i % 2 else Wh for i in range(n)]), False), rods([(0, 0, .18)], [(w, 0, .18)], .02, 6, 'metal', Wh)]
    X = np.linspace(0, w, max(4, round(w / .2)) + 1)[1:-1]; o.append(rods(np.c_[X, 0 * X, np.full(len(X), .18)], np.c_[X, 0 * X, np.full(len(X), h)], .010, 5, 'metal', np.array([R if (i // 2) % 2 else Wh for i in range(len(X))]), False)); o.append(rods([(x, -.32, .02) for x in (.25, w - .25)] + [(x, 0, .02) for x in (.25, w - .25)], [(x, .32, .02) for x in (.25, w - .25)] + [(x, 0, .18) for x in (.25, w - .25)], .022, 6, 'metal', R))
    if board: o.append(boxes([[w * .45, -.03, .58]], [[.62, .02, .62]], .004, 'plastic', tc(st, '#e6e6e2', None, '#8a887e')))
    return join(o)
def gboard(st, W, H, E, y, wt, bw=.34, spike=True, lace=True, gt='#b99a5e'):
    """front of a Lanna gable: straight bargeboards, spike on the ridge, pierced fringe under the boards; half width W, ridge H, eaves E"""
    o = []; s_ = math.hypot(W, H - E); nx, nz_ = (H - E) / s_, W / s_
    for s in (-1, 1):
        o.append(prism([(0, H + .05), (s * W, E + .05), (s * (W - .02), E - bw * .9), (0, H - bw * 1.25)], .08, .012, 'silverwood').tint(wt).mv(0, y, 0))
        o.append(prism([(0, H + .12), (s * (W + .06), E + .10), (s * (W + .04), E + .02), (0, H + .02)], .16, .01, 'silverwood').tint(np.asarray(_t(wt, 1)[0]) * .85).mv(0, y - .02, 0))
        if lace and st.lod < 2:                                                # fringe: a hanging curve cut from the board line
            t = np.linspace(.10, .97, st.n(18)); x = s * W * t; z = H + (E - H) * t - bw * 1.1; dp = (.30 + .42 * np.sin(np.clip((t - .1) / .87, 0, 1) * np.pi * 2.5) ** 2) * (H - E) * .16; P = np.r_[np.c_[x, z], np.c_[x, z - dp][::-1]]; o += [prism(P, .04, .006, 'paint').tint(gt).mv(0, y + .02, 0)] if st.lod else [_lace(st, (lambda X, Z, x=np.abs(x), z=z, dp=dp: (np.interp(np.abs(X), x, z) > Z) & (np.interp(np.abs(X), x, z - dp) < Z)), min(s * W, 0), max(s * W, 0), E - (H - E) * .2, H, .115, .04, gt).mv(0, y + .02, 0), beams([(a_, y + .02, b_) for a_, b_ in zip(x[:-1], (z - dp)[:-1])], [(a_, y + .02, b_) for a_, b_ in zip(x[1:], (z - dp)[1:])], .05, .05, 0, 'paint', gt)]
    if spike: o.append(lathe([(.07, 0), (.10, .10), (.05, .22), (.09, .36), (.04, .52), (.06, .66), (.025, .85), (.003, 1.35)], 8, 'teakdark', cap=False).mv(0, y, H - .05)); o.append(boxes([[0, y - .05, H - .45]], [[.13, .12, 1.1]], .01, 'silverwood', wt))
    return join(o)
def _kslope(st, x0, x1, ztop, y0, zeave, y1, tint, seed=0, bow=0., tm='tilepale'):
    """one tiled slope from (y0, ztop) down to (y1, zeave), between x0 and x1; courses of clay tiles"""
    L = np.hypot(y1 - y0, ztop - zeave); cv = K.curve((0, ztop), (abs(y1 - y0), zeave), bow, 9); p = courses(st, cv, x0, x1, seed, tm, tint); p = p.rot('z', -90 if y1 < y0 else 90); return p.mv(0, y0, 0) if y1 < y0 else p.mv(0, y0, 0)
def gableroof(st, W, H, E, y0, y1, tint, wt, seed=0, bow=.0, tm='tilepale', under='#4a3c30', front=True, back=True, **k):
    """steep gable roof along y with Lanna boards at its ends"""
    cv = K.curve((0, H), (W, E), bow, 7); o = [courses(st, cv, y0, y1, seed, tm, tint), courses(st, cv, -y1, -y0, seed + 5, tm, tint).rot('z', 180), ridge(st, (0, y0, H + .03), (0, y1, H + .03), .11, tm, tint)]
    if front: o.append(gboard(st, W, H, E, y0 - .05, wt, **k))
    if back: o.append(gboard(st, W, H, E, -y1 - .05, wt, **k).rot('z', 180))
    return join(o)
def _ksk_pavilion(st):
    """steep cross roof on two white posts, on the bridge of the tower; x centred, front at y = 0, standing at z = 0"""
    rt, wt = tw(st, '#b0705a', None, '#8a6a58'), tc(st, '#a8988c', None, '#b8ac9c'); o = []; H, E, W = 6.3, 1.4, 4.7
    o.append(gableroof(st, W, H, E, .2, 8.2, rt, wt, 3, .05, back=False, bw=.42, gt=tc(st, '#8d7f68', None, '#6f684f'))); q = gableroof(st, 3.0, H - 1.0, 2.4, -3.8, 3.8, rt, wt, 9, .04, bw=.36, gt=tc(st, '#8d7f68', None, '#6f684f')).rot('z', 90).mv(0, 3.6, 0); o.append(q)
    z = np.linspace(E + 1.9, H - .5, 9); w = (W - .25) * (H - z) / (H - E); o.append(prism(np.r_[np.c_[w, z], np.c_[-w, z][::-1]], .06, .005, 'silverwood').tint(tc(st, '#7a6a5c')).mv(0, 1.35, 0))   # boarded gable field, deep under the boards
    o.append(_kslope(st, -3.3, 3.3, E + 2.0, 1.3, E + .75, -.15, rt * ar(1.15, 1.0, .9), 12)); o.append(bars([(-3.3, E + .55, 3.3, E + .78)], -.15, .1, .01, 'silverwood', wt))
    o.append(boxes([[s * 2.35, .55, .9] for s in (-1, 1)], [.5, .5, 2.0], .02, 'paint', tc(st, '#d9d6cc', None, '#7b786d'))); o.append(boxes([[s * 2.35, 6.5, 1.2] for s in (-1, 1)], [.5, .5, 2.6], .02, 'paint', tc(st, '#d9d6cc', None, '#7b786d'))); o.append(boxes([[0, 3.6, 1.75]], [[5.6, 6.6, .3]], .01, 'teakdark')); o.append(rail(st, (-2.1, .5, 0), (2.1, .5, 0), 1.0, 'pipe', tint=(.3, .3, .3)))
    for s in (-1, 1): o += [boxes([[s * 5.0, 1.6, 1.0], [s * 5.0, .6, .45]], [[3.2, .25, .22], [3.4, .25, .22]], .01, 'metal', (.30, .28, .26)), boxes([[s * (3.6 + i * .7), 1.1, .75] for i in range(5)], [.10, 1.1, .10], 0, 'metal', (.30, .28, .26)), beams([(s * 3.6, 1.6, 0), (s * 6.4, 1.6, 0)], [(s * 3.6, 1.6, 1.0), (s * 6.4, 1.6, 1.0)], .12, .12, 0, 'metal', (.30, .28, .26))]
    return join(o)
def _shaft(st, w=8, d=8.5, h=37.):
    """the tower that was never finished: raw concrete shaft, starter bars, scaffold poles, torn blue netting"""
    c = tc(st, '#c9c2b4', None, '#8a867a'); g = RNG(5); o = []; P = rectp(0, 0, w, d); fl = 3.4
    for i, L in enumerate((w, d, w, d)):
        H = [(L * .5 - .9, .6 + f * fl, L * .5 + .9, 2.7 + f * fl) for f in range(int(h / fl)) if g.random() < .7]; o.append(edge(wall(st, L, h - 1.2 * (i % 2), H, 'concrete', .3, c * (.92 + .1 * g.random()), seed=i, dirt=2.) + rooms(H, .3, 1.5, (.12, .12, .12)), P[i], P[(i + 1) % 4])); o.append(edge(bars([(0, f * fl - .1, L, f * fl + .15) for f in range(1, int(h / fl) + 1)], -.12, .14, .01, 'concrete', c * .85), P[i], P[(i + 1) % 4]))
    o.append(slab(P, h - 1.6, 'concrete', c * .8)); n = 40; q = np.concatenate([a + (b - a) * np.linspace(.05, .95, 10)[:, None] for a, b in zip(P, np.roll(P, -1, 0))]); q = q + (ar(w / 2, d / 2) - q) * .03; j = g.normal(size=(n, 2)) * .18; o.append(rods(np.c_[q, np.full(n, h - 1.4)], np.c_[q + j, h + .8 + 1.0 * g.random(n)], .018, 4, 'steel', (.5, .30, .20)))
    X = np.linspace(-.3, w + .3, 6); o.append(rods(np.c_[X, np.full(6, -.9), np.full(6, h * .55)], np.c_[X, np.full(6, -.9), np.full(6, h + 1.2)], .03, 5, 'steel', (.6, .55, .5))); Z = np.arange(h * .55, h + 1, 1.7); o.append(rods(np.c_[np.full(len(Z), -.4), np.full(len(Z), -.9), Z], np.c_[np.full(len(Z), w + .4), np.full(len(Z), -.9), Z], .03, 5, 'steel', (.6, .55, .5)))
    for x0, z0, ww, hh in ((.2, h * .62, 3.4, 5.5), (4.2, h * .8, 3.2, 4.2)): u = np.linspace(0, 1, 7); P_ = np.stack([np.stack([x0 + ww * u, -1.0 + .22 * np.sin(u * 9 + v * 4), z0 + hh * v + .5 * np.sin(u * 5) * v], 1) for v in np.linspace(0, 1, 6)], 1); s = grid(P_, 'cloth').tint(tc(st, '#2e6fa0', None, '#28404f')); o += [s, s.mv(0, .02, 0).flip()]
    return join(o)
@asset('KadSuanKaew', 'Kad Suan Kaew', 'กาดสวนแก้ว')
def kadsuankaew_(st):
    """the brick shopping park on Huay Kaew road, closed since 2022"""
    g = RNG(31); o = []; t = KB(st); xc = -19.; te = tw(st, '#138a86', None, '#23504d'); dk = tc(st, '#2a2d2f', None, '#262622')
    # ---- office tower
    x0, x1, yf = xc - 13.4, xc + 13.4, -10.; sl0, sl1 = xc - 2.3, xc + 2.3; sl0_, sl1_ = (sl0, yf), (sl1, yf)
    back = [(x1 + 9.6, yf + 9.5), (x1 + 9.6, yf + 23), (x1, yf + 32.5), (x0, yf + 32.5), (x0 - 9.6, yf + 23), (x0 - 9.6, yf + 9.5)]
    A_ = ar((x0, yf), (sl0, yf), (sl0, yf + 1.9), (sl1, yf + 1.9), (sl1, yf), (x1, yf), *back); a = np.linspace(-1, 1, 11); bow = [(xc + 2.8 * q, yf - 1.05 - .9 * math.cos(q * np.pi / 2)) for q in a]
    B_ = ar((x0, yf), (xc - 6.4, yf), (xc - 6.4, yf - .42), (xc - 4.7, yf - .42), (xc - 4.7, yf - .84), (xc - 2.8, yf - .84), *bow, (xc + 2.8, yf - .84), (xc + 4.7, yf - .84), (xc + 4.7, yf - .42), (xc + 6.4, yf - .42), (xc + 6.4, yf), (x1, yf), *back)
    C_ = ar((x0, yf), (xc - 6.2, yf), (xc - 6.2, yf + 7.2), (xc + 6.2, yf + 7.2), (xc + 6.2, yf), (x1, yf), *back); fl = 3.4; zt = 42.
    for f in range(9):                                                          # from the top down
        z = zt - 2.15 - f * fl; P = C_ if f == 0 else B_ if f == 1 else A_
        if z < 12: break
        o.append(kband(st, P, z, 2.15, .97 + .06 * g.random(), f, dep=.9))
        if z - 1.25 > 13: o.append(kglass(st, C_ if f == 0 else A_, z - 1.27, z + .02, .55, 1.4, 40 + f, lit=0, kind='office', gl=.85))
    o.append(Part())
    o.append(_ksk_pavilion(st).mv(xc, yf - .9, zt - fl)); o += [_box(st, xc - 5, 8, xc + 6, 18, zt - .4, zt + 3.4, t * ar(.60, .50, .45), {0: [(1 + 3 * i, 1, 3 + 3 * i, 2.4) for i in range(3)]}, seed=3)] + [tank(st, .9, 2.).mv(xc + x, 21, zt - .4) for x in (-3, -.5, 2)]
    # ---- podium: hovering brick box
    zb, zr = 9.7, 15.4; F0, F1 = (-29.0, -27.), (-9.6, -27.); U_ = ar(F0, F1, (-.6, -18.6), (1.2, -8.), (1.2, 2), (-44, 2), (-44, -12.)); o.append(sill(st, ring(st, U_, [(0, zb + .2), (0, zr - 1.4), (0, zr - .75), (0, zr - .2)], 'kadbrick', .012, 0, 3., t, 1., 9), zr - .2, zr - 1.4))
    k = len(U_); o[-1] = _dropedge(o[-1], U_[1], U_[2]); o += [soldier(st, U_, zb), soldier(st, U_, zr - .21), slab(off(U_, -.2), zr - .55, 'concrete', (.55, .53, .5)), ring(st, off(U_, -.24), [(0, zr), (0, zr - .55)], 'concrete', .01, 0, 6., (.55, .53, .5), 0)]
    L = float(np.hypot(U_[2][0] - U_[1][0], U_[2][1] - U_[1][1])); hz = [(2.0, 11.0), (L - .02, 10.55), (L - .02, 13.2), (2.0, 14.6)]; R0 = [(0, zb + .2), (L, zb + .2), (L, zr - .2), (0, zr - .2)]; q = [[(*R0[i], 0), (*R0[(i + 1) % 4], 0), (*hz[(i + 1) % 4], 0), (*hz[i], 0)] for i in range(4)]; q = np.array(q)[:, :, [0, 2, 1]]; cw = quads(q, 'kadbrick', np.array(q)[:, :, [0, 2]]).tint(t)   # the cut corner: brick round a slanting window
    rv = quads([[(*hz[i][:1], 0, hz[i][1]), (*hz[(i + 1) % 4][:1], 0, hz[(i + 1) % 4][1]), (hz[(i + 1) % 4][0], .5, hz[(i + 1) % 4][1]), (hz[i][0], .5, hz[i][1])] for i in range(4)], 'kadbrick').tint(t * .8); n = 6; gx = np.linspace(2.0, L - .02, n + 1); zlo, zhi = np.interp(gx, [2.0, L], [11.0, 10.55]), np.interp(gx, [2.0, L], [14.6, 13.2]); gq = quads([[(gx[i], .45, zlo[i]), (gx[i + 1], .45, zlo[i + 1]), (gx[i + 1], .45, zhi[i + 1]), (gx[i], .45, zhi[i])] for i in range(n)], 'cityroom', cuv([T.cell(5 + (i % 3 == 1) * 1) for i in range(n)]), ar(.75, .95, 1.0)); o.append(edge(join([cw, rv, gq, beams(np.c_[gx, np.full(n + 1, .42), zlo], np.c_[gx, np.full(n + 1, .42), zhi], .06, .06, 0, 'metal', dk)]), U_[1], U_[2]))
    so = slab(off(U_, -.02), zb + .01, 'teakdark', tw(st, '#6b5c50'), False); o.append(so); n = int(27 / .55 / (1, 2, 6)[st.lod]); ys = np.linspace(-26.7, -1, n); hw = [np.interp(y, [-27, -12, 2], [-29, -44, -44]) for y in ys]; hx = [np.interp(y, [-27, -18.6, -8], [-9.6, -.6, 1.2]) for y in ys]; o.append(boxes([[(a + b) / 2, y, zb - .05] for a, b, y in zip(hw, hx, ys)], [[b - a - .5, .14, .12] for a, b in zip(hw, hx)], 0, 'teakdark', tw(st, '#7a6a5c')))
    f = edge(join([text(st, 'kad', .86, .16, 'metal', te).mv(15.5, -.02, 13.0), text(st, 'kskback', .46, .08, 'metal', tc(st, '#4b3a30', None, '#2a2320')).mv(15.5, -.02, 11.55), _wave(st, 12.6, 18.4, 12.45), adq(st, 0, .55, 10.2, 3.95, 15.1), adq(st, 1, 4.25, 10.15, 7.65, 15.05), adq(st, 2, 7.95, 10.2, 11.35, 15.1), boxes([[x, -.7, 15.75] for x in (1.6, 5.4, 9.2)], [.16, .5, .10], 0, 'metal', dk), beams([(x, 0, 15.4) for x in (1.6, 5.4, 9.2)], [(x, -.7, 15.8) for x in (1.6, 5.4, 9.2)], .04, .04, 0, 'metal', dk)]), F0, F1); o.append(f)
    lb = edge(join([boxes([[8.3, -.35, z] for z in (14.2, 12.7, 11.2)], [4.2, .5, 1.25], .05, 'metal', tc(st, '#dedbd2', None, '#7d7a70'))]), (-44, -12.), F0); o.append(lb)
    # ---- years of rain: runs under the copings, conduits, junction boxes and dead floodlights on the brick
    for a_, b_, z_, n, Lm, sd in ((F0, F1, zr - .21, 34, 2.6, 1), ((-44, -12.), F0, zr - .21, 30, 2.4, 2), (F1, (-.6, -18.6), zr - .3, 5, 1.0, 3), ((x0, yf), (xc - 6.4, yf), zt - .3, 9, 1.4, 4), ((xc + 6.4, yf), (x1, yf), zt - .3, 9, 1.4, 5)):
        L = math.dist(a_, b_); r = RNG(sd + 70); o.append(edge(drip(st, r.random(n) * L, np.full(n, z_), .5 + Lm * r.random(n) ** 1.6, .15 + .5 * r.random(n), 'kadbrick', None, sd).tint(t * .80), a_, b_))
    for f in range(2, 9):
        z = zt - 2.15 - f * fl
        if z > 13: r = RNG(90 + f); [o.append(edge(drip(st, r.random(12) * 11, np.full(12, z + 1.94), .4 + 1.2 * r.random(12), .12 + .4 * r.random(12), 'kadbrick', None, f).tint(t * .80), a_, b_)) for a_, b_ in (((x0, yf), sl0_), (sl1_, (x1, yf)))]
    if not st.lod:
        o.append(edge(join([pipe(st, 18.9, 9.8, 15.2, .04, -.05, tc(st, '#4c4a46')), bars([(11.55, 9.95, 18.9, 9.99), (12.0, 9.99, 12.04, 11.4)], -.04, .04, 0, 'metal', (.25, .24, .22)), boxes([[12.02, -.08, 11.5], [18.9, -.10, 9.9]], [[.3, .16, .4], [.24, .18, .3]], .01, 'metal', (.62, .62, .58))]), F0, F1))
        o += [ac(st, 20 + i).mv(x, y_, zr - .55) for i, (x, y_) in enumerate([(-33 + 1.3 * j, -18.5 + 1.3 * (j % 2)) for j in range(7)])]; o += [tank(st, .7, 1.6).mv(x, -14, zr - .55) for x in (-20.5, -18.8, -17.1)]; o.append(rods([(-40, -12, zr - .2), (-30, -23, zr - .2)], [(-14, -12, zr - .2), (-12, -23, zr - .2)], .06, 8, 'metal', (.55, .55, .52)))
        for j in range(5): o.append(antenna(st, 2.6 + .5 * j, j).mv(xc - 9 + 4.6 * j, 14 + 2 * (j % 2), zt - .5))
        o.append(rail(st, (x0 + 1, yf + 6, zt), (x0 + 1, yf + 20, zt), 1.0, 'pipe', 'metal', (.5, .5, .48)))
    # ---- behind and under the box
    W_ = [(-44, -6.), (-41, -14.5), (-34.5, -21.), (-19.5, -21.), (-15, -18.5), (-3.5, -16.), (.8, -7.)]; z5 = 5.3
    for i, (p, q) in enumerate(zip(W_[:-1], W_[1:])): L = math.dist(p, q); o.append(edge(wall(st, L, zb - z5 + .1, (), 'kadbrick', tint=t * .97, z0=z5, seed=i, dirt=1.), p, q)); o.append(edge(bars([(0, z5, L, z5 + .2)], -.05, .1, .01, 'kadbrick', t * .75), p, q))
    for p, q in ((W_[0], W_[1]), (W_[1], W_[2])): L = math.dist(p, q); o.append(edge(wall(st, L, z5 + .02, (), 'kadbrick', tint=t * .95, seed=8), p, q))
    L = 15.; H = [(7.9, 3.0, 14.8, 5.2)]; o.append(edge(wall(st, L, z5 + .02, H, 'kadbrick', .2, t * .95, seed=9) + wins(st, H, .12, 6, (.68,), .05, .05, seed=5, kind='office', tint=dk, gl=.8), W_[2], W_[3]))
    zt_ = 2.2; doors = []
    for i, (p, q) in enumerate(((W_[3], W_[4]), (W_[4], W_[5]), (W_[5], W_[6]))):
        L = math.dist(p, q); h_ = [(j * L / max(1, round(L / 4)), zt_, (j + 1) * L / max(1, round(L / 4)), z5) for j in range(max(1, round(L / 4)))]; o.append(edge(wins(st, h_, 1.2, 3, (.72,), .06, .06, seed=20 + i, kind='shop' if i == 1 and st.k == 'N' else 'office', tint=dk, gl=.8, broken=st.pick(0, .35, 0)), p, q)); 
    pastel = ['#d9a6b4', '#e6d9a0', '#a9c7a4', '#d3a6a6', '#9fc0d6']; p, q = W_[4], W_[5]; o.append(edge(quads(rq([(1.2 + .9 * i, zt_ + .1, 2.1 + .9 * i, z5 - .1) for i in range(9)], 1.16), 'plastic', None, np.array([tc(st, pastel[i % 5]) for i in range(9)]) * .8), p, q))   # hoarding in stripes of pastel colours behind the glass
    o.append(slab(ar(*W_[2:], (-19.5, -8)), z5 - .02, 'paint', (.55, .53, .5), False))
    # rear and sides of the block under the office tower: brick storeys with ribbon windows, loading doors and plant down to the ground
    RW = [W_[-1], (x1 + 9.6, yf + 9.5), (x1 + 9.6, yf + 23), (x1, yf + 32.5), (x0, yf + 32.5), (x0 - 9.6, yf + 23), (x0 - 9.6, yf + 9.5), W_[0]]
    for i, (p, q) in enumerate(zip(RW[:-1], RW[1:])):
        L = math.dist(p, q); big = L > 20; rb_ = [(.7, z, L - .7, z + 1.75) for z in (5.0, 8.6)] if L > 7.5 else []; ld = [(3.2, .05, 7.4, 3.5), (9.0, .05, 13.2, 3.5)] if big else []; dr = [(16.2, .05, 17.5, 2.4)] if big else []
        w_ = [wall(st, L, 12.9, rb_ + ld + dr, 'kadbrick', .32, t * (.93 + .05 * g.random()), seed=60 + i, dirt=1.2)] + [bars([(0, z, L, z + .16) for z in (4.3, 7.9, 11.5)], -.05, .1, .01, 'kadbrick', t * .75)]
        if rb_: w_.append(wins(st, rb_, .18, max(3, int(L / 1.6)), (.7,), .05, .06, seed=70 + i, kind='office', tint=dk, gl=.46))
        w_ += [roller(st, 4.2, 3.45, 0, tc(st, '#b9b8b0', None, '#77756b'), 9 + k).mv(a, .14, .05) for k, (a, _, c, d) in enumerate(ld)] + [boxes([[(a + c) / 2, .16, d / 2]], [[c - a, .05, d]], .006, 'metal', tc(st, '#6f767a', None, '#5b4c40')) for a, _, c, d in dr]
        if st.lod < 2: w_ += [ac(st, i + k).mv(1.8 + k * 3.7, -.06, 7.05) for k in range(int(L / 3.9)) if g.random() < .55] + [rods([(u, -.09, .1) for u in (.35, L - .35)], [(u, -.09, 12.8) for u in (.35, L - .35)], .06, 7, 'plastic', tc(st, '#c9c8c0', None, '#7a776c'))]
        if big: w_.append(boxes([[8.2, -1.0, .45]], [[11.4, 2.0, .9]], .03, 'concrete', tw(st, '#cfc8ba', None, '#7f7a6c')))
        o.append(edge(join(w_), p, q))
    for x, y, z in ((-27.4, -24.6, 0), (-17.7, -24.6, zt_), (-11.2, -24.2, zt_), (-5.6, -19.8, zt_)):      # round brick columns
        r = .47; m = st.n(20, 9); a = np.arange(m + 1) / m * 2 * np.pi; Z = np.linspace(z, zb, 3); Q = np.stack([np.stack([x + r * np.cos(a), y + r * np.sin(a), np.full(m + 1, q)], 1) for q in Z], 1); o.append(grid(Q, 'kadbrick', np.stack(np.broadcast_arrays((a * r)[:, None], Z[None]), -1)).tint(t * ar(1.08, 1.05, .98)))
    # ---- terrace, steps, cheek wall with the roller door
    y0 = -27.6; n = 12; sx0, sx1 = -20.4, 1.5; o.append(boxes([[(sx0 + sx1) / 2, y0 - (n - i) * .34 / 2 + 1.0, (i + .5) * zt_ / n] for i in range(n)], [[sx1 - sx0, (n - i) * .34 + 2.0, zt_ / n] for i in range(n)], .012, 'concrete', st.tints(n, .06, .01) * tc(st, '#e2ddd0'), grain=0)); o.append(boxes([[(sx0 + sx1) / 2, -21.2, zt_ / 2 - .01]], [[sx1 - sx0, 13.0, zt_ - .02]], .01, 'concrete', tw(st, '#d9d3c5')))
    CW = wall(st, 8.6, 3.5, [(1.3, .05, 5.7, 2.75)], 'kadbrick', .35, t, seed=12) + roller(st, 4.4, 2.7, 0, tc(st, '#a9b4b4', None, '#6d6c62'), 5, 'loading').mv(1.3, .12, .05) + soldierx(st, 0, 8.6, 3.5) ; o += [edge(CW, (-29.0, y0 - .9), (sx0, y0 - .9)), edge(wall(st, 6, 3.5, (), 'kadbrick', tint=t * .92, seed=13), (sx0, y0 - .9), (sx0, y0 + 5.1)), edge(wall(st, 6, 3.5, (), 'kadbrick', tint=t * .92, seed=14), (-29., y0 + 5.1), (-29., y0 - .9)), slab(rectp(-29., y0 - .9, sx0, y0 + 5.1), 3.55, 'concrete', (.7, .67, .62))]
    ck = prism([(0, 0), (4.4, 0), (4.4, .55), (0, 3.55)], .34, .015, 'kadbrick').tint(t).rot('z', -90).mv(sx0 + .17, y0 - .55, 0); o.append(ck); o += [_urn(st).mv(x, y0 - .75, 3.55) for x in (-28.6, sx0 - .4)]
    # black cloth along the head of the steps
    X = np.linspace(sx0 + .6, sx1 - .4, 28); Y = np.full(28, y0 + .9) + .05 * np.sin(np.arange(28) * 2.1); zz = np.stack([zt_ + .10 + .03 * np.sin(X * 3), zt_ + 1.05 + 0 * X, zt_ + 1.85 + .07 * np.sin(X * 1.7)], 1); P = np.stack([np.stack([X, Y + .04 * j, zz[:, j]], 1) for j in range(3)], 1); s = grid(P, 'cloth').tint(tc(st, '#2f3230', None, '#20211f')); o += [s, s.mv(0, .015, 0).flip(), rods(np.c_[X[::4], Y[::4] + .1, np.full(7, zt_)], np.c_[X[::4], Y[::4] + .1, np.full(7, zt_ + 1.95)], .025, 6, 'metal', (.5, .5, .5))] if st.k == 'N' else [s.map(lambda v: np.c_[v[:, :2], np.where(v[:, 0] > -9, zt_ + (v[:, 2] - zt_) * .35, v[:, 2])])]
    o.append(Part())
    # car park mouth on the far left
    if st.lod < 2:                                                             # low steps of the forecourt, planters gone wild, barriers
        for x, y in ((-30.2, y0 - 1.7), (2.6, y0 - 1.7)): o += [boxes([[x, y, .45]], [[1.5, 1.5, .9]], .02, 'kadbrick', t * .9), boxes([[x, y, .93]], [[1.65, 1.65, .10]], .02, 'concrete', tw(st, '#b9b3a6')), bush(st, 1.1, 1.1, 1.5, int(abs(x)), (2, 2, 2), .6, 1.3, core=False).tint(st.pick(ar(1.5, 1.15, .75), ar(1.1, .9, .6), 1.)).mv(x, y, .95)]
        o += [barrier(st, 3.0).rot('z', 3).mv(-13.5, y0 - 4.0, 0), barrier(st, 3.0, board=False).rot('z', -4).mv(-10.2, y0 - 4.1, 0), barrier(st, 3.0, board=False).rot('z', 2).mv(-4.0, y0 - 4.0, 0)]
    # ---- hollow courtyard and second tower on the right
    M = ar((-.5, -9.), (5.5, -1.), (13., 2.5), (18., 2.5), (23., -.8), (30., -7.), (41., -11.), (43.5, -6.), (43.5, 20.), (37., 27.), (2., 27.), (-.5, 20.)); sk = (9, 10, 11)
    for z, h_, z2 in ((4.3, 2.0, 9.4), (9.4, 2.0, 14.5), (14.5, 2.0, None)):
        o.append(kband(st, off(M, .6) if z < 14 else M, z, h_, .96 + .06 * g.random(), int(z), dep=1.2))
        if z2: o.append(kglass(st, M, z + h_ - .3, z2 + .02, .35, 1.6, int(z) + 60, kind='office', lit=0, gl=.85))
    o.append(kglass(st, off(M, -.4), .35, 4.35, .8, 2.2, 77, kind='office', gl=.80, tz=(.66,))); o.append(kband(st, off(M, -.5), 0, .38, .9, 5, soff=False, up=False))
    N_ = ar((20.5, 3.5), (24., -.6), (29.8, -5.9), (40.6, -9.9), (43.2, -5.), (43.2, 17.), (37., 24.), (25.5, 24.), (20.5, 14.))
    for f in range(4):
        z = 18.1 + f * 3.6; o.append(kglass(st, N_, z - 1.75, z + .02, .5, 1.5, 90 + f, kind='office', gl=.85)); o.append(kband(st, N_ if f % 2 else off(N_, .35), z, 2.1, .96 + .06 * g.random(), 20 + f))
    o.append(_box(st, 29, 2, 39, 14, 30.6, 34.2, t * ar(.60, .50, .45), {0: [(1.2 + 3 * i, 1, 3.4 + 3 * i, 2.4) for i in range(3)]}, seed=4)); o.append(tank(st, 1., 2.2).mv(33, 17, 30.6))
    o.append(edge(adq(st, 6, 2.2, 9.55, 8.4, 11.2, -.75), (30., -7.), (41., -11.)) if st.k == 'N' else edge(adq(st, 6, 2.2, 9.55, 8.4, 11.2, -.75), (30., -7.), (41., -11.)))
    # coloured glass arches over the courtyard
    ax0, ax1, ay = 4.5, 20.5, 5.8; n = 16; X = np.linspace(ax0, ax1, n + 1); top = 21.2 + 2.2 * np.sin(np.linspace(0, np.pi, n + 1)); bow_ = lambda x: ay + 2.0 * np.cos((x - 12.5) / 8 * np.pi / 2) - 2; pts = lambda x, z: (x, float(bow_(x)), z); o.append(quads([[pts(X[i], 16.2), pts(X[i + 1], 16.2), pts(X[i + 1], top[i + 1]), pts(X[i], top[i])] for i in range(n)], 'glass', None, tc(st, '#35607c', None, '#2e3b3d'))); o.append(quads([[pts(X[i + 1], 16.2), pts(X[i], 16.2), pts(X[i], top[i]), pts(X[i + 1], top[i + 1])] for i in range(n)], 'glass', None, tc(st, '#3f5866')).mv(0, .06, 0)); o.append(beams([ar(*pts(x, 16.2)) - [0, .04, 0] for x in X], [ar(*pts(x, z)) - [0, .04, 0] for x, z in zip(X, top)], .07, .07, 0, 'metal', tc(st, '#b9c0c4', None, '#5a5f60'))); o.append(beams([ar(*pts(X[i], top[i])) - [0, .04, 0] for i in range(n)], [ar(*pts(X[i + 1], top[i + 1])) - [0, .04, 0] for i in range(n)], .12, .12, 0, 'metal', tc(st, '#b9c0c4', None, '#5a5f60')))
    for cx, r, zs in ((7.4, 1.35, 18.2), (12.5, 1.75, 19.0), (17.6, 1.35, 18.2)):                      # blue and green rings of glass
        for rr, wv, cl in ((r, .26, '#1b3a86'), (r - .30, .22, '#15505c'), (r - .56, .5, '#20563c')):
            an = np.linspace(0, np.pi, 13); PP = np.r_[[(cx + rr, 16.4)], np.c_[cx + rr * np.cos(an), zs + rr * np.sin(an)], [(cx - rr, 16.4)]]; Q_ = np.r_[[(cx + rr - wv, 16.4)], np.c_[cx + (rr - wv) * np.cos(an), zs + (rr - wv) * np.sin(an)], [(cx - rr + wv, 16.4)]]; e = lambda p: ar(*pts(p[0], p[1])) - [0, .07, 0]; o.append(quads([[e(PP[i]), e(PP[i + 1]), e(Q_[i + 1]), e(Q_[i])][::-1] for i in range(len(PP) - 1)], 'plastic', None, tc(st, cl)))
    o.append(_box(st, 4, 9, 20.4, 24, 16.0, 19.2, t * ar(.60, .50, .45), seed=7))
    # two little grey gables over the courtyard doors
    for cx, cy in ((12.2, .2), (16.2, .4)): q = gableroof(st, 2.0, 7.4, 4.9, -2.6, 2.4, tc(st, '#8f918e', None, '#77766f'), tc(st, '#d8d4c8', None, '#cfc9ba'), 3, .0, back=False, bw=.26, gt=tc(st, '#8f8a7c', None, '#6f6b5e')); q = q + boxes([[s * 1.7, -2.3, 2.5] for s in (-1, 1)], [.34, .34, 5.0], .02, 'silverwood', tw(st, '#7a6a58')) + prism([(-1.6, 5.2), (1.6, 5.2), (0, 7.1)], .06, .005, 'teakdark').tint(tc(st, '#a0988a')).mv(0, -2.0, 0); o.append(q.rot('z', 6).mv(cx, cy, 0))
    # ---- on the podium roof: canopy of sheet metal, coolers, plants that nobody sowed
    o.append(boxes([[-5.0, -13.5, 17.0]], [[11., 9., .5]], .04, 'metal', tc(st, '#4a4038', None, '#33302b'))); o.append(beams([(x, y, 14.9) for x in (-9.8, -.4) for y in (-17.4, -9.6)], [(x, y, 16.8) for x in (-9.8, -.4) for y in (-17.4, -9.6)], .18, .18, 0, 'metal', dk)); [o.append(ac(st, i).sc(1.5).mv(-26 + 3.0 * i, -21 + .4 * (i % 3), 14.85)) for i in range(6)]
    o.append(bush(st, 3.2, 2.2, 2.4, 5, (0, 1), .24, .75).mv(-37.5, -14.5, 14.9)); o.append(bush(st, 1.6, 1.2, 1.2, 6, (0, 1), .20, .75).mv(-33.0, -20.8, 14.9)); o.append(_shaft(st).mv(-46.5, 17.5, 0))
    p = join(o)
    if st.k == 'H':
        V = [edge(vines(st, 26, 15, 9, 41, dens=.9, size=.52), (-44, -8), (-30, -26.2)), edge(vines(st, 11.5, 5.2, 5, 42, True, dens=.9, size=.52), (-29, -27.04), (-17.5, -27.04), zr - 5.2), edge(vines(st, 6.5, 4.6, 3, 47, True, dens=.8, size=.50), (-16.1, -27.04), (-9.6, -27.04), zr - 4.6), edge(vines(st, 11, 14, 7, 44, dens=.9, size=.52), (30., -7.7), (41., -11.7)), edge(vines(st, 9.3, 5.0, 5, 45, True, dens=.8), (23., -.85), (30., -7.05), 16.5 - 5.0)]
        top = lambda f: zt - f * fl                                              # upper edge of the brick parapet of storey f (counted from the top): every curtain starts on one
        for i, (a, b, f, h_, n_) in enumerate(((x0 + .3, sl0 - .1, 2, 9., 4), (sl1 + .1, x1 - .3, 2, 12., 4), (x0 + 2, sl0 - 1, 5, 6., 2), (sl1 + 3, x1 - 1, 6, 5., 2))): V.append(edge(vines(st, b - a, h_, n_, 60 + i, True, dens=.9, size=.62), (a, yf - .02), (b, yf - .02), top(f) - h_))
        V.append(edge(vines(st, sl1 - sl0 - .3, 7., 2, 66, True, dens=.9, size=.58), (sl0 + .15, yf + 1.88), (sl1 - .15, yf + 1.88), top(2) - 7.))
        n = 90; C = np.c_[-16 + g.normal(size=n) * 15, -33 + g.normal(size=n) * 1.6, np.full(n, .05)]; p = p + join(V) + boxes(C, np.c_[.12 + .3 * g.random(n), .08 + .2 * g.random(n), .05 + .06 * g.random(n)], .005, 'kadbrick', st.tints(n, .3), rots('z', g.random(n) * 180)); p = p + quads([[(sx1 - 6, y0 + 2.5, zt_ + 2.9), (sx1 - 4.8, y0 + 2.5, zt_ + 2.9), (sx1 - 4.8, y0 + 2.5, zt_ + 2.95), (sx1 - 6, y0 + 2.5, zt_ + 2.95)]], 'glowcold')
    return p.mv(1.4, 2.6, 0)
def soldierx(st, x0, x1, z, h=.21, y=-.03):
    """course of bricks on edge on a straight wall (as `soldier`), closed on top"""
    k = max(1, int((x1 - x0) / 6)); X = np.linspace(x0, x1, k + 1); o, U = [], []
    for a, b in zip(X[:-1], X[1:]): o += [[(a, y, z), (b, y, z), (b, y, z + h), (a, y, z + h)], [(a, y, z + h), (b, y, z + h), (b, .4, z + h), (a, .4, z + h)]]; U += [[(.004, a), (.004, b), (.103, b), (.103, a)], [(.110, a), (.110, b), (.205, b), (.205, a)]]
    return quads(o, 'kadbrick', np.array(U)).tint(ar(.86, .82, .80) * KB(st))
def _dropedge(p, a, b):
    """takes the wall over the plan edge a-b out of a ring"""
    a, b = np.asarray(a, float), np.asarray(b, float); d = nz(b - a); n = ar(d[1], -d[0]); f = p.v[np.where(p.f < 0, p.f[:, [2]], p.f)][..., :2]; on = (np.abs((f - a) @ n) < .02).all(1); c = f.mean(1); t = (c - a) @ d; k = ~(on & (t > .02) & (t < math.dist(a, b) - .02)); return p.cp(f=p.f[k], uv=p.uv[k], m=p.m[k])
def _urn(st): return lathe([(.24, 0), (.30, .05), (.18, .14), (.22, .22), (.42, .40), (.46, .52), (.36, .62), (.20, .66), (.02, .68)], st.n(16), 'concrete', r=.01).tint(tc(st, '#8f8a80', None, '#5a574e'))
# ------------------------------------------------------------------ Kad Suan Kaew, entrance pavilion
# Photographs: Commons "Kad Suan Kaew (20260424132010).jpg" and its neighbours (whole view, gables, columns), "Kad Suan Kaew ... Sizzler" for the porch side.
# - One very large hipped roof with hollow slopes, about 20 x 17 m; small flat clay tiles in orange, rust and blue-grey, mixed in upright streaks; grey cement hips.
# - On its left half a wooden tower breaks through: three gables one behind the other, each higher than the one before it, and a crossing gable that looks left. Thin turned spikes on every ridge end and hanging at the apex.
# - Gable boards are plain and grey; under them hangs pale ochre pierced scrollwork that ends in a many-lobed arch; the field behind is dark, with a half-round pierced fan.
# - Walls of the tower: grey-green clapboards with small lattice vents.
# - Columns 1.5 m square, clad in upright teak boards with rust-red runs, on brick feet 1 m high; a small arched niche with a lamp near the top.
# - Between them a lattice of lozenges below the eaves and quarter-round brackets of pierced scrollwork that make a wide arch.
# - On the right a low brick annex with glass doors and a terrace, stone caps on its posts, pipes along its parapet. A red and white barrier closes the way.
def calm(st, p, tint, k=.4, m='tilepale'):
    """well-kept roof (N): the tiles differ less from each other"""
    if st.k != 'N' or MATS_(m) not in p.m: return p
    v = np.zeros(len(p.v), bool); f = p.f[p.m == MATS_(m)].ravel(); v[f[f >= 0]] = True; t = np.asarray(tint, float); return p.cp(c=np.where(v[:, None], t + k * (p.c - t), p.c))
@contextlib.contextmanager
def finetiles(sl=.40):
    """shorter tile strips, so that single patches can take their own colour"""
    k = A.strips; A.strips = lambda *a, **q: k(*a, **{**q, 'sl': sl})
    try: yield
    finally: A.strips = k
def patchy(st, p, cols, W=None, seed=0, fx=1.4, fy=.45, mats=('tilepale',)):
    """gives every tile strip of p one colour of the list, in streaks that run down the slope"""
    ids = [MATS_(m) for m in mats]; k = np.isin(p.m, ids) & (p.f[:, 3] >= 0); f = p.f[k]; c = p.v[f].mean(1); s = np.abs(np.cross(p.v[f[:, 1]] - p.v[f[:, 0]], p.v[f[:, 3]] - p.v[f[:, 0]])); along = np.where(s[:, 0] > s[:, 1], c[:, 1], c[:, 0]); n = vnoise(np.c_[along * fx, c[:, 2] * fy, (s[:, 0] > s[:, 1]) * 9.], 1., seed, 2) * .9 + RNG(seed).random(len(f)) * .55 - .27; r = np.argsort(np.argsort(n)) / max(1, len(n)); W = np.ones(len(cols)) if W is None else np.asarray(W, float); i = np.minimum(np.searchsorted(np.cumsum(W) / W.sum(), r), len(cols) - 1); C_ = np.array([hexc(q) if isinstance(q, str) else q for q in cols]); C_ = lin(C_) / .467 if st.k == 'N' else lin(C_) / .343 if st.k == 'H' else C_ / .80; col = p.c.copy(); col[f.ravel()] = (p.c[f] * C_[i][:, None]).reshape(-1, 3); return p.cp(c=col)
def ordered(st, p, seed=0, w=.40, h=.204, mats=('tilepale',)):
    """straight rows of small tiles in two colours that alternate from tile to tile and from row to row; in some zones the red one wins, in others the grey-green one"""
    ids = [MATS_(m) for m in mats]; k = np.isin(p.m, ids) & (p.f[:, 3] >= 0); f = p.f[k]; c = p.v[f].mean(1); s = np.abs(np.cross(p.v[f[:, 1]] - p.v[f[:, 0]], p.v[f[:, 3]] - p.v[f[:, 0]])); sx = s[:, 0] > s[:, 1]; al = np.where(sx, c[:, 1], c[:, 0]); sl = np.hypot(np.maximum(s[:, 0], s[:, 1]), 0) / np.maximum(s[:, 2], 1e-9); run = c[:, 2] * np.sqrt(1 + 1 / np.maximum(sl, .15) ** 2); row = np.round(run / h).astype(int); q = np.floor(al / w).astype(int); g = RNG(seed); z = .35 * vnoise(np.c_[al * .22, run * .16, sx * 9.], 1., seed, 2); alt = ((row + q) % 2 == 0) & (g.random(len(f)) < .96)
    A_ = np.array([hexc(x) for x in (('#96594a', '#8d5043', '#9e6452') if st.k == 'S' else ('#9f6552', '#9a604e', '#a46b57') if st.k == 'N' else ('#5c3b2e', '#56362a', '#623f31'))]); B_ = np.array([hexc(x) for x in (('#78544a', '#72594e', '#6e5f54') if st.k == 'S' else ('#8f5e4d', '#8b5f4f', '#866050') if st.k == 'N' else ('#4f382c', '#4b392d', '#473a2c'))]); j = g.integers(0, 3, len(f)); m_ = np.clip(np.searchsorted([-.12, .16], z + .16 * g.normal(size=len(f))), 0, 2); C_ = np.where(alt[:, None], B_[m_], A_[j]); C_ = (lin(C_) / .467 if st.k == 'N' else lin(C_) / .343 if st.k == 'H' else C_ / .80) * (.94 + .12 * g.random((len(f), 1)))
    if st.k != 'S':                                                            # one faded colour; the rows near the eaves stay wet longest and are dark with soot and lichen, thin dark runs come down from the ridge
        lo_ = c[:, 2].min(); n1, n2 = vnoise(np.c_[al * .9, run * .10, sx * 9.], 1., seed + 5, 3), vnoise(np.c_[al * .35, run * .5, sx * 9.], 1., seed + 6, 2); dk = np.clip(sstep(2.3, .1, c[:, 2] - lo_ + .7 * n1) * .62 + .30 * np.clip(1.6 * n1, 0, 1) + .12 * n2, 0, .74); C_ = C_ * (1 - dk[:, None] * np.array(st.pick((.62, .50, .40), (.55, .42, .38), 1)))
    col = p.c.copy(); col[f.ravel()] = (p.c[f] * C_[:, None]).reshape(-1, 3); return p.cp(c=col)
def tintmats(p, mats, c):
    """tints only the vertices of the materials named"""
    f = p.f[np.isin(p.m, [MATS_(m) for m in mats])].ravel(); f = np.unique(f[f >= 0]); col = p.c.copy(); col[f] = col[f] * np.asarray(c); return p.cp(c=col)
def MATS_(n):
    from .geo import mid
    return mid(n)
def clap(st, w, z0, z1, m='silverwood', tint=None, bw=.19):
    """horizontal weatherboards on a wall of width w, front at y = 0"""
    if st.lod: return ledge(st, [(0, z0), (0, z1)], 0, w, m, tint, 0, ends=False)
    n = max(1, round((z1 - z0) / bw)); Z = np.linspace(z0, z1, n + 1); o = []
    for i, (a, b) in enumerate(zip(Z[:-1], Z[1:])): o.append(ledge(st, [(0, a), (.030, a), (.006, b), (0, b)], 0, w, m, st.tints(1, .10, .015)[0] * (np.ones(3) if tint is None else np.asarray(_t(tint, 1)[0])), 0, 9., ends=False))
    return join(o)
def clapbox(st, x0, y0, x1, y1, z0, z1, tint):
    P = rectp(x0, y0, x1, y1); o = []
    for a, b in zip(P, np.roll(P, -1, 0)): L = math.dist(a, b); o += [edge(clap(st, L, z0, z1, 'silverwood', tint), a, b)]
    o.append(boxes([[x, y, (z0 + z1) / 2] for x, y in P], [.14, .14, z1 - z0], .01, 'silverwood', np.asarray(_t(tint, 1)[0]) * 1.1)); return join(o)
def spandrel(st, w, h, tint, r=.12, sq=2.0):
    """quarter-round bracket of pierced scrollwork in the upper left corner: x 0..w, z 0 down to -h"""
    t = np.linspace(0, 1, 13); cx = w * (1 - np.cos(t * np.pi / 2) ** (2 / sq)); cz = -h * (1 - np.sin(t * np.pi / 2) ** (2 / sq)); f = lambda X, Z: (X > .05) & (X < w) & (Z < -.05) & (Z > np.interp(X, cx, cz)); o = [_lace(st, f, 0, w, -h, 0, r, .05, tint)]
    o += [beams(np.c_[cx[:-1], np.full(12, .02), cz[:-1]], np.c_[cx[1:], np.full(12, .02), cz[1:]], .08, .10, 0, 'silverwood', tint, up=(0, 1, 0)), bars([(0, -h, .08, 0), (0, -.08, w, 0)], -.03, .10, .005, 'silverwood', tint)]
    if st.lod: o.append(prism(np.r_[np.c_[cx, cz], [(0, 0)]], .03, 0, 'silverwood').tint(tint))
    return join(o)
def _kskcol(st, h, w=1.5, seed=0, niche=True):
    """square column clad in teak boards, on a brick foot"""
    wt = tw(st, '#ecc7a2', None, '#d9c9b4'); g = RNG(seed); o = [_box0(w + .16, .98, 'kadbrick', KB(st)), boxes([[0, 0, 1.02]], [[w + .22, w + .22, .10]], .015, 'concrete', tw(st, '#a89f90', None, '#66625a')), boxes([[0, 0, h / 2 + .5]], [[w - .10, w - .10, h - 1.]], 0, 'teakdark')]; n = 7 if not st.lod else 1; bw = w / n
    for k in range(4): q = boxes([[-w / 2 + (i + .5) * bw, -w / 2 + .03, (h + 1.05) / 2] for i in range(n)], [[bw - .012, .06, h - 1.05]] * n, .006, 'silverwood', st.tints(n, .13, .03) * wt, grain=2); o.append(q.rot('z', 90 * k))
    for z, a, b in ((1.14, .10, .16), (h - .95, .07, .12), (h - .78, .12, .10), (h - .08, .16, .16)): o.append(boxes([[0, 0, z]], [[w + 2 * a, w + 2 * a, b]], .02, 'silverwood', wt * .9))
    if niche and st.lod < 2:
        for k in (0, 1): t = np.linspace(0, np.pi, 9); P = np.r_[[(-.21, 0)], [(.21, 0)], np.c_[.21 * np.cos(t), .42 + .23 * np.sin(t)]]; q = [prism(P * 1.0, .02, 0, 'plaster').tint((.10, .08, .07)).mv(0, -w / 2 - .015, 0), boxes([[0, -w / 2 - .10, -.05]], [[.62, .24, .08]], .015, 'silverwood', wt * .8), lathe([(.05, 0), (.10, .05), (.08, .14), (.11, .20), (.03, .27), (.015, .34)], 9, 'bronze').tint((.5, .42, .3)).mv(0, -w / 2 - .09, 0), beams(np.c_[P[1:-1, 0] * 1.18, np.full(9, -w / 2 - .06), P[1:-1, 1] * 1.05], np.c_[P[2:, 0] * 1.18, np.full(9, -w / 2 - .06), P[2:, 1] * 1.05], .09, .10, 0, 'silverwood', wt * .85, up=(0, 1, 0)), boxes([[s * .25, -w / 2 - .06, .22] for s in (-1, 1)], [.09, .10, .46], 0, 'silverwood', wt * .85)]; o.append(join(q).mv(0, 0, h - 1.95).rot('z', 90 * k))
    p = join(o)
    if not st.lod: p = p.tint(lambda v: 1 - np.clip(vnoise(np.c_[v[:, 0] * 2.2, v[:, 1] * 2.2, v[:, 2] * .3], 1., seed, 2), 0, 1)[:, None] * ar(.15, .42, .50) * (v[:, 2] > 1.2)[:, None])       # rusty runs
    return p
def _box0(w, h, m, tint): return wuvbox(w, w, h, m).tint(tint)
def wuvbox(w, d, h, m):
    """plain block standing on the floor, picture in metres round its four sides"""
    P = rectp(-w / 2, -d / 2, w / 2, d / 2); o = []; u = 0
    for a, b in zip(P, np.roll(P, -1, 0)): L = math.dist(a, b); o.append(quads([[(*a, 0), (*b, 0), (*b, h), (*a, h)]], m, np.array([[(u, 0), (u + L, 0), (u + L, h), (u, h)]]))); u += L
    return join(o) + slab(P, h, m)
@asset('KadSuanKaew_Entrance', 'Kad Suan Kaew', 'ทางเข้ากาดสวนแก้ว')
def ksk_entrance_(st):
    """roofed entrance of the shopping park with its wooden gable tower"""
    g = RNG(77); ax, ay, E, H = 12.5, 8.7, 4.75, 11.2; dx = 2.4; o = []; wt = tw(st, '#bdb4aa', None, '#f0ece2'); gt = tw(st, '#94815c', None, '#8d8468'); t = KB(st); cols = ['#a84f2c', '#8f3f26', '#6e3526', '#b2683f', '#5b4a44'] if st.k == 'S' else ['#99614f', '#94604e', '#875848', '#9f6853', '#805746'] if st.k == 'N' else ['#573a2d', '#51372b', '#4b382c', '#5e3e30', '#45392b']; towr = [5, 5, 3, 1.6, .7]; rt = np.ones(3)
    with finetiles(): r = hip(st, ax, ay, E, H, 'tilepale', rt, .17, rl=5.4, seed=3, eave=.24, wood='teakdark', soffit='teakdark', cap='concrete'); r = tintmats(r, ['concrete'], st.pick(ar(.62, .50, .44), ar(.8, .8, .8), 1.))
    o.append((ordered(st, r, 5) if not st.lod else patchy(st, r, cols, towr, 5)).mv(dx, 0, 0))
    # ---- wooden tower on the left half of the ridge
    cx = -3.4; wl = tw(st, '#b0ad9a', None, '#c4c0ae'); o.append(clapbox(st, cx - 1.95, -2.6, cx + 1.95, 2.0, 9.6, 12.6, wl)); o.append(clapbox(st, cx - 1.6, -4.6, cx + 1.6, -2.6, 8.4, 11.2, wl))
    G = []
    with finetiles():
        G.append(gableroof(st, 3.05, 11.75, 8.25, -6.1, -2.2, rt, wt, 2, .02, back=False, bw=.34, gt=gt)); G.append(gableroof(st, 2.75, 12.95, 9.8, -4.5, 1.6, rt, wt, 3, .02, back=False, bw=.34, gt=gt)); G.append(gableroof(st, 2.6, 14.1, 11.1, -3.3, 2.7, rt, wt, 4, .02, bw=.32, gt=gt, lace=False)); G.append(gableroof(st, 2.35, 13.9, 11.3, -2.8, 2.8, rt, wt, 5, .02, bw=.32, gt=gt, lace=False).rot('z', 90).mv(-.3, -.3, 0))
    q = join(G); q = ordered(st, q, 8) if not st.lod else patchy(st, q, cols, towr, 8); o.append(q.mv(cx, 0, 0))
    for W, H_, E_, y, z0 in ((3.05, 11.75, 8.25, -4.9, 8.0), (2.75, 12.95, 9.8, -3.2, 10.0), (2.6, 14.1, 11.1, -2.62, 11.4)):       # dark boarded fields, deep under the boards
        z = np.linspace(z0, H_ - .35, 7); x = (W - .12) * np.clip((H_ - z) / (H_ - E_), 0, 1.0); P = np.r_[np.c_[x, z], np.c_[-x, z][::-1]]; o.append(prism(P, .06, .004, 'silverwood').tint(wl * .62).mv(cx, y, 0)); n = int((H_ - .4 - z0) / .22); zz = z0 + np.arange(n) * .22; xx = (W - .16) * np.clip((H_ - zz - .1) / (H_ - E_), 0, 1.); o.append(boxes(np.c_[np.full(n, cx), np.full(n, y - .045), zz + .1], np.c_[2 * xx, np.full(n, .03), np.full(n, .19)], 0, 'silverwood', st.tints(n, .12, .02) * wl * .72, grain=0)) if not st.lod else None
    if st.lod < 2:                                                             # half-round pierced fan in the lowest gable, vents in the tower walls
        f = lambda X, Z: (X / 1.35) ** 2 + ((Z - 8.95) / 1.0) ** 2 < 1; o.append(_lace(st, lambda X, Z: f(X, Z) & (Z > 8.95), -1.4, 1.4, 8.95, 10, .10, .04, gt * .55).mv(cx, -5.02, 0)); a = np.linspace(0, np.pi, 15); o.append(beams(np.c_[cx + 1.42 * np.cos(a[:-1]), np.full(14, -5.0), 8.95 + 1.06 * np.sin(a[:-1])], np.c_[cx + 1.42 * np.cos(a[1:]), np.full(14, -5.0), 8.95 + 1.06 * np.sin(a[1:])], .08, .08, 0, 'silverwood', wt, up=(0, 1, 0)))
        fv = fret(1.5, .62, 3, .03, .05, wt); [o.append(edge(fv, (cx - 1.95 - .05, y + 1.5), (cx - 1.95 - .05, y), 11.2)) for y in (-2.3, .2)]; o.append(edge(fret(1.4, .62, 3, .03, .05, wt), (cx - 1.65, -2.9), (cx - 1.65, -4.3), 9.9)); o.append(fret(.62, .62, 3, .03, .05, wt).mv(cx - .3, -3.28, 11.0))
    # ---- columns, lattice frieze, brackets
    h = E - .1; CX, CY = (-8.75, -2.2, 3.3, 8.6, 13.4), (-7.35, 0.3, 7.35); base_ = [(x, y) for x in CX for y in CY if not (x == -2.2 and y == .3)]; [o.append(_kskcol(st, h, 1.5, i, niche=y < 0).mv(x, y, 0)) for i, (x, y) in enumerate(base_)]; o.append(_kskcol(st, h, 1.9, 31, False).mv(-2.2, .3, 0))
    def bay(L, arch_):
        q = [fret(L, .74, 5, .05, .07, gt * .62).mv(0, -.04, h - .80) if not st.lod else bars([(0, h - .8, L, h - .74), (0, h - .12, L, h - .04), (0, h - .74, L, h - .12)], 0, .04, 0, 'silverwood', gt * .4), beams([(0, .2, h - .02)], [(L, .2, h - .02)], .5, .24, .01, 'silverwood', wt * .8)]; s = min(1.75, L * .32) if arch_ else .8; sp = spandrel(st, s, s * 1.12, gt * .66, .105); q += [sp.mv(0, 0, h - .80), sp.sc(-1, 1, 1).mv(L, 0, h - .80)]; return join(q)
    for a, b, k in ((0, 1, 1), (1, 2, 1), (2, 3, 0), (3, 4, 0)): L = CX[b] - CX[a] - 1.5; q = bay(L, k); o += [q.mv(CX[a] + .75, CY[0], 0), q.mv(CX[a] + .75, CY[2], 0)]
    for x, s in ((CX[0], 0), (CX[4], 1)):
        for a, b in ((0, 1), (1, 2)): L = CY[b] - CY[a] - 1.5; q = bay(L, 1); o.append(edge(q, (x, CY[b] - .75), (x, CY[a] + .75)) if not s else edge(q, (x, CY[a] + .75), (x, CY[b] - .75)))
    for x, y in ((-5.4, -3.6), (-5.4, 3.8), (.6, -3.6), (.6, 3.8), (6, 3.8)): o.append(boxes([[x, y, E - .30]], [[1.25, .34, .10]], .01, 'metal', (.7, .7, .68))); o.append(quads([[(x - .56, y - .12, E - .355), (x - .56, y + .12, E - .355), (x + .56, y + .12, E - .355), (x + .56, y - .12, E - .355)]], glows(st) if (x, y) == ((-5.4, 3.8) if st.k == 'H' else (.6, 3.8)) else 'plastic', None, (.8, .8, .78)))
    o.append(boxes([[x, 0, E - .36] for x in np.arange(-9, 9.5, 1.5)], [.16, 15.6, .22], 0, 'teakdark', wt * .8)) if st.lod < 2 else None; o.append(boxes([[x, 0, E - .36] for x in np.arange(10.5, 14.2, 1.5)], [.16, 15.6, .22], 0, 'teakdark', wt * .8)) if st.lod < 2 else None
    # ---- floor, low walls, stair that climbs into the mall
    o.append(boxes([[dx, .2, .08]], [[24.4, 16.8, .16]], .02, 'cityterrazzo', tw(st, '#b9b2a4', None, '#6a675e'))); o.append(boxes([[dx, -8.4, .04]], [[24.8, 1.1, .08]], .015, 'concrete', tw(st, '#c9c3b6')))
    o.append(stairs(st, 4.6, 2.55, 4.6, 'concrete', None, tc(st, '#cfc8ba')).mv(.55, 3.6, .16)); [o.append(prism([(0, 0), (4.4, 2.5), (4.4, 3.4), (0, .95)], .30, .01, 'kadbrick').tint(t).rot('z', 90).mv(x, 3.6, .16)) for x in (-1.85, 2.95)]; [o.append(_lantern(st).mv(x, 3.5, 1.1)) for x in (-1.85, 2.95)]
    # ---- brick annex with a terrace, on the right
    x0, x1, y0, y1, hh = 4.15, 17.6, -9.9, -4.2, 3.0; Hf = [(.45, .16, 1.95, 2.45), (2.45, .75, 6.6, 2.45), (7.25, .75, 10.6, 2.45), (11.1, .75, 13.0, 2.45)]; Hs = [(.7, .75, 4.9, 2.45)]; o.append(_box(st, x0, y0, x1, y1, .0, hh + .75, t, {0: Hf, 1: Hs}, m='kadbrick', seed=21, cap=0)); o.append(boxes([[(x0 + x1) / 2, (y0 + y1) / 2, hh]], [[x1 - x0 - .1, y1 - y0 - .1, .14]], 0, 'concrete', tw(st, '#9b958a')))
    o.append(soldierx(st, 0, x1 - x0, hh + .54).mv(x0, y0, 0)); o.append(soldierx(st, 0, x1 - x0, 2.50).mv(x0, y0, 0)); o.append(edge(soldierx(st, 0, y1 - y0, hh + .54), (x1, y0), (x1, y1)))
    for x, y in ((x0 + .18, y0 + .18), (6.3, y0 + .18), (11.1, y0 + .18), (15.0, y0 + .18), (x1 - .18, y0 + .18), (x1 - .18, y1 - .18)): o += [_box0(.42, hh + 1.12, 'kadbrick', t * .95).mv(x, y, 0), _lantern(st, False).mv(x, y, hh + 1.12)]
    P_ = tc(st, '#a79f92', None, '#5e5a52'); o += [rods([(x0, y0 - .09, z) for z in (hh + .30, hh + .12)], [(x1, y0 - .09, z) for z in (hh + .30, hh + .12)], .035, 6, 'metal', P_), rods([(x, y0 - .09, z) for x, z in ((4.9, 2.4), (6.6, 2.4), (8.8, 2.4), (12.3, 2.4), (15.9, 2.4))], [(x + .5, y0 - .09, hh + .30) for x in (4.9, 6.6, 8.8, 12.3, 15.9)], .028, 6, 'metal', P_)]
    o.append(bush(st, .5, .4, .7, 4, (0, 1), .3).mv(6.6, y0 - .35, .08)); o.append(barrier(st, 3.6).rot('z', 4).mv(-6.6, -9.4, .0)); o.append(at(adq(st, 12, 0, 0, 1.0, .75, -.03), -2.7, -8.17, 1.55)) if st.k == 'N' else None
    if st.lod < 2: g2 = RNG(3); o += [boxes([[-6.8, 5.2, .46], [-6.8, 5.2, .20]], [[2.4, .55, .07], [2.0, .4, .5]], .01, 'silverwood', wt), _cratepile(st).mv(-7.2, 1.8, .16)]
    p = join(o)
    if st.k == 'H': n = 60; p = p + edge(vines(st, 8.5, 2.3, 7, 3, True, dens=.9, size=.6), (6, -8.72), (14.5, -8.72), E - 2.15) + edge(vines(st, 4, 3.0, 5, 4, True, dens=.9, size=.6), (-8.5, -8.72), (-4.5, -8.72), E - 2.85) + bush(st, 1.3, 1.0, .9, 7, (0, 1), .4).mv(5.2, -2.2, 9.6) + vines(st, 5.5, 3.6, 6, 9, dens=1.).mv(x0 + .2, y0 - .05, 0) + boxes(np.c_[g.random(n) * 18 - 9, -9.2 + g.random(n) * 1.6, np.full(n, .10)], [.18, .12, .02], 0, 'rooftile', st.tints(n, .2), rots('z', g.random(n) * 180))
    return tintmats(p, ('silverwood', 'teakdark'), st.pick((.62, .50, .43), (.80, .74, .70), 1.))
def _lantern(st, tall=True):
    c = tc(st, '#a49c8f', None, '#605c53'); return boxes([[0, 0, .06], [0, 0, .52], [0, 0, .62]], [[.52, .52, .12], [.56, .56, .08], [.34, .34, .12]], .02, 'concrete', c) + boxes([[a * .16, b * .16, .30] for a in (-1, 1) for b in (-1, 1)], [.08, .08, .36], .01, 'concrete', c) + boxes([[0, 0, .72]], [[.14, .14, .12]], .02, 'concrete', c)
def rustrun(st, w, h, base, rust, seed=0, feet=(), m='metal'):
    """painted sheet that has rusted for years: x centred, z 0..h, front -y; runs start at the top edge and under every x in feet = [(x, z)]"""
    g = RNG(seed); nx, nz_ = (int(w / .055), 9) if not st.lod else (24, 3); X = np.linspace(-w / 2, w / 2, nx + 1); Z = np.linspace(0, h, nz_ + 1); P = np.stack([np.stack([X, 0 * X, 0 * X + z], 1) for z in Z], 1); q = grid(P, m); q = q if normals(q)[:, 1].sum() < 0 else q.flip(); v = q.v; k = np.clip(vnoise(np.c_[v[:, 0] * 9., 0 * v[:, 0], v[:, 2] * .5], 1., seed, 2) * 1.5 - .15, 0, 1) * np.clip(1.1 - v[:, 2] / h * .7, 0, 1) + np.clip(vnoise(np.c_[v[:, 0] * 1.3, 0 * v[:, 0], v[:, 2] * 1.6], 1., seed + 3, 3) * 2.2 - .55, 0, 1) + .75 * np.exp(-(h - v[:, 2]) / .07) + .6 * np.exp(-v[:, 2] / .06)
    for x, z in feet: k = k + (.95 * np.exp(-((v[:, 0] - x) / .045) ** 2) * (v[:, 2] < z) * np.exp(-np.maximum(z - v[:, 2], 0) / (.18 + .2 * g.random())))
    k = np.clip(k, 0, 1)[:, None]; return q.cp(c=ar(base) * (1 - k) * (.82 + .3 * g.random((len(v), 1))) + ar(rust) * k)
def looseletter(p, i, deg=-20., drop=.05):
    """letter i of a raised word (counted from the left, gaps in x) has lost its lower screws and hangs askew from its upper left corner"""
    F = np.where(p.f < 0, p.f[:, [2]], p.f); X = p.v[F][:, :, 0]; a, b = X.min(1), X.max(1); o = np.argsort(a); e = np.maximum.accumulate(b[o]); g_ = np.r_[True, a[o][1:] > e[:-1] + 1e-4]; lab = np.empty(len(o), int); lab[o] = np.cumsum(g_) - 1; k = lab == i; assert k.any(), lab.max()
    q = p.cp(f=p.f[k], m=p.m[k], uv=p.uv[k]); c = q.v[q.f[q.f >= 0]]; x0, z1 = c[:, 0].min(), c[:, 2].max(); return p.cp(f=p.f[~k], m=p.m[~k], uv=p.uv[~k]) + q.mv(-x0, 0, -z1).rot('y', deg).mv(x0, -.056, z1 - drop)
def ontop(p, x, y, zmax=1.5):
    """height of the highest face of p under the point (x, y, zmax)"""
    F = np.where(p.f < 0, p.f[:, [2]], p.f); V = p.v[np.concatenate([F[:, :3], F[:, [0, 2, 3]]])]; a = V[:, :, :2] - [x, y]; cr = lambda i, j: a[:, i, 0] * a[:, j, 1] - a[:, i, 1] * a[:, j, 0]; s1, s2, s3 = cr(0, 1), cr(1, 2), cr(2, 0); s = s1 + s2 + s3; k = (np.sign(s1) == np.sign(s2)) & (np.sign(s2) == np.sign(s3)) & (abs(s) > 1e-9)
    z = (s2 * V[:, 0, 2] + s3 * V[:, 1, 2] + s1 * V[:, 2, 2])[k] / s[k]; z = z[z < zmax]; return float(z.max()) if len(z) else 0.
def nightlamp(st, k=1., hang=0.):
    """storm lantern that somebody still fills and lights (abandoned version only): foot at z 0, .34 m high; with hang it has a wire of that length above it"""
    m = hexc('#5a4a34'); o = [lathe([(.001, 0), (.075, 0), (.080, .015), (.070, .055), (.040, .070), (.036, .085)], st.n(14, 8), 'metal').tint(m), lathe([(.034, .085), (.056, .125), (.056, .165), (.036, .215)], st.n(12, 8), 'glow'), lathe([(.040, .215), (.052, .225), (.044, .255), (.022, .275), (.001, .285)], st.n(14, 8), 'metal').tint(m * .8), rods([(a * .078, 0, .03) for a in (-1, 1)], [(a * .070, 0, .26) for a in (-1, 1)], .006, 5, 'metal', m)]
    o.append(rods([(-.070, 0, .26), (0, 0, .335)], [(0, 0, .335), (.070, 0, .26)], .004, 5, 'metal', m)); o += [rods([(0, 0, .335)], [(0, 0, .335 + hang / k)], .004, 5, 'metal', m)] if hang else []
    return join(o).sc(k, k, k)
def icebox(st, word='ice', c='#c8452f', seed=0, w=.82, d=.52, h=.60, lid=0):
    """insulated ice box of a drink seller: body with rounded corners and pressed ribs, thick lid with a lip that overhangs, side handles on lugs, latch straps, drain plug, printed label in front, dirt at the foot and round the handles; foot at z = 0, front -y. lid: 1 = pushed back a little (H: lies askew)"""
    g = RNG(seed + 700); H = st.k == 'H'; cc = tc(st, c, None, {'#c8452f': '#5f3a30', '#2f6fb0': '#3f4c58'}.get(c, '#6f6b5e')); wh = tc(st, '#dfe1dc', None, '#77736a'); L3 = L3_(st, 1, 2, 3)
    def shell(z, ww, dd, r): a = np.radians(np.arange(0, 360, 90 / L3_(st, 5, 2, 1))); q = np.stack([np.sign(np.cos(a + 1e-6)) * (ww / 2 - r) + r * np.cos(a), np.sign(np.sin(a + 1e-6)) * (dd / 2 - r) + r * np.sin(a)], 1); return np.c_[q, np.full(len(q), z)]
    def lof(R_, m): P = np.stack([shell(*r) for r in R_], 1); q = grid(P, m, wu=True); c_ = q.v[np.where(q.f < 0, q.f[:, [2]], q.f)].mean(1); q = q if (normals(q) * (q.v - P.reshape(-1, 3).mean(0)))[:, :2].sum() > 0 else q.flip(); return q
    dk = lambda q, k: q.cp(c=q.c * (1 - k[:, None]) + ar(.20, .165, .12) * k[:, None] * st.pick(1, .5, 1))
    b = lof([(.012, w - .10, d - .10, .05), (.0, w - .09, d - .09, .05), (.012, w - .075, d - .075, .055), (h * .30, w - .055, d - .055, .055), (h * .31, w - .070, d - .070, .055), (h * .345, w - .070, d - .070, .055), (h * .355, w - .052, d - .052, .055), (h * .84, w - .03, d - .03, .055), (h * .86, w - .055, d - .055, .05)], 'plastic').tint(cc); v = b.v; n_ = vnoise(v * ar(5, 5, 2.2), 1., seed, 3); b = dk(b, np.clip(.75 * np.exp(-v[:, 2] / .10) * (.6 + n_) + .35 * np.clip(n_, 0, 1) + .25 * np.exp(-((np.abs(v[:, 0]) - w / 2) ** 2 + (v[:, 2] - h * .66) ** 2) / .01), 0, .8) * st.pick(.75, 1.1, 0))
    l = lof([(h * .84, w - .012, d - .012, .06), (h * .84, w + .02, d + .02, .06), (h * .855, w + .03, d + .03, .065), (h * .955, w + .025, d + .025, .065), (h * .985, w - .01, d - .01, .06), (h, w - .07, d - .07, .05), (h * .988, w - .11, d - .11, .045), (h * .988, .01, .01, .004)], 'plastic').tint(wh); v = l.v; n_ = vnoise(v * ar(7, 7, 7), 1., seed + 1, 3); l = dk(l, np.clip(.16 + .7 * n_ + .3 * (np.abs(v[:, 2] - h * .988) < .002), 0, .75) * st.pick(.6, 1.1, 0))
    if lid: l = l.mv(0, 0, -h * .84).rot('x', -3 if not H else -9).rot('z', 2 if not H else 13).mv(0 if not H else .06, .085 if not H else .12, h * .84 + .012 + .045 * H) + boxes([[0, -.02, h * .80]], [[w - .12, d - .12, .02]], 0, 'plastic', st.pick(ar(.72, .82, .88), ar(.07, .07, .06), 1.))
    o = [b, l, note(st, word, min(.40, w * .56), back=.0012).rot('x', 1.6).mv(-.04, -d / 2 + .010, h * .42)]
    if st.lod < 2: o += [tube(catmull(ar((s * (w / 2 - .025), -.085, h * .66), (s * (w / 2 + .012), -.082, h * .665), (s * (w / 2 + .026), -.055, h * .60), (s * (w / 2 + .028), 0, h * .575), (s * (w / 2 + .026), .055, h * .60), (s * (w / 2 + .012), .082, h * .665), (s * (w / 2 - .025), .085, h * .66)), 3), .0085, L3_(st, 7, 4, 3), 'plastic').tint(wh * .9) for s in (-1, 1)] + [boxes([[x, -d / 2 - .002, h * .80] for x in (-w * .36, w * .36)], [.040, .014, .11], .004, 'rubber', (1.2, 1.2, 1.2)), rods([(w * .37, -d / 2 + .05, .055)], [(w * .37, -d / 2 + .012, .055)], .017, 10, 'plastic', wh * .8)]
    return join(o)
def _cratepile(st):
    """three slotted plastic crates, the third standing on the other two"""
    if st.k != 'S' and not st.lod:
        from .a_props import crate_
        return join([crate_(st, .50, .38, .37, tc(st, c, None, '#5c5f58')).rot('z', a).mv(x, y, z) for c, a, x, y, z in (('#2f6f56', 4, 0, 0, 0), ('#a8413a', -8, .55, .10, 0), ('#35557a', 15, .24, .05, .371))])
    g = RNG(2); return boxes([[0, 0, .2], [.55, .1, .2], [.2, .05, .6]], [[.5, .38, .38], [.5, .38, .38], [.5, .38, .38]], .02, 'plastic', [tc(st, c) for c in ('#2f6f56', '#8f2f2a', '#35557a')], rots('z', [4, -8, 15]))
# ------------------------------------------------------------------ Warorot market, outside
# Photographs: Commons "ตลาดวโรรส อ.เมือง จ.เชียงใหม่ (4).jpg" (street front), "... (3).jpg" (seen from the footbridge), "Warorot Market (20260427142440).jpg" (entrance with the yellow sign).
# - White rendered block of the seventies, four storeys over the shops; bays about 4 m wide between thin upright fins that stand proud of everything.
# - Every storey, from below: parapet .95 m with black mould on its upper half, an opening 1.3 m high set back almost a metre, a smooth white beam, then a dark slot with louvre blocks.
# - The openings differ from bay to bay: grey upright boards, sliding windows, iron cages (some yellow), air conditioners standing on the parapet; paint in a few bays yellow or peeling.
# - Roof: home-made penthouses of glass and sheet metal, cages, water tanks, aerials.
# - Above the shops broad signs of gold shops, maroon with gold letters; a tall steel lattice carries five square boxes one over the other; bundles of cable along the whole front.
# - Ribbed awnings, then grey plastic sheets that sag over the street stalls; barriers with sheets close the stalls in the morning.
# - Main entrance: yellow board, navy letters, red tiled passage between two gold shops, lamps in rows.
def mould(st, p, z0, z1, amt=1., seed=0, col=(.20, .20, .18), lo=.35):
    """black growth that creeps down from the upper edge z1 of a wall part towards z0 (vertex colour, needs a fine mesh)"""
    def f(v): n = vnoise(np.c_[v[:, 0] * .7, v[:, 1] * .7, v[:, 2] * .9], 1., seed, 3) + .6 * vnoise(np.c_[v[:, :2] * 4., v[:, 2] * 1.3], 1., seed + 3, 2); h = np.clip((v[:, 2] - z0) / (z1 - z0), 0, 1); k = np.clip(sstep(lo, 1.0, n * .55 + h ** 1.6 * .75) * amt * st.pick(1., 1.5, 0), 0, .92)[:, None]; return 1 - k * (1 - np.asarray(col))
    return p.tint(f)
WBAYS = np.array(['fold'] * 15 + ['win'] * 12 + ['cage'] * 8 + ['wall'] * 4 + ['dry'] * 5 + ['board'] * 4)[RNG(4243).permutation(48)]
def lozenge(st, a, b, e, h_, y, gc, d=.24, bars_=()):
    """grille of crossed flat bars with its frame, x a..e, z b..b + h_, at y"""
    u = np.arange(-h_, e - a, d * (1, 2)[st.lod > 0]); A_ = [(max(a + q, a), y, b + max(-q, 0)) for q in u] + [(min(a + q + h_, e), y - .01, b + max(a + q + h_ - e, 0)) for q in u]; B_ = [(min(a + q + h_, e), y, b + min(e - a - q, h_)) for q in u] + [(max(a + q, a), y - .01, b + min(h_, h_ + q)) for q in u]; return rods(A_, B_, .009, 4, 'metal', gc, False) + bars([(a, b - .02, e, b + .02), (a, b + h_ - .02, e, b + h_ + .02), (a - .02, b, a + .02, b + h_), (e - .02, b, e + .02, b + h_)] + [(x - .015, b, x + .015, b + h_) for x in bars_], y - .02, .03, 0, 'metal', gc)
def _wbay(st, g, kd, x0, x1, z, c, sd):
    """what fills one bay of the street front, 1.25 m of it seen over the parapet: folding shutters, dark sliding windows, a grille before old windows, a thin wall with small windows, washing, old boards"""
    w = x1 - x0; o = []; h = [(x0, z + .10, x1, z + 2.2)]; fr = [tc(st, q, None, '#5f5c53') for q in ('#a9ada9', '#5f4c3a', '#d3d4cf', '#4a4a46')]; back = lambda y, t=.10: quads(rq(h, y), 'plaster', None, (t, t, t))
    if kd == 'fold':                                                           # steel shutters that fold like a paper fan; some stand open by a third
        op = (0, 0, .34, 0, .18)[int(g.integers(5))]; side = g.random() < .5; ww = w * (1 - op); a = x0 + (w - ww if side else 0); m = max(3, int(ww / (.25, .5, 2.)[st.lod])); X = np.linspace(a, a + ww, m + 1); Y = .06 + .038 * (np.arange(m + 1) % 2); zr = z + np.array(([.80, 1.05, 1.45, 1.90, 2.20], [.80, 1.5, 2.2], [.80, 2.2])[st.lod]); t = tc(st, ('#aeaba1', '#9d998e', '#8b908c', '#b6b09f', '#97a097', '#a59a86')[int(g.integers(6))], None, '#6b685f')
        Q = np.array([[(X[j], Y[j], za), (X[j + 1], Y[j + 1], za), (X[j + 1], Y[j + 1], zb), (X[j], Y[j], zb)] for j in range(m) for za, zb in zip(zr[:-1], zr[1:])]); q = quads(Q, 'metal'); v = q.v; k = np.repeat(st.tints(m, .13, .02), (len(zr) - 1) * 4, 0); d = np.clip(1 - (z + 2.2 - v[:, 2]) / .55, 0, 1) * .42 + np.clip(1 - (v[:, 2] - z - .8) / .45, 0, 1) * .30 + .55 * np.clip(vnoise(np.c_[v[:, 0] * 3.1, 0 * v[:, 0] + sd, v[:, 2] * .5], 1., 31, 2), 0, 1); o.append(q.cp(c=q.c * t * k * (1 - np.clip(d, 0, .8)[:, None] * ar(.72, .80, .90))))
        o.append(bars([(x0, z + 2.12, x1, z + 2.20)], .0, .10, 0, 'metal', t * .55)); o.append(back(.16) if not op else quads(rq(h, .95), 'cityroom', cuv([T.cell(int(g.choice([0, 1, 6])))]), (.40, .40, .40)))
        if op and st.lod < 2: o.append(boxes([[x0 + op * w * .5, .55, z + 1.0], [x0 + op * w * .35, .5, z + 1.42]], [[op * w * .8, .4, .5], [op * w * .5, .35, .32]], .01, 'cardboard' if False else 'cloth', [tc(st, '#a58a62'), tc(st, '#8a8478')]))
    elif kd == 'win':
        y = .04 + .10 * g.random(); m = (4, 5, 6)[int(g.integers(3))]; H = [(x0 + .02, z + .92, x1 - .02, z + 2.19)]; o += [wins(st, H, y, m, ((), (.72,), (.30,))[int(g.integers(3))], .05, .045, seed=sd * 3 + 1, kind='home', tint=fr[int(g.integers(4))], lit=(0,) if g.random() < st.pick(.08, .02, 0) else (), glow=glows(st), broken=st.pick(0, .35, 0), open_=.35, board=st.pick(.06, .15, 0), gl=.42), back(y + .30, .05)]
    elif kd == 'cage':
        gc = tc(st, ('#c9a63a', '#c2a044', '#4a4744', '#7f9a86', '#c9a63a', '#d0cec4')[int(g.integers(6))], None, '#5a4a30'); y = .42; H = [(x0 + .02, z + .85, x1 - .02, z + 2.19)]; o += [wins(st, H, y, 3, (.68,), .05, .045, seed=sd * 5 + 2, kind='home', tint=fr[int(g.integers(4))], broken=st.pick(0, .3, 0), gl=.42), back(y + .3, .05)]
        if st.lod < 2: b = z + .98; xs = [x0 + w * q for q in (.33, .67)]; o.append(lozenge(st, x0 + .04, b, x1 - .04, 1.19, -.36, gc, .22, xs) if g.random() < .65 else rods([(q, -.36, b) for q in np.arange(x0 + .05, x1, .13 * (1 + st.lod))], [(q, -.36, b + 1.19) for q in np.arange(x0 + .05, x1, .13 * (1 + st.lod))], .009, 4, 'metal', gc, False) + bars([(x0 + .04, b + q, x1 - .04, b + q + .035) for q in (0, .40, .80, 1.16)], -.375, .02, 0, 'metal', gc)); n_ = 3; o.append(boxes(np.c_[x0 + .3 + g.random(n_) * (w - .6), np.full(n_, -.10), z + 1.10 + .1 * g.random(n_)], np.c_[.25 + .3 * g.random(n_), np.full(n_, .28), .22 + .3 * g.random(n_)], .015, 'plastic', [tc(st, q, None, '#5a564a') for q in ('#5d7f9a', '#a08a62', '#8c8f8a')]))
    elif kd == 'wall':
        wc = [tc(st, q, None, '#77746a') for q in ('#b7c3c4', '#d3c9a4', '#a9a49a', '#c8b7a4')][int(g.integers(4))]; m = int(g.integers(1, 4)); u = np.linspace(x0 + .15, x1 - .15, m + 1); H = [(u[j] + .12, z + 1.22, u[j + 1] - .12, z + (2.02 if m > 1 else 1.86)) for j in range(m) if m < 3 or j != 1]; q = wall(st, w, 1.26, H, 'paint' if g.random() < .6 else 'concrete', .08, wc, x0=x0, z0=z + .95, seg=.8, dirt=1.3, seed=sd) + wins(st, H, .05, 2 if m > 1 else 5, (.6,) if m == 1 else (), .04, .04, seed=sd, kind='home', tint=fr[int(g.integers(3))], broken=st.pick(0, .3, 0), gl=.5); o.append(q.mv(0, -.36, 0)); o.append(drip(st, np.concatenate([np.linspace(a + .05, e - .05, 5) for a, _, e, _ in H]) + g.normal(size=5 * len(H)) * .05, z + 1.21, .18 + .22 * g.random(5 * len(H)), .05 + .06 * g.random(5 * len(H)), 'paint', .9, sd).mv(0, -.364, 0)); o.append(boxes([[(x0 + x1) / 2, -.55, z + 2.24]], [[w - .2, .5, .03]], 0, 'metal', tc(st, '#8c8f8c', None, '#5f4a38'), rots('x', [12])))
    elif kd == 'dry': o += [quads(rq(h, 1.05), 'cityroom', cuv([T.cell(int(g.choice([0, 1, 2, 6, 7])))]), (.62, .62, .62)), clothline(st, w - .5, .85, sd).mv(x0 + .25, .05, z + 2.12)] if st.lod < 2 else [quads(rq(h, .6), 'plaster', None, (.2, .2, .2))]
    else: m = max(3, int(w / .46)); dx = w / m; t = tc(st, ('#b3aa98', '#a39b8a', '#bdb7a8')[int(g.integers(3))], None, '#75726a'); gap = int(g.integers(m)) if g.random() < st.pick(.4, .9, 0) else -1; o += [boxes([[x0 + (j + .5) * dx, .28 - .03 * (j % 2), z + 1.5] for j in range(m) if j != gap], [dx - .02, .03, 1.4], 0, 'metal', st.tints(m - (gap >= 0), .12, .02) * t), back(.36)]
    return o
def _wstorey(st, L, n, z, seed, fl=3.3, top=False, keep=()):
    """one storey of the front, x 0..L in n bays; keep = parts (x0, x1) that boards or the sign tower cover: no air conditioner there"""
    g = RNG(seed); o = []; bw = L / n; wh = tc(st, '#eceae2', None, '#8f8c81'); seg = (.42 if seed < 100 else .75) * (1, 3, 9)[st.lod]; dxx = None if seed < 100 else .11
    for i in range(n):
        x0, x1 = i * bw + .14, (i + 1) * bw - .14; r = g.random(); c = wh * (tc(st, '#e9e3bd') if r < .06 else tc(st, '#d8d6cf') if r < .35 else np.ones(3)) * 1.13; X = steps_([x0, x1], seg); Z = np.array([0, .16, .32, .48, .64, .80, .95]) if not st.lod else np.array([0, .95]); q = [(.42, z + a) for a in Z] + [(.30, z + .97), (.28, z + .60)]; V = np.stack([np.stack([np.full(len(q), x), [-a for a, _ in q], [b for _, b in q]], 1) for x in X]); g2 = RNG(seed * 31 + i + 7); bd = int(g2.choice((1, 2, 2, 3, 3))); p = grid(V, 'mouldwall', np.stack(np.meshgrid(X + 4 * g2.random(), bd + np.r_[Z + .025, .982, .985], indexing='ij'), -1)).tint(c); o.append(mould(st, p, z, z + .95, .8 * (.2 + g.random()), seed + i, (.16, .16, .14), .42) if not st.lod else p)
        o.append(quads([[(x0, -.42, z), (x0, .9, z), (x1, .9, z), (x1, -.42, z)]], 'paint', None, c * .55)); o.append(quads([[(x0, -.30, z + .10), (x1, -.30, z + .10), (x1, .92, z + .10), (x0, .92, z + .10)]], 'concrete', None, (.6, .59, .56)))
        X2 = steps_([x0, x1], seg * 1.6); b = [(.20, z + 2.20), (.20, z + 2.55), (.20, z + 2.92), (.02, z + 2.96)]; V = np.stack([np.stack([np.full(4, x), [-a for a, _ in b], [e for _, e in b]], 1) for x in X2]); o.append(grid(V, 'mouldwall', np.stack(np.meshgrid(X2 + 4 * g2.random(), int(g2.choice((0, 0, 0, 3, 1))) + np.array([.25, .60, .972, .985]), indexing='ij'), -1)).tint(c * 1.02)); o.append(quads([[(x0, -.20, z + 2.2), (x0, .9, z + 2.2), (x1, .9, z + 2.2), (x1, -.20, z + 2.2)]], 'paint', None, c * .6))
        o.append(quads(rq([(x0, z + 2.94, x1, z + fl)], .12), 'plaster', None, (.13, .13, .13)))
        if not st.lod: k = int(bw / .32); o.append(boxes([[x0 + (j + .5) * (x1 - x0) / k, .02, z + 3.12] for j in range(k)], [.05, .16, .34], 0, 'concrete', wh * .6))
        w = x1 - x0; h = [(x0, z + .10, x1, z + 2.2)]; k = g.random(); y = .9
        if seed < 100:                                                         # street front: every bay was closed by its owner in another way
            kd = WBAYS[(seed // 17 * 12 + i) % 48]; o += _wbay(st, RNG(900 + seed * 13 + i), kd, x0, x1, z, c, seed * 3 + i)
            if kd not in ('cage', 'wall') and g.random() < .34 and st.lod < 2: xa = x0 + .7 + g.random() * (w - 1.4); o += [] if any(a - .62 < xa < b + .62 for a, b in keep) else [ac(st, seed + i).mv(xa, -.40, z + 1.06), drip(st, [xa - .22, xa + .05, xa + .26], z + .94, [.80, .5, .7], [.11, .07, .09], 'paint', .95, seed + i, RUST).mv(0, -.424, 0)]
            continue
        if k < .40:                                                            # upright boards
            m = max(3, int(w / .52)); dx = w / m; t = tc(st, ['#c9c6bb', '#b9b3a4', '#d5d3cc', '#a9a397'][int(g.integers(4))], None, '#75726a'); gap = int(g.integers(m)) if g.random() < st.pick(.4, .9, 0) else -1; o.append(boxes([[x0 + (j + .5) * dx, y - .02 - .03 * (j % 2), z + 1.15] for j in range(m) if j != gap], [dx - .02, .03, 2.1], 0, 'metal', st.tints(m - (gap >= 0), .06, .01) * t)); o.append(quads(rq(h, y + .05), 'plaster', None, (.10, .10, .10)))
        elif k < .78: H = [(x0 + .02, z + 1.0, x1 - .02, z + 2.18)]; o += [wall(st, w, .92, (), 'paint', tint=c * .8, x0=x0, z0=z + .10, dirt=.6, seed=seed + i).mv(0, y, 0), wins(st, H, y, 4, (), .045, .04, seed=seed * 3 + i, kind='home', tint=tc(st, ['#b9bdb9', '#6f5b45', '#dfe0dc'][int(g.integers(3))], None, '#5f5c53'), lit=(0,) if g.random() < st.pick(.10, .03, 0) else (), glow=glows(st), broken=st.pick(0, .35, 0), gl=.9)]
        else: o += [quads(rq(h, y + .2), 'cityroom', cuv([T.cell(int(g.choice([0, 1, 2, 6, 7])))]), (.8, .8, .8)), clothline(st, w - .5, .85, seed + i).mv(x0 + .25, .35, z + 2.12)] if st.lod < 2 else [quads(rq(h, y + .2), 'plaster', None, (.2, .2, .2))]
        rr = g.random()
        if rr < .24 and st.lod < 2:                                            # other grilles: lozenges, flat louvres, a mesh of flat iron
            gc = tc(st, ('#e4e2da', '#7fa08c', '#8a5a3c', '#4a4744')[int(g.integers(4))], None, '#5a4a30'); a, b, e, h_ = x0 + .05, z + .98, x1 - .05, 1.2; kd = int(g.integers(3))
            if kd == 0: u = np.arange(-h_, e - a, .24); A_ = [(max(a + q, a), -.40, b + max(-q, 0)) for q in u] + [(min(a + q + h_, e), -.41, b + max(a + q + h_ - e, 0)) for q in u]; B_ = [(min(a + q + h_, e), -.40, b + min(e - a - q, h_)) for q in u] + [(max(a + q, a), -.41, b + min(h_, h_ + q)) for q in u]; o.append(rods(A_, B_, .009, 4, 'metal', gc, False))
            elif kd == 1: Z_ = np.arange(b + .05, b + h_, .10); o.append(boxes([[(a + e) / 2, -.38, q] for q in Z_], [e - a, .09, .012], 0, 'metal', gc, rots('x', [38] * len(Z_))))
            else: Z_ = np.arange(b, b + h_ + .01, .15); X_ = np.arange(a, e + .01, .30); o.append(bars([(a, q - .008, e, q + .008) for q in Z_] + [(q - .012, b, q + .012, b + h_) for q in X_], -.41, .015, 0, 'metal', gc))
            o.append(bars([(a, b - .02, e, b + .02), (a, b + h_ - .02, e, b + h_ + .02), (a - .02, b, a + .02, b + h_), (e - .02, b, e + .02, b + h_)], -.42, .03, 0, 'metal', gc))
        elif rr < .36:                                                         # bay closed in by its owner: thin wall flush with the parapet, windows of another sort
            wc = np.array([tc(st, q, None, '#77746a') for q in ('#b7c3c4', '#d9cfae', '#a9a49a', '#c8b7a4')][int(g.integers(4))]); m = int(g.integers(1, 4)); u = np.linspace(x0 + .15, x1 - .15, m + 1); H = [(u[j] + .12, z + 1.22, u[j + 1] - .12, z + (2.02 if m > 1 else 1.86)) for j in range(m) if m < 3 or j != 1]; q = wall(st, x1 - x0, 1.26, H, 'paint' if g.random() < .6 else 'concrete', .08, wc, x0=x0, z0=z + .95, seg=.8, dirt=1.3, seed=seed + i) + wins(st, H, .05, 2 if m > 1 else 5, (.6,) if m == 1 else (), .04, .04, seed=seed + i, kind='home', tint=tc(st, ('#dfe0dc', '#6f5b45', '#3f6f5a')[int(g.integers(3))], None, '#5f5c53'), broken=st.pick(0, .3, 0)); o.append(q.mv(0, -.36, 0)); o.append(boxes([[(x0 + x1) / 2, -.55, z + 2.24]], [[x1 - x0 - .2, .5, .03]], 0, 'metal', tc(st, '#8c8f8c', None, '#5f4a38'), rots('x', [12])))
        if g.random() < .22 and st.lod < 2: yl = tc(st, '#c9a63a' if g.random() < .55 else '#4a4744', None, '#5a4a30'); H = [(x0 + .05, z + .98, x1 - .05, z + 2.18)]; m = int(w / .16); xx = np.linspace(x0 + .05, x1 - .05, m); o += [rods(np.c_[xx, np.full(m, -.40), np.full(m, z + .98)], np.c_[xx, np.full(m, -.40), np.full(m, z + 2.18)], .010, 4, 'metal', yl, False), bars([(x0 + .05, z + a, x1 - .05, z + a + .03) for a in (.98, 1.38, 1.78, 2.16)], -.42, .02, 0, 'metal', yl)]
        if g.random() < (.32 if seed < 100 else .18) and st.lod < 2: xa = x0 + .7 + g.random() * (w - 1.4); o += [] if any(a - .62 < xa < b + .62 for a, b in keep) else [ac(st, seed + i).mv(xa, -.40, z + 1.06), drip(st, [xa - .22, xa + .05, xa + .26], z + .94, [.80, .5, .7], [.11, .07, .09], 'paint', .95, seed + i, RUST).mv(0, -.424, 0)]
    X = np.arange(n + 1) * bw; o.append(boxes([[x, .16, z + fl / 2] for x in X], [.22, 1.5, fl], .015, 'paint', wh * .96)); o.append(boxes([[x, -.50, z + .72] for x in X], [.34, .30, .42], .02, 'paint', wh * .9 * (.30 + .70 * RNG(seed + 61).random((n + 1, 1)) ** .7)))
    if not st.lod and st.k != 'S':                                             # mildew: runs from every ledge and beside every pillar
        q = np.repeat(X, 3); m = len(q); o.append(drip(st, q + (g.random(m) - .5) * .14, z + fl - .02 - g.random(m) * .6, .6 + 2.3 * g.random(m), .07 + .10 * g.random(m), 'paint', .8, seed + 8, soft=.25, dx=dxx).mv(0, -.594, 0))
    return join(o)
def tarp(st, P, tint, seed=0, dust=.5, up=(0, 0, 1.), t=.006):
    """coated cloth from the grid of points P (a, b, 3), seen from both sides: small folds are already in P; here come sun-bleached and dirty zones as soft vertex colour"""
    P = np.asarray(P, float); q = tris(grid(P, 'tentfab', np.stack(np.meshgrid(np.r_[0, np.linalg.norm(np.diff(P[:, 0], axis=0), axis=1).cumsum()], np.r_[0, np.linalg.norm(np.diff(P[0], axis=0), axis=1).cumsum()], indexing='ij'), -1))); q = q if (normals(q) @ np.asarray(up, float)).sum() > 0 else q.flip(); v = q.v; n1, n2 = vnoise(np.c_[v[:, 0] * 1.1, v[:, 1] * .9, v[:, 2] * .9], 1., seed + 3, 3), vnoise(np.c_[v[:, 0] * 5., v[:, 1] * 1.3, v[:, 2] * 1.3], 1., seed + 4, 2); b = np.clip(.5 + n1, 0, 1)[:, None] * st.pick(.30, .10, 0); d = np.clip((.35 + 1.1 * n2 + .7 * n1) * dust * st.pick(.7, 1.25, 0), 0, .85)[:, None]; tint = _t(tint, 1); q = q.cp(c=(tint * (1 - b) + (tint * .55 + .40) * b) * (1 - d) + ar(.27, .235, .18) * st.pick(1, .55, 1) * d); return q + q.cp(v=v - nz(normals(q)) * t).flip().tint(.72)
TARPS = ('#2d62a4', '#2f7d66', '#c0602c', '#3f78b4', '#a83a34', '#4d7f4a')
def _stallfull(st, w, d, seed, sheet, um):
    """close version of `_stall`: table with a cloth skirt and one trade each: bagged snacks, fruit and vegetables, clothes, dry goods; or shut for the day under a tied tarpaulin with crates looking out"""
    g = RNG(seed); H = st.k == 'H'; o = []; al = tc(st, '#8d9496', None, '#5f5f5a'); h = .78; kind = int(g.integers(4)); cl = tc(st, ('#2f6f62', '#8f3636', '#34608c', '#6a4a78', '#a8762c')[int(g.integers(5))], None, '#5a564a'); nt = lambda k, x, y, z, s=.17: note(st, k, s, back=.004).rot('x', -10).rot('z', g.normal() * 7).mv(x, y, z) + rods([(x, y + .012, z - .10)], [(x, y + .012, z + .05)], .003, 4, 'drybamboo')
    o.append(boxes([[0, 0, h - .02]], [[w, d, .04]], .005, 'silverwood')); o.append(rods([(a * (w / 2 - .06), b * (d / 2 - .06), 0) for a in (-1, 1) for b in (-1, 1)], [(a * (w / 2 - .06), b * (d / 2 - .06), h - .03) for a in (-1, 1) for b in (-1, 1)], .02, 6, 'metal', al))
    if sheet:                                                                   # shut: the goods stand in crates under a tarpaulin that is tied down with cord
        from .a_props import crate_
        B_ = []; we = w - .62; nx = max(2, round(we / .62)); rowy = ((-d / 2 + .04, -.03), (.05, d / 2 - .05))
        for r_, (ya, yb) in enumerate(rowy):
            u = np.cumsum(np.r_[0, g.uniform(.8, 1.25, nx)]); u = -w / 2 + .03 + u / u[-1] * we
            for a, b in zip(u[:-1], u[1:]): hh = float(g.choice([.15, .22, .30, .33] if r_ == 0 else [.22, .33, .36, .50])); B_.append((a + .02, b - .02 - .05 * g.random(), ya + .05 * g.random(), yb - .04 * g.random(), hh))
        fill = lambda L_, s_: np.unique(np.round(np.concatenate([np.linspace(a, b, max(2, math.ceil((b - a) / s_) + 1)) for a, b in zip(L_[:-1], L_[1:])]), 4)); B_ = np.array(B_); thin = lambda L_: L_[np.r_[True, np.diff(L_) > .012]]
        xe = -w / 2 + .05 + we; X = fill(thin(np.unique(np.r_[B_[:, 0], B_[:, 0] + .02, B_[:, 1] - .02, B_[:, 1], xe])), .13); Y = fill(thin(np.unique(np.r_[B_[:, 2], B_[:, 2] + .02, B_[:, 3] - .02, B_[:, 3], -d / 2 + .02, d / 2])), .13); X = np.r_[-w / 2 - .05, -w / 2 - .045, -w / 2 - .03, X, xe + .03, xe + .05]; Y = np.r_[-d / 2 - .055, -d / 2 - .05, -d / 2 - .03, Y]; xx, yy = np.meshgrid(X, Y, indexing='ij'); Z = np.full(xx.shape, .012)
        for a, b, ya, yb, hh in B_:                                             # the cloth lies flat on every box, breaks at its edges and falls steeply between boxes of different height
            dx, dy = np.maximum(np.maximum(a - xx, xx - b), 0), np.maximum(np.maximum(ya - yy, yy - yb), 0); r = np.hypot(dx, dy); ed = np.minimum(np.minimum(xx - a, b - xx), np.minimum(yy - ya, yb - yy)); Z = np.maximum(Z, hh - 2.1 * r - .012 * (ed < .006))
        tri_ = lambda q: 2 * np.abs(q % 1 - .5); free = np.clip(1 - np.max([(np.abs(Z - hh) < .02) & (xx > a - .01) & (xx < b + .01) & (yy > ya - .01) & (yy < yb + .01) for a, b, ya, yb, hh in B_], 0) * .85, 0, 1); Z = Z + free * (.020 * tri_(xx * 5.3 + yy * 2.1) + .014 * tri_(yy * 6.1 - xx * 3.3)); kx = np.zeros(len(X)); kx[:3] = (1, .62, .2); kx[-2:] = (.22, .5); ky = np.zeros(len(Y)); ky[:3] = (1, .62, .2); ed = np.maximum(kx[:, None], ky[None]); pl = tri_((xx + yy) * 4.7 + .3 * tri_(xx * 1.9)); Z = Z - ed * (.31 + .05 * tri_(xx * 2.3 + yy * 1.7)); P = np.stack([xx - np.sign(-xx) * 0 + np.where(kx[:, None] > 0, np.sign(xx) * ed * .035 * pl, 0), yy - np.where(ky[None] > 0, ed * .040 * pl, 0), h + .005 + Z], -1)
        o.append(tarp(st, P, tc(st, ('#5b7c98', '#7b8583', '#567064', '#6f7f8a', '#8c8b7d', '#466f98')[seed % 6], None, '#4b4a40'), seed, .85))
        def taut(Q):                                                            # cord: runs straight from ridge to ridge, never into a hollow
            H_ = []
            for q in Q:
                while len(H_) > 1 and np.cross(H_[-1] - H_[-2], q - H_[-2]) >= 0: H_.pop()
                H_.append(q)
            return np.array(H_)
        for y in (-d * .27, d * .22): j = int(np.argmin(np.abs(Y - y))); q = taut(np.c_[P[:, j, 0], P[:, j, 2] + .010]); o.append(tube(np.r_[[(X[0] - .01, Y[j], .34)], np.c_[q[:, 0], np.full(len(q), Y[j]), q[:, 1]], [(X[-1] + .01, Y[j], .40)]], .0045, 5, 'cottoncloth', cap=False).tint((.72, .66, .50)))
        i = int(np.argmin(np.abs(X - (-w / 2 + we * .56)))); q = taut(np.c_[P[i, :, 1], P[i, :, 2] + .012]); o.append(tube(np.r_[[(X[i], Y[0] - .01, .34)], np.c_[np.full(len(q), X[i]), q]], .0045, 5, 'cottoncloth', cap=False).tint((.72, .66, .50)))
        k = np.argsort(B_[:, 4])[:3]; o.append(boxes(np.c_[(B_[k, 0] + B_[k, 1]) / 2, (B_[k, 2] + B_[k, 3]) / 2, h + .042 + B_[k, 4]], [.205, .098, .062], .004, 'firebrick', st.tints(3, .15, .04), rots('z', g.normal(size=3) * 40)))      # bricks against the wind
        o += [crate_(st, .50, .36, .30, tc(st, q, None, '#5c5f58')).rot('z', 90 + r).mv(w / 2 - .24, y, h + z_) for q, r, y, z_ in (('#a8413a', 4, -d / 4, 0), ('#2f6f56', -5, d / 4 - .02, 0), ('#35557a', 7, d / 4 - .03, .305))]
    else:
        o.append(quads([[(-w / 2, -d / 2, h + .004), (w / 2, -d / 2, h + .004), (w / 2, d / 2, h + .004), (-w / 2, d / 2, h + .004)]], 'cottoncloth', None, cl)); full = lambda p: p if not H else p.tint((.45, .42, .36))
        if kind == 0:                                                           # crackling, dried fruit and nuts in tied bags on two steps
            o += [boxes([[0, d * .18, h + .12]], [[w - .1, d * .46, .24]], .006, 'silverwood', tc(st, '#8f8068')), bags(st, w - .16, d * .42, seed, .10).mv(-w / 2 + .08, -d / 2 + .05, h + .02), bags(st, w - .20, d * .42, seed + 1, .12).mv(-w / 2 + .10, d * -.03, h + .25)]; o += [nt(k, x, -d / 2 + .10, h + .20) for k, x in (('p_gift', -w * .28), ('p_all20', w * .22))]
        elif kind == 1:                                                         # crates and baskets of fruit and greens
            m = max(3, int(w / .42)); cs = ('#e0701c', '#c8322a', '#9cba58', '#c9a05a', '#e8a02c', '#5f8a34')
            for i in range(m):
                for j in (0, 1):
                    if H and g.random() < .55: continue
                    o.append(heap(st, w / m - .04, .50, seed + i * 3 + j, 2 if (i + j) % 3 == 0 else 0, cs[(i * 2 + j * 3 + seed) % 6], fine=(i + j) % 2 == 0).rot('x', 8).mv(-w / 2 + (i + .5) * w / m, -d / 2 + .30 + .54 * j, h + .05 + .13 * j))
            if not H: o += [nt(k, x, y, h + .26) for k, x, y in (('p_orange', -w * .30, -.10), ('p_cabbage', w * .05, -.12), ('p_tomato', w * .33, -.10))]
        else:                                                                   # clothes: folded stacks in front, a rail behind; dry goods: cartons and tins
            m = max(3, int(w / .36)); pal = cloths(st, 40, g)
            for i in range(m):
                for j in range(2):
                    k = int(g.integers(3, 8)) if not H else int(g.integers(0, 4)); x, y = -w / 2 + (i + .5) * w / m, -d / 2 + .24 + .42 * j; s = .030 + .006 * g.random(k); z = h + .01 + np.r_[0, s.cumsum()[:-1]] + s / 2 if k else []
                    if k: o.append(boxes(np.c_[x + g.normal(size=k) * .008, y + g.normal(size=k) * .008, z], np.c_[np.full(k, w / m - .05), np.full(k, .34), s * .96], .011, 'cottoncloth', pal[g.integers(0, 40, k)], rots('z', g.normal(size=k) * 2.5)))
            if not H: o += [nt('p_cloth', -w * .2, -d / 2 + .06, h + .16), nt('p_bag', w * .26, -d / 2 + .06, h + .16)]
            from .b_props2 import shirt
            for i in range(int(w / .55)):
                if g.random() < st.pick(.1, .6, 0): continue
                x = -w / 2 + .32 + i * .55; q = shirt(st, i % 3, seed + i, 'cottoncloth', pal[(i * 7) % 40]); lo_, hi_ = q.bb(); q = q.mv(-(lo_[0] + hi_[0]) / 2, -(lo_[1] + hi_[1]) / 2, -hi_[2]); o += [q.rot('z', g.normal() * 9).mv(x, d / 2 - .06, 2.06), rods([(x, d / 2 - .06, 2.03)], [(x, d / 2 - .06, 2.115)], .003, 4, 'steel')]
            o += [rods([(a * (w / 2 - .04), d / 2 - .06, 0) for a in (-1, 1)] + [(-w / 2, d / 2 - .06, 2.115)], [(a * (w / 2 - .04), d / 2 - .06, 2.12) for a in (-1, 1)] + [(w / 2, d / 2 - .06, 2.115)], .014, 7, 'steel')]
    X = np.linspace(-w / 2 - .02, w / 2 + .02, 40); T_ = np.linspace(0, 1, 4); wv = np.sin(X * 27 + 2 * np.sin(X * 3.1 + seed)); P = np.stack([np.c_[X, -d / 2 - .012 - t * (.022 + .020 * wv), h + .012 - t * (.60 + .02 * np.sin(X * 4 + seed))] for t in T_], 1)
    if not sheet or g.random() < .5: q = tris(grid(P, 'cottoncloth')); q = q if normals(q)[:, 1].sum() < 0 else q.flip(); k = np.clip((h - q.v[:, 2]) / .6, 0, 1)[:, None]; o.append(q.cp(c=q.c * cl * (1 - .35 * k * st.pick(1, 1.4, 0))))
    for i in range(3):                                                         # stock below and in front of the table
        x = (i - 1) * w * .30 + g.normal() * .05; c = tc(st, ('#3f6f9a', '#a83a2c', '#2f7a4a', '#d8a640')[int(g.integers(4))], None, '#5a564a'); o.append(heap(st, .46, .32, seed + 50 + i, 2, ('#d9c9a0', '#e0701c', '#7fa53a')[i]).sc(1, 1, 1.5).tint(1.).mv(x, .05, .02) if i == 1 else boxes([[x, .05, .15]], [[.46, .32, .28]], .018, 'plastic', c))
    if um: o.append(_stallumb(st, seed, al, g))
    return join(o)
def _stallumb(st, seed, al, g):
    from .b_props2 import umbrella8
    return umbrella8(st, 1.25, 2.25, ('#c8627e', '#2f62a8', '#b8402f', '#3f8f5a')[seed % 4], 8, .11, seed, ('#e4e0d4', None)[seed % 2], rise=.28, lean=0).rot('x', g.normal() * 3).mv(g.normal() * .2, .1, 0)
def _stall(st, w=2.4, d=1.5, seed=0, sheet=0, roof=True, um=False):
    """street stall: table on trestles heaped with goods, plastic sheet or umbrella over it; x centred, front at -y"""
    if st.k != 'S' and not st.lod: return _stallfull(st, w, d, seed, sheet, um)
    g = RNG(seed); o = []; al = tc(st, '#9aa0a2', None, '#5f5f5a'); cl = tc(st, ['#2f7f6b', '#a23a3a', '#3c6fa0', '#d8d5cb', '#7a5a8a'][int(g.integers(5))], None, '#5a564a'); h = .78
    o.append(boxes([[0, 0, h - .02]], [[w, d, .04]], .005, 'silverwood')); o.append(rods([(a * (w / 2 - .06), b * (d / 2 - .06), 0) for a in (-1, 1) for b in (-1, 1)], [(a * (w / 2 - .06), b * (d / 2 - .06), h - .03) for a in (-1, 1) for b in (-1, 1)], .02, 5, 'metal', al))
    n = max(3, int(w / .25)) if not st.lod else 2; X = np.linspace(-w / 2 - .02, w / 2 + .02, n + 1); P = np.stack([np.c_[X, np.full(n + 1, -d / 2 - .02), np.full(n + 1, h + .01)], np.c_[X, -d / 2 - .06 - .03 * np.sin(np.arange(n + 1) * 2.2), np.full(n + 1, .16) + .05 * g.random(n + 1)]], 1)[:, ::-1]; q = grid(P, 'cloth').tint(cl); o += [q if normals(q)[0, 1] < 0 else q.flip()]
    if sheet: P = np.stack([np.stack([X * 1.0, np.full(n + 1, y), h + .35 * np.sin(np.pi * t) ** .6 + .05 * g.random(n + 1)], 1) for y, t in ((-d / 2, .05), (-d / 4, .4), (0, .5), (d / 4, .6), (d / 2, .95))], 1); q = grid(P, 'plastic').tint(tc(st, '#b9bcbd', None, '#4b4a40')); o.append(q if normals(q)[0, 2] > 0 else q.flip())
    else:
        zs = [(-d / 2 + .03, h + .02), (-d / 2 + .03, h + .12), (d / 2 - .1, h + .48)]; q = quads([[(-w / 2 + .03, *zs[i]), (w / 2 - .03, *zs[i]), (w / 2 - .03, *zs[i + 1]), (-w / 2 + .03, *zs[i + 1])] for i in (0, 1)], 'citygoods', np.array([[(0, 0), (w, 0), (w, .12), (0, .12)], [(0, .12), (w, .12), (w, 1.5), (0, 1.5)]]) + g.random(2) * 2); o.append(q); m = max(1, int(w * 3)) if st.lod < 2 else 0
        for i in range(m): x, t = (g.random() - .5) * (w - .5), g.random(); o.append(heap(st, .38, .34, int(g.integers(1e6))).mv(x, -d / 2 + .25 + t * (d - .5), h + .12 + t * .3)) if g.random() < st.pick(.8, .15, 0) else None
        o.append(boxes([[(g.random() - .5) * (w - .6), (g.random() - .5) * .6, .16] for _ in range(3)], [.42, .34, .30], .015, 'plastic', [tc(st, c, None, '#5a564a') for c in ('#3f6f9a', '#a83a2c', '#d8a640')]))
    if um: c = tc(st, ['#d86a8a', '#2f62a8', '#c8412f', '#3f8f5a'][int(g.integers(4))], None, '#6a5a50'); R = 1.25; n = 8; a = np.arange(n + 1) * 2 * np.pi / n; P = np.stack([np.c_[r * R * np.cos(a), r * R * np.sin(a), np.full(n + 1, 2.45 + .42 * (1 - r ** 2))] for r in (.02, .5, 1.)], 1); q = grid(P, 'cloth'); q = q if normals(q)[0, 2] > 0 else q.flip(); tt = np.array([c if (i % 2 or seed % 3 == 0) else tc(st, '#e9e6dc', None, '#7a766a') for i in range(n)]); q = quads(q.v[q.f], 'cloth', None, np.repeat(tt, len(q.f) // n, 0)) if len(q.f) % n == 0 else q.tint(c); u = q + q.mv(0, 0, -.015).flip().tint(.7) + rods([(0, 0, .8)], [(0, 0, 2.9)], .02, 6, 'metal', al); o.append(u.rot('x', g.normal() * 5).mv(g.normal() * .3, .2, -.1))
    return join(o)
def _torn(st, q, w, d, z0, seed=0):
    """old sheet: dirt that has run down the folds, torn holes, and long pieces that have come loose and hang from the front pole"""
    g = RNG(seed + 700); c = q.v[q.f].mean(1); k = vnoise(np.c_[c[:, 0] * 1.1, c[:, 1] * .8, c[:, 2] * 0], 1., seed + 5, 2); front = c[:, 1] < -d + .02; q = q.cp(f=q.f[(k < np.quantile(k, .84)) | front], uv=q.uv[(k < np.quantile(k, .84)) | front], m=q.m[(k < np.quantile(k, .84)) | front])
    v = q.v; s = .55 + .45 * vnoise(np.c_[v[:, 0] * 3.2, v[:, 1] * .5, 0 * v[:, 0]], 1., seed + 6, 2) + .25 * vnoise(np.c_[v[:, 0] * .7, v[:, 1] * .9, 0 * v[:, 0]], 1., seed + 7, 2); q = q.cp(c=q.c * np.clip(s, .28, 1.15)[:, None] * ar(1.02, 1., .90)); o = [q]; n = max(2, int(w / 2.2)) if st.lod < 2 else 0
    for i in range(n):
        x = w * (i + .2 + .6 * g.random()) / n; b, h = .35 + .8 * g.random(), .8 + .9 * g.random(); X = np.linspace(0, b, 5); T_ = np.linspace(0, 1, 7); P = np.stack([np.stack([x + X * (1 - .35 * t) + .10 * np.sin(t * 5 + i), np.full(5, -d - .05) + .07 * np.sin(X * 9 + t * 4), z0 - h * t * (.80 + .20 * np.sin(X * 7 + i))], 1) for t in T_], 1); e = grid(P, 'plastic').tint(hexc('#4a483e') * (.6 + .3 * g.random())); e = tris(e if normals(e)[:, 1].sum() < 0 else e.flip()); o += [e, e.mv(0, .008, 0).flip().tint(.7)]
    return join(o)
def _tarproof(st, w, d, z0, z1, seed, tint, pal=TARPS):
    """close version: coloured tarpaulins, one to each pair of posts, that sag between their cords, wrinkle towards the knots and carry a line of dirt where the rain stands; short hem in front"""
    g = RNG(seed); H = st.k == 'H'; per = max(1, round(w / 2.6)); o = []; b = w / per; pc = tc(st, '#9a9c98', None, '#5f5a50')
    for i in range(per):
        cc = tc(st, pal[(seed + i * (1 + seed % 2)) % 6], None, ('#4a4d44', '#3c4648', '#54483a')[(seed + i) % 3]) if tint is None else tint; n, m = 15, 9; u, t = np.meshgrid(np.linspace(0, 1, n + 1), np.linspace(0, 1, m + 1), indexing='ij'); s = np.sin(np.pi * u); wr = sum(.016 * np.sin(np.arctan2((u - a) * b, (1.02 - t) * d + .02) * 19 + seed) * np.exp(-np.hypot((u - a) * b, (1 - t) * d) / .7) for a in (0, 1)); Z = z1 + (z0 - z1) * t - (.20 + .10 * g.random()) * s * np.sin(np.pi * np.clip(t * .85, 0, 1)) + wr + .035 * vnoise(np.stack([u * b * 1.6, t * d * 1.6, 0 * u + i], -1).reshape(-1, 3), 1., seed + i, 3).reshape(u.shape) * s; x = i * b + .03 + u * (b - .06); P = np.stack([x, -d * t + .05 * s * t, Z], -1); hm = np.linspace(0, 1, 5)[1:]; E = P[:, -1:] + np.stack([0 * u[:, :1] * hm, -.012 - .016 * hm * np.sin(x[:, :1] * 21 + seed), -(.17 + .05 * np.sin(x[:, :1] * 3 + seed)) * hm], -1); q = tarp(st, np.concatenate([P, E], 1), cc, seed + i * 5, .6)
        o.append(q); o += [tube(ar((i * b + a * b, -d + .05, z0 + .06), (i * b + abs(a - .012) * b, -d + .015, z0 + .02)), .005, 4, 'cottoncloth').tint((.8, .75, .6)) for a in (0, 1)]
        if H and g.random() < .7:                                              # a strip has torn off and hangs down in folds, frayed at its end
            wd, L = .30 + .35 * g.random(), .7 + .7 * g.random(); x0_ = i * b + .2 + g.random() * (b - wd - .4); u, t = np.meshgrid(np.linspace(0, 1, 9), np.linspace(0, 1, 15), indexing='ij'); fr = 1 - .22 * np.abs(np.sin(u * 7 + seed + i)) - .10 * g.random((9, 1)); x = x0_ + wd * (.5 + (u - .5) * (1 - .45 * t)) + .08 * np.sin(t * 3 + i); y = -d - .02 + .045 * np.sin(u * 9 + t * 2 + seed) * (.3 + t); o.append(tarp(st, np.stack([x, y, z0 - .02 - L * t * fr], -1), cc * .8, seed + 9 + i, .9, (0, -1., 0)))
    xs = np.linspace(0, w, per + 1); o.append(rods(np.c_[xs, np.full(per + 1, -d + .05), np.zeros(per + 1)], np.c_[xs, np.full(per + 1, -d + .05), np.full(per + 1, z0 + .07)], .020, 8, 'metal', pc)); o.append(tube(np.c_[np.linspace(0, w, 24), np.full(24, -d + .05), z0 + .05 - .03 * np.abs(np.sin(np.linspace(0, per * np.pi, 24)))], .006, 5, 'cottoncloth').tint((.75, .70, .55))); return join(o)
def _sheetroof(st, w, d, z0, z1, seed=0, tint=None, pal=TARPS):
    """sagging plastic sheet on ropes: x 0..w, from the wall (y 0, z1) out to y = -d, z0"""
    if st.k != 'S' and not st.lod: return _tarproof(st, w, d, z0, z1, seed, tint, pal)
    g = RNG(seed); n = max(4, int(w / .45)) if not st.lod else 4; m = 6 if not st.lod else 2; X = np.linspace(0, w, n + 1); t = np.linspace(0, 1, m + 1); per = max(1, round(w / 2.6)); s = np.abs(np.sin(X / w * np.pi * per)); Z = z1 + (z0 - z1) * t[None] - .30 * s[:, None] * np.sin(t * np.pi * .8)[None] + .05 * g.normal(size=(n + 1, m + 1)); P = np.stack([np.broadcast_to(X[:, None], Z.shape), np.broadcast_to(-d * t[None], Z.shape) + .05 * g.normal(size=Z.shape), Z], -1); E_ = P[:, -1:] + np.stack([0 * X, -.02 + 0 * X, -.28 - .22 * g.random(n + 1)], 1)[:, None]; P = np.concatenate([P, E_], 1); q = grid(P, 'plastic').tint(tc(st, '#c4c7c6', None, '#4a483e') if tint is None else tint); q = q if normals(q)[:, 2].sum() > 0 else q.flip(); xs = np.linspace(0, w, per + 1); q = tris(_torn(st, q, w, d, z0, seed) if st.k == 'H' else q); return q + q.mv(0, .01, -.015).flip().tint(.75) + rods(np.c_[xs, np.full(per + 1, -d + .05), np.zeros(per + 1)], np.c_[xs, np.full(per + 1, -d + .05), np.full(per + 1, z0 + .05)], .022, 6, 'metal', (.6, .6, .58))
def goldsign(st, w, h, words, seed=0, tint='#8c1f3c', gc='#e8b83c'):
    """gold shop board: ribbed maroon sheet, gold raised letters; words = [(key, height, z)] from the middle"""
    t = tc(st, tint, None, '#5a3036'); gd = tw(st, gc, None, '#8a713c'); n = int(h / .10) if not st.lod else 1; o = [boxes([[0, -.05, 0]], [[w, .10, h]], .01, 'metal', t * .8)]
    if n > 1: Z = np.linspace(-h / 2 + .05, h / 2 - .05, n); o.append(bars([(-w / 2 + .03, z - .032, w / 2 - .03, z + .032) for z in Z], -.125, .03, .008, 'metal', t))
    o += [text(st, k, hh, .06, 'metal', gd if i % 2 == 0 else tc(st, '#e9e4d2', None, '#8a8578'), w=w * .88).mv(0, -.135, z) for i, (k, hh, z) in enumerate(words)]; o.append(bars([(-w / 2, -h / 2, w / 2, -h / 2 + .05), (-w / 2, h / 2 - .05, w / 2, h / 2), (-w / 2, -h / 2, -w / 2 + .05, h / 2), (w / 2 - .05, -h / 2, w / 2, h / 2)], -.15, .06, .005, 'metal', gd * .9)); return join(o)
def cablecoil(st, R=.19, n=5, seed=0, r=.010):
    """spare cable rolled up by hand: n loose round loops that sag a little, tied in three places, hanging from its top at the origin, flat side to -y"""
    g = RNG(seed); o = []; m = L3_(st, 26, 14, 8)
    for j in range(n): a = np.arange(m) / m * 2 * np.pi; e, s = 1 + .05 * g.normal(), 1 + .07 * g.normal(); P = np.c_[R * e * np.sin(a) + .012 * g.normal(), -.05 * (j / n - .5) - .012 * np.sin(2 * a + j) - .008 * np.sin(a * 3 + g.random() * 6), -R * s * (1 - np.cos(a)) * 1.06 - .006 * g.random()]; o.append(sweep(P, circ(r, L3_(st, 5, 4, 3)), 'rubber', up=(0, 1, 0), closed=True))
    for a in (35, 160, 285): q = math.radians(a); c = ar(R * math.sin(q), 0, -R * (1 - math.cos(q)) * 1.06); o.append(boxes([c], [[.055, .085, .018]], .006, 'plastic', (1.6, 1.6, 1.6)).mv(*-c).rot('y', a).mv(*c)) if st.lod < 2 else None
    o.append(rods([(0, .07, .03)], [(0, -.02, -.005)], .006, 5, 'steel')); return join(o)
def cablebundle(st, L, n=9, sag=.4, seed=0, span=4.2, r=.013):
    """thick bundle of black cables along a front, x 0..L, hung on hooks every few metres; some hang lower, spare lengths are rolled up"""
    g = RNG(seed); m = max(1, round(L / span)); k = L3_(st, 7, 4, 2); X = np.linspace(0, L, m * k + 1); t = (np.arange(m * k + 1) % k) / k; o = []; n = L3_(st, n, 4, 1); bk = (.045, .045, .05); sag = sag * (1, 1, .4)[st.lod]
    for i in range(n):
        d = np.repeat(sag * (.35 + .65 * g.random(m + 1)) * (1 + (g.random() < .15) * 1.2), k)[:m * k + 1]; a = g.random() * 6.28; q = .035 + .05 * g.random(); P = np.c_[X, np.full(len(X), math.cos(a) * q) + .03 * np.sin(X * 1.3 + a), math.sin(a) * q - 4 * d * t * (1 - t)]; o.append(rods(P[:-1], P[1:], r * (.6 + 1.0 * g.random()) * (1, 1.6, 2.2)[st.lod], L3_(st, 4, 4, 3), 'rubber', bk, False))
    if st.lod < 2:
        H = np.arange(m + 1) * L / m; o.append(boxes([[x, .25, .02] for x in H], [[.05, .62, .05]], 0, 'metal', (.35, .33, .30)))
        for x in H[1:-1]:
            if g.random() < .25: o.append(cablecoil(st, .17 + .05 * g.random(), 6, int(g.integers(99))).tint(bk).mv(x, -.07, -.02))
            elif g.random() < .35: o.append(boxes([[x + .4, -.10, -.12]], [[.30, .14, .22]], .02, 'plastic', (.12, .12, .13)))
    return join(o)
def signtower(st, n=5, s=1.5, seed=0):
    """steel lattice with n square light boxes one over the other, standing out from the wall; foot at z = 0"""
    o = []; h = n * (s + .15) + 2.0; ir = tc(st, '#a8a59c', None, '#6a5444'); A_, B_ = [], []
    for y in (-.35, .35):
        for x in (-.28, .28): A_.append((x, y, 0)); B_.append((x, y, h))
    m = int(h / .6)
    for i in range(m): z, z2 = i * h / m, (i + 1) * h / m; e = 1 if i % 2 else -1; A_ += [(-.28 * e, -.35, z), (-.28 * e, .35, z), (.28, -.35 * e, z), (-.28, -.35 * e, z)]; B_ += [(.28 * e, -.35, z2), (.28 * e, .35, z2), (.28, .35 * e, z2), (-.28, .35 * e, z2)]
    o.append(beams(A_, B_, .045, .045, 0, 'metal', ir)); t = tc(st, '#94203a', None, '#5a3036'); keys = ('hangthong', 'thongdee', 'buysell', 'cmai', 'luang')
    for i in range(n): z = h - 1.0 - (i + .5) * (s + .15); wd = s if i else s * 1.5; o += [boxes([[-.28 - .10 - wd / 2 + .28 * 0, 0, z]], [[wd, .42, s]], .02, 'metal', t), boxes([[-.38 - wd / 2, 0, z]], [[wd + .06, .30, s + .06]], .02, 'metal', tc(st, '#d8d2c2', None, '#7d7568'))]; k = ('w1', 'w2', 'w3', 'w4', 'w5')[i % 5]; q = text(st, k, s * .46, .05, 'metal', tc(st, '#f2d27a', None, '#8a713c'), w=wd - .22); o += [q.mv(-.38 - wd / 2, -.21, z - .24), q.rot('z', 180).mv(-.38 - wd / 2, .21, z - .24)]
    return join(o)
def _penthouse(st, w, d, h, seed=0):
    g = RNG(seed); c = tc(st, '#d9d6cc', None, '#7d7a70'); k = max(2, int(w / 1.4)); H = [(.15 + i * (w - .3) / k + .05, .9, .15 + (i + 1) * (w - .3) / k - .05, h - .25) for i in range(k)]; o = [_box(st, 0, 0, w, d, 0, h, c, {0: H}, seed=seed, cap=0, nx=2, tz=(.6,), kind='home', dirt=1.5)]; q = corr(st, w + .8, d + 1.2, seed=seed, tint=tc(st, ['#7d4a42', '#8a8d8a', '#4f5a52'][seed % 3], None, '#5a4238')).rot('x', -6).mv(w / 2, d / 2 - .1, h + .16); return join(o) + q
def _roofhut(st, w, d, h, kind, seed=0):
    """room that somebody has built on the parapet: x 0..w, front at y = 0, z 0..h. glass: a long row of steel windows under a dark sheet roof; cage: grille on all sides with washing and pots; tin: walls and roof of old corrugated sheets"""
    g = RNG(seed + 500); o = []; H_ = st.k == 'H'; ir = tc(st, '#77756d', None, '#5a4a3c'); rust = tc(st, ('#7a5a48', '#6b5c50', '#5a5f5c')[seed % 3], None, '#54402f'); rf = lambda q, t: corr(st, w + .9, d + 1.0, pitch=.19, amp=.022, seed=seed, tint=t).rot('x', 7).mv(w / 2, -.62, h - .02)
    if kind == 'glass':
        k = max(3, round(w / 1.25)); X = np.linspace(.08, w - .08, k + 1); wc = tc(st, '#c9c5b8', None, '#77746a'); lo = [(X[i] + .03, .62, X[i + 1] - .03, 1.62) for i in range(k)]; up = [(X[i] + .03, 1.68, X[i + 1] - .03, h - .12) for i in range(k)]; o += [wall(st, w, h, lo + up, 'paint', .10, wc, seg=.9, dirt=1.6, seed=seed), wins(st, lo, .06, 2, (), .035, .035, seed=seed, kind='home', tint=tc(st, '#dadbd6', None, '#77746a'), broken=st.pick(0, .3, 0), gl=.75, open_=.2), wins(st, up, .06, 1, (), .035, .035, seed=seed + 1, kind='empty', tint=tc(st, '#dadbd6', None, '#77746a'), broken=st.pick(0, .3, 0), gl=.8)]; o += [edge(wall(st, d, h, (), 'paint', .1, wc, seg=1.2, dirt=1.8, seed=seed + q), a, b) for q, (a, b) in enumerate((((w, 0), (w, d)), ((w, d), (0, d)), ((0, d), (0, 0))))]; o.append(rf(0, tc(st, '#4a4644', None, '#40352c'))); o.append(boxes([[w / 2, -.60, h - .06]], [[w + .9, .04, .20]], 0, 'metal', tc(st, '#3f3b38', None, '#3a3028')))
        if st.lod < 2 and seed % 2: o.append(lozenge(st, .1, .60, w - .1, 1.02, -.05, tc(st, '#3f5f7a', None, '#4a4a44'), .20, list(X[1:-1])))
    elif kind == 'cage':
        yc = tc(st, '#c9a63a', None, '#5a4a30'); zt_ = h - .08
        for a, b, L_ in (((0, 0), (w, 0), w), ((w, 0), (w, d), d), ((0, d), (0, 0), d)): o.append(edge((lozenge(st, 0, .05, L_, zt_ - .75, 0, yc, .23, [L_ * q for q in (.25, .5, .75)]) + rods([(q, 0, zt_ - .70) for q in np.arange(.06, L_, .11 * (1 + st.lod))], [(q, 0, zt_) for q in np.arange(.06, L_, .11 * (1 + st.lod))], .008, 4, 'metal', yc, False) + bars([(0, zt_ - .04, L_, zt_ + .02)], -.02, .04, 0, 'metal', yc)) if st.lod < 2 else bars([(0, zt_ - .1, L_, zt_), (0, 0, L_, .1), (0, 1.2, L_, 1.3)], 0, .04, 0, 'metal', yc), a, b))
        o.append(quads(rq([(0, 0, w, h - .1)], d), 'paint', None, tc(st, '#8f8b80', None, '#55524a'))); o.append(rf(0, rust)); o += [clothline(st, w - .8, .8, seed).mv(.4, .7, h - .35), boxes(np.c_[.4 + g.random(5) * (w - .8), .35 + .5 * g.random(5), np.full(5, .28)], np.c_[.3 + .3 * g.random(5), np.full(5, .32), .3 + .4 * g.random(5)], .015, 'plastic', [tc(st, q, None, '#5a564a') for q in ('#5d7f9a', '#a35a40', '#8c8f8a', '#4f7a5a', '#b09a6a')])] if st.lod < 2 else []
    else:
        wt = [tc(st, q, None, '#6a5444') for q in ('#9a9c98', '#8a9a94', '#a08a74')]; dw = .85; xw = w * .55; seg_ = [(0, w * .30), (w * .30 + dw, xw + .2), (xw + 1.3, w)]
        sheet = lambda a, b, z0, z1, t, s: corr(st, b - a, z1 - z0, pitch=.17, amp=.018, seed=s, tint=t).rot('x', 90).mv((a + b) / 2, 0, z0)
        for i, (a, b) in enumerate(seg_): o.append(sheet(a, b, 0, h - .05, wt[(i + seed) % 3], seed + i)) if b - a > .3 else None
        o.append(sheet(w * .30, w * .30 + dw, 1.95, h - .05, wt[1], seed + 5)); o.append(boxes([[w * .30 + dw / 2, .06, .97]], [[dw - .05, .04, 1.94]], .005, 'metal', tc(st, '#4f6a7a', None, '#4a4a40'))); a = xw + .2; o += [sheet(a, a + 1.1, 0, .85, wt[2], seed + 6), sheet(a, a + 1.1, 1.75, h - .05, wt[0], seed + 7), wins(st, [(a, .85, a + 1.1, 1.75)], .03, 2, (), .04, .04, seed=seed, kind='home', tint=ir, gl=.5)]
        o += [edge(corr(st, d, h - .05, pitch=.17, amp=.018, seed=seed + 8 + i, tint=wt[i]).rot('x', 90).mv(d / 2, 0, 0), a, b) for i, (a, b) in enumerate((((w, 0), (w, d)), ((0, d), (0, 0))))]; o.append(rf(0, tc(st, '#8f7462', None, '#54402f'))); o += [boxes([[w * q, .9 + q, h + .30] for q in (.2, .5, .8)], [.38, .19, .19], .01, 'concrete', (.55, .54, .50), rots('z', [12, -30, 60]))] if st.lod < 2 else []      # blocks that hold the sheets down
    return join(o)
@asset('WarorotMarket', 'Kad Luang', 'กาดหลวง ตลาดวโรรส')
def warorot_(st):
    """Kad Luang, the big market hall behind its white front of the seventies"""
    g = RNG(41); o = []; W, D = 50.0, 36.0; fl, zs, nf = 3.3, 5.1, 4; zt = zs + nf * fl; x0, y0 = -W / 2, -D / 2 + 1.0; x1, y1 = W / 2, D / 2; P = rectp(x0, y0, x1, y1); wh = tc(st, '#eceae2', None, '#8f8c81'); al = tc(st, '#9aa0a2', None, '#5f5f5a')
    for i, (L, n) in enumerate(((W, 12), (D - 1, 8), (W, 12), (D - 1, 8))): o.append(edge(join([_wstorey(st, L, n, zs + f * fl, 100 * i + 17 * f, keep=() if i else [(33.6, 37.0)] + ([(1.1, 8.5), (8.7, 12.1), (13.7, 21.8), (30.8, 34.0), (36.0, 41.6), (43.8, 47.4)] if f == 0 else [])) for f in range(nf)]), P[i], P[(i + 1) % 4]))
    p_ = ring(st, off(P, .42), [(-.35, zt), (0, zt), (0, zt + .9), (-.22, zt + .9), (-.22, zt + .1)], 'mouldwall', .02, 0, .5, wh * 1.10, 0, 0, 22.972 - zt - 1.25); o.append(mould(st, p_, zt, zt + .9, .9, 5, (.12, .12, .11), .38) if not st.lod else p_); o.append(slab(P, zt + .1, 'concrete', (.60, .58, .54)))
    # ---- hall roof that rises in the middle, sheets on concrete frames with a row of windows
    hz = zt + 2.6; o.append(ring(st, rectp(-17, -9, 17, 12), [(0, zt), (0, hz)], 'paint', .02, 0, 4., wh * .9, 1.5)); H = [(.6 + 2.2 * i, .9, 2.4 + 2.2 * i, 2.2) for i in range(15)]; o.append(edge(wins(st, H, -.02, 3, (.5,), .05, .05, seed=4, kind='empty', tint=al), (-17, -9.02), (17, -9.02), zt))
    for s in (-1, 1): q = corr(st, 34.8, 11.42, pitch=.24, amp=.03, seed=5 + s, m='concrete', tint=tw(st, '#b3aea4', None, '#77746a')).rot('x', 14.4).mv(0, -11.0, hz - .04); o.append((q if s < 0 else q.rot('z', 180)).mv(0, 1.5, 0))      # from the eaves up to the ridge
    o.append(prism([(-10.7, 0), (10.7, 0), (0, 2.75)], .2, 0, 'paint').tint(wh * .85).rot('z', 90).mv(-17, 1.5, hz - .05)); o.append(prism([(-10.7, 0), (10.7, 0), (0, 2.75)], .2, 0, 'paint').tint(wh * .85).rot('z', 90).mv(17, 1.5, hz - .05))
    # ---- roof life
    yl = tc(st, '#c9a63a', None, '#5a4a30'); yf = y0 - .30
    for x, w, d, h, k in ((-24.6, 8.2, 4.4, 2.75, 'glass'), (-8.0, 4.4, 3.4, 2.55, 'cage'), (2.0, 5.0, 3.6, 2.60, 'tin'), (16.4, 7.0, 4.2, 2.70, 'glass'), (-15.0, 3.2, 3.0, 2.35, 'tin')): o.append(_roofhut(st, w, d, h, k, int(x * 3) % 89).mv(x, yf + (.0 if k != 'tin' else .35), zt + .55))
    for x, w, c in ((-11.6, 3.4, al), (9.4, 5.2, yl)): n = int(w / .22); X = np.linspace(x, x + w, n); o += [rods(np.c_[X, np.full(n, y0 + .2), np.full(n, zt + .9)], np.c_[X, np.full(n, y0 + .2), np.full(n, zt + 2.9)], .012, 4, 'metal', c, False), bars([(x, zt + z, x + w, zt + z + .04) for z in (.95, 1.6, 2.25, 2.88)], y0 + .18, .03, 0, 'metal', c), beams([(x, y0 + .2, zt + 2.9), (x + w, y0 + .2, zt + 2.9)], [(x, y0 + 3.0, zt + 2.9), (x + w, y0 + 3.0, zt + 2.9)], .05, .05, 0, 'metal', c)] if st.lod < 2 else []
    for x, y, n in ((-11.0, y0 + 1.5, 2), (.6, y0 + 1.3, 1), (7.6, y0 + 1.4, 2), (14.6, y0 + 1.6, 1)):      # steel water tanks on frames of angle iron, so that the pressure reaches the taps below
        q = 1.7 * n; hb = 1.35; o += [tank(st, .72, 1.75).mv(x + 1.7 * j, y, zt + .1 + hb + .08) for j in range(n)] + [boxes([[x + q / 2 - .85, y, zt + .1 + hb]], [[q - .1, 1.5, .08]], 0, 'metal', al * .7)] + ([beams([(x - .75 + a * (q - .2), y + b, zt + .1) for a in (0, 1) for b in (-.65, .65)], [(x - .75 + a * (q - .2), y + b, zt + .1 + hb) for a in (0, 1) for b in (-.65, .65)], .06, .06, 0, 'metal', al * .6), rods([(x + .74, y - .3, zt + .3)], [(x + .74, y - .3, zt + 1.9)], .025, 6, 'plastic', (.45, .52, .58))] if st.lod < 2 else [])
    o += [tank(st, .7, 1.7).mv(x, y, zt + .1) for x, y in ((21, 10), (-21, 9))] + [antenna(st, 2.9 + .5 * (i % 2), i).mv(x, y0 + y, zt + z) for i, (x, y, z) in enumerate(((-23.6, .5, 2.95), (-17.8, .9, 2.9), (-12.4, .3, .9), (-4.2, .4, .9), (3.2, 1., 2.8), (12.6, .4, .9), (19.6, .7, 2.9), (23.8, .3, .9)))]
    if st.lod < 2: o += [lathe([(.002, 0), (.18, .02), (.33, .07), (.42, .13), (.43, .13)], (18, 9)[st.lod], 'metal', cap=False).tint(tc(st, '#8d8f8e', None, '#5f5a50')).rot('x', 58).rot('z', a).mv(x, y0 + .35, zt + 1.45) + rods([(x, y0 + .4, zt + .8)], [(x, y0 + .4, zt + 1.45)], .02, 5, 'steel') for x, a in ((-13.2, 24), (8.4, 31), (22.9, 18))]
    # ---- ground floor: shops, columns, signs, entrance
    n = 12; bw = W / n; ent = (5, 6); gs = [('hangthong', .62, .28), ('buysell', .30, -.55)]; tl = tc(st, '#6f4a44', None, '#4a3a36')
    for i in range(n + 1): o.append(boxes([[x0 + i * bw, y0 + .0, zs / 2]], [[.46, .8, zs]], .02, 'citytile', (tl if i in (5, 7) else wh) * (.9 + .1 * g.random()))) if i != 6 else None
    o.append(bars([(x0, 4.45, x1, zs)], y0 - .42, 1.3, .02, 'paint', wh * .8)); o.append(Part())
    for i in range(n):
        if i in ent: continue
        xa = x0 + i * bw + .24; k = g.random(); o.append((shop(st, bw - .48, 3.7, 3.2, 60 + i, True) if k < st.pick(.72, .12, 0) else at(roller(st, bw - .48, 3.7, (0, .35)[g.random() < .3], seed=60 + i), 0, 0)).mv(xa, y0 + .3, .02))
    xm = 0.; hw = bw                                                           # entrance passage two bays wide
    pas = [quads([[(xm - hw, y0 - .2, .10), (xm + hw, y0 - .2, .10), (xm + hw, y0 + 12, .10), (xm - hw, y0 + 12, .10)]], 'citytile', np.array([[(0, 0), (2 * hw, 0), (2 * hw, 12), (0, 12)]]) * .8, tc(st, '#a8604a', None, '#5d4238')), boxes([[xm, y0 - .35, .05]], [[2 * hw + 1, .5, .10]], .01, 'concrete'), quads([[(xm - hw, y0 + 12, 4.3), (xm + hw, y0 + 12, 4.3), (xm + hw, y0, 4.3), (xm - hw, y0, 4.3)]], 'paint', None, (.62, .60, .56))]
    for s in (-1, 1):
        a, b = ((xm - hw + .25, y0 + 12), (xm - hw + .25, y0 + .4)) if s < 0 else ((xm + hw - .25, y0 + .4), (xm + hw - .25, y0 + 12)); a, b = (a, b); c = tc(st, '#a3202c' if s < 0 else '#2c3238', None, '#4a3434'); q = [quads(rq([(0, .1, 11.6, 4.3)], .9), 'plaster', None, (.10, .10, .10))]
        for j in range(3): u = .2 + j * 3.8; q += [quads(rq([(u, .95, u + 3.4, 2.7)], .55), 'citygoods', cuv([(0, 0, 1.7, .8)]), st.pick(ar(1.0, .82, .45), ar(.4, .36, .3), 1)), boxes([[u + 1.7, .28, .52]], [[3.4, .55, .84]], .02, 'citytile', c), boxes([[u + 1.7, .15, 3.45]], [[3.5, .3, 1.0]], .02, 'metal', c * .9), text(st, ('hangthong', 'thongdee', 'luang')[j], .40, .05, 'metal', tc(st, '#e8b83c', None, '#8a713c')).mv(u + 1.7, 0, 3.32), boxes([[u - .1, .1, 2.15]], [[.18, .4, 4.2]], .01, 'metal', c), quads([[(u + .2, .05, 2.90), (u + .2, .16, 2.90), (u + 3.2, .16, 2.90), (u + 3.2, .05, 2.90)]], glows(st) if st.k == 'N' or j == 1 and s > 0 else 'plastic')]
        pas.append(edge(join(q), a, b))
    pas += [fluor(st, 1.3, st.k == 'N').mv(xm + (j % 2 - .5) * 2.2, y0 + 1.5 + 1.5 * j, 3.9) for j in range(7)] + [quads(rq([(xm - hw, .1, xm + hw, 4.3)], y0 + 11.9), 'citygoods', cuv([(0, 0, 2.4, 1.5)]), np.full(3, st.pick(.8, .4, 1))), quads(rq([(xm - 2.6, .1, xm + 2.6, 3.2)], y0 + 11.7), 'cityroom', cuv([T.cell(5)]), st.pick((1.0, .98, .9), (.4, .4, .4), 1))]
    o += pas; yel = tc(st, '#e3b41e', None, '#8a753a'); nv = tc(st, '#1b2f7a', None, '#2a3044'); o.append(boxes([[xm - 2.35, y0 - .55, 4.75], [xm + 2.35, y0 - .55, 4.75]], [[4.6, .22, 1.15]] * 2, .02, 'cityenamel', yel)); o += [text(st, 'warorot', .60, .03, 'cityenamel', nv, w=4.1).mv(xm - 2.35, y0 - .66, 4.50), text(st, 'waroros', .42, .03, 'cityenamel', nv, w=4.1).mv(xm + 2.35, y0 - .66, 4.55), bars([(xm - 4.65, 4.17, xm + 4.65, 4.21), (xm - 4.65, 5.29, xm + 4.65, 5.33)], y0 - .69, .05, 0, 'metal', (.85, .85, .82))]
    # big boards over the shops, tower of light boxes, awnings, cables
    ys = y0 - .62; o += [goldsign(st, 7.4, 2.5, [('hangthong', .74, .45), ('buysell', .46, -.35), ('cmai', .36, -.95)]).mv(-20.2, ys, 6.0), goldsign(st, 4.6, 2.1, [('thongdee', .46, .35), ('buysell', .30, -.35)], tint='#a03a52', gc='#d9b64a').mv(-9.0, ys, 6.1), goldsign(st, 5.6, 1.9, [('hangthong', .62, .15), ('buysell', .32, -.65)], tint='#a83a2a', gc='#ece6d6').mv(13.8, ys, 5.9), boxes([[7.4, ys - .02, 6.3]], [[3.2, .10, 1.7]], .01, 'cityenamel', yel), text(st, 'welcome', .30, .03, 'cityenamel', nv, w=2.3).mv(7.4, ys - .08, 6.55), text(st, 'warorot', .46, .03, 'cityenamel', nv, w=2.8).mv(7.4, ys - .08, 5.80), signtower(st, 5, 1.45).mv(11.4, y0 - 1.0, 7.2), beams([(11.12, y0 - .7, z) for z in (8, 10.5, 13, 15.5)], [(11.12, y0 + .1, z) for z in (8, 10.5, 13, 15.5)], .07, .07, 0, 'metal', al)]; o += [sign(st, i, 3.4, .85, .12, lamp=st.k == 'N').mv(x, ys, z) for x, z, i in ((-14.6, 5.35, 4), (20.6, 5.35, 16), (-4.9, 5.92, 18))]
    for i in range(n):
        if i in ent: continue
        o.append(awning(st, bw - .1, 1.9, .55, tc(st, ['#8f2f2a', '#c9c8c0', '#3f6f5a'][int(g.integers(3))], None, '#5a504a'), 'metal' if i % 3 else 'cloth', 1 if i % 2 else 0, i).tint(st.pick(1., .42 + .16 * g.random() if st.k == 'H' else 1., 1.)).mv(x0 + i * bw + .05, y0 - .40, 4.2))
    o += [cablebundle(st, W - .3, 12, .42, 3).mv(x0 + .15, y0 - .92, 5.05), cablebundle(st, W - .3, 9, .55, 4).mv(x0 + .15, y0 - .98, 7.35), cablebundle(st, W - .3, 7, .35, 5).mv(x0 + .15, y0 - .80, 8.35)]; o.append(cable(st, W, 4.35, 3, 7, .30, 0).mv(x0, y0 - .95, 0)); o.append(cable(st, W, 7.6, 8, 5, .5, 0).mv(x0, y0 - 1.0, 0)); o.append(cable(st, W, 4.0, 13, 5, .45, 0).mv(x0, y0 - 2.2, 0)); [o.append(meter(st, 0, 0, 2).mv(x0 + i * bw + .0, y0 - .5, 2.1)) for i in (2, 9)]
    # stalls on the pavement
    for x, w, k in ((-24.4, 8.8, 0), (-15.0, 9.6, 1), (5.2, 8.6, 0), (14.4, 10.0, 1)):
        o.append(_sheetroof(st, w, 2.0, 2.45, 3.05, int(x * 3) % 97, None, ('#a7a8a2', '#3a679c', '#b4b2a7', '#9b9f9d', '#4c7d6c', '#aaa89c')).mv(x, y0 - .7, 0)); m = int(w / 2.6)
        for j in range(m): c = x + (j + .5) * w / m; cl = g.random() < st.pick(.16, .8, 0); o.append(_stall(st, w / m - .25, 1.3, int(300 + x + j * 7), cl).mv(c, y0 - 1.75, 0)); o.append(fluor(st, 1.2, g.random() < st.pick(.8, .06, 0)).mv(c, y0 - 1.6, 2.35))
    for x, s in ((-4.8, 3), (4.5, 4)): o.append(_stall(st, 1.9, 1.1, s, 0, um=True).mv(x, y0 - 1.6, 0))
    if st.k == 'N' and st.lod < 2:                                              # cloth tied to a rail in front of the table that is not open yet
        X = np.linspace(-14.8, -12.2, 60); t = np.linspace(0, 1, 8); wv = np.sin(X * 24 + 2 * np.sin(X * 3)); P_ = np.stack([np.stack([X, y0 - 2.62 + .03 * wv * (.3 + a), 1.17 - a * (.86 + .03 * np.sin(X * 5)) - .03 * np.abs(np.sin(X * 7)) * (1 - a)], 1) for a in t], 1); o += [tarp(st, P_, tc(st, '#3f78b4'), 41, .7, (0, -1., 0)), rods([(-14.9, y0 - 2.6, 1.18)] + [(x, y0 - 2.6, 0) for x in (-14.85, -12.15)], [(-12.1, y0 - 2.6, 1.18)] + [(x, y0 - 2.6, 1.18) for x in (-14.85, -12.15)], .02, 8, 'metal', al)]
    p = join(o)
    if st.k == 'H': m = 90; p = p + join([vines(st, 16, 13, 7, 5, dens=.9, size=.8).mv(-24, y0 - .5, 5.2), vines(st, 12, 9, 6, 6, True, dens=.9, size=.8).mv(8, y0 - .55, zt - 8.2), vines(st, 9, 5, 5, 7, dens=1.).mv(-24.6, y0 - .75, 0)]) + boxes(np.c_[x0 + g.random(m) * W, y0 - 1 - g.random(m) * 2.4, np.full(m, .06)], np.c_[.15 + .4 * g.random(m), .1 + .3 * g.random(m), .04 + .1 * g.random(m)], .005, 'concrete', st.tints(m, .3), rots('z', g.random(m) * 180))
    lo, hi = p.bb(); return p.mv(-(lo[0] + hi[0]) / 2, -(lo[1] + hi[1]) / 2, 0)
# ------------------------------------------------------------------ Warorot market, the hall
# Photographs: Commons "Warorot Market 01.jpg", "Waroros Market, Chiang Mai.jpg", "Warorot market 1.jpg", "ตลาดวโรรส อ.เมือง จ.เชียงใหม่ (6).jpg", "Warorot Market (20260427143354).jpg".
# - A hall three storeys high with galleries on two levels round it. Gallery edges are plain cream beams about 1 m high; on them a tube railing in beige-orange, upright bars, a stout round handrail.
# - Free columns in cream paint, about 1 m square, run through all storeys; their upper third is split by a slot into two prongs that carry the roof beams; the lowest 2 m are grey terrazzo.
# - Slanting concrete rafters with ribbed sheets between them; a strip of steel windows with clear and rusty panes stands under the upper roof.
# - Ground floor: long blocks of stalls between aisles 1.5 m wide. Over the counters runs a grey steel gutter beam at 2.6 m on slim posts, tube lamps hang end to end below it.
# - On the beams light boxes and boards in white, yellow, blue and red; inside the blocks boxes, cartons, stools and big pink umbrellas.
# - Counters are heaped with bags of crackling, sausages and dried fruit. Galleries full of clothes on hangers. Short yellow lattice girders join the blocks to the galleries.
# - From the top hang very large cloth banners.
def latt(st, a, b, h=.34, w=.10, tint='#a39c86', m=None):
    """small lattice girder from a to b"""
    a, b = ar(*a), ar(*b); L = np.linalg.norm(b - a); n = m or max(2, round(L / .34)); t = np.linspace(0, 1, n + 1)[:, None]; P = a + (b - a) * t; u = ar(0, 0, h); c = tc(st, tint, None, '#5f5436'); A_ = [a, a + u] + [P[i] + (0 if i % 2 else 1) * u for i in range(n)]; B_ = [b, b + u] + [P[i + 1] + (1 if i % 2 else 0) * u for i in range(n)]; return beams(A_, B_, .04, .04, 0, 'metal', c) if not st.lod else beams(A_[:2], B_[:2], .05, .05, 0, 'metal', c)
def bags(st, w, d, seed=0, h=.10):
    """rows of filled cellophane bags on a slope: x 0..w, y 0..d (z rises with y), for the front rows of a counter"""
    if st.lod: return Part()
    g = RNG(seed); nx, ny = max(2, int(w / .17)), max(1, int(d / .16)); X, Y = np.meshgrid((np.arange(nx) + .5) / nx * w, (np.arange(ny) + .5) / ny * d); n = X.size; k = g.random(n) < st.pick(.93, .22, 0); pal = np.array([hexc(c) for c in ('#d9a24e', '#c07a34', '#e6d6a6', '#a5392b', '#8a5230', '#efe9da', '#7d8f3f', '#d8b468')]); u = (vnoise(np.c_[X.ravel() * 1.3, Y.ravel() * 1.3, np.full(n, seed)], 1., 5, 2) * 9 + 20).astype(int) % len(pal); c = pal[u] * (.8 + .4 * g.random(n))[:, None] * st.pick(1, .45, 1); q = grid(np.array([[(x, y, z * e) for y, z in ((-.5, .10), (-.30, .95), (.10, 1.1), (.5, .15))] for x, e in ((-.5, .15), (-.34, 1.), (.34, 1.), (.5, .15))]), 'plastic'); q = q if normals(q)[:, 2].sum() > 0 else q.flip(); return arr(q, rots('z', g.normal(size=n) * 14)[k], np.c_[X.ravel() + g.normal(size=n) * .015, Y.ravel(), Y.ravel() / d * h + .01][k], np.c_[.16 + .05 * g.random(n), .17 + .04 * g.random(n), .07 + .05 * g.random(n)][k], c[k])
def jar_(st):
    """sweet jar with a lid, 1 m high in its own scale"""
    return lathe([(.30, 0), (.36, .06), (.36, .70), (.28, .80), (.28, .82)], 8, 'plastic', cap=False) + lathe([(.31, .80), (.31, .96), (.26, 1.0)], 8, 'metal').tint((.75, .16, .12))
def sausage(st, L, r=.017, m='clayjar'):
    """string of sausages that hangs in a loop, top at z = 0, L long"""
    t = np.linspace(0, 1, 9); P = np.c_[.055 * np.cos(t * np.pi), 0 * t, -L * np.sin(t * np.pi) ** .7]; return rods(P[:-1], P[1:], r, 6, 'plastic')
def baygoods(st, bw, dc, seed, zb):
    """what lies on one counter bay (x 0..bw, front y = 0, slope from .62 at the front to 1.3 at the back) and what hangs over it"""
    if st.lod: return bags(st, bw - .1, .78, seed, .50).mv(.05, .02, .62)
    g = RNG(seed); o = []; dead = st.k == 'H'; sl = lambda y: .63 + .52 * np.clip((y) / .45, 0, 1) * .45 + .95 * np.clip(y - .45, 0, 1); K_ = int(g.choice(5, p=[.26, .20, .18, .20, .16])); dk = st.pick(1, .42, 1)
    def rnd_(n): return .8 + .4 * g.random(n)
    if K_ == 0: o.append(bags(st, bw - .1, .78, seed, .50).mv(.05, .02, .62))
    elif K_ == 1:                                                              # jars in steps, tallest behind
        for r_, (y, z, s_) in enumerate(((.16, .70, .19), (.38, .86, .23), (.62, 1.06, .27))):
            n = int((bw - .1) / (s_ * .82)); k = g.random(n) < st.pick(.95, .4, 0); c = np.array([hexc(q) for q in ('#c98a3a', '#7d3a22', '#d9c07a', '#a5392b', '#5f7034', '#e6d9b4', '#8a5230')])[g.integers(0, 7, n)] * rnd_(n)[:, None] * dk; o.append(arr(jar_(st), None, np.c_[.08 + (np.arange(n) + .5) * (bw - .16) / n, np.full(n, y), np.full(n, z)][k], (s_ * (.9 + .2 * g.random(n)))[k][:, None] * ar(1, 1, 1.12), c[k])); o.append(boxes([[bw / 2, y, z - .02]], [[bw - .06, s_ + .02, .03]], 0, 'silverwood', (.8, .75, .7)))
    elif K_ == 2:                                                              # packets and cartons stacked to uneven heights, printed fronts
        x = .05; pal = [hexc(q) for q in ('#c8322a', '#e2b13a', '#e9e2cf', '#3f7a4a', '#2f5f9a', '#b56a34', '#d98aa0')]
        while x < bw - .16:
            w = .12 + .16 * g.random(); h = .05 + .05 * g.random(); c = pal[int(g.integers(7))] * dk
            for y in (.18, .42, .66):
                m = int(g.integers(2, 7 if y > .3 else 4)); z0 = float(sl(y)) - .05; o.append(boxes([[x + w / 2 + g.normal() * .006, y + g.normal() * .01, z0 + (j + .5) * h] for j in range(m)], [w - .008, .20, h - .003], .004, 'paper', np.clip(np.array(c) * (.75 + .5 * g.random((m, 1))), 0, 1.1)))
            x += w + .01
    elif K_ == 3:                                                              # trays of sausage coils, meat and fried things with price cards
        n = max(2, int(bw / .46)); 
        for i in range(n):
            for y in (.24, .62):
                x, z = (i + .5) * bw / n, float(sl(y)) + .02; o.append(boxes([[x, y, z]], [[bw / n - .05, .34, .05]], .01, 'steel', (.8, .8, .8), rots('x', [18])))
                if g.random() < .55: a = np.linspace(0, 4.5 * np.pi, 30); r = .03 + .10 * a / a[-1]; P = np.c_[x + r * np.cos(a), y + r * np.sin(a), z + .06 + r * np.sin(a) * .3 + .02 * np.sin(a * .5)]; o.append(rods(P[:-1], P[1:], .021, 5, 'plastic', np.array(hexc(('#6b2c18', '#8a3a1e', '#a5542f')[int(g.integers(3))])) * dk))
                else: m = 26; o.append(boxes(np.c_[x + (g.random(m) - .5) * .30, y + (g.random(m) - .5) * .24, z + .05 + .08 * g.random(m)], np.c_[.05 + .06 * g.random(m), .04 + .04 * g.random(m), .02 + .03 * g.random(m)], .006, 'plastic', np.array(hexc(('#c9883a', '#d9a85a', '#7a3a20', '#e2c48a')[int(g.integers(4))])) * rnd_(m)[:, None] * dk, rots('z', g.random(m) * 180)))
                if g.random() < .6: o.append(boxes([[x, y - .17, z + .12]], [[.13, .006, .09]], 0, 'paper', (.95, .92, .55) if g.random() < .5 else (.95, .95, .92), rots('x', [-12])))
    else:                                                                      # baskets and basins heaped with fruit, chillies, garlic
        n = max(2, int(bw / .42))
        for i in range(n):
            for y in (.22, .60):
                x, z = (i + .5) * bw / n + g.normal() * .02, float(sl(y)); R_ = .19; o.append(lathe([(R_ * .75, 0), (R_, .13), (R_ * 1.05, .14), (R_ * .97, .10)], 11, 'weave' if g.random() < .6 else 'plastic', cap=False).tint(ar(.85, .7, .5) * dk).mv(x, y, z)); m = int(g.integers(16, 60)); rr = .028 + .03 * g.random() if m < 38 else .018; a = g.random(m) * 6.283; q = R_ * .92 * np.sqrt(g.random(m)); c = np.array(hexc(('#b8261c', '#d98a2a', '#5f8a34', '#e9dcc0', '#7a2f4a', '#d9c23a')[int(g.integers(6))])); o.append(balls(np.c_[x + q * np.cos(a), y + q * np.sin(a), z + .13 + .10 * (1 - (q / R_) ** 2) + .01 * g.random(m)], rr, c * rnd_(m)[:, None] * dk, 'plastic', top=True)) if g.random() < st.pick(.96, .2, 0) else None
    # hanging: bunches of bags with crackling, strings of sausages, plastic wares
    n = int(bw / .17)
    for i in range(n):
        if g.random() < st.pick(.42, .75, 1): continue
        x, L = (i + .5) * bw / n, .10 + .16 * g.random(); u = g.random(); y = .08 + .1 * g.random()
        if u < .55: w, h = .15 + .08 * g.random(), .24 + .16 * g.random(); c = np.array(hexc(('#dcb468', '#e6cf9a', '#c98a3a', '#efe3c4')[int(g.integers(4))])) * dk; o += [loft([(w * .30, 0), (w * .5, h * .12), (w * .52, h * .55), (w * .30, h * .85), (w * .10, h)], 'square', b=.02, m='plastic', r=.01).sc(1, .55, 1).tint(c).mv(x, y, zb - L - h)]
        elif u < .85: o.append(sausage(st, .28 + .2 * g.random()).tint(np.array(hexc(('#7a2c18', '#93452a', '#5f2416')[int(g.integers(3))])) * dk).mv(x, y, zb - L))
        else: o.append(lathe([(.05, -.16), (.10, -.14), (.11, -.02), (.09, 0)], 9, 'plastic', cap=False).tint(np.array(hexc(('#3f8fc0', '#d8405a', '#e2b13a')[int(g.integers(3))])) * dk).mv(x, y, zb - L))
        o.append(rods([(x, y, zb - L)], [(x, y, zb)], .003, 3, 'steel', None, False))
    return join([q for q in o if q is not None])
def stallblock(st, w, L, seed=0, signs=True, um=1):
    """block of stalls, x -w/2..w/2, y 0..L: counters all round, gutter beam with lamps, light boxes, clutter in the middle"""
    g = RNG(seed); o = []; gr = tc(st, '#8d9294', None, '#55554f'); wh = tc(st, '#e4e4df', None, '#7a786e'); zb = 2.52; dc = .85; P = rectp(-w / 2, 0, w / 2, L); dead = st.pick(0, .7, 0)
    for i, (a, b) in enumerate(zip(P, np.roll(P, -1, 0))):
        l = math.dist(a, b); m = max(1, round(l / 1.9)); q = []; bw = l / m
        for j in range(m):
            x = j * bw; c = [wh, tc(st, '#2f4f86', None, '#3a4250'), tc(st, '#b9c4c6', None, '#66665f'), tc(st, '#7a8f6a', None, '#4f5546')][int(g.choice(4, p=[.5, .15, .25, .1]))]; q.append(boxes([[x + bw / 2, dc / 2, .30]], [[bw - .02, dc, .60]], .01, 'citytile', c, grain=0)); e = g.random() < dead
            if not e: q.append(quads([[(x + .02, .0, .62), (x + bw - .02, .0, .62), (x + bw - .02, .45, .86), (x + .02, .45, .86)], [(x + .02, .45, .86), (x + bw - .02, .45, .86), (x + bw - .02, dc, 1.30), (x + .02, dc, 1.30)], [(x + bw - .02, dc, 1.30), (x + bw - .02, dc, .6), (x + .02, dc, .6), (x + .02, dc, 1.30)][::-1]], 'citygoods', np.array([[(0, 0), (bw, 0), (bw, .5), (0, .5)], [(0, .5), (bw, .5), (bw, 1.1), (0, 1.1)], [(0, 1.1), (bw, 1.1), (bw, 1.5), (0, 1.5)]]) + g.random(2) * 2)); q.append(baygoods(st, bw, dc, int(g.integers(99999)), zb).mv(x, 0, 0))
            q.append(boxes([[x + bw / 2, .015, .61]], [[bw, .03, .10]], .005, 'steel', (.8, .8, .8))); on = not st.k == 'H' or g.random() < .04; q.append(quads([[(x + .12, .02, zb - .045), (x + .12, .26, zb - .045), (x + bw - .12, .26, zb - .045), (x + bw - .12, .02, zb - .045)], [(x + .12, .02, zb - .045), (x + bw - .12, .02, zb - .045), (x + bw - .12, .02, zb), (x + .12, .02, zb)]], (glows(st) if st.k == 'H' else 'glowwhite') if on else 'plastic', None, (.95, .95, .92)))
            if on: gl_ = 'glow' if st.k != 'H' else glows(st); q += [boxes([[x + bw / 2, .12, zb - .13], [x + bw / 2, .52, zb - .02]], [[bw - .30, .05, .05]] * 2, 0, 'glowwhite' if st.k == 'N' else glows(st), (1, 1, 1)), boxes([[x + bw / 2, .12, zb - .09]], [[bw - .22, .06, .04]], .004, 'metal', wh)] + ([lathe([(.012, .10), (.022, .06), (.045, .02), (.045, -.02), (.02, -.05), (.001, -.055)][::-1], 8, gl_, cap=False).mv(x + bw * u, .34, zb - .52) for u in (.28, .74)] + [rods([(x + bw * u, .34, zb - .44)], [(x + bw * u, .34, zb)], .005, 3, 'rubber', (.1, .1, .1)) for u in (.28, .74)] if st.lod < 2 and st.k != 'H' else [])
            if signs and g.random() < st.pick(.88, .45, 0): sw = bw * (.75 + .2 * g.random()); sh = sw * .27; q.append(sign(st, int(g.choice([3, 5, 6, 7, 6, 7, 5, 12, 13, 14, 15, 41, 42, 42])), sw, sh, .16, both=True).rot('y', st.pick(0, g.normal() * 4, 0)).mv(x + bw / 2, .10, zb + .30 + sh / 2))
        q += [boxes([[l / 2, .10, zb + .11]], [[l + .1, .24, .22]], .01, 'metal', gr), rods([(x, .06, 1.2) for x in np.linspace(.05, l - .05, m + 1)], [(x, .06, zb) for x in np.linspace(.05, l - .05, m + 1)], .025, 6, 'metal', gr)]; o.append(edge(join(q), a, b))
    n = int(w * L * 1.6) if not st.lod else 0; iw, il = w / 2 - dc - .1, L - 2 * dc - .2
    if n and iw > .15: X, Y = (g.random(n) - .5) * 2 * iw, dc + .1 + g.random(n) * il; hz = .18 + .3 * g.random(n) ** 2; cb = np.array([tc(st, c, None, '#4f4738') for c in ('#b98d5c', '#a87c4c', '#c9a274', '#3f6f9a', '#e2dfd4', '#8a5a34', '#b8342c')]); o.append(boxes(np.c_[X, Y, hz / 2 + g.random(n) * .9], np.c_[.3 + .25 * g.random(n), .25 + .2 * g.random(n), hz], .008, 'paper', cb[g.integers(0, len(cb), n)] * (.8 + .3 * g.random((n, 1))), rots('z', g.normal(size=n) * 14))); o.append(boxes([[0, dc + .1 + (k + .5) * il / 3, 1.1] for k in range(3)], [[2 * iw, .05, .9]] * 3, 0, 'silverwood', (.8, .75, .68)))
    for k in range(um if st.lod < 2 else 0):
        c = tc(st, ['#d67a9a', '#d67a9a', '#3f8f6a', '#b5392f'][int(g.integers(4))], None, '#6a4a50'); q = ngon(np.c_[circ(1.0, 10), np.zeros(10)], 'cloth'); a = np.arange(11) * 2 * np.pi / 10; Pm = np.stack([np.c_[r * 1.05 * np.cos(a), r * 1.05 * np.sin(a), np.full(11, .40 * (1 - r ** 1.8))] for r in (.02, .55, 1.)], 1); q = grid(Pm, 'cloth').tint(c); q = q if normals(q)[0, 2] > 0 else q.flip(); o.append((q + q.mv(0, 0, -.012).flip().tint(.7) + rods([(0, 0, -1.6)], [(0, 0, .45)], .02, 6, 'metal', gr)).rot('x', g.normal() * 9).mv((g.random() - .5) * iw, dc + .5 + g.random() * (il - .8), 2.62 + .35 * g.random()))
    return join(o)
def agedpost(st, x, y, w, d, z0, z1, tint, seed=0, dx=0., run=True):
    """painted pillar with grown dirt: hand marks at the foot, dark runs from the top, scraps of old notices"""
    g = RNG(int(abs(seed * 13)) + 5); n = max(2, int((z1 - z0) / L3_(st, .22, .8, 3.))); Z = np.linspace(z0, z1, n + 1); k = L3_(st, 5, 2, 1); P = rectp(-w / 2, -d / 2, w / 2, d / 2); o = []
    for i in range(4): a, b = P[i], P[(i + 1) % 4]; t = np.linspace(0, 1, k + 1)[:, None]; V = np.stack([np.c_[a + (b - a) * t, np.full(k + 1, z)] for z in Z], 1); L = np.linalg.norm(b - a); o.append(grid(V, 'paint', np.stack(np.broadcast_arrays((t[:, 0] * L + i)[:, None], Z[None]), -1)))
    p = join(o); v = p.v; nn = vnoise(np.c_[(v[:, 0] + dx) * 4 + seed, v[:, 1] * 4, v[:, 2] * .7], 1., 3, 3); r = vnoise(np.c_[(v[:, 0] + dx) * 9 + seed, v[:, 1] * 9, v[:, 2] * .15], 1., 9, 2); e = np.clip(.10 + .35 * nn + .55 * np.exp(-(v[:, 2] - z0) / .9) * (z0 < 3) * (.6 + nn) + .5 * run * np.clip(r + .1, 0, 1) * np.clip(1 - (z1 - v[:, 2]) / 2.5, 0, 1), 0, .7)[:, None]; p = p.tint(np.asarray(tint) * ((1 - e) + e * ar(.30, .27, .25))).mv(x, y, 0)
    if st.lod == 0 and z0 < 3: q = [((g.random() - .5) * (w - .4), z0 + .5 + g.random() * 1.6, .16 + .14 * g.random(), .2 + .2 * g.random()) for _ in range(5)]; p = p + boxes([[x + a, y - d / 2 - .004, z] for a, z, b, c in q], [[b, .006, c] for a, z, b, c in q], 0, 'paper', [np.array(c) * st.pick(1, .5, 1) for c in ((.9, .88, .8), (.85, .7, .3), (.6, .75, .85), (.9, .9, .88), (.75, .3, .25))], rots('y', g.normal(size=5) * 4))
    return p
def _well_rail(st, L, z):
    """tube railing on the gallery edge, x 0..L"""
    c = tc(st, '#cf9a6a', None, '#6a5038'); n = max(2, int(L / .13)) if not st.lod else 2; X = np.linspace(.05, L - .05, n + 1); m = max(1, round(L / 1.9)); S_ = np.linspace(.04, L - .04, m + 1); return join([rods([(0, 0, z + .92)], [(L, 0, z + .92)], .042, 10, 'metal', c, False), rods([(0, 0, z + .72), (0, 0, z + .14)], [(L, 0, z + .72), (L, 0, z + .14)], .020, 6, 'metal', c, False), rods(np.c_[X, 0 * X, np.full(n + 1, z + .14)], np.c_[X, 0 * X, np.full(n + 1, z + .72)], .010, 5, 'metal', c, False), rods(np.c_[S_, 0 * S_, np.full(m + 1, z - .25)], np.c_[S_, 0 * S_, np.full(m + 1, z + .92)], .028, 7, 'metal', c, False)])
def gallery(st, L, z, h, seed, dep=2.9, top=False):
    """one storey of the gallery seen from the well: x 0..L, edge at y = 0, shops at y = dep"""
    g = RNG(seed); o = []; cr = seen(st, 'paint', '#dcc096', '#847e6c'); n = max(1, round(L / 3.1)); bw = L / n; X = steps_([0, L], .8 * (1, 3, 9)[st.lod]); pr = [(0, z - .62), (.02, z - .60), (.02, z - .30), (.02, z + .02), (0, z + .06), (-.18, z + .06)]; p = ledge(st, [(-.18, z - .62)] + pr, 0, L, 'paint', cr, .01, .8, .8, ends=False); o += [p, _well_rail(st, L, z + .04)]
    o += [quads([[(0, 0, z), (L, 0, z), (L, dep + 1.2, z), (0, dep + 1.2, z)]], 'cityterrazzo', None, tc(st, '#c9c0b0', None, '#6a665c')), quads([[(0, dep + 1.2, z - .30), (L, dep + 1.2, z - .30), (L, 0, z - .30), (0, 0, z - .30)]], 'paint', None, cr * .8), boxes([[x, dep / 2 + .1, z - .45] for x in np.linspace(.2, L - .2, n + 1)], [.28, dep, .34], .01, 'paint', cr * .9)]
    for i in range(n):
        x0, x1 = i * bw + .16, (i + 1) * bw - .16; r = g.random(); w = x1 - x0
        o.append(boxes([[i * bw, dep + .1, z + h / 2]], [[.32, .5, h]], .02, 'paint', cr))
        if st.lod < 2 and g.random() < st.pick(.72, .25, 0): o.append(clothline(st, w * (.5 + .45 * g.random()), .72, seed * 19 + i).mv(x0, -.09, z + 1.0))
        if st.lod == 0:
            m = int(g.integers(2, 8)) if g.random() < st.pick(.75, .2, 0) else 0; xx = x0 + g.random(m) * w; bh = .22 + .2 * g.random(m); bc = np.array([hexc(q) for q in ('#8a2f2a', '#2f4f7a', '#c9a24a', '#4a3a30', '#d8d2c2', '#5f7a4a', '#7a3a6a')])[g.integers(0, 7, m)] * st.pick(1, .5, 1); o += [boxes(np.c_[xx, np.full(m, -.10), z + .70 - bh / 2], np.c_[.20 + .14 * g.random(m), np.full(m, .10), bh], .02, 'cloth', bc), rods(np.c_[xx - .05, np.full(m, -.10), z + .70 + 0 * xx], np.c_[xx, np.full(m, -.04), z + .97 + 0 * xx], .006, 3, 'cloth', bc * .8, False), rods(np.c_[xx + .05, np.full(m, -.10), z + .70 + 0 * xx], np.c_[xx, np.full(m, -.04), z + .97 + 0 * xx], .006, 3, 'cloth', bc * .8, False)] if m else []
        if r < st.pick(.80, .15, 0):
            o += [quads(rq([(x0, z, x1, z + 2.7)], dep + .62), 'plaster', None, (.16, .15, .14)), clothline(st, w, .85, seed * 3 + i).mv(x0, dep + .25, z + 2.6), clothline(st, w - .3, .80, seed * 11 + i).mv(x0 + .26, dep + .33, z + 2.55), clothline(st, w, .80, seed * 5 + i).mv(x0, dep + .5, z + 1.72), clothline(st, w - .3, .78, seed * 13 + i).mv(x0 + .24, dep + .56, z + 1.68)] + ([rack(st, min(1.7, w * .7), 1.35, seed + i).mv((x0 + x1) / 2 + g.normal() * .3, dep - .5, z)] if st.lod < 2 else [])
            o += [clothline(st, w * .95, .8, seed * 7 + i).mv(x0, .52, z + 2.66), clothline(st, w * .85, .8, seed * 17 + i).mv(x0 + .26, .60, z + 2.62)] if g.random() < .6 else []
        else: o.append(at(roller(st, w, 2.7, (0, .4)[g.random() < .3], seed=seed + i), x0, dep + .2, z)); o.append(quads(rq([(x0, z, x1, z + 2.7)], dep + .6), 'plaster', None, (.10, .10, .10)))
        o.append(boxes([[(x0 + x1) / 2, dep + .15, z + (2.7 + h - .30) / 2]], [[w, .12, h - .30 - 2.7]], 0, 'paint', cr * .92)) if h > 3.1 else None
        o.append(sign(st, int(g.choice([4, 16, 17, 21, 5, 11, 26])), w * .62, w * .155, .08).mv((x0 + x1) / 2, dep - .02, z + 2.95)); o.append(fluor(st, 1.25, st.k == 'N' and g.random() < .9).mv((x0 + x1) / 2, 1.0 + .5 * (i % 2), z + h - .34))
    return join(o)
@asset('WarorotMarket_Atrium', 'Kad Luang', 'โถงกลางตลาดวโรรส')
def warorot_hall_(st):
    """the hall of Kad Luang, cut open at the front"""
    g = RNG(29); o = []; X, Y0, Y1 = 10.8, -7.5, 7.5; gd = 3.0; wx, wy = X - gd, Y1 - gd; h1, h = 4.4, 3.9; cr = seen(st, 'paint', '#cda48c', '#857566'); wh = seen(st, 'paint', '#d9bb8c', '#7d7565'); zt = h1 + 2 * h
    o.append(boxes([[0, 0, .05]], [[2 * X, Y1 - Y0, .10]], 0, 'concrete', (.55, .54, .52))); o.append(quads([[(-X, Y0, .102), (X, Y0, .102), (X, Y1, .102), (-X, Y1, .102)]], 'cityterrazzo', None, tc(st, '#8d7f78', None, '#55504a')))
    # galleries: left, back, right; the edge runs so that the shops lie behind it
    for f in range(2):
        z = h1 + f * h
        for k, (a, b) in enumerate((((-wx, Y0), (-wx, wy)), ((-wx, wy), (wx, wy)), ((wx, wy), (wx, Y0)))): L = math.dist(a, b); q = gallery(st, L, z, h, 300 + 10 * f + k, gd - .75); o.append(sag(st, edge(q, a, b), 5., .08, 0, 1., -wx, f))
        for s in (-1, 1): o += [boxes([[s * (wx + gd / 2), wy + gd / 2, z - .15]], [[gd, gd, .30]], 0, 'concrete', (.6, .58, .55)), boxes([[s * (wx + .4), wy + .4, z + h / 2]], [[.5, .5, h]], .02, 'paint', cr)]
        o += [quads([[(x0, Y0, z - .30), (x1, Y0, z - .30), (x1, Y0, z + .0), (x0, Y0, z + .0)]], 'concrete', None, (.6, .59, .57)) for x0, x1 in ((-X, -wx), (wx, X))]
    # ground floor shops under the galleries
    for k, (a, b) in enumerate((((-wx - .1, Y0), (-wx - .1, wy + .1)), ((-wx - .1, wy + .1), (wx + .1, wy + .1)), ((wx + .1, wy + .1), (wx + .1, Y0)))):
        L = math.dist(a, b); n = round(L / 3.1); bw = L / n; q = []
        for i in range(n): x0 = i * bw; on = g.random() < st.pick(.85 if k != 1 else 2, .12, 0); q += [boxes([[x0, 1.0, h1 / 2]], [[.40, .5, h1]], .02, 'paint', cr), quads(rq([(x0 + .2, .1, x0 + bw - .2, 3.3)], 2.3), 'citygoods' if on else 'plaster', None, st.pick((.85, .85, .85), (.12, .12, .12), 1) if on else (.10, .10, .10)), boxes([[x0 + bw / 2, .7, 3.55]], [[bw - .4, .12, .60]], .02, 'metal', tc(st, ['#8f2f2a', '#28517a', '#d2cdbd'][i % 3], None, '#5a5148')), sign(st, int(g.choice([0, 4, 5, 9, 11, 17, 20])), bw * .7, bw * .175, .08).mv(x0 + bw / 2, .60, 3.55), fluor(st, 1.3, on).mv(x0 + bw / 2, 1.5, h1 - .35)] + ([_stall(st, bw - .6, .9, 500 + 10 * k + i).mv(x0 + bw / 2, 1.0, .1)] if on else [at(roller(st, bw - .4, 3.2, .0, seed=i), x0 + .2, 1.1, .1)])
        o.append(edge(join(q), a, b))
    # outer shell so that the piece is closed on its back and sides
    P = rectp(-X, Y0, X, Y1); zs = zt + 1.2
    for a, b in ((P[1], P[2]), (P[2], P[3]), (P[3], P[0])): L = math.dist(a, b); o.append(edge(wall(st, L, zs, (), 'paint', tint=wh * .92, seed=int(L), dirt=1.5), a, b)); o.append(edge(quads([[(0, .06, .1), (0, .06, zs), (L, .06, zs), (L, .06, .1)]], 'paint', None, wh * .8), a, b))
    # columns: terrazzo foot, slot in the upper third, prongs
    cy = (-5.2, 1.2); cx = 4.75; H_ = zt + 1.9
    for s in (-1, 1):
        for y in cy:
            o += [boxes([[s * cx, y, 1.05]], [[1.02, 1.02, 2.1]], .02, 'cityterrazzo', tw(st, '#8c8c88', None, '#4f4f4a')), agedpost(st, s * cx, y, .96, .96, 2.1, 8.2, cr, 7 * s + y, run=False), agedpost(st, s * cx - .32, y, .32, .96, 8.2, H_, cr, 7 * s + y, -.32), agedpost(st, s * cx + .32, y, .32, .96, 8.2, H_, cr, 7 * s + y, .32), boxes([[s * cx, y, H_ - .2]], [[1.0, .5, .5]], .02, 'paint', cr)]
            o.append(boxes([[s * cx - s * .52, y, 2.7]], [[.10, .40, .60]], .01, 'metal', (.7, .7, .68))); fan = join([lathe([(.36, 0), (.38, .05), (.36, .12)], 14, 'metal', cap=False).rot('x', 90), rods([(.0, -.06, 0)], [(.0, .22, 0)], .06, 8, 'metal'), quads([[(0, -.05, 0), (.30 * math.cos(a), -.09, .30 * math.sin(a)), (.33 * math.cos(a + .5), -.05, .33 * math.sin(a + .5)), (.14 * math.cos(a + .9), -.02, .14 * math.sin(a + .9))] for a in (0, 2.09, 4.18)], 'metal'), rods([(.36 * math.cos(a), -.12, .36 * math.sin(a)) for a in np.arange(12) * .5236], [(0, -.14, 0)] * 12, .005, 3, 'metal')]).tint((.16, .17, .18)); o.append(fan.mv(s * cx, y - .74, 3.3))
        o.append(boxes([[s * cx, 0, H_ + .32]], [[.62, Y1 - Y0, .85]], .02, 'paint', wh)); o.append(boxes([[s * cx, 0, H_ + .92]], [[.9, Y1 - Y0, .12]], .02, 'paint', wh * .9))
    # roof: slanting rafters from the outer walls to the beams, a raised middle with steel windows
    ry = np.linspace(Y0 + .3, Y1 - .3, 7); z0, z1 = zs + .1, H_ + .5
    for s in (-1, 1):
        o.append(beams([(s * X, y, z0) for y in ry], [(s * cx, y, z1) for y in ry], .26, .46, .01, 'paint', wh)); L = math.hypot(X - cx, z1 - z0); q = corr(st, Y1 - Y0, L + .5, pitch=.20, amp=.028, seed=7 + s, m='concrete', tint=tc(st, '#c9c6bd', None, '#7a776c')).rot('x', -math.degrees(math.atan2(z1 - z0, X - cx))).rot('z', 90 if s < 0 else -90); lo, hi = q.bb(); q = q.mv(s * (X + cx) / 2 - (lo[0] + hi[0]) / 2, -(lo[1] + hi[1]) / 2, (z0 + z1) / 2 + .30 - (lo[2] + hi[2]) / 2); o.append(q)
        o.append(beams([(s * (cx + (X - cx) * t), Y0, z1 + (z0 - z1) * t + .24) for t in (.2, .4, .6, .8)], [(s * (cx + (X - cx) * t), Y1, z1 + (z0 - z1) * t + .24) for t in (.2, .4, .6, .8)], .08, .10, 0, 'paint', wh * .9))
        zc = H_ + .98; n = 8; Hc = [(i * (Y1 - Y0) / n + .06, 0, (i + 1) * (Y1 - Y0) / n - .06, 1.7) for i in range(n)]; pal = [ar(1, 1, 1), ar(.93, .96, .92), ar(.62, .45, .33)]; q = [quads(rq([(a + (c - a) * u / 4, e * .85, a + (c - a) * (u + 1) / 4, e * .85 + .85) for a, _, c, _ in Hc for u in range(4) for e in (0, 1)], .0), st.pick('glowwhite', 'plastic', 'plastic'), None, st.pick(.30, 1., 1.) * np.array([pal[int(g.choice(3, p=st.pick([.7, .2, .1], [.15, .35, .5], [1, 0, 0])))] for _ in range(n * 8)])), bars([(0, z - .03, Y1 - Y0, z + .03) for z in (0, .85, 1.7)], -.03, .08, 0, 'metal', tc(st, '#8f968f')), bars([(x - .025, 0, x + .025, 1.7) for x in np.linspace(0, Y1 - Y0, n * 4 + 1)], -.02, .06, 0, 'metal', tc(st, '#8f968f'))]; q = join(q); a, b = ((s * cx, Y0), (s * cx, Y1)) if s > 0 else ((s * cx, Y1), (s * cx, Y0)); e = edge(q, a, b, zc); o += [e, edge(quads([[(0, .03, 0), (0, .03, 1.7), (Y1 - Y0, .03, 1.7), (Y1 - Y0, .03, 0)]], 'plastic', None, (.98, .98, .95)), a, b, zc)]
    zr = H_ + 2.75; o.append(beams([(-cx - .6, y, zr) for y in ry], [(0, y, zr + .55) for y in ry], .20, .32, 0, 'paint', wh)); o.append(beams([(0, y, zr + .55) for y in ry], [(cx + .6, y, zr) for y in ry], .20, .32, 0, 'paint', wh))
    for s in (-1, 1): q = corr(st, Y1 - Y0 + .3, 5.6, pitch=.20, amp=.028, seed=11 + s, m='concrete', tint=tc(st, '#c9c6bd', None, '#7a776c')).rot('x', -5.9).rot('z', 90 if s < 0 else -90); lo, hi = q.bb(); q = q.mv(s * 2.75 - (lo[0] + hi[0]) / 2, -(lo[1] + hi[1]) / 2, zr + .46 - (lo[2] + hi[2]) / 2); o.append(q)
    # far gable closed: wall up to both roof slopes with a grid of milky panes, and a few milky sheets in the roof
    zc = H_ + .98; G = [(X, zs - .1), (X, z0 + .22), (cx + .3, z1 + .30), (cx + .3, zr + .34), (0, zr + .92), (-cx - .3, zr + .34), (-cx - .3, z1 + .30), (-X, z0 + .22), (-X, zs - .1)]; o.append(prism(G, .20, .01, 'paint').tint(wh * .92).mv(0, Y1 - .02, 0)); n = 10; u = np.linspace(-3.9, 3.9, n + 1); q = [(u[i] + .03, zc - .55 + j * .82, u[i + 1] - .03, zc - .55 + (j + 1) * .82 - .06) for i in range(n) for j in range(3)]; o.append(quads(rq(q, Y1 - .16), st.pick('glowwhite', 'plastic', 'plastic'), None, np.array([(.30, .31, .29) if g.random() < .8 else (.12, .08, .05) for _ in q]) * st.pick(1, 1.5, 2.5))); o.append(bars([(u[0], zc - .58 + j * .82, u[-1], zc - .52 + j * .82) for j in range(4)] + [(x - .03, zc - .58, x + .03, zc + 1.92) for x in u], Y1 - .20, .06, 0, 'metal', tc(st, '#7d837c')))
    o += [quads([[(s * (cx + a), y, z1 + (z0 - z1) * a / (X - cx) + .20), (s * (cx + a), y + 1.0, z1 + (z0 - z1) * a / (X - cx) + .20), (s * (cx + a + 2.2), y + 1.0, z1 + (z0 - z1) * (a + 2.2) / (X - cx) + .20), (s * (cx + a + 2.2), y, z1 + (z0 - z1) * (a + 2.2) / (X - cx) + .20)][::s]], st.pick('glowwhite', 'plastic', 'plastic'), None, ar(.42, .44, .38) * st.pick(1, .8, 2)) for s, y, a in ((-1, -3.4, .8), (-1, 1.7, 2.4), (1, -5.6, 1.6), (1, .2, .7), (1, 3.6, 2.6))]
    # stalls
    o += [stallblock(st, 3.4, 10.4, 1, um=st.pick(0, 2, 0)).mv(0, -6.4, .1), stallblock(st, 2.5, 10.0, 2, um=st.pick(0, 1, 0)).mv(-4.75, -6.2, .1), stallblock(st, 2.5, 10.0, 3, um=st.pick(0, 1, 0)).mv(4.75, -6.2, .1)]
    for y in (-4.6, -.9, 2.7): o += [latt(st, (-wx, y, 2.62), (-6.0, y, 2.62)), latt(st, (6.0, y, 2.62), (wx, y, 2.62)), latt(st, (-3.5, y + .5, 2.62), (-1.7, y + .5, 2.62)), latt(st, (1.7, y + .5, 2.62), (3.5, y + .5, 2.62))]
    if st.k == 'N':                                                            # inside the blocks: long tables heaped with goods
        for x_, w_, y_, l_ in ((0, 1.35, -5.4, 8.4), (-4.75, .62, -5.2, 8.0), (4.75, .62, -5.2, 8.0)):
            n_ = max(1, round(l_ / 1.9)); k_ = l_ / n_
            for i in range(n_): o.append(_stall(st, k_ - .06, w_, 640 + i + int(x_ * 10 + 60), roof=False).rot('z', 90).mv(x_, y_ + (i + .5) * k_, .32)); o.append(fluor(st, 1.5, True).rot('z', 90).mv(x_, y_ + (i + .5) * k_, 2.62))
    if st.k == 'N':                                                            # stalls across the far ends of the aisles, tables along the front, more lamps
        o += [_stall(st, 1.75, 1.0, 610 + i, roof=False).mv(x, 4.35, .1) for i, x in enumerate((-2.6, 2.6))] + [_stall(st, 2.2, .9, 620 + i, roof=False).mv(x, 5.6, .1) for i, x in enumerate((-5.2, -2.2, 1.6, 4.9))]
        o += [fluor(st, 1.5, True).mv(x, y, 2.95) for x in (-5.2, -2.6, 0, 2.6, 5.2) for y in (4.2, 5.5)] + [rods([(x, y, 2.93) for x in (-5.2, -2.6, 0, 2.6, 5.2) for y in (4.2, 5.5)], [(x, y, 4.05) for x in (-5.2, -2.6, 0, 2.6, 5.2) for y in (4.2, 5.5)], .006, 4, 'metal')]
        o += [sign(st, k_, 1.5, .42, .10, both=True).mv(x, y, 3.05) for k_, x, y in ((6, -2.6, 3.4), (13, 2.6, 3.1), (5, -2.6, -.6), (42, 2.6, -1.2), (14, -6.9, .8), (7, 6.9, 1.4), (12, -6.9, -3.6), (15, 6.9, -3.2))]
    # strings of paper lanterns
    bb = adq(st, 5, -3.6, 0, 3.6, 3.6, -.02, False); o += [bb.mv(0, 3.4, 8.3), rods([(-3.7, 3.4, 11.92)], [(3.7, 3.4, 11.92)], .03, 6, 'metal'), quads([[(3.6, 3.42, 8.3), (-3.6, 3.42, 8.3), (-3.6, 3.42, 11.9), (3.6, 3.42, 11.9)]], 'cloth', None, (.75, .73, .70))]; o.append(rods([(x, y, 11.6 if abs(x) < 3.6 and y < 1 else 11.9) for x, y in ((-3.6, 3.4), (3.6, 3.4))], [(x, y, zr) for x, y in ((-3.6, 3.4), (3.6, 3.4))], .008, 4, 'steel'))
    if st.lod < 2:
        t = np.linspace(0, 1, 13)
        for A_, B_ in (((-wx, -5.8, 5.4), (wx, -4.6, 5.4)), ((-wx, -1.0, 5.4), (wx, -2.0, 5.4)), ((-wx, 2.6, 5.4), (wx, 2.6, 5.4))):
            Q = ar(*A_) + (ar(*B_) - ar(*A_)) * t[:, None] - np.c_[0 * t, 0 * t, 2.2 * t * (1 - t)]; o.append(rods(Q[:-1], Q[1:], .005, 3, 'rubber', None, False)); k = g.random(11) < st.pick(.16, .16, 0); c = np.array([tc(st, ['#e8608a', '#7cc23f', '#e8702f', '#5aa9c8', '#8a4aa8', '#d8352f'][i % 6], None, '#6a5a50') for i in range(11)]); ln = lathe([(.02, 0), (.09, -.06), (.125, -.17), (.09, -.28), (.03, -.33)], 8, 'paper', cap=False) + join([quads([[(x - .012, y, -.62 - .08 * j), (x + .012, y, -.62 - .08 * j), (x + .012, y, -.32), (x - .012, y, -.32)], [(x + .012, y, -.62 - .08 * j), (x - .012, y, -.62 - .08 * j), (x - .012, y, -.32), (x + .012, y, -.32)]], 'paper') for j, (x, y) in enumerate(((-.05, 0), (0, .03), (.05, -.01)))]); o.append(arr(ln, None, Q[1:-1][k], np.ones((k.sum(), 3)), c[k]))
    if st.k == 'H':
        m = 160; o.append(boxes(np.c_[g.random(m) * 14 - 7, g.random(m) * 11 - 7, .11 + .0005 * np.arange(m)], [[.24, .30, .004]], 0, 'paper', st.tints(m, .4, .06) * .7, rots('z', g.random(m) * 360))); o += [edge(vines(st, 10, 6.5, 8, 3, True, dens=1.), (-wx + .1, Y0), (-wx + .1, wy), h1 + h - 6), edge(vines(st, 14, 5, 7, 4, True, dens=.9), (-wx, wy - .1), (wx, wy - .1), h1 + h - 4.6), bush(st, 1.6, 1.4, .9, 5, (0, 1), .4).mv(2.6, -5.0, .1)]; o.append(boxes([[-6.6, 4.9, h1 + h - .34]], [[1.2, .08, .03]], 0, 'glowcold'))
    p = join(o)
    if st.k == 'N':                                                            # the hall is lit from the stalls: goods and counters under the tubes are bright, floor and upper walls fall off
        v = p.v; w = np.exp(-((v[:, 2] - 1.5) / 1.3) ** 2) * (np.abs(v[:, 0]) < X + .1); gd_ = np.zeros(len(v), bool); f = p.f[np.isin(p.m, [MATS_(m) for m in ('citygoods', 'plastic', 'paper', 'citytile', 'cloth', 'weave', 'cityenamel')])].ravel(); gd_[f[f >= 0]] = True; p = p.cp(c=p.c * np.where(gd_, 1 + 2.6 * w, np.clip(.62 + .10 * (v[:, 2] - 3), .62, .92))[:, None]); p = p.cp(c=np.minimum(p.c, 2.))
    return p
# ------------------------------------------------------------------ Ton Lamyai footbridge
# No free photo of the bridge itself was found; one photo taken from its deck (Commons, view over Praisani road) gives the eye level (some 7 m over
# the road, so a deck at 5.3-5.5 m), the four-lane street under it, stalls with sheet awnings and blue-white umbrellas pressed against the stair foot,
# buckets of cut flowers, bundles of cable passing close to the deck. The rest follows the municipal type of the 1990s:
# - round concrete piers with a hammerhead, black and yellow bands at the foot; two concrete I-girders with drip runs, slab on top
# - precast steps between saw-toothed stringers, one landing on its own column; steel railing, repainted green over older cream
# - later light roof: pipe frames, shallow arch of corrugated sheet in three facets, every panel a different age; tube lamps, conduit
# - vinyl banners tied to the railing, name board in the middle, traffic height bar, flower stall and hand cart under the stair
def vinyl(st, i, w, h, seed=0, tint=1.):
    """printed vinyl banner tied by its corners to a railing: centre at the origin, slack and a little creased, back at y=0"""
    g = RNG(seed); n, m = (9, 4) if not st.lod else (2, 1); X = np.linspace(-w / 2, w / 2, n + 1); Z = np.linspace(h / 2, -h / 2, m + 1); s = np.abs(np.sin(np.linspace(0, np.pi * max(1, round(w / 1.6)), n + 1))); P = np.stack([np.stack([X, -.04 - .03 * s * k + .012 * g.normal(size=n + 1), z - .035 * s * (1 - k) + .02 * s * k], 1) for k, z in zip(np.linspace(0, 1, m + 1), Z)], 1); u0, v0, u1, v1 = ADC(i); uv = np.stack(np.broadcast_arrays(np.linspace(u0, u1, n + 1)[:, None], np.linspace(v1, v0, m + 1)[None]), -1); p = grid(P, 'cityrads', uv); p = tris(p if normals(p)[:, 1].sum() < 0 else p.flip())
    return p.tint(tint) + p.mv(0, .012, 0).flip().tint((.8, .8, .78)).mat('plastic') + rods([(a * w / 2, -.03, b * h / 2) for a in (-1, 1) for b in (-1, 1)], [(a * (w / 2 + .10), .03, b * (h / 2 + .06)) for a in (-1, 1) for b in (-1, 1)], .006, 4, 'cloth', (.8, .8, .75))
def bucketflowers(st, seed=0, r=.17):
    """zinc or plastic bucket full of cut flowers"""
    g = RNG(seed); c = tc(st, ['#3a62a0', '#2e6f8f', '#8a8f92', '#b5453a', '#d9d6cc'][int(g.integers(5))], None, '#5d5a50'); o = [lathe([(r * .72, 0), (r, .30), (r * 1.05, .31), (r * .96, .30), (r * .9, .22), (.01, .21)], st.n(14, 7), 'plastic', cap=False).tint(c)]
    if st.k == 'H': return join(o) + bush(st, r * 1.7, r * 1.7, .3, seed, (2, 2), .2, .5, core=False).tint((.7, .55, .4)).mv(0, 0, .22)
    n = (26, 9, 4)[st.lod]; a = g.random(n) * 6.3; q = np.sqrt(g.random(n)) * r * 1.35; C = np.c_[q * np.cos(a), q * np.sin(a), .52 + .16 * g.random(n) - q * .5]; col = [((1., .72, .12), (.95, .45, .08)), ((.95, .93, .86), (.85, .9, .75)), ((.85, .25, .5), (.95, .55, .7)), ((.75, .12, .14), (.9, .3, .2)), ((.55, .35, .75), (.8, .7, .9))][int(g.integers(5))]
    bl = lathe([(.012, -.03), (.05, .0), (.058, .022), (.045, .042), (.012, .052)], (8, 5, 4)[st.lod], 'bloom'); T = np.array(col)[g.integers(0, 2, n)] * st.tints(n, .15); o.append(arr(bl, rots('x', g.normal(size=n) * 25), C, np.repeat(1 * (.8 + .5 * g.random(n))[:, None], 3, 1) * (1, 1.7, 2.4)[st.lod], T)); o.append(bush(st, r * 2.2, r * 2.2, .30, seed + 3, (0, 1, 2), .20, .7, core=False).mv(0, 0, .24)); return join(o)
@asset('LamyaiFootbridge', 'Kad Luang', 'สะพานลอยตลาดต้นลำไย')
def lamyai_(st):
    """footbridge at Ton Lamyai market: concrete girders on round piers, stairs down along the pavement, a light roof added later"""
    g = RNG(23); o = []; Hh = st.k == 'H'; L, w, z = 15., 2.7, 5.35; y0 = 3.4; con = tc(st, '#d9d5ca', None, '#8e8b80'); gr = tc(st, '#3f7a68', None, '#4b5a50'); cr = tc(st, '#cfc9b6'); yel = tc(st, '#d8b02e', None, '#8a773a'); up = []; ya, yb = y0 - w / 2, y0 + w / 2; pr = [(-L / 2, 0), (L / 2, 0)]
    for s in (-1, 1):                                                          # piers
        x = s * (L / 2 - 1.05); r = .33; zt = z - 1.25; o.append(lathe([(r + .45, 0), (r + .45, .12), (r + .06, .20), (r, .24), (r, zt - .5)], st.n(24, 10), 'concrete', r=.01).tint(con).mv(x, y0, 0)); o += [lathe([(r + .008, a), (r + .008, b)], st.n(24, 10), 'paint', cap=False).tint(c).mv(x, y0, 0) for a, b, c in ((.24, .52, yel), (.52, .80, (.10, .10, .10)), (.80, 1.08, yel), (1.08, 1.36, (.10, .10, .10)))]
        o.append(prism([(-.36, zt - .55), (.36, zt - .55), (w / 2 - .05, zt - .12), (w / 2 - .05, zt + .35), (-w / 2 + .05, zt + .35), (-w / 2 + .05, zt - .12)], .62, .02, 'concrete').tint(con).rot('z', 90).mv(x, y0, 0)); o.append(boxes([[x, y0 + a, zt + .38] for a in (-.85, .85)], [.4, .4, .06], 0, 'rubber'))
    gz = z - .84; I = [(-.24, 0), (.24, 0), (.24, .14), (.10, .24), (.10, .52), (.30, .62), (.30, .70), (-.30, .70), (-.30, .62), (-.10, .52), (-.10, .24), (-.24, .14)]; xs = np.linspace(-L / 2, L / 2, 7)
    for e in (-1, 1): up.append(sweep(np.c_[xs, np.full(7, y0 + e * .85), np.full(7, gz)], ar(*I), 'concrete', up=(0, 0, 1)).tint(con)); up.append(boxes([[x, y0 + e * .85, gz + .35] for x in (-L / 2 + .15, -5.2, 0, 5.2, L / 2 - .15)], [.26, .5, .68], .01, 'concrete', con * .97))
    up.append(boxes([[(a + b) / 2, y0, z - .07] for a, b in zip(xs[:-1], xs[1:])], [[xs[1] - xs[0] - .012, w, .14]], .012, 'concrete', con, grain=0)); up.append(quads([[(a, ya + .1, z + .003), (b, ya + .1, z + .003), (b, yb - .1, z + .003), (a, yb - .1, z + .003)] for a, b in zip(xs[:-1], xs[1:])], 'citycrete', None, tc(st, '#a9a498')))
    r = RNG(5)
    for y, rz in ((ya - .002, 0), (yb + .002, 180)): n = 26; q = drip(st, (r.random(n) - .5) * L, np.full(n, z - .0), .10 + .05 * r.random(n), .1 + .3 * r.random(n), 'concrete', .5, 3); up.append(q.rot('z', rz).mv(0, y, 0)); n = 30; q = drip(st, (r.random(n) - .5) * L, np.full(n, z - .16), .12 + .4 * r.random(n), .06 + .2 * r.random(n), 'concrete', .45, 4); up.append(q.rot('z', rz).mv(0, y0 + (-1.155 if rz == 0 else 1.155), 0))
    # stairs along the pavement, both towards the front
    sw = 2.0; n = 16; hh = (z) / 2; run = n * .285; ld = 1.45
    for s in (-1, 1):
        x = s * (L / 2 - 1.05); y1 = ya; F = [(y1 - run, hh, y1, z), (y1 - 2 * run - ld, 0, y1 - run - ld, hh)]
        for ya_, za, yb_, zb in F:
            m = n if not st.lod else (8, 4)[st.lod - 1]; t = np.arange(m); o.append(boxes(np.c_[np.full(m, x), ya_ + (t + .5) * run / m, za + (t + 1) * hh / m - .035], [[sw - .24, run / m + .04, .07]], .01, 'concrete', con * st.tints(m, .08, .01), grain=0)); o.append(boxes(np.c_[np.full(m, x), ya_ + t * run / m + .03, za + (t + 1) * hh / m + .003], [[sw - .26, .05, .008]], 0, 'metal', yel * st.tints(m, .3, .02)))
            sl = [(ya_ - .05, za - .16), (yb_ + .02, zb - .16 - .05), (yb_ + .02, zb + .10), (ya_ - .05, max(za, .02) + .24), (ya_ - .05, za)]; sl = [(a, max(b, 0.)) for a, b in sl][:4]
            for e in (-1, 1): o.append(prism(sl, .12, .01, 'concrete').tint(con).rot('z', 90).mv(x + e * (sw / 2 - .06), 0, 0)); o.append(rail(st, (x + e * (sw / 2 - .06), ya_ + .02, za + .24), (x + e * (sw / 2 - .06), yb_, zb + .12), .92, 'bar', 'metal', gr, gap=.14, post=1.15))
            o.append(beams([(x, ya_ + .1, za - .12 if za else .02)], [(x, yb_, zb - .22)], sw - .5, .12, .01, 'concrete', con * .8))
        ym = y1 - run - ld / 2; o.append(boxes([[x, ym, hh - .09]], [[sw, ld + .06, .18]], .015, 'concrete', con)); o += [rail(st, (x + e * (sw / 2 - .06), ym - ld / 2, hh), (x + e * (sw / 2 - .06), ym + ld / 2, hh), 1.05, 'bar', 'metal', gr, gap=.14, post=1.4) for e in (-1, 1)]; o.append(lathe([(.42, 0), (.42, .1), (.23, .16), (.23, hh - .5), (.42, hh - .18)], st.n(18, 8), 'concrete').tint(con).mv(x, ym, 0)); o.append(boxes([[x, y1 - 2 * run - ld - .45, .05]], [[sw + .3, .9, .10]], .015, 'concrete', con * .9))
    # railing of the deck: old cream posts, green bars
    gp = [(-L / 2 + 2.08, L / 2 - 2.08)]; A = [((-L / 2 + 2.08, ya + .07, z), (0, ya + .07, z)), ((0, ya + .07, z), (L / 2 - 2.08, ya + .07, z)), ((-L / 2, yb - .07, z), (0, yb - .07, z)), ((0, yb - .07, z), (L / 2, yb - .07, z)), ((-L / 2, ya + .07, z), (-L / 2, yb - .07, z)), ((L / 2, ya + .07, z), (L / 2, yb - .07, z))]
    for a, b in A: up.append(rail(st, a, b, 1.12, 'bar', 'metal', gr, gap=.13, post=1.6)); up.append(beams([ar(*a) + [0, 0, .62]], [ar(*b) + [0, 0, .62]], .05, .02, 0, 'metal', gr))
    # roof added later
    X = np.linspace(-L / 2 + .15, L / 2 - .15, 8); zr = z + 2.45; ro = tc(st, '#b9b4a6', None, '#6b675c'); half = w / 2 + .35; prof = [(-half, 0), (-.62, .42), (.62, .42), (half, 0)]
    for x in X:
        for y in (ya + .07, yb - .07): up.append(rods([(x, y, z)], [(x, y, zr + .06)], .032, 8, 'metal', ro)); up.append(boxes([[x, y, z + .01]], [[.16, .14, .02]], 0, 'metal', ro))
        up.append(rods([(x, y0 + a[0], zr + a[1] - .03) for a in prof[:-1]], [(x, y0 + b[0], zr + b[1] - .03) for b in prof[1:]], .026, 7, 'metal', ro)); up.append(rods([(x, ya + .07, zr + .02)], [(x, yb - .07, zr + .02)], .018, 6, 'metal', ro))
    P_ = [(-half + .1, .02), (-1.1, .2), (-.5, .43), (.5, .43), (1.1, .2), (half - .1, .02)]; up.append(beams([(-L / 2, y0 + a, zr + b) for a, b in P_], [(L / 2, y0 + a, zr + b) for a, b in P_], .05, .05, 0, 'metal', ro)); rl = [tc(st, c, None, h_) for c, h_ in (('#7fa3a0', '#5c665f'), ('#8c9a96', '#655f52'), ('#6d918f', '#575a50'))]
    d_ = math.hypot(half - .62, .42); an = math.degrees(math.atan2(.42, half - .62)); up.append(corr(st, L + .6, d_ + .10, seed=3, tint=rl[0]).rot('x', an).mv(0, y0 - half - .06, zr + .03)); up.append(corr(st, L + .6, d_ + .10, seed=5, tint=rl[1]).rot('x', an).rot('z', 180).mv(0, y0 + half + .06, zr + .03)); up.append(corr(st, L + .64, 1.42, seed=4, tint=rl[2]).mv(0, y0 - .71, zr + .47))
    up += [fluor(st, 1.2, i != 1 if not Hh else (2 if i == 2 else 0)).rot('z', 0).mv(x, y0, zr + .38) for i, x in enumerate((-5.3, -1.8, 1.8, 5.3))]; up.append(rods([(-L / 2, y0 + .12, zr + .36)], [(L / 2, y0 + .12, zr + .36)], .012, 5, 'plastic', (.85, .85, .8)))
    # name board, banners, height bar
    f = ya - .05; bd = tc(st, '#1f5a49', None, '#3c4a40'); up.append(boxes([[0, f - .05, z + .52]], [[7.4, .08, .98]], .012, 'metal', bd)); up.append(bars([(-3.62, z + .08, 3.62, z + .11), (-3.62, z + .93, 3.62, z + .96)], f - .10, .02, 0, 'metal', (.9, .86, .7))); up.append(text(st, 'lamyai', .50, .03, 'metal', tc(st, '#f4eed6', None, '#9a9580')).mv(0, f - .09, z + .34)); hb = np.arange(-5.2, 5.2, .52); up.append(boxes([[x + .26, f - .02, z - .92] for x in hb], [.52, .05, .22], 0, 'metal', np.array([yel if i % 2 else ar(.09, .09, .09) for i in range(len(hb))]))); up.append(rods([(x, f - .02, z - .8) for x in (-4.6, 0, 4.6)], [(x, f + .2, z - .15) for x in (-4.6, 0, 4.6)], .012, 5, 'metal', (.4, .4, .4)))
    if not Hh: up += [vinyl(st, 9, 2.6, 1.0, 1).mv(5.0 - .1, f - .02, z + .55), vinyl(st, 4, 1.35, .9, 2).mv(-4.6, f - .02, z + .55)]
    else: up += [vinyl(st, 9, 2.6, 1.0, 1, ar(.55, .52, .45)).rot('y', 14).mv(5.0, f - .04, z + .3)]
    up += [vinyl(st, 5, 3.4, 1.0, 3).rot('z', 180).mv(-3.2, yb + .06, z + .55), vinyl(st, 9, 2.6, 1.0, 5).rot('z', 180).mv(2.6, yb + .06, z + .55)]
    o.append(sag(st, join(up), L - 2.2, .14, 4., 5.5, -L / 2 + 1.05, 2))
    # life at the foot: flower stall under one stair, hand cart and crates under the other, plants on the deck, cables
    xl, xr = -L / 2 + 1.05, L / 2 - 1.05; yy = ya - 2 * run - ld
    if st.lod < 2:
        for i in range(17 if not Hh else 9): k = i % 6; o.append(bucketflowers(st, 40 + i, .15 + .05 * g.random()).mv(xl - 1.45 - .36 * (i // 6) + .08 * g.random(), yy + 1.2 + k * .42 + .08 * g.random(), 0 if i // 6 < 2 else .0))
        o.append(_stall(st, 2.2, 1.0, 5, 0, um=True).rot('z', -90).mv(xl - 2.0, yy + 4.6, 0)) if not Hh else o.append(_stall(st, 2.2, 1.0, 5, 1).rot('z', -80).mv(xl - 2.0, yy + 4.6, 0)); q = yy + run + ld + .4; o.append(boxes([[xr + .3 * (i % 2), q + .5 * (i % 3), .17 + .30 * (i // 3)] for i in range(8)], [.46, .36, .28], .012, 'plastic', [tc(st, c, None, '#565247') for c in ('#3f6f9a', '#a83a2c', '#d8a640', '#3f8a5a')] * 2)); o.append(boxes([[xl, q + .9, .35], [xl + .1, q + 1.8, .25]], [[1.2, .8, .7], [.9, .6, .5]], .01, 'paper', tc(st, '#b98f5f', None, '#6b5a45')))
        o += [pot(st, .15, .24, i, .6, kind=(2, 3, 2)).mv(x, yb - .30, z) for i, x in enumerate((-5.6, -4.9, .6, 5.4))]
    o.append(cable(st, L + 1.2, z - .25, 3, 5 if not st.lod else 1, .4, 0).mv(-L / 2 - .6, yb + .55, 0)); o.append(boxes([[xl, y0 - .40, 1.9]], [[.36, .2, .5]], .01, 'metal', tc(st, '#8c9294'))); o.append(rods([(xl - .1, y0 - .37, 2.1)], [(xl - .1, y0 - .37, z - 1.0)], .018, 6, 'metal', (.6, .6, .58)))
    if Hh: o += [vines(st, L - 2, 3.0, 13, 5, True, size=.5).mv(-L / 2 + .6, ya - .15, z - 2.6), vines(st, 2.4, 5.6, 6, 6, size=.5).mv(xl - 1.2, ya - .12, 0), vines(st, L, 1.4, 9, 7, True, size=.5).mv(-L / 2, ya - .5, zr - 1.2), boxes([[(g.random() - .5) * 13, (g.random() - .5) * 5 + 2, .03] for _ in range(14)], [[.2 + .3 * g.random(), .15 + .2 * g.random(), .06] for _ in range(14)], .01, 'concrete', con * .7, rots('z', g.random(14) * 180))]
    return join(o).mv(0, .8, 0)
# ------------------------------------------------------------------ tiled roofs of free shape (used by the university, the station, the old wood market)
def tface(st, A, B, C, D, seed=0, m='rooftile', tint=(1, 1, 1), under='teakdark', ut=None, lift=.0, rows=ar(.30, .13, .10)):
    """one tiled roof plane: eave from A to B, upper edge from D to C (D above A). Courses run level from eave to eave; the underside is closed"""
    A, B, C, D = (np.asarray(q, float) for q in (A, B, C, D)); n0 = np.cross(B - A, (C + D) / 2 - (A + B) / 2); n0 = n0 / np.linalg.norm(n0); n0 = n0 * np.sign(n0[2] + 1e-9); S = np.linalg.norm((C + D) / 2 - (A + B) / 2); ex = st.pick(.204, .204, .34) * (1, 4, 12)[st.lod]; k = max(1, round(S / ex)); t = np.linspace(0, 1, k + 1)[:, None]; L = D + (A - D) * t; R = C + (B - C) * t; s = t[:, 0] * S
    p = strips(st, L[:-1], R[:-1], L[1:], R[1:], np.repeat(n0[None], k, 0), s[:-1], s[1:], seed, m, tint)
    if rows is not None and st.lod == 0 and m in ('rooftile', 'tilepale'):                               # shadow line under the lip of every course, so that the straight rows read from far away
        r = np.arange(1, k); u = nz((A - D)[None])[0]; a, b = L[r] + n0 * .030 + u * .012, R[r] + n0 * .030 + u * .012; q = quads(np.stack([a + n0 * .012, b + n0 * .012, b + u * .034, a + u * .034], 1), 'metal', None, np.asarray(tint) * rows); p = p + (q if normals(q)[0, 2] > 0 else q.flip())
    if under: e = n0 * (.05 + (.05 if st.k == 'H' else 0)); q = quads([[D - e, C - e, B - e, A - e]], under, None, (1, 1, 1) if ut is None else ut); p = p + (q if normals(q)[0, 2] < 0 else q.flip())
    return p
def skirt(st, R0, z0, R1, z1, seed=0, m='rooftile', tint=(1, 1, 1), hipt=None, hr=.12, sides=(0, 1, 2, 3), under='teakdark', ut=None, hm=None):
    """four tiled planes between the eaves rectangle R0 = (x0, y0, x1, y1) at z0 and the smaller R1 at z1, with capped hips"""
    a, b = rectp(*R0), rectp(*R1); o = []; V = lambda q, z: (*q, z)
    for i in sides: j = (i + 1) % 4; o.append(tface(st, V(a[i], z0), V(a[j], z0), V(b[j], z1), V(b[i], z1), seed + i, m, tint, under, ut))
    for i in range(4):
        if (i in sides or (i - 1) % 4 in sides) and hipt is not None: o.append(ridge(st, V(b[i], z1 + .04), V(a[i], z0 + .04), hr, hm or m, hipt))
    return join(o)
def gface(st, W, H, E, y0, y1, seed=0, m='rooftile', tint=(1, 1, 1), ut=None, rt=None, rr=.13, rm=None):
    """two planes of a gable roof along y (half width W, ridge H, eaves E), with ridge capping"""
    o = [tface(st, (-W, y1, E), (-W, y0, E), (0, y0, H), (0, y1, H), seed, m, tint, 'teakdark', ut), tface(st, (W, y0, E), (W, y1, E), (0, y1, H), (0, y0, H), seed + 1, m, tint, 'teakdark', ut)]
    if rt is not None: o.append(ridge(st, (0, y0, H + .04), (0, y1, H + .04), rr, rm or m, rt))
    return join(o)
# ------------------------------------------------------------------ Chiang Mai University: the long building with the double gable porch
# Photos (Commons, "Office Building" of the university, 2016): straight front, oblique from the left, end of the wing.
# - two storeys on a plinth hidden by a clipped hedge; ONE long roof of red-brown tiles, some 47 degrees steep, ridge far above the wall
# - cream concrete frame: thin upright fins every 4 m that run from the ground to the eaves and stand .6 m proud of the windows
# - between the fins, from below: low sashes, a thin shelf, three-light window, second shelf that carries the air conditioners, bare
#   spandrel, purple sill line, sashes with white glazing bars, dark transoms right under the eaves
# - middle block of small white-grey bricks with little upright slits, standing 3 m forward
# - TWO nested gables: broad white concrete bargeboards with a relief of curls, upturned white ears at the ends, square white
#   purlin heads, dark brown soffit; between them a tall five-light window with white posts, frosted blue-green panes, clear ones at the foot
# - flat concrete canopy on slim white pillars, its wings taper upwards; black rain runs over the fascia; steel frame and lightning rods on top
# - teak doors with a carved name board, stone steps; stone lamp blocks with arched legs on the lawn
# - ends of the wings: small white gable over a tiled skirt, seven tall windows and twice six little square holes
def cboard(st, W, H, E, y, dep=.92, t=.20, tint=None, ear=.5, seed=0):
    """concrete bargeboards of a gable with raised lip, curls and upturned ears"""
    tint = tc(st, '#f1efe6', None, '#8f8d82') if tint is None else tint; k = (H - E) / W; an = math.degrees(math.atan(k)); c = math.cos(math.radians(an)); dz = dep / c; o = []; Ls = math.hypot(W, H - E)
    for s in (-1, 1):
        P = [(0, H), (s * (W - .42), E + .42 * k), (s * (W - .10), E + .42 * k * .35), (s * (W + .10), E + .15 + ear * .75), (s * (W + .16), E + .12), (s * (W + .02), E - .30), (s * (W - .30), E - .30 - .05), (0, H - dz)]
        P = P if s > 0 else P[::-1]; o.append(prism(P, t, .015, 'paint').tint(tint).mv(0, y, 0))
        if st.lod > 1: continue
        u = ar(s * c, 0, -math.sin(math.radians(an))); n = ar(s * math.sin(math.radians(an)), 0, c); a = ar(0, y - t / 2, H); o.append(beams([a - n * .05 + u * .05], [a - n * .05 + u * (Ls - .55)], .09, .10, .01, 'paint', tint, up=n)); o.append(beams([a - n * .24 + u * .25], [a - n * .24 + u * (Ls - .5)], .035, .03, 0, 'paint', tint, up=n)); o.append(beams([a - n * (dep - .06) + u * (dep * k + .1)], [a - n * (dep - .06) + u * (Ls - .4)], .06, .10, .01, 'paint', tint, up=n))
        if st.lod == 0:
            m = int((Ls - 1.5) / .62); th = np.linspace(-.3, 3.6, 9); r = np.linspace(.13, .055, 9); cu = sweep(np.c_[r * np.cos(th), 0 * th, r * np.sin(th)], rect(.03, .032, .006), 'paint', up=(0, 1, 0)); li = boxes([[.30, 0, .10]], [[.36, .03, .03]], 0, 'paint'); unit = (cu + li).rot('y', an); unit = unit if s > 0 else unit.sc(-1, 1, 1); o.append(arr(unit, None, ar(*[a - n * .52 + u * (.95 + i * .62) - [0, .012, 0] for i in range(m)]), None, np.broadcast_to(np.asarray(tint, float) * .97, (m, 3))))
    return join(o)
def purlins(st, W, H, E, y0, y1, Q=(.34, .66, .93), dep=.92, tint=None, w=.24, h=.42, m='paint'):
    """heads of the purlins that carry a bargeboard, at the shares Q of the slope and at the ridge"""
    k = (H - E) / W; c = math.cos(math.atan(k)); z = lambda x: H - k * x - .16 - h / 2; X = [0.] + [s * W * q for q in Q for s in (-1, 1)]; return boxes([[x, (y0 + y1) / 2, z(abs(x)) - (.12 if x == 0 else 0)] for x in X], [[w, abs(y1 - y0), h]] * len(X), .02, m, tc(st, '#f1efe6', None, '#8f8d82') if tint is None else tint)
def lampblock(st, seed=0):
    """stone block with arched legs on the lawn, .62 m wide, .95 m high"""
    t = tc(st, '#dedbd0', None, '#8d8b7e'); o = [loft([(.31, 0), (.34, .02), (.34, .07), (.29, .10)], 'square', b=.04, m='stone', cap=True).tint(t), loft([(.30, .78), (.34, .82), (.34, .90), (.30, .95)], 'square', b=.05, m='stone').tint(t)]; o += [boxes([[a * .21, b * .21, .44] for a in (-1, 1) for b in (-1, 1)], [.17, .17, .74], .03, 'stone', t)]
    P = np.r_[[(-.26, .80), (-.26, .50)], np.c_[.13 * np.cos(np.linspace(np.pi, 0, 7)), .50 + .18 * np.sin(np.linspace(0, np.pi, 7))], [(.26, .50), (.26, .80)]]; f = prism(P[::-1], .06, .008, 'stone').tint(t); o += [f.mv(0, s * .25, 0) for s in (-1, 1)] + [f.rot('z', 90).mv(s * .25, 0, 0) for s in (-1, 1)]; o.append(boxes([[0, 0, .45]], [[.24, .24, .7]], 0, 'stone', t * .35)); return join(o)
@asset('CMU_Faculty', 'Chiang Mai University', 'อาคารเรียนรวม มหาวิทยาลัยเชียงใหม่')
def cmu_faculty_(st):
    """long university building with the double gable porch"""
    g = RNG(41); Hh = st.k == 'H'; o = []; cr = tc(st, '#ebe5d2', None, '#8f8c7e'); wh = tc(st, '#f3f1e9', None, '#928f84'); bk = tc(st, '#dadad8', None, '#85837c'); fr = tc(st, '#e6e3d6', None, '#7c7a70'); dkf = tc(st, '#3a3c3b', None, '#2a2a27'); rt = st.pick(ar(.66, .50, .58), hexc('#8f8a80'), 1.); pu = tc(st, '#6d5673', None, '#4d4650'); hp = tc(st, '#e9e5d8', None, '#9a968a')
    Lx, cb, D, ze, zr, W = 21.8, 5.2, 6.2, 8.95, 17.0, 7.5; nb = 4; bw = (Lx - cb) / nb; k = (zr - ze) / W; un = tw(st, '#6d5644', None, '#4a4038')
    # ---- long walls
    def longwall(n, x0, seed, bay=bw, busy=1.):
        r = RNG(seed); L = n * bay; H1 = []; q = []; hs = []; ht = []; us = []; ut = []; f = .20
        for i in range(n): a, c = x0 + i * bay + f, x0 + (i + 1) * bay - f; hs.append((a, 2.05, c, 3.55)); ht.append((a, 3.95, c, 5.15)); us.append((a, 6.72, c, 8.02)); ut.append((a, 8.06, c, 8.88))
        q.append(wall(st, L, 9.05, hs + ht + [(a, b, c, 8.88) for a, b, c, e in us], 'paint', .16, cr, x0=x0, dirt=.6, seed=seed)); q.append(wins(st, hs, .10, 6, (), .06, .06, seed=seed + 1, kind='ward', tint=fr, open_=.55, broken=st.pick(0, .3, 0), gl=.62)); q.append(wins(st, ht, .10, 3, (), .08, .06, seed=seed + 2, kind='office', tint=fr, gl=.45, broken=st.pick(0, .25, 0), lit=(int(r.integers(n)),) if st.k == 'N' and r.random() < .5 else (), glow=glows(st))); q.append(wins(st, us, .10, 6, (.5,), .06, .06, seed=seed + 3, kind='office', tint=fr, open_=.12, gl=.62, broken=st.pick(0, .3, 0))); q.append(wins(st, ut, .10, 3, (), .08, .06, seed=seed + 4, kind='office', tint=fr, gl=.32, broken=st.pick(0, .2, 0)))
        q.append(bars([(x0 + i * bay + f, z, x0 + (i + 1) * bay - f, z + h) for i in range(n) for z, h in ((3.66, .11), (5.24, .13))], -.62, .62, .012, 'paint', cr * .98)); q.append(bars([(x0 + i * bay + f, 6.62, x0 + (i + 1) * bay - f, 6.69) for i in range(n)], -.05, .06, .006, 'paint', pu)); q.append(bars([(a, 5.42, a + .02, 6.6) for a in [x0 + (i + s) * bay for i in range(n) for s in (.34, .66)]], -.004, .01, 0, 'paint', cr * .7))
        X = x0 + np.arange(n + 1) * bay; q.append(boxes(np.c_[X, np.full(n + 1, -.34), np.full(n + 1, 4.5)], [.30, .74, 9.0], .02, 'paint', wh)); rr = RNG(seed + 9); m = 3 * (n + 1); xx = np.repeat(X, 3) + (rr.random(m) - .5) * .2; q.append(drip(st, xx, 8.6 - rr.random(m) * 4, .4 + 1.4 * rr.random(m), .06 + .08 * rr.random(m), 'paint', .30, seed).mv(0, -.712, 0))
        for i in range(n):
            u = r.random()
            for j in range((1 if u < .5 else 2) if u < .88 * busy else 0): q.append(ac(st, seed + i * 3 + j).sc(1.12).mv(x0 + (i + .30 + .38 * j + .08 * r.random()) * bay, -.02, 5.38)); q.append(rods([(x0 + (i + .30 + .38 * j) * bay + .5, -.05, 5.6)], [(x0 + (i + .30 + .38 * j) * bay + .5, -.05, 6.7)], .02, 5, 'plastic', (.85, .85, .8)))
        if Hh or st.lod == 0: m = n * 5; q.append(cards(np.c_[x0 + r.random(m) * L, -.1 - .4 * r.random(m), np.where(r.random(m) < .5, 3.80, 5.40)], r.integers(0, 2, m), np.c_[r.random(m) * 360, np.full(m, -80.), r.random(m) * 360], np.full(m, .22), r, (.75, .5, .3)))    # dry leaves on the shelves
        return join(q)
    for s, x0 in ((0, -Lx), (1, cb)): o.append(longwall(nb, x0, 50 + s * 20).mv(0, -D, 0))
    o.append(longwall(10, -Lx, 90, 2 * Lx / 10, .8).rot('z', 180).mv(0, D, 0)); o.append(boxes([[0, 0, .2]], [[2 * Lx + .3, 2 * D + .3, .4]], .02, 'concrete', tw(st, '#b5b1a6')))
    # ---- ends of the wing
    for s in (-1, 1):
        xs = np.linspace(4.1, 8.3, 8); hu = [(a + .07, 5.9, b - .07, 8.3) for a, b in zip(xs[:-1], xs[1:])]; hl = [(a + .07, 2.0, b - .07, 4.3) for a, b in zip(xs[:-1], xs[1:])]; sq = [(x + i * .72, z, x + i * .72 + .36, z + .36) for x in (1.0, 9.3) for i in range(3) for z in (6.6, 7.35)]; q = wall(st, 2 * D, 9.05, hu + hl + sq, 'paint', .30, cr, seed=70 + s, dirt=.9); q += wins(st, hu, .16, 2, (.42,), .06, .06, seed=71 + s, kind='office', tint=fr, gl=.7, broken=st.pick(0, .3, 0)) + wins(st, hl, .16, 2, (.42,), .06, .06, seed=73 + s, kind='office', tint=fr, gl=.7) + rooms(sq, .28, .3); q += (q + boxes([[x, -.10, 5.2] for x in xs], [.10, .30, 6.6], .015, 'paint', wh) + bars([(xs[0], z, xs[-1], z + .10) for z in (1.92, 4.36, 5.80, 8.32)], -.26, .30, .01, 'paint', wh) + pipe(st, 12.0, .3, 8.8))
        o.append(edge(q, (-Lx, D), (-Lx, -D)) if s < 0 else edge(q, (Lx, -D), (Lx, D)))
    # ---- great roof: skirt with hips at the ends, gablets on top
    xe, zg = Lx + 1.25, 12.7; a_ = (zg - ze) / k; xi = xe - a_; yi = W - a_; o.append(skirt(st, (-xe, -W, xe, W), ze, (-xi, -yi, xi, yi), zg, 11, tint=rt, hipt=hp, hr=.15, ut=un, hm='paint')); xo = xi + .75; o += [tface(st, (-xo, -yi, zg), (xo, -yi, zg), (xo, 0, zr), (-xo, 0, zr), 21, tint=rt, ut=un), tface(st, (xo, yi, zg), (-xo, yi, zg), (-xo, 0, zr), (xo, 0, zr), 22, tint=rt, ut=un), ridge(st, (-xo, 0, zr + .05), (xo, 0, zr + .05), .17, 'paint', hp)]
    for s in (-1, 1):
        q = prism([(-yi + .1, 0), (yi - .1, 0), (0, (yi - .1) * k)], .10, .005, 'paint').tint(cr) + bars([(x - .01, .05, x + .01, (yi - abs(x)) * k - .2) for x in (-2, -1, 0, 1, 2)], -.056, .01, 0, 'paint', cr * .7) + bars([(-yi, -.02, yi, .14)], -.10, .12, .01, 'paint', wh); q = q + boxes([[0, -.35, (yi - .1) * k - .75]], [[.2, .7, .36]], .02, 'paint', wh); q += join([prism([(0, yi * k + .14), (e * (yi + .15), -.05), (e * (yi - .20), -.05), (0, yi * k - .36)][::e], .14, .012, 'paint').tint(wh).mv(0, -.72, 0) for e in (-1, 1)]); o.append(q.rot('z', 90 * s).mv(s * xi, 0, zg))
    # gutters and rafters' ends under the eaves
    n = int(2 * Lx / (.62 * (1, 3, 9)[st.lod])); X = np.linspace(-Lx - .6, Lx + .6, n)
    for s in (-1, 1): o.append(beams(np.c_[X, np.full(n, s * (W - .08)), np.full(n, ze - .10)], np.c_[X, np.full(n, s * (D - .1)), np.full(n, ze - .10 + (W - D) * k)], .07, .12, 0, 'teakdark', un * 1.1)); o.append(beams([(-xe, s * (W - .02), ze - .03)], [(xe, s * (W - .02), ze - .03)], .05, .16, 0, 'teakdark', un * .9))
    for s in (-1, 1): o.append(beams([(s * (xe - .02), -W, ze - .03)], [(s * (xe - .02), W, ze - .03)], .05, .16, 0, 'teakdark', un * .9))
    # ---- middle block of small bricks
    yb = -D - 3.0; Go = (7.0, 15.7, 8.6); kg = (Go[1] - Go[2]) / Go[0]; hz = 6.4; dr = (-2.45, .72, 2.45, 4.55); sl = [(s * x - .17, 5.45 + .0, s * x + .17, 6.12) for s in (-1, 1) for x in (3.35, 3.95, 4.55)] + [(s * x - .15, z, s * x + .15, z + .5) for s in (-1, 1) for x in (3.6, 4.2) for z in (1.5, 3.6)]
    def brickface(w, z0, z1, H=(), x0=0., seed=0, tri=None):
        q = [wall(st, w, z1 - z0, H, 'paint', .22, bk, x0=x0, z0=z0, dirt=.8, seed=seed)] if tri is None else []
        if st.lod == 0:
            r = RNG(seed + 3); m = int(w * (z1 - z0) * 5.0); C = np.c_[x0 + .15 + np.round(r.random(m) * (w - .3) / .11) * .11, np.full(m, -.002), z0 + .05 + np.round(r.random(m) * (z1 - z0 - .1) / .078) * .078]; ok = np.ones(m, bool)
            for a, b, c, e in H: ok &= ~((C[:, 0] > a - .16) & (C[:, 0] < c + .16) & (C[:, 2] > b - .06) & (C[:, 2] < e + .06))
            if tri is not None: ok &= C[:, 2] < tri(np.abs(C[:, 0])) - .1
            C = C[ok]; q.append(boxes(C, [.215, .020, .062], .003, 'paint', bk * st.tints(len(C), .10, .01), grain=0)); zz = np.arange(z0 + .312, z1, .312); q.append(bars([(x0, z - .006, x0 + w, z + .006) for z in zz], -.002, .004, 0, 'paint', bk * .80)) if tri is None and not len(H) else None
        return join(q)
    q = brickface(2 * cb, 0, hz, [dr] + sl, -cb, 5); q += rooms(sl, .20, .4) + bars([r_ for a, b, c, e in sl for r_ in ((a - .06, b - .06, c + .06, b), (a - .06, e, c + .06, e + .06), (a - .06, b, a, e), (c, b, c + .06, e))], -.05, .09, .006, 'paint', wh); top = lambda x: Go[1] - kg * x - .25
    P = [(-cb, hz), (cb, hz), (cb, top(cb)), (0, top(0)), (-cb, top(cb))]; q += prism(P, .2, .003, 'paint').tint(bk).mv(0, .1, 0) + brickface(2 * cb, hz, 14.5, (), -cb, 6, top); o.append(q.mv(0, yb, 0))
    for s in (-1, 1): o.append(edge(brickface(3.0, 0, 9.4, (), 0, 7 + s) + pipe(st, 2.55, .2, 8.4, .05), *(((cb, yb), (cb, -D)) if s > 0 else ((-cb, -D), (-cb, yb)))))
    # outer gable
    yo = yb - .95; o.append(gface(st, *Go, yo + .1, .5, 31, tint=rt, ut=un, rt=hp, rm='paint', rr=.15)); o.append(cboard(st, *Go, yo, 1.0, .22, wh)); o.append(purlins(st, *Go, yo + .1, yb + .05, (.42, .74, .97), tint=wh))
    # inner gable with the great window
    Gi = (4.85, 13.5, 8.45); ki = (Gi[1] - Gi[2]) / Gi[0]; yw = yb - .75; yi_ = yb - 2.15; o.append(gface(st, *Gi, yi_ + .1, yb + .1, 41, tint=rt, ut=un, rt=hp, rm='paint', rr=.14)); o.append(cboard(st, *Gi, yi_, .95, .22, wh)); o.append(purlins(st, *Gi, yi_ + .1, yw + .1, (.40, .70, .98), tint=wh))
    hw = 2.80; z0 = 5.62; zt = lambda x: Gi[1] - ki * abs(x) - .30; X = np.linspace(-hw, hw, 6); pn = []; clear = []; bars_ = []
    for i in range(5):
        a, b = X[i] + .10, X[i + 1] - .10; lv = [z0, 7.15, 9.1, 11.0]; mid_ = 0. if i == 2 else None
        for z_, zn in zip(lv, lv[1:] + [99]):
            if z_ >= min(zt(a), zt(b)) - .15 and z_ >= max(zt(a), zt(b)) - .15: continue
            tp = [(b, min(zn, zt(b))), (a, min(zn, zt(a)))]; tp = [(b, max(tp[0][1], z_ + .01)), (a, max(tp[1][1], z_ + .01))]; Q = [(a, z_), (b, z_), *tp]
            if mid_ is not None and zn > zt(a): Q = [(a, z_), (b, z_), (b, zt(b)), (0, zt(0)), (a, zt(a))]
            (clear if z_ == z0 else pn).append(Q); L_ = Q + Q[:1]; bars_ += [((x0_, yw + .10, za), (x1_, yw + .10, zb)) for (x0_, za), (x1_, zb) in zip(L_[:-1], L_[1:])]
    for Q in pn: p = ngon(np.c_[[q_[0] for q_ in Q], np.full(len(Q), yw + .14), [q_[1] for q_ in Q]], 'glass'); p = p if normals(p)[:, 1].sum() < 0 else p.flip(); o.append(p.tint(tc(st, '#a9c4c4', None, '#6d7a74') * (.92 + .16 * g.random())) if not Hh or g.random() > .3 else rooms([(Q[0][0], Q[0][1], Q[1][0], Q[2][1])], yw + .16, .5))
    o.append(wins(st, [(Q[0][0], Q[0][1], Q[1][0], Q[2][1]) for Q in clear], yw + .08, 1, (), .05, .05, seed=6, kind='office', tint=dkf, gl=.5)); a_b = np.array(bars_); o.append(beams(a_b[:, 0], a_b[:, 1], .06, .07, 0, 'metal', dkf, up=(0, 1, 0)))
    o.append(boxes([[x, yw, (z0 + zt(x)) / 2 - .05] for x in X], [[.17 if 0 < i < 5 else .26, .42, zt(x) - z0 + .1] for i, x in enumerate(X)], .02, 'paint', wh)); o += [beams([(s * hw, yw - .04, zt(hw) - .16), ], [(0, yw - .04, zt(0) - .16)], .30, .30, .01, 'paint', cr, up=(0, 1, 0)) for s in (-1, 1)]; o.append(boxes([[0, yb - .35, 5.50]], [[2 * hw + .3, 1.0, .24]], .01, 'paint', wh)); o += [boxes([[s * hw, yb - .36, (z0 + zt(hw)) / 2]], [[.10, .80, zt(hw) - z0]], .01, 'paint', wh * .95) for s in (-1, 1)]
    # ---- doors and steps
    yd = yb + 1.5; wt = tw(st, '#a8642e', None, '#5d4632'); o += [boxes([[s * 2.5, (yb + yd) / 2 + .1, 2.65]], [[.12, 1.5, 3.9]], .01, 'paint', bk * .8) for s in (-1, 1)]; o.append(boxes([[0, (yb + yd) / 2, .40]], [[4.9, 1.7, .72]], .01, 'stone', tw(st, '#a9a294'))); o.append(boxes([[0, (yb + yd) / 2, 4.58]], [[4.9, 1.5, .06]], 0, 'teakdark', un)); X = [-2.45, -1.5, -.62, .62, 1.5, 2.45]
    o.append(beams([(x, yd, .72) for x in X], [(x, yd, 4.55) for x in X], .16, .14, .01, 'teak', wt)); o.append(boxes([[0, yd, z] for z in (.80, 3.62, 4.47)], [[4.9, .16, h] for h in (.12, .14, .14)], .01, 'teak', wt)); o.append(boxes([[0, yd - .05, 4.05]], [[2.1, .06, .62]], .015, 'teak', wt * 1.05)); o += [text(st, 'office', .19, .015, 'gilt', tw(st, '#ffffff')).mv(0, yd - .08, 4.08), text(st, 'officeen', .13, .012, 'gilt', tw(st, '#ffffff')).mv(0, yd - .08, 3.86)]
    o.append(wins(st, [(X[i] + .08, .86, X[i + 1] - .08, 3.54) for i in (0, 1, 3, 4)] + [(-2.35, 3.70, -1.2, 4.40), (1.2, 3.70, 2.35, 4.40)], yd - .02, 1, (), .07, .05, seed=8, kind='shop', tint=wt * .9, m='teak', gl=.45)); o.append(rooms([(X[2], .74, X[3], 3.54)], yd + .05, 2.2, (.13, .10, .08))); n = 5; o.append(boxes([[0, yb - .1 - (n - i) * .17, (i + .5) * .74 / n] for i in range(n)], [[5.4 + .0 * i, (n - i) * .34 + .3, .74 / n] for i in range(n)], .012, 'stone', tw(st, '#9a9385'), grain=0))
    # ---- canopy
    y0, y1 = yb - 6.6, yb - .05; sec = [(-4.9, 5.24), (-3.42, 4.72), (3.42, 4.72), (4.9, 5.24), (4.9, 5.38), (-4.9, 5.38)]; o.append(prism(sec, y1 - y0, .012, 'paint').tint(wh).mv(0, (y0 + y1) / 2, 0)); o.append(boxes([[0, y0 - .03, 5.06]], [[6.9, .14, .70]], .012, 'paint', wh)); o.append(slab(ar((-4.8, y0 + .1), (4.8, y0 + .1), (4.8, y1), (-4.8, y1)), 5.385, 'concrete', (.72, .72, .66))); r = RNG(77); m = 46; o.append(drip(st, (r.random(m) - .5) * 6.8 * np.where(r.random(m) < .5, 1, .55), np.full(m, 5.41), .12 + .42 * r.random(m) ** 1.5, .10 + .32 * r.random(m), 'paint', .85, 78).mv(0, y0 - .102, 0)); o += [bars([(-3.42, 4.52, -3.10, 4.74), (3.10, 4.52, 3.42, 4.74)], y0 + .2, y1 - y0 - .3, .01, 'paint', cr) + boxes([[0, y, 4.62] for y in np.linspace(y0 + .9, y1 - .5, 4)], [6.3, .22, .22], .01, 'paint', cr)]
    for x, y in ((-3.05, y0 + .55), (3.05, y0 + .55), (-3.05, yb - 1.75), (3.05, yb - 1.75)):
        o.append(boxes([[x, y, 2.3], [x, y, .16], [x, y, .36], [x, y, 3.92], [x, y, 4.50]], [[.34, .34, 4.6], [.56, .56, .32], [.44, .44, .10], [.40, .40, .09], [.44, .44, .12]], .018, 'paint', wh)); o.append(boxes([[x, y - .2, 3.65]], [[.2, .10, .14]], .01, 'metal', (.2, .2, .2)))
    o += [boxes([[s * 3.05, yb - 1.1, .30]], [[.7, 2.0, .6]], .02, 'paint', wh) for s in (-1, 1)]; o += [bush(st, .8, .7, 1.2, 9 + s, (0, 1), .3).mv(s * 3.9, yb - .7, 0) for s in (-1, 1)]
    if st.lod < 2: sx = [-1.1, .55, 1.25, 1.55]; o.append(rods([(x, y0 + 2.0, 5.38) for x in (-1.6, -1.05, 1.0, 1.5)], [(x, y0 + 2.0, z) for x, z in zip((-1.6, -1.05, 1.0, 1.5), (7.7, 7.9, 7.9, 7.7))], .022, 6, 'steel')); o.append(rods([(x, y0 + 1.9, 5.38) for x in (-.62, .62)], [(x, y0 + 1.9, 7.2) for x in (-.62, .62)], .035, 7, 'metal', (.85, .85, .85))); o.append(rods([(-.62, y0 + 1.9, z) for z in (5.9, 6.3, 6.75, 7.2)], [(.62, y0 + 1.9, z) for z in (5.9, 6.3, 6.75, 7.2)], .028, 7, 'metal', (.85, .85, .85))); o.append(rods([(-1.6, y0 + 2.0, z) for z in (5.75, 6.1)], [(1.5, y0 + 2.0, z) for z in (5.75, 6.1)], .018, 6, 'steel')); o.append(boxes([[3.75, y0 - .05, 5.55]], [[.36, .12, .12]], .02, 'metal', (.9, .9, .9)))
    # ---- hedge, drive, blocks and small boards
    for s in (-1, 1): L = Lx - cb - .4; o.append(hedge(st, L, .8, st.pick(1.9, 2.5, 1.9), 60 + s, .10, (0, 0, 1), st.pick(1, .8, 1)).mv(s * (cb + .6 + L / 2), -D - 1.75, 0)); o.append(lampblock(st).mv(s * 4.2, y0 - 1.3, 0)); o.append(lampblock(st).mv(s * 10.2, y0 + 1.6, 0)); o.append(boxes([[s * 10.6, -D - 2.9, .75], [s * 10.6 - .4, -D - 2.86, .35], [s * 10.6 + .4, -D - 2.86, .35]], [[1.0, .05, .5], [.05, .05, .7], [.05, .05, .7]], .006, 'metal', pu * .8))
    p = join(o)
    if Hh: p = p + vines(st, 14, 8.6, 9, 3, dens=.8, size=.7).mv(-Lx, -D - .9, 0) + vines(st, 9, 5, 6, 4, True, dens=.8, size=.6).mv(6, -D - .85, 3.6) + bush(st, 3, 2, 1.3, 5, (0, 1, 2), .5).mv(6.5, y0 - .5, 0) + bush(st, 2, 2, .9, 6, (2, 2), .5).mv(-6, y0 + 1, 0)
    if Hh: p = p + fluor(st, 1.4, 2).mv(3., -13.1, 4.51) + nightlamp(st, 1.2).mv(1.2, -13.4, ontop(p, 1.2, -13.4))
    return p.mv(0, 4.6, 0)
# ------------------------------------------------------------------ Sala Tham
# Photos (Commons): front over the red bridge, corner from below, side through the trees.
# - assembly hall with its LONG side to the front, raised on a white lower storey; one walks in level over a RED BRIDGE: orange glazed tiles,
#   three thick round rails, round posts with golden lotus buds, five steps at its end
# - white walls with flat strips, bright red panelled doors: six leaves in the middle, a pair on either side, small square red shutters at the ends
# - red name board with gold letters over the middle door
# - all round a low skirt of small orange tiles, red fascia, white hips with curled ends, dark naga brackets, brass lanterns
# - above it a WHITE CLERESTORY with a row of some twenty little golden pointed windows
# - steep roof in two steps along x (higher middle, lower ends), every slope split once by a red band; white ridge and verges
# - red bargeboards with flame leaves and slender red chofas; the gable ends are plain white
# - terrace with a white balustrade of flat slats on posts, streaked with black; red lattice openings and arches below
def tierroof(st, W, H, E, hx, rt, wh, rd, seed=0, split=.40, over=.0, fin=1.7, un=None, ends=True, gab=True, m='rooftile'):
    """steep roof along x from -hx to hx: two layers with a red band between, white verges and ridge, red bargeboards with chofas on both ends"""
    k = (H - E) / W; xs = W * split; zs = H - k * xs; o = []; un = tw(st, '#5f3a2c', None, '#443a31') if un is None else un
    for s, sd in ((1, 0), (-1, 7)):
        a, b = (-hx, hx) if s < 0 else (hx, -hx); o.append(tface(st, (a, s * xs, zs), (b, s * xs, zs), (b, 0, H), (a, 0, H), seed + sd, m, rt, 'teakdark', un)); y0 = xs - .30; z0 = H - k * y0 - .34; yE = W; zE = z0 - (yE - y0) * k * .94; o.append(tface(st, (a, s * yE, zE), (b, s * yE, zE), (b, s * y0, z0), (a, s * y0, z0), seed + sd + 1, m, rt, 'teakdark', un))
        for y, z, h in ((xs - .02, zs - .05, .26), (yE - .02, zE - .05, .30)): o.append(boxes([[0, s * y, z]], [[2 * hx, .09, h]], .01, 'lacquer', rd))
        for e in (-1, 1):                                                      # white verges on the tiles
            for p, q in (((0, H), (xs, zs)), ((y0, z0), (yE, zE))): o.append(beams([(e * (hx - .12), s * p[0], p[1] + .07)], [(e * (hx - .12), s * q[0], q[1] + .07)], .24, .10, .015, 'paint', wh))
    o.append(ridge(st, (-hx, 0, H + .06), (hx, 0, H + .06), .17, 'paint', wh)); o.append(boxes([[0, 0, H + .02]], [[2 * hx, .30, .22]], .03, 'paint', wh))
    if ends:
        cu = np.c_[np.linspace(0, xs, 7), np.linspace(H, zs, 7)] + [0, .06]; cl = np.c_[np.linspace(y0, W, 8), np.linspace(z0, zE, 8)] + [0, .06]
        for e in (-1, 1):
            g_ = join([K.barge(st, cu, 0, 'lacquer', .30, True, seed + 3, True, None), K.barge(st, cl, 0, 'lacquer', .30, True, seed + 4, True, None)]); g_ = g_ + g_.sc(-1, 1, 1); c = K.chofa(st, fin, 'lacquer').mv(0, -.05, H + .10); o.append((g_ + c).tint(rd).rot('z', 90 * e).mv(e * (hx + .02), 0, 0))
            if gab: P = [(-W + .45, zE + .1), (W - .45, zE + .1), (y0 - .05, z0 - .12), (xs - .1, zs - .05), (0, H - .15), (-xs + .1, zs - .05), (-y0 + .05, z0 - .12)]; o.append(prism(P, .12, .004, 'paint').tint(wh).rot('z', 90 * e).mv(e * (hx - .75), 0, 0))
    return join(o)
def lotusbud(st, r=.11):
    return lathe([(r * .9, 0), (r * .95, r * .35), (r * .55, r * .55), (r * .62, r * .9), (r * 1.25, r * 1.7), (r * 1.32, r * 2.3), (r * .9, r * 3.2), (r * .30, r * 4.0), (.002, r * 4.7)], st.n(16, 7), 'gilt', cap=False)
def redrail(st, A, B, z, rd, gap=2.4, h=1.12, zb=None):
    """thick red rails with lotus posts between two plan points"""
    A, B = ar(*A), ar(*B); zb = z if zb is None else zb; L = np.linalg.norm(B - A); n = max(1, round(L / gap)); t = np.linspace(0, 1, n + 1); P = np.c_[A + (B - A) * t[:, None], z + (zb - z) * t]; u = ar(0, 0, 1); o = [rods(P[:-1] + u * q, P[1:] + u * q, .075, st.n(14, 6), 'metal', rd) for q in (.34, .68, 1.02)]; m = lathe([(.17, 0), (.17, .06), (.135, .10), (.135, h), (.14, h + .02), (.14, h + .07)], st.n(20, 7), 'metal').tint(rd) + lotusbud(st, .13).mv(0, 0, h + .07); return join(o) + arr(m, None, P)
def slatrail(st, A, B, z, wh, seed=0, h=.92):
    """white balustrade of flat slats between square posts"""
    A, B = ar(*A), ar(*B); L = float(np.linalg.norm(B - A)); n = max(1, round(L / 3.0)); X = np.linspace(0, L, n + 1); o = [boxes([[x, 0, z + .56] for x in X], [.30, .30, 1.12], .02, 'paint', wh), boxes([[x, 0, z + 1.15] for x in X], [.40, .40, .10], .02, 'paint', wh), bars([(0, z + h - .10, L, z + h)], -.11, .22, .015, 'paint', wh), bars([(0, z + .04, L, z + .14)], -.09, .18, .01, 'paint', wh)]
    if st.lod < 2: m = max(2, int(L / (.17 * (1, 2.5)[st.lod]))); x = (np.arange(m) + .5) * L / m; o.append(boxes(np.c_[x, np.zeros(m), np.full(m, z + .48)], [.095 * (1, 2.2)[st.lod], .05, .70], .008, 'paint', wh)); g = RNG(seed); m = int(L * 2.5); o.append(drip(st, g.random(m) * L, np.full(m, z + h), .06 + .06 * g.random(m), .1 + .3 * g.random(m), 'paint', .75, seed).mv(0, -.112, 0))
    return edge(join(o), A, B)
def reddoor(st, w, h, n, rd, seed=0):
    """panelled leaves, n side by side, in a moulded frame; x centred, back at y=0"""
    o = [bars([(-w / 2 - .14, 0, -w / 2, h + .14), (w / 2, 0, w / 2 + .14, h + .14), (-w / 2, h, w / 2, h + .14)], -.10, .12, .015, 'paint', rd * .9)]; b = w / n; k = 4; zz = np.linspace(.12, h - .08, k + 1); o.append(bars([(-w / 2 + i * b + .008, .02, -w / 2 + (i + 1) * b - .008, h - .01) for i in range(n)], -.02, .05, .006, 'paint', rd)); o.append(bars([(-w / 2 + i * b + .10, zz[j] + .04, -w / 2 + (i + 1) * b - .10, zz[j + 1] - .04) for i in range(n) for j in range(k)], -.045, .03, .014, 'paint', rd * 1.04)); o.append(rods([(x, -.05, 1.15) for x in (-.09, .09)], [(x, -.12, 1.15) for x in (-.09, .09)], .03, 8, 'bronze')); return join(o)
_EL = {}
def stoneelephant(st, H=2.2, sit=False, m='stone', tint=None):
    """whole elephant carved in grey stone, trunk raised, a lotus on its tip; looks to -y, back of the head about .85 H. sit: sitting on its haunches"""
    key = (st.k, st.lod, sit, m)
    if key not in _EL:
        if not sit: B = [(D.chain([(0, .46, .565), (0, .12, .575), (0, -.16, .60)], [.215, .238, .205]), .07), (D.chain([(0, -.18, .66), (0, -.36, .76)], [.16, .14]), .08), (D.ell((0, -.43, .79), (.145, .155, .165)), .06), (D.ell((0, -.36, .925), (.10, .11, .06)), .05)]; ty = 0.; tz = 0.; L_ = [(D.chain([(.125, -.17, .48), (.130, -.19, .24), (.130, -.20, .045)], [.105, .080, .090]), .05), (D.chain([(.130, .42, .50), (.130, .47, .26), (.130, .44, .045)], [.125, .082, .092]), .06)]
        else: B = [(D.chain([(0, .30, .24), (0, .08, .42), (0, -.10, .56)], [.245, .235, .190]), .08), (D.ell((0, -.24, .77), (.140, .150, .160)), .08), (D.ell((0, -.18, .90), (.095, .10, .055)), .05)]; ty = .19; tz = -.02; L_ = [(D.chain([(.115, -.13, .46), (.125, -.22, .22), (.125, -.25, .04)], [.100, .072, .085]), .05), (D.chain([(.17, .26, .20), (.215, .02, .20), (.20, -.10, .055)], [.135, .115, .078]), .05)]
        T_ = np.array([(0, -.56, .74), (0, -.68, .655), (0, -.80, .665), (0, -.885, .77), (0, -.88, .90), (0, -.80, 1.0), (0, -.715, 1.035)]) + [0, ty, tz]; B.append((D.chain(T_, [.088, .076, .066, .058, .050, .043, .036]), .05)); B.append((D.chain([(0, -.48 + ty, .665 + tz), (0, -.58 + ty, .60 + tz)], [.070, .040]), .04))
        an = math.radians(24); ear = D.ell((.225, -.30 + ty, .735 + tz), (.135, .024, .165), np.array([[math.cos(an), -math.sin(an), 0], [math.sin(an), math.cos(an), 0], [0, 0, 1]])); X = L_ + [(D.ell((.060, -.44 + ty, .90 + tz), (.070, .085, .060)), .04), (D.chain([(.062, -.55 + ty, .70 + tz), (.085, -.62 + ty, .655 + tz)], [.044, .034]), .03), (D.ell((.125, -.50 + ty, .815 + tz), (.030, .032, .020)), .012)]; f, h = D.U(B, .06), D.U(X, .04); tail = D.chain([(0, .665, .60), (0, .725, .44), (0, .71, .27)], [.030, .020, .030]) if not sit else D.chain([(0, .50, .26), (.06, .60, .08), (.16, .60, .04)], [.03, .022, .03])
        def fn(p): q = np.stack([np.abs(p[:, 0]), p[:, 1], p[:, 2]], 1); d = D.smin(f(p), h(q), .04); d = np.minimum(d, D.smin(d, ear(q), .03)); fold = 0 if m == 'stone' else .0045 * np.sin((p[:, 2] * 1.0 + p[:, 1] * .9) * 95) * np.clip(1 - np.abs(p[:, 0]) / .13, 0, 1) * (p[:, 1] < -.36 + ty) + .0035 * np.sin(p[:, 2] * 82) * np.clip((.34 - p[:, 2]) / .12, 0, 1) * (p[:, 2] > .07); return np.maximum(D.smin(d + fold, tail(p), .03), -p[:, 2]).astype(np.float32)
        o = [D.mesh(fn, (-.42, -1.02, 0), (.42, .82, 1.14), .0185 * (1, 1.9, 3.8)[st.lod], m, .3)]
        if st.lod < 2:
            for q in (-1, 1): o.append(horn(np.array([(q * .078, -.60 + ty, .665 + tz), (q * .105, -.70 + ty, .635 + tz), (q * .115, -.79 + ty, .690 + tz)]), np.array([.024, .020, .003]), 'limewash', .9)); o.append(lathe([(.016, 0), (.012, .007), (.001, .010)], 9, 'steel', cap=False).tint((.2, .19, .18)).rot('x', 90).rot('z', q * 62).mv(q * .148, -.515 + ty, .815 + tz)); o += [lathe([(.024, 0), (.020, .014), (.001, .021)], 9, m, cap=False).tint(1.0 if m == 'stone' else 1.75).rot('x', 60).mv(q * .130 + a, -.275 + (-.045 if sit else 0) + abs(a) * .4, .03) for a in (-.05, 0, .05)]
            o.append(lathe([(.012, 0), (.030, .02), (.045, .06), (.038, .11), (.015, .16), (.001, .185)], 10, m, cap=False).tint((1.1, 1.1, 1.08)).mv(0, -.70 + ty, 1.06 + tz))
        p = join(o); n = vnoise(p.v * [1, 1, .4], 6., 2, 3)[:, None]; _EL[key] = p.tint(np.clip(.86 + (.16 if m == 'stone' else .07) * n + (.10 if m == 'stone' else .35) * (p.v[:, 2:3] - .5), .4, 1.15))
    return _EL[key].sc(H).tint(tc(st, '#c9c7c0', None, '#85847a') if tint is None else tint)
@asset('CMU_SalaTham', 'Chiang Mai University', 'ศาลาธรรม มหาวิทยาลัยเชียงใหม่')
def cmu_satham_(st):
    """assembly hall of the university with its red bridge"""
    g = RNG(51); Hh = st.k == 'H'; o = []; wh = tc(st, '#fbf2e0', None, '#94918a'); rd = tc(st, '#b52a28', None, '#4c241e'); rdp = tc(st, '#931d1e', None, '#43221d'); rt = tw(st, '#ffffff', None, '#8f8a80'); br = tw(st, '#5c3a30', None, '#3d322b'); un = tw(st, '#d8cfc0', None, '#7a766c'); zf = 3.2; Lx, Ly = 14., 6.5; hw = 5.5
    # ---- lower storey and terrace
    T_ = ar((-15.2, -9.2), (15.2, -9.2), (17.0, -7.4), (17.0, 7.4), (15.2, 9.2), (-15.2, 9.2), (-17., 7.4), (-17., -7.4)); lat = []
    for i, (a, b) in enumerate(zip(T_, np.roll(T_, -1, 0))):
        L = math.dist(a, b); n = max(1, round(L / 5.1)); H = []
        for j in range(n):
            c = (j + .5) * L / n
            if i == 0 and abs(c - L / 2) < 3: continue
            H.append((c - (1.7 if n > 1 else .8), .45, c + (1.7 if n > 1 else .8), 2.45))
        q = wall(st, L, zf - .15, H, 'paint', .30, wh, dirt=.25, seed=i); q += bars([(p[0] - .02, p[1] - .02, p[2] + .02, p[3] + .02) for p in H], .26, .04, 0, 'paint', rdp * .55)
        for h_ in H:
            w_ = h_[2] - h_[0]; m = int(w_ / .16) if not st.lod else 4; z_ = int(2 / .16) if not st.lod else 3; q += bars([(h_[0] + (k + .5) * w_ / m - .025, h_[1], h_[0] + (k + .5) * w_ / m + .025, h_[3]) for k in range(m)] + [(h_[0], h_[1] + (k + .5) * 2. / z_ - .025, h_[2], h_[1] + (k + .5) * 2. / z_ + .025) for k in range(z_)], .16, .05, 0, 'paint', rdp)
        q += bars([(0, zf - .42, L, zf - .30)], -.10, .12, .02, 'paint', wh) + bars([(0, zf - .22, L, zf + .02)], -.22, .26, .03, 'paint', wh); q += drip(st, g.random(int(L * 1.5)) * L, np.full(int(L * 1.5), zf - .42), .12 + .20 * g.random(int(L * 1.5)), .1 + .3 * g.random(int(L * 1.5)), 'paint', .45, 9 + i); o.append(edge(q, a, b))
        if i != 0: o.append(slatrail(st, off(T_, -.12)[i], off(T_, -.12)[(i + 1) % 8], zf, wh, i))
        else: o += [slatrail(st, a + [0, .12], (-3.4, -9.08), zf, wh, 20), slatrail(st, (3.4, -9.08), b + [0, .12], zf, wh, 21)]
    o.append(slab(off(T_, .1), zf, 'metal', tc(st, '#c2542c', None, '#8f7566')))
    # ---- red bridge, steps at both ends
    zb = zf - .80; bw = 3.1; y0, y1 = -17.6, -9.2; fl = tc(st, '#c8501f', None, '#7a5a48'); o.append(boxes([[0, (y0 + y1) / 2 - .7, zb - .16]], [[2 * bw, y1 - y0 - 1.4, .32]], .02, 'paint', rdp)); o.append(quads([[(-bw + .02, y0, zb + .004), (bw - .02, y0, zb + .004), (bw - .02, y1 - 1.4, zb + .004), (-bw + .02, y1 - 1.4, zb + .004)]], 'metal', None, fl))
    if st.lod < 2: X = np.arange(-bw, bw + .01, .31); Y = np.arange(y0, y1 - 1.4, .31); o.append(boxes(np.r_[np.c_[X, np.full(len(X), (y0 + y1 - 1.4) / 2), np.full(len(X), zb + .005)], np.c_[np.zeros(len(Y)), Y, np.full(len(Y), zb + .005)]], np.r_[np.tile([[.012, y1 - 1.4 - y0, .004]], (len(X), 1)), np.tile([[2 * bw, .012, .004]], (len(Y), 1))], 0, 'concrete', (.55, .42, .34)))
    o += [boxes([[x, y, zb / 2 - .1] for x in (-bw + .35, bw - .35) for y in (y0 + .5, (y0 + y1) / 2 - .6, y1 - 1.9)], [.40, .40, zb - .2], .02, 'paint', rdp), boxes([[0, y, zb - .45] for y in (y0 + .5, (y0 + y1) / 2 - .6, y1 - 1.9)], [2 * bw, .32, .34], .02, 'paint', rdp)]; n = 5; o.append(boxes([[0, y1 - 1.4 + (i * .30 + 1.5) / 2 + 0, zb + (i + .5) * .8 / n - .0] for i in range(n)], [[2 * bw - .1, 1.5 - i * .30, .8 / n] for i in range(n)], .012, 'concrete', tw(st, '#b08a74', None, '#665a52'), grain=0)); o.append(boxes([[0, y1 - .65, zb / 2]], [[2 * bw - .4, 1.3, zb]], 0, 'paint', wh * .8))
    fy = y0 - 5.6; nw = 6; wx_ = lambda y: bw + 1.55 * np.clip((y0 - y) / 5.6, 0, 1) ** 1.25     # broad low steps, tiled, that widen towards the road
    for i_ in range(nw):
        a, b = fy + i_ * 5.6 / nw, fy + (i_ + 1) * 5.6 / nw; z1 = (i_ + 1) * zb / nw; Q = ar((-wx_(a), a), (wx_(a), a), (wx_(b), b + .02), (-wx_(b), b + .02)); o.append(ring(st, Q, [(-.03, 0), (-.03, z1 - .07), (0, z1 - .06), (0, z1)], 'concrete', .008, .008, 9., tc(st, '#a88c78', None, '#665a52'), .4)); o.append(slab(Q, z1, 'metal', fl))
        if st.lod < 2: o.append(boxes([[0, a + .05, z1 + .004]], [[2 * wx_(a), .10, .006]], 0, 'concrete', tw(st, '#8d7663'))); X = np.arange(-wx_(b), wx_(b), .31); o.append(boxes(np.c_[X, np.full(len(X), (a + b) / 2), np.full(len(X), z1 + .003)], [.012, b - a, .004], 0, 'concrete', (.55, .42, .34)))
    for s in (-1, 1):
        x = s * (bw - .14); o += [redrail(st, (x, y0), (x, y1 - 1.5), zb, rd), redrail(st, (x, y1 - 1.45), (x, y1 - .1), zb, rd, 3, zb=zf)]; Y = [fy + .12, (fy + y0) / 2, y0 - .05]; o += [redrail(st, (s * (wx_(a) - .14), a), (s * (wx_(b) - .14), b), max(0., (a - fy) / 5.6 * zb) + .05, rd, 3, zb=(b - fy) / 5.6 * zb + .05) for a, b in zip(Y[:-1], Y[1:])]
    # ---- walls
    def side(L, D_, W_, seed, lamp=True):
        """D_ doors (centre, width, leaves), W_ windows (centre)"""
        H = [(c - w / 2, 0, c + w / 2, 3.05) for c, w, n in D_] + [(c - .62, 1.05, c + .62, 2.45) for c in W_]; H = [(a, b + (.001 if b == 0 else 0), c, e) for a, b, c, e in H]; q = wall(st, L, hw, H, 'paint', .16, wh, z0=0, dirt=st.pick(.12, .8, 0), seed=seed, x0=-L / 2); X = np.linspace(-L / 2 + .17, L / 2 - .17, max(3, round(L / 3.05)) + 1); xx = [x for x in X if all(abs(x - c) > w / 2 + .25 for c, w, n in D_)]
        q += boxes([[x, -.03, hw / 2 + .1] for x in xx], [.24, .10, hw - .2], .015, 'paint', wh) + bars([(-L / 2, 0, L / 2, .34)], -.07, .08, .015, 'paint', wh * .92) + bars([(-L / 2, hw - .5, L / 2, hw - .36)], -.06, .07, .015, 'paint', wh)
        for c, w, n in D_: q += reddoor(st, w - .02, 3.03, n, rdp, seed).mv(c, .12, 0) + bars([(c - w / 2 - .22, 3.12, c + w / 2 + .22, 3.22)], -.12, .14, .02, 'paint', wh)
        for i, c in enumerate(W_): q += reddoor(st, 1.22, 1.38, 2, rdp, seed).mv(c, .12, 1.06) + bars([(c - .78, .97, c + .78, 1.05)], -.10, .12, .015, 'paint', wh)
        q += join([K.bracket(st, 1.25, .95, 'teakdark', 'teakdark').mv(x, -.02, 3.75) for x in X]).tint(br * 1.4)
        if st.lod < 2: q += join([(wall_lamp(st, not Hh)).mv(x, -.08, 2.6) for x in xx[1:-1:2]])
        return q
    o.append(side(2 * Lx, [(0, 5.6, 6), (-6.6, 2.0, 2), (6.6, 2.0, 2)], (-11.0, 11.0), 1).mv(0, -Ly, zf)); o.append(side(2 * Lx, [(0, 3.0, 4)], (-11, -6.6, 6.6, 11), 2).rot('z', 180).mv(0, Ly, zf)); o += [side(2 * Ly, [], (-3.2, 3.2), 3 + s).rot('z', 90 * s).mv(s * Lx, 0, zf) for s in (-1, 1)]
    sg = boxes([[0, -.10, 0]], [[3.2, .10, 1.15]], .02, 'paint', rdp) + bars([(-1.66, -.62, 1.66, -.55), (-1.66, .55, 1.66, .62), (-1.66, -.62, -1.59, .62), (1.59, -.62, 1.66, .62)], -.19, .10, .01, 'gilt') + text(st, 'satham', .40, .03, 'gilt', None, w=2.6).mv(0, -.15, -.10) + text(st, 'sathamen', .20, .02, 'gilt', None, w=2.4).mv(0, -.15, -.42); o.append(sg.mv(0, -Ly - .05, zf + 4.05))
    # ---- skirt, clerestory, two-step roof
    E0, Z0 = 1.65, zf + hw - .30; ix, iy, zi = 10.2, 4.55, zf + hw + 2.25; R0 = (-Lx - E0, -Ly - E0, Lx + E0, Ly + E0); R1 = (-Lx + 1.0, -iy, Lx - 1.0, iy); o.append(skirt(st, R0, Z0, R1, zi, 5, tint=rt, hipt=wh, hr=.15, hm='paint', ut=un)); fx, fy = Lx + E0, Ly + E0; o.append(boxes([[0, -fy, Z0 - .08], [0, fy, Z0 - .08], [-fx, 0, Z0 - .08], [fx, 0, Z0 - .08]], [[2 * fx + .1, .10, .30]] * 2 + [[.10, 2 * fy, .30]] * 2, .012, 'lacquer', rd))
    for sx in (-1, 1):
        for sy in (-1, 1): an = math.atan2(sy * fy - sy * iy, sx * fx - sx * (Lx - 1)); d = ar(math.cos(an), math.sin(an)); o.append(sweep(np.array([(*(ar(sx * fx, sy * fy) + d * a), Z0 + b) for a, b in ((-.6, .42), (-.2, .20), (.10, .12), (.30, .22), (.36, .42), (.26, .52))]), circ(.15, 8), 'paint', scale=np.array([1, 1, 1, .85, .6, .25])).tint(wh))
    ze = zi + 1.62
    for s in (-1, 1):
        q = bars([(-ix, zi - .25, ix, ze + .25)], 0, .12, 0, 'paint', wh) + bars([(-ix, zi - .02, ix, zi + .10), (-ix, ze - .22, ix, ze - .10)], -.07, .08, .01, 'paint', wh); n = 26; w_, h_ = .20, .40; P = [(-w_, 0), (w_, 0), (w_, h_), (w_ * .72, h_ + .13), (.05, h_ + .20), (0, h_ + .34), (-.05, h_ + .20), (-w_ * .72, h_ + .13), (-w_, h_)]; u = prism(P, .05, .012, 'gilt') + prism(ar(*P) * [.62, .74] + [0, .06], .07, .0, 'glass').tint((.12, .16, .15)); X = (np.arange(n) + .5) / n * 2 * (ix - .25) - (ix - .25); q += arr(u, None, np.c_[X, np.full(n, -.02), np.full(n, zi + .46)]) if st.lod < 2 else bars([(-ix + .3, zi + .3, ix - .3, zi + .85)], -.02, .02, 0, 'glass', (.2, .2, .16)); q = q.mv(0, -iy + .10, 0); o.append(q if s < 0 else q.rot('z', 180))
    W_ = 4.98; k = 1.10; Hm = ze + W_ * k + .35; o.append(tierroof(st, W_, Hm, ze, ix + .35, rt, wh, rd, 31, un=un)); o.append(tierroof(st, W_ - .05, Hm - 1.45, ze - 1.45, Lx - .75, rt, wh, rd, 41, un=un, fin=1.7)); o += [bars([(-3.9, zi - .3, 3.9, zi + .9)], 0, .1, 0, 'paint', wh).rot('z', 90 * s).mv(s * (Lx - 1.6), 0, 0) for s in (-1, 1)]
    o.append(rods([(3.2, .2, Hm)], [(3.2, .2, Hm + 1.9)], .02, 6, 'steel')); o.append(rods([(2.9, .2, Hm + 1.2), (3.0, .2, Hm + 1.6)], [(3.5, .2, Hm + 1.2), (3.4, .2, Hm + 1.6)], .008, 4, 'steel'))
    # ---- lamp posts, pots, a string of little lanterns between the bridge posts
    if st.lod < 2:
        for x, y in ((-5.4, -12.5), (5.4, -12.5)): o += [rods([(x, y, 0)], [(x, y, 5.2)], .05, 8, 'metal', (.55, .58, .56)), lathe([(.05, 5.2), (.28, 5.28), (.32, 5.40), (.20, 5.50), (.05, 5.54)], 14, 'metal', cap=False).tint((.7, .72, .7)).mv(x, y, 0), lathe([(.24, 5.12), (.26, 5.2), (.05, 5.26)], 12, 'plastic', cap=False).tint((.9, .9, .82)).mv(x, y, 0)]
        o += [pot(st, .30, .42, i, 1.1, kind=(0, 2, 1)).mv(x, -8.4, zf) for i, x in enumerate((-12.6, -9.0, -4.4, 4.4, 9.0, 12.6))]; o += [bush(st, 3.4, 1.4, 1.5, i, (0, 1), .4).mv(x, -10.6, 0) for i, x in enumerate((-13, -8.6, 8.6, 13))]
    p = join(o)
    if Hh: p = p + edge(vines(st, 9, 9, 7, 3, dens=.9, size=.7), (-15.2, -9.3), (-6.2, -9.3)) + edge(vines(st, 6, 6, 5, 4, dens=.8, size=.6), (17.1, -7.4), (17.1, -1.4)) + vines(st, 8, 3.4, 7, 5, True, dens=.8, size=.6).mv(3, -Ly - E0 - .1, Z0 - 3.3) + cards(np.c_[(g.random(260) - .5) * 28, -8.9 + 2.2 * g.random(260), np.full(260, zf + .02)], g.integers(0, 2, 260), np.c_[g.random(260) * 360, np.full(260, -82.), g.random(260) * 360], np.full(260, .24), g, (.7, .5, .3))
    if Hh: p = p + join([nightlamp(st, 1.2).mv(e * 1.75, -14.2, 2.40) for e in (-1, 1)])
    return p.mv(0, 5.6, 0)
# ------------------------------------------------------------------ CMU clock tower
# Photographs: Commons, category "Chiang Mai University": the tower against a grey sky (two), the whole tower on its roundabout with Doi Suthep behind.
# - White concrete, 18.5 m high: four bundles of stepped ribs, one in each corner of the plan, with a slit of a hand's width between them on every side; one sees through it, with ladder rungs in it.
# - The shaft is 1.6 m wide under the head and swells to 2.5 m at the foot in a hollow curve; two horizontal joints cut it into three lifts.
# - Head: a cube nearly 4 m wide. The ribs bend outwards under it, run up its corners as three upright fins, each a step further back and a little lower, and frame a square white dial set back between them.
# - Dial: plain white square, no ring; a bar for every hour, double bars at 12, 3, 6 and 9; broad black hands. (The maker's name on it is left out.)
# - Under the dial a white slope runs back to the shaft.
# - Crown: the ribs go on above the cube in a hollow curve, broken off at stepped heights, the slit open to the sky.
# - Black runs from every ledge, darkest on the crown and on the fins; one small lamp on a bent arm in front of every dial.
# - It stands in a round bed of red and yellow-green shrubs with a low kerb.
def ribs(st, f, Z, m='paintcrete', tint=1., dark=None, seed=0, nx=5):
    """bundle of ribs in one corner of the plan (x > 0, y < 0 seen from the front): f(z) gives slit, a1, a2, a3 (steps of the outline) for each height"""
    F = np.array([f(z) for z in Z]); s, a, b, c = F.T; q = np.stack([np.stack(p, 1) for p in ((s, -c), (a, -c), (a, -b), (b, -b), (b, -a), (c, -a), (c, -s), (s, -s))], 1); R = np.roll(q, -1, 1); t = np.arange(nx) / nx; P = (q[:, :, None] * (1 - t[None, None, :, None]) + R[:, :, None] * t[None, None, :, None]).reshape(len(Z), -1, 2); o = []
    for i in range(8):                                                         # every face on its own, so that the arrises stay sharp
        A_ = np.concatenate([P[:, i * nx:(i + 1) * nx], P[:, [((i + 1) * nx) % P.shape[1]]]], 1); V = np.dstack([A_, np.repeat(np.asarray(Z)[:, None], nx + 1, 1)]).transpose(1, 0, 2); L = np.r_[0, np.linalg.norm(np.diff(A_[0], axis=0), axis=1).cumsum()] + i * .7; p = grid(V, m, np.stack(np.broadcast_arrays(L[:, None], np.asarray(Z)[None]), -1)); o.append(p)
    p = join(o); return p.tint(rainsoft(st, p.v, tint, dark, seed))
def rainsoft(st, v, tint, dark, seed):
    """light dirt that the rain leaves on painted concrete: soft patches a little taller than wide, more of it where dark(z) says so"""
    n, q = vnoise(v * [1.9, 1.9, .55], 1., seed + 2, 3), vnoise(v * [6., 6., 1.3], 1., seed + 3, 2); k = np.zeros(len(v)) if dark is None else dark(v[:, 2]); e = np.clip(k * (.50 + .75 * sstep(-.45, .45, n) + .35 * sstep(-.2, .5, q)), 0, .80)[:, None]; return np.asarray(tint) * ((1 - e) + e * np.array(st.pick((.40, .385, .35), (.20, .21, .17), 1)))
def quads4(p): return join([p.rot('z', 90 * i) for i in range(4)])
def tubelit(st, x0, z0, x1, z1, seed=5):
    """yellowed milky pane with three upright tubes behind it: one burns, one glows only at its ends, one is dead; dirt has settled at the lower edge. The fall of light is in the vertex colours, only the tubes themselves are lamps; front at y = 0"""
    n = L3_(st, 30, 12, 6); w, h = x1 - x0, z1 - z0; X, Z = np.linspace(x0, x1, n + 1), np.linspace(z0, z1, n + 1); P = np.stack([np.stack([X, 0 * X, 0 * X + z], 1) for z in Z], 1); q = grid(P, 'plastic'); q = q if normals(q)[:, 1].sum() < 0 else q.flip(); u, v = (q.v[:, 0] - x0) / w, (q.v[:, 2] - z0) / h
    I = .13 + .95 * np.exp(-np.abs(u - .24) / .15) * sstep(-.02, .14, v - .05) * sstep(-.02, .12, .97 - v) + .42 * np.exp(-((u - .54) / .09) ** 2) * (np.exp(-((v - .12) / .09) ** 2) + np.exp(-((v - .91) / .08) ** 2)); I = I * (1 - .75 * np.exp(-v / .11)) * (1 + .30 * vnoise(np.c_[u * 5, 0 * u, v * 5], 1., seed, 3)); I = np.clip(I, .05, 1)[:, None]; o = [q.cp(c=2. * I * (ar(1., .78, .42) * I ** .15))]
    tube = lambda c, a, b, m, t, r: boxes([[x0 + c * w, -.004, z0 + (a + b) / 2 * h]], [[r, .012, (b - a) * h]], .004, m, t)
    o += [tube(.24, .10, .93, 'glowwhite', None, .026), tube(.54, .10, .15, 'glow', None, .026), tube(.54, .88, .93, 'glow', None, .026), tube(.54, .15, .88, 'plastic', (.40, .33, .22), .024), tube(.82, .08, .93, 'plastic', (.16, .14, .11), .024)]; return join(o)
def dial(st, r, tint, hm=(8, 10), lit=False):
    """square clock face without a rim: bars and hands on the plane y = 0, centre at the origin. The bars stand 5 cm out: with less they flicker behind the face when seen from 100 m"""
    bk = (.07, .07, .075); o = []
    for i in range(12):
        a = math.radians(i * 30); w, L = (.075, .31) if i % 3 == 0 else (.083, .25); X = (-.072, .072) if i % 3 == 0 else (0,); o.append(boxes([[math.sin(a) * r * .80 + math.cos(a) * d, -.026, math.cos(a) * r * .80 - math.sin(a) * d] for d in X], [[w, .052, L]], 0, 'metal', bk, rots('y', [math.degrees(a)] * len(X))))
    for an, L, w, y in (((hm[0] + hm[1] / 60) * 30, .54, .17, -.085), (hm[1] * 6, .84, .125, -.120)): o.append(prism([(-w / 2, -.22 * r), (w / 2, -.22 * r), (w * .42, L * r), (-w * .42, L * r)], .02, .004 if st.lod == 0 else 0, 'metal').tint(bk).rot('y', an).mv(0, y, 0))
    return join(o + ([cyl(.07, .07, .14, 12, .005, 'metal').tint(bk).rot('x', 90)] if st.lod < 2 else []))
@asset('CMU_ClockTower', 'Chiang Mai University', 'หอนาฬิกา มหาวิทยาลัยเชียงใหม่')
def cmu_clock_(st):
    """university clock tower: four rib bundles that carry a cube with four dials"""
    g = RNG(71); wh = ar(*st.pick((.96, .96, .95), (.92, .93, .90), (1, 1, 1))); M_ = 'paintcrete'; o = []      # plain concrete under off-white masonry paint, light rain stains under the ledges
    zs, z0, z1, zt = 14.02, 14.35, 16.95, 19.25; dz = L3_(st, .22, .50, 2.4); S0 = ar(.38, .59, .80); C0 = ar(1.46, 1.69, 1.92)
    def shaft(z): k = 1 + .58 * np.clip(1 - z / 11.5, 0, 1) ** 1.6; return np.r_[.075 + .03 * (z < 4), S0 * k]
    o.append(quads4(ribs(st, shaft, np.linspace(0, zs, int(zs / dz) + 2), tint=wh, dark=lambda z: .16 + .34 * np.exp(-(zs - z) / 2.4) + .50 * np.exp(-z / .55), nx=L3_(st, 5, 3, 1))))      # one piece from the ground to the head: no joint, one texture
    dr = 1.24                                                                  # half width of the opening that holds the dial
    def neck(z): t = np.clip((z - zs) / (z0 - zs), 0, 1); return shaft(zs) * (1 - t) + np.r_[dr, C0] * t
    o.append(quads4(ribs(st, neck, np.linspace(zs, z0, L3_(st, 6, 3, 2)), tint=wh * .96, dark=lambda z: .40 + 0 * z, seed=5, nx=L3_(st, 5, 2, 1))))
    # fins of the head: three depths, each with its own height
    for j, (u, w, tp, bt) in enumerate(((0, 2, z1 + .20, z0 - .06), (1, 1, z1 + .08, z0), (2, 0, z1 - .10, z0 + .06))):
        Z = np.linspace(bt, tp, L3_(st, 12, 4, 2)); x, y = C0[u], C0[w]; f = lambda z, x=x, y=y: (dr, x, y); P = np.array([(dr, -y), (x, -y), (x, -dr), (dr, -dr)]); o.append(quads4(_post(st, P, Z, wh, lambda z, tp=tp: .18 + .46 * np.exp(-(tp - z) / .8), 11 + j)))
    o.append(boxes([[0, 0, z1 - .06]] * 3, [[2.90, 3.68, .10], [3.30, 3.30, .098], [3.68, 2.90, .096]], .01, M_, wh * .40))
    y = -(C0[2] - .20); hh = z1 - z0
    for i in range(4):
        lit = False; q = [tubelit(st, -dr, z0 - .02, dr, z1 - .30).mv(0, y, 0) if lit else quads(rq([(-dr, z0 - .02, dr, z1 - .30)], y), 'paint', None, tc(st, '#e6e7e3', None, '#a9a89c')), dial(st, 1.02, wh).mv(0, y - .004, (z0 + z1) / 2 - .13)]
        q += [quads([[(-dr, -C0[2] + .06, z1 - .30), (dr, -C0[2] + .06, z1 - .30), (dr, y, z1 - .30), (-dr, y, z1 - .30)][::-1]], M_, None, wh * .55), bars([(-dr - .02, z1 - .30, dr + .02, z1 + .02)], -C0[2] + .06, .4, .02, M_, wh * .40), bars([(-dr - .02, z0 - .10, dr + .02, z0 + .05)], -C0[2] + .10, .40, .02, M_, wh * .95)]
        s0 = shaft(zs); q.append(quads([[(-s0[0], -s0[3] + .05, zs), (s0[0], -s0[3] + .05, zs), (dr, -C0[2] + .12, z0 - .09), (-dr, -C0[2] + .12, z0 - .09)]], M_, None, wh * .80))
        q += [drip(st, g.random(14) * 2.3 - 1.15, z1 - .31, .20 + .9 * g.random(14) ** 2, .05 + .12 * g.random(14), 'paint', seed=i).mv(0, y - .002, 0)] if st.lod == 0 and not lit else []
        c = np.array([(0, -C0[2] + .10, z1 + .05), (0, -C0[2] + .02, z1 + .20), (0, -C0[2] - .30, z1 + .24), (0, -C0[2] - .62, z1 + .20), (0, -C0[2] - .66, z1 + .02)]); q += [rods(c[:-1], c[1:], .018, 6, 'steel', (.4, .4, .4)), lathe([(.02, .10), (.06, .06), (.10, -.03), (.085, -.10), (.0, -.10)][::-1], 10, 'metal', cap=False).tint((.35, .36, .36)).rot('x', 24).mv(0, -C0[2] - .66, z1 - .02)] if st.lod < 2 else []
        o.append(join(q).rot('z', 90 * i))
    # crown
    zc = z1 + .02; H_ = zt - zc
    for j, (u, w, tp) in enumerate(((0, 2, zt), (1, 1, zt - .10), (2, 0, zt - .42))):
        Z = np.r_[np.linspace(zc, tp, L3_(st, 12, 5, 3))]; k = lambda z: .43 + .57 * np.clip(1 - (z - zc) / (H_ * .66), 0, 1) ** 2.0; B = ar(.78, 1.25, 1.74); q = [np.array([(.12, -B[w] * k(z)), (max(B[u] * k(z), .20), -B[w] * k(z)), (max(B[u] * k(z), .20), -.12), (.12, -.12)]) for z in Z]; o.append(quads4(_post(st, q, Z, wh, lambda z, tp=tp: .24 + .50 * np.exp(-(tp - z) / .6), 21 + j)))
    Y = np.arange(.6, zs + .3, .36); o.append(rods([(-.35, 0, z) for z in Y], [(.35, 0, z) for z in Y], .014, 5, 'steel', (.55, .52, .48))) if st.lod < 2 else None
    # roundabout: kerb, grass, rings of shrubs
    R = 4.2; Q = section('circle', R, n=st.n(56, 14)); o += [ring(st, Q, [(0, 0), (0, .20), (-.16, .20), (-.16, .14)], 'concrete', .01, .012, tint=tc(st, '#dcd8cc', None, '#7d7a6e')), slab(off(Q, -.15), .15, 'grass' if st.k == 'H' else 'soil')]
    for r_, n_, sz, kd, sd in ((3.62, 26, .46, (2, 2, 0), 1), (2.75, 20, .62, (1, 1, 0), 2)): o += [bush(st, 1.05, .85, sz * (.85 + .3 * g.random()), sd * 40 + i, kd, .16, .55).rot('z', i * 360 / n_).mv(math.sin(math.radians(i * 360 / n_)) * r_, -math.cos(math.radians(i * 360 / n_)) * r_, .12) for i in range(n_) if st.k != 'H' or g.random() < .6]
    if st.k == 'H':                                                            # creepers lean on the shaft, which narrows upwards
        fit = lambda q: q.cp(v=q.v * np.c_[np.repeat((.80 * (1 + .58 * np.clip(1 - q.v[:, 2] / 11.5, 0, 1) ** 1.6) + .05)[:, None] / 1.36, 2, 1), np.ones(len(q.v))]); o += [fit(vines(st, 2.4, 9.5, 5, 3 + i, size=.42, y=-.03).mv(-1.2, -1.33, 0)).rot('z', 90 * i) for i in (0, 1, 3)]
    return join([q for q in o if q is not None])
def L3_(st, a, b, c): return (a, b, c)[st.lod]
def _post(st, P, Z, wh, dark, seed, m='paintcrete', nx=4):
    """upright fin: outline P (or one outline for each height) from the bottom to the top of Z, closed at the top, stained from above"""
    P = np.asarray(P, float); P = np.repeat(P[None], len(Z), 0) if P.ndim == 2 else P; k = P.shape[1]; nx = L3_(st, nx, 2, 1); t = np.linspace(0, 1, nx + 1); o = []
    for i in range(k):
        a, b = P[:, i], P[:, (i + 1) % k]; A_ = a[:, None] * (1 - t[None, :, None]) + b[:, None] * t[None, :, None]; V = np.dstack([A_, np.repeat(np.asarray(Z)[:, None], nx + 1, 1)]).transpose(1, 0, 2); L = np.linalg.norm(b[0] - a[0]) * t + i * .8; o.append(grid(V, m, np.stack(np.broadcast_arrays(L[:, None], np.asarray(Z)[None]), -1)))
    o.append(slab(P[-1], Z[-1], m)); p = join(o); return p.tint(rainsoft(st, p.v, wh, dark, seed))
# ------------------------------------------------------------------ CMU main gate
# Photographs: Commons, category "Chiang Mai University": the sign wall from the front with pool and elephants, an older view over the flower beds, the side entrance with white steel gates.
# - A wall 13 m long and 3.1 m high carries a maroon board almost as long and half as high; the board has a grained surface, gold raised letters, a row of gold flame leaves along the top with a crest in the middle, and carved gold posts that curl up at both ends.
# - Wall from the middle outwards: white panel set back with a dark bronze disc 1.8 m wide, two piers of pink marble, wings of mixed river stones, white end posts with a cap and a pointed niche. A lilac band runs over everything.
# - In front a pool with a rounded front and three low jets, a forecourt of red bricks laid in herringbone, two dark stone elephants that sit on white pedestals with raised trunks (water comes out of them), low hedges and pink flowers.
# - Two basins with green tiles at the lower step; beds of yellow-green and red-brown shrubs on both sides.
# - Drives left and right with white steel gates whose upper edge swings up to the post, and white guard houses with a red tiled hipped roof.
# - Left out: flags, the royal emblem over the board and the seal on the disc (a lotus of my own instead).
def herring(st, x0, y0, x1, y1, z, tint, seed=0, a=.24, keep=None):
    """red bricks in herringbone with pale joints, flush on z"""
    if st.lod: return quads([[(x0, y0, z), (x1, y0, z), (x1, y1, z), (x0, y1, z)]], 'paver', None, np.asarray(tint) * .9)
    b = a / 2; g = RNG(seed + 4); C, D_ = [], []; s = .7071; N = int(max(x1 - x0, y1 - y0) / b) + 4
    I, J = np.meshgrid(np.arange(-N, N), np.arange(-N, N)); I, J = I.ravel(), J.ravel(); m = (I - J) % 4; h_ = m == 0; v_ = m == 2 + 1; P = np.r_[np.c_[(I[h_] + 1) * b, (J[h_] + .5) * b], np.c_[(I[v_] + .5) * b, (J[v_] + 1) * b]]; w = np.r_[np.tile([a, b], (h_.sum(), 1)), np.tile([b, a], (v_.sum(), 1))] - .016; R = np.array([[s, -s], [s, s]]); c = P @ R.T + [(x0 + x1) / 2, (y0 + y1) / 2]; k = (c[:, 0] > x0 + .1) & (c[:, 0] < x1 - .1) & (c[:, 1] > y0 + .1) & (c[:, 1] < y1 - .1)
    if keep is not None: k &= keep(c[:, 0], c[:, 1])
    P, w, c = P[k], w[k], c[k]; n = len(P); q = np.array([(-.5, -.5), (.5, -.5), (.5, .5), (-.5, .5)])[None] * w[:, None]; q = q @ R.T + c[:, None]; zz = z + .004 + .005 * g.random(n); t = np.asarray(tint) * (.72 + .45 * g.random(n))[:, None] * (1 + (g.random((n, 3)) - .5) * .12); t[g.random(n) < .12] *= .6
    return quads(np.dstack([q, np.repeat(zz[:, None], 4, 1)]), 'citytile', None, t) + quads([[(x0, y0, z), (x1, y0, z), (x1, y1, z), (x0, y1, z)]], 'concrete', None, tc(st, '#b9ada0', None, '#5f594e'))
def steelgate(st, w, h, seed=0, tint=None):
    """gate leaf of white steel bars, hinge at x = 0, its upper edge swings up towards the hinge"""
    t = tc(st, '#e8e6e6', None, '#8d877c') if tint is None else tint; top = lambda x: h + .55 * np.clip(1 - x / (w * .75), 0, 1) ** 2; X = np.linspace(0, w, max(6, int(w / L3_(st, .13, .26, .8)))); n = 14; u = np.linspace(0, w, n); o = [rods(np.c_[X, 0 * X, 0 * X + .10], np.c_[X, 0 * X, top(X) + .06], .011, 5, 'metal', t), rods([(0, 0, .12), (0, 0, .95), (0, 0, h - .25)], [(w, 0, .12), (w, 0, .95), (w, 0, h - .25)], .024, 6, 'metal', t), rods(np.c_[u[:-1], 0 * u[1:], top(u[:-1])], np.c_[u[1:], 0 * u[1:], top(u[1:])], .024, 6, 'metal', t), rods([(0, 0, .02), (w, 0, .06)], [(0, 0, top(0) + .1), (w, 0, h + .02)], .035, 8, 'metal', t)]
    a = np.linspace(0, 2 * np.pi, 25); c = np.c_[w / 2 + .42 * np.cos(a), 0 * a - .02, h * .60 + .42 * np.sin(a)]; o.append(rods(c[:-1], c[1:], .018, 6, 'metal', t)); o += [K.leaf(.34, .16, .02, 'metal', 0, .5).tint(t).rot('y', i * 60).mv(w / 2, -.03, h * .60) for i in range(6)] if st.lod < 2 else []; o.append(cyl(.06, .06, .04, 10, .005, 'rubber').rot('y', 90).mv(w - .1, 0, .06)); return join(o)
def flamecurl(st, k=0, hd=1):
    """one curling flame of the gold carving, about 1 high: a leaf that rolls over at its tip, a second roll inside, three barbs on the back. Foot at the origin, leans to +x, front to -y"""
    o = []; a = np.linspace(-.35, 4.9 + .5 * (k % 2), 13); r = np.linspace(.36, .055, 13); c = ar(.20, .58); P = np.c_[c[0] - r * np.cos(a), np.linspace(0, -.16, 13), c[1] + r * np.sin(a)]; P = np.r_[[(-.10, .02, -.02), (-.17, .01, .20)], P[1:]]; o.append(horn(P, np.r_[.10, .125, np.linspace(.135, .035, 12)], 'gilt', .75, 8)); o.append(lathe([(.085, 0), (.075, .05), (.001, .085)], 9, 'gilt', cap=False).rot('x', 90).mv(c[0], -.12, c[1]))
    for x, z, an, L in ((-.20, .34, -34, .40), (-.13, .62, -8, .46), (.08, .84, 22, .40)): o.append(horn(np.array([(0, 0, 0), (-.05, -.03, L * .45), (.05, -.05, L * .8), (.16, -.02, L)]), np.array([.085, .075, .045, .006]), 'gilt', .6, 6).rot('y', an).mv(x, .0, z))
    o.append(horn(np.array([(-.02, -.03, .02), (.13, -.09, .10), (.30, -.08, .08), (.38, -.05, .20)]), np.array([.085, .075, .05, .008]), 'gilt', .6, 6)); return join(o)
def goldframe(st, W, z0, z1, y):
    """carved gold edging of the board: a wave of curling flames along the top that grows towards a rich lotus and scroll piece in the middle, posts of stacked curls that end in a tall flame"""
    gd = tw(st, '#ffffff', None, '#8b7d58'); g = RNG(3); o = [bars([(-W - .05, z1 - .02, W + .05, z1 + .05)], y - .10, .24, .015, 'gilt', gd), bars([(-W - .05, z1 + .045, W + .05, z1 + .085)], y - .07, .20, .01, 'gilt', gd * .85), bars([(-W, z0 - .02, W, z0 + .05)], y - .08, .14, .015, 'gilt', gd * .9)]; C = [flamecurl(st, i) for i in (0, 1)]
    def put(x, zz, s, an=0, flip=False, k=0, yy=0.):
        q = C[k % 2]; q = q.sc(-1, 1, 1) if flip else q; o.append(q.sc(s, s * .85, s).rot('y', an).tint(gd * (.9 + .2 * g.random())).mv(x, y - .04 + yy, zz))
    for s in (-1, 1):                                                          # wave: every curl rolls outwards, overlapping the next
        x = 1.02; i = 0
        while x < W - .12: sz = .235 + .17 * math.exp(-(x - 1.0) / .75); put(s * x, z1 + .06, sz * (.94 + .12 * g.random()), s * 14, s < 0, i); x += sz * (.84 if st.lod < 2 else 2.4); i += 1
    for s in (-1, 1):                                                          # middle piece: three tiers of scrolls round an open lotus
        for x, zz, sz, an in ((.80, .02, .46, 34), (.58, .06, .52, 22), (.38, .10, .56, 12), (.62, .30, .30, 40), (.42, .40, .34, 26), (.22, .44, .42, 8)): put(s * x, z1 + .04 + zz, sz, s * an, s < 0, int(x * 50), -.03)
    if st.lod < 2:
        for m, L_, Wd, yy, t in ((9, .42, .17, -.10, .92), (7, .32, .15, -.15, 1.05), (5, .22, .12, -.19, 1.15)): o += [K.leaf(L_, Wd, .05, 'gilt', .12, .6).rot('y', a).tint(gd * t).mv(0, y + yy, z1 + .20) for a in np.linspace(-78, 78, m)]
        o.append(lathe([(.10, 0), (.085, .05), (.001, .09)], 12, 'gilt', cap=False).rot('x', 90).tint(gd).mv(0, y - .20, z1 + .22)); o.append(horn(np.array([(0, y - .08, z1 + .50), (0, y - .11, z1 + .68), (0, y - .09, z1 + .86), (0, y - .06, z1 + 1.02)]), np.array([.10, .085, .045, .005]), 'gilt', .7, 8).tint(gd))
    for s in (-1, 1):
        xc = s * (W + .13); o.append(boxes([[xc, y + .04, (z0 + z1) / 2 + .02]], [[.26, .20, z1 - z0 + .14]], .02, 'gilt', gd * .62)); o.append(boxes([[xc, y - .03, z0 + .04], [xc, y - .03, z0 + .12]], [[.36, .26, .08], [.31, .23, .06]], .015, 'gilt', gd))
        for i, zz in enumerate(np.arange(z0 + .16, z1 + .02, .215 if st.lod < 2 else .6)): put(xc + s * .02, zz, .34, s * (10 if i % 2 else 26), (s < 0) ^ (i % 2 == 1), i, -.08)
        put(xc - s * .05, z1 + .06, .58, s * 4, s < 0, 0, -.04); q = np.array([(xc - s * .02, y - .02, z1 + .42), (xc + s * .10, y - .03, z1 + .66), (xc + s * .02, y - .03, z1 + .88), (xc + s * .13, y - .02, z1 + 1.12)]); o.append(horn(q, np.array([.13, .105, .07, .008]), 'gilt', .6, 8).tint(gd))
        if st.lod < 2: o += [horn(np.array([(xc + s * .06, y - .03, z1 + zz), (xc + s * .20, y - .04, z1 + zz + .06), (xc + s * .24, y - .03, z1 + zz + .19)]), np.array([.05, .04, .005]), 'gilt', .6, 6).tint(gd) for zz in (.52, .70, .86)]
    return join(o)
def elephantdisc(st, r):
    """dark bronze plaque with a walking elephant between flowers, a wreath of blossoms round the rim; front at y = 0"""
    n = st.n(64, 18); dk = seen(st, 'enamel', '#3a322b', '#3f3c34'); md = seen(st, 'enamel', '#5f5042', '#565044'); hi = seen(st, 'enamel', '#7f6a55', '#6a6354'); m = 'metal'; o = [lathe([(r, -.10), (r, .03), (r * .975, .055), (r * .94, .055), (r * .925, .025), (r * .72, .022), (r * .71, .045), (r * .685, .045), (r * .67, .012), (.001, .012)], n, m, cap=False).tint(dk)]
    for q in (.957, .70): t = np.linspace(0, 2 * np.pi, n + 1); o.append(rods(np.c_[r * q * np.cos(t[:-1]), r * q * np.sin(t[:-1]), np.full(n, .05)], np.c_[r * q * np.cos(t[1:]), r * q * np.sin(t[1:]), np.full(n, .05)], .010, 5, m, hi, False))
    p = join(o).rot('x', 90)
    if st.lod < 2:
        fl = lambda s: join([K.leaf(s, s * .62, .02, m, .25, .6).rot('y', i * 72) for i in range(5)]) + lathe([(s * .24, 0), (s * .20, s * .12), (.001, s * .18)], 8, m, cap=False).rot('x', 90).tint(1.25); F = fl(.078 * r / .92); k = 12
        for i in range(k):
            a = i * 2 * np.pi / k; x, z = r * .815 * np.sin(a), r * .815 * np.cos(a); p = p + F.tint(hi).rot('y', i * 30 + 10).mv(x, -.032, z); b_ = a + np.pi / k; p = p + join([K.leaf(.115 * r, .055 * r, .02, m, .1, .5).rot('y', math.degrees(b_) + s * 90).tint(md).mv(r * .815 * np.sin(b_), -.030, r * .815 * np.cos(b_)) for s in (-1, 1)])
        e = stoneelephant(st, 1.0 * r, False, m, hi).rot('z', -90).sc(1, .26, 1); v = e.v; e = e.mv(-(v[:, 0].min() + v[:, 0].max()) / 2, -.045, -.50 * r); p = p + e
        for x, z, s, an in ((-.50, -.36, .10, 0), (.47, -.38, .09, 20), (-.38, .30, .075, 30), (.02, .47, .08, 10), (.44, .22, .065, 0)): p = p + fl(s * r / .92).tint(md * 1.1).rot('y', an).mv(x * r / .92, -.028, z * r / .92)
        X = np.linspace(-.56, .56, 11) * r; p = p + join([K.leaf(.13 * r, .05 * r, .02, m, .2, .5).rot('y', (-38, 0, 36)[i % 3]).tint(md).mv(x, -.026, -.50 * r) for i, x in enumerate(X)]) + rods([(-.55 * r, -.03, -.505 * r)], [(.55 * r, -.03, -.505 * r)], .018, 6, m, md)
    return p
def jet(st, h, r=.05, seed=0):
    """low fountain jet: a white bubbling column that falls back"""
    g = RNG(seed); n = 5; o = [lathe([(r * .6, 0), (r * .8, h * .5), (r * 1.5, h * .86), (r * 1.2, h), (.001, h * 1.05)], 9, 'foam', cap=False)]
    for i in range(L3_(st, 9, 4, 0)): a = g.random() * 6.28; q = .10 + .16 * g.random(); t = np.linspace(0, 1, 5); P = np.c_[np.cos(a) * q * t, np.sin(a) * q * t, h * (.95 + .25 * t - 1.2 * t ** 2)]; P[:, 2] = np.maximum(P[:, 2], .01); o.append(rods(P[:-1], P[1:], .010 + .008 * g.random(), 5, 'foam'))
    return join(o + [slab(section('circle', r * 6, n=12), .012, 'foam')])
@asset('CMU_Gate', 'Chiang Mai University', 'ประตูหน้า มหาวิทยาลัยเชียงใหม่')
def cmu_gate_(st):
    """front of the university: sign wall with pool and elephants, drives with steel gates and guard houses"""
    g = RNG(83); wh = tc(st, '#f3f2ee', None, '#94928a'); li = tc(st, '#b3a9dc', None, '#6f6b7c'); mb = seen(st, 'kingmarble', '#ce967a', '#8b6a5e'); o = []; Zw, Zb = 3.05, 4.62; W = 5.55; HH = st.k == 'H'
    # ---- wall
    o.append(edge(wall(st, 4.6, Zw, (), 'limewash', tint=wh, seg=1.1, seed=1, dirt=.6), (-2.3, .25), (2.3, .25))); o.append(bars([(-2.3, 2.62, 2.3, 2.98)], .14, .14, .01, 'paint', li)); o.append(bars([(-2.32, 0, -2.28, Zw), (2.28, 0, 2.32, Zw)], -.02, .30, 0, 'paint', wh))
    for s in (-1, 1):
        a, b = sorted((s * 2.3, s * 3.88)); o.append(boxes([[(a + b) / 2, .12, 1.45]], [[b - a, .44, 2.98]], .012, 'kingmarble', mb))
        if st.lod < 2: o.append(bars([(a + .01, z - .004, b - .01, z + .004) for z in (.98, 1.96)] + [((a + b) / 2 - .004, .0, (a + b) / 2 + .004, 2.93)], -.101, .01, 0, 'concrete', (.55, .42, .38)))
        a, b = sorted((s * 3.86, s * 6.02)); o.append(edge(wall(st, b - a, 2.56, (), 'riverstone', tint=tc(st, '#e9e2d6', None, '#77756a'), seg=.6, seed=5, dirt=.5), (a, .06), (b, .06))); o.append(boxes([[(a + b) / 2, .16, 2.78]], [[b - a, .40, .44]], .015, 'paint', li)); o.append(boxes([[(a + b) / 2, .30, 1.3]], [[b - a, .40, 2.6]], .01, 'concrete', (.7, .69, .66)))
        if not st.lod:
            m = 95; q = np.c_[a + .12 + g.random(m) * (b - a - .24), 0 * g.random(m) + .06, .12 + g.random(m) * 2.36]; o.append(join([lathe([(.16, 0), (.15, .02), (.10, .045), (.001, .055)], 7, 'riverstone', cap=False).sc(.75 + .8 * g.random(), .6 + .5 * g.random(), 1).rot('z', g.random() * 180).rot('x', 90).tint(np.array([(.95, .85, .70), (.72, .72, .74), (.60, .48, .42), (1., .95, .85), (.55, .55, .52)][i % 5]) * st.pick(1, .55, 1)).mv(*q[i]) for i in range(m)]))
        x = s * 6.32; o.append(boxes([[x, .16, 1.62]], [[.60, .60, 3.24]], .02, 'limewash', wh)); o.append(boxes([[x, .16, 3.27], [x, .16, 3.38]], [[.84, .84, .09], [.74, .74, .14]], .015, 'limewash', wh)); o.append(loft([(.27, 3.44), (.27, 3.74), (.21, 3.90), (.19, 3.93)], 'square', b=.02, m='limewash', r=.01).tint(wh).mv(x, .16, 0))
        for k in range(4): o.append(prism([(-.12, 0), (.12, 0), (0, .24)], .012, 0, 'metal').tint((.12, .12, .12)).mv(0, -.272, 3.49).rot('z', 90 * k).mv(x, .16, 0))
    o.append(boxes([[0, .16, Zw + .02]], [[12.05, .62, .10]], .02, 'paint', wh)); o.append(boxes([[0, .40, Zw / 2]], [[12.0, .25, Zw]], .01, 'limewash', wh * .92))
    # ---- board
    mr = tc(st, '#581c24', None, '#3a2024'); ze = Zw + .07; o.append(boxes([[0, .20, (ze + Zb) / 2]], [[2 * W, .30, Zb - ze]], .01, 'cityrender', mr)); o.append(goldframe(st, W, ze, Zb, .06)); gd = tw(st, '#ffffff', None, '#665a3c'); o.append(rustrun(st, 2 * W - .04, Zb - ze - .04, mr, hexc('#15120e'), 5, [(x, .60) for x in np.linspace(-3.6, 3.4, 15)], 'cityrender').mv(0, .046, ze + .02)) if HH else None; o.append(text(st, 'cmuthr', .80, .045, 'gilt', gd, w=7.3).mv(-.15, .05, ze + .60)); o.append(text(st, 'cmuenr', .155, .025, 'gilt', gd, w=3.7).mv(3.25, .05, ze + .17))
    o.append(elephantdisc(st, .96).mv(0, .235, 1.58))
    # ---- pool
    t = np.linspace(0, np.pi, L3_(st, 25, 13, 7)); fr = np.c_[3.45 * np.cos(t), -.12 - 2.15 * np.sin(t) ** .72]; Q = np.r_[fr[::-1], [[3.45, .20]], [[-3.45, .20]]]; Q = Q if area(Q) > 0 else Q[::-1]; kb = tc(st, '#a39a8c', None, '#5c584d'); zp = .30
    o += [ring(st, off(Q, .26), [(0, 0), (0, zp + .20), (-.25, zp + .20), (-.26, zp - .18)], 'concrete', .01, .02, tint=kb), slab(off(Q, .02), zp + .02 if not HH else .16, 'water' if not HH else 'mudbank', tw(st, '#cfe0c4', None, '#6d6a58'))]
    if not HH: o += [jet(st, h, .05, i).mv(x, y, zp + .02) for i, (x, y, h) in enumerate(((-2.1, -1.0, .52), (0, -1.25, .66), (2.1, -1.0, .52)))]
    # ---- forecourt
    in_ = lambda x, y: ~((np.abs(x) < 3.8) & (y > -.2 - 2.45 * np.sqrt(np.clip(1 - (x / 3.8) ** 2, 0, 1)) ** .72)); rd = tc(st, '#b4543c', None, '#5c4038'); o.append(boxes([[0, -2.15, zp / 2 - .01]], [[12.6, 4.3, zp - .03]], .02, 'concrete', kb)); o.append(herring(st, -6.25, -4.15, 6.25, .0, zp - .02, rd, 1, keep=in_)); o.append(boxes([[0, -4.26, zp / 2]], [[12.9, .26, zp + .02]], .02, 'concrete', kb)); o.append(boxes([[0, -4.75, .06]], [[3.0, .8, .12]], .02, 'concrete', kb))
    st_ = seen(st, 'cityrender', '#63564a', '#4b483f')
    for s in (-1, 1):
        px, py = s * 4.35, -3.0; o.append(join([boxes([[0, 0, .42], [0, 0, .06], [0, 0, .90], [0, 0, .99]], [[1.16, 1.0, .84], [1.26, 1.10, .12], [1.26, 1.10, .10], [1.38, 1.22, .10]], .02, 'limewash', wh), stoneelephant(st, 1.62, True, 'plaster', st_).rot('z', s * 24).mv(0, .06, 1.03)]).rot('z', s * 8).mv(px, py, zp - .02))
        if not HH and st.lod == 0:
            tp = ar(px, py, 0) + ar(*(rotm('z', s * 32)[:2, :2] @ ar(0, -.62 * 1.62 + .1)), zp + 1.0 + 1.66); u = np.linspace(0, 1, 9)[:, None]; P = tp + ar(s * 1.15, -.15, .35) * u + ar(0, 0, -2.75) * u ** 2; o.append(rods(P[:-1], P[1:], .013, 5, 'foam'))
        o += [hedge(st, 2.5, 1.0, 1.30, 7 + s, .075, dens=1.).mv(s * 5.05, -.78, zp - .05), bush(st, 1.7, 1.0, .72, 17 + s, (2, 2, 0), .16, .9).mv(s * 6.35, -2.9, .02), bush(st, 1.2, .8, .55, 27 + s, (2, 2, 1), .15, .9).mv(s * 6.2, -1.75, zp - .1)]
        # basin with green tiles
        a, b = sorted((s * 1.75, s * 6.4)); B = np.array([(a, -6.5), (b, -6.5), (b, -4.75), (a, -4.75)]); B = cham(B, .28); gt_ = tc(st, '#3f8f78', None, '#30463c'); o += [ring(st, B, [(0, 0), (0, .42), (-.26, .42), (-.27, .10)], 'limewash', .01, .02, tint=wh), ring(st, off(B, -.275), [(0, .08), (0, .40)], 'citytile', .01, 0, tint=gt_).flip(), slab(off(B, -.27), .24 if not HH else .12, 'water' if not HH else 'mudbank', tw(st, '#b9dccc', None, '#6d6a58'))]
        # beds of coloured shrubs
        yl, rb = ar(1.5, 1.45, .55), ar(1.35, .50, .38); o += [bush(st, 3.0, 2.0, .85, 61 + s, (0, 1), .19, .85).tint(yl * st.pick(1, .5, 1)).mv(s * 8.6, -5.4, 0), bush(st, 3.4, 1.7, .95, 63 + s, (0, 1), .19, .85).tint(rb * st.pick(1, .5, 1)).mv(s * 9.6, -4.0, 0), bush(st, 2.6, 1.3, .70, 65 + s, (0, 1), .18, .85).tint(yl * st.pick(1, .5, 1)).mv(s * 8.9, -2.8, 0)]
        # drive with steel gates, guard house
        for x in (6.98, 11.25): o.append(boxes([[s * x, .5, 1.25]], [[.34, .34, 2.5]], .015, 'limewash', tc(st, '#b0452e', None, '#5c352b'))); o.append(boxes([[s * x, .5, 2.55]], [[.46, .46, .10]], .015, 'limewash', wh))
        o.append(steelgate(st, 2.0, 1.85, 1).rot('z', (78 if s > 0 else 102)).mv(s * 7.16, .55, 0)); o.append(steelgate(st, 2.0, 1.85, 2).rot('z', (112 if s > 0 else 68) if not HH else (165 if s > 0 else 15)).mv(s * 11.07, .55, 0))
        gh = join([_box(st, -1.5, -1.3, 1.5, 1.3, .15, 2.85, wh, {0: [(.55, .95, 2.45, 2.2)], 1: [(.6, .95, 2.0, 2.2)], 3: [(.6, .95, 2.0, 2.2)]}, seed=33 + s), boxes([[0, -.2, .08]], [[4.0, 3.8, .16]], .02, 'concrete', kb), hip(st, 2.35, 2.25, 2.75, 4.35, 'rooftile', tw(st, '#ffffff', None, '#6d655c'), .12, seed=6 + s), boxes([[x, -1.95, 1.45] for x in (-1.8, 1.8)], [.20, .20, 2.7], .015, 'limewash', wh)]); o.append(gh.mv(s * 13.2, 1.4, 0))
        rr = tc(st, '#a3271f', None, '#54302a'); X = np.arange(0, 3.01, .20); o.append((rods(np.c_[X, 0 * X, 0 * X + .1], np.c_[X, 0 * X, 0 * X + .92], .012, 5, 'metal', rr) + rods([(0, 0, .12), (0, 0, .92)], [(3, 0, .12), (3, 0, .92)], .022, 6, 'metal', rr) + rods([(x, 0, 0) for x in (0, 1.5, 3)], [(x, 0, 1.0) for x in (0, 1.5, 3)], .03, 6, 'metal', rr)).mv(11.7 if s > 0 else -14.7, -1.2, 0))
    if HH: o += [nightlamp(st, 1.2).mv(-4.6, -2.6, 1.86), nightlamp(st, 1.2).mv(3.4, -1.4, .28), vines(st, 5.5, 3.0, 9, 3, size=.30).mv(-6.0, -.10, .1), vines(st, 3.6, 4.4, 7, 9, size=.32).mv(2.2, -.12, .1), vines(st, 2.6, 2.6, 5, 11, size=.30).mv(-14.5, .05, .1)]
    return join([q for q in o if q is not None])
# ------------------------------------------------------------------ Ang Kaew
# Photograph: Commons, category "Chiang Mai University": the reservoir on a rainy day, seen along its bank. It shows no pavilion; no other picture of one was found, so AngKaew_Pavilion is my own design in the manner of the Sala Tham.
# - The bank is plain mown grass, bright green, falling in a soft hollow curve to the water. No wall, no pitching, no railing.
# - At the water a ragged line of loose stones: fist to half a metre, brown, rust red, some pale ones; they lie in drifts, partly sunk in earth and grass, with bare wet soil between.
# - Water plants grow between the stones; pads float in front. A few black old stakes stand in the water, single or in pairs, not upright.
# - The path runs on top of the bank, with a low concrete kerb.
def stone_(st, seed, n=None):
    """one loose field stone about 1 m across, lying on z = 0"""
    from . import a_nature as N; g = RNG(seed); v, f = N.ico(L3_(st, 2, 1, 0) if n is None else n); d = 1 + .34 * vnoise(v, 1.3, seed, 2)[:, None] + .10 * vnoise(v, 4., seed + 3, 2)[:, None]; w = v * d
    for _ in range(4): q = nz(g.normal(size=3)); e = w @ q; w = w - np.maximum(e - .62 - .2 * g.random(), 0)[:, None] * q * .85
    w = w * ar(.5, .36 + .1 * g.random(), .30 + .08 * g.random()); w = w - [0, 0, w[:, 2].min() * .72]; k = np.clip((w[:, 2:3] + .05) / .30, 0, 1); return boxuv(Part(w, f, None, mid('rock'), .62 + .45 * k * ar(1, 1, 1)))
_ST = {}
def stones(st, P, S, seed=0, wet=None):
    """loose stones at the points P with the sizes S"""
    key = (st.k, st.lod); g = RNG(seed)
    if key not in _ST: _ST[key] = [stone_(st, 900 + i) for i in range(6)]
    c = np.array([(.98, .86, .74), (.86, .66, .52), (1.05, 1.0, .92), (.74, .68, .62), (.92, .74, .58), (.62, .56, .52)]) * st.pick(1, .55, 1); k = g.integers(0, 6, len(P)); o = []; P = np.asarray(P, float); S = np.asarray(S, float); t = c[g.integers(0, 6, len(P))] * (.8 + .35 * g.random(len(P)))[:, None]
    if wet is not None: t = t * np.where(P[:, 2:3] < wet, .55, 1)
    for i in range(6):
        q = k == i
        if q.any(): o.append(arr(_ST[key][i], rots('z', g.random(q.sum()) * 360), P[q], S[q][:, None] * np.ones(3), t[q]))
    return join(o)
@asset('AngKaew_Embankment', 'Chiang Mai University', 'คันหินริมอ่างแก้ว')
def angkaew_bank_(st):
    """8 m of the reservoir bank: mown slope, drift of loose stones at the water, path on top. Both ends fit together"""
    from . import a_nature as N; g = RNG(7); HH = st.k == 'H'; o = []; L = 8.; sx = lambda x, a=0.: np.sin(2 * np.pi * (x / L) + a)
    base = lambda y: np.interp(y, [-3.45, -2.9, -2.3, -1.8, -1.0, .2, 1.2, 1.7, 4.6], [-.42, -.16, .06, .26, .58, 1.18, 1.72, 1.86, 1.90])
    shore = lambda x: .22 * sx(x, .7) + .10 * sx(2 * x, 2.1)                    # the water line wanders, with the length of the module as its period
    zf = lambda x, y: base(np.asarray(y) + shore(np.asarray(x)) * np.clip((1.0 - np.asarray(y)) / 3, 0, 1)) + .035 * sx(x * 3, np.asarray(y) * 2.1) * np.clip((1.5 - np.asarray(y)), 0, 1) + .02 * sx(x * 5, np.asarray(y) * 3.7) * np.clip((1.5 - np.asarray(y)), 0, 1)
    X, Y = np.linspace(-4, 4, L3_(st, 41, 21, 6)), np.r_[np.linspace(-3.45, 1.55, L3_(st, 30, 14, 5))]; ex = lambda y: -1.62 + 0 * y
    for a, b, m, t in ((-3.45, -1.75, 'mudbank', tw(st, '#c8b49a', None, '#5d5546')), (-1.75, 1.60, 'grass', tw(st, '#ffffff', None, '#8a8660'))):
        yy = np.linspace(a, b, L3_(st, 12 if m == 'mudbank' else 22, 7, 3)); V = np.stack([np.stack([X, np.full(len(X), y), zf(X, np.full(len(X), y))], 1) for y in yy], 1); p = grid(V, m); p = p if normals(p)[:, 2].sum() > 0 else p.flip(); w = np.clip(.72 + 1.2 * (p.v[:, 2:3] + .05), .55, 1) if m == 'mudbank' else 1; n = .10 * vnoise(np.c_[np.cos(2 * np.pi * p.v[:, 0] / L) * 1.6, np.sin(2 * np.pi * p.v[:, 0] / L) * 1.6, p.v[:, 1]], 1., 4, 2)[:, None]; o.append(p.tint(np.asarray(t) * w * (1 + n)))
    # path with kerbs, verge behind
    zt = 1.88; cc = tc(st, '#dcd6ca', None, '#75726a'); o += [quads([[(-4, 1.72, zt), (4, 1.72, zt), (4, 3.55, zt), (-4, 3.55, zt)]], 'paver', None, tc(st, '#e6d6c8', None, '#6f6a60')), boxes([[-4 + (i + .5), y, zt - .06] for i in range(8) for y in (1.64, 3.63)], [[.988, .15, .22]], .015, 'concrete', st.tints(16, .10, .02) * cc)]
    v = quads([[(-4, 3.70, zt - .02), (4, 3.70, zt - .02), (4, 4.55, zt + .03), (-4, 4.55, zt + .03)]], 'grass', None, tc(st, '#ffffff', None, '#8a8660')); o.append(v)
    for y0_, y1_, sg, ph in ((1.12, 1.66, 1, .3), (4.05, 3.60, -1, 2.2)):         # its edge wanders with the length of the module
        X_ = np.linspace(-4, 4, L3_(st, 81, 33, 9)); w_ = np.clip(.02 + .11 * np.sin(2 * np.pi * X_ / L + ph) + .09 * np.sin(6 * np.pi * X_ / L + 2 * ph) + .06 * np.sin(14 * np.pi * X_ / L + ph) + .04 * np.sin(26 * np.pi * X_ / L), -.09, .4); F_ = lambda y, z: np.c_[X_, np.full(len(X_), y), np.full(len(X_), z)]; ym = (y0_ + y1_) / 2; zb_ = lambda y: float(base(y)) if sg > 0 else zt + .012; V = np.stack([F_(y0_, zb_(y0_) - .02), F_(y0_ + .35 * (y1_ - y0_), zb_(y0_ + .35 * (y1_ - y0_)) + .035), F_(y0_ + .75 * (y1_ - y0_), (zb_(y0_ + .75 * (y1_ - y0_)) + zt) / 2 + .055), np.c_[X_, y1_ + sg * w_, np.full(len(X_), zt + .062)], np.c_[X_, y1_ + sg * (w_ + .035), np.full(len(X_), zt - .02)]], 1); q = grid(V, 'grass'); o.append((q if normals(q)[:, 2].sum() > 0 else q.flip()).tint(tw(st, '#ffffff', None, '#8a8660')))
        if st.lod < 2: m_ = L3_(st, 1500, 260, 0); xg = g.random(m_) * 8 - 4; yg = y1_ + sg * (np.interp(xg, X_, w_) - .20 * g.random(m_) ** 1.5 + .02); o.append(N.grassblades(st, g, np.c_[xg, yg, np.full(m_, zt + .05)], g.uniform(.05, .13, m_) * st.pick(1, 2.4, 1), .008 * (1, 3, 1)[st.lod], .5, .4, 3, st.pick(.14, .6, .1)))
    # stones in drifts
    n = L3_(st, 250, 90, 22); u = g.random(n * 4); x = u * 7.7 - 3.85; dr = .5 + .5 * sx(x * 2, 1.0) * sx(x, 4.); y = -2.05 + g.normal(size=len(x)) * (.20 + .34 * g.random(len(x))) - shore(x); k = (g.random(len(x)) < .30 + .75 * dr) & (y > -3.3) & (y < -.9); x, y = x[k][:n], y[k][:n]; s = .13 + .20 * g.random(len(x)) ** 2 + .40 * (g.random(len(x)) < .10) * g.random(len(x)); s = s * (1 + .4 * np.clip(-1.9 - y, 0, 1)); o.append(stones(st, np.c_[x, y, zf(x, y) - s * .10], s * 1.25, 3, .10))
    # mown grass, taller tufts between the stones, water plants
    m = L3_(st, 9000, 1500, 0); q = np.c_[g.random(m) * 8 - 4, g.random(m) ** .85 * 3.35 - 1.78] if m else np.zeros((0, 2))
    if m: h = g.uniform(.05, .11, m) * st.pick(1, 3.4, 1) * (1, 2.2, 1)[st.lod]; o.append(N.grassblades(st, g, np.c_[q, zf(q[:, 0], q[:, 1]) - .008], h, .007 * (1, 3, 1)[st.lod], .45, .4, 3, st.pick(.12, .6, .1)))
    if st.lod < 2:
        gr = RNG(61); ny = L3_(st, 56, 18, 0); m_ = L3_(st, 620, 120, 0)
        for s_ in (-1, 1):
            for a, b, zz in ((-1.80, 1.58, None), (3.72, 4.55, zt + .01)):
                yy = np.linspace(a, b, max(4, int(ny * (b - a) / 3.4))); ze_ = zf(np.full(len(yy), 4. * s_), yy) if zz is None else np.full(len(yy), zz); w_ = (.05 + .16 * np.clip(.5 + .9 * vnoise(np.c_[yy * 2.6, 0 * yy + s_, 0 * yy], 1., 9, 3), 0, 1)) * np.sin(np.pi * np.clip((yy - a) / (b - a), .06, .94)) ** .3; V = np.stack([np.c_[np.full(len(yy), 4. * s_ - .02 * s_), yy, ze_ + .004], np.c_[s_ * (4 + .55 * w_), yy, ze_ - .015], np.c_[s_ * (4 + w_), yy, ze_ - .06 - .45 * w_], np.c_[s_ * (4 + .7 * w_), yy, ze_ - .12 - .9 * w_]], 1); q = grid(V, 'grass'); q = q if (normals(q)[:, 2]).sum() > 0 else q.flip(); o.append(q.tint(tw(st, '#ffffff', None, '#8a8660') * .9))
                n_ = int(m_ * (b - a) / 3.4); yb = a + (b - a) * gr.random(n_); wb = np.interp(yb, yy, w_) * gr.random(n_); zb = np.interp(yb, yy, ze_) - .5 * wb * (wb > .06); o.append(N.grassblades(st, gr, np.c_[s_ * (4 + wb), yb, zb], gr.uniform(.08, .17, n_) * st.pick(1, 2.4, 1), .008 * (1, 3, 1)[st.lod], .9, .8, 4, st.pick(.12, .6, .1), None, (0 if s_ > 0 else np.pi) + gr.normal(0, .55, n_)))
    m = L3_(st, 46, 16, 6); wx = g.random(m) * 7.6 - 3.8; wy = -1.75 + g.normal(size=m) * .28 - shore(wx); o.append(weeds(st, np.c_[wx, wy, zf(wx, wy)], 4, st.pick(.26, .5, .3))); m = L3_(st, 26, 10, 4); o.append(weeds(st, np.c_[g.random(m) * 7.6 - 3.8, 3.80 + g.random(m) * .6, np.full(m, zt)], 5, st.pick(.16, .5, .3)))
    if st.lod < 2: o.append(boxes([[2.55, -3.15, .10], [2.80, -3.02, .22]], [[.10, .10, 1.2], [.09, .09, 1.35]], .015, 'greywood', (.45, .40, .36), rots('y', [5, -4])))
    return join(o)
def kalae_(st, h=1.1, m='silverwood', tint=None):
    """crossed carved horns on the ridge end, front to -y"""
    o = []
    for s in (-1, 1): t = np.linspace(0, 1, 9); c = np.c_[s * (-.10 + .62 * t + .10 * np.sin(t * 5)), h * t]; w = .10 * (1 - .55 * t) + .02; o.append(prism(np.r_[c + np.c_[w, 0 * w], (c - np.c_[w, 0 * w])[::-1]], .05, .008, m).mv(0, -.03 * s, 0)); o += [horn(np.array([(s * (.02 + .50 * a), -.03 * s, h * a), (s * (.20 + .5 * a), -.03 * s, h * a + .02), (s * (.22 + .5 * a), -.03 * s, h * a + .16)]), np.array([.045, .035, .004]), m, .5, 5) for a in (.35, .6)] if st.lod < 2 else []
    return join(o) if tint is None else join(o).tint(tint)
@asset('AngKaew_Pavilion', 'Chiang Mai University', 'ศาลาริมน้ำ อ่างแก้ว')
def angkaew_pav_(st):
    """sala in the lake on concrete piers: white posts, steep two-stage tiled roof with crossed horns, gangway to the bank (+y)"""
    g = RNG(2); HH = st.k == 'H'; o = []; z = 1.5; a = 2.75; wd = tw(st, '#a88a6c', None, '#8a8276'); wh = tc(st, '#f1efe8', None, '#8f8d82'); rt = tw(st, '#f2e4dc', None, '#6d6258'); dk = 'teakdark'; X = (-2.35, 0, 2.35); Cc = tc(st, '#d6d1c6', None, '#77746a')
    for x in X:
        for y in X: o.append(lathe([(.20, 0), (.185, z - .50), (.30, z - .46), (.30, z - .34)], st.n(14, 7), 'concrete', cap=False).tint(lambda v: Cc * np.where(v[:, 2:3] < .30, .55, 1) * np.where(v[:, 2:3] < .12, ar(.8, .95, .7), 1)).mv(x, y, 0))
    o += [boxes([[0, y, z - .24] for y in X], [[5.5, .22, .22]], .012, 'concrete', Cc), boxes([[x, 0, z - .245] for x in X], [[.22, 5.5, .21]], .012, 'concrete', Cc), beams([(x, -a, z - .09) for x in np.linspace(-a + .2, a - .2, 9)], [(x, a, z - .09) for x in np.linspace(-a + .2, a - .2, 9)], .06, .10, 0, dk), deck(st, -a, -a, a, a, z, seed=1, tint=wd)]
    o.append(boxes([[0, s * (a + .02), z - .10] for s in (-1, 1)], [[2 * a + .08, .05, .20]], .008, dk)); o.append(boxes([[s * (a + .02), 0, z - .10] for s in (-1, 1)], [[.05, 2 * a + .08, .20]], .008, dk))
    E = 2.55; P = [(x, y) for x in X for y in X if abs(x) + abs(y) > 1 and not (x == 0 and y > 0)]
    for x, y in P: o += [boxes([[x, y, z + E / 2]], [[.19, .19, E]], .018, 'limewash', wh), loft([(.17, 0), (.17, .26), (.145, .32), (.12, .36)], 'square', b=.015, m='limewash', r=.01).tint(wh).mv(x, y, z), boxes([[x, y, z + E - .07]], [[.30, .30, .10]], .015, 'limewash', wh)]
    zp = z + E + .10; r = X[2]; o += [beams([(-3.0, s * r, zp) for s in (-1, 1)], [(3.0, s * r, zp) for s in (-1, 1)], .14, .22, .01, dk), beams([(s * r, -3.0, zp + .02) for s in (-1, 1)], [(s * r, 3.0, zp + .02) for s in (-1, 1)], .14, .22, .01, dk)]
    for x, y in P:                                                             # eave brackets of carved boards
        if st.lod > 1: continue
        for ax_ in (0, 1):
            c = (x, y)[ax_]
            if abs(c) < 1: continue
            b = prism([(0, 0), (.62, .62), (.62, .74), (.40, .66), (.22, .50), (.10, .30), (0, .22)], .05, .008, dk); b = b if ax_ == 0 else b.rot('z', 90); o.append((b if c > 0 else b.rot('z', 180)).mv(x + (.09 * np.sign(x) if ax_ == 0 else 0), y + (.09 * np.sign(y) if ax_ == 1 else 0), z + E - .72))
    zE, z1 = z + E - .12, z + E + 1.32; o.append(skirt(st, (-3.75, -3.75, 3.75, 3.75), zE, (-1.75, -1.55, 1.75, 1.55), z1, 3, 'rooftile', rt, wh * .95, .09, under=dk, hm='limewash')); o.append(boxes([[0, s * 3.72, zE - .02] for s in (-1, 1)], [[7.5, .05, .16]], .006, dk)); o.append(boxes([[s * 3.72, 0, zE - .02] for s in (-1, 1)], [[.05, 7.5, .16]], .006, dk))
    o.append(boxes([[0, 0, z1 + .10]], [[3.36, 3.0, .50]], .01, dk)); W, H_, Eg = 2.05, z + E + 3.55, z + E + 1.30; o.append(gface(st, W, H_, Eg, -2.15, 2.15, 9, 'rooftile', rt, None, wh * .95, .10, 'limewash'))
    for s in (0, 180): o.append((gboard(st, W, H_, Eg, -2.20, wd * .85, .26, False, True, gt=tc(st, '#b08d4c', None, '#6b6048')) + kalae_(st, .95, 'silverwood', wd * .85).mv(0, -2.24, H_ - .20)).rot('z', s)); zz = np.linspace(Eg + .15, H_ - .35, 6); w = (W - .30) * (H_ - zz) / (H_ - Eg); o.append((prism(np.r_[np.c_[w, zz], np.c_[-w, zz][::-1]], .05, .005, 'silverwood').tint(wd * .75).mv(0, -1.62, 0) + (bars([(x - .012, Eg + .2, x + .012, Eg + .2 + max(.05, (W - .4 - abs(x)) * (H_ - Eg) / W)) for x in np.linspace(-1.4, 1.4, 15)], -1.665, .03, 0, 'silverwood', wd * .55) if not st.lod else Part())).rot('z', s))
    # seats with sloping backs along three sides
    for (cx, cy, L, rz) in ((0, -r + .02, 4.5, 0), (-r + .02, 0, 4.5, -90), (r - .02, 0, 4.5, 90)):
        t = st.tints(9, .16, .03) * wd; q = boxes([[0, .16 + d, .44] for d in (0, .13, .26)], [[L, .115, .035]], .006, 'teak', t[:3]) + boxes([[x, .28, .21] for x in np.linspace(-L / 2 + .2, L / 2 - .2, 4)], [[.07, .34, .42]], .008, dk) + rods([(-L / 2, -.16, .92)], [(L / 2, -.16, .92)], .035, 7, 'teak', wd) + (beams([(x, .06, .44) for x in np.arange(-L / 2 + .1, L / 2, .16)], [(x, -.16, .90) for x in np.arange(-L / 2 + .1, L / 2, .16)], .028, .028, 0, 'teak', wd * .92) if st.lod < 2 else Part()); o.append(q.rot('z', rz).mv(cx, cy, z))
    # gangway to the bank
    y1 = 6.35; o += [deck(st, -.85, a + .05, .85, y1, z, along='x', seed=6, tint=wd), beams([(s * .68, a, z - .14) for s in (-1, 1)], [(s * .68, y1, z - .14) for s in (-1, 1)], .10, .18, .008, dk)]; o += [lathe([(.13, 0), (.12, z - .22)], 10, 'concrete', cap=False).tint(Cc).mv(s * .68, 5.2, 0) for s in (-1, 1)]
    for s in (-1, 1): Yp = np.linspace(a + .15, y1 - .1, 4); o += [boxes([[s * .80, y, z + .52] for y in Yp], [[.10, .10, 1.04]], .01, 'limewash', wh), rods([(s * .80, a + .1, z + h) for h in (.98, .55)], [(s * .80, y1 - .05, z + h) for h in (.98, .55)], .028, 7, 'metal', tc(st, '#8c3a2c', None, '#50342c'))]
    o.append(lathe([(.02, 0), (.12, -.05), (.15, -.20), (.10, -.30), (.02, -.33)], 14, 'glow', cap=False).flip().mv(0, 0, z + E - .28) + rods([(0, 0, z + E - .28)], [(0, 0, z + E + .1)], .008, 5, 'steel'))
    # old stakes in the water, as in the photograph
    if st.lod < 2: S_ = [(-3.5, -2.9, 1.0, 4), (-3.8, -3.3, .8, -6), (-3.35, -3.5, 1.15, 3), (3.4, -3.6, .7, 8)]; o += [lathe([(.055, 0), (.050, h * .9), (.03, h)], 7, 'greywood', cap=False).tint((.42, .37, .33)).rot('y', t).mv(x, y, 0) for x, y, h, t in S_]
    if HH: o += [vines(st, 5.0, 3.4, 6, 3, size=.34).mv(-2.5, -a + .1, .4), vines(st, 7.2, 1.3, 14, 4, True, size=.32).mv(-3.6, -3.80, zE - 1.25)]
    return join(o).mv(0, -1.4, 0)
@asset('AngKaew_Walkway', 'Chiang Mai University', 'สะพานทางเดินสู่ศาลา อ่างแก้ว')
def angkaew_walk_(st):
    """4 m of gangway along y that joins the lake sala to its bank: the deck stands 1.5 m high like the sala's, piers every 2 m; put as many as needed end to end"""
    HH = st.k == 'H'; z = 1.5; L = 2.; wd = tw(st, '#a88a6c', None, '#8a8276'); wh = tc(st, '#f1efe8', None, '#8f8d82'); Cc = tc(st, '#d6d1c6', None, '#77746a'); rd = tc(st, '#8c3a2c', None, '#50342c'); dk = 'teakdark'
    o = [deck(st, -.85, -L, .85, L, z, along='x', seed=9, tint=wd), beams([(s * .68, -L, z - .14) for s in (-1, 1)], [(s * .68, L, z - .14) for s in (-1, 1)], .10, .18, .008, dk), beams([(-.80, y, z - .30) for y in (-1, 1)], [(.80, y, z - .30) for y in (-1, 1)], .14, .16, .008, 'concrete', Cc)]
    for y in (-1, 1): o += [lathe([(.13, -.9), (.13, 0), (.12, z - .36)], st.n(12, 7), 'concrete', cap=False).tint(lambda v: Cc * np.where(v[:, 2:3] < .30, .55, 1) * np.where(v[:, 2:3] < .12, ar(.8, .95, .7), 1)).mv(s * .68, y, 0) for s in (-1, 1)]
    for s in (-1, 1):
        Y = (-1.5, -.5, .5, 1.5); br = HH and s > 0                                 # horror: one length of rail has come down and leans on the deck
        o.append(boxes([[s * .80, y, z + .52] for y in Y], [[.10, .10, 1.04]], .01, 'limewash', wh))
        for h in (.98, .55): o.append(rods([(s * .80, -L, z + h)], [(s * .80, .5 if br and h > .9 else L, z + h)], .028, 7, 'metal', rd))
        if br: o.append(rods([(s * .80, .55, z + .95)], [(s * .55, 1.95, z + .06)], .028, 7, 'metal', rd))
    if HH: o.append(vines(st, 3.4, .9, 9, 4, True, size=.28).mv(-1.7, 0, .75).rot('z', 90).mv(-.92, 0, 0))
    return join(o)
# ------------------------------------------------------------------ railway station
# Photographs: Commons "Chiang Mai Railway Station" (frontal view 2016 and two details, wide view 2012, older white version, sign).
# - Asymmetrical: slim clock tower on the left, one long low hall under a single steep roof, tall steep-gabled block on the right that stands 4 m forward.
# - Tower 4.4 m square, cream with red-brown strips on its edges; five pierced X blocks one above the other; white clock with black numerals in a thick red-brown ring; loose cables hang from the balcony.
# - Balcony with cream balusters between red-brown posts and rails; belfry with cornices and white windows; three stacked dark red roofs with gold corner flames and hips, gold ringed spire.
# - Hall roof: glazed tiles of a dull maroon with worn dark patches, yellow ridge; at the left end the eave comes down lower over three tall white windows; elsewhere a dark flat gutter board.
# - Entrance: 19 m wide opening with four dark bays, corners cut round, orange carved rail above, white sign boxes; three small windows with red frames to the left.
# - Green name board with white letters on green posts in front of the roof.
# - Right block: skirt roof with yellow hips on a cream ground floor with a dark red middle panel, small lattice windows; above it a gable wall of cream panels in a red-brown timber grid, two pairs of windows with a row of round dots between;
#   steep roof (60 degrees) that hangs over 1.8 m, white bargeboards with a red outer edge, red flame ends, red spike, red purlin heads.
# - Red-white kerb, hedges, white lamp posts with a bunch of small globes, air conditioners on the wall. (Flags and the emblem on the green plinth left out, the plinth itself too: it stands in the square.)
def lattwin(st, w, h, fr=None, mul=0, seed=0, dx=.30):
    """small casement with diamond lattice; x centred, z from 0, wall plane y = 0"""
    wt = tw(st, '#eceae6', None, '#8d8a80'); o = [quads(rq([(-w / 2, 0, w / 2, h)], .05), 'cityroom', cuv([T.cell((2, 5, 7, 9, 3)[seed % 5])]), st.pick(ar(.55, .6, .6), ar(.25, .27, .26), 1)), quads(rq([(-w / 2, 0, w / 2, h)], .03), 'glass', None, (.7, .75, .75)), bars([(-w / 2, 0, -w / 2 + .055, h), (w / 2 - .055, 0, w / 2, h), (-w / 2, 0, w / 2, .055), (-w / 2, h - .055, w / 2, h)] + [(-w / 2 + w * i / (mul + 1) - .02, 0, -w / 2 + w * i / (mul + 1) + .02, h) for i in range(1, mul + 1)], -.02, .06, .006, 'metal', wt)]
    if st.lod < 2 and dx:
        A_, B_ = [], []; k = h / w * 1.15
        for c in np.arange(-w / 2 - h / k, w / 2 + h / k, dx):
            for s in (1, -1):
                x0, x1 = c * s, c * s + s * h / k; t0, t1 = 0., 1.; d = x1 - x0; ta, tb = sorted(((-w / 2 - x0) / d, (w / 2 - x0) / d)); t0, t1 = max(t0, ta), min(t1, tb)
                if t1 - t0 > .04: A_.append((x0 + d * t0, .015, h * t0)); B_.append((x0 + d * t1, .015, h * t1))
        o.append(beams(A_, B_, .018, .02, 0, 'metal', wt, up=(0, 1, 0)))
    if fr is not None: t = .09; o.append(bars([(-w / 2 - t, -t, w / 2 + t, 0), (-w / 2 - t, h, w / 2 + t, h + t), (-w / 2 - t, 0, -w / 2, h), (w / 2, 0, w / 2 + t, h)], -.045, .08, .008, 'paint', fr)); o.append(bars([(-w / 2 - t - .05, -t - .05, w / 2 + t + .05, -t + .01)], -.09, .12, .01, 'paint', fr))
    return join(o)
def bunchlamp(st, h=2.6, tint=None):
    """white cast lamp post with four small lanterns and one on top"""
    t = tc(st, '#eceae4', None, '#8a877c') if tint is None else tint; o = [lathe([(.16, 0), (.16, .06), (.09, .14), (.055, .30), (.04, .5), (.032, h - .25), (.06, h - .2), (.03, h - .1), (.02, h)], 10, 'metal', cap=False).tint(t)]; g_ = 'glow' if st.k == 'S' else 'metal'
    for a in (0, 90, 180, 270): c = np.array([(0, 0, h - .30), (.16, 0, h - .36), (.28, 0, h - .28), (.30, 0, h - .18)]); o.append((rods(c[:-1], c[1:], .012, 5, 'metal', t) + lathe([(.03, 0), (.07, .05), (.08, .16), (.04, .22), (.01, .28)], 8, g_, cap=False).tint((1, 1, .97)).mv(.30, 0, h - .18)).rot('z', a))
    o.append(lathe([(.03, 0), (.08, .06), (.09, .18), (.045, .25), (.01, .32)], 8, g_, cap=False).tint((1, 1, .97)).mv(0, 0, h - .02)); return join(o)
def cornerspire(st, h, r, tint):
    """gold crown of a roof: stacked rings that taper to a needle"""
    p = [(r, 0), (r * 1.05, h * .05), (r * .86, h * .10), (r * .80, h * .20), (r * .95, h * .23), (r * .55, h * .27), (r * .72, h * .32), (r * .40, h * .37), (r * .58, h * .42), (r * .30, h * .47), (r * .44, h * .52), (r * .20, h * .57), (r * .28, h * .62), (r * .10, h * .68), (r * .05, h * .86), (.004, h)]; return lathe(p, st.n(16, 7), 'gilt', r=.01, cap=False).tint(tint)
@asset('RailwayStation', 'Railway Station', 'สถานีรถไฟเชียงใหม่')
def railwaystation_(st):
    """clock tower with stacked roofs, long tiled hall, steep-gabled block in a timber grid"""
    g = RNG(97); HH = st.k == 'H'; o = []; dk_ = st.pick(ar(.30, .27, .22), ar(1., 1., 1.), 1.); cr = tc(st, '#f0dfb6', None, '#8a8069'); rb = tc(st, '#a8452a', None, '#5a342a'); wh = tc(st, '#f1efe9', None, '#8f8d83'); ye = tc(st, '#e3bb3a', None, '#7d6a34'); rt = seen(st, 'tilepale', '#863e30', '#38241b'); gd = tw(st, '#ffffff', None, '#8b7d58'); pk = tc(st, '#f3e2cd', None, '#8c8170')
    # ---------------- hall
    xa, xb, y0, y1, ze, zr, yr = -19.4, 11.0, -2.6, 9.0, 3.75, 9.85, 3.2; k = (zr - ze) / (yr + 3.35)
    o.append(tface(st, (-14.4, -3.35, ze), (xb, -3.35, ze), (xb, yr, zr), (-14.4, yr, zr), 1, 'tilepale', rt)); yl = -4.25; zl = ze - (3.35 - 4.25) * -k; o.append(tface(st, (xa, yl, zl), (-14.4, yl, zl), (-14.4, yr, zr), (xa, yr, zr), 2, 'tilepale', rt * .97)); o.append(tface(st, (xb, y1 + .75, ze), (xa, y1 + .75, ze), (xa, yr, zr), (xb, yr, zr), 3, 'tilepale', rt)); o.append(ridge(st, (xa, yr, zr + .05), (xb, yr, zr + .05), .15, 'limewash', ye))
    o.append(bars([(xa, zl - .20, -14.4, zl - .02)], yl - .04, .08, .01, 'paint', rb)); o.append(boxes([[-14.42, -3.75, (ze + zl) / 2 - .06]], [[.08, 1.1, .5]], .01, 'paint', rb)); o.append(boxes([[(xa - 14.4) / 2, (yl + y0) / 2, zl - .16]], [[-14.4 - xa, y0 - yl, .05]], 0, 'paint', rb * .8))
    gt = tw(st, '#4a4d54', None, '#33342f'); o.append(boxes([[x + .72, -3.55, ze - .13] for x in np.arange(-14.4, 10.4, 1.44)], [[1.43, .42, .30]], .015, 'metal', st.tints(18, .10, .02) * gt)); o.append(boxes([[(-14.4 + 9.6) / 2, -3.0, ze - .10]], [[24.6, .9, .08]], 0, 'paint', cr * .8))
    # front wall: three tall windows, three small ones, wide opening
    tall = [(-18.75 + i * 1.45, .62, -17.65 + i * 1.45, 2.62) for i in range(3)]; sm = [(-13.1 + i * .95, 1.95, -12.55 + i * .95, 2.62) for i in range(3)]; op = (-9.6, .12, 9.9, 3.25); o.append(edge(wall(st, xb - xa, ze + .15, [tuple(np.array(q) - [xa, 0, xa, 0]) for q in tall + sm + [op]], 'limewash', .22, cr, seg=1.2, seed=3, dirt=.7), (xa, y0), (xb, y0)))
    o.append(wins(st, tall, y0 + .12, 2, (.32, .66), .055, .05, tint=wh, seed=4, kind='office')); o.append(bars([(a - .08, b - .12, c + .08, b) for a, b, c, d in tall] + [(a - .1, b, a, d) for a, b, c, d in tall] + [(c, b, c + .1, d) for a, b, c, d in tall], y0 - .05, .09, .008, 'paint', rb)); o.append(wins(st, sm, y0 + .12, 1, (), .05, .05, tint=wh, seed=5, kind='office')); o.append(bars([(a - .07, b - .07, c + .07, b) for a, b, c, d in sm] + [(a - .07, d, c + .07, d + .07) for a, b, c, d in sm] + [(a - .07, b, a, d) for a, b, c, d in sm] + [(c, b, c + .07, d) for a, b, c, d in sm], y0 - .04, .08, .008, 'paint', rb)); o.append(bars([(-13.35, 1.72, -10.45, 1.86), (xa, 0, op[0], .28), (op[2], 0, xb, .28)], y0 - .03, .05, .01, 'paint', rb))
    t = np.linspace(0, np.pi / 2, st.n(9, 4))
    for s, x in ((1, op[0]), (-1, op[2])): R = 1.1; c = np.c_[x + s * (R - R * np.cos(t)), op[3] - R + R * np.sin(t)]; o.append(prism(np.r_[c, [[x, op[3]]]], .22, .005, 'limewash').tint(cr).mv(0, y0 + .11, 0))
    # waiting hall behind the opening
    o += [quads([[(-9.6, y0, .12), (9.9, y0, .12), (9.9, y1, .12), (-9.6, y1, .12)]], 'cityterrazzo', None, ar(.75, .72, .68) * st.pick(.52, 1, 1)), quads([[(-9.6, y0 + .2, 3.45), (-9.6, y1, 3.45), (9.9, y1, 3.45), (9.9, y0 + .2, 3.45)]], 'paint', None, ar(.62, .60, .55) * dk_), edge(wall(st, y1 - y0, 3.5, (), 'limewash', tint=cr * .7 * dk_, seg=2, dirt=.4), (-9.6, y1), (-9.6, y0)), edge(wall(st, y1 - y0, 3.5, (), 'limewash', tint=cr * .7 * dk_, seg=2, dirt=.4), (9.9, y0), (9.9, y1))]
    bk = [(i * 3.2 + .5, .12, i * 3.2 + 2.7, 2.5) for i in range(6)]; o.append(edge(wall(st, 19.5, 3.5, bk, 'limewash', .2, cr * .75 * dk_, seg=1.6, dirt=.4), (-9.6, 4.6), (9.9, 4.6))); o.append(quads(rq([(a - 9.6, b, c - 9.6, d) for a, b, c, d in bk], 4.9), 'cityroom', cuv([T.cell(i) for i in (5, 6, 5, 7, 5, 6)]), st.pick(ar(.26, .27, .27), ar(.20, .22, .21), 1))); o.append(bars([(i * 3.2 - 9.2, 2.62, i * 3.2 - 6.8, 3.05) for i in range(6)], 4.55, .05, .01, 'metal', tc(st, '#2e6a4a', None, '#33453a')))
    PX = (-4.9, -.95, 3.4, 7.2); o.append(boxes([[x, y0 + .15, 1.75] for x in PX], [[.42, .42, 3.4]], .02, 'limewash', cr)); o.append(boxes([[x, y0 + .15, .30] for x in PX], [[.50, .50, .55]], .015, 'paint', rb)); o.append(boxes([[x, 1.2, 1.75] for x in PX], [[.42, .42, 3.4]], .02, 'limewash', cr * .85))
    if st.lod < 2: o += [boxes([[x + i * .56, y, .50] for x in (-8.4, -3.6, .6, 4.6) for i in range(4) for y in (-.6, .9)], [[.48, .44, .05]], .02, 'plastic', tc(st, '#d8772a', None, '#5d4634')), boxes([[x + i * .56, y + .22, .76] for x in (-8.4, -3.6, .6, 4.6) for i in range(4) for y in (-.6, .9)], [[.48, .05, .42]], .02, 'plastic', tc(st, '#d8772a', None, '#5d4634')), boxes([[x + .84, y, .30] for x in (-8.4, -3.6, .6, 4.6) for y in (-.6, .9)], [[2.2, .06, .34]], 0, 'metal', (.4, .4, .4))]; o += [fluor(st, 1.3, (not HH) or i == 2).mv(x, 1.0, 3.38) for i, x in enumerate((-7.5, -3, 1.3, 5.4, 8.6))]
    # orange carved rail with small red pendants, white boxes over the bays
    og = tc(st, '#c97a2c', None, '#5f4527'); o.append(bars([(-5.1, 3.02, 9.9, 3.16)], y0 - .42, .34, .01, 'paint', og)); o.append(bars([(-5.1, 3.18, 9.9, 3.24), (-5.1, 2.95, 9.9, 3.0)], y0 - .45, .05, .005, 'gilt', gd)); o += [K.leaf(.20, .16, .03, 'gilt', 0, .6).rot('x', 180).tint(gd).mv(x, y0 - .42, 3.0) for x in np.arange(-4.9, 9.8, L3_(st, .42, .84, 5))] if st.lod < 2 else []; o.append(boxes([[x, y0 - .30, 3.32] for x in (-3.0, 1.2, 5.3)], [[1.0, .5, .22]], .015, 'metal', wh)); o.append(boxes([[x, y0 - .60, 3.05] for x in (-5.0, -.95, 3.4, 7.2)], [[.42, .04, .42]], .01, 'paint', rb, rots('y', [45] * 4)))
    # name board
    gn = tc(st, '#69a51e', None, '#3f5226'); yb = -4.35; o += [boxes([[.25, yb, 4.95]], [[10.4, .12, 1.36]], .02, 'metal', gn), bars([(-4.95, 5.60, 5.45, 5.66), (-4.95, 4.24, 5.45, 4.30), (-4.95, 4.30, -4.89, 5.60), (5.39, 4.30, 5.45, 5.60)], yb - .085, .04, .008, 'gilt', gd), text(st, 'stationth', .62, .05, 'metal', wh, w=9.6).mv(.25, yb - .06, 4.86), text(st, 'stationen', .32, .04, 'metal', wh, w=9.4).mv(.25, yb - .06, 4.40)]; o.append(rods([(x, yb + .1, .0) for x in (-4.6, -.2, 5.1)], [(x, yb + .1, 5.6) for x in (-4.6, -.2, 5.1)], .05, 7, 'metal', gn)); o.append(rods([(x, yb + .1, 5.3) for x in (-4.6, -.2, 5.1)], [(x, -1.6, 5.35) for x in (-4.6, -.2, 5.1)], .03, 6, 'metal', gn))
    # platform side
    o.append(edge(wall(st, xb - xa, ze + .1, [(2 + 4.6 * i, .12, 4.4 + 4.6 * i, 2.7) for i in range(6)], 'limewash', .2, cr * .95, seg=1.6, seed=8, dirt=.8), (xb, y1), (xa, y1))); o.append(edge(quads(rq([(2 + 4.6 * i, .12, 4.4 + 4.6 * i, 2.7) for i in range(6)], .18), 'cityroom', cuv([T.cell(i) for i in (5, 6, 7, 5, 6, 7)]), st.pick(ar(.7, .7, .66), ar(.18, .2, .19), 1)), (xb, y1), (xa, y1))); o.append(bars([(xa, ze - .30, xb, ze - .08)], y1 + .70, .08, .01, 'paint', rb)); o.append(edge(wall(st, y1 - y0, ze, (), 'limewash', tint=cr, seg=1.4, seed=9), (xa + .01, y1), (xa + .01, y0)))
    zz = np.linspace(ze - .1, zr - .12, 12); yy0 = np.interp(zz, [ze, zr], [y0 - .75, yr]) + .12; yy1 = np.interp(zz, [ze, zr], [y1 + .75, yr]) - .12; q = grid(np.stack([np.c_[np.full(12, 0), yy1, zz], np.c_[np.full(12, 0), yy0, zz]], 0), 'limewash').tint(cr * .92); q = q if normals(q)[:, 0].sum() < 0 else q.flip(); o.append(q.mv(xa + .02, 0, 0)); o.append(q.flip().mv(xb - .02, 0, 0))
    # ---------------- tower
    cx, cy, a = -21.6, -1.6, 2.2; T_ = []; hb = 14.35; xs_ = [(1.55, 5.7 + i * .92, 2.35, 6.42 + i * .92) for i in range(5)]
    for i in range(4):
        P = rectp(-a, -a, a, a); H = xs_ if i in (0, 1) else (); w_ = wall(st, 2 * a, hb, H, 'limewash', .25, cr, seg=1.1, seed=20 + i, dirt=.6)
        if H:
            w_ = w_ + quads(rq(xs_, .24), 'paint', None, (.16, .15, .14)); A_ = [(x0, .10, z0_) for x0, z0_, x1, z1_ in xs_] + [(x1, .10, z0_) for x0, z0_, x1, z1_ in xs_]; B_ = [(x1, .10, z1_) for x0, z0_, x1, z1_ in xs_] + [(x0, .10, z1_) for x0, z0_, x1, z1_ in xs_]; w_ = w_ + beams(A_, B_, .09, .16, 0, 'limewash', wh * .95, up=(0, 1, 0)); w_ = w_ + bars([(x0, z0_, x1, z0_ + .06) for x0, z0_, x1, z1_ in xs_] + [(x0, z1_ - .06, x1, z1_) for x0, z0_, x1, z1_ in xs_] + [(x0, z0_, x0 + .06, z1_) for x0, z0_, x1, z1_ in xs_] + [(x1 - .06, z0_, x1, z1_) for x0, z0_, x1, z1_ in xs_], .02, .18, 0, 'limewash', wh * .95)
        w_ = w_ + bars([(0, 0, .14, hb), (2 * a - .14, 0, 2 * a, hb), (0, 0, 2 * a, .5), (.14, hb - .45, 2 * a - .14, hb - .20)], -.035, .06, .008, 'paint', rb); w_ = w_ + prism([(-.55, 0), (.55, 0), (0, -.42)], .06, .01, 'paint').tint(rb).mv(a, -.05, hb - .42); T_.append(edge(w_, P[i], P[(i + 1) % 4]))
        c = clock(st, 1.02, 11, 56, tint=tc(st, '#f4f3ef', None, '#b7b3a2'), rim=rb, m='metal', face='glowcold' if HH and i == 0 else 'paint'); c = c + lathe([(1.02, 0), (1.02, .16), (.96, .20), (.80, .20), (.78, .12)], st.n(40, 14), 'metal', cap=False).rot('x', 90).tint(rb)
        if st.lod == 0: c = c + join([text(st, f'n{j}', .185, .012, 'metal', (.08, .08, .085)).mv(math.sin(math.radians(30 * j)) * .63, -.083, math.cos(math.radians(30 * j)) * .63 - .075) for j in range(1, 13)])
        T_.append(c.mv(0, -a - .0, 11.95).rot('z', 90 * i))
        if not HH and st.lod < 2 and i < 2: x = -a + .35 + np.array([0, .75, 1.45, 2.6, 3.4]); T_.append(join([rods(np.c_[np.full(6, u) + .05 * np.sin(np.arange(6) + u), np.full(6, -a - .30), np.linspace(hb, hb - L_, 7)[:-1]], np.c_[np.full(6, u) + .05 * np.sin(np.arange(1, 7) + u), np.full(6, -a - .30), np.linspace(hb, hb - L_, 7)[1:]], .009, 4, 'rubber', (.2, .2, .2)) for u, L_ in zip(x, (4.4, 4.1, 3.2, 4.3, 3.9))]).rot('z', 90 * i))
    T_.append(ring(st, rectp(-a, -a, a, a), [(.0, hb - .25), (.34, hb + .10), (.50, hb + .10), (.50, hb + .42), (.56, hb + .42), (.56, hb + .56), (-.8, hb + .56)], 'paint', .01, .012, tint=rb, dirt=.4)); zb = hb + .56; b = a + .48
    T_ += [boxes([[sx_ * b, sy_ * b, zb + .55] for sx_ in (-1, 1) for sy_ in (-1, 1)], [[.22, .22, 1.12]], .012, 'paint', rb)]
    for i in range(4): T_.append((boxes([[0, -b, zb + .97]], [[2 * b - .2, .16, .12]], .012, 'paint', rb) + boxes([[0, -b, zb + .10]], [[2 * b - .2, .12, .10]], .01, 'paint', rb) + boxes([[0, -b, zb + .5]], [[.16, .18, .95]], .01, 'paint', rb) + boxes([[x, -b, zb + .53] for x in np.linspace(-b + .28, b - .28, L3_(st, 22, 12, 4)) if abs(x) > .12], [[.12, .10, .78]], .012, 'limewash', cr)).rot('z', 90 * i))
    c = 1.42; zt = zb + 2.55; T_.append(ring(st, rectp(-c, -c, c, c), [(.10, zb), (.10, zb + .28), (0, zb + .34), (0, zt - .62), (.08, zt - .56), (.08, zt - .44), (.18, zt - .36), (.18, zt - .20), (.30, zt - .10), (.30, zt)], 'limewash', .015, .012, tint=cr, dirt=.5))
    for i in range(4): T_.append((lattwin(st, .92, 1.15, wh, 1, i, 0).mv(0, -c - .03, zb + .62) + boxes([[s * (c - .12), -c - .02, zb + 1.1] for s in (-1, 1)], [[.22, .08, 1.5]], .01, 'limewash', cr)).rot('z', 90 * i))
    ro = rt * ar(.90, .85, .85); gg = gd * st.pick(ar(1.30, 1.12, .70), ar(1, 1, 1), 1.)
    for j, (e0, z0_, e1, z1_, fl) in enumerate(((2.28, zt - .02, 1.50, zt + .72, .92), (1.86, zt + .82, 1.12, zt + 1.55, .80), (1.45, zt + 1.62, .55, zt + 2.55, .66))):
        T_.append(skirt(st, (-e0, -e0, e0, e0), z0_, (-e1, -e1, e1, e1), z1_, 30 + j, 'tilepale', ro, gd, .055, hm='gilt')); T_.append(ring(st, rectp(-e0, -e0, e0, e0), [(-.16, z0_ - .10), (.02, z0_ - .10), (.02, z0_ + .03)], 'paint', .01, 0, tint=rb * .8, dirt=0)); T_.append(ring(st, rectp(-e1, -e1, e1, e1), [(-.10, z1_ - .1), (-.10, z1_ + .14)], 'limewash', .01, 0, tint=ye, dirt=0))
        if st.lod < 2: T_ += [K.hanghong(st, fl, 'gilt').tint(gg).mv(e0 + .02, 0, 0).rot('z', 45 + 90 * i).mv((e0 * .414) * 0 + [1, -1, -1, 1][0] * 0 + (e0 - (e0 + .02) * .7071) * [1, -1, -1, 1][i], (e0 - (e0 + .02) * .7071) * [1, 1, -1, -1][i], z0_ + .06) for i in range(4)]
        T_ += [K.leaf(.34, .26, .05, 'gilt', 0, .6).tint(gd).mv(0, -e1 - .02, z1_ - .02).rot('z', 90 * i) for i in range(4)] if st.lod < 2 else []
    T_.append(slab(rectp(-.56, -.56, .56, .56), zt + 2.68, 'gilt', gd)); T_.append(cornerspire(st, 3.05, .40, gg).mv(0, 0, zt + 2.62)); T_.append(slab(rectp(-b, -b, b, b), zb + .01, 'concrete')); o.append(join(T_).mv(cx, cy, 0))
    o.append(boxes([[xa - .06, -3.6, 1.7]], [[.3, .9, 3.4]], .02, 'limewash', cr))
    # ---------------- gabled block
    gx = 17.0; X0, X1, Y0, Y1 = 10.0, 24.0, -7.0, 6.6; zg = 4.35
    fr = [(4.05, 2.2, 4.95, 3.3), (11.9, 2.2, 12.8, 3.3)]; o.append(edge(wall(st, X1 - X0, zg + .3, [], 'limewash', .2, cr, seg=1.2, seed=11, dirt=.7), (X0, Y0), (X1, Y0))); o.append(edge(wall(st, Y1 - Y0, zg + .3, [(3.0, 1.0, 5.2, 3.3), (7.0, 1.0, 9.2, 3.3)], 'limewash', .2, cr, seg=1.2, seed=12, dirt=.7), (X1, Y0), (X1, Y1))); o.append(edge(wins(st, [(3.0, 1.0, 5.2, 3.3), (7.0, 1.0, 9.2, 3.3)], .12, 3, (.7,), .05, .05, tint=wh, seed=13, kind='office'), (X1, Y0), (X1, Y1)))
    o.append(edge(wall(st, X1 - X0, zg + .3, [(5.6, .1, 8.4, 2.9)], 'limewash', .2, cr, seg=1.4, seed=14), (X1, Y1), (X0, Y1))); o.append(edge(quads(rq([(5.6, .1, 8.4, 2.9)], .18), 'cityroom', cuv([T.cell(6)]), (.6, .6, .56)), (X1, Y1), (X0, Y1))); o.append(edge(wall(st, y0 - Y0 + .1, zg + .3, [(1.4, 2.2, 2.3, 3.3)], 'limewash', .15, cr, seg=1.2, seed=15, dirt=.6), (X0, y0 + .1), (X0, Y0))); o.append(lattwin(st, .9, 1.1, rb, 0, 3).rot('z', -90).mv(X0 + .02, y0 + .1 - 1.85, 2.2)); o.append(Part())
    o.append(bars([(X0, 0, X1, .35)], Y0 - .03, .05, .01, 'paint', rb)); rp = (15.45, 20.35); o.append(bars([(rp[0], .0, rp[1], 2.05), (rp[0], 3.45, rp[1], zg), (rp[0], 2.05, rp[0] + .22, 3.45), (rp[1] - .22, 2.05, rp[1], 3.45)], Y0 - .06, .10, .01, 'paint', rb))
    if st.lod < 2: o.append(bars([(rp[0], z, rp[1], z + .012) for z in np.arange(.25, 2.0, .24)], Y0 - .072, .015, 0, 'paint', rb * .6))
    o += [lattwin(st, .86, 1.12, rb, 0, i).mv(x, Y0 - .03, 2.2) for i, x in enumerate((13.55, 16.45, 18.0, 19.7, 22.1))]; o += [ac(st, i).mv(x, Y0 - .06, .95) for i, x in enumerate((18.4, 19.45, 21.4))] if st.lod < 2 else []; o.append(rods([(12.05, Y0 - .06, 0), (21.0, Y0 - .06, 2.0)], [(12.05, Y0 - .06, zg), (21.0, Y0 - .06, zg)], .03, 6, 'metal', (.8, .78, .7)))
    R0, R1 = (X0 - 1.25, Y0 - 1.25, X1 + 1.25, Y1 + 1.1), (gx - 3.72, -4.5, gx + 3.72, 4.6); o.append(skirt(st, R0, zg - .10, R1, 7.95, 41, 'tilepale', rt, ye, .15, hm='limewash')); o.append(ring(st, rectp(*R0), [(-.30, zg - .28), (.03, zg - .28), (.03, zg - .04)], 'paint', .01, .01, tint=rb, dirt=.3)); q = quads([[(R0[0], R0[1], 0), (R0[0], R0[3], 0), (R0[2], R0[3], 0), (R0[2], R0[1], 0)]], 'paint', None, rb * .62).mv(0, 0, zg - .26); o.append(q)
    W, Hg, Eg, zw = 5.05, 18.2, 9.35, 7.75; wx = 3.62; xg = R1; k2 = (Hg - Eg) / W; top = lambda x: Hg - .25 - k2 * abs(x)                 # gable wall: cream panels in a grid of red-brown boards
    z_ = lambda x: min(top(x), 99.); poly = [(-wx, zw), (wx, zw), (wx, top(wx)), (0, top(0)), (-wx, top(wx))]
    def grid_(side):
        q = [prism(poly, .20, .005, 'limewash').tint(pk).mv(0, 0, 0)] if side else []
        V = [(-wx + .08, 0), (-2.35, 0), (-1.19, 0), (0, 0), (1.19, 0), (2.35, 0), (wx - .08, 0)]; bw = .15; q.append(bars([(x - bw / 2, zw, x + bw / 2, z_(x + np.sign(x) * bw / 2)) for x, _ in V if abs(x) > .5] + [(-.06, zw, .06, 9.1), (-.07, 10.7, .07, top(.07))] + [(x - .06, 12.45, x + .06, top(abs(x) + .06)) for x in (-1.75, -.6, .6, 1.75)], -.15, .08, .008, 'paint', rb)); q.append(bars([(-wx, zw - .05, wx, zw + .16), (-wx, 8.88, wx, 9.02), (-(top(0) - 12.4) / k2, 12.28, (top(0) - 12.4) / k2, 12.46), (-1.19, 10.78, 1.19, 10.86), (-1.19, 11.06, 1.19, 11.14)], -.16, .09, .008, 'paint', rb))
        q += [lattwin(st, .98, 1.62, None, 1, 2 + i, 0).mv(x, -.20, 9.08) for i, x in enumerate((-.6, .6))] + [lattwin(st, .98, 1.02, None, 0, 5 + i).mv(x, -.20, 11.2) for i, x in enumerate((-.6, .6))]; q += [cyl(.085, .085, .03, 8, .004, 'paint').rot('x', 90).tint(wh).mv(x, -.12, 10.96) for x in np.r_[np.linspace(-1.0, -.2, 4), np.linspace(.2, 1.0, 4)]] if st.lod < 2 else []; return join(q)
    yf, yb_ = -4.45, 4.55; o.append(grid_(True).mv(gx, yf, 0)); o.append(grid_(True).rot('z', 180).mv(gx, yb_, 0))
    for s in (-1, 1):
        L = yb_ - yf; w_ = edge(wall(st, L, top(wx) - zw + .4, [(1.6, 1.35, 2.5, 2.6), (L - 2.5, 1.35, L - 1.6, 2.6)], 'limewash', .12, pk, seg=1.6, z0=0, dirt=.4), (0, 0), (L, 0)).mv(0, 0, zw); w_ = w_ + bars([(x - .07, zw, x + .07, top(wx) + .3) for x in np.linspace(.1, L - .1, 8)] + [(0, zw - .05, L, zw + .16), (0, 8.88, L, 9.02)], -.05, .07, .008, 'paint', rb) + join([lattwin(st, .9, 1.25, None, 0, i).mv(x, .02, zw + 1.35) for i, x in enumerate((2.05, L - 2.05))]); o.append(w_.rot('z', 90 * s).mv(gx + s * wx, yf if s > 0 else yb_, 0))
    ya, yb2 = -6.25, 6.3; o.append(gface(st, W, Hg, Eg, ya, yb2, 51, 'tilepale', rt, None, ye, .15, 'limewash').mv(gx, 0, 0))
    for yy, rz in ((ya, 0), (-yb2, 180)):
        q = []
        for s in (-1, 1):
            P = [(0, Hg + .12), (s * (W + .06), Eg + .06), (s * (W + .02), Eg - .34), (0, Hg - .50)]; P2 = [(0, Hg + .34), (s * (W + .10), Eg + .24), (s * (W + .06), Eg + .04), (0, Hg + .10)]; q += [prism(P if s > 0 else P[::-1], .12, .01, 'paint').tint(wh), prism(P2 if s > 0 else P2[::-1], .22, .01, 'paint').tint(rb).mv(0, -.03, 0)]
            f = prism([(0, 0), (.34, -.12), (.62, .10), (.50, .42), (.62, .72), (.46, 1.30), (.36, .92), (.22, .62), (.20, .34), (-.10, .30)], .16, .012, 'paint').tint(rb); f = f if s > 0 else prism([(-x, z) for x, z in [(0, 0), (.34, -.12), (.62, .10), (.50, .42), (.62, .72), (.46, 1.30), (.36, .92), (.22, .62), (.20, .34), (-.10, .30)]][::-1], .16, .012, 'paint').tint(rb); q.append(f.mv(s * (W - .12), -.03, Eg - .02))
            q.append(boxes([[s * u * W, .95, Hg - k2 * u * W - .42] for u in (.22, .55, .86)], [[.20, 2.1, .20]], .015, 'paint', rb)); q.append(beams([(s * .04, .10, Hg - .62)], [(s * (W - .08), .10, Eg - .52)], .16, .10, .01, 'paint', rb * .95, up=(0, 1, 0)))
        q.append(lathe([(.20, 0), (.22, .22), (.15, .5), (.17, .75), (.09, 1.2), (.05, 1.8), (.004, 2.5)], 8, 'paint', cap=False).tint(rb).mv(0, .05, Hg - .15)); q.append(prism([(-.32, 0), (.32, 0), (.20, .5), (0, 1.0), (-.20, .5)], .2, .02, 'paint').tint(rb).mv(0, 0, Hg - .3)); p = join(q); o.append(p.mv(gx, yy, 0) if rz == 0 else p.mv(-gx, yy, 0).rot('z', 180))
    # ---------------- ground: kerb, beds, lamps, seats
    kx = np.r_[np.arange(-19.5, -10., 1.), np.arange(10.2, 24.8, 1.)]; ky = np.where(kx < 0, -6.1, -9.2); o.append(boxes(np.c_[kx, ky, np.full(len(kx), .09)], [[.98, .20, .20]], .02, 'paint', np.array([rb * 1.15 if i % 2 else wh for i in range(len(kx))]))); kx = np.arange(-9.6, 10, 1.); o.append(boxes(np.c_[kx, np.full(len(kx), -5.4), np.full(len(kx), .06)], [[.98, .30, .13]], .02, 'paint', np.array([ye if i % 2 else wh for i in range(len(kx))]))); o.append(boxes([[.15, -4.0, .055]], [[19.6, 2.8, .11]], .01, 'cityterrazzo', (.8, .78, .74)))
    o.append(boxes([[-14.8, -4.35, .05]], [[9.4, 3.4, .10]], .01, 'soil')); o.append(boxes([[17.4, -8.1, .05]], [[14.6, 2.1, .10]], .01, 'soil'))
    o += [hedge(st, 4.2, .55, .62, 5, .11).mv(-16.9, -5.3, .08), bush(st, 2.6, .9, .8, 6, (0, 2, 1), .16, .8).mv(-12.2, -4.9, .08), hedge(st, 5.6, .55, .55, 7, .11).mv(13.6, -8.4, .08), bush(st, 3.0, 1.0, .9, 8, (0, 1, 2), .17, .8).mv(18.4, -8.2, .08), bush(st, 2.6, 1.0, 1.1, 9, (0, 1), .18, .8).mv(22.6, -8.2, .08)]; o += [bunchlamp(st).mv(x, y, .05) for x, y in ((-18.6, -5.7), (-10.4, -5.5), (12.0, -8.7), (17.0, -8.8), (21.8, -8.8))] if st.lod < 2 else []
    o.append(boxes([[14.8 + i * 2.2, -8.75, .42] for i in range(3)], [[.18, .32, .80]], .01, 'greywood', (.7, .66, .6))); o.append(boxes([[17.0, -8.75, .86]], [[6.0, .42, .09]], .015, 'greywood', (.75, .70, .64)))
    if HH: o += [vines(st, 4.2, 11, 6, 3, size=.42).mv(cx - 2.1, cy - a - .03, 0), vines(st, 9, 3.4, 9, 5, size=.36).mv(-19.2, y0 - .05, 0), vines(st, 12, 4.0, 12, 7, size=.38).mv(11, Y0 - .08, 0), vines(st, 12, 1.4, 14, 9, True, size=.34).mv(-8, -3.8, ze - 1.5)]
    lo, hi = -24.6, 25.4; o = [calm(st, q, rt, .12) for q in o if q is not None]
    return join([q for q in o if q is not None]).mv(-(lo + hi) / 2, 0, 0)
if os.environ.get('BC_VIEW'):                                                  # only for the comparison picture: hall and mall as they stand together in the photograph
    @asset('KskView', 'Kad Suan Kaew', 'ภาพเทียบ')
    def kskview_(st): E = [float(x) for x in os.environ['BC_VIEW'].split(',')]; return kadsuankaew_(st) + ksk_entrance_(st).rot('z', E[2]).mv(E[0], E[1], 0)
