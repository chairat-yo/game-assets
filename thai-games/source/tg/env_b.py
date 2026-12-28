"""Environment 2: Thai houses, pavilion, temple, yard furniture, carts, fowl, waterside pieces, festival decorations."""
from .geo import *
from . import sdf
from .props_a import lash, bamboo, between
from .props_b import gpot
REG = {}
def env(id, th, en, ol=.007, kind='built', ao=.45, lol=None):
    def d(f): REG[id] = dict(id=id, th=th, en=en, ol=ol, lol=lol or ol, kind=kind, ao=ao, fn=f); return f
    return d
TEAK, TEAK2, DARK, CREAM = '#b9713c', '#d08c50', '#7a4527', '#fff1d2'
def V(*a): return np.array(a, float)
def roof_prof(E, H, n, k=1.55):                                           # concave Thai roof section: t 0 ridge .. 1 eave -> (y, drop)
    t = np.linspace(0, 1, n); return E * t, H * (1 - (1 - t) ** k * (1 - .0 * t)) if False else H * (1 - (1 - t) ** k)
def roof(L, E, H, z, courses=9, c='#c8593a', mat='tiles', c2=None, over=.035, k=1.45, uv=1.5, th=.05, hip=None):
    """Two concave slopes of stepped courses, ridge along X at height z."""
    out = []; T = np.linspace(0, 1, courses + 1); f = lambda t: (E * t, -H * (1 - (1 - t) ** k))
    for sd in (1, -1):
        for i in range(courses):
            t0, t1 = T[i], min(T[i + 1] + .022, 1.02); S = np.linspace(t0, t1, 3); P = []
            for a, t in enumerate(S): y, d = f(min(t, 1)); lift = over * (.15 + .85 * (t - t0) / (t1 - t0)); nx = nz(V(H * 1.0, E)); P.append(np.stack([np.linspace(-L / 2, L / 2, 9), np.full(9, sd * (y + lift * nx[0] * .5)), np.full(9, z + d + lift * nx[1] + .0)], 1))
            P = np.array(P); P = P if sd < 0 else P[:, ::-1]; s = shell(P, th, c, mat, uv); s = s.tint(lambda Q, i=i: 1 - .10 * ((np.floor(Q[:, 0] * 1.7 + i * .5) + i) % 2)[:, None] * np.ones((1, 3))) if mat != 'tiles' or 1 else s; out.append(s)
    return join(out)
def barge(L, E, H, z, w=.17, c=TEAK2, curl=.34, k=1.45, x=None, th=.055, tip=True):
    """ปั้นลม: gable boards following the roof curve, with an upswept foot (เหงา)."""
    out = []; t = np.linspace(0, 1, 9); y = E * t; d = -H * (1 - (1 - t) ** k)
    for sx in (1, -1):
        X = sx * (L / 2 + .02) if x is None else sx * x
        for sy in (1, -1):
            P = np.stack([np.full(9, X), sy * y, z + d + .055], 1); e = P[-1]; P = np.concatenate([P, [e + V(0, sy * .13, -.035), e + V(0, sy * .26, .03), e + V(0, sy * .33, curl * .6), e + V(0, sy * .30, curl)]]) if curl else P; W = np.r_[np.linspace(.78, 1., 9), [1., .95, .62, .08]] * w if curl else np.linspace(.8, 1, 9) * w
            out.append(tube(P, W / 2, 4, c, 'wood', sub=3, caps='flat', prof=[(1, th / w), (-1, th / w), (-1, -th / w), (1, -th / w)], up=(0, 0, 1), uv=(1, 1), a=35))
        if tip: out.append(tube([V(X, 0, z), V(X, 0, z + .30), V(X, 0, z + .52)], [.055, .045, .008], 6, c, 'wood', caps='flat'))
    return join(out)
def gable(E, H, z, x, c=TEAK, th=.05, k=1.45, n=9, scale=.90, bat='#8a4e2a'):
    t = np.linspace(0, 1, n) * scale; y = E * t; d = -H * (1 - (1 - t) ** k) - .055; o = np.concatenate([np.c_[y, d], np.c_[-y[1:], d[1:]][::-1]]); base = d[-1]; m = prism(o, th, .006, c, mat='wood', seg=1).rot('x', 90).rot('z', 90).move(x, 0, z); out = [m]; s = 1 if x > 0 else -1; f = lambda yy: np.interp(abs(yy), y, d)
    for a in np.linspace(-68, 68, 7): u = V(math.sin(math.radians(a)), math.cos(math.radians(a))); r = max(q for q in np.linspace(.1, H, 60) if base + u[1] * q < f(u[0] * q) - .05) if base + .1 * u[1] < f(u[0] * .1) else .1; out.append(beam(V(x + s * th * .55, u[0] * .10, z + base + u[1] * .10), V(x + s * th * .55, u[0] * r, z + base + u[1] * r), .035, .03, bat, up=(1, 0, 0), bev=.004))
    out += [beam(V(x + s * .02, -E * scale * .80, z + base + .02), V(x + s * .02, E * scale * .80, z + base + .02), .09, .09, bat), cyl(.16, .05, 16, c=bat, mat='wood').rot('y', 90 * s).move(x + s * .02, 0, z + base + .02)]; return join(out)
def panel_wall(L, H, c=TEAK, nx=4, ny=3, doors=(), c2='#a35f32', th=.05):
    """ฝาปะกน: framed panel wall in XZ, outside at -Y, base at z=0 centred on x. doors = [(x, w, z0, z1, kind)] openings drawn as frames."""
    out = [box(L, th, H, .008, c2, 'wood', 1, div=2).move(0, 0, H / 2)]; xs = np.linspace(-L / 2 + .04, L / 2 - .04, nx + 1); zs = np.linspace(.05, H - .05, ny + 1); hid = lambda x0, x1, z0, z1: any(x1 > d[0] - d[1] / 2 and x0 < d[0] + d[1] / 2 and z1 > d[2] and z0 < d[3] for d in doors)
    for i, x in enumerate(xs):
        for j in range(ny):
            if not hid(x - .03, x + .03, zs[j], zs[j + 1]): out.append(box(.065, .035, zs[j + 1] - zs[j], .006, c, 'wood', 1).move(x, -th / 2 - .012, (zs[j] + zs[j + 1]) / 2))
    for j, z in enumerate(zs):
        for i in range(nx):
            if not hid(xs[i], xs[i + 1], z - .03, z + .03): out.append(box(xs[i + 1] - xs[i] + .06, .045, .07, .006, TEAK2, 'wood', 1).move((xs[i] + xs[i + 1]) / 2, -th / 2 - .016, z))
    for x, w, z0, z1, kind in doors:
        h = z1 - z0; y = -th / 2; out.append(box(w - .06, .03, h - .06, .004, '#4a2a22', 'plain', 1).move(x, y - .004, (z0 + z1) / 2)); out += [box(.075, .10, h + .10, .010, DARK, 'wood', 1).move(x + s * w / 2, y - .03, (z0 + z1) / 2) for s in (1, -1)] + [box(w + .20, .11, .085, .010, DARK, 'wood', 1).move(x, y - .03, z) for z in (z0, z1)]
        lw = w / 2 - .03; a = 62 if kind == 'open' else 0
        for s in (1, -1): lf = box(lw, .035, h - .09, .006, TEAK2, 'wood', 1, grain=2) + join([box(lw * .72, .02, h * q, .005, c, 'wood', 1).move(0, -.02, zz * h) for q, zz in ((.34, .24), (.34, -.22))]) + ell(.018, .018, .018, 8, c='#ffd257', mat='gloss').move(-s * lw * .36, -.045, 0); out.append(lf.move(-s * lw / 2, 0, 0).rot('z', s * a).move(x + s * (w / 2 - .02), y - .055, (z0 + z1) / 2))
    return join(out)
def rail(a, b, h=.62, n=None, c=TEAK2, post=True):
    a, b = V(*a), V(*b); L = np.linalg.norm(b - a); n = n or int(L / .22); o = [beam(a + V(0, 0, z), b + V(0, 0, z), .07, .05, c) for z in (h, .16)]; o += [beam(a + (b - a) * t + V(0, 0, .16), a + (b - a) * t + V(0, 0, h), .035, .035, TEAK, bev=.004) for t in (np.arange(n) + .5) / n]; return join(o + ([beam(p, p + V(0, 0, h + .14), .085, .085, DARK) + ell(.055, .055, .06, 8, c=c).move(*(p + V(0, 0, h + .18))) for p in (a, b)] if post else []))
def planks(x0, x1, y0, y1, z, w=.22, c=TEAK2, th=.05, ax=0, seed=0, gap=.012):
    q = np.random.default_rng(seed); n = max(1, round((y1 - y0) / w)); w = (y1 - y0) / n; return join([box(x1 - x0 - .02 * q.random(), w - gap, th, .008, mix(c, '#b9713c', q.random() * .5), 'wood', 1).move((x0 + x1) / 2, y0 + (i + .5) * w, z - th / 2) for i in range(n)]) if ax == 0 else planks(y0, y1, -x1, -x0, z, w, c, th, 0, seed, gap).rot('z', 90)
def stairs(w, H, run, n=7, c=TEAK2):
    a, b = V(0, 0, H), V(0, -run, 0); o = [beam(b + V(s * w / 2, 0, -.02), a + V(s * w / 2, 0, 0), .06, .15, DARK, up=(1, 0, 0)) for s in (1, -1)]; o += [box(w + .04, .20, .045, .008, c, 'wood', 1).move(0, -run * (1 - t), H * t) for t in (np.arange(n) + .5) / n]; return join(o + [beam(b + V(s * w / 2, .05, 0), b + V(s * w / 2, .05, .75), .07, .07, DARK) for s in (1, -1)] + [beam(b + V(s * w / 2, .05, .72), a + V(s * w / 2, .02, .62), .05, .05, c) for s in (1, -1)])
def post(x, y, h, r=.085, c='#a8683a', lean=(0, 0), stone=None): p = tube([(x, y, -.05), (x + lean[0], y + lean[1], h)], [r * 1.12, r * .9], 10, c, 'wood', caps='flat', uv=(1, 1)); return p if not (r > .07 if stone is None else stone) else p + cyl(r * 1.7, .10, 10, c='#b9b0aa', mat='stone').move(x, y, -.02)
def potplant(s=1., c='#c96a3f', seed=0, fl=None):
    from .env_a import tuft, petal_flower
    p = lathe([(0, 0), (.075, 0), (.105, .10), (.115, .15), (.125, .155), (.125, .185), (.10, .185), (.095, .16), (0, .155)], 16, c, 'clay', cols=[c] * 7 + ['#5a3a2a'] * 2, crisp=True); l = tuft(13, .30, .07, 60 + seed, ('#4f9440', '#a9d25a'), .24, .75).move(0, 0, .16); f = join([petal_flower(*fl, .045).move(.10 * math.cos(k * 1.3), .10 * math.sin(k * 1.3), .36 + .05 * (k % 2)) for k in range(5)]) if fl else M(); return (p + l + f).scale(s)
def ong(r=.40, c='#8a4a2c', open_=True):                                    # โอ่งมังกร glazed water jar
    P = [(0, 0), (.50, .0), (.56, .03), (.80, .30), (.98, .72), (1.0, 1.05), (.90, 1.42), (.68, 1.68), (.62, 1.74), (.66, 1.80), (.70, 1.83), (.66, 1.88), (.56, 1.86), (.54, 1.72), (0, 1.62)]; m = lathe([(a * r, b * r) for a, b in P], 32, c, 'gloss', cols=[mix(c, '#4a2418', k) for k in (.5, .5, .35, .1, 0, 0, 0, .05, .3, .3, .1, .1, .5, .6)] + ['#5fb0c4'], sub=0, a=60); m = m.paint(lambda p: (np.abs(p[:, 2] - 1.42 * r) < .001) * 1., '#e2b04a'); rg = [torus(k * r, .022 * r, 36, 6, '#e2b04a').move(0, 0, z * r) for k, z in ((.905, 1.42), (.83, .34), (.99, .82))]; dr = []
    for j in range(2): t = np.linspace(0, 2.5, 26); a = t + j * 3.14; z = 1.11 + .10 * np.sin(t * 5); R_ = np.interp(z, [.72, 1.05, 1.42], [.985, 1.005, .905]) + .012; X = np.stack([R_ * np.cos(a), R_ * np.sin(a), z], 1) * r; dr += [tube(X, np.linspace(.055, .012, 26) * r, 6, '#e2b04a', flat=.5), ell(.09 * r, .06 * r, .07 * r, 8, c='#e2b04a').rot('z', math.degrees(j * 3.14)).move(*X[0])] + [tube([X[k], X[k] * [1.02, 1.02, 1] + [0, 0, sg * .13 * r]], [.018 * r, .006 * r], 5, '#e2b04a') for k, sg in ((5, 1), (9, -1), (14, 1), (18, -1))]
    return join([m, cyl(.54 * r, .02, 24, b=0, c='#63b7c9', mat='gloss').move(0, 0, 1.66 * r)] + rg + dr)
def dipper(): return lathe([(0, .0), (.05, .004), (.075, .035), (.078, .065), (.072, .065), (.066, .035), (0, .012)], 18, '#d5d9e6', 'metal') + tube([(.07, 0, .058), (.15, 0, .075), (.24, 0, .072)], [.010, .009, .012], 8, '#b9773c', 'wood', sub=4)
# houses ------------------------------------------------------------------------------------------------------------------
def house(W=4.2, D=2.9, F=1.55, H=1.75, RH=1.95, c=TEAK, rc='#c8593a', rmat='tiles', porch=True, clutter=True):
    """Central-plain stilt house: panel walls, steep concave roof, bargeboards, open terrace with stairs."""
    E = D / 2 + .62; L = W + 1.0; z = F + H + RH - .12; o = []; ex = .0
    for x in np.linspace(-W / 2 + .12, W / 2 - .12, 4):
        for y in (-D / 2 + .12, D / 2 - .12): o.append(post(x, y, F, lean=(0, 0)))
    o += [beam(V(-W / 2 - .15, y, F - .13), V(W / 2 + .15, y, F - .13), .10, .16, DARK) for y in (-D / 2 + .12, D / 2 - .12)] + [planks(-W / 2 - .12, W / 2 + .12, -D / 2 - .10, D / 2 + .10, F, seed=1)]
    dr = [(-.95, .74, .05, 1.42, 'open'), (.85, .80, .62, 1.38, 'open')]; o.append(panel_wall(W, H, c, 6, 3, dr).move(0, -D / 2 + .05, F)); o.append(panel_wall(W, H, c, 6, 3, [(0, .8, .62, 1.38, 'shut')]).rot('z', 180).move(0, D / 2 - .05, F))
    for s in (1, -1): o.append(panel_wall(D - .1, H, c, 4, 3, [(0, .72, .62, 1.36, 'open')]).rot('z', 90 * s).move(s * (W / 2 - .02), 0, F)); o.append(gable(E, RH, z - .03, s * (W / 2 + .02), c))
    o += [roof(L, E, RH, z, 10, rc, rmat), tube([(-L / 2 - .02, 0, z + .05), (L / 2 + .02, 0, z + .05)], .075, 8, mix(rc, '#7a2f22', .4), 'plain', caps='flat'), barge(L, E, RH, z)]
    e = V(0, E * .93, z - RH * .985); o += [beam(V(s * (W / 2 - .3), sy * (D / 2 - .02), F + H * .48), V(s * (W / 2 - .3), sy * (D / 2 + .30), F + H * .72), .05, .07, DARK) for s in (1, 0, -1) for sy in (1, -1)]
    if porch:
        PY = -D / 2 - .10; PD = 1.75; o.append(planks(-W / 2 - .12, W / 2 + .12, PY - PD, PY, F - .08, seed=2)); o += [post(x, PY - PD + .15, F - .10) for x in (-W / 2 + .1, 0, W / 2 - .1)] + [beam(V(-W / 2 - .15, PY - PD + .15, F - .20), V(W / 2 + .15, PY - PD + .15, F - .20), .09, .14, DARK)]
        z0 = F - .08; a = -W / 2 - .06; b = W / 2 + .06; yy = PY - PD + .06; o += [rail((a, yy, z0), (a + .95, yy, z0)), rail((a + 2.05, yy, z0), (b, yy, z0)), rail((a, yy, z0), (a, PY, z0)), rail((b, yy, z0), (b, PY, z0)), stairs(.95, F - .05, 1.15).move(a + 1.5, yy, 0)]
        if clutter: o += [potplant(1.1, seed=1, fl=('#ff8fb0', '#e84a7a')).move(b - .28, yy + .28, z0), potplant(.9, '#8a4a2c', 2).move(b - .30, yy + .66, z0), potplant(1., '#c96a3f', 3, ('#fffaf0', '#ffc83d')).move(a + .28, yy + .30, z0), ong(.23).move(b - .35, PY - .40, z0)]
    return join(o)
@env('stilt_house', 'เรือนไทยใต้ถุนสูง', 'Thai stilt house', .011, ao=0)
def _(): return house()
@env('stilt_house_thatch', 'บ้านมุงจาก', 'Thatched country house', .011, ao=0)
def _(): return house(3.3, 2.5, 1.25, 1.55, 1.6, '#c99a5a', '#d9b46a', 'thatch', True, True)
@env('rice_barn', 'ยุ้งข้าว', 'Rice barn', .010, ao=.3)
def _():
    W, D, F, H, RH = 2.3, 1.8, 1.0, 1.35, 1.15; E = D / 2 + .42; z = F + H + RH - .10; o = [post(x, y, F + .05, .10) for x in (-.95, 0, .95) for y in (-.72, .72)]; q = np.random.default_rng(2)
    o += [planks(-W / 2 - .1, W / 2 + .1, -D / 2 - .1, D / 2 + .1, F + .05)]
    for s in (1, -1): o.append(planks(-W / 2, W / 2, 0, H, 0, .17, TEAK, .05, seed=3).rot('x', 90 * 1).move(0, s * D / 2, F)); o.append(planks(-D / 2, D / 2, 0, H, 0, .17, TEAK, .05, seed=4).rot('x', 90).rot('z', 90).move(s * W / 2, 0, F)); o.append(gable(E, RH, z - .02, s * W / 2, '#c98d5a'))
    o += [beam(V(x, s * (D / 2 + .05), F), V(x, s * (D / 2 + .05), F + H), .09, .09, DARK) for x in (-W / 2, 0, W / 2) for s in (1, -1)] + [roof(W + .7, E, RH, z, 7, '#d9b46a', 'thatch', th=.09, over=.05), barge(W + .7, E, RH, z, .13, curl=.22), box(.55, .06, .60, .01, TEAK2, 'wood', 1).move(0, -D / 2 - .06, F + .75), beam(V(.62, -1.75, 0), V(.62, -D / 2 - .1, F + .1), .055, .07, DARK), beam(V(1.02, -1.75, 0), V(1.02, -D / 2 - .1, F + .1), .055, .07, DARK)] + [beam(V(.60, -1.75 + .84 * t * .95, t * 1.05), V(1.04, -1.75 + .84 * t * .95, t * 1.05), .045, .045, TEAK2) for t in (.18, .40, .62, .84)]; return join(o)
def chofa(s=1., c='#ffc83d'): return tube([(0, 0, 0), (0, -.04, .16), (0, .05, .34), (0, -.05, .56), (0, -.12, .74)], [.055, .070, .045, .030, .006], 6, c, 'gloss', sub=4, flat=.5).scale(s)
@env('sala', 'ศาลาไทย', 'Riverside sala pavilion', .010, ao=.3)
def _():
    W, D, F, H, RH = 3.0, 2.2, .55, 1.75, 1.05; E = D / 2 + .55; z = F + H + RH + .62; o = [post(x, y, F, .075) for x in (-1.32, 0, 1.32) for y in (-.95, .95)] + [planks(-W / 2 - .1, W / 2 + .1, -D / 2 - .1, D / 2 + .1, F), beam(V(-W / 2 - .12, -D / 2 - .1, F - .10), V(W / 2 + .12, -D / 2 - .1, F - .10), .06, .16, DARK), beam(V(-W / 2 - .12, D / 2 + .1, F - .10), V(W / 2 + .12, D / 2 + .1, F - .10), .06, .16, DARK)]
    o += [beam(V(x, y, F), V(x, y, F + H), .13, .13, '#c8433a', 'plain', bev=.02) + box(.18, .18, .07, .012, '#ffc83d', 'gloss').move(x, y, F + H - .05) + box(.18, .18, .06, .012, '#ffc83d', 'gloss').move(x, y, F + .04) for x in (-1.32, 0, 1.32) for y in (-.95, .95)] + [beam(V(-W / 2 - .1, y, F + H + .06), V(W / 2 + .1, y, F + H + .06), .12, .15, TEAK) for y in (-.95, .95)] + [beam(V(x, -D / 2, F + H + .06), V(x, D / 2, F + H + .06), .12, .15, TEAK) for x in (-1.32, 1.32)]
    for L, zz, EE, HH, c in ((W + .9, z - .16, E, RH, '#c8593a'), (W - .1, z + .14, E * .80, RH * .86, '#c8593a')): o += [roof(L, EE, HH, zz, 7, c, 'tiles'), barge(L, EE, HH, zz, .13, '#ffc83d', .24, tip=False), tube([(-L / 2, 0, zz + .05), (L / 2, 0, zz + .05)], .06, 8, '#8a3a2a', caps='flat')] + [chofa(.62).rot('z', 90 * s).move(s * (L / 2 + .02), 0, zz + .02) for s in (1, -1)] + [gable(EE, HH, zz - .03, s * (L / 2 - .30), '#c8433a', bat='#ffc83d') for s in (1, -1)]
    o += [rail((-1.25, .95, F), (-.07, .95, F), .5, post=False), rail((.07, .95, F), (1.25, .95, F), .5, post=False)] + [rail((s * 1.32, -.88, F), (s * 1.32, .88, F), .5, post=False) for s in (1, -1)] + [planks(-1.25, 1.25, .55, .90, F + .32), box(.9, .32, .07, .01, TEAK2, 'wood', 1).move(0, -D / 2 - .28, .34), box(1.0, .32, .07, .01, TEAK2, 'wood', 1).move(0, -D / 2 - .58, .15), box(.85, .08, .30, .01, DARK, 'wood', 1).move(0, -D / 2 - .30, .17)]; return join(o)
@env('spirit_house', 'ศาลพระภูมิ', 'Spirit house', .0050, ao=.3)
def _():
    o = [lathe([(0, 0), (.26, 0), (.27, .05), (.20, .09), (.09, .16), (.075, .40), (.075, .75), (.10, .86), (.16, .92), (0, .92)], 20, '#fff4e2', 'plain', cols=['#fff4e2', '#ffc83d', '#fff4e2', '#fff4e2', '#ffd257', '#fff4e2', '#fff4e2', '#ffc83d', '#ffc83d', '#fff4e2'], crisp=True), box(.62, .52, .05, .012, '#ffc83d', 'gloss').move(0, 0, .94), box(.54, .44, .04, .010, '#c8433a').move(0, 0, .98), box(.24, .20, .24, .008, '#fffaf0').move(0, .04, 1.12), box(.10, .02, .17, .006, '#c8433a').move(0, -.066, 1.10)] + [tube([(x, y, 1.0), (x, y, 1.26)], .013, 8, '#ffc83d', 'gloss') for x in (-.20, .20) for y in (-.15, .15)]
    for L, zz, E, H in ((.50, 1.50, .27, .27), (.34, 1.61, .21, .22)): o += [roof(L, E, H, zz, 4, '#2f8f6f', 'plain', over=.010, th=.014), barge(L, E, H, zz, .035, '#ffc83d', .07, tip=False, th=.016)] + [chofa(.18).rot('z', 90 * s).move(s * L / 2, 0, zz) for s in (1, -1)] + [prism([(-E * .8, -H * .8), (E * .8, -H * .8), (0, -.01)], .012, .002, '#ffc83d').rot('x', 90).rot('z', 90).move(s * (L / 2 - .04), 0, zz) for s in (1, -1)]
    o += [tube([(0, 0, 1.60), (0, 0, 1.72), (0, 0, 1.90)], [.030, .018, .003], 8, '#ffc83d', 'gloss')] + [lathe([(0, 0), (.018, 0), (.024, .04), (0, .042)], 10, '#fffaf0').move(x, -.18, 1.0) for x in (-.17, .17)] + [torus(.045, .010, 18, 6, c).rot('x', 80).move(x, -.20, 1.09) for x, c in ((-.20, '#ffb52e'), (.20, '#ffb52e'))]
    return join(o)
@env('chedi', 'เจดีย์', 'White and gold chedi', .013, 'temple', ao=0)
def _():
    P = [(2.0, 0), (2.0, .25), (1.8, .30), (1.8, .55), (1.6, .60), (1.6, .85), (1.42, .92), (1.40, 1.02), (1.30, 1.08), (1.34, 1.2), (1.24, 1.28), (1.26, 1.40), (1.16, 1.46), (1.12, 1.7), (1.02, 2.2), (.82, 2.65), (.62, 2.88), (.58, 2.95)]; b = lathe([(0, 0)] + P + [(0, 2.95)], 40, '#fffaf0', 'plain', a=30); o = [b, box(.86, .86, .34, .03, '#fff4dc').move(0, 0, 3.10), box(1.0, 1.0, .08, .02, '#ffc83d', 'gloss').move(0, 0, 3.30)] + [torus(r, .055, 40, 8, '#ffc83d', 'gloss').move(0, 0, z) for r, z in ((1.33, 1.14), (1.27, 1.34), (1.18, 1.52))]
    z = 3.36
    for k in range(9): r = .34 - .030 * k; o.append(ell(r, r, .085, 24, c='#ffc83d', mat='gloss').move(0, 0, z)); z += .115
    o += [tube([(0, 0, z - .05), (0, 0, z + .45), (0, 0, z + 1.25)], [.10, .055, .006], 12, '#ffc83d', 'gloss')] + [prism([(-.22, 0), (.22, 0), (.22, .42), (0, .72), (-.22, .42)], .10, .015, '#ffd257', mat='gloss').rot('x', 90).move(0, -1.12, 1.5).rot('z', a) for a in (0, 90, 180, 270)] + [prism([(-.13, 0), (.13, 0), (.13, .36), (0, .55), (-.13, .36)], .12, .01, '#8a3a2a').rot('x', 90).move(0, -1.13, 1.54).rot('z', a) for a in (0, 90, 180, 270)]; return join(o)
@env('ubosot', 'อุโบสถ (วัด)', 'Temple ordination hall', .014, 'temple', ao=0)
def _():
    W, D, F, H = 6.0, 3.2, .7, 2.1; o = [box(W + 1.6, D + 1.6, .35, .04, '#efe6d6', 'stone').move(0, 0, .175), box(W + 1.0, D + 1.0, .35, .04, '#fffaf0').move(0, 0, .52), box(W, D, H, .03, '#fffaf0').move(0, 0, F + H / 2)]
    for s in (1, -1):
        for k in range(5): x = -W / 2 + .65 + k * (W - 1.3) / 4; o += [box(.46, .10, 1.10, .02, '#ffc83d', 'gloss').move(x, s * (D / 2 + .02), F + 1.02), box(.30, .12, .90, .01, '#8a2f2a').move(x, s * (D / 2 + .03), F + .98), prism([(-.32, 0), (.32, 0), (0, .46)], .11, .01, '#ffc83d', mat='gloss').rot('x', 90).move(x, s * (D / 2 + .02), F + 1.55)]
        for k in range(6): x = -W / 2 + k * W / 5; o += [beam(V(x, s * (D / 2 + .36), F - .05), V(x, s * (D / 2 + .36), F + H - .05), .20, .20, '#fffaf0', 'plain'), box(.28, .28, .16, .02, '#ffc83d', 'gloss').move(x, s * (D / 2 + .36), F + H - .16)]
        o += [beam(V(s * (W / 2 + .30), y, F - .05), V(s * (W / 2 + .30), y, F + H), .24, .24, '#c8433a', 'plain') for y in (-1.2, -.45, .45, 1.2)] + [box(.10, .75, 1.55, .02, '#ffc83d', 'gloss').move(s * (W / 2 + .02), 0, F + .82), box(.12, .52, 1.32, .01, '#8a2f2a').move(s * (W / 2 + .03), 0, F + .72)]
    for L, zz, E, HH in ((W + 1.6, 4.55, D / 2 + .85, 1.75), (W + .2, 4.95, D / 2 + .52, 1.62), (W - 1.4, 5.30, D / 2 + .22, 1.50)):
        o += [roof(L, E, HH, zz, 8, '#e8813a', 'tiles'), barge(L, E, HH, zz, .16, '#ffc83d', .34, tip=False), tube([(-L / 2, 0, zz + .06), (L / 2, 0, zz + .06)], .08, 8, '#2f8f5f', caps='flat')] + [gable(E, HH, zz - .03, s * (L / 2 - .30), '#c8303a', bat='#ffc83d') for s in (1, -1)] + [chofa(1.05).rot('z', 90 * s).move(s * (L / 2 + .02), 0, zz + .02) for s in (1, -1)]
        for s in (1, -1): y0 = .86; o.append(shell(np.array([np.stack([np.linspace(-L / 2 + .02, L / 2 - .02, 5) * (1 if s < 0 else -1), np.full(5, s * E * t), np.full(5, zz - HH * (1 - (1 - t) ** 1.45) + .085)], 1) for t in (.80, .97)]), .03, '#2f8f5f', 'tiles', 1.5))
    return join(o)
@env('krae', 'แคร่ไม้ไผ่', 'Bamboo daybed', .0050)
def _():
    o = [bamboo(.42, .036, seed=k, seg=.22).move(x, y, 0) for k, (x, y) in enumerate(((-.86, -.42), (.86, -.42), (-.86, .42), (.86, .42)))]; q = np.random.default_rng(1); o += [tube([(-.98, y, .40), (.98, y, .40)], .026, 8, '#c9a04a', 'bamboo') for y in (-.42, 0, .42)] + [tube([(x, -.50, .37), (x, .50, .37)], .026, 8, '#c9a04a', 'bamboo') for x in (-.86, .86)] + [tube([(-.86, y, .15), (.86, y, .15)], .020, 8, '#c9a04a', 'bamboo') for y in (-.42, .42)]
    o += [box(1.98 + .04 * q.random(), .066, .020, .006, mix('#e8cf8a', '#c9a45a', q.random()), 'bamboo', 1).move(.01 * q.normal(), -.475 + k * .0732, .436) for k in range(14)] + [lash(.038, .05, '#8a5a2a').move(x, y, .37) for x in (-.86, .86) for y in (-.42, .42)]; return join(o)
@env('mat', 'เสื่อกก', 'Woven reed mat', .0032, ao=0)
def _():
    m = box(1.7, 1.15, .012, .005, '#f2dfae', 'mat', 1, uv=.5); st = [box(.055, 1.15, .0135, .004, c, 'mat', 1).move(x, 0, 0) for x, c in ((-.78, '#d64b3a'), (.78, '#d64b3a'), (-.70, '#4fae8c'), (.70, '#4fae8c'))]; return join([m] + st).move(0, 0, .007).crease(20)
@env('water_jar', 'โอ่งมังกรกับขัน', 'Dragon water jar with dipper', .0060)
def _(): return ong(.36) + dipper().rot('z', 30).move(-.06, -.05, .625) + cyl(.42, .05, 16, c='#b9b0aa', mat='stone').move(0, 0, -.045)
@env('clay_pot_stand', 'หม้อน้ำดินเผา', 'Drinking-water pot stand', .0045)
def _():
    o = [post(x, y, .62, .035) for x in (-.36, .36) for y in (-.17, .17)] + [planks(-.42, .42, -.22, .22, .62, .11), planks(-.40, .40, -.20, .20, .22, .11)]
    for x, s in ((-.20, .17), (.19, .15)): o += [gpot(s).move(x, 0, .62), lathe([(0, 0), (.075, .004), (.08, .012), (.03, .03), (.012, .045), (0, .05)], 14, '#e0a070', 'clay').scale(s / .15 * .9).move(x, 0, .62 + s * 1.62)]
    return join(o + [dipper().scale(.8).move(-.1, -.02, .23), gpot(.10).move(.18, 0, .22)])
@env('bamboo_fence', 'รั้วไม้ไผ่', 'Bamboo fence section', .0055)
def _(): q = np.random.default_rng(4); return join([bamboo(.80 + .10 * q.random(), .030, mix('#d9b86a', '#a9b45a', q.random() * .7), 9, .26, k).rot('x', q.normal() * 2.4).rot('y', q.normal() * 2.4).move(-.92 + k * .167, 0, 0) for k in range(12)] + [tube([(-1.02, -.045, z), (1.02, -.045, z + .01)], .022, 8, '#c9a04a', 'bamboo') for z in (.24, .62)] + [lash(.036, .045, '#8a5a2a', 3).move(-.92 + k * .167, -.012, z - .02) for k in range(0, 12, 2) for z in (.24, .62)])
@env('bamboo_gate', 'ซุ้มประตูไม้ไผ่', 'Bamboo gate arch', .0070)
def _():
    o = [bamboo(2.25, .055, '#c9b05a', 10, .32, k).move(s * .95 + d, 0, 0) for k, (s, d) in enumerate(((-1, 0), (1, 0), (-1, .16), (1, -.16)))]; o += [tube([(-1.35, 0, 2.0), (1.35, 0, 2.0)], .045, 9, '#c9a04a', 'bamboo'), tube([(-1.2, 0, 1.78), (1.2, 0, 1.78)], .035, 9, '#c9a04a', 'bamboo')] + [tube([(x, 0, 1.78), (x + .11, 0, 2.0)], .016, 6, '#a87836', 'bamboo') for x in np.linspace(-.85, .75, 9)]; o += [box(1.15, .04, .30, .02, '#fff1d2', 'wood', 1).move(0, -.075, 1.90), box(1.23, .03, .38, .025, '#c8433a', 'plain', 1).move(0, -.06, 1.90)] + [ell(.03, .015, .03, 10, c='#ffc83d').move(x, -.10, 1.90) for x in (-.46, .46)] + [torus(.055, .013, 18, 6, '#ffb52e').rot('x', 90).move(x, -.08, 1.62) for x in (-.62, .62)] + [tube([(x, -.08, 1.68), (x, -.06, 1.78)], .005, 5, '#fff4dc') for x in (-.62, .62)] + [lash(.06, .07).move(s * .95, 0, 1.96) for s in (1, -1)]; return join(o)
@env('haystack', 'กองฟาง', 'Haystack', .0080, ao=.3)
def _():
    from .env_a import tuft
    b = lathe([(0, 0), (.98, 0), (1.12, .22), (1.10, .55), (.88, 1.0), (.52, 1.38), (.20, 1.62), (0, 1.68)], 26, '#f0c65a', 'thatch', (6, .8), 60, sub=3).wob(.04, 2, 2.2); q = np.random.default_rng(3); n = 170; a = q.random(n) * 6.2832; t = q.random(n); z = 1.5 * t; r = np.interp(z, [0, .22, .55, 1., 1.38, 1.62], [.98, 1.12, 1.10, .88, .52, .20]) + .0; p = np.c_[r * np.cos(a), r * np.sin(a), z]; nr = nz(np.c_[np.cos(a), np.sin(a), .25 + t]); d = nz(np.c_[np.cos(a), np.sin(a), -.9 + .5 * q.normal(size=n)] + q.normal(size=(n, 3)) * .4); l = inst(leafp(.10, .05, .3, 'plain', .3), p - nr * .05, d, nr, .24 + .20 * q.random(n), col('#e0ac42'), col('#ffe38c'), nr)
    return b + tube([(0, 0, 1.5), (0, 0, 2.05)], .035, 8, '#a87836', 'bamboo') + tuft(16, .26, .10, 5, ('#e0ac42', '#ffe38c'), .12, .9, 'plain').move(0, 0, 1.60), l + tuft(40, .16, 1.25, 6, ('#d9a840', '#ffe38c'), .12, 2., 'plain')
@env('ox_cart', 'เกวียน', 'Ox cart', .0070)
def _():
    o = []; R_ = .56
    for s in (1, -1):
        w = [tube(circle(R_, 40), .042, 4, '#a0602f', 'wood', closed=True, prof=[(1, .8), (-1, .8), (-1, -.8), (1, -.8)], a=30), torus(R_ + .045, .012, 40, 6, '#5a5560', 'metal'), lathe([(0, -.13), (.055, -.13), (.085, -.06), (.095, 0), (.085, .06), (.055, .13), (0, .13)], 16, '#8a4e2a', 'wood')] + [tube([(.07 * math.cos(a), .07 * math.sin(a), 0), (R_ * math.cos(a), R_ * math.sin(a), 0)], [.026, .018, .024], 7, TEAK2, 'wood', sub=2) for a in np.arange(12) * .5236]; o.append(join(w).rot('y', 90).move(s * .62, 0, R_ + .05))
    o += [tube([(-.80, 0, R_ + .05), (.80, 0, R_ + .05)], .035, 9, DARK, 'wood')]
    for s in (1, -1): o += [tube([(s * .40, .95, .82), (s * .42, .2, .68), (s * .38, -.7, .70), (s * .20, -1.6, .82), (s * .06, -2.15, .80)], [.030, .040, .040, .034, .028], 8, TEAK, 'wood', sub=5), tube([(s * .46, .98, 1.32), (s * .48, .3, 1.14), (s * .48, -.45, 1.18), (s * .42, -.95, 1.42)], [.020, .028, .028, .012], 8, TEAK2, 'wood', sub=5)] + [beam(V(s * .41, y, .70), V(s * .475, y, np.interp(y, [-.95, -.45, .3, .98], [1.40, 1.18, 1.14, 1.30])), .03, .03, TEAK, bev=.004) for y in np.linspace(-.72, .86, 9)]
    o += [planks(-.42, .42, -.75, .92, .74, .17, TEAK2, .035, 1), tube([(-.62, -2.12, .80), (-.3, -2.15, .87), (0, -2.15, .83), (.3, -2.15, .87), (.62, -2.12, .80)], .032, 8, DARK, 'wood', sub=5)] + [beam(V(-.48, y, z), V(.48, y, z), .035, .035, TEAK) for y, z in ((.95, 1.30), (-.80, 1.32), (.95, .80))] + [tube([(x, -2.14, .84), (x, -2.14, .52)], .014, 6, TEAK2, 'wood') for x in (-.52, -.18, .18, .52)]; return join(o)
def fowl(kind='hen'):
    ck = kind == 'cock'; c, c2, tc = ('#b5522a', '#e89a3a', '#1f5a4a') if ck else ('#c98a4a', '#f0c88a', '#8a5a34'); f = sdf.union([(sdf.ellip((0, .02, .17), (.082, .125, .090)), .05), (sdf.cone((0, -.055, .20), (0, -.115, .315 if ck else .285), .060, .038), .06), (sdf.ball((0, -.128, .325 if ck else .295), .040), .03), (sdf.cone((0, .10, .19), (0, .175, .27), .055, .022), .06)], .05)
    m = sdf.mesh(f, (-.12, -.20, .05), (.12, .22, .40), .014, c, 'plain', 4); m = sdf.split(m, lambda p: .24 + .03 * np.sin(p[:, 0] * 60) - p[:, 2] + np.maximum(p[:, 1] + .05, 0) * 5, c=c2, f=f); hz = .325 if ck else .295; q = np.random.default_rng(1); o = [m]
    o += [ell(.046, .085, .055, 14, c=mix(c, '#7a3a22', .35)).rot('x', -12).rot('z', s * 6).move(s * .072, .035, .185) for s in (1, -1)] + [tube([(s * .100, .035, .215 - .030 * k), (s * .116, .085, .200 - .030 * k), (s * .102, .135 - .012 * k, .185 - .030 * k)], [.010, .019, .006], 7, mix(c, '#5a2c1c', .30 + .18 * k), flat=.35, up=(s, 0, 0), sub=3) for s in (1, -1) for k in range(3)]
    n = 9 if ck else 6; a = np.linspace(-.5, .5, n); o += [tube([(x * .04, .15, .235), (x * .10, .20, .34 + .07 * (1 - abs(x))), (x * .17, .285, .385 + .05 * (1 - abs(x)) - .015 * (k % 3)), (x * .20, .365, .33 + .03 * (k % 2)), (x * .22, .405, .24)], [.012, .024, .024, .016, .003], 8, mix(tc, ['#2f7a62', '#3f9a7a', '#174a3e'][k % 3], .7), 'gloss', sub=5, flat=.28, up=(1, 0, 0)) for k, x in enumerate(a * 1.7)] if ck else [tube([(x * .04, .13, .225), (x * .12, .19, .285), (x * .17, .235, .335), (x * .18, .25, .355)], [.014, .026, .022, .006], 8, mix(tc, c, (k % 2) * .5), sub=4, flat=.28, up=(1, 0, 0)) for k, x in enumerate(a * 1.7)]
    o += [prism(catmull(np.array([(-.030, 0, 0), (-.022, .030, 0), (-.012, .018, 0), (0, .038, 0), (.010, .020, 0), (.022, .028, 0), (.030, 0, 0)]) * (1.25 if ck else .7), 3)[:, :2], .010, .003, '#e0352f').rot('x', 90).rot('z', 90).move(0, -.128, hz + .030), tube([(0, -.158, hz - .002), (0, -.185, hz - .010)], [.013, .002], 7, '#ffb52e', caps='flat'), ell(.007, .010, .017, 8, c='#e0352f').move(0, -.158, hz - .030)] + [ell(.0080, .0080, .0090, 10, c='#2a1716', mat='gloss').move(s * .034, -.143, hz + .008) for s in (1, -1)] + [ell(.012, .004, .012, 10, c='#fff4dc').rot('z', s * 70).move(s * .0315, -.1405, hz + .008) for s in (1, -1)]
    for s in (1, -1): x = s * .036; o += [tube([(x, .02, .10), (x, .015, .012)], .0070, 6, '#ffb52e')] + [tube([(x, .015, .008), (x + dx, .015 + dy, .006)], [.0065, .0030], 5, '#ffb52e') for dx, dy in ((0, -.045), (.022, -.034), (-.022, -.034), (0, .024))]
    return join(o)
@env('hen', 'แม่ไก่', 'Mother hen', .0028, 'animal', ao=0)
def _(): return fowl('hen')
@env('rooster', 'ไก่ชน', 'Rooster', .0030, 'animal', ao=0)
def _(): return fowl('cock').scale(1.15)
def chick(): return join([ell(.030, .036, .030, 24, c='#ffd95a').move(0, .008, .042), ell(.0235, .0235, .0235, 24, c='#ffe07a').move(0, -.022, .074), tube([(0, -.042, .073), (0, -.056, .070)], [.0062, .001], 10, '#ff9a2e', caps='flat')] + [ell(.0036, .0026, .0046, 12, c='#2a1716', mat='gloss').rot('z', s * 35).move(s * .0150, -.0395, .079) for s in (1, -1)] + [ell(.008, .020, .015, 14, c='#f6c840').move(s * .029, .012, .044) for s in (1, -1)] + [tube([(s * .011, .004, .018), (s * .011, .002, .003), (s * .011, -.012, .002)], .0024, 5, '#ff9a2e') for s in (1, -1)])
@env('chick', 'ลูกเจี๊ยบ', 'Chick', .0010, 'animal', ao=0)
def _(): return chick()
@env('chicken_coop', 'สุ่มไก่', 'Bamboo chicken coop', .0045)
def _():
    n = 20; o = []; pr = lambda t: V(.36 * math.cos(t * 1.35) ** .55 if t < 1 else 0, 0, .50 * math.sin(min(t * 1.35, 1.5708)))
    for k in range(n):
        for s in (1, -1): a = k * 6.2832 / n; t = np.linspace(0, .98, 9); o.append(tube([(lambda p, b: (p[0] * math.cos(b), p[0] * math.sin(b), p[2]))(pr(x), a + s * x * .85) for x in t], .0052, 5, '#d9b86a' if s > 0 else '#c49a4a', 'bamboo'))
    return join(o + [torus(.362, .012, 40, 6, '#b98a42', 'bamboo').move(0, 0, .012), torus(.340, .007, 40, 6, '#b98a42', 'bamboo').move(0, 0, .19), torus(.105, .012, 24, 6, '#b98a42', 'bamboo').move(0, 0, .492)])
@env('pier', 'ท่าน้ำ', 'Wooden pier', .0070)
def _(): return join([post(x, y, .60 if (y > -2) else .60, .06) for x in (-.55, .55) for y in (-2.4, -1.2, 0)] + [post(x, -2.4, 1.02, .055) for x in (-.55, .55)] + [beam(V(x, -2.5, .44), V(x, .55, .44), .08, .11, DARK) for x in (-.5, .5)] + [planks(-.68, .68, -2.55, .55, .55, .20, seed=5)] + [torus(.075, .016, 20, 6, '#e8cf9a', 'rope').move(-.55, -2.4, .84), torus(.078, .016, 20, 6, '#e8cf9a', 'rope').move(-.55, -2.4, .87)])
@env('row_boat', 'เรือพาย', 'Wooden row boat', .0055)
def _():
    from .props_b import longboat, paddle
    m = longboat(2.35, .27, 34, seats=3, plain=True)[0] if 'plain' in longboat.__code__.co_varnames else None
    if m is None:
        n = 26; t = np.linspace(-1, 1, n); a = np.linspace(-1, 1, 11); w = .34 * np.maximum(1 - np.abs(t) ** 2.6, 0) ** .75 + .012; ke = .02 + .20 * np.abs(t) ** 3.2; gu = .26 + .20 * np.abs(t) ** 2.6; O = np.stack([np.stack([np.full(11, t[i] * 1.2), np.sign(a) * np.abs(a) ** .8 * w[i], ke[i] + (gu[i] - ke[i]) * np.abs(a) ** 2.4], 1) for i in range(n)]); I = O * [.985, .88, 1] + [0, 0, .030]; I[:, 1:-1, 2] = np.maximum(I[:, 1:-1, 2], np.minimum(.095, gu[:, None] - .03)); I[:, [0, -1], 2] = O[:, [0, -1], 2]; m = outward(grid(np.concatenate([O, I[:, ::-1]], 1), cv=True, c=TEAK, mat='wood', U=(t + 1) * 2.4, a=50)); G = lambda s: tube(np.c_[t * 1.2, s * w, gu + .008], .017, 7, TEAK2, 'wood'); m = join([m, G(1), G(-1)] + [box(.17, 2 * np.interp(x / 1.2, t, w) * .72, .026, .006, TEAK2, 'wood', 1).move(x, 0, .20) for x in (-.62, 0, .62)] + [tube([(s * 1.18, 0, .44), (s * 1.27, 0, .50), (s * 1.33, 0, .52)], [.045, .032, .014], 8, '#c8433a', 'plain', sub=3) for s in (1, -1)])
    return m + paddle().scale(.95).rot('y', 78).rot('z', 8).move(-.35, .05, .30)
@env('wooden_bridge', 'สะพานไม้ข้ามคลอง', 'Canal foot-bridge', .0080)
def _():
    n = 17; x = np.linspace(-1.75, 1.75, n); z = .78 - .55 * (np.abs(x) / 1.75) ** 2; o = [box(.20, 1.0, .05, .01, mix(TEAK2, TEAK, k % 3 / 3), 'wood', 1).rot('y', math.degrees(math.atan2(1.1 * x[k] / 1.75 ** 2, 1))).move(x[k], 0, z[k]) for k in range(n)]
    for s in (1, -1): o += [tube(np.c_[x * 1.04, 0 * x + s * .44, z - .08], .055, 8, DARK, 'wood'), tube(np.c_[x, 0 * x + s * .50, z + .60], .032, 8, TEAK2, 'wood')] + [beam(V(x[k], s * .50, z[k] - .10), V(x[k], s * .50, z[k] + .66), .06, .06, TEAK) for k in (0, 4, 8, 12, 16)] + [post(xx, s * .42, zz, .06) for xx, zz in ((-.75, .60), (.75, .60))]
    return join(o)
@env('fishing_net', 'ยอยกปลา', 'Lift net (yo)', .0055)
def _():
    n = 13; g = np.linspace(-1, 1, n); f = lambda a, b: (a * .95, b * .95, 1.30 - .42 * (1 - max(abs(a), abs(b)) ** 2) + .30 * (abs(a) * abs(b)) ** 2); o = []
    for k in g: o += [tube([f(k, b) for b in g], .0045, 4, '#8fd0c4', 'plain'), tube([f(b, k) for b in g], .0045, 4, '#8fd0c4', 'plain')]
    top = V(0, 0, 2.35); o += [tube([top, (sx * .6, sy * .6, 2.12), (sx * .95, sy * .95, 1.60)], [.018, .015, .010], 7, '#c9a04a', 'bamboo', sub=4) for sx in (1, -1) for sy in (1, -1)]; o += [tube([(1.75, 0, .0), (1.1, 0, 1.5), (0, 0, 2.62)], [.045, .036, .022], 9, '#b9a04a', 'bamboo', sub=5), tube([(1.2, .42, 0), (1.45, 0, .85)], .032, 8, '#a87836', 'bamboo'), tube([(1.2, -.42, 0), (1.45, 0, .85)], .032, 8, '#a87836', 'bamboo'), tube([(0, 0, 2.60), top], .008, 5, '#fff4dc'), ell(.035, .035, .05, 8, c='#c8433a', mat='cloth').move(0, 0, 2.38), rope([(0, 0, 2.6), (1.2, 0, 1.9), (2.1, 0, .9), (2.2, .1, .1)], .012, '#e8cf9a', sub=6)]; return join(o)
@env('scarecrow', 'หุ่นไล่กา', 'Scarecrow', .0060)
def _():
    from .env_a import tuft
    o = [tube([(0, 0, -.05), (0, 0, 1.25)], .028, 8, '#a87836', 'bamboo'), tube([(-.55, 0, .92), (.55, 0, .92)], .022, 8, '#a87836', 'bamboo')]; sh = lathe([(.02, 1.02), (.10, 1.02), (.20, .96), (.23, .80), (.24, .55), (.27, .48), (.25, .48)], 20, '#ffffff', 'red_check', (1, .5), 60).flip().scale(1, .62, 1); o += [sh] + [tube([(s * .14, 0, .955), (s * .34, 0, .93), (s * .50, 0, .90)], [.075, .085, .10], 12, '#ffffff', 'red_check', sub=3, caps='flat', uv=(.5, .5)) for s in (1, -1)]
    o += [tuft(16, .20, .03, 71 + k, ('#e0ac42', '#ffe38c'), .10, .5, 'plain').rot('y', 90 * s).move(s * .48, 0, .905) for k, s in enumerate((1, -1))] + [tuft(26, .30, .16, 74, ('#e0ac42', '#ffe38c'), .09, .5, 'plain').rot('x', 180).move(0, 0, .56)]; hd = sphere(.155, 22, 14, '#f3dcae', 'skin').scale(1, .94, 1).move(0, 0, 1.22); f = lambda p: np.linalg.norm((p - V(0, 0, 1.22)) / [1, .94, 1], axis=1) - .155
    o += [hd, torus(.085, .016, 22, 6, '#c8433a', 'cloth').move(0, 0, 1.075)] + [tube([(s * .055 - .018, -.142, 1.255), (s * .055 + .018, -.142, 1.215)], .0055, 5, '#3a1f1c') for s in (1, -1)] + [tube([(s * .055 - .018, -.142, 1.215), (s * .055 + .018, -.142, 1.255)], .0055, 5, '#3a1f1c') for s in (1, -1)] + [tube([(-.06, -.138, 1.175), (-.02, -.148, 1.158), (.02, -.148, 1.158), (.06, -.138, 1.175)], .005, 5, '#3a1f1c', sub=4)] + [ell(.022, .008, .014, 8, c='#ff9a8a').move(s * .092, -.115, 1.19) for s in (1, -1)]
    return join(o + [ngob(.30).move(0, 0, 1.305)])
def ngob(r=.26): k = r / .26; return lathe([(.0, .125), (.07, .122), (.085, .10), (.10, .055), (.19, .022), (.262, -.012), (.258, -.022), (.18, .008), (.09, .040), (0, .050)], 32, '#e8cb86', 'weave', (6, .18), 50).flip().scale(k) + torus(.260 * k, .006 * k, 40, 6, '#b98a42', 'bamboo').move(0, 0, -.016 * k)
@env('ngob_hat', 'งอบ', 'Ngob farmer hat', .0030)
def _(): return ngob(.26).move(0, 0, .024)
@env('market_stall', 'แผงขายของ', 'Market stall', .0065)
def _():
    from .env_a import mango
    o = [post(x, y, h, .035) for x in (-.95, .95) for y, h in ((-.45, 1.65), (.45, 1.95))] + [planks(-1.02, 1.02, -.50, .50, .72, .16), beam(V(-1.02, -.52, .64), V(1.02, -.52, .64), .05, .18, TEAK)]
    cs = ['#e8483e', '#fff4dc'] * 6; X = np.linspace(-1.18, 1.18, 13)
    for k in range(12): P = np.array([[(x, y, z - .05 * math.sin(math.pi * (y + .85) / 1.6)) for x in (X[k], X[k + 1])] for y, z in zip(np.linspace(-.85, .75, 6), np.linspace(1.66, 2.10, 6))]); o.append(shell(P, .018, cs[k], 'cloth')); o.append(shell(np.array([[(x, -.85 - .015 * j, 1.66 - .055 * j - .05 * (j == 2) * (1 - abs(2 * i / 4 - 1) ** 2)) for i, x in enumerate(np.linspace(X[k], X[k + 1], 5))] for j in range(3)]), .012, cs[k], 'cloth'))
    q = np.random.default_rng(3)
    for x, fr in ((-.68, 'mango'), (-.22, 'orange'), (.24, 'guava'), (.70, 'banana')):
        o.append(lathe([(0, 0), (.14, 0), (.19, .07), (.20, .085), (.185, .085), (.13, .015), (0, .012)], 20, '#d9b06a', 'weave', (6, .15)).move(x, -.16, .72))
        for k in range(12):
            a = k * 2.4; rr = .125 * math.sqrt((k % 8) / 8); p = V(x + rr * math.cos(a), -.16 + rr * math.sin(a), .775 + .055 * (k // 8) + .01)
            o.append({'mango': lambda: ell(.040, .034, .052, 10, c=mix('#ffc23a', '#e0a02e', q.random()), mat='gloss').rot('x', 90).rot('z', k * 50), 'orange': lambda: ell(.045, .045, .042, 10, c='#ff9a2e', mat='gloss'), 'guava': lambda: ell(.046, .046, .044, 10, c=mix('#a9d25a', '#8fbf45', q.random()), mat='gloss'), 'banana': lambda: tube([(-.07, 0, .0), (0, .02, -.012), (.07, 0, .012)], [.010, .020, .008], 6, '#ffd83e', sub=3).rot('z', k * 24)}[fr]().move(*p))
    return join(o + [ngob(.24).move(.55, .28, .75), gpot(.10).move(-.72, .28, .72), gpot(.085).move(-.48, .30, .72)])
def flagbunting(L=4., n=12, sag=.35, cs=('#e8483e', '#ffd257', '#3aa65a', '#3a86c8', '#ff8fb0', '#fff4dc')):
    t = np.linspace(-1, 1, 25); P = np.c_[t * L / 2, 0 * t, -sag * (1 - t ** 2)]; o = [tube(P, .006, 5, '#fff4dc')]
    for k in range(n): u = -1 + 2 * (k + .5) / n; x = u * L / 2; z = -sag * (1 - u * u); w = L / n * .42; o.append(shell(np.array([[(x + a * w * (1 - j * .5) , -.004 + .012 * math.sin(j * 2 + k), z - .005 - j * .13 + a * u * sag * 2 * w / L * 2 * (1 - j * .5)) for a in (-1, 0, 1)] for j in (0, 1, 1.94)]), .006, cs[k % len(cs)], 'cloth'))
    return join(o)
@env('bunting', 'ธงราว', 'Festival bunting', .0045, 'festival', ao=0)
def _(): return flagbunting().move(0, 0, 2.2)
@env('flag_pole', 'ธงทิว', 'Tall festival flag', .0060, 'festival')
def _():
    t = np.linspace(0, 1, 12); o = [bamboo(3.2, .035, '#d9b86a', 9, .36, 1).move(0, 0, -.05)]; fp_ = lambda u: [(.04 + (.42 - .30 * u ** 1.3) * a + 0, .07 * math.sin(u * 5 + a * 2.4) * a, 3.05 - 2.0 * u) for a in np.linspace(0, 1, 5)]; m = join([shell(np.array([fp_(u) for u in np.linspace(k / 7, (k + 1) / 7, 4)]), .008, ['#ffd257', '#e8483e'][k % 2], 'cloth') for k in range(7)]); return join(o + [m, tube([(0, 0, 3.05), (.46, 0, 3.05)], .014, 6, '#a87836', 'bamboo'), ell(.045, .045, .06, 10, c='#ffc83d', mat='gloss').move(0, 0, 3.2)])
@env('tung', 'ตุงล้านนา', 'Lanna tung banner', .0045, 'festival')
def _():
    o = [bamboo(2.7, .028, '#d9b86a', 8, .34, 2).move(0, 0, -.05), tube([(0, 0, 2.55), (.30, 0, 2.66), (.52, 0, 2.52)], [.016, .012, .008], 7, '#c9a04a', 'bamboo', sub=5), tube([(.52, 0, 2.52), (.52, 0, 2.40)], .004, 5, '#fff4dc'), prism([(-.13, 0), (.13, 0), (0, .16)], .012, .003, '#e8483e').rot('x', 90).move(.52, 0, 2.26)]; cs = ['#e8483e', '#ffd257', '#3a86c8', '#ff8fb0', '#3aa65a', '#ffd257', '#e8483e', '#8d4fb8']
    for k in range(8): z = 2.25 - k * .20; o += [shell(np.array([[(.52 + a * .115, .018 * math.sin(k * 1.1 + j * 1.1 + a), z - j * .185) for a in (-1, 0, 1)] for j in (0, .5, 1)]), .006, cs[k], 'cloth'), tube([(.39, .018 * math.sin(k * 1.1), z), (.65, .018 * math.sin(k * 1.1), z)], .0065, 6, '#c9a04a', 'bamboo')]
    return join(o + [ribbon([(.52 + dx, 0, .65), (.52 + dx * 1.2, .02, .52), (.52 + dx * 1.1, -.01, .40)], [.03, .035, .02], side=(1, 0, 0), th=.004, c=c, mat='cloth', sub=3) for dx, c in ((-.07, '#e8483e'), (0, '#ffd257'), (.07, '#3a86c8'))])
@env('lantern', 'โคมล้านนา', 'Lanna lantern', .0035, 'festival', ao=0)
def _():
    c = '#ffe08a'; o = [lathe([(0, 0), (.08, 0), (.16, .09), (.162, .165), (.16, .24), (.08, .33), (0, .33)], 8, c, 'glow', a=60, cols=['#ffb54a', '#ffb54a', '#ffd06a', '#fff0b4', '#ffd06a', '#ffb54a', '#ffb54a']).move(0, 0, .0), torus(.082, .008, 16, 6, '#e8483e').move(0, 0, 0), torus(.082, .008, 16, 6, '#e8483e').move(0, 0, .33)] + [tube([(.163 * math.cos(a), .163 * math.sin(a), .09), (.163 * math.cos(a), .163 * math.sin(a), .24)], .006, 5, '#e8483e') for a in np.arange(8) * .7854] + [tube([(0, 0, .33), (0, 0, .48)], .003, 5, '#fff4dc')]
    return join(o + [ribbon([(x, y, -.0), (x, y, -.12), (x * 1.2, y * 1.2, -.24)], [.022, .026, .010], side=(1, .3, 0), th=.003, c=k, mat='paper', sub=3) for x, y, k in ((.05, 0, '#e8483e'), (-.05, 0, '#e8483e'), (0, .05, '#ffffff'), (0, -.05, '#ffffff'))]).move(0, 0, .26)
@env('paper_umbrella', 'ร่มบ่อสร้าง', 'Bo Sang paper umbrella', .0045, 'festival', ao=0)
def _():
    from .env_a import petal_flower
    c = lathe([(0, .192), (.22, .146), (.42, .076), (.556, -.008), (.563, .001), (.42, .086), (.22, .156), (0, .206)], 72, '#e8483e', 'paper', a=60); r = np.hypot(c.v[:, 0], c.v[:, 1]); c.v[:, 2] -= .009 * np.abs(np.sin(6 * np.arctan2(c.v[:, 1], c.v[:, 0]))) * np.clip((r - .25) / .3, 0, 1); o = [c, torus(.40, .010, 72, 6, '#ffd257').scale(1, 1, .4).move(0, 0, .092)]; o += [petal_flower('#fff4dc', '#ffd257', .075).aim((math.cos(k), math.sin(k), 1.6)).move(.28 * math.cos(k), .28 * math.sin(k), .148) for k in np.arange(6) * 1.047]; o += [tube([(0, 0, -.62), (0, 0, .22)], .012, 8, TEAK2, 'wood'), tube([(0, 0, .20), (0, 0, .26)], [.022, .006], 8, '#ffd257'), torus(.04, .010, 16, 6, DARK, arc=0) if False else ell(.02, .02, .035, 8, c=DARK).move(0, 0, -.62)] + [tube([(0, 0, -.12), (.36 * math.cos(k), .36 * math.sin(k), .085)], .004, 5, '#c9a04a', 'bamboo') for k in np.arange(12) * .5236]; return join(o).rot('x', 64).ground()
@env('basket', 'ตะกร้าสาน', 'Woven basket', .0030)
def _(): return join([lathe([(0, 0), (.13, 0), (.15, .02), (.185, .16), (.195, .18), (.175, .18), (.14, .03), (0, .02)], 24, '#dcb673', 'weave', (6, .18)), torus(.190, .010, 30, 6, '#a87836', 'bamboo').move(0, 0, .18), tube([(-.185, 0, .17), (-.13, 0, .34), (0, 0, .40), (.13, 0, .34), (.185, 0, .17)], .010, 7, '#a87836', 'bamboo', sub=5)])
@env('klong_yao', 'กลองยาว', 'Klong yao long drum', .0040, 'festival')
def _():
    m = lathe([(0, 0), (.115, 0), (.125, .02), (.085, .10), (.055, .22), (.055, .34), (.085, .42), (.125, .55), (.135, .66), (.125, .74), (0, .745)], 28, '#a0522a', 'lacquer', (2, .5), 45., sub=0, cols=['#a0522a'] * 5 + ['#ffd257', '#c8433a', '#c8433a', '#c8433a', '#c8433a', '#fff1d8'], crisp=True); return join([m, cyl(.122, .012, 28, c='#fff1d8').move(0, 0, .738), ell(.045, .045, .006, 16, c='#5a3a34').move(0, 0, .752), torus(.130, .009, 32, 6, '#ffd257', 'rope').move(0, 0, .725)] + [tube([(.128 * math.cos(a), .128 * math.sin(a), .725), (.133 * math.cos(a + .11), .133 * math.sin(a + .11), .60), (.085 * math.cos(a), .085 * math.sin(a), .43)], .0045, 5, '#fff1d8', 'rope') for a in np.arange(16) * .3927] + [tube([(.07, -.01, .30), (.20, -.03, .42), (.13, -.02, .68)], .012, 6, '#ffffff', 'red_check', sub=5)])
@env('hammock', 'เปลญวน', 'Hammock', .0060)
def _():
    t = np.linspace(-1, 1, 21); W = .34 * np.maximum(1 - np.abs(t) ** 3, 0) ** .6 + .02; C = np.c_[t * 1.05, 0 * t, .42 + .62 * t ** 2]; P = np.array([[C[i] + V(0, a * W[i], .20 * a * a * W[i] / .34) for a in np.linspace(-1, 1, 7)] for i in range(21)]); m = shell(P, .014, '#ffffff', 'blue_check', 1.); m = m if True else m; return join([m] + [rope([C[0 if s < 0 else -1], C[0 if s < 0 else -1] + V(s * .42, 0, .34)], .014, '#e8cf9a') for s in (1, -1)] + [post(s * 1.62, 0, 1.75, .06) for s in (1, -1)] + [lash(.066, .08, '#e8cf9a').move(s * 1.62, 0, 1.34) for s in (1, -1)])
@env('signpost', 'ป้ายไม้', 'Wooden signpost', .0055)
def _(): return join([post(0, 0, 1.25, .045)] + [prism([(-.38, -.10), (.34, -.10), (.46, 0), (.34, .10), (-.38, .10)], .045, .010, c, mat='wood').rot('x', 90).rot('z', a).move(0, -.055, z) for z, a, c in ((1.08, 6, TEAK2), (.80, 172, '#e0a868'))])
@env('log_bench', 'ม้านั่งขอนไม้', 'Log bench', .0055)
def _(): return join([tube([(-.75, 0, .32), (.75, 0, .32)], .13, 14, '#a07050', 'bark', caps='flat', uv=(.8, 2)).map(lambda v: np.c_[v[:, :2], np.minimum(v[:, 2], .385)])] + [cyl(.13, .004, 14, c='#e8c08a', mat='wood', top='wood_end').rot('y', 90 * s).move(s * .752, 0, .32).map(lambda v: np.c_[v[:, :2], np.minimum(v[:, 2], .385)]) for s in (1, -1)] + [box(.10, .26, .24, .02, '#7a5a44', 'bark', 1).move(x, 0, .10) for x in (-.48, .48)])
