"""things that the critic of the scenes missed (N and H; the stylish versions are in s_new.py). Loaded after every other b_ module, so a model of the same name in here takes the place of the older one"""
import numpy as np, math
from .geo import *
from .assets import asset
from .a_props import A3, RG, sin, cos, pi, bx, rd, rr, ringt, pipe, rod, wire, turn, ball, both, soft, slab, agree, tuft, ivy2 as ivy, bolt
from .b_street import lin, mark
from .b_street3 import T3, bar, _round, weather, spools, meters, agree_box
from .b_street5 import pin, coil, black
# ------------------------------------------------------------------ street lamp beside the nagas of Doi Suthep
def lobed(st, prof, n, k, d, m='stpaint', sg=3):
    """turned casting with raised leaves or flutes: prof (r, z, depth 0..1), k lobes, d = depth of the relief in metres"""
    P = A3(prof, float); t = np.r_[0, np.linalg.norm(np.diff(P[:, :2], axis=0), axis=1).cumsum()]; m_ = max(4, int(len(P) * (sg, 1.3, .8)[st.lod])); u = np.unique(np.r_[np.linspace(0, t[-1], m_), t if st.lod == 0 else []]); r, z, w = [np.interp(u, t, P[:, i]) for i in range(3)]; n = T3(st, (n, max(12, n // 3), 8)); a = 2 * pi * np.arange(n) / n
    e = np.abs(cos(a * k / 2)) ** .8; R = r[:, None] + d * w[:, None] * (e[None] - .55) * (st.lod < 2); Q = np.stack([R * cos(a), R * sin(a), np.broadcast_to(z[:, None], R.shape)], -1); g = grid(np.concatenate([Q, Q[:, :1]], 1), m, wv=True); return agree(g, g.v * [1, 1, 0])
@asset('StreetLamp_Lantern', 'Street', 'เสาไฟโคมเดี่ยว')
def lamplantern(st):
    """What the photograph shows (lamp left of the nagas at the foot of the Doi Suthep stair)
    1 one cast-iron post, dark blue-green #2f4f4a, 3.05 m to the tip, no arm, no gold
    2 foot: a round plinth, a swelling with four broad leaves, two turned cushions with small leaves
    3 shaft in two steps: 8.5 cm to half height with a band of ornament at one metre, then a ring and 5 cm above it
    4 one big lamp shaped like an acorn, 40 cm wide and high: milky plastic, a white tube with the bulb stands inside, seam at the side
    5 a cast cup below it, a pointed cap with a hanging border and a knob on top
    6 paint chipped to a pale primer in small spots, chalky towards the ground, a square concrete footing"""
    H = st.k == 'H'; g = RG(61); o = []; add = o.append; gr = lin('#2c4f49') if not H else lin('#38423a')
    add(lobed(st, [(.170, .0, 0), (.170, .035, 0), (.158, .045, 0), (.158, .085, 0), (.172, .10, .1), (.186, .15, .9), (.184, .22, 1), (.160, .30, 1), (.122, .36, .6), (.106, .385, 0), (.110, .395, 0)], 64, 4, .034))
    add(lobed(st, [(.110, .395, 0), (.116, .41, 0), (.106, .425, 0), (.120, .455, .7), (.124, .485, 1), (.104, .53, .7), (.074, .555, 0), (.076, .565, 0), (.070, .575, .3), (.082, .60, 1), (.084, .62, 1), (.068, .655, .5), (.050, .67, 0), (.052, .68, 0), (.0455, .69, 0)], 60, 10, .012))
    add(turn(st, [(.0455, .69), (.0445, .95)], 20, 'stpaint', 0, False)); add(turn(st, [(.0445, 1.12), (.0425, 1.545)], 20, 'stpaint', 0, False)); add(turn(st, [(.027, 1.58), (.0245, 2.06)], 16, 'stpaint', 0, False)); add(turn(st, [(.0425, 1.53), (.050, 1.535), (.050, 1.553), (.042, 1.560), (.036, 1.580), (.027, 1.585)], 20, 'stpaint', 0, False))
    add(lobed(st, [(.0445, .945, 0), (.054, .95, 0), (.054, .962, 0), (.048, .968, 0), (.053, .985, 1), (.053, 1.03, 1), (.049, 1.035, 0), (.053, 1.04, 1), (.053, 1.088, 1), (.048, 1.10, 0), (.054, 1.106, 0), (.054, 1.118, 0), (.0445, 1.123, 0)], 48, 12, .008))
    add(turn(st, [(.0245, 2.05), (.038, 2.055), (.038, 2.068), (.028, 2.075), (.028, 2.085), (.041, 2.092), (.041, 2.107), (.030, 2.116)], 18, 'stpaint', 0, False)); add(lobed(st, [(.030, 2.116, 0), (.044, 2.135, .8), (.050, 2.165, 1), (.042, 2.195, .6), (.034, 2.21, 0), (.050, 2.225, .4), (.078, 2.265, 1), (.104, 2.305, 1), (.122, 2.318, 0), (.139, 2.322, 0), (.139, 2.340, 0), (.128, 2.348, 0), (.001, 2.348, 0)], 48, 12, .010))
    # ---- lamp
    n = 30; body = [(.126, 2.348), (.150, 2.385), (.178, 2.455), (.196, 2.535), (.203, 2.615), (.200, 2.680), (.184, 2.725), (.160, 2.748), (.146, 2.752)]; q = turn(st, body, n, 'ceramic', 0, False)          # milk glass, lamp off: no light of its own in N and H
    milk = np.interp(q.v[:, 2], [2.35, 2.42, 2.56, 2.70, 2.75], [.62, .74, .92, .80, .58]); L = q.tint(np.c_[milk * .76, milk * .84, milk * .90] if not H else np.c_[milk * .58, milk * .59, milk * .56]); add(L)          # a cool white, so that low warm sun does not turn it into a burning lamp
    if st.lod == 0: add(wire(A3([(r + .001, 0, z) for r, z in body]), .0022, 5, 'ceramic').tint((.60, .65, .68) if not H else (.36, .36, .30)))
    add(lobed(st, [(.150, 2.722, .5), (.154, 2.730, .9), (.152, 2.748, .4), (.143, 2.760, 0), (.146, 2.768, 0), (.136, 2.790, 1), (.112, 2.815, 1), (.086, 2.838, .8), (.078, 2.846, 0), (.082, 2.852, 0), (.066, 2.880, .9), (.044, 2.915, .7), (.026, 2.945, 0), (.032, 2.952, 0), (.022, 2.962, 0), (.013, 2.975, 0), (.021, 2.992, 0), (.019, 3.005, 0), (.010, 3.015, 0), (.004, 3.050, 0), (.0005, 3.056, 0)], 64, 16, .010))
    iron = join(o[:]); k = iron.m == mid('stpaint'); iv = np.zeros(len(iron.v), bool); f = iron.f[k]; iv[f[f >= 0]] = True; v = iron.v
    c = gr[None] * (1 + .20 * vnoise(v, 5., 3, 3))[:, None]; dust = np.clip(1 - v[:, 2] / .5, 0, 1)[:, None] ** 1.5; c = c * (1 - .45 * dust) + lin('#8a8472') * .45 * dust
    if H: ru = np.clip(1.5 * vnoise(v * [1, 1, .6], 7., 5, 4) + .25, 0, 1)[:, None]; c = c * (1 - ru) + lin('#6b3d22') * ru * (.8 + .4 * vnoise(v, 30., 6, 2))[:, None]
    iron = iron.cp(c=np.where(iv[:, None], c, iron.c)); o = [iron]
    if st.lod == 0:                                                              # chips: the primer shows
        for i in range(34 if not H else 60):
            a, z = g.uniform(0, 6.28), g.choice([g.uniform(.70, .94), g.uniform(1.13, 1.45), g.uniform(1.6, 2.0)]); r = np.interp(z, [.69, 1.545, 1.58, 2.06], [.0455, .0425, .027, .0245]) + .0006; s = .003 + .010 * g.random() ** 2; b = np.sort(g.random(6)) * 6.28; e = s * (.5 + .6 * g.random(6)); P = np.stack([r * cos(a + e * cos(b) / r), r * sin(a + e * cos(b) / r), z + 1.6 * e * sin(b)], 1); o.append(agree(ngon(P, 'stpaint'), (cos(a), sin(a), 0)).tint(lin(('#9db3a8', '#c3c6b8', '#7d6a52')[i % 3] if not H else ('#4a2c1c', '#7b5031', '#30241d')[i % 3])))
    if st.lod < 2: o += [bolt(st, .010, .012).tint(gr * .8).mv(.145 * cos(b), .145 * sin(b), .048) for b in (.78, 2.36, 3.93, 5.5)]; o.append(bx(st, .040, .004, .085, .003, 'stpaint').tint(gr * .85).mv(0, -.0465, .80))
    o.append(weather(st, bx(st, .46, .46, .30, .02, 'citycrete').tint((.80, .78, .72) if not H else (.46, .46, .38)).mv(0, 0, -.125), (), None, 4)); p = join(o)
    if H: p = p.map(lambda v: v + np.c_[.035 * (np.clip(v[:, 2], 0, 9) / 3) ** 1.3, np.zeros((len(v), 2))]) + ivy(st, [(.10, -.14, .0), (.10, -.10, .35), (.0, -.09, .62), (-.05, -.02, .9), (.0, .05, 1.2), (.05, .0, 1.5)], 14, .006, 46, .06, .02, spread=.05) + tuft(st, .26, 46, .26, 12)
    return weld(p)
# ------------------------------------------------------------------ pole of the village
@asset('VillagePole', 'Street', 'เสาไฟหมู่บ้าน')
def villagepole(st):
    """The low-voltage pole of a mountain village (seen from the road in the pictures of Mae Kampong and along every small road of the north)
    1 slim square concrete pole, 8 m above the ground, 19 cm at the foot, 12 cm at the top, corners cut, a row of small holes
    2 one arm of galvanised angle steel 1.3 m long across the road, two flat braces; three brown pin insulators
    3 half a metre lower a rack with two white spools for the house wires, one wire goes round it and off to the houses
    4 at 6.3 m a hooked bracket: the bundle of black telephone and internet cables hangs in it, some spare length rolled up
    5 a board with two meters, conduit up the pole; number painted on the concrete, a stencil band, algae towards the ground
    Wires run along x. Tops of the insulators at y = -.58, 0, .58, z = 7.96; spools at (0, -.13, 7.28) and (0, -.13, 7.12); cable bundle at (0, -.17, 6.24)."""
    H = st.k == 'H'; g = RG(83); o = []; add = o.append; PZ = 8.0; w_ = lambda z: .19 + (.12 - .19) * np.asarray(z) / PZ; cc = lin('#a8a399') if not H else lin('#7a7566'); sc = lin('#8f9390') if not H else lin('#6a5240')
    Z = np.linspace(-.35, PZ, T3(st, (36, 12, 2))); q = _round(A3([(-.5, -.5), (.5, -.5), (.5, .5), (-.5, .5)]), .10 if st.lod < 2 else 0, 1); k = len(q); P = np.stack([np.c_[q * float(w_(z)), np.full(k, z)] for z in Z])
    if not st.lod: n = vnoise(P.reshape(-1, 3) * [1, 1, .6], 6, 3, 3).reshape(P.shape[:2]); P[..., :2] *= 1 - .016 * np.clip(n, 0, 1)[..., None]
    L = np.r_[0, np.linalg.norm(np.diff(np.r_[P[0], P[0][:1]], axis=0), axis=1).cumsum()]; b = orient(grid(np.concatenate([P, P[:, :1]], 1), 'cityrender', np.stack([np.c_[L, np.full(len(L), z)] for z in Z])) + ngon(P[0], 'cityrender', True) + ngon(P[-1], 'cityrender')).tint(cc)
    if st.lod < 2: b = b.cp(c=b.c * (1 - .34 * np.clip(1.5 * vnoise(b.v * [9, 9, .9], 1., 5, 3) + .2, 0, 1))[:, None]); foot = np.clip(1 - b.v[:, 2] / 1.3, 0, 1)[:, None] * np.clip(.6 + vnoise(b.v, 3., 8, 3), 0, 1)[:, None]; b = b.cp(c=b.c * (1 - .55 * foot) + lin('#4c5236') * .55 * foot * .8)
    add(weather(st, b, [(-.3, .3, PZ, 1.4, .6), (-.3, .3, 6.2, 1.2, .5)], None, 78, 1.))
    if not st.lod: ho = ngon(np.c_[.009 * cos(np.arange(8) * pi / 4), np.zeros(8), .009 * sin(np.arange(8) * pi / 4)], 'rubber'); ho = agree(ho, (0, -1, 0)).tint(black(.6)); o += [ho.mv(0, -float(w_(z)) / 2 - .0008, z).rot('z', a) for a in (0, 180) for z in np.arange(2.0, PZ - .15, .25)]
    fr = lambda z: -float(w_(z)) / 2; ring = lambda z, h=.028: bx(st, 2 * -fr(z) + .010, 2 * -fr(z) + .010, h, .002, 'ststeel').tint(sc).mv(0, 0, z)
    # ---- arm along y: angle steel, braces, pins
    za = PZ - .29; xa = -fr(za) + .022; add(bx(st, .006, 1.30, .065, .001, 'ststeel').tint(sc).mv(xa - .018, 0, za)); add(bx(st, .062, 1.30, .006, .001, 'ststeel').tint(sc * 1.06).mv(xa + .010, 0, za + .033)); o += [bx(st, .012, .025, .026, .002, 'ststeel').tint(sc * .8).mv(xa - .012, 0, za)] if st.lod < 2 else []
    for s in (-1, 1): o.append(slab(np.stack([A3([(xa, s * .46 + e, za - .02), (xa - .01, s * .02 + e, za - .46)]) for e in (-.016, .016)]), .005, 'ststeel').tint(sc))
    pn = join([pin(st, .20).mv(xa + .014, y, za + .036) for y in (-.58, 0, .58)]); add(pn if not H else pn.map(lambda v: v)); o += [ring(za - .46), ring(za + .09)]
    if st.lod < 2: add(spools(st, 0, 2, .16).mv(0, fr(7.2), 7.10)); o += [ring(7.32, .02), ring(7.02, .02)]
    # ---- hooked bracket with the cable bundle
    zb = 6.30; y0 = fr(zb); o += [ring(zb + .04), ring(zb - .10)]
    if st.lod < 2: add(wire(catmull(A3([(0, y0 - .002, zb + .05), (0, y0 - .06, zb + .045), (0, y0 - .125, zb + .01), (0, y0 - .125, zb - .06), (0, y0 - .085, zb - .10), (0, y0 - .045, zb - .075)]), 4 >> st.lod), .008, 6, 'ststeel').tint(sc)); add(bx(st, .05, .012, .20, .002, 'ststeel').tint(sc).mv(0, y0 - .007, zb - .02))
    if st.lod < 2:
        for i in range(T3(st, (9, 4, 0))): a = i * 2.4; r = .010 + .022 * (i > 0) * (.5 + .5 * ((i * .618) % 1)); X = np.linspace(-.42, .42, T3(st, (9, 5, 2))); o.append(wire(np.c_[X, y0 - .085 + r * cos(a + X * 3), zb - .064 + r * sin(a + X * 3) - .10 * X ** 2 - .02 * np.abs(X)], .0045 + .003 * ((i * .37) % 1), 5 if not st.lod else 3, 'rubber').tint(black(1 + 1.4 * ((i * .73) % 1))))
        o += [ringt(st, .036, .004, 'rubber', 10, 4).rot('y', 90).tint(black(2.4)).mv(x, y0 - .085, zb - .085) for x in (-.24, .24)]; add(coil(st, .17, 7, 41).rot('z', 7).mv(.17, y0 - .10, zb - .08)); add(coil(st, .12, 5, 42).rot('z', -10).mv(-.20, y0 - .10, zb - .08))
        # ---- house wire from the spools to the meters, loose ends
        zm = 1.72; add(meters(st, 2).tint(1 if not H else (.55, .52, .46)).mv(0, fr(zm) - .004, zm)); o += [ring(zm + .14, .016), ring(zm - .15, .016)]
        for i, x in enumerate((-.035, -.012, .014, .038)): o.append(wire(catmull(A3([(x * 2, y0 - .06, 7.27 - .16 * (i % 2)), (x * 1.6, fr(6.9) - .03, 6.95), (x, fr(5.5) - .010, 5.6), (x * 1.1, fr(4) - .010, 4.0), (x, fr(3) - .012, 2.8)]), 4 >> st.lod), .0055, 5 if not st.lod else 3, 'rubber').tint(black(1 + .5 * i)))
        o += [pipe(st, [(0, fr(2.9) - .020, 2.86), (0, fr(2.05) - .020, 2.02)], .017, .02, 'plastic', 8).tint(lin('#d6d2c2') if not H else lin('#7f7a68'))] + [ring(z, .014) for z in (5.2, 4.1, 2.8, 2.2)]
        for i, (x, L_) in enumerate(((-.10, .9), (.12, .6), (.03, 1.3))[:3 if not H else 3]): L_ = L_ * (1 if not H else 1.6); o.append(wire(catmull(A3([(x, y0 - .08, zb - .08), (x * 1.6, y0 - .12, zb - .25), (x * .7, y0 - .10, zb - L_ * .7), (x * 1.8, y0 - .11, zb - L_), (x * 2.4, y0 - .12, zb - L_ + .10)]), 4 >> st.lod), .0042, 4 if not st.lod else 3, 'rubber').tint(black(2)))
        add(mark(st, 'A:nr', w=.085, c=lin('#8c2f22') if not H else lin('#5a4034')).mv(0, fr(2.45) - .0045, 2.52)); 
        for a in (0, 90, 180, 270): r_ = -fr(3.2); add(agree(grid(A3([[(-r_ * .82, -r_ - .0016, 3.10), (-r_ * .82, -r_ - .0016, 3.28)], [(r_ * .82, -r_ - .0016, 3.10), (r_ * .82, -r_ - .0016, 3.28)]]), 'stpaint'), (0, -1., 0)).tint(lin('#c9a233') if not H else lin('#6d6038')).rot('z', a))
    if H: o.append(ivy(st, [(.12, .06, 0), (.11, -.11, .8), (-.11, -.11, 1.7), (-.10, .10, 2.8), (.10, .09, 4.0), (.09, -.10, 5.0), (-.08, -.10, 6.0)], 23, .010, 56, .10, .03, spread=.10))
    p = weld(join([a for a in o if a is not None and len(a.f)])); p = p.map(lambda v: v + np.c_[(.05 if not H else .20) * (np.clip(v[:, 2], 0, 9) / 8) ** 1.4, np.zeros((len(v), 2))]) if H else p; return p + tuft(st, .26, 40, .30, 11)
# ------------------------------------------------------------------ driveway: pavement lowered to the road
@asset('Pavement_Ramp', 'Ground', 'ทางเท้า ทางรถเข้าออก 4 เมตร')
def pavramp(st):
    """driveway across the pavement, 4 m of the grid: brushed concrete that runs from the road (z .02) up to the level of the pavement (z .15) at the back; the kerb lies flat; grooves against slipping, wheel tracks. Put as many side by side as the drive is wide and close them with Pavement_RampEnd_L and _R"""
    return ramp(st, 0)
@asset('Pavement_RampEnd_L', 'Ground', 'ทางเท้า ปลายทางลาด ซ้าย')
def pavrampl(st):
    """the last 4 m before the driveway: 2.6 m of pavement, then kerb and slabs come down to the road; the low end is at x = +2"""
    return ramp(st, 1)
@asset('Pavement_RampEnd_R', 'Ground', 'ทางเท้า ปลายทางลาด ขวา')
def pavrampr(st):
    """mirror image of Pavement_RampEnd_L; the low end is at x = -2"""
    return ramp(st, -1)
def ramp(st, e):
    from . import a_ground as Q
    H = st.k == 'H'; o = []; top = lambda y: np.interp(y, [0, .15, 2.4], [.020, .032, .15]); x0 = .60                      # x0..2: slope between pavement and driveway
    def zdrive(x, y): return top(y)
    def surf(x, y):
        if not e: return zdrive(x, y)
        t = sstep(x0, 1.92, np.asarray(x) * e); return .15 * (1 - t) + zdrive(x, y) * t
    if not e:
        d = T3(st, (.10, .30, 1.2)); gv = lambda x, y: -.004 * (np.abs(((y - .30) / .10) % 1 - .5) < .14) * (y > .28) * (y < 2.30) * (st.lod == 0); X = np.linspace(-1.996, 1.996, T3(st, (22, 9, 3))); Y = np.unique(np.r_[np.linspace(.156, 2.4, T3(st, (12, 6, 2))), *([[.30 + .10 * i + k for k in (.030, .038, .062, .070)] for i in range(20)] if st.lod == 0 else [])]).round(4); XX, YY = np.meshgrid(X, Y, indexing='ij'); P = np.stack([XX, YY, top(YY) + gv(XX, YY) + .0015 * vnoise(np.stack([XX, YY, 0 * XX], -1).reshape(-1, 3), 2., 4, 2).reshape(XX.shape)], -1); q = Q.face_up(grid(P, 'citycrete' if not H else 'citycrete', uv=P[..., :2])); v = q.v
        tr = .22 * np.exp(-((np.abs(np.abs(v[:, 0]) - .78)) / .24) ** 2); f = (1 + .12 * vnoise(v * [1, 1, 0], 1.4, 7, 3) - tr) * (1 - .30 * (gv(v[:, 0], v[:, 1]) < -.002)); q = q.tint(A3([.86, .84, .79] if not H else [.50, .50, .43]) * f[:, None]); o.append(q)
        o += [k.map(lambda v: np.c_[v[:, :2], np.where(v[:, 2] > .05, v[:, 2] - .125, v[:, 2])]) for k in Q.kerb(st, [(-2, .075), (2, .075)], [None], 61)]
        if not H and st.lod == 0:                                                 # oil and tyre marks
            g = RG(5)
            for i in range(5): a, b, r = g.uniform(-1.4, 1.4), g.uniform(.4, 2.1), g.uniform(.05, .16); t = np.arange(14) * 2 * pi / 14; e_ = r * (1 + .35 * vnoise(np.c_[cos(t) * 2, sin(t) * 2, 0 * t + i], 1., 3, 2)); P = np.c_[a + e_ * cos(t), b + e_ * sin(t), top(b + e_ * sin(t)) + .003]; o.append(Q.face_up(ngon(P, 'citycrete')).tint((.42, .41, .39)))
    else:
        base = join(Q.pav(st, 41, [None]) + (Q.weeds(st, 42, 8, (-1.9, 1.9, .2, 2.3), lambda x, y: 0 * x + .14, .14)))
        if st.lod == 2: X = np.linspace(-2, 2, 7); P = np.stack([np.stack([X, np.full(7, y), np.full(7, .15)], 1) for y in (.15, 2.4)], 1); base = join([base.cp(f=base.f[base.m != mid('slab')], uv=base.uv[base.m != mid('slab')], m=base.m[base.m != mid('slab')]), Q.face_up(grid(P, 'slab', uv=P[..., :2]))])
        def fn(v): z1 = surf(v[:, 0], np.clip(v[:, 1], 0, 2.4)); k = np.clip((v[:, 2] + .0) / .15, 0, 1); return np.c_[v[:, :2], v[:, 2] + (z1 - .15) * k]
        o.append(base.map(fn))
    if H: o += Q.weeds(st, 62, 10, (-1.9, 1.9, .2, 2.3), lambda x, y: surf(x, y), .16)
    return join(o)
# ------------------------------------------------------------------ village steps
@asset('StoneSteps', 'Mae Kampong', 'บันไดหินขึ้นร้าน')
def stonesteps(st):
    """What the pictures of the village street show: from the road short steep steps lead up to the shops
    1 nine steps, 1.6 m wide, rise 1.6 m over 2.7 m: treads of grey concrete poured by hand, 7 cm thick, edges worn round, none quite level
    2 between the treads rubble of the stream in mortar, darker and damp
    3 on both sides a low wall of the same stones, 28 cm thick, that climbs with the steps, with a rounded concrete cap
    4 moss in the corners and along the wall, small ferns, a few dead leaves, a pale path in the middle of the treads
    Foot of the lowest step at y = 0, top tread level with z = 1.60 from y = 2.40 to 3.00; everything goes on 45 cm below the ground."""
    from . import b_village as V
    H = st.k == 'H'; w = V.W(st, 171); g = w.g; n = 9; r, d = 1.6 / n, .30; CO = A3([.72, .70, .64] if not H else [.47, .47, .40]); o = []
    for i in range(n):                                                          # treads: worn front edge, hollow in the middle
        y0, y1, z = i * d, (i + 1) * d + .06 + (.30 if i == n - 1 else 0), (i + 1) * r; q = bar(st, -.80, .80, [(y0 - .022, z - .075), (y1, z - .075), (y1, z), (y0 - .022, z)], 'citycrete', CO * (1 + .06 * g.normal()), .10, .016, 300 + i, (1, 1), .022); v = q.v
        wear = np.exp(-(v[:, 0] / .42) ** 2); dz = -.010 * wear * (v[:, 2] > z - .03) * np.exp(-((v[:, 1] - y0) / .13) ** 2) + g.normal() * .004 + v[:, 0] * g.normal() * .006; f = 1 + .22 * wear * (v[:, 2] > z - .02) - .34 * np.clip(vnoise(v, 3.2, 40 + i, 3) + .15, 0, 1) - .30 * np.exp(-((y1 - .06 - v[:, 1]) / .05) ** 2) * (v[:, 2] > z - .02); q = q.cp(v=v + np.c_[0 * dz, .010 * vnoise(v * [1, 0, 0], 2.3, 60 + i, 2), dz], c=q.c * np.clip(f, .3, 1.4)[:, None]); green = np.clip(vnoise(v, 2.6, 90, 3) + (.0 if not H else .25) + .9 * np.clip(np.abs(v[:, 0]) - .55, 0, 1) * 3, 0, 1)[:, None] * .55; q = q.cp(c=q.c * (1 - green) + A3([.24, .30, .13]) * q.c.mean() * 1.6 * green); w.add(q)
        w.box((0, y0 + .10, z - r / 2 - .04), (1.62, .10, r), m='citycrete', t=CO * .42, b=0)
        m = (13, 7, 3)[st.lod]; e = np.sort(g.random(m)); x = -.78 + 1.56 * (np.arange(m) + .5) / m; V.stones(w, np.c_[x + g.normal(size=m) * .012, np.full(m, y0 + .075), np.full(m, z - .075 - (r - .075) / 2 + g.normal(size=m) * .006)], np.c_[1.56 / m * (1.10 + .3 * g.random(m)), .10 + .03 * g.random(m), (r - .075) * (1.02 + .2 * g.random(m))], 'streamrock', (.80, .76, .68) if not H else (.55, .54, .46), sq=.86, spin=False, seed=3, n=1)
    w.box((0, 1.65, .35), (1.60, 2.55, 1.30), rotm('x', 0), m='citycrete', t=CO * .4, b=0) if False else None
    zt = lambda y: np.interp(y, [-.10, .10, 2.45, 3.05], [.30, .42, 1.6 + .27, 1.6 + .30])
    for s in (-1, 1):                                                          # side walls: rubble in rows that follow the ground, sloping cap
        X = s * .945; Y = np.arange(-.10, 3.05, .001); k = (1, 1.7, 3.2)[st.lod]; C, S = [], []
        y = -.10
        while y < 3.0:
            ln = min(.24 * k * g.uniform(.75, 1.35), 3.05 - y); z = -.42; top = float(zt(y + ln / 2)) - .03
            while z < top - .03: h = min(.17 * k * g.uniform(.75, 1.3), top - z); h = h if top - z - h > .06 else top - z; C.append((X, y + ln / 2 + g.normal() * .02, z + h / 2)); S.append((.29 + .03 * g.random(), ln * 1.10, h * 1.12)); z += h
            y += ln
        C, S = A3(C), A3(S); keep = C[:, 2] + S[:, 2] / 2 > -.45; V.stones(w, C[keep], S[keep], 'streamrock', (.86, .82, .74) if not H else (.58, .57, .49), sq=.88, spin=False, seed=11 + s, n=(2, 1, 1)[st.lod], j=.20)
        w.boxn([(X, 1.475, (float(zt(-.1)) + float(zt(3.05))) / 2 - .62)], (.20, 3.0, 1.0), [rotm('x', math.degrees(math.atan2(1.6, 3.15)))], m='citycrete', t=CO * .38, b=0)
        yy = np.linspace(-.14, 3.08, T3(st, (30, 10, 4))); sec = A3([(-.165, -.035), (.165, -.035), (.165, .015), (.11, .045), (0, .055), (-.11, .045), (-.165, .015)]) if st.lod < 2 else A3([(-.165, -.035), (.165, -.035), (.165, .03), (-.165, .03)]); P = np.stack([np.c_[X + sec[:, 0] * (1 + .05 * math.sin(y * 7 + s)), np.full(len(sec), y), float(zt(y)) + sec[:, 1] + .008 * math.sin(y * 5.1 + s)] for y in yy]); q = orient(grid(np.concatenate([P, P[:, :1]], 1), 'citycrete', wv=True) + ngon(P[0], 'citycrete') + ngon(P[-1], 'citycrete', True)); v = q.v
        f = 1 - .32 * np.clip(vnoise(v, 2.6, 20 + s, 3) + .2, 0, 1); green = np.clip(1.3 * vnoise(v, 1.9, 31 + s, 3) + (.05 if not H else .35), 0, 1)[:, None] * .7; c = CO * 1.02 * f[:, None]; w.add(q.cp(c=c * (1 - green) + A3([.22, .29, .12]) * green * (1 if not H else .7)))
    pm = [(x, i * d + d - .02, (i + 1) * r - .0) for i in range(n) for x in (g.uniform(-.79, -.55), g.uniform(.55, .79))]; V.moss(w, pm[:: 1 if st.lod == 0 else 3], .07, flat=.22) if st.lod < 2 else None
    V.ferns(w, [(-1.16, .35, .0), (1.15, .9, .10), (-1.14, 1.7, .45), (1.16, 2.3, .75), (1.13, .1, .0)], .26, ('fern', 'fern', 'taro')); m = T3(st, (16 if not H else 40, 6, 0)); i = g.integers(0, n, m); V.leaves(w, np.c_[g.uniform(-.74, .74, m), i * d + g.uniform(.08, .28, m), (i + 1) * r + .008], g.random(m) * 360, g.normal(size=m) * 8, .07 + .05 * g.random(m), V.leafp(1, .5, .9, .3, (2, 1, 1)[st.lod]), (.42, .28, .14) if not H else (.30, .22, .13)) if m else None
    if H: V.growth(w, np.c_[g.choice([-1, 1], 14) * .98, g.random(14) * 2.8, .5 + .5 * g.random(14)], (.2, .6))
    return w.out()
# ------------------------------------------------------------------ after the harvest
from . import b_nature as BN
from .b_nature import ribbons, grassblades, panicle, ripe, place, sheetleaf, cards, ptube, lotusbloom, hermite, many, lerp, wander, UP, cellube, L3, ortho, arcpath, fallen
from .assets import REG
rng = np.random.default_rng; GR = 'Ground'
STRAW = lambda st: A3(st.pick((1.32, 1.42, 2.75), (.74, .81, 1.15), 1))
def lying(st, g, n, box_, L=(.16, .46), z=(.004, .030), w=.0052, c=None):
    """loose straws on the ground"""
    x0, x1, y0, y1 = box_; p = np.c_[g.uniform(x0, x1, n), g.uniform(y0, y1, n), g.uniform(*z, n)]; a = g.normal(.5, .9, n); l = g.uniform(*L, n); t = np.linspace(-.5, .5, L3(st, 4, 3, 2)); D = np.stack([np.cos(a), np.sin(a), 0 * a], 1); S = np.stack([-np.sin(a), np.cos(a), 0 * a], 1); P = p[:, None] + D[:, None] * (l[:, None] * t[None])[..., None] + S[:, None] * ((g.normal(0, .10, n) * l)[:, None] * (t ** 2)[None] * 4)[..., None]; P[..., 2] += g.normal(0, .010, (n, 1)) * t[None] * 2; P[..., 2] = np.maximum(P[..., 2], .003); lo = np.array([x0, y0]) - .06; hi = np.array([x1, y1]) + .06; P[..., :2] = np.clip(P[..., :2], lo, hi)
    c = STRAW(st) * g.uniform(.50, 1.05, (n, 1)) if c is None else c; return ribbons('strapdry', P, S, np.full((n, len(t)), w * L3(st, 1, 1.8, 3.6)), c)
def straws(st, g, P, S, w, c, share=(.45, .30, .08, .17)):
    """single straws along P (n, k, 3) from the strips of the sheet strawtuft: pale, middle, green, grey"""
    k = g.choice(4, len(P), p=share); w = np.broadcast_to(w, P.shape[:2]); c = np.broadcast_to(c, (len(P), 3)); return join([ribbons('stalk' + 'ABGD'[i], P[k == i], S[k == i], w[k == i], c[k == i]) for i in range(4) if (k == i).any()])
def strewn(st, g, xy, L=(.10, .34), w=.0040, z=(.003, .016), c=1.):
    """cut straw and torn sheaths that lie on the ground, not in one direction"""
    n = len(xy); p = np.c_[xy, g.uniform(*z, n)]; a = g.uniform(0, 6.28, n); l = g.uniform(*L, n); t = np.linspace(-.5, .5, L3(st, 3, 2, 2)); D = np.stack([np.cos(a), np.sin(a), 0 * a], 1); S = np.stack([-np.sin(a), np.cos(a), 0 * a], 1); P = p[:, None] + D[:, None] * (l[:, None] * t)[..., None] + S[:, None] * ((g.normal(0, .12, n) * l)[:, None] * t ** 2 * 4)[..., None]; P[..., 2] = np.maximum(P[..., 2] + g.normal(0, .010, (n, 1)) * t, .003); return straws(st, g, P, S, w * L3(st, 1, 1.7, 3.2), np.ones((n, 3)) * g.uniform(.52, .92, (n, 1)) * c)
def flat(st, g, cell, p, s, c):
    """a mat of the sheet strawtuft lying at p (n, 3), size s (n)"""
    a = g.uniform(0, 6.28, len(p)); d = np.stack([np.cos(a), np.sin(a), 0 * a], 1); return cards(st, cell, p - d * np.reshape(s, (-1, 1)) * .5, d, UP + g.normal(0, .02, (len(p), 3)), s, c, g, .0, .0, tap=(1, 1, 1), res=(2, 2), dark=1.)
@asset('RiceStubble', GR, 'ตอซังข้าว 1x1 เมตร')
def stubble(st):
    """1 x 1 m of cut paddy, photographs of stubble in Hoa Binh and Asuka: 4 x 4 clumps on a square of 25 cm, 5 to 10 cm thick, so that the mud shows between the rows; 30 or so hollow stalks of 4 mm in each, pale yellow, cut by hand at
    8 to 22 cm, no two at one height, the outer ones lean out, dry sheaths hang down, some clumps trodden flat; short straw on the mud. Fits together in quarter turns. H: grey, half of it lies"""
    H = st.k == 'H'; g = rng(371); m = 4; X, Y = np.meshgrid(np.arange(m), np.arange(m)); c = (np.stack([X, Y], -1).reshape(-1, 2) + .5) / m - .5 + g.normal(0, .013, (m * m, 2)); N = len(c); hc = g.uniform(.62, 1.12, N); tr = g.random(N) < st.pick(.10, .34, 0); g2 = [rng(3710 + i) for i in range(N)]; O = []
    kc = L3(st, 2, 3, 3); a = np.repeat(g.uniform(0, 3.14, N), kc) + np.tile(np.arange(kc) * pi / kc, N); i = np.repeat(np.arange(N), kc); n = len(i); ln = np.where(tr[i], 1., st.pick(.08, .22, 0)); D = np.stack([np.cos(a), np.sin(a), 0 * a], 1); ta = g.uniform(0, 6.28, N)[i]; up = nz(UP + np.stack([np.cos(ta), np.sin(ta), 0 * ta], 1) * (ln * 1.1)[:, None] + g.normal(0, .05, (n, 3))); q = np.array([1, 2, 3, 0])[(i + np.tile(np.arange(kc), N)) % 4]; f = np.c_[c[i], np.full(n, -.012)]
    tn = np.array(st.pick((1.12, 1.11, .97), (.66, .54, .42), 1)) * g.uniform(.84, 1.08, N)[i][:, None] * L3(st, 1., 1.05, 1.14)
    for j in range(4):
        w = q == j
        if w.any(): O.append(cards(st, 'stub%d' % (j + 1), f[w], up[w], ortho(np.stack([-np.sin(a), np.cos(a), 0 * a], 1), up)[w], .235 * hc[i][w], tn[w], g, .0, .02, wide=L3(st, 1., 1.05, 1.15), tap=(1, 1, 1), res=(2, 2), dark=L3(st, .60, .66, .74)))
    kn = L3(st, 26, 9, 0)
    if kn:                                                                      # real stalks round the pictures
        P, S, C = [], [], []
        for k in range(N): r_ = g2[k]; b = r_.uniform(0, 6.28, 30)[:kn]; r = .040 * np.sqrt(r_.random(30))[:kn]; h = .205 * hc[k] * r_.uniform(.42, 1.04, 30)[:kn]; d = np.stack([np.cos(b), np.sin(b), 0 * b], 1); le = (r / .04 * .20 + r_.normal(0, .06, 30)[:kn])[:, None]; dr = nz(UP + d * le + (up[k * kc] - UP) * .9); p = np.c_[c[k] + d[:, :2] * r[:, None], np.full(kn, -.014)]; P.append(np.stack([p, p + dr * (h + .014)[:, None]], 1)); s = r_.normal(0, 1, (30, 3))[:kn] * [1, 1, .1]; S.append(ortho(s, dr)); C.append(r_.uniform(.72, 1.06, 30)[:kn, None] * np.ones(3))
        P, S, C = [np.concatenate(v) for v in (P, S, C)]; o = straws(st, g, P, S, .0046 * L3(st, 1, 1.3, 3), C * np.array(st.pick((1.08, 1.06, .95), (.64, .53, .42), 1)), st.pick((.46, .32, .10, .12), (.34, .30, .04, .32), (1, 0, 0, 0))); k = np.clip(o.v[:, 2] / .10, 0, 1)[:, None]; o.c = o.c * (.58 + .42 * k); O.append(o)
        if st.lod == 0:                                                        # sheaths that hang from the cut ends
            x = P[::3]; nn = len(x); u = g.uniform(.45, .95, (nn, 1)); B = x[:, 0] + (x[:, 1] - x[:, 0]) * u; e = g.uniform(0, 6.28, nn); D_ = np.stack([np.cos(e), np.sin(e), 0 * e], 1); l = g.uniform(.05, .17, nn)[:, None]; Q = np.stack([B, B + D_ * l * .5 + UP * .016, B + D_ * l - UP * l * g.uniform(.2, .9, (nn, 1))], 1); Q[..., 2] = np.maximum(Q[..., 2], .005); O.append(straws(st, g, Q, np.stack([-np.sin(e), np.cos(e), 0 * e], 1), np.array([[.0058, .0062, .0014]]), g.uniform(.66, 1.02, (nn, 1)) * np.ones(3) * st.pick(1, .55, 1)))
    O.append(strewn(st, g, g.uniform(-.48, .48, (L3(st, st.pick(230, 330, 1), 46, 0), 2)), c=st.pick(1., .9, 1))); k = L3(st, 5, 5, 5); p = np.c_[g.uniform(-.27, .27, (k, 2)), np.linspace(.004, .010, k)]
    for j in (0, 1): O.append(flat(st, g, 'strawmat%d' % (j + 1), p[j::2], g.uniform(.40, .52, len(p[j::2])), np.array(st.pick((.78, .76, .68), (.72, .72, .70), 1))[None] * g.uniform(.8, 1.1, (len(p[j::2]), 1))))
    if st.lod == 0:
        for i in range(st.pick(4, 1, 0)): p = np.r_[g.uniform(-.4, .4, 2), .012]; e = g.uniform(0, 6.28); b = p + np.array([[math.cos(e), math.sin(e), 0]]) * np.linspace(0, .20, 8)[:, None]; b[:, 2] = .012 + .008 * np.sin(np.linspace(0, 3, 8)); O.append(panicle(st, g, b, .034, .2).tint(A3(st.pick((1.36, 1.12, .62), (.8, .78, .74), 1))))
    return join([q for q in O if len(q.v)])
@asset('StrawStack', 'Countryside', 'ลอมฟาง')
def strawstack(st):
    """the straw stack beside every farm of the north (lom fang), photographs of stacks round a pole: threshed straw thrown in rings and trodden down until it stands like a fat onion 2.5 m high. Nothing on it is smooth: handfuls of straw as long as an
    arm hang down like thatch, course over course, frayed ends stand off, the outline is hairy; crooked, one shoulder higher; pale straw yellow, a grey crust on the weather side, warm yellow where the buffaloes have eaten a hollow
    into the foot (-y), a mess of loose straw round it, the bare pole on top"""
    H = st.k == 'H'; g = rng(377); o = []; prof = A3([(.90, -.03), (1.00, .10), (1.08, .45), (1.10, .85), (1.03, 1.25), (.87, 1.62), (.61, 1.96), (.31, 2.22), (.09, 2.38), (.04, 2.44)]); na, nz_ = T3(st, ((52, 26), (24, 12), (12, 6))); t = np.linspace(0, 1, nz_); L = np.r_[0, np.linalg.norm(np.diff(prof, axis=0), axis=1).cumsum()]; r = np.interp(t * L[-1], L, prof[:, 0]); z = np.interp(t * L[-1], L, prof[:, 1]); a = np.arange(na) * 2 * pi / na; A, Z = np.meshgrid(a, z, indexing='ij')
    def rad(A, Z):
        R = np.interp(Z, prof[:, 1], prof[:, 0]); q = np.stack([cos(A), sin(A), Z * .9], -1).reshape(-1, 3); eat = np.exp(-((np.angle(np.exp(1j * (A + pi / 2))) / .62) ** 2)) * np.exp(-((Z - .42) / .40) ** 4) * .32; lean = .05 * Z * cos(A - .6); return R * (1 + .13 * vnoise(q, 1.6, 5, 3).reshape(A.shape) + .055 * vnoise(q, 5.5, 6, 2).reshape(A.shape)) - eat + lean, eat / .32
    R, E = rad(A, Z); P = np.stack([R * cos(A), R * sin(A), Z], -1); P = np.concatenate([P, P[:1]]); q = agree(grid(P, 'straw', wu=True), P * [1, 1, .3]); v = q.v; e = np.concatenate([E, E[:1]]).ravel()
    BT = A3(st.pick((2.00, 1.92, 1.70), (1.15, 1.14, 1.15), 1)); q = q.cp(c=BT * (.62 + .16 * vnoise(v, 2.2, 8, 3))[:, None] * (1 - .45 * np.clip(1 - v[:, 2] / .22, 0, 1))[:, None]); o.append(q)
    def skin(aa, zz, dz=.10):
        R1, E1 = rad(aa[:, None], zz[:, None]); R2 = rad(aa[:, None], (zz - dz)[:, None])[0]; n0 = np.stack([cos(aa), sin(aa), 0 * aa], 1); sl = nz(n0 * (R2 - R1) - UP * dz); side = np.stack([-sin(aa), cos(aa), 0 * aa], 1); return n0 * R1 + UP * zz[:, None], sl, side, nz(np.cross(side, sl) * np.sign((np.cross(side, sl) * n0).sum(1, keepdims=True) + 1e-9)), E1[:, 0]
    grey = lambda p: np.clip(.5 + 1.5 * vnoise(p * [1, 1, .5], 1.1, 8, 3) + .25 * p[:, 0] / 1.1, 0, 1)[:, None]; sunny, crust, fresh = A3(st.pick((1.18, 1.14, .98), (1.22, 1.14, 1.04), 1)), A3(st.pick((.98, .98, .94), (.92, .90, .87), 1)), A3(st.pick((1.26, 1.15, .78), (1.12, .98, .72), 1)); W = ['wisp%d' % (i + 1) for i in range(6)]
    m = T3(st, (2300, 600, 235)); u = (np.arange(m) + g.random(m)) / m; Lz = np.linspace(.03, 2.46, 60); w_ = np.interp(Lz, prof[:, 1], prof[:, 0]) + .12; cw = np.r_[0, np.cumsum((w_[1:] + w_[:-1]) / 2)]; zz = np.interp(u * cw[-1], cw, Lz); zz = np.minimum(zz + .16, 2.50); aa = (np.arange(m) * 2.39996 + g.normal(0, .22, m)) % (2 * pi); p, sl, side, nn, E1 = skin(aa, np.minimum(zz, 2.44)); p[:, 2] += zz - np.minimum(zz, 2.44)
    tw = g.normal(0, .20, m) + g.normal(0, .9, m) * (E1 > .45); out = np.abs(g.normal(0, .16, m)) + .05 + (g.random(m) < .10) * g.uniform(.15, .55, m); d = nz(sl + side * tw[:, None] + nn * out[:, None]); s = g.uniform(.34, .56, m) * T3(st, (1, 1.40, 1.95)); s = np.where(p[:, 2] - s * .9 < .0, np.maximum(p[:, 2] * 1.25, .16), s); gr = grey(p); c = (sunny * (1 - gr) + crust * gr) * (1 - np.clip(E1, 0, 1)[:, None]) + fresh * np.clip(E1, 0, 1)[:, None]; c = c * g.uniform(.74, 1.12, (m, 1)) * (.70 + .30 * np.clip(p[:, 2] / .55, 0, 1))[:, None] * (1 - .20 * np.clip(E1, 0, 1))[:, None]; k = g.integers(0, len(W), m)
    for i, nm in enumerate(W): w = k == i; o.append(cards(st, nm, p[w] + nn[w] * .012, d[w], nn[w] + side[w] * g.normal(0, .22, (w.sum(), 1)), s[w], c[w], g, .10, .16, wide=T3(st, (1.5, 1.8, 2.5)), tap=(.9, 1, 1), res=T3(st, ((2, 3), (2, 3), (2, 2))), dark=st.pick(.70, .74, 1)))
    m = T3(st, (260, 90, 30)); u = g.random(m); aa = g.uniform(0, 2 * pi, m); zz = .10 + 2.25 * u ** .9; p, sl, side, nn, E1 = skin(aa, zz); d = nz(nn * g.uniform(.5, 1.3, (m, 1)) + sl * g.uniform(.2, 1.1, (m, 1)) + side * g.normal(0, .5, (m, 1))); c = (sunny * (1 - grey(p)) + crust * grey(p)) * g.uniform(.80, 1.12, (m, 1))      # tufts that stand off: the hairy outline
    for i in (0, 1): o.append(cards(st, 'strawfan%d' % (i + 1), (p - nn * .03)[i::2], d[i::2], (UP + side * .3)[i::2] if i else side[i::2], g.uniform(.17, .30, len(p[i::2])) * T3(st, (1, 1.2, 1.5)), c[i::2], g, .22, .10, tap=(.8, 1, 1), res=(2, 2), dark=.7))
    m = T3(st, (900, 150, 0))
    if m: aa = g.uniform(0, 2 * pi, m); zz = .10 + 2.32 * g.random(m) ** .85; p, sl, side, nn, E1 = skin(aa, zz); d = nz(sl + side * g.normal(0, .55, (m, 1)) + nn * np.abs(g.normal(0, .35, (m, 1)))); l = g.uniform(.14, .42, m)[:, None]; Q = np.stack([p + nn * .02, p + d * l * .55 + nn * .045, p + d * l + nn * .03 - UP * l * .10], 1); Q[..., 2] = np.maximum(Q[..., 2], .010); o.append(straws(st, g, Q, side, .0052 * T3(st, (1, 1.7, 3)), (sunny * (1 - grey(p)) + crust * grey(p)) * g.uniform(.72, 1.10, (m, 1))))
    m = T3(st, (420, 110, 0)); b = g.uniform(0, 6.28, m); d = .98 + .62 * g.random(m) ** 1.7
    if m: o.append(strewn(st, g, np.c_[cos(b) * d, sin(b) * d], (.16, .46), .0052, (.004, .05), st.pick(1.05, .9, 1)))
    n = T3(st, (22, 14, 9)); b = np.arange(n) * 2 * pi / n + g.normal(0, .1, n); d = 1.05 + .30 * g.random(n); p = np.c_[cos(b) * d, sin(b) * d, np.linspace(.006, .022, n)]
    for j in (0, 1): o.append(flat(st, g, 'strawmat%d' % (j + 1), p[j::2], g.uniform(.55, .85, len(p[j::2])), (sunny * .80)[None] * g.uniform(.8, 1.1, (len(p[j::2]), 1))))
    w = wire(A3([(0, 0, 2.2), (.02, .01, 2.62), (.035, .02, 2.98)]) + A3([[.05 * 2.3 * cos(.6), .05 * 2.3 * sin(.6), 0]]), np.array([.034, .032, .029]), T3(st, (9, 6, 4)), 'bamboo').tint((.80, .74, .62) if not H else (.5, .48, .42)); o.append(w)
    p = join([q for q in o if len(q.v)]); p.v[:, 2] = np.maximum(p.v[:, 2], -.03); return p.map(lambda v: v + np.c_[.10 * (np.clip(v[:, 2], 0, 3) / 2.4) ** 1.6, np.zeros((len(v), 2))]) if H else p
def sheaf0(st, g, k=1.):
    """a sheaf that lies on the stubble, foot at x = 0, heads towards +x, flattened by its own weight; about .88 m long"""
    n = int(L3(st, 210, 64, 20) * k); a, q = g.uniform(0, 6.28, n), np.sqrt(g.random(n)); H = g.uniform(.72, .96, n); t = np.linspace(0, 1, L3(st, 5, 4, 3)); R = np.interp(t, [0, .30, .42, .75, 1], [.105, .066, .060, .12, .19]); Y = np.cos(a)[:, None] * R * q[:, None]; Z = np.maximum((np.sin(a)[:, None] * q[:, None] * .52 + .50) * R * np.interp(t, [0, .4, 1], [.9, 1.2, .72]), .006) + .012; P = np.stack([t[None] * H[:, None] + g.normal(0, .02, (n, 1)), Y + g.normal(0, .02, (n, 1)) * t[None] ** 2, Z], -1); c = STRAW(st) * A3([.86, .90, .92]) * g.uniform(.55, 1.05, (n, 1)); o = [ribbons('strapdry', P, nz(np.stack([0 * a, np.cos(a), np.sin(a)], 1) + g.normal(0, .4, (n, 3))), .0052 * L3(st, 1, 2.1, 4.2) * np.interp(t, [0, .8, 1], [1, .8, .35])[None], c)]
    for i in range(int(L3(st, 44, 18, 6) * k)): e = P[i, -1]; L = g.uniform(.12, .20); s = np.linspace(-.5, 1, 8); b = np.stack([e[0] + s * L * .8, e[1] + s * L * .3 * g.normal(), np.maximum(e[2] + np.interp(s, [-.5, 0, .5, 1], [-.01, .012, -.02, -L * .5]), .012)], 1); o.append(panicle(st, g, b, .036 * L3(st, 1, 1.25, 1.7), .0).tint(A3(st.pick((1.35, 1.15, 1.14), (.80, .77, .78), 1)) * g.uniform(.72, 1.05)))
    if st.lod < 2: b = np.linspace(0, 2 * pi, st.n(16, 7) + 1); o += [cellube(np.stack([.36 + dx + .006 * np.sin(b * 2), np.cos(b) * .072, .062 + np.sin(b) * .052], 1), .0070, st.n(5, 3), 'strapdry', 1, (.55, .52, .46)) for dx in (0, .014)]
    return join(o)
@asset('RiceSheafRow', GR, 'แถวฟ่อนข้าวบนตอซัง 4 เมตร')
def sheafrow(st):
    """how cut rice dries: a loose line of sheaves on the stubble, 4 m along y, each turned a little, all heads to +x, some half on top of the next; pivot in the middle on the ground (the stubble top is at 18 cm: put it at z + .12 there)"""
    g = rng(379); o = []; y = -1.9; i = 0; kinds = [sheaf0(st, rng(380 + j)) for j in range(3)]
    while y < 1.95: s = kinds[i % 3].sc(g.uniform(.9, 1.08), (-1) ** (i // 3) * g.uniform(.9, 1.1), g.uniform(.9, 1.1)); s = s if (-1) ** (i // 3) > 0 else s.flip(); o.append(s.rot('y', g.uniform(-5, 3) - (4 if i % 4 == 2 else 0)).rot('z', g.normal(0, 13)).mv(-.45 + g.normal(0, .07), y, .0 + (.075 if i % 4 == 2 else 0)).tint(g.uniform(.90, 1.08))); y += g.uniform(.20, .46); i += 1
    o.append(lying(st, g, L3(st, 150, 40, 8), (-.7, .75, -1.95, 1.95))); return join(o)
# ------------------------------------------------------------------ ripe rice in one straw hue at every distance
def ripe2(st, q, H, foot=None, top=None, z0=.10, z1=.50):
    """straw tint of hue 40, saturation 45 per cent at the head, a cool grey-green straw at the foot (the leaf sheet itself is orange: blue has to come up, not go down)"""
    z = q.v[:, 2] / H + .10 * vnoise(q.v, 3.1, 5, 2); a, b = st.pick((.50, .72, 2.0), (.46, .54, .80), 1), st.pick((1.04, 1.10, 1.78), (.86, .83, .92), 1); q.c = np.clip(q.c * lerp(a, b, sstep(z0, z1, z)), 0, 2.6); return q
def _restraw(f):
    def g(st):
        old = BN.ripe; BN.ripe = ripe2
        try: return f(st)
        finally: BN.ripe = old
    g.__doc__ = f.__doc__; return g
def ripeN(st):
    """1 x 1 m of jasmine rice a week before the harvest, photographs from November: low (62 cm) and full, warm golden yellow. 5 x 5 clumps; golden stalks and leaves, about a third of the leaves still yellow-green, those stand up
    straight over the rest; every stalk ends in a heavy head of 24 cm that bends right over and hangs with its tip down, all more or less to one side"""
    g = rng(367); m = 5; X, Y = np.meshgrid(np.arange(m), np.arange(m)); c = (np.stack([X, Y], -1).reshape(-1, 2) + .5) / m - .5 + g.normal(0, .016, (m * m, 2)); H = .62; o = []; N = len(c); q = int(L3(st, 26, 10, 3)); n = N * q; f = np.repeat(c, q, 0); hh = np.repeat(g.uniform(.90, 1.08, N), q)
    a = g.uniform(0, 6.28, n); r = g.uniform(0, .036, n); p = np.c_[f + np.stack([np.cos(a) * r, np.sin(a) * r], 1), np.full(n, -.02)]; gr = np.arange(n) % 10 < 3; h = H * hh * np.where(gr, g.uniform(.78, L3(st, 1.20, 1.12, .98), n), g.uniform(.50, 1.0, n)); k = L3(st, 4, 3, 3); u = np.linspace(0, 1, k); l = np.abs(g.normal(0, .18, n)).clip(0, .4); az = a + g.normal(0, .5, n); D = np.stack([np.cos(az), np.sin(az), 0 * az], 1); cu = np.where(gr, .20, .46) * g.uniform(.3, 1.3, n)
    P = p[:, None] + ((D * np.sin(l)[:, None] + UP * np.cos(l)[:, None])[:, None] * u[None, :, None] + D[:, None] * (cu[:, None] * u ** 2)[..., None] - UP * (cu[:, None] * .60 * u ** 2.4)[..., None]) * h[:, None, None]; S = np.cross(D, UP) + D * g.normal(0, .5, (n, 1)); W = .0112 * L3(st, 1, 1.9, 3.7) * g.uniform(.7, 1.25, (n, 1)) * np.interp(u, [0, .3, .7, 1], [.7, 1, .78, .08])
    for w, cell, lo, hi in ((gr, 'strap', L3(st, (1.55, 1.10, 1.0), (1.50, 1.05, 1.0), (1.35, .90, .85)), L3(st, (2.85, 1.72, 1.35), (2.70, 1.60, 1.25), (2.40, 1.38, 1.05))), (~gr, 'strapdry', (.95, 1.10, .95), (1.72, 1.72, 1.62))):
        b = ribbons(cell, P[w], S[w], W[w], g.uniform(.80, 1.10, (w.sum(), 1)) * np.ones(3)); z = sstep(.02, .62, b.v[:, 2] / H + .08 * vnoise(b.v, 3.1, 5, 2)); b.c = b.c * lerp(A3(lo) * L3(st, .55, .62, .80), A3(hi), z); o.append(b)
    k = int(N * L3(st, 9, 5, 1.8)); i = np.arange(k) % N; a = np.where(g.random(k) < .72, g.normal(.6, .55, k), g.uniform(0, 6.28, k)); L = H * g.uniform(1.10, 1.34, k)
    for j in range(k):
        b = arcpath(np.r_[c[i[j]] + [math.cos(a[j]) * .022, math.sin(a[j]) * .022], 0.], a[j], 1.46, 2.75 * g.uniform(.86, 1.10), L[j], 11, 3.3)
        if st.lod < 2 and j % L3(st, 1, 2, 1) == 0: s = ribbons('strapdry', b[None, [0, 4, 7, 10]], np.array([[-math.sin(a[j]), math.cos(a[j]), 0]]), .0046, np.ones((1, 3)) * g.uniform(.9, 1.1)); z = sstep(.02, .62, s.v[:, 2] / H); s.c = s.c * lerp(A3((.60, .74, .50)), A3((1.72, 1.74, 1.55)), z); o.append(s)
        o.append(panicle(st, g, b, .037 * L3(st, 1, 1.3, 1.9), .62).tint(A3((1.66, 1.36, .84)) * g.uniform(.82, 1.08)))
    return join(o)
def riceH(st):
    """1 x 1 m of a field that nobody has cut for years: the old straw is grey-brown, most of it has snapped at knee height and lies over the next clump, all more or less with the wind; some clumps are rotten stumps, and rank green grass
    comes up between them"""
    g = rng(369); m = 5; X, Y = np.meshgrid(np.arange(m), np.arange(m)); c = (np.stack([X, Y], -1).reshape(-1, 2) + .5) / m - .5 + g.normal(0, .022, (m * m, 2)); N = len(c); o = []; kind = np.array([(0, 0, 1, 0, 2, 0, 3, 0, 1, 0)[i] for i in (np.arange(N) * 7) % 10]); wind = .7       # 0 broken straw, 1 rotten stump, 2 still upright, 3 green grass
    q = int(L3(st, 34, 14, 4)); n = N * q; f = np.repeat(np.arange(N), q); kd = kind[f]; a = g.uniform(0, 6.28, n); r = g.uniform(0, .045, n); p = np.c_[c[f] + np.stack([np.cos(a) * r, np.sin(a) * r], 1), np.full(n, -.02)]; keep = np.where(kd == 1, g.random(n) < .5, np.where(kd == 3, g.random(n) < .35, True)); p, a, kd = p[keep], a[keep], kd[keep]; n = len(p)
    hb = np.where(kd == 1, g.uniform(.05, .16, n), np.where(kd == 2, g.uniform(.34, .62, n), g.uniform(.10, .40, n))); az = np.where(g.random(n) < .72, g.normal(wind, .55, n), a); le = np.abs(g.normal(.12, .16, n)); L = np.where(kd == 1, g.uniform(.02, .10, n), np.where(kd == 2, g.uniform(.10, .26, n), g.uniform(.25, .58, n))); D = np.stack([np.cos(az), np.sin(az), 0 * az], 1); top = p + D * (hb * np.sin(le))[:, None] + UP * (hb * np.cos(le))[:, None]
    dn = np.where(kd == 2, g.uniform(-.2, .7, n), g.uniform(.15, 1.25, n)); D2 = nz(D + np.cross(D, UP) * g.normal(0, .4, (n, 1))); k = L3(st, 6, 5, 4); u = np.linspace(0, 1, k); j = .42; x = np.where(u < j, u / j, 1.); y = np.clip((u - j) / (1 - j), 0, 1); P = p[:, None] + (top - p)[:, None] * x[None, :, None] + (D2 * np.cos(dn)[:, None] - UP * np.sin(dn)[:, None])[:, None] * (y[None] * L[:, None])[..., None] - UP * (.10 * L[:, None] * y[None] ** 2)[..., None]; P[..., 2] = np.maximum(P[..., 2], .010 + .055 * g.random((n, 1)) * (u > 0)); P[:, 0, 2] = -.02
    S = np.cross(D, UP) + D * g.normal(0, .5, (n, 1)); W = .0062 * L3(st, 1, 1.9, 3.8) * g.uniform(.6, 1.25, (n, 1)) * np.interp(u, [0, .3, .7, 1], [.9, 1, .8, .25]); t = g.random(n); col = lerp(A3((.62, .50, .36)), A3((1.12, .93, .66)), t) * np.where(g.random((n, 1)) < .22, .55, 1.) * g.uniform(.80, 1.10, (n, 1)); b = ribbons('strapdry', P, S, W, col); z = sstep(-.02, .20, b.v[:, 2]); b.c = b.c * (.48 + .52 * z)[:, None]; o.append(b)
    w = np.flatnonzero((kd != 1) & (L > .22))[::L3(st, 5, 7, 7)]                # a few empty heads still hang on
    for i in w: e = np.stack([np.interp(np.linspace(0, 1, 11), u, P[i, :, d]) for d in range(3)], 1); o.append(panicle(st, g, e, .026 * L3(st, 1, 1.3, 1.9), .70).tint(A3((.74, .60, .44)) * g.uniform(.6, 1.0)))
    m_ = L3(st, 110, 40, 7); e = g.uniform(-.5, .5, (m_, 2)); b_ = g.normal(wind, .9, m_); l = g.uniform(.12, .42, m_)[:, None]; d = np.stack([np.cos(b_), np.sin(b_), 0 * b_], 1); h = .012 + .05 * g.random((m_, 1)) ** 2; q0 = np.c_[e, h]; Q = np.stack([q0 - d * l / 2, q0 + UP * .012, q0 + d * l / 2 - UP * h * .4], 1); o.append(ribbons('strapdry', Q, np.cross(d, UP), np.full((m_, 3), .0060 * L3(st, 1, 1.9, 3.8)), lerp(A3((.40, .33, .25)), A3((.86, .72, .52)), g.random(m_))))       # what fell first lies on the mud
    G_ = c[kind == 3]; k_ = int(L3(st, 95, 34, 9)); f = np.repeat(np.arange(len(G_)), k_); n = len(f); a = g.uniform(0, 6.28, n); r = .085 * np.sqrt(g.random(n)); p = np.c_[G_[f] + np.stack([np.cos(a) * r, np.sin(a) * r], 1), np.full(n, -.02)]; o.append(grassblades(st, g, p, g.uniform(.18, .56, n), .0070 * L3(st, 1, 1.9, 3.6), .30, .75, L3(st, 5, 4, 3), .10, None, a + g.normal(0, .5, n)).tint(A3((.62, .72, .50)))); return join(o)
def rice3(st): return ripeN(st) if st.k == 'N' else riceH(st) if st.k == 'H' else _restraw(BN.rice)(st)
asset('RicePatch', GR, 'ข้าวในนา 1x1 เมตร')(rice3)
asset('RiceSheaf', GR, 'ฟ่อนข้าว')(_restraw(BN.sheaf))
# ------------------------------------------------------------------ water plants
from .t_nature import CELL
def polarpad(st, g, r, torn=0., rim=.05, wave=1., cup=0., k=None):
    """lotus leaf as a round net with its true outline: the slit at the back, a lifted wavy rim, and, if torn, pieces that are missing. Centre at the origin, faces +z"""
    n, m = k or L3(st, (22, 3), (11, 2), (8, 1)); sh, x0, y0, w, h = CELL['pad']; y0 = 1 - y0 - h; a = -pi / 2 + .07 + (2 * pi - .14) * np.arange(n + 1) / n; R = np.linspace(0, 1, m + 1)[1:]; e = 1 + .035 * np.sin(a * 3 + g.uniform(0, 6)) + .02 * np.sin(a * 7 + g.uniform(0, 6)); lim = np.ones(n + 1)
    if torn and st.lod < 2:
        for _ in range(1 + int(g.integers(0, 3))): c, wd, d = g.uniform(-1, 4), g.uniform(.10, .42), g.uniform(.25, .75) * torn; lim = np.minimum(lim, 1 - d * np.clip(1 - np.abs(np.angle(np.exp(1j * (a - c)))) / wd, 0, 1) ** .6)
    ph, mw = g.uniform(0, 6), int(g.integers(2, 5)); q = R[:, None] * lim[None] * e[None]; Z = r * (cup * q ** 2 + rim * q ** 6 * (1 + .8 * wave * np.sin(a * mw + ph)[None]) + .016 * wave * q * np.sin(a * 5 + ph)[None]); P = np.stack([r * q * np.cos(a)[None], r * q * np.sin(a)[None], Z], -1); uv = np.stack([x0 + w * (.5 + .455 * q * np.cos(a)[None]), y0 + h * (.5 + .455 * q * np.sin(a)[None])], -1); V = np.concatenate([[[0, 0, 0]], P.reshape(-1, 3)]); U = np.concatenate([[[x0 + w * .5, y0 + h * .5]], uv.reshape(-1, 2)]); i = np.arange(n); F = [np.stack([0 * i, 1 + i, 2 + i, 0 * i - 1], 1)]
    for j in range(m - 1): b, c = 1 + j * (n + 1), 1 + (j + 1) * (n + 1); F.append(np.stack([b + i, c + i, c + i + 1, b + i + 1], 1))
    F = np.concatenate(F); return Part(V, F, U[np.where(F < 0, 0, F)], mid(sh))
def shield(st, g, r, cup=0., wave=1., rim=.03, k=None, eye=1.):
    """leaf of the sacred lotus, photographs of Nelumbo nucifera: a full round shield without any slit, the stalk in the very centre, veins run out from there; a shallow funnel at the stalk, a rim with a few slow waves. cup > 0 bowl, < 0 the
    edge hangs. Centre at the origin, faces +z"""
    n, m = k or L3(st, (24, 3), (12, 2), (9, 1)); sh, x0, y0, w, h = CELL['pad']; y0 = 1 - y0 - h; a = 2 * pi * np.arange(n + 1) / n; b = -pi / 2 + .09 + (2 * pi - .18) * np.arange(n + 1) / n      # the picture has the slit of a water lily: the leaf steps over it
    R = np.linspace(0, 1, m + 1)[1:] if m < 4 else np.r_[.13, np.linspace(0, 1, m)[1:]]; p1, p2, p3 = g.uniform(0, 6.28, 3); mw = int(g.integers(3, 6)); e = 1 + .022 * np.sin(a * 2 + p1) + .016 * np.sin(a * 5 + p2) + .010 * np.sin(a * 9 + p3); q = R[:, None] * np.ones(n + 1); Z = r * (cup * q ** 1.8 + rim * wave * q ** 4 * np.sin(a * mw + p2) + .012 * wave * q ** 2 * np.sin(a * 11 + p1) - .035 * np.exp(-q / .16)); Z = Z + r * .035; P = np.stack([r * q * e * np.cos(a - pi / 2), r * q * e * np.sin(a - pi / 2), Z], -1); uv = np.stack([x0 + w * (.5 + .455 * q * np.cos(b)), y0 + h * (.5 + .455 * q * np.sin(b))], -1)
    V = np.concatenate([[[0, 0, 0]], P.reshape(-1, 3)]); U = np.concatenate([[[x0 + w * .5, y0 + h * .5]], uv.reshape(-1, 2)]); i = np.arange(n); F = [np.stack([0 * i, 1 + i, 2 + i, 0 * i - 1], 1)]
    for j in range(m - 1): b_, c = 1 + j * (n + 1), 1 + (j + 1) * (n + 1); F.append(np.stack([b_ + i, c + i, c + i + 1, b_ + i + 1], 1))
    F = np.concatenate(F); C = np.ones((len(V), 3)); C[0] = 1 + .55 * eye * (m >= 4); return Part(V, F, U[np.where(F < 0, 0, F)], mid(sh), C)
def flatpad(st, g, r, torn, old, k):
    """a leaf that lies on the water: whole and round in N, torn in H"""
    if st.k == 'N': return shield(st, g, r, .02 if not old else .05, 1. if not old else 1.6, .018, k, 0.)
    return polarpad(st, g, r, torn, .05 if not old else .09, st.pick(1, 2.4, 1), k=k)
PADC = ((.92, .80, 1.00), (.78, .74, .92), (1.06, .88, .86), (1.00, .82, 1.20))
def padtint(st, g, old): return (A3((2.15, 1.05, .62)) if g.random() < .6 else A3((1.75, .72, .50))) * g.uniform(.72, 1.) if old and st.k == 'N' else lerp(A3((.62, .56, .60)), A3((.86, .62, .52)), g.random()) * g.uniform(.5, .95) if st.k == 'H' else A3(PADC[int(g.integers(4))]) * g.uniform(.76, 1.12)
def scatter(rs, inside, keep=1.0, tries=70, gap=.015):
    """discs that do not overlap, large ones first; inside(r) -> centre or None"""
    pts = np.zeros((0, 3))
    for r in rs:
        for _ in range(tries):
            c = inside(r)
            if c is None: continue
            if not len(pts) or (np.hypot(*(pts[:, :2] - c).T) > (r + pts[:, 2]) * keep + gap).all(): pts = np.r_[pts, [[*c, r]]]; break
    return pts
def standing(st, g, x, y, h, r, kind):
    """a leaf on its stalk above the water: 0 open shield, a shallow bowl or with a hanging edge, 1 small young leaf, still a deep bowl, 2 dry and hanging"""
    b = np.r_[x, y, -.12]; e = np.r_[x + g.normal(0, .05), y + g.normal(0, .05), h]; P = hermite(b, UP * .3, e, UP * .3, 7)[::L3(st, 1, 2, 3)]; stalk = A3(st.pick((.26, .36, .15), (.20, .18, .10), 1)); o = [ptube(P, .0062, st.n(6, 3), 'plastic', stalk * g.uniform(.8, 1.2))]; N_ = st.k == 'N'; r = min(r, .13) if N_ and kind == 1 else r; q = shield(st, g, r, .42 if kind == 1 else (-1 if g.random() < .30 else 1) * g.uniform(.05, .20), g.uniform(.8, 1.5), .045, L3(st, (26, 4), (13, 2), (10, 1))) if N_ else polarpad(st, g, r, .8 if g.random() < .22 else 0, .10, 1.6, {0: g.uniform(.10, .30), 1: .95, 2: -.70}[kind]); c = A3((.95, 1.05, .56)) if kind == 1 else A3((.80, .56, .46)) if kind == 2 else lerp(A3((.76, .70, .95)), A3((1.02, .90, .82)), g.random()); tl = 12 if kind != 1 else 24; tl = 11 if N_ else tl; q = q + q.flip().mv(0, 0, -.003).tint((.95, 1.02, .95)) if st.lod == 0 and not N_ else q; o.append(q.rot('z', g.uniform(0, 360)).rot('x', g.normal(0, tl)).rot('y', g.normal(0, tl)).mv(*P[-1]).tint(c * g.uniform(.82, 1.1) * st.pick(1, .8, 1))); return o
def bloomon(st, g, x, y, h, op, k=.95): P = hermite(np.r_[x, y, -.12], UP * .2, np.r_[x + .03, y, h], UP * .2, 6); return [ptube(P, .0062, st.n(6, 3), 'plastic', A3(st.pick((.26, .36, .15), (.20, .18, .10), 1))), lotusbloom(st, g, k, op).rot('x', st.pick(8, 70, 1)).mv(*P[-1])]
def budon(st, g, x, y, h, seed=False):
    """a closed bud, or the seed head that is left after the bloom"""
    P = hermite(np.r_[x, y, -.12], UP * .2, np.r_[x + g.normal(0, .04), y, h], UP * .2, 6); o = [ptube(P, .0056, st.n(6, 3), 'plastic', A3(st.pick((.28, .38, .16), (.20, .18, .10), 1)))]
    if seed: q = turn(st, [(.006, 0), (.012, .010), (.030, .040), (.033, .046), (.028, .049), (.001, .046)], 14, 'plastic', 0).tint(st.pick((.46, .56, .24), (.24, .19, .12), 1)).rot('x', 24)
    else: q = turn(st, [(.008, 0), (.021, .014), (.027, .032), (.020, .062), (.009, .086), (.001, .098)], 12, 'limewash', 0); z = np.clip(q.v[:, 2] / .098, 0, 1); q = q.cp(c=np.stack([np.interp(z, [0, .15, .5, 1], c) for c in ((.22, .75, .82, .66), (.36, .55, .32, .12), (.08, .55, .52, .30))], 1) * st.pick(1, .35, 1))
    return o + [q.rot('z', g.uniform(0, 360)).mv(*P[-1])]
@asset('LotusPads', GR, 'ใบบัวลอยน้ำ')
def pads2(st):
    """lotus on open water, 3.3 m across: some forty full round leaves from 12 to 66 cm across lie flat on the water (z = 0) with strips of water between them; every sixth yellow or brown, in H many torn; six stand above it,
    two still young; two flowers, a bud, a seed head"""
    g = rng(409); o = []; n = st.pick(46, 30, 1); rs = np.sort(np.where(np.arange(n) % 3 == 0, g.uniform(.06, .12, n), g.uniform(.13, .33, n)))[::-1]
    def ins(r):
        a = g.uniform(0, 6.28); q = (1.64 * (1 + .16 * np.sin(2 * a + 1) + .10 * np.sin(3 * a + 4)) - r) * math.sqrt(g.random()); c = np.array([math.cos(a) * q, math.sin(a) * q * .92]); return c if vnoise(np.array([[*c, 0.]]), .9, 12, 1)[0] > -.28 else None
    for i, (x, y, r) in enumerate(scatter(rs, ins)): old = i % 6 == 4 or (st.k == 'H' and i % 3 > 0); o.append(flatpad(st, g, r, 1. if i % 5 == 2 or (st.k == 'H' and i % 2) else 0, old, k=L3(st, ((28, 2) if st.k == 'N' else (22, 3)) if r > .12 else (12, 2) if st.k == 'H' else (18, 2), (11, 2) if r > .16 else (8, 1), (8, 1) if r > .2 else (6, 1))).rot('z', g.uniform(0, 360)).mv(x, y, .007 + .003 * (i % 3)).tint(padtint(st, g, old)))
    for i in range(st.pick(6, 5, 1)): a = i * 2.39996 + .8 + g.normal(0, .25); q = (.45, 1.25, .95, 1.35, .75, 1.15)[i]; o += standing(st, g, math.cos(a) * q, math.sin(a) * q, (.34, .20, .46, .13, .26, .38)[i] * st.pick(1, .75, 1), (.23, .13, .28, .11, .24, .19)[i], 2 if st.k == 'H' else int(i in (1, 3)))
    for x, y, h, op in ((.62, -.50, .46, 1.), (-.78, .34, .33, .68))[:st.pick(2, 1, 1)]: o += bloomon(st, g, x, y, h, op)
    o += budon(st, g, .34, .90, .40) + budon(st, g, -.30, -.92, .30, True) if st.lod < 2 else []; return join(o)
@asset('LotusBelt', GR, 'แนวกอบัวริมน้ำ 8 เมตร')
def lotusbelt(st):
    """a stretch of lotus along a shore, 8 m along x and about 3 m deep, water at z = 0, bank at the +y side: ragged outline with bays and single leaves outside, crowded near the bank where big leaves stand 30 to 80 cm above the
    water, thinner and flat towards the open water; leaves from 10 to 70 cm, yellow, brown and torn ones among them; five flowers, buds, seed heads. Belts may overlap by a metre"""
    g = rng(411); o = []; H = st.k == 'H'; f = lambda x, s: vnoise(np.c_[np.atleast_1d(x), 0 * np.atleast_1d(x) + s, 0 * np.atleast_1d(x)], .55, 21, 3); lo = lambda x: float((-1.05 + 1.35 * f(x, 3.3) - .55 * np.exp(-((x - 1.4) / .8) ** 2) + 2.0 * max(abs(x) - 3.0, 0) ** 1.3)[0]); hi = lambda x: float((1.45 + .55 * f(x, 8.1) - .7 * max(abs(x) - 3.2, 0))[0])
    n = st.pick(190, 120, 1); rs = np.sort(np.where(np.arange(n) % 3 == 0, g.uniform(.05, .11, n), g.uniform(.12, .35, n)))[::-1]
    def ins(r):
        x = g.uniform(-4.1, 4.1); a, b = lo(x) + r, hi(x) - r
        if b < a: return None
        y = a + (b - a) * g.random() ** .75 - (.5 * g.random() if g.random() < .06 else 0); return np.array([x, y]) if vnoise(np.array([[x, y, 0.]]), .8, 17, 2)[0] > -.30 else None
    for i, (x, y, r) in enumerate(scatter(rs, ins, .96, 40, .01)): old = i % 7 == 3 or (H and i % 3 > 0); o.append(flatpad(st, g, r, 1. if i % 5 == 2 or (H and i % 2) else 0, old, k=L3(st, ((28, 2) if st.k == 'N' else (20, 3)) if r > .16 else (12, 2) if st.k == 'H' else (18, 2), (10, 2) if r > .2 else (7, 1), (7, 1) if r > .2 else (5, 1))).rot('z', g.uniform(0, 360)).mv(x, y, .006 + .003 * (i % 4)).tint(padtint(st, g, old)))
    m = st.pick(34, 26, 1); x = np.linspace(-3.5, 3.5, m) + g.normal(0, .16, m)
    for i in range(m): b, a = hi(x[i]), lo(x[i]); y = b - (b - a) * (.08 + .55 * g.random() ** 1.4); t = (y - a) / max(b - a, .1); o += standing(st, g, x[i], y, (.16 + .55 * t * g.uniform(.6, 1.15)) * st.pick(1, .7, 1), g.uniform(.13, .31), 2 if H and i % 4 else int(i % 7 == 2))
    for i, q in enumerate((-3.0, -1.7, -.2, 1.5, 2.8)[:st.pick(5, 1, 1)]): y = hi(q) - g.uniform(.4, 1.2); o += bloomon(st, g, q, y, g.uniform(.5, .82), (1., .7, .9, .6, 1.)[i], 1.) if st.lod < 2 or i % 2 == 0 else []
    if st.lod < 2: o += sum([budon(st, g, q, hi(q) - g.uniform(.3, 1.2), g.uniform(.35, .75), i % 2 == 1) for i, q in enumerate((-2.5, -1.0, .6, 1.1, 2.2, 3.2))], [])
    return join(o)
def hyplants(st, g, c, q, tall, dead, K, s, o, stalks=True, rs=None):
    """water hyacinth: rosettes at c (n, 2), leaves 10 to 14 cm wide that stand up on swollen stalks and look inwards; tall (n) height of the plant, dead (n) 0..1"""
    n = len(c); H_ = st.k == 'H'; k = np.repeat(np.arange(n), K); m = len(k); b = np.tile(np.arange(K) * 2 * pi / K, n) + np.repeat(g.uniform(0, 6.28, n), K) + g.normal(0, .3, m); D = np.stack([np.cos(b), np.sin(b), b * 0], 1); y = np.tile((np.arange(K) * .618) % 1, n); el = np.clip(1.28 - .75 * y + g.normal(0, .14, m), .18, 1.45) * (1 - .75 * dead[k]); L = np.minimum(tall[k] * g.uniform(.55, 1.05, m) / np.maximum(np.sin(el), .45), tall[k] * 1.5); dr = nz(D * np.cos(el)[:, None] + UP * np.sin(el)[:, None]); F = np.c_[c[k], np.full(m, -.012)] + D * .018; P = F + dr * L[:, None]
    e2 = el * (1 - .75 * dead[k]) + g.normal(0, .20, m) - .12; d2 = nz(D * np.cos(e2)[:, None] + UP * np.sin(e2)[:, None]); nr = nz(-D * np.sin(e2)[:, None] + UP * np.cos(e2)[:, None] + g.normal(0, .22, (m, 3))); S = s * g.uniform(.74, 1.12, m) * (1 - .22 * dead[k]); P[:, 2] = np.maximum(P[:, 2], .012); old = g.random(m) < dead[k] * (.95 if H_ else .8) + (.10 if H_ else .06)
    gr, br = A3(st.pick((.92, 1.02, .80), (.66, .76, .54), 1)), A3(st.pick((1.10, .90, .60), (.74, .57, .42), 1)); mx = np.clip(dead[k] * (1.15 if H_ else .6) + g.normal(0, .12, m), 0, 1)[:, None]; t = (gr + (br - gr) * mx) * g.uniform(.70, 1.14, (m, 1)) * (.60 + .40 * np.clip(P[:, 2] / .20, 0, 1))[:, None]; rs = rs or L3(st, (3, 3), (2, 3), (2, 2))
    for nm, w, cu in (('hyL1', ~old, .24), ('hyL2', old, .36)):
        if w.any(): o.append(place(sheetleaf(nm, 1.02, 1.0, *rs, lambda A, B: cu * A ** 2 - .15 * B ** 2 + .05 * A * B + .03), P[w] - d2[w] * S[w, None] * .08, d2[w], nr[w], S[w], t[w]))
    if stalks:
        for j in np.flatnonzero((q[k] > .72) | (g.random(m) < .08))[:: L3(st, 1, 3, 1)]: o.append(ptube(np.stack([F[j], F[j] * .55 + P[j] * .45 + D[j] * .008, P[j]]), np.array([.008, .0145, .0035]), 3, 'banstem', t[j] * st.pick((.80, .95, .55), (.72, .66, .55), 1)))
def spikes(st, g, pts, o):
    """lilac flower spikes; pts (x, y, height)"""
    fl = sheetleaf('hyF1', 1., 1., 3, 3, lambda a, b: .30 * np.hypot(a, b * 2 - 1) ** 1.5 - .05).mv(0, -.46, 0); fp, fd, fs = [], [], []
    for x, y, h in pts: f0 = np.r_[x, y, 0.]; tip = f0 + [g.normal(0, .02), g.normal(0, .02), h]; o.append(ptube(np.array([f0, (f0 + tip) / 2 + [.004, 0, 0], tip]), .0045, 4, 'banstem', (.62, .78, .46))); m = L3(st, 9, 5, 3); u = np.arange(m) / m; b = np.arange(m) * 2.39996; ou = np.stack([np.cos(b), np.sin(b), .25 + .9 * u ** 2], 1); fp.append(tip + UP * .02 - UP * (.12 * (1 - u))[:, None] + ou * (.022 * (1.1 - .5 * u))[:, None]); fd.append(nz(ou)); fs.append(.058 * L3(st, 1, 1.4, 1.8) * (1.06 - .22 * u))
    if fp: fp, fd, fs = np.concatenate(fp), np.concatenate(fd), np.concatenate(fs); o.append(place(fl, fp, ortho(UP + g.normal(0, .16, fd.shape), fd), fd, fs, A3(st.pick((1.40, 1.35, 1.85), (.9, .85, .95), 1)) * g.uniform(.86, 1.06, (len(fs), 1))))
@asset('WaterHyacinth', GR, 'ผักตบชวา')
def hyacinth2(st):
    """a drifting clump, 1.4 m across, water level z = 0: some twenty rosettes, leaves 9 to 13 cm wide and as long, upright on swollen stalks, 12 to 26 cm high, lower at the rim; three lilac spikes; frayed roots below"""
    g = rng(419); o = []; n = L3(st, 26, 16, 9) - st.pick(0, 5, 0) // (st.lod + 1); a = np.arange(n) * 2.39996; r = .62 * np.sqrt((np.arange(n) + .4) / n) * (1 + .22 * np.sin(2 * a + 1) + .12 * np.sin(3 * a)); c = np.stack([np.cos(a) * r, np.sin(a) * r * .86], 1) + g.normal(0, .02, (n, 2)); q = r / .74; dead = np.clip(g.normal(st.pick(.08, .7, 0), .18, n), 0, 1); hyplants(st, g, c, q * 0 + 1, (.21 - .10 * q) * g.uniform(.8, 1.15, n) * (1 - .4 * dead), dead, L3(st, 7, 6, 5), L3(st, .118, .135, .175), o, True, L3(st, (4, 4), (2, 3), (2, 2)))
    spikes(st, g, [(*c[i], h) for i, h in ((1, .31), (6, .27), (8, .29))[:st.pick(3, 1, 1)]], o)
    m = L3(st, 34, 14, 0); b = g.uniform(0, 6.28, m); e = .6 * np.sqrt(g.random(m)); o.append(cards(st, 'rootlets', np.stack([np.cos(b) * e, np.sin(b) * e, b * 0 - .15], 1), UP + g.normal(0, .2, (m, 3)), np.stack([np.cos(b), np.sin(b), b * 0], 1), .14, np.full(3, .5), g, res=(2, 2))); return join(o)
@asset('HyacinthRaft', GR, 'แพผักตบชวา ยาว 5 เมตร')
def raft2(st):
    """raft of water hyacinth as it drifts on the Ping, about 5.4 x 3.4 m, water level z = 0: ragged outline with tongues, bays and an open hole, small pieces that have come loose; leaves 10 to 15 cm, upright, highest in the middle; a
    dark mat of roots below them, a few lilac spikes. H: the middle has rotted to a brown mat, only patches still stand"""
    g = rng(423); H_ = st.k == 'H'; o = []; ang = np.linspace(-pi, pi, 721); e = np.stack([np.cos(ang), np.sin(ang), 0 * ang], 1); near_ = lambda c, w: np.exp(-(np.angle(np.exp(1j * (ang - c))) / w) ** 2); rr = 1 / np.sqrt((np.cos(ang) / 2.25) ** 2 + (np.sin(ang) / 1.22) ** 2) * (1 + .15 * np.sin(2 * ang + .6) + .12 * np.sin(3 * ang + 2.1) + .55 * vnoise(e, 1.7, 5, 2) + .26 * vnoise(e, 5.5, 6, 2) - .42 * near_(4.2, .22) - .34 * near_(.95, .15)); rim = lambda a: np.interp(np.angle(np.exp(1j * a)), ang, rr); hole = lambda c: np.hypot((c[:, 0] - .85) / .55, (c[:, 1] + .25) / .30) + .35 * vnoise(np.c_[c, 0 * c[:, 0]], 2.2, 3, 2)
    d = L3(st, .172, .235, .33); X, Y = np.meshgrid(np.arange(-3.4, 3.4, d), np.arange(-2.4, 2.4, d * .87)); X = X + (np.arange(len(X)) % 2)[:, None] * d / 2; c = np.stack([X.ravel(), Y.ravel()], 1) + g.normal(0, d * .20, (X.size, 2)); isl = np.min([np.hypot((c[:, 0] - x) / a, (c[:, 1] - y) / b) for x, y, a, b in ((-2.75, 1.25, .34, .24), (2.95, -1.05, .28, .36), (.2, -1.95, .42, .20), (2.35, 1.5, .20, .20))], 0); q = np.minimum(np.hypot(*c.T) / rim(np.arctan2(c[:, 1], c[:, 0])), .55 + .45 * isl); ok = (q < 1) & (hole(c) > 1); c, q = c[ok], q[ok]; q = np.maximum(q, 1.45 - .45 * hole(c)); n = len(c); z = np.c_[c, 0 * c[:, 0]]
    dead = np.clip(.22 + 2.8 * vnoise(z + [0, 0, 3], .85, 11, 2) + .10 * g.normal(size=n), 0, 1) if H_ else np.clip(vnoise(z + [0, 0, 3], .85, 11, 2) * 1.3 - .10, 0, 1); tall = (.09 + .17 * np.clip(1 - q, 0, .5) / .5 + .07 * vnoise(z, 1.3, 8, 2)) * (1 - (.72 if H_ else .45) * dead) * g.uniform(.8, 1.15, n); hyplants(st, g, c, q, tall, dead, L3(st, 5, 4, 4), L3(st, .125, .152, .205), o, st.lod < 2, L3(st, (3, 2), (2, 3), (2, 2)))
    na, nr_ = L3(st, (84, 7), (44, 4), (20, 2)); A, R = np.meshgrid(np.arange(na + 1) * 2 * pi / na, np.linspace(.04, .96, nr_), indexing='ij'); q_ = rim(A.ravel()).reshape(A.shape) * R; V = np.stack([np.cos(A) * q_, np.sin(A) * q_, 0 * A], -1); hv = hole(V.reshape(-1, 3)[:, :2]).reshape(A.shape); V[..., 2] = .014 + .012 * vnoise(V.reshape(-1, 3), 3.4, 2, 2).reshape(A.shape) - .06 * sstep(.86, 1, R) - .07 * (hv < 1.05); p = grid(V, 'mudbank', V[..., :2]); p = p if normals(p)[:, 2].sum() > 0 else p.flip(); p.c = A3(st.pick((.44, .52, .30), (.46, .40, .34), 1)) * np.clip(1 + .5 * vnoise(p.v, 2.6, 5, 2), .5, 1.4)[:, None]; o.append(p)
    if st.lod < 2:
        m = L3(st, 90, 34, 0); a = g.uniform(0, 6.28, m); e_ = rim(a) * .97; o.append(cards(st, 'rootlets', np.stack([np.cos(a) * e_, np.sin(a) * e_, a * 0 - .17], 1), UP + g.normal(0, .15, (m, 3)), np.stack([np.cos(a), np.sin(a), a * 0], 1), .18 * L3(st, 1, 1.5, 1), np.full(3, st.pick(.5, .32, 1)), g, res=(2, 2)))
        live = np.flatnonzero((dead < .25) & (q < .95)); i = g.choice(live, min(len(live), st.pick(14, 3, 1)), replace=False); spikes(st, g, [(*c[j], tall[j] + g.uniform(.08, .16)) for j in i], o)
    return join(o)
# ------------------------------------------------------------------ dry leaves
@asset('LeafLitter', GR, 'ใบไม้ร่วง 2x2 เมตร')
def litter2(st):
    """dry leaves as the wind leaves them, no plate and no rim: thin single leaves of 7 to 16 cm in loose drifts, most of them a little curled so that the ground shows through everywhere, fewer and fewer outwards, a few dozen
    single ones up to 1.5 m away, some twigs"""
    g = rng(431); n = int(st.pick(300, 380, 1) * L3(st, 1, .42, .16)); D_ = A3([(-.28, .18, .62), (.42, -.12, .50), (-.05, -.55, .42), (.10, .60, .40)]); k = g.choice(4, n, p=(.36, .28, .18, .18)); P = D_[k, :2] + g.normal(0, 1, (n, 2)) * (D_[k, 2] * .52)[:, None]; a = g.uniform(0, 6.28, n); P = np.where((np.arange(n) % 11 == 0)[:, None], np.stack([np.cos(a), np.sin(a)], 1) * g.uniform(.9, 1.5, n)[:, None], P); rr = np.linalg.norm(P, axis=1); P = P * np.minimum(1, 1.5 / np.maximum(rr, 1e-6))[:, None]; cs = ['dead1', 'dead2', 'dead3', 'dead4']; ci = g.choice(4, n, p=st.pick((.40, .16, .18, .26), (.42, .22, .16, .20), 1)); z = A3([.115, .150, .115, .125])[ci] * g.uniform(.58, 1.15, n) * L3(st, 1, 1.25, 1.75); b = g.uniform(0, 6.28, n); d = np.stack([np.cos(b), np.sin(b), g.normal(0, .06, n)], 1); nr = nz(UP + g.normal(0, .13, (n, 3))); dens = np.exp(-(rr / .8) ** 2); c = np.ones(3) * g.uniform(.62, 1.12, (n, 1)) * (1 + g.normal(0, .07, (n, 3))) * st.pick(A3((1.06, 1.0, .94)), A3((.80, .74, .70)), 1); o = []
    pos = np.c_[P, .004 + .016 * g.random(n) * dens] - d * z[:, None] * .5; curl = g.random(n)
    for i, nm in enumerate(cs):
        for w, dp, ar in ((curl < .62, .06, .10), (curl >= .62, -.22, -.38)):
            j = (ci == i) & w
            if j.any(): o.append(cards(st, nm, pos[j], d[j], nr[j] * g.choice([-1., 1.], (j.sum(), 1)), z[j], c[j], g, dp, ar, tap=(1, 1, 1), res=L3(st, (3, 3), (2, 2), (2, 2)), dark=.95))
    for i in range(st.pick(6, 12, 1) if st.lod == 0 else 0): a = g.uniform(0, 6.28); e = np.r_[g.normal(0, .45, 2), .010]; L = g.uniform(.12, .38); q = e + np.array([math.cos(a), math.sin(a), 0]) * np.linspace(-.5, .5, 6)[:, None] * L + wander(g, 6, .02) * [1, 1, .1]; q[:, 2] = np.clip(q[:, 2], .005, .016); o.append(ptube(q, np.linspace(.0045, .0022, 6), 4, 'barkfig', np.full(3, .6)))
    q = join(o); v = q.v[:, 2]; q.v[:, 2] = np.minimum(np.where(v < .002, .002 + .25 * np.abs(v), v), .055); return q
