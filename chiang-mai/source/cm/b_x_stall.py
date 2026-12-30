"""market stalls as they stand in Kad Luang: old plastic sheets on bamboo and pipe in place of new folding tents; boiled chickens with wings and legs; real goods in the first rows of San Pa Khoi. Normal and horror"""
import numpy as np, math, copy
from .geo import *
from .assets import asset, REG
from .a_props import A3, RG, sin, cos, pi, bx, agree, wire, rod, ringt, turn, ball, slab, bamboo, lash, soft
from . import b_props2 as P2, b_street as BS, b_city as BC, b_city2 as B2
from .b_props import hc
L3 = lambda st, a, b, c: (a, b, c)[st.lod]
def patched(mod, name, new, f):
    """builder f with one helper of its module exchanged while it runs"""
    def g(st):
        old, sb = getattr(mod, name), P2.signboard; setattr(mod, name, new(old, st)); P2.signboard = (lambda *a, **k: sb(*a, **k).mv(0, -.11, -.02)) if name == 'tent' else sb          # the sign hangs clear of the strip that hangs over the bar
        try: return f(st)
        finally: setattr(mod, name, old); P2.signboard = sb
    g.__doc__ = f.__doc__; return g
# ------------------------------------------------------------------ the roof
def dirty(st, P, c, seed, side, mat='tarpplain', part=(0, 1, 1, 0)):
    """old sheet from the net P seen from both sides: brown water marks where it sags, dark runs, mould dots, paler worn folds"""
    H = st.k == 'H'; cc = hc(st, c); e = lambda D: np.r_[0, np.linalg.norm(np.diff(D, axis=0), axis=1).cumsum()]; a, b = e(P[:, P.shape[1] // 2]), e(P[P.shape[0] // 2]); a, b = a / a[-1], b / b[-1]
    q = P2.sheet2(P, mat, (1, 1, 1), up=side, uv=np.stack([2 * (part[0] + (part[1] - part[0]) * a)[:, None] + 0 * P[..., 0], 2 - 2 * (part[2] + (part[3] - part[2]) * b)[None] + 0 * P[..., 0]], -1), under=.72 if mat == 'tarpplain' else .88); v = q.v      # the picture is the whole sheet: hems, eyelets and fold lines lie where they belong; a roof has its muddy edge at the back
    if mat == 'tarpstripe': return q.tint(1 + .10 * vnoise(v * 1.2, 1., seed + 3, 2)[:, None] * A3([1, 1, 1]))
    n1 = vnoise(v * 1.5, 1., seed + 3, 3); n2 = vnoise(v * [5.5, 1.1, 1.1], 1., seed + 4, 2); n3 = vnoise(v * 15., 1., seed + 5, 2); n4 = vnoise(v * 4.2, 1., seed + 6, 3); d = st.pick(.42, 1, 1) * np.clip(st.pick(.36, .56, 0) + .95 * n1 + .60 * n2 + .35 * n4, .04, .88)[:, None]; m = np.clip((n3 - .12) * 3.2, 0, 1)[:, None] * np.clip(.45 + 1.4 * n1, 0, 1)[:, None] * st.pick(.30, .85, 0); w = np.clip(n4 - .15, 0, 1)[:, None] * .4; pale = cc * .7 + .16
    return q.cp(c=q.c * (((cc * (1 - w) + pale * w) * (1 - d) + A3([.215, .175, .125]) * st.pick(1, .55, 1) * d) * (1 - m) + A3([.045, .047, .036]) * m))
def tarpof(look):
    def new(old, st):
        def tarp(st_, W=2.4, D_=1.75, c='', ze=2.05, zp=2.66, val=.2, seed=0, wall=False, lost=0): return tarproof(st, W, D_, ze, seed, **look)
        return tarp
    return new
def tarproof(st, W, D_, ze, seed, c='#a9aba4', pole='bamboo', back=.40, side=0, sc='#5f86a8', patch=None, pool=.17, smat='tarpplain'):
    """Seen in the lanes of Kad Luang: one plastic sheet over four uneven posts, a cross bar in front and one behind and one long pole in the middle; it bags between them, holds water marks, is pulled into creases by the cords and
    hangs over the front bar in an uneven, crumpled strip; often a second sheet hangs down one side"""
    H = st.k == 'H'; g = RG(seed + 900); o = []; X, Y = W / 2, D_ / 2; co = copy.copy(st); co.lod = max(1, st.lod); pb = lambda a, b, r, s: bamboo(st if s - seed in (11, 12, 21) else co, a, b, r, seed=s, m='drybamboo'); gp = A3((.55, .56, .55)) if not H else A3((.36, .24, .16)); ps = lambda a, b, r: rod(st, a, b, r, 'zinc', 10).tint(gp); zf, zb = ze + .05, ze + back
    lean = lambda i: g.normal() * st.pick(.018, .07, 0); tops = []
    for i, (x, y, z) in enumerate(((-X, -Y, zf), (X, -Y, zf), (X, Y, zb), (-X, Y, zb))):
        e = z + (.14, .30, .10, .24)[(i + seed) % 4]; t = A3((x + lean(i), y + lean(i), e)); tops.append(t); st_ = pole == 'steel' or (pole == 'mix' and i > 1); o.append(ps((x, y, 0), t, .0165) if st_ else pb((x, y, 0), t, .023, 11 + i + seed))
        if st_: o.append(bx(st, .09, .09, .006, .001, 'zinc').tint(gp).mv(x, y, .003))
    fr = lambda y: zf + (zb - zf) * (y + Y) / D_; bar = pb if pole != 'steel' else (lambda a, b, r, s: ps(a, b, .013)); o += [bar((-X - .13, -Y - .03, zf), (X + .16, -Y - .03, zf + .02), .017, 21 + seed), bar((-X - .10, Y + .03, zb), (X + .12, Y + .03, zb - .02), .017, 22 + seed), pb((.04 * (seed % 3 - 1), -Y - .05, zf - .015), (-.05, Y + .20, zb - .015 + .10), .019, 23 + seed)] + ([pb((s * X, -Y - .05, zf - .05), (s * X, Y + .12, zb - .05), .014, 24 + s) for s in (-1, 1)] if st.lod < 2 else [])
    if not st.lod: o += [lash(st, (s * X, y, z), d, .021, .035, 2, 'cottoncloth', rc) for s, y, z, d, rc in ((-1, -Y, zf, (1, 0, .5), (.12, .28, .62)), (1, -Y, zf, (1, 0, -.6), (.70, .62, .42)), (-1, Y, zb, (1, 0, -.4), (.70, .62, .42)), (1, Y, zb, (1, 0, .5), (.62, .12, .10)))]
    # the sheet: a over x, b from behind (0) over the front bar (1) and down the strip that hangs over it
    n, m, k = L3(st, (33, 13, 4), (15, 7, 3), (7, 4, 2)); u = np.linspace(-1, 1, n); xw = X + .15; tie = A3([-1, -.52, 0, .45, 1.0]); v = np.linspace(0, 1, m); y = (Y + .13) * (1 - v) + (-Y - .035) * v; U, V = np.meshgrid(u, v, indexing='ij'); x = U * xw; bay = np.abs(sin(pi * U)) ** .8; depth = pool * (1.0 + .5 * (U > 0)) * st.pick(1, 1.9, 1); z = fr(y)[None] + .02 + .085 * np.exp(-(U / .13) ** 2) * (1 - V) - depth * bay * sin(pi * np.clip(V * .92 + .05, 0, 1)) ** .8 - .13 * np.clip(np.abs(U) - .9, 0, 1) / .1 * (.4 + .6 * sin(V * 9 + seed + 2 * U) ** 2)
    Q3 = np.stack([x, y[None] + 0 * x, 0 * x], -1).reshape(-1, 3); ns = lambda f, s, k_=2: vnoise(Q3 * f, 1., seed + s, k_).reshape(x.shape); cr = np.abs(ns(3.1, 41)) + .5 * np.abs(ns(7.3, 42)); z = z + .055 * ns(1.7, 40, 3) - .050 * cr * (.3 + .7 * bay); td = np.min(np.abs(U[..., None] - tie), -1); z = z + .024 * np.cos(td * 46) * np.exp(-td * 5) * np.exp(-((1 - V) / .22) ** 2) + .020 * np.cos(td * 38 + 1) * np.exp(-td * 5) * np.exp(-(V / .2) ** 2)
    if H: z = z - .55 * np.exp(-((U - .95) / .55) ** 2 - ((V - 1) / .5) ** 2)                                                # one cord has gone, that corner hangs down
    z = np.maximum(z, 1.45 if H else ze - .16); T = np.stack([x, y[None] + .012 * np.sin(U * 9 + seed), z], -1); f = np.linspace(0, 1, k + 1)[1:]; drop = (.15 + .13 * np.abs(sin(u * 4.4 + seed)) + .07 * vnoise(np.c_[u * 4, 0 * u + seed, 0 * u], 1., 3, 2) + .10 * np.exp(-((np.abs(u) - 1) / .12) ** 2)) * (1 + (.8 * np.abs(vnoise(np.c_[u * 7, 0 * u, 0 * u], 1., seed, 2)) if H else 0)); wv = sin(u * 31 + 2.4 * sin(u * 7 + seed)); F = np.stack([np.stack([x[:, -1] + .012 * wv * t, T[:, -1, 1] - .014 - (.014 + .020 * wv) * t ** .6 - .012 * sin(u * 57) * t, z[:, -1] - .012 - drop * t], -1) for t in f], 1)
    P = np.concatenate([T, F], 1); o.append(dirty(st, P, c, seed, (0, -.35, 1.)))
    if st.lod < 2:                                                             # cords: along the hem, from the eyelets to bar and posts, one loose end
        o.append(wire(P[:, -1], .0032, 3, 'cottoncloth', cap=False).tint(hc(st, c) * .55)); cd = [A3((.75, .69, .52)), A3((.10, .24, .55))][seed % 2] * st.pick(1, .5, 1); i_ = [int(np.argmin(np.abs(u - t))) for t in tie]
        for j, i in enumerate(i_): a = P[i, m - 1]; b = A3((a[0] + .05 * (-1) ** j, -Y - .03, zf)); o.append(wire(A3([a + [0, -.02, .012], b + [.0, -.030, .0], b + [.01, .0, -.030], b + [.02, .026, .0], a + [.01, .01, .02]]), .0028, 3, 'cottoncloth', cap=False).tint(cd)) if not (H and j == 4) else None
        o += [wire(A3([P[i, 0] + [0, 0, .005], (P[i, 0] + tops[q]) / 2 - [0, 0, .02], tops[q] - [0, 0, .06]]), .0028, 3, 'cottoncloth', cap=False).tint(cd) for i, q in ((0, 3), (-1, 2))]; o.append(wire(catmull(A3([tops[0] - [0, 0, .08], tops[0] + [-.03, -.02, -.30], tops[0] + [-.02, -.03, -.62], tops[0] + [-.05, -.02, -.80]]), 4), .0028, 3, 'cottoncloth').tint(cd))
    if patch and not H and st.lod < 2:                                                   # a second, smaller sheet thrown over the worst place
        i0, i1 = int(n * .10), int(n * .52); s_ = P[i0:i1, 1:m - 2] + A3([0, 0, .014]) + np.stack([0 * z[i0:i1, 1:m - 2]] * 2 + [.012 * ns(9., 50)[i0:i1, 1:m - 2]], -1); o.append(dirty(st, s_, patch, seed + 7, (0, 0, 1.), 'tarpstripe', (0, .72, .1, .9)))
    if side:                                                                   # the sheet that hangs down at one side, tied at the top, gathered at the back
        nn, mm = L3(st, (33, 17) if smat == 'tarpstripe' else (21, 11), (17, 9), (5, 3)); a, b = np.meshgrid(np.linspace(0, 1, nn), np.linspace(0, 1, mm), indexing='ij'); yy = lambda t: -Y + .06 + (D_ - .10) * t; ns_ = lambda f1, f2, s, k_=2: vnoise(np.stack([a * f1, b * f2, 0 * a], -1).reshape(-1, 3), 1., seed + s, k_).reshape(a.shape); top = fr(yy(a)) - .085 - .034 * np.abs(sin(a * pi * 4)) ** .8
        L_ = (1.44 + .05 * sin(a * 5.1 + seed) - .16 * np.exp(-((a - 1.) / .22) ** 2)) * (1 if not H else 1 - .40 * np.clip(vnoise(np.stack([a * 5, 0 * a, 0 * a], -1).reshape(-1, 3), 1., seed, 2).reshape(a.shape) + .1, 0, 1)); pl = np.exp(-b / .10) * np.abs(sin(a * pi * 4)); fo = sin(a * 21 + 2.2 * sin(a * 5 + seed)); by = .030 * b * sin(b * 5 + seed) + (.05 * b if not H else .12 * b)
        xx = side * (X + .030 + (.020 + .034 * b) * (.5 + .5 * fo) + .022 * pl + by * sin(a * 2.6 + .3) + .016 * ns_(5, 4, 9) + .007 * np.abs(ns_(13, 11, 10))); S = np.stack([xx, yy(a) + .014 * b * fo, top - L_ * b], -1); o.append(dirty(st, S, sc, seed + 11, (side, 0, 0), smat, (0, 1, 0, 1)))
        if st.lod < 2:                                                        # a cord from every eyelet round the bar above, the two lower corners tied to the posts, one end left long
            cw = (lambda P_: wire(A3(P_), .0034, 3, 'cottoncloth', cap=False).tint(cd)); E = lambda t, u: A3([np.interp(t, np.linspace(0, 1, nn), S[:, i_, c_]) for i_ in (u,) for c_ in range(3)])
            for j, t in enumerate((.011, .25, .5, .75, .989)):
                if H and j == 1: continue
                e = E(t, 0) - A3([0, 0, .022]); y0 = e[1]; z0 = fr(y0) - .05; o.append(cw([e + [side * .006, 0, 0], (side * (X + .024), y0 + .008, z0 - .01), (side * (X + .010), y0 + .010, z0 + .021), (side * (X - .020), y0 + .004, z0 + .004), (side * (X - .010), y0 - .004, z0 - .022), e + [-side * .006, 0, .004]])); o.append(cw([e + [side * .007, 0, 0], e + [side * .013, .012, -.05 - .03 * (j % 3)], e + [side * .010, .008 * (-1) ** j, -.10 - .05 * (j % 3)]]))
            for t, y1 in ((.011, -Y), (.989, Y)):
                e = E(t, mm - 1) + A3([0, 0, .022]); o.append(cw([e, (e + [side * X, y1, e[2] + .05]) / 2 - [0, 0, .012], (side * (X + .024), y1 + .012, e[2] + .05), (side * (X - .010), y1 - .022, e[2] + .056), (side * (X - .02), y1 + .010, e[2] + .048), (side * (X + .024), y1 + .018, e[2] + .03), (side * (X + .03), y1 + .02, e[2] - .12)]))
    return join(o)
MK = 'Market'
asset('StallFruit', MK, 'แผงผลไม้')(patched(P2, 'tent', tarpof(dict(c='#a3a49c', pole='bamboo', back=.42, side=-1, smat='tarpstripe', pool=.16)), REG['StallFruit']['fn']))
asset('StallClothes', MK, 'แผงผ้าชาวเขา')(patched(P2, 'tent', tarpof(dict(c='#4c80ad', pole='steel', back=.30, pool=.14)), REG['StallClothes']['fn']))
asset('StallTextile', MK, 'แผงผ้าซิ่นและผ้าทอ')(patched(P2, 'tent', tarpof(dict(c='#aba9a0', pole='mix', back=.36, side=1, sc='#8f928c', patch='#3f76a6', pool=.15)), REG['StallTextile']['fn']))
def _foodroof(old, st):
    def f(st_, *a, **k): q = tarproof(st, 2.46, 1.95, 2.06, 9, c='#6f9080', pole='bamboo', back=.44, pool=.18); return q if st.k != 'H' else q.rot('y', -6).rot('x', -5).mv(.08, 0, 0)       # the builder tilts its umbrella in H: taken back here, the posts must stand upright
    return f
asset('StallFood', MK, 'แผงไส้อั่วและของย่าง')(patched(P2, 'umbrella8', _foodroof, REG['StallFood']['fn']))
# ------------------------------------------------------------------ boiled chickens
def chicken(st, c=None):
    """boiled chicken as it hangs in the glass case: hook behind the head, long neck, full breast to the front (-y), wings folded at the shoulders, thighs and shanks hanging; pale yellow, oiled skin. Top at the origin, 40 cm long"""
    n = L3(st, 16, 9, 6); a = np.arange(n + 1) * 2 * pi / n; S = A3([(-.006, .000, .0105, .0110), (-.045, .003, .0110, .0120), (-.085, .004, .0150, .0165), (-.108, .002, .0270, .0230), (-.128, -.004, .0440, .0330), (-.155, -.013, .0560, .0450), (-.190, -.019, .0600, .0550), (-.225, -.017, .0590, .0560), (-.258, -.008, .0550, .0500), (-.284, .003, .0440, .0410), (-.302, .015, .0260, .0270), (-.318, .029, .0120, .0140), (-.330, .036, .0030, .0040)]); S = S if not st.lod else S[[0, 2, 4, 6, 8, 10, 12]]; ke = lambda b: 1 + .16 * np.exp(-(np.angle(np.exp(1j * (b + pi / 2))) / .38) ** 2) - .07 * np.exp(-(np.angle(np.exp(1j * (b - pi / 2))) / .5) ** 2)
    V = np.stack([np.stack([rx * cos(a), y + ry * sin(a) * (ke(a) if z < -.12 else 1), 0 * a + z], -1) for z, y, rx, ry in S], 1); q = grid(V, 'plastic'); q = agree(q, np.stack([np.stack([cos(a), sin(a), 0 * a], -1)] * len(S), 1)); o = [q]; W = lambda P, r, k_=8: wire(catmull(A3(P), L3(st, 3, 1, 1)) if not st.lod else A3(P), np.interp(np.linspace(0, 1, (len(P) - 1) * L3(st, 3, 1, 1) + 1), np.linspace(0, 1, len(P)), r), L3(st, k_, 5, 4), 'plastic')
    for s in (-1, 1):
        o += [W([(s * .040, -.004, -.222), (s * .054, -.016, -.262), (s * .057, -.020, -.300), (s * .050, -.012, -.322)], (.020, .0285, .021, .0125)), W([(s * .050, -.012, -.318), (s * .049, -.002, -.350), (s * .046, .006, -.386)], (.0115, .0078, .0095), 7), W([(s * .046, .000, -.132), (s * .070, .008, -.160), (s * .081, .013, -.194)], (.0150, .0150, .0110), 7), W([(s * .081, .013, -.194), (s * .079, -.010, -.168), (s * .073, -.024, -.146)], (.0110, .0100, .0070), 6), W([(s * .073, -.024, -.146), (s * .072, -.030, -.172), (s * .067, -.028, -.196)], (.0075, .0070, .0025), 6)]
    p = join(o); v = p.v; y = A3((.76, .43, .065)); w = A3((.84, .58, .19)); t = np.clip(.45 + 1.6 * vnoise(v, 14, 3, 2) + 6 * v[:, 1] + .4 * (v[:, 2] < -.30) + .5 * (v[:, 2] > -.10), 0, 1)[:, None]; col = (w * (1 - t) + y * t) * (1 + .10 * vnoise(v, 60, 5, 2))[:, None] * (1 - .25 * np.exp(-((v[:, 2] + .345) / .02) ** 2))[:, None]; p = p.cp(v=v + normals(p) * (.0011 * vnoise(v, 75, 7, 2))[:, None], c=col if c is None else col * c)
    h = ball(st, 1., 'plastic', L3(st, 9, 6, 5)).sc(.0145, .021, .0135).mv(0, -.012, .012).tint((.80, .60, .30)); bk = wire(A3([(0, -.030, .011), (0, -.044, .006)]), np.array([.0055, .0008]), 5, 'plastic').tint((.62, .45, .18)); cb = slab(A3([[(0, -.026, .022), (0, -.026, .030)], [(0, -.014, .025), (0, -.014, .039)], [(0, .000, .022), (0, .002, .034)]]), .004, 'plastic').tint((.62, .17, .11)); return p + (h + bk + cb).rot('x', 38).mv(0, .004, -.004) if st.lod < 2 else p
def foodcart2(st):
    old = BS.boiledchicken; BS.boiledchicken = lambda s_, c: chicken(st).rot('y', 0)
    try: p = _cart(st)
    finally: BS.boiledchicken = old
    if st.lod == 2: return p
    g = RG(72); z = .80 - .012; o = [cyl(.120, .124, .034, st.n(26, 12), .004, 'teakdark').tint((1.5, 1.35, 1.1) if st.k == 'N' else (.6, .6, .55)).mv(1.015, -.165, z)]; zt = z + .036
    if st.k == 'N':                                                            # board on the wing: breast cut in slices, cucumber slices in a row, half a cucumber; one more bird on the bar
        o += [bx(st, .0095, .050, .020, .003, 'plastic').tint(A3((.88, .80, .66)) * g.uniform(.92, 1.05)).rot('y', 24).rot('z', 8).mv(.955 + .0125 * i, -.135 + .001 * i, zt + .010) for i in range(9)] + [bx(st, .0105, .050, .0035, .001, 'plastic').tint((.84, .64, .27)).rot('y', 24).rot('z', 8).mv(.9595 + .0125 * i, -.135 + .001 * i, zt + .0205) for i in range(9)]
        o += [(cyl(.0165, .0165, .004, L3(st, 14, 7, 5), 0, 'plastic').tint((.62, .74, .40)) + turn(st, [(.0165, 0), (.0172, .002), (.0165, .004)], 14, 'plastic', 0, False).tint((.10, .24, .05))).rot('y', 38).mv(.950 + .0115 * i, -.215 - .001 * i, zt + .010) for i in range(10)]; o.append(wire(catmull(A3([(1.075, -.215, zt + .015), (1.085, -.17, zt + .016), (1.088, -.125, zt + .015)]), 4), np.array([.0155, .0168, .0172, .0170, .0168, .0165, .0150, .0115, .004])[:9], 9, 'plastic').tint((.13, .30, .07)))
        cx, cy, z1 = .22, -.12, .80 + .85; o += [chicken(st).rot('z', 160).mv(cx + .020, cy, z1 - .215), rod(st, (cx + .020, cy - .008, z1 - .165), (cx + .020, cy, z1 - .215), .0024, 'steel', 5)]
    return p + join(o)
_cart = REG['FoodCart']['fn']; foodcart2.__doc__ = _cart.__doc__
asset('FoodCart', 'Vehicles', 'รถเข็นขายอาหาร')(foodcart2)
# ------------------------------------------------------------------ San Pa Khoi: the first rows
def few(pr, n):
    """small round body with n sides, closed by a fan at the top"""
    pr = A3(pr, float); a = np.arange(n + 1) * 2 * pi / n; V = np.stack([np.stack([r_ * cos(a), r_ * sin(a), 0 * a + z], -1) for r_, z in pr[:-1]], 1); q = agree(grid(V, 'plastic'), np.stack([np.stack([cos(a), sin(a), 0 * a + .2], -1)] * (len(pr) - 1), 1)); k = len(q.v); i = np.arange(n); t = Part(np.concatenate([V[:, -1], [[0, 0, pr[-1, 1]]]]), np.stack([i, i + 1, 0 * i + n + 1, 0 * i - 1], 1), np.zeros((n, 4, 2)), mid('plastic')); return weld(q + (t if normals(t)[:, 2].sum() > 0 else t.flip()))
def pieces(kind):
    """one fruit or vegetable, few faces, long side along x: Part, spacing, colours"""
    L = lambda pr, n=6: few(pr[1:], n)                  # open below: nobody sees the underside of a heap
    return {'tomato': (L([(.001, .0), (.030, .014), (.028, .038), (.001, .050)], 5), .066, ('#b5271a', '#c8401f', '#a83220')), 'lime': (L([(.001, 0), (.024, .014), (.021, .036), (.001, .050)], 5), .056, ('#5d8f2a', '#7ba33a', '#4f7f26')), 'orange': (L([(.001, 0), (.035, .016), (.033, .046), (.001, .063)], 5), .076, ('#dd7a1a', '#e08c2a', '#c96c18')), 'garlic': (L([(.001, 0), (.027, .010), (.018, .034), (.001, .060)], 5), .058, ('#dcd3bd', '#cfc2a6', '#d8c6b4')), 'shallot': (L([(.001, 0), (.022, .012), (.013, .036), (.001, .052)], 5), .050, ('#8a3a4a', '#9a4a50', '#74303e')), 'cabbage': (L([(.001, 0), (.060, .014), (.084, .062), (.050, .120), (.001, .137)], 8), .150, ('#a9c07a', '#b8c98a', '#94b068')), 'potato': (L([(.001, 0), (.029, .014), (.027, .056), (.001, .078)], 5), .066, ('#a88455', '#977446', '#b08f62')), 'eggplant': (L([(.001, 0), (.019, .020), (.018, .120), (.001, .162)], 5).rot('y', 90).mv(-.08, 0, .02), .056, ('#4a2452', '#5a2f62', '#7d9a4a')), 'cucumber': (L([(.001, 0), (.018, .020), (.017, .125), (.001, .150)], 5).rot('y', 90).mv(-.075, 0, .018), .050, ('#3f6f2a', '#4f7d32', '#6f9444'))}[kind]
def dome(st, kind, R, hh, g, dk):
    """heap in a round basket: only the pieces that can be seen, on a cap of radius R"""
    p, sp, cs = pieces(kind); P = []; r = 0. if sp < .1 else .0
    while r < R: m = max(1, int(2 * pi * r / sp)); b = g.random() * 6.28; P += [(cos(b + 2 * pi * i / m) * r, sin(b + 2 * pi * i / m) * r, hh * (1 - (r / R) ** 1.6)) for i in range(m)]; r += sp * .84
    P = A3(P) + g.normal(size=(len(P), 3)) * sp * [.10, .10, .06]; long = kind in ('eggplant', 'cucumber'); n = len(P); Rm = rots('z', g.normal(size=n) * 16 if long else g.random(n) * 360) @ rots('x', g.normal(size=n) * (4 if long else 34)); c = A3([hexc(cs[i]) for i in g.integers(0, len(cs), n)]) * g.uniform(.78, 1.15, (n, 1)) * dk; return arr(p, Rm, P, g.uniform(.86, 1.12, (n, 1)) * np.ones((1, 3)), c)
def wbasket(g, r, h, c, m='twill'): q = lathe([(r * .80, 0), (r * .94, h * .55), (r, h), (r * 1.05, h + .004), (r * 1.04, h - .012), (r * .95, h - .012), (r * .90, h * .5)], 14, m, 0, False); return q.tint(c) + ngon(np.c_[circ(r * .93, 14), np.full(14, h * .62)], 'cloth').tint((.10, .08, .06))
def greens(g, w, L, dk, kind):
    """bundle of leaf vegetable lying with the stalks to the back (+y): kale, morning glory, spring onion"""
    n = (11, 16, 14)[kind]; o = []; cs = (('#3d6b2c', '#4d7a34'), ('#4f8a38', '#5f9640'), ('#5c8f3c', '#76a24c'))[kind]
    for i in range(n):
        x = (i / (n - 1) - .5) * w * .7; e = (i * .618 % 1) * .03; l = L * g.uniform(.82, 1.05); wd = (.052, .020, .007)[kind] * g.uniform(.8, 1.2); t = A3([0, .35, .62, .85, 1.]); wt = A3([.10, .16, .95, .85, .10]) if kind < 2 else A3([1, 1, .9, .6, .2]); C = np.stack([x * (1 + .45 * t) + .02 * sin(t * 3 + i), L * .45 - l * t, .012 + e + .030 * sin(pi * t) - .022 * t ** 2 + .012 * sin(i * 2. + t * 5)], 1); P = np.stack([C + np.outer(wt * wd, [s, 0, 0]) + np.outer(abs(s) * wt * wd * .35, [0, 0, 1]) for s in ((-1, 0, 1) if kind == 0 else (-1, 1))], 1); q = grid(P, 'plastic', P[..., :2] * 3); q = q if normals(q)[:, 2].sum() > 0 else q.flip(); c = A3(hexc(cs[i % 2])) * g.uniform(.8, 1.2) * dk; f = np.clip((q.v[:, 1] - L * .10) / (L * .25), 0, 1)[:, None]; o.append(q.cp(c=(c * (1 - f) + A3((.62, .70, .42)) * dk * f)))
    return join(o) + lathe([(w * .26, -.006), (w * .27, .006)], 8, 'plastic', 0, False).sc(1, .35, 1).rot('x', 90).mv(0, L * .22, .022).tint(A3((.75, .20, .16)) * dk)
def sack(g, r, h, c, fill, dk):
    """open sack with rolled rim, full of rice, dried chillies or beans"""
    a = np.arange(13) * 2 * pi / 12; w = 1 + .05 * sin(a * 3 + g.random() * 6) + .03 * sin(a * 5); V = np.stack([np.stack([r * k * w * cos(a), r * k * w * sin(a), 0 * a + z * h], -1) for z, k in ((0, .86), (.35, 1.04), (.8, .98), (.96, 1.06), (1.0, 1.0), (.95, .92))], 1); q = agree(grid(V, 'weave', np.stack([np.repeat(a[:, None] * r, 6, 1), V[..., 2]], -1)), np.stack([np.stack([cos(a), sin(a), 0 * a], -1)] * 6, 1)).tint(c); t = np.stack([np.stack([r * k * w * cos(a), r * k * w * sin(a), 0 * a + h * (.93 + .16 * (1 - k ** 2))], -1) for k in (.0, .35, .65, .93)], 1); t[..., 2] += .012 * vnoise(t.reshape(-1, 3) * 30, 1., 5, 2).reshape(t.shape[:2]); return q + agree(grid(t, fill[1], t[..., :2] * 2), (0, 0, 1.)).tint(A3(hexc(fill[0])) * dk)
def frontbay(st, bw, dc, seed, zb):
    """counter bay of the first rows (x 0..bw, front y = 0): baskets with heaps in front, greens, sacks and big things behind, garlic strings and bananas over it"""
    g = RG(seed + 77); H = st.k == 'H'; dk = 1. if not H else .34; o = []; sl = lambda y: .62 + .24 * min(y / .45, 1) + 1.1 * max(y - .45, 0); wc = [A3((1.0, .86, .62)), A3((.86, .70, .48)), A3((.16, .30, .55)), A3((.60, .14, .12)), A3((.14, .38, .26))]; n = max(3, int(round(bw / .45))); ks = ['tomato', 'lime', 'orange', 'garlic', 'shallot', 'potato', 'cucumber', 'eggplant']; k0 = int(g.integers(8))
    for i in range(n):
        x = (i + .5) * bw / n; r = min(.205, bw / n / 2 - .008) * g.uniform(.90, 1.0); y = .215 + .02 * g.normal(); b = wbasket(g, r, .085, wc[int(g.integers(5))] * (1 if not H else .5), 'twill' if i % 3 else 'plastic'); q = b + (dome(st, ks[(k0 + i * 3) % 8], r * .90, .055 + .03 * g.random(), g, dk).mv(0, 0, .062) if not H or g.random() < .35 else Part()); o.append(q.rot('x', 21).mv(x, y, sl(.215) - .015))
    for i in range(n - 1):
        x = (i + 1) * bw / n; r = .115; o.append((wbasket(g, r, .06, wc[int(g.integers(5))] * (1 if not H else .5), 'twill') + (dome(st, ks[(k0 + 2 + i * 5) % 8], r * .92, .035, g, dk).mv(0, 0, .040) if not H else Part())).rot('x', 26).mv(x + .02 * g.normal(), .455, sl(.455) + .012))
    x = .03; k = int(g.integers(4))
    while x < bw - .22:
        k = (k + 1) % 4
        if k in (0, 2):
            m = 2 if x < bw - .5 else 1
            for j in range(m): w = .22; o.append(greens(g, w, .44, dk, int(g.integers(3))).rot('z', g.normal() * 5).rot('x', 30).mv(x + w / 2, .64, sl(.64) + .015 + .02 * (j % 2))) if not H or g.random() < .5 else None; x += w + .01
        elif k == 1: r = .155; o.append(sack(g, r, .30, A3((.80, .76, .66)) * (1 if not H else .45), (('#8e1f18', 'cloth'), ('#e2dccb', 'cloth'), ('#a8834e', 'cloth'))[int(g.integers(3))], dk).rot('x', 12).mv(x + r, .665, .80)); x += 2 * r + .02
        else: w = .36; o.append(dome(st, 'cabbage', .17, .10, g, dk).mv(x + w / 2, .64, sl(.64) - .03) + (dome(st, 'eggplant', .11, .05, g, dk).mv(x + w / 2 + .02, .46, sl(.46) + .01) if not H else Part())); x += w + .02
    for i in range(int(bw / .34)):                                             # what hangs over the counter
        if H and g.random() < .7: continue
        x, y, L_ = .17 + .34 * i + .05 * g.normal(), .30 + .16 * (i % 2), .16 + .30 * g.random(); kk = int(g.integers(3)); o.append(rod(st, (x, y, zb), (x, y, zb - L_), .0022, 'cottoncloth', 3).tint((.6, .55, .45)))
        if kk == 0: m = 14; t = np.arange(m) / m; o.append(arr(pieces('garlic')[0], rots('x', 90 + 30 * g.normal(size=m)) @ rots('z', g.random(m) * 360), np.c_[x + .028 * cos(t * 40), y + .028 * sin(t * 40), zb - L_ - .34 * t], np.full((m, 3), .95), A3(hexc('#d9cdb2')) * g.uniform(.85, 1.1, (m, 1)) * dk))
        elif kk == 1: o += [wire(A3([(x, y, zb - L_), (x + .035 * cos(a), y + .035 * sin(a), zb - L_ - .05), (x + .050 * cos(a), y + .050 * sin(a), zb - L_ - .12), (x + .034 * cos(a), y + .034 * sin(a), zb - L_ - .185)]), np.array([.006, .015, .017, .005]), 5, 'plastic').tint(A3(hexc('#c9a02a')) * g.uniform(.85, 1.1) * dk) for a in np.arange(7) * .9]
        else: c = A3(hexc(('#d9cfae', '#c98f4a', '#b5442f', '#c9d2d6')[int(g.integers(4))])) * dk; o.append(lathe([(.015, 0), (.030, -.035), (.075, -.10), (.082, -.19), (.060, -.235), (.001, -.245)][::-1], 8, 'plastic', 0, False).sc(1, .6, 1).tint(c).rot('z', g.random() * 90).mv(x, y, zb - L_))
    return join(o)
def _rows(old, st):
    def f(s_, w, L, seed=0, signs=True, um=1):
        if s_.lod: return old(s_, w, L, seed, signs, um)
        k = [0]; m = max(1, round(w / 1.9)); ob = BC.baygoods
        def bay(s2, bw, dc, sd, zb): k[0] += 1; return frontbay(s2, bw, dc, sd, zb) if k[0] <= m else ob(s2, bw, dc, sd, zb)
        BC.baygoods = bay
        try: q = old(s_, w, L, seed, signs, um)
        finally: BC.baygoods = ob
        j = q.m == mid('citygoods'); u = np.zeros(len(q.v), bool); u[q.f[j][q.f[j] >= 0]] = True; c = q.c.copy(); c[u] = A3((.40, .43, .40)) * st.pick(1, .4, 1); mm = q.m.copy(); mm[j] = mid('cottoncloth'); return q.cp(m=mm, c=c)
    return f
asset('SanPaKhoiMarket', 'San Pa Khoi', 'ตลาดสันป่าข่อย')(patched(B2, 'stallblock', _rows, REG['SanPaKhoiMarket']['fn']))
