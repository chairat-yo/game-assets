"""stylish set, late additions: the houses, posts and small things that came with the last round of the real sets. Own designs in the family of their neighbours (STYLISH.md); only the 19 materials of the set"""
import numpy as np, math, colorsys
from .geo import *
from .neo import *
from .assets import neo
def dye(p, turn, sat=1., val=1., keep=('aurum', 'lumen', 'laikham', 'silverwork', 'glow')):
    """the same thing out of another dye bath: hue of every glazed and woven face turned by `turn` degrees; gold, lamp paper and stencilled ground stay"""
    k = np.zeros(len(p.v), bool); f = ~np.isin(p.m, [MATS.index(n) for n in keep if n in MATS]); q = p.f[f]; k[q[q >= 0]] = True; c = np.clip(p.c, 0, None) ** (1 / 2.2); mx, mn = c.max(1), c.min(1); d = mx - mn; e = np.maximum(d, 1e-9)
    h = np.where(mx == c[:, 0], ((c[:, 1] - c[:, 2]) / e) % 6, np.where(mx == c[:, 1], (c[:, 2] - c[:, 0]) / e + 2, (c[:, 0] - c[:, 1]) / e + 4)); h = (h + turn / 60) % 6; s = np.clip(d / np.maximum(mx, 1e-9) * sat, 0, 1); v = mx * val; t = lambda n: v - v * s * np.clip(np.minimum((n + h) % 6, 4 - (n + h) % 6), 0, 1); r = np.stack([t(5), t(3), t(1)], 1) ** 2.2
    return p.cp(c=np.where(k[:, None], r, p.c))
# ------------------------------------------------------------------ five more houses for the row: designs of part s_city in other dyes
def _house(name, thai, base, turn, sat, val):
    @neo(name, 'City', thai)
    def f(st, b=base):
        from . import s_city as C
        return dye(getattr(C, b)(st), turn, sat, val)
_house('Shophouse_E', 'ตึกแถว จ (สีครีม ระเบียงเหล็ก)', 's_shc', 150, .80, 1.)
_house('Shophouse_F', 'ตึกแถว ฉ (สีฟ้าอ่อน บานเกล็ด)', 's_shd', -48, .90, 1.05)
_house('Shophouse_G', 'ตึกแถว ช (ปูนเปลือย)', 's_sha', -92, .55, 1.05)
_house('Shophouse_H', 'ตึกแถว ซ (หน้าไม้สัก)', 's_shb', 205, .95, .95)
_house('Shophouse_I', 'ตึกแถว ฌ (สีเหลืองเก่า หน้าต่างโค้ง)', 's_shd', 175, 1., 1.05)
# ------------------------------------------------------------------ street
GN = (DEEP, TEAL, CELADON); GN2 = (TEAL, CELADON, CREAM); RC = (LACQ, RED, CORAL); GOLDS = (hexc('#c9862e'), hexc('#f0bb52'), hexc('#ffe39a')); STR = (hexc('#b5702a'), hexc('#e8a94a'), hexc('#ffe2a0'))
def _t():
    """tools of the neighbours, fetched late because those parts import each other"""
    from . import s_nature, s_small, s_street, s_place; return s_nature.lf, s_place.xyz, s_street.bud, s_street.foot
@neo('StreetLamp_Lantern', 'Street', 'เสาไฟโคมเดี่ยว')
def s_lamp1(st):
    """one lotus stem, one bud, and the bud is the lamp: the stem has the swelling of a real one at knee height, two folded leaves at the foot, five petals hold the light like a hand"""
    lf, xyz, bud, foot = _t(); o = [foot(.24, .08, (DEEP, TEAL)), collar(.10, .07, .20, 7, GN[:2]), swell([(0, 0, .04), (.012, 0, .62), (-.012, 0, 1.4), (0, 0, 2.18)], [.070, .078, .042, .032], GN, n=52, k=13, ribs=4), hoop(.047, 1.12, .010, n=24), hoop(.036, 2.10, .009, n=22)]
    o.append(paint(revolve([(.050, 2.20), (.150, 2.32), (.196, 2.50), (.182, 2.66), (.098, 2.82), (.004, 2.93)], 40, m='lumen'), dim(AMBER, .7), dim(CORE, 1.), dim(LIGHT, .9), dim(AMBER, .6)))
    o += [ringpetals(5, 0, .02, ((0, 2.14), (.150, 2.24), (.232, 2.42), (.236, 2.60)), .15, 44, RC, (CREAM, dim(CORE, .6)), .010, rim=.007, nu=16, nv=11, folds=1), ringpetals(5, 36, .02, ((0, 2.13), (.115, 2.17), (.205, 2.24), (.255, 2.23)), .10, 40, GN[1:], GN[1:], .008, rim=.006, nu=12, nv=9, folds=1, m='celadon')]
    o += [join([lf([(0, 0, .05), (0, -.10, .30), (0, -.20, .46), (0, -.33, .44)], [.03, .10, .085, .006], 34, nu=12, nv=7, col=GN)]).rot('z', a) for a in (25, 205)]; return join(o + [tube([(0, 0, 2.90), (0, 0, 3.02)], .008, 6, 'aurum'), ball(.020, 9, 6, 'aurum').mv(0, 0, 3.03)])
@neo('VillagePole', 'Street', 'เสาไฟหมู่บ้าน')
def s_vpole(st):
    """a young bamboo that carries the wires: seven joints with gold rings, at the top one bough across the road with three buds on it, below it a hook like a fern for the cables and one small lantern; the ends are where the real pole has its insulators"""
    lf, xyz, bud, foot = _t(); Z = np.linspace(0, 7.75, 57); r = np.interp(Z, [0, 7.75], [.105, .052]) * (1 + .10 * np.exp(-((((Z / 1.05) % 1) - .0) / .05) ** 2) + .10 * np.exp(-((((Z / 1.05) % 1) - 1.) / .05) ** 2)); x = .05 * np.sin(Z * .75); P = np.c_[x, 0 * Z, Z]; o = [foot(.26, .08, (DEEP, TEAL)), swell(P[::4], r[::4], GN, n=70, k=13)] + [hoop(float(np.interp(z, Z, r)) * 1.10, z, .012, n=22).mv(.05 * math.sin(z * .75), 0, 0) for z in np.arange(1.05, 7.4, 1.05)]; xt = .05 * math.sin(7.6 * .75)
    o += [swell([(xt, 0, 7.35), (xt * .5, s * .22, 7.56), (0, s * .46, 7.58), (0, s * .58, 7.74)], [.036, .030, .026, .020], (TEAL, CELADON), n=30, k=9) for s in (-1, 1)] + [bud(.070, .20, c).mv(0 if y else xt, y, 7.74) for y, c in ((-.58, RC), (0, GN), (.58, RC))]
    o += [swell([(.0, -.03, 6.62), (0, -.15, 6.66), (0, -.25, 6.50), (0, -.20, 6.26), (0, -.10, 6.30), (0, -.14, 6.42)], [.024, .021, .018, .015, .011, .006], (TEAL, CELADON), n=40, k=8), khom(.10, .20, tails=5, L=.16).mv(0, -.42, 5.56), swell([(0, -.02, 5.80), (0, -.26, 6.08), (0, -.42, 6.02), (0, -.42, 5.80)], [.020, .017, .012, .006], (CORAL, BLUSH), n=30, k=8)]
    o += [lf([(0, 0, 0), (0, -.10, .12), (0, -.26, .16), (0, -.44, .02)], [.012, .040, .036, .003], 26, nu=10, nv=5, col=GN).rot('z', a).mv(.05 * math.sin(z * .75), 0, z) for z, a in ((2.1, 40), (3.15, 200), (3.15, 250), (4.2, 80), (5.25, 300), (6.3, 130), (6.3, 170))]; return join(o)
def _ramp(e):
    from . import s_ground as Q
    cols = (CORAL, hexc('#d9603f')); top = lambda y: np.interp(y, [0, .15, 2.4], [.018, .030, .15]); fl = join(Q.pavement(cols, Q.FT)); x0 = .60
    def fn(v): t = sstep(x0, 1.92, v[:, 0] * e) if e else np.ones(len(v)); z1 = .15 * (1 - t) + top(np.clip(v[:, 1], 0, 2.4)) * t; k = np.clip(v[:, 2] / .15, 0, 1); return np.c_[v[:, :2], v[:, 2] + (z1 - .15) * k]
    return fl.map(fn)
@neo('Pavement_Ramp', 'Ground', 'ทางเท้า ทางรถเข้าออก 4 เมตร')
def s_pr(st):
    """the scalloped pavement bows down to the road like a sleeve; the fan tiles run through, so that wheels and feet follow the same pattern"""
    return _ramp(0)
@neo('Pavement_RampEnd_L', 'Ground', 'ทางเท้า ปลายทางลาด ซ้าย')
def s_prl(st): return _ramp(1)
@neo('Pavement_RampEnd_R', 'Ground', 'ทางเท้า ปลายทางลาด ขวา')
def s_prr(st): return _ramp(-1)
# ------------------------------------------------------------------ village and fields
@neo('StoneSteps', 'Mae Kampong', 'บันไดหินขึ้นร้าน')
def s_steps(st):
    """nine lotus leaves one above the other, each with a gold vein down the middle and a rolled gold rim; two water serpents without heads, only waves, are the walls"""
    n = 9; r, d = 1.6 / n, .30; o = []
    for i in range(n):
        y0, z = i * d, (i + 1) * r; dp = .56 if i < n - 1 else .72; a = np.linspace(0, np.pi, 41); x = -np.cos(a) * .80; f = y0 - .020 - .055 * np.sin(a) ** .6 * (1 - .22 * np.abs(np.sin(a * 5))); P = np.stack([np.c_[x, f + (y0 + dp - f) * q, np.full(41, z) - .012 * (1 - q) ** 6] for q in (0, .06, .25, .6, 1)], 1); g = grid(P, 'glaze', wv=True); g = g if normals(g)[:, 2].sum() > 0 else g.flip(); o.append(paint(g, *((TEAL, CELADON, CREAM) if i % 2 else (hexc('#256e5c'), hexc('#8fc7ae'), CREAM)), by=np.tile(np.array([0, .1, .5, .8, 1]), 41))); R = np.stack([np.c_[x, f + .012 * q, np.full(41, z - .012) - q * (r + .02)] for q in (0, 1)], 1); g = grid(R, 'glaze', wv=True); g = g if normals(g)[:, 1].sum() < 0 else g.flip(); o += [paint(g, CORAL, PLUM, by=np.tile([0, 1.], 41)), tube(P[:, 0] + [0, -.002, .002], .011, 6, 'aurum'), tube([(0, f[20] + .02, z + .001), (0, y0 + .27, z + .003)], .006, 5, 'aurum')]
    for s in (-1, 1):
        y = np.linspace(-.12, 3.02, 13); z = np.interp(y, [-.12, .1, 2.45, 3.02], [.22, .34, 1.78, 1.86]) + .055 * np.sin(y * 4.2); o.append(swell(np.c_[s * (.93 + .02 * np.sin(y * 3)), y, z], np.r_[.05, .125, np.full(9, .135), .11, .04], (DEEP, TEAL, CELADON), n=70, k=15, ribs=0)); u = np.linspace(-.10, 3.0, 40); o.append(tube(np.c_[np.full(40, s * .93), u, np.interp(u, y, z) + .132], .012, 6, 'aurum'))
        W = np.stack([np.c_[np.full(33, s * .93 + e), (v := np.linspace(-.10, 3.0, 33)), np.full(33, -.40)] for e in (-.10, .10)]); T_ = np.stack([np.c_[np.full(33, s * .93 + e), v, np.interp(v, y, z) - .02] for e in (-.10, .10)])
        for j, sg in ((0, -1), (1, 1)): g = grid(np.stack([W[j], T_[j]], 1), 'glaze', wv=True); g = g if normals(g)[:, 0].sum() * sg > 0 else g.flip(); o.append(paint(g, NIGHT, PLUM, CORAL, by=np.tile([0, 1.], 33)))
        for v0, sg in ((-.10, -1), (3.0, 1)): zt = float(np.interp(v0, y, z)); g = grid(np.array([[(s * .93 - .10, v0, -.40), (s * .93 - .10, v0, zt)], [(s * .93 + .10, v0, -.40), (s * .93 + .10, v0, zt)]]), 'glaze'); g = g if normals(g)[:, 1].sum() * sg > 0 else g.flip(); o.append(g.tint(lin(PLUM)))
    return join(o)
@neo('RiceStubble', 'Ground', 'ตอซังข้าว 1x1 เมตร')
def s_stub(st):
    """after the harvest: the same twenty-five tussocks, now short brushes of gold silk cut at one height, a few ribbons of straw between them"""
    lf, xyz, bud, foot = _t(); g = np.random.default_rng(12); o = []; T_ = []
    for v in range(4): T_.append(join([lf([(0, 0, 0), (0, -.010 - q * .02, .09), (0, -.018 - q * .05, h)], np.array([.7, 1., .95]) * .011, 26, nu=4, nv=3, col=STR, m='silk').rot('z', i * 137.5) for i in range(9) for q, h in ((g.uniform(0, 1), g.uniform(.15, .21)),)]))
    for i in range(25): x, y = -.4 + (i % 5) * .2 + g.uniform(-.02, .02), -.4 + (i // 5) * .2 + g.uniform(-.02, .02); o.append(T_[i % 4].sc(1.25, 1.25, g.uniform(.86, 1.08)).rot('z', g.uniform(0, 360)).mv(x, y, 0))
    for i in range(16): a = g.uniform(0, 360); l = g.uniform(.16, .30); o.append(lf([(0, 0, .012), (.03, -l * .5, .030), (0, -l, .010)], [.004, .009, .002], 20, nu=6, nv=3, col=STR[1:], m='silk').rot('z', a).mv(g.uniform(-.38, .38), g.uniform(-.38, .38), 0))
    return join(o)
@neo('RiceSheafRow', 'Ground', 'แถวฟ่อนข้าวบนตอซัง 4 เมตร')
def s_srow(st):
    """sheaves asleep in a row, all heads on one side, each with its own ribbon"""
    from .assets import NEO
    g = np.random.default_rng(13); s = NEO['RiceSheaf'](st).sc(.86).rot('y', 80); o = []; zmin = s.v[:, 2].min(); R = (0, 40, 150, 300)
    for i, y in enumerate(np.linspace(-1.66, 1.66, 6)): o.append(dye(s, R[i % 4] * 0 + (0, -12, 8, -20)[i % 4]).sc(1, (-1) ** i, 1).cp(f=s.f if i % 2 == 0 else s.flip().f, uv=s.uv if i % 2 == 0 else s.flip().uv).mv(-.42, 0, -zmin * .75).rot('z', g.uniform(-13, 13)).mv(g.uniform(-.06, .06), y, 0))
    return join(o)
@neo('StrawStack', 'Countryside', 'ลอมฟาง')
def s_stack(st):
    """a straw stack that has put on seven skirts: rings of broad folded silk leaves, light above dark, a ribbon round the shoulder, a gold bud on the pole"""
    lf, xyz, bud, foot = _t(); o = [paint(revolve([(.92, 0), (1.06, .30), (1.08, .80), (.96, 1.30), (.66, 1.82), (.28, 2.20), (.06, 2.40)], 48, 12, .03, .3, 'silk'), *STR)]
    for i, (r, z) in enumerate(((1.10, .62), (1.13, 1.00), (1.03, 1.36), (.86, 1.68), (.62, 1.97), (.38, 2.20), (.19, 2.38))): n = max(7, int(round(2 * np.pi * r / .42))); q = lf([(0, -r * .80, z + .05), (0, -r * .98, z - .05), (0, -r * 1.09, z - .28), (0, -r * 1.13, z - .52)], [.12, .27, .25, .03], 30, nu=9, nv=7, col=(STR[2], STR[1], STR[0]) if i % 2 else (hexc('#fff0c0'), STR[2], STR[1]), m='silk'); o += [q.rot('z', a * 360 / n + (180 / n) * (i % 2)) for a in range(n)]
    b = np.linspace(0, 2 * np.pi, 73); o += [tube(np.c_[np.cos(b) * .80, np.sin(b) * .80, 1.80 + .02 * np.sin(b * 9)], .026, 8, 'silk').tint(lin(CORAL)), swell([(0, 0, 2.2), (.02, 0, 2.6), (0, 0, 2.86)], [.045, .036, .026], (PLUM, CORAL), n=20, k=9), bud(.07, .20, RC, lamp=False).mv(0, 0, 2.84)]
    return join(o + [lf([(0, -.05, .02), (0, -.25, .06), (0, -.52, .02)], [.02, .05, .004], 24, nu=8, nv=3, col=STR, m='silk').mv(0, -1.02, 0).rot('z', a * 360 / 17 + 7 * (a % 3)) for a in range(17)])
@neo('LotusBelt', 'Ground', 'แนวกอบัวริมน้ำ 8 เมตร')
def s_belt(st):
    """eight metres of lotus along a shore: a quiet field of flat plates outside, tall leaves, flowers and buds towards the bank"""
    from .assets import NEO
    g = np.random.default_rng(15); a, b = NEO['LotusPads'](st), NEO['LotusFlower'](st); o = []
    for i, (x, y, k) in enumerate(((-2.9, .10, 1.15), (-.8, .25, 1.3), (1.3, -.05, 1.15), (3.1, .20, 1.05))): o.append(a.sc(k).rot('z', i * 77).mv(x, y, 0))
    for i, (x, y, k) in enumerate(((-3.2, 1.0, 1.0), (-1.0, 1.0, 1.15), (1.2, .95, 1.1), (2.9, 1.0, 1.0))): o.append(b.sc(k).rot('z', i * 60).mv(x, y, 0))
    return join(o)
# ------------------------------------------------------------------ three more rows of lanterns: the design of s_fest in other dyes
def _lrow(name, thai, turn, sat, val):
    @neo(name, 'Festival and craft', thai, hang=True, module='6 m along x')
    def f(st):
        from .assets import NEO; return dye(NEO['LanternString'](st), turn, sat, val)
_lrow('LanternString_B', 'สายโคมล้านนา ข', 140, .95, 1.); _lrow('LanternString_C', 'สายโคมล้านนา ค (แดงขาว)', 212, .90, 1.05); _lrow('LanternString_D', 'สายโคมล้านนา ง (เหลืองชมพู)', -58, .95, 1.05)
