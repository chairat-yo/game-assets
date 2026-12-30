"""stylish set: street furniture and market things, own designs (STYLISH.md). Things of the street are plants of the lantern city: reeds, buds, leaves; market things are big, clear shapes"""
import numpy as np, math
from .geo import *
from .neo import *
from .assets import neo
from .a_chedi import orientto
from .s_hero import ogee, door
from .s_place import heap, greens, rosette, sprig, xyz, path3, ogwin
from .s_wat import TEAK, face
from .s_city import out, wall, pane, strip, WARM, SOFT
from .s_vehicle import BM, eye, seat
GN = (DEEP, TEAL, CELADON); RC = (LACQ, RED, CORAL); PK = (hexc('#c9335c'), hexc('#f0668a'), BLUSH); YE = (hexc('#ffd21f'), hexc('#fff0a8')); PUR = (hexc('#7a3fa0'), hexc('#b98ad0')); LIME = (hexc('#7fae4a'), hexc('#c8dc78')); BL = hexc('#8fa0c8')
def hangk(p, r, top, tails=5): p = np.asarray(p, float); return khom(r, r * 2., tails=tails, L=r * 1.4).mv(*p) + tube([p + [0, 0, r * 2.4], [p[0], p[1], top]], max(.004, r * .03), 5, 'aurum')
def bud(r, h, col, n=6, off=0, open_=.0, lamp=True, nu=18, nv=11):
    """closed lotus bud on z = 0"""
    o = [ringpetals(n, off, r * .18, ((0, 0), (r * .62, h * .16), (r * .74, h * .42), (r * (.42 + open_), h * .78), (r * (-.10 + open_ * 2), h)), r * 3.4 / n, 40, col, (CREAM, dim(CORE, .6)), r * .05, rim=r * .035, nu=nu, nv=nv, folds=1)]
    return join(o + ([paint(revolve([(r * .12, h * .02), (r * .55, h * .2), (r * .60, h * .45), (r * .25, h * .82), (.004, h * .95)], 28 if nu > 12 else 12, m='lumen'), dim(AMBER, .7), dim(CORE, .8), dim(AMBER, .6))] if lamp else []))
def foot(r, h=.05, c=GN[:2], n=9): return scalloped(r, 0, h, n, .07, c)
# ------------------------------------------------------------------ lines, lamps, signs
@neo('PowerPole')
def s_pp(st):
    """three reeds grown together; near the top they let go and each ends in lotus buds that hold the wires"""
    o = [foot(.42, .10, (PLUM, CORAL)), swell([(0, 0, .05), (.03, 0, 2.2), (-.03, 0, 4.6), (0, 0, 6.6)], [.17, .125, .115, .10], (PLUM, CORAL), n=60, k=15, ribs=3), hoop(.13, 6.3, .02, n=24), hoop(.135, 5.9, .02, n=24)]
    for x, z, c in ((-1.0, 7.9, 1), (0, 8.55, 0), (1.0, 7.9, 1)): o += [swell([(0, 0, 6.2), (x * .25, 0, 7.0), (x * .8, 0, 7.35), (x, 0, z)], [.075, .06, .046, .034], (CORAL, BLUSH), n=34, k=10), bud(.13, .30, (GN, RC)[c]).mv(x, 0, z - .02)]
    return join(o + [swell([(0, 0, 5.1), (0, -.5, 5.7), (0, -1.0, 5.75), (0, -1.1, 5.55)], [.05, .035, .024, .012], (CORAL, BLUSH), n=28, k=9), khom(.17, .34, tails=5, L=.26).mv(0, -1.1, 5.10)])
@neo('PowerPolePlain')
def s_ppp(st):
    """one bare reed with a slow sway; its tip opens like a young fern into three tendrils that hold the wires at the same places as the big pole. No lamp"""
    o = [foot(.34, .08, (DEEP, TEAL)), swell([(0, 0, .04), (-.05, 0, 1.9), (.05, 0, 4.4), (0, 0, 6.5), (0, 0, 8.48)], [.135, .10, .092, .070, .034], (DEEP, TEAL, CELADON), n=70, k=14, ribs=4), bud(.12, .30, GN).mv(0, 0, 8.53)]
    for z, r in ((1.5, .118), (3.3, .108), (5.1, .098), (6.45, .086)): o.append(hoop(r, z, .014, n=24).mv(float(np.interp(z, [0, 1.9, 4.4, 6.5], [0, -.05, .05, 0])), 0, 0))
    for e in (-1, 1): o += [swell([(0, 0, 6.35), (e * .10, 0, 7.05), (e * .42, 0, 7.46), (e * .82, 0, 7.44), (e * 1.0, 0, 7.62), (e * 1.0, 0, 7.88)], [.052, .050, .042, .036, .032, .028], (TEAL, CELADON), n=44, k=10), bud(.11, .27, RC).mv(e * 1.0, 0, 7.88), swell([(e * .40, 0, 7.45), (e * .62, 0, 7.30), (e * .66, 0, 7.10), (e * .52, 0, 7.02), (e * .47, 0, 7.13), (e * .55, 0, 7.18)], [.026, .022, .019, .016, .012, .007], (TEAL, CELADON), n=36, k=8)]
    return join(o)
@neo('CableSpan')
def s_cs(st):
    """12 m between two poles: three vines twisted together, small lamps and leaves grow on them"""
    x = np.linspace(-6, 6, 141); z = -.95 * (1 - (x / 6) ** 2); o = []; e = np.clip(1 - (np.abs(x) / 6) ** 10, 0, 1)
    for k, c in enumerate((TEAL, PLUM, CORAL)): f = x * 2.1 + k * 2.094; o.append(tube(np.c_[x, np.sin(f) * .045 * e, z + np.cos(f) * .045 * e], .014, 6, 'glaze').tint(lin(c)))
    for i, X in enumerate(np.linspace(-5.1, 5.1, 9)): Z = -.95 * (1 - (X / 6) ** 2); o.append(khom(.062, .125, tails=3, L=.075).mv(X, 0, Z - .24) if i % 2 == 0 else join([petal([(0, 0, 0), (s * .06, -.02, -.05), (s * .15, -.03, -.08), (s * .23, -.03, -.14)], [.01, .05, .045, .004], 24, side=(0, s, 0), nu=10, nv=7, t=.006, out_=GN[1:], in_=GN[1:], rim=.004, bead=False, m='celadon', flute=0) for s in (-1, 1)]).mv(X, 0, Z - .04)); o += [tube([(X, 0, Z - .09), (X, 0, Z)], .004, 4, 'aurum')] if i % 2 == 0 else []
    return join(o)
@neo('StreetLampLanna')
def s_sll(st):
    """a fern that unrolls to both sides; a khom hangs in each curl"""
    o = [foot(.34, .09), collar(.13, .08, .22, 8, GN[:2]), swell([(0, 0, .05), (.02, 0, 1.5), (0, 0, 3.0), (0, 0, 4.0)], [.085, .062, .055, .045], GN, n=50, k=13, ribs=4), bud(.09, .30, RC).mv(0, 0, 4.35)]; o.append(tube([(0, 0, 3.9), (0, 0, 4.36)], .032, 9, 'glaze').tint(lin(CELADON)))
    for s in (-1, 1): t = np.linspace(0, 1, 60); a = np.radians(150 - 560 * t); r = .40 * (1 - t) ** 1.0 + .05; c = np.array([s * .60, 0, 4.02]); C = c + np.c_[np.cos(a) * r * s, 0 * t, np.sin(a) * r]; P = np.r_[[(0, 0, 3.35), (s * .06, 0, 3.72)], C[::4]]; o += [swell(P, np.linspace(.045, .012, len(P)), GN, n=110, k=9, m='celadon'), hangk((s * .92, 0, 3.12), .155, 3.86)] + [petal([(0, 0, 0), (s * .04, 0, .09), (s * .13, 0, .15), (s * .22, 0, .14)], [.01, .045, .04, .003], 24, side=(0, s, 0), nu=10, nv=7, t=.007, out_=GN[1:], in_=GN[1:], rim=.005, bead=False, m='celadon', flute=0).mv(s * .03, 0, z) for z in (1.6, 2.5)]
    return join(o)
@neo('StreetLampPlain')
def s_slp(st):
    """a tall reed that bows over the road with one drop of light"""
    return join([foot(.36, .10), collar(.13, .09, .26, 8, GN[:2]), swell([(0, 0, .05), (0, .03, 2.4), (0, 0, 4.8), (0, -.45, 6.4), (0, -1.25, 6.95), (0, -1.85, 6.55)], [.095, .072, .058, .045, .032, .014], GN, n=90, k=13, ribs=4), petal([(0, -1.62, 6.86), (0, -1.85, 6.72), (0, -2.02, 6.35), (0, -2.10, 6.02)], [.05, .20, .18, .01], 60, side=(1, 0, 0) if False else (-1, 0, 0), nu=20, nv=13, t=.012, out_=GN[1:], in_=(CREAM, CREAM), rim=.009, m='celadon', bead=False), paint(revolve([(.004, 5.86), (.085, 5.96), (.125, 6.12), (.10, 6.32), (.03, 6.50), (.004, 6.55)], 30, m='lumen'), dim(CORE, 1.), dim(LIGHT, .9), dim(AMBER, .7)).mv(0, -1.86, 0)] + [petal([(0, 0, 0), (s * .10, 0, .30), (s * .26, 0, .52), (s * .46, 0, .54)], [.02, .09, .08, .004], 24, side=(0, s, 0), nu=14, nv=9, t=.010, out_=GN[1:], in_=GN[1:], rim=.007, bead=False, m='celadon').mv(s * .05, 0, z) for s, z in ((1, 1.7), (-1, 2.5))])
@neo('TrafficSignals')
def s_ts(st):
    """three fruits on one bough: the red, the amber and the green"""
    o = [foot(.34, .10), swell([(0, 0, .05), (.05, 0, 2.2), (0, 0, 4.2), (.5, 0, 5.35), (1.7, 0, 5.75), (3.0, 0, 5.62), (3.5, 0, 5.40)], [.10, .080, .070, .056, .045, .034, .014], GN, n=100, k=13, ribs=4)]
    def fruit(c, on): return join([paint(ball(1., 20, 13, 'lumen').sc(.155, .155, .165), dim(c, .9 if on else .22), dim(c, 1.0 if on else .3)), petal([(0, .02, .20), (0, -.13, .17), (0, -.21, .05), (0, -.29, .02)], [.05, .14, .13, .01], 52, side=(-1, 0, 0), nu=14, nv=11, t=.010, out_=GN[:2], in_=GN[:2], rim=.007, m='celadon', bead=False), ringpetals(5, 36, .02, ((0, .20), (.07, .185), (.13, .13), (.17, .10)), .07, 30, GN[:2], GN[1:], .008, rim=.005, nu=9, nv=7, folds=1, m='celadon')])
    R, A, G = hexc('#ff3b30'), hexc('#ffb020'), hexc('#38d67a')
    for x, zt, c, on in ((2.1, 5.72, R, True), (2.65, 5.68, A, False), (3.2, 5.55, G, False)): o += [fruit(c, on).mv(x, 0, zt - .52), tube([(x, 0, zt - .34), (x, 0, zt)], .012, 6, 'aurum')]
    for z, c, on in ((3.15, R, True), (2.72, A, False), (2.29, G, False)): o += [fruit(c, on).sc(.88).mv(0, -.30, z), tube([(0, -.05, z + .22), (0, -.20, z + .24), (0, -.30, z + .16)], .014, 6, 'aurum')]
    return join(o)
@neo('RoadSignSet')
def s_rs(st):
    """signs as lily pads and petals on stalks: round, eight-sided, leaning leaf, arrow leaf"""
    def stalk(h, x): return swell([(x, .05, 0), (x + .03, .05, h * .5), (x, .05, h)], [.04, .028, .024], GN, n=20, k=9) + foot(.16, .05).mv(x, .05, 0)
    def disc(r, c, n=48): return join([paint(revolve([(.004, .02), (r * .92, .012), (r, 0), (r * .92, -.012), (.004, -.02)][::-1], n, 0, 0, 0, 'glaze').rot('x', 90), *c), hoop(r, 0, .016, n=n).rot('x', 90)])
    o = [stalk(2.0, -2.3), disc(.31, RC[:2]).mv(-2.3, 0, 2.3), disc(.22, (CREAM, IVORY)).mv(-2.3, -.025, 2.3), stalk(2.0, -1.2)]
    c = np.radians(np.arange(8) * 45 + 22.5); q = np.c_[np.cos(c) * .34, 0 * c, np.sin(c) * .34]; o += [face(ngon(q + [-1.2, -.02, 2.3], 'glaze'), (0, -1, 0)).tint(lin(RED)), face(ngon(q + [-1.2, .02, 2.3], 'glaze'), (0, 1, 0)).tint(lin(LACQ)), tube(np.r_[q, q[:1]] + [-1.2, 0, 2.3], .018, 7, 'aurum'), sweep(np.array([(-1.36, -.035, 2.3), (-1.04, -.035, 2.3)]), rect(.07, .012, .003), 'glaze').tint(lin(IVORY))]
    o += [stalk(1.9, -.1), petal([(-.1, 0, 1.88), (-.1, -.03, 2.1), (-.1, 0, 2.35), (-.1, .0, 2.66)], [.33, .30, .18, .02], 14, t=.028, out_=(SAFF, hexc('#ffc84a')), in_=(TEAL, TEAL), rim=.017, flute=0), paint(ball(.05, 10, 6), PLUM, PLUM).mv(-.1, -.05, 2.02), swell([(-.1, -.06, 2.16), (-.1, -.05, 2.42)], [.028, .012], (PLUM, PLUM), n=8, k=7)]
    o += [stalk(2.45, 1.9)] + [strip([(1.9 - s * .75, 0, z), (1.9, -.03, z + .03), (1.9 + s * .55, -.02, z), (1.9 + s * 1.02, 0, z - .02)], [.15, .17, .19, .02], .03, c_, (CREAM, CREAM), side=(0, 0, 1), rim=.014, n=40) for s, z, c_ in ((1, 2.32, (INDIGO, BL)), (-1, 1.90, (TEAL, CELADON)))]; return join(o)
@neo('Bollard')
def s_bol(st):
    """a lotus bud on a short stem; every one glows a little"""
    return join([foot(.12, .05, (PLUM, CORAL), 7), swell([(0, 0, .04), (0, 0, .35), (0, 0, .68)], [.060, .042, .038], (PLUM, CORAL), n=20, k=11), bud(.105, .33, (CORAL, BLUSH, CREAM)).mv(0, 0, .67)])
@neo('Barrier')
def s_bar(st):
    """a lacquer wave between two leaves"""
    x = np.linspace(-.95, .95, 49); o = [strip(np.c_[x, .02 * np.sin(x * 4), z + .09 * np.sin(x * 5.2 + p)], .085, .035, c, c[::-1], side=(0, 0, 1), rim=.014, n=60) for z, p, c in ((.92, 0, (RED, CORAL, RED)), (.62, 1.6, (CREAM, IVORY, CREAM)), (.32, 3.2, (RED, CORAL, RED)))]
    for s in (-1, 1): o += [swell([(s * .78, .28, 0), (s * .80, .06, .4), (s * .76, .0, 1.05)], [.030, .028, .022], (PLUM, CORAL), n=20, k=9), swell([(s * .78, -.28, 0), (s * .80, -.10, .3), (s * .77, -.0, .75)], [.030, .028, .020], (PLUM, CORAL), n=20, k=9)]
    return join(o + [khom(.055, .11, tails=0).mv(s * .76, 0, 1.05) for s in (-1, 1)])
# ------------------------------------------------------------------ boxes that are creatures and fruit
def BELLY_():
    pr = resample(catmull(np.array([(.20, 0, .58), (.285, 0, .74), (.28, 0, .94), (.235, 0, 1.10), (.20, 0, 1.20)]), 8), 60); u, f = np.linspace(0, 1, 15), np.linspace(0, 2 * np.pi, 57); A = .82 * u[:, None] * np.cos(f)[None]; Z = .815 + .225 * u[:, None] * np.sin(f)[None]; R = np.interp(Z, pr[:, 2], pr[:, 0]) + .012 * np.sqrt(np.clip(1 - u[:, None] ** 4, 0, 1)) + .002; g = grid(np.stack([np.sin(A) * R, -np.cos(A) * R, Z], -1), 'glaze'); g = g if normals(g)[:, 1].sum() < 0 else g.flip(); return paint(g, CREAM, IVORY)
def budskin():
    """three petals of one bud, edge to edge; two of them meet at the front"""
    pr = resample(catmull(np.array([(.09, 0, .555), (.20, 0, .61), (.285, 0, .78), (.28, 0, .98), (.21, 0, 1.17), (.12, 0, 1.28)]), 10), 46); u = np.linspace(0, 1, 46); hw = np.radians(59.2) * np.interp(u, [0, .70, .86, 1], [1, 1, .80, .10]); v = np.linspace(-1, 1, 41); A = hw[:, None] * v[None]; puff = 1 + .035 * (1 - np.abs(v) ** 3)[None] * np.sin(np.pi * np.clip(u, 0, 1))[:, None]; R = pr[:, 0][:, None] * puff + .060 * sstep(.76, 1., u)[:, None] ** 1.3; P = np.stack([np.sin(A) * R, -np.cos(A) * R, np.repeat(pr[:, 2][:, None], 41, 1)], -1); g = sheet(P, .016, (LACQ, RED, RED), (PLUM, PLUM), rim=.0095, edges='u1v'); n = normals(g)[:46 * 41]; g = g if (n * (P.reshape(-1, 3) * [1, 1, 0])).sum() > 0 else sheet(P[:, ::-1], .016, (LACQ, RED, RED), (PLUM, PLUM), rim=.0095, edges='u1v'); return join([g.rot('z', q) for q in (60, 180, 300)])
@neo('PostBox')
def s_post(st):
    """a red lacquer bud on a stem: three petals close over the letters, the slot looks out where two of them meet, a small umbrella keeps the rain off"""
    o = [foot(.24, .05, (PLUM, CORAL), 8), swell([(0, 0, .04), (.02, 0, .3), (0, 0, .60)], [.055, .036, .07], (PLUM, CORAL), n=16, k=12), paint(revolve([(.05, .55), (.20, .61), (.275, .78), (.27, .98), (.20, 1.18), (.10, 1.30), (.02, 1.34)], 56, m='glaze'), hexc('#7c1420'), LACQ), budskin()]
    t = np.linspace(0, 2 * np.pi, 41); sl = lambda k, d: np.c_[(.115 + k) * np.clip(np.cos(t) * 1.35, -1, 1), np.full(41, d), .99 + (.026 + k) * np.sin(t) - .0]; bx = grid(np.stack([sl(.030, -.20), sl(.028, -.318), sl(.018, -.330), sl(.0, -.322), sl(-.002, -.27)]), 'glaze'); bx = bx if normals(bx)[41 * 1:41 * 2, 1].sum() < 0 else bx.flip(); o += [paint(bx, LACQ, RED, by=np.repeat([0, 1, 1, .5, 0], 41)), orientto(ngon(sl(.0, -.300)[:-1], 'glaze'), (0, -1, 0)).tint(lin(NIGHT) * .4), tube(sl(.006, -.332), .0105, 8, 'aurum')]
    e = paint(box(.17, .012, .115, .005, 'glaze', True), CREAM, IVORY) + tube([(-.078, -.010, .106), (0, -.010, .050), (.078, -.010, .106)], .0045, 6, 'aurum') + tube([(-.082, -.009, .004), (.082, -.009, .004), (.082, -.009, .111), (-.082, -.009, .111), (-.082, -.009, .004)], .004, 6, 'aurum'); o.append(e.sc(.82, 1, .82).rot('x', 7).mv(0, -.312, .74))
    return join(o + [umbrella(.30, .115, 12, (PLUM, LACQ, CORAL), (CREAM, BLUSH), t=.010, rim=.010, finial=1.0, m='silk', nr=9, stem=False).mv(0, 0, 1.315)])
@neo('PostBoxPillar')
def s_postpillar(st):
    """a letter for a giant: one sheet of red lacquer rolled up and stood on end, its loose edge curls away beside the slot, a gold cord is tied round it and a folded paper bird waits on top"""
    n = 120; u = np.linspace(0, 1, n); a = np.radians(-128 + 560 * u); r = .150 + .055 * u + .055 * sstep(.955, 1., u); zt = 1.10 + .13 * np.sin(u * 2.2 * math.pi - .6) * u + .05 * (1 - u); h = np.linspace(0, 1, 15); P = np.stack([np.stack([np.sin(a) * r * (1 - .05 * math.sin(k * math.pi)), -np.cos(a) * r * (1 - .05 * math.sin(k * math.pi)), .06 + (zt - .06) * k], -1) for k in h], 1)
    g = sheet(P, .012, (LACQ, RED, RED), (CREAM, IVORY), rim=.008, edges='uv'); out = (normals(g)[:n * 15] * (P.reshape(-1, 3) * [1, 1, 0])).sum() > 0; o = [foot(.27, .06, (PLUM, CORAL), 8), g if out else sheet(P[:, ::-1], .012, (LACQ, RED, RED), (CREAM, IVORY), rim=.008, edges='uv')]
    t = np.linspace(0, 2 * np.pi, 41); sl = lambda k, d: np.c_[(.105 + k) * np.clip(np.cos(t) * 1.35, -1, 1), np.full(41, d), .90 + (.022 + k) * np.sin(t)]; bx = grid(np.stack([sl(.026, -.155), sl(.024, -.232), sl(.015, -.243), sl(.0, -.236), sl(-.002, -.19)]), 'glaze'); bx = bx if normals(bx)[41:82, 1].sum() < 0 else bx.flip(); o += [paint(bx, LACQ, RED, by=np.repeat([0, 1, 1, .5, 0], 41)), orientto(ngon(sl(.0, -.215)[:-1], 'glaze'), (0, -1, 0)).tint(lin(NIGHT) * .4), tube(sl(.005, -.245), .0095, 8, 'aurum')]
    R = lambda z: .213 * (1 - .05 * math.sin((z - .06) / 1.05 * math.pi)) + .004
    o += [tube(np.c_[np.sin(t) * R(z), -np.cos(t) * R(z), np.full(41, z)], .010, 7, 'aurum') for z in (.505, .530)]; y = -R(.52) - .014
    for e in (-1, 1): o += [tube(spline([(0, y, .52), (e * .06, y - .03, .57), (e * .125, y - .025, .555), (e * .11, y - .02, .50), (0, y, .515)], 26), .0085, 7, 'aurum'), tube(spline([(0, y, .52), (e * .03, y - .012, .44), (e * .055, y + .004, .36), (e * .045, y + .002, .30)], 16), .0075, 7, 'aurum'), revolve([(.003, -.045), (.017, -.035), (.012, -.010), (.006, .004)], 12, m='aurum').mv(e * .045, y + .002, .30)]
    o.append(revolve([(.003, -.02), (.021, -.012), (.021, .012), (.003, .02)], 14, m='aurum').mv(0, y - .012, .518))
    q = lambda A, B, C: (lambda f: sheet(f, .006, (IVORY, CREAM), (BLUSH, CREAM), rim=.004, bead=False) if False else sheet(f, .006, (IVORY, CREAM), (BLUSH, CREAM), rim=.004))(np.stack([np.stack([np.asarray(A) * (1 - k) + (np.asarray(B) * (1 - w) + np.asarray(C) * w) * k for w in np.linspace(0, 1, 5)]) for k in np.linspace(.04, 1, 7)]))
    B = [q((0, -.16, .10), (0, .02, 0), (.045, .02, .075)), q((0, -.16, .10), (-.045, .02, .075), (0, .02, 0)), q((0, .20, .11), (.045, .02, .075), (0, .02, 0)), q((0, .20, .11), (0, .02, 0), (-.045, .02, .075)), q((.24, .04, .17), (.03, -.07, .07), (.03, .08, .07)), q((-.24, .04, .17), (-.03, .08, .07), (-.03, -.07, .07))]
    o += [join(B).rot('z', 14).mv(0, 0, 1.225), tube([(0, 0, 1.06), (0, 0, 1.245)], .006, 7, 'aurum'), paint(revolve([(.145, 1.02), (.10, 1.055), (.004, 1.07)], 30, m='glaze', cap=False), LACQ, RED)]
    return join(o)
@neo('LitterBin')
def s_bin(st):
    """two bottle gourds that share a leaf; the mouths are round and dark"""
    o = [scalloped(1, 0, .05, 14, .05, GN[:2]).sc(.70, .27, 1)]
    for s, c in ((-1, (TEAL, CELADON)), (1, (SAFF, hexc('#ffd98a')))): o += [paint(revolve([(.14, .05), (.215, .18), (.235, .38), (.20, .58), (.155, .70), (.165, .80), (.15, .90), (.05, .96), (.004, .97)], 44, 10, .02, 0, 'glaze'), *c).mv(s * .34, 0, 0), hoop(.105, 0, .016, n=30).rot('x', 82).mv(s * .34, -.150, .80), paint(revolve([(.004, 0), (.10, 0)], 26, m='glaze', cap=False), NIGHT, NIGHT).rot('x', 82).mv(s * .34, -.152, .80), hoop(.160, .70, .010, n=36).mv(s * .34, 0, 0), swell([(s * .34, 0, .94), (s * .32, 0, 1.0), (s * .22, .01, 1.05)], [.024, .018, .010], GN, n=14, k=8)]
    return join(o + [petal([(0, .02, .96), (-.12, .0, 1.07), (-.34, -.04, 1.10), (-.56, -.06, 1.0)], [.03, .13, .15, .01], 24, side=(0, -1, 0) if False else (0, 1, 0), nu=16, nv=11, t=.010, out_=GN[1:], in_=GN[:2], rim=.007, m='celadon', bead=False), petal([(0, .02, .96), (.12, .0, 1.05), (.32, -.04, 1.06), (.52, -.06, .97)], [.03, .12, .14, .01], 24, side=(0, -1, 0), nu=16, nv=11, t=.010, out_=GN[1:], in_=GN[:2], rim=.007, m='celadon', bead=False)])
@neo('Hydrant')
def s_hyd(st):
    """a stout coral bud with two snub noses"""
    o = [foot(.22, .06, (PLUM, LACQ), 8), paint(revolve([(.12, .05), (.13, .2), (.155, .42), (.150, .56), (.10, .70), (.03, .78), (.004, .79)], 40, 6, .05, 0, 'glaze'), LACQ, CORAL, BLUSH), collar(.145, .05, .14, 7), hoop(.156, .52, .014, n=30), revolve([(.03, .76), (.045, .80), (.02, .84), (.004, .87)], 14, m='aurum')] + [paint(revolve([(.075, .12), (.065, .17), (.075, .20), (.07, .225), (.004, .235)], 20, m='glaze'), CORAL, BLUSH).rot('x', 90).rot('z', a).mv(0, 0, .42) for a in (90, 270, 0)] + [hoop(.076, .20, .009, n=20).rot('x', 90).rot('z', a).mv(0, 0, .42) for a in (90, 270, 0)]; return join(o)
@neo('PhoneBooth')
def s_phone(st):
    """one tall khom to stand in: seven sides of paper, the eighth left open under a gilt arch; the telephone hangs inside on the far side"""
    o = [scalloped(.60, 0, .07, 10, .06, (LACQ, CORAL))]; lv = ((.38, .07), (.53, .50), (.53, 1.72), (.38, 2.14)); V = [[xyz(j * 45 + 22.5, r, z) for j in range(8)] for r, z in lv]
    for i in range(3):
        for j in range(8):
            if j == 7: continue                                                # az 0: the open side
            A, B, C_, D_ = V[i][j], V[i][(j + 1) % 8], V[i + 1][(j + 1) % 8], V[i + 1][j]; u = np.linspace(0, 1, 5)[:, None, None]; w = np.linspace(0, 1, 4)[None, :, None]; P = (A * (1 - w) + B * w) * (1 - u) + (D_ * (1 - w) + C_ * w) * u; g = grid(P, 'lumen'); c = P.mean((0, 1)) * [1, 1, 0]; g = g if (normals(g) @ c).sum() > 0 else g.flip(); by = np.clip((g.v[:, 2] - .07) / 2.07, 0, 1); o.append(paint(g, dim(AMBER, .5), dim(LIGHT, .6), dim(CORE, .55), by=by)); g2 = grid(P * [.985, .985, 1], 'lumen'); g2 = g2 if (normals(g2) @ c).sum() < 0 else g2.flip(); o.append(paint(g2, dim(AMBER, .5), dim(CORE, .7), dim(CORE, .6), by=by))
    o += [tube([V[i][j], V[i][(j + 1) % 8]], .017, 6, 'aurum') for i in range(4) for j in range(8) if j != 7 or i == 3] + [tube([V[i][j], V[i + 1][j]], .017, 6, 'aurum') for i in range(3) for j in range(8)]
    q = catmull(np.array([(-.203, 0, 1.18), (-.196, 0, 1.44), (-.150, 0, 1.68), (-.050, 0, 1.86), (0, 0, 2.02), (.050, 0, 1.86), (.150, 0, 1.68), (.196, 0, 1.44), (.203, 0, 1.18)]), 6); f = np.interp(q[:, 2], [.50, 1.72, 2.14], [.490, .490, .351]) + .004; o += [sweep(np.c_[q[:, 0], -f, q[:, 2]], circ(.017, 8), 'aurum', up=(0, 1, 0))] + [petal([(s * .30, -.52, 2.10), (s * .27, -.56, 1.75), (s * .25, -.57, 1.25), (s * .33, -.56, .85)], [.02, .10, .085, .02], 30, side=(0, 1, 0) if s < 0 else (0, -1, 0), nu=26, nv=9, t=.012, out_=(CORAL, LACQ), in_=(BLUSH, BLUSH), rim=.009, m='silk', bead=False) for s in ()]
    o += [paint(box(.25, .10, .34, .025, 'glaze'), INDIGO, BL).mv(0, .425, 1.32), paint(box(.17, .02, .09, .008, 'glaze'), CREAM, IVORY).mv(0, .37, 1.26), swell([(-.075, .345, 1.36), (-.05, .325, 1.405), (.05, .325, 1.405), (.075, .345, 1.36)], [.028, .017, .017, .028], (CREAM, IVORY), n=20, k=9), tube(catmull([(-.09, .36, 1.30), (-.12, .33, 1.10), (-.04, .33, 1.02), (.04, .36, 1.12), (.05, .38, 1.17)], 8), .007, 6, 'glaze').tint(lin(INDIGO)), khom(.10, .20, tails=3, L=.10).mv(0, .05, 1.80), tube([(0, .05, 2.0), (0, .05, 2.2)], .005, 5, 'aurum')]
    o += [umbrella(.64, .21, 12, RC, (CREAM, CREAM), t=.012, rim=.014, stem=False, finial=1.2, lip=.06).mv(0, 0, 2.15), khom(.07, .14, tails=3, L=.1).mv(-.50, -.42, 1.72), tube([(-.50, -.42, 1.90), (-.50, -.42, 2.19)], .004, 5, 'aurum')]; return join(o)
@neo('SpiritHouse')
def s_sph(st):
    """a small shrine as a lotus on a stem: the open bud shelters a lit empty seat, a tray for flowers in front"""
    o = [scalloped(.40, 0, .06, 9, .07, (PLUM, CORAL)), swell([(0, 0, .05), (0, 0, .4), (0, 0, .95)], [.10, .055, .09], (PLUM, CORAL), n=26, k=13, ribs=4), scalloped(.355, .95, 1.01, 11, .07, (LACQ, CORAL)), ringpetals(9, 20, .16, ((0, .80), (.10, .84), (.20, .92), (.29, 1.0)), .13, 34, (TEAL, CELADON), (CREAM, CREAM), .012, rim=.007, nu=14, nv=9), ringpetals(7, 25.7, .11, ((0, 1.01), (.13, 1.12), (.16, 1.32), (.06, 1.56), (-.07, 1.76)), .155, 44, (LACQ, CORAL, BLUSH), (CREAM, dim(CORE, .7)), .012, rim=.009, bad=(2, 3, 4), nu=20, nv=13).rot('z', -25.7 - 3 * 360 / 7), paint(revolve([(.10, 1.02), (.13, 1.10), (.12, 1.30), (.05, 1.50), (.004, 1.56)], 26, m='lumen'), dim(AMBER, .6), dim(CORE, .9), dim(AMBER, .7)).mv(0, .05, 0), revolve([(.05, 1.68), (.035, 1.76), (.05, 1.82), (.02, 1.90), (.004, 2.02)], 18, m='aurum')]
    o += [scalloped(.16, 1.03, 1.055, 9, .08, (CREAM, IVORY)).mv(0, -.25, 0), paint(box(.20, .14, .05, .015, 'glaze', True).mv(0, -.03, 1.01), LACQ, CORAL), paint(revolve([(.03, 0), (.034, .03), (.016, .045), (.004, .05)], 14, m='aurum'), IVORY, IVORY).mv(-.10, -.20, 1.055), *[join([paint(revolve([(.006, 0), (.005, .06), (.001, .062)], 8, m='silk'), CREAM, IVORY), revolve([(.001, .062), (.0045, .070), (.0005, .088)], 8, m='glow')]).mv(x_, -.17, 1.055) for x_ in (.08, .11)]] + [rosette(.035, c, YE).mv(x, -.29, 1.058) for x, c in ((-.05, PK), (.05, (SAFF, hexc('#ffb52e'), hexc('#ffe08a'))), (0, (CREAM, IVORY, IVORY)))]; return join(o)
@neo('VendingFridge')
def s_vf(st):
    """a jar of ice light: the drinks stand inside like fireflies"""
    o = [foot(.33, .05, (INDIGO, BL), 9)]; a = np.radians(np.linspace(-90 + 62, 270 - 62, 41)); L = [(.26, .05), (.30, .14), (.31, 1.45), (.27, 1.62)]; P = np.stack([np.c_[np.cos(a) * r, np.sin(a) * r, np.full(41, z)] for r, z in L]); s = sheet(P, .035, (INDIGO, BL), (IVORY, IVORY), rim=.016); s = s if (normals(s)[:164] * (s.v[:164] * [1, 1, 0])).sum() > 0 else sheet(P[:, ::-1], .035, (INDIGO, BL), (IVORY, IVORY), rim=.016); o += [s, paint(revolve([(.27, 1.60), (.29, 1.66), (.20, 1.76), (.05, 1.80), (.004, 1.81)], 40, 10, .03, 0, 'glaze'), INDIGO, BL), revolve([(.05, 1.79), (.03, 1.83), (.05, 1.87), (.004, 1.93)], 16, m='aurum')]
    b = np.radians(np.linspace(-28, 208, 31)); g = grid(np.stack([np.c_[np.cos(b) * .262, np.sin(b) * .262, np.full(31, z)] for z in (.10, 1.60)]), 'lumen'); g = g if (normals(g) * (g.v * [1, 1, 0])).sum() < 0 else g.flip(); o.append(paint(g, dim(CORE, .7), dim(CORE, .9)))
    for i, z in enumerate((.12, .50, .88, 1.26)): o.append(paint(revolve([(.004, z), (.255, z), (.255, z + .014), (.004, z + .014)], 30, m='glaze'), IVORY, IVORY)); o += [paint(revolve([(.028, 0), (.032, .04), (.030, .14), (.012, .19), (.012, .23), (.004, .235)], 10, m='glaze'), *((CORAL, BLUSH), (SAFF, YE[1]), (TEAL, CELADON), PUR)[(i + j) % 4]).mv(math.sin(t) * .19, -math.cos(t) * .19, z + .015) for j, t in enumerate(np.radians([-52, -26, 0, 26, 52]))]
    c = np.radians(np.linspace(-90 - 60, -90 + 60, 17)); d = grid(np.stack([np.c_[np.cos(c) * .300, np.sin(c) * .300, np.full(17, z)] for z in (.10, 1.58)]), 'crystal'); d = d if (normals(d) * (d.v * [1, 1, 0])).sum() > 0 else d.flip(); return join(o + [d.tint(lin(hexc('#cfe8e4'))), tube([(.24, -.215, .70), (.265, -.235, .85), (.24, -.215, 1.0)], .010, 7, 'aurum')])
@neo('ACUnit')
def s_ac(st):
    """a paper fan in a lacquer shell, clamped to the wall like a snail"""
    return join([paint(box(.86, .30, .62, .10, 'glaze').mv(0, -.20, .52), CREAM, IVORY), umbrella(.25, .06, 14, (TEAL, CELADON), (CREAM, CREAM), t=.008, rim=.010, stem=False, finial=.7, scallop=0, nr=8).rot('x', 90).mv(-.10, -.355, .52), hoop(.27, 0, .016, n=44).rot('x', 90).mv(-.10, -.36, .52), swell([(.36, -.18, .30), (.46, -.14, .05), (.42, -.06, .02), (.44, -.02, .30)], [.016, .016, .016, .016], (PLUM, CORAL), n=24, k=7)] + [strip([(s * .30, -.36, .20), (s * .30, -.18, .16), (s * .30, -.02, .05)], .03, .012, (PLUM, CORAL), None, rim=.006, n=16) for s in (-1, 1)] + [paint(petal([(.22, -.36, z), (.29, -.365, z + .01), (.37, -.36, z)], [.02, .03, .004], 10, side=(0, 0, 1) if False else (0, 0, -1), nu=8, nv=5, t=.008, out_=(TEAL, CELADON), in_=(TEAL, TEAL), rim=.004, bead=False, flute=0), TEAL, CELADON) for z in (.36, .46, .56, .66)])
@neo('WaterTank')
def s_wt(st):
    """a blue pumpkin on a tripod; the rain runs in at the stalk"""
    o = [paint(revolve([(.18, .72), (.42, .78), (.55, 1.05), (.56, 1.40), (.44, 1.72), (.20, 1.86), (.10, 1.84), (.004, 1.80)], 100, 10, .10, 0, 'glaze', pw=.8), INDIGO, BL, CELADON), swell([(0, 0, 1.78), (.02, 0, 1.92), (.10, 0, 2.05), (.20, 0, 2.08)], [.05, .038, .03, .02], GN, n=20, k=9), ringpetals(5, 0, .04, ((0, 1.83), (.10, 1.86), (.20, 1.82), (.28, 1.76)), .10, 18, GN[1:], GN[1:], .010, rim=.007, nu=12, nv=9, m='celadon'), hoop(.44, .80, .02, n=60)]
    for i in range(3): o.append(swell([xyz(i * 120 + 60, .52, 0), xyz(i * 120 + 60, .50, .3), xyz(i * 120 + 60, .36, .80)], [.05, .035, .045], (PLUM, CORAL), n=18, k=10))
    return join(o + [swell([(0, -.42, .82), (0, -.55, .74), (0, -.60, .62)], [.022, .02, .018], (IVORY, IVORY), n=12, k=8, m='aurum'), hoop(.05, 0, .008, n=18).rot('x', 90).mv(0, -.56, .83)])
@neo('SatelliteDish')
def s_sat(st):
    """a morning glory that listens to the sky"""
    a = np.linspace(0, 2 * np.pi, 60, endpoint=False); L = [(.03, 0), (.10, .10), (.26, .22), (.52, .31), (.74, .36)]; P = np.stack([np.stack([np.cos(a) * r * (1 - .05 * np.abs(np.sin(a * 2.5)) * (r / .74) ** 3), np.sin(a) * r * (1 - .05 * np.abs(np.sin(a * 2.5)) * (r / .74) ** 3), np.full(60, z)], 1) for r, z in resample(np.c_[np.array(L), np.zeros(5)], 12)[:, :2]]); s = sheet(P, .014, (INDIGO, BL, BLUSH), (CREAM, BL, BLUSH), m='glaze', mi='silk', rim=.011, closed=True, edges='u1'); s = s if normals(s)[:720, 2].sum() < 0 else sheet(P[:, ::-1], .014, (INDIGO, BL, BLUSH), (CREAM, BL, BLUSH), mi='silk', rim=.011, closed=True, edges='u1'); f = join([s] + [tube(P[1:, j] + [0, 0, .006], .006, 5, 'aurum') for j in range(6, 60, 12)] + [swell([(0, 0, .06), (.01, 0, .26), (.0, 0, .46)], [.016, .012, .022], (SAFF, YE[1]), n=12, k=8), ringpetals(5, 0, .02, ((0, -.04), (.05, .0), (.09, .08), (.13, .13)), .06, 30, GN[:2], GN[1:], .008, rim=.005, nu=9, nv=7, m='celadon')])
    return join([f.rot('x', 42).mv(0, -.12, 1.42), foot(.22, .05), swell([(0, 0, .04), (.04, .05, .5), (-.03, .06, 1.0), (0, -.06, 1.38)], [.045, .032, .028, .03], GN, n=30, k=10, m='celadon')] + [petal([(0, .04, z), (s * .10, .04, z + .12), (s * .26, .02, z + .16)], [.015, .07, .005], 20, side=(0, s, 0), nu=10, nv=7, t=.007, out_=GN[1:], in_=GN[1:], rim=.005, m='celadon', bead=False) for s, z in ((1, .45), (-1, .8))])
# ------------------------------------------------------------------ seats, tables, shade
@neo('Bench')
def s_ben(st):
    """a leaf bent once for the seat and once for the back"""
    x = np.linspace(-.8, .8, 41); S = [(-.30, .40), (-.22, .455), (0, .44), (.16, .44), (.24, .54), (.29, .74), (.34, .88)]; P = np.stack([np.c_[x * (1 - .055 * max(i - 2.6, 0) ** 1.15), np.full(41, y), np.full(41, z) - (.10 * max(i - 3.4, 0) / 2.6) * np.abs(x / .8) ** 2.4] for i, (y, z) in zip(np.linspace(0, 6, 25), resample(catmull(np.c_[np.array(S), np.zeros(7)], 6), 25)[:, :2])], 1); g = sheet(P, .035, (CELADON, TEAL), (DEEP, TEAL), rim=.016, m='celadon'); g = g if normals(g)[:41 * 25, 2].sum() > 0 else sheet(P[:, ::-1], .035, (CELADON, TEAL), (DEEP, TEAL), rim=.016, m='celadon'); o = [g]
    for s in (-1, 1): o += [swell([(s * .62, -.28, 0), (s * .58, -.12, .22), (s * .60, .02, .41)], [.032, .024, .03], (PLUM, CORAL), n=16, k=9), swell([(s * .62, .34, 0), (s * .58, .22, .24), (s * .60, .10, .41)], [.032, .024, .03], (PLUM, CORAL), n=16, k=9)]
    return join(o)
@neo('PlasticStool')
def s_pst(st):
    """a bell flower turned over"""
    a = np.linspace(0, 2 * np.pi, 48, endpoint=False); L = [(.135, .43), (.125, .30), (.135, .14), (.18, .0)]; q = resample(catmull(np.c_[np.array(L), np.zeros(4)], 6), 9)[:, :2]; P = np.stack([np.stack([np.cos(a) * r * (1 + .05 * np.cos(a * 4)), np.sin(a) * r * (1 + .05 * np.cos(a * 4)), z + .10 * np.clip(1 - z / .2, 0, 1) * (np.cos(a * 4 + np.pi) * .5 + .5)], 1) for r, z in q]); s = sheet(P, .012, (CORAL, BLUSH), (CREAM, CREAM), rim=.008, closed=True, edges='u1'); s = s if (normals(s)[:432] * (s.v[:432] * [1, 1, 0])).sum() > 0 else sheet(P[:, ::-1], .012, (CORAL, BLUSH), (CREAM, CREAM), rim=.008, closed=True, edges='u1'); return s + paint(revolve([(.13, .415), (.145, .43), (.13, .445), (.004, .435)], 40, 8, .03, 0, 'glaze'), CORAL, CORAL) + hoop(.137, .43, .006, n=30)
@neo('PlasticTable')
def s_pt(st):
    """a lotus pad on its stalk"""
    return join([paint(revolve([(.02, .66), (.30, .69), (.40, .71), (.41, .73), (.39, .74), (.004, .725)], 60, 9, .03, 0, 'celadon'), DEEP, TEAL, CELADON), hoop(.40, .735, .009, n=50)] + [tube([xyz(i * 40, .03, .729), xyz(i * 40, .36, .742)], .004, 4, 'aurum') for i in range(9)] + [swell([(0, 0, .02), (.02, 0, .35), (0, 0, .69)], [.07, .035, .07], (PLUM, CORAL), n=20, k=11), scalloped(.24, 0, .035, 8, .08, (PLUM, CORAL)), khom(.045, .085, tails=0).mv(0, 0, .74)])
@neo('WoodStoolTable')
def s_wst(st):
    """a table like a seed head, three seeds to sit on"""
    o = [scalloped(.50, .70, .755, 12, .05, (TEAK[1], TEAK[2])), hoop(.485, .755, .008, n=50)] + [swell([xyz(a, .34, 0), xyz(a, .16, .34), xyz(a, .28, .70)], [.035, .028, .035], (TEAK[0], TEAK[1]), n=18, k=9) for a in (30, 150, 270)] + [join([paint(revolve([(.12, 0), (.10, .14), (.14, .34), (.175, .41), (.16, .44), (.004, .43)], 32, 8, .06, 0, 'glaze'), c, CREAM), hoop(.168, .425, .007, n=28)]).mv(x, y, 0) for x, y, c in ((-.10, -.66, CORAL), (.12, .60, TEAL), (-.36, -.08 + .0, SAFF)) if False] + [join([paint(revolve([(.12, 0), (.10, .14), (.14, .34), (.175, .41), (.16, .44), (.004, .43)], 32, 8, .06, 0, 'glaze'), c, CREAM), hoop(.168, .425, .007, n=28)]).mv(x, y, 0) for x, y, c in ((-.28, -.66, CORAL), (.30, -.60, TEAL), (0, .66, SAFF))]; return join(o + [paint(revolve([(.03, 0), (.055, .03), (.05, .09), (.02, .12), (.026, .14)], 18, m='celadon', cap=False), *GN[1:]).mv(.02, .0, .755), swell([(.02, 0, .88), (.05, -.02, .98), (.10, -.05, 1.02)], [.005, .004, .003], GN, n=10, k=6), rosette(.035, PK, YE).mv(.10, -.05, 1.02)])
@neo('Parasol')
def s_par(st):
    """market umbrella on a bent stem"""
    return join([foot(.26, .07, (PLUM, CORAL), 8), swell([(0, 0, .05), (.10, .04, .9), (.02, .0, 1.9), (-.02, 0, 2.2)], [.045, .030, .026, .022], (PLUM, CORAL), n=34, k=10), umbrella(1.42, .46, 16, (CORAL, BLUSH, CREAM), (dim(CORE, .3), dim(CORE, .35)), t=.012, rim=.014, stem=False, finial=.8, mi='lumen', stretch=.006, ribm='glaze', ribc=lin(PLUM), lip=.05).rot('y', 7).mv(-.02, 0, 1.92), khom(.075, .15, tails=3, L=.1).mv(-.55, -.3, 1.62), tube([(-.55, -.3, 1.79), (-.55, -.3, 2.12)], .004, 5, 'aurum')])
# ------------------------------------------------------------------ yard
@neo('CrateStack')
def s_cr(st):
    """woven crates in three colours, one tipped over with its limes"""
    def cr(c): return join([paint(box(.44, .34, .27, .05, 'silk', True), *c), paint(box(.38, .28, .02, .01, 'glaze').mv(0, 0, .272), NIGHT, NIGHT)] + [paint(sweep(np.array([(-.225, 0, z), (-.225, .001, z)]) if False else np.array([(-.215, -.175, z), (.215, -.175, z)]), rect(.035, .012, .003), 'glaze'), CREAM, IVORY) for z in (.07, .14, .21)] + [paint(sweep(np.array([(-.215, .175, z), (.215, .175, z)]), rect(.035, .012, .003), 'glaze'), CREAM, IVORY) for z in (.07, .14, .21)] + [tube([(-.21, -.16, .272), (.21, -.16, .272), (.21, .16, .272), (-.21, .16, .272), (-.21, -.16, .272)], .008, 5, 'aurum')])
    g = np.random.default_rng(8); return join([cr(RC[:2]).mv(-.45, 0, 0), cr((TEAL, CELADON)).rot('z', 6).mv(-.44, .01, .275), cr((SAFF, hexc('#ffc84a'))).rot('z', -8).mv(-.46, 0, .55), cr((TEAL, CELADON)).mv(.03, .02, 0), cr((INDIGO, BL)).rot('z', 10).mv(.02, .02, .275), cr(RC[:2]).rot('y', 78).mv(.40, 0, .24)] + [paint(ball(.038, 9, 6), *LIME).mv(.80 + g.uniform(-.12, .26), g.uniform(-.17, .17), .037) for _ in range(16)])
@neo('OilDrum')
def s_od(st):
    """a drum turned into a rain-water caddy: lacquer, two gold belts, a leaf for a lid"""
    return join([paint(revolve([(.25, 0), (.285, .04), (.27, .28), (.295, .42), (.27, .58), (.285, .80), (.26, .84), (.24, .80), (.02, .79)], 48, m='glaze'), DEEP, TEAL, CELADON), hoop(.291, .30, .012, n=44), hoop(.291, .55, .012, n=44), hoop(.272, .84, .010, n=44)] + [paint(revolve([(.004, .80), (.24, .81)], 30, m='crystal', cap=False), TEAL, CELADON)] + [petal([(.05, .24, .80), (.02, .05, .885), (0, -.16, .87), (-.02, -.32, .80)], [.04, .19, .17, .01], 14, side=(-1, 0, 0), nu=16, nv=11, t=.010, out_=GN[1:], in_=GN[:2], rim=.007, m='celadon', bead=False)])
@neo('Pallet')
def s_pal(st):
    """a tray of split cane on two rolled feet"""
    return join([swell([(-.58, y, .045), (0, y, .050), (.58, y, .045)], [.036, .040, .036], (TEAK[0], TEAK[1]), n=16, k=9) for y in (-.38, 0, .38)] + [sweep(np.c_[np.full(13, x), np.linspace(-.49, .49, 13), .105 + .012 * np.sin(np.arange(13) * np.pi / 2 + i * np.pi)], rect(.088, .018, .004), 'silk', up=(0, 0, 1)).tint(lin(BM[i % 3])) for i, x in enumerate(np.linspace(-.55, .55, 11))] + [tube([(-.6, y, .115), (.6, y, .115)], .012, 6, 'aurum') for y in (-.49, .49)])
@neo('FenceBamboo')
def s_fb(st):
    """2 m of cane bent into overlapping arches"""
    o = []
    for i in range(9): x = -.95 + i * .19; h = 1.10 + .12 * math.sin(i * 2.1); o.append(swell([(x - .02, .02 * (-1) ** i, -.50), (x - .02, .02 * (-1) ** i, 0), (x, .02 * (-1) ** i, h * .6), (x + .14, .02 * (-1) ** i, h), (x + .30 if i < 8 else x + .10, .02 * (-1) ** i, h * .72)], [.024, .026, .022, .018, .008], BM, n=28, k=8, m='silk'))
    return join(o + [swell([(-1, -.03, z), (0, .035, z + .02), (1, -.03, z)], [.018] * 3, (PLUM, CORAL), n=24, k=8) for z in (.34, .78)])
@neo('FenceIron')
def s_fi(st):
    """2 m of drawn line: a wave that breaks into fern curls"""
    x = np.linspace(-1, 1, 61); o = [tube(np.c_[x, 0 * x, np.full(61, z)], .016, 7, 'glaze').tint(lin(DEEP)) for z in (.10, 1.25)]
    for i in range(5): X = -.8 + i * .4; s = (-1) ** i; t = np.linspace(0, 1, 40); a = np.radians(200 - 520 * t); r = .17 * (1 - t) + .03; C = np.c_[X + s * .02 + np.cos(a) * r * s, 0 * t, 1.02 + np.sin(a) * r]; o.append(swell(np.r_[[(X + s * .16, 0, .10), (X - s * .06, 0, .42)], C[::4]], np.r_[.016, .016, np.linspace(.016, .008, 10)], GN[1:], n=60, k=7)); o += [bud(.045, .16, RC[1:], 4, nu=9, nv=5).mv(X, 0, 1.36), tube([(X, 0, 1.25), (X, 0, 1.38)], .012, 6, 'aurum'), bud(.030, .11, (TEAL, CELADON), 4, lamp=False, nu=8, nv=5).mv(X + .2 if i < 4 else X + .19, 0, 1.27)]
    return join(o)
@neo('PotLarge')
def s_pl(st):
    """a rain jar with a naga that has fallen asleep round its shoulder"""
    t = np.linspace(0, 1, 60); a = t * 2 * np.pi * 1.45; R = np.interp(t, [0, .5, 1], [.375, .345, .27]); o = [paint(revolve([(.17, 0), (.24, .08), (.34, .36), (.36, .60), (.29, .84), (.20, .94), (.235, 1.0), (.225, 1.03), (.19, .99), (.17, .94), (.004, .90)], 56, m='celadon'), DEEP, TEAL, CELADON), hoop(.232, 1.015, .010, n=44), swell(np.c_[np.cos(a) * R, np.sin(a) * R, .50 + .36 * t][::5], [.012, .028, .034, .036, .034, .030], (SAFF, hexc('#ffc84a')), n=90, k=9)]; e = np.array([math.cos(a[-1]) * R[-1], math.sin(a[-1]) * R[-1], .86]); return join(o + [paint(ball(1., 14, 9).sc(.055, .075, .042).rot('z', math.degrees(a[-1])).mv(*(e * [1.06, 1.06, 1])), SAFF, YE[1]), horn2([e * [1.05, 1.05, 1] + [0, 0, .03], e * [1.0, 1.0, 1] + [0, 0, .10], e * [.9, .9, 1] + [0, 0, .13]], [.012, .009, .002], 'aurum', 6), paint(revolve([(.004, .985), (.185, .985)], 30, m='crystal', cap=False), TEAL, CELADON)])
@neo('PotPlants')
def s_ppl(st):
    """a family of glazed pots, no two leaves alike"""
    P = [(-.72, .05, .26, .30, (INDIGO, BL), 0), (-.25, .16, .20, .36, (CORAL, BLUSH), 1), (.20, -.02, .28, .26, GN[1:], 2), (.72, .12, .22, .40, (SAFF, CREAM), 3), (-.42, -.30, .13, .15, (CREAM, IVORY), 4), (.48, -.34, .14, .14, (PLUM, CORAL), 5)]; o = []
    for x, y, r, h, c, k in P:
        o += [paint(revolve([(r * .60, 0), (r * .92, h * .35), (r * .98, h * .7), (r * .86, h * .92), (r * .92, h), (r * .78, h * .97), (.004, h * .86)], 36, 8 if k % 2 else 0, .05, 0, 'glaze'), *c).mv(x, y, 0), hoop(r * .90, h, r * .035, n=30).mv(x, y, 0)]; o.append((sprig(.45, 11), sprig(.62, 12, 7, GN[1:]), join([rosette(.10, PK, YE).rot('x', 20 * math.cos(i)).rot('y', 20 * math.sin(i)).mv(.11 * math.cos(i * 1.26), .11 * math.sin(i * 1.26), .13 + .05 * (i % 2)) for i in range(5)] + [sprig(.22, 13, 7)]), sprig(.5, 14, 4, (hexc('#7a3f8c'), hexc('#b0525a'), CORAL)), rosette(.12, GN, (CELADON, CREAM), (8, 6), 'celadon'), rosette(.12, (TEAL, CELADON, BLUSH), (CREAM, CREAM), (8, 6), 'celadon'))[k].mv(x, y, h * .88))
    return join(o)
# ------------------------------------------------------------------ market things
def fruitpile(col, r=.05, n=26, R=.24, seed=0): return heap(R, R, n, col, seed, r)
@neo('ProduceSet')
def s_prod(st):
    """single fruit for dressing a stall: mango, dragon fruit, bananas, cabbage, chillies, pumpkin"""
    o = [paint(ball(1., 18, 11).sc(.055, .085, .05).rot('z', a).mv(x, y, .05), SAFF, hexc('#ffc84a')) for x, y, a in ((-.74, -.03, 20), (-.62, .06, -30), (-.66, -.08, 80))] + [join([paint(ball(1., 18, 12).sc(.065, .065, .085), PK[0], PK[1])] + [petal([(0, -.05, z), (0, -.075, z + .03), (0, -.10, z + .075)], [.022, .022, .002], 20, nu=7, nv=5, t=.005, out_=(PK[1], LIME[0]), in_=LIME, rim=.003, bead=False, flute=0).rot('z', i * 72 + k * 36) for k, z in enumerate((-.05, -.01, .03)) for i in range(5)]).mv(-.38, .0, .085)]
    o += [swell([(-.08 + .025 * i, -.10, .06 + .012 * i), (-.10 + .03 * i, 0, .035 + .012 * i), (-.06 + .025 * i, .11, .09 + .01 * i)], [.006, .022, .008], (YE[0], hexc('#ffe36a'), LIME[0]), n=18, k=7) for i in range(6)] + [greens((TEAL, CELADON), 2).sc(.95).mv(.24, .02, 0), rosette(.10, GN[1:], (CREAM, CREAM), (8, 6), 'celadon').mv(.24, .02, .10)] + [swell([(.46 + .022 * i, -.08 + .01 * (i % 3), .02 + .018 * (i % 2)), (.47 + .022 * i, 0, .022 + .018 * (i % 2)), (.455 + .022 * i, .09, .03 + .018 * (i % 2))], [.005, .013, .002], (LIME[0], RED, RED), n=12, k=6) for i in range(7)] + [paint(revolve([(.03, .02), (.12, .03), (.145, .10), (.11, .17), (.03, .165), (.004, .15)], 60, 9, .14, 0, 'glaze', pw=.8), hexc('#c96a1e'), SAFF).mv(.78, .02, -.015), swell([(.78, .02, .14), (.785, .02, .19), (.81, .02, .21)], [.014, .010, .008], GN, n=8, k=7)]; return join(o)
@neo('StickyRiceBasket')
def s_srb(st):
    """two woven rice baskets, round as drums"""
    def kb(r, h, c): q = [(r * .70, 0), (r * .95, h * .10), (r, h * .5), (r * .98, h * .62)]; return join([paint(revolve(q, 40, 20, .02, .3, 'silk'), BM[0], BM[1]), paint(revolve([(r * 1.04, h * .52), (r * 1.06, h * .6), (r * .98, h * .92), (r * .6, h), (.004, h * 1.01)], 40, 20, .02, .3, 'silk'), BM[1], BM[2]), hoop(r * 1.06, h * .56, r * .04, n=36), hoop(r * .80, h * .02, r * .06, 'glaze', 30).tint(lin(c)), hoop(r * .4, h * 1.0, r * .03, n=20), swell([(-r * 1.0, 0, h * .3), (-r * 1.15, 0, h * .9), (0, 0, h * 1.75), (r * 1.15, 0, h * .9), (r * 1.0, 0, h * .3)], [r * .05] * 5, (c, BLUSH), n=30, k=7)])
    return join([kb(.12, .19, CORAL).mv(-.09, 0, 0), kb(.085, .13, TEAL).mv(.20, -.03, 0), paint(ball(1., 14, 9, 'silk').sc(.045, .038, .032).mv(.06, -.15, .03), IVORY, IVORY), scalloped(.075, 0, .008, 8, .08, GN[1:]).mv(.06, -.15, 0)])
def bowl(r, h, c, inn=(CREAM, IVORY), petals=0): o = [paint(revolve([(r * .42, 0), (r * .46, h * .12), (r * .80, h * .45), (r * .97, h * .85), (r, h)], 48, m='glaze', cap=False), *c), paint(revolve([(r * .985, h), (r * .90, h * .7), (r * .5, h * .25), (.004, h * .2)], 40, m='glaze', cap=False).flip(), *inn), hoop(r, h, r * .025, n=44)]; o[1] = o[1] if normals(o[1])[:, 2].sum() > 0 else o[1].flip(); return join(o)
@neo('KhaoSoiBowl')
def s_ks(st):
    """khao soi: golden broth, a nest of crisp noodles standing up like a crown, egg, lime, red onion"""
    g = np.random.default_rng(2); r = .115; o = [bowl(r, .085, (LACQ, RED, CORAL)), paint(revolve([(.004, .066), (.104, .066)], 36, m='glaze', cap=False), hexc('#e08a2a'), hexc('#f0a848'))]; o[1] = o[1] if normals(o[1])[:, 2].sum() > 0 else o[1].flip()
    for i in range(26): a, b = g.uniform(0, 6.28, 2); q = g.uniform(.01, .055); p = np.array([math.cos(a) * q, math.sin(a) * q + .01, .07]); d = np.array([math.cos(b) * .03, math.sin(b) * .03, 0]); o.append(tube(catmull([p, p + d + [0, 0, .035], p + d * g.uniform(-.4, 1.6) + [0, 0, .065], p + d * 1.4 + [math.sin(a) * .02, 0, .05]], 5), .0032, 5, 'silk').tint(lin((SAFF, hexc('#ffd98a'))[i % 2])))
    o += [paint(ball(1., 14, 9).sc(.026, .021, .012).mv(-.055, -.045, .070), IVORY, IVORY), paint(ball(1., 12, 7).sc(.013, .012, .006).mv(-.055, -.047, .080), SAFF, SAFF), petal([(.05, -.03, .068), (.07, -.06, .078), (.09, -.075, .070)], [.006, .013, .003], 18, side=(-1, 0, 0), nu=8, nv=5, t=.003, out_=GN[1:], in_=GN[1:], rim=.002, m='celadon', bead=False, flute=0)]
    o += [scalloped(.075, 0, .012, 9, .07, (INDIGO, BL)).mv(-.165 + .02, .06 + .05, 0) if False else scalloped(.062, 0, .010, 9, .07, (INDIGO, BL)).mv(.17, -.05, 0), paint(ball(1., 12, 7).sc(.020, .013, .013).mv(.155, -.07, .022), *LIME), paint(ball(1., 10, 6).sc(.014, .014, .010).mv(.185, -.065, .018), *PUR), paint(ball(1., 10, 6).sc(.016, .012, .009).mv(.172, -.028, .018), *GN[1:])] + [tube([(-.205, -.10 + k * .014, .012), (-.02 + k * .01, -.165 + k * .012, .012)], .0040, 7, 'glaze').tint(lin((LACQ, PLUM)[k])) for k in (0, 1)] + [petal([(.10, .10, .014), (.13, .135, .012), (.165, .165, .02)], [.022, .010, .004], -30, side=(.7, -.7, 0), nu=10, nv=7, t=.004, out_=(CREAM, IVORY), in_=(CREAM, IVORY), rim=.002, bead=False, flute=0, taper=False)]; return join(o)
@neo('TeaSet')
def s_tea(st):
    """a teapot like a sleepy quail and three cups"""
    o = [scalloped(1, 0, .012, 14, .04, (TEAK[0], TEAK[2])).sc(.20, .125, 1), paint(revolve([(.028, .012), (.055, .035), (.062, .065), (.045, .092), (.012, .103), (.004, .104)], 36, 8, .03, 0, 'celadon'), DEEP, TEAL, CELADON).mv(-.05, .01, 0), revolve([(.010, .102), (.006, .110), (.011, .116), (.004, .124)], 14, m='aurum').mv(-.05, .01, 0), swell([(.0, .01, .055), (.03, .01, .068), (.045, .01, .092)], [.014, .009, .006], GN[1:], n=14, k=8, m='celadon'), swell([(-.095, .01, .085), (-.135, .01, .10), (-.14, .01, .055), (-.108, .01, .040)], [.006] * 4, (SAFF, GOLD), n=20, k=7, m='aurum')]
    return join(o + [join([bowl(.026, .034, c), paint(revolve([(.004, .024), (.022, .025)], 18, m='crystal', cap=False), hexc('#c8a03a'), SAFF)]).mv(x, y, .012) for x, y, c in ((.075, -.055, GN[1:]), (.125, .01, (CORAL, BLUSH)), (.075, .070, (INDIGO, BL)))])
@neo('CoffeeSet')
def s_cof(st):
    """old-style coffee: a tall pot with a long sock filter, glass with a cloud of milk"""
    o = [scalloped(.23, 0, .014, 14, .05, (INDIGO, BL)), paint(revolve([(.045, .014), (.060, .05), (.050, .13), (.036, .19), (.048, .215)], 36, m='glaze', cap=False), INDIGO, BL, CREAM).mv(-.06, .04, 0), hoop(.049, .215, .004, n=30).mv(-.06, .04, 0), swell([(-.06 + .045, .04, .08), (.03, .04, .13), (.05, .04, .19), (.07, .04, .20)], [.012, .009, .007, .005], (INDIGO, BL), n=22, k=8), swell([(-.10, .04, .19), (-.155, .04, .18), (-.15, .04, .09), (-.112, .04, .07)], [.006] * 4, (GOLD, LIGHT), n=20, k=7, m='aurum'), paint(revolve([(.040, .212), (.036, .18), (.010, .10), (.004, .09)], 20, m='silk', cap=False).flip(), CREAM, IVORY).mv(-.06, .04, 0), swell([(-.06, .0, .222), (-.06, -.06, .235), (-.06, -.13, .255)], [.004, .005, .006], (TEAK[1], TEAK[2]), n=10, k=7)]
    return join(o + [paint(revolve([(.026, .014), (.030, .05), (.034, .10)], 28, m='crystal', cap=False), hexc('#e8dccb'), IVORY).mv(.09, -.05, 0), paint(revolve([(.004, .018), (.025, .018), (.030, .062), (.004, .064)], 24, m='glaze'), hexc('#5a2f1c'), hexc('#8a4c2a')).mv(.09, -.05, 0), paint(ball(1., 14, 9, 'silk').sc(.028, .028, .020).mv(.09, -.05, .072), CREAM, IVORY), paint(ball(1., 12, 8, 'silk').sc(.018, .018, .014).mv(.098, -.045, .090), IVORY, IVORY), scalloped(.05, .014, .022, 8, .08, (CORAL, BLUSH)).mv(-.03, -.13, 0)] + [swell([(-.05 + i * .02, -.15, .028), (-.045 + i * .02, -.13, .030 + .004 * i), (-.05 + i * .02, -.105, .028)], [.006, .008, .006], (SAFF, hexc('#ffd98a')), n=10, k=7) for i in range(3)])
@neo('KhantokeTray')
def s_kt(st):
    """the round dinner table of the north: a red lacquer flower on turned legs, six dishes like jewels"""
    o = [scalloped(.27, .185, .215, 14, .05, RC[:2]), hoop(.262, .217, .008, n=60), paint(revolve([(.16, .16), (.18, .19)], 40, m='glaze', cap=False), LACQ, RED), hoop(.155, .010, .012, 'glaze', 44).tint(lin(LACQ))] + [swell([xyz(a, .155, .01), xyz(a, .135, .05), xyz(a, .160, .10), xyz(a, .165, .19)], [.012, .010, .013, .012], (LACQ, CORAL), n=18, k=8) for a in range(0, 360, 60)]
    D = [((INDIGO, BL), 'heap', (LIME[0], LIME[1])), ((CREAM, IVORY), 'soup', (hexc('#c9421e'), hexc('#f07a3a'))), (GN[1:], 'heap', (RED, hexc('#ff8a6a'))), ((CREAM, IVORY), 'heap', (hexc('#c98a4a'), hexc('#ffd98a'))), ((CORAL, BLUSH), 'soup', (hexc('#6a7a2a'), hexc('#a8b850'))), (GN[1:], 'heap', (CREAM, IVORY))]
    for i, (c, k, f) in enumerate(D):
        p = xyz(i * 60 + 30, .165, .216); o.append(bowl(.052, .036, c).mv(*p)); q = paint(revolve([(.004, .026), (.047, .027)], 24, m='glaze', cap=False), *f); q = q if normals(q)[:, 2].sum() > 0 else q.flip(); o.append(q.mv(*p)); o += [paint(ball(.011, 8, 5), *f).mv(*(p + xyz(j * 60, .022, .032) * [1, 1, 1])) for j in range(6)] + [paint(ball(.012, 8, 5), *f).mv(*(p + [0, 0, .042]))] if k == 'heap' else [paint(ball(1., 8, 5).sc(.012, .010, .006), *GN[1:]).mv(*(p + [.01, 0, .030]))]
    kb = join([paint(revolve([(.042, 0), (.056, .02), (.058, .055), (.050, .062)], 30, 15, .02, .3, 'silk', cap=False), BM[0], BM[1]), paint(revolve([(.060, .055), (.055, .085), (.03, .098), (.004, .099)], 30, 15, .02, .3, 'silk'), BM[1], BM[2]), hoop(.060, .056, .004, n=28)]); return join(o + [kb.mv(0, 0, .216), khom(.030, .06, tails=0).mv(0, 0, .316)])
@neo('ClayPots')
def s_cp(st):
    """three clay pots with leaf stoppers, throwing their weight about"""
    T_ = ((hexc('#7c3423'), hexc('#c9683f'), hexc('#e8946a')), (hexc('#5a2a30'), hexc('#a84e30'), hexc('#c9683f')), (hexc('#a84e30'), hexc('#e8946a'), BLUSH)); o = []
    for (x, y, r, h, tl), c in zip(((-.16, .02, .16, .27, -4), (.17, .04, .125, .22, 6), (.40, -.08, .095, .15, -8)), T_): o.append(join([paint(revolve([(r * .45, 0), (r * .92, h * .22), (r, h * .46), (r * .74, h * .74), (r * .44, h * .86), (r * .56, h * .98), (r * .50, h), (r * .40, h * .9)], 44, m='glaze', cap=False), *c), paint(revolve([(r * .90, h * .60), (r * .98, h * .52)], 44, 22, .02, 0, 'laikham', cap=False).sc(1.012, 1.012, 1), IVORY, IVORY), hoop(r * .55, h * .99, r * .03, n=30), hoop(r * .455, h * .84, r * .03, n=30), petal([(0, r * .5, h * 1.02), (0, 0, h * 1.10), (0, -r * .65, h * 1.02)], [r * .15, r * .5, r * .02], 20, side=(-1, 0, 0), nu=12, nv=9, t=r * .05, out_=GN[1:], in_=GN[1:], rim=r * .03, m='celadon', bead=False)]).rot('y', tl).mv(x, y, .004))
    return join(o)
@neo('BasketSet')
def s_bs2(st):
    """wicker: a winnowing tray on edge, a long fish trap, a carrying basket, a lidded box"""
    def weave(pf, n, c=BM, cap=False): q = spline(np.c_[[p[0] for p in pf], np.zeros(len(pf)), [p[1] for p in pf]], 20); z = q[:, 2]; o = [paint(revolve([(r * .97, h) for r, h in pf], 40, m='silk', cap=cap), c[0], c[1]), paint(revolve([(r * .95, h) for r, h in pf], 40, m='silk', cap=False).flip(), c[0], c[0])]; [o.append(sweep(np.c_[np.cos(a0 + d * np.linspace(0, .7, 20)) * q[:, 0] * (1.0 + .008 * d), np.sin(a0 + d * np.linspace(0, .7, 20)) * q[:, 0] * (1.0 + .008 * d), z], rect(pf[-1][0] * .13, .006, .0015), 'silk', up=np.c_[np.cos(a0 + d * np.linspace(0, .7, 20)), np.sin(a0 + d * np.linspace(0, .7, 20)), np.zeros(20) + .1]).tint(lin(c[1 + (d > 0)]))) for d in (-1, 1) for a0 in np.linspace(0, 2 * np.pi, n, endpoint=False)]; return join(o + [hoop(q[-1, 0], z[-1], .010, n=40), hoop(q[0, 0], z[0] + .004, .008, n=40)])
    tray = join([paint(revolve([(.004, 0), (.19, .012), (.225, .05)], 44, 22, .02, 0, 'silk', cap=False), BM[1], BM[2]), paint(revolve([(.004, -.006), (.19, .006), (.225, .05)], 44, 22, .02, 0, 'silk', cap=False).flip(), BM[0], BM[1]), hoop(.227, .05, .010, n=50)] + [hoop(r, .016, .003, n=36) for r in (.06, .11, .16)]); return join([tray.rot('x', 72).mv(-.52, .12, .225), weave([(.09, 0), (.13, .05), (.165, .20), (.18, .28)], 16).mv(-.08, 0, 0), swell([(-.26, 0, .26), (-.24, 0, .40), (-.08, 0, .47), (.08, 0, .40), (.10, 0, .26)], [.009] * 5, (PLUM, CORAL), n=30, k=7), weave([(.03, 0), (.085, .12), (.095, .30), (.07, .42), (.10, .50)], 14).rot('y', 84).mv(.18, -.20, .10), weave([(.12, 0), (.135, .06), (.13, .16)], 14).mv(.48, .08, 0), paint(revolve([(.142, .15), (.138, .20), (.07, .235), (.004, .24)], 40, 20, .02, 0, 'silk'), BM[1], BM[2]).mv(.48, .08, 0), hoop(.143, .155, .007, n=40).mv(.48, .08, 0), revolve([(.02, .236), (.012, .25), (.02, .262), (.004, .275)], 14, m='aurum').mv(.48, .08, 0)])
# ------------------------------------------------------------------ stalls: a ribbon counter under a pair of leaves, 3 x 2 m
def stall(c, under=(dim(CORE, .32), dim(CORE, .38))):
    """frame shared by the stalls: a curling counter, two overlapping awnings on bent stems. counter top z = .82, y -.62..-.10; back shelf z = 1.25"""
    x = np.linspace(-1.42, 1.42, 49); y = -.36 - .16 * np.cos(x * 1.1); o = [strip(np.c_[x, y, .80 + .10 * np.clip((np.abs(x) - 1.25) / .17, 0, 1)], .32, .045, (CREAM, IVORY), (c[0], c[1]), side=(0, 1, 0), rim=.020, n=60), strip(np.c_[x, y - .30, np.full(49, .42)], .32, .035, (c[0], c[1], c[0]), (PLUM, PLUM), side=(0, 0, 1), rim=.016, n=60), strip(np.c_[x * .8, .52 - .06 * np.cos(x), np.full(49, 1.22)], .16, .03, (CREAM, IVORY), (c[0], c[1]), side=(0, 1, 0), rim=.014, n=50)]
    for s in (-1, 1): o += [swell([(s * 1.36, .66, 0), (s * 1.46, .66, .9), (s * 1.22, .50, 1.9), (s * .75, .22, 2.36)], [.045, .032, .028, .02], (PLUM, CORAL), n=34, k=9), swell([(s * 1.20, -.30, 0), (s * 1.10, -.30, .4), (s * 1.24, -.36, .78)], [.040, .030, .036], (PLUM, CORAL), n=16, k=9), swell([(s * 1.05, .56, 1.20), (s * 1.25, .58, 1.16), (s * 1.42, .66, 1.05)], [.018, .016, .014], (PLUM, CORAL), n=12, k=7)]
    k = dict(nu=30, nv=23, t=.016, m='silk', mi='lumen', in_=under, rim=.012, folds=6, flute=.035); o += [awn([(.42, .92, 2.02), (.42, .35, 2.42), (.42, -.35, 2.44), (.42, -1.0, 2.14), (.42, -1.34, 2.16)], [.55, .98, 1.08, .74, .02], 20, out_=c, **k), awn([(-.45, .86, 1.94), (-.45, .3, 2.28), (-.45, -.40, 2.30), (-.45, -1.05, 2.02), (-.45, -1.42, 2.06)], [.55, .96, 1.06, .72, .02], 20, out_=c[::-1], **k)]; return join(o)
def on(x): return -.36 - .16 * math.cos(x * 1.1)
@neo('StallFruit')
def s_stf(st):
    """fruit in rising baskets, sorted like a rainbow"""
    C = [(RED, hexc('#ff8a6a')), (hexc('#d9641e'), SAFF), YE, LIME, (TEAL, CELADON), PUR]; o = [stall((RED, CORAL, SAFF))] + [heap(.215, .22, 24, C[i], i, .052).mv(x, on(x), .825) for i, x in enumerate(np.linspace(-1.15, 1.15, 6))] + [heap(.16, .16, 16, C[(i + 3) % 6], 9 + i, .045).mv(x, .48, 1.24) for i, x in enumerate(np.linspace(-.85, .85, 5))] + [heap(.20, .22, 20, C[(i * 2 + 1) % 6], 20 + i, .055).mv(x, -.95, .0) for i, x in enumerate((-.9, -.3, .3, .9))] + [hangk((-.85, -.85, 1.45), .10, 2.08), hangk((.85, -.78, 1.55), .10, 2.08)]; return join(o)
@neo('StallFlowers')
def s_stfl(st):
    """buckets of flowers as large as faces, garlands down the front"""
    C = [PK, (SAFF, hexc('#ffb52e'), hexc('#ffe08a')), (CREAM, IVORY, IVORY), PUR + (hexc('#e0c0ea'),), (LACQ, RED, CORAL)]; g = np.random.default_rng(12); F = [rosette(.085, c, YE) for c in C]; o = [stall((PK[0], PK[1], BLUSH))]
    def tub(x, y, z, k, n=9, r=.13): return join([paint(revolve([(r * .75, 0), (r, .16), (r * .96, .17), (r * .86, .10)], 28, m='glaze', cap=False), *((TEAL, CELADON), (INDIGO, BL), (CORAL, BLUSH))[k % 3]), hoop(r, .165, .006, n=26)] + [F[k % 5].rot('x', g.uniform(-8, 42) * math.sin(a) * 1).rot('y', 34 * math.cos(a)).mv(math.cos(a) * q, math.sin(a) * q, .30 + .10 * (1 - (q / r) ** 2) + g.uniform(-.02, .02)) for a, q in ((i * 2.4, r * 1.15 * math.sqrt((i + .3) / n)) for i in range(n))] + [paint(ball(1., 10, 6, 'celadon').sc(r * .9, r * .9, .10).mv(0, 0, .22), DEEP, TEAL)]).mv(x, y, z)
    o += [tub(x, on(x), .825, i) for i, x in enumerate(np.linspace(-1.15, 1.15, 6))] + [tub(x, -.98, 0, i + 2, 11, .16) for i, x in enumerate((-1.0, -.5, 0, .5, 1.0))] + [tub(x, .48, 1.24, i + 3, 7, .10) for i, x in enumerate((-.8, -.27, .27, .8))]
    for x0 in (-1.0, -.33, .33): X = np.linspace(x0, x0 + .67, 11); o += [F[1].sc(.42).rot('x', 80).mv(a, on(a) - .34, .76 - .14 * math.sin((a - x0) / .67 * math.pi)) for a in X]
    return join(o + [hangk((-.9, -.95, 1.45), .10, 2.06), hangk((.9, -.85, 1.55), .10, 2.08)])
@neo('StallFood')
def s_stfo(st):
    """sai ua sausages in coils over a glowing brazier shaped like an open bud, skewers in a fan"""
    o = [stall((LACQ, CORAL, BLUSH)), ringpetals(9, 0, .16, ((0, .82), (.12, .86), (.20, .96), (.24, 1.06)), .13, 34, (PLUM, LACQ, CORAL), (dim(AMBER, .9), CORAL), .016, rim=.009, nu=14, nv=9).mv(-.70, -.45, 0), paint(revolve([(.004, .92), (.26, .93)], 30, m='glow', cap=False), IVORY, IVORY).mv(-.70, -.45, 0)] + [tube([(-1.02, -.45 + d, 1.05), (-.38, -.45 + d, 1.05)], .006, 5, 'aurum') for d in np.linspace(-.24, .24, 9)]
    for i in range(2): t = np.linspace(0, 1, 40); a = t * 6.28 * 2.6; r = .03 + .10 * t; o.append(swell(np.c_[np.cos(a) * r, np.sin(a) * r, 0 * t][::3], [.016] * 4, (hexc('#8a3a1c'), hexc('#c9683f')), n=90, k=8).mv(-.84 + .28 * i, -.45, 1.075))
    for i in range(9): a = math.radians(-40 + i * 10); p = np.array([.05, -.45, .84]); d = np.array([math.sin(a), -.15, math.cos(a)]); o += [tube([p, p + d * .42], .004, 5, 'silk').tint(lin(BM[2]))] + [paint(ball(1., 9, 6).sc(.028, .024, .022).mv(*(p + d * q)), hexc('#a84e1e'), hexc('#f0a04a')) for q in (.24, .30, .36, .42)]
    o += [paint(revolve([(.05, .82), (.09, .86), (.085, .96), (.10, .98)], 26, m='celadon', cap=False), *GN[1:]).mv(.05, -.45, 0), heap(.17, .18, 18, LIME, 3, .04).mv(.50, on(.5), .825), heap(.17, .18, 18, (RED, hexc('#ff8a6a')), 4, .032).mv(.88, on(.88), .825)] + [join([paint(revolve([(.075, 0), (.10, .03), (.105, .10), (.09, .115)], 30, 15, .02, .3, 'silk', cap=False), BM[0], BM[1]), paint(revolve([(.108, .10), (.10, .155), (.05, .18), (.004, .182)], 30, 15, .02, .3, 'silk'), BM[1], BM[2]), hoop(.108, .10, .006, n=30)]).mv(x, .48, 1.24) for x in (-.75, -.45, -.15, .15)] + [swell([(.35 + .10 * i, .48, 1.62), (.35 + .10 * i, .47, 1.48), (.35 + .10 * i, .48, 1.32)], [.006, .022, .016], (hexc('#8a3a1c'), hexc('#c9683f')), n=14, k=8) for i in range(6)] + [tube([(.28, .48, 1.62), (.92, .48, 1.62)], .008, 6, 'aurum')] + [tube([(q, .48, 1.62), (q, .50, 1.24)], .007, 6, 'aurum') for q in (.28, .92)]
    return join(o + [strip([(-.70, -.45, 1.12), (-.60, -.42, 1.38), (-.78, -.46, 1.62), (-.66, -.44, 1.86), (-.70, -.45, 2.02)], [.02, .10, .085, .05, .004], .006, (CREAM, IVORY), (IVORY, IVORY), side=(.6, .8, 0), rim=.004, m='silk', n=50), hangk((.85, -.85, 1.5), .10, 2.08)])
def cloth(w, h, cols, sway=.03, seed=0, m='silk', n=24):
    """hanging cloth with woven bands, top edge at z = 0, facing -y"""
    v = np.linspace(0, 1, n); x = np.linspace(-.5, .5, 17); P = np.stack([np.c_[np.full(n, a * w) * (1 - .06 * v), .5 * sway * np.sin(a * 21 + seed) * (.3 + v) + sway * .5 * np.sin(v * 5 + seed), -v * h] for a in x], 1); g = wall(P, m, (0, -1, 0)); t = np.repeat(v, 17); C = np.array([lin(c) for c in cols]); k = np.minimum((t * len(cols)).astype(int), len(cols) - 1); g = g.cp(c=C[k]); return join([g, g.flip().mv(0, .006, 0), tube(P[-1], .005, 5, 'aurum')])
SIN = [(LACQ, LACQ, RED, SAFF, LACQ, TEAL, CREAM, TEAL, LACQ, SAFF), (INDIGO, INDIGO, BL, CREAM, INDIGO, CORAL, SAFF, CORAL, INDIGO, CREAM), (DEEP, TEAL, TEAL, SAFF, TEAL, CREAM, CORAL, CREAM, TEAL, SAFF), (PLUM, PLUM, CORAL, CREAM, PLUM, SAFF, TEAL, SAFF, PLUM, CORAL)]
def roll(r, l, c): return join([paint(revolve([(.004, -l / 2), (r * .96, -l / 2), (r, -l / 2 + .01), (r, l / 2 - .01), (r * .96, l / 2), (.004, l / 2)], 20, m='silk'), *c).rot('y', 90)] + [paint(revolve([(r * 1.012, z), (r * 1.012, z + l * .08)], 20, m='silk', cap=False).rot('y', 90), SAFF, CREAM) for z in (-l * .32, l * .22)])
@neo('StallTextile')
def s_stt(st):
    """tube skirts hang in a fan of bands, rolls of silk lie like fruit"""
    o = [stall((INDIGO, BL, CREAM))] + [cloth(.44, .92, SIN[i % 4], seed=i).rot('z', r).mv(x, y, 2.10 if abs(x) < 1 else 2.0) for i, (x, y, r) in enumerate(((-.98, .50, 14), (-.49, .55, 5), (0, .56, 0), (.49, .55, -5), (.98, .50, -14)))] + [tube([(-1.25, .48, 2.08), (0, .58, 2.12), (1.25, .48, 2.08)], .012, 6, 'aurum')]
    for j, z in enumerate((.88, .98)): o += [roll(.05, .36, ((LACQ, CORAL), (TEAL, CELADON), (INDIGO, BL), (SAFF, CREAM), (PLUM, BLUSH))[(i + j * 2) % 5]).rot('z', 90 - 12 * x).mv(x + j * .06, on(x) - .02, z) for i, x in enumerate(np.arange(-1.15, 1.16 - j * .12, .115))]
    return join(o + [cloth(.5, .55, SIN[(i + 1) % 4], seed=9 + i).mv(x, on(x) - .395, .80) for i, x in enumerate((-.85, 0, .85))] + [hangk((-.85, -.9, 1.5), .10, 2.08)])
@neo('StallClothes')
def s_stc(st):
    """hill jackets on a gold line, pompoms, a pyramid of hats"""
    PM = [(PK[0], PK[1]), (SAFF, YE[1]), (TEAL, CELADON), (RED, CORAL), (INDIGO, BL)]
    def jacket(k): c = (NIGHT, INDIGO, PLUM, DEEP)[k % 4]; b = strip([(0, 0, 0), (0, -.02, -.30), (0, 0, -.60)], [.17, .19, .22], .05, (c, c), None, 'silk', rim=.012, n=20); s = [strip([(q * .14, 0, -.04), (q * .30, -.01, -.16), (q * .38, 0, -.40)], [.075, .07, .08], .045, (c, c), None, 'silk', side=(.55, 0, .8 * q), rim=.012, n=20) for q in (-1, 1)]; t = [paint(sweep(np.array([(x0, -.055, z), (x1, -.055, z)]), rect(.022, .012, .003), 'silk'), *PM[(k + j) % 5]) for j, (x0, x1, z) in enumerate(((-.20, .20, -.55), (-.20, .20, -.51), (-.19, .19, -.47)))]; p = [paint(ball(.022, 9, 6, 'silk'), *PM[(k + j) % 5]).mv(-.02 + .04 * (j % 2), -.07, -.08 - .05 * j) for j in range(7)]; return join([b] + s + t + p + [tube([(0, 0, 0), (0, 0, .06)], .006, 5, 'aurum')])
    o = [stall((hexc('#8a3f8c'), PUR[1], BLUSH)), tube([(-1.25, .48, 2.04), (0, .56, 2.10), (1.25, .48, 2.04)], .012, 6, 'aurum')] + [jacket(i).mv(x, .50, 2.00) for i, x in enumerate((-.84, 0, .84))]
    for i, x in enumerate((-1.05, -.62, -.2)): o.append(join([paint(revolve([(.10, 0), (.115, .03), (.09, .12), (.04, .16), (.004, .165)], 26, 8, .04, 0, 'silk'), *PM[(i + 3) % 5]), hoop(.112, .03, .008, n=26)] + [paint(ball(.020, 8, 5, 'silk'), *PM[(i + j) % 5]).mv(*xyz(j * 45, .116, .05)) for j in range(8)] + [paint(ball(.030, 9, 6, 'silk'), *PM[i]).mv(0, 0, .18)]).mv(x, on(x), .83))
    o += [paint(box(.30, .24, .045, .015, 'silk').rot('z', 6 * (-1) ** j), *PM[(j + i) % 5]).mv(x, on(x), .86 + .046 * j) for i, x in enumerate((.25, .65, 1.05)) for j in range(4 - i % 2)]; return join(o + [paint(ball(.035, 10, 6, 'silk'), *PM[i % 5]).mv(x, on(x) - .33, .70 - .05 * abs(math.sin(i * 1.05))) for i, x in enumerate(np.linspace(-1.2, 1.2, 19))] + [hangk((.85, -.85, 1.5), .10, 2.08)])
@neo('StallLantern')
def s_stl(st):
    """the brightest stall of the night: lanterns of every size hang in a cloud"""
    g = np.random.default_rng(5); o = [stall((SAFF, hexc('#ffc84a'), CREAM))]; CL = [GLOWC, (dim(RED, .6), dim(CORAL, .8), dim(LIGHT, .7), dim(CORAL, .7), dim(RED, .5)), (dim(TEAL, .7), dim(CELADON, .7), dim(CORE, .6), dim(CELADON, .7), dim(TEAL, .6)), (dim(PK[1], .6), dim(BLUSH, .8), dim(CORE, .6), dim(BLUSH, .7), dim(PK[1], .5))]
    for i, (x, y, z, r) in enumerate(((-1.05, -.85, 1.42, .13), (-.62, -.70, 1.72, .10), (-.30, -.95, 1.46, .11), (.05, -.60, 1.66, .14), (.45, -.95, 1.42, .10), (.80, -.70, 1.62, .13), (1.10, -.45, 1.40, .10), (-.85, .0, 1.62, .12), (-.35, .10, 1.80, .09), (.35, .05, 1.74, .11), (.95, .10, 1.56, .10))): o += [khom(r, r * 2.0, CL[i % 4], tails=5 if i % 2 else 3, L=r * 1.3).mv(x, y, z), tube([(x, y, z + r * 2.4), (x, y, 2.18)], .004, 4, 'aurum')]
    o += [khom(r, r * 2, CL[(i + 1) % 4], tails=0).mv(x, on(x), .83) for i, (x, r) in enumerate(((-1.12, .12), (-.78, .09), (-.45, .13), (-.08, .10), (.28, .13), (.66, .10), (1.04, .12)))] + [khom(.09, .18, CL[i % 4], tails=0).mv(x, .48, 1.24) for i, x in enumerate((-.8, -.4, 0, .4, .8))]; return join(o)
