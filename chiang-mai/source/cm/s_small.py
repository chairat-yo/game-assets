"""stylish set: small plants, rocks, farm land and the forest temple's small things, own designs (STYLISH.md). Plants are few, large, clear leaves; rocks are river-polished, stacked like cushions, with one gold vein"""
import numpy as np, math
from .geo import *
from .neo import *
from .assets import neo
from .a_chedi import orientto
from .s_hero import ogee, door, treads
from .s_place import greens, rosette, sprig, xyz, path3, heap, ogwin
from .s_nature import lf
from .s_wat import TEAK, face
from .s_city import out, wall, strip, WARM, SOFT
from .s_vehicle import BM, seat
from .s_street import GN, RC, PK, YE, PUR, LIME, BL, bud, foot, hangk
RK = (hexc('#5a4a6e'), hexc('#8a7a9a'), hexc('#c9b9cc')); MS = (hexc('#2f6b5a'), hexc('#57a99a'), CELADON); WT = lin(hexc('#bfe6e0')); GN2 = (TEAL, CELADON, CREAM)
def blade(l, w, lean, az, col=GN, p=(0, 0, 0)): return lf([(0, 0, 0), (0, -lean * .25, l * .5), (0, -lean * .65, l * .86), (0, -lean * 1.15, l * .98)], np.array([.5, 1., .7, .02]) * w, 24, nu=9, nv=5, col=col).rot('z', az).mv(*p)
# ------------------------------------------------------------------ grass and flowers
@neo('GrassTuft_A')
def s_ga(st): g = np.random.default_rng(1); return join([blade(g.uniform(.18, .36), .018, g.uniform(.08, .20), i * 40 + g.uniform(-15, 15), (GN, GN2)[i % 3 == 0]) for i in range(11)])
@neo('GrassTuft_B')
def s_gb(st):
    """tall grass with lit seed heads"""
    g = np.random.default_rng(2); o = [blade(g.uniform(.6, 1.0), .030, g.uniform(.25, .55), i * 33 + g.uniform(-12, 12), (GN, GN2)[i % 4 == 0]) for i in range(13)]
    for i in range(5): a = i * 72 + 20; h = g.uniform(1.0, 1.32); P = [xyz(a, 0, 0), xyz(a, .08, h * .5), xyz(a, .22, h * .9), xyz(a, .34, h)]; o += [tube(catmull(np.array(P), 5), .005, 5, 'celadon').tint(lin(TEAL)), swell([xyz(a, .22, h * .9), xyz(a, .31, h * .99), xyz(a, .42, h * .98)], [.010, .026, .004], (CORAL, BLUSH, CREAM), n=14, k=7, m='silk')]
    return join(o)
@neo('WildFlowers')
def s_wf(st):
    """a drift of flowers no two heights alike"""
    g = np.random.default_rng(3); C = [PK, (SAFF, hexc('#ffb52e'), hexc('#ffe08a')), (CREAM, IVORY, IVORY), PUR + (BLUSH,)]; F = [rosette(.075, c, YE, (6, 4)) for c in C]; o = []
    for i in range(22): x, y = g.uniform(-.66, .66), g.uniform(-.46, .46); h = g.uniform(.18, .56) * (1 - .4 * abs(x) / .7); l = g.uniform(-.05, .05, 2); o += [tube(catmull(np.array([(x, y, 0), (x + l[0] * .4, y + l[1] * .4, h * .5), (x + l[0], y + l[1], h)]), 4), .005, 5, 'celadon').tint(lin(TEAL)), F[i % 4].sc(g.uniform(.6, 1.1)).rot('x', g.uniform(-28, 28)).rot('y', g.uniform(-28, 28)).mv(x + l[0], y + l[1], h - .01), blade(h * .7, .022, .10, g.uniform(0, 360), GN, (x, y, 0)), blade(h * .5, .022, .12, g.uniform(0, 360), GN, (x, y, 0))]
    return join(o)
@neo('VerbenaPatch')
def s_vp(st):
    """purple pompoms on thin stems, the colour of Mon Jam"""
    g = np.random.default_rng(4); o = []; hd = join([paint(ball(.055, 10, 7, 'silk'), *PUR)] + [rosette(.020, (PUR[1], hexc('#e0c0ea'), CREAM), YE, (5, 0) if False else (5, 3)).rot('x', t).mv(0, -math.sin(math.radians(t)) * .052, math.cos(math.radians(t)) * .052).rot('z', a) for t, n in ((0, 1), (42, 5), (82, 7)) for a in np.arange(n) * 360 / n])
    for i in range(26): q = math.sqrt((i + .5) / 26) * 1.12; a = i * 2.4; x, y = math.cos(a) * q, math.sin(a) * q; h = g.uniform(.62, 1.04); l = g.uniform(-.06, .06, 2); o += [tube(catmull(np.array([(x, y, 0), (x - l[0], y, h * .5), (x + l[0], y + l[1], h)]), 4), .006, 5, 'celadon').tint(lin(TEAL)), hd.sc(g.uniform(.8, 1.15)).rot('z', g.uniform(0, 72)).mv(x + l[0], y + l[1], h), blade(h * .42, .030, .12, g.uniform(0, 360), GN, (x, y, 0)), blade(h * .3, .03, .14, g.uniform(0, 360), GN2, (x, y, 0))]
    return join(o)
@neo('MarigoldPot')
def s_mp(st):
    """one round cloud of marigolds in a scalloped pot"""
    M = (hexc('#e07a10'), hexc('#ffb52e'), hexc('#ffe08a')); o = [paint(revolve([(.11, 0), (.15, .08), (.16, .18), (.135, .23), (.15, .25), (.12, .24), (.004, .22)], 40, 9, .05, 0, 'glaze'), INDIGO, BL), hoop(.148, .25, .006, n=34), paint(ball(1., 14, 9, 'celadon').sc(.17, .17, .14).mv(0, 0, .34), DEEP, TEAL)]; R = rosette(.062, M, M[1:], (8, 6))
    for i in range(24): t = math.acos(1 - 1.25 * (i + .5) / 24); a = math.degrees(i * 2.39996); o.append(R.rot('x', math.degrees(t)).mv(0, -math.sin(t) * .185, .345 + math.cos(t) * .155).rot('z', a))
    return join(o)
@neo('CannaBed')
def s_cb(st):
    """broad paddles and flame flowers in a leaf-edged bed"""
    g = np.random.default_rng(6); o = [paint(sill_(1.8, .9, .10), DEEP, TEAL)]
    for i in range(9): x, y = -.75 + (i % 5) * .37 + g.uniform(-.05, .05), -.18 + (i // 5) * .34; h = g.uniform(.85, 1.2); o += [swell([(x, y, .05), (x + .02, y, h * .5), (x, y, h)], [.016, .013, .008], GN[1:], n=12, k=7, m='celadon')] + [lf([(0, -.01, h * z), (0, -.12, h * z + .20), (0, -.24, h * z + .34), (0, -.36, h * z + .36)], [.03, .085, .07, .003], 30, nu=10, nv=7, col=(GN, (hexc('#7a3f5c'), hexc('#a2586a'), CORAL))[i % 3 == 1]).rot('z', a).mv(x, y, 0) for a, z in ((20 + i * 50, .15), (150 + i * 50, .3), (270 + i * 50, .45))] + [petal([(0, 0, h - .02), (0, -.03, h + .06), (0, -.06, h + .13), (0, -.10, h + .15)], [.012, .035, .032, .002], 30, nu=9, nv=7, t=.005, out_=((LACQ, RED, CORAL), (SAFF, hexc('#ffb52e'), YE[1]))[i % 2], in_=(CORAL, BLUSH), rim=.003, bead=False, flute=0, m='silk').rot('z', a + i * 30).mv(x, y, 0) for a in (0, 90, 180, 270)]
    return join(o)
def sill_(L, d, h): x = np.linspace(0, 2 * np.pi, 72, endpoint=False); f = 1 + .05 * np.abs(np.sin(x * 9)); P = np.stack([np.stack([np.cos(x) * L / 2 * k * f, np.sin(x) * d / 2 * k * f, np.full(72, z)], 1) for k, z in ((1., -.02), (1.02, h * .5), (.95, h), (.02, h * 1.15))]); g = grid(P, 'celadon', wv=True); return g if normals(g)[:, 2].sum() > 0 else g.flip()
@neo('Bougainvillea')
def s_bv(st):
    """an arch of paper bracts that pours over like a wave, coral into pink"""
    g = np.random.default_rng(7); o = []; B = [join([lf([(0, 0, 0), (0, -.045, .03), (0, -.085, .10)], [.012, .055, .004], 26, nu=6, nv=5, col=c, m='silk').rot('z', a) for a in (0, 120, 240)] + [paint(ball(.012, 6, 4), *YE).mv(0, 0, .05)]) for c in (PK, (CORAL, hexc('#f0668a'), BLUSH), (hexc('#a8327a'), PK[1], BLUSH))]; S = [([(-1.5, .3, 0), (-1.6, .2, 1.4), (-1.1, 0, 2.5), (.2, -.2, 2.9), (1.4, -.4, 2.3), (2.0, -.6, 1.1)], .075), ([(-1.4, .4, 0), (-1.0, .5, 1.3), (-.2, .4, 2.3), (1.0, .3, 2.6), (1.9, .2, 1.9)], .065), ([(-1.55, .25, 0), (-1.9, -.1, 1.2), (-1.7, -.5, 2.0), (-1.2, -.9, 1.7)], .05)]
    for P, r in S:
        Q = spline(P, 60); o.append(swell(P, [r, r * .8, r * .6, r * .35, r * .2], (PLUM, hexc('#8a4a5a'), CORAL), n=44, k=9)); 
        for i in range(int(58 * r / .075) + 34): u = g.uniform(.24, 1.0); p = Q[int(u * 59)] + g.normal(size=3) * [.17, .17, .15]; o.append(B[int(np.clip(u * 3 + g.normal() * .5, 0, 2.9))].sc(g.uniform(1.1, 1.9)).rot('x', g.uniform(-70, 70)).rot('z', g.uniform(0, 360)).mv(*p))
        for i in range(26): p = Q[int(g.uniform(.2, .98) * 59)] + g.normal(size=3) * .14; o.append(blade(.20, .045, .08, g.uniform(0, 360), GN, p))
    return join(o)
def leafdome(r, h, L, w, cols, seed=0, core=GN[:2], lift=-.015, sy=1.):
    """clipped bush: broad leaves lie over each other like tiles, tips up"""
    g = np.random.default_rng(seed); pr = spline(np.array([(r * .74, 0, 0), (r * .96, 0, h * .24), (r, 0, h * .50), (r * .84, 0, h * .78), (r * .45, 0, h * .96), (.004, 0, h)]), 60)[:, [0, 2]]; s_ = np.r_[0, np.cumsum(np.linalg.norm(np.diff(pr, axis=0), axis=1))]; o = [paint(revolve([(a * .93, b * .95) for a, b in pr[::6]] + [(.004, h * .94)], 36, m='celadon'), *core)]; row = 0
    for u in np.arange(L * .30, s_[-1] - L * .06, L * .50):
        R_, Z_ = np.interp(u, s_, pr[:, 0]), np.interp(u, s_, pr[:, 1]); e = min(u + .01, s_[-1]); T = nz(np.array([np.interp(e, s_, pr[:, 0]) - np.interp(e - .02, s_, pr[:, 0]), 0, np.interp(e, s_, pr[:, 1]) - np.interp(e - .02, s_, pr[:, 1])])); N = np.array([T[2], 0, -T[0]]); m = max(3, int(round(2 * np.pi * R_ / (w * 1.62)))); row += 1
        for i in range(m): k = g.uniform(.88, 1.14); c = np.array([R_, 0, Z_]); Q = [c - T * L * .34 - N * L * .05, c + T * L * .10 * k + N * L * .06, c + T * L * .44 * k + N * L * lift * .62, c + T * L * .68 * k + N * L * lift * 1.5]; o.append(lf(Q, np.array([.45, .80, .97, 1., .97, .88, .70, .44, .10]) * w * k, 18, side=(0, 1, 0), nu=8, nv=5, col=cols[int(g.integers(len(cols)))]).rot('x', 0).rot('z', 360 * (i + .5 * (row % 2) + g.uniform(-.12, .12)) / m))
    p = join(o); return p if sy == 1 else p.cp(v=p.v * [1, sy, 1])
def leafring(n, off, sp, w, cup, col, in_, tw=0., roll=11., ws=(.55, .90, 1.04, 1.06, .94, .66, .06), nu=22, nv=11, t=.010, rim=.006):
    """ring of plain folded leaves (no gilt): sp = (outwards, z) along the leaf"""
    q = np.asarray(sp, float); f = np.radians(tw) * np.linspace(0, 1, len(q)) ** 1.4; P = np.c_[np.sin(f) * q[:, 0], -np.cos(f) * q[:, 0], q[:, 1]]; p = petal(P, np.array(ws) * w, cup, side=(math.cos(f.mean()), math.sin(f.mean()), 0), nu=nu, nv=nv, t=t, out_=col, in_=in_, rim=rim, rm='celadon', m='celadon', mi='celadon', folds=1, flute=.05, roll=roll, bead=False, taper=True); n0 = 2 * nu * nv; c = p.c.copy(); c[n0:] = lin(in_[-1]); p = p.cp(c=c)
    return join([p.rot('z', off + i * 360. / n) for i in range(n)])
@neo('HedgeSegment')
def s_hs(st):
    """2.4 m of hedge: shrubs shut like night flowers. Six broad folded leaves close to a bud, five short ones lie open round the foot"""
    A_, B_, Q_ = (hexc('#1f6560'), TEAL, hexc('#8fc7ae')), (hexc('#256e5c'), SGR, hexc('#b5dcc0')), (CELADON, hexc('#d6ead7')); o = []
    for i, (x, y, r, h, tw) in enumerate(((-.94, .02, .27, .84, 22), (-.52, -.04, .33, 1.12, -24), (-.04, .04, .36, 1.26, 22), (.42, -.04, .31, 1.0, -22), (.80, .04, .27, 1.14, 24), (1.10, -.02, .20, .74, -22))):
        c, d = (A_, B_) if i % 2 else (B_, A_); bud = [(r * .15, .0), (r * .72, h * .08), (r * 1.0, h * .26), (r * .98, h * .48), (r * .70, h * .72), (r * .34, h * .90), (r * .20, h * 1.02)]
        o += [leafring(6, i * 17, bud, r * .80, 34, c, Q_, tw), leafring(5, i * 23 + 20, [(r * .2, .0), (r * .80, h * .02), (r * 1.18, h * .11), (r * 1.34, h * .21), (r * 1.46, h * .29), (r * 1.60, h * .33), (r * 1.72, h * .31)], r * .46, 34, d, Q_, 0, 0), paint(revolve([(r * .4, 0), (r * .80, h * .20), (r * .78, h * .48), (r * .45, h * .74), (.004, h * .88)], 28, m='celadon'), hexc('#174b49'), TEAL)]; o[-3:] = [p.mv(x, y, 0) for p in o[-3:]]
    return join(o)
SGR = hexc('#57a99a')
@neo('IvyWall')
def s_iw(st):
    """a vine that writes curls on a wall; the wall is at y = 0"""
    g = np.random.default_rng(9); o = []; L = [lf([(0, 0, 0), (0, -.04, -.05), (0, -.05, -.12), (0, -.04, -.19)], [.02, .075, .055, .003], 24, nu=7, nv=5, col=c) for c in (GN, GN2, (TEAL, CELADON, BLUSH))]
    for k, (x0, d, h) in enumerate(((-.9, 1, 2.2), (.1, -1, 1.8), (.75, 1, 2.3), (-.35, 1, 1.4))): z = np.linspace(-.3, h, 26); x = x0 + d * .16 * np.sin(z * 3.1 + k); P = np.c_[x, np.full(26, -.03), z]; o.append(swell(P[::4], [.018, .013, .006], (PLUM, TEAL), n=40, k=7)); t = np.linspace(0, 1, 24); a = t * 9.5; r = .13 * (1 - t) + .01; o.append(tube(np.c_[P[-1, 0] + d * (.13 - np.cos(a) * r), np.full(24, -.03), P[-1, 2] + np.sin(a) * r], .005, 5, 'celadon').tint(lin(CELADON))); o += [L[(i + k) % 3].sc(g.uniform(.8, 1.35)).rot('y', (-1) ** i * g.uniform(25, 75)).mv(*(P[i] + [0, -.02, 0])) for i in range(1, 26)]
    return join(o)
# ------------------------------------------------------------------ fields
@neo('RicePatch')
def s_rp(st):
    """a square of rice that bows all one way, gold heads"""
    g = np.random.default_rng(10); o = []; H = (hexc('#c9862e'), hexc('#f0bb52'), hexc('#ffe39a'))
    for i in range(25):
        x, y = -.62 + (i % 5) * .31 + g.uniform(-.04, .04), -.62 + (i // 5) * .31 + g.uniform(-.04, .04); o += [blade(g.uniform(.45, .62), .018, .22, 90 + g.uniform(-50, 50), GN, (x, y, 0)) for _ in range(4)]
        for k in range(2): a = 90 + g.uniform(-22, 22); h = g.uniform(.60, .76); p = np.array([x, y, 0]); o += [tube(catmull(np.array([p, p + xyz(a, .05, h * .6), p + xyz(a, .13, h * .98), p + xyz(a, .22, h * .96)]), 4), .0035, 4, 'celadon').tint(lin(CELADON)), swell([p + xyz(a, .12, h * .97), p + xyz(a, .22, h * .96), p + xyz(a, .30, h * .84)], [.006, .017, .003], H, n=12, k=6, m='silk')]
    return join(o)
@neo('RiceSheaf')
def s_rsh(st):
    """a sheaf tied with a ribbon, heads falling open like a fountain"""
    g = np.random.default_rng(11); H = (hexc('#c9862e'), hexc('#f0bb52'), hexc('#ffe39a')); o = []
    for i in range(46): a = i * 137.5; q = math.sqrt((i + .5) / 46); P = np.array([xyz(a, .13 * q, 0), xyz(a, .055 * q, .38), xyz(a, .16 * q, .72), xyz(a, .30 * q, .90 - .08 * q), xyz(a, .37 * q, .82 - .14 * q)]); o += [tube(catmull(P[:4], 4), .006, 5, 'silk').tint(lin(H[1 + i % 2])), swell(P[2:], [.008, .018, .004], H, n=12, k=6, m='silk')]
    return join(o + [strip(np.c_[np.cos(t := np.linspace(0, 2 * np.pi, 30)) * .072, np.sin(t) * .072, np.full(30, .38)], .032, .010, (CORAL, CORAL), None, 'silk', side=(0, 0, 1), rim=.005, n=40)] + [strip([(0, -.075, .38), (s * .07, -.12, .34), (s * .12, -.13, .20)], [.020, .026, .022], .006, (CORAL, BLUSH), None, 'silk', side=(0, .3, 1) if False else (1, 0, 0), rim=.004, n=20) for s in (-1, 1)])
@neo('TeaBush')
def s_tb(st):
    """a cushion of tea: three rounds of broad folded leaves, each round closed over the next; at picking height stand the pale shoots, two leaves and a bud"""
    A_, B_, Q_ = (hexc('#1f6560'), TEAL, hexc('#8fc7ae')), (hexc('#256e5c'), SGR, hexc('#b5dcc0')), (CELADON, hexc('#d6ead7')); ws = (.50, .86, 1.04, 1.08, .98, .72, .06)
    o = [paint(revolve([(.34, 0), (.46, .14), (.44, .30), (.26, .44), (.004, .48)], 40, m='celadon'), hexc('#174b49'), TEAL), leafring(9, 0, [(.10, .0), (.36, .01), (.56, .08), (.66, .18), (.68, .28), (.64, .37), (.60, .43)], .25, 30, A_, Q_, 10, 12, ws), leafring(8, 20, [(.10, .12), (.34, .16), (.48, .25), (.52, .35), (.48, .44), (.40, .51), (.35, .56)], .21, 32, B_, Q_, -10, 12, ws), leafring(6, 8, [(.05, .26), (.22, .30), (.31, .38), (.31, .47), (.25, .55), (.17, .60), (.12, .64)], .17, 34, A_, Q_, 12, 12, ws)]
    for i in range(17):
        t = math.acos(1 - .42 * (i + .5) / 17); a = math.degrees(i * 2.39996); L = [lf([(0, 0, 0), (0, -.038, .065), (0, -.088, .118)], [.012, .036, .003], 28, nu=8, nv=7, col=(SGR, hexc('#b7d983'), hexc('#e2efa6'))).rot('z', b) for b in (20, 200)] + [lf([(0, 0, 0), (0, -.007, .075), (0, 0, .15)], [.008, .018, .002], 50, nu=7, nv=7, col=(hexc('#b7d983'), hexc('#eef5c4')))]; o.append(join(L).rot('x', math.degrees(t) * .5).mv(0, -math.sin(t) * .52, .22 + math.cos(t) * .40).rot('z', a))
    return join(o)
@neo('CabbageRow')
def s_cbr(st): return join([sill_(2.1, .60, .10)] + [join([greens((TEAL, CELADON), i), rosette(.11, (TEAL, CELADON, CREAM), (CREAM, CREAM), (7, 5), 'celadon').mv(0, 0, .09)]).sc(1.05).rot('z', i * 50).mv(x, .03 * (-1) ** i, .08) for i, x in enumerate(np.linspace(-.84, .84, 5))])
@neo('LettuceRow')
def s_ltr(st): return join([sill_(2.1, .54, .08)] + [rosette(.17, ((LIME[0], LIME[1], hexc('#eaf2b0')), (hexc('#7a3f5c'), hexc('#b0525a'), LIME[1]))[i % 3 == 1], (LIME[1], CREAM), (8, 6), 'celadon').rot('z', i * 33).mv(x, .03 * (-1) ** i, .07) for i, x in enumerate(np.linspace(-.86, .86, 6))])
@neo('StrawberryRow')
def s_str(st):
    """strawberries as large as lanterns hang over a rolled mulch bed"""
    g = np.random.default_rng(12); o = [paint(sill_(2.0, .62, .16), PLUM, hexc('#8a4a5a'))]; b = join([paint(revolve([(.004, -.075), (.022, -.055), (.036, -.025), (.032, 0), (.010, .008), (.004, .008)], 16, m='glaze'), LACQ, RED, CORAL)] + [lf([(0, 0, .008), (0, -.018, .006), (0, -.034, -.006)], [.006, .011, .001], 10, nu=5, nv=3, col=GN[1:]).rot('z', a) for a in range(0, 360, 72)])
    for i, x in enumerate(np.linspace(-.80, .80, 6)):
        o += [lf([(0, -.02, .15), (0, -.09, .25), (0, -.17, .27), (0, -.23, .24)], [.02, .075, .070, .010], 26, nu=8, nv=7, col=GN).rot('z', a + i * 20).mv(x, 0, 0) for a in range(0, 360, 60)]
        for s in (-1, 1): p = np.array([x + g.uniform(-.05, .05), s * .24, .20]); o += [tube(catmull(np.array([(x, 0, .16), (x, s * .15, .27), p]), 4), .004, 5, 'celadon').tint(lin(FERN)), b.rot('z', g.uniform(0, 90)).mv(*p)]
        o.append(rosette(.032, (CREAM, IVORY, IVORY), YE, (5, 3)).mv(x + .08, -.06, .29))
    return join(o)
# ------------------------------------------------------------------ water plants
@neo('LotusFlower')
def s_lf2(st):
    """one lotus wide awake, one bud"""
    o = [swell([(0, .10, -.05), (.03, .06, .25), (0, 0, .50)], [.012, .010, .012], GN[1:], n=16, k=8, m='celadon')] + [ringpetals(n, off, .015, ((0, .50), (s * .45, .52 + h * .2), (s * .85, .52 + h * .6), (s, .52 + h)), w, 40, (PK[1], BLUSH, CREAM), (CREAM, BLUSH), .005, rim=.0035, nu=10, nv=9, folds=1, flute=0) for n, off, s, h, w in ((8, 0, .19, .10, .062), (7, 20, .14, .17, .056), (5, 8, .07, .19, .045))] + [paint(revolve([(.018, .50), (.034, .56), (.004, .562)], 16, m='celadon'), *YE), swell([(.05, .10, -.05), (.12, .08, .2), (.14, .05, .42)], [.009, .008, .010], GN[1:], n=14, k=7, m='celadon'), bud(.045, .13, (PK[0], PK[1], BLUSH), 5, lamp=False, nu=10, nv=7).mv(.14, .05, .41)]; return join(o)
@neo('LotusPads')
def s_lp(st):
    """leaves on the water and above it, like plates handed round"""
    def pad(r, tilt=0, c=GN): a = np.linspace(.12, 2 * np.pi - .12, 50); L = [(.02, .035), (.4, .030), (.8, .025), (1., .070)]; P = np.stack([np.stack([np.cos(a) * r * q * (1 + .03 * np.sin(a * 9) * q), np.sin(a) * r * q * (1 + .03 * np.sin(a * 9) * q), r * z + r * .02 * np.sin(a * 9) * q], 1) for q, z in resample(np.c_[np.array(L), np.zeros(4)], 7)[:, :2]]); g = grid(P, 'celadon'); g = g if normals(g)[:, 2].sum() > 0 else g.flip(); u = np.repeat(np.linspace(0, 1, 7), 50); return join([paint(g, *c, by=u), paint(g.flip().mv(0, 0, -.004), PLUM, CORAL, by=u), tube(P[-1], r * .012, 5, 'aurum')] + [tube(P[:, j] + [0, 0, .003], .0022, 4, 'aurum') for j in range(3, 50, 7)]).rot('z', 90).rot('x', tilt)
    o = [pad(.42, 0).mv(-.55, -.35, -.004), pad(.34, 0, GN2).rot('z', 80).mv(.38, -.62, -.004), pad(.38, 0).rot('z', 200).mv(.62, .30, -.004), pad(.28, 0, GN2).rot('z', 150).mv(-.42, .68, -.004)]      # these four lie on the water, z = 0
    for x, y, h, r, t in ((-.12, .05, .55, .34, 14), (.25, .62, .40, .27, -10), (-.80, .22, .34, .24, 10)): o += [swell([(x + .05, y + .04, -.12), (x + .03, y, h * .5), (x, y, h)], [.012, .010, .012], GN[1:], n=12, k=7, m='celadon'), pad(r, t).mv(x, y, h)]
    return join(o + [bud(.05, .15, (PK[0], PK[1], BLUSH), 5, lamp=False, nu=10, nv=7).mv(.10, -.15, .32), swell([(.08, -.12, -.1), (.12, -.16, .1), (.10, -.15, .33)], [.009, .008, .009], GN[1:], n=12, k=7, m='celadon')])
@neo('WaterHyacinth')
def s_wh(st):
    """floating bladders, lilac candles"""
    o = []
    for i, (x, y) in enumerate(((0, 0), (.36, .18), (-.32, .24), (.14, -.38), (-.36, -.24))): o += [join([paint(ball(1., 9, 6, 'celadon').sc(.030, .030, .050).mv(0, -.055, .03), TEAL, CELADON), lf([(0, -.055, .07), (0, -.09, .15), (0, -.13, .21), (0, -.18, .23)], [.02, .062, .058, .012], 26, nu=7, nv=5, col=GN)]).rot('z', a + i * 17).mv(x, y, 0) for a in range(0, 360, 60)] + ([tube([(x, y, 0), (x, y, .30)], .006, 5, 'celadon').tint(lin(CELADON))] + [rosette(.036, (PUR[1], hexc('#d8b8ea'), CREAM), YE, (6, 0) if False else (5, 3)).rot('x', 65).mv(0, -.014, .19 + k * .017).rot('z', k * 137.5).mv(x, y, 0) for k in range(9)] if i in (0, 1, 4) else [])
    return join(o)
# ------------------------------------------------------------------ ground
@neo('LeafLitter')
def s_ll(st):
    g = np.random.default_rng(14); C = [(hexc('#8a3f2a'), CORAL, SAFF), (LACQ, RED, CORAL), (SAFF, hexc('#ffb52e'), YE[1]), (PLUM, hexc('#b0525a'), BLUSH)]; o = []
    for i in range(54): q = math.sqrt(g.random()) * 1.1; a = g.uniform(0, 6.28); l = g.uniform(.10, .22); L = lf([(0, l * .5, .01), (0, l * .15, .035), (0, -l * .2, .04), (0, -l * .55, .01 + g.uniform(0, .05))], np.array([.02, .28, .24, .01]) * l, 26 * (-1) ** i, nu=7, nv=5, col=C[i % 4]); o.append(L.rot('y', g.uniform(-14, 14)).rot('z', g.uniform(0, 360)).mv(math.cos(a) * q, math.sin(a) * q, g.uniform(0, .05)))
    return join(o)
def cushion(x, y, r, h, n, col, tw=.2): return paint(revolve([(r * .96, 0), (r, h * .35), (r * .80, h * .74), (r * .38, h * .96), (.004, h)], n * 7, n, .07, tw, 'celadon', pw=.8), *col).mv(x, y, -.005)
@neo('MossPatch')
def s_mo(st):
    return join([cushion(x, y, r, r * .52, n, c) for x, y, r, n, c in ((0, 0, .22, 7, MS), (.27, .10, .15, 6, MS[1:]), (-.26, .12, .16, 6, MS), (.10, -.24, .14, 6, MS[1:]), (-.20, -.20, .12, 5, MS), (.04, .28, .12, 5, MS[1:]), (.36, -.16, .09, 5, MS))] + [join([tube([(x, y, .05), (x + .01, y, .14)], .002, 4, 'celadon').tint(lin(CELADON)), paint(ball(1., 7, 5, 'lumen').sc(.007, .007, .011).mv(x + .01, y, .145), dim(CORE, .8), dim(CORE, .8))]) for x, y in ((0, .05), (.08, -.03), (-.09, .02), (.27, .12), (-.25, .13), (.11, -.24), (-.02, -.08))])
def shroom(r, h, c, x=0, y=0, tilt=0): return join([swell([(0, 0, 0), (r * .1, 0, h * .5), (0, 0, h * .92)], [r * .30, r * .20, r * .24], (CREAM, IVORY), n=10, k=9), paint(revolve([(r * .98, h * .80), (r, h * .86), (r * .84, h * 1.02), (r * .45, h * 1.14), (.004, h * 1.18)], 32, 8, .03, 0, 'glaze', cap=False), *c), paint(revolve([(r * .98, h * .80), (r * .5, h * .90), (.004, h * .92)], 32, m='lumen', cap=False).flip(), dim(CORE, .55), dim(AMBER, .7)), hoop(r * .985, h * .81, r * .025, n=30)]).rot('y', tilt).mv(x, y, 0)
@neo('Mushrooms')
def s_ms2(st):
    """little lamps of the forest floor"""
    return join([shroom(.075, .095, (hexc('#e59a5a'), hexc('#ffd9a0')), 0, 0, 5), shroom(.055, .070, (SAFF, hexc('#ffc84a')), .12, .04, 12), shroom(.050, .085, (hexc('#e8c79a'), CREAM), -.11, .05, -10), shroom(.035, .045, (CORAL, BLUSH), .05, -.13, 8), shroom(.030, .050, (SAFF, hexc('#ffc84a')), -.09, -.11, -6), shroom(.028, .038, (hexc('#e8c79a'), CREAM), .17, -.08, 14), cushion(0, .02, .20, .030, 9, MS)])
@neo('RootsCreeping')
def s_rc(st):
    g = np.random.default_rng(16); o = []
    for i in range(9): a = i * 40 + g.uniform(-10, 10); L = g.uniform(1.0, 1.6); b = g.uniform(-28, 28); o.append(swell([xyz(a, .02, .16), xyz(a, L * .25, .20), xyz(a + b * .4, L * .55, .10), xyz(a + b, L * .85, .06), xyz(a + b * 1.4, L, -.06)], [.13, .11, .075, .045, .015], (hexc('#8a4a5a'), PLUM, NIGHT), n=34, k=11, ribs=3)); P = xyz(a + b * .4, L * .55, .10); o.append(swell([P, P + xyz(a - b, L * .2, 0), P + xyz(a - b * 2, L * .4, -.10)], [.055, .035, .012], (PLUM, NIGHT), n=18, k=9))
    return join(o + [cushion(.12, -.10, .22, .12, 7, MS).mv(0, 0, .16), cushion(-.42, .30, .14, .08, 6, MS[1:]).mv(0, 0, .08), shroom(.05, .07, RC, .55, .25, 6)])
@neo('FernCluster')
def s_fc2(st):
    """five fronds, two of them still curled"""
    o = []; pin = [lf([(0, 0, 0), (0, -l * .5, .015), (0, -l, -.01)], [.012, l * .22, .002], 14, nu=5, nv=3, col=GN[1:] if k % 2 else GN) for k, l in enumerate((.17, .16, .13, .09, .05))]
    for i in range(6):
        a = i * 60 + 12 * (-1) ** i; S = spline([(0, 0, 0), (0, -.22, .26), (0, -.55, .36), (0, -.80, .24)], 16); q = [tube(S, .008, 5, 'celadon').tint(lin(TEAL))]
        for j in range(2, 16): k = min(4, int((j - 2) / 13 * 5)); q += [pin[k].rot('z', s * 90 + s * -20).mv(*S[j]) for s in (-1, 1)]
        o.append(join(q).rot('z', a))
    for a in (30, 200): t = np.linspace(0, 1, 30); b = t * 8.5; r = .07 * (1 - t) + .008; o.append(swell(np.r_[[(0, 0, 0), (0, -.05, .18)], np.c_[0 * t, -.14 + np.cos(b) * r, .30 + np.sin(b) * r][::3]], np.linspace(.018, .007, 12), GN[1:], n=44, k=7, m='celadon').rot('z', a))
    return join(o)
# ------------------------------------------------------------------ rocks: river cushions with a gold vein
def pebble(sx, sy, sz, seed=0, col=RK, vein=True, q=26):
    """polished stone: a lumpy egg cut flat at the bottom, faint bands, one gold vein"""
    b = ball(1., q * 2, q, 'glaze'); n = nz(b.v); f = 1 + .16 * vnoise(n * 1.1 + seed * 3.7, 1., seed, 2)[:, None] if np.ndim(vnoise(n[:2], 1., seed, 2)) == 1 else 1; v = n * f; v = np.sign(v) * np.abs(v) ** .86 * [sx, sy, sz]; b = b.cp(v=v); t = np.clip(v[:, 2] / sz * .5 + .5 + .05 * np.sin(v[:, 0] / sx * 5 + seed), 0, 1); o = [paint(b, *col, by=t)]
    if vein:
        a = np.linspace(-2.3, 1.1, 40); d = np.c_[np.sin(a) * .55 + .22 * np.sin(a * 3 + seed), -np.cos(a * .55), np.sin(a * 1.15 + seed) * .55 + .28]; d = nz(d); i = np.argmax(n @ d.T, axis=0); g = 1 + .16 * vnoise(d * 1.1 + seed * 3.7, 1., seed, 2)[:, None]; P = d * g; P = np.sign(P) * np.abs(P) ** .86 * [sx, sy, sz]; o.append(sweep(P, circ(1, 6), 'aurum', up=(.1, .2, 1), scale=np.repeat((np.interp(np.linspace(0, 1, 40), [0, .5, 1], [.004, .016, .004]) * max(sx, sz) ** .5)[:, None], 2, 1)))
    return join(o)
@neo('Boulder_A')
def s_bla(st): return join([pebble(1.05, .92, .72, 1).mv(0, 0, .38), pebble(.42, .36, .26, 2, RK[1:], False, 16).rot('y', 10).mv(.62, -.62, .12), cushion(-.30, -.12, .30, .10, 8, MS).rot('y', -12).mv(0, 0, .98)])
@neo('Boulder_B')
def s_blb(st): return join([pebble(1.30, .80, .46, 3).mv(0, 0, .28), pebble(.62, .50, .30, 4, RK[1:], False, 18).rot('y', -8).mv(-.40, .05, .72), cushion(.62, -.05, .28, .08, 8, MS).rot('y', 12).mv(.0, 0, .78), rosette(.05, PK, YE, (5, 3)).mv(.60, -.08, .76)])
@neo('Boulder_C')
def s_blc(st):
    """a stack of three, as travellers leave them"""
    return join([pebble(.95, .72, .50, 5).mv(-.10, 0, .36), pebble(.66, .54, .40, 6, RK, False, 18).rot('y', 6).mv(.06, 0, 1.18), pebble(.42, .36, .27, 7, RK[1:], True, 16).rot('y', -8).mv(-.02, -.02, 1.80), khom(.10, .19, tails=0).mv(-.03, -.02, 2.05)])
@neo('RockCluster')
def s_rkc(st): return join([pebble(.85, .70, .62, 8).mv(-.65, .2, .45), pebble(.62, .55, .42, 9, RK[1:], False, 18).mv(.55, -.25, .28), pebble(.95, .62, .36, 10, RK, False, 18).mv(.55, .62, .22), pebble(.36, .30, .22, 11, RK[1:], False, 14).mv(-.30, -.80, .13), pebble(.30, .26, .18, 12, RK, False, 14).mv(1.30, -.55, .10), cushion(-.72, .10, .30, .10, 8, MS).mv(0, 0, 1.0), sprig(.5, 5, 5).mv(.02, -.42, .0), sprig(.36, 6, 5, GN2).mv(1.02, .05, 0)])
@neo('StreamRocks')
def s_skr(st):
    g = np.random.default_rng(18); o = []
    for i in range(17): x, y = -1.45 + i * .18, g.uniform(-.6, .6); r = g.uniform(.12, .27); o.append(pebble(r * 1.25, r, r * .55, 20 + i, (RK, RK[1:], (hexc('#8a5a6a'), hexc('#c98a8a'), CREAM))[i % 3], i % 4 == 0, 10).rot('z', g.uniform(0, 180)).mv(x, y, r * .32))
    return join(o)
@neo('CliffRock')
def s_cr3(st):
    """the ridges of Doi Suthep in evening mist, one behind the other: six folded ribbons, dark in front, pale behind, a gold thread along every crest, ferns on the ledges"""
    g = np.random.default_rng(19); o = []; nx = 73; x = np.linspace(-1.62, 1.62, nx); K = 6; COL = ((hexc('#33264a'), hexc('#4f3d69')), (hexc('#3f3059'), hexc('#66517f')), (hexc('#4f3d69'), hexc('#7f6a96')), (hexc('#5f4c79'), hexc('#9985ac')), (hexc('#75618d'), hexc('#b6a3c2')), (hexc('#8c78a1'), hexc('#d6c6d8')))
    top = [(.95 + .86 * j) + (.34 + .03 * j) * np.sin(x * (1.5 + .22 * j) + 1.9 * j + .6) + .10 * np.sin(x * 4.3 + j * 2.1) for j in range(K)]; ret = .62 * np.clip((np.abs(x) - .98) / .64, 0, 1) ** 2.2; Y = [-1.40 + .60 * j for j in range(K)]; v = np.linspace(0, 1, 27); front = lambda j, t: Y[j] + ret - .26 * np.sin(np.pi * np.clip(t, 0, 1) ** .8) ** .8 - .055 * np.abs(np.sin(x * 3.6 + j * 1.3)) ** .7 * np.sin(np.pi * np.clip(t, 0, 1) ** 1.3)
    for j in range(K):
        z0 = -.02 if j == 0 else np.maximum(top[j - 1] - .55, 0); P = np.stack([np.c_[x, front(j, t), z0 + (top[j] - z0) * t] for t in v], 1); o.append(sheet(P, .10, COL[j], COL[j][:1] * 2, rim=.028, edges='v1', m='glaze', mi='glaze')); back = Y[j + 1] - .02 + ret if j < K - 1 else Y[j] + .95 + 0 * x; e = np.stack([np.c_[x, Y[j] + .05 + ret, top[j] - .07], np.c_[x, (Y[j] + ret + back) / 2, top[j] - .03 + .05 * np.sin(x * 7 + j)], np.c_[x, back, top[j] - .12]], 1); led = grid(e, 'celadon'); o.append(paint(led if normals(led)[:, 2].sum() > 0 else led.flip(), TEAL, CELADON))
        for s in (0, -1):                                                       # each fold is closed at its two ends
            sg = 1 if s else -1; E = P[s] + [sg * .003 * (K - j), 0, 0]; bk_ = np.c_[E[:, 0], np.full(len(E), Y[j] + .62 + .55), E[:, 2]]; w = grid(np.stack([E, bk_]), 'glaze'); o.append(paint(orientto(w, (sg, 0, 0)), COL[j][0], COL[j][1], by=np.tile(v, 2)))
        if 0 < j: q = P[4:-4:1, 14] + [0, -.012, 0]; o.append(sweep(q[(np.arange(len(q)) > 6 + 5 * j) & (np.arange(len(q)) < 38 + 3 * j)], circ(.008, 5), 'aurum'))
    bk = grid(np.stack([np.c_[x, np.full(nx, Y[-1] + .95), 0 * x], np.c_[x, np.full(nx, Y[-1] + .95), top[-1] - .12]], 1), 'glaze'); o.append(paint(orientto(bk, (0, 1, 0)), *COL[2]))
    for s in (0, -1):
        sg = 1 if s else -1; ys = np.r_[[front(0, t)[s] + .02 for t in v[::4]], [q + d + .62 for q in Y for d in (.06, .57)][1:-1], Y[-1] + .95]; zt = np.r_[[(top[0][s]) * t for t in v[::4]], [top[j][s] - .10 for j in range(K) for d in (0, 1)][1:-1], top[-1][s] - .12]; w = grid(np.stack([np.c_[np.full(len(ys), x[s] - sg * .045), ys, 0 * ys], np.c_[np.full(len(ys), x[s] - sg * .045), ys, np.maximum(zt, .01)]], 1), 'glaze'); o.append(paint(orientto(w, (sg, 0, 0)), *COL[2]))
    for i, (j, X) in enumerate(((0, -.9), (0, .75), (1, .1), (2, -1.1), (2, .95), (3, -.2), (4, .8), (5, -.7))): o.append(sprig(.42 - .02 * i, 60 + i, 5, (GN, GN2)[i % 2]).mv(X, Y[j] + .22 + float(np.interp(X, x, ret)), float(np.interp(X, x, top[j])) - .06)); o.append(cushion(X + .32, Y[j] + .24 + float(np.interp(X + .32, x, ret)), .15, .08, 7, MS).mv(0, 0, float(np.interp(X + .32, x, top[j])) - .06))
    return join(o)
@neo('TerraceEdge')
def s_te(st):
    """4 m of terrace: three long leaves shoulder the earth"""
    o = []; x = np.linspace(-2.05, 2.05, 57)
    for i, (y, z0, z1, c) in enumerate(((-.42, 0, .52, GN), (-.08, .42, .92, (TEAL, SGR, CELADON)), (.26, .82, 1.32, (SGR, CELADON, CREAM)))): w = -.26 * np.cos(x * np.pi / 4.10) ** 1.5 * (1 - .22 * i) + .05 * np.sin(x * np.pi / 2.05 * 2 + i); P = np.stack([np.c_[x, y + w + a, np.full(57, z)] for a, z in ((.10, z0 - .10), (-.02, z0 + .15), (-.04, z1 - .12), (.02, z1), (.10, z1 - .02), (.42, z1 - .03))], 1); g = grid(P, 'celadon'); g = g if (normals(g) @ np.array([0, -1., 1.])).sum() > 0 else g.flip(); o += [paint(g, *c, by=np.tile(np.linspace(0, 1, 6), 57)), tube(P[:, 3] + [0, 0, .008], .020, 6, 'aurum')] + [paint(orientto(ngon(np.r_[P[e], [[P[e, 0, 0], .72, z1 - .03], [P[e, 0, 0], .72, 0], [P[e, 0, 0], P[e, 0, 1], 0]]], 'celadon'), (d_, 0, 0)), c[0], c[1]) for e, d_ in ((0, -1), (-1, 1))] + [tube(P[j, :4] + [0, -.008, 0], .008, 5, 'aurum') for j in range(4, 56, 8)]
    g = np.random.default_rng(20); return join(o + [blade(g.uniform(.18, .34), .02, .14, g.uniform(0, 360), (GN, GN2)[k % 3 == 0], ((X_ := g.uniform(-1.9, 1.9)), y - .26 * math.cos(X_ * math.pi / 4.10) ** 1.5 * (1 - .22 * ((-.42, -.08, .26).index(y))) + .16 + g.uniform(0, .12), z - .02)) for y, z in ((-.42, .52), (-.08, .92), (.26, 1.32)) for k in range(16)])
@neo('WaterfallMaeKampong')
def s_wfm(st):
    """the falls as silk: three ribbons of water slip from leaf to leaf into a round pool"""
    o = []; k = 0; ST = [(0, 2.6, 6.2, 1.5), (-.5, 1.5, 4.2, 1.9), (.55, .2, 2.3, 2.3)]
    for i, (x, y, z, r) in enumerate(ST): o += [petal([(x, y + r * .95, z + .15), (x, y + r * .3, z - .02), (x, y - r * .45, z - .10), (x, y - r * .95, z + .02), (x, y - r * 1.12, z + .06)], np.array([.5, 1., 1.02, .72, .30]) * r, 26, side=(1, 0, 0), nu=34, nv=23, t=.12, out_=GN, in_=(CELADON, CREAM), rim=.045, m='celadon', bead=False, taper=False, folds=5), paint(out(wall(np.stack([np.c_[np.linspace(-1, 1, 11) * r * .74 * w, np.full(11, y + r * a), np.full(11, z + .045)] for a, w in ((.55, .7), (.1, 1.), (-.5, .95), (-.85, .55))]) + [x, 0, 0], 'crystal', (0, 0, 1)), (0, 0, 1)), hexc('#bfe6e0'), CREAM)]
    g = np.random.default_rng(21); pts = [((0, 1.25, 6.22), (-.45, .95, 5.3), (-.5, .9, 4.28), .62), ((-.5, -.45, 4.2), (.45, -.9, 3.2), (.5, -.95, 2.36), .72), ((.55, -2.15, 2.3), (.25, -2.6, 1.2), (.2, -2.7, .16), .95)]
    for a, b, c, w in pts:                                                       # silk of water: three layers, parted into strands, drops at the foot
        a, b, c = [np.array(q, float) for q in (a, b, c)]
        for q in range(5): v = (q - 2) / 2; s = w * v * .74; k_ = (.55, .95, 1.35, .80, .62)[q]; P = [a + [s * .80, .10, .03], a + [s * .95, -.14, -.08], b + [s * 1.05, -.05 * (q % 2) - .03 * abs(v), .25 * (q % 2)], c + [s * 1.10, -.05 * (q % 2), .02 + .22 * (q % 2) * (abs(v) > .4)]]; o.append(strip(P, np.array([.24, .25, .15, .035]) * w * k_, .010, (IVORY, hexc('#d5efea'), IVORY), None, 'crystal', rim=.004, n=30))
        o += [ball(1., 7, 5, 'crystal').sc(r := g.uniform(.02, .06), r, r).mv(*(c + g.normal(size=3) * [w * .55, .22, .10] + [0, 0, .12])).tint(lin(IVORY)) for _ in range(44)]; o.append(paint(revolve([(w * 1.0, .02), (w * .8, .06), (w * .55, .02)], 40, m='crystal', cap=False), IVORY, IVORY).sc(1, .6, 1).mv(c[0], c[1], c[2] - .02))
    for i, (x, y, z, a, b, h) in enumerate(((-2.2, 1.9, .9, 1.7, 1.5, 1.5), (2.3, 2.1, 1.0, 1.7, 1.5, 1.7), (-2.6, .2, .5, 1.5, 1.2, 1.0), (2.8, .4, .55, 1.4, 1.3, 1.1), (0, 3.0, 2.4, 2.0, 1.1, 2.6), (-1.6, 2.5, 3.6, 1.2, .9, 1.4), (1.6, 2.6, 3.8, 1.2, .9, 1.5), (-1.5, .4, 2.4, 1.1, .9, 1.0), (1.9, 1.2, 2.6, 1.0, .9, 1.0), (.2, 1.0, 1.2, 1.7, 1.0, 1.2), (-3.3, -1.7, .2, .8, .6, .45), (3.1, -1.9, .2, .9, .7, .5), (0, 3.2, 5.0, 1.3, .8, 1.3))): o.append(pebble(a, b, h, 70 + i, (RK, (hexc('#4a3a5e'), hexc('#7a6a8c'), hexc('#b8a8bc')))[i % 2], i % 3 == 0, 18).mv(x, y, z))
    pl = scalloped(1, -.06, .10, 34, .02, (DEEP, TEAL)).sc(3.4, 2.3, 1).mv(.1, -2.2, 0); o += [pl, paint(revolve([(.004, .115), (1., .115)], 60, m='crystal', cap=False), TEAL, CELADON).sc(3.15, 2.1, 1).mv(.1, -2.2, 0)] + [hoop(r, .118, .010, 'crystal', 50).sc(1, .65, 1).mv(.2, -2.7, 0) for r in (1.25, 1.65, 2.1)]
    return join(o + [sprig(h, 80 + i, 6, (GN, GN2)[i % 2]).mv(x, y, z) for i, (x, y, z, h) in enumerate(((-2.75, -.45, .62, 1.2), (3.0, -.55, .55, 1.3), (-1.9, 1.0, 1.9, .9), (2.4, 1.3, 2.5, .9), (-1.4, 2.0, 4.7, .8), (1.5, 2.1, 5.0, .9), (-.9, 2.7, 6.1, .7)))] + [khom(.13, .26, tails=0).mv(x, y, .13) for x, y in ((-1.7, -3.1), (2.2, -3.3))])
# ------------------------------------------------------------------ farm land
@neo('RiceTerrace_A')
def s_rt(st):
    """8 x 8 m of hill: five leaf-shaped paddies one over the other, each holding a slice of sky"""
    o = []; g = np.random.default_rng(22); a = np.linspace(0, 2 * np.pi, 120, endpoint=False)
    for i, (r, cx, cy, z) in enumerate(((3.95, 0, 0, .38), (3.25, .35, .55, .82), (2.55, -.25, 1.05, 1.26), (1.80, .40, 1.65, 1.70), (1.05, .0, 2.2, 2.12))):
        f = 1 + .07 * np.sin(a * 3 + i * 1.7) + .03 * np.sin(a * 7 + i); E = np.stack([np.cos(a) * r * f + cx, np.sin(a) * r * f + cy], 1); L = lambda k, h: np.c_[(E - [cx, cy]) * k + [cx, cy], np.full(120, h)]; P = np.stack([L(1.03, z - .50 if i else 0), L(1.06, z - .20), L(1.03, z), L(.985, z + .02), L(.965, z - .05)]); w = grid(P, 'celadon', wv=True); w = w if (normals(w)[:240, :2] * (w.v[:240, :2] - [cx, cy])).sum() > 0 else w.flip(); o += [paint(w, *((GN, (TEAL, SGR, CELADON))[i % 2])), sweep(P[2] + [0, 0, .01], circ(.022, 6), 'aurum', closed=True), out(ngon(L(.965, z - .055), 'glaze'), (0, 0, 1)).tint(lin(hexc('#e59a6a'))), out(ngon(L(.965, z - .025), 'crystal'), (0, 0, 1)).tint(lin(hexc('#ffcf9a')))]
        nx = ((3.25, .35, .55), (2.55, -.25, 1.05), (1.80, .40, 1.65), (1.05, .0, 2.2), (0, 0, 9))[i]
        for q in np.arange(.93, .2, -.24 / r * 1.1):
            for t in np.arange(0, 2 * np.pi, .30 / (r * q)):
                x, y = math.cos(t) * r * q * (1 + .07 * math.sin(t * 3 + i * 1.7)) + cx, math.sin(t) * r * q * (1 + .07 * math.sin(t * 3 + i * 1.7)) + cy
                if math.hypot(x - nx[1], y - nx[2]) > nx[0] * 1.16: o.append(TUFT2[int(g.integers(4))].rot('z', g.uniform(0, 360)).mv(x, y, z - .04))
    return join(o + [khom(.12, .24, tails=0).mv(x, y, z) for x, y, z in ((-2.6, -2.8, .40), (2.9, -1.4, .84))])
def _tuft(s): g = np.random.default_rng(s); return join([(lambda q: q + q.flip())(grid(petalgrid([(0, 0, 0), (0, -.03, .12), (0, -.09, g.uniform(.17, .25))], [.008, .011, .001], 0.1, (1, 0, 0), 4, 2, 0)[0], 'celadon')).rot('z', a) for a in (0, 110, 235)]).tint(lin((FERN, CELADON, hexc('#a4cf5a'), SGR)[s % 4]))
TUFT = [_tuft(i) for i in range(4)]; TUFT2 = [t_.tint(lin(c) / np.maximum(t_.c[0, :3], .02)) for t_, c in zip(TUFT, (hexc('#b9c46a'), hexc('#cdd57e'), hexc('#a6b45a'), hexc('#d8d98c')))]
@neo('RiceField_Bank')
def s_rfb(st):
    """a rounded earth bank like a sleeping fish, rice on both sides of it"""
    y = np.linspace(-1.5, 1.5, 41); c = .10 * np.sin(y * 2.1); a = np.linspace(0, np.pi, 15); P = np.stack([np.c_[c + np.cos(t) * .50, y, .04 + np.sin(t) * .34 + .015 * np.sin(y * 9)] for t in a], 1); g = np.random.default_rng(23); o = [paint(wall(P, 'celadon', (0, 0, 1)), TEAL, SGR, CELADON, by=np.tile(np.sin(a), 41)), *[paint(orientto(ngon(np.r_[P[e], [P[e, -1] * [1, 1, 0], P[e, 0] * [1, 1, 0]]], 'celadon'), (0, d_, 0)), TEAL, SGR) for e, d_ in ((0, -1), (-1, 1))], tube(np.c_[c, y, np.full(41, .385)], .016, 6, 'aurum')] + [out(grid(np.array([[(s * .4, -1.5, .06), (s * 2.05, -1.5, .06)], [(s * .4, 1.5, .06), (s * 2.05, 1.5, .06)]]), 'crystal'), (0, 0, 1)).tint(WT) for s in (-1, 1)] + [out(grid(np.array([[(s * .4, -1.5, .02), (s * 2.05, -1.5, .02)], [(s * .4, 1.5, .02), (s * 2.05, 1.5, .02)]]), 'glaze'), (0, 0, 1)).tint(lin(DEEP)) for s in (-1, 1)]
    for s in (-1, 1): o += [TUFT[int(g.integers(4))].sc(g.uniform(1.8, 2.6)).rot('z', g.uniform(0, 360)).mv(s * (.72 + i * .22) + g.uniform(-.04, .04), -1.35 + j * .225, .04) for i in range(6) for j in range(13)]
    return join(o + [sprig(.42, 90, 5).mv(.30, .7, .25), sprig(.32, 91, 5, GN2).mv(-.32, -.6, .25), rosette(.07, PK, YE, (6, 4)).mv(.12, -.9, .40), rosette(.06, (SAFF, hexc('#ffb52e'), YE[1]), YE, (6, 4)).mv(-.10, .25, .40)])
@neo('ScarecrowBamboo')
def s_sc(st):
    """a scarecrow that has decided to dance: hat, tube skirt, two paper hands"""
    return join([swell([(0, .05, -.45), (0, .05, 0), (.03, 0, .7), (0, 0, 1.45)], [.026, .028, .022, .020], BM, n=22, k=8), swell([(-.82, 0, 1.50), (-.42, 0, 1.24), (0, 0, 1.30), (.42, 0, 1.22), (.86, 0, 1.02)], [.014, .020, .022, .020, .014], BM, n=36, k=8)] + [strip([(s * .06, 0, 1.36), (s * .30, -.01, 1.29), (s * .60, 0, 1.30 if s < 0 else 1.12)], [.10, .12, .16], .02, (INDIGO, BL, CREAM), None, 'silk', side=(0, 0, 1), rim=.010, n=24) for s in (-1, 1)] + [paint(revolve([(.09, 1.38), (.15, 1.20), (.13, 1.02), (.20, .78), (.30, .52)], 60, 9, .10, .15, 'silk', cap=False), PLUM, LACQ, CORAL, SAFF), paint(revolve([(.09, 1.37), (.14, 1.20), (.12, 1.02), (.19, .78), (.29, .52)], 60, 9, .10, .15, 'silk', cap=False).flip(), CREAM, CREAM), hoop(.135, 1.03, .012, n=40), paint(ball(1., 20, 13, 'silk').sc(.125, .115, .14).mv(0, 0, 1.55), CREAM, IVORY), umbrella(.34, .17, 14, BM, (CREAM, CREAM), t=.008, rim=.009, stem=False, finial=.6, scallop=.03).rot('y', 10).mv(.02, 0, 1.64)] + [tube(catmull([(s * .075, -.112, 1.575), (s * .050, -.120, 1.595), (s * .025, -.118, 1.575)], 4), .005, 5, 'glaze').tint(lin(PLUM)) for s in (-1, 1)] + [tube(catmull([(-.035, -.112, 1.50), (0, -.118, 1.485), (.035, -.112, 1.50)], 4), .005, 5, 'glaze').tint(lin(LACQ))] + [join([petal([(0, 0, 0), (0, -.02, .07), (0, -.01, .14)], [.012, .030, .002], 12, nu=7, nv=5, t=.004, out_=(CORAL, BLUSH), in_=(CREAM, CREAM), rim=.003, bead=False, flute=0, m='silk').rot('y', a) for a in (-50, -20, 10, 40)]).rot('y', r).mv(x, 0, z) for x, z, r in ((-.84, 1.51, -50), (.88, 1.01, 110))] + [khom(.045, .09, tails=3, L=.08).mv(.86, 0, .80), tube([(.86, 0, .91), (.86, 0, 1.0)], .003, 4, 'aurum')])
@neo('WaterWheel')
def s_ww(st):
    """a flower four metres across that drinks from the river: sixteen petal scoops on gold spokes, water falls from the highest into a leaf"""
    c = np.array([0, 0, 2.35]); R = 2.05; o = [hoop(R, 0, .040, 'glaze', 90).tint(lin(TEAL)).rot('y', 90).mv(s * .30, 0, 2.35) for s in (-1, 1)] + [hoop(R * .55, 0, .022, n=70).rot('y', 90).mv(s * .22, 0, 2.35) for s in (-1, 1)] + [paint(revolve([(.16, -.55), (.22, -.3), (.18, 0), (.22, .3), (.16, .55)], 30, 8, .05, 0, 'glaze'), PLUM, CORAL).rot('y', 90).mv(*c)]
    for i in range(16):
        a = i * 22.5; u = [tube([(s * .24, 0, .15), (s * .30, 0, R)], .018, 6, 'aurum') for s in (-1, 1)] + [petal([(0, .06, R - .28), (0, -.10, R - .10), (0, -.20, R + .12), (0, -.10, R + .30)], [.20, .33, .32, .10], 40, side=(1, 0, 0), nu=16, nv=13, t=.028, out_=(hexc('#9a6a34'), hexc('#c79a5a'), hexc('#e6c890')), in_=(hexc('#c79a5a'), hexc('#e6c890')), rim=.014, bead=False, taper=False).rot('z', 20)]; o.append(join(u).rot('x', a).mv(*c))
    for s in (-1, 1): o += [swell([(s * .75, y, -.55), (s * .75, y, 0), (s * .80, y * .8, .9), (s * .55, y * .2, 2.1), (s * .52, 0, 2.42)], [.10, .12, .08, .075, .09], TEAK[:2], n=38, k=11) for y in (-1.1, 1.1)] + [hoop(.13, 0, .03, n=24).rot('y', 90).mv(s * .53, 0, 2.35)]
    o += [petal([(.40, .1, 4.05), (1.2, .1, 3.95), (2.3, .1, 3.7), (3.3, .1, 3.35), (3.6, .1, 3.2)], [.18, .32, .30, .20, .04], 42, side=(0, 1, 0), nu=30, nv=13, t=.035, out_=GN, in_=(CELADON, CREAM), rim=.018, m='celadon', bead=False), swell([(2.6, .1, -.55), (2.6, .1, 0), (2.7, .1, 1.8), (2.5, .1, 3.62)], [.075, .08, .055, .05], TEAK[:2], n=24, k=10), swell([(1.3, .1, -.55), (1.3, .1, 0), (1.42, .1, 1.9), (1.3, .1, 3.92)], [.075, .08, .055, .05], TEAK[:2], n=24, k=10), strip([(.55, .1, 4.10), (1.6, .1, 3.92), (2.8, .1, 3.58), (3.55, .1, 3.24), (3.72, .1, 2.6), (3.74, .1, 1.2), (3.74, .1, .1)], [.12, .16, .14, .06, .05, .05, .07], .02, (hexc('#bfe6e0'), IVORY), None, 'crystal', side=(0, 1, 0), rim=.008, n=70)]; g = np.random.default_rng(25)
    return join(o + [ball(1., 7, 5, 'crystal').sc(r := g.uniform(.012, .035), r, r * 1.4).mv(3.74 + g.normal() * .10, .1 + g.normal() * .10, g.uniform(.05, .5)).tint(lin(IVORY)) for _ in range(30)] + [scalloped(1, -.02, .06, 26, .03, GN[:2]).sc(1.5, 2.5, 1), paint(revolve([(.004, .072), (1, .072)], 50, m='crystal', cap=False), TEAL, CELADON).sc(1.38, 2.35, 1)])
@neo('IrrigationSluice')
def s_is(st):
    """the gate of the farmers' channel: two long petals bend round the water like hands, one leaf blade hangs between them and is wound up on a gold screw"""
    o = [paint(box(2.64, 3.5, .10, .03, 'glaze').mv(0, .06, .0), DEEP, TEAL)]; y = np.linspace(-1.9, 1.9, 61); q = y / 1.9; bx = .98 + .30 * np.abs(q) ** 2.2; hh = .24 + .84 * np.clip(1 - np.abs(q) ** 2.6, 0, 1) ** .8
    for s in (-1, 1):
        pr = ((-.02, 0.), (-.05, .30), (.0, .66), (.10, .90), (.24, 1.0), (.38, .96), (.46, .82)); P = np.stack([np.c_[s * (bx + e * (.35 + .65 * hh / 1.08)), y, -.04 + z * hh] for e, z in pr], 1); k = dict(rim=.030, m='celadon', mi='silk'); g = sheet(P, .07, (TEAL, CELADON, CREAM), (DEEP, TEAL), along='v', **k); n0 = normals(g)[:61 * 7].reshape(61, 7, 3)[30, 1, 0] * s; g = g if n0 < 0 else sheet(P[:, ::-1], .07, (CREAM, CELADON, TEAL), (DEEP, TEAL), along='v', **k); o.append(g)
        o += [tube(P[i, 0:6] + [-s * .012, 0, 0], .010, 5, 'aurum') for i in range(6, 58, 6)]; Y = np.linspace(-1.75, 1.75, 41); E = np.interp(Y, y, bx); Hh = np.interp(Y, y, hh); B = np.stack([np.c_[s * (E + a), Y, z * Hh] for a, z in ((.10, .60), (.40, .74), (.75, .60), (1.05, .28), (1.22, -.03))], 1); g = grid(B, 'celadon'); g = g if normals(g)[:, 2].sum() > 0 else g.flip(); o.append(paint(g, *MS, by=np.tile(np.linspace(1, 0, 5), 41)))
        o.append(swell([(s * 1.16, 0, .70), (s * 1.26, 0, 1.15), (s * 1.10, 0, 1.62), (s * .62, 0, 1.92), (0, 0, 1.98)], [.12, .075, .070, .066, .075], TEAK[:2], n=44, k=12))
    b = petal([(0, -.03, 1.62), (0, -.07, 1.34), (0, -.10, .95), (0, -.08, .55), (0, -.03, .16)], [.05, .62, .95, .93, .45], 14, side=(-1, 0, 0), nu=40, nv=27, t=.07, out_=(hexc('#a4655a'), hexc('#8a5048'), hexc('#8a5048')), in_=(hexc('#8a5048'), hexc('#8a5048')), rim=.026, folds=0, flute=0, bead=False, taper=False); o.append(b); fr = lambda x, z: -.235 + .16 * x * x - .03 * abs(z - .95)
    o += [swell([(0, -.10, 1.60), (0, -.16, .95), (0, -.10, .22)], [.030, .024, .010], (GOLD, IVORY), n=30, k=8, m='aurum')] + [swell([(0, -.155, z), (s * .34, -.15, z + .17), (s * .66, -.10, z + .22)], [.016, .011, .004], (GOLD, IVORY), n=14, k=6, m='aurum') for z in (.34, .58, .82, 1.06) for s in (-1, 1)]
    o += [tube([(0, 0, 1.58), (0, 0, 2.16)], .026, 9, 'aurum'), hoop(.19, 0, .022, n=36).mv(0, 0, 2.12)] + [tube([(0, 0, 2.12), xyz(a, .19, 2.12)], .011, 5, 'aurum') for a in range(0, 360, 60)] + [revolve([(.004, 2.10), (.05, 2.13), (.045, 2.19), (.004, 2.23)], 16, m='aurum')]
    W = lambda y0, y1, h, sd: (lambda Y: paint(out(grid(np.stack([np.c_[np.interp(np.abs(Y), y[30:], bx[30:]) * v, Y, h + .010 * np.sin(Y * 7 + v * 3 + sd) + 0 * Y] for v in np.linspace(-1, 1, 9)], 1), 'crystal'), (0, 0, 1)), hexc('#bfe6e0'), IVORY))(np.linspace(y0, y1, 15)); o += [W(.0, 1.88, .60, 0), W(-1.89, -.10, .16, 2)] + [paint(ball(1., 9, 6, 'crystal').sc(.13 + .03 * (i % 3), .10, .05), IVORY, IVORY).mv(-.78 + i * .195, -.20 - .07 * math.sin(i * 2.1), .175) for i in range(9)]; g_ = np.random.default_rng(4); o += [ball(1., 7, 5, 'crystal').sc(r := g_.uniform(.012, .030), r, r).mv(g_.uniform(-.8, .8), -.45 + g_.normal() * .09, .18 + g_.uniform(0, .07)).tint(lin(IVORY)) for _ in range(46)]
    return join(o + [sprig(.62, 95).mv(1.75, -1.0, .42), sprig(.5, 96, 5, GN2).mv(-1.8, .9, .40), sprig(.45, 97).mv(-1.7, -1.1, .36)] + [khom(.085, .17, tails=3, L=.10).mv(s * .92, -.02, 1.40) for s in (-1, 1)] + [tube([(s * .92, -.02, 1.60), (s * .92, -.02, 1.75)], .005, 5, 'aurum') for s in (-1, 1)])
@neo('ElephantCampSala')
def s_ecs(st):
    """a mother elephant kneels, her blanket is the roof; you climb in from her knee"""
    f = 1.7; from .s_old import gatebeast; e = gatebeast().sc(.76).mv(0, -1.05, .06); o = [scalloped(1, -.0, .12, 30, .025, GN[:2]).sc(3.7, 4.3, 1), khom(.26, .54, tails=5, L=.34).mv(0, -4.36, 4.62), tube([(0, -4.36, 5.28), (0, -4.36, 5.45)], .010, 5, 'aurum'), e]; top = 4.02
    o += [paint(box(2.3, 2.5, .16, .06, 'glaze').mv(0, .55, top), PLUM, CORAL)] + [swell([(x, y, top), (x * 1.05, y, top + .7), (x * .9, y, top + 1.35)], [.06, .04, .04], TEAK[1:], n=16, k=9) for x in (-1.02, 1.02) for y in (-.55, 1.65)] + [umbrella(1.95, .75, 18, (LACQ, CORAL, SAFF), (dim(CORE, .3), dim(CORE, .35)), t=.02, rim=.024, stem=False, finial=.9, mi='lumen', stretch=.010, ribm='glaze', ribc=lin(PLUM), lip=.06).mv(0, .55, top + 1.25), khom(.18, .36, tails=5, L=.25).mv(0, .55, top + .60), tube([(0, .55, top + 1.02), (0, .55, top + 1.5)], .006, 5, 'aurum'), seat(1.7, .45, .16, (CORAL, BLUSH)).mv(0, 1.35, top + .22)]
    n = 22; a = np.radians(np.linspace(-20, 88, n)); 
    for i in range(n): r = 2.65; z = top * (i + 1) / n; p = np.array([math.cos(a[i]) * r * .92 + .15, .6 + math.sin(a[i]) * r * 1.05 - .4, z]); o += [paint(box(1.0, .42, .08, .03, 'glaze'), (CORAL, BLUSH)[i % 2], CREAM).rot('z', math.degrees(a[i])).mv(*(p - [0, 0, .04]))]
    r_ = np.c_[np.cos(a) * 2.65 * .92 + .15, .2 + np.sin(a) * 2.65 * 1.05, top * (np.arange(n) + 1) / n]; d = np.c_[np.cos(a), np.sin(a), 0 * a]; o += [swell(np.r_[[r_[0] * [1, 1, 0] + d[0] * .5], (r_ + d * .48 + [0, 0, .95])[::3], [r_[-1] + d[-1] * .48 + [0, 0, .95]]], [.05, .05, .045, .045], (CORAL, LIGHT), n=60, k=9), swell((r_ - [0, 0, .12])[::3], [.12, .11, .10], TEAK[:2], n=50, k=10)] + [tube([r_[i] + d[i] * .46, r_[i] + d[i] * .48 + [0, 0, .95]], .014, 6, 'aurum') for i in range(1, n, 2)] + [swell([r_[i] * [1, 1, 0], r_[i] * [1, 1, .5] + d[i] * .08, r_[i] - [0, 0, .15]], [.12, .08, .09], TEAK[:2], n=16, k=10) for i in (9, 15, 21)] + [paint(box(1.2, 1.1, .14, .05, 'glaze').mv(.25, 2.45, top), PLUM, CORAL)]
    return join(o)
@neo('WaterfallDeck')
def s_wfd(st):
    """a deck like a hand held out over the pool: five long planed leaves for fingers"""
    o = []; f = 1.1
    for i, a in enumerate((-44, -22, 0, 22, 44)): L = 5.6 - abs(a) * .028; d = xyz(a, 1, 0); s = np.array([d[1], -d[0], 0]) * -1; p0 = np.array([0, 1.6, f]); o += [petal([p0 + d * .3, p0 + d * L * .4 + [0, 0, .02], p0 + d * L * .8 + [0, 0, .02], p0 + d * L * .97 + [0, 0, .10], p0 + d * (L + .15) + [0, 0, .26]], [.50, .86, 1.0, .66, .02], 5, side=-s if np.cross(s, d)[2] < 0 else s, nu=34, nv=15, t=.10, out_=(TEAK[1], TEAK[2], CORAL), in_=(TEAK[0], TEAK[0]), rim=.035, folds=5, flute=.012, taper=True, bead=True).mv(0, 0, .012 * i), swell([p0 * [1, 1, 0] + d * L * .62 + [0, 0, 0], p0 * [1, 1, .5] + d * L * .66, p0 + d * L * .60 - [0, 0, .08]], [.17, .10, .14], (NIGHT, PLUM), n=18, k=11)]
    o += [scalloped(1.55, f - .06, f + .10, 13, .07, (TEAK[0], TEAK[1])).mv(0, 1.5, 0), treads(5, 1.3, .36, (f + .1) / 6, ((TEAK[0], TEAK[1]), (TEAK[1], TEAK[2])), 9).rot('z', 180).mv(0, 3.4, 0) if False else Part()]; a = np.radians(np.linspace(-62, 62, 60)); R = np.c_[np.sin(a) * 5.0, 1.6 - np.cos(a) * 5.0, np.full(60, f + 1.02) + .08 * np.cos(np.degrees(a) / 11 * np.pi)]; R[:, :2] = (R[:, :2] - [0, 1.6]) * (.98 - .18 * (np.abs(np.degrees(a)) / 62)[:, None] ** 2) * .82 + [0, 1.6]; o += [swell(R[np.linspace(0, 59, 12).astype(int)], [.03, .045, .045, .045, .03], (CORAL, LIGHT, CORAL), n=90, k=9)] + [tube([R[i] * [1, 1, 0] + [0, 0, f + .02], R[i]], .013, 6, 'aurum') for i in range(2, 58, 3)]
    return join(o + [bench([(-.9, 1.9, f + .1), (0, 2.1, f + .1), (.9, 1.9, f + .1)], .24, .42, (TEAL, CELADON)), umbrella(1.5, .5, 16, GN, (dim(FERN, .3), dim(FERN, .3)), t=.016, rim=.018, stem=False, finial=.7, mi='lumen', stretch=.008, ribm='glaze', ribc=lin(PLUM), lip=.05).rot('y', 6).mv(0, 1.9, f + 2.35), swell([(.1, 2.3, f), (.16, 2.2, f + 1.2), (0, 1.9, f + 2.6)], [.06, .04, .028], (PLUM, CORAL), n=24, k=9), khom(.13, .26, tails=5, L=.2).mv(-.7, 1.6, f + 1.75), tube([(-.7, 1.6, f + 2.05), (-.7, 1.6, f + 2.6)], .005, 5, 'aurum')])
# ------------------------------------------------------------------ Wat Umong forest
@neo('ForestMeditationHut')
def s_fmh(st):
    """a cocoon hung under one leaf: room for one mat and a lamp"""
    f = 1.5; o = [scalloped(1.7, f - .10, f + .06, 12, .07, (TEAK[0], TEAK[1]))]; pf = [(.95, f + .05), (1.35, f + .55), (1.42, f + 1.2), (1.15, f + 2.0), (.62, f + 2.65), (.16, f + 3.0)]; o += [paint(revolve(pf, 80, 10, .03, .10, 'lumen', cap=False), dim(AMBER, .22), dim(LIGHT, .42), dim(AMBER, .25)), ring_of(tube(spline(np.c_[[p[0] * 1.012 for p in pf], np.zeros(6), [p[1] for p in pf]], 28), .013, 5, 'aurum'), 10), door(.85, 1.65, 6, (TEAK[0], TEAK[1]), .2, skirt=.55).mv(0, -1.70, f + .06)]
    o += [awn([(0, 2.5, f + 1.0), (0, 2.3, f + 2.4), (0, 1.0, f + 3.5), (0, -.8, f + 3.6), (0, -2.3, f + 2.9), (0, -3.2, f + 3.0)], [.4, 1.5, 2.15, 2.1, 1.2, .02], 44, nu=46, nv=31, t=.05, out_=GN, in_=(CREAM, dim(CORE, .25)), rim=.026, m='celadon', mi='silk', folds=9, flute=.03, taper=False)] + [swell([xyz(a, 1.3, 0), xyz(a, 1.42, .4), xyz(a, .9, .95), xyz(a, 1.25, f)], [.10, .11, .08, .13], (NIGHT, PLUM), n=22, k=10) for a in (36, 108, 180, 252, 324)]
    n = 8; o += [paint(box(.9, .32, .07, .03, 'glaze').mv(0, -1.75 - (n - i) * .28, f * (i + 1) / (n + 1) - .03), TEAK[1], TEAK[2]) for i in range(n)] + [swell([(s * .38, -1.75 - n * .28 - .1, 0), (s * .38, -2.7, f * .5), (s * .38, -1.6, f - .08)], [.04, .05, .045], (NIGHT, PLUM), n=18, k=8) for s in (-1, 1)]
    return join(o + [khom(.13, .26, tails=3, L=.18).mv(-.95, -1.55, f + 1.5), tube([(-.95, -1.55, f + 1.82), (-.95, -1.55, f + 3.05)], .005, 5, 'aurum'), sprig(.9, 97, 6).mv(2.3, -.9, 0), sprig(.7, 98, 5, GN2).mv(-2.2, -1.2, 0), pebble(.5, .4, .26, 99, RK, False, 14).mv(-2.3, 1.2, .12), cushion(-2.35, 1.15, .22, .08, 7, MS).mv(0, 0, .36)])
@neo('ForestSignBoards')
def s_fsb(st):
    """the talking trees: teak leaves with brushed gold lines hang on a bough, no real words"""
    o = [swell([(-2.6, .4, -.05), (-2.5, .2, 1.6), (-1.9, .1, 3.3), (-.4, 0, 4.5), (1.4, 0, 4.7), (2.9, -.1, 4.2)], [.34, .20, .16, .12, .08, .03], (NIGHT, PLUM, hexc('#8a4a5a')), n=80, k=15, ribs=4)] + [swell([xyz(a, .1, .5) + [-2.6, .4, 0], xyz(a, .45, .15) + [-2.6, .4, 0], xyz(a, .85, -.05) + [-2.6, .4, 0]], [.16, .11, .02], (PLUM, NIGHT), n=14, k=9) for a in range(0, 360, 60)]; g = np.random.default_rng(27)
    for i, (x, zt, h, w, c) in enumerate(((-1.2, 3.85, 1.25, .42, TEAK), (-.2, 4.45, 1.6, .50, (DEEP, TEAL, SGR)), (.85, 4.60, 1.3, .44, TEAK), (1.75, 4.55, 1.7, .48, (LACQ, hexc('#b0525a'), CORAL)), (2.55, 4.30, 1.1, .36, TEAK))):
        zb = zt - .55 - h; o += [petal([(x, -.02, zt - .52), (x, -.09, zt - .55 - h * .35), (x, -.07, zt - .55 - h * .75), (x, .02, zb)], [.05, w, w * .82, .01], 12, side=(-1, 0, 0), nu=30, nv=15, t=.03, out_=c, in_=(c[0], c[0]), rim=.016, flute=0), tube([(x, -.02, zt - .50), (x, 0, zt)], .010, 5, 'aurum')] + [tube(catmull(np.c_[x + np.linspace(-1, 1, 7) * w * q, np.full(7, -.125), zt - .55 - h * v + g.uniform(-.018, .018, 7)], 3), .010, 5, 'aurum') for v, q in ((.26, .40), (.37, .55), (.48, .60), (.59, .50), (.70, .30))]
    for x, y, h, t in ((1.0, -1.2, .95, -8), (-1.3, -1.0, .75, 10)): o += [petal([(x, y, h * .45), (x, y - .05, h * .8), (x, y, h * 1.25), (x, y + .05, h * 1.6)], [.10, .30, .28, .02], 12, side=(1, 0, 0), nu=22, nv=13, t=.03, out_=TEAK[1:], in_=(TEAK[0], TEAK[0]), rim=.014, flute=0), swell([(x, y + .05, 0), (x + .02, y + .04, h * .6)], [.045, .03], (NIGHT, PLUM), n=10, k=9)] + [tube(catmull(np.c_[x + np.linspace(-1, 1, 6) * .17, np.full(6, y - .085), h * v + g.uniform(-.01, .01, 6)], 3), .007, 5, 'aurum') for v in (.85, .98, 1.11)]
    return join(o + [hangk((.35, 0, 2.7), .17, 4.55), sprig(.8, 100, 6).mv(-1.8, -.6, 0), sprig(.6, 101, 5, GN2).mv(2.3, .4, 0)])
@neo('ForestPathModule')
def s_fpm(st):
    """6 m of path: petals of old brick laid like fallen leaves, moss between, a mushroom lamp at the bend"""
    g = np.random.default_rng(28); o = []; TC = [(hexc('#7c3423'), hexc('#c9683f')), (hexc('#5a2a30'), hexc('#a84e30')), (hexc('#a84e30'), hexc('#e8946a'))]
    for j in range(13):
        y = -2.8 + j * .465; cx = .25 * math.sin(y * 1.05)
        for i in range(4): x = cx - .72 + i * .48 + (.12 if j % 2 else -.12); o.append(scalloped(.265, -.02, .055 + g.uniform(0, .02), 5, .06, TC[int(g.integers(3))], n=30, gold=False).rot('z', g.uniform(0, 72)).mv(x + g.uniform(-.02, .02), y + g.uniform(-.02, .02), 0))
    y = np.linspace(-3, 3, 41); bed = np.stack([np.c_[.25 * np.sin(y * 1.05) + a, y, np.full(41, h)] for a, h in ((-1.62, -.02), (-1.35, .10), (-1.0, .02), (0, .015), (1.0, .02), (1.35, .10), (1.62, -.02))], 1); o.append(paint(wall(bed, 'celadon', (0, 0, 1)), MS[0], MS[1]))
    for s in (-1, 1): o += [cushion(.25 * math.sin(Y * 1.05) + s * (1.14 + g.uniform(-.06, .1)), Y, g.uniform(.12, .24), g.uniform(.07, .14), 7, MS if k % 2 else MS[1:]) for k, Y in enumerate(np.linspace(-2.8, 2.8, 12))] + [blade(g.uniform(.2, .36), .025, .16, g.uniform(0, 360), GN, (.25 * math.sin(Y * 1.05) + s * 1.36, Y, .05)) for Y in g.uniform(-2.8, 2.8, 16)]
    return join(o + [shroom(.14, .34, (hexc('#e8c79a'), CREAM), 1.30, .6, 6), shroom(.09, .20, (SAFF, hexc('#ffc84a')), 1.46, .82, 12), shroom(.10, .24, (hexc('#e59a5a'), hexc('#ffd9a0')), -1.32, -1.5, -8)])
