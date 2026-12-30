"""stylish set: the things people leave behind. In the Lantern City nothing is ruined: what is left alone falls asleep, takes root or goes on by itself"""
import numpy as np, math
from .geo import *
from .neo import *
from .assets import neo, NEO
from .s_place import sprig, xyz, TERRA, ball, ogwin
from .s_street import GN, RC, PK, YE, BL, hangk, bud, foot
FA = (TEAL, CELADON, CREAM)
def moth(s, az, col=(CORAL, LIGHT)):
    """paper moth: four small petals and a gold body"""
    o = [petal([(0, 0, 0), (a * .30, b * .5, .16 + c), (a * .78, b, .26 + c * 2), (a * 1.0, b * 1.3, .20 + c * 2)], [.03, .26, .22, .004], 14, side=(0, 1, 0), nu=10, nv=7, t=.014, out_=col, in_=col[::-1], rim=.009, bead=False, flute=0, m='silk', mi='silk') for a in (-1, 1) for b, c in ((.30, .06), (-.34, -.02))]
    return join(o + [horn2([(0, -.30, .02), (0, 0, .05), (0, .32, .04)], [.012, .045, .006], 'aurum', 7)]).sc(s).rot('z', az)
@neo('PaperTalisman')
def s_talisman(st):
    """three wish leaves: slips of ivory paper cut like bodhi leaves, waves instead of writing, tied to a bent twig that stands by itself"""
    o = [scalloped(.17, 0, .035, 8, .08, (PLUM, CORAL)), swell([(-.02, 0, .03), (-.10, 0, .34), (-.02, 0, .66), (.16, 0, .77), (.27, 0, .70)], [.022, .015, .013, .010, .005], (PLUM, CORAL), n=36, k=9)]
    for x, z, h, w, c in ((.02, .725, .40, .072, (CREAM, IVORY)), (.135, .765, .31, .060, (BLUSH, CREAM)), (.245, .725, .36, .058, (CREAM, IVORY))):
        o.append(tube([(x, 0, z), (x, -.02, z - .05)], .003, 5, 'aurum')); P = [(x, -.02, z - .05), (x, -.035, z - .05 - h * .35), (x, -.01, z - .05 - h * .75), (x, -.04, z - .05 - h)]
        o.append(petal(P, [.012, w, w * .82, .003], 10, nu=22, nv=9, t=.004, out_=c, in_=c, rim=.004, bead=False, flute=0, m='silk', mi='silk')); o.append(khom(.018, .034, tails=3, L=.03).mv(x, -.04, z - .09 - h))
        for i in range(4): zz = z - .05 - h * (.26 + .15 * i); q = np.linspace(-.66, .66, 13) * w * (1 - .12 * i); o.append(tube(np.c_[x + q, np.full(13, -.044 + .008 * abs(i - 1)), zz + .008 * np.sin(q / w * 7)], .0024, 4, 'aurum'))
    return join(o)
@neo('TiltedSpiritHouse')
def s_doze(st):
    """the shrine that dozes: the lotus shrine leans over like a sleeper, two big leaves have grown up to hold it and a snail waits beside it"""
    h = NEO['SpiritHouse'](st).rot('y', 13).mv(-.16, 0, -.07); o = [h, scalloped(.62, -.05, .035, 11, .07, (DEEP, TEAL)).mv(.08, 0, 0)]
    for a, L, w in ((62, 1.05, .20), (118, .92, .17), (88, .70, .15)): d = np.array([math.sin(math.radians(a)), -math.cos(math.radians(a)) * .9, 0]); o.append(petal([d * .62 + [0, 0, 0], d * .78 + [0, 0, L * .40], d * .62 + [0, 0, L * .82], d * .34 + [0, 0, L * 1.02]], np.array([.35, 1., .8, .02]) * w, 34, side=np.cross(d, [0, 0, 1.]), nu=26, nv=11, t=.02, out_=FA, in_=(CELADON, CREAM), rim=.010, m='celadon', mi='celadon'))
    t = np.linspace(0, 1, 60); a = np.radians(720 * t); r = .155 * (1 - t) ** 1.1 + .010; o.append(swell(np.c_[np.cos(a) * r, .05 * t, np.sin(a) * r + .20][::4], np.linspace(.060, .010, 15), (CORAL, BLUSH, CREAM), n=90, k=12).rot('z', 20).mv(-.52, -.46, 0)); o.append(swell([(-.72, -.56, .02), (-.60, -.50, .035), (-.42, -.44, .035), (-.34, -.42, .10), (-.31, -.41, .17)], [.012, .045, .050, .036, .026], (CREAM, BLUSH), n=30, k=11)); o += [horn2([(-.31, -.41, .18), (-.28 + k, -.43, .24), (-.25 + k, -.45, .28)], [.007, .005, .008], 'aurum', 5) for k in (0, .03)]
    o += [sprig(.42, 3, 5).mv(.55, .38, 0), sprig(.34, 5, 4).mv(-.45, .45, 0)]; return join(o)
@neo('BrokenLantern')
def s_hatch(st):
    """a lantern that hatches: the paper shell has opened like an egg, the light has turned into three paper moths"""
    g = np.random.default_rng(6); o = []; sh = lambda lo, hi, r0, r1, z1, col: ringpetals(8, 0, r0, ((0, 0), (r1, z1 * .30), (r1 * 1.05, z1 * .70), (r1 * .72, z1)), .145, 30, col, (dim(CORE, .5), dim(AMBER, .35)), .010, rim=.007, folds=1, nu=18, nv=9, m='silk', mi='lumen', bad=(2, 3))
    o.append(sh(0, 1, .05, .20, .30, (CORAL, BLUSH, CREAM)).rot('x', 14).rot('y', -18).mv(-.06, 0, .02)); o.append(scalloped(.36, -.004, .014, 10, .08, (PLUM, LACQ))); o.append(paint(ball(.06, 14, 9, 'lumen', 1.2), dim(AMBER, .8), dim(CORE, 1), dim(CORE, .9)).mv(-.05, 0, .13))
    for a, r, k in ((20, .36, 0), (75, .42, 40), (300, .38, 80)): o.append(petal([(0, 0, 0), (0, -.09, .035), (0, -.20, .030), (0, -.27, .008)], [.03, .075, .055, .003], 36, nu=14, nv=9, t=.008, out_=(CORAL, BLUSH), in_=(CREAM, dim(CORE, .5)), rim=.006, bead=False, m='silk', mi='silk').rot('z', k).mv(*xyz(a, r, .012)))
    for p, s, az, c in (((.10, -.10, .42), .155, 30, (CORAL, LIGHT)), ((-.24, .06, .50), .12, 200, (TEAL, CELADON)), ((.27, .12, .33), .10, 110, (CREAM, LIGHT))): o.append(moth(s * 1.15, 0, c).rot('x', 52).rot('z', az).mv(*p)); o.append(tube(catmull(np.array([(-.05, 0, .19), (np.array(p) + [-.05, 0, .19]) * .5 + [0, .05, -.03], np.array(p) + [0, 0, .01]], float), 8), .0022, 4, 'aurum'))
    return join(o)
@neo('OverturnedCart')
def s_tipped(st):
    """the noodle bowl on its side has become a flower bed: soup runs out as a ribbon and flowers where it goes"""
    c = NEO['FoodCart'](st); c = c.rot('y', 74).mv(0, 0, 0); c = c.mv(0, 0, -c.v[:, 2].min() - .03); lo, hi = c.v.min(0), c.v.max(0); mx = c.mv(-(lo[0] + hi[0]) / 2 - .25, 0, 0); o = [mx]; g = np.random.default_rng(3); x0 = mx.v[:, 0].max()
    R = [(x0 - .85, -.15, .30), (x0 - .35, -.25, .06), (x0 + .15, .05, .025), (x0 + .62, -.22, .025), (x0 + 1.02, .02, .02)]; o.append(ribbon(R, .42, .03, (hexc('#f0a51c'), LIGHT), up=(0, 0, 1), rim=.014)); S = spline(R, 30)
    for i in range(6, 30, 3): s = 1 if i % 2 else -1; p = S[i] + [0, s * g.uniform(.20, .34), 0]; o.append(sprig(g.uniform(.22, .40), int(g.integers(99)), 5).mv(p[0], p[1], 0)); o.append(ringpetals(6, 0, .012, ((0, 0), (.05, .02), (.085, .07)), .040, 28, (RC, PK, YE)[i % 3][:2], (CREAM, CREAM), .006, rim=.004, nu=8, nv=5, folds=1, flute=0).mv(p[0] + .05, p[1] - s * .05, g.uniform(.20, .32)))
    return join(o)
@neo('GhostlySwing')
def s_moonswing(st):
    """a crescent moon to sit on, hung from one bent reed; it swings by itself: three thin gold echoes show where it has just been"""
    o = [scalloped(.62, 0, .05, 11, .07, (DEEP, TEAL)).mv(-1.0, .1, 0), swell([(-1.0, .1, .03), (-1.42, .1, .95), (-1.15, .08, 2.05), (-.35, 0, 2.62), (.45, 0, 2.52), (.86, 0, 2.18), (.78, 0, 1.98)], [.125, .095, .080, .062, .042, .026, .012], (DEEP, TEAL, CELADON), n=90, k=14, ribs=4, m='celadon')]; T = np.array([.05, 0, 2.58])
    def moon(sc=1.): t = np.linspace(-1, 1, 41); a = np.radians(t * 118); return np.c_[np.sin(a) * .46 * sc, 0 * t, -np.cos(a) * .46 * sc]
    def at(q, d): c, s = math.cos(math.radians(d)), math.sin(math.radians(d)); return np.c_[q[:, 0] * c - q[:, 2] * s, q[:, 1], q[:, 0] * s + q[:, 2] * c] + T
    M = moon() + [0, 0, -1.55]; o.append(swell(at(M, 17), [.004, .075, .125, .150, .125, .075, .004], (LIGHT, CREAM, IVORY), n=90, k=16)); o += [tube(at(np.array([[0, 0, 0], [x * .5, 0, -.72], [x, 0, -1.42]]), 17), .009, 6, 'aurum') for x in (-.415, .415)]; o.append(hoop(.06, 0, .014, n=20).rot('x', 90).mv(*T)); o.append(hangk(at(np.array([[0, 0, -1.72]]), 17)[0] - [0, 0, .02], .065, float(at(np.array([[0, 0, -1.40]]), 17)[0, 2])))
    for d, r in ((3, .010), (-10, .0075), (-22, .005)): o.append(sweep(at(M, d), circ(r, 5), 'aurum', up=(0, 1, 0))); o += [tube(at(np.array([[0, 0, -.25], [x, 0, -1.42]]), d), r * .6, 4, 'aurum') for x in (-.415, .415)]
    o += [sprig(.46, 8, 5).mv(-.62, .30, 0), sprig(.34, 9, 4).mv(-1.30, -.25, 0)]; return join(o)
@neo('AbandonedStall')
def s_closed(st):
    """the stall that closed like a flower for the night: six tall petals stand folded round the counter, a warm slit shows that somebody left the light on"""
    o = [scalloped(1.42, 0, .10, 16, .06, (PLUM, CORAL), sy=.86), scalloped(1.24, .10, .22, 16, .06, (LACQ, CORAL), sy=.86)]
    for i in range(6): a = i * 60 + 24; o.append(petal([(0, -.80, .18), (0, -1.12, .85), (0, -.86, 1.72), (0, -.26, 2.38), (0, .06, 2.62)], [.40, .62, .52, .22, .01], 48, nu=40, nv=21, t=.045, out_=((LACQ, CORAL, BLUSH) if i % 2 else (DEEP, TEAL, CELADON)), in_=(CREAM, dim(CORE, .6)), rim=.026, roll=9, folds=3).sc(1, 1, 1).rot('z', a).sc(1, .88, 1))
    o.append(paint(revolve([(.05, .22), (.62, .30), (.74, .95), (.50, 1.65), (.10, 2.10)], 40, m='lumen'), dim(AMBER, .7), dim(CORE, .9), dim(AMBER, .6)).sc(1, .88, 1)); o.append(hangk((1.02, -.98, .62), .13, 1.55)); o.append(swell([(1.18, -.80, .10), (1.28, -.90, .9), (1.18, -1.0, 1.52), (1.02, -.98, 1.57)], [.034, .026, .018, .008], (PLUM, CORAL), n=34, k=9))
    for i, (x, y, s) in enumerate(((-1.12, -.92, .24), (-.86, -1.12, .18), (-1.28, -.62, .17))): o.append(pod(s, s * 1.5, 9, ((hexc('#f0a51c'), LIGHT), (CORAL, BLUSH), (TEAL, CELADON))[i], m='glaze', cap=False).mv(x, y, 0))
    o += [sprig(.5, 11, 5).mv(1.22, .72, 0), sprig(.4, 12, 5).mv(-1.18, .74, 0)]; return join(o)
@neo('RustyWheelchair')
def s_ammonite(st):
    """a chair grown from two ammonites: the wheels are spirals, the seat a leaf that still keeps the shape of who sat there"""
    o = []
    for s in (-1, 1):
        t = np.linspace(0, 1, 80); a = np.radians(-90 + 900 * t); r = .305 * (1 - t) ** .85 + .006; q = np.c_[np.full(80, s * .335) + s * .03 * t, np.cos(a) * r + .08, np.sin(a) * r + .335]; o.append(swell(q[::3], np.interp(np.linspace(0, 1, 27), [0, .05, 1], [.022, .034, .006]), (PLUM, CORAL, LIGHT), n=130, k=11)); o.append(hoop(.332, 0, .011, n=60).rot('y', 90).mv(s * .335, .08, .335)); o.append(ball(.030, 10, 7, 'aurum').mv(s * .39, .08, .335))
        t2 = np.linspace(0, 1, 34); a2 = np.radians(-90 + 620 * t2); r2 = .072 * (1 - t2) ** .9 + .003; o.append(swell(np.c_[np.full(34, s * .24), np.cos(a2) * r2 - .40, np.sin(a2) * r2 + .085][::2], np.linspace(.013, .003, 17), (PLUM, CORAL), n=60, k=8)); o.append(swell([(s * .24, -.40, .10), (s * .26, -.36, .28), (s * .28, -.22, .44)], [.014, .016, .018], (PLUM, CORAL), n=18, k=9))
        o.append(swell([(s * .31, -.24, .46), (s * .335, -.26, .62), (s * .33, -.05, .69), (s * .315, .22, .67)], [.016, .022, .022, .012], (DEEP, TEAL), n=30, k=10)); o.append(swell([(s * .30, .20, .50), (s * .29, .27, .80), (s * .28, .36, .955), (s * .28, .47, .95)], [.020, .018, .015, .012], (PLUM, CORAL), n=30, k=9))
    P = [(0, -.52, .15), (0, -.37, .33), (0, -.22, .47), (0, .06, .42), (0, .22, .52), (0, .30, .78), (0, .40, .99)]; o.append(petal(P, [.13, .19, .285, .30, .29, .25, .05], 20, nu=46, nv=17, t=.026, out_=(TEAL, CELADON, CREAM), in_=(DEEP, TEAL), rim=.014, bead=True, m='celadon', mi='celadon')); o.append(tube([(-.335, .08, .335), (.335, .08, .335)], .014, 8, 'aurum')); o.append(ringpetals(7, 0, .02, ((0, 0), (.07, .025), (.11, .085)), .05, 28, PK[:2], (CREAM, CREAM), .007, rim=.005, nu=9, nv=7, folds=1, flute=0).mv(.05, -.04, .46))
    return join(o)
@neo('OldTV')
def s_fishbowl(st):
    """a television that keeps a small sea: a glowing eye of water in a terracotta seed on three legs, one paper fish swims inside"""
    o = []; b = revolve([(.02, .52), (.20, .54), (.33, .66), (.36, .82), (.33, .98), (.20, 1.09), (.02, 1.11)], 60, 10, .035, 0, 'glaze'); o.append(paint(b, *TERRA).sc(1, .78, 1).mv(.12, .10, 0)); u = np.linspace(0, 2 * np.pi, 49); W, H, Y = .235, .185, -.205; el = lambda k, y: np.c_[np.sin(u) * W * k + .12, np.full(49, y), np.cos(u) * H * k + .82]
    o.append(sweep(el(1.0, Y + .02)[:-1], circ(.026, 10), 'aurum', up=(0, 1, 0), closed=True)); g_ = grid(np.stack([el(k, Y - .03 * (1 - k * k) + .02) for k in (.98, .75, .5, .25, .01)]), 'lumen'); g_ = g_ if normals(g_)[:, 1].sum() < 0 else g_.flip(); o.append(paint(g_, dim(TEAL, .55), dim(CELADON, .75), dim(CORE, .95)))
    for i in range(3): x = np.linspace(-.17, .17, 25) * (1 - .12 * i); o.append(tube(np.c_[x + .12, np.full(25, Y - .022 + .03 * (x / .2) ** 2), .735 - .035 * i + .010 * np.sin(x * 38 + i)], .0045, 5, 'aurum'))
    F = np.array([.13, Y - .035, .875]); o += [petal([F + [-.085, 0, 0], F + [-.03, -.012, .004], F + [.03, -.012, .004], F + [.075, 0, 0]], [.004, .036, .030, .006], 40, side=(0, 0, 1), nu=16, nv=9, t=.006, out_=(CORAL, LIGHT), in_=(CORAL, LIGHT), rim=.004, bead=False, flute=0)] + [petal([F + [.07, 0, 0], F + [.105, -.004, s * .02], F + [.135, 0, s * .045]], [.006, .018, .002], 20, side=(0, 0, 1), nu=9, nv=5, t=.004, out_=(CORAL, LIGHT), in_=(CORAL, LIGHT), rim=.003, bead=False, flute=0) for s in (-1, 1)]
    for a in (0, 120, 240): d = xyz(a + 60, 1, 0); o.append(swell([d * .10 + [.12, .10, .56], d * .20 + [.12, .10, .34], d * .26 + [.12, .10, .10], d * .33 + [.12, .10, .012]], [.040, .028, .020, .026], (PLUM, CORAL), n=26, k=11))
    for s in (-1, 1): o += [swell([(.12 + s * .03, .10, 1.09), (.12 + s * .10, .10, 1.20), (.12 + s * .22, .08, 1.27), (.12 + s * .26, .07, 1.23)], [.012, .009, .007, .004], (DEEP, TEAL), n=24, k=8), ball(.018, 9, 6, 'aurum').mv(.12 + s * .26, .07, 1.225)]
    return join(o)
@neo('NawaratBridge_End')
def s_nawend(st):
    """head of the bridge: 8 m of bank dressed in big lotus petals; the waves of the parapet run on, swell and roll up into celadon scrolls, a reed holds a lantern for everybody who arrives. The span joins at x = -4"""
    x = np.linspace(-4, 4, 33); o = []; dk = grid(np.stack([np.c_[x, np.full(33, y), np.full(33, 5.2)] for y in np.linspace(-6.0, 6.0, 5)], 1), 'scalepave'); dk = dk if normals(dk)[:, 2].sum() > 0 else dk.flip(); o += [dk.tint(lin(CREAM)), paint(box(8, 12.6, .7, .10, 'glaze').mv(0, 0, 4.83), PLUM, CORAL), paint(box(7.4, 11.9, 4.6, .12, 'glaze').mv(.3, 0, 2.4), NIGHT, PLUM)]
    pt = lambda i, k: petal([(0, 0, -.1), (0, -.34, 1.2), (0, -.52, 2.9), (0, -.20, 4.35), (0, .02, 4.62)], [.62, .86, .92, .46, .02], 34, nu=30, nv=15, t=.07, out_=((DEEP, TEAL, CELADON), (LACQ, CORAL, BLUSH))[(i + k) % 2], in_=(CREAM, BLUSH), rim=.035)
    for s in (-1, 1):
        for i in range(5): o.append(pt(i, 0).rot('z', 0 if s < 0 else 180).mv(-3.0 + 1.55 * i, s * (5.98 + .10 * (i % 2)), 0))
    for i in range(8): o.append(pt(i, 1).rot('z', -90).mv(-3.44, 5.35 - 1.53 * i, 0) if False else pt(i, 1).rot('z', 90).mv(4.02 + .10 * (i % 2), 5.35 - 1.53 * i, 0))
    for s in (-1, 1):
        t = np.linspace(0, 1, 70); a = np.radians(-90 + 700 * t); r = 1.02 * (1 - t) ** .95 + .035; q = np.c_[1.55 + np.cos(a) * r, np.full(70, s * 6.1) - s * .30 * t, 6.52 + np.sin(a) * r]
        o.append(swell(np.r_[[(-4, s * 6.1, 5.75), (-3.2, s * 6.1, 6.12), (-2.0, s * 6.1, 5.62), (-.6, s * 6.1, 5.50)], q[2::4]], np.r_[[.13, .16, .21, .25], np.linspace(.27, .045, len(q[2::4]))], (DEEP, TEAL, CELADON), n=170, k=18, m='celadon', belly=CREAM)); o.append(sweep(np.c_[(u := np.linspace(-4, -.2, 30)), np.full(30, s * 6.1), 5.95 - .42 * np.sin((u + 10) * np.pi / 2.5) * np.linspace(1, .2, 30)], circ(.09, 10), 'celadon').tint(lin(CELADON))); o.append(tube([(-4, s * 6.1, 6.42), (-1.2, s * 6.1, 6.42), (.2, s * 6.1, 6.10)], .035, 7, 'aurum')); o.append(paint(box(8, .5, .25, .05, 'glaze').mv(0, s * 6.1, 5.28), PLUM, CORAL))
        o += [petal([(X, s * 6.1, 5.4), (X, s * 6.1 - .05, 5.9), (X, s * 6.1, 6.4)], [.10, .16, .02], 24, nu=10, nv=9, t=.03, out_=(CORAL, BLUSH), in_=(CREAM, CREAM), rim=.014, bead=False) for X in (-3.375, -2.125)]
        o += [scalloped(.62, 5.2, 5.52, 10, .07, (LACQ, CORAL)).mv(3.1, s * 5.9, 0), swell([(3.1, s * 5.9, 5.45), (3.45, s * 6.1, 8.2), (3.1, s * 5.7, 11.4), (2.5, s * 4.6, 13.2), (1.9, s * 3.7, 13.3), (1.6, s * 3.3, 12.8)], [.24, .17, .13, .09, .055, .022], (DEEP, TEAL, CELADON), n=90, k=14, ribs=4), khom(.66, 1.35, tails=6, L=.95).mv(1.6, s * 3.3, 10.85), tube([(1.6, s * 3.3, 12.4), (1.6, s * 3.3, 12.85)], .028, 6, 'aurum')]
    return join(o)
@neo('TungFlag_B')
def s_tungb(st):
    """tung of the twelve years: a string of twelve small leaves, one for every year of life's round; the one of this year is lit"""
    o = [swell([(-.24, 0, -.05), (0, -.02, .02), (.24, 0, -.05)], [.010, .015, .010], (PLUM, CORAL), n=18, k=8), tube([(0, 0, 0), (0, 0, .16)], .005, 5, 'aurum'), hoop(.022, 0, .005, n=14).rot('x', 90).mv(0, 0, .17)]
    C = ((CORAL, BLUSH), (TEAL, CELADON), (hexc('#f0a51c'), LIGHT), PK[:2], (CREAM, IVORY), (hexc('#7a3fa0'), hexc('#b98ad0')))
    for i in range(12):
        z = -.16 - .158 * i; k = 1 - .022 * i; s = 1 if i % 2 else -1; c = C[i % 6]; lit = i == 4
        o.append(petal([(-s * .235 * k, 0, z + .035), (-s * .08, -.022, z - .012), (s * .09, -.022, z - .012), (s * .235 * k, 0, z + .035)], [.004, .058, .058, .004], 24, side=(0, 0, 1), nu=20, nv=9, t=.006, out_=((dim(AMBER, .8), dim(CORE, 1.)) if lit else c), in_=(dim(CORE, .8),) * 2 if lit else c, rim=.005, bead=False, flute=0, m='lumen' if lit else 'silk', mi='lumen' if lit else 'silk')); o += [ball(.011, 7, 5, 'aurum').mv(e * .235 * k, 0, z + .035) for e in (-1, 1)]
    o += [tube([(e * .10, .004, -.04), (e * .10 * .78, .004, -.16 - .158 * 11)], .0035, 4, 'aurum') for e in (-1, 1)]; return join(o + [khom(.058, .115, tails=4, L=.12).mv(0, 0, -2.10), tube([(0, 0, -1.92), (0, 0, -1.99)], .004, 4, 'aurum')])
@neo('CableSpanHigh')
def s_stave(st):
    """12 m of music between two poles: three gold wires like a stave, buds and small lights sit on them as notes. Hung at the middle bud of PowerPole (z = 8.55); the outer wires lie .65 lower"""
    x = np.linspace(-6, 6, 97); o = []; N = ((-4.6, 0), (-3.4, 1), (-2.5, 2), (-1.1, 1), (.2, 0), (1.2, 2), (2.4, 1), (3.6, 0), (4.7, 2)); Y = ((-1., -.65), (0., 0.), (1., -.65)); f = lambda q, k: -.62 * (1 - (q / 6) ** 2) * (1 + .12 * k) + .05 * math.sin(q * 1.4 + k) * (1 - (q / 6) ** 2)
    for k, (y, z) in enumerate(Y): o.append(tube(np.c_[x, np.full(97, y), [z + f(q, k) for q in x]], .011, 6, 'aurum'))
    for i, (q, k) in enumerate(N): p = (q, Y[k][0], Y[k][1] + f(q, k)); o.append(khom(.075, .15, tails=3, L=.09).mv(p[0], p[1], p[2] - .30) if i % 3 == 0 else bud(.060, .15, (GN, RC)[i % 2], nu=10, nv=7, lamp=False).mv(p[0], p[1], p[2] - .01)); o += [tube([(p[0], p[1], p[2] - .16), p], .004, 4, 'aurum')] if i % 3 == 0 else []
    return join(o)
