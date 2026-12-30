"""stylish set: festival and craft things, own designs (STYLISH.md)"""
import numpy as np, math
from .geo import *
from .neo import *
from .assets import neo
from .s_hero import naga2, door
from .s_place import heap, rosette, sprig, xyz, path3
from .s_wat import TEAK, face
from .s_city import out, wall, strip, skylamp
from .s_vehicle import BM, eye
from .s_street import GN, RC, PK, YE, PUR, LIME, BL, bud, foot, hangk, cloth, SIN
GP = (dim(PK[1], .5), dim(BLUSH, .7), dim(CORE, .6), dim(BLUSH, .7), dim(PK[1], .45)); GT = (dim(TEAL, .6), dim(CELADON, .7), dim(CORE, .6), dim(CELADON, .7), dim(TEAL, .5)); GR_ = (dim(RED, .5), dim(CORAL, .7), dim(LIGHT, .7), dim(CORAL, .7), dim(RED, .45))
# ------------------------------------------------------------------ lanterns (hang from z = 0)
@neo('LannaLantern_A')
def s_la(st):
    """star khom: a paper star of twelve long points round a lit heart"""
    c = np.array([0, 0, -.42]); o = [paint(ball(1., 14, 9, 'lumen').sc(.13, .13, .13).mv(*c), dim(CORE, .9), dim(CORE, .9))]; ph = (1 + 5 ** .5) / 2; V = nz(np.array([(0, a, b * ph) for a in (-1, 1) for b in (-1, 1)] + [(a, b * ph, 0) for a in (-1, 1) for b in (-1, 1)] + [(b * ph, 0, a) for a in (-1, 1) for b in (-1, 1)], float)); a0 = math.atan2(1, ph); R = np.array([[1, 0, 0], [0, math.cos(a0), -math.sin(a0)], [0, math.sin(a0), math.cos(a0)]]); V = V @ R.T
    for i, d in enumerate(V):
        u = nz(np.cross(d, [.31, .2, .9])); w = np.cross(d, u); b = [c + d * .085 + (u * math.cos(t) + w * math.sin(t)) * .088 for t in np.arange(5) * 2 * np.pi / 5]; tip = c + d * .30
        for j in range(5): A, B = b[j], b[(j + 1) % 5]; q = grid(np.array([[A, B], [tip * .98 + A * .02, tip * .98 + B * .02]]), 'lumen'); q = q if (normals(q) @ d).sum() > 0 else q.flip(); o.append(paint(q, dim(LIGHT, .8), dim((CORAL, AMBER)[i % 2], .6), by=np.array([0, 0, 1, 1.]))); o.append(tube([A, tip], .0035, 4, 'aurum'))
    return join(o + [tube([(0, 0, -.12), (0, 0, 0)], .004, 5, 'aurum'), tails_(.13, .40, 5).mv(0, 0, -.72)])
@neo('LannaLantern_B')
def s_lb(st):
    """the eight-sided khom with a smaller one inside its crown"""
    return join([khom(.17, .34, tails=7, L=.42).mv(0, 0, -.72), khom(.085, .13, GR_, tails=0).mv(0, 0, -.36), hoop(.10, -.36, .005, n=24), tube([(0, 0, -.19), (0, 0, 0)], .004, 5, 'aurum')] + [tube([xyz(a + 22.5, .165, -.48), xyz(a + 22.5, .10, -.36)], .003, 4, 'aurum') for a in range(0, 360, 45)])
@neo('LannaLantern_C')
def s_lc(st):
    """a long spiral of cut paper that turns with the wind, a lit bead in its throat"""
    n = 150; t = np.linspace(0, 1, n); a = t * 2 * np.pi * 9; r = .13 * np.sin(np.clip(t * .93 + .05, 0, 1) * np.pi) ** .7 + .02; z = -.16 - 1.45 * t; P = np.c_[np.cos(a) * r, np.sin(a) * r, z]; w = np.array([0, 0, 1.]); G = P[:, None] + w * np.linspace(-.036, .036, 3)[None, :, None] + (P * [1, 1, 0])[:, None] * np.array([.10, 0, -.10])[None, :, None]; g = grid(G, 'silk'); o = [paint(g, CORAL, CREAM, SAFF, BLUSH, CORAL, by=np.repeat(t, 3)), paint(g.flip().mv(0, 0, .001), CREAM, BLUSH, CREAM, by=np.repeat(t, 3)), tube(G[:, 0], .003, 4, 'aurum')]; return join(o + [paint(ball(1., 14, 9, 'lumen').sc(.045, .045, .06).mv(0, 0, z_), dim(CORE, .9), dim(AMBER, .7)) for z_ in (-.45, -.80, -1.15)] + [tube([(0, 0, -1.55), (0, 0, 0)], .003, 4, 'aurum'), hoop(.05, -.14, .006, n=20), tails_(.10, .34, 5).mv(0, 0, -1.58)])
@neo('LanternString')
def s_ls(st):
    """six metres of light: every lantern a different fruit"""
    x = np.linspace(-3, 3, 61); z = -.42 * (1 - (x / 3) ** 2); o = [tube(np.c_[x, .012 * np.sin(x * 6), z], .008, 6, 'glaze').tint(lin(PLUM)), tube(np.c_[x, -.012 * np.sin(x * 6), z + .006], .005, 5, 'aurum')]
    for i, X in enumerate(np.linspace(-2.6, 2.6, 9)):
        Z = -.42 * (1 - (X / 3) ** 2); k = i % 3; r = (.10, .085, .095)[k]; o.append(khom(r, r * 2, (GLOWC, GR_, GT)[(i // 1) % 3], tails=3, L=.13).mv(X, 0, Z - .32) if k != 1 else join([paint(revolve([(.02, 0), (r, .05), (r * 1.05, .11), (r * .6, .18), (.02, .20)], 40, 8, .08, 0, 'lumen'), *GP[:3]), tails_(r, .11, 3), revolve([(.03, .195), (.012, .215), (.004, .24)], 12, m='aurum')]).mv(X, 0, Z - .30)); o.append(tube([(X, 0, Z - .10), (X, 0, Z)], .003, 4, 'aurum'))
        if i < 8: X2 = X + .325; Z2 = -.42 * (1 - (X2 / 3) ** 2); o.append(petal([(X2, 0, Z2), (X2 + .02, -.01, Z2 - .06), (X2, -.02, Z2 - .13)], [.006, .032, .002], 20, side=(1, 0, 0) if False else (-1, 0, 0), nu=8, nv=5, t=.004, out_=GN[1:], in_=GN[1:], rim=.003, bead=False, flute=0, m='celadon'))
    return join(o)
@neo('SkyLantern')
def s_sl(st):
    """khom loi, ready to go: paper drum with four gold seams, the flame already lit"""
    return join([skylamp(.29, .86).mv(0, 0, .07)] + [tube([xyz(a, .29 * .70 * 1.01, .07), xyz(a, .29 * .86 * 1.01, .33), xyz(a, .292, .69), xyz(a, .27, .87), xyz(a, .16, .95)], .004, 5, 'aurum') for a in (0, 90, 180, 270)])
# ------------------------------------------------------------------ water
def wet(p, r, c):
    """water line at z = 0: the surface cuts the base ring, and a shallow keel below it still reaches the water in the trough of a wave"""
    return join([p, paint(revolve([(.004, -.036), (r * .55, -.031), (r * .90, -.014), (r, .004)], 22, m='celadon'), *c)]).mv(0, 0, -.020)
@neo('Krathong_A')
def s_ka(st):
    """a lotus of folded leaf: three rings of pleats, one steady flame"""
    o = [paint(revolve([(.10, 0), (.118, .012), (.105, .03), (.004, .032)], 36, m='celadon'), DEEP, TEAL)] + [ringpetals(n, off, r0, ((0, .018), (s * .4, .030), (s * .8, .055), (s, .055 + h)), w, 44, c, (CREAM, FERN), .005, rim=.0032, nu=9, nv=7, folds=1, flute=0, m='celadon') for n, off, r0, s, h, w, c in ((15, 0, .075, .07, .045, .030, (DEEP, TEAL, CELADON)), (13, 12, .055, .060, .07, .028, (TEAL, CELADON, CREAM)), (11, 5, .035, .045, .085, .024, (TEAL, FERN, CREAM)))]; return wet(join(o + [rosette(.045, (SAFF, hexc('#ffb52e'), hexc('#ffe08a')), YE).mv(0, 0, .045), revolve([(.007, .06), (.007, .135), (.004, .137)], 10, m='silk').tint(lin(CREAM)), revolve([(.002, .137), (.009, .150), (.006, .168), (.0005, .192)], 12, m='glow')] + [tube([(s * .012, .012, .06), (s * .03, .02, .20)], .0018, 5, 'silk').tint(lin(PLUM)) for s in (-1, 0, 1)]), .102, (DEEP, TEAL))
@neo('Krathong_B')
def s_kb(st):
    """orchids round a small paper boat"""
    o = [paint(revolve([(.09, 0), (.108, .012), (.095, .035), (.004, .036)], 36, 12, .03, 0, 'glaze'), PLUM, CORAL)]
    for i in range(9): a = i * 40; f = join([rosette(.040, (PUR, PK[:2])[i % 2] + (BLUSH,), YE, (5, 3))]); o.append(f.rot('x', 58).mv(0, -.088, .040).rot('z', a))
    return wet(join(o + [ringpetals(8, 0, .05, ((0, .035), (.018, .055), (.022, .085), (.040, .110)), .028, 36, (CREAM, BLUSH), (CREAM, CREAM), .004, rim=.003, nu=9, nv=7, folds=1, flute=0), khom(.036, .07, tails=0).mv(0, 0, .040), revolve([(.002, .125), (.007, .137), (.005, .152), (.0005, .172)], 12, m='glow')]), .092, (PLUM, PLUM))
# ------------------------------------------------------------------ flags
@neo('TungFlag')
def s_tf(st):
    """three metres of festive cloth, with a khom for a weight"""
    return join([tung(2.55, .40, seed=1).mv(0, 0, -.10), swell([(-.27, 0, -.12), (0, -.02, -.03), (.27, 0, -.12)], [.010, .014, .010], (PLUM, CORAL), n=16, k=8), tube([(0, 0, -.04), (0, 0, 0)], .005, 5, 'aurum'), khom(.07, .14, tails=3, L=.16).mv(0, .03, -2.90)] + [ringpetals(5, 0, .008, ((0, 0), (.025, .01), (.04, .035)), .020, 30, RC[1:], (CREAM, CREAM), .004, rim=.003, nu=7, nv=5, folds=1, flute=0).rot('x', 90 if False else 0).mv(s * .27, 0, -.12) for s in (-1, 1)])
@neo('TungPole')
def s_tp(st):
    """a reed that bends under its flag"""
    return join([foot(.20, .06), collar(.055, .05, .10, 7, GN[:2]), swell([(0, 0, .04), (-.03, 0, 1.7), (.02, 0, 3.4), (.38, 0, 4.55), (.86, 0, 4.72)], [.042, .034, .026, .016, .008], GN, n=60, k=10, m='celadon'), tung(3.3, .34, seed=3).rot('z', 90 * 0).mv(.86, 0, 4.70)] + [petal([(0, 0, z), (s * .09, 0, z + .16), (s * .24, 0, z + .26), (s * .38, 0, z + .24)], [.012, .055, .045, .003], 24, side=(0, s, 0), nu=12, nv=7, t=.007, out_=GN[1:], in_=GN[1:], rim=.004, bead=False, flute=0, m='celadon') for s, z in ((-1, 1.2), (1, 2.1), (-1, 3.0))])
# ------------------------------------------------------------------ Bo Sang umbrellas
def flowerson(u, r, h, n, cols, seed=0): return [rosette(r * .17, cols[i % len(cols)], YE, (6, 4)).rot('x', math.degrees(math.atan2(h, r)) * .8).mv(0, -r * q, h * (1 - q ** 1.25) + .03 * r * np.clip((q - .72) / .28, 0, 1) ** 2 + r * .034).rot('z', round((i * 360 / n + 90) / 18) * 18 - 90) for i, q in ((i, (.58, .74)[i % 2]) for i in range(n))]
@neo('BoSangUmbrella_A')
def s_ba(st):
    """opened and leaning to dry, a branch of blossom painted across it in relief"""
    r = .56; h = .20; u = join([umbrella(r, h, 20, (LACQ, RED, CORAL), (CREAM, BLUSH), t=.006, rim=.007, stem=False, finial=.8, stretch=.0035, ribm='glaze', ribc=lin(TEAK[2]), lip=.03), swell([(0, 0, .18), (0, 0, -.25), (0, 0, -.58), (.03, 0, -.66), (.07, 0, -.62)], [.010, .010, .011, .011, .008], (TEAK[0], TEAK[2]), n=40, k=9)] + flowerson(None, r, h, 9, ((CREAM, IVORY, IVORY), PK), 3)); q = u.rot('x', 62).rot('z', 14); return q.mv(0, .25, -float(q.v[:, 2].min()))
@neo('BoSangUmbrella_B')
def s_bb(st):
    """half closed: a bell of folds standing on its rim"""
    a = np.linspace(0, 2 * np.pi, 128, endpoint=False); pf = resample(catmull(np.array([(.34, 0, 0), (.30, 0, .22), (.21, 0, .46), (.10, 0, .66), (.018, 0, .78)], float), 6), 18); P = np.stack([np.stack([np.cos(a) * r * (1 - .16 * (1 - np.abs(np.cos(a * 8)) ** .7)), np.sin(a) * r * (1 - .16 * (1 - np.abs(np.cos(a * 8)) ** .7)), np.full(128, z) + .04 * (r / .34) * (1 - np.abs(np.cos(a * 8)))], 1) for r, _, z in pf]); s = sheet(P, .006, (TEAL, CELADON, CREAM), (dim(CORE, .4), dim(CORE, .5)), m='silk', mi='lumen', rim=.006, closed=True, edges='u0'); s = s if (normals(s)[:2304] * (s.v[:2304] * [1, 1, 0])).sum() > 0 else sheet(P[:, ::-1], .006, (TEAL, CELADON, CREAM), (dim(CORE, .4), dim(CORE, .5)), m='silk', mi='lumen', rim=.006, closed=True, edges='u0'); return join([s] + [tube(P[:, j] + nz(P[:, j] * [1, 1, 0]) * .004, .0035, 5, 'aurum') for j in range(0, 128, 8)] + [revolve([(.022, .765), (.030, .79), (.014, .81), (.022, .84), (.009, .87), (.004, .97)], 16, m='aurum'), swell([(0, 0, .0), (0, 0, .4), (0, 0, .76)], [.010] * 3, (TEAK[0], TEAK[2]), n=10, k=8)] + [rosette(.048, PK, YE, (6, 4)).rot('x', 68).mv(0, -.294, .255).rot('z', i * 72) for i in range(5)])
@neo('BoSangUmbrella_C')
def s_bc(st):
    """a mobile of five small umbrellas, each hung from the one above"""
    o = [swell([(-1.0, 0, -.14), (-.4, 0, -.02), (.4, 0, -.04), (1.0, 0, -.12)], [.012, .018, .018, .012], (PLUM, CORAL), n=30, k=8), tube([(0, 0, -.02), (0, 0, 0)], .006, 5, 'aurum')]; C = ((LACQ, RED, CORAL), (TEAL, CELADON, CREAM), (SAFF, hexc('#ffc84a'), CREAM), (INDIGO, BL, CREAM), (CORAL, BLUSH, CREAM))
    for i, (x, zt, r, y) in enumerate(((-.86, -.52, .30, .0), (-.30, -.92, .27, -.06), (.28, -.42, .34, .04), (.82, -.80, .30, -.04), (.02, -1.14 + .06, .16, .10))): o += [umbrella(r, r * .36, 12, C[i], (CREAM, dim(CORE, .4)), t=.004, nr=9, rim=.005, stem=False, finial=.7, stretch=.0025, ribm='glaze', ribc=lin(TEAK[2]), lip=.03).rot('y', (4, -5, 3, -4, 6)[i]).mv(x, y, zt - .02), tube([(x, y, zt + r * .4), (x, 0, float(np.interp(x, [-1, -.4, .4, 1], [-.14, -.02, -.04, -.12])))], .003, 4, 'aurum'), swell([(x, y, zt + r * .3), (x, y, zt - r * .4)], [.006, .006], (TEAK[0], TEAK[2]), n=6, k=6), tails_(.05, .10, 3).mv(x, y, zt - r * .4)]
    return join(o)
# ------------------------------------------------------------------ sound
@neo('Gong')
def s_gong(st):
    """a full moon hung between two leaning crescents"""
    pf = [(.004, -.075), (.055, -.072), (.085, -.045), (.10, -.02), (.26, -.012), (.375, 0), (.40, .03), (.395, .09), (.37, .09)]; o = [paint(revolve(pf, 72, m='aurum').rot('x', 90), IVORY, IVORY).mv(0, 0, .88) if False else revolve(pf, 72, m='aurum', cap=False).rot('x', -90).mv(0, 0, .88)] + [hoop(q, 0, .006, n=60).rot('x', 90).mv(0, -.012 if False else .0, .88) for q in (.18, .31)]; o[0] = o[0] if (normals(o[0]) @ np.array([0, -1., 0])).sum() > 0 else revolve([(r, -y) for r, y in pf], 72, m='aurum', cap=False).rot('x', -90).mv(0, 0, .88); o.append(o[0].flip().mv(0, .006, 0))   # the gong has a back, too
    for s in (-1, 1): o += [swell([(s * .56, .10, .02), (s * .66, .02, .45), (s * .60, 0, .95), (s * .38, 0, 1.33), (s * .14, 0, 1.475), (0, 0, 1.50)], [.05, .045, .042, .036, .032, .032], RC, n=50, k=12), swell([(s * .44, -.22, .02), (s * .56, -.06, .10), (s * .58, .10, .10), (s * .46, .24, .02)], [.022, .034, .034, .022], RC[:2], n=26, k=9), tube([(s * .20, .03, 1.22), (s * .22, 0, 1.44)], .006, 5, 'silk').tint(lin(CREAM)), hangk((s * .60, 0, .20 + 1.0 - .62), .0001, .6) if False else Part()]
    return join(o + [khom(.06, .12, tails=3, L=.1).mv(0, 0, 1.36 - .0) if False else bud(.05, .14, (CORAL, BLUSH)).mv(0, 0, 1.50), paint(revolve([(.02, 1.45), (.055, 1.48), (.055, 1.515), (.02, 1.54)], 20, m='aurum'), IVORY, IVORY), swell([(.52, -.20, .10), (.44, -.24, .40), (.40, -.26, .62)], [.012, .012, .012], (TEAK[0], TEAK[2]), n=10, k=8), paint(ball(1., 14, 9, 'silk').sc(.055, .055, .065).mv(.39, -.265, .67), CORAL, CREAM)])
def drumbody(r, l, c, seed=0):
    """barrel drum along x, skin at both ends"""
    pf = [(r * .82, -l / 2), (r * .97, -l * .3), (r, 0), (r * .97, l * .3), (r * .82, l / 2)]; b = join([paint(revolve(pf, 60, m='glaze', cap=False), *c), hoop(r * .985, -l * .22, r * .022, n=54), hoop(r * .985, l * .22, r * .022, n=54), hoop(r * .84, -l / 2, r * .045, n=54), hoop(r * .84, l / 2, r * .045, n=54), paint(revolve([(r * 1.003, -l * .20), (r * 1.012, 0), (r * 1.003, l * .20)], 60, m='laikham', cap=False), IVORY, IVORY)] + [paint(out(ngon(np.c_[np.cos(t := np.linspace(0, 2 * np.pi, 40, endpoint=False)) * r * .81, np.sin(t) * r * .81, np.full(40, s * l * .505)], 'silk'), (0, 0, s)), CREAM, IVORY) for s in (-1, 1)] + [paint(out(ngon(np.c_[np.cos(t := np.linspace(0, 2 * np.pi, 28, endpoint=False)) * r * .34, np.sin(t) * r * .34, np.full(28, s * l * .512)], 'glaze'), (0, 0, s)), PLUM, PLUM) for s in (-1, 1)] + [revolve([(.001, -.02 * r), (.045 * r, 0), (.001, .05 * r)], 8, m='aurum').mv(math.cos(a) * r * .845, math.sin(a) * r * .845, s * l * .47) for s in (-1, 1) for a in np.linspace(0, 2 * np.pi, 20, endpoint=False)]); return b.rot('y', 90)
@neo('DrumPuJa')
def s_dpj(st):
    """the great festival drum carried by a crouching naga, three small drums sit on its back"""
    o = [drumbody(.46, 1.05, RC[:2]).mv(-.02, 0, .88), scalloped(1, 0, .10, 14, .04, (PLUM, CORAL)).sc(.92, .62, 1), scalloped(1, .09, .17, 14, .04, (LACQ, CORAL)).sc(.80, .52, 1)]
    for s in (-1, 1): o += [swell([(s * .30, .40, .14), (s * .32, .52, .42), (s * .30, .42, .72)], [.055, .045, .05], GN, n=20, k=11), swell([(s * .30, -.40, .14), (s * .32, -.52, .42), (s * .30, -.42, .72)], [.055, .045, .05], GN, n=20, k=11), *[swell([(s * .30, e * .38, .20), (s * (.30 + .02 * c_), e * .50, .235), (s * (.30 + .035 * c_), e * .60, .19)], [.050, .042, .016], GN, n=14, k=9) for e in (-1, 1) for c_ in (-2, 0, 2)], *[revolve([(.001, -.03), (.015, 0), (.001, .045)], 9, m='aurum').rot('x', -e * 115).mv(s * (.30 + .038 * c_), e * .625, .185) for e in (-1, 1) for c_ in (-2, 0, 2)]]
    for i, (x, y) in enumerate(((.80, -.42), (.92, .02), (.80, .46))): o += [drumbody(.14, .34, (GN[:2], (SAFF, hexc('#ffc84a')), (INDIGO, BL))[i]).rot('y', -90).mv(x, y, .66), swell([(x, y, .0), (x + .03, y, .25), (x, y, .50)], [.05, .03, .07], (PLUM, CORAL), n=16, k=10), scalloped(.12, 0, .03, 7, .08, (PLUM, CORAL)).mv(x, y, 0)]
    return join(o + [ringpetals(7, 0, .02, ((0, 1.34), (.05, 1.36), (.08, 1.42), (.05, 1.52)), .055, 36, (CORAL, BLUSH), (CREAM, CREAM), .008, rim=.005, nu=10, nv=7, folds=1), swell([(-.62, -.72, .02), (-.66, -.62, .5), (-.60, -.56, .92)], [.016] * 3, (TEAK[0], TEAK[2]), n=12, k=8), paint(ball(1., 14, 9, 'silk').sc(.06, .06, .075).mv(-.595, -.555, .97), CORAL, CREAM)])
@neo('LongDrum')
def s_ld(st):
    """a flute-footed drum shaped like a trumpet flower, skirted in silk"""
    pf = [(.17, 0), (.12, .05), (.065, .22), (.06, .42), (.10, .60), (.165, .74), (.18, .86), (.165, .98)]; a = np.linspace(0, 2 * np.pi, 112, endpoint=False); sk = np.stack([np.stack([np.cos(a) * (r + d * np.sin(a * 14)), np.sin(a) * (r + d * np.sin(a * 14)), np.full(112, z)], 1) for r, d, z in ((.178, .004, .80), (.19, .010, .72), (.205, .018, .62), (.21, .024, .54))]); s = sheet(sk, .005, (CORAL, SAFF, CREAM), (CREAM, CREAM), m='silk', rim=.005, closed=True, edges='u1'); s = s if (normals(s)[:448] * (s.v[:448] * [1, 1, 0])).sum() > 0 else sheet(sk[:, ::-1], .005, (CORAL, SAFF, CREAM), (CREAM, CREAM), m='silk', rim=.005, closed=True, edges='u1'); return join([paint(revolve(pf, 48, 8, .03, 0, 'glaze'), PLUM, LACQ, RED), s, hoop(.166, .985, .008, n=44), hoop(.180, .80, .007, n=44), hoop(.172, .012, .008, n=44), paint(revolve([(.004, .992), (.158, .984)], 36, m='silk', cap=False), CREAM, IVORY), paint(revolve([(.004, .999), (.06, .996)], 26, m='glaze', cap=False), PLUM, PLUM)] + [tube([xyz(i * 30, .163, .97), xyz(i * 30 + 15, .182, .80), xyz(i * 30 + 30, .163, .97)], .003, 4, 'silk').tint(lin(CREAM)) for i in range(12)])
# ------------------------------------------------------------------ offerings
@neo('OfferingTree')
def s_ot(st):
    """a tree of gifts: five crowns of wax flowers and gold leaves, every one at the end of its own bent wire, a lamp on top"""
    o = [scalloped(.34, 0, .06, 10, .07, (PLUM, CORAL)), scalloped(.26, .055, .12, 10, .07, (LACQ, CORAL)), paint(revolve([(.16, .11), (.205, .16), (.215, .23), (.17, .31), (.10, .345), (.105, .365), (.07, .37)], 80, 10, .045, 0, 'crackle'), LACQ, RED, CORAL), hoop(.104, .358, .010, n=40), lotusband(np.c_[np.cos(np.linspace(0, 2 * np.pi, 60, endpoint=False)) * .172, np.sin(np.linspace(0, 2 * np.pi, 60, endpoint=False)) * .172, np.full(60, .115)], .06, .054, (LACQ, CORAL), two=False, edge=.05), swell([(0, 0, .34), (.008, 0, .9), (0, 0, 1.52)], [.030, .022, .012], (PLUM, CORAL), n=24, k=10)]
    P = petalgrid([(0, 0, 0), (0, -.030, .006), (0, -.062, .002), (0, -.092, -.014)], [.003, .032, .020, .001], 26, (1, 0, 0), 6, 5, 0)[0]; g = grid(P, 'aurum'); lf = join([g, g.flip(), tube([P[0, 2], P[2, 2] + [0, 0, .001], P[-1, 2]], .0018, 4, 'aurum')]); N_ = 5; P = petalgrid([(0, -.004, .002), (0, -.024, .010), (0, -.042, .018)], [.010, .023, .008], 34, (1, 0, 0), 4, 5, 0)[0]; g = paint(grid(P, 'silk'), CREAM, IVORY); fl = join([ring_of(g + g.flip(), N_), ball(.011, 8, 5, 'glaze').tint(lin(YE[0])).mv(0, 0, .010)]); T_ = [(.52, .33, 13), (.74, .285, 12), (.95, .23, 10), (1.15, .175, 8), (1.33, .115, 6)]
    for k, (z, r, n) in enumerate(T_):
        for i in range(n * 2):
            a = i * 180 / n + k * 11; w = i % 2; q = r * (1. if w else .80); e = np.array([0, -q, z - .015 - (.055 if w else 0)]); S = spline([(0, 0, z - .05), (0, -q * .45, z + .035), e], 9); o.append(join([tube(S, .0026, 4, 'aurum'), lf.mv(*e) if w else fl.rot('x', 52).mv(*(e + [0, -.004, -.008]))]).rot('z', a))
        o += [revolve([(.034, z - .075), (.052, z - .055), (.030, z - .03)], 20, m='aurum', cap=False)]
    return join(o + [khom(.055, .11, tails=0).mv(0, 0, 1.52), bud(.03, .08, (CORAL, BLUSH), nu=9, nv=5).mv(0, 0, 1.66)])
@neo('CandleRack')
def s_cr2(st):
    """candles on three rising ripples, wax-white, each with its own small flame"""
    o = [swell([(s * .46, .16, 0), (s * .50, .06, .3), (s * .46, .05, .62)], [.030, .022, .028], (PLUM, CORAL), n=18, k=9) for s in (-1, 1)] + [swell([(s * .46, -.20, 0), (s * .50, -.08, .3), (s * .46, -.02, .62)], [.030, .022, .028], (PLUM, CORAL), n=18, k=9) for s in (-1, 1)]; g = np.random.default_rng(4)
    for j, (y, z) in enumerate(((-.16, .62), (.02, .74), (.19, .86))):
        x = np.linspace(-.54, .54, 31); zz = z + .035 * np.sin(x * 9 + j * 1.6); o.append(strip(np.c_[x, np.full(31, y), zz], .075, .022, (LACQ, CORAL, LACQ), (PLUM, PLUM), side=(0, 1, 0), rim=.010, n=44)); o += [tube([(s * .46, .05, .60), (s * .46, y, float(np.interp(s * .46, x, zz)) - .01)], .014, 7, 'glaze').tint(lin(PLUM)) for s in (-1, 1)] if j != 1 else []
        for i, X in enumerate(np.linspace(-.48, .48, 9)): h = g.uniform(.05, .15); Z = float(np.interp(X, x, zz)) + .012; o += [paint(revolve([(.017, 0), (.014, .012), (.013, h), (.004, h + .003)], 12, m='silk'), CREAM, IVORY).mv(X, y, Z), revolve([(.002, h + .004), (.0085, h + .018), (.006, h + .034), (.0005, h + .058)], 9, m='glow').mv(X, y, Z)]
    return join(o)
@neo('IncenseBurner')
def s_ib(st):
    """an open bud on three elephant feet, smoke rising as one thin ribbon"""
    o = [paint(revolve([(.10, .24), (.20, .28), (.265, .40), (.25, .52), (.27, .56), (.23, .55), (.004, .50)], 52, 9, .04, 0, 'glaze'), DEEP, TEAL, CELADON), hoop(.262, .555, .012, n=52), ringpetals(9, 0, .13, ((0, .27), (.10, .31), (.145, .41), (.16, .50)), .085, 34, (LACQ, CORAL, BLUSH), (CREAM, CREAM), .012, rim=.007, nu=14, nv=9), paint(revolve([(.004, .53), (.22, .525)], 30, m='silk', cap=False), CREAM, hexc('#c9b9a4'))] + [swell([xyz(a, .22, 0), xyz(a, .20, .10), xyz(a, .15, .27)], [.055, .045, .07], (CREAM, IVORY), n=14, k=11) for a in (0, 120, 240)] + [swell([(s * .24, 0, .44), (s * .36, 0, .50), (s * .37, 0, .64), (s * .30, 0, .70)], [.022, .020, .016, .006], (GOLD, LIGHT), n=24, k=9, m='aurum') for s in (-1, 1)]
    for i in range(9): a = i * 137.5; r = .02 + .016 * i; x, y = math.cos(math.radians(a)) * r, math.sin(math.radians(a)) * r; o += [tube([(x, y, .52), (x * 1.3, y * 1.3, .80 + .01 * (i % 3))], .0028, 5, 'silk').tint(lin(PLUM)), revolve([(.001, -.006), (.004, 0), (.001, .006)], 6, m='glow').mv(x * 1.3, y * 1.3, .805 + .01 * (i % 3))]
    return join(o + [strip([(0, 0, .82), (.05, .01, .95), (-.03, -.01, 1.08), (.03, 0, 1.22), (0, 0, 1.34)], [.004, .022, .026, .018, .001], .004, (CREAM, IVORY), None, 'crystal', side=(.8, .6, 0), rim=.002, n=40)])
# ------------------------------------------------------------------ crafts
@neo('Silverware')
def s_sw(st):
    """three bowls of beaten silver, one inside the shine of the next"""
    def b(r, h, n): return join([paint(revolve([(r * .42, 0), (r * .50, h * .06), (r * .90, h * .40), (r, h * .72), (r * .93, h * .94), (r * .97, h)], 60, n, .035, 0, 'silverwork', cap=False), IVORY, IVORY), paint(revolve([(r * .955, h), (r * .88, h * .7), (r * .4, h * .12), (.004, h * .10)], 48, m='silverwork', cap=False), IVORY, IVORY), hoop(r * .965, h, r * .030, 'silverwork', 52), ringpetals(n, 0, r * .42, ((0, h * .06), (r * .30, h * .22), (r * .52, h * .48), (r * .60, h * .66)), r * 2.5 / n, 30, (IVORY, IVORY), (IVORY, IVORY), r * .02, rim=r * .014, nu=12, nv=7, folds=1, m='silverwork')])
    q = join([b(.15, .135, 12).mv(-.12, .02, 0), b(.105, .10, 10).mv(.15, .06, 0), b(.075, .07, 9).mv(.09, -.13, 0)] + [rosette(.028, (CREAM, IVORY, IVORY), YE, (5, 3)).mv(-.12 + .05 * math.cos(i * 1.6), .02 + .05 * math.sin(i * 1.6), .105) for i in range(5)]); return q
@neo('WoodElephant')
def s_we(st):
    """a toy elephant, round as a seed, with a mirror-work blanket"""
    return elephant(.27, (hexc('#8a3f5c'), CORAL, BLUSH), TEAL, vox=.024) + khom(.026, .05, tails=0).mv(0, .024, .235)
@neo('LacquerBox')
def s_lb2(st):
    """round boxes in black, red and gold, the lids lifted like petals"""
    def b(r, h, c, tilt=0): return join([paint(revolve([(r * .92, 0), (r, h * .12), (r, h * .55)], 48, m='glaze', cap=False), *c), paint(revolve([(.004, .004), (r * .92, .003)], 40, m='glaze', cap=False), LACQ, LACQ), paint(revolve([(r * .96, h * .55), (r * .95, h * .15), (.004, h * .13)], 40, m='laikham', cap=False), IVORY, IVORY), paint(revolve([(r * 1.005, h * .18), (r * 1.005, h * .45)], 48, m='laikham', cap=False), IVORY, IVORY), hoop(r * 1.0, h * .55, r * .02, n=44), join([paint(revolve([(r * 1.03, 0), (r * 1.03, h * .16), (r * .92, h * .34), (r * .4, h * .46), (.004, h * .48)], 60, 12, .02, 0, 'glaze', cap=False), *c[::-1]), paint(revolve([(r * 1.0, .001), (r * .9, h * .28), (.004, h * .40)], 40, m='glaze', cap=False).flip(), LACQ, LACQ), hoop(r * 1.03, .002, r * .02, n=44), revolve([(r * .12, h * .47), (r * .06, h * .55), (r * .13, h * .65), (.004, h * .78)], 14, m='aurum')]).rot('x', tilt).mv(0, r * .10 if tilt else 0, h * (.58 + (.16 if tilt else 0)))])
    return join([b(.10, .095, RC[:2], 14).mv(-.09, 0, 0), b(.070, .07, (NIGHT, PLUM)).mv(.10, .05, 0), b(.048, .05, (DEEP, TEAL)).mv(.075, -.085, 0)] + [paint(ball(.012, 8, 5), SAFF, CREAM).mv(-.09 + .035 * math.cos(i * 1.3), .035 * math.sin(i * 1.3), .025) for i in range(5)])
