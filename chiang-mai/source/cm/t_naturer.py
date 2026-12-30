"""leaf sheets of the rebuilt trees: every cell shows a whole twig with many small leaves at true scale (the card is as large in metres as the
cell says), drawn leaf by leaf with its own tilt to the light, deep leaves darker. Barks read from photographs."""
from .tex import *
from .tex import C, pick, fbm, fft_noise, mk, mix, ramp, flat, voro, blur, uv, u01, moss, sstep, hexc, RNG, warp
from .geo import vnoise
from .t_nature import Sheet, CELL, cells, curve2, at, vary, rgb, SHAPE, blossom
import numpy as np, math
SIZE = {}                                                                      # cell -> width in metres
def NH(n, h): return h if C.st == 'H' else n                                    # the stylish set does not use these sheets
def sheet(name, **k):
    """k: cell=(x, y, w, h, metres)"""
    for a, b in k.items(): CELL[a] = (name,) + b[:4]; SIZE[a] = b[4]
Q = lambda i, j, m, s=.5: (i * s, j * s, s, s, m)
def fam(name, m, x0, y0, nx, ny): return {f'{name}{j * nx + i + 1}': Q(x0 + i, y0 + j, m, .25) for j in range(ny) for i in range(nx)}   # small sprays, all different: no card outline can be read twice
def names(name): return sorted(c for c in CELL if c[:len(name)] == name and c[len(name):].isdigit())
sheet('sprayyang', **fam('yang', .50, 0, 0, 4, 2), **fam('yangC', .98, 0, 2, 2, 2), twigs=Q(1, 1, 1.2))
LV = np.array([-.35, .75, .56]); LV = LV / np.linalg.norm(LV)                   # light on the sheet: from above, left and in front
def grow(s, M, lead=.9, n=7, ang=(38, 62), reach=.42, sub=2, bend=.12, r0=.006, tw='#6e5a42', t0=.12, lean=0., taper=.55, x0=.5, a0=90, wob=.0, droop=0.):
    """twig with side twigs of two orders, in cell units; returns (curve, order)"""
    g = s.g; main = curve2(x0, .995, a0 + lean + g.uniform(-4, 4), lead, g.uniform(-bend, bend), 12); T = [(main, 0)]
    for i in range(n):
        t = t0 + (.93 - t0) * (i + .35 * g.random()) / n; p, a = at(main, t); sg = 1 if i % 2 else -1; l = reach * (1.1 - taper * t) * g.uniform(.8, 1.15); b = curve2(p[0], p[1], a + sg * g.uniform(*ang), l, sg * g.uniform(-.05, .25) + droop * sg, 9); T.append((b, 1))
        for j in range(sub):
            u = .28 + .55 * (j + g.random() * .5) / max(sub, 1); q, c = at(b, u); s2 = 1 if (j + i) % 2 else -1; T.append((curve2(q[0], q[1], c + s2 * g.uniform(32, 58), l * g.uniform(.38, .6), s2 * g.uniform(0, .2), 7), 2))
    for q, o in T[::-1]: k = (1, .62, .42)[o] * r0 / M; s.stem(q, k, k * .5, tw, .3)
    return T
def leaves(s, J, M, L, W, sh, pal, nv=8, tone=(.52, 1.12), flatness=.55, stalk=.12, old=.03, oldc=('#b59a3c', '#c9b050'), veil=.0, pc='#7f8a45', **kw):
    """J: (x, y, angle, size) of every leaf foot. Tilt, foreshortening and light come from one random normal; deep ones first and darker"""
    g = s.g; H = s.H; keep_ = len(J) > 0 and len(J[0]) > 4
    if not keep_: g.shuffle(J)
    J = [q for q in J if .02 < q[0] + math.cos(math.radians(q[2])) * L / M * q[3] < .98 and .02 < q[1] - math.sin(math.radians(q[2])) * L / M * q[3] < H * .995 and .01 < q[0] < .99]; N = len(J)
    for i, q in enumerate(J):
        x, y, a, k = q[:4]; b_ = q[4] if keep_ else 1.; z = i / max(N - 1, 1); n = g.normal(0, 1, 3) * [.75, .75, .3] + [0, .35, flatness * 1.5]; n = n / np.linalg.norm(n); r = math.radians(a); d = np.array([math.cos(r), math.sin(r), 0]); fl = max(.38, math.sqrt(max(0, 1 - (n @ d) ** 2))); e = np.array([-d[1], d[0], 0]); fw = max(.30, math.sqrt(max(0, 1 - (n @ e) ** 2))); lit = max(0, n @ LV); c0, c1 = pal[int(g.random() ** 1.25 * len(pal))]
        if g.random() < old: c0, c1 = oldc
        tn = (tone[0] + (tone[1] - tone[0]) * (.55 * z + .45 * lit)) * g.uniform(.90, 1.10) * b_; l = L / M * k * fl * g.uniform(.82, 1.12); w = W / M * k * fw * g.uniform(.88, 1.08); pe = curve2(x, y, a, L / M * k * stalk, 0, 2)
        if stalk: s.stem(pe, .0016 / M, .0013 / M, pc, .15)
        s.leaf(pe[-1][0], pe[-1][1], a, l, w, sh, vary(g, c0), vary(g, c1), bend=g.uniform(-.16, .16), nv=nv, tone=tn, **kw)
def alternate(s, T, dens, M, t0=(.30, .15, .10), spread=(42, 82), rosette=5, size=(.75, 1.1), fan=150):
    """leaf feet along twigs: dens leaves per metre in two ranks, a rosette at every end"""
    g = s.g; J = []
    for q, o in T:
        l = np.linalg.norm(np.diff(q, axis=0), axis=1).sum() * M; n = max(1, int(round(l * (1 - t0[o]) * dens)))
        for k in range(n): t = t0[o] + (1 - t0[o]) * (k + .7 * g.random()) / n; p, a = at(q, min(t, .99)); J.append((p[0], p[1], a + (1 if k % 2 else -1) * g.uniform(*spread), g.uniform(*size)))
        for k in range(rosette): p, a = at(q, 1.); J.append((p[0], p[1], a + (k - (rosette - 1) / 2) * fan / max(rosette - 1, 1) + g.uniform(-14, 14), g.uniform(*size)))
    return J
def coverage(s, name): x, y, w, h = CELL[name][1:]; R = s.R; return float((s.a[int(y * R):int((y + h) * R), int(x * R):int((x + w) * R)] > .4).mean())
def finish(s, sheetname, gain=None, calm=.62, solid=1.):
    gain = NH(1.02, 1.) if gain is None else gain                              # daylight camera of 02:28: colours in the picture are the colours of the sheet, real leaves in the sun are calm
    if 'v=1' in __import__('sys').argv: print(sheetname, {k: round(coverage(s, k), 2) for k, v in CELL.items() if v[0] == sheetname})
    from .t_nature import bleed
    if C.st == 'H': l = (s.c @ np.array([.3, .59, .11], np.float32))[..., None]; s.c = s.c + (l * np.array([1.03, 1., .92], np.float32) - s.c) * .25; s.r = np.maximum(s.r, .78)
    if C.st == 'N' and calm < 1: l = (s.c @ np.array([.3, .59, .11], np.float32))[..., None]; s.c = l + (s.c - l) * calm
    a = np.clip(s.a, 0, 1); s.r = np.maximum(s.r, .60); return s.h, bleed(np.clip(s.c * np.asarray(gain, np.float32), 0, 1), a), s.r, 0, a * solid
DRY = [('#4b4427', '#6b5a33'), ('#5a4426', '#7d5f35'), ('#3f3320', '#5e4a2c')]; DRYC = '#46301d'
WILD = [('#2c4020', '#50692f'), ('#34492a', '#5b7538'), ('#263a1e', '#455e2b'), ('#3c4c24', '#677a38'), ('#4a4024', '#6f5d35')]      # H, evergreens left alone: dark leaf, one in five yellowing
def bough(s, M, k=3, fan=(56, 124), lead=.86, **kw):
    """several twigs from one foot, spread like a hand"""
    T = []
    for i in range(k): a = fan[0] + (fan[1] - fan[0]) * (i + .5) / k; T += grow(s, M, lead * (1 - .16 * abs(2 * (i + .5) / k - 1)) * s.g.uniform(.94, 1.04), x0=.5 + (.5 - (i + .5) / k) * .06, a0=a, **kw)
    return T
def tufts(s, T, M, k, n=8, size=(.7, 1.1), fan=300, tail=.10, gap=.22, rim=.09):
    """k rosettes of n leaves at the ends of the twigs T, at least `gap` (share of the cell) apart. A far card keeps only what is dense: tufts stay tufts, an even spread closes to one big leaf"""
    g = s.g; E = [(q, u * g.uniform(.93, 1)) for u in (1., .97, .62, .40) for i in g.permutation(len(T)) for q in [T[i][0]]]; K = []
    for q, u in E:
        c, _ = at(q, min(u, .995))
        if len(K) < k and rim < c[0] < 1 - rim and rim < c[1] < 1 - rim * 2 and all(math.hypot(c[0] - z[0], c[1] - z[1]) > gap for z in K): K.append((c[0], c[1], q, u))
    J = []
    for x, y, q, u in K:
        for i in range(n): p, a = at(q, min(u * (1 - tail * g.random() if i % 3 else 1.), .995)); J.append((p[0], p[1], a + ((i + .5) / n - .5) * fan + g.uniform(-16, 16), g.uniform(*size)))
    return J
def clumps(s, T, M, k, n=7, size=(.75, 1.1), fan=330, gap=.24, rim=.10, light=(.55, 1.35), loose=.25, tail=.10):
    """k separate rosettes at twig ends, deep ones first and dark, front ones bright. From afar one card is a dozen pixels: only gaps and light steps as wide as a rosette are still there,
    everything finer melts into one flat leaf. loose: share of single leaves on the twigs between"""
    g = s.g; E = [(T[i][0], u * g.uniform(.94, 1)) for u in (1., .97, .70, .48) for i in g.permutation(len(T))]; K = []
    for q, u in E:
        c, _ = at(q, min(u, .995))
        if len(K) < k and rim < c[0] < 1 - rim and rim < c[1] < 1 - rim * 1.6 and all(math.hypot(c[0] - z[0], c[1] - z[1]) > gap * g.uniform(.85, 1.25) for z in K): K.append((c[0], c[1], q, u))
    B = np.linspace(light[0], light[1], max(len(K), 1)); J = []
    for i in range(int(loose * n * len(K))): q = T[g.integers(len(T))][0]; p, a = at(q, g.uniform(.3, .98)); J.append((p[0], p[1], a + g.choice([-1, 1]) * g.uniform(25, 85), g.uniform(*size) * .85, light[0] * g.uniform(.9, 1.5)))
    for (x, y, q, u), b in zip(K, B):
        for i in g.permutation(n): p, a = at(q, min(u * (1 - tail * g.random() if i % 3 else 1.), .995)); J.append((p[0], p[1], a + ((i + .5) / n - .5) * fan + g.uniform(-16, 16), g.uniform(*size), b * g.uniform(.80, 1.18)))
    return J
def ranks(s, T, M, dens, L, t0=(.34, .22, .16)):
    """leaves one after the other, left and right of the twig, as teak's neighbours in the hill forest and the figs carry them (no stars at the twig ends): each hangs away from its twig and a little
    forward, the last one goes on in the line of the twig. dens leaves per metre; what touches the border of the cell is turned or left out"""
    g = s.g; J = []
    for q, o in T:
        l = np.linalg.norm(np.diff(q, axis=0), axis=1).sum() * M; n = max(2, int(round(l * (1 - t0[o]) * dens)))
        for k in range(n + 1):
            t = min(t0[o] + (1 - t0[o]) * (k + .5 * g.random()) / n, .995); p, a = at(q, t); sg = 1 if (k + o) % 2 else -1; b = a + (g.uniform(-14, 14) if k == n else sg * g.uniform(34, 74) * (1.15 - .45 * t)); z = g.uniform(.72, 1.12) * (1.08 - .30 * t); r = math.radians(b); e = L * z * 1.12 / M
            if .02 < p[0] + math.cos(r) * e < .98 and .02 < p[1] - math.sin(r) * e < .98: J.append((p[0], p[1], b, z))
    return [J[i] for i in g.permutation(len(J))]
def thin(s, J, keep): return [q for q in J if s.g.random() < keep]
@mk('sprayyang', 1., 1., mask=True)
def sprayyang():
    """yang na: rosettes of ovate leathery leaves, 10 to 16 cm; a whole bough for the far levels; bare twigs"""
    s = Sheet(2100); pal = NH([('#4c6a28', '#7c9440'), ('#42602a', '#6d8a3a'), ('#5a7630', '#8fa348'), ('#4f6b2c', '#80953f'), ('#7f8c3e', '#a9ab55')], WILD); tw = NH('#776753', '#3f372d'); dry = dict(dry=NH(0, .16), dc=NH('#8d6a35', '#6b5029'), hole=NH(.0, .16), old=NH(.014, .07), oldc=NH(('#b59a3c', '#c9b050'), ('#6e5a2e', '#8f7a42'))); keep = NH(1., .92)
    for nm in names('yang'): s.cell(nm); T = bough(s, .50, 3, (36, 144), .86, n=4, ang=(30, 62), reach=.40, sub=0, tw=tw, r0=.0028, t0=.14, taper=.3); leaves(s, thin(s, ranks(s, T, .50, NH(15, 14), .105), keep), .50, .105, .052, 'ovate', pal, nv=9, vein=.25, gl=.46, stalk=.10, tone=(.70, 1.16), **dry)
    for nm in names('yangC'): s.cell(nm); T = bough(s, .98, 5, (22, 158), .86, n=6, ang=(28, 62), reach=.34, sub=1, tw=tw, r0=.0040, t0=.10, taper=.35); leaves(s, thin(s, ranks(s, T, .98, NH(9.5, 9), .115), keep), .98, .115, .058, 'ovate', pal, nv=7, vein=.2, gl=.46, stalk=.08, tone=(.66, 1.18), **dry)
    s.cell('twigs')
    for x0, a in ((.5, 90), (.42, 104), (.6, 74)): grow(s, 1.2, .88 if a == 90 else .66, 6, (30, 58), .40, 3, tw=NH('#7d7062', '#4a4238'), r0=.0075, x0=x0, a0=a)
    return finish(s, 'sprayyang', NH((1.32, 1.24, 1.06), (.62, .65, .68)), .62, .80)
@mk('barkyangna', 2., 1.)
def barkyangna():
    """old yang na bole, axis along u (photographs yangbark3: the veteran at Angkor, yangbark, yangcm: Chiang Mai): pale warm grey and fairly smooth; thin flakes that stand along the trunk,
    3 to 10 cm wide and two and a half times as long, large and small ones in separate patches, each lifted a little at one side; the cracks between them 2 to 5 mm wide, broken off again
    and again, never a closed net and never black; round shallow scars where a flake has dropped, fresh ones orange-brown; here and there raised lines that wind across the grain"""
    a, b = fbm(2301, 3, 22, 1.5), fbm(2302, 3, 22, 1.5); a2, b2 = fbm(2321, 20, 160, .9), fbm(2322, 20, 160, .9); m = fbm(2308, 4, 120, 1.1); f = fbm(2307, 70, 900, .6); fib = fbm(2309, 16, 700, .8, (6, 1)); gr = fbm(2320, 9, 150, .7, (5, 1)); w = sstep(-.25, .25, fbm(2310, 2, 10, 1.2)); H_ = C.st == 'H'
    f1, f2, i, ox, oy = voro(9, 28, 2303, .98, (a * .040 + a2 * .006, b * .012 + b2 * .0035)); g1 = RNG(2304).random((252, 3))[i]; e1 = f2 - f1
    q1, q2, j, px, py = voro(22, 70, 2305, .98, (a * .020 + a2 * .004, b * .008 + b2 * .0025)); g2 = RNG(2306).random((22 * 70, 3))[j]; e2 = q2 - q1
    brk = sstep(-.55, .20, fbm(2311, 7, 60, 1., (2.2, 1))); bk2 = sstep(-.45, .30, fbm(2312, 10, 90, 1., (2.2, 1)))
    sg = np.where(g1[..., 1] > .5, 1., -1.); s2 = np.where(g2[..., 1] > .5, 1., -1.); t1 = np.clip(oy * sg * 1.1 + .5, 0, 1); t2 = np.clip(py * s2 * 1.1 + .5, 0, 1)                    # each flake comes off at one long side
    cr = np.maximum((1 - sstep(.004, .085, e1)) * brk * (.35 + .65 * t1) * w, (1 - sstep(.01, .16, e2)) * bk2 * (.30 + .70 * t2) * (.92 - .55 * w)); lift = w * (.35 * g1[..., 0] + .65 * t1 ** 1.6) * sstep(0, .10, e1) + (1 - w) * (.35 * g2[..., 0] + .65 * t2 ** 1.6) * sstep(0, .14, e2)
    r1, _, k, *_ = voro(9, 9, 2313, .9, (a * .010 + a2 * .006, b * .010 + b2 * .006)); g3 = RNG(2314).random((81, 3))[k]; R_ = .17 + .24 * g3[..., 1]; on = (g3[..., 0] < .27); scar = on * (1 - sstep(R_ - .13, R_, r1)); rim = on * np.exp(-((r1 - R_ + .02) / .035) ** 2)
    n = (fbm(2315, 3, 16, 1.6) + .05 * a2) * 2.3; wv = np.abs(2 * (n - np.floor(n)) - 1); wind = sstep(.80, .97, wv) * sstep(.05, .5, fbm(2316, 2, 9, 1.2)); fl = 1 - .7 * scar
    h = (lift * NH(.0046, .0062) + gr * NH(.0012, .0016)) * fl - cr * NH(.0032, .0040) * fl + fib * .0010 + m * .0016 + f * .0004 - scar * .0030 + wind * .0034 * fl; cav = h - blur(h, .0045); cav = np.clip(cav / (cav.std() * 2.2), -1, 1)
    c = ramp(.50 + .17 * m + .13 * (lift - .35) * fl + .09 * (w * g1[..., 2] + (1 - w) * g2[..., 2] - .5) * fl + .11 * fib + NH(.08, .10) * gr * fl + .04 * scar + NH(.11, .15) * cav, pick(N=[(0, '#4c463f'), (.28, '#6a635a'), (.52, '#857d72'), (.80, '#a29a8e'), (1, '#b7afa4')], H=[(0, '#2a2621'), (.3, '#423c34'), (.55, '#575046'), (.8, '#716a5e'), (1, '#8f887a')], S=[(0, '#7d6d8a'), (1, '#e0c8c0')]))
    y1, _, y, *_ = voro(4, 4, 2325, .95, (a * .06, b * .05)); clu = np.array([0, .40, 0, 0, .24, 0, .48, 0, 0, .30, 0, .20, 0, .42, 0, .16], np.float32)[y] * 1.06 + .045 - y1 * .62; x1, _, x, *_ = voro(16, 22, 2326, .95, (a * .012 + a2 * .007, b * .010 + b2 * .006)); g4 = RNG(2327).random((352, 3))[x]; R2 = .30 + .30 * g4[..., 1]; new = (g4[..., 0] < .82) * sstep(.10, .20, clu) * (1 - sstep(R2 - .10, R2, x1 + .05 * m))     # fresh bark in a few clusters: 6 to 8 % of the skin
    fresh = scar * (g3[..., 2] > .55) * sstep(-.9, .3, m + .5 * gr) if H_ else new; c = mix(c, c * np.array((1.10, .90, .74), np.float32), fresh * .85) if H_ else mix(c, hexc('#a9714a') * (.90 + .20 * lift + .12 * cav + .08 * fib)[..., None], fresh * np.where(g4[..., 2] > .45, .34, .15)); c = mix(c, pick(N='#a5a994', H='#5f6553', S='#e8d8d0'), sstep(.18, .62, fbm(2317, 3, 80, 1.1) + .15 * cav) * .18 * (1 - scar)); t_ = fbm(2323, 4, 30, 1.2); c = c * (1 + (np.array(pick(N=(1.02, .995, .97), H=(1.08, .97, .86), S=(1, 1, 1)), np.float32) - 1) * sstep(.0, .5, t_)[..., None]) * (1 + (np.array(pick(N=(.955, .96, .975), H=(.9, .92, .96), S=(1, 1, 1)), np.float32) - 1) * sstep(.0, .5, -t_)[..., None])
    if H_:                                                                      # left alone and wet: calm dark grey-brown, the flakes only just seen, moss and lichen run down the trunk in long tongues
        run = lambda s, lo, hi, t0, t1: sstep(t0, t1, fbm(s, lo, hi, 1.25, (9, 1)) + .12 * m); c = ramp(.50 + .09 * m + .08 * (lift - .35) * fl + .07 * fib + .06 * gr * fl + .13 * cav - .10 * scar, [(0, '#231f1a'), (.35, '#39332b'), (.60, '#494238'), (1, '#6b6356')]); c = c * (1 - .26 * run(2343, 3, 18, .10, .65))[..., None]; c = mix(c, hexc('#38432a') * (.88 + .30 * cav + .16 * gr)[..., None], run(2341, 4, 26, .02, .50) * .72); c = mix(c, hexc('#737a6b') * (.92 + .20 * cav)[..., None], run(2342, 6, 40, .22, .70) * (.45 + .55 * sstep(-.2, .5, a2)) * .46)
    d1, _, l, *_ = voro(30, 30, 2318, .9, (a2 * .006, b2 * .006)); dot = (RNG(2319).random(900)[l] < .05) * (1 - sstep(.08, .24, d1 + f * .05)); c = mix(c, pick(N='#cbcabd', H='#8b8f80', S='#e8d8d0'), dot * .5)
    c = c * (1 - np.clip(cr * fl * (.50 if H_ else .43) + rim * .12, 0, .52))[..., None] * (1 + f * .05)[..., None]
    if 'v=1' in __import__('sys').argv: print('fresh share', round(float((fresh > .5).mean()), 3), 'mean', (c.reshape(-1, 3).mean(0) * 255).round())
    return h - (0 if H_ else new * .0022), c, np.clip(.91 + f * .04 - .05 * scar, 0, 1), 0
# ------------------------------------------------------------------ rain tree, flame tree: twice-feathered leaves
def bipinnate(s, M, x, y, a, L, pairs, np_, ll, pal, tn=1., bend=.12, wid=.46, sh='elliptic', close=1., plen=.55, stalkc='#7d8a45', t0=.2, wilt=.4):
    """one twice-feathered leaf, L metres long, `pairs` pinnae on both sides with np_ pairs of leaflets of ll metres; seen at a slant"""
    g = s.g; ra = curve2(x, y, a, L / M, g.uniform(-bend, bend) - .10 * math.cos(math.radians(a)), 9); s.stem(ra, max(.0022 / M, .0009), .001 / M, stalkc, .2); sq = [g.uniform(.45, 1.), g.uniform(.45, 1.)]
    for i in range(pairs):
        t = t0 + (1 - t0) * i / max(pairs - 1, 1)
        for k, sg in enumerate((-1, 1)):
            q, b = at(ra, min(t, .995)); l = L / M * plen * (1 - .45 * abs(t - .45)) * sq[k] * g.uniform(.88, 1.1); pi = curve2(q[0], q[1], b + sg * (66 - 34 * t), l, sg * .14, 7); s.stem(pi, max(.0013 / M, .0007), .0008 / M, stalkc, .15); tk = tn * (.80 + .36 * sq[k]) * g.uniform(.92, 1.08)
            for j in range(np_):
                u = .10 + .90 * j / max(np_ - 1, 1)
                for s2 in (-1, 1): e, d = at(pi, min(u, .995)); z = ll / M * (.75 + .5 * u) * g.uniform(.85, 1.1); c0, c1 = pal[int(g.random() * len(pal))]; s.leaf(e[0], e[1], d + s2 * (60 - 24 * u) * close, z, z * wid * (.55 + .45 * sq[k]), sh, vary(g, c0, .07), vary(g, c1, .07), nv=3, vein=0, tone=tk * g.uniform(.9, 1.08), shade=.24, gl=.55, rim=.05, dry=NH(0, wilt), dc=NH('#8d6a35', DRYC))
def feathers(s, M, T, n, L, tone=(.60, 1.12), spread=(30, 85), t0=.1, apart=0, mar=(.03, .03), **k):
    """n twice-feathered leaves on the twigs T"""
    g = s.g; J = []; w = np.array([np.linalg.norm(np.diff(q, axis=0), axis=1).sum() for q, _ in T]); c = g.choice(len(T), n, p=w / w.sum())
    for i, j in enumerate(c): t = t0 + (1 - t0) * g.random() ** .8; p, a = at(T[j][0], min(t, .995)); J.append((p[0], p[1], a + (g.uniform(-24, 24) if t > .9 else g.choice([-1, 1]) * g.uniform(*spread))))
    if apart:                                                                  # leaves whose middles keep a distance: open sky between them
        K, J = [], []
        for _ in range(n * 40):
            if len(J) >= n: break
            j = g.choice(len(T), p=w / w.sum()); t = t0 + (1 - t0) * g.random() ** .8; p, a = at(T[j][0], min(t, .995)); a = a + (g.uniform(-24, 24) if t > .9 else g.choice([-1, 1]) * g.uniform(*spread)); r = math.radians(a); m = (p[0] + math.cos(r) * L / M * .55, p[1] - math.sin(r) * L / M * .55)
            if all(math.hypot(m[0] - q[0], m[1] - q[1]) > apart for q in K): K.append(m); J.append((p[0], p[1], a))
    for i, (x, y, a) in enumerate(J):
        l = L * g.uniform(.75, 1.15); r = math.radians(a)
        for f in (1., .8, .62):
            if mar[0] < x + math.cos(r) * l * f / M < 1 - mar[0] and mar[1] < y - math.sin(r) * l * f / M < .985 - mar[1] * .5 and mar[0] < x + math.cos(r) * l * f * .5 / M < 1 - mar[0]: break
        else: continue
        bipinnate(s, M, x, y, a, l * f, tn=tone[0] + (tone[1] - tone[0]) * i / n * g.uniform(.85, 1.08), **k)
sheet('sprayrain', **fam('rain', .36, 0, 0, 4, 2), **fam('rainC', .54, 0, 2, 2, 2), **fam('flame', .48, 2, 2, 2, 2))      # rain, rainC: side of a cell that stands on its corner (kites in b_nature)
def flatspray(s, M, n, L, ll, twigs=0, pal=None, tw='#5d4c3c', tone=(.62, 1.2), pairs=5, np_=7, wid=.44, gap=.10, plen=.42, **k):
    """rain tree branchlet seen from above: foot in the lower left corner of the cell, tip in the upper right one; every leaf a flat double feather of its own with sky between it and the next,
    all of them inside the cell, so that the edge of the card is never the edge of the foliage. M side of the cell, L leaf, ll leaflet in metres"""
    g = s.g; m0 = curve2(.004, .996, 45 + g.uniform(-4, 4), 1.414 * g.uniform(.66, .74), g.uniform(-.10, .10), 12); T = [(m0, 0)]; r0 = .0030 / M
    for i in range(twigs): t = .16 + .56 * (i + .4 * g.random()) / max(twigs, 1); p, a = at(m0, t); sg = 1 if i % 2 else -1; T.append((curve2(p[0], p[1], a + sg * g.uniform(38, 54), (.50 - .22 * t) * g.uniform(.85, 1.1), -sg * g.uniform(.0, .25), 8), 1))
    J, Q_ = [], []
    def fit(x, y, a, z):
        """longest leaf that keeps every pinna inside the cell"""
        while z > L * .40:
            ok = True
            for t in (.22, .5, .75, 1.):
                r = math.radians(a); u, v = x + math.cos(r) * z / M * t, y - math.sin(r) * z / M * t
                for sg in (-1, 1): c = math.radians(a + sg * (70 - 34 * t)); l = (z * (plen + .02) * (1 - .45 * abs(t - .45)) + ll * .7) / M; e = (u + math.cos(c) * l, v - math.sin(c) * l); ok = ok and .008 < e[0] < .992 and .008 < e[1] < .992
            if ok: return z
            z *= .94
        return 0
    for q, o in T:
        l = np.linalg.norm(np.diff(q, axis=0), axis=1).sum() * M; m = max(2, round(n * l / sum(np.linalg.norm(np.diff(v, axis=0), axis=1).sum() * M for v, _ in T))); s.stem(q, r0 * (1, .6)[o], r0 * (.5, .35)[o], tw, .25)
        for i in range(m + 1):
            tip = i == m; t = 1. if tip else (.24 if o == 0 else .35) + (.72 if o == 0 else .6) * (i + .3 * g.random()) / m; p, a = at(q, min(t, .995)); sg = 1 if (i + o) % 2 else -1; a = a + (g.uniform(-16, 16) if tip else sg * g.uniform(46, 74)); z0 = L * g.uniform(.82, 1.12); z, a = max((fit(p[0], p[1], b, z0), b) for b in (a, a - sg * 12, a + sg * 12, a - sg * 24)); r = math.radians(a); c = (p[0] + math.cos(r) * z / M * .6, p[1] - math.sin(r) * z / M * .6); J += [(p[0], p[1], a, z)] if z and all(math.hypot(c[0] - e[0], c[1] - e[1]) > gap / M for e in Q_) else []; Q_ += [c] if J and J[-1][2] == a else []
    J = [J[i] for i in g.permutation(len(J))]
    for i, (x, y, a, z) in enumerate(J):
        tn = tone[0] + (tone[1] - tone[0]) * (.30 + .70 * i / max(len(J) - 1, 1)) * g.uniform(.85, 1.1); f = z / L; bipinnate(s, M, x, y, a, z, max(3, round(pairs * f)), np_, ll * (.6 + .4 * f), pal, tn, .16, wid, 'elliptic', plen=plen, t0=.22, **k)
@mk('sprayrain', 1., 1., mask=True)
def sprayrain():
    """rain tree: leaflets of 3 to 4 cm in fans; flame tree: the same plan with leaflets of 1 cm, like a feather"""
    s = Sheet(2400); pal = NH([('#50682a', '#83963e'), ('#5e7630', '#96a548'), ('#465e2a', '#728838'), ('#72843a', '#9ca64c')], WILD); tw = NH('#5d4c3c', '#38302a')
    kw = dict(pal=pal, tw=tw, close=.80, wilt=.10, tone=(.62, 1.22))
    for nm in names('rain'): s.cell(nm); flatspray(s, .36, NH(18, 11), .175, .0168, twigs=0, gap=NH(.086, .098), **kw)
    for nm in names('rainC'): s.cell(nm); flatspray(s, .54, NH(58, 32), .175, .0172, twigs=5, gap=NH(.092, .108), **kw)
    for nm in names('flame'): s.cell(nm); flatspray(s, .48, NH(9, 6), .36, .0100, twigs=0, tw=tw, gap=NH(.095, .11), pairs=13, np_=12, plen=.25, wid=.46, tone=(.60, 1.14), close=.9, pal=NH([('#4f7030', '#7f9f45'), ('#5d8038', '#93b052')], DRY))
    return finish(s, 'sprayrain', NH((1.18, 1.21, 1.14), (.60, .64, .68)), .74, .85)
# ------------------------------------------------------------------ figs
sheet('sprayfig', **fam('fic', .42, 0, 0, 2, 2), **fam('bod', .44, 2, 0, 2, 2), **fam('ficC', .86, 0, 2, 2, 2), **fam('bodC', .90, 2, 2, 2, 2))
def hearts(s, M, T, n, L, pal, nv=8, tone=(.55, 1.12), sag=.5, clump=0, **k):
    """bodhi leaves: hearts with a long drip tip on long thin stalks, most of them hanging"""
    g = s.g; w = np.array([np.linalg.norm(np.diff(q, axis=0), axis=1).sum() for q, _ in T]); c = g.choice(len(T), n, p=w / w.sum())
    if clump: ends = [j for j in range(len(T)) if .1 < T[j][0][-1][0] < .9 and T[j][0][-1][1] < .84]; ends = g.permutation(ends)[:clump]; w_ = np.sort(g.integers(0, len(ends), n)); c = ends[w_]; lt = np.linspace(.58, 1.32, len(ends))[w_]
    for i, j in enumerate(c):
        t = 1 - .22 * g.random() if clump else .12 + .88 * g.random() ** .8; p, a = at(T[j][0], min(t, .995)); a = a + g.choice([-1, 1]) * g.uniform(30, 95); l = L / M * g.uniform(.72, 1.1); r = math.radians(a); d = np.array([math.cos(r), math.sin(r) - sag]); b = math.degrees(math.atan2(d[1], d[0])); pe = curve2(p[0], p[1], (a + b) / 2, l * .55, 0, 3); e = pe[-1]; rb = math.radians(b)
        if not (.03 < e[0] + math.cos(rb) * l < .97 and .03 < e[1] - math.sin(rb) * l < .985): continue
        z = i / n; nn = g.normal(0, 1, 3) * [.7, .7, .3] + [0, .35, .8]; nn = nn / np.linalg.norm(nn); lit = max(0, nn @ LV); ax = np.array([math.cos(rb), math.sin(rb), 0]); fw = max(.35, math.sqrt(max(0, 1 - (nn @ np.array([-ax[1], ax[0], 0])) ** 2))); fl = max(.6, math.sqrt(max(0, 1 - (nn @ ax) ** 2))); c0, c1 = pal[int(g.random() ** 1.3 * len(pal))]; s.stem(pe, .0016 / M, .0012 / M, '#a3a45c', .15)
        s.leaf(e[0], e[1], b, l * fl, l * .82 * fw, 'heart', vary(g, c0), vary(g, c1), bend=g.uniform(-.12, .12), nv=nv, slope=.75, tone=(tone[0] + (tone[1] - tone[0]) * (.55 * z + .45 * lit)) * g.uniform(.9, 1.1) * (lt[i] if clump else 1), **k)
@mk('sprayfig', 1., 1., mask=True)
def sprayfig():
    """banyan: thick rosettes of glossy dark ellipses, 12 to 18 cm, pale ribs; bodhi: hanging hearts of 11 to 15 cm"""
    s = Sheet(2500); pf = NH([('#3a5628', '#5b7836'), ('#446230', '#6c8640'), ('#324c25', '#4f6c30'), ('#6d8040', '#9aa458')], WILD); pb = NH([('#4b6a30', '#78963f'), ('#58783a', '#8da34c'), ('#3f5c2b', '#668438'), ('#7f9440', '#b0b456')], WILD); tw = NH('#85786a', '#3f372d'); dry = dict(dry=NH(0, .14), dc=NH('#8d6a35', '#6b5029'), hole=NH(0, .16)); od = dict(old=NH(.012, .06), oldc=NH(('#b59a3c', '#c9b050'), ('#6e5a2e', '#8f7a42')))
    for nm in names('fic'): s.cell(nm); T = bough(s, .42, 3, (38, 142), .84, n=3, ang=(30, 60), reach=.42, sub=0, tw=tw, r0=.0028, t0=.16, taper=.3); leaves(s, thin(s, ranks(s, T, .42, NH(14, 13), .118), NH(1, .92)), .42, .118, .060, 'elliptic', pf, nv=9, vein=.30, gl=.40, stalk=.12, tone=(.66, 1.20), **od, **dry)
    for nm in names('ficC'): s.cell(nm); T = bough(s, .86, 5, (24, 156), .84, n=5, ang=(28, 62), reach=.36, sub=1, tw=tw, r0=.0036, t0=.1, taper=.35); leaves(s, thin(s, ranks(s, T, .86, NH(9.5, 9), .125), NH(1, .92)), .86, .125, .064, 'elliptic', pf, nv=7, vein=.2, gl=.40, stalk=.10, tone=(.62, 1.22), **od, **dry)
    for nm in names('bod'): s.cell(nm); T = bough(s, .44, 3, (36, 144), .84, n=3, ang=(30, 64), reach=.40, sub=0, tw=tw, r0=.0030, t0=.1); hearts(s, .44, T, NH(30, 26), .098, pb, vein=.34, gl=.44, wav=.02, tone=(.62, 1.20), **dry)
    for nm in names('bodC'): s.cell(nm); T = bough(s, .90, 4, (26, 154), .88, n=5, ang=(28, 62), reach=.34, sub=1, tw=tw, r0=.0036, t0=.08); hearts(s, .90, T, NH(118, 104), .108, pb, nv=6, vein=.2, gl=.44, tone=(.58, 1.22), **dry)
    return finish(s, 'sprayfig', NH((.98, .99, .88), (.58, .61, .64)), .76, .80)
# ------------------------------------------------------------------ teak
sheet('sprayteak', **fam('teak_', .52, 0, 0, 4, 2), **fam('teakC', 1.5, 0, 2, 2, 2), **fam('teakB', .95, 2, 2, 2, 1), **fam('teakP', .60, 2, 3, 2, 1))
def opposite(s, T, M, step, L, t0=.2, tip=3):
    """pairs of leaves, every pair turned by a right angle: one pair wide, the next foreshortened"""
    g = s.g; J = []
    for q, o in T:
        l = np.linalg.norm(np.diff(q, axis=0), axis=1).sum() * M; n = max(1, int(round(l * (1 - t0) / step)))
        for k in range(n):
            p, a = at(q, min(t0 + (1 - t0) * (k + .3 * g.random()) / n, .99)); wide = k % 2
            for sg in (-1, 1): J.append((p[0], p[1], a + sg * (g.uniform(50, 80) if wide else g.uniform(12, 40)), g.uniform(.75, 1.1) * (1 if wide else .8)))
        for k in range(tip): p, a = at(q, 1.); J.append((p[0], p[1], a + (k - (tip - 1) / 2) * 52 + g.uniform(-15, 15), g.uniform(.55, .85)))
    return J
@mk('sprayteak', 1., 1., mask=True)
def sprayteak():
    """teak in December: teak_1 to 8 = one large oval leaf each, 30 to 45 cm (1 to 3 dull green, 4 yellow-green and dry at the tip, 5 straw, 6 the pale felted back, 7 and 8 brown, eaten), side veins like ladders;
    teakB = one twig with crossed pairs of the same leaves, teakC = a bough end for the far levels, teakP = last summer's flower panicle, dry, open and wide, on a stiff stalk"""
    s = Sheet(2600); g = s.g; tw = NH('#8f8064', '#3f372d'); dry = dict(dry=NH(.10, .7), dc=NH('#8a6238', '#4c321e'), hole=NH(.10, .42), wav=.022, slope=.62, gl=.74)
    one = NH([('#4f6330', '#788b48'), ('#5a6c33', '#85934e'), ('#495c2d', '#6c8042'), ('#6f7a34', '#9c9f50'), ('#8f8140', '#b9a45c'), ('#868b66', '#adaf89'), ('#836a45', '#ab8f63'), ('#6f543a', '#987a58')], [('#5a4329', '#86663e'), ('#4e3a25', '#775a38'), ('#5f4a2e', '#8a6d45'), ('#463422', '#6b5031'), ('#584128', '#7f6039'), ('#6b5a40', '#8f7c5c'), ('#4e3a25', '#775a38'), ('#3e2e1f', '#5e4529')])
    for i, nm in enumerate(names('teak_')): s.cell(nm); s.stem(curve2(.5, .995, 90, .09, 0, 3), .012, .010, tw); s.leaf(.5, .925, 90, .90, (.60, .56, .63, .58, .55, .59, .56, .52)[i], 'elliptic', *one[i], bend=(-.07, .09, .03, -.10, .12, .05, -.12, .14)[i], nv=11, vein=(.30, .30, .28, .32, .28, .46, .20, .17)[i], rib=.022, par=False, tone=1.02, **{**dry, 'dry': NH((.05, .12, .08, .34, .42, .06, .46, .60)[i], .7), 'hole': NH((.12, .20, .06, .26, .22, .10, .34, .46)[i], .42), 'wav': (.015, .02, .015, .025, .035, .015, .04, .045)[i]})
    G_, Y_, B_ = [one[0], one[1], one[0], one[2]], [one[1], one[3], one[4], one[3]], [one[6], one[4], one[7], one[6]]; od = NH(('#866838', '#ab8a52'), ('#a07a40', '#b8904e')); far = {**dry, 'dry': NH(.14, .7)}      # each picture has its season: 1, 2 green, 3 turning, 4 brown; teakB1 green, teakB2 turning
    for nm, pt in zip(names('teakC'), (G_ + Y_[:1], G_ + G_ + Y_, G_[:2] + Y_ + B_[:2], Y_[2:] + B_)): s.cell(nm); T = bough(s, 1.5, 3, (30, 150), .82, n=2, ang=(34, 64), reach=.36, sub=0, tw=tw, r0=.012, t0=.15); leaves(s, thin(s, opposite(s, T, 1.5, .25, .34, tip=2), NH(.94, .5)), 1.5, .345, .20, 'elliptic', NH(pt, DRY), nv=9, vein=.28, flatness=.40, stalk=0, tone=(.55, 1.12), old=NH(.05, .4), oldc=od, **far)
    for nm, pt in zip(names('teakB'), (G_ + Y_[:1], G_[:2] + Y_ + B_)): s.cell(nm); T = bough(s, .95, 2, (58, 122), .74, n=1, ang=(36, 58), reach=.36, sub=0, tw=tw, r0=.010, t0=.34); leaves(s, thin(s, opposite(s, T, .95, .21, .33, tip=2), NH(.94, .5)), .95, .335, .195, 'elliptic', NH(pt, DRY), nv=10, vein=.30, flatness=.40, stalk=0, tone=(.60, 1.12), old=NH(.05, .4), oldc=od, **far)
    sk = NH('#86704e', '#4a4032')
    for nm in names('teakP'):
        s.cell(nm); M = .60; T = grow(s, M, .90, 9, (40, 60), .40, 3, tw=sk, r0=.0052, t0=.20, taper=.62)
        for q, o in T:
            for k in range((3, 4, 4)[o]):
                if g.random() < NH(.30, .45): continue
                p, a = at(q, .35 + .64 * g.random()); r = NH(.0088, .0090) / M * g.uniform(.5, 1.25); c = NH(('#7c6442', '#957c56', '#6b5438')[k % 3], '#4a3b28'); s.leaf(p[0], p[1], a + g.uniform(-70, 70), r * 2.3, r * 1.7, 'heart', c, NH(('#a98f66', '#bfa77c', '#8f774f')[k % 3], '#7a6646'), nv=2, vein=0, tone=g.uniform(.8, 1.1), shade=.2, gl=.9)
    return finish(s, 'sprayteak', NH((1.10, 1.06, 1.0), 1.), .80)
@mk('barkteak', 1.2, 1.)
def barkteak():
    """teak bark, axis along u: pale grey-brown, thin, with fine long fissures that run into each other, thin flat strips between them, some strips lifted and paler"""
    a, b = fft_noise(2621, 9, 150, .85, (9, 1)), fft_noise(2622, 26, 420, .7, (12, 1)); n, m, f = fbm(2623, 2, 24, 1.3), fbm(2624, 10, 160, 1.), fbm(2625, 90, 900, .5); q = np.abs(a + m * .16); w = np.abs(b + m * .10); e = sstep(.02, .30, q); e2 = sstep(.0, .22, w); st = u01(fft_noise(2626, 5, 60, 1., (5, 1)), .25, .8)
    h = e * .0042 + e2 * .0014 + n * .002 + f * .0005 + st * .0012; c = ramp(.52 + n * .12 + m * .10 + st * .14 - (1 - e) * .36 - (1 - e2) * .15 + b * .06, pick(N=[(0, '#4b4138'), (.3, '#857869'), (.6, '#aa9d8b'), (1, '#cdc2b0')], H=[(0, '#1b1814'), (.4, '#4a443b'), (.7, '#6d665a'), (1, '#8f8778')], S=[(0, '#7d6d8a'), (1, '#e0c8c0')])) * (1 + f[..., None] * .08); li = u01(fbm(2627, 3, 60, 1.2), .35, .9); c = mix(c, pick(N='#a9a990', H='#646a5a', S='#e8d8d0'), li * .35 * e); return h, c, np.full_like(n, .92), 0
@mk('barkrain', 1.5, 1.)
def barkrain():
    """rain tree bark, axis along u: dark, deep long cracks, corky blocks, green-grey moss and pale lichen"""
    a, b = fbm(2701, 2, 40, 1.3) * .035, fbm(2702, 2, 40, 1.3) * .025; f1, f2, i, *_ = voro(9, 26, 2703, .9, (a, b)); e = sstep(.0, .34, f2 - f1); g = RNG(2704).random(9 * 26)[i]; n, m, f = fbm(2705, 2, 40, 1.2), fft_noise(2706, 10, 260, .9, (1, 4)), fbm(2707, 80, 900, .6); h = e * (.010 + .006 * g) + m * .003 + n * .002 + f * .0009
    c = ramp(e * .42 + m * .16 + n * .12 + g * .12 + .10, pick(N=[(0, '#29221c'), (.35, '#5a4d41'), (.7, '#7f7060'), (1, '#a0937f')], H=[(0, '#0f0d0b'), (.45, '#332e28'), (1, '#5f584d')], S=[(0, '#43264e'), (1, '#b97a74')])) * (1 + f[..., None] * .1); gr = u01(fbm(2708, 3, 90, 1.) + e * .15, .20, .75); c = mix(c, pick(N='#5f6b3e', H='#3a4028', S='#b97a74'), gr * .55); li = u01(fbm(2709, 5, 120, .9) + e * .2, .55, .9); c = mix(c, pick(N='#a4a894', H='#656a58', S='#d79a8a'), li * .6); return h, c, np.full_like(n, .95), 0
# ------------------------------------------------------------------ pine and bamboo
sheet('sprayneedle', **{f'pine{i + 1}': (.25 * (i % 4), .25 * (i // 4), .25, .25, .42) for i in range(5)}, **{f'pineE{i + 1}': (.25 * (i + 1), .25, .25, .25, .40) for i in range(3)}, **{f'pineC{i + 1}': (.25 * i, .5, .25, .5, .62) for i in range(4)})
sheet('spraypine', bamL1=Q(0, 0, .62), bamL2=Q(1, 0, .62), **fam('bam', .42, 0, 2, 2, 2), **fam('bamC', .66, 2, 2, 2, 2))      # bam, bamC: side of a cell that stands on its corner
def hairline(s, b, r0, r1, ca, cb, gl=.7, op=1., t0=1.):
    """one needle or hair along the points b: colour from foot to tip (cb is reached at the share t0), matt, no light strip along it; never thinner than a pixel, so that it is not lost in the picture"""
    b = np.asarray(b, float); n = len(b) - 1; w = s._win(b[:, 0], b[:, 1], .012)
    if w is None: return
    w, X, Y = w; E = np.full(X.shape, 9., np.float32); F = np.zeros(X.shape, np.float32)
    for j in range(n): p, d = b[j], b[j + 1] - b[j]; t = np.clip(((X - p[0]) * d[0] + (Y - p[1]) * d[1]) / (float(d @ d) + 1e-12), 0, 1); e = np.hypot(X - p[0] - t * d[0], Y - p[1] - t * d[1]); k = e < E; E = np.where(k, e, E); F = np.where(k, (j + t) / n, F)
    r = np.maximum(r0 + (r1 - r0) * F, .86 / (s.R * s.k)); A = np.clip((r - E) * s.R * s.k + .5, 0, 1) * op; f = np.clip(F / t0, 0, 1)[..., None]; s.put(w, A, np.asarray(ca, float) * (1 - f) + np.asarray(cb, float) * f, r * s.k * .5, gl)
def quills(s, M, q, n, L, w, pal, light=(.46, .94), t0=.30, wide=88, k3=3):
    """brush of a khasi pine: n needles of L metres in bundles of three over the last two thirds of the twig q; the last ones point forward, the older ones stand off and hang over; the deep ones are drawn first and dark"""
    g = s.g; m = max(1, n // k3)
    for i in range(m):
        z = i / m; t = t0 + (1 - t0) * g.random() ** .62; p, a = at(q, min(t, .998)); v = (t - t0) / (1 - t0); f = g.choice([-1, 1]) * g.random() ** .72; b = a + f * (32 + (wide - 32) * (1 - v) ** .8); c0, c1 = pal[int(g.random() ** 1.2 * len(pal))]; u = (light[0] + (light[1] - light[0]) * z ** .8) * g.uniform(.86, 1.12); l0 = L / M * g.uniform(.76, 1.08); bn = np.sign(f) * (.06 + .42 * abs(f)) * g.uniform(.5, 1.3)
        for j in range(k3): c = curve2(p[0], p[1], b + (j - 1) * g.uniform(1.4, 3.6), l0 * g.uniform(.92, 1.04), bn + g.normal(0, .05), 9); hairline(s, c, w / M / 2, w / M / 2.6, rgb(vary(g, c0, .06)) * u, rgb(vary(g, c1, .06)) * u)
def brush(s, M, x, y, a, n, L, w, pal, fan=104, light=(.42, 1.30), z0=0.):
    """shaving brush of a khasi pine seen from the side: long needles stand off all round the end of the twig (x, y, direction a) in narrow pointed bundles with open air between them,
    n bundles of three to four needles; neighbours differ strongly in light, the ends are the lightest"""
    g = s.g; F = np.linspace(-1, 1, n) + g.normal(0, .35 / n, n); F = g.permutation(F)
    for i, f in enumerate(F):
        z = i / n; b0 = a + fan * f; k = .30 * (1 - z) ** .7 * g.random() * (.14 / max(L / M, .14) + .35); p = (x - math.cos(math.radians(a)) * k, y + math.sin(math.radians(a)) * k); l0 = L / M * g.uniform(.70, 1.08) * (1 - .20 * abs(f)); q = pal[int(g.random() ** 1.3 * len(pal))]; tn = (light[0] + (light[1] - light[0]) * g.random() ** .8) * (.80 + .20 * z)
        for m in range(3 + (g.random() < .4)): b = b0 + (m - 1.2) * g.uniform(1.6, 3.4) + g.normal(0, .8); r = math.radians(b); s.leaf(p[0], p[1], b, l0 * g.uniform(.86, 1.06), w / M * g.uniform(.8, 1.2), 'needle', vary(g, q[0]), vary(g, q[1]), bend=-.16 * math.cos(r) * g.uniform(.3, 1.3), nv=2, par=True, vein=.05, tone=tn * g.uniform(.9, 1.1), shade=.10, gl=.5, rim=.0)
def burst(s, M, x, y, a, nb, L, w, pal, light=(.80, 1.06), fan=140, off=.05):
    """tuft of a khasi pine at the end (x, y) of a twig that points to a: nb bundles of three single needles, all from nearly one spot, like the spokes of a wheel; lengths differ, the tips are free and droop a little.
    The needles stay two to three points wide in the picture; the three of a bundle stand a few degrees apart, so that a ray is left of them when the picture gets small"""
    g = s.g; F = np.linspace(-1, 1, nb, endpoint=fan < 180) + g.normal(0, .26 / nb, nb); F = F[g.permutation(nb)]
    for i, f in enumerate(F):
        b = a + fan * f; e = off * (1 - min(1, abs(f) * 1.1)) * g.uniform(-.4, 1.2); p = (x + math.cos(math.radians(a)) * e, y - math.sin(math.radians(a)) * e); l0 = g.uniform(*L) / M; u = light[0] + (light[1] - light[0]) * (i / nb) ** .8; c0, c1 = pal[int(g.random() ** 1.2 * len(pal))]; dn = -math.cos(math.radians(b))      # tips sink towards the ground of the picture
        for j in range(3): c = curve2(p[0], p[1], b + (j - 1) * g.uniform(1.6, 2.8), l0 * g.uniform(.84, 1.06), dn * g.uniform(.08, .30) + g.normal(0, .05), 9); hairline(s, c, w / M / 2, w / M / 2.3, rgb(vary(g, c0, .03)) * u, rgb(vary(g, c1, .03)) * u, t0=.62)
def bottlebrush(s, M, q, n, L, w, pal, t0=.30, wide=66, light=(.62, 1.10), k3=3, taper=.45, end=4):
    """end of a pine twig: needles stand all along the last part of the twig q in bundles, thrown forward like the hairs of a bottle brush: at the foot of the brush nearly square to the twig, at its tip straight on;
    every needle bends a little further forward, the deep ones are drawn first and dark. L length of a needle in metres, w its width"""
    g = s.g; T = np.sort(np.r_[t0 + (1 - t0) * g.random(n) ** .80, np.ones(end)])[::-1]; T = T[np.argsort(-(T + g.normal(0, .16, len(T))))]
    for i, t in enumerate(T):
        v = (t - t0) / (1 - t0); z = i / len(T); p, a = at(q, min(t, .998)); f = g.choice([-1., 1.]) * (.10 + .90 * g.random() ** .8); b0 = a + f * (wide * (1 - .62 * v)); l0 = g.uniform(*L) / M * (.80 + .20 * v); c0, c1 = pal[int(g.random() ** 1.2 * len(pal))]; u = (light[0] + (light[1] - light[0]) * (.25 + .75 * z)) * g.uniform(.86, 1.10); u = u * (.86 + .20 * max(0, math.sin(math.radians(b0 + 25))))
        for j in range(k3): b = b0 + (j - (k3 - 1) / 2) * g.uniform(1.8, 3.4); c = curve2(p[0], p[1], b, l0 * g.uniform(.86, 1.04), np.sign(f) * g.uniform(.05, .26) * (1 - .5 * v) + g.normal(0, .03), 8); hairline(s, c, w / M / 2, w / M / 2 * taper, rgb(vary(g, c0, .04)) * u * .72, np.minimum(rgb(vary(g, c1, .04)) * u, .95), t0=.8)
def firework(s, M, q, n, L, w, pal, back=.30, fan=96, light=(.52, 1.12), sink=0., op=1.):
    """tuft at the end of a pine twig, photographs pine1 and pine2: n bundles of three needles, thin as wire, that leave the last part (`back`) of the twig q; the last ones go straight on, the older ones stand off to the
    side and hang back a little; single needles stick out at the rim, the middle is dark. L (shortest, longest) and w in metres"""
    g = s.g; O = g.permutation(n)
    for z, i in enumerate(O):
        v = g.random() ** .75; p, a = at(q, min(1 - back * v, .998)); f = g.choice([-1., 1.]) * g.random() ** .85; b0 = a + f * (26 + (fan - 26) * v ** .7); l0 = g.uniform(*L) / M * (1 - .10 * v); c0, c1 = pal[int(g.random() ** 1.2 * len(pal))]; u = (light[0] + (light[1] - light[0]) * (z / n) ** .9) * g.uniform(.84, 1.12)
        for j in range(3): b = b0 + (j - 1) * g.uniform(1.5, 4.2); c = curve2(p[0], p[1], b, l0 * g.uniform(.84, 1.05), np.sign(f) * g.uniform(-.02, .24) + sink * math.cos(math.radians(b)) + g.normal(0, .04), 8); hairline(s, c, w / M / 2, w / M / 2.5, rgb(vary(g, c0, .05)) * u * .82, np.minimum(rgb(vary(g, c1, .05)) * u, .96), t0=.75)
@mk('sprayneedle', 1., 1., mask=True)
def sprayneedle():
    """khasi pine: needles of 15 to 20 cm in tufts at the twig ends, like the spokes of an umbrella, light yellow-green at the tips, dark in the middle. pine = one tuft from the side, 42 cm, pineE = the same seen along the twig,
    pineC = a bough end of 1.2 m with six to eight tufts and bare wood between them, for the far levels: the needles are twice as thick there, but still needles"""
    s = Sheet(3300); g = s.g; pp = NH([('#48632f', '#84a052'), ('#4f6d35', '#90aa5a'), ('#415b2b', '#76944a'), ('#587534', '#9ab062')], [('#2f3a22', '#5f6b3c'), ('#3a4226', '#717548'), ('#54401f', '#8d6c3c'), ('#29331f', '#525f36')]); dd = [('#5e4424', '#a07c48')]; tw = NH('#6f5a48', '#3a2f26')
    for i, nm in enumerate(names('pine')):
        s.cell(nm); M = .42; q = curve2(.5, .998, 90 + (0, 6, -7, 4, -4)[i], (.60, .56, .58, .50, .62)[i], (.04, -.10, .12, -.05, .08)[i], 10); s.stem(q, .0042 / M, .0030 / M, tw, .3)
        if i % 2: firework(s, M, q, NH(7, 9), (.10, .16), .0022, dd, .75, 130, (.55, .9))                                             # last year's needles, brown, lower on the twig
        firework(s, M, q, (66, 58, 70, 48, 62)[i] - NH(0, 22), (.150, .212), .00125, pp, (.36, .44, .34, .32, .46)[i], (104, 96, 112, 92, 106)[i])
    for i, nm in enumerate(names('pineE')):
        s.cell(nm); M = .40; n = (54, 46, 60)[i] - NH(0, 16)
        for k in range(n):
            b0 = 360 * (k + .8 * g.random()) / n; l0 = g.uniform(.13, .198) / M; c0, c1 = pp[int(g.random() ** 1.2 * len(pp))]; u = g.uniform(.62, 1.12)
            for j in range(3): b = b0 + (j - 1) * g.uniform(1.6, 4.); hairline(s, curve2(.5 + .02 * math.cos(math.radians(b)), .5 - .02 * math.sin(math.radians(b)), b, l0 * g.uniform(.82, 1.05), -.10 * math.cos(math.radians(b)) + g.normal(0, .05), 8), .00130 / M / 2, .00130 / M / 2.5, rgb(vary(g, c0, .05)) * u * .8, np.minimum(rgb(vary(g, c1, .05)) * u, .96), t0=.75)
        s.disc(.5, .5, .012, tw)
    for i, nm in enumerate(names('pineC')):
        s.cell(nm); M = .62; m = curve2(.5, 1.996, 90, 1.56, (.05, -.07, -.03, .08)[i], 12); s.stem(m, .0080 / M, .0042 / M, tw, .3); K = []
        for j, (t, sg, l) in enumerate(((.26, 1, .30), (.34, -1, .33), (.50, 1, .30), (.60, -1, .27), (.76, 1, .20), (.84, -1, .16))):
            if (i + j) % 7 == 5: continue
            p, a = at(m, t + g.uniform(-.04, .04)); c = curve2(p[0], p[1], a + sg * (-1) ** i * g.uniform(36, 56), l * g.uniform(.85, 1.15), -sg * (-1) ** i * .30, 8); s.stem(c, .0048 / M, .0034 / M, tw, .3); K.append(c)
        for j, c in enumerate(K + [m]): last = j == len(K); firework(s, M, c, NH(40, 24) + 8 * last, (.135, .205), .0019, pp, .55 if not last else .14, 96, ((.42, .86), (.50, .98), (.60, 1.12))[j % 3])
    return finish(s, 'sprayneedle', NH((1.06, 1.06, .96), 1.), .92, .90)
def bamhands(s, M, m, L, W, pal, tw, dry=0., old=0.):
    """end of a bamboo side branch, photographs bamboo1 and bamboo2: a thin arching twig from the lower left corner of the cell to the upper right one, thinner twigs left and right, each ends in a hand
    of 5 to 9 narrow leaves that bend over at the tip; much sky between the hands. M side of the cell, m hands, L and W leaf in metres"""
    g = s.g; main = curve2(.004, .996, 45 + g.uniform(-5, 5), 1.414 * g.uniform(.60, .68), g.uniform(-.14, .14), 14); T = []; K = [(main, 1.)]
    for i in range(m - 1): t = .16 + .74 * (i + .5 * g.random()) / max(m - 1, 1); p, a = at(main, t); sg = 1 if i % 2 else -1; l = (.44 - .24 * t) * g.uniform(.75, 1.15); T.append(curve2(p[0], p[1], a + sg * g.uniform(26, 50), l, -sg * g.uniform(0, .30), 8)); K.append((T[-1], 1.))
    s.stem(main, .0020 / M, .0011 / M, tw, .2); [s.stem(q, .0012 / M, .0008 / M, tw, .2) for q in T]; J = []
    for h in g.permutation(len(K)):
        q, _ = K[h]; k = int(g.integers(5, 10)); lit = g.uniform(.62, 1.22); f0 = g.uniform(24, 50)
        for i in g.permutation(k):
            u = (i + .5) / k * 2 - 1; p, a = at(q, min(.995, 1 - .30 * g.random() * abs(u) ** .5)); b = a + u * f0 + g.uniform(-7, 7); l = L / M * (1.08 - .38 * abs(u)) * g.uniform(.80, 1.12); bd = -.20 * u * g.uniform(.2, 1.5) + g.uniform(-.14, .14); r = math.radians(b)
            while l > .5 * L / M and not (.012 < p[0] + math.cos(r) * l < .988 and .012 < p[1] - math.sin(r) * l < .988): l *= .93
            if l <= .5 * L / M: continue
            c0, c1 = pal[int(g.random() * len(pal))] if g.random() > old else ('#a08a48', '#c2ae66') if not dry else ('#6b5c35', '#94814f'); s.leaf(p[0], p[1], b, l, W / M * g.uniform(.65, 1.1) * (.6 + .4 * l * M / L), 'lance', vary(g, c0), vary(g, c1), bend=bd, nv=4, par=True, vein=.12, fold=.14 * g.choice([-1, 1]), tone=lit * g.uniform(.82, 1.14), shade=.30, gl=.6, dry=dry * g.random(), dc='#6a5736')
@mk('spraypine', 1., 1., mask=True)
def spraypine():
    """bamboo: narrow leaves of 10 to 17 cm in hanging hands; bamL = patch of dry leaves and sheaths as they lie on the ground under a clump (the name of the sheet is from the time when the pine was on it too)"""
    s = Sheet(2700); g = s.g; lit = NH([('#9a8560', '#c4b089'), ('#a48f68', '#cdbb95'), ('#87745a', '#b09c7c'), ('#978f80', '#bdb5a6')], [('#4a3d2c', '#6f5f46'), ('#3b3226', '#5c503f')])
    for nm in names('bamL'):
        s.cell(nm)
        for k in range(NH(190, 150)): a = g.uniform(0, 6.28); r = .47 * g.random() ** .95 * (1 + .30 * math.sin(3 * a + ord(nm[-1])) * g.random()); L_ = g.uniform(.09, .165) / .62; b = g.uniform(0, 360); x, y = .5 + math.cos(a) * r * .92, .5 + math.sin(a) * r * .92; x, y = np.clip(x - math.cos(math.radians(b)) * L_ / 2, .03, .97), np.clip(y + math.sin(math.radians(b)) * L_ / 2, .03, .97); c0, c1 = lit[int(g.random() * len(lit))]; s.leaf(x, y, b, L_, L_ * (.13 if k % 11 else .34), 'lance' if k % 11 else 'elliptic', vary(g, c0, .06), vary(g, c1, .06), bend=g.uniform(-.12, .12), nv=4, par=True, vein=.14, fold=.12, tone=.70 + .36 * k / 190, gl=.7, dry=.2, dc='#7a664a')
    pb = NH([('#4b7428', '#84a840'), ('#587f2e', '#96b64a'), ('#416722', '#709438'), ('#86943c', '#c0be5c')], [('#39421f', '#5c6530'), ('#42471f', '#686834'), ('#30391d', '#4d592c'), ('#4e4a25', '#776c3c'), ('#5a4e2c', '#867649')]); tb = NH('#94984e', '#5a4c33')
    for nm in names('bam'): s.cell(nm); bamhands(s, .42, 4, .185, .0165, pb, tb, NH(0, .3), NH(.02, .10))
    for nm in names('bamC'): s.cell(nm); bamhands(s, .66, 9, .185, .0175, pb, tb, NH(0, .3), NH(.02, .10))
    return finish(s, 'spraypine', NH((1.10, 1.10, .96), 1.), .90, .90)
SHAPE['bract'] = lambda u: np.clip(u, 0, 1) ** .36 * np.clip(1 - u, 0, 1) ** .62 / (.3673 ** .36 * .6327 ** .62)      # broad papery heart with a short point
sheet('bractbougain', bract1=Q(0, 0, .24), bract2=Q(1, 0, .24), bract3=Q(0, 1, .24), bract4=Q(1, 1, .24))
@mk('bractbougain', 1., 1., mask=True)
def bractbougain():
    """bougainvillea, photograph boug1: end of a shoot with eight to ten small bunches of 5 to 8 cm, each of two or three flowers; a flower is three papery heart-shaped bracts of 3 cm with a sharp fold along the middle,
    one half in the light and one in the shade, round a tiny cream tube; bright magenta, some pale; thin stalks, small green leaves and air between the bunches"""
    s = Sheet(3000); g = s.g; M = .24; pal = NH([('#c8127c', '#f4249e'), ('#d4168a', '#ff34ac'), ('#ba0e72', '#ea1a92'), ('#dc2090', '#ff4cb8')], [('#3f1f30', '#6b3a50'), ('#54343a', '#7d5a58'), ('#4a3428', '#7a5c44')]); pale = NH(('#ee66b8', '#ffb0dc'), ('#7a6250', '#a08a70')); gr = NH([('#4c742c', '#80a844'), ('#5c8238', '#94b654')], DRY); sk = NH('#7c7a4a', '#33291f')
    def bract(x, y, ang, l, w, tone): c0, c1 = pale if g.random() < .05 else pal[int(g.random() * len(pal))]; s.leaf(x, y, ang, l, w, 'bract', vary(g, c0, .03, .02), vary(g, c1, .03, .02), bend=g.uniform(-.10, .10), nv=5, vein=.13, fold=float(g.choice([-1, 1])) * g.uniform(.16, .30), nz=.12, tone=tone, shade=.42, gl=.7, rim=.07)
    for i, nm in enumerate(names('bract')):
        s.cell(nm); main = curve2(.5, .995, 90, (.80, .86, .76, .82)[i], (.10, -.12, .05, -.06)[i], 12); s.stem(main, .011, .005, sk); nb = (10, 9, 9, 8)[i]; B = []
        for k in range(nb): t = .20 + .80 * k / (nb - 1); p, a = at(main, min(t, .998)); sd = 1 if k % 2 else -1; l = (.30 - .17 * t) * g.uniform(.75, 1.15) if k < nb - 1 else .01; q = curve2(p[0], p[1], a + sd * g.uniform(48, 82), l, -sd * .2, 6); s.stem(q, .006, .004, sk); B.append((q[-1][0], q[-1][1], t))
        for k in range((9, 8, 11, 12)[i]): t = g.uniform(.08, .95); p, a = at(main, t); sd = g.choice([-1, 1]); c0, c1 = gr[k % 2]; s.leaf(p[0], p[1], a + sd * g.uniform(35, 85), g.uniform(.13, .20), .098, 'ovate', vary(g, c0), vary(g, c1), nv=5, vein=.2, fold=.12 * sd, tone=g.uniform(.72, 1.05), dry=NH(0, .5), dc=DRYC)
        for k in g.permutation(len(B)):                                          # one bunch after the other, inside a bunch the front flower last
            x, y, t = B[k]; m = int(g.integers(2, 4)) if g.random() < NH(1., .5) else 0; lb = g.uniform(.86, 1.10)
            for f in range(m):
                a = g.uniform(0, 6.28); d = (.017 if f < m - 1 else .004) / M; u, v = np.clip(x + math.cos(a) * d, .13, .87), np.clip(y + math.sin(a) * d, .12, .90); rot = g.uniform(0, 120); sq = g.uniform(.55, 1.); L_ = .031 / M * g.uniform(.86, 1.10)
                for j in range(3): b = math.radians(rot + 120 * j + g.uniform(-8, 8)); dx, dy = math.cos(b), math.sin(b) * sq; bract(u + dx * L_ * .06, v - dy * L_ * .06, math.degrees(math.atan2(dy, dx)), L_ * math.hypot(dx, dy) * g.uniform(.92, 1.06), L_ * .92 * (.62 + .38 * sq), lb * (.80 + .20 * f / max(m - 1, 1)) * (1.06 - .16 * j))
                s.disc(u, v, L_ * .07, NH('#e6cfa8', '#6b5a48'), shade=.2)
    s.r = np.maximum(s.r, .94); return finish(s, 'bractbougain', 1., 1.)
# ------------------------------------------------------------------ blossom
sheet('sprayflower', **fam('cher', .46, 0, 0, 2, 2), **fam('cherC', .95, 2, 0, 2, 2), **fam('flamF', .52, 0, 2, 2, 2), **fam('bougB', .46, 2, 2, 2, 2))
@mk('sprayflower', 1., 1., mask=True)
def sprayflower():
    """wild himalayan cherry: umbels of pink flowers, 3 cm, on bare dark twigs; flame tree: scarlet flowers of 9 cm in standing bunches; bougainvillea"""
    s = Sheet(2800); g = s.g; pc = NH([('#d387a8', '#f3c3d5'), ('#cb7a9f', '#ecb2c8'), ('#e2a0bb', '#fbdde7'), ('#c36f97', '#e3a0bd')], [('#4e2f33', '#7d5a58'), ('#5c3a3c', '#8d6e68')]); tw = NH('#54423c', '#2c2320')
    for nm, M, k, n, r, N in [(q, .46, 3, 4, .0150, 42) for q in names('cher')] + [(q, .95, 4, 6, .0185, 120) for q in names('cherC')]:
        s.cell(nm); T = bough(s, M, k, (62, 118) if k == 3 else (52, 128), .92, n=n, ang=(14, 38), reach=.40, sub=1, r0=.0044 if k == 3 else .0062, tw=tw, t0=.10, taper=.4); w = np.array([np.linalg.norm(np.diff(q, axis=0), axis=1).sum() for q, _ in T]); N = NH(N, N // 4); c = g.choice(len(T), N, p=w / w.sum()); P_ = [at(T[j][0], min(.12 + .88 * g.random(), .995)) for j in c]
        for i, (p, a) in enumerate(P_):                                        # umbels of 2 to 4 flowers on short stalks
            for q in range(3 if k == 3 else 2):
                b = math.radians(a + g.uniform(-110, 110)); d = g.uniform(.010, .038) / M; x, y = p[0] + math.cos(b) * d, p[1] - math.sin(b) * d; c0, c1 = pc[int(g.random() ** 1.4 * len(pc))]
                if not (.03 < x < .97 and .03 < y < .985): continue
                blossom(s, x, y, r / M * g.uniform(.8, 1.15), 5, c0, c1, 'petal', .88, g.uniform(0, 72), eye=(NH('#a03a68', '#2c1a1c'), NH('#c4588a', '#3a2426')), eyer=.16, sq=g.uniform(.45, 1), tone=.66 + .42 * i / N, vein=.05)
    pal = NH([('#4f7030', '#7f9f45'), ('#5d8038', '#93b052')], DRY); fl = NH([('#dc2f0a', '#ff4c18'), ('#e63c0e', '#ff6620'), ('#c8240a', '#f63a12')], [('#33150f', '#5a2417'), ('#41201a', '#6b3a28')])
    for nm in names('flamF'):
        s.cell(nm); T = bough(s, .52, 3, (48, 132), .52, n=2, ang=(30, 60), reach=.30, sub=0, r0=.008, tw=NH('#7d8a45', '#3f372d'), t0=.2); feathers(s, .52, T, NH(5, 2), .30, pairs=9, np_=7, ll=.011, wid=.5, plen=.30, t0=.16, pal=pal)
        for k in range(NH(30, 9)): a = g.uniform(0, 6.28); d = .42 * g.random() ** .6; x, y = .5 + 1.05 * d * math.cos(a), .44 - d * .9 * math.sin(a); r = .036 / .52 * g.uniform(.8, 1.15); c0, c1 = fl[k % len(fl)]; rot = g.uniform(0, 72); blossom(s, x, y, r, 5, c0, c1, 'obov', .74, rot, None, sq=g.uniform(.5, 1), tone=.62 + .48 * k / 30, stam=5, stc=NH('#f0602a', '#4a2417')); s.leaf(x, y, rot + 36, r * .8, r * .4, 'obov', NH('#e8b070', '#5a3a2a'), NH('#f6dcb0', '#7a5a44'), nv=3, tone=.95)
    M = .46
    for nm in names('bougB'):
        s.cell(nm); T = bough(s, M, 3, (36, 144), .90, n=4, ang=(30, 62), reach=.32, sub=1, r0=.0038, tw=NH('#7a6448', '#33291f'), t0=.1); leaves(s, thin(s, alternate(s, T, 16, M, rosette=3), NH(.75, .4)), M, .055, .034, 'ovate', NH([('#4b6c2c', '#7a9a42'), ('#5a7a34', '#8eac4c')], DRY), nv=5, vein=.2, dry=NH(0, .5), dc=DRYC); bp = NH([('#a80c68', '#d4128a'), ('#960a5c', '#c20f7c'), ('#b60f72', '#e2189a')], [('#3f1f30', '#6b3a50'), ('#54343a', '#7d5a58')])
        for k in range(NH(230, 56)):
            q, o = T[int(g.random() ** .7 * len(T))]; p, a = at(q, min(.45 + .55 * g.random(), .995)); b = math.radians(a + g.uniform(-90, 90)); d = g.uniform(0, .030) / M; x, y = p[0] + math.cos(b) * d, p[1] - math.sin(b) * d; r = .0155 / M * g.uniform(.8, 1.15); c0, c1 = bp[k % len(bp)]
            if .04 < x < .96 and .04 < y < .985: blossom(s, x, y, r, 3, c0, c1, 'ovate', .54, g.uniform(0, 120), None, sq=g.uniform(.6, 1), tone=.62 + .50 * k / NH(230, 56), vein=.15, off=.02); s.disc(x, y, r * .16, NH('#f4e9c4', '#6b5a48'), shade=.2)
    s.r = np.maximum(s.r, .96); return finish(s, 'sprayflower', NH(1.06, 1.), 1.)                  # dull petals: a sheen of sky makes red and magenta grey
sheet('spraygold', goldA=Q(0, 0, .70), goldL=Q(1, 0, .90), goldC=Q(0, 1, 1.5), goldM=Q(1, 1, 1.5))
def chains(s, M, X, L, r, N, pal):
    """hanging chains of yellow flowers, drawn upwards: open flowers near the foot, round buds at the end"""
    g = s.g; O = []
    for x0, a0, l in X:
        q = curve2(x0, .99, a0, l / M, g.uniform(-.08, .08), 16); s.stem(q, .0028 / M, .0012 / M, NH('#a8b04a', '#6b5a38'))
        for i in range(int(N * l / L)): t = .06 + .94 * i / (N * l / L); p, a = at(q, min(t, .999)); sg = 1 if i % 2 else -1; op = t < .74 + .1 * g.random(); w = (.048 - .030 * t) * g.uniform(.45, 1.15) / M; b = math.radians(a + sg * g.uniform(50, 95)); O.append((g.random(), p, (p[0] + math.cos(b) * w, p[1] - math.sin(b) * w), op, t))
    O.sort(key=lambda z: z[0])
    for i, (_, p, e, op, t) in enumerate(O):
        s.stem([p, e], .0011 / M, .0009 / M, NH('#c2c252', '#6b5a38'), .15); z = i / len(O)
        if not (.03 < e[0] < .97 and .02 < e[1] < .985): continue
        if op: c0, c1 = pal[int(g.random() * len(pal))]; blossom(s, e[0], e[1], r / M * g.uniform(.8, 1.15), 5, c0, c1, 'obov', .84, g.uniform(0, 72), None, sq=g.uniform(.5, 1), tone=.80 + .34 * z, stam=0, vein=.06)
        else: s.disc(e[0], e[1], r / M * (.55 - .28 * t), NH('#b9a02a', '#4a3a1c'), NH('#e6cc58', '#6b5630'))
def racemes(s, M, Cs, r, pal, step=.020, buds=.34, sc=1.):
    """hanging chains of the golden shower, drawn upwards (photograph golden2). Cs: (foot x, angle, length in m). Each flower on its own stalk of 3 to 5 cm, five separate round petals, 5 cm across, seen at every slant;
    air between the flowers; the last third are round buds, smaller and greener towards the end"""
    g = s.g; F, Bd = [], []; sk = NH('#a9b04a', '#5a4c33')
    for x, a, L in Cs:
        b = curve2(x, .99, a, L / M, g.uniform(-.10, .10), 12); s.stem(b, .0020 * sc / M, .0010 * sc / M, sk, .1); n = max(6, int(L / step)); sd = g.choice([-1, 1])
        for i in range(n):
            t = .05 + .95 * (i + .5 * g.random()) / n; p, an = at(b, min(t, .998)); sd = -sd; op = t < 1 - buds * g.uniform(.75, 1.2); l = g.uniform(.024, .046) * sc * (1 - .55 * t) / M * g.uniform(.5, 1.1); w = math.radians(an + sd * g.uniform(40, 96)); e = (p[0] + math.cos(w) * l, p[1] - math.sin(w) * l); s.stem([p, e], .0012 * sc / M, .0010 * sc / M, sk, 0); (F if op else Bd).append((e, t))
    for e, t in Bd:
        if .02 < e[0] < .98 and .015 < e[1] < .985: q = np.clip((t - .62) / .38, 0, 1); s.disc(e[0], e[1], r / M * (.40 - .20 * q) * g.uniform(.9, 1.1), NH(('#d9c81c', '#b9b832')[int(q > .55)], '#4a3a1c'), NH(('#f8ec52', '#dcdc62')[int(q > .55)], '#6b5630'), shade=.2)
    g.shuffle(F)
    for k, (e, t) in enumerate(F):
        if not (.03 < e[0] < .97 and .02 < e[1] < .985): continue
        z = k / max(len(F) - 1, 1); c0, c1 = pal[int(g.random() * len(pal))]; rot = g.uniform(0, 72); sq = g.uniform(.42, 1); rr = r / M * g.uniform(.82, 1.12) * (1.06 - .20 * t); blossom(s, e[0], e[1], rr, 5, c0, c1, 'obov', .70, rot, None, sq=sq, tone=.84 + .20 * z, vein=.10)
        for j in range(3): s.stem(curve2(e[0], e[1], rot + 30 * j - 20, rr * .55, g.uniform(-.5, .5), 4), .0008 * sc / M, .0006 * sc / M, NH('#b5a21e', '#4a3a1c'), 0)
@mk('spraygold', 1., 1., mask=True)
def spraygold():
    """golden shower: chains of 30 to 55 cm with flowers of 4 to 5 cm; feathered leaves with 4 to 6 pairs of leaflets of 11 cm; mixed clumps for afar"""
    s = Sheet(2900); g = s.g; gp = NH([('#dcc51c', '#f6e02a'), ('#e6d026', '#faea48'), ('#d2b916', '#eed424')], [('#4a3a1c', '#7d6634'), ('#3c2f1a', '#665430')]); pl = NH([('#567d34', '#84ab4c'), ('#66903e', '#9cc060'), ('#4c722e', '#76a044')], DRY)
    s.cell('goldA'); racemes(s, .70, [(.17 + .32 * k, 90 + (1 - k) * 4 + g.uniform(-3, 3), (.46, .31, .39)[k]) for k in range(3)], .0255, gp, NH(.020, .045))
    def pinn(M, x, y, a, L, n, ll, z=1.):
        ra = curve2(x, y, a, L / M, g.uniform(-.12, .12), 8); s.stem(ra, .0022 / M, .001 / M, NH('#93a052', '#5a4c33'), .2); J = []
        for i in range(n):
            for sg in (-1, 1): p, b = at(ra, .22 + .76 * i / max(n - 1, 1)); J.append((p[0], p[1], b + sg * g.uniform(46, 66), g.uniform(.8, 1.1)))
        leaves(s, J, M, ll, ll * .54, 'ovate', pl, nv=9, vein=.16, tone=(.70 * z, 1.10 * z), stalk=.05, flatness=.5, dry=NH(0, .5), dc=DRYC)
    s.cell('goldL'); T = bough(s, .9, 3, (50, 130), .46, n=2, ang=(35, 60), reach=.24, sub=0, r0=.007, tw=NH('#8f8064', '#3f372d'), t0=.2)
    for i in range(NH(7, 5)): q, o = T[i % len(T)]; p, a = at(q, g.uniform(.45, .99)); pinn(.9, p[0], p[1], a + g.uniform(-60, 60), .34 * g.uniform(.85, 1.1), 3, .142)
    s.cell('goldC'); racemes(s, 1.5, [(.08 + .84 * (k + .5) / NH(8, 5) + g.uniform(-.03, .03), 90 + g.uniform(-10, 10), g.uniform(.42, 1.10)) for k in range(NH(8, 5))], .034, gp, NH(.034, .07), sc=1.5)
    s.cell('goldM'); T = bough(s, 1.5, 5, (28, 152), .72, n=3, ang=(32, 60), reach=.26, sub=0, r0=.011, tw=NH('#8f8064', '#3f372d'), t0=.15)
    for i in range(NH(22, 12)): q, o = T[i % len(T)]; p, a = at(q, g.uniform(.3, .99)); pinn(1.5, p[0], p[1], a + g.uniform(-70, 70), .38 * g.uniform(.85, 1.1), 3, .155, .78 + .30 * i / 22)
    s.r = np.maximum(s.r, .85); return finish(s, 'spraygold', NH(1., 1.), 1.)
# ------------------------------------------------------------------ large dry leaves
sheet('dryleaf', tungA=Q(0, 0, .42), tungB=Q(1, 0, .42), teakD=Q(0, 1, .40), teakE=Q(1, 1, .40))
@mk('dryleaf', 1., 1., mask=True)
def dryleaf():
    """tong tueng (Dipterocarpus tuberculatus), 35 to 40 cm, silver-grey when old: the mulch of the strawberry beds of Samoeng and the floor of the dry forest; teak, rust-brown"""
    s = Sheet(3100); kw = dict(par=False, slope=.62, shade=.35, rib=.022, gl=.8)
    g = s.g; R_ = s.h.shape[0]; cr = sum(w_ * np.abs(fft_noise(3110 + i, f0, f1, .6)) for i, (f0, f1, w_) in enumerate(((3, 9, .0052), (8, 20, .0024), (20, 60, .0007)))).astype(np.float32); cb = blur(cr, max(2, R_ // 90))      # crumpled like paper: broad soft folds with sharp creases, not the even pleats of a fresh leaf
    for nm, c0, c1, b in (('tungA', '#8f7356', '#ba9c7a', .05), ('tungB', '#846f5a', '#b3a08a', -.07)):
        s.cell(nm); s.stem(curve2(.5, .998, 90, .14, 0, 3), .015, .012, '#6d5234'); s.leaf(.5, .93, 90, .915, .97, 'wide', *NH([(c0, c1)], [('#4a4136', '#6d6050')])[0], bend=b, vein=0., wav=.050, rag=.09, dry=.16, dc='#6f4e2e', hole=.26, tone=.98, **kw)
        x0, y0 = CELL[nm][1:3]; w = (slice(int(y0 * R_), int((y0 + .5) * R_)), slice(int(x0 * R_), int((x0 + .5) * R_))); on = np.clip(s.a[w], 0, 1); k = cr[w]; s.h[w] = (s.h[w] * .30 + k) * on; q = (k - cb[w])[..., None]; s.c[w] *= np.clip(1 - q * 60, .80, 1.12)      # the creases catch dust
        vc = NH('#c9ae88', '#7d6d57'); m = curve2(.5, .93, 90, .83, b * .9, 12)
        for j in range(7):                                                     # side ribs: seven pairs, never quite opposite, bent forward, forked near the rim
            for sg in (-1, 1):
                t = .05 + .118 * j + g.uniform(-.022, .022); p, an = at(m, t); l = (.40, .45, .45, .41, .35, .27, .17)[j] * g.uniform(.92, 1.04); c = curve2(p[0], p[1], an + sg * (66 - 4.5 * j + g.normal(0, 3)), l, -sg * g.uniform(.08, .20), 8); s.stem(c, .0056, .0018, vc, 0, .96)
                for u in (.52, .76): p2, a2 = at(c, u + g.uniform(-.07, .07)); s.stem(curve2(p2[0], p2[1], a2 + g.choice([-1, 1]) * g.uniform(24, 40), l * g.uniform(.20, .32), 0, 4), .0026, .0010, vc, 0, .88)
        s.stem(m, .0105, .0030, vc, .2, 1.)
        s.a[w] = np.minimum(s.a[w], on)                                        # a rib never runs on past the torn rim or across a hole
    for nm, c0, c1, b in (('teakD', '#7d5433', '#ac7c4c', -.08), ('teakE', '#6d4a30', '#97704a', .12)): s.cell(nm); s.stem(curve2(.5, .995, 90, .08, 0, 3), .014, .012, '#7a5f40'); s.leaf(.5, .93, 90, .90, .62, 'elliptic', *NH([(c0, c1)], [('#3f3122', '#5f4a33')])[0], bend=b, nv=11, vein=.38, wav=.028, dry=.6, dc='#4f3622', hole=.55, tone=1.0, **kw)
    return finish(s, 'dryleaf', NH(1.05, 1.), 1.)
# ------------------------------------------------------------------ mountain stream
sheet('veil', **{f'splash{k + 1}': (.75, k * .25, .25, .25, .5) for k in range(4)})
def ranked(q): n = np.empty(q.size, np.float32); n[np.argsort(q, axis=None)] = np.linspace(0, 1, q.size, dtype=np.float32); return n.reshape(q.shape)
@mk('veil', 1., .5, mask=True)
def veil():
    """loose threads and drops above the white body of the fall. u 0 to .5 = many fine long threads, .5 to .75 = a few, .75 to 1 = four bursts of fine drops; runs on along v"""
    U, W = uv(); a = fft_noise(3401, 22, 420, .7, (1, 15)); b = fft_noise(3402, 3, 30, 1.1, (1, 6)); f = fft_noise(3404, 90, 420, .35, (1, 2)); x, y = (U - .75) * 4, (W * 4) % 1; r = np.hypot(x - .5, y - .5) * 2; an = np.arctan2(y - .5, x - .5); ray = .5 + .5 * np.sin(an * 9 + np.floor(W * 4) * 2.1 + 2.5 * np.sin(an * 4))
    e = np.where(U < .5, np.abs(U - .25) / .25, np.where(U < .75, np.abs(U - .625) / .125, 0)); q = sstep(.4, 1., e); n = ranked(a * .8 + b * .5 + f * (.25 + .5 * q)); n2 = ranked(f + a * .15); cov = np.where(U < .5, .46 * (1 - sstep(.30, 1., e)), .24 * (1 - sstep(.2, 1., e))); cov = np.where(U < .75, cov, .74 * np.clip(1 - r * (1.25 - .35 * ray), 0, 1) ** 1.1); n = np.where(U < .75, n, n2); k = cov - n
    c = mix(pick(N='#a9b9bf', H='#4f5852', S='#8fe0e0'), pick(N='#eff3f3', H='#9aa39d', S='#ffffff'), u01(k + .1, 0, .4)); return k * .003, c, np.full_like(k, .35), 0, np.clip(.4 + k * 3., 0, 1).astype(np.float32)
@mk('fallbody', 1., 1., mask=True)
def fallbody():
    """the white body of a mountain fall. u = once across the whole strand, v = down the flow (repeats): closed in the middle, fine long threads, dark slits only here and there; the
    outer quarter breaks up into threads, the drops beyond it are the sheet 'spray'; near white in the middle, blue-grey where it is thin"""
    U, W = uv(); e = np.abs(U * 2 - 1); a = fft_noise(3421, 16, 420, .8, (1, 16)); b = fft_noise(3422, 3, 36, 1.1, (1, 7)); f = fft_noise(3423, 110, 420, .35, (1, 2.3)); w = fft_noise(3424, 2, 9, 1.2, (1, 1.5)); q = sstep(.42, .95, e + .10 * w)
    n = ranked((a * .62 + b * .55) * (1 - q) + (a * .42 + b * .30 + f * .75) * q); cov = .97 * (1 - sstep(.50, 1.0, e + .09 * w) ** 1.15); k = cov - n; t = u01(k + a * .06 + b * .10, .02, .62)
    c = mix(pick(N='#8fa2ab', H='#424b47', S='#8fe0e0'), pick(N='#e6ecee', H='#8f9992', S='#ffffff'), t) * (1 + .07 * a + .05 * b)[..., None]; return b * .004 + a * .0018, c, np.full_like(k, .38), 0, np.clip(.4 + k * 2.6, 0, 1).astype(np.float32)
@mk('poolbed', 2., .35)
def poolbed():
    """clear shallow brown water: the stones of the bed are seen through it, the surface itself is smooth and only slightly moved"""
    f1, f2, i, *_ = voro(13, 13, 3411, .95, (fbm(3412, 3, 30) * .016, fbm(3413, 3, 30) * .016)); g1, g2, j, *_ = voro(46, 46, 3414, .95); r = RNG(3415); t = r.random(169)[i]; q = r.random(2116)[j]; big = sstep(.42, .60, t); n, w = fbm(3416, 2, 30, 1.2), fft_noise(3417, 5, 42, 1.3, (1, 1.7))
    s1 = (1 - sstep(.28, .52, f1)) * big; s2 = (1 - sstep(.25, .55, g1)); v = .34 + .20 * n + s2 * (.12 + .26 * q) * (1 - s1) + s1 * (.10 + .34 * (t - .4) - .16 * f1); c = ramp(v, pick(N=[(0, '#1c170f'), (.35, '#463a27'), (.65, '#75654a'), (1, '#a3937a')], H=[(0, '#070907'), (.5, '#1b201a'), (1, '#3a4038')], S=[(0, '#1b5f86'), (1, '#2fa7a8')])); c = c * (1 - .30 * sstep(.75, .98, f1 / np.maximum(f2, 1e-3)) * big)[..., None]
    return w * .012, c, np.full_like(n, pick(N=.05, H=.04, S=.08)), 0
# ------------------------------------------------------------------ tree fern
sheet('sprayfern', **{f'tfp{k + 1}': (k * .25, 0, .25, 1., .165) for k in range(4)})
@mk('sprayfern', 1., 1., mask=True)
def sprayfern():
    """one side leaf (60 cm) of a tree fern frond: twice divided, some thirty pairs of narrow leaflets, each cut to the rib into small blunt lobes; the sky shines through"""
    s = Sheet(3501); g = s.g; pal = NH([('#3f6228', '#6f9444'), ('#48702e', '#7fa34c'), ('#38582a', '#648a40')], [('#4a3f25', '#6e5632'), ('#3f3522', '#604a2e')]); rc = NH('#7a7440', '#33291c')
    for q, nm in enumerate(names('tfp')):
        s.cell(nm); H = s.H; ra = curve2(.5, H * .998, 90, H * .985, g.uniform(-.015, .015), 30); n = 31
        for i in range(n):
            t = .012 + .985 * i / (n - 1); wd = .47 * min(1, .62 + 3 * t) * (1 - t ** 2.1) ** .72 + .012; z = g.uniform(.72, 1.18)
            for sg in (-1, 1):
                if g.random() > NH(.985, .72): continue
                p, a = at(ra, min(t, .997)); l = wd * g.uniform(.90, 1.06); c = curve2(p[0], p[1], a + sg * (80 - 26 * t), l, sg * -.10, 8); s.stem(c, .0065, .0025, rc, .15); m = max(3, int(l / .040)); c0, c1 = pal[int(g.integers(len(pal)))]
                for k in range(m):
                    u = (k + .45) / m; e, b = at(c, min(u, .995)); r = .066 * (1.08 - u) ** .55 * min(1, .5 + wd * 1.6)
                    for s2 in (-1, 1): s.leaf(e[0], e[1], b + s2 * 66, r, r * .54, 'elliptic', vary(g, c0, .06), vary(g, c1, .06), nv=2, vein=0, tone=z * g.uniform(.9, 1.1), shade=.20, dry=NH(0, .6), dc=NH(None, '#5a4128'), gl=.55, rim=.04)
        s.stem(ra, .020, .005, rc)
    return finish(s, 'sprayfern', NH((1.06, 1.08, 1.0), 1.), .8, .9)
@mk('barkkhasi', 1.4, 1.)
def barkkhasi():
    """old khasi pine, axis along u: thick plates like long shields, two to three times as long as wide, that run into each other; narrow dark cracks between them that are deep where three plates meet, every plate built of thin layers
    that end in steps, so that the rim is darker red-brown than the grey middle; a calm grey-brown from ten metres, never pale. The model tints the upper stem orange-brown"""
    a, b = fbm(2801, 3, 60, 1.2), fbm(2802, 3, 60, 1.2); a2, b2 = fbm(2811, 14, 200, .9), fbm(2812, 14, 200, .9); f, m, lo = fbm(2807, 60, 900, .6), fbm(2808, 6, 120, 1.1), fbm(2809, 2, 9, 1.3); fib = fbm(2810, 14, 600, .8, (5, 1)); nx, ny = 5, 13
    f1, f2, i, *_ = voro(nx, ny, 2803, .95, (a * .060 + a2 * .010, b * .020 + b2 * .006)); g = RNG(2804).random((nx * ny, 3))[i]; q1, q2, j, *_ = voro(12, 30, 2805, .95, (a * .034 + a2 * .008, b * .014 + b2 * .005)); r = RNG(2806).random((360, 2))[j]; t1, t2, k, *_ = voro(30, 64, 2813, .95, (a2 * .012, b2 * .007)); w = RNG(2814).random(30 * 64)[k]
    d = f2 - f1 + a2 * .05; brk = sstep(-.75, .05, fbm(2815, 5, 40, 1., (2, 1))); cr = (1 - sstep(.012, .11, d)) * (.45 + .55 * brk); e = sstep(.03, .34, d); st = np.floor(np.clip(d * 2.2 + r[..., 0] * .9 + .18 * m, 0, 2.99)) / 2; c2 = (1 - sstep(.0, .10, q2 - q1 + f * .04)) * sstep(.02, .20, d) * .7; c3 = (1 - sstep(.0, .14, t2 - t1)) * .35
    h = e * .011 + st * .0050 + g[..., 0] * .0030 * e - cr * .006 - c2 * .0016 - c3 * .0006 + w * .0009 + fib * .0008 + m * .0014 + f * .0005; cav = h - blur(h, .006); cav = np.clip(cav / (cav.std() * 2.4), -1, 1)
    v = .50 + .15 * (st - .5) + .13 * (g[..., 1] - .5) * e + .11 * (r[..., 1] - .5) + .07 * (w - .5) + .07 * m + .08 * fib + .14 * cav + .08 * lo; c = ramp(v, pick(N=[(0, '#3a2d25'), (.28, '#5f4e42'), (.50, '#7b6c5f'), (.72, '#93877b'), (1, '#aaa096')], H=[(0, '#14110f'), (.3, '#332c26'), (.6, '#50483e'), (1, '#746b5f')], S=[(0, '#7d6d8a'), (1, '#e0c8c0')]))
    c = mix(c, c * np.array(pick(N=(.94, .80, .69), H=(1.0, .90, .82), S=(1, 1, 1)), np.float32), (1 - e) * .65); li = sstep(.22, .60, fbm(2816, 5, 110, 1.1) + .12 * cav) * e; c = mix(c, pick(N='#8f9285', H='#5d6352', S='#e0c8c0'), li * .30); c = c * (1 - np.clip(cr * .72 + c2 * .34 + c3 * .12, 0, .80))[..., None] * (1 + f * .07)[..., None]; return h, np.clip(c, 0, 1), np.clip(.93 + f * .04, 0, 1), 0
# ------------------------------------------------------------------ water hyacinth
sheet('hyacleaf', **fam('hyF', .062, 0, 0, 2, 1), **fam('loP', .12, 0, 1, 2, 1), hyL1=Q(1, 0, .13), hyL2=Q(0, 1, .13), margL=Q(1, 1, .16))
@mk('hyacleaf', 1., 1., mask=True)
def hyacleaf():
    """water hyacinth, photograph from Da Lat: six broad pink-lilac petals with darker veins, the upper one with a violet patch and a yellow eye; round leathery leaves, deep green and shiny,
    fine veins run in arcs along the blade"""
    s = Sheet(3100); g = s.g; pc = NH([('#d6a6ea', '#f0d8fb'), ('#cf9ce6', '#eacdf8')], [('#4c3a44', '#7a6468'), ('#554248', '#857070')])
    for i, nm in enumerate(names('hyF')):
        s.cell(nm); r0 = 90 + (0, 14)[i]
        for k, d in enumerate((180, 60, -60, 122, -122, 0)):                     # the upper petal lies on top
            c0, c1 = pc[k % 2]; a = r0 + d + g.normal(0, 4); s.leaf(.5, .54, a, .45 * g.uniform(.92, 1.02), (NH(.42, .34) if k < 5 else NH(.45, .37)), 'obov', c0, c1, bend=g.normal(0, .05), nv=5, par=True, vein=.16, vc=NH('#ac6cd0', '#33262c'), tone=.86 + .05 * k, shade=.28, gl=.6, rib=.02, wav=.03, rag=NH(0, .25), rim=.05)
        r = math.radians(r0); q = lambda t: (.5 + math.cos(r) * t, .54 - math.sin(r) * t); s.leaf(*q(.05), r0, .33, .22, 'obov', NH('#5b2f9e', '#2c2028'), NH('#7a4cc0', '#3a2c34'), nv=7, par=True, vein=.3, vc=NH('#a06cd0', '#4a3a40'), shade=0, gl=.6, rim=0); s.leaf(*q(.15), r0, .13, .085, 'ovate', NH('#e0a412', '#6b5630'), NH('#f6c830', '#86703e'), vein=0, shade=0, gl=.6, rim=0)
        for k in range(5): a = math.radians(r0 + 180 + g.uniform(-60, 60)); s.stem([(.5, .54), (.5 + .10 * math.cos(a), .54 - .10 * math.sin(a))], .006, .009, NH('#efe0f2', '#6a5a5a'), shade=.1)
    for i, nm in enumerate(names('hyL')):
        s.cell(nm); s.leaf(.5, .985, 90, .95, .98, 'wide', NH(('#2f5c24', '#4a7a2a')[i], '#4a3f22'), NH(('#4f8434', '#86a83c')[i], '#77643a'), nv=11, par=True, vein=.10, slope=.1, fold=.05, dry=NH((0, .16)[i], .5), dc=NH('#a08a3c', '#5a472a'), hole=NH((0, .30)[i], .35), gl=.34, rib=.012, rim=.12)
    s.cell('margL'); q = curve2(.5, .985, 90, .62, .04, 10); s.stem(q, .012, .005, NH('#5d7a48', '#5a4a30'), .2)       # leaf of the African marigold: seven to nine toothed lance leaflets, dark blue-green
    for k in range(9):
        p, a = at(q, .999 if k == 8 else .24 + .19 * (k // 2)); sg = 0 if k == 8 else (1 if k % 2 else -1); l = (.36 if k == 8 else (.30, .38, .40, .36)[k // 2]) * g.uniform(.92, 1.06); c = (('#274a30', '#4c7450'), ('#2e5236', '#587f58'))[k % 2]; s.leaf(p[0], p[1], a + sg * g.uniform(44, 60), l, l * .30, 'lance', NH(c[0], '#4a3f26'), NH(c[1], '#75643e'), bend=-.10 * sg, nv=7, vein=.26, wav=.16, tone=.92 + .02 * k, shade=.3, dry=NH(0, .6), dc=NH('#8d7a40', '#5a472a'), gl=.6, rim=.08)
    for i, nm in enumerate(names('loP')):                                      # petal of the sacred lotus: pale at the foot, rose pink towards the pointed tip, fine veins along
        s.cell(nm); s.leaf(.5, .985, 90, .95, (.66, .56)[i], 'elliptic', NH('#fbc6de', '#6a5548'), NH(('#f08fbb', '#ec85b4')[i], '#8a6a58'), nv=9, par=True, vein=.12, vc=NH('#d4568f', '#3f3028'), slope=.1, fold=.04, dry=NH(0, .55), dc=NH('#a88a48', '#5a4632'), gl=.55, rib=.01, rim=.06)
    a = np.clip(s.a, 0, 1); from .t_nature import bleed
    return s.h, bleed(np.clip(s.c, 0, 1), a), s.r, 0, a
sheet('riceears', **{f'ear_{i + 1}': (i * .25, 0, .25, 1., .046) for i in range(4)})
@mk('riceears', 1., 1., mask=True)
def riceears():
    """panicles of ripe paddy, 26 cm long and 4 cm wide, foot below: 9 to 12 thin branches pressed to the stalk, 90 to 150 grains of 8 x 3 mm in two rows, each on its own; straw gold, not orange, some still greenish,
    the loose end nods; 1 and 2 ripe, 3 paler and thinner, 4 still half green"""
    s = Sheet(3300); g = s.g
    for i, nm in enumerate(names('ear_')):
        s.cell(nm); sk = NH(('#cdbb7c', '#d2c088', '#d8c994', '#b4b468')[i], '#6d5c3c'); ra = np.asarray(curve2(.5, 3.985, 90 + (1, -1.5, 2, -1)[i], 3.70, (.03, -.04, .05, .02)[i], 18)); s.stem(ra, .030, .010, sk); J = []; nb = (12, 11, 9, 11)[i]
        for k in range(nb):
            t = .03 + .80 * (k + .4 * g.random()) / nb; p, a = at(ra, t); sg = 1 if k % 2 else -1; l = 3.7 * (.30 - .12 * t) * g.uniform(.8, 1.15); q = curve2(p[0], p[1], a + sg * g.uniform(9, 17), l, -sg * g.uniform(.10, .30), 8); s.stem(q, .014, .007, sk); n = int(l / .105)
            for j in range(n): e, b = at(q, .16 + .83 * j / max(n - 1, 1)); J.append((e, b + (1 if j % 2 else -1) * g.uniform(10, 24)))
        for j in range(12): e, b = at(ra, .80 + .195 * j / 11); J.append((e, b + (1 if j % 2 else -1) * g.uniform(8, 20)))
        g.shuffle(J); J = [q for q in J if g.random() < NH((1, .95, .78, .95)[i], .62)]; pal = NH([[('#c9ae6c', '#eedcaa'), ('#d3b978', '#f3e4b8'), ('#bda262', '#e4cf98')], [('#cdb474', '#f0e0b0'), ('#c2a868', '#e8d5a2')], [('#d6c48e', '#f5ebc8'), ('#ccb67e', '#eee0b6')], [('#a9a760', '#d8d49a'), ('#c4b06c', '#ead9a4'), ('#9aa055', '#c9cc8c')]][i], [('#5b4930', '#8c7350'), ('#4a3a26', '#74603f'), ('#6a583a', '#98815c')])
        for k, (e, b) in enumerate(J): c0, c1 = pal[int(g.random() * len(pal))]; s.leaf(e[0], e[1], b, .205 * g.uniform(.85, 1.1), .078 * g.uniform(.85, 1.1), 'elliptic', vary(g, c0, .05, .02), vary(g, c1, .05, .02), nv=2, par=True, vein=.16, fold=.10, tone=.80 + .26 * k / len(J), gl=.70)
    return finish(s, 'riceears', 1., .9)
sheet('strawtuft', **{f'stub{i + 1}': (i * .25, 0, .25, .25, .27) for i in range(4)}, **{f'wisp{i + 1}': (i * .125, .25, .125, .5, .46) for i in range(6)}, stalkA=(.75, .25, .0625, .5, .3), stalkB=(.8125, .25, .0625, .5, .3), stalkG=(.875, .25, .0625, .5, .3), stalkD=(.9375, .25, .0625, .5, .3), **{f'strawmat{i + 1}': (i * .25, .75, .25, .25, .50) for i in range(2)}, **{f'strawfan{i + 1}': (.5 + i * .25, .75, .25, .25, .34) for i in range(2)})
@mk('strawtuft', 1., 1., mask=True)
def strawtuft():
    """rice straw after the harvest, photographs of stubble (Asuka, Hoa Binh) and of straw stacks round a pole: hollow stalks of 3 to 4 mm, pale yellow, grey where the rain has been. stub = one clump cut off by hand, 27 cm square: 30 to 40 thin
    stems of very different height, pale at the cut, dry sheaths hang from them; wisp = a combed handful 46 cm long, foot below, ragged end; strawmat = loose straw on the ground, half a metre; strawfan = straws that stick out of
    an edge; stalkA..D = one stalk to be used along a strip: pale, middle, still green, grey"""
    s = Sheet(4400); g = s.g; pal = NH(['#efd8a0', '#e2c486', '#f6e7c0', '#d6b272', '#ead094', '#c8a566'], ['#b3a285', '#9c8b6e', '#c4b496', '#8a7a5f', '#a9977a', '#918066']); old = NH(['#c0a26c', '#b09160', '#a08354'], ['#7d6f56', '#6e604a', '#61543f']); cut = NH('#f6efcf', '#b5ab8e'); pk = lambda q: q[int(g.random() * len(q))]
    def stalk(q, a, b, c, shade=.45, tone=1.): s.stem(q, a, b, c, shade, tone); s.stem(q, a, b, c, 0, tone)      # the second pass covers the dark joints of the first
    for i, nm in enumerate(names('stub')):
        s.cell(nm); M = .27; n = (38, 32, 42, 30)[i]; J = []
        for k in range(n):
            x = .5 + float(np.clip(g.normal(0, .105), -.20, .20)); a = 90 - (x - .5) * 62 + g.normal(0, 5.5); J.append((x, a, (.86 - 1.1 * abs(x - .5)) * g.uniform(.46, 1.0) if g.random() > .16 else g.uniform(.14, .34)))
        J.sort(key=lambda q: -q[2] + g.random() * .5)
        for k, (x, a, h) in enumerate(J):
            u = k / n; t = .58 + .50 * u; q = curve2(x, .995 - .02 * u, a, h, g.uniform(-.03, .03), 7); c = pk(old if g.random() < .34 * (1 - u) else pal); r = g.uniform(.0060, .0084); stalk(q, r, r * .92, c, .45, t); e = np.array(q[-1]); d = np.array(q[-1]) - np.array(q[-2]); d = d / np.linalg.norm(d); s.stem([e - d * .012, e], r * .95, r * .95, cut, 0, t * 1.02)
            if g.random() < NH(.40, .55): p = q[int(g.integers(2, 6))]; b = a + g.choice([-1, 1]) * g.uniform(24, 150); s.leaf(p[0], p[1], b, g.uniform(.12, .34), .017, 'linear', pk(pal), pk(pal), bend=g.uniform(-.5, .5), nv=2, par=True, vein=.12, fold=.1, tone=t * g.uniform(.8, 1.05), gl=.7)       # sheath that has come off
    for i, nm in enumerate(names('wisp')):
        s.cell(nm); M = .115; n = 74; J = [(g.random(), k) for k in range(n)]; J.sort()
        for z, k in J:
            x = g.uniform(.10, .90); L = g.uniform(1.9, 3.75) * (1 - .30 * abs(x - .5) * 2); y = 3.99 - (0 if g.random() < .6 else g.uniform(0, .9)); L = min(L, y - .06); a = 90 + (.5 - x) * g.uniform(-6, 16) + g.normal(0, 3.6) + (g.choice([-1, 1]) * g.uniform(8, 20) if g.random() < .16 else 0); q = np.asarray(curve2(x, y, a, L, g.uniform(-.09, .09), 9)); q[:, 0] = np.clip(q[:, 0], .03, .97); c = pk(old if g.random() < .30 * (1 - z) else pal); r = g.uniform(.013, .019)
            if g.random() < .28: s.leaf(x, y, a, L * .9, .075, 'linear', c, pk(pal), bend=g.uniform(-.06, .06), nv=2, par=True, vein=.12, fold=.1, tone=.50 + .58 * z, gl=.7)
            else: stalk(q, r, r * .8, c, .45, .56 + .50 * z)
    for nm, c, d in (('stalkA', pal[2], pal[1]), ('stalkB', pal[1], pal[3]), ('stalkG', NH('#d3c684', '#8a8062'), NH('#b0a860', '#6d6448')), ('stalkD', NH('#cbb486', '#7d6f56'), NH('#a88f60', '#5c503c'))):
        s.cell(nm)
        s.stem([(.5, 9.0), (.5, -1.0)], .62, .62, c, 0, 1.)
        for y in (2.6, 6.3): s.stem([(-.1, y), (1.1, y)], .035, .035, d, 0, .9)
        for j in range(60): x = g.uniform(.04, .96); y = g.uniform(.5, 9.5); s.stem([(x, y), (x + g.normal(0, .02), y - g.uniform(.8, 3.4))], .022, .010, (c, d)[j % 2], 0, g.uniform(.84, 1.10))
    for i, nm in enumerate(names('strawmat')):
        s.cell(nm); n = 118; a0 = (24, 70)[i]
        for z in np.linspace(0, 1, n):
            r_ = .40 * math.sqrt(g.random()); b = g.uniform(0, 6.28); L = g.uniform(.16, .46) * (1.1 - r_); a = a0 + g.normal(0, 34); x, y = .5 + r_ * math.cos(b), .5 + r_ * math.sin(b); x -= math.cos(math.radians(a)) * L / 2; y += math.sin(math.radians(a)) * L / 2; q = np.asarray(curve2(x, y, a, L, g.uniform(-.10, .10), 6)); q = np.clip(q, .012, .988); stalk(q, g.uniform(.0031, .0046), .0030, pk(old if g.random() < .35 * (1 - z) else pal), .4, .62 + .42 * z)
    for i, nm in enumerate(names('strawfan')):
        s.cell(nm); n = 44
        for z in np.linspace(0, 1, n): x = .5 + g.normal(0, .12); a = 90 - (x - .5) * 90 + g.normal(0, 16); L = g.uniform(.30, .92) * (1 - .5 * abs(a - 90) / 90); q = np.clip(np.asarray(curve2(np.clip(x, .15, .85), .995, a, L, g.uniform(-.16, .16), 8)), .012, .996); stalk(q, g.uniform(.0046, .0064), .0040, pk(old if g.random() < .35 * (1 - z) else pal), .4, .62 + .42 * z)
    s.r = np.maximum(s.r, .74); return finish(s, 'strawtuft', NH((1.05, 1.0, .95), 1.), .94)
sheet('plumekha', **{f'kha{i + 1}': (i * .25, 0, .25, 1., .036) for i in range(4)})
@mk('plumekha', 1., 1., mask=True)
def plumekha():
    """plumes of cogon grass, photographs kha1 (closed and opened side by side) and kha2 (close): a pale stalk set with straw-coloured spikelets, each with a tuft of silky hairs 10 to 15 mm long;
    cream, not white, brown stigmas between the hairs, the rim frayed so that the background shows through. 1 and 2 still closed, 3 opened, 4 combed by the wind and partly shed"""
    s = Sheet(3300); g = s.g; R = s.R; lo, mi, hi = (np.array(rgb(NH(a, b))) for a, b in (('#a08c5e', '#5f5642'), ('#c2ae78', '#857b66'), ('#dccb9c', '#a39a84')))
    hair = lambda b, r0, r1, c, t0=.45: hairline(s, b, r0, r1, lo + (c - lo) * .35, c, .62, 1., t0)
    for i, nm in enumerate(names('kha')):
        s.cell(nm); op = (0, .16, .60, .80)[i]; ax = np.asarray(curve2(.5, 3.985, 90 + (1, -1.5, 1, 2)[i], 3.58, (.02, -.03, .03, .05)[i], 16)); s.stem(ax, .026, .010, NH('#a89a60', '#5f5038'), 0); N = int((150, 150, 150, 120)[i] * NH(1, .55)); J = []
        body = lambda t: float(np.interp(t, [0, .05, .16, .35, .75, .93, 1], [.35, .62, .90, 1, .94, .70, .42]))
        for k in range(N): t = .025 + .96 * (k + g.random()) / N; q, a = at(ax, t); J.append((q, a, t, 1 if k % 2 else -1, g.random()))
        for lay in range(3):                                                     # deep hairs close to the stalk, then the silk, then the lit tufts on top
            g.shuffle(J)
            for q, a, t, sd, r in J:
                if g.random() < NH((.10, .12, .24, .42)[i], .45) * (1 if lay else .6): continue
                m = (7, 7, 4)[lay]; off = a + sd * ((3, 5, 2)[lay] + (9 + 38 * op) * r * (.6, 1, .8)[lay]) + (0, 0, 0, 10)[i] * t; x0 = g.normal(0, (.05, .035, .06)[lay])
                for h in range(m):
                    l = body(t) * g.uniform(.20, .40) * (1 + .22 * op) * (1.1, 1, .8)[lay]; b = np.asarray(curve2(q[0] + x0 * body(t) + g.normal(0, .012), q[1] + g.normal(0, .03), off + g.normal(0, 4 + 13 * op), l, g.normal(sd * .12, .16 + .38 * op), 7)); f = np.clip((.10, .55, .85)[lay] + g.normal(0, .2), 0, 1); hair(b, (.0085, .0062, .0052)[lay], .0036, mi * (.80 + .20 * f) + (hi - mi) * f)
                if lay == 1 and r < .30: s.stem(curve2(q[0] + x0, q[1], off, .115 * body(t), 0., 4), .0115, .005, NH(('#c0a468', '#b08a52')[int(r * 100) % 2], '#7a6444'), 0)
                if lay == 2 and r > .86: s.stem(curve2(q[0] + x0, q[1], off + g.normal(0, 14), .12 * body(t), g.normal(0, .7), 6)[2:], .0060, .0040, NH('#7e4a2a', '#43301f'), 0)
        for k in range(int((5, 8, 22, 34)[i] * NH(1, .7))):                      # single hairs that have come loose
            q, a = at(ax, g.uniform(.08, .99)); sd = g.choice([-1, 1]); hair(np.asarray(curve2(q[0], q[1], a + sd * g.uniform(14, 30 + 38 * op), g.uniform(.30, .48), sd * g.uniform(-.3, .7), 9)), .0046, .0034, hi)
    a = np.clip(s.a, 0, 1); from .t_nature import bleed
    return s.h, bleed(np.clip(s.c, 0, 1), a), s.r, 0, a
# ------------------------------------------------------------------ verbena heads and marigold petals, pale and bright as in the photographs
sheet('bloomnat', vbn1=Q(0, 0, .072), vbn2=Q(1, 0, .072), mgr1=Q(0, 1, .03), mgr2=Q(1, 1, .03))
@mk('bloomnat', 1., 1., mask=True)
def bloomnat():
    """1 head of Verbena bonariensis from the side, photograph verb1: a flat dome of sixteen lavender flowers with a dark eye and five petals, dark calyxes and air between them, ragged rim; 2 the same from above, eighteen flowers;
    3 and 4 a tuft of four ruffled petals from the pompon of an African marigold, photograph marig1: broad, frilled at the rim, deep orange at the foot, golden at the tip"""
    from .t_nature import blossom, bleed
    s = Sheet(3400); g = s.g; gr = NH('#6f8a50', '#5a4a30'); lv = NH([('#b48ad8', '#d9bcf0'), ('#a97dd0', '#cfaeea'), ('#bd92d6', '#e0c4ee')], [('#4c3e54', '#7a6a80'), ('#5a4a50', '#857478')]); dk = NH(('#6a489c', '#7d5bb0'), ('#2a2230', '#3c3044'))
    def head(P, sq0):
        for x, y in P:                                                           # dark calyxes, short and pointed, stand between the flowers and make the rim ragged
            for _ in range(3): s.leaf(x + g.normal(0, .035), y + g.normal(0, .030), 90 - (x - .5) * 150 + g.normal(0, 26), g.uniform(.09, .15), .040, 'lance', *dk, nv=2, vein=0, tone=g.uniform(.8, 1.05), shade=.2)
        for k, (x, y) in enumerate(P): c0, c1 = lv[int(g.random() * len(lv))]; blossom(s, x, y, .098 * g.uniform(.84, 1.10), 5, c0, c1, 'petal', .80, g.uniform(0, 72), sq=g.uniform(sq0, 1), tone=.80 + .24 * k / len(P), vein=.05, eye=(dk[0],) * 2, eyer=.16)
    s.cell('vbn1'); s.stem([(.5, .995), (.5, .62)], .014, .012, gr); [s.stem(curve2(.5, .74, a, .26, 0, 3), .010, .008, gr) for a in (28, 58, 90, 122, 152)]        # flat dome: rows of 5, 6 and 5 single flowers
    P = [(.5 + (k - (m - 1) / 2) * d + g.normal(0, .014), y + .9 * ((k - (m - 1) / 2) * d) ** 2 + g.normal(0, .014)) for m, d, y in ((5, .135, .34), (6, .148, .45), (5, .150, .56)) for k in range(m)]; head(P, .55)
    s.cell('vbn2'); n = NH(18, 14); u = .36 * np.sqrt((np.arange(n) + .5) / n); b = np.arange(n) * 2.39996; o = np.argsort(-u); head([(.5 + u[k] * math.cos(b[k]) + g.normal(0, .015), .5 + u[k] * math.sin(b[k]) + g.normal(0, .015)) for k in o], .8)
    for i, nm in enumerate(names('mgr')):
        s.cell(nm); C_ = NH([('#ee7408', '#ffb52c'), ('#f07f0c', '#ffc040')], [('#3f2a14', '#6e4c22'), ('#4a3218', '#7a5628')])
        for k, (dx, a, l) in enumerate(((-.13, 118, .80), (.14, 63, .78), (-.05, 99, .92), (.06, 82, .86))): c0, c1 = C_[(k + i) % 2]; s.leaf(.5 + dx * .5, .985, a + g.normal(0, 4), l * g.uniform(.94, 1.04), .50, 'obov', c0, c1, bend=g.normal(0, .10), nv=6, par=True, vein=.16, fold=.10, nz=.12, wav=.13, rag=.16, tone=.80 + .08 * k, shade=.42, gl=.6, rim=.05, dry=NH(0, .5), dc=NH('#a06a20', '#4a3520'))
    a = np.clip(s.a, 0, 1); s.r = np.maximum(s.r, .74); return s.h, bleed(np.clip(s.c, 0, 1), a), s.r, 0, a
# ------------------------------------------------------------------ climbers that take over a tree nobody cuts
sheet('sprayclimb', **{f'cliC{i + 1}': (i * .1875, 0, .1875, .75, .62) for i in range(4)}, **{f'cliS{i + 1}': (i * .25, .75, .25, .25, .58) for i in range(4)}, **{f'cliB{i + 1}': (.75, i * .25, .25, .25, 1.15) for i in range(3)})
def shingle(s, J, M, pal, tone=(.50, 1.22), lobed=0, **k):
    """hanging heart-shaped leaves (x, y, angle, length in m), the deep ones first and dark. No lobed ones: from ten metres they read as ivy from a northern garden"""
    g = s.g; N = len(J)
    for i, (x, y, a, L) in enumerate(J):
        z = i / max(N - 1, 1); fw = g.uniform(.62, 1.); fl = g.uniform(.78, 1.); c0, c1 = pal[int(g.random() ** 1.5 * len(pal))]; tn = (tone[0] + (tone[1] - tone[0]) * z ** .8) * g.uniform(.88, 1.12); l = L / M * fl; r = math.radians(a)
        if not (.012 < x < .988 and .004 < y < s.H * .99) or NH(0, 1) and vnoise(np.array([[x * 3.1, y * 3.1, N * .01]]), 1., 5, 2)[0] + g.normal(0, .16) > .16: continue          # H: whole patches have dropped their leaves, the stems stay
        c0, c1 = vary(g, c0, .08), vary(g, c1, .08)
        if g.random() < lobed: [s.leaf(x, y, a + sg * 52, l * .74, l * .40 * fw, 'ovate', c0, c1, nv=4, vein=.22, tone=tn * .95, shade=.40, gl=.48, **k) for sg in (-1, 1)]; s.leaf(x, y, a, l * 1.08, l * .50 * fw, 'ovate', c0, c1, nv=5, vein=.26, tone=tn, shade=.30, gl=.48, **k)
        else: s.leaf(x, y, a, l, l * .86 * fw, 'heart', c0, c1, bend=g.uniform(-.10, .10), nv=6, slope=.7, vein=.28, fold=g.uniform(-.14, .14), tone=tn, shade=.42, gl=.46, **k)
def shoots(s, M, n, step, size, pal, sk, seed, big=.2, tone=(.50, 1.22), **k):
    """what the pothos and the wild pepper look like on a trunk or a wall: n stems climb side by side, each to its own height, with hearts of very different size left and right that hang over from
    short stalks; the outline follows the stems, nothing is cut by the border of the cell"""
    g = s.g; J = []; o = g.permutation(n); hs = np.linspace(.42, .97, n)[o]
    for i in range(n):
        m = 14; h = hs[i] * g.uniform(.92, 1.02); x = np.clip(.10 + .80 * (i + .5) / n + g.normal(0, .02) + np.convolve(np.cumsum(g.normal(0, .020, m + 2)), np.ones(3) / 3, 'valid') + (.5 - (i + .5) / n) * -.10 * np.linspace(0, 1, m), .06, .94); c = np.stack([x, np.linspace(.992, 1 - h, m)], 1); s.stem(c, .0048 / M, .0022 / M, sk, .3); b = max(3, int(h * M / step))
        for j in range(b):
            t = (j + .6 * g.random()) / b; p, _ = at(c, min(t, .995)); sd = 1 if (i + j) % 2 else -1; L = g.uniform(*size) * (g.uniform(1.4, 1.9) if g.random() < big else 1) * (1.12 - .40 * t); e = (p[0] + sd * g.uniform(.25, .75) * L / M * .5, p[1] - g.uniform(-.1, .4) * L / M * .5); s.stem([p, e], .0022 / M, .0018 / M, sk, .15); J.append((e[0], e[1], -90 + sd * g.uniform(0, 58), L))
        J.append((c[-1][0], c[-1][1], -90 + g.uniform(-40, 40), size[0] * .7))
    q = []
    for x, y, a, L in J:                                                       # a leaf that would touch the border is made smaller, or turned
        r = math.radians(a)
        for f in (1., .85, .7, .55):
            l = L * f / M; u, v = x + math.cos(r) * l, y - math.sin(r) * l; w = l * .45
            if .008 < min(x, u) - w * abs(math.sin(r)) and max(x, u) + w * abs(math.sin(r)) < .992 and .008 < min(y, v) - w * abs(math.cos(r)) - l * .1 and max(y, v) + w * abs(math.cos(r)) < .990: q.append((x, y, a, L * f)); break
    shingle(s, [q[i] for i in g.permutation(len(q))], M, pal, tone, **k)
@mk('sprayclimb', 1., 1., mask=True)
def sprayclimb():
    """creepers of the valley (Mikania, morning glory, wild gourd; photographs of trees under a creeper from Commons): cliC = curtain 62 cm wide and 2.5 m long that hangs from a bough, closed at the top, below it parts into
    single swinging shoots; cliS = close scales of leaves for the sleeve round a trunk; cliB = the same for far away"""
    s = Sheet(3700); g = s.g; pal = NH([('#3f6a2c', '#78a044'), ('#4a7634', '#88ae50'), ('#375f28', '#688f3c'), ('#5c8438', '#9cbc5c')], [('#2a331f', '#4a5434'), ('#333a25', '#585c3b'), ('#252c1d', '#414a2e'), ('#41402a', '#66603f'), ('#43331f', '#6b5233'), ('#33271a', '#584330')]); sk = NH('#7c8246', '#4a4032'); dry = dict(dry=NH(0, .34), dc=NH('#8d6a35', '#3f2f1e'), hole=NH(.05, .30), rag=NH(0, .10))
    for q, nm in enumerate(names('cliC')):
        s.cell(nm); M = .62; H = s.H; X = np.linspace(.09, .91, 8) + g.normal(0, .03, 8); Lk = np.array([(.62, .93, .48, .80, .99, .55, .86, .40), (.45, .70, .96, .60, .82, .98, .50, .72), (.88, .52, .74, .98, .56, .66, .92, .47), (.50, .84, .60, .42, .90, .70, .97, .62)][q]) * H * .985; J = []
        for x0, l in zip(X, Lk):
            n = 26; y = np.linspace(-.02, l, n); x = x0 + np.cumsum(g.normal(0, .012, n)) + .05 * np.sin(y * 1.7 + g.uniform(0, 6)); x = np.clip(x, .05, .95); c = np.stack([x, y], 1); s.stem(c, .0075, .0042, sk, .25); k = int(l * M / .050)
            for i in range(k):
                t = (i + .6 * g.random()) / k; p, _ = at(c, min(t, .998)); sd = 1 if i % 2 else -1; e = (p[0] + sd * g.uniform(.03, .085), p[1] + g.uniform(-.01, .05)); s.stem([p, e], .0040, .0034, sk, .15); J.append((e[0], e[1], -90 + sd * g.uniform(0, 42), g.uniform(.074, .118) * (1.08 - .52 * t ** 1.6)))
            for i in range(2): J.append((c[-1][0], c[-1][1], -90 + (-1) ** i * 24, .042))
        for i in range(34): J.append((g.uniform(.06, .94), H * .30 * g.random() ** 1.3, -90 + g.uniform(-46, 46), g.uniform(.08, .12)))
        J = [(min(max(x, .5 * L / M), 1 - .5 * L / M), y, a, L) for x, y, a, L in J]; shingle(s, [J[i] for i in g.permutation(len(J))], M, pal, **dry)
    for q, nm in enumerate(names('cliS')): s.cell(nm); shoots(s, .58, NH(6, 5), NH(.032, .040), (.066, .118), pal, sk, q, big=.20, **dry)
    for q, nm in enumerate(names('cliB')): s.cell(nm); shoots(s, 1.15, NH(11, 10), NH(.038, .036), (.095, .155), pal, sk, q + 5, big=.10, tone=(.42, 1.30), **dry)
    return finish(s, 'sprayclimb', NH(1.06, 1.), .82, .85)
# ------------------------------------------------------------------ thong kwao, the flower of the province
sheet('spraybutea', **fam('buF', .36, 0, 0, 4, 1), **fam('buD', .075, 0, 1, 2, 1), **fam('buL', .46, 2, 1, 2, 1), **fam('buC', .90, 0, 2, 4, 2))
def sickle(s, x, y, a, L, W, turn, c0, c1, tone=1., peak=.42, gl=.7):
    """one petal that curves like a sickle by `turn` degrees: pointed at both ends, broadest at the share `peak`, light along the outer edge"""
    n = 11; b = np.radians(a + turn * np.linspace(0, 1, n) ** 1.2); q = np.stack([x + np.r_[0, np.cumsum(np.cos(b[:-1]))] * L / (n - 1), y - np.r_[0, np.cumsum(np.sin(b[:-1]))] * L / (n - 1)], 1); w = s._win(q[:, 0], q[:, 1], W * .6 + .008)
    if w is None: return
    w, X, Y = w; E = np.full(X.shape, 9., np.float32); F_ = np.zeros(X.shape, np.float32); D_ = np.zeros(X.shape, np.float32)
    for j in range(n - 1): p, d = q[j], q[j + 1] - q[j]; u = np.clip(((X - p[0]) * d[0] + (Y - p[1]) * d[1]) / (float(d @ d) + 1e-12), 0, 1); e = np.hypot(X - p[0] - u * d[0], Y - p[1] - u * d[1]); k = e < E; E = np.where(k, e, E); F_ = np.where(k, (j + u) / (n - 1), F_); D_ = np.where(k, np.sign((X - p[0]) * d[1] - (Y - p[1]) * d[0]) * e, D_)
    r = W / 2 * np.interp(F_, [0, .10, peak, .80, 1], [.40, .72, 1, .62, .04]); px = s.R * s.k; A = np.clip((r - E) * px + .5, 0, 1); v = np.clip(D_ / np.maximum(r, 1e-4), -1, 1) * np.sign(turn + 1e-6)
    s.c[w] *= (1 - .34 * np.clip(1.5 - E / (r + .006), 0, 1) * (1 - A))[..., None]; c = rgb(c0) + (rgb(c1) - rgb(c0)) * (np.clip(F_ * .75 + .30 * v + .10, 0, 1) ** NH(1.9, 1.))[..., None]; c = c * (tone * (.96 + .12 * v + s.n1[w] * .05 + .05 * np.sin(v * 9)))[..., None]; s.put(w, A, np.clip(c, 0, 1), np.clip(1 - v * v, 0, 1) * W * s.k * .10, gl)
def claw(s, x, y, a, L, pal, sd, tone=1., cup=True):
    """one flower of Butea monosperma, 6 to 7 cm, from the side: cup of dark brown velvet, the keel a narrow beak that curls up through a quarter of a circle to a sharp tip, the standard bent back the other way, slim wings between"""
    g = s.g; c0, c1 = pal[int(g.random() * len(pal))]; v = lambda c, k: np.clip(rgb(vary(g, c, .06, .03)) * k, 0, 1); r = math.radians(a)
    sickle(s, x, y, a - sd * g.uniform(34, 52), L * .80, L * NH(.36, .24), -sd * g.uniform(66, 104), v(c0, .86), v(c1, .96), tone, .46)
    sickle(s, x, y, a - sd * g.uniform(10, 20), L * .70, L * NH(.17, .12), -sd * g.uniform(0, 24), v(c0, 1.), v(c1, 1.06), tone)
    sickle(s, x, y, a - sd * g.uniform(4, 16), L * 1.12, L * NH(.30, .20), sd * g.uniform(88, 128), v(c0, 1.02), v(c1, 1.14), tone * 1.04, .36)
    if cup: s.stem([(x - math.cos(r) * L * .20, y + math.sin(r) * L * .20), (x + math.cos(r) * L * .13, y - math.sin(r) * L * .13)], L * .062, L * .125, NH('#2c1d17', '#241b16'), .3, tone)
@mk('spraybutea', 1., 1., mask=True)
def spraybutea():
    """thong kwao (Butea monosperma), photographs from Commons, February: leafless knotted grey-brown twigs; over the last 30 cm dense spikes of claw flowers, orange-vermilion with a silvery-salmon bloom at the rim,
    each in a cup of dark brown velvet, black-brown buds at the ends. buF = one twig end, buD = fallen flower, buL = leaf of three broad leathery leaflets, buC = bough with several spikes for afar"""
    s = Sheet(3800); g = s.g; pal = NH([('#ef4a1c', '#ff9a68'), ('#f2561f', '#ffb088'), ('#e23c12', '#fb8450'), ('#f46a2c', '#ffc49c')], [('#6a2412', '#a8492a'), ('#7a2f18', '#b85a36'), ('#4c2216', '#7c4a32')]); tw = NH('#7d7167', '#3a322b'); bud = (NH('#1f1512', '#1c1512'), NH('#4a3429', '#33271f'))
    def spike(x, y, a, M, l, n, L, light=NH((.78, 1.12), (.70, 1.10)), shut=0.):
        """standing cluster: n flowers round an axis of l metres that starts at (x, y), all beaks turned up; shut: share that is still a bud"""
        ax = curve2(x, y, a, l / M, g.uniform(-.14, .14), 8); s.stem(ax, .0050 / M, .0028 / M, bud[1], .3); O = [(g.random(), i) for i in range(n)]; O.sort()
        for z, (_, i) in enumerate(O):
            t = .03 + .92 * i / n; p, b = at(ax, t); sd = 1 if i % 2 else -1; f = g.uniform(.05, 1.); q = b + sd * (12 + 82 * f); q = q + (90 - q) * .16; e = g.uniform(.010, .030) / M; r = math.radians(q); px, py = p[0] + math.cos(r) * e, p[1] - math.sin(r) * e; tn = light[0] + (light[1] - light[0]) * z / n
            if g.random() < shut + .04 + .30 * t ** 2: px, py = p[0] + math.cos(r) * e * .4, p[1] - math.sin(r) * e * .4; s.leaf(px, py, q, L / M * g.uniform(.28, .42), L / M * .19, 'elliptic', *bud, nv=2, vein=0, tone=tn, shade=.3, gl=.9)
            else: claw(s, px, py, q, L / M * g.uniform(.80, 1.12), pal, sd if g.random() < .85 else -sd, tn)
        for k in range(5): p, b = at(ax, .86 + .14 * k / 5); s.leaf(p[0], p[1], b + g.uniform(-46, 46), L / M * .28, L / M * .15, 'elliptic', *bud, nv=2, vein=0, tone=g.uniform(.8, 1.1), shade=.3, gl=.9)
    for i, nm in enumerate(names('buF')):
        s.cell(nm); M = .36; m = curve2(.5, .995, 90 + (4, -6, 8, -3)[i], NH(.45, .56), (.12, -.14, -.10, .15)[i], 9); m = m + np.r_[[(0, 0)], g.normal(0, .010, (7, 2)), [(0, 0)]]; s.stem(m, .0062 / M, .0042 / M, tw, .3)
        for k in range(9): p, b = at(m, .1 + .09 * k); s.disc(p[0] + g.normal(0, .006), p[1], .0060 / M, tw, None, .2)
        # (place on the twig, side, length of the cluster in m, flowers, share of buds): a full end, two clusters with bare twig between, one small one, and an end that is all black-brown velvet buds
        P = NH([[(.46, -58, .105, 13, 0), (.70, 54, .110, 14, 0), (.97, 4, .125, 18, 0)], [(.40, 58, .085, 10, .1), (.97, -6, .125, 20, 0)], [(.62, -48, .050, 4, .4), (.97, 8, .095, 12, .1)], [(.52, 50, .060, 7, .9), (.76, -46, .070, 9, .9), (.97, 0, .095, 13, .72)]][i], [((.34, -58), (.56, 54))[i % 2] + (.10, 12, 0), (.97, 6, .10, 13, 0)])
        for t, d, l, n, h in P: p, b = at(m, t); spike(p[0], p[1], b + d * g.uniform(.8, 1.15), M, l * g.uniform(.92, 1.08), n, .068, shut=h)
    for i, nm in enumerate(names('buD')): s.cell(nm); claw(s, (.36, .64)[i], .62, (70, 110)[i], .56, NH(pal, [('#5a2414', '#8f4a2e')]), (1, -1)[i], 1.02)
    pl = NH([('#5a7434', '#8ea254'), ('#66803c', '#9cae60')], [('#3c4a26', '#66743c'), ('#5c5228', '#8c7c40')])
    for i, nm in enumerate(names('buL')):
        s.cell(nm); M = .46; m = curve2(.5, .995, 90, .40, (.1, -.12)[i], 7); s.stem(m, .0050 / M, .0036 / M, tw, .3)
        for t, a in ((.55, 150), (.75, 32), (.99, 92))[:3]:
            p, _ = at(m, t); e = curve2(p[0], p[1], a, .16, 0, 4); s.stem(e, .0022 / M, .0018 / M, NH('#8a8a50', '#4a4430'), .2)
            for d, z in ((-78, .92), (78, .92), (0, 1.05)): c = pl[int(g.integers(2))]; l = .125 / M * z * g.uniform(.86, 1.05); s.leaf(e[-1][0], e[-1][1], a + d + g.uniform(-9, 9), l, l * .84 * g.uniform(.72, 1), 'obov', vary(g, c[0]), vary(g, c[1]), nv=6, vein=.34, tone=g.uniform(.82, 1.1), dry=NH(.05, .35), dc=NH('#a88a48', DRYC), hole=NH(.10, .28), gl=.62)
    for i, nm in enumerate(names('buC')):
        s.cell(nm); M = .90; T = bough(s, M, 3, (50, 130), .80, n=3, ang=(28, 58), reach=.32, sub=0, r0=.0085, tw=tw, t0=.18, taper=.3); K = []
        for q, o in [T[j] for j in g.permutation(len(T))]:
            for t in ((.99, .74, .50) if o == 0 else (.99, .55)):
                p, b = at(q, t)
                if NH(.13, .10) < p[0] < NH(.87, .90) and NH(.19, .13) < p[1] < .90 and all(math.hypot(p[0] - k[0], p[1] - k[1]) > .115 for k in K): K.append((p[0], p[1], b))
        for z, (x, y, b) in enumerate(K[:NH(30, 7)]): u = NH(.78, .62) + NH(.34, .50) * z / max(len(K) - 1, 1); k = float(g.random()); spike(x, y, b + (90 - b) * .4 + g.uniform(-16, 16), M, (.09, .12, .15)[z % 3], (8, 12, 16)[z % 3], .082, (u * .82, u * 1.10), shut=.8 if k < NH(.16, 0) else 0)
    s.r = np.maximum(s.r, .80); return finish(s, 'spraybutea', NH((1.12, 1.06, 1.), 1.), 1.)
sheet('blosscherry', **fam('prun', .46, 0, 0, 4, 2), **fam('prunC', .95, 0, 2, 4, 2))
@mk('blosscherry', 1., 1., mask=True)
def blosscherry():
    """Prunus cerasoides (nang phaya suea khrong), photographs from Commons (Khun Wang, Phu Lom Lo), January: umbels of three to five pale pink flowers of 3 cm, one hue only, in little bunches along thin dark twigs, red-brown cups, deeper pink buds that hang on
    stalks of 2 cm, bare twig between the bunches; here and there a folded young leaf, bronze green. prun = twig of 46 cm, prunC = bough end of 95 cm for afar"""
    s = Sheet(3900); g = s.g; pc = NH([('#f8b9c6', '#ffe5e7'), ('#f6b1bf', '#ffdfe2'), ('#fac3cd', '#ffecec'), ('#f7b5c2', '#ffe2e4')], [('#4e2f33', '#7d5a58'), ('#5c3a3c', '#8d6e68')]); tw = NH('#5a4840', '#2c2320'); cup = NH('#a05058', '#33201f'); bd = NH('#e2849a', '#4a2a2e')
    for nm in names('prun') + names('prunC'):
        far = nm[:5] == 'prunC'; M = .95 if far else .46; s.cell(nm); T = bough(s, M, 3 if far else 2, (54, 126) if far else (66, 114), .92, n=5 if far else 3, ang=(24, 50), reach=.40, sub=1 if far else 0, r0=.0060 if far else .0040, tw=tw, t0=.14, taper=.45); w = np.array([np.linalg.norm(np.diff(q, axis=0), axis=1).sum() for q, _ in T]); K = []
        for j in g.permutation(len(T)):                                        # bunches on short spurs, 5 to 9 cm apart, more towards the ends
            q, o = T[j]; m = max(1, int(round(w[j] * M / (.088 if far else .066))))
            for k in range(m):
                t = 1 - (1 - (.22 if o == 0 else .12)) * ((k + .5 * g.random()) / m) ** 1.15
                if g.random() < NH(.86, .30): K.append(at(q, min(t, .996)))
        r = (.0185 if far else .0155) / M; N = len(K)
        for i, (p, a) in enumerate(K):
            n = int(g.integers(3, 6)); lt = NH(.94, .70) + NH(.12, .40) * i / N; hub = (p[0], p[1])
            if g.random() < NH(.13, .04): b = a + g.uniform(-60, 60); s.leaf(p[0], p[1], b, .040 / M * g.uniform(.7, 1.2), .013 / M, 'lance', *NH(('#7a6232', '#a99a52'), ('#4b3d25', '#6d5c38')), nv=6, vein=.2, fold=.3, tone=lt, gl=.5)
            for q in range(n):
                b = math.radians(a + (q + .5 - n / 2) * 250 / n + g.uniform(-22, 22)); d = g.uniform(.014, .030) / M; x, y = hub[0] + math.cos(b) * d, hub[1] - math.sin(b) * d - .15 * d * math.sin(b)
                if not (.035 < x < .965 and .035 < y < .985): continue
                if not far: s.stem([hub, (x, y)], .0011 / M, .0014 / M, cup, .2, lt)
                if g.random() < NH(.12, .17): s.leaf(x, y, math.degrees(b), r * 1.1, r * .72, 'elliptic', bd, NH('#f0a4b2', '#6e4448'), nv=2, vein=0, tone=lt, gl=.7); continue
                c0, c1 = pc[int(g.random() ** 1.3 * len(pc))]; blossom(s, x, y, r * g.uniform(.84, 1.12), 5, c0, c1, 'petal', .86, g.uniform(0, 72), eye=(NH('#cf6a80', '#2c1a1c'), NH('#e08a9a', '#3a2426')), eyer=.13, sq=g.uniform(.42, 1), tone=lt * g.uniform(.95, 1.05), vein=.05, **({} if far else dict(stam=5, stc=NH('#f6dcae', '#6e5a40'))))
    s.r = np.maximum(s.r, .94); return finish(s, 'blosscherry', NH((1.05, 1.0, .985), 1.), 1.)
@mk('barkcherry', .8, 1.)
def barkcherry():
    """wild cherry, axis along u: smooth grey-brown to red-brown skin with a silk shine that runs round the stem in bands; rows of cork warts like dashes across it, here and there a strip peeled off that shows the darker layer below"""
    a, m, f = fbm(3911, 4, 50, 1.1), fbm(3912, 9, 160, 1.), fbm(3913, 80, 900, .6); band = fbm(3914, 3, 90, .9, (7, 1)); fine = fbm(3915, 20, 500, .7, (8, 1)); nu, nv = 34, 7
    f1, f2, i, *_ = voro(nu, nv, 3916, .95, (a * .010 + m * .004, m * .010)); r = RNG(3917).random((nu * nv, 3))[i]; w = (1 - sstep(.10, .30, f1)) * (r[..., 0] < .62) * (.55 + .45 * r[..., 1]); peel = sstep(.72, .90, band * .8 + .5 * a + .35 * fine)
    h = w * .0016 + band * .0010 + fine * .0004 + m * .0008 - peel * .0009 + f * .0002; v = .50 + .17 * band + .10 * fine + .10 * a + .05 * f - .18 * peel
    c = ramp(v, pick(N=[(0, '#3a2b27'), (.3, '#5f4a42'), (.52, '#7d675c'), (.75, '#988479'), (1, '#b5a599')], H=[(0, '#171311'), (.35, '#352b27'), (.65, '#51453f'), (1, '#746760')], S=[(0, '#7d6d8a'), (1, '#e0c8c0')])); c = mix(c, pick(N='#a5907c', H='#5b4f45', S='#e0c8c0'), w * .75); li = sstep(.42, .75, fbm(3918, 6, 120, 1.) + .2 * a); c = mix(c, pick(N='#9ba08f', H='#5f6555', S='#e0c8c0'), li * .45)
    return h, np.clip(c, 0, 1), np.clip(pick(N=.52, H=.72, S=.5) + .22 * w + .25 * li + .10 * peel + f * .04, 0, 1), 0
# ------------------------------------------------------------------ stylish trees: bark as if a carver had gone over it
@mk('barkcarve', 1.6, 1.)
def barkcarve():
    """carved bark, grain along u: strands 5 to 9 cm wide that run along the trunk, part round almond-shaped eyes and close again, as the lines of a wood carver run round a knot; the chisel has left shallow scoops on every strand and
    fine lines in the grooves between them. Pale, so that the tint of the trunk gives the hue; strands polished by hand, grooves dull and dark. The large eyes hold two or three rings"""
    U, W = uv(); g = RNG(3801); a = fbm(3802, 1, 6, 1.6); b = fbm(3803, 4, 30, 1.2); f = fbm(3804, 60, 700, .7); fib = fbm(3805, 10, 500, .9, (7, 1)); psi = W + a * .020 + b * .0022; eye = np.zeros_like(U); ring = np.zeros_like(U); n = 13
    E = [(.12, .20, .050), (.55, .08, .036), (.36, .47, .062), (.82, .36, .044), (.64, .70, .055), (.10, .74, .038), (.93, .90, .046)]
    for i, (x, y, r) in enumerate(E):
        dx, dy = U - x - .02 * np.sin(W * 6.283 + i), W + a * .020 - y - a * 0; dx = (dx + .5) % 1 - .5; dy = (dy + .5) % 1 - .5; q = (dx / 2.5) ** 2 + dy ** 2; psi = psi - dy * np.minimum(r * r / np.maximum(q, 1e-6), 1.) * np.exp(-np.maximum(np.sqrt(q) - r, 0) * 5.); d = np.sqrt((dx / 2.5) ** 2 * (1 + 3. * np.abs(dx) / 2.5) + dy ** 2) / r; e = 1 - sstep(.90, 1.02, d); eye = np.maximum(eye, e); ring = np.where(e > 0, np.maximum(ring, .5 + .5 * np.cos(d * 2 * np.pi * (2 if r < .045 else 3))) * e, ring)
    t = psi * n; k = np.floor(t).astype(int) % n; x = t - np.floor(t); w = g.random((n, 4))[k]; prof = np.clip(1 - np.abs(2 * x - 1) ** (2.2 + 1.6 * w[..., 0]), 0, 1) ** .72; sc = U * (26 + (w[..., 1] * 8).astype(int) * 2) + w[..., 2] * 7 + b * .5; s = sc - np.floor(sc); scoop = (1 - (2 * s - 1) ** 2) * prof; half = sstep(.44, .5, x) * (1 - sstep(.5, .56, x)) * (w[..., 3] > .45)      # some strands are split by a thin line
    P = prof * (1 - eye) + eye * (.35 + .65 * ring); h = P * (.0105 + .004 * w[..., 0]) + scoop * .0011 * (1 - eye) - half * .0022 * prof * (1 - eye) + fib * .0004 + f * .00012; cav = 1 - P
    c = ramp(.86 - .66 * cav ** 1.5 + .05 * fib + .08 * (w[..., 2] - .5) * (1 - eye) + .05 * scoop - .10 * half, pick(N=[(0, '#4e453b'), (.5, '#958a7c'), (1, '#cdc4b6')], H=[(0, '#1f1c18'), (.5, '#4d463d'), (1, '#847b6e')], S=[(0, '#5d4a63'), (.45, '#b39fae'), (.78, '#ece0dc'), (1, '#fff7ec')])); c = c * (1 + f * .03)[..., None]
    return h, np.clip(c, 0, 1), np.clip(.40 + .34 * cav + .07 * b - .06 * scoop + .10 * eye, .2, .95), 0
