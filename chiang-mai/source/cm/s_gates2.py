"""stylish set: the two southern and western gates that came later, and the library over the water (STYLISH.md). Each is one everyday thing of Chiang Mai grown large"""
import numpy as np, math
from .geo import *
from .neo import *
from .assets import neo
from .a_chedi import orientto
from .s_hero import treads
from .s_old import wings
def face_(g, d): return g if (normals(g) @ np.asarray(d, float)).sum() > 0 else g.flip()
def out_(g, c):
    """turn a shell so that it looks away from the point c"""
    return g if (normals(g) * (g.v - np.asarray(c, float))).sum() > 0 else g.flip()
# ------------------------------------------------------------------ the gate of the market
def basket(R, H, n=13, turn=1.15, cols=((LACQ, CORAL), (SAFF, CREAM)), seed=0):
    """woven market basket, open on top, foot at z=0: broad bands go over and under each other round a lit core"""
    t = np.linspace(0, 1, 27); r = R * table([.50, .80, .97, 1.0, .93, .90], 27); z = H * t; o = []; core = revolve(list(zip(r[::3] * .93, z[::3])), 56, m='lumen', cap=False); o.append(paint(core, dim(AMBER, .45), dim(LIGHT, .6), dim(CORE, .8), dim(AMBER, .5)))
    for d, c in zip((1, -1), cols):
        w = np.pi / n * .60; P = []
        for k in np.linspace(-1, 1, 4): a = d * turn * t + k * w; q = R * .030 * np.cos(n * (d * turn * t) * 2 / 1. + (0 if d > 0 else np.pi)); rr = r + q; P.append(np.c_[rr * np.cos(a), rr * np.sin(a), z])
        g = np.stack(P, 1); s = sheet(g if d < 0 else g[:, ::-1], R * .022, c, c, m='silk', rim=R * .008, edges='u1', rn=4); o.append(ring_of(s, n))
    o += [hoop(r[-1] * 1.03, H, R * .055, 'glaze', 60).tint(lin(cols[0][0])), hoop(r[-1] * 1.05, H + R * .03, R * .016, n=60), hoop(r[0] * 1.05, .03, R * .05, 'glaze', 48).tint(lin(cols[0][0])), hoop(r[13] * 1.05, z[13], R * .016, n=60)]
    return join(o)
def load_(R, z, n, seed, cols):
    """heap of round fruit on a basket, the middle ones lit"""
    g = np.random.default_rng(seed); o = []
    for k, (m, rr, dz) in enumerate(((n, .66, .10), (max(5, n * 6 // 11), .36, .40), (1, 0, .66))):
        for i in range(m): a = 2 * np.pi * (i + .5 * k) / m + g.uniform(-.08, .08); s = R * (.27 if k < 2 else .33) * g.uniform(.92, 1.06); c = cols[(i + k) % len(cols)]; b = khom(s * .92, s * 1.75, tails=0, rib=.016) if (i + k) % 3 == 1 else paint(revolve([(.004, -s * .86), (s * .62, -s * .72), (s, 0), (s * .66, s * .74), (s * .16, s * .82), (.004, s * .72)], 26, 6, .06, 0), c[0], c[1], c[1]).mv(0, 0, s * .85); o.append(b.rot('x', g.uniform(-14, 14)).mv(math.cos(a) * R * rr, math.sin(a) * R * rr, z + R * dz - s * .55))
    return join(o)
@neo('Gate_ChiangMai', 'Old City', 'ประตูเชียงใหม่')
def s_cmgate(st):
    """the market gate: a carrying pole as long as a house bends over the way on two leaf shoulders, with a full basket in its rattan sling at either end. The fuller basket pulls its side down"""
    o = []; XP = np.array([-9.15, -8.75, -7.4, -4.1, 0, 4.1, 7.4, 8.75, 9.15]); ZP = np.array([7.95, 7.52, 7.72, 8.75, 9.25, 8.60, 7.15, 6.80, 7.15]); P = np.c_[XP, 0 * XP, ZP]; o.append(swell(P, [.07, .18, .32, .50, .58, .50, .32, .18, .07], (LACQ, CORAL, SAFF, CORAL, LACQ), n=110, k=22, flat_=1.45, up=(0, 1, 0))); S = spline(P, 200); at = lambda x: S[np.argmin(np.abs(S[:, 0] - x))]
    for x in (-6.0, -2.2, 0, 2.2, 6.0): p = at(x); r = float(np.interp(abs(x), [0, 4.1, 7.4], [.58, .50, .32])); a = np.linspace(0, 2 * np.pi, 28, endpoint=False); o += [sweep(np.c_[np.full(28, x + d), p[1] + np.cos(a) * r * 1.47, p[2] + np.sin(a) * r * 1.02], circ(.035, 6), 'aurum', up=(1, 0, 0), closed=True) for d in (-.10, .10)]
    # shoulders: a sheaf of leaves on each side, the tallest one lays its tip over the pole
    for s, c in ((-1, (DEEP, TEAL, CELADON)), (1, (NIGHT, PLUM, CORAL))):
        x0 = s * 4.35; zt = float(at(s * 4.1)[2]); o += [scalloped(1.75, 0, .40, 13, .08, (NIGHT, c[1])).mv(x0, 0, 0)]
        for a, h, w, b in ((0, 1.02, 1.08, .28), (180, .97, 1.08, .28), (90 * s, .70, .98, .50), (-90 * s, .56, .86, .36)): H = (zt + .62) * h if a in (0, 180) else zt * h; o.append(petal([(0, -.95, .32), (0, -1.28, H * .20), (0, -1.05, H * .52), (0, -.72, H * .80), (0, -.62, H * .93), (0, -.62 - b, H)], np.array([.66, .98, .92, .62, .34, .02]) * w, 40, nu=44, nv=21, t=.10, out_=c, in_=(CREAM, dim(CORE, .8)), rim=.042, flute=.03).rot('z', a).mv(x0, 0, 0))
        o.append(paint(swell([(x0, 0, .3), (x0, 0, 2.4), (x0, 0, 5.0), (s * 4.2, 0, zt - .25)], [.62, .50, .40, .30], n=36, k=20, m='lumen'), dim(AMBER, .5), dim(CORE, .8), dim(LIGHT, .5)))
    # baskets in their slings: four canes that meet in a loop at the end of the pole
    for s, R, H, zb, cl, sd, n in ((-1, 1.88, 2.30, 1.25, ((LACQ, CORAL), (SAFF, CREAM)), 3, 9), (1, 2.22, 2.75, .40, ((DEEP, TEAL), (CELADON, CREAM)), 8, 11)):
        e = at(s * 8.55); x0 = e[0]; zt = e[2]; o += [basket(R, H, 13, 1.1, cl, sd).mv(x0, 0, zb), load_(R, zb + H, n, sd, ((SAFF, LIGHT), (CORAL, BLUSH), (CELADON, FERN), (LACQ, CORAL))).mv(x0, 0, 0), hoop(.26, 0, .055, n=26).rot('x', 90).mv(x0, 0, zt - .10)]
        for a in (45, 135, 225, 315): o.append(horn2([(.05, 0, zb - .06), (R * .62, 0, zb - .02), (R * 1.13, 0, zb + H * .45), (R * 1.16, 0, zb + H * 1.02), (R * .60, 0, zb + H + (zt - zb - H) * .62), (.10, 0, zt - .34)], [.05, .06, .06, .06, .055, .05], 'aurum', 9).rot('z', a).mv(x0, 0, 0))
        o.append(scalloped(R * 1.15, 0, max(.10, zb - .55), 13, .07, (NIGHT, cl[0][1])).mv(x0, 0, 0))
    # small lights under the pole
    for x, r in ((-2.2, .30), (0, .52), (2.2, .34)): p = at(x); h = r * 2.1; z = p[2] - .75 - h - r * 1.1; o += [khom(r, h, tails=5, L=r * 1.5).mv(x, 0, z), tube([(x, 0, z + h + r * .40), (x, 0, p[2] - .3)], .014, 6, 'aurum')]
    o += [wings(10.9, [3.9, 3.5, 3.2, 3.0], 4), scalloped(3.4, -.02, .06, 14, .09, (LACQ, CORAL), sy=.75), tungpole(6.6, 4.0, (SAFF, CREAM), 0).mv(-12.4, -1.9, 0), tungpole(5.6, 3.3, (CELADON, CREAM), 2).mv(12.0, -2.0, 0)]; return join(o)
# ------------------------------------------------------------------ the gate of the flower garden
def bud(L, col=(CELADON, IVORY, IVORY), n=10):
    """jasmine bud: slim green cup, closed white tip; foot at the origin, points to +z"""
    q = np.array([(.07, 0), (.085, .20), (.155, .34), (.205, .50), (.185, .70), (.10, .88), (.012, 1.)]) * L; a = np.linspace(0, 2 * np.pi, n, endpoint=False)[None] + np.linspace(0, .7, 7)[:, None]; P = np.stack([q[:, :1] * np.cos(a), q[:, :1] * np.sin(a), np.broadcast_to(q[:, 1:], a.shape)], -1); return paint(out_(grid(P, 'glaze', wv=True), (0, 0, L * .55)), *col)
@neo('Gate_SuanDok', 'Old City', 'ประตูสวนดอก')
def s_sdgate(st):
    """the flower garden's gate: a jasmine garland stood on its edge. One walks through the loop; where its ends are tied sits an open flower, and strings of buds hang down from it"""
    o = []; C = np.array([0, 0, 2.35]); Rm = 5.05; T0, T1 = math.radians(208), math.radians(-28); n = 58; th = np.linspace(T0, T1, 120); rad = lambda q: .56 + .34 * np.clip(np.cos(q - math.radians(128)) * .5 + .5, 0, 1) ** 1.3; pos = lambda q: C + np.stack([np.cos(q) * Rm * 1.02, 0 * q, np.sin(q) * Rm], -1); P = pos(th); core = sweep(P, circ(1, 22), 'lumen', up=(0, 1, 0), scale=np.repeat((rad(th) * .74)[:, None], 2, 1)); o.append(paint(core, dim(AMBER, .5), dim(CORE, .85), dim(LIGHT, .6), by=lambda v: np.clip(v[:, 2] / 7.6, 0, 1)))
    ts = np.linspace(T0, T1, n); band = lambda i: i % 14 in (6, 7)
    B = bud(1.); BR = bud(1., (LACQ, CORAL, BLUSH)).sc(1.7, 1.7, .92); pw, rw, sw = [], [], []; pr, rr, sr = [], [], []
    for i, q in enumerate(ts):
        c = pos(np.array([q]))[0]; e = np.array([math.cos(q), 0, math.sin(q)]); tg = np.array([math.sin(q), 0, -math.cos(q)]); r = float(rad(q)); k = 12
        for j in range(k):
            a = 2 * np.pi * (j + .5 * (i % 2)) / k; d = e * math.cos(a) + np.array([0, 1., 0]) * math.sin(a); sg = 1 if band(i) else .62; u = nz(d + tg * sg); x = nz(np.cross([0, 1., .01], u)); y = np.cross(u, x); p = c + d * r * .66
            if p[2] < .12: continue
            (rw if band(i) else pw).append(p); (rr if band(i) else pr).append(np.stack([x, y, u], 1)); (sr if band(i) else sw).append(r * (.86 if band(i) else .98))
    o += [arr(B, np.array(pr), np.array(pw), np.array(sw)), arr(BR, np.array(rr), np.array(rw), np.array(sr))]
    for i in range(n - 1):                                                      # a gold cord on both sides of each red band
        if band(i) != band(i + 1): q = (ts[i] + ts[i + 1]) / 2; c = pos(np.array([q]))[0]; e = np.array([math.cos(q), 0, math.sin(q)]); a = np.linspace(0, 2 * np.pi, 30, endpoint=False)[:, None]; r = float(rad(q)) * 1.06; o.append(sweep(c + (e * np.cos(a) + np.array([0, 1., 0]) * np.sin(a)) * r, circ(.055, 6), 'aurum', up=tuple(np.array([math.sin(q), 0, -math.cos(q)])), closed=True))
    for q, s in ((T0, -1), (T1, 1)): c = pos(np.array([q]))[0]; r = float(rad(q)); o += [scalloped(r * 2.3, 0, .46, 13, .08, (DEEP, TEAL)).mv(c[0] + s * .16, 0, 0), ringpetals(9, 0, r * 1.22, ((0, .40), (.26, .74), (.34, 1.20), (.70, 1.70)), .58 * r / .74, 30, (DEEP, TEAL, CELADON), (CREAM, CREAM), .045, rim=.020).mv(c[0] + s * .16, 0, 0)]
    # the open flower at the knot, a little to one side, looks down to the road
    q = math.radians(122); K_ = pos(np.array([q]))[0]; fl = join([ringpetals(9, 0, .30, ((0, 0), (.62, .16), (1.35, .62), (2.05, .70)), .80, 26, (LACQ, CORAL, BLUSH), (CORAL, BLUSH), .06, rim=.028, twist=8), ringpetals(7, 20, .22, ((0, .10), (.42, .42), (.86, 1.05), (1.20, 1.50)), .60, 34, (CORAL, BLUSH, CREAM), (BLUSH, CREAM), .05, rim=.024, twist=10), paint(revolve([(.30, .10), (.44, .50), (.36, 1.05), (.16, 1.40), (.004, 1.52)], 24, 7, .08, .8, 'lumen'), dim(AMBER, .7), CORE, CORE)]); o.append(fl.rot('x', 74).rot('z', -10).mv(K_[0], -.70, K_[2] + .25))
    # strings of buds from the knot and one from the other side
    for x, y, z, L, m in ((K_[0] - 1.35, -.95, K_[2] - .75, 2.9, 5), (K_[0] - .62, -1.15, K_[2] - 1.25, 3.7, 6), (K_[0] + .15, -1.10, K_[2] - 1.30, 2.6, 4), (4.55, -.80, 5.60, 2.3, 4)):
        o.append(tube([(x, y, z + .7), (x, y, z - L)], .020, 6, 'aurum'))
        for i in range(m): zz = z - (i + .35) * L / m; o += [ring_of(bud(.52, (CELADON, IVORY, IVORY)).rot('y', 142).mv(.04, 0, 0), 5, i * 36.).mv(x, y, zz), ball(.075, 10, 7, 'aurum').mv(x, y, zz + .02)]
        o.append(join([paint(revolve([(.004, -.95), (.10, -.78), (.21, -.40), (.15, -.10), (.05, 0)], 18, 5, .08, .5), BLUSH, CORAL, LACQ), hoop(.10, -.04, .025, n=18)]).mv(x, y, z - L))
    p = pos(np.array([math.radians(84)]))[0]; o += [khom(.78, 1.62, tails=5, L=.9, rib=.026).mv(p[0], 0, p[2] - 3.45), tube([(p[0], 0, p[2] - 1.50), (p[0], 0, p[2] - .5)], .018, 6, 'aurum')]
    o += [wings(6.55, [4.1, 3.7, 3.3, 3.0], 5, ((DEEP, TEAL, CELADON), (TEAL, CELADON, CREAM))), scalloped(3.6, -.02, .06, 14, .09, (TEAL, CELADON), sy=.72)]
    g = np.random.default_rng(5)
    for i in range(16): a = g.uniform(0, 2 * np.pi); r = g.uniform(1.2, 4.4); o.append(paint(ball(1., 8, 5, 'silk').sc(.13, .085, .018).rot('z', g.uniform(0, 360)), CORAL, BLUSH).mv(math.cos(a) * r, math.sin(a) * r * .6 - .4, .075 if r < 3.2 else .02))
    return join(o)
# ------------------------------------------------------------------ the library over the water
@neo('WatChiangMan_HoTrai', 'Old City', 'หอไตรวัดเชียงมั่น')
def s_mhotrai(st):
    """a bundle of palm-leaf books in its cloth, set on a lotus above the pond where no ant can reach it. The cloth is untied for reading: its corners stand up like petals and meet in a knot with two ears, one corner hangs out over the water as the way in"""
    a = np.linspace(0, 2 * np.pi, 72, endpoint=False); ring = lambda r, z: np.c_[np.cos(a) * r, np.sin(a) * r, np.full(72, z)]; o = [scalloped(7.0, 0, .46, 22, .05, (NIGHT, PLUM))]
    lipr = paint(revolve([(5.80, .40), (5.86, .62), (6.05, .70), (6.28, .62), (6.34, .44)], 88, m='glaze', cap=False), LACQ, CORAL); o += [lipr, paint(face_(ngon(ring(5.9, .565), 'crystal'), (0, 0, 1)), DEEP, DEEP)] + [hoop(r, .575, .014, 'crystal', 60).mv(x, y, 0) for x, y, r in ((-3.4, -2.6, .7), (-3.4, -2.6, 1.05), (3.6, 1.8, .8), (0, 0, 1.5), (0, 0, 1.9))]
    # stem and lotus seat
    for q in range(3): b = np.linspace(0, 1, 12); w = 2 * np.pi * q / 3 + b * 2.6; r = .52 - .22 * np.sin(b * np.pi); o.append(swell(np.c_[np.cos(w) * r, np.sin(w) * r, .1 + 2.55 * b], [.36, .27, .24, .26, .36], (DEEP, TEAL, CELADON), n=44, k=16))
    o += [ringpetals(11, 0, .55, ((0, 2.35), (1.25, 2.50), (2.15, 3.00), (2.75, 3.75)), 1.02, 30, (DEEP, TEAL, CELADON), (CREAM, dim(CORE, .6)), .07, rim=.034, m='celadon', scale=[1, .94, 1.04, .97, 1.06, .95, 1.02, .98, 1.05, .93, 1.]), paint(revolve([(.30, 2.45), (1.5, 2.62), (2.05, 2.95), (2.0, 3.10)], 48, m='glaze'), DEEP, TEAL)]
    # the books: long thin boards with uneven ends, light between
    N = 8; z0 = 3.12; dz = .335; yl = 2.95
    for i in range(N):
        w = 1.80 - .035 * i + .05 * math.sin(i * 2.1); L = yl + .16 * math.sin(i * 2.4); z = z0 + dz * i; dx, dy = .05 * math.sin(i * 1.7), .07 * math.cos(i * 3.1); o.append(paint(box(2 * w, 2 * L, .17, .055, 'glaze', True), CREAM, IVORY).mv(dx, dy, z))
        if i < N - 1: o.append(paint(box(2 * w - .30, 2 * L - .36, dz - .15, 0, 'lumen', True), AMBER, CORE).mv(0, 0, z + .16))
        o += [paint(box(2 * w + .015, .030, .075, 0, 'aurum', True), (1, 1, 1), (1, 1, 1)).mv(dx, dy + s * L, z + .048) for s in (-1, 1)]
    zt = z0 + dz * N; o += [tube([(x, s * (yl + .22), z0 - .05), (x, s * (yl + .30), (z0 + zt) / 2), (x, s * (yl + .20), zt + .05)], .035, 7, 'aurum') for x in (-1.25, 1.25) for s in (1,)]
    # cloth: two sides and the back go up to the knot, the front corner lies open
    kz = 8.05; cl = dict(m='silk', mi='silk', t=.09, rim=.050, nu=54, nv=33, flute=.030, folds=4)
    side_ = lambda s, c, h: petal([(s * .30, 0, 2.98), (s * 1.70, 0, 2.92), (s * 2.62, .02, 3.55), (s * 2.78, .05, 4.85), (s * 2.15, .06, 6.15), (s * .95, .04, 7.25), (s * .22, .0, kz + h)], [1.5, 2.7, 3.35, 3.30, 2.45, 1.05, .24], [4, 8, 14, 20, 30, 52, 74], side=(0, s, 0), out_=c, in_=(dim(CORE, .75), CREAM, CREAM), bead=False, **cl)
    o += [side_(-1, (LACQ, CORAL, SAFF), .02), side_(1, (NIGHT, LACQ, CORAL), -.05)]
    o.append(petal([(0, .6, 2.96), (0, 2.6, 2.94), (0, 3.72, 3.60), (0, 3.90, 4.95), (0, 3.05, 6.30), (0, 1.35, 7.35), (0, .26, kz)], [1.0, 1.85, 2.15, 2.05, 1.55, .80, .20], [4, 8, 14, 20, 30, 50, 70], side=(-1, 0, 0), out_=(NIGHT, INDIGO, TEAL), in_=(dim(CORE, .75), CREAM), bead=False, **cl))
    o.append(petal([(0, -.8, 2.98), (0, -2.7, 2.99), (0, -3.6, 3.02), (0, -4.35, 2.92), (0, -4.95, 2.45), (0, -5.25, 1.75)], [1.1, 1.95, 1.90, 1.45, .75, .02], [3, 3, 3, 8, 14, 18], side=(1, 0, 0), out_=(CREAM, BLUSH, CORAL), in_=(TEAL, INDIGO), **cl))
    # hood over the way in
    o.append(awn([(0, -.10, kz - .15), (0, -1.25, 7.62), (0, -2.75, 6.95), (0, -4.05, 6.42), (0, -5.00, 6.35)], [.22, 1.05, 1.75, 1.35, .02], [70, 46, 34, 30, 26], nu=46, nv=27, t=.08, out_=(LACQ, CORAL, SAFF), in_=(CREAM, dim(CORE, .7)), rim=.045, m='silk', mi='silk', flute=.03))
    # knot and its two ears
    o += [paint(revolve([(.004, -.42), (.36, -.30), (.50, 0), (.36, .30), (.004, .42)], 32, 7, .10, .5, 'silk'), LACQ, CORAL).mv(0, 0, kz + .10), hoop(.44, kz - .22, .060, n=40), hoop(.42, kz - .34, .040, n=40)]
    for s, h, c in ((-1, 1.0, (LACQ, CORAL, SAFF, CREAM)), (1, .80, (NIGHT, LACQ, CORAL, BLUSH))): o.append(petal([(s * .12, 0, kz + .15), (s * .80, .02, kz + .62 * h), (s * 1.42, .05, kz + 1.12 * h), (s * 1.75, .05, kz + 1.80 * h), (s * 2.35, 0, kz + 2.45 * h)], np.array([.18, .70, .92, .60, .01]) * (h * .5 + .5), 40, roll=s * 42, side=(0, 1, 0), nu=40, nv=19, t=.06, out_=c, in_=(SAFF, CREAM), rim=.036, m='silk', mi='silk'))
    # doorway of light in the front of the stack, lamps, title stick
    q = np.linspace(-1, 1, 25); A = np.c_[q * .80, 2.10 * (1 - np.abs(q) ** 2.6) ** .62]; A[:, 1] += .24 * np.exp(-(q / .16) ** 2); yf = -yl - .30; zf = z0 - .02; o += [paint(prism(A, .30, .0, 'lumen'), dim(AMBER, .7), CORE).mv(0, yf + .14, zf), sweep(np.c_[A[:, 0], np.full(25, yf - .04), A[:, 1] + zf], circ(.085, 8), 'glaze', up=(0, 1, 0)).tint(lin(LACQ)), sweep(np.c_[A[:, 0] * .91, np.full(25, yf - .06), A[:, 1] * .95 + zf], circ(.024, 6), 'aurum', up=(0, 1, 0))]
    o += [khom(.36, .76, tails=5, L=.55).mv(0, -4.55, 5.02), tube([(0, -4.55, 5.95), (0, -4.55, 6.32)], .014, 6, 'aurum')]
    o += [petal([(1.42, -3.22, z0 + .30), (1.62, -3.42, z0 + 1.2), (1.72, -3.52, z0 + 2.1), (1.60, -3.60, z0 + 2.9)], [.07, .17, .15, .01], 20, nu=24, nv=9, t=.03, out_=(LACQ, SAFF, CREAM), in_=(GOLD, GOLD), rim=.016, flute=0)]
    # leaves as steps, from the bank up to the open corner of the cloth
    n = 7
    for i in range(n): u = i / (n - 1); r = .86 + .09 * math.sin(i * 2.3); z = 2.66 - 1.78 * u; y = -5.35 - 2.55 * u; x = .95 * math.sin(u * 2.9) - .1; o += [scalloped(r, z - .11, z, 9, .08, (TEAL, CELADON)).mv(x, y, 0), swell([(x * .92, y + .1, .3 if y > -6.3 else .0), (x, y, z * .55), (x, y, z - .09)], [.10, .075, .20], (DEEP, TEAL), n=16, k=10)]
    o.append(scalloped(1.0, 0, .56, 9, .08, (DEEP, TEAL)).mv(-.05, -8.35, 0))
    for x, y, r, s in ((-3.9, -1.6, .85, 0), (3.9, -1.0, .70, 40), (-3.6, 2.8, .62, 80), (3.4, 3.3, .95, 130), (-2.7, -4.2, .55, 200), (.6, 4.6, .60, 300)): b = np.linspace(math.radians(12), math.radians(348), 34); G = np.stack([np.c_[np.cos(b) * r * k, np.sin(b) * r * k, np.full(34, .595 + .05 * k ** 4)] for k in (.02, .35, .7, 1.)], 0); o.append(sheet(face3(G), .02, (TEAL, CELADON), (DEEP, DEEP), m='celadon', rim=.014, edges='u1').rot('z', s).mv(x, y, 0))
    for x, y, h, k in ((-4.35, -.6, .75, 1.5), (4.4, .1, 1.05, 1.9), (3.1, -3.6, .7, 1.3)): o += [swell([(x, y, .45), (x * 1.01, y, h), (x, y - .05, h + .35)], [.045, .035, .035], (DEEP, TEAL), n=14, k=8), join([ringpetals(8, 0, .07, ((0, 0), (.14, .10), (.26, .34), (.20, .60)), .19, 34, (CORAL, BLUSH, CREAM), (CREAM, CREAM), .014, rim=.008, nu=16, nv=9), paint(ball(.10, 12, 8, 'lumen'), CORE, CORE).mv(0, 0, .16)]).sc(k).mv(x, y - .05, h + .33)]
    return join(o)
def face3(G):
    """grid order that makes the outside look up"""
    N = np.cross(np.gradient(G, axis=0), np.gradient(G, axis=1)); return G if N[..., 2].sum() > 0 else G[:, ::-1]
