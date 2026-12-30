"""ground of the Lantern City: the same modules as a_ground, drawn from petals, ribbons and leaves"""
import numpy as np, math
from .geo import *
from .neo import *
from .assets import neo
from .a_ground import field, per, face_up
from .s_small import leafring, sprig
from .s_street import GN, PK
RO = (hexc('#33264a'), hexc('#4b3a6b'), hexc('#5d4a80')); GW = ((TEAL, hexc('#57ab98'), CELADON), (hexc('#2f8f7c'), CELADON, CREAM))
crown = lambda x, y=0: .07 * (1 - (np.asarray(x) / 3.5) ** 2)
def ramp3(cols, t): t = np.clip(t, 0, 1); C = np.array([lin(c) for c in cols]); return np.stack([np.interp(t, np.linspace(0, 1, len(cols)), C[:, i]) for i in range(3)], -1)
def inlay(a, b, w, z, col=(CREAM, IVORY), m='glaze', wide=.45, h=.010, nu=22, nv=7, rim=.013, blunt=.03):
    """a petal let into the ground from a to b, softly raised, with a gold edge"""
    a, b = np.asarray(a, float), np.asarray(b, float); L = np.linalg.norm(b - a); d = (b - a) / L; s = np.array([-d[1], d[0]]); u = np.linspace(0, 1, nu); g = np.interp(u, [0, wide, 1], [0, .5, 1]); W = w * np.sin(np.pi * np.clip(g, 0, 1)) ** .85 + blunt * w; v = np.linspace(-1, 1, nv); P = a + d * (u * L)[:, None, None] + s * (W[:, None] * v[None])[..., None]; Z = z(P[..., 0], P[..., 1]) + h * (1 - v[None] ** 4 * .75); g_ = face_up(grid(np.concatenate([P, Z[..., None]], -1), m)); o = [paint(g_, *col, by=np.repeat(u, nv))]
    e = np.r_[P[:, 0], P[::-1, -1]]; o.append(sweep(np.c_[e, z(e[:, 0], e[:, 1]) + .004], circ(rim, 6), 'aurum', up=(0, 0, 1), closed=True)); return join(o)
def goldline(q, z, r=.016): q = np.asarray(q, float); return sweep(np.c_[q, z(q[:, 0], q[:, 1]) + r * .25], circ(r, 6), 'aurum', up=(0, 0, 1))
def ribbonroad(st, L, z, W=3.5):
    """the road: a glazed ribbon with two soft tracks and a fringe of scallops along both edges"""
    tr = lambda x: -.016 * np.exp(-((np.abs(np.abs(x) - 1.72) - .0) / .85) ** 4); zz = lambda x, y: z(x, y) + tr(x) * np.clip((L - np.abs(y)) * 3, 0, 1) * 0 + tr(x) * (1 if z is crown else 0); o = [field(-W, W, -L, L, .125, zz, 'glaze', lambda x, y: ramp3(RO, .5 + .32 * np.cos(np.pi * x / 1.72) * np.exp(-(x / 3.4) ** 6) + .08 * per(x, y, 7, 2 * L, 7, (1, 2))))]; Y = np.linspace(-L, L, 97)
    for s in (-1, 1):                                                           # three threads swing along each lane like lamplight on a river
        for k, (c, w, m) in enumerate(((TEAL, .020, 'glaze'), (GOLD, .009, 'aurum'), (hexc('#8a6fb0'), .030, 'glaze'))):
            q = s * (1.72 + (.46 - .13 * k) * np.sin(2 * np.pi * Y / 8 + 1.05 * k + (s > 0) * 2.1)); g = sweep(np.c_[q, Y, zz(q, Y) - w * .55], circ(w, 6), m, up=(0, 0, 1)); o.append(g.tint(lin(c)) if m == 'glaze' else g)
    return o, zz
def fringe(L, z, col=(CORAL, BLUSH), x0=3.42):
    """half-round scales of .5 m along the edge, gold-rimmed"""
    o = []; n = round(2 * L / .5); a = np.linspace(0, np.pi, 13)
    for s in (-1, 1):
        for i in range(n):
            y = -L + .25 + .5 * i; q = np.stack([s * (x0 + .06 - .30 * np.sin(a)), y - .238 * np.cos(a)], 1); r = np.linspace(0, 1, 4)[:, None, None]; c = np.array([s * (x0 + .06), y]); P = c + (q - c) * r; g = face_up(grid(np.concatenate([P, (z(P[..., 0], P[..., 1]) + .012 * (1 - r[..., 0] ** 3 * .8))[..., None]], -1), 'glaze')); o += [paint(g, *(col if i % 2 else col[::-1]), by=np.repeat(r.ravel(), 13)), sweep(np.c_[q, z(q[:, 0], q[:, 1]) + .003], circ(.010, 6), 'aurum', up=(0, 0, 1))]
    return o
@neo('Road_Straight')
def g_rs(st):
    """a ribbon of dusk glaze; cream petals point the way instead of a broken line"""
    o, z = ribbonroad(st, 4, crown); o += fringe(4, z) + [inlay((0, y - .95), (0, y + .95), .13, z) for y in (-2, 2)] + [ring_of(inlay((0, .06), (0, .24), .05, lambda x, y: 0 * x, (SAFF, CREAM), rim=.007, nu=9, nv=5), 5).mv(0, y, .071) for y in (0,)]; return join(o + [goldline(np.c_[np.full(33, s * 3.02), np.linspace(-4, 4, 33)], z, .014) for s in (-1, 1)])
@neo('Road_Crossing')
def g_rc(st):
    """the crossing is a row of lamp petals: paper light under crystal, brightest in the middle"""
    o, z = ribbonroad(st, 4, crown); o += fringe(4, z); X = np.linspace(-2.7, 2.7, 7); o += [inlay((x, -1.72), (x, 1.72), .30, z, (dim(AMBER, .75), dim(CORE, .95), dim(AMBER, .75)), 'lumen', wide=.5, h=.022, nu=30, rim=.018) for x in X] + [inlay((x, s * 2.18), (x, s * 2.52), .10, z, (SAFF, CREAM), nu=12, rim=.009) for x in (X[1:] + X[:-1]) / 2 for s in (-1, 1)] + [inlay((0, s * 2.95), (0, s * 3.9), .10, z) for s in (-1, 1)]; return join(o)
@neo('Road_Junction')
def g_rj(st):
    """where two ribbons cross a flower opens: twenty-four petals in two rings round a plain stone"""
    z = lambda x, y: .07 * (1 - (np.asarray(x) / 3.5) ** 2 * (np.asarray(y) / 3.5) ** 2); r_ = lambda x, y: np.hypot(x, y); o = [field(-3.5, 3.5, -3.5, 3.5, .125, z, 'glaze', lambda x, y: ramp3(RO, .75 - .5 * np.abs(np.sin(r_(x, y) * 1.15)) + .06 * per(x, y, 7, 7, 9, (1, 2))))]; c, s = np.cos, np.sin
    for n, r0, r1, w, col, off in ((12, 1.78, 3.02, .36, (LACQ, CORAL, BLUSH), .5), (12, .56, 1.86, .25, (CORAL, BLUSH, CREAM), 0)): o += [inlay((r0 * s(a), r0 * c(a)), (r1 * s(a), r1 * c(a)), w, z, col, wide=.5, h=.020 + .014 * (off == 0), rim=.018, nu=26, nv=9) for a in (np.arange(n) + off) * 2 * np.pi / n]
    t = np.linspace(0, 2 * np.pi, 97); o += [goldline(np.c_[R * np.cos(t), R * np.sin(t)], z, .018) for R in (3.16, .50)] + [paint(revolve([(.46, .06), (.40, .10), (.22, .125), (.004, .13)], 60, m='glaze', cap=False), hexc('#c08a78'), hexc('#d9a79a'))]
    for q in range(4): o.append(join([inlay((2.62 + .0, 2.62), (3.36, 3.36), .20, z, (TEAL, CELADON), nu=16), inlay((2.95, 2.35), (3.38, 2.62), .11, z, (TEAL, CELADON), nu=12, rim=.009), inlay((2.35, 2.95), (2.62, 3.38), .11, z, (TEAL, CELADON), nu=12, rim=.009)]).rot('z', 90 * q))
    return join(o)
def fans(x0, x1, y0, y1, a, z, cols, keep=None):
    """fish-scale tiles: whole discs, every row lies on the one in front of it, each with a gilt lip; rows run along x"""
    o = []; rows = int(math.ceil((y1 - y0) / (a * .5))) + 1; t = np.linspace(0, 2 * np.pi, 25)
    for j in range(rows + 1):
        n = round((x1 - x0) / a)
        for i in range(n + (j % 2)):
            cx = x0 + a * (i + .5 - .5 * (j % 2)); cy = y1 - a * .5 * j + a * .25
            if keep is not None and not keep(cx, cy): continue
            r = np.array([.001, .55, .90, .985])[:, None] * a * .5; X = cx + r * np.sin(t)[None]; Y = cy - r * np.cos(t)[None]; Z = z + .007 * (1 + (cy - Y) / (a * .5)) - np.array([0, 0, .0005, .006])[:, None]
            if Y.min() > y1 - .01 or Y.max() < y0 + .01: continue
            c = cols[((i % n) * 2 + j) % len(cols)]; g = face_up(grid(np.stack([np.clip(X, x0, x1), np.clip(Y, y0, y1), Z], -1), 'glaze')); o.append(paint(g, *c, by=np.clip((cy - g.v[:, 1]) / a + .5, 0, 1)))
            e = np.linspace(-1.45, 1.45, 15); q = np.stack([cx + a * .478 * np.sin(e), cy - a * .478 * np.cos(e), z + .007 * (1 + .95 * np.cos(e)) - .0005], 1); m = (q[:, 0] > x0) & (q[:, 0] < x1) & (q[:, 1] > y0) & (q[:, 1] < y1)
            if m.sum() > 2: o.append(sweep(q[m], circ(.0055, 5), 'aurum', up=(0, 0, 1)))
    return join(o)
def curb(cols, L=4.0, n=4, d=.16, z1=.15):
    """scalloped front edge of a pavement; back to back it runs on without a step"""
    o = []; x = np.linspace(-L / 2, L / 2, n * 20 + 1); ph = (x + L / 2) / (L / n); f = d * (1 - np.abs(np.cos(np.pi * ph)) ** .75); f = d - f; top = .02 + f; pr = ((0, -.10), (0, .04), (-.012, .10), (.0, .138), (.03, z1)); P = np.stack([np.c_[x, top + a, np.full(len(x), b)] for a, b in pr], 1); g = grid(P, 'glaze'); g = g if normals(g)[:, 1].sum() < 0 else g.flip(); c = np.array([lin(cols[int(min(q, n - 1e-6)) % len(cols)]) for q in ph]); o.append(g.tint(np.repeat(c, 5, 0) * np.tile(np.array([.55, .75, 1, 1.1, 1.1])[:, None], (len(x), 1)))); o.append(sweep(P[:, 3] + [0, .004, .004], circ(.013, 6), 'aurum', up=(0, 0, 1))); return o, x, top + .03
def pavement(cols, tiles, seed=0):
    o, x, f = curb(cols); Y = np.linspace(0, 1, 5)[None]; P = np.stack([np.repeat(x[:, None], 5, 1), f[:, None] * (1 - Y) + .52 * Y, np.full((len(x), 5), .15)], -1); o.append(paint(face_up(grid(P, 'glaze')), PLUM, hexc('#8a4a5c'), by=np.tile(Y.ravel(), len(x)))); o.append(paint(box(4, 1.88, .24, 0, 'glaze').mv(0, 1.46, .022), PLUM, PLUM)); o.append(fans(-2, 2, .52, 2.4, .50, .146, tiles)); o.append(goldline(np.c_[np.linspace(-2, 2, 3), np.full(3, .52)], lambda x, y: 0 * x + .152, .014)); o += [inlay((q + .10, .345), (q + .90, .345), .055, lambda x, y: 0 * x + .15, (SAFF, CREAM), nu=16, rim=.008, wide=.5) for q in (-2, -1, 0, 1)]; return o
FT = ((hexc('#c9806a'), BLUSH), (hexc('#d99a7e'), CREAM), (hexc('#b56a62'), hexc('#e8a48c')))
@neo('Pavement_Straight')
def g_ps(st):
    """a hem of four scallops, fan tiles behind it and a line of small gold-edged seeds to follow with the foot"""
    return join(pavement((CORAL, hexc('#d9603f')), FT))
@neo('Pavement_RedWhite')
def g_pr(st):
    """no-stopping zone: the scallops turn lacquer red and ivory"""
    return join(pavement((RED, IVORY), FT))
@neo('Pavement_Corner')
def g_pc(st):
    """the corner is a quarter of a flower: five petals fan out from the house to the street"""
    C_ = np.array([2.4, 2.4]); n = 5; a = np.linspace(0, np.pi / 2, n * 18 + 1); ph = a / (np.pi / 2) * n; w = .14 * np.abs(np.sin(np.pi * ph)) ** .75; R = 2.22 + w; dr = lambda r: C_ - r[:, None] * np.stack([np.sin(a), np.cos(a)], 1); o = []; pr = ((0, -.10), (0, .04), (.012, .10), (.0, .138), (-.03, .15)); P = np.stack([np.c_[dr(R + q), np.full(len(a), b)] for q, b in pr], 1); g = grid(P, 'glaze'); g = g if (normals(g)[:, :2] * (g.v[:, :2] - C_)).sum() > 0 else g.flip(); c = np.array([lin((RED, IVORY)[int(min(q, n - 1e-6)) % 2]) for q in ph]); o.append(g.tint(np.repeat(c, 5, 0) * np.tile(np.array([.55, .75, 1, 1.1, 1.1])[:, None], (len(a), 1)))); o.append(sweep(P[:, 3] + [0, 0, .004], circ(.013, 6), 'aurum', up=(0, 0, 1)))
    rr = np.linspace(0, 1, 10); Q = np.stack([np.c_[dr((R - .03) * q), np.full(len(a), .15)] for q in rr], 1); o.append(paint(face_up(grid(Q, 'glaze')), hexc('#b56a62'), hexc('#c9806a'), hexc('#8a4a5c'), by=np.tile(rr, len(a)))); z = lambda x, y: 0 * np.asarray(x) + .15
    for i in range(n):
        t = (i + .5) / n * np.pi / 2; d = -np.array([math.sin(t), math.cos(t)]); o += [inlay(C_ + d * .42, C_ + d * 2.12, .27, z, (CORAL, BLUSH, CREAM), nu=26, nv=9, h=.014, wide=.62, rim=.013)]
    a2 = np.linspace(0, np.pi / 2, 25); o += [sweep(np.c_[C_ - r * np.stack([np.sin(a2), np.cos(a2)], 1), np.full(25, .153)], circ(.013, 6), 'aurum', up=(0, 0, 1)) for r in (.36,)]; f = grid(np.stack([np.c_[dr(R - .02), np.zeros(len(a))], np.c_[np.stack([np.where(a < np.pi / 4, 2.4 - 2.4 * np.tan(np.minimum(a, np.pi / 4)), 0), np.where(a < np.pi / 4, 0, 2.4 - 2.4 * np.tan(np.pi / 2 - np.maximum(a, np.pi / 4)))], 1), np.zeros(len(a))]]), 'glaze'); return join(o + [paint(face_up(f), RO[0], RO[1])])
@neo('Road_Lane')
def g_rl(st):
    """the lane: broad lotus leaves lie in a row on dark water-green glaze, close enough to walk without looking down"""
    z = lambda x, y: .012 * per(x, y, 4, 8, 3, (1, 2)) * np.clip((2 - np.abs(x)) * 2, 0, 1) * np.clip((4 - np.abs(y)) * 2, 0, 1) - .02; o = [field(-2, 2, -4, 4, .2, z, 'glaze', lambda x, y: ramp3((hexc('#8a4a5c'), hexc('#a8606a'), hexc('#c07a74')), .5 + .4 * per(x, y, 4, 8, 4, (1, 2))))]; g = np.random.default_rng(6)
    L = [(x + .012 * g.normal(), -4 + .5 + 1.0 * j, .56) for j in range(8) for x in ((-1.31, 0, 1.31) if j % 2 == 0 else (-.655, .655))] + [(s * 1.68, -4 + .5 + 1.0 * j, .27) for j in (1, 3, 5, 7) for s in (-1, 1)]
    for i, (x, y, r) in enumerate(L):
        n = 60; a = np.linspace(.16, 2 * np.pi - .16, n); q = np.array([.0, .35, .72, .93, 1.0]); f = 1 + .030 * np.cos(a * 9 + i); P = np.stack([np.stack([np.cos(a) * r * k * f, np.sin(a) * r * k * f, np.full(n, h)], 1) for k, h in zip(q, (.006, .010, .012, .024, .040))]); v = face_up(grid(P, 'celadon')); o.append(join([paint(v, *((hexc('#2f8f7c'), CELADON, CREAM), (TEAL, hexc('#6cbfa0'), CELADON))[i % 2], by=np.repeat(q, n)), sweep(P[-1], circ(.010, 6), 'aurum', up=(0, 0, 1))] + [tube([(np.cos(t) * r * .06, np.sin(t) * r * .06, .011), (np.cos(t) * r * .6, np.sin(t) * r * .6, .015), (np.cos(t) * r * .92, np.sin(t) * r * .92, .027)], [.007, .005, .002], 5, 'aurum') for t in np.linspace(.35, 2 * np.pi - .35, 9)]).rot('z', g.uniform(0, 360)).mv(x, y, -.01))
    return join(o + [goldline(np.c_[np.full(3, s * 1.985), np.linspace(-4, 4, 3)], lambda x, y: 0 * x - .012, .014) for s in (-1, 1)])
@neo('Road_Dirt')
def g_rd(st):
    """khua tae, the split-bamboo walkway the north lays for monks on their morning round: flat strips woven over and under, teak along both sides, ferns lean over it"""
    W = 1.40; nx, ny = 22, 64; px, py = 2 * W / nx, 8 / ny; r = np.random.default_rng(14); o = [paint(box(2 * W, 8, .02, 0, 'silk').mv(0, 0, .030), hexc('#6f6236'), hexc('#554a28'))]; k = (4, 2, 1)[min(st.lod, 2)]; A, B, C, D0 = hexc('#aea068'), hexc('#d2c896'), hexc('#978a50'), hexc('#c0b47c'); crown = lambda x: .022 * np.cos(x * 1.05)
    def strip(P, sd, w, c): v = np.array([-1, -.45, .45, 1.]); q = P[:, None] + sd * (w * v)[None, :, None] - np.array([0, 0, 1]) * (np.array([.006, 0, 0, .006]))[None, :, None]; g = face_up(grid(q, 'silk')); return paint(g, *c, by=np.clip(.5 + .22 * np.repeat(vnoise(P * [1.3, 1.3, 0] + sd * 9, 1., 15, 3), 4) + np.tile([-.35, .12, .12, -.35], len(P)), 0, 1))
    for i in range(nx): x = -W + px * (i + .5); y = np.linspace(-4, 4, ny * k + 1); o.append(strip(np.c_[np.full(len(y), x), y, .056 + crown(x) + .0075 * np.cos(np.pi * (y / py + .5 + i)) * (1 if k > 1 else 0)], np.array([1., 0, 0]), px * .455, ((C, A, B), (hexc('#877a44'), C, D0), (A, D0, B))[r.integers(3)]))
    for j in range(ny): y = -4 + py * (j + .5); x = np.linspace(-W, W, nx * k + 1); o.append(strip(np.c_[x, np.full(len(x), y), .056 + crown(x) - .0075 * np.cos(np.pi * (x / px + .5 + nx / 2 + j)) * (1 if k > 1 else 0)], np.array([0, 1., 0]), py * .455, ((C, A, B), (hexc('#877a44'), C, D0), (A, D0, B))[r.integers(3)]))
    y = np.linspace(-4, 4, 33)
    for s in (-1, 1): o += [sweep(np.c_[np.full(33, s * (W + .02)), y, .075 + 0 * y], rect(.10, .07, .018), 'silk', up=(0, 0, 1)).tint(lin(hexc('#6a5236')))] + [sweep(np.array([(s * (W - .05), q, .06), (s * (W - .04), q, .118), (s * (W + .068), q, .116), (s * (W + .074), q, .04)]), circ(.010, 6), 'silk').tint(lin(hexc('#d8c08c'))) for q in np.arange(-3.5, 4, 1.)]
    G = field(-2, 2, -4, 4, .2, lambda x, y: .02 * per(x, y, 4, 8, 12, (1, 2)) * np.clip((2 - np.abs(x)) * 3, 0, 1) * np.clip(4 - np.abs(y), 0, 1), 'silk', lambda x, y: ramp3((hexc('#2f8a5c'), hexc('#4ba46c'), hexc('#8fce8c')), .5 + .4 * per(x, y, 4, 8, 13, (1, 2))))
    return join(o + [G] + [sprig(r.uniform(.22, .34), 30 + i, 5, GW[i % 2]).mv(s * r.uniform(1.66, 1.82), -3.5 + i * 1.0, .0) for i in range(8) for s in ((-1, 1)[i % 2],)])
FL = lambda y: 1.35 * np.sin(2 * np.pi * y / 16) + .55 * np.sin(4 * np.pi * y / 16 + 1.1)
@neo('River_Water')
def g_rw(st):
    """the Ping as combed silk: long folds of water swing from side to side, a gold thread rides on every second crest; repeats every 16 m"""
    mp = lambda q: q + 1.75 * np.sin(2 * np.pi * q / 16 + .9) + .30 * np.sin(6 * np.pi * q / 16); ph = lambda x, y: mp(x - FL(y)) * 6 * np.pi / 2.0; wd = lambda x, y: 1 / np.maximum(1 + 1.75 * 2 * np.pi / 16 * np.cos(2 * np.pi * (x - FL(y)) / 16 + .9) + .30 * 6 * np.pi / 16 * np.cos(6 * np.pi * (x - FL(y)) / 16), .2); calm = lambda x, y: .10 + .90 * sstep(-.22, .30, per(x, y, 16, 16, 33, (1, 2))); h = lambda x, y: .023 * calm(x, y) * np.clip(wd(x, y), .5, 1.5) * (np.abs(np.cos(ph(x, y) / 2)) ** 1.5 * 2 - 1) + .03 * per(x, y, 16, 16, 21, (1, 2, 3)); o = [field(-8, 8, -8, 8, (.0625, .125, 1)[min(st.lod, 2)], h, 'glaze', lambda x, y: ramp3((hexc('#0c3f52'), hexc('#115a6a'), hexc('#1c7480'), hexc('#3a8c92'), hexc('#5fa3a0')), np.abs(np.cos(ph(x, y) / 2)) ** 3.0 * .84 * calm(x, y) + .30 * (1 - calm(x, y)) + .14 * per(x, y, 16, 16, 22, (1, 2, 3)) + .06))]; Y = np.linspace(-8, 8, 97); qq = np.linspace(-30, 30, 6001); uu = mp(qq)
    for k in range(-15, 16, 3):
        Y_ = np.linspace(-8, 8, 1601); X = FL(Y_) + float(np.interp(2. * k, uu, qq)); c_ = np.flatnonzero(np.diff((np.abs(X) <= 8).astype(int))); Yk = np.sort(np.r_[Y, Y_[c_], Y_[c_ + 1]]); X = np.clip(FL(Yk) + float(np.interp(2. * k, uu, qq)), -8.02, 8.02); m = np.abs(X) <= 8.0; m = m | np.r_[m[1:], False] | np.r_[False, m[:-1]]; X = np.clip(X, -8, 8); i = np.flatnonzero(np.diff(np.r_[0, m.astype(int), 0])); q = np.c_[X, Yk]; o += [sweep(np.c_[q[a:b], h(*q[a:b].T) + .004], circ(.016, 5), 'aurum', up=(0, 0, 1)) for a, b in zip(i[::2], i[1::2]) if b - a > 3]
    return join(o)
@neo('River_Bank')
def g_rb(st):
    """the bank: four long leaves shoulder each other down to the water; seats for a whole evening. Water level z -2.2"""
    o = []; x = np.linspace(-4, 4, 97); T = ((1.30, 0.0, GW[1]), (.62, -.56, GW[0]), (-.02, -1.12, (DEEP, TEAL, hexc('#57ab98'))), (-.62, -1.68, (NIGHT, DEEP, TEAL)))
    for i, (y0, zt, c) in enumerate(T):
        w = -.24 * np.cos(np.pi * x / 4 + (0, 1.3, 2.4, 3.9)[i]) - .07 * np.cos(np.pi * x / 2 + i); pr = ((.10, zt - .72 - (1.0 if i == 3 else 0)), (-.02, zt - .50), (-.10, zt - .22), (-.13, zt - .06), (-.08, zt + .0), (.06, zt + .012), (.40, zt - .01), (1.05, zt - .03)); P = np.stack([np.c_[x, y0 + w + a, np.full(97, b)] for a, b in pr], 1); g = grid(P, 'celadon'); g = g if normals(g).reshape(97, 8, 3)[:, 5, 2].sum() > 0 else g.flip(); o += [paint(g, *c, by=np.tile([0, .25, .6, .9, 1, .8, .5, .25], 97)), sweep(P[:, 3] + [0, .012, .035], circ(.024, 7), 'aurum', up=(0, 0, 1))]
    o.append(field(-4, 4, 1.5, 4, .25, lambda x, y: -.028 + .06 * per(x, y, 8, 8, 31, (1, 2)) * np.clip(y - 2.2, 0, 1) * np.clip(4 - y, 0, 1) + .028 * sstep(2.2, 4, y), 'celadon', lambda x, y: ramp3((TEAL, hexc('#4fa58c'), CELADON), .45 + .35 * per(x, y, 8, 8, 32, (1, 2))))); r = np.random.default_rng(33); o += [sprig(r.uniform(.26, .42), 50 + i, 5, GW[i % 2]).mv(-3.4 + 1.13 * i, 1.75 + .5 * r.random(), -.03) for i in range(7)] + [khomlow(-2.6, .95, -.03), khomlow(1.7, .40, -.59)]; return join(o)
def khomlow(x, y, z): return join([khom(.12, .20, tails=0, top=True).mv(0, 0, .16), scalloped(.17, 0.001, .05, 9, .08, (LACQ, CORAL), lip=.02), tube([(0, 0, .04), (0, 0, .10)], .02, 6, 'aurum')]).mv(x, y, z)
def grasstuft(r, n, L):
    """a bushy handful of ribbon blades that rise, bend over and hang; both faces, folded along the middle"""
    o = []; u = np.linspace(0, 1, 6); W = .0125 * np.interp(u, [0, .35, .8, 1], [.8, 1, .62, .03])
    for i in range(n):
        a = 2 * np.pi * (i * .618 + r.uniform(-.1, .1)); H = L * r.uniform(.12, .27); R = L * r.uniform(.10, .30); d = np.array([math.cos(a), math.sin(a)]); sd = np.array([-d[1], d[0]]); b0 = d * r.uniform(0, .07) * L; P = np.c_[b0 + d * (R * u ** 1.4)[:, None], H * np.sin(np.pi * np.minimum(u * .84, 1)) ** .8]; w = lambda k, z: P + np.c_[sd * (W * k)[:, None], np.full(6, z)]; g = grid(np.stack([w(-1, .004), w(0, 0), w(1, .004)], 1), 'silk'); c = (hexc('#1f6b50'), hexc('#43a071'), hexc('#8fce8c'), hexc('#dcebac')); o += [paint(g, *c, by=np.repeat(u, 3)), paint(g.mv(0, 0, -.0006).flip(), *c, by=np.repeat(u, 3))]
    return join(o)
@neo('Ground_Grass')
def g_gg(st):
    """a meadow combed by the wind: green furrows curl over it, soft grass bends over in their hollows, gold flowers stand between; repeats every 16 m"""
    wv = lambda x, y: 8 * per(x, y, 16, 16, 41, (1, 2), 1.2) + 2 * np.pi * (x + 2 * y) / 16 * 3; h = lambda x, y: .13 * per(x, y, 16, 16, 42, (1, 2)) + .045 * np.sin(wv(x, y)); o = [field(-8, 8, -8, 8, (.08, .32, 1)[min(st.lod, 2)], h, 'silk', lambda x, y: ramp3((hexc('#1b6e4c'), hexc('#2f8a5c'), hexc('#4ba46c'), hexc('#74bd7c'), hexc('#cfe3a4')), .30 + .22 * np.sin(wv(x, y) - .4) + .14 * per(x, y, 16, 16, 43, (1, 2, 3)) + .34 * sstep(.62, 1., np.sin(wv(x, y)))))]; r = np.random.default_rng(44)
    T = [grasstuft(r, n, L) for n, L in ((11, 1.), (9, 1.2), (12, .85), (10, 1.05))]; p = r.uniform(-7.75, 7.75, (4200, 2)); s = np.sin(wv(*p.T)); gr = np.hypot(wv(p[:, 0] + .05, p[:, 1]) - wv(p[:, 0] - .05, p[:, 1]), wv(p[:, 0], p[:, 1] + .05) - wv(p[:, 0], p[:, 1] - .05)) / .1; still = (gr < 1.15) & (s < .97); p = np.r_[p[(s < .55 - .9 * r.random(len(p)) ** 2.2) & ~still][:1430], p[still][:130]]
    for i, t in enumerate(T): q = p[i::4]; k = r.uniform(.55, 1.35, len(q)); o.append(arr(t, np.stack([rotm('z', a) for a in r.uniform(0, 360, len(q))]), np.c_[q, h(*q.T) - .01], np.c_[k, k, k * r.uniform(.8, 1.15, len(q))], tint=1 + r.uniform(-.16, .20, (len(q), 1)) * np.ones(3)))
    c = r.uniform(-7.2, 7.2, (15, 2)); f = np.concatenate([a + r.normal(0, .42, (6, 2)) for a in c]); f = np.clip(f, -7.8, 7.8); fl = join([ring_of(join([paint(q_, SAFF, CREAM, IVORY, by=np.repeat([0, .4, .8, 1.], 3)) for q_ in (lambda g_: (g_, g_.mv(0, 0, -.0008).flip()))(grid(np.array([[(k * w, -y, z + .004 * abs(k)) for k in (-1, 0, 1)] for y, z, w in ((.008, .110, .006), (.026, .124, .016), (.044, .128, .014), (.058, .125, .001))]), 'glaze'))]), 5), revolve([(.012, .108), (.012, .122), (.002, .128)], 10, m='aurum'), tube([(0, 0, -.02), (.01, 0, .06), (0, 0, .112)], .004, 5, 'celadon').tint(lin(TEAL))]).sc(1.7); o.append(arr(fl, np.stack([rotm('z', a) for a in r.uniform(0, 360, len(f))]), np.c_[f, h(*f.T)], r.uniform(.8, 1.5, (len(f), 1)) * np.ones(3))); return join(o)
@neo('Ground_Forest')
def g_gf(st):
    """forest floor at dusk: a dark mulberry carpet, fallen petals of coral, saffron and cream lie on it; repeats every 16 m"""
    h = lambda x, y: .22 * per(x, y, 16, 16, 51, (1, 2, 3), 1.1); o = [field(-8, 8, -8, 8, (.25, .5, 1)[min(st.lod, 2)], h, 'silk', lambda x, y: ramp3((hexc('#35203a'), hexc('#4a2a48'), hexc('#6a4468'), hexc('#7d5a78')), .5 + .5 * per(x, y, 16, 16, 52, (1, 2, 3))) * (1 - (mo := sstep(.18, .62, per(x, y, 16, 16, 58, (1, 2, 4))))[..., None]) + np.array(lin(hexc('#3f7f6c'))) * mo[..., None])]; r = np.random.default_rng(53)
    for c, n in (((LACQ, CORAL), 560), ((SAFF, CREAM), 330), ((CORAL, BLUSH), 520), ((TEAL, CELADON), 200)):
        lf_ = petal([(0, -.13, .02), (0, -.04, .045), (0, .06, .045), (0, .15, .015)], [.012, .062, .055, .004], 34, nu=7, nv=5, t=.005, out_=c, in_=c, rim=.0045, rn=4, bead=False, folds=1); p = r.uniform(-7.8, 7.8, (n, 2)); p = p[(per(p[:, 0], p[:, 1], 16, 16, 54, (2, 3)) > .12) | (r.random(len(p)) < .09)]; o.append(arr(lf_, np.stack([rotm('z', a) @ rotm('x', b) @ rotm('y', d) for a, b, d in zip(r.uniform(0, 360, len(p)), r.normal(0, 14, len(p)), r.normal(0, 18, len(p)))]), np.c_[p, h(*p.T) + .004], r.uniform(.7, 1.7, (len(p), 1)) * np.ones(3)))
    return join(o)
@neo('Plaza_Paver')
def g_pp(st):
    """eight metres of square: an open umbrella seen from above, thirty-two ribs, petals between them; laid side by side they become a field of umbrellas"""
    z = lambda x, y: 0 * np.asarray(x); o = [field(-4, 4, -4, 4, .5, z, 'glaze', lambda x, y: ramp3((hexc('#d99a7e'), BLUSH, CREAM), .5 + .3 * np.cos(np.hypot(x, y) * 1.6))), paint(box(8, 8, .08, 0, 'glaze', True).mv(0, 0, -.085), PLUM, PLUM)]; P = lambda a, r: (r * math.sin(a), r * math.cos(a))
    for n, r0, r1, w, col, off in ((16, 2.42, 3.80, .42, (LACQ, CORAL, BLUSH), .5), (16, 1.62, 2.72, .27, (hexc('#c9806a'), BLUSH, IVORY), 0), (12, .44, 1.30, .185, (TEAL, CELADON, CREAM), .5)): o += [inlay(P(a, r0), P(a, r1), w, z, col, nu=26, nv=9, h=.010, wide=.60, rim=.012) for a in (np.arange(n) + off) * 2 * np.pi / n]
    t = np.linspace(0, 2 * np.pi, 129); o += [goldline(np.c_[R * np.cos(t), R * np.sin(t)], z, .015) for R in (3.90, 1.46, .40)] + [paint(revolve([(.38, .0), (.34, .02), (.004, .032)], 60, m='glaze', cap=False), hexc('#c08a78'), hexc('#d9a79a'))]
    for q in range(4): o.append(join([inlay((2.92, 2.92), (3.90, 3.90), .24, z, (TEAL, CELADON), nu=18, wide=.4), inlay((3.35, 2.55), (3.93, 2.98), .13, z, (TEAL, CELADON), nu=14, rim=.009), inlay((2.55, 3.35), (2.98, 3.93), .13, z, (TEAL, CELADON), nu=14, rim=.009)]).rot('z', 90 * q))
    return join(o)
