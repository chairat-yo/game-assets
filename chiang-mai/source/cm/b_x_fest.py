"""festival things as they really hang: rows of lanterns that nobody sorted, umbrellas on two cords under a cable; and the flat plywood letters of the Mon Jam frame. Normal and horror"""
import numpy as np, math, json, os
from .geo import *
from .assets import asset, REG
from .a_props import A3, RG, sin, cos, pi, bx, wire, ringt, turn, bolt
from .b_props import khom, saumb, hc
from .b_props import fin as pfin
from . import b_village as BV
G_ = 'Festival and craft'
# ------------------------------------------------------------------ letters sawn from a board
def sawn(L, d, m, edge=(1, 1, 1), rows=3):
    """board of thickness d cut along the loops L ([x, z] outlines, holes included, even-odd rule), front at y = -d/2: two flat faces and a straight sawn edge with the layers of the plywood"""
    L = [A3(q, float) for q in L]; E = np.concatenate([np.concatenate([q, np.roll(q, -1, 0)], 1) for q in L]); zs = np.unique(np.round(np.concatenate([q[:, 1] for q in L]), 5)); zs = zs[np.r_[True, np.diff(zs) > 4e-4]]; V, F = [], []; xa = lambda e, z: e[:, 0] + (z - e[:, 1]) / (e[:, 3] - e[:, 1]) * (e[:, 2] - e[:, 0])
    for a, b in zip(zs[:-1], zs[1:]):
        c = (a + b) / 2; e = E[(np.minimum(E[:, 1], E[:, 3]) < c) & (np.maximum(E[:, 1], E[:, 3]) > c)]; e = e[np.argsort(xa(e, c))]; x0, x1 = [np.clip(xa(e, z), np.minimum(e[:, 0], e[:, 2]), np.maximum(e[:, 0], e[:, 2])) for z in (a, b)]
        for i in range(0, len(e) - 1, 2): n = len(V); V += [(x0[i], a), (x0[i + 1], a), (x1[i + 1], b), (x1[i], b)]; F.append((n, n + 1, n + 2, n + 3))
    V, F = A3(V, float), A3(F); uv = V[F]; q = Part(np.c_[V[:, 0], np.full(len(V), -d / 2), V[:, 1]], F, uv, mid(m)); o = [q, q.cp(v=q.v + [0, d, 0]).flip()]; ar = lambda p: .5 * float((p[:, 0] * np.roll(p[:, 1], -1) - np.roll(p[:, 0], -1) * p[:, 1]).sum())
    for i, p in enumerate(L):
        ins = sum(((np.minimum(k[:, 1], np.roll(k[:, 1], -1)) <= p[0, 1]) & (np.maximum(k[:, 1], np.roll(k[:, 1], -1)) > p[0, 1]) & (k[:, 0] + (p[0, 1] - k[:, 1]) / np.where(np.roll(k[:, 1], -1) == k[:, 1], 1e-9, np.roll(k[:, 1], -1) - k[:, 1]) * (np.roll(k[:, 0], -1) - k[:, 0]) > p[0, 0])).sum() for j, k in enumerate(L) if j != i) % 2
        r = p if (ar(p) > 0) != bool(ins) else p[::-1]; r = np.r_[r, r[:1]]; s = np.r_[0, np.linalg.norm(np.diff(r, axis=0), axis=1).cumsum()]
        for j in range(rows):
            y0, y1 = [-d / 2 + d * t / rows for t in (j, j + 1)]; P = np.stack([np.c_[r[:, 0], np.full(len(r), y), r[:, 1]] for y in (y0, y1)]); g = grid(P, m, np.stack([np.stack([s, np.full(len(s), y)], 1) for y in (y0, y1)])); N = np.c_[np.gradient(r[:, 1]), 0 * s, -np.gradient(r[:, 0])]
            g = g if (normals(g) * np.concatenate([N, N])).sum() > 0 else g.flip(); o.append(g.tint(1. if j % 2 == 0 and rows > 1 else A3(edge) * .3 + .7))
    return join(o)
def smoothed(q, turn=38):
    """one more point between every two, on the curve where the outline bends, on the line where it is straight; sharp corners stay"""
    a, c = q - np.roll(q, 1, 0), np.roll(q, -1, 0) - q; t = np.degrees(np.abs(np.arctan2(a[:, 0] * c[:, 1] - a[:, 1] * c[:, 0], (a * c).sum(1)))); sh = t > turn; n = len(q); o = []
    for i in range(n):
        j = (i + 1) % n; p0, p1, p2, p3 = q[i - 1], q[i], q[j], q[(j + 1) % n]; p0 = p1 * 2 - p2 if sh[i] else p0; p3 = p2 * 2 - p1 if sh[j] else p3; o.append(p1); L = np.linalg.norm(p2 - p1)
        if (t[i] > 5 and not sh[i]) or (t[j] > 5 and not sh[j]): m0, m1 = [(b - a_) / max(np.linalg.norm(b - a_), 1e-9) * L for a_, b in ((p0, p2), (p1, p3))]; o.append((p1 + p2) / 2 + (m0 - m1) / 8)
    return A3(o)
def plyword(w, W_, d, y, z, m='paint', t=(1, 1, 1)):
    """the word Mon Jam: every letter one flat piece of plywood, painted, standing on the beam at z, held by steel angles behind its feet; the tone marks ride on a flat strip of steel"""
    st = w.st; H = st.k == 'H'; J = json.load(open(os.path.join(os.path.dirname(os.path.abspath(__file__)), 'data', 'monjam_letters.json'))); J = J if isinstance(J, list) else list(J.values()); L = [smoothed(A3(q, float), 38 if i < 9 else 70) * W_ if st.lod == 0 else A3(q, float) * W_ for i, q in enumerate(J)]; outer, holes = L[:9], L[9:]; g = RG(44); t = A3(t, float); LETTERS = ((2,), (3,), (4,), (7, 8), (5,), (6,))
    thin_ = lambda q: q if st.lod == 0 or len(q) < 12 else q[::2] if st.lod == 1 else q[::3]; inside = lambda q, h: (q[:, 0].min() < h[:, 0].mean() < q[:, 0].max()) and (q[:, 1].min() < h[:, 1].mean() < q[:, 1].max()); base = min(q[:, 1].min() for q in outer[2:]); yl = y - .030; steel = A3((.62, .60, .56)) if not H else A3((.34, .20, .12))
    def paint(p, i, foot):
        zz = np.clip((p.v[:, 2] - foot) / .10, 0, 1)[:, None]; n = vnoise(p.v * [9., 1, 5.], 1., 70 + i, 3)[:, None]; k = st.pick(.30, .55, .2) * (1 - zz) ** 2 + st.pick(.05, .20, 0) * np.clip(n + .1, 0, 1); c = t * (.97 + .05 * g.random()); return p.cp(c=p.c * (c * (1 - k) + c * A3((.52, .43, .31)) * k))
    for i, ks in enumerate(LETTERS):
        pc = [thin_(outer[k]) for k in ks]; hs = [thin_(h) for h in holes if any(inside(outer[k], h) for k in ks)] if st.lod < 2 else []; lo = min(outer[k][:, 1].min() for k in ks); p = sawn(pc + hs, d, m, (.80, .70, .54) if not H else (.55, .44, .32), 1); x0 = np.concatenate(pc)[:, 0]; cx = (x0.min() + x0.max()) / 2; fx = []
        for k in ks:                                                            # where the letter stands: the middle of each foot
            q = outer[k]; e = np.concatenate([q, np.roll(q, -1, 0)], 1); zc = q[:, 1].min() + .030; e = e[(np.minimum(e[:, 1], e[:, 3]) < zc) & (np.maximum(e[:, 1], e[:, 3]) > zc)]; xs = np.sort(e[:, 0] + (zc - e[:, 1]) / (e[:, 3] - e[:, 1]) * (e[:, 2] - e[:, 0])); fx += [(xs[j] + xs[j + 1]) / 2 for j in range(0, len(xs) - 1, 2)]
        fx = fx if len(fx) < 3 else [fx[0], fx[-1]]; mark = 0 if i == 1 else 1 if i == 4 else None; q = [paint(p.mv(0, 0, -lo), i, 0)]
        if mark is not None:                                                    # which mark stands over this letter
            tm = outer[mark]; mc = tm.mean(0); tp = max(outer[k][:, 1].max() for k in ks)
            if not (H and mark == 1): q.append(paint(sawn([thin_(tm)], d, m, (.80, .70, .54) if not H else (.55, .44, .32), 1).mv(0, 0, -lo), i + 9, -1.))
        if st.lod < 2:
            for x in fx:
                q += [bx(st, .066, .003, .040, .0006, 'steel').tint(steel).mv(x, d / 2 + .0018, .0215), bx(st, .066, .052, .003, .0006, 'steel').tint(steel).mv(x, d / 2 + .028, .0018)]
                if st.lod == 0: q += [bolt(st, .0062, .0045).rot('x', -90).tint(steel).mv(x + sx * .022, d / 2 + .0034, .024) for sx in (-1, 1)] + [bolt(st, .0062, .004).tint(steel).mv(x, d / 2 + .040, .0034)] + [turn(st, [(.0078, 0), (.0074, .0012), (.0050, .0026), (.0006, .0030)], 9, 'steel', 0).rot('x', 90).tint(steel * 1.15).mv(x + sx * .022, -d / 2, .024 + .003 * sx) for sx in (-1, 1)]
        p = join(q)
        if H and i == 2: p = p.mv(-x0.max(), 0, 0).rot('x', -7).rot('y', 4.5).mv(x0.max(), 0, .0)                                                   # one letter has come loose on one side
        w.add(p.mv(0, yl, z - .002))
    for k, i in ((0, 1), (1, 4)):                                               # the strip of steel that carries a tone mark, from the letter below
        if H and k == 1: continue
        tm = outer[k]; x = float(tm[:, 0].mean()); ks = LETTERS[i]; lo = min(outer[j][:, 1].min() for j in ks); z1 = float(tm[:, 1].max()) - lo - .012; under = np.concatenate([outer[j] for j in ks]); near = np.abs(under[:, 0] - x) < .06; zt = float(under[near, 1].max() if near.any() else under[:, 1].max()) - lo; w.add(bx(st, .018, .003, z1 - zt + .060, 0, 'steel').tint(t * .80).mv(x, yl + d / 2 + .0018, z + (z1 + zt - .060) / 2))
    return (max(q[:, 1].max() for q in outer) - base)
_mj = REG['MonJam_SignFrame']['fn']
@asset('MonJam_SignFrame', 'Mon Jam', 'กรอบชมวิวม่อนแจ่ม')
def monjamsign(st):
    """the frame of b_village with flat sawn letters in place of the round ones"""
    old = BV.bigword; zt = .55 + 2.15 + .20 * 1. - .22
    def new(w, W_, d, y, z, m='paint', t=(1, 1, 1)): return plyword(w, W_, .030, y, .55 + 2.15 + .20 * w.th - .22, m, t)
    BV.bigword = new
    try: return _mj(st)
    finally: BV.bigword = old
# ------------------------------------------------------------------ rows of lanterns
PINK, RED_, CREAM_, ORAN, GOLD_, VIOL, AQUA, GRAS, ROSE, WHIT, LEMO, INDI = '#c23a86', '#b8242a', '#e2dccd', '#d0641e', '#d6a81e', '#8a5cb0', '#3f94b4', '#6fa032', '#ef6fa5', '#f4f1e8', '#f2c21a', '#3a4fa0'
ROWS = dict(A=(GOLD_, PINK, CREAM_, CREAM_, GRAS, RED_, ORAN, VIOL, PINK, AQUA, RED_, LEMO, CREAM_), B=(RED_, AQUA, ROSE, GOLD_, VIOL, WHIT, ORAN, GRAS, RED_, RED_, LEMO, PINK, VIOL), C=(RED_, CREAM_, CREAM_, RED_, CREAM_, RED_, RED_, CREAM_, RED_, CREAM_, RED_, CREAM_, CREAM_), D=(LEMO, ROSE, LEMO, LEMO, ROSE, LEMO, ROSE, ROSE, LEMO, LEMO, ROSE, LEMO, ROSE))
def lanternrow(st, key, seed):
    """photos (Yi Peng rows over the lanes of the old town): khoms of three sizes on one sagging cable, hung in no order, each turned a little, some have lost their tail"""
    H = st.k == 'H'; g = RG(seed); L = 6.; sag = .20 if not H else .62; n = 13; X = np.linspace(-L / 2, L / 2, 40 >> st.lod); zf = lambda x: -sag * (1 - (2 * x / L) ** 2) + (0 if not H else -.10 * sin(x * 2.1)); o = [wire(np.c_[X, 0 * X, zf(X)], .0032, st.n(6, 3), 'rubber')]; C = ROWS[key]; sz = g.permutation([.108] * 4 + [.128] * 6 + [.148] * 3); bare = set(g.permutation(n)[:3].tolist()); gone = {'A': (4, 7, 11), 'B': (2, 8), 'C': (5, 6, 10), 'D': (1, 9, 12)}[key]
    xs = -L / 2 + (np.arange(n) + .5) * L / n; xs = xs + g.uniform(-.045, .045, n) * (np.r_[sz[1:], .1] + sz < .27)
    for i, x in enumerate(xs):
        if H and i in gone: o.append(wire([(x, 0, zf(x)), (x + .01, .01, zf(x) - .14)], .0014, 4, 'cottoncloth')); continue
        R = float(sz[i]); drop_ = float(g.uniform(.025, .075)); q = khom(st, R, C[i], None, not H, i + seed, .04 if i in bare else 2.6 * float(g.uniform(.86, 1.08)), i not in bare, i % 2, lost=(i % 5, 7 + i % 4, 14) if H else ()).rot('z', 22.5 * (i % 2) + float(g.uniform(-10, 10))).rot('y', st.pick(2.2, 5, 0) * float(g.uniform(-1, 1))).mv(0, 0, -R * 2.2 - drop_)
        o += [q.mv(x, 0, zf(x)), wire([(x, 0, zf(x)), (x, 0, zf(x) - drop_ - .005)], .0011, 4, 'cottoncloth').tint(hc(st, '#b8b09c'))]
        if not st.lod: o.append(ringt(st, .0060, .0016, 'rubber', 8, 4, ax='y').mv(x, 0, zf(x)))
    for s in (-1, 1):                                                           # the ends of the module: cable doubled back with two clamps round a thimble, an open steel hook, a short plumb end left over
        e, z = s * L / 2, float(zf(s * L / 2)); o.append(ringt(st, .013, .0032, 'steel', 14, 5, ax='y').mv(e + s * .012, 0, z)); o.append(wire(catmull(A3([(e + s * .018, 0, z - .012), (e + s * .040, 0, z - .006), (e + s * .046, 0, z + .014), (e + s * .030, 0, z + .032), (e + s * .030, 0, z + .070)]), 4), .0036, 6 if not st.lod else 4, 'steel'))
        if st.lod < 2: o += [bx(st, .014, .012, .016, .002, 'steel').mv(e - s * q_, 0, z + (zf(e - s * q_) - z) - .002) for q_ in (.030, .062)] + [wire(catmull(A3([(e - s * .01, .004, z), (e - s * .035, .006, z - .008), (e - s * .075, .007, zf(e - s * .075) - .010), (e - s * .088, .006, z - .03), (e - s * .084, .008, z - .075), (e - s * .095, .004, z - .10)]), 4), .0028, 5, 'rubber')]
    return pfin(st, join(o), 73, 0, (0, 0), 2, .5, drop=False, dust=0)
def _row(name, key, seed, thai):
    @asset(name, G_, thai, hang=True, module='6 m along x')
    def f(st): return lanternrow(st, key, seed)
_row('LanternString', 'A', 11, 'สายโคมล้านนา'); _row('LanternString_B', 'B', 27, 'สายโคมล้านนา ข'); _row('LanternString_C', 'C', 35, 'สายโคมล้านนา ค (แดงขาว)'); _row('LanternString_D', 'D', 52, 'สายโคมล้านนา ง (เหลืองชมพู)')
# ------------------------------------------------------------------ umbrellas over the street
@asset('BoSangUmbrella_C', G_, 'ร่มบ่อสร้างแขวน', hang=True)
def bosangc(st):
    """five umbrellas under a cable, as over the lanes of Bo Sang: each hangs on two short cords knotted round the cable. The cable piece follows the sag of the long one (z = .013 x^2) and lies inside it"""
    H = st.k == 'H'; zc = lambda x: .0129 * np.asarray(x, float) ** 2; X = np.linspace(-1.10, 1.10, (15, 7, 3)[st.lod]); o = [wire(np.c_[X, 0 * X, zc(X)], .0052, st.n(6, 3), 'rubber')]; cord = hc(st, '#c9bfa6'); co = lambda P, r=.0017: wire(P, r, 4 if not st.lod else 3, 'cottoncloth').tint(cord)
    for i, (x, d, R, op, c, a) in enumerate(((-.80, .16, .30, 1., 2, 14), (-.30, .46, .36, 1., 1, -8), (.20, .12, .28, 1., 3, 5), (.62, .52, .36, 1., 0, 10), (.93, .10, .24, .55, 2, -6))):
        if H and i == 2: o.append(co([(x - .07, 0, float(zc(x - .07))), (x - .062, .004, -.10), (x - .066, .010, -.21)])); continue
        top = -.10 - d * .72; sp = .055 + .05 * (d > .3); o.append(saumb(st, R, op, c, R * 1.30, i, 28, fringe=.040 if i in (1, 2, 3) else 0.).rot('x', a * .8).rot('y', a * st.pick(.35, 1.6, .3)).mv(x, 0, top - .05)); knot = A3([x, 0, top - .035])
        for s in (-1, 1):
            xs = x + s * sp; q = A3([xs, 0, float(zc(xs))]); o.append(co([q, q * .5 + knot * .5 + [s * .006, .002, 0], knot]))
            if st.lod < 2: o += [ringt(st, .0118, .0021, 'cottoncloth', 9, 4, ax='x').tint(cord).mv(*(q + [dx, 0, 0])) for dx in ((-.0035, .0035) if not st.lod else (0,))] + ([co(catmull(A3([q + [0, -.011, -.004], q + [s * .012, -.016, -.030], q + [s * .010, -.012, -.030 - .035 * (1 + (i + s) % 3)]]), 3), .0014)] if not st.lod else [])
        if not st.lod: o.append(turn(st, [(.0008, -.010), (.0052, -.006), (.0058, 0), (.0040, .006), (.0008, .010)], 9, 'cottoncloth', 0).tint(cord).mv(*knot))
    return pfin(st, join(o), 81, .004, (0, 3), 3, .5, drop=False, dust=0)
