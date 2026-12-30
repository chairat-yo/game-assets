"""Street set rebuilt from photographs, part 5: the corner house, power poles with their cables, street lamps, signals, signs and pavement furniture."""
import numpy as np, math
from .geo import *
from . import kit as K
from .assets import asset
from .a_props import A3, RG, sin, cos, pi, bx, rd, rr, ringt, pipe, rod, wire, turn, ball, both, soft, slab, cutslab, agree, tuft, ivy2 as ivy, blade, plate, bolt
from .a_city import vines
from .b_street import lin, paint, mark, mark_on, ruv, asp, stool, verts_of
from .b_street3 import T3, prune, steps, wall, bar, agree_box, weather, flakes, base, room, leaf, casements, grille, foldgate, roller, corr, airco, spools, cables, meters, tank, aerial, dish, shirt, laundry, potplant, shelf, crate, sack, tube, cloth_banner, agree_z, _round
from .b_street4 import face, rect_z, turn_side, sheet, ragged, tiles, coping, boards, drops, backside, breeze, yz
# ------------------------------------------------------------------ corner house
RC, UA = 5., 5. * pi / 2; UE = 5. + UA + 5.                                      # radius of the corner, length of its arc, length of the whole front
def bend(p):
    """front drawn flat (x = way along the street, -y = towards the street) laid round the corner: 5 m along -y, a quarter circle of 5 m, 5 m along +x"""
    v = p.v; u, d = v[:, 0], -v[:, 1]; a = np.clip((u - 5) / RC, 0, pi / 2) - pi / 2; X = np.where(u < 5, u - 5, np.where(u > 5 + UA, RC + d, (RC + d) * cos(a))); Y = np.where(u < 5, -RC - d, np.where(u > 5 + UA, u - 5 - UA, (RC + d) * sin(a))); return p.cp(v=np.stack([X, Y, v[:, 2]], 1))
def at_u(p, u, d=0.):
    """a stiff part (middle at the origin, front to -y) set on the front at u"""
    a = np.clip((u - 5) / RC, 0, pi / 2) * 180 / pi; q = bend(Part(A3([[u, -d, 0.]]), A3([[0, 0, 0, -1]]).astype(int))).v[0]; return p.rot('z', a).mv(*q)
def cbar(st, u0, u1, sec, m, c, sg=.13, jit=0., seed=0, r=.012, lines=(), amt=1.):
    """bar along the bent front, cut finely enough for the curve"""
    if st.lod == 2: X = steps(u0, u1, np.linspace(5, 5 + UA, 7), 99); p = join([bar(st, a, b, sec, m, c, sg, 0, seed, (i == 0, i == len(X) - 2), r) for i, (a, b) in enumerate(zip(X[:-1], X[1:]))])
    else: p = bar(st, u0, u1, sec, m, c, min(sg, .20), jit, seed, (1, 1), r)
    return bend(weather(st, p, lines, None, seed, amt))
def csheet(st, u0, u1, z0, z1, m, c, d=0., sg=(.13, .2), lines=(), damp=None, seed=0): return bend(weather(st, sheet(st, u0, u1, z0, z1, sg if st.lod < 2 else (.02, .2), m, c), lines, damp, seed).mv(0, -d, 0))
@asset('Shophouse_Corner', 'City', 'ตึกแถวหัวมุม')
def shophouse_corner(st):
    """What the photographs show (Commons: corner house of the 1970s on Chang Moi Road, two views)
    1 two storeys, the front runs round the corner in one large curve; everything horizontal: canopy, ribbon windows, parapet
    2 upper wall of the curve faced with white square tiles #dad8d0, 35 cm, dark joints, dull and streaked
    3 a rough parapet band #b9b2a2 stands out 40 cm over the wall and the windows, black runs from its top; the ends of the front stand flush with it and have rows of flat slots
    4 dark ribbon windows with steel bars, one on each street; white curls on the grille of the second one
    5 long concrete canopy round the corner, its edge and the ledge above it black with lichen
    6 mustard fascia #a9772e in panels, below it roller shutters between pale columns: some teal #3f9a86, some grey with oblong holes, faded posters
    7 rusty rail of bent pipe #7d4434 on the roof, a shed of grey corrugated sheet behind it"""
    H = st.k == 'H'; g = RG(41); o = []; add = o.append; white = lin('#d6d3c8') if not H else lin('#85816f'); pale = lin('#cfc8b6') if not H else lin('#7f7967'); lime = A3([.92, .88, .78]) if not H else A3([.52, .50, .42]); rust = lin('#7d4434') if not H else lin('#5a3a2c'); F1, zt = 3.95, 8.05; a5 = 5 + UA
    # ---- plinth, columns, shutters
    add(cbar(st, 0, UE, [(-.42, 0), (.40, 0), (.40, .14), (-.42, .14)], 'citycrete', A3([.95, .92, .86]), .16, .010, 3, .015, amt=.6)); C = [.20, 2.68, 5.10, 7.62, 10.13, 12.65, 15.15, UE - .20]
    for i, u in enumerate(C): add(at_u(weather(st, agree_box(st, 0, .10, .14, 2.86, .38, .34, 'cityrender', pale, seed=5 + i, jit=.006), (), .14, 6 + i), u)); add(at_u(flakes(st, -.17, .17, .2, 1.3, -.0708, 22, 9 + i), u))
    ps = [mark(st, f'P:poster{i}', w=w, c=(1, 1, 1) if not H else (.45, .43, .38)) for i, w in ((0, .28), (3, .30), (5, .26), (1, .24))]
    for i, (a, b) in enumerate(zip(C[:-1], C[1:])):
        A, B = (bend(Part(A3([[u, .16, 0.]]), A3([[0, 0, 0, -1]]).astype(int))).v[0] for u in (a, b)); L = np.linalg.norm(B - A) - .36; ang = math.degrees(math.atan2(B[1] - A[1], B[0] - A[0])); pl = lambda p: p.rot('z', ang).mv(*((A + B) / 2))
        teal = i in (0, 1, 2); c = lin('#3f9a86') if teal else lin('#8b8f8e'); c = c if not H else (c * .4 + lin('#6b5443') * .6); up = 1.45 if i == 5 else .15; sh = roller(st, -L / 2, L / 2, .14 + (up if i == 5 else 0), 2.84, c, 20 + i, .078, .012, 0. if not H else (.10, 0, .16, .05, .12, 0, .08)[i]); q = [weather(st, sh, [(-9, 9, 2.8, .5, .35)], None, 21 + i)]
        if not teal and st.lod == 0:                                              # oblong holes in the grey shutters
            zz = np.arange(.14 + (up if i == 5 else 0) + .30, 2.72, .078 * 1.0); X, Z = np.meshgrid(np.arange(-L / 2 + .14, L / 2 - .1, .155), zz); n = X.size; hq = face([[[-.052, 0, -.013], [.052, 0, -.013]], [[-.052, 0, .013], [.052, 0, .013]]], 'cityenamel', (0, -1, 0)); q.append(arr(hq, None, np.c_[X.ravel() + .078 * (np.arange(len(zz)) % 2)[:, None].repeat(X.shape[1], 1).ravel(), np.full(n, -.0135 if not H else -.02), Z.ravel()], None, np.broadcast_to(lin('#1b1b1a'), (n, 3)))) if not (H and i in (3, 4, 6)) else None
        if i == 5:                                                                # one shop still half open
            q += [face([[[-L / 2, 1.6, z], [L / 2, 1.6, z]] for z in (.15, 2.84)], 'cityrender', (0, -1, 0), lin('#6f6858')), shelf(st, L - .1, 1.9, 5, 30).tint((.55, .48, .42)).mv(0, 1.58, .15), rect_z(-L / 2, L / 2, 0, 1.6, .152, 'cityterrazzo', 1, (.6, .56, .5)), rect_z(-L / 2, L / 2, 0, 1.6, 2.8, 'cityrender', -1, lin('#8b8574')), tube(st, 1.2, True).mv(0, .8, 2.72)] + [face([[[s * L / 2, 0, z], [s * L / 2, 1.6, z]] for z in (.15, 2.84)], 'cityrender', (-s, 0, 0), lin('#7d7664')) for s in (-1, 1)] if st.lod < 2 else [face([[[-L / 2, .3, .15], [L / 2, .3, .15]], [[-L / 2, .3, 2.84], [L / 2, .3, 2.84]]], 'cityenamel', (0, -1, 0), lin('#1b1a16'))]
            if st.lod < 2: q += [crate(st, '#2f5f9a', 3).mv(-.6, .25, .15), crate(st, '#a8372c', 4).mv(-.6, .25, .405), sack(st, seed=5).mv(.45, .35, .15), stool(st, lin('#b3262c') if not H else lin('#6a4540')).mv(.75, -.25, .14)]
        if i in (1, 4, 6): q += [ps[j].rot('y', 3 * (j - 1)).mv(-L * .28 + .34 * k_, -.026, 1.45 + .06 * (j % 2)) for k_, j in enumerate(((0, 1), (2, 3), (1, 0))[(1, 4, 6).index(i)])]
        q = [p for p in q if p is not None]; add(pl(join(q))); add(pl(bx(st, L + .1, .30, .20, .008, 'cityrender').tint(pale * .9).mv(0, .05, 2.93)))
    # ---- mustard fascia in panels, canopy, ledge
    mu = lin('#b07a2c') if not H else lin('#6d5838'); add(cbar(st, 0, UE, [(-.06, 2.84), (.12, 2.84), (.12, 3.46), (-.06, 3.46)], 'cityenamel', mu, .20, .004, 30, .006, [(0, UE, 3.46, .3, .35)]))
    if st.lod < 2: X = np.arange(.45, UE - .2, .62); o += [at_u(bx(st, .014, .012, .60, 0, 'cityenamel').tint(mu * .45).mv(0, 0, 3.15), u, .064) for u in X]
    sg = [mark(st, 'A:' + k, h=.36, c=lin('#7a2a20') if not H else lin('#4b352c')) for k in ('s_pharm', 's_electric')]; lt = join(sg[:1]); add(at_u(lt.mv(0, 0, 3.15), 14.0, .075)); add(at_u(sg[1].mv(0, 0, 3.15), 3.6, .075))
    add(cbar(st, 0, UE, [(.10, 3.46), (-1.18, 3.55), (-1.24, 3.55), (-1.24, 3.73), (.10, 3.84)], 'limeold', lime * A3([.40, .39, .38]), .13, .014, 31, .016, [(0, UE, 3.74, .20, .95)])); add(cbar(st, 0, UE, [(.10, 3.95), (-.50, 3.95), (-.50, 4.08), (.10, 4.12)], 'limeold', lime * A3([.30, .30, .30]), .13, .014, 32, .014, [(0, UE, 4.1, .2, .95)])); add(csheet(st, 0, UE, 3.78, 3.98, 'cityrender', pale * .5, 0, (.2, .2)))
    # ---- upper storey: tiled wall, windows, flush ends, parapet band
    zw0, zw1, zb = 5.02, 6.84, 7.02; w1, w2 = (2.45, 4.95), (13.0, 15.7); tl = lambda a, b, z0, z1: (a, b, z0, z1)
    add(csheet(st, w1[0], w2[1], 4.05, zb + .02, 'cityrender', white * .42, -.001, (.2, .3)) if False else Part()); fields = [tl(w1[0], w1[1], 4.10, zw0), tl(w1[1], w2[0], 4.10, zb), tl(w2[0], w2[1], 4.10, zw0), tl(w1[0], w1[1], zw1, zb), tl(w2[0], w2[1], zw1, zb)]
    for a, b, z0, z1 in fields:
        add(csheet(st, a, b, z0, z1 + .02, 'cityrender', white * (.40 if st.lod < 2 else .85), 0, (.2, .3)))
        if st.lod < 2 and z1 - z0 > .3:
            p = .345; nx, nz_ = max(1, round((b - a) / p)), max(1, round((z1 - z0) / p)); px, pz = (b - a) / nx, (z1 - z0) / nz_; X, Z = np.meshgrid(a + px * (np.arange(nx) + .5), z0 + pz * (np.arange(nz_) + .5)); n = X.size; T = np.c_[X.ravel(), np.full(n, -.005), Z.ravel()]; v = vnoise(T, .55, 7, 3); k = (g.random(n) > .012) if not H else (v < .28) & (g.random(n) > .05); u_ = box(px - .008, .012, pz - .008, .002 if not st.lod else 0, 'ceramic'); t = white * 1.05 * (.88 + .16 * g.random((n, 1))) * (1 - .22 * np.clip(v, 0, 1)[:, None]); q = arr(u_, None, T[k], None, t[k], RG(12).random((int(k.sum()), 2))); add(bend(weather(st, q, [(a, b, zb, 1.6, .55)], None, 33, 1.1)))
    fr = lin('#4a4f50') if not H else lin('#4a382c')
    for i, (a, b) in enumerate((w1, w2)):                                         # ribbon windows lie on the straight parts
        kd = {0: 6, 1: 5, 2: 7, 3: 6} if not H else {0: 'shard', 1: 6, 2: 'none', 3: 'shard'}; q = [casements(st, a, zw0, b, zw1, 4, fr, 40 + i, {1: 30} if i == 0 else {}, kd, y=.10), face([[[a, 0, zw1], [b, 0, zw1]], [[a, .16, zw1], [b, .16, zw1]]], 'cityrender', (0, 0, -1), white * .7), face([[[a, 0, zw0], [b, 0, zw0]], [[a, .16, zw0], [b, .16, zw0]]], 'cityrender', (0, 0, 1), white * .8)] + [face([[[x, 0, z], [x, .16, z]] for z in (zw0, zw1)], 'cityrender', (s, 0, 0), white * .75) for x, s in ((a, 1), (b, -1))]; q.append(grille(st, a + .03, zw0 + .03, b - .03, zw1 - .03, 'bars', c=(.04, .04, .042), y=.02, s=.15))
        if i == 1 and st.lod < 2: q += [ringt(st, .15, .012, 'stpaint', 16, 5, 0, 180).rot('x', 90).tint(white).mv(x, .0, zw1 - .40) for x in np.arange(a + .22, b - .1, .325)] + [ringt(st, .055, .010, 'stpaint', 12, 4).rot('x', 90).tint(white).mv(x, .0, zw1 - .31) for x in np.arange(a + .22, b - .1, .325)] + [rod(st, (x, .0, zw1 - .40), (x, .0, zw1 - .62), .010, 'stpaint', 5).tint(white) for x in np.arange(a + .22 - .1625, b, .325)]
        add(bend(join(q)))
    d1 = .36
    for j, (a, b, fl) in enumerate(((.012, w1[0], 0), (w2[1], UE - .012, 1))):     # flush end blocks with flat slots
        hs = [(a + .22, z, b - .22, z + .17) for z in (4.62, 5.20, 5.78, 6.36)]; q = weather(st, wall(st, a, b, 4.10, zb + .02, hs, .16, c=white * [.97, .95, .90], rc=white * .6, sg=(.13, .2)), [(a, b, zb, 1.4, .8)] + [(h[0], h[2], h[1], .3, .5) for h in hs], None, 44 + j); add(bend(q.mv(0, -d1, 0))); add(bend(join([face([[[h[0], .158, z], [h[2], .158, z]] for z in (h[1], h[3])], 'cityenamel', (0, -1, 0), lin('#16171a')) for h in hs]).mv(0, -d1, 0))); xs = b if j == 0 else a; add(bend(face([[[xs, -d1, z], [xs, .02, z]] for z in (4.10, zb)], 'cityrender', (1 if j == 0 else -1, 0, 0), white * .8))); add(bend(rect_z(a, b, -d1, .02, 4.105, 'cityrender', -1, white * .6)))
    add(cbar(st, 0.012, UE - .012, [(-.40, zb), (.14, zb), (.14, zt), (-.40, zt)], 'limeold', lime * A3([1.0, .97, .92]), .13, .012, 45, .016, [(0, UE, zt, .75, .9)])); add(cbar(st, 0.012, UE - .012, [(-.44, zt - .02), (.18, zt - .02), (.18, zt + .07), (-.44, zt + .07)], 'limeold', lime * .42, .13, .010, 46, .012))
    # ---- rail on the roof, slab, shed, tank
    zr = zt + .62
    if st.lod < 2 or not H:
        U = np.linspace(.9, UE - .6, T3(st, (64, 24, 11))); U = U if not H else U[: int(len(U) * .62)]; L_ = bend(Part(np.c_[U, np.full(len(U), .02), np.full(len(U), zr) + .02 * np.sin(U * 1.3)], A3([[0, 0, 0, -1]]).astype(int))).v; add(wire(L_, .024, st.n(8, 4), 'metal').tint(rust)); X = np.arange(1.0, UE - .6, 1.55); X = X if not H else X[X < U[-1]]; o += [at_u(rod(st, (0, 0, zt), (0, 0, zr), .018, 'metal', 6).tint(rust * .9), u, -.02) for u in X]
    n = T3(st, (25, 13, 7)); A = np.linspace(-pi / 2, 0, n); plan = np.r_[[(-RC + .02, RC - .02), (-RC + .02, -RC + .1)], np.c_[(RC - .1) * cos(A), (RC - .1) * sin(A)], [(RC - .1, RC - .02)]]; add(agree(ngon(np.c_[plan, np.full(len(plan), 7.36)], 'citycrete'), (0, 0, 1)).tint((.72, .70, .62) if not H else (.42, .44, .34)))
    sc = lin('#8f938f') if not H else lin('#6a5a4c'); sx0, sx1, sy0, sy1, h0, h1 = .6, 4.2, 1.2, 4.6, 10.3, 9.3; pan = lambda w, h: corr(st, 0, w, [(0, h), (0, 0)], sc, seed=int(w * 10), rusty=.30 if not H else .55, m='zinc', under=True); W_ = sx1 - sx0; D_ = sy1 - sy0
    add(pan(W_, h0 - 7.36).mv(sx0, sy0, 7.36)); add(pan(D_, h1 - 7.36).rot('z', 90).mv(sx1, sy0, 7.36)); add(pan(D_, h1 - 7.36).rot('z', -90).mv(sx0, sy1, 7.36)); add(pan(W_, h1 - 7.36).rot('z', 180).mv(sx1, sy1, 7.36)); add(corr(st, sx0 - .15, sx1 + .15, [(sy1 + .2, h1 - .06), (sy0 - .3, h0 + .1)][::-1], sc, seed=51, rusty=.35, m='zinc', lost=() if not H else (1,)))
    for x, s in ((sx0, -1), (sx1, 1)): t = Part(A3([[x, sy0, h1], [x, sy1, h1], [x, sy0, h0]]), A3([[0, 1, 2, -1]]).astype(int), None, mid('zinc')).tint(sc * .8); add(agree(t, (s, 0, 0))); add(agree(t.cp(), (-s, 0, 0)).mv(-s * .01, 0, 0))
    if st.lod < 2: add(tank(st, .55, 1.3).mv(-2.6, 2.6, 7.37)); add(aerial(st, 2.6).mv(-3.6, -1.2, 7.37)); o += [airco(st, i).rot('z', 180 * (i % 2)).mv(-1.4 + 1.1 * i, .4, 7.62) for i in range(2)]
    # ---- party side, back
    for a_, b_, N in (((-RC + .19, -RC), (-RC + .19, RC), (1, 0, 0)), ((-RC, RC - .19), (RC, RC - .19), (0, -1, 0))): add(face([[[*a_, z], [*b_, z]] for z in (7.34, zt)], 'cityrender', N, pale * .8))
    cp = lambda L: bar(st, 0, L, [(-.012, zt - .04), (.20, zt - .04), (.20, zt + .05), (-.012, zt + .05)], 'limeold', lime * .5, .3, .006, 47); add(cp(10).rot('z', -90).mv(-RC + .012, RC, 0)); add(cp(10).rot('z', 180).mv(RC, RC - .012, 0))
    bc = lin('#a8a292') if not H else lin('#6f6a59'); hs = [(1.2, 4.75, 2.4, 6.0), (5.0, 4.75, 6.2, 6.0)]; w_ = weather(st, wall(st, 0, 10, 0, zt, (), .1, c=bc * 1.1, sg=(.32, .4)), [(0, 10, zt, 2.4, .85), (0, 10, 3.9, 1., .4)], .0, 60); add(w_.rot('z', -90).mv(-RC + .012, RC, 0)); hb = [(1.0, .10, 1.9, 2.15), (3.0, 1.1, 4.4, 2.2), (6.2, .10, 7.1, 2.15), (8.0, 1.1, 9.2, 2.2), (1.0, 4.95, 2.4, 6.2), (3.6, 4.95, 5.0, 6.2), (7.0, 4.95, 8.4, 6.2)]
    b_ = [weather(st, wall(st, 0, 10, 0, zt, hb, .12, c=bc * 1.15, sg=(.3, .34)), [(0, 10, zt, 2.2, .85), (0, 10, 3.9, 1., .5)], .0, 61)]
    for i, h in enumerate(hb): b_ += [leaf(st, h[2] - h[0] - .02, h[3] - h[1] - .02, lin('#6f8f8a') if not H else lin('#4a5650'), .10, .035, 'frost').mv(h[0] + .01, .06, h[1] + .01)] if h[1] < .5 else [casements(st, *h, 2, fr * 2, 70 + i, {}, {0: i % 3, 1: 6} if not H else {0: 'none', 1: 'shard'}), grille(st, *h, 'bars', y=-.02, s=.15)]
    if st.lod < 2: b_ += [pipe(st, [(x, -.06, 7.9), (x, -.06, .3), (x, -.15, .15)], .05, .06, 'plastic', 8).tint(lin('#8f979c')) for x in (.5, 5.6)] + [airco(st, 5).mv(6.0, 0, 5.3), airco(st, 6).mv(2.4, 0, 2.6), laundry(st, 6.6, 9.2, 6.6, -.3, 5, 5)]
    b_.append(corr(st, .4, 5.0, [(-.02, 3.0), (-1.0, 2.62)], lin('#8f9a94'), seed=9, rusty=.35, lost=() if not H else (0, 3))); add(join(b_).rot('z', 180).mv(RC, RC - .012, 0)); add(agree(ngon(np.c_[plan * .99, np.full(len(plan), .012)], 'citycrete'), (0, 0, 1)).tint((.4, .38, .34)))
    if st.lod < 2: X = [.5, 2.33, 2.95, 5.2, 8.9, 12.85, 15.2, 15.84, UE - .5]; dx = [d1 if u < 2.45 or u > 15.7 else 0 for u in X]; o += [at_u(spools(st, 0, 3).mv(0, 0, 4.42), u, d) for u, d in zip(X, dx)]; t = np.linspace(0, 1, T3(st, (13, 6, 2)))
    if st.lod < 2: o += [wire(bend(Part(np.c_[u0 + (u1 - u0) * t, -(e0 + (e1 - e0) * t) - .09, 4.42 + .115 * (k - 1) - .035 * (u1 - u0) * t * (1 - t)], A3([[0, 0, 0, -1]]).astype(int))).v, .008, 5 if not st.lod else 3, 'rubber') for u0, u1, e0, e1 in zip(X[:-1], X[1:], dx[:-1], dx[1:]) for k in range(3)]
    if st.lod < 2: add(at_u(meters(st, 2).mv(0, 0, 2.2), C[4], .072))
    p = join([a for a in o if a is not None and len(a.f)])
    if H:                                                                        # creepers hang as curtains of leaves from the parapet and from the edge of the canopy
        hv = lambda u0, u1, z1, h, d, n, seed, size: bend(vines(st, u1 - u0, h, n, seed, True, 1., -.03, size=size).mv(u0, -d, z1 - h))
        p = p + hv(6.3, 11.6, zt + .06, 3.3, .46, 13, 5, .31) + hv(15.8, 18.6, zt + .06, 2.7, .46, 8, 8, .29) + hv(7.4, 11.0, 3.66, 1.25, 1.27, 9, 11, .26) + tuft(st, 1.5, 160, .36, 3).mv(3.2, -3.2, .0) + tuft(st, 1.5, 100, .36, 6).sc(1, .3, 1).mv(-3., -5.35, .0)
    return weld(p)
# ------------------------------------------------------------------ power pole, low cables, high wires
LVZ = [-.02, -.15, -.28, -.41]                                                   # the four separate low-voltage wires on their spools, below the top of a span
def hold(seed=3, n=34):
    """where the telephone and data cables lie at a pole: (y, z below the top wire, radius, grey, sag). The same on every pole, so that spans and poles meet"""
    g = RG(seed); o = []
    for i in range(n):
        tight = i < 13; r = (.011 if i % 5 == 0 else .007) if tight else .0035 + .006 * g.random() ** 2; a = g.random() * 6.3; q = .055 * g.random() ** .5
        o.append((-.21 + q * cos(a), -.66 + q * sin(a), r, .8 + 1.2 * g.random(), .46) if tight else (-.20 - .12 * g.random(), -.52 - .46 * g.random(), r, .7 + 2.6 * g.random() ** 2, .25 + .85 * g.random()))
    return o
def black(k=1.): return lin('#19191a') * k
def coil(st, R, n, seed, r=.0055):
    """spare cable rolled up and hung on a wire: top of the ring at the origin, ring in the plane x-z"""
    g = RG(seed); n = max(2, n // (1, 2, 4)[st.lod]); k = st.n(18, 8); a = np.arange(k) * 2 * pi / k; o = []
    for i in range(n):
        e = R * (.86 + .22 * g.random()); f = g.random() * 6.3; o.append(wire(np.stack([e * cos(a) * (.93 + .06 * g.random()) + .012 * g.normal(), .010 * (i - n / 2) + .014 * sin(2 * a + f), -R + e * sin(a) + .012 * g.normal()], 1), r * (1 + .5 * (st.lod > 0)), 4 if not st.lod else 3, 'rubber', closed=True).tint(black(1 + 1.6 * g.random())))
    if not st.lod: o += [bx(st, .030, .012 * n + .02, .05, .004, 'rubber').tint(black(1.2)).rot('y', b).mv(R * .97 * sin(math.radians(b)), 0, -R + R * .97 * cos(math.radians(b)) - .02) for b in (0, 118, 236)]
    return join(o)
def closure(st, L=.50, r=.085):
    """joint box of the data cables: a black ribbed barrel along x with two straps up to the wire"""
    n = 9 if not st.lod else 1; X = np.linspace(-L * .36, L * .36, n); pr = [(.002, -L / 2), (r * .55, -L / 2), (r * .62, -L / 2 + .02), (r * .62, -L * .42), (r * .92, -L * .39)]
    for x in X: pr += [(r * .92, x - .010), (r, x - .006), (r, x + .006), (r * .92, x + .010)] if not st.lod else []
    pr += [(r * .92, L * .39), (r * .62, L * .42), (r * .62, L / 2 - .02), (r * .55, L / 2), (.002, L / 2)]; o = [turn(st, pr, 18, 'plastic', 0).rot('y', 90).tint(black(1.6))]
    if not st.lod: o += [bx(st, .03, .004, .15, 0, 'steel').tint((.6, .6, .6)).mv(x, 0, r + .055) for x in (-L * .3, L * .3)] + [bx(st, L * .72, .03, .022, .004, 'plastic').tint(black(2.2)).mv(0, -r - .006, 0)]
    return join(o)
def pin(st, h=.24, c=None):
    """brown pin insulator on its steel pin, foot at the origin"""
    k = 3 if not st.lod else 1; p = [(.030, .05)]
    for i in range(k): z = .06 + i * (h - .10) / k; r = .066 - .008 * i; p += [(r, z), (r, z + .012), (r * .58, z + (h - .10) / k - .004)]
    p += [(.040, h - .035), (.030, h - .026), (.030, h - .016), (.040, h - .008), (.034, h), (.002, h + .003)]
    return join([turn(st, p, 16 if h == .24 else 10, 'glaze', 0).tint(lin('#4a2f26') if c is None else c), rod(st, (0, 0, -.13), (0, 0, .06), .010, 'metal', 6).tint((.5, .48, .46))])
def transformer(st, H=False):
    """distribution transformer: a ribbed grey steel box, three tall and four short bushings on the lid; foot at the origin, front to -y"""
    c = lin('#8b9392') if not H else lin('#6c6257'); a, b, h = .60, .34, .74; o = [box(a, b, h, .012 * st.bev if st.lod < 2 else 0, 'stpaint').tint(c).mv(0, 0, h / 2 + .06), bx(st, a + .10, b + .10, .022, .004, 'stpaint').tint(c * .95).mv(0, 0, h + .071)]
    fin_ = lambda d: bx(st, .010, d, .52, .002, 'stpaint').tint(c * .92); n = T3(st, (13, 7, 0)); X = np.linspace(-a / 2 + .05, a / 2 - .05, n) if n else []; o += [fin_(.12).mv(x, s * (b / 2 + .06), .42) for x in X for s in (-1, 1)]; n = T3(st, (7, 4, 0)); Y = np.linspace(-b / 2 + .05, b / 2 - .05, n) if n else []; o += [fin_(.10).rot('z', 90).mv(s * (a / 2 + .05), y, .42) for y in Y for s in (-1, 1)]
    if st.lod == 2: o.append(bx(st, a + .20, b + .24, .52, 0, 'stpaint').tint(c * .7).mv(0, 0, .42))
    o += [pin(st, .30, lin('#5a3527')).mv(x, .07, h + .10) for x in (-.18, 0, .18)] + [pin(st, .15, lin('#5a3527')).mv(x, -.09, h + .09) for x in (-.21, -.07, .07, .21)] if st.lod < 2 else []
    if not st.lod: o += [turn(st, [(.026, 0), (.026, .06), (.034, .062), (.034, .078), (.002, .08)], 12, 'stpaint', 0).tint(c * .9).mv(-.27, .10, h + .08), bx(st, .11, .004, .075, .001, 'ststeel').mv(0, -b / 2 - .124, .60), rod(st, (.24, -b / 2, .11), (.24, -b / 2 - .15, .11), .014, 'metal', 8).tint((.5, .46, .4))] + [bolt(st, .010, .010).mv(sx * (a / 2 + .03), sy * (b / 2 + .03), h + .082) for sx in (-1, -.33, .33, 1) for sy in (-1, 1)]
    return weather(st, join(o), [(-.5, .5, h + .08, .5, .4 if not H else .8)], None, 5)
PH = 11.0                                                                        # height of the pole above the ground
def thin(p, k):
    """creeper with thinner stems: every ring of a stem is drawn towards its middle"""
    f = p.f[p.m == mid('bark')]; i = np.unique(f[f >= 0]); i = i[:len(i) // 4 * 4].reshape(-1, 4); v = p.v.copy(); c = v[i].mean(1, keepdims=True)
    if len(i) and np.linalg.norm(v[i] - c, axis=2).max() < .06: v[i] = c + (v[i] - c) * k
    return p.cp(v=v)
def pole(st, tr=True):
    H = st.k == 'H'; g = RG(77); o = []; add = o.append; wx = lambda z: .245 + (.150 - .245) * z / PH; wy = lambda z: .285 + (.160 - .285) * z / PH; cc = lin('#8f8b83') if not H else lin('#6f6b5b'); st_ = lin('#77726a') if not H else lin('#5f4636'); arm_c = lin('#8a8479') if not H else lin('#625a4a')
    # ---- square tapering concrete pole with chamfered corners and through holes
    Z = np.linspace(0, PH, T3(st, (46, 14, 2))); q = _round(A3([(-.5, -.5), (.5, -.5), (.5, .5), (-.5, .5)]), .09 if st.lod < 2 else 0, 1); k = len(q); P = np.stack([np.stack([q[:, 0] * wx(z), q[:, 1] * wy(z), np.full(k, z)], 1) for z in Z]); L = np.r_[0, np.linalg.norm(np.diff(np.r_[P[0], P[0][:1]], axis=0), axis=1).cumsum()]
    if not st.lod: n = vnoise(P.reshape(-1, 3) * [1, 1, .6], 5, 3, 3).reshape(P.shape[:2]); P[..., :2] *= 1 - .018 * np.clip(n, 0, 1)[..., None]
    b = orient(grid(np.concatenate([P, P[:, :1]], 1), 'cityrender', np.stack([np.stack([L, np.full(len(L), z)], 1) for z in Z])) + ngon(P[0], 'cityrender', True) + ngon(P[-1], 'cityrender')).tint(cc)
    if st.lod < 2: b = b.cp(c=b.c * (1 - .42 * np.clip(1.5 * vnoise(b.v * [9, 9, 1.1], 1., 5, 3) + .25, 0, 1))[:, None])      # long grey streaks of soot and algae
    add(weather(st, b, [(-.3, .3, PH, 1.6, .7), (-.3, .3, 8.0, 1.8, .55), (-.3, .3, 3.2, 1.1, .4)], .02, 78, 1.2))
    if not st.lod:
        ho = ngon(np.c_[.0105 * cos(np.arange(9) * 2 * pi / 9), np.zeros(9), .0105 * sin(np.arange(9) * 2 * pi / 9)], 'rubber'); ho = agree(ho, (0, -1, 0)).tint(black(.6))
        for a_, zz, w in ((0, np.arange(2.4, PH - .2, .19), wy), (180, np.arange(2.4, PH - .2, .19), wy), (90, np.arange(3.0, PH - .2, .38), wx), (270, np.arange(3.0, PH - .2, .38), wx)): o += [ho.mv(0, -w(z) / 2 - .0008, z).rot('z', a_) for z in zz]
    fr = lambda z: -wy(z) / 2                                                     # front face
    ring = lambda z, h=.030: bx(st, wx(z) + .012, wy(z) + .012, h, .002, 'metal').tint(st_).mv(0, 0, z)
    # ---- top arm, all to the street side, one brace, three brown insulators
    def arm(y0, y1, z, ys, brace, two=False, lo=0.):
        a = [bx(st, .095, y1 - y0, .115, .008, 'cityrender').tint(arm_c).mv(s * (wx(z) / 2 + .05), (y0 + y1) / 2, 0) for s in ((-1, 1) if two else (1,))]
        a += [rod(st, (s * (wx(z) / 2 + .05), y0 * .62, -.05), (s * (wx(z) / 2 + .015), fr(z), y0 * .62 * .95 + .04), .013, 'metal', 6).tint(st_) for s in ((-1, 1) if two else (1,))] if brace else []; a += [pin(st).mv(s * (wx(z) / 2 + .05), y, .057) for y in ys for s in ((-1, 1) if two else (1,))]; a += [rod(st, (-wx(z) / 2 - .11, 0, 0), (wx(z) / 2 + .13, 0, 0), .009, 'metal', 6).tint(st_)]; a = join(a); return (a.rot('x', lo) if lo else a).mv(0, 0, z)
    add(arm(-1.72, .22, PH - .20, (-1.64, -.92, -.20), True, lo=0 if not H else 13)); zi = PH - .20 + .057 + .225; ax_ = wx(PH) / 2 + .05
    if tr:
        zf = PH - 1.05; add(arm(-1.12, .22, zf, (), True, two=True)); f = []      # fuses: grey-brown porcelain, a brown tube standing off it
        for y in (-1.02, -.62, -.24): f += [join([turn(st, [(.026, -.15), (.040, -.13), (.026, -.10), (.040, -.06), (.026, -.03), (.026, .03), (.040, .06), (.026, .10), (.040, .13), (.026, .15)], 12, 'glaze', 0).tint(lin('#8c7d72')), rod(st, (.085, 0, -.17), (.10, 0, .16), .012, 'plastic', 7).tint(lin('#5b3a22')), bx(st, .11, .018, .012, .002, 'steel').mv(.045, 0, .155), bx(st, .11, .018, .012, .002, 'steel').mv(.045, 0, -.155), bx(st, .10, .03, .008, .001, 'metal').tint(st_).mv(-.05, 0, .0)]).rot('y', 16).mv(wx(zf) / 2 + .20, y, -.02)]
        add(join(f).mv(0, 0, zf)); zt = PH - 2.42; T_ = transformer(st, H).rot('z', 0); yt = fr(zt) - .36; add((T_ if not H else T_.rot('y', 4)).mv(0, yt, zt)); o += [bx(st, .05, .78, .06, .004, 'metal').tint(st_).mv(s * .16, fr(zt) - .30, zt + .025) for s in (-1, 1)] + [rod(st, (s * .16, fr(zt) - .62, zt), (s * .10, fr(zt - .5), zt - .50), .012, 'metal', 6).tint(st_) for s in (-1, 1)] + [ring(zt + .03), ring(zt - .50), ring(zt + .62)]
        if st.lod < 2:
            for i, (y, yw, xb) in enumerate(((-1.02, -1.64, -.18), (-.62, -.92, 0), (-.24, -.20, .18))): xf = wx(zf) / 2 + .20; o += [wire(catmull(A3([(ax_, yw, zi), (ax_ + .16, yw * .9, zi - .22), (xf + .10, y - .02, zf + .34), (xf + .09, y, zf + .13)]), 5 >> st.lod), .006, 5 if not st.lod else 3, 'rubber').tint(black(1.6)), wire(catmull(A3([(xf + .03, y, zf - .20), (xf + .08, y - .04, zf - .42), (xb + .08, yt + .02, zt + 1.36), (xb, yt + .07, zt + 1.12)]), 5 >> st.lod), .006, 5 if not st.lod else 3, 'rubber').tint(black(1.6))]
            for i, x in enumerate((-.21, -.07, .07, .21)): o.append(wire(catmull(A3([(x, yt - .09, zt + .95), (x * 1.5, yt - .28, zt + 1.02), (.46 + .03 * i, yt - .10, zt + .55), (.36 + .03 * i, -.30, zt - .25), (.10 + .02 * i, -.21, 8.1 + LVZ[i])]), 6 >> st.lod), .010, 6 if not st.lod else 3, 'rubber').tint(black(1.3)))
    # ---- racks with spools on both faces, clamps, cables round the pole
    lv = [8.1, 7.3]
    if st.lod < 2:
        for z0 in lv:
            for a_ in (0, 180): o.append(spools(st, 0, 4, .13).mv(0, fr(z0), z0 - .215).rot('z', a_))
            o += [ring(z0 - .07, .022), ring(z0 - .36, .022), ring(z0 - .68, .03), bx(st, .05, .30, .05, .004, 'metal').tint(st_).mv(0, fr(z0) - .15, z0 - .73)]
        n = T3(st, (13, 5, 0)); t = np.linspace(0, 1, T3(st, (17, 9, 2)))
        for j, z0 in enumerate(lv):                                              # slack loops: out along the span and back again
            C = hold(); s = 1
            for i in range(n):
                y, z, r, k_, sg = C[(i * 5 + j * 3) % len(C)]; s = -s; R = .55 + 1.05 * g.random(); dz = .10 + .26 * g.random(); a = 2 * pi * t; X = s * R * .5 * (1 - cos(a)); o.append(wire(np.stack([X, y - .04 + .05 * sin(a) + .03 * vnoise(np.c_[X * 2, t * 0 + i, t * 0], 1, 5), z0 + z - .17 * np.abs(X) - dz * .5 * (1 - cos(a)) * (.5 + .5 * sin(a)) + .02 * vnoise(np.c_[X * 3, t * 0 + i * 2.7, t * 0], 1, 6)], 1)[:-1], max(.0045, r * .8), 4 if not st.lod else 3, 'rubber', closed=True).tint(black(k_)))
            for i in range(T3(st, (8, 3, 0))): z = z0 - .45 - .5 * g.random(); a = np.arange(12) * 2 * pi / 12; h = .10 * g.normal(); q_ = 1.10 + .5 * g.random() ** 2; o.append(wire(np.stack([np.clip(cos(a) * 1.3, -1, 1) * wx(z) / 2 * q_, np.clip(sin(a) * 1.3, -1, 1) * wy(z) / 2 * q_, z + h * cos(a + i)], 1), .0055, 4 if not st.lod else 3, 'rubber', closed=True).tint(black(1 + 2 * g.random())))
        # coils, joint boxes, loose ends
        for i, (x, y, z, R, m) in enumerate(((.30, -.26, 7.52, .24, 8), (.66, -.24, 6.62, .20, 7), (.36, -.25, 6.45, .27, 9), (-.38, -.26, 6.60, .21, 6), (.80, -.22, 7.10, .15, 5), (-.70, -.24, 7.36, .17, 5))): o.append(coil(st, R, m, 30 + i).rot('z', g.normal() * 14).mv(x, y, z))
        o += [closure(st).rot('y', 4).mv(1.02, -.30, 7.20 - .02), closure(st, .42, .075).rot('y', -5).mv(-1.00, -.26, 6.42), closure(st, .36, .07).rot('y', 78).mv(.02, fr(6) - .10, 6.02)]
        # three cut ends only, all of them short and curled; everything else is rolled up and hung on the wires
        for i, (x, y, z, R, m) in enumerate(((-.16, -.30, 7.05, .16, 5), (.16, -.32, 6.90, .13, 4), (-.52, -.27, 6.95, .19, 5), (-.10, -.33, 6.42, .20, 5)) if st.lod < 2 else ()): o.append(coil(st, R, m, 70 + i).rot('z', g.normal() * 22).mv(x, y, z))
        for i in range(T3(st, (3, 1, 0))):
            x = g.normal() * .42; z = 6.9 - .5 * g.random(); L_ = (.35 + .55 * g.random()) * (1 if not H else 1.6); y = -.24 - .08 * g.random(); s = 1 if g.random() > .5 else -1; e = s * (.03 + .16 * g.random()); u = (.6, 1, .4)[i % 3]; Q = [(x * .3, y, z + .05), (x * .8, y - .03, z - .12), (x + e * .7, y - .02, z - L_ * .4), (x - e * .3 * (i % 3), y, z - L_ * .75), (x + e * .4, y - .02, z - L_)]     # u: how far the end curls up again
            if u: Q += [(x + e * (.4 + 1.1 * u), y - .03, z - L_ - .02 + .10 * u), (x + e * (.4 + .9 * u), y - .05, z - L_ + .06 + .20 * u)]
            o.append(wire(catmull(A3(Q), (6, 3, 2)[st.lod]), .0040 + .004 * g.random(), 4 if not st.lod else 3, 'rubber').tint(black(1 + 2.6 * g.random() ** 2)))
        for x, z in ((-.11, 7.38), (.13, 7.55), (.05, 6.5)): o.append(bx(st, .075, .006, .045, .001, 'plastic').tint(lin('#e2552c') if not H else lin('#7d4a35')).rot('y', g.normal() * 25).mv(x, -.36, z))
        # ---- cabinet, cables down the front, conduit to the ground, cut posters, number plate
        cb = lin('#d9dad4') if not H else lin('#8d8472'); zc = 3.35; q = [soft(st, .44, .17, .40, .008, .018, 'stpaint').tint(cb), bx(st, .36, .004, .32, .002, 'stpaint').tint(cb * .94).mv(0, -.087, 0), bx(st, .018, .014, .05, .003, 'ststeel').mv(.15, -.094, 0), bx(st, .47, .20, .012, .003, 'stpaint').tint(cb * .9).mv(0, -.01, .206)]; add(weather(st, join(q), [(-.3, .3, .21, .4, .35)], None, 81).rot('y', -5 if not H else -16).mv(.02, fr(zc) - .10, zc))
        for i in range(T3(st, (6, 3, 0))): x = -.075 + .03 * i; o.append(wire(catmull(A3([(x * 1.6, -.24, 6.55 - .05 * i), (x, fr(6) - .02, 6.0), (x * 1.2, fr(5) - .018, 4.9 + .1 * g.random()), (x * .9, fr(4) - .02, 4.1), (x * .8 + .02, fr(zc) - .08, zc + .19)]), 6 >> st.lod), .005 + .005 * g.random(), 5 if not st.lod else 3, 'rubber').tint(black(1 + 1.8 * g.random())))
        o += [pipe(st, [(.03, fr(3) - .10, zc - .18), (.03, fr(3) - .10, zc - .34), (.05, fr(2.6) - .032, zc - .50), (.05, fr(0) - .032, .0)], .026, .06, 'plastic', 9).tint(lin('#cfc489') if not H else lin('#7f7658'))] + [ring(z, .020) for z in (6.02, 5.1, 4.25, 2.6, 1.4)]
        sc = [mark(st, 'P:poster%d' % i, w=w, c=(.92, .9, .86) if not H else (.42, .40, .35)).rot('y', a_).mv(x, fr(z) - .004, z) for i, w, a_, x, z in ((1, .13, 3, -.045, 1.72), (4, .12, -4, -.05, 1.28))]; add(join(sc)); add(mark(st, 'P:danger', w=.17, c=(1, 1, 1) if not H else (.5, .46, .4)).mv(0, fr(2.25) - .004, 2.28)); add(flakes(st, -.10, .10, .9, 2.1, fr(1.5) - .009, 0, 5))
    if not H: add(tuft(st, .22, T3(st, (26, 8, 0)), .16, 7)) if st.lod < 2 else None
    else: o += [ivy(st, [(.16, .1, 0), (.15, -.15, .9), (-.14, -.15, 1.8), (-.13, .14, 3.0), (.13, .12, 4.2), (.12, -.13, 5.2), (-.10, -.13, 6.2), (-.10, .11, 7.4)], 21, .012, 60, .11, .03, spread=.12), tuft(st, .34, 40, .34, 11)]
    p = join([a for a in o if a is not None and len(a.f)]); return weld(p)
@asset('PowerPole', 'Street', 'เสาไฟฟ้า')
def powerpole(st):
    """What the photographs show (Commons: Chang Moi Road corner, Warorot market street, Sitthiwong Road)
    1 square concrete pole #a59d8b, clearly thinner towards the top, corners cut, small round holes in rows on all faces
    2 at the top one arm of pale concrete, all on the street side, held by a single diagonal brace; dark brown insulators #4a2f26 stand on it
    3 arms lie across the road, wires run along it
    4 the transformer is a ribbed grey steel box hung on the pole, bushings on the lid, fuses on an arm above it
    5 below it four single wires on porcelain spools, then the tangle: dozens of black cables, thick as an arm where they are tied
    6 rolled up spare cable in rings, black ribbed joint boxes, orange tags, loose ends that hang down and curl
    7 a white cabinet hung a little crooked at 3.4 m, a yellowed conduit into the ground, torn posters at eye height
    The wires run along x and meet CableSpan (12 m) hung at z 8.1 and 7.3; the high wires are CableSpanHigh."""
    return pole(st, True)
@asset('PowerPolePlain', 'Street', 'เสาไฟฟ้าไม่มีหม้อแปลง')
def powerpoleplain(st):
    """the same pole without a transformer: in a real street about four of five poles"""
    return pole(st, False)
@asset('CableSpan', 'Street', 'สายไฟระหว่างเสา', hang=True)
def cablespan(st):
    """12 m along x, top wire at z = 0: four single wires, one tied rope of cables, and a loose crowd that sags by very different amounts and crosses over"""
    H = st.k == 'H'; g = RG(91); o = []; C = hold(); t = np.linspace(0, 1, T3(st, (25, 11, 5))); ns = lambda n: n if not st.lod else 3; X = -6 + 12 * t; k = 1 if not H else 1.55; w = np.sin(pi * t) ** .5
    for i, z in enumerate(LVZ[: T3(st, (4, 4, 2))]): o.append(wire(np.stack([X, np.full(len(t), -.20), z - 4 * (.26 + .02 * i) * k * t * (1 - t)], 1), .0085 * (1, 1, 2)[st.lod], ns(6), 'rubber').tint(black(1.4)))
    sel = range(len(C)) if not st.lod else (range(0, len(C), 3) if st.lod == 1 else (0, 5, 15, 21, 27)); pm = np.r_[0:13, 13 + g.permutation(len(C) - 13)]
    for i in sel:
        y, z, r, c, sg = C[i]; y1, z1 = C[pm[i]][:2]; r = r * (1, 1.5, 2.6)[st.lod]; s_ = 4 * sg * k * t * (1 - t); f = i * 3.7; y_ = y + (y1 - y) * t + (.09 * vnoise(np.c_[t * 3, t * 0 + f, t * 0], 1, 7) * w if i > 12 else .012 * np.sin(t * 40 + f) * w); z_ = z + (z1 - z) * t - s_ + (.05 * vnoise(np.c_[t * 4, t * 0 + f, t * 0], 1, 9) * w if i > 12 else .012 * np.cos(t * 40 + f) * w); P = np.stack([X, y_, z_], 1)
        if H and i in (16, 23, 30) and st.lod < 2: m = int(len(t) * (.30, .62, .45)[(16, 23, 30).index(i)]); e = P[m]; P = np.r_[P[:m], catmull(A3([e, e + [.22, .02, -.45], e + [.30, -.04, -1.5 - .02 * i], e + [.42, -.02, -1.75 - .02 * i]]), 5 >> st.lod)]
        o.append(wire(P, r, ns(5), 'rubber').tint(black(c)))
    zz = lambda x: -.66 - 4 * .46 * k * ((x + 6) / 12) * (1 - (x + 6) / 12)          # the tied rope
    if not st.lod: o += [ringt(st, .066, .006, 'rubber', 12, 4).rot('y', 90).tint(black(2.2 if i % 3 else 5)).mv(x, -.21, zz(x)) for i, x in enumerate(np.arange(-5.4, 5.6, .72))]
    if st.lod < 2:
        o += [closure(st, .52, .085).mv(-3.9, -.22, zz(-3.9) - .17), closure(st, .40, .07).mv(3.1, -.22, zz(3.1) - .155), coil(st, .20, 7, 61).mv(-3.2, -.21, zz(-3.2) - .04), coil(st, .15, 5, 62).rot('z', 18).mv(4.3, -.22, zz(4.3) - .04), coil(st, .24, 6, 63).rot('z', -12).mv(.9, -.20, zz(.9) - .03)]
        a = np.linspace(0, 1, T3(st, (90, 24, 2))); x = -5.2 + 8.6 * a; o.append(wire(np.stack([x, -.21 + .085 * cos(a * 70), zz(x) + .085 * sin(a * 70)], 1), .0032, 3, 'rubber').tint(black(3)))
        for i, (x, L_) in enumerate(((-1.7, .40),)): z = zz(x); o.append(wire(catmull(A3([(x, -.21, z), (x + .05, -.25, z - .10), (x + .10, -.24, z - L_ * .6), (x + .05, -.23, z - L_), (x + .16, -.24, z - L_ - .06), (x + .20, -.22, z - L_ + .10)]), 5 >> st.lod), .0045, 4 if not st.lod else 3, 'rubber').tint(black(1.8)))
    if H and st.lod < 2:
        o.append(ivy(st, [(x, -.21, zz(x) - .03) for x in (-6, -4.8, -3.4, -2.0, -.8)], 8, .005, 26, .042, .03, spread=.05))      # thin runner on the wire, small curtains of leaves below it
        for x0, w, h, n, sd in ((-5.7, 1.5, .85, 3, 4), (-3.3, 1.3, .60, 3, 7), (2.9, 1.1, .70, 2, 9)): o.append(thin(vines(st, w, h, n, sd, True, 1., 0., size=.21), .25).map(lambda v: np.c_[v[:, 0] + x0, v[:, 1] - .21, v[:, 2] - h - .03 + A3([zz(x) for x in np.clip(v[:, 0] + x0, -6, 6)])]))
    return weld(join(o))
@asset('CableSpanHigh', 'Street', 'สายไฟแรงสูงระหว่างเสา', hang=True)
def cablespanhigh(st):
    """the three high wires, 12 m along x; hung at z = 11.082 over the axis of PowerPole and turned with it they lie on the three insulators"""
    t = np.linspace(0, 1, T3(st, (17, 9, 4))); k = 1 if st.k != 'H' else 1.8; x = .150 / 2 + .05
    return weld(join([wire(np.stack([-6 + 12 * t + x, np.full(len(t), y), -4 * .17 * k * t * (1 - t) * (1 + .1 * i)], 1), .0075 * (1, 1.3, 2.4)[st.lod], 5 if not st.lod else 3, 'rubber').tint(black(1.5)) for i, y in enumerate((-1.64, -.92, -.20))]))
