"""yard and street props, hospital corridor, foot bridges, old things for the horror set. Normal and horror; S keeps its own designs, the horror props fall back to the draft for S"""
import numpy as np, math
from .geo import *
from . import kit as K, a_props as A_, a_city as Y_
from .assets import asset
from .a_props import (A3, RG, sin, cos, pi, bx, rest, agree, gnorm, wire, rod, ringt, turn, ball, slab, blade, tuft, fin, bamboo, lash, soft)
from .b_props import (sw, hc, ringp, turned, outward, khom, starlamp, saimu, streamer, saumb, folded)
from .b_props2 import (tent, umbrella8, sheet2, twoface, clothtable, basketbody, plaitrim, kratip2, pbasket, heap)
S_ = 'Street'; Z_ = 'Horror'
def stains(st, p, m, seed=0, k=.35, sc=(7, 7, .9), c=(.72, .60, .48), low=0., hi=9.):
    """vertical runs of dirt or rust, stretched downwards, only on faces of material m"""
    on = np.zeros(len(p.v), bool); f = p.f[p.m == mid(m)]; on[np.unique(f[f >= 0])] = True; v = p.v; n = np.clip(vnoise(v * A3(sc), 1, seed, 3) * 1.6 + .1, 0, 1) * on * (v[:, 2] > low) * (v[:, 2] < hi); return p.cp(c=p.c * (1 - n[:, None] * k * (1 - A3(c)) / (1 - A3(c)).max()))
# ------------------------------------------------------------------ yard
def dragonjar(st, R=.355, Z=.86, dragon=True, seed=0, glaze_='#4a2a16', lid=False):
    """Ratchaburi jar (ong mangkon): dark brown runny glaze, an ochre dragon laid on by hand all round the belly between two rope bands, clouds between; mouth ring and neck band"""
    H = st.k == 'H'; g = RG(seed + 171); s = R / .355; q = [(.205, 0), (.218, .020), (.268, .15), (.332, .34), (.355, .50), (.336, .64), (.282, .735), (.246, .775), (.252, .800), (.276, .812), (.284, .832), (.276, .852), (.258, .858)]; pr = catmull(A3(q), 3 if not st.lod else 1) * [s, Z / .86]; rad = lambda z: np.interp(z, pr[:, 1], pr[:, 0]); gl = hexc(glaze_) if not H else hexc('#33251a'); och = hc(st, '#a07a34', '#5d4c2e')
    b = outward(turned(st, pr, 'glaze', 0, 52)); run = lambda v: np.clip(.82 + .50 * vnoise(np.c_[v[:, 0] * 9 / s, v[:, 1] * 9 / s, v[:, 2] * 1.3], 1, 5 + seed, 3)[:, None] - .25 * np.clip((.10 - v[:, 2:]) / .10, 0, 1), .35, 1.5); b = b.tint(lambda v: gl * run(v) * .72); o = [b, outward(turned(st, [(.05 * s, .05), (.20 * s, .06), (.32 * s, .36 * Z / .86), (.345 * s, .50 * Z / .86), (.24 * s, .775 * Z / .86), (.262 * s, .857 * Z / .86)], 'glaze', 0, 44), True).tint(gl * .45), cyl(.205 * s, .205 * s, .004, st.n(30, 9), 0, 'clay').tint((.6, .5, .45))]; k = Z / .86; W = lambda a, z, h: np.stack([cos(a) * (rad(z) + h), sin(a) * (rad(z) + h), z], -1)
    for z in (.665, .690, .285): 
        zz = z * k; m = 90 // (1, 3, 8)[st.lod]; a = 2 * pi * np.arange(m) / m; o.append(ringt(st, float(rad(zz)) + .001, .0050 * s, 'glaze', 64, 5).tint(och * .9).mv(0, 0, zz)); 
        if not st.lod: o.append(arr(ball(st, .0062 * s, 'glaze', 6, 1., 4).sc(1, .8, 1.3), rots('z', np.degrees(a) + 90) @ rots('y', np.full(m, 32.)), W(a, np.full(m, zz), .002 * s), None, np.tile(och, (m, 1)) * g.uniform(.85, 1.1, (m, 1))))
    m = 22 // (1, 2, 4)[st.lod]; a = 2 * pi * np.arange(m) / m; pt = K.leaf(.060 * s, .038 * s, .008, 'glaze', 0) if not st.lod else Part()
    if not st.lod: o += [arr(pt.sc(.80, 1, .80), rots('z', np.degrees(a) + 90) @ rots('x', np.full(m, -46.)), W(a, np.full(m, .698 * k), .0045), None, np.tile(och * .85, (m, 1)))]
    if dragon and st.lod < 2:
        for w in range(2):                                                    # two dragons chasing a flaming pearl
            t = np.linspace(0, 1, 90 if not st.lod else 24); a = w * pi + .25 + t * 2.45; z = (.478 + .078 * sin(t * 13.5 + .4) * np.interp(t, [0, .1, 1], [.4, 1, .75])) * k; w_ = .0270 * s * np.interp(t, [0, .05, .14, .30, .7, .92, 1], [.75, .80, .72, 1.05, .95, .45, .12]); C = W(a, z, .002); T = nz(np.gradient(C, axis=0)); N = nz(C * [1, 1, 0]); B = nz(np.cross(T, N)); u = np.linspace(-1, 1, 9 if not st.lod else 4); sc_ = .0016 * s * np.where(np.arange(len(t)) % 2, 1, -1)[:, None] * (1 - np.abs(u)) * (not st.lod); P = C[:, None] + B[:, None] * (u * w_[:, None])[..., None] + N[:, None] * (np.sqrt(np.clip(1 - u ** 2, 0, 1)) * w_[:, None] * .62 + sc_)[..., None]; o.append(agree(grid(P, 'glaze'), np.broadcast_to(N[:, None], P.shape)).tint(och * 1.05))
            if not st.lod:
                ii = np.arange(5, 86); u3 = np.array([-.62, -.02, .58]); I, Q = np.meshgrid(ii, u3 , indexing='ij'); I, Q = I.ravel(), Q.ravel() + (I.ravel() % 2) * .30 - .15; q_ = np.clip(1 - Q ** 2, .05, 1) ** .5; ps_ = C[I] + B[I] * (Q * w_[I])[:, None] + N[I] * (q_ * w_[I] * .62)[:, None]; nn = nz(N[I] * q_[:, None] + B[I] * Q[:, None] * .75); tt_ = nz(T[I]); bb_ = nz(np.cross(nn, tt_)); M_ = np.stack([tt_, bb_, nn], -1); sc1 = ngon(np.array([(-.9, 0, 0), (-.2, -.62, .10), (.75, -.42, .34), (1.05, 0, .40), (.75, .42, .34), (-.2, .62, .10)]), 'glaze') if False else grid(np.array([[(-.9, -.30, -.05), (-.9, 0, .02), (-.9, .30, -.05)], [(-.1, -.66, .02), (-.1, 0, .30), (-.1, .66, .02)], [(.72, -.46, .16), (.95, 0, .46), (.72, .46, .16)], [(.74, -.40, -.05), (.97, 0, -.02), (.74, .40, -.05)]]), 'glaze'); sc1 = sc1 if normals(sc1)[:, 2].sum() > 0 else sc1.flip(); o.append(arr(sc1, M_, ps_, np.maximum(w_[I], .004)[:, None] * A3([[.42, .42, .42]]), och * np.where(I % 2, 1.08, .94)[:, None]))
                sp = blade(.022 * s, .012 * s, .2, 'glaze', 2, .2, t=.004)       # saw of the back
                for i in range(8, 84, 3): o.append(sp.rot('y', -90).rot('z', 0).T(M4(np.stack([T[i], N[i], B[i] * np.sign(B[i][2])], 1) if True else None, C[i] + B[i] * np.sign(B[i][2]) * w_[i] * .92 + N[i] * .002)).tint(och))
                for i, sd in ((22, -1), (30, 1), (56, -1), (64, 1)):             # legs with four claws
                    dn = -B[i] * np.sign(B[i][2]) * (1 if sd < 0 else -.55); p0 = C[i] + dn * w_[i] * .6; p1 = p0 + dn * .034 * s + T[i] * .020 * s * sd; p2 = p1 + dn * .026 * s - T[i] * .024 * s * sd; on = lambda p: W(np.arctan2(p[1], p[0]), p[2], .004 * s); p1, p2 = on(p1), on(p2); o.append(wire(catmull([p0 + N[i] * .004, p1, p2], 3), np.linspace(.0105, .0062, 7) * s, 6, 'glaze').tint(och)); o += [wire([p2, on(p2 + (T[i] * cos(c_) + dn * sin(c_)) * .012 * s), on(p2 + (T[i] * cos(c_) + dn * sin(c_)) * .024 * s)], [.0042 * s, .0034 * s, .0008], 4, 'glaze').tint(och) for c_ in (-.5, .4, 1.3, 2.3)]
                hd = C[0] - T[0] * .016 * s; o += [ball(st, .027 * s, 'glaze', 12, .8).tint(och * 1.05).mv(*(hd + N[0] * .004)), wire([hd + N[0] * .008, hd - T[0] * .030 * s + N[0] * .010 + [0, 0, .004], hd - T[0] * .046 * s + N[0] * .006 + [0, 0, .010]], [.019 * s, .015 * s, .009 * s], 8, 'glaze').tint(och), wire([hd + N[0] * .004 - [0, 0, .012 * s], hd - T[0] * .030 * s + N[0] * .006 - [0, 0, .022 * s]], [.011 * s, .006 * s], 6, 'glaze').tint(och)]
                o += [wire([hd + [0, 0, .016 * s] + N[0] * .008, hd + T[0] * .030 * s + [0, 0, .040 * s + .010 * e] + N[0] * .008, hd + T[0] * .062 * s + [0, 0, .044 * s + .020 * e] + N[0] * .004], [.0062 * s, .0045 * s, .0010], 5, 'glaze').tint(och) for e in (0, 1)] + [ball(st, .0052 * s, 'glaze', 7).tint((.10, .07, .05)).mv(*(hd - T[0] * .010 * s + N[0] * .027 * s + [0, 0, .010 * s]))] + [wire(catmull([hd - T[0] * .040 * s + N[0] * .008, W(a[0] - .20, z[0] + e * .030 * s, .004 * s), W(a[0] - .26, z[0] + e * .058 * s, .003)], 3), np.linspace(.0028, .0008, 7) * s, 4, 'glaze').tint(och) for e in (-1, 1)]; o += [blade(.050 * s, .012 * s, .3, 'glaze', 3, .1, t=.004).rot('y', -40 + 34 * e).T(M4(np.stack([T[0], N[0], np.cross(T[0], N[0])], 1), hd + T[0] * .014 * s + N[0] * .010)).tint(och) for e in (-1, 0, 1)]
                tl = C[-1]; o += [blade(.042 * s, .014 * s, .3, 'glaze', 3, .1, t=.004).rot('y', 30 * e).T(M4(np.stack([T[-1], N[-1], np.cross(T[-1], N[-1])], 1), tl)).tint(och) for e in (-1, 0, 1)]
                for i in range(6):                                            # clouds: three small curls
                    ac, zc = w * pi + .45 + i * .42, (.375 if i % 2 else .600) * k; o += [ringt(st, r_ * s, .0040 * s, 'glaze', 12, 5, 0, 300).rot('x', 90).rot('y', 40 * j).rot('z', math.degrees(ac + dx) + 90).mv(*W(np.float64(ac + dx), np.float64(zc + dz), .001)).tint(och * .95) for j, (dx, dz, r_) in enumerate(((0, 0, .0135), (.055, -.004, .0105), (-.052, -.005, .0095)))]
                pa = W(np.float64(w * pi + .06), np.float64(.485 * k), .003); o.append(ball(st, .012 * s, 'glaze', 9).tint(och * 1.1).mv(*pa))
    o = [join(o).rot('z', -160)]
    if lid: wt = 'agedteak'; o += [cyl(.292 * s, .292 * s, .020, st.n(40, 10), .003, wt).mv(0, 0, Z + .001), bx(st, .05, .36 * s, .022, .004, wt).mv(0, 0, Z + .031)]
    return join(o)
@asset('PotLarge', S_, 'โอ่งมังกร')
def potlarge(st):
    H = st.k == 'H'; o = [dragonjar(st, .355, .86, True, 0, '#4a2a16', not H)]; al = join([outward(turned(st, [(.040, 0), (.066, .006), (.074, .040), (.078, .080)], 'ststeel', 0, 24)), outward(turned(st, [(.002, .003), (.062, .008), (.076, .080)], 'ststeel', 0, 24), True), rod(st, (.076, 0, .070), (.25, 0, .092), .006, 'rubteak', 8)]); o.append(al.rot('z', 40).mv(-.08, .06, .883)) if not H else None
    if H: o += [cyl(.300, .300, .004, st.n(30, 10), 0, 'water').mv(0, 0, .60), cyl(.292, .292, .022, st.n(40, 10), .003, 'agedteak').rot('x', 74).rot('z', 20).mv(.30, -.26, .29)]
    return fin(st, join([a for a in o if a is not None]) + tuft(st, .34, 50, .3, 40), 54, .005, (0, 5), 2)
@asset('WaterTank', S_, 'ถังเก็บน้ำสแตนเลส')
def watertank(st):
    p = A_.watertank(st); v = p.v; m = mid('steel'); body = (np.hypot(v[:, 0], v[:, 1]) > .10) & (v[:, 2] > .40); f = p.f; c = p.v[f.clip(0)].mean(1); r = np.hypot(c[:, 0], c[:, 1]); k = (p.m == m) & (c[:, 2] > .425) & (r < .60); mm = p.m.copy(); mm[k] = mid('ststeel'); fr = (p.m == m) & ~k; mm[fr] = mid('zinc'); p = p.cp(m=mm); on = np.zeros(len(v), bool); on[np.unique(f[k][f[k] >= 0])] = True; a = np.arctan2(v[:, 1], v[:, 0]); d = vnoise(np.c_[cos(a) * 2.2, sin(a) * 2.2, v[:, 2] * 1.8], 1, 7, 2); dn = np.clip(d - .28, 0, 1) * .10 * on; p = p.cp(v=np.c_[v[:, :2] * (1 - dn[:, None]), v[:, 2]]); run = np.clip(vnoise(np.c_[cos(a) * 9, sin(a) * 9, v[:, 2] * .7], 1, 9, 3) * 1.5, 0, 1); lim = np.where(on, 1 - run * st.pick(.24, .45, 0), 1)[:, None]; base = np.where(on, st.pick(.80, .60, 1), st.pick(.85, .62, 1))[:, None]; return p.cp(c=np.clip(p.c, 0, 1.05) * lim * base * np.where(on[:, None], A3([1.0, .985, .955]), 1))
def greyed(p, st, c=(1, 1, 1), to='greywood', k=1.): return sw(p, teak=to, uvk={to: k}, tint={to: A3(c) * 1.})
@asset('Pallet', S_, 'พาเลทไม้')
def pallet(st): return greyed(A_.pallet(st), st, st.pick((.80, .82, .85), (.92, .88, .82), (1, 1, 1)), 'palepine')
@asset('WoodStoolTable', S_, 'โต๊ะและม้านั่งไม้')
def woodset(st): return greyed(A_.woodset(st), st, st.pick((.66, .47, .33), (.62, .54, .46), (1, 1, 1)), 'palepine')
@asset('Parasol', S_, 'ร่มแม่ค้า')
def parasol(st):
    """plain market umbrella: eight even panels of thin faded cloth, straight hem, cement foot"""
    H = st.k == 'H'; p = umbrella8(st, 1.40, 2.02, '#a8332a', 8, .12, 7, '#a8332a'); return fin(st, p + tuft(st, .3, 44, .3, 34), 48, .010, (0, 7), 1.2, .8)
@asset('FenceBamboo', S_, 'รั้วไม้ไผ่', module='2 m along x')
def fencebamboo(st):
    """split and whole canes of every width gone straw and grey, tops at different heights, tied to two rails with wire"""
    H = st.k == 'H'; g = RG(181); o = []; x = -1.; B = 'drybamboo'; cc = lambda: A3([1.0, .96, .88]) * g.uniform(.62, 1.12) * (1 + (g.random(3) - .5) * .10) * st.pick(1, .62, 1); i = 0; X = []
    for px in (-.98, .02): o.append(bamboo(st, (px, .062, 0), (px + g.normal() * .012, .062, 1.38), .040, seed=int(px * 9) + 20, n=11, m=B).tint(cc()))
    while x < 1. - .02:
        r = float(np.clip(g.normal(.0215, .0055), .012, .033)); x += r + g.uniform(.001, st.pick(.030, .012, .012)) * (1 + 2 * H); h = 1.16 + float(np.clip(g.normal(), -2., 1.7)) * st.pick(.088, .070, .055); i += 1
        if x + r > 1.004: break
        if H and g.random() < .15: x += r; continue
        if H and g.random() < .16: h *= g.uniform(.45, .8)
        o.append(bamboo(st, (x, g.normal() * .004, 0), (x + g.normal() * st.pick(.010, .035, 0), g.normal() * .006, h), r, (g.normal() * .008, g.normal() * .006, 0), seed=i, n=8, m=B, node=.26 + r * 5).tint(cc())); X.append((x, r)); x += r
    for z in (.30, .94): o.append(bamboo(st, (-1, .046, z), (1, .046, z + g.normal() * .010), .021, seed=int(z * 10) + 60, m=B).tint(cc()))
    if not st.lod: q = np.linspace(0, 2 * pi, 9)[:-1]; o += [wire(np.stack([x_ + r_ * .75 * np.sign(cos(q)) + g.normal() * .002, .018 + (.052) * sin(q), z + .024 * cos(q)], 1), .0018, 3, 'zinc', closed=True).tint((.55, .48, .42)) for x_, r_ in X for z in (.30, .94) if g.random() > .25 + .3 * H]
    return fin(st, join(o) + tuft(st, .4, 60, .34, 38).sc(2.2, .5, 1), 52, .004, (2, 0), 1.6, mid_=False)
@asset('CrateStack', S_, 'ลังซ้อนกัน')
def crates(st):
    p = greyed(A_.crates(st), st, st.pick((.94, .87, .78), (.90, .84, .76), (1, 1, 1)), 'palepine') if st.k != 'S' else A_.crates(st); v = p.v; d = np.clip(vnoise(v * [9, 9, 4], 1, 3, 3) + .15, 0, 1)[:, None] * st.pick(.30, .5, 0); return p.cp(c=p.c * (.92 * (1 - d) + d * A3([[.62, .52, .40]])))
@asset('SatelliteDish', S_, 'จานดาวเทียม')
def satdish(st):
    """solid dish of sixteen pressed panels: grey coat, rust only where water sits, along the panel joints and in the lower rim"""
    p = sw(A_.satdish(st), steel='zinc')
    if st.k == 'S': return p
    f = p.m == mid('metal'); I = np.unique(p.f[f][p.f[f] >= 0]); V = p.v[I]
    if not len(I): return p
    q = V.mean(0); Q = V - q; w, E = np.linalg.eigh(Q.T @ Q); ax_ = E[:, 0]; u = nz(np.cross(ax_, [1., 0, 0])); w_ = np.cross(ax_, u); X, Y = Q @ w_, Q @ u; r = np.hypot(X, Y); R = r.max(); cnt = p.f[f]; low = np.clip((V[:, 2].min() + .34 * R - V[:, 2]) / (.34 * R), 0, 1); a = np.arctan2(Y, X); n = vnoise(V * 6, 1, 7, 3); nn = vnoise(np.stack([a * 9, r * 2.2, 0 * a], 1), 1, 8, 3)
    c = p.c.copy(); cc = np.full((len(I), 3), 1.) * hc(st, '#8e9495', '#5d5f5c') * (1 + .10 * n[:, None]); k = np.clip((r / R - .86) / .14, 0, 1) * low * (.8 + nn) + .35 * low * np.clip(nn + .1, 0, 1); per = 2 * pi / 16; ph = np.mod(a, per); sc_ = [((np.abs(np.mod(ph - q + per / 2, per) - per / 2)) < .016).sum() for q in np.linspace(0, per, 160)]; j0 = np.linspace(0, per, 160)[int(np.argmax(sc_))]; jt = np.abs(np.mod(ph - j0 + per / 2, per) - per / 2) < .02; k = k + jt * np.clip(nn * 1.6 - .25, 0, .6) * (.35 + .65 * low); k = np.clip(k * st.pick(1., 1.6, 0), 0, .92)[:, None]; c[I] = cc * (1 - k) + hc(st, '#6e3f24', '#4a2a18') * k; m = p.m.copy(); m[f] = mid('plastic' if st.k == 'N' else 'metal'); p = p.cp(c=c, m=m)
    return p
# ------------------------------------------------------------------ hospital corridor: same rooms, clean top so that pieces join
def pottedpalm(st, s=1., seed=0):
    """yellow cane palm (mak lueang) in a brown glazed pot: a bundle of thin ringed canes, fronds that leave them steeply and arch over, two rows of narrow leaflets held up in a V"""
    g = RG(seed + 41); L0 = st.lod == 0; H = st.k == 'H'; o = [A_.pot(st, .19, .30, 'ceramic', hc(st, '#6b3a1c'), belly=.06), lathe([(.002, 0), (.18, 0), (.20, .02), (.19, .02), (.17, .008), (.002, .008)], max(9, st.n(22)), 'clay', 0, False)]; n = (13, 11, 8)[st.lod]; m = (15, 8, 5)[st.lod]; lf = [blade(1., .11 * (1, 1.6, 2.3)[st.lod], b_, n=2 if L0 else 1, fold=.22, t=.004) for b_ in (.55, .85)]
    for i in range(n):
        a = i * 137.5 + g.normal() * 12; q = i / (n - 1); r = .03 + .05 * g.random(); L = s * (.95 - .20 * q) * g.uniform(.9, 1.1); hc0 = s * (.42 - .30 * q); e0 = 1.38 - .55 * q; t = np.linspace(0, 1, 9 if L0 else 5); el = e0 - (1.35 + .5 * g.random()) * t ** 1.4; ds = np.r_[0, np.full(len(t) - 1, L / (len(t) - 1))]; x = r + np.cumsum(np.cos(el) * ds); z = hc0 + np.cumsum(np.sin(el) * ds); C = np.stack([x, 0 * x, z], 1); cg = A3([.80, .86, .34]) * g.uniform(.85, 1.1); o.append(join([wire([(r * .8, 0, -.03), (r * .9, 0, hc0 * .6), C[0], C[1]], A3([.011, .010, .008, .006]) * s, 6 if L0 else 3, 'bananaleaf').tint(cg * [1.1, 1, .8]), wire(C[1:], np.linspace(.006, .0016, len(C) - 1) * s, 4 if L0 else 3, 'bananaleaf').tint(cg)]).rot('z', a).mv(0, 0, .25))
        u = np.linspace(.24, .985, m); P = np.stack([np.interp(u, t, C[:, k]) for k in range(3)], 1); T_ = nz(np.stack([np.interp(u, t, np.gradient(C[:, k])) for k in range(3)], 1)); ln = s * .30 * np.interp(u, [.2, .45, .8, 1], [.70, 1., .72, .38]); tn = np.array(st.pick((.78, 1.0, .62), (.7, .6, .4), 1.)) * (1.14 - .30 * q)
        for sd in (-1, 1):
            up = nz(np.cross(T_, [0, 1., 0])); up = up * np.sign(up[:, 2:] + 1e-9); d = nz(T_ * np.interp(u, [.2, 1], [.62, 1.35])[:, None] + A3([0, sd, 0.]) + up * .42 + g.normal(size=(m, 3)) * .09); nn = nz(up - (up * d).sum(1, keepdims=True) * d); M = np.stack([d, np.cross(nn, d), nn], 2); w = g.random(m) > st.pick(0, .35, 0); o.append(arr(lf[sd > 0], M[w], P[w], np.repeat(ln[w, None], 3, 1), tn * g.uniform(.84, 1.12, (w.sum(), 1))).rot('z', a).mv(0, 0, .25))
    return join(o)
@asset('Hospital_Corridor', 'Suan Dok Hospital', 'ทางเดินในหอผู้ป่วย')
def corridor(st):
    """the draft with its top rebuilt: walls run up to a plain concrete slab with an upstand along both sides, so that a row of modules reads as one flat roof"""
    keep = Y_.pot; Y_.pot = lambda *a, **k: (lambda q: q.cp(v=np.c_[np.maximum(q.v[:, 0] * .80 + .20, -.10), q.v[:, 1] * .86 - .16, q.v[:, 2]]))(pottedpalm(st, .92))
    try: p = Y_.corridor(st)
    finally: Y_.pot = keep
    w, L, h = 2.9, 6., 2.85; c = p.v[p.f.clip(0)].mean(1); lid = (p.m == mid('concrete')) & (c[:, 2] > h + .02); p = Part(p.v, p.f[~lid], p.uv[~lid], p.m[~lid], p.c); X = w / 2 + .205; v = p.v; an = (v[:, 0] < 0) & (v[:, 1] > -L / 2 + .75) & (v[:, 1] < -L / 2 + 2.4); lim = w / 2 + .112; p = p.cp(v=np.c_[np.where(an, v[:, 0], np.clip(v[:, 0], -lim, lim)) if st.k == 'H' else v[:, 0], v[:, 1:]]); con = lambda b, t, gr=0: b.tint(t); t0 = hc(st, '#c9c5b8', '#7c786a') / hexc('#a8a49a') * .95; o = [p]; z0, z1 = h + .02, h + .52
    for s in (-1, 1): o.append(bx(st, .14, L, z1 - z0 + .0, 0, 'concrete').tint(t0).mv(s * (X - .07), 0, (z0 + z1) / 2))
    rn = hc(st, '#d9d8cc', '#77776c') / hexc('#e8e6e0'); xo = X - .006                 # outside: rendered wall with the same windows, plinth, small store behind the open door
    for s in (-1, 1):
        a, b, c_, e = (.9, 1.25, 2.5, 2.15) if s > 0 else (3.3, 1.25, 4.9, 2.15); W_ = [(L - c_, b, L - a, e)]; q = [Y_.wall(st, L, h + .04, W_, 'cityrender', .09, rn, seg=1.2, seed=s + 20, dirt=1.2), Y_.wins(st, W_, .05, 2, (), .035, .04, seed=s + 28, kind='ward', tint=hc(st, '#8a8f88', '#4c4f48'), broken=0), Y_.sills(st, W_, 'concrete', t0, .07, .05, .05)]
        o.append(Y_.edge(join(q), *(((xo, -L / 2), (xo, L / 2)) if s > 0 else ((-xo, L / 2), (-xo, -L / 2))))); o.append(bx(st, .03, L, .30, 0, 'concrete', True).tint(t0 * .82).mv(s * (xo + .012), 0, 0))
    o += [agree(ngon(np.array([(s * w / 2, t * L / 2, .0), (s * xo, t * L / 2, .0), (s * xo, t * L / 2, h + .04), (s * w / 2, t * L / 2, h + .04)]), 'cityrender'), (0, float(t), 0)).tint(rn) for s in (-1, 1) for t in (-1, 1)]
    if st.k == 'H': o += [bx(st, 1.50, 1.62, 2.42, 0, 'cityrender', True).tint(rn).mv(-(xo + .74), -L / 2 + 1.575, 0), bx(st, 1.64, 1.80, .10, .004, 'concrete', True).tint(t0).mv(-(xo + .80), -L / 2 + 1.575, 2.42)]
    o += [bx(st, 2 * X - .28, .05, z1 - h, 0, 'cityrender').tint(hc(st, '#dfe3df', '#7f8078') / hexc('#e8e6e0')).mv(0, s * (L / 2 - .025), (z1 + h) / 2) for s in (-1, 1)]
    o += [bx(st, 2 * X, L, .12, 0, 'concrete').tint(t0 * .92).mv(0, 0, z1 + .06)] + [bx(st, .12, L, .16, 0, 'concrete').tint(t0).mv(s * (X - .06), 0, z1 + .20) for s in (-1, 1)] + [bx(st, .16, L, .035, 0, 'concrete').tint(t0 * 1.05).mv(s * (X - .06), 0, z1 + .297) for s in (-1, 1)]; return join(o)
# ------------------------------------------------------------------ bridges
def dull(p, f, sat=1.):
    c = p.c * A3(f); m = c.mean(1, keepdims=True); return p.cp(c=m + (c - m) * sat)
@asset('BambooBridge', 'Bridges', 'ขัวแตะ สะพานไม้ไผ่สาน')
def bamboobridge(st):
    """as Su Tong Pae: deck of plaited split bamboo bleached grey-straw, boards a little uneven, poles from straw to silver grey"""
    p = Y_.bamboobridge(st); q = sw(p, bamboo='drybamboo', weave='bamdeck', cloth='cottoncloth'); ty = hexc('#e6cf9a') if st.k == 'N' else A3([1., 1., 1.]); m = np.isin(q.m, [mid('drybamboo'), mid('bamdeck')]); on = np.zeros(len(q.v), bool); f = q.f[m]; on[np.unique(f[f >= 0])] = True; v = q.v; n = vnoise(v * [.8, 1.6, 1.6], 1, 5, 3); k = np.where(on, (1 + .22 * n) * st.pick(1.0, .78, 1), 1)[:, None]; dr = q.mat and q.m == mid('bamdeck'); od = np.zeros(len(v), bool); fd = q.f[dr]; od[np.unique(fd[fd >= 0])] = True; tr = .80 + .20 * np.clip((np.abs(v[:, 1]) - .12) / .30, 0, 1); k = k * np.where(od, 1.10 * (1.14 - .22 * tr), 1)[:, None]; dz = np.where(od, .010 * vnoise(v * [2.2, 3.0, 0], 1, 8, 2), 0); return q.cp(c=np.where(on[:, None], q.c / np.maximum(ty, .2) * .95, q.c) * k, v=np.c_[v[:, :2], v[:, 2] + dz])
@asset('CoveredBridge', 'Bridges', 'ขัวแขก (ขัวไม้มีหลังคา)')
def coveredbridge(st):
    """weathered teak gone grey-brown and dull brown-red tiles with lichen"""
    p = Y_.coveredbridge(st); G = [n for n in ('rooftile', 'tile', 'tiles', 'roof') if n in MATS]; q = sw(p, teak='agedteak', cloth='cottoncloth', weave='cottoncloth'); used = {MATS[i]: int((q.m == i).sum()) for i in np.unique(q.m)}; tl = [mid(n) for n in used if 'tile' in n or 'roof' in n or n in ('fired', 'earthen')]; on = np.zeros(len(q.v), bool); f = q.f[np.isin(q.m, tl)]; on[np.unique(f[f >= 0])] = True; c = q.c.copy(); v = q.v; g = c[on].mean(1, keepdims=True); c[on] = (g + (c[on] - g) * .8) * st.pick(A3([.66, .76, .78]), A3([.85, .92, .95]), 1.) * (1 + .22 * vnoise(v[on] * .9, 1, 4, 3)[:, None]); ev = np.zeros(len(v), bool); f = q.f[q.m == mid('rooftile')]; ev[np.unique(f[f >= 0])] = True; c[ev] = c[ev] * st.pick(A3([.74, .90, .98]), A3([.85, .95, 1.]), 1.); tk = np.zeros(len(v), bool); f = q.f[q.m == mid('agedteak')]; tk[np.unique(f[f >= 0])] = True; t = c[tk]; m = t.mean(1, keepdims=True); c[tk] = (m + (t - m) * .45) * st.pick(1.45, 1.15, 1); return q.cp(c=c)
# ------------------------------------------------------------------ horror: real old things
def hz(name, fn):
    """registers a builder that leaves S alone"""
    def w(st, _f=fn, _n=name): return getattr(A_, _n)(st) if st.k == 'S' else _f(st)
    return w
SWH = dict(teak='agedteak', gilt='oldbrass', weave='cottoncloth', bamboo='drybamboo')
@asset('AbandonedStall', Z_, 'แผงร้าง')
def abandonedstall(st):
    """a walking-street stall left behind: tent frame bent on one corner, top torn and full of leaves, table with a rotten cloth, crates, a stool, one bulb still alight"""
    if st.k == 'S': return A_.abandonedstall(st)
    H = st.k == 'H'; g = RG(551); K_ = type(st)('H', st.lod); T = .72; dust = st.pick(1.25, 1., 1); o = [tent(K_, 2.4, 1.75, '#5f7a86', 2.02, 2.60, .20, 9).mv(0, .10, 0), clothtable(K_, 1.95, .72, T, '#6a5a4c', .52, seed=9).mv(.05, -.05, 0)]; cr = A_.crate_; o += [cr(K_, .50, .34, .26, hc(K_, '#8a2f28')).rot('z', 12).mv(-.62, -.02, T), rest(cr(K_, .50, .34, .26, hc(K_, '#2f5a8a')).rot('x', 82)).rot('z', -30).mv(-.80, -.98, 0), cr(K_, .50, .34, .26, hc(K_, '#8a2f28')).rot('z', 40).mv(.18, -1.02, 0), rest(basketbody(K_, [(.13, .004), (.17, .06), (.20, .15), (.21, .20)], 'splint', .15, hc(K_, '#ffffff', '#847860')).rot('x', 98)).rot('z', 50).mv(.92, -.92, 0), pbasket(K_, .17, .10, '#3d8a52').mv(.10, -.12, T)]
    o += [A_.fruit(K_, ('orange', 'mango', 'cabbage')[i % 3]).tint((.62, .52, .44)).rot('z', g.random() * 360).mv(.15 + g.normal() * .26, -.95 + g.normal() * .20, .008) for i in range(8 // (st.lod + 1))]; o += [rest(A_.stool_(K_, hc(K_, '#b3261f'), False).rot('x', 88)).rot('z', 25).mv(-1.30, -.70, 0), wire([(-.55, -.30, 2.02), (-.54, -.32, 1.70)], .0025, 4, 'rubber'), cyl(.015, .013, .04, 10, .002, 'rubber').mv(-.54, -.32, 1.66), lathe([(.002, -.075), (.016, -.071), (.028, -.052), (.030, -.036), (.022, -.014), (.012, .004)], st.n(14, 7), 'glow', 0, False).mv(-.54, -.32, 1.665)]
    n = 46 // (1, 2, 4)[st.lod]; lf = blade(.075, .042, .3, 'dryleaf', 2, .2, t=.0012); o.append(arr(lf, rots('z', g.random(n) * 360) @ rots('y', g.normal(size=n) * 12), np.c_[g.uniform(-1.3, 1.3, n), g.uniform(-1.1, .8, n), .006 + .006 * g.random(n)], None, g.uniform(.5, 1.1, (n, 1)) * A3([[1., .9, .75]]))); return fin(st, join(o).tint(dust) + tuft(K_, 1.3, 120 if H else 60, .40, 85).sc(1, .8, 1), 105, .012, (0, 3.5), .8, 1.1)
@asset('BrokenLantern', Z_, 'โคมแตก')
def brokenlantern(st):
    """a paper khom that has come down in the rain: frame crushed on one side, panels torn and stained, tails lying on the ground"""
    if st.k == 'S': return A_.brokenlantern(st)
    H = st.k == 'H'; g = RG(521); K_ = type(st)('H', st.lod); R = .20; q = khom(K_, R, '#a03028', None, False, 5, .05, False, lost=(1, 6, 7, 12, 13, 19, 20, 22), spikes=True, motif=True).rot('x', 58).rot('z', 24).rot('y', 14); q = rest(q); v = q.v; fl = .055; z = np.where(v[:, 2] < fl * 2, v[:, 2] * .5, v[:, 2] - fl).clip(.0015); w = 1 + .16 * np.exp(-v[:, 2] / .1); v = np.c_[v[:, 0] * w, v[:, 1] * w, z]; v = v + np.stack([vnoise(v, 7, i, 2) for i in range(3)], 1) * .020 * np.clip(v[:, 2:] / .05, 0, 1); o = [q.cp(v=v)]
    for i in range(4):
        a = 2.2 + i * .42; L = .42 + .1 * g.random(); s = streamer(K_, L, .13, hc(K_, ('#a03028', '#b98a3a')[i % 2]) * 1.1, 40 + i, i % 2, 0, sway=.6); vv = s.v; o.append(s.cp(v=np.c_[vv[:, 0], vv[:, 2], .003 + np.abs(vv[:, 1]) * .5 + .010 * np.abs(sin(vv[:, 2] * 14 + i))]).rot('z', math.degrees(a) + 90).mv(cos(a) * .14, sin(a) * .14, .001 * i))
    for i in range(7): a = i * 1.1 + g.random(); d = .20 + .12 * g.random(); b = g.random() * 6.28; L = .12 + .10 * g.random(); o.append(wire([(cos(a) * d, sin(a) * d, .004), (cos(a) * d + cos(b) * L, sin(a) * d + sin(b) * L, .005 + (.03 if i % 3 == 0 else 0))], .0024, 5, 'drybamboo').tint((.6, .55, .48)))
    for i in range(8): a = g.random() * 6.28; d = .20 + .22 * g.random(); w_ = .05 + .05 * g.random(); s = np.linspace(-1, 1, 4); P = np.stack([np.stack([s * w_ / 2 * (1 - .4 * t), np.full(4, t * w_ * 1.3), .004 + .012 * (s * t) ** 2 + .008 * t * g.random()], 1) for t in (0, .5, 1.)]); o.append(twoface(P, 'paper', hc(K_, '#a03028') * g.uniform(.7, 1.1)).rot('z', math.degrees(a) + 90).mv(cos(a) * d, sin(a) * d, 0))
    o.append(wire(catmull([(.0, .12, .20), (.12, .22, .10), (.26, .20, .004), (.40, .30, .003), (.42, .12, .003), (.52, .05, .003)], 4), .0016, 4, 'cottoncloth').tint((.6, .55, .45))); return fin(st, join(o).tint(st.pick(1.35, 1., 1)), 102, 0, (0, 0), 4, .8, dust=.4)
@asset('TiltedSpiritHouse', Z_, 'ศาลพระภูมิร้าง')
def tiltedspirit(st):
    if st.k == 'S': return A_.tiltedspirit(st)
    keep = A_.spirit_chip; A_.spirit_chip = lambda s: Part()                  # nothing of the shrine lies broken on the ground
    try: p = A_.tiltedspirit(st)
    finally: A_.spirit_chip = keep
    return sw(p, teak='agedteak', gilt='oldbrass', cloth='cottoncloth', weave='cottoncloth')
def pieces(p):
    """number of the connected piece every point belongs to"""
    key = np.unique(np.round(p.v, 4), axis=0, return_inverse=True)[1].ravel(); f = key[np.where(p.f < 0, p.f[:, [2]], p.f)]; L = np.arange(key.max() + 1)
    while True:
        m = L[f].min(1); M = L.copy()
        for i in range(4): np.minimum.at(M, f[:, i], m)
        M = M[M]
        if (M == L).all(): return L[key]
        L = M
def without(p, drop):
    """p without the pieces for which drop(lowest corner, highest corner) is true"""
    lab = pieces(p); u, k = np.unique(lab, return_inverse=True); k = k.ravel(); lo, hi = np.full((len(u), 3), 9e9), np.full((len(u), 3), -9e9); np.minimum.at(lo, k, p.v); np.maximum.at(hi, k, p.v); bad = np.array([bool(drop(a, b)) for a, b in zip(lo, hi)])[k]; keep = ~bad[p.f[:, 0]]; return p.cp(f=p.f[keep], uv=p.uv[keep], m=np.asarray(p.m)[keep])
@asset('OverturnedCart', Z_, 'รถเข็นคว่ำ')
def overturnedcart(st):
    """the food cart of the street set tipped on its side, wheels in the air, its counter things spilled; the market umbrella lies behind it on its rim, so that ribs, pole and hanging cloth can be read"""
    if st.k == 'S': return A_.overturnedcart(st)
    from .b_street import foodcart, stool
    from .a_vehicles import gasbottle
    H = st.k == 'H'; g = RG(531); rest_ = lambda q: q.mv(0, 0, -q.bb()[0][2]); c = without(foodcart(st), lambda a, b: (a[1] > .18 and b[2] < .80 and not (a[2] > .5 and b[1] < .42)) or (a[1] > .25 and a[2] < .03)); c = c.rot('x', 97 if H else 95).rot('z', 11); z0 = np.quantile(c.v[:, 2], .004); c = c.mv(0, 0, -z0); v = c.v.copy(); v[:, 2] = np.where(v[:, 2] < .004, .004 + .02 * np.clip(v[:, 2], -.2, 0), v[:, 2]); q = (c.bb()[0] + c.bb()[1]) / 2; c = c.cp(v=v - [q[0], q[1], 0]); X = c.bb()[1]; o = [c]
    u = umbrella8(st, 1.02, 1.62, '#a8332a', 8, .12, 7, '#a8332a', base=False).mv(0, 0, -1.62).rot('x', 112).rot('y', 7); u = rest_(u); v = u.v.copy(); lw = np.clip(1 - v[:, 2] / .35, 0, 1); v[:, 2] = np.maximum(v[:, 2] - .05, .004 + .010 * np.abs(sin(v[:, 0] * 11))); v[:, 1] += .05 * lw * sin(v[:, 0] * 6); o.append(u.cp(v=v).rot('z', -34).mv(X[0] + .72, .62, 0))
    o.append(rest_(gasbottle(st).rot('x', 90).rot('z', 62)).mv(-X[0] - .30, -.42, 0)); b = K.bowl(st, .072, .05, 'ceramic', 20).tint(hc(st, '#e8efe6')) if hasattr(K, 'bowl') else A_.bowl(st, .072, .05, 'ceramic', 20).tint(hc(st, '#e8efe6'))
    for i in range(9): a = -2.5 + 1.9 * g.random(); d = .95 + .75 * g.random(); o.append(rest_(b.rot('x', (0, 180, 105)[i % 3])).rot('z', g.random() * 360).mv(cos(a) * d * 1.25, sin(a) * d, 0))
    o.append(rest_(A_.pot_(st, .15, .24, 'steel', False).rot('x', 82).rot('z', 30)).mv(-.55, -1.28, 0)); m = np.linspace(0, 2 * pi, 25); S = np.stack([np.stack([cos(m) * r * .40 * (1 + .22 * sin(m * 3) + .1 * sin(m * 5)), sin(m) * r * .24 * (1 + .22 * sin(m * 3) + .1 * sin(m * 5)), np.full(25, .006 * (1 - r ** 4) + .0008)], 1) for r in (.05, .5, .85, 1.)]); S[:, -1] = S[:, 0]
    if not H: o.append(agree(grid(S, 'broth'), np.broadcast_to((0, 0, 1.), S.shape)).mv(-.22, -1.40, 0))
    o.append(rest_(K.rbox(.36, .27, .24, .01, 'plastic').rot('y', 90).rot('z', 24) if False else bx(st, .36, .27, .24, .012, 'plastic').rot('y', 90).rot('z', 24)).tint(hc(st, '#2f6fa8')).mv(.62, -1.18, 0))
    for x, y, r, k, c_ in ((-1.55, -1.05, 40, 92, '#b3261f'), (1.35, -.95, -70, 180, '#1f56a8')): o.append(rest_(stool(st, hc(st, c_)).rot('x', k)).rot('z', r).mv(x, y, 0))
    return fin(st, join(o) + tuft(st, 1.05, 70, .3, 82), 103, .006, (0, 0), 1.5, 1, drop=False)
@asset('GhostlySwing', Z_, 'ชิงช้าร้าง')
def swing(st): return A_.swing(st) if st.k == 'S' else sw(A_.swing(st), cloth='cottoncloth', teak='agedteak', gilt='oldbrass', weave='cottoncloth')
@asset('PaperTalisman', Z_, 'ยันต์กระดาษ')
def talisman(st): return A_.talisman(st) if st.k == 'S' else sw(A_.talisman(st), cloth='cottoncloth', teak='agedteak')
@asset('RustyWheelchair', Z_, 'รถเข็นคนไข้เก่า')
def wheelchair(st): return A_.wheelchair(st) if st.k == 'S' else sw(A_.wheelchair(st), cloth='cottoncloth')
@asset('OldTV', Z_, 'โทรทัศน์เก่า')
def oldtv(st):
    if st.k == 'S': return A_.oldtv(st)
    p = sw(A_.oldtv(st), cloth='cottoncloth', teak='rubteak', gilt='oldbrass'); i = np.where(p.f < 0, p.f[:, [2]], p.f); P = p.v[i]; n = nz(np.cross(P[:, 2] - P[:, 0], P[:, 3] - P[:, 1])); c = P.mean(1)      # the frame round the tube looked inwards
    b = (p.m == mid('plastic')) & (n[:, 1] > .3) & (np.abs(c[:, 0] + .085) < .235) & (c[:, 1] < -.18) & (c[:, 2] > .36) & (p.f[:, 3] >= 0); f, u = p.f.copy(), p.uv.copy(); f[b], u[b] = f[b][:, ::-1], u[b][:, ::-1]; return Part(p.v, f, u, p.m, p.c)
