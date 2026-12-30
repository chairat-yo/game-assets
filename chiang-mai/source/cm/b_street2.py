"""Street set rebuilt from photographs, part 2: boats of the river Ping, bamboo raft, ox cart. Front looks to -y, z = 0 is the lowest point (boats: the river stands at z = 0.12)."""
import numpy as np, math
from .geo import *
from . import kit as K
from .assets import asset
from .a_props import A3, RG, sin, cos, pi, bx, rd, rr, ringt, pipe, rod, wire, turn, ball, both, soft, spl, slab, skin, agree, gnorm, plate, tuft, ivy2 as ivy, cutslab, blade, garland, khomlamp, bamboo, lash, basket
from .a_vehicles import fin
from .b_street import lin, paint, panel, poly, mark, mark_on, ruv, asp, tyre2, stool, verts_of, aged, dull, rustat, casing, wirebasket
def halfcane(st, L, r, seed=0, m='stpaint', n=6, node=.30, inner=True):
    """split bamboo along +y from 0 to L, hollow side down, with its joints; lies on z = 0"""
    n = (n, 4, 3)[st.lod]; g = RG(seed); a = np.linspace(0, pi, n + 1); y = [0., L]; k = [1., 1.]
    if st.lod == 0:
        for q in np.arange(node * (.3 + .6 * g.random()), L - .03, node): y += [q - .010, q, q + .010]; k += [1., 1.10, 1.]
    i = np.argsort(y); y, k = A3(y)[i], A3(k)[i] * (1 + .03 * np.sin(A3(y)[i] * 5 + seed)); P = np.stack([np.stack([cos(a) * r * q, np.full(n + 1, t), sin(a) * r * q], 1) for t, q in zip(y, k)]); o = agree(grid(P, m), np.stack([cos(a), 0 * a, sin(a)], 1)[None].repeat(len(y), 0))
    if inner: I = np.stack([np.stack([cos(a) * r * .84, np.full(n + 1, t), sin(a) * r * .84], 1) for t in (0., L)]); o = o + agree(grid(I, 'bamboo'), -np.stack([cos(a), 0 * a, sin(a)], 1)[None].repeat(2, 0)).tint((.55, .5, .42)) + join([agree(grid(np.stack([P[e], I[e]]), 'bamboo'), (0, s, 0)) for e, s in ((0, -1.), (-1, 1.))])
    return o
def curtain(st, w, h, tie=.55, seed=0, c=(1, 1, 1), gather=.16, side=0.):
    """light curtain on a rail along x, top at z = 0, tied together at a post at `side` (-1..1) of its width and falling open below"""
    n, k = ((33, 12), (13, 6), (7, 4))[st.lod]; g = RG(seed); s = np.linspace(-1, 1, n); t = np.linspace(0, 1, k); f = 6 + seed % 3; ph = g.random() * 6; P = []
    for q in t:
        d = np.exp(-((q - tie) / .20) ** 2); wd = 1 - (1 - gather) * d * (1 if q < tie else 1) ; wd = wd * (1 if q < tie else .62 + .38 * d); x0 = side * w / 2 * (sstep(0, tie, q)); sag = -.10 * h * (1 - np.abs(s) ** 2) * math.sin(min(q / tie, 1) * pi) * .6; P.append(np.stack([x0 + s * w / 2 * wd * (1 - .10 * q), (.030 + .022 * q) * np.sin(s * f * pi + ph + .8 * q) * (1 - .5 * d) + .015 * np.sin(q * 5 + ph), -q * h + sag], 1))
    p = slab(np.stack(P), .003, 'cloth').tint(c); o = [p]
    if st.lod < 2: o.append(ringt(st, gather * w / 2 * 1.02 + .012, .010, 'cloth', 14, 5).sc(1, .55, 1).tint(A3(c) * .8).mv(side * w / 2, 0, -tie * h))
    return join(o)
def cover(st, w, l, h, seed=0, m='cloth', c=(.1, .1, .1), f=9):
    """tarpaulin thrown over a machine: flat top with bumps, folds that open towards the hem; stands on z = 0"""
    n, R = ((56, 10), (24, 6), (12, 4))[st.lod]; a = 2 * pi * np.arange(n) / n; P = []; ca, sa = np.sign(cos(a)) * np.abs(cos(a)) ** .62, np.sign(sin(a)) * np.abs(sin(a)) ** .62
    for q in np.linspace(0, 1, R):
        r = min(q * 1.9, 1.) * (.96 + .13 * q); fold = 1 + (.012 + .085 * sstep(.45, 1, q)) * np.sin(a * f + 1.3 * np.sin(a * 2 + seed)) * sstep(.3, .6, q); z = h * (1 - sstep(.42, 1.02, q) ** 1.1 * .97) + .03 * np.sin(a * 2 + seed) * sstep(0, .3, q) * (1 - q); P.append(np.stack([ca * w / 2 * max(r, .004) * fold, sa * l / 2 * max(r, .004) * fold, z], 1))
    P = np.stack(P); P[..., 2] = np.maximum(P[..., 2] + .012 * vnoise(P.reshape(-1, 3), 6, seed, 2).reshape(P.shape[:2]) * (P[..., 2] > .03), .004); N = np.dstack([P[..., :2], P[..., 2] * 0 + .3]); return agree(grid(P, m, wv=True), N).tint(c) + agree(grid(P * [.985, .985, 1] - [0, 0, .004], m, wv=True), -N).tint(A3(c) * .6)
def slatchair(st, c, m='teak'):
    """wooden chair with an upright slatted back, looking to -y"""
    B = lambda *a, **k: bx(st, *a, .004, m, **k); o = [B(.036, .036, .40).mv(x, -.19, .20) for x in (-.18, .18)] + [B(.036, .036, .88).rot('x', -5).mv(x, .215, .435) for x in (-.18, .18)] + [B(.42, .056, .020).mv(0, -.18 + .066 * i, .41) for i in range(6 if st.lod < 2 else 1)] + [B(.40, .024, .07).mv(0, .25, .83), B(.40, .022, .045).mv(0, .228, .52), B(.38, .022, .035).mv(0, -.19, .20)] + [B(.034, .012, .28).rot('x', -5).mv(-.13 + .065 * i, .24, .675) for i in range(5 if st.lod < 2 else 0)] + [B(.022, .40, .030).mv(x, 0, .30) for x in (-.18, .18)]
    return join(o).tint(c)
def lifejacket(st, c, seed=0):
    """foam life jacket lying flat, 0.52 x 0.40 x 0.08"""
    o = [soft(st, .24, .42, .075, .03, .05, 'cloth').tint(c).mv(s * .128, 0, 0) for s in (-1, 1)] + [bx(st, .52, .028, .008, .002, 'cloth').tint((.03, .03, .03)).mv(0, y, .036) for y in (-.10, .10)] + [bx(st, .05, .034, .014, .003, 'plastic').tint((.02, .02, .02)).mv(0, y, .042) for y in (-.10, .10)]; return join(o)
def fender(st, R=.285, Rr=.165, W=.165):
    """worn out tyre without a wheel, axis along x: open bead, hollow inside, three grooves"""
    H = R - Rr; p = [(R, 0.), (R - .003, .10), (R - .012, .105), (R - .012, .125), (R - .002, .13), (R - .006, .33), (R - H * .10, .42), (R - H * .35, .50), (R - H * .72, .47), (Rr + .004, .40), (Rr, .33), (Rr + .012, .32), (R - H * .55, .42), (R - .022, .30), (R - .018, 0.)] if not st.lod else [(R, 0.), (R - .008, .36), (R - H * .4, .50), (Rr, .36), (R - .02, .28), (R - .018, 0.)]
    q = [(r_, z * W) for r_, z in p]; q = q + [(r_, -z) for r_, z in q[::-1][1:]]; n = max(10, st.n(34)); a = 2 * pi * np.arange(n) / n; P = np.stack([np.stack([np.full(n, z), cos(a) * r_, sin(a) * r_], 1) for r_, z in q]); C = np.stack([np.stack([np.full(n, z), cos(a) * (R - H * .45), sin(a) * (R - H * .45)], 1) for r_, z in q]) * [0, 1, 1]
    g_ = grid(P, 'rubber', wv=True); return agree(g_, (P - C) * np.where(np.arange(len(q)) < len(q) - 1, 1, 1)[:, None, None]).tint((1.5, 1.45, 1.4))
# ------------------------------------------------------------------ scorpion-tail boat
@asset('ScorpionTailBoat', 'Vehicles', 'เรือหางแมงป่อง')
def scorpionboat(st):
    """What the photographs show (Commons: Scorpion boat, seen from behind on the Ping; press pictures of the same boats from the side and lying beside bamboo rafts)
    1 long flat river boat, about 11 m, beam 1.75 m, dark brown planks with a rub rail and a wash board on top; low spoon bow with a small deck
    2 behind, both wash boards rise from the gunwale as broad bands, bend inwards and meet in one narrow upright tail 2.2 m above the gunwale: the scorpion
    3 the top edge of the tail is cut to a V with two pointed ears; the whole edge has a dark moulding set with small bright knobs
    4 on the tail hangs a yellow cloth with two columns of dark scroll work
    5 square transom of flat boards under the tail; between both stands a car engine with a long bare shaft that dips into the river sideways
    6 low gable roof on thin dark steel posts: split bamboo from ridge to eaves, painted yellow, a pale woven mat in a dark frame on each side, crossed sticks tied over the ridge
    7 behind the gable a second flat roof of split bamboo that lies lengthwise, round ends outwards
    8 white curtains tied to the posts, wooden chairs with slatted backs, orange life jackets under the roof, blue plastic stool of the boatman
    9 four car tyres on ropes along each side; gilt name on the planks
    10 water line dark and slimy, planks bleached above, yellow paint worn off the bamboo joints"""
    H = st.k == 'H'; g = RG(51); o = []; tg = lambda t: t[st.lod]; W = 'teakdark'; wc = A3([1.12, 1.10, 1.18]) if not H else A3([1.5, 1.5, 1.45]); yel = lin('#d9b163') if not H else lin('#8f7a48'); stl = lin('#33302d') if not H else lin('#4a3428'); B = lambda *a, m=W, b=.004, **k: bx(st, *a, b, m, **k)
    Yk = [-5.90, -5.62, -5.1, -4.4, -3.2, -1.2, 1.2, 2.8, 3.9, 4.75]; f = lambda v: spl(Yk, v); zb, wb, wg, zg = f([.56, .40, .25, .12, .02, 0, 0, .02, .07, .15]), f([.20, .30, .42, .54, .62, .66, .66, .64, .61, .57]), f([.36, .47, .62, .76, .85, .875, .875, .872, .85, .81]), f([.80, .765, .72, .67, .63, .61, .61, .625, .65, .68])
    # ---- hull: bottom, chine, three strakes with caulked seams
    T = [(-1, 0, 0)]; S = [(0., 0.), (.5, 0.), (.92, 0.), (1., .012)] if not st.lod else [(0., 0.), (1., 0.)]; e = .012
    for a_, b_ in ((.0, .36), (.36, .70), (.70, 1.0)): S += [('s', a_ + .004, .006), ('s', a_ + e * 2, 0), ('s', (a_ + b_) / 2, 0), ('s', b_ - e * 2, 0), ('s', b_ - .004, .006)] if not st.lod else [('s', b_, 0)]
    ys = np.unique(np.r_[np.linspace(-5.9, -4.2, tg((12, 6, 4))), np.linspace(-4.2, 3.2, tg((22, 9, 5))), np.linspace(3.2, 4.75, tg((9, 5, 3)))])
    def sec(y, off=0.):
        zb_, wb_, wg_, zg_ = float(zb(y)), float(wb(y)), float(wg(y)), float(zg(y)); r = []
        for q in S:
            if q[0] == 's': t = q[1]; x = wb_ + (wg_ - wb_) * t ** .72; z = zb_ + .03 + (zg_ - zb_ - .03) * t; r.append((x - q[2] - off, z + off * .4 * (1 - t)))
            else: r.append((max(wb_ * q[0] - off * (q[0] > .9), 0), zb_ + q[1] + off))
        r = A3(r); return np.r_[np.c_[-r[::-1, 0], r[::-1, 1]], r[1:]]
    G = np.stack([np.insert(sec(y), 1, y, 1) for y in ys]); I = np.stack([np.insert(sec(y, .032), 1, y, 1) for y in ys]); ctr = np.stack([0 * ys, ys, zg(ys)], 1)[:, None]; hull_ = agree(grid(G, W), G - ctr); inn = agree(grid(I, W), ctr - I); o += [hull_.tint(wc), inn.tint(wc * .8)]
    # transom and bow board
    def endboard(y, d, t): q = sec(y); n_ = len(q); half = q[n_ // 2:]; X = np.linspace(-1, 1, tg((13, 5, 3))); P = np.stack([np.stack([X * h_[0], np.full(len(X), y + d * (1 - abs(X) ** 6) * .0), np.full(len(X), h_[1])], 1) for h_ in half]); sg = 1 if d > 0 else -1; return agree(grid(P, W), (0, sg, 0)) + agree(grid(P - [0, sg * t, 0], W), (0, -sg, 0))
    o += [endboard(4.75, 1, .035).tint(wc * .9), endboard(-5.90, -1, .03).tint(wc)]; zt = float(zg(4.75)); wt_ = float(wg(4.75)); o += [B(2 * wt_ + .06, .075, .06).tint(wc * .8).mv(0, 4.745, zt + .005), B(2 * wt_ - .1, .05, .05).tint(wc * .7).mv(0, 4.70, .36)] + [B(.05, .030, zt - .20).tint(wc * .8).mv(s * .36, 4.768, .44) for s in (-1, 1)]
    # rub rail, wash board, cap
    yr = np.linspace(-5.88, 4.76, tg((40, 16, 8)))
    for s in (-1, 1):
        R_ = np.stack([s * (wg(yr) + .018), yr, zg(yr) - .010], 1); o.append(sweep(R_, rr(.050, .070, .014, 3 if not st.lod else 1), W, up=(0, 0, 1)).tint(wc * .85))
        yw = np.linspace(-4.75, 2.9, tg((26, 10, 5))); hw = .175 * sstep(-4.78, -4.35, yw); P = np.stack([np.stack([s * (wg(yw) + .004 - .012 * k), yw, zg(yw) + .01 + hw * k], 1) for k in np.linspace(0, 1, 3 if not st.lod else 2)]); o.append(slab(P, .024, W, uv=np.stack(np.broadcast_arrays(yw[None], np.linspace(0, .17, len(P))[:, None] + .3 * s), -1)).tint(wc * 1.15)); C = P[-1] + [0, 0, .010]; o.append(sweep(C, rr(.050, .026, .008, 2 if not st.lod else 1), W, up=(0, 0, 1)).tint(wc * .9))
        o += [B(.030, .045, .17).tint(wc * .8).mv(s * (float(wg(y)) - .020), y, float(zg(y)) + .095) for y in np.arange(-4.2, 2.8, 1.15)] if not st.lod else []
    # ribs, floor boards, fore deck, engine bearers
    for y in np.arange(-4.6, 4.5, tg((.62, 1.4, 9))): q = sec(y, .034 + .018); q = q[3 if not st.lod else 1:-3 if not st.lod else -1]; o.append(sweep(np.c_[q[:, 0], np.full(len(q), y), q[:, 1]], rr(.045, .036, .006, 1), W, up=(0, 1, 0)).tint(wc * .7))
    nf = tg((8, 4, 1)); fy = np.linspace(-4.7, 4.55, tg((14, 6, 3)))
    for i in range(nf):
        if H and i in (2, 5): yy = fy[fy < (.8 if i == 2 else -1.6)]
        else: yy = fy
        x = (i + .5) / nf * 2 - 1; hw = np.minimum(wb(yy) + .10, .765); o.append(sweep(np.stack([x * hw, yy, np.maximum(zb(yy) + .16, .29)], 1), rr(1.51 / nf - .008, .022, .004, 1), W).tint(wc * 1.25 * st.tints(1, .16)[0]))
    nd = tg((9, 4, 1)); yd = np.linspace(-5.86, -4.78, nd + 1)
    for i in range(nd): y = (yd[i] + yd[i + 1]) / 2; o.append(B(2 * float(wg(y)) - .05, yd[1] - yd[0] - .008, .024).tint(wc * 1.3 * st.tints(1, .18)[0]).mv(0, y, float(zg(y)) - .012 + .012))
    o += [B(2 * float(wg(-4.76)) - .06, .05, .30).tint(wc).mv(0, -4.755, float(zg(-4.76)) - .15), rod(st, (0, -5.35, .62), (0, -5.35, 1.02), .035, W, 12).tint(wc * 1.2), rod(st, (-.11, -5.35, .93), (.11, -5.35, .93), .017, 'metal', 8).tint(stl)]
    # ---- the scorpion's tail
    E = catmull(A3([(.865, 2.55, .815), (.868, 3.05, .855), (.850, 3.50, .930), (.785, 3.93, 1.06), (.635, 4.30, 1.24), (.450, 4.56, 1.45), (.335, 4.77, 1.77), (.278, 4.94, 2.16), (.270, 5.05, 2.55), (.300, 5.09, 2.90)]), tg((6, 3, 2))); L = catmull(A3([(.872, 2.55, .64), (.876, 3.05, .645), (.862, 3.50, .69), (.800, 3.90, .82), (.660, 4.20, 1.00), (.470, 4.42, 1.22)]), tg((6, 3, 2))); j5 = 5 * tg((6, 3, 2)) + 1; J = tg((5, 3, 2))
    for s in (-1, 1): P = np.stack([L * (1 - t) + E[:j5] * t for t in np.linspace(0, 1, J)]) * [s, 1, 1]; o.append(slab(P, .030, W, uv=np.stack(np.broadcast_arrays(np.linspace(0, 2.6, P.shape[1])[None], np.linspace(0, .3, J)[:, None] + .3 * s), -1)).tint(wc * 1.1)); o.append(wire(L[len(L) // 3:] * [s, 1, 1], .018, st.n(7, 4), W).tint(wc * .7))
    D = np.r_[[L[-1] + (E[j5 - 1] - L[-1]) * t for t in np.linspace(0, 1, 4)[:-1]], E[j5 - 1:]]; dl = np.r_[0, np.linalg.norm(np.diff(D, axis=0), axis=1).cumsum()]; dl /= dl[-1]; k = tg((26, 11, 6)); Dq = np.stack([np.interp(np.linspace(0, 1, k), dl, D[:, i]) for i in range(3)], 1); sx = np.linspace(-1, 1, tg((17, 9, 5))); tt = np.linspace(0, 1, k)
    def tail(s, i, off=0.): q = Dq[i]; v = np.clip(1 - np.abs(s), 0, 1) ** 1.15; return np.stack([s * q[0], np.full(len(s), q[1]) - .085 * (1 - s ** 2) * (1 - .4 * tt[i]) + off, q[2] - .20 * v * sstep(.55, 1, tt[i])], 1)
    TP = np.stack([tail(sx, i) for i in range(k)]); o.append(slab(TP, .030, W, uv=np.stack(np.broadcast_arrays(np.linspace(0, 1.9, k)[:, None], sx[None] * .3 + .7), -1)).tint(wc * 1.1)); top = TP[-1]
    edge = np.r_[E[:-1] * [1, 1, 1], top[::-1], (E[:-1] * [-1, 1, 1])[::-1]]; edge = edge[np.r_[True, np.linalg.norm(np.diff(edge, axis=0), axis=1) > .004]]; mc = lin('#231a14') if not H else lin('#3a332a'); o.append(sweep(edge, rr(.048, .046, .010, 2 if not st.lod else 1), W, up=(0, -.35, 1)).tint(wc * .55))
    if st.lod < 2: m_ = tg((92, 40, 0)); q = resample(edge, m_); T_ = nz(np.gradient(q, axis=0)); out = nz(np.cross(T_, (0, -1., .25))); kb = A3([RG(3).random(m_)]).T; o.append(arr(ball(st, .0145, 'stpaint', 8), None, q + out * .030, None, np.where(kb > .16, lin('#cbb98a') if not H else lin('#6b5f48'), lin('#a03a2a') if not H else lin('#4a3028'))[kb[:, 0] > (.0 if not H else .35)] if not H else lin('#6b5f48'))) if not H else o.append(arr(ball(st, .0145, 'stpaint', 8), None, (q + out * .030)[kb[:, 0] > .35]).tint(lin('#6b5f48')))
    o += [K.horn(np.array([top[i], top[i] + [d * .035, .02, .09], top[i] + [d * .02, .05, .19]]), A3([.030, .022, .003]), W, .8).tint(wc * .6) for i, d in ((0, -1), (-1, 1))]
    # the yellow cloth hangs on the outer side of the tail
    i0, i1 = (0, k - 1); cs = np.linspace(-1, 1, tg((21, 9, 5))) * .93; CP = np.stack([tail(cs, i, .026 + .006 * math.sin(i * 1.1)) + [0, .006, 0] for i in range(k)]); CP[0, :, 2] -= .03 + .012 * np.cos(cs * 7); CP[:, :, 1] += .006 * np.sin(cs * 14 + 1)[None] * (1 - tt[:, None]); s_, t_ = np.meshgrid(np.linspace(0, 1, len(cs)), 1 - tt, indexing='xy'); cl = agree(grid(CP, 'stprint', ruv('P:tailcloth', s_, t_)), np.broadcast_to((0, 1., .1), CP.shape)); ck = agree(grid(CP - [0, .004, 0], 'cloth'), np.broadcast_to((0, -1., 0), CP.shape)).tint(lin('#c9800f') if not H else lin('#6a5530'))
    if H:                                                                       # torn: the lower corner and a long slit are gone
        def torn(p): c = p.v[np.where(p.f < 0, p.f[:, [2]], p.f)].mean(1); n_ = vnoise(c, 5, 3, 2) * .12; kp = ~(((c[:, 2] < 1.62 + .9 * (c[:, 0] + .1) + n_) & (c[:, 0] < .30)) | ((np.abs(c[:, 0] - .10 - n_ * .3) < .035) & (c[:, 2] < 2.1))); return p.cp(f=p.f[kp], uv=p.uv[kp], m=p.m[kp])
        cl, ck = torn(cl).tint((.42, .38, .34)), torn(ck)
    o += [cl, ck]
    if not H: o += [garland(st, catmull(A3([top[1] + [0, .05, .0], top[len(top) // 2] + [0, .07, -.10], top[-2] + [0, .05, 0]]), 8), .020, '#f0a020', '#d8561c', 3)]
    # ---- roof: posts, beams, gable of split bamboo
    ya, yb, xe, ze, zr = -4.72, 2.36, 1.10, 1.98, 2.42; py = [-4.55, -3.2, -1.85, -.5, .85, 2.2]; px = .822; tb = lambda a, b, r=.016, m='metal': rod(st, a, b, r, m, 8).tint(stl); sagr = (lambda y: .0 * y) if not H else (lambda y: .20 * np.exp(-((y + 1.4) / 1.3) ** 2)); lean = 0 if not H else .0
    zz = lambda x: zr - (zr - ze) * np.abs(x) / xe
    for y in py:
        dz = float(sagr(y))
        for s in (-1, 1): o.append(B(.036, .036, zz(px) - .05 - dz - (float(zg(y)) - .05), m='metal', b=.003).tint(stl if (y, s) != (2.2, 1) or H else lin('#3f7f9a')).mv(s * px, y, (zz(px) - .05 - dz + float(zg(y)) - .05) / 2)); o.append(B(.012, .09, .12, m='steel', b=.002).tint(stl * 1.5).mv(s * (px + .010), y, float(zg(y)) + .05) if not st.lod else Part())
        o += [tb((s * (xe - .04), y, zz(xe - .04) - .030 - dz), (0, y, zr - .030 - dz), .014) for s in (-1, 1)] + [tb((-px, y, zz(px) - .06 - dz), (px, y, zz(px) - .06 - dz), .012)]
    yy = np.linspace(ya + .05, yb - .02, tg((15, 7, 4)))
    o += [wire(np.stack([0 * yy + s * x, yy, zz(x) - .050 - sagr(yy)], 1), .014, st.n(7, 4), 'metal').tint(stl) for s in (-1, 1) for x in (px, .42)] + [wire(np.stack([0 * yy, yy, zr - .045 - sagr(yy)], 1), .016, st.n(7, 4), 'metal').tint(stl)]
    th_ = math.degrees(math.atan2(zr - ze, xe)); Ls = math.hypot(zr - ze, xe) + .03; r = .044; n = tg((82, 41, 20)); r = r * (82 / n) ** .92; V = [halfcane(st, Ls, r, 20 + i, inner=st.lod < 2) for i in range(tg((4, 2, 1)))]; pt = (yb - ya) / n
    for s in (-1, 1):
        xs = np.linspace(.02, xe, 3); u = np.stack([np.stack([0 * yy + s * x, yy, zz(x) - .016 - sagr(yy)], 1) for x in xs]); o.append(slab(u, .010, 'weave').tint((.40, .36, .30)) if not H else cutslab(u, .010, 'weave', lambda c: np.hypot((c[:, 0] - .5) / .42, (c[:, 1] + 1.3) / .75) > .9 + .2 * vnoise(c, 5, 2, 2)).tint((.3, .3, .26)))
        y = ya + (np.arange(n) + .5) * pt; keep = np.ones(n, bool)
        if H: keep = (g.random(n) > .16) & ~((np.abs(y + 1.35 - .5 * s) < .62) & (g.random(n) < .85))
        t = st.tints(n, .10, .03) * (1 - .35 * (g.random((n, 1)) ** 4)); sl = g.normal(size=n) * tg((.012, .006, 0)); R0 = rotm('z', -90 * s) @ np.eye(3)
        for i, v in enumerate(V):
            w = keep & (np.arange(n) % len(V) == i); M = np.stack([rotm('y', s * th_) @ rotm('z', -90 * s + (g.normal() * 1.0 if not H else g.normal() * 3.0)) for _ in range(int(w.sum()))]) if w.any() else np.zeros((0, 3, 3)); Q = np.stack([s * (.0 + sl[w]), y[w], zr + .002 - sagr(y[w]) - .0 * sl[w]], 1); o.append(arr(v, M, Q, None, t[w]).tint(lambda v_: 1.) if len(Q) else Part())
        # mat in a dark frame
        if st.lod < 2: xm = (.20, .86); ym = np.linspace(-3.5, 1.35, tg((13, 6, 0))); off = r + .012; m1 = np.stack([np.stack([0 * ym + s * x, ym, zz(x) + off / math.cos(math.radians(th_)) - sagr(ym)], 1) for x in np.linspace(*xm, 4)]); o.append((slab(m1, .008, 'weave').tint((1.15, 1.08, 1.0)) if not H else cutslab(m1, .008, 'weave', lambda c: np.hypot((np.abs(c[:, 0]) - .6) / .45, (c[:, 1] + 1.0) / .9) > .95 + .25 * vnoise(c, 4, 6, 2)).tint((.62, .60, .52)))); fr = [m1[0], m1[-1]] + [m1[:, i] for i in (0, len(ym) // 2, -1)]; o += [wire(q_ + [0, 0, .010], .014, st.n(6, 4), 'bamboo').tint((.45, .36, .26)) for q_ in fr]
    # ridge pole, eaves pole and crossed sticks
    o += [wire(np.stack([0 * yy, yy * 1.004, zr + r * .85 - sagr(yy)], 1), .030, st.n(9, 5), 'stpaint').tint(yel)] + [wire(np.stack([0 * yy + s * (xe - .05), yy, zz(xe - .05) - .030 - sagr(yy)], 1), .017, st.n(7, 4), 'bamboo').tint((.55, .45, .33)) for s in (-1, 1)]
    for y in (ya - .02, -3.55, -2.35, -1.15, .05, 1.25, yb + .02):
        long_ = y in (ya - .02, yb + .02); dz = float(sagr(y))
        for s in (-1, 1): a_, b_ = A3([-s * (.17 if long_ else .13), y + s * .016, zr + r * 1.6 + (.080 if long_ else .055) - dz]), A3([s * (xe + .03 if long_ else .40), y + s * .016, zz(xe + .03 if long_ else .40) + r * 1.55 - dz]); o.append(bamboo(st, a_, b_, .017, seed=int(y * 7) + 40 + s, node=.28).tint((.95, .78, .42) if not H else (.6, .55, .45))) if not (H and (int(y * 10) + s) % 3 == 0) else None
        o.append(lash(st, (0, y, zr + r * 1.5 - dz), (0, 1, 0), .030)) if not st.lod else None
    # flat roof behind, canes lengthwise
    y0, y1 = 2.44, 4.10; zc = lambda x: 2.33 - .085 * (x / 1.02) ** 2; n2 = tg((25, 13, 7)); v2 = [halfcane(st, y1 - y0, .0415 * (25 / n2) ** .9, 60 + i, inner=st.lod < 2) for i in range(tg((3, 2, 1)))]
    for i in range(n2):
        if H and (i in (4, 5, 13) or g.random() < .10): continue
        x = -1.0 + 2.0 * (i + .5) / n2; o.append(v2[i % len(v2)].tint(st.tints(1, .10, .03)[0]).rot('y', math.degrees(math.atan2(.17 * x, 1.04))).rot('z', g.normal() * .5).mv(x, y0 + g.normal() * .015, zc(x) - (.25 * sstep(0, 1, (x - .3) / .7) if H else 0)))
    Xc = np.linspace(-1.02, 1.02, tg((9, 5, 3))); o += [wire(np.stack([Xc, 0 * Xc + y, zc(Xc) - .020 - (.25 * sstep(.3, 1., Xc) if H else 0)], 1), .015, st.n(7, 4), 'metal').tint(stl) for y in (2.52, 3.27, 4.02)]
    o += [B(.034, .034, zc(.9) - .03 - .70, m='metal', b=.003).tint(stl).mv(s * .86, y, (zc(.9) - .03 + .70) / 2 - (.11 if H and s > 0 else 0)) for s in (-1, 1) for y in (3.98,)] + [B(.034, .034, .35, m='metal', b=.003).tint(stl).mv(s * .86, 2.52, 2.06) for s in (-1, 1)]
    # ---- curtains, chairs, life jackets, lamps
    cw = lin('#dcdad2') if not H else lin('#6e6a5c'); q_ = [(y, s) for y in py[:-1] for s in (-1, 1)]
    for i, (y, s) in enumerate(q_):
        if (H and i in (1, 2, 5, 8)) or (not H and i == 7): continue
        cu = curtain(st, .78 if i % 3 else .62, 1.04 * (1 if not H else .85), .50 + .05 * (i % 3), i, cw, .15, -1 if i % 2 else -.95).rot('z', 90); o.append(cu.mv(s * (px - .045), y + .40, zz(px) - .075 - float(sagr(y))))
    cc = A3([1.15, 1.0, .88]) if not H else A3([.85, .85, .8]); ch = slatchair(st, cc)
    for i, y in enumerate((-3.9, -3.05, -2.2, -1.35, -.5, .35, 1.2)):
        for s in (-1, 1):
            if H and (i, s) in ((1, 1), (3, -1), (5, 1)): continue
            c_ = ch.tint(st.tints(1, .12)[0]); o.append((c_ if not (H and (i, s) in ((2, 1), (4, -1))) else c_.rot('x', 88).mv(0, 0, .22)).rot('z', 4 * math.sin(i * 3 + s) + (180 if i % 2 else 0)).mv(s * .40, y, float(zb(y)) + .30))
    org = lin('#d8541c') if not H else lin('#7a4a34'); lj = lifejacket(st, org); o += [lj.rot('z', 90 + 5 * math.sin(i * 2)).rot('y', -s * th_ * .9).mv(s * .55, yv, zz(.55) - .150 - .078 * j - float(sagr(yv))) for s in (-1, 1) for i, yv in enumerate((-2.55, -1.2, .15, 1.45)) for j in range(2 if i % 2 else 1)] if st.lod < 2 and not H else [lj.mv(.2, .9, .36), lj.rot('z', 50).mv(-.3, -2.9, .34)] if st.lod < 2 else []
    if st.lod < 2: o += [tb((-px, y, zz(px) - .13), (px, y, zz(px) - .13), .008) for y in (-2.85, -2.25, -1.5, -.9, -.15, .45, 1.15, 1.75)] if not H else []
    o += [khomlamp(st, .10, .20, on=not H or y > 0).mv(0, y, zr - .33 - float(sagr(y))) for y in (-3.85, -.5, 1.6) if not (H and y < -3)] + [rod(st, (0, y, zr - .23 - float(sagr(y))), (0, y, zr - .05 - float(sagr(y))), .003, 'rubber', 4) for y in (-3.85, -.5, 1.6) if not (H and y < -3)]
    # ---- engine with its long shaft
    ec = lin('#5d6468') if not H else lin('#54402f'); al = lin('#a9aaa6') if not H else lin('#6d5c48'); ru = lin('#6e3524'); ye, ze_ = 4.10, .98
    e_ = [bx(st, .30, .56, .34, .02, 'metal').tint(ec).mv(0, -.12, 0), bx(st, .24, .54, .10, .018, 'metal').tint(ec * .8).mv(0, -.12, .215), bx(st, .16, .46, .06, .018, 'ststeel').tint(al * .8).mv(0, -.12, .29), bx(st, .26, .44, .14, .02, 'metal').tint(ec * .5).mv(0, -.10, -.23), lathe([(.02, .16), (.150, .165), (.185, .20), (.188, .24), (.165, .29), (.12, .345), (.075, .40), (.058, .46), (.050, .47), (.002, .47)], st.n(28, 10), 'ststeel', 0, False).rot('x', -90).tint(al)]
    if st.lod < 2:
        e_ += [cyl(.012, .012, .02, 8, .002, 'steel').rot('x', -90).mv(.170 * cos(a), .235, .170 * sin(a)) for a in np.arange(8) * pi / 4] + [cyl(.06, .06, .03, 16, .004, 'metal').tint(ec * .6).rot('x', 90).mv(x, -.42, z) for x, z in ((0, -.10), (.09, .10), (-.10, .14))] + [wire(np.c_[[.06 * cos(a) + (0 if i < 9 else .09 * (i - 8) / 8) for i, a in enumerate(np.linspace(0, 2 * pi, 17))], np.full(17, -.435), [.07 * sin(a) for a in np.linspace(0, 2 * pi, 17)]], .006, 5, 'rubber', closed=True)]
        e_ += [turn(st, [(.09, 0), (.095, .01), (.095, .07), (.085, .08), (.02, .095), (.002, .095)], 20, 'stpaint').tint(lin('#1f1f20') if not H else lin('#4a3a2c')).mv(-.03, -.12, .32), pipe(st, [(.12, -.30, .18), (.22, -.30, .16), (.22, .02, .10), (.24, .14, .02)], .022, .05, 'metal', 9).tint(ru)] + [pipe(st, [(.11, -.28 + .12 * i, .20), (.19, -.28 + .12 * i, .19), (.215, -.26 + .12 * i, .14)], .016, .03, 'metal', 8).tint(ru) for i in range(4)]
        e_ += [pipe(st, [(-.12, -.36, .22), (-.20, -.44, .20), (-.24, -.36, -.05), (-.12, -.30, -.12)], .017, .06, 'rubber', 8), wire(catmull(A3([(-.10, .0, .30), (-.20, .08, .34), (-.24, .20, .10), (-.16, .22, -.10)]), 6), .006, 5, 'rubber'), wire(catmull(A3([(-.06, -.2, .33), (-.18, -.1, .40), (-.27, .05, .20), (-.20, .1, -.15)]), 6), .005, 5, 'rubber').tint((6, .5, .3))] + [wire(catmull(A3([(-.05 + .0 * i, -.28 + .11 * i, .33), (-.13, -.24 + .10 * i, .38), (-.17, -.05, .22 + .02 * i)]), 5), .005, 5, 'rubber') for i in range(4)]
    e_ += [lathe([(.030, 0), (.075, .015), (.080, .03), (.080, .27), (.075, .285), (.030, .30)], st.n(18, 8), 'metal', 0, False).tint(ru * 1.1).rot('x', -72).rot('z', 14).mv(.24, .12, .02), pipe(st, [(.17, .40, .09), (.155, .50, .10), (.15, .58, .02), (.15, .60, -.08)], .026, .05, 'metal', 10).tint(ru * .9)]
    a0, a1 = A3([0, .46, 0]), A3([-.80, 2.62, -.86]); d_ = nz(a1 - a0); e_ += [ball(st, .055, 'ststeel', 14).tint(al).mv(0, .48, 0), rod(st, a0, a0 + d_ * .34, .038, 'stchrome', 12).tint(al), rod(st, a0 + d_ * .32, a1, .0235, 'metal', 10).tint(lin('#4a4441') if not H else ru), rod(st, a0 + d_ * 1.35, a0 + d_ * 1.47, .029, 'metal', 10).tint(lin('#5c5650')), rod(st, a1 - d_ * .10, a1, .030, 'metal', 10).tint(al * .6)]
    bl = slab(np.stack([np.stack([[-.022, -.010, .02], [.022, .010, .02]]), np.stack([[-.038, -.020, .055], [.038, .020, .055]]), np.stack([[-.018, -.012, .098], [.018, .012, .098]])]), .006, 'metal').tint(al * .7); e_.append(join([bl.rot('y', a) for a in (0, 120, 240)] + [turn(st, [(.022, -.03), (.022, .02), (.004, .05)], 10, 'metal').rot('x', -90).tint(al * .6)]).T(M4(np.c_[nz(np.cross(d_, (0, 0, 1.))), d_, nz(np.cross(nz(np.cross(d_, (0, 0, 1.))), d_))], a1 + d_ * .02)))
    e_ += [pipe(st, [(-.10, -.40, .10), (-.12, -.95, .34), (-.12, -1.25, .36)], .015, .10, 'metal', 8).tint(stl * 1.5), rod(st, (-.12, -1.14, .355), (-.12, -1.27, .36), .021, 'rubber', 9)]; en = join(e_); o.append(en.rot('z', 0).mv(0, ye, ze_))
    o += [B(.07, .85, .07).tint(wc * .8).mv(s * .24, 4.05, .575) for s in (-1, 1)] + [B(1.5, .10, .08).tint(wc * .8).mv(0, y, .515) for y in (3.70, 4.36)] + [B(.03, .10, .30, m='metal', b=.004).tint(stl).mv(s * .19, y, .73) for s in (-1, 1) for y in (3.85, 4.15)] + [rod(st, (-.2, 4.0, .80), (.2, 4.0, .80), .02, 'metal', 8).tint(stl)]
    o.append(cover(st, .52, .60, .46, 3, 'cloth', lin('#1b2422') if not H else lin('#3a3d34')).mv(.02, 3.78, 1.02))
    o += [soft(st, .19, .26, .22, .012, .02, 'plastic').tint(lin('#24262a')).mv(-.55, 3.72, .36), soft(st, .17, .30, .34, .03, .04, 'plastic').tint(lin('#c9c5b4') if not H else lin('#6d685a')).mv(.52, 3.75, .40)] + ([turn(st, [(.028, 0), (.028, .03), (.02, .035)], 10, 'plastic').tint(lin('#a8322a')).mv(.52, 3.66, .57), pipe(st, [(.52, 3.70, .565), (.52, 3.73, .62), (.52, 3.84, .62), (.52, 3.87, .565)], .013, .02, 'plastic', 7).tint(lin('#c9c5b4')), wire(catmull(A3([(-.50, 3.75, .48), (-.40, 3.8, .56), (-.25, 3.9, .60), (-.1, 3.9, .75)]), 5), .007, 5, 'rubber').tint((8, .4, .3))] if st.lod < 2 else [])
    o.append(stool(st, lin('#2f7fae') if not H else lin('#4a5a66')).mv(-.20, 2.92, .30)); o.append(turn(st, [(.055, 0), (.06, .01), (.06, .33), (.045, .38), (.02, .40), (.02, .45)], 16, 'stpaint').tint(lin('#b3221c') if not H else lin('#5f352c')).mv(.52, 2.52, .30))
    # ---- tyres on ropes, name, bow garland with three cloths, pole and rope
    ty = fender(st); rp = lin('#8d7a55') if not H else lin('#5a5040')
    for i, y in enumerate((-4.35, -1.95, .55, 2.75)):
        for s in (-1, 1):
            if H and (i + s) % 3 == 0: continue
            x = float(wg(y)) + .125; z = .47; o.append(ty.rot('x', 40 * i).rot('y', 0).mv(s * x, y, z)); c_ = float(zg(y)) + .20; o.append(wire(catmull(A3([(s * (x - .02), y - .012, z + .172), (s * (x + .005), y, z + .29), (s * (x - .06), y + .01, c_ + .015), (s * (x - .15), y + .01, c_ - .01), (s * (x - .155), y, c_ - .12)]), 4), .008, 5, 'weave').tint(rp)) if st.lod < 2 else None
    if st.lod < 2:
        gd = lin('#d6a83a') if not H else lin('#7d6c40')
        for s in (-1, 1): hf = lambda u, v, s=s: np.stack([s * (float(wb(1.6)) + (float(wg(1.6)) - float(wb(1.6))) * np.clip((v - .03) / (float(zg(1.6)) - .03), 0, 1) ** .72 + .003), u, v], -1); o.append(mark_on(st, hf, 'A:boat', 1.62, .415, h=.20, c=gd, dirn=s, side=s, n=4))
    if not H: a_ = np.linspace(0, 2 * pi, 26 >> st.lod); o += [garland(st, np.stack([.062 * cos(a_), -5.35 + .062 * sin(a_), .845 + .05 * cos(a_ - 1.2)], 1), .021, c_, '#f4efe2', i).mv(0, 0, -.04 * i) for i, c_ in enumerate(('#f0a020', '#e06a1a'))]
    if st.lod < 2:
        for i, c_ in enumerate(('#c4286a', '#2f8f4a', '#e8b62a')): c3 = lin(c_) if not H else lin(c_) * .25 + .05; o.append(ringt(st, .042, .012, 'cloth', 16, 5).tint(c3).mv(0, -5.35, .74 - .024 * i)); q = np.linspace(0, 1, 7); w_ = .030 + .012 * i; P = np.stack([np.stack([(-.02 + .02 * i) + sd * (.012 + .02 * q) + .010 * np.sin(q * 7 + i), -5.395 - .03 * np.sin(q * 2.4) - .006 * i, .74 - .024 * i - q * .20], 1) for sd in (-1, 1)]); o.append(slab(P, .002, 'cloth').tint(c3))
        o += [ringt(st, .15 - .006 * i, .010, 'weave', 26, 6).tint(rp * (1 + .1 * i)).mv(.30 + .008 * i, -5.10, .755 + .018 * i) for i in range(4)] + [wire(catmull(A3([(.18, -5.12, .765), (.08, -5.22, .75), (.05, -5.33, .79), (.0, -5.39, .82)]), 5), .010, 6, 'weave').tint(rp)]
    o.append(bamboo(st, (-.72, -4.3, .92), (-.73, 1.9, .94), .020, seed=5, node=.32).tint((.8, .7, .5)) if not H else bamboo(st, (-.5, -4.0, .20), (.4, .8, .24), .020, seed=5, node=.32).tint((.5, .48, .4)))
    # ---- paint on the bamboo, water line, bleaching
    p = join([a for a in o if a is not None]); v = p.v; c = p.c.copy(); n1, n2_ = vnoise(v, 1.3, 7, 3), vnoise(v, 7, 8, 3); wd = verts_of(p, W); pa = verts_of(p, 'stpaint') & (v[:, 2] > 1.9) & (np.abs(p.c - 1).max(1) < .42) & (v[:, 1] < 4.3)
    c[pa] = c[pa] * yel * (1 + .22 * n1[pa] + .10 * n2_[pa])[:, None]; wn = np.clip(n2_ * 1.2 + .5 * n1 - (.30 if not H else -.05), 0, 1)[:, None] * pa[:, None]; c = c + (lin('#8d7c5a') - c) * wn * .7
    low = (1 - sstep(.16, .30, v[:, 2] + .05 * n1)) * wd; c = c * (1 - .55 * low)[:, None] + lin('#2f3320') * (.35 * low)[:, None] * 2; up = sstep(.35, .75, v[:, 2]) * wd * np.clip(.22 + .35 * n1, 0, .6) * (np.abs(v[:, 0]) > .5); c = c + (A3([2.3, 2.2, 2.1]) * (1 if not H else 1.05) - c) * up[:, None] * .5; c[verts_of(p, 'bamboo')] *= [.92, 1.16, 2.6]; p = p.cp(c=c)
    if H: p = p + ivy(st, [(.90, 1.6, .5), (.88, 1.9, 1.0), (.86, 2.2, 1.6), (.7, 1.9, 2.2), (.3, 1.2, 2.45), (-.2, .4, 2.5)], 9, .009, 46, .09) + ivy(st, [(-.86, 3.2, .7), (-.8, 3.9, 1.05), (-.5, 4.5, 1.5), (-.3, 4.9, 2.1), (-.28, 5.05, 2.7)], 10, .009, 50, .09) + ivy(st, [(.4, -5.6, .82), (.6, -4.9, .85), (.84, -4.3, .95), (.85, -3.2, .85), (.86, -2.6, 1.5)], 12, .008, 44, .085)
    return fin(st, p, 51, 0 if not H else .010, (0, 5) if H else (0, 0), 1.)
# ------------------------------------------------------------------ bamboo raft
def culm(st, a, b, r0, r1, seed=0, bow=(0, 0, 0), node=.34, c=(1, 1, 1), n=12, stain=.5, wob=.008, mp=None):
    """whole bamboo from a to b: hollow cut ends, joints with a raised lip and a pale bloom below them, brown stains. c: tint, r0 butt end, r1 top end"""
    a, b, bow = A3(a, float), A3(b, float), A3(bow, float); L = np.linalg.norm(b - a); g = RG(seed); n = max(4, (n, n * 5 // 8, 5)[st.lod]); z = [0., L]; k = [1., 1.]; w = [0., 0.]; dn = [0., 0.]; q = node * (.25 + .6 * g.random())
    while q < L - .06:
        d = .011; ex = [(-3.2 * d, 1., .0, .0), (-d, 1.015, .35, .0), (0, 1.075, 0, 1.), (d * .5, 1.05, 0, .9), (d * 1.6, .990, .9, .25), (d * 5, 1., .15, 0)] if not st.lod else [(0, 1.05, 0, .8)] if st.lod == 1 else []; [(z.append(q + e), k.append(kk), w.append(ww), dn.append(dd)) for e, kk, ww, dd in ex if 0 < q + e < L]; q += node * (.82 + .36 * g.random()) * (1 + .25 * q / L)
    if st.lod < 2: [(z.append(q), k.append(1.), w.append(0.), dn.append(0.)) for q in np.arange(.17, L, .34 if st.lod else .17)]
    i = np.argsort(z); z, k, w, dn = A3(z)[i], A3(k)[i], A3(w)[i], A3(dn)[i]; i = np.r_[True, np.diff(z) > .002]; z, k, w, dn = z[i], k[i], w[i], dn[i]; t = z / L; u = (b - a) / L; X = nz(np.cross(u, (0, 0, 1.)) if abs(u[2]) < .95 else np.cross(u, (1., 0, 0))); Y = np.cross(u, X); C = a + u * z[:, None] + bow * (np.sin(t * pi))[:, None] + (X * vnoise(np.c_[z * .9, z * 0 + seed, z * 0], 1, 3, 2)[:, None] + Y * vnoise(np.c_[z * .9, z * 0 + seed, z * 0 + 9], 1, 4, 2)[:, None] * .5) * wob * 2
    if mp is not None: C = mp(C)
    r = (r0 + (r1 - r0) * t) * k; an = 2 * pi * np.arange(n) / n; ring = lambda c_, r_: c_ + (X * cos(an)[:, None] + Y * sin(an)[:, None]) * r_; P = np.stack([ring(C[j], r[j]) for j in range(len(z))]); uv = np.stack(np.meshgrid(z, np.arange(n + 1) / n * 2 * pi * r0, indexing='ij'), -1); o = agree(grid(P, 'bamboo', uv, wv=True), P - C[:, None]); v = o.v; j = np.repeat(np.arange(len(z)), n)[:len(v)] if len(v) == len(z) * n else np.argmin(np.abs(((v - a) @ u)[:, None] - z[None]), 1)
    nn = vnoise(v * [1, 1, 1] + seed * 3.1, 2.2, 5, 3); nf = vnoise(np.c_[(v - a) @ u * 1.2, v[:, 0] * 14, v[:, 2] * 14] + seed, 1, 6, 3); s = np.clip((nn * .7 + nf * .8 + .10) * stain * 2, 0, .85)[:, None]; cc = A3(c, float) * (1 - s) + A3(c, float) * [.34, .24, .20] * s; cc = cc * (1 - .55 * dn[j])[:, None] + (A3([1.25, 1.25, 1.2]) - cc) * (.45 * w[j])[:, None]; o = o.cp(c=cc)
    if st.lod < 2:
        for e, sg in ((0, -1), (-1, 1)): D = .05 + .08 * g.random(); I = np.stack([ring(C[e], r[e]), ring(C[e] + u * sg * .0015, r[e] * .97), ring(C[e] + u * sg * .0005, r[e] * .80), ring(C[e] - u * sg * D, r[e] * .76)]); f = agree(grid(I[:3], 'bamboo', wv=True), np.broadcast_to(u * sg, I[:3].shape)).tint((1.3, 1.15, .95)); h = agree(grid(I[2:], 'bamboo', wv=True), C[e] - I[2:]).tint((.30, .22, .15)); o = o + f + h + agree(ngon(I[3], 'bamboo'), u * sg).tint((.16, .11, .08))
    else: o = o + agree(ngon(P[0], 'bamboo'), -u).tint(.4) + agree(ngon(P[-1], 'bamboo'), u).tint(.4)
    return o
def strip(st, c, ax, w, h, r=.005, turns=2, seed=0, tint=(1., .85, .55), tail=.10):
    """flat bamboo string wound round a bundle: centre c, axis ax (unit), half sizes w (level) and h (upright) of the loop, with loose ends"""
    if st.lod == 2: return Part()
    ax = nz(A3(ax, float)); X = nz(np.cross(ax, (0, 0, 1.))); Z = np.cross(X, ax); g = RG(seed); o = []; m = 14 >> st.lod; a = np.linspace(0, 2 * pi, m + 1)[:-1]
    for i in range(turns): q = (i - (turns - 1) / 2) * r * 2.6; sk = g.normal() * .012; e = .72; o.append(wire(A3(c) + X * (np.sign(cos(a)) * np.abs(cos(a)) ** e * w)[:, None] + Z * (np.sign(sin(a)) * np.abs(sin(a)) ** e * h)[:, None] + ax * (q + sk * cos(a))[:, None], r, 4, 'weave', closed=True))
    if tail and st.lod == 0: o += [wire(catmull(A3([(0, 0, 0), (.3 * g.normal(), .3 * g.normal(), .5), (.8 * g.normal(), .8 * g.normal(), .45 + .4 * g.random()), (1.2 * g.normal(), 1.2 * g.normal(), .2 * g.random())]) * tail + A3(c) + Z * h, 3), r * .7, 4, 'weave') for _ in range(2)]
    return join(o).tint(A3(tint) * (.8 + .4 * g.random()))
@asset('BambooRaft', 'Vehicles', 'แพไม้ไผ่')
def raft(st):
    """What the photograph shows (bamboo raft of a trekking tour on the Mae Wang, lying at the gravel bank; more of the same raft with riders)
    1 nine whole culms side by side, 7.4 m long, as thick as a forearm; butt ends 13 cm, thin ends 8 cm, so the raft narrows from 1.1 m to 0.8 m
    2 the cut ends are hollow and do not line up; wall 1 cm thick, dark inside
    3 joints every 30 to 40 cm: raised lip, dark line, pale bloom under it
    4 gold brown #c08a48, some culms nearly black brown from the smoke and the river
    5 at the thick end two or three thin sticks lie across and are tied to every culm with green and brown bamboo string, ends stick out
    6 one more cross bar at the middle, wound with thick string
    7 seat in the rear half: two short thick culms lengthwise, cross bars on both ends and a third one, 20 cm high
    8 punting pole of 4 m lies loose on top"""
    H = st.k == 'H'; g = RG(61); o = []; n = 9; L = 7.4; gold = A3([1.05, .80, .55]) if not H else A3([.62, .58, .46]); dark = (.05, .1, .3, .7, .8, .5, .1, .2, .35); cane = A3([[1.22, 1.10, .78], [1.02, .90, .60], [.70, .55, .36], [.36, .27, .19], [.26, .20, .15], [.62, .47, .30], [1.18, 1.08, .80], [.86, .72, .48], [.52, .39, .26]]) if not H else gold * A3([1, .9, .8, .6, .5, .8, 1, .9, .7])[:, None]; w0, w1 = 1.14, .82; R = lambda y: .062 + (.043 - .062) * (y + L / 2) / L; W = lambda y: w0 + (w1 - w0) * (y + L / 2) / L; X = lambda i, y: ((i + .5) / n - .5) * W(y); zc = .066
    lift = lambda y: .20 * np.clip((np.asarray(y) - 2.0) / 1.7, 0, 1.1) ** 2
    for i in range(n):
        if H and i == 6: continue
        y0, y1 = -L / 2 + .22 * g.random(), L / 2 - .40 * g.random()
        if H and i in (2, 7): y1 = .6 + .8 * i / 7
        ys = np.linspace(y0, y1, 3); k = dark[i]; sp = 0 if not H else (.30 if i == 8 else .10 if i == 7 else 0); f = 1.04 + .10 * g.normal() * .6
        mp = (lambda C, sp=sp: C + np.stack([sp * np.clip((C[:, 1] + 1.) / 4.5, 0, 1) ** 1.4, 0 * C[:, 1], lift(C[:, 1]) * (1 if not H else .5)], 1)); o.append(culm(st, (X(i, y0), y0, zc + .004 * g.normal()), (X(i, y1), y1, zc - .008), R(y0) * f, R(y1) * f, 10 + i, (.012 * g.normal(), 0, 0), .34, cane[i] * st.tints(1, .10, .04)[0], 12, .35 + .55 * k + (.3 if H else 0), .010, mp))
    top = lambda y: zc + R(y) + float(lift(y)) * (1 if not H else .5); live = [i for i in range(n) if not (H and i == 6)]
    # ties: thin sticks at the ends and near them, thick bar in the middle
    for y, m_, r in ((-3.36, 3, .016), (-1.25, 2, .021), (1.0, 2, .019), (3.05, 3, .013)):
        if H and y == 3.05: continue
        for j in range(m_): e = 1.12 if y < 2 else 1.08; hw = W(y) / 2 * e; zq = top(y) + r * .8 + (r * 1.7 if j == 2 else 0); yq = y + (j - .5) * r * 2.1 if j < 2 else y; o.append(culm(st, (-hw - .05 * g.random(), yq + .012 * g.normal(), zq), (hw + .06 * g.random(), yq + .012 * g.normal(), zq + .004), r, r * .8, 60 + j + int(y * 10), (0, 0, .004), .26, A3([.95, .80, .55]) * (1 if not H else .7), 8, .3, .006))
        for i in live:
            if (H and g.random() < .45) or (H and i in (2, 7) and y > 1): continue
            green = g.random() < .35 and not H; o.append(strip(st, (X(i, y) + .30 * 0, y, top(y) - R(y) * .55 + r * .6), (1, 0, 0), .034 + r, R(y) * .62 + r * 1.5, .0045, 2 if m_ < 3 else 3, int(i * 7 + y * 10) + 100, (.55, .72, .30) if green else (1., .80, .48), .11 if y < -3 else .07))
        if y == -1.25 and st.lod < 2: q = np.linspace(0, 1, 90 >> st.lod); hw = W(y) / 2 * 1.02; rr_ = .040; o.append(wire(np.stack([(q * 2 - 1) * hw, y + rr_ * np.cos(q * 2 * pi * 13), top(y) + .026 + rr_ * .72 * np.sin(q * 2 * pi * 13)], 1), .0075, 5, 'weave').tint((1.0, .78, .45) if not H else (.5, .48, .36)))
    # seat
    ya, yb = .20, 1.50; xs = .33; rs = .052; zs = (top(ya) + top(yb)) / 2 + rs * .95
    S = [culm(st, (s * xs, ya - .14, zs), (s * (xs - .03), yb + .12, zs), rs, rs * .92, 80 + s, (0, 0, 0), .30, gold * .95, 12, .4, .003) for s in (-1, 1)] + [culm(st, (-.50, y, zs + rs + r_ * .9), (.50 - .02 * k, y + .01 * k, zs + rs + r_ * .9), r_, r_ * .9, 85 + k, (0, 0, .004), .28, A3([1.12, .98, .72]) * (1 if not H else .62), 10, .15, .003) for k, (y, r_) in enumerate(((ya, .034), (ya + .10, .030), (yb, .034), (yb - .08, .026)))]
    S += [strip(st, (s * xs, y, zs + .035), (0, 1, 0), rs * 1.12, rs * 1.75, .005, 3, int(90 + s + y * 10), (1., .82, .5), .09) for s in (-1, 1) for y in (ya + .05, yb - .04)]; S = join(S); o.append(S if not H else S.mv(0, -.85, -zs).rot('y', 9).rot('z', 13).mv(.12, .95, zs + .075))
    # pole and loose sticks
    zp = top(-1.25) + .075; o.append(culm(st, (-.20, -2.75, top(-2.75) + .020), (.04, 1.45, zs + rs + .085), .021, .013, 95, (0, 0, -.015), .30, A3([1.15, 1.05, .78]) * (1 if not H else .6), 8, .15, .004)) if not H else o.append(culm(st, (.20, -3.0, top(-2.75) + .05), (-.35, .15, .30), .021, .013, 95, (0, 0, 0), .30, (.6, .55, .4), 8, .5, .004))
    if not H:
        o.append(culm(st, (-.10, -.55, top(-.5) + .012), (-.36, .62, zs + rs + .078), .013, .010, 96, (0, 0, .02), .26, (1.15, 1.05, .8), 7, .1, .003))
        if st.lod < 2: lf = blade(.20, .030, .9, 'bananaleaf', 4, .2); o += [lf.rot('z', a).rot('y', -12).mv(x, -3.30, top(-3.3) + .045).tint((.75, .85, .5)) for a, x in ((-60, .22), (-100, .30), (-35, .36), (150, -.42))]
    p = join([a for a in o if a is not None]); v = p.v; n1 = vnoise(v, 2.0, 7, 3); lo = (1 - sstep(.035, .085, v[:, 2] - lift(v[:, 1]) * (1 if not H else .5) + .02 * n1))[:, None]; cv = p.c.copy(); cv[verts_of(p, 'bamboo')] *= A3([1, 1.06, 2.5]) if not H else A3([1, 1, 1.6]); wet = (1 - sstep(.05, .15, v[:, 2] - lift(v[:, 1]) + .03 * n1))[:, None]; p = p.cp(c=cv * (1 - .30 * wet) * (1 - .55 * lo) + A3([.10, .13, .09]) * lo * .6)
    if H: ms = np.clip(n1 * 1.4 + .15, 0, .75)[:, None]; p = p.cp(c=p.c + (A3([.30, .42, .16]) - p.c) * ms); p = p + ivy(st, [(-.5, 2.6, .12), (-.2, 1.9, .16), (.3, 1.2, .20), (.5, .4, .16), (.3, -.5, .14)], 11, .007, 60, .08)
    return fin(st, p, 12, 0 if not H else .006, (0, 0), 1.)
# ------------------------------------------------------------------ ox cart
@asset('OxCart', 'Vehicles', 'เกวียนล้านนา')
def oxcart(st):
    """What the photographs show (two carts of the Lanna Traditional House Museum, Chiang Mai University; a dozen more from northern collections for the overall shape)
    1 two high wheels, 1.30 m, standing close to the body; rim of six thick felloes with open joints, no iron; 16 stout spokes that thin outwards
    2 turned hub like a barrel with a collar, and far outside it the axle end with a wooden pin through it
    3 long body 2.3 m, sides leaning out, each with 24 upright laths between a heavy sill and a flat top rail
    4 every eighth upright is a broad stake: it runs through the rail and ends as a pointed horn 25 cm above it
    5 planks across the top tie the stakes of both sides together; bars at the front end run through the corner posts and end in long leaf-shaped tips
    6 front board carved with flowers and scrolls, painted once
    7 two long shafts come from under the body, bend up and meet at the yoke, a round beam with four pegs; a stick keeps it off the ground
    8 wood silver grey #9d9184 on the wheels, ochre #a98a50 on the laths where the old oil still sits, cracks, nothing square any more"""
    H = st.k == 'H'; g = RG(71); o = []; tg = lambda t: t[st.lod]; W = 'silverwood'; gy = A3([1.02, .98, .92]) if not H else A3([.62, .62, .58]); oc = A3([1.25, .98, .58]) if not H else A3([.66, .62, .50]); T = lambda k=.14: st.tints(1, k)[0]; B = lambda *a, m=W, b=.005, **k: bx(st, *a, b, m, **k)
    R, xw, yw = .65, .735, .22; za = R; zb = za + .155; Y0, Y1 = -1.02, 1.30; hb, ht, hh = .40, .60, .56; tp = zb + hh; side = lambda y, t: A3([hb + (ht - hb) * t + .02 * (y / 1.2) ** 2 * t, y * (1 + .055 * t), zb + hh * t + .03 * (y / 1.2) ** 2 * t])
    # ---- wheel, axis x
    def wheel(broken=False):
        q = []; ns = 16; nf = 6; d, w = .098, .072; g2 = RG(5)
        for i in range(nf):
            a = np.linspace(i / nf, (i + 1) / nf, tg((9, 5, 3))) * 2 * pi; a[0] += .007; a[-1] -= .007; rm = R - d / 2; rad = rm + .004 * g2.normal(); q.append(sweep(np.stack([.004 * g2.normal() + 0 * a, cos(a) * rad, sin(a) * rad], 1), rr(w, d, .014, tg((3, 1, 1))), W, up=np.stack([0 * a, cos(a), sin(a)], 1)).tint(gy * (1 + .14 * g2.normal())))
            if not st.lod: a_ = i / nf * 2 * pi; q += [rod(st, (s * .037 - .002, cos(a_ + e) * (R - .05), sin(a_ + e) * (R - .05)), (s * .037 + .002, cos(a_ + e) * (R - .05), sin(a_ + e) * (R - .05)), .008, W, 7).tint(gy * .6) for s in (-1, 1) for e in (-.05, .05)]
        for i in range(ns):
            if H and i in (3, 9, 10) and broken: continue
            a = i / ns * 360 + .8 * g2.normal(); q.append(loft([(1., .10), (1.05, .20), (.86, .42), (.80, R - d + .006)], 'circle', n=tg((9, 7, 4)), m=W, r=0, cap=False).sc(.023, .017, 1).rot('x', a).tint(gy * (1 + .12 * g2.normal())))
        prof = [(.036, -.115), (.088, -.112), (.098, -.095), (.100, -.055), (.112, -.048), (.128, -.030), (.130, .030), (.112, .048), (.100, .056), (.092, .085), (.098, .092), (.098, .104), (.080, .112), (.070, .130), (.074, .200), (.066, .212), (.036, .214)]; q.append(lathe(prof if not st.lod else prof[::2], st.n(26, 10), W, .003 if not st.lod else 0, False).rot('y', 90).tint(gy * [.86, .80, .74]))
        return join(q)
    wh = wheel(); lean = 0 if not H else 1
    for s in (-1, 1):
        w_ = wh.rot('x', 23 * s) if s < 0 or not H else wheel(True); w_ = w_ if s > 0 else w_.sc(-1, 1, 1)
        if H and s > 0: f_ = w_.rot('y', 90 - 8); f_ = f_.mv(0, 0, -f_.v[:, 2].min()); f_ = f_.rot('z', 30).mv(1.36, .62, 0); o.insert(0, f_); nfw = len(f_.v); continue
        o.append(w_.mv(s * xw, yw, za))
    for s in (-1, 1): o += [rod(st, (s * .55, yw, za), (s * (xw + .30), yw, za), .036, W, 12, .031).tint(gy * .62), rod(st, (s * (xw + .245) - .035 * 0, yw - .075, za + .075), (s * (xw + .245), yw + .085, za - .080), .013, W, 7, .010).tint(gy * .75)]
    o += [B(1.22, .13, .115, b=.014).tint(gy * .8).mv(0, yw, za), B(1.02, .11, .062, b=.010).tint(gy * .7 * T()).mv(0, yw, za + .090)]
    # ---- body
    sl = [i for i in range(25)]; stakes = {0, 8, 16, 24}
    for s in (-1, 1):
        M = A3([s, 1, 1]); yy = np.linspace(Y0 - .02, Y1 + .02, tg((9, 5, 3))); sill = np.stack([side(y, .0) for y in yy]) * M; o.append(sweep(np.r_[[sill[0] + [-.02 * s, -.24, .055]], sill, [sill[-1] + [0, .20, .05]]], rr(.055, .10, .010, tg((2, 1, 1))), W, up=(0, 0, 1)).tint(oc * [.92, .90, .92])); rail = np.stack([side(y, 1.) for y in yy]) * M; o.append(sweep(rail, rr(.085, .042, .010, tg((2, 1, 1))), W, up=(0, 0, 1)).tint(gy * T()))
        for i in sl if st.lod < 2 else sl[::2]:
            y = Y0 + .03 + (Y1 - Y0 - .06) * i / 24; a, b = side(y, .04) * M, side(y, .99) * M
            if i in stakes:
                top = side(y, 1.42) * M + [s * .012, .05 * (1 if y > 0 else -1), 0]; mid_ = side(y, 1.04) * M; up = nz(b - a); X = A3([0, 1., 0]); N = nz(np.cross(up, X)); pr = [(a - up * .06, .036, .020), (mid_, .036, .019), (mid_ + (top - mid_) * .35, .033, .017), (mid_ + (top - mid_) * .75, .020, .012), (top, .003, .003)]; V = [np.stack([c + X * u * w + N * v * t for u, v in ((-1, -.6), (-.75, -1), (.75, -1), (1, -.6), (1, .6), (.75, 1), (-.75, 1), (-1, .6))]) for c, w, t in pr]; V = np.stack(V if st.lod < 2 else [V[0], V[2], V[4]]); C_ = V.mean(1, keepdims=True); L_ = np.r_[0, np.cumsum(np.linalg.norm(np.diff(C_[:, 0], axis=0), axis=1))]; uv = np.stack(np.broadcast_arrays(L_[:, None], np.linspace(0, .11, 9)[None] + i * .07), -1); o.append((agree(grid(V, W, uv, wv=True), V - C_) + agree(ngon(V[0], W), -up)).tint((oc if i % 16 else oc * .9) * T()))
            elif not (H and g.random() < .22): o.append(beam(a, b, .030 + .004 * g.normal() * .5, .015, 0 if st.lod else .003, W, up=(s * .0, 1., 0)).tint((oc * (1 - .35 * g.random()) + gy * .22) * T(.10))) if st.lod < 2 else o.append(beam(a, b, .05, .012, 0, W, up=(0, 1., 0)).tint(oc))
    nb = tg((7, 3, 1))
    for i in range(nb):
        if H and i in (1, 4): continue
        w = 2 * hb / nb; o.append(B(w - .010, Y1 - Y0 - .02 - (.5 if H and i == 5 else 0), .022, b=.003).tint(gy * .85 * T()).mv(-hb + (i + .5) * w, (Y0 + Y1) / 2, zb - .025))
    o += [B(2 * hb + .16, .075, .065, b=.008).tint(gy * .8 * T()).mv(0, y, zb - .070) for y in (-.88, -.33, .74, 1.20)]
    # cross planks on top, through the stakes
    for i in (0, 8, 16, 24): y = Y0 + .03 + (Y1 - Y0 - .06) * i / 24; q = side(y, 1.); o.append(B(2 * q[0] + (.26 if i in (0, 24) else .10), .075, .028, b=.005).tint(gy * T()).mv(0, q[1] + (.035 if i == 0 else -.035 if i == 24 else .058), tp + .036 + .03 * (y / 1.2) ** 2)) if not (H and i == 8) else o.append(B(1.2, .075, .028).tint(gy * .8).rot('y', 33).rot('z', 12).mv(.05, y + .1, zb + .33))
    # front: corner posts, bars with leaf-shaped tips, carved board; back: low gate of bars
    def tipbar(y, z, x1, t=.050):                                                # bar along x whose ends run out as long leaves
        xs = A3([-x1 - .20, -x1 - .10, -x1, x1, x1 + .10, x1 + .20]); hw = A3([.004, .040, .038, .038, .040, .004]); hz = A3([.004, .012, t / 2, t / 2, .012, .004]); zz = A3([.045, .012, 0, 0, .012, .045]); V = np.stack([np.stack([np.full(8, x), y + hw_ * A3([-1, -.7, .7, 1, 1, .7, -.7, -1]), z + dz + hz_ * A3([-.6, -1, -1, -.6, .6, 1, 1, .6])], 1) for x, hw_, hz_, dz in zip(xs, hw, hz, zz)]); C_ = V.mean(1, keepdims=True); return agree(grid(V, W, np.stack(np.broadcast_arrays(xs[:, None], np.linspace(0, .16, 9)[None]), -1), wv=True), V - C_) + agree(ngon(V[0], W), (-1., 0, 0)) + agree(ngon(V[-1], W), (1., 0, 0))
    yf = lambda t: Y0 * (1 + .055 * t) - .055 - .05 * t; o += [tipbar(yf(0.), zb - .035, hb + .10).tint(oc * T()), tipbar(yf(1.) + .01, tp + .015, ht + .06).tint(gy * T()), tipbar(-yf(0.) + Y1 + Y0 + .02, zb - .035, hb + .10).tint(gy * T())]
    k_ = tg((15, 7, 3)); u = np.linspace(-1, 1, k_); tt = np.linspace(.05, .80, tg((7, 4, 2))); P = np.stack([np.stack([u * (hb + (ht - hb) * t + .015), np.full(k_, yf(t) + .010), zb + hh * t + (.05 * (1 - np.abs(u) ** 1.6) if j == len(tt) - 1 else 0 * u)], 1) for j, t in enumerate(tt)]); uv = np.stack(np.broadcast_arrays(u[None] * .52 + .5, tt[:, None] * .72 + .04), -1); fb = slab(P, .026, 'woodcarve', W, uv=uv); o.append((fb.tint(A3([1.9, 1.65, 1.25]) if not H else A3([1.1, 1.05, .9]))) if not H else fb.tint((1.1, 1.05, .9)).rot('x', 9).mv(0, .16, .16))
    if not st.lod: lf = K.leaf(.15, .085, .018, W, .45); fl = join([lf.rot('y', i * 60) for i in range(6)] + [ball(st, .022, W, 9, .6).rot('x', 90)]); yb_ = yf(.42); o.append(fl.sc(.80).rot('x', -(math.degrees(math.atan2(yf(1.) - yf(0.), hh)))).mv(0, yb_ - .012, zb + hh * .44).tint(oc * 1.1)) if not H else None
    for s in (-1, 1): a, b = A3([s * (hb + .035), yf(0.) + .030, zb - .10]), A3([s * (ht + .035), yf(1.) + .03, tp + .02]); o.append(beam(a, b, .060, .050, .006 if not st.lod else 0, W, up=(0, 1, 0)).tint(oc * T())); h_ = nz(b - a); o.append(K.horn(np.array([b - h_ * .02, b + h_ * .10, b + h_ * .20 + [0, -.03, 0], b + h_ * .30 + [0, -.08, 0]]), A3([.034, .034, .022, .003]), W, .6).tint(oc * .95))
    for z, w in ((zb + .10, .05), (zb + .30, .05), (tp - .03, .045)): t = (z - zb) / hh; o.append(B(2 * (hb + (ht - hb) * t) - .03, .022, w, b=.004).tint(gy * T()).mv(0, Y1 * (1 + .055 * t) - .035, z)) if not (H and z < tp - .1 and z > zb + .2) else None
    if not st.lod: o += [ringt(st, .046, .0055, 'weave', 14, 4, ax='y').sc(1, 1, 1.35).tint((.75, .6, .4) if not H else (.4, .36, .28)).mv(s * side(y, 1.)[0], y + dy, tp + .010) for s in (-1, 1) for y in (Y0 + .78, Y0 + 1.52) for dy in (.035, .050)]
    # ---- shafts, yoke, rest
    k = tg((6, 3, 2)); zy = zb + .13; Sh = catmull(A3([(.33, 1.10, zb - .125), (.33, .20, zb - .125), (.325, -.85, zb - .125), (.29, -1.50, zb - .095), (.205, -2.10, zb + .01), (.13, -2.52, zy)]), k); o += [sweep(Sh * [s, 1, 1], rr(.062, .080, .012, tg((2, 1, 1))), W, up=(0, 0, 1)).tint(gy * T()) for s in (-1, 1)]
    yk = lathe([(.022, -.70), (.036, -.69), (.040, -.62), (.034, -.60), (.044, -.56), (.050, -.30), (.052, 0), (.050, .30), (.044, .56), (.034, .60), (.040, .62), (.036, .69), (.022, .70)], st.n(14, 7), W, .003 if not st.lod else 0, True).rot('y', 90).tint(gy * [.95, .88, .78]); o.append(yk.mv(0, -2.50, zy + .085)); o += [rod(st, (s * x, -2.50, zy + .20), (s * (x + .02), -2.50, zy - .30), .014, W, 8, .011).tint(oc * .9 * T()) for s in (-1, 1) for x in (.26, .54)]
    if not st.lod: o += [strip(st, (s * .13, -2.50, zy + .042), (0, 1, 0), .062, .105, .006, 4, 3 + s, (.8, .62, .38), .10) for s in (-1, 1)] + [strip(st, (0, -2.44, zy + .01), (1, 0, 0), .05, .05, .006, 3, 8, (.8, .62, .38), .08)]
    if not H: o.append(rod(st, (.0, -2.28, 0), (0, -2.40, zy + .035), .026, W, 9, .020).tint(oc * .8)); o.append(B(.36, .05, .05, b=.01).tint(gy * .8).mv(0, -2.40, zy + .005))
    # ---- load: rice sacks and baskets
    if not H:
        sk = lambda s_, c, sd: soft(st, .40, .62, .20, .09, .10, 'cloth', n=4, k=4).map(lambda v: v + np.stack([0 * v[:, 0], 0 * v[:, 0], -.03 * np.cos(v[:, 1] * 6) + .012 * vnoise(v, 7, sd, 2)], 1)).tint(c); jute = lin('#b39a6c'); o += [sk(1, jute, 1).rot('z', 4).mv(-.17, .75, zb + .09), sk(1, jute * .9, 2).rot('z', -8).mv(.20, .70, zb + .09), sk(1, jute * 1.08, 3).rot('z', 78).mv(.02, .74, zb + .27)]; bs = basket(st, .20, .30, 3); o += [bs.tint((1.05, .95, .8)).mv(-.16, -.32, zb - .012), basket(st, .165, .24, 4).tint((.8, .68, .52)).mv(.19, -.12, zb - .012), basket(st, .15, .20, 5).tint((1., .9, .75)).rot('x', 12).mv(.17, -.60, zb + .0)]
    p = join([a for a in o if a is not None]); v = p.v; wd = verts_of(p, W); n1 = vnoise(v, 2.4, 8, 3); n2 = vnoise(v, 13, 9, 3); c = p.c * (1 + wd * (.20 * n1 + .10 * n2))[:, None]; mud = (1 - sstep(.03, .26, v[:, 2] + .06 * n1)) * wd * (.45 if not H else .75); c = c + (lin('#8a6a48') * 1.5 - c) * mud[:, None]; p = p.cp(c=c)
    if H:                                                                         # one wheel is off: the body rests on the stub of the axle, the yoke lies in the grass
        k0 = np.ones(len(p.v), bool); a = 0.
        ms = np.clip(n1 * 1.3 + .05, 0, .6)[:, None]; p = p.cp(c=p.c + (A3([.26, .34, .14]) - p.c) * ms * wd[:, None])
        fw = np.arange(len(v)) < nfw; xs = xw; a1 = math.degrees(math.atan2(R - .10, 2 * xw + .1)); q = p.v.copy(); rest_ = (q - A3([-xs, 0, 0])) @ rotm('y', a1).T + A3([-xs, 0, 0]); f = np.where(fw[:, None], q, rest_); p = p.cp(v=np.c_[f[:, :2], np.maximum(f[:, 2], 0)])
        p = p + ivy(st, [(-.75, .9, 0), (-.72, .6, .7), (-.62, .3, 1.25), (-.55, -.3, 1.4), (-.3, -.9, 1.3)], 12, .008, 55, .08) + tuft(st, .85, 80, .34, 8).sc(1.1, 1.6, 1)
    return fin(st, p, 13, 0 if not H else .010, (0, 0), 1.)
