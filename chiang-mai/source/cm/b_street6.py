"""Street set rebuilt from photographs, part 6: street lamps, signals, signs and pavement furniture."""
import numpy as np, math
from .a_city import vines
from .geo import *
from . import kit as K, sdf as D
from .assets import asset
from .a_props import A3, RG, sin, cos, pi, bx, rd, rr, ringt, pipe, rod, wire, turn, ball, both, soft, slab, agree, tuft, ivy2 as ivy, bolt
from .b_street import lin, mark
from .b_street3 import T3, weather, bar, creeper
def gold(st): return A3([1.12, 1.16, 1.75]) if st.k != 'H' else A3([.46, .40, .32])
def tintm(p, m, c):
    """colour only the faces of one material"""
    f = p.f[p.m == mid(m)]; w = np.zeros(len(p.v), bool); w[f[f >= 0]] = True; k = p.c.copy(); k[w] = k[w] * c; return p.cp(c=k)
def spiral(st, c, r, a0, turns, s=1, w=.010, m='gilt', flat=.55, y=0., seg=15):
    """one scroll of a pierced ornament in the plane x-z: starts at the outside, angle a0 in degrees, winds inwards; s: sense"""
    n = max(5, T3(st, (seg, 8, 5))); t = np.linspace(0, 1, n); a = math.radians(a0) + s * 2 * pi * turns * t; R = r * (1 - .74 * t ** .8); P = np.stack([c[0] + R * cos(a), 0 * t, c[1] + R * sin(a)], 1); return wire(P, w * (1 - .45 * t), T3(st, (6, 4, 3)), m).sc(1, flat, 1).mv(0, y, 0)
def plate_(pts, t, m='gilt', b=.003):
    """flat outline (x, y) lying with its underside on z = 0"""
    return orient(prism(A3(pts), t, b if len(pts) > 14 else 0, m).rot('x', -90)).mv(0, 0, t / 2)
def cut(path, w, t, m):
    """flat band of changing width w along a path in the plane x-z, thickness t: a piece of cut plate"""
    P = A3(path, float); T = np.gradient(P, axis=0); T /= np.maximum(np.linalg.norm(T, axis=1, keepdims=True), 1e-9); S = np.c_[-T[:, 1], T[:, 0]] * (np.broadcast_to(w, len(P)) / 2)[:, None]; q = lambda a, y: np.c_[a[:, 0], np.full(len(a), y), a[:, 1]]
    R = [q(P - S, -t / 2), q(P + S, -t / 2), q(P + S, t / 2), q(P - S, t / 2)]; n = len(P); F = [np.stack([R[k][:-1], R[k][1:], R[(k + 1) % 4][1:], R[(k + 1) % 4][:-1]], 1) for k in range(4)] + [np.stack([r_[0] for r_ in R])[None], np.stack([r_[-1] for r_ in R[::-1]])[None]]; F = np.concatenate(F)      # four long sides and two ends, all wound the same way
    w_ = np.einsum('ij,ij->i', F[:, 0] - P3(P), np.cross(F[:, 1] - P3(P), F[:, 2] - P3(P))).sum(); F = F if w_ > 0 else F[:, ::-1]; u = np.stack([F[..., 0] + F[..., 1], F[..., 2]], -1); return Part(F.reshape(-1, 3), np.arange(len(F) * 4).reshape(-1, 4), u, np.full(len(F), mid(m)))
def P3(P): c = P.mean(0); return A3([c[0], 0, c[1]])
def scrollbracket(st, L=.50, h=.21, m='stgold', seed=5):
    """foliage cut out of flat plate under an arm: x from 0 (post) to L, z from 0 down to -h; broad scrolls that run into each other, wide leaves, a spear leaf at the end"""
    x = np.linspace(0, L, 14); low = np.c_[x, -h * (1 - (x / L) ** 1.25) - .014]; top = np.c_[x, 0 * x]; C = pack(top, low, (.066, .052, .040, .030, .021, .015) if st.lod < 2 else (.060, .040), seed, 1500); g = RG(seed); q = []; n = T3(st, (15, 8, 5)); t_ = .009; e = lambda k: k * .00035      # the pieces lie a hair apart, so that no two faces share a plane
    for k, (x_, z_, r) in enumerate(C):
        sg = 1 if g.random() < .6 else -1; t = np.linspace(0, 1, n); a0 = math.radians(-60 + 90 * g.random()); a = a0 + sg * 2 * pi * 1.05 * t; R = r * 1.02 * (1 - .66 * t ** .9); q.append(cut(np.stack([x_ + R * cos(a), z_ + R * sin(a)], 1), r * np.interp(t, [0, .15, .55, .88, 1], [.36, .62, .48, .36, .54]), t_ + e(k % 7), m))
        if st.lod < 2:
            for b in ((a0, ) if st.lod else (a0, a0 + sg * 2.2, a0 + sg * 4.1)): c, d = cos(b), sin(b); u = A3([-d, c]) * sg * -1; p0 = A3([x_, z_]) + r * .92 * A3([c, d]); v = (A3([c, d]) * .75 + u * .66) * r * .95; tt = np.linspace(0, 1, 5)[:, None]; q.append(cut(p0 + v * tt + u * r * .22 * tt ** 2, r * A3([.38, .64, .58, .32, .02]), t_ + e(3 + k % 5), m))
    t = np.linspace(0, 1, T3(st, (17, 8, 4))); q.append(cut(np.stack([L * t, -h * .46 * (1 - t ** 1.25) - .012 + .020 * np.sin(t * 13) * (1 - t)], 1), .015 * (1 - .35 * t), t_ + e(9), m))      # the stem that carries them
    if st.lod < 2: t = np.linspace(0, 1, 6); q.append(cut(np.stack([L - .03 + .115 * t, -.014 - .012 * t], 1), A3([.022, .045, .050, .036, .018, .002]), t_ + e(10), m))
    p = join(q); return p.cp(v=np.c_[p.v[:, :2], np.minimum(p.v[:, 2], .012)])
_EL = {}
def elephant(st):
    """standing elephant of gilded cement after the photograph: heavy body, belly low, legs like columns with rings above the feet, ears lying against the neck, beaded cap, grey-violet blanket with a gold band; looks to -y, 1.3 m long, .69 to the back"""
    key = (st.k, st.lod)
    if key in _EL: return _EL[key]
    H = st.k == 'H'; L0 = not st.lod; g = RG(31); gs, gp = 'stgold', 'stgold'; fat = (0, .020, .046)[st.lod]; mx = lambda q: A3(q) * [-1, 1, 1]          # coarse levels lose what is thinner than their grid
    cy, cz, cr = [.150, -.030, -.200], [.445, .395, .455], [.215, .235, .195]
    body = [(D.chain([(0, cy[k], cz[k]) for k in range(3)], cr), .06), (D.ell((0, -.405, .595), (.128, .140, .158)), .06), (D.ell((0, -.445, .690), (.084, .076, .058)), .04), (D.chain([(0, -.470, .590), (0, -.580, .545), (0, -.700, .540), (0, -.810, .585), (0, -.900, .660), (0, -.955, .750), (0, -.945, .798)], np.maximum([.100, .080, .064, .051, .041, .033, .027], fat)), .045), (D.chain([(0, -.420, .500), (0, -.530, .445)], [.082, .040]), .035)]
    leg = [(D.ell((.122, -.238, .330), (.094, .100, .150)), .07), (D.ell((.128, .212, .365), (.100, .112, .170)), .07), (D.chain([(.100, -.205, .32), (.108, -.215, .15), (.110, -.215, .050)], [.118, .100, .103]), .05), (D.chain([(.102, .190, .33), (.112, .215, .15), (.112, .210, .050)], [.134, .103, .106]), .05), (D.ell((.052, -.415, .735), (.056, .062, .040)), .035), (D.ell((.094, -.500, .672), (.030, .042, .016)), .02)]
    tail = D.chain([(0, .352, .54), (0, .374, .40), (0, .344, .25), (0, .326, .13)], np.maximum([.026, .017, .017, .025], fat)); fb, fl = D.U(body, .05), D.U(leg, .05)
    def fn(p):
        q = np.stack([np.abs(p[:, 0]), p[:, 1], p[:, 2]], 1); d = D.smin(fb(p), fl(q), .05)
        if st.lod < 2: d = d + .0028 * np.sin((q[:, 1] * .8 + q[:, 2]) * 120) * (q[:, 1] < -.55)                  # rings of the trunk; the fine folds of the skin are in the texture
        return np.maximum(D.smin(d, tail(p), .02), -p[:, 2]).astype(np.float32)
    o = [D.mesh(fn, (-.26, -1.01, 0), (.26, .43, .84), .0170 * (1, 1.8, 3.7)[st.lod], gs, .35)]
    if st.lod < 2:                                                                 # below the blanket the folds of the belly run in arcs, as cast in the original
        b = o[0]; V = b.v[np.where(b.f < 0, b.f[:, [2]], b.f)]; ce = V.mean(1); nn = np.cross(V[:, 1] - V[:, 0], V[:, 2] - V[:, 0]); nx = np.abs(nn[:, 0]) / np.maximum(np.linalg.norm(nn, axis=1), 1e-12); y0, z0 = -.015, .455; R_ = np.hypot(V[..., 1] - y0, V[..., 2] - z0); k = (ce[:, 2] < z0 - .01) & (R_.max(1) < .235) & (nx > .30); uv = b.uv.copy(); uv[k] = np.stack([.25 + np.arctan2(V[..., 1] - y0, z0 - V[..., 2]) * .15, R_ + .145], -1)[k]; mm = np.asarray(b.m).copy(); mm[k] = mid('stgoldskin')
        for ly in (-.215, .212):                                                   # fine rings round the legs; the texture runs to the back and returns, so there is no seam
            ax = np.where(ce[:, 0] > 0, .109, -.109)[:, None]; dx, dy = V[..., 0] - ax, V[..., 1] - ly; k = (ce[:, 2] < .30) & (np.hypot(dx, dy).max(1) < .150) & (np.abs(nn[:, 2]) < .6 * np.linalg.norm(nn, axis=1)); uv[k] = np.stack([.25 + (np.arctan2(np.abs(dx), dy) / pi - .5) * .17, .25 + (V[..., 2] - .15) * .85], -1)[k]; mm[k] = mid('stgoldskin')
        C_ = A3([(-.560, .545), (-.700, .540), (-.810, .585), (-.900, .660), (-.955, .750), (-.945, .800)]); D_ = np.diff(C_, axis=0); l_ = np.linalg.norm(D_, axis=1); s0 = np.r_[0, l_.cumsum()]; q_ = V[..., 1:]; t_ = np.clip(((q_[:, :, None] - C_[:-1]) * D_).sum(-1) / l_ ** 2, 0, 1); e_ = q_[:, :, None] - (C_[:-1] + t_[..., None] * D_); d_ = np.linalg.norm(e_, axis=-1); j_ = d_.argmin(-1)[..., None]      # and round the trunk
        pick_ = lambda a: np.take_along_axis(a, j_, -1)[..., 0]; s1 = pick_(s0[:-1] + t_ * l_); side_ = pick_((e_ * np.c_[-D_[:, 1], D_[:, 0]] / l_[:, None]).sum(-1)); k = (ce[:, 1] < -.565) & (np.hypot(pick_(d_), V[..., 0]).max(1) < .13); uv[k] = np.stack([.25 + (np.arctan2(np.abs(V[..., 0]), side_) / pi - .5) * .17, np.interp(s1, [0, .21, .36, .51], [.115, .325, .175, .325])], -1)[k]; mm[k] = mid('stgoldskin')
        c_ = np.array(b.c, float)
        if not H: i_ = np.where(b.f < 0, b.f[:, [2]], b.f); vn = np.stack([np.bincount(i_.ravel(), np.repeat(nn[:, a], 4), len(b.v)) for a in range(3)], 1); w_ = np.clip(.15 - 1.1 * vn[:, 2] / np.maximum(np.linalg.norm(vn, axis=1), 1e-12), 0, 1)[:, None]; c_ = c_ * (1 - w_ + w_ * A3([.78, .56, .42]))      # warm orange-brown below
        o[0] = Part(b.v, b.f, uv, mm, c_)
    # ---- ears: a flat fan of ribs that hangs down along the neck, upper edge folded forward, lower edge wavy and pointed at the height of the jaw
    A_, B_ = np.meshgrid(np.linspace(-.01, .165, 15), np.linspace(-.19, .10, 24), indexing='ij'); ab = np.stack([A_.ravel(), B_.ravel()], 1); xs = np.linspace(.34, .0, 69); Q_ = np.stack([np.tile(xs, len(ab)), np.repeat(ab[:, 0] - .405, 69), np.repeat(ab[:, 1] + .575, 69)], 1); ins = fn(Q_.astype(np.float32)).reshape(-1, 69) < 0; ok = ins.any(1) & (xs[ins.argmax(1)] > .07); sx_ = xs[ins.argmax(1)][ok]
    pw = lambda a, b: np.stack([1 + 0 * a, a, b, a * a, a * b, b * b], -1); M_ = pw(*ab[ok].T); co = np.linalg.lstsq(M_, sx_, rcond=None)[0]; co[0] += np.quantile(sx_ - M_ @ co, .93)      # the side of head and neck, measured and smoothed
    rt = A3([.004, .055]); k = T3(st, (4, 2, 1)); ou = catmull(A3([(-.006, 0, .096), (.034, 0, .130), (.086, 0, .136), (.132, 0, .114), (.160, 0, .072), (.162, 0, .028), (.144, 0, -.008), (.147, 0, -.044), (.119, 0, -.080), (.112, 0, -.112), (.078, 0, -.142), (.052, 0, -.180), (.030, 0, -.140), (.018, 0, -.090), (.000, 0, -.036), (-.010, 0, .020), (-.012, 0, .064), (-.006, 0, .096)]), k)[:, [0, 2]]
    def lay(a, b, out): d = np.hypot(a - rt[0], b - rt[1]); ph = np.arctan2(b - rt[1], a - rt[0]); e = np.clip(d / .17, 0, 1); return np.stack([pw(np.maximum(a, -.01), b) @ co - .010 + .034 * e ** .7 + out + (0 if st.lod == 2 else .0085) * e ** 1.3 * np.cos((ph + .35) * 7.6), a - .405, b + .575], -1)
    rg = (1., .93, .80, .62, .42, .22, .03) if L0 else (1., .7, .35, .03) if st.lod == 1 else (1., .05); E = np.stack([lay(*(rt + (ou - rt) * q).T, 0.) for q in rg], 1); ear = [slab(E, .013, gp)]
    if st.lod < 2:
        n_ = 4 * k + 1; R_ = ou[:n_]; w = np.sin(np.linspace(.10, .97, n_) * pi) ** .6 + .10; dn = A3([-.10, -1.])      # the fold: a thick roll along the upper edge, then a lip that falls forward over the ear
        ear.append(wire(lay(R_[:, 0], R_[:, 1] - .006, .014), .0185 * w, T3(st, (9, 5, 3)), gp)); wv = 1 + .22 * np.sin(np.linspace(0, 1, n_) * 15)
        F = np.stack([lay(*(R_ + dn * (q * w * (wv if q > .03 else 1))[:, None]).T, u) for q, u in ((.000, .030), (.018, .036), (.040, .034), (.058, .022))], 1); ear.append(slab(F, .010, gp))
    ear = join(ear); o += [ear, ear.sc(-1, 1, 1)]
    if st.lod < 2:
        # ---- blanket: grey outer cloth, gold band set in from the edge, paint flaking
        od = np.argsort(cy); pr, pz = np.polyfit(cy, cr, 2), np.polyfit(cy, cz, 2); ry, rz = (lambda y: np.polyval(pr, y) + .005), (lambda y: np.polyval(pz, y)); th = 1.34      # angles are stretched so that the lower edge hangs level
        lv = lambda y: np.arccos(np.clip((.392 - rz(y)) / ry(y), -1, 1)) / th; f_ = lambda a, y, u: (lambda b: np.stack([np.sin(b) * (ry(y) + u), y + 0 * a, rz(y) + np.cos(b) * (ry(y) + u)], -1))(np.where(np.abs(a) <= th + .1, a * lv(y), a)); na, ny = T3(st, (33, 13, 4)), T3(st, (17, 6, 3)); Ya, Yb = -.215, .165
        def strip(a0, a1, y0, y1, u, t, m, na, ny): A_, Y_ = np.meshgrid(np.linspace(a0, a1, na), np.linspace(y0, y1, ny), indexing='ij'); return slab(f_(A_, Y_, u), t, m)
        gc = lin('#857f8a') if not H else lin('#55524f'); cl = strip(-th, th, Ya, Yb, .003, .014, 'cityrender', na, ny); n = vnoise(cl.v, 26, 6, 3); n2 = vnoise(cl.v, 7, 7, 3); c = gc * 1.15 * (.80 + .35 * n2[:, None]); fl_ = np.clip((n - .22) * 5, 0, 1)[:, None] * .6; dk = np.clip((-n - .30) * 5, 0, 1)[:, None] * .6; c = c * (1 - fl_) + lin('#cfc6b0' if not H else '#77705f') * fl_; o.append(cl.cp(c=c * (1 - dk) + lin('#4a4650') * dk))
        ia, iy, wa, wy = .24, .055, .115, .026; band = [strip(s * (th - ia), s * (th - ia - wa), Ya + iy, Yb - iy, .0095, .006, gp, 3, ny) for s in (-1, 1)] + [strip(-(th - ia), th - ia, y, y + wy, .0098, .006, gp, na, 2) for y in (Ya + iy, Yb - iy - wy)]; o += band
        if L0:
            ln = lambda a, y: wire(f_(a, y, .0145), .0022, 4, gp); A_ = np.linspace(-(th - ia), th - ia, 27); o += [ln(A_, np.full(27, y)) for y in (Ya + iy + .002, Ya + iy + wy - .002, Yb - iy - .002, Yb - iy - wy + .002)] + [ln(np.full(9, s * a), np.linspace(Ya + iy, Yb - iy, 9)) for s in (-1, 1) for a in (th - ia - .008, th - ia - wa + .008)]
            for q in range(120):                                                   # flakes: bare grey, old gold, pale primer
                a_, y_ = g.uniform(-th, th), g.uniform(Ya + .01, Yb - .01); s_ = (.003 + .010 * g.random() ** 2); b = np.sort(g.random(6)) * 2 * pi; rr_ = s_ * (.5 + .7 * g.random(6)); P = f_(a_ + rr_ * cos(b) / .22, y_ + rr_ * sin(b), .0140 if th - ia - wa < abs(a_) < th - ia else .0104); o.append(agree(ngon(P, 'stpaint'), (math.sin(a_), 0, math.cos(a_))).tint(lin(('#d9cfb4', '#5d5964', '#b99b52')[q % 3]) if not H else lin(('#6d6757', '#3a3835', '#6b5d38')[q % 3])))
        # ---- girth, tassel, rings above the feet, nails, eyes, tusks, beaded cap
        a = np.linspace(th * lv(-.105), 2 * pi - th * lv(-.105), T3(st, (21, 9, 4))); o.append(wire(np.stack([np.sin(a) * ry(-.105), np.full(len(a), -.105), rz(-.105) + np.cos(a) * ry(-.105)], 1), .0065, 5, gp)); tc_ = lin('#b4683c') if not H else lin('#4d3a2c')
        for s in (-1, 1): q = f_(A3([s * (th + .06)]), A3([.115]), .012)[0]; o.append(join([turn(st, [(.002, -.125), (.020, -.105), (.024, -.075), (.016, -.035), (.007, -.010), (.007, .012)], 9, 'stpaint', 0).sc(.7, 1, 1).tint(tc_), ball(st, .012, gp, 8)] + ([ringt(st, .0165, .0028, 'stpaint', 10, 4).sc(.7, 1, 1).mv(0, 0, z).tint(tc_) for z in (-.040, -.060, -.088)] if L0 else [])).rot('y', -s * 10).mv(*q))
        if L0:
            for x, y, r0 in ((.109, -.215, .100), (.112, .213, .104)): o += [ringt(st, r0 - .0012, .0046, gs, 26, 5).mv(s * x, y, z) for s in (-1, 1) for z in (.090, .110, .130)] + [ball(st, .019, gp, 7, .75).mv(s * (x + (r0 - .010) * sin(b)), y - (r0 - .008) * cos(b), .022) for s in (-1, 1) for b in (-.75, -.25, .25, .75)]
            for s in (-1, 1): o += [ball(st, .0135, gp, 9, .9).mv(s * .112, -.505, .640), ball(st, .0065, 'glass', 7).mv(s * .1225, -.509, .640)] + [wire(catmull(A3([(s * .118, -.478 - .0, .640), (s * .126, -.494, .640 + u), (s * .122, -.522, .640 + u * .9), (s * .110, -.538, .636)]), 3), .0034, 5, gp) for u in (.016, .024, -.015)]
            for i_, (rr0, zc, nb) in enumerate(((.082, .752, 16), (.066, .772, 13), (.045, .787, 9), (.020, .796, 4))): b = 2 * pi * (np.arange(nb) + .5 * (i_ % 2)) / nb; o.append(arr(ball(st, .0125, gp, 6, .9, 4), None, np.c_[rr0 * cos(b), -.428 + rr0 * 1.05 * sin(b), np.full(nb, zc)], None, np.outer(.75 + .4 * g.random(nb), (1, 1, 1))))
            o.append(turn(st, [(.088, -.020), (.092, -.008), (.084, .004), (.060, .026), (.030, .040), (.001, .044)], 22, gp, 0).tint(A3([.62, .62, .66])).sc(1, 1.05, 1).mv(0, -.428, .748))
        o += [K.horn(np.array([(s * .062, -.500, .505), (s * .082, -.570, .470), (s * .088, -.625, .487)]), np.array([.020, .016, .004]), gp, .9) for s in (-1, 1)]
    if st.lod == 2:                                                                # far away only the colour of the cloth is left
        pr, pz = np.polyfit(cy, cr, 2), np.polyfit(cy, cz, 2); Y_ = A3([-.235, -.030, .175]); b = np.linspace(-1.42, 1.42, 6)[:, None]; r_ = np.polyval(pr, Y_) + .022; o.append(slab(np.stack([np.sin(b) * r_, np.broadcast_to(Y_, (6, 3)), np.polyval(pz, Y_) + np.cos(b) * r_], -1), .012, 'stpaint').tint(lin('#857f8a') if not H else lin('#55524f')))
    p = join(o); _EL[key] = p; return p
@asset('StreetLampLanna', 'Street', 'เสาไฟล้านนา')
def lamplanna(st):
    """What the photographs show (Commons: lamp post on the new part of Nimmanhaemin Road, Chiang Mai, two views of 2023)
    1 black cast post #23262b: a bell-shaped foot, then a slender round shaft, 5.2 m to the top of the figure
    2 three gold collars: one shaped like two cones at chest height, one of three rings at 2.3 m, a long sleeve under the arm
    3 a gold arm across the top, twisted like a rope, turned points at both ends, longer on the side of the road
    4 pierced gold scrollwork hangs under the arm on both sides of the post
    5 on an oval plate stands a golden elephant, trunk stretched out over the road and curled up at the tip, a grey cloth with gold border on its back
    6 one single lamp: a gold bell with a white glass bulb under the long end of the arm
    7 gold a little worn, black paint chalky near the ground, cable ties and leftovers of posters
    The lamp hangs on the +x side."""
    H = st.k == 'H'; o = []; add = o.append; bl = lin('#26292e') if not H else lin('#3d3a35'); gd = A3([1, 1, 1.]); n = 24; Zt = 4.30
    add(turn(st, [(.215, 0), (.215, .05), (.200, .07), (.200, .10), (.185, .13), (.178, .20), (.150, .34), (.118, .47), (.104, .56), (.098, .70), (.094, .98), (.090, 1.02)], n, 'stpaint').tint(bl)); add(turn(st, [(.090, 1.16), (.083, 1.24), (.079, 2.22)], n, 'stpaint', 0, False).tint(bl)); add(turn(st, [(.078, 2.46), (.071, 2.6), (.068, Zt - .28)], n, 'stpaint', 0, False).tint(bl))
    add(turn(st, [(.092, .97), (.104, .985), (.104, 1.01), (.122, 1.055), (.128, 1.085), (.122, 1.11), (.100, 1.15), (.100, 1.175), (.084, 1.19)], n, 'stgold').tint(gd)); add(turn(st, [(.080, 2.20), (.098, 2.215), (.102, 2.24), (.092, 2.265), (.088, 2.30), (.102, 2.325), (.106, 2.35), (.098, 2.375), (.088, 2.41), (.100, 2.435), (.102, 2.46), (.090, 2.48), (.074, 2.49)], n, 'stgold').tint(gd)); add(turn(st, [(.069, Zt - .32), (.086, Zt - .30), (.086, Zt + .05), (.060, Zt + .06)], n, 'stgold').tint(gd))
    # ---- twisted arm: four soft strands on one core, tapering to the points
    za = Zt + .10; x0, x1 = -.62, .88; X = np.linspace(x0, x1, T3(st, (64, 24, 5))); k = T3(st, (16, 8, 5)); a = 2 * pi * np.arange(k) / k; r0 = np.interp(X, [x0, x0 + .25, 0, x1 - .30, x1], [.036, .050, .054, .050, .034]); Rr = r0[:, None] * (1 + (.20 if st.lod == 0 else .10 if st.lod == 1 else 0) * np.cos(4 * (a[None] - X[:, None] * 9.0))); P = np.stack([np.broadcast_to(X[:, None], Rr.shape), Rr * cos(a), Rr * sin(a)], -1); g = grid(np.concatenate([P, P[:, :1]], 1), 'stgold', wv=True); arm = [agree(g, g.v * [0, 1, 1])]
    tip = [(.040, 0), (.050, .006), (.050, .018), (.036, .026), (.052, .040), (.064, .062), (.066, .080), (.058, .104), (.040, .120), (.040, .128), (.030, .132), (.028, .150), (.020, .154), (.018, .172), (.011, .176), (.001, .225)]; arm += [turn(st, tip, 16, 'stgold').sc(1.05).rot('y', 90).mv(x1 - .01, 0, 0), turn(st, tip, 16, 'stgold').rot('y', -90).mv(x0 + .01, 0, 0)]
    arm += [scrollbracket(st, .64, .27, seed=5).mv(.076, 0, -.052), scrollbracket(st, .47, .25, seed=8).sc(-1, 1, 1).mv(-.076, 0, -.052)]
    # ---- lamp
    arm.append(join([rod(st, (0, 0, -.03), (0, 0, -.17), .010, 'stgold', 7), turn(st, [(.012, -.13), (.030, -.140), (.034, -.165), (.050, -.185), (.098, -.215), (.112, -.232), (.112, -.248), (.092, -.252), (.074, -.275), (.050, -.292), (.030, -.294)][::-1], 20, 'stgold'), turn(st, [(.001, -.406), (.024, -.400), (.044, -.378), (.050, -.345), (.044, -.315), (.032, -.290)], 16, 'ceramic' if not H else 'glow', 0)]).mv(.70, 0, 0))
    arm = join(arm); add(arm.tint(lambda v: np.ones(3) * (1 + .12 * vnoise(v, 6, 2, 2))[:, None]).mv(0, 0, za))
    q = np.arange(st.n(32, 12)) * 2 * pi / st.n(32, 12); add(plate_(np.c_[.42 * cos(q), .195 * sin(q)], .014, 'stgold').mv(.02, 0, za + .060)); add(elephant(st).sc(.96).rot('z', 90).mv(.08, 0, za + .066))
    if st.lod < 2:
        o += [ringt(st, .073, .0035, 'rubber', 16, 4).mv(0, 0, z) for z in (2.95, 3.02, 3.60)] + [bolt(st, .014, .014).mv(.190 * cos(a_), .190 * sin(a_), .125) for a_ in np.arange(6) * pi / 3 + .3] + [bx(st, .075, .012, .24, .004, 'stpaint').tint(bl * 1.15).mv(0, -.092, .82), bx(st, .012, .006, .012, .002, 'ststeel').mv(.022, -.100, .82)]; add(mark(st, 'A:nr', w=.10, c=lin('#d8d3c2') if not H else lin('#6d685c')).mv(0, -.0835, 1.62)); add(cyl(.27, .27, .03, st.n(28, 10), .008 if not st.lod else 0, 'citycrete').tint((.8, .78, .72)))
    p = weather(st, join(o), [(-.3, .3, .97, .5, .35)], .03, 91, .8, ms=('stpaint',)); 
    if H:                                                                          # a creeper of real leaf cards wound round the post
        def wrap(v): r_ = np.interp(v[:, 2], [0, .10, .20, .34, .60, 1., 1.08, 1.2, 2.2, 2.35, 2.5], [.215, .20, .18, .15, .104, .104, .130, .084, .082, .106, .075]) - v[:, 1]; a_ = v[:, 0] / .075 + v[:, 2] * .9; return np.c_[r_ * np.sin(a_), -r_ * np.cos(a_), v[:, 2]]
        p = p + vines(st, .46, 3.7, 3, 7, False, 1., -.012, size=.17).map(wrap)
    return weld(p + tuft(st, .34, 44, .30, 12))
@asset('StreetLampPlain', 'Street', 'เสาไฟถนน')
def lampplain(st):
    """What the photographs show (behind the elephant lamp on Nimmanhaemin Road, and on Tha Phae and Chang Moi Road)
    1 thin galvanised steel pole #a4a9a8, eight-sided, tapering, 7 m high, dull and a little streaked
    2 one slim arm leaves the top in a flat curve and reaches 1.7 m over the road
    3 cobra-head lamp: long flat grey shell, narrow at the neck, shallow glass underneath, small light sensor on its back
    4 square foot plate with gussets on four bolts over a rough concrete block, small hatch at knee height, number and cut stickers at eye level"""
    H = st.k == 'H'; o = []; add = o.append; zc = lin('#a9aead') if not H else lin('#6d6257'); Z = 6.72; k = T3(st, (8, 8, 5)); z = np.r_[np.linspace(.13, 2.2, T3(st, (9, 4, 2))), np.linspace(2.5, Z, T3(st, (12, 5, 2)))]; rp = lambda z: .088 - .046 * z / Z
    add(wire(np.c_[0 * z, 0 * z, z], rp(z), k, 'stpaint').tint(zc)); add(turn(st, [(.052, Z - .10), (.052, Z + .06), (.036, Z + .07)], 12, 'stpaint', 0).tint(zc)); A_ = catmull(A3([(0, 0, Z - .05), (0, -.05, Z + .10), (0, -.40, Z + .235), (0, -.95, Z + .300), (0, -1.42, Z + .310)]), T3(st, (6, 3, 2))); add(wire(A_, np.linspace(.031, .025, len(A_)), k, 'stpaint').tint(zc))
    # ---- lamp head: a shell drawn along the arm
    s = np.linspace(0, 1, T3(st, (13, 7, 4))); f = lambda v: np.interp(s, [0, .12, .35, .7, .92, 1], v); w, hu, hd = f([.030, .040, .098, .118, .085, .012]), f([.030, .036, .062, .070, .048, .010]), f([.030, .034, .034, .034, .030, .008]); n = T3(st, (16, 10, 6)); a = 2 * pi * np.arange(n) / n; y = -1.36 - .60 * s; hc = lin('#a7abaa') if not H else lin('#6b645a')
    P = np.stack([np.stack([w[i] * np.sign(cos(a)) * np.abs(cos(a)) ** .7, np.full(n, y[i]), np.where(sin(a) > 0, hu[i], hd[i]) * np.sign(sin(a)) * np.abs(sin(a)) ** .8], 1) for i in range(len(s))]); g = grid(np.concatenate([P, P[:, :1]], 1), 'stpaint', wv=True); L = [agree(g, g.v * [1, 0, 1]).tint(hc), orient(ngon(P[-1], 'stpaint')).tint(hc)]
    yy = np.linspace(-1.60, -1.90, T3(st, (7, 4, 2))); ww = np.interp(-yy, [1.60, 1.68, 1.82, 1.90], [.045, .088, .088, .045]); G = np.stack([np.stack([ww * t, yy, -.036 - .030 * (1 - t * t) * np.clip(np.sin((yy + 1.60) / -.30 * pi), 0, 1)], 1) for t in np.linspace(-1, 1, T3(st, (7, 4, 2)))]); L.append(agree(grid(G, 'glass' if not H else 'glow'), np.broadcast_to((0, 0, -1.), G.shape)))
    if st.lod < 2: L += [turn(st, [(.030, .055), (.030, .100), (.022, .115), (.001, .118)], 12, 'plastic', 0).tint(lin('#5a6f8c')).mv(0, -1.62, 0), bx(st, .17, .004, .006, 0, 'stpaint').tint(hc * .5).mv(0, -1.565, .058)]
    L = join(L); add((L if not H else L.mv(0, 1.40, 0).rot('x', 9).mv(0, -1.40, 0)).mv(0, 0, Z + .312))
    # ---- foot
    add(bx(st, .46, .46, .13, .02, 'citycrete').tint((.72, .70, .64)).mv(0, 0, .035)); add(bx(st, .30, .30, .020, .004, 'stpaint').tint(zc * .95).mv(0, 0, .112))
    if st.lod < 2:
        for i in range(4): o += [orient(prism(A3([(0, 0), (.062, 0), (.062, .012), (.010, .17), (0, .17)]), .009, 0, 'stpaint')).tint(zc).mv(.082, 0, .122).rot('z', 90 * i), join([cyl(.010, .010, .06, 8, 0, 'metal'), cyl(.019, .019, .016, 6, 0, 'metal').mv(0, 0, .004)]).tint((.6, .55, .5)).mv(.115, .115, .122).rot('z', 90 * i)]
        o += [bx(st, .085, .012, .26, .004, 'stpaint').tint(zc * .95).mv(0, -rp(.75) - .001, .75), bx(st, .014, .008, .014, .002, 'metal').mv(0, -rp(.75) - .009, .84), ringt(st, .080, .005, 'stpaint', 16, 5).tint(zc * .8).mv(0, 0, 2.55), ringt(st, .077, .005, 'stpaint', 16, 5).tint(zc * .8).mv(0, 0, 2.62)]; add(mark(st, 'A:nr', w=.115, c=lin('#1d1d1d')).mv(0, -rp(1.85) - .003, 1.85)); add(mark(st, 'P:poster5', w=.055, c=(.95, .95, .9) if not H else (.42, .4, .35)).rot('y', 3).mv(.0, -rp(1.42) - .004, 1.42))
    p = weather(st, join(o), [(-.3, .3, 6.6, 1.6, .25), (-.3, .3, 1.7, .7, .2)], .13, 92, .8); return weld(p + ivy(st, [(.24, 0, 0), (.10, -.10, .5), (-.10, .02, 1.3), (.06, .09, 2.2), (-.04, -.08, 3.1)], 23, .008, 60, .10, .02) + tuft(st, .32, 40, .3, 15))

# ------------------------------------------------------------------ traffic signals
SEG = {c: s for c, s in zip('0123456789', ('abcdef', 'bc', 'abged', 'abgcd', 'fgbc', 'afgcd', 'afgedc', 'abc', 'abcdefg', 'abcdfg'))}
def digits(st, txt, h, m, off):
    """seven-segment figures, middle at the origin, looking to -y; m: material of the lit bars"""
    w = h * .54; o = []; b = h * .085
    B = dict(a=(0, h / 2, 1), g=(0, 0, 1), d=(0, -h / 2, 1), f=(-w / 2, h / 4, 0), b=(w / 2, h / 4, 0), e=(-w / 2, -h / 4, 0), c=(w / 2, -h / 4, 0))
    for i, ch in enumerate(txt):
        x0 = (i - (len(txt) - 1) / 2) * w * 1.62
        for k, (x, z, hor) in B.items():
            on = k in SEG[ch] and m; L = (w if hor else h / 2) - b * 1.35; q = rect_(L if hor else b, b if hor else L, m if on else 'stpaint').tint((1, 1, 1) if on else off); o.append(q.mv(x0 + x, 0, z))
    return join(o)
def rect_(w, h, m): return agree(grid(A3([[[-w / 2, 0, -h / 2], [w / 2, 0, -h / 2]], [[-w / 2, 0, h / 2], [w / 2, 0, h / 2]]]), m), np.broadcast_to((0, -1., 0), (2, 2, 3)))
def disc_(r, n, m, bulge=0.):
    """lens: round, a little domed, looking to -y"""
    a = 2 * pi * np.arange(n) / n; P = np.stack([np.stack([r * k * cos(a), np.full(n, -bulge * (1 - k * k)), r * k * sin(a)], 1) for k in (1., .72, .38)]); g = grid(np.concatenate([P, P[:, :1]], 1), m, wv=True) + ngon(P[-1], m); return agree(g, np.broadcast_to((0, -1., 0), g.v.shape))
def signalhead(st, lit, arrow=False, dead=False):
    """three lamps one above the other in a black box with hoods and a pale-edged back plate; middle at the origin, looking to -y. lit: 0 red, 1 amber, 2 green"""
    H = st.k == 'H'; bk = lin('#202224') if not H else lin('#3a3733'); o = [bx(st, .33, .15, 1.00, .018, 'stpaint').tint(bk).mv(0, .02, 0), bx(st, .52, .008, 1.20, .002, 'stpaint').tint(bk * .8).mv(0, .045, 0)]; n = T3(st, (24, 12, 8)); cs = ('#5e1512', '#6a4a10', '#12463a'); gl = ('glowred', 'glow', 'glowcold')
    if st.lod < 2: e = lin('#c9cac4') if not H else lin('#6f6b60'); o += [bx(st, .52, .005, .022, 0, 'stpaint').tint(e).mv(0, .039, s * .589) for s in (-1, 1)] + [bx(st, .022, .005, 1.156, 0, 'stpaint').tint(e).mv(s * .249, .039, 0) for s in (-1, 1)]
    for i in range(3):
        z = .315 * (1 - i); on = i == lit and not dead; ar_ = arrow and i == 2; o.append(disc_(.118, n, gl[i] if on and not ar_ else 'glaze', .012).tint((1, 1, 1) if on and not ar_ else lin(cs[i])).mv(0, -.058, z))
        if st.lod < 2: o.append(ringt(st, .124, .008, 'stpaint', 24, 5).rot('x', 90).tint(bk).mv(0, -.056, z)); a = np.radians(np.linspace(-20, 200, T3(st, (17, 9, 4)))); P = np.stack([np.stack([.128 * cos(a), -.055 - .20 * t * (.52 + .48 * np.clip(sin(a), 0, 1)), z + .128 * sin(a) - .02 * t], 1) for t in (0, 1)]); o.append(slab(P, .004, 'stpaint').tint(bk))
        if ar_: o += [rect_(.030, .13, gl[2]).mv(0, -.073, z - .02)] + [rect_(.030, .095, gl[2]).rot('y', s * 45).mv(s * .032, -.0735, z + .040) for s in (-1, 1)]
    if not st.lod: o += [bx(st, .30, .004, .006, 0, 'stpaint').tint(bk * .4).mv(0, -.057, z) for z in (-.158, .158)] + [cyl(.012, .012, .02, 8, .002, 'steel').rot('x', 90).mv(.165, -.02, z) for z in (-.40, -.23, -.09, .09, .23, .40)]
    return join(o)
def countdown(st, txt, m='glowred', s=1.):
    """black box with two large figures that count the seconds"""
    H = st.k == 'H'; bk = lin('#1c1e20') if not H else lin('#38352f'); o = [bx(st, .66, .13, .48, .014, 'stpaint').tint(bk).mv(0, .02, 0), digits(st, txt, .32, m, lin('#2a2c2e')).mv(0, -.0475, -.01)]
    if st.lod < 2: o += [bx(st, .68, .17, .008, 0, 'stpaint').tint(bk).mv(0, -.02, .246)] + [bx(st, .008, .17, .48, 0, 'stpaint').tint(bk).mv(q * .336, -.02, 0) for q in (-1, 1)]
    return join(o).sc(s)
@asset('TrafficSignals', 'Street', 'สัญญาณไฟจราจร')
def signals(st):
    """What the photographs show (Commons, "Traffic signals in Thailand": Udon road crossing, Yonok crossing in the north, Phuket Town, two views of countdown boxes)
    1 steel post in black and white bands, on a concrete block at the kerb; a long arm reaches over the lane, banded as well
    2 on the arm a signal with three lamps one above the other, deep hoods, black back plate with a pale edge
    3 beside it a black box with two large red figures: the seconds that are left
    4 lower on the post a second signal and a second, smaller box for those who wait at the line
    5 a round no-U-turn sign under it, cables in clips, a grey control box
    Signals look to -y, the arm goes to +x."""
    H = st.k == 'H'; o = []; add = o.append; bk, wh = (lin('#222427'), lin('#d5d3c8')) if not H else (lin('#403c36'), lin('#8d8878')); Z = 5.72
    r = lambda z: .092 - .020 * z / Z; n = T3(st, (18, 10, 6)); b = .36
    for i in range(16): z0 = .10 + i * b; z1 = min(z0 + b, Z); add(cylz(r(z0), r(z1), z0, z1, n).tint(bk if i % 2 else wh))
    add(turn(st, [(r(Z) + .006, Z - .02), (r(Z) + .006, Z + .02), (.04, Z + .05), (.001, Z + .055)], 18, 'stpaint', 0).tint(bk)); za = 5.42; La = 3.62; ra = lambda x: .060 - .022 * x / La; q = []
    for i in range(10): x0 = .05 + i * .357; x1 = x0 + .357; q.append(cylz(ra(x0), ra(x1), x0, x1, T3(st, (14, 8, 5))).tint(bk if i % 2 else wh))
    q.append(turn(st, [(.040, La - .02), (.040, La + .01), (.001, La + .015)], 14, 'stpaint', 0).tint(bk)); arm = join(q).rot('y', 90); hi = 0 if not H else 3; add((arm.rot('y', -1.5 + hi)).mv(0, 0, za)); zx = lambda x: za + x * math.tan(math.radians(1.5 - hi)); add(turn(st, [(.10, -.09), (.10, .09)], 16, 'stpaint', 0).tint(bk).rot('x', 0).mv(0, 0, za))
    add(rod(st, (0, 0, Z - .02), (1.55, 0, zx(1.55) + .03), .011, 'metal', 7).tint((.45, .44, .42)))
    lit = 0; h1 = signalhead(st, lit if not H else 1, dead=False).mv(3.22, -.13, zx(3.22) - .02); c1 = countdown(st, '29' if not H else '88', 'glowred' if not H else None).mv(2.42, -.12, zx(2.42) - .02); add(h1 if not H else h1.mv(-3.22, 0, -za).rot('y', 8).mv(3.22, 0, za)); add(c1)
    if st.lod < 2: o += [bx(st, .06, .10, .16, .004, 'metal').tint((.4, .39, .37)).mv(x, -.04, zx(x)) for x in (2.42, 3.22)]
    add(signalhead(st, lit, dead=H).sc(.80).mv(0, -.21, 2.86)); add(countdown(st, '29' if not H else '88', 'glowred' if not H else None, .72).mv(0, -.21, 3.56)); sg = mark(st, 'P:nouturn', w=.44, c=(1, 1, 1) if not H else (.5, .47, .42)); add(sg.mv(0, -.128, 2.04)); a = 2 * pi * np.arange(T3(st, (32, 16, 10))) / T3(st, (32, 16, 10)); add(orient(prism(np.c_[.223 * cos(a), .223 * sin(a)], .006, 0, 'stpaint')).tint(lin('#9a9c9b')).mv(0, -.1235, 2.04))
    if st.lod < 2:
        o += [bx(st, .07, .10, .05, .004, 'metal').tint((.45, .44, .42)).mv(0, -.115, z) for z in (2.60, 3.12, 3.56)] + [ringt(st, r(z) + .004, .006, 'metal', 18, 5).tint((.5, .49, .47)).mv(0, 0, z) for z in (2.60, 3.12, 3.56, 1.95, 2.13)] + [bx(st, .05, .04, .04, .003, 'metal').tint((.45, .44, .42)).mv(0, -.100, z) for z in (1.95, 2.13)]
        gb = lin('#8f9594') if not H else lin('#6a6055'); o += [bx(st, .30, .16, .46, .010, 'stpaint').tint(gb).mv(0, r(1.3) + .085, 1.30), bx(st, .27, .005, .42, .002, 'stpaint').tint(gb * .92).mv(0, r(1.3) + .168, 1.30), bx(st, .33, .19, .012, .003, 'stpaint').tint(gb).mv(0, r(1.3) + .09, 1.536), pipe(st, [(.06, r(1) + .05, 1.08), (.06, r(1) + .05, .30), (.06, r(0) + .03, .10)], .018, .05, 'plastic', 8).tint(lin('#cfc489') if not H else lin('#7f7658')), pipe(st, [(-.06, r(1.6) + .06, 1.53), (-.06, r(2) + .02, 1.75), (-.055, r(4) + .015, 4.4), (-.05, r(5) + .015, za - .12)], .010, .05, 'rubber', 6), wire(catmull(A3([(.05, .05, za + .05), (.6, .055, zx(.6) - .02), (1.5, .05, zx(1.5) - .055), (2.4, .03, zx(2.4) + .06)]), T3(st, (6, 3, 2))), .007, 5, 'rubber')]
        o += [ringt(st, r(z) + .012, .004, 'ststeel', 16, 4).mv(0, .004, z) for z in (2.35, 3.9, 4.7)]; add(mark(st, 'P:poster5', w=.12, c=(.95, .95, .9) if not H else (.42, .4, .35)).rot('y', -3).mv(0, -r(1.5) - .003, 1.52)) if not H else None
    add(bx(st, .52, .52, .30, .03, 'citycrete').tint((.80, .78, .72) if not H else (.5, .5, .44)).mv(0, 0, .02))
    p = weather(st, join(o), [(-.3, .3, 5.6, 1.4, .25), (-.3, .3, 1.2, .5, .25)], .15, 93, .9); return weld(p + ivy(st, [(.28, .1, 0), (.12, -.10, .6), (-.12, .03, 1.5), (.09, .10, 2.4), (.12, .06, 3.4), (-.08, .09, 4.4), (.2, .05, 5.45), (1.0, .0, 5.50)], 24, .009, 60, .10, .02) + tuft(st, .40, 44, .32, 16))
def cylz(r0, r1, z0, z1, n, m='stpaint'):
    """open tube piece along z"""
    a = 2 * pi * np.arange(n) / n; P = np.stack([np.c_[r * cos(a), r * sin(a), np.full(n, z)] for r, z in ((r0, z0), (r1, z1))]); g = grid(np.concatenate([P, P[:, :1]], 1), m, wv=True); return agree(g, g.v * [1, 1, 0])
# ------------------------------------------------------------------ road signs
def tube_(st, x, y, z0, z1, r, c, n=14, m='stpaint'): return turn(st, [(r, z0), (r, z1)], n, m, 0, True).tint(c).mv(x, y, 0)
def roundsign(st, r, face, edge, rim, back):
    """aluminium disc: coloured edge ring, field, folded rim, brackets behind; middle at the origin, looking to -y"""
    n = T3(st, (44, 24, 12)); a = 2 * pi * np.arange(n) / n; ring = lambda q, y: np.stack([q * cos(a), np.full(n, y), q * sin(a)], 1); g = lambda A, B, c: agree(grid(np.stack([np.r_[A, A[:1]], np.r_[B, B[:1]]]), 'stpaint', wv=True), np.broadcast_to((0, -1., 0), (2, n + 1, 3))).tint(c)
    o = [orient(prism(np.c_[r * cos(a), r * sin(a)], .010, 0, 'stpaint')).tint(back).mv(0, .0055, 0)]
    for q0, q1, c in ((r, r * .965, edge), (r * .965, r * rim, face if rim > .9 else edge), (r * rim, .0, None)): o.append(g(ring(q0, -.0002), ring(q1, -.0002), c)) if c is not None else None
    return o, ring(r * rim, -.0002)
def cloudband(st, w, h, b, c1, c2):
    """frame of white clouds on sky blue, carved: strips with small scrolls; outer size w x h, width b"""
    o = [bx(st, w, .030, b, .004, 'stpaint').tint(c1).mv(0, 0, s * (h - b) / 2) for s in (-1, 1)] + [bx(st, b, .030, h - 2 * b + .002, .004, 'stpaint').tint(c1).mv(s * (w - b) / 2, 0, 0) for s in (-1, 1)]
    if st.lod < 2:
        nx, nz_ = int((w - b) / .062), int((h - b) / .062); C = [(-w / 2 + b / 2 + (w - b) * i / nx, s * (h - b) / 2, i) for i in range(nx + 1) for s in (-1, 1)] + [(s * (w - b) / 2, -h / 2 + b / 2 + (h - b) * i / nz_, i) for i in range(1, nz_) for s in (-1, 1)]
        for x, z, i in C:
            for f in (-1, 1):
                t = np.linspace(0, 1, T3(st, (14, 5, 3))); a = (.3 + i * 2.1) + (1 if i % 2 else -1) * 2 * pi * 1.05 * t; R = b * .44 * (1 - .70 * t); o.append(wire(np.stack([x + R * cos(a), np.full(len(t), f * .016), z + R * sin(a)], 1), .0082 * (1 - .4 * t), T3(st, (4, 3, 3)), 'stpaint', cap=False).tint(c2))
    return join(o)
def nameboard(st):
    """carved name board of a road: dark blue field, gold corner scrolls, cloud frame, a small gilded town on top, gold scroll below; 1 m wide, middle at the origin, the same on both sides"""
    H = st.k == 'H'; gd = gold(st); W, h, b = 1.02, .44, .052; blue = lin('#22315e') if not H else lin('#2f3644'); wh = lin('#e6e8e6') if not H else lin('#8b8a80'); sky = lin('#4c9cc8') if not H else lin('#46606c'); o = [bx(st, W - .06, .024, h - .06, .002, 'stpaint').tint(blue), cloudband(st, W, h, b, sky, wh)]
    for f in (0, 180):
        q = [mark(st, 'A:r_thaphae', h=.092, c=(.95, .95, .93) if not H else (.5, .48, .42)).mv(0, -.0135, .040), mark(st, 'A:R_THAPHAE', w=.50, c=(.95, .95, .93) if not H else (.5, .48, .42)).mv(0, -.0135, -.088)]
        if st.lod < 2:
            for sx in (-1, 1):
                for sz in (-1, 1):                                                 # fat carved foliage fills each corner, so that the blue field is left with eight sides
                    x0, z0_ = -W / 2 + b - .004, h / 2 - b + .004; oc = catmull(A3([(0, 0, 0), (.110, 0, 0), (.212, 0, -.004), (.208, 0, -.036), (.170, 0, -.050), (.130, 0, -.048), (.096, 0, -.074), (.074, 0, -.094), (.056, 0, -.112), (.058, 0, -.140), (.036, 0, -.164), (.006, 0, -.160), (0, 0, -.080), (0, 0, 0)]), T3(st, (3, 2, 1)))[:-1, [0, 2]]; pl = orient(prism(oc + [x0, z0_], .012, 0, 'gilt'))
                    k = join([pl] + [spiral(st, (x0 + x, z0_ - z), r_, a_, 1.35, s_, r_ * .40, flat=.8, y=-.0075, seg=24) for x, z, r_, a_, s_ in ((.044, .046, .042, 60, -1), (.108, .028, .027, 150, -1), (.178, .027, .026, 150, -1), (.030, .108, .027, -60, 1), (.030, .140, .020, -40, 1))]).sc(sx, 1, sz); q.append(k.mv(0, -.014, 0))
        o.append(join(q).rot('z', f))
    # little town: wall, spire, two hall roofs, parasol, tree, clouds
    z0 = h / 2; T = [bx(st, .50, .034, .040, .003, 'gilt').mv(.0, 0, z0 + .020)]
    if st.lod < 2: T += [bx(st, .030, .038, .014, .002, 'gilt').mv(x, 0, z0 + .047) for x in np.arange(-.225, .24, .045)]
    T += [turn(st, [(.055, 0), (.055, .018), (.046, .020), (.046, .036), (.037, .038), (.034, .056), (.024, .075), (.014, .085), (.012, .11), (.004, .165), (.001, .185)], 14, 'gilt', 0).mv(.03, 0, z0 + .038)] + [orient(prism(A3([(-.070, 0), (.070, 0), (.052, .038), (.0, .060), (-.052, .038)]), .030, .002, 'gilt')).mv(x, 0, z0 + .055) for x in (-.115, .165)] + [rod(st, (-.045, 0, z0 + .04), (-.045, 0, z0 + .15), .005, 'gilt', 6), turn(st, [(.050, .135), (.048, .148), (.026, .168), (.003, .180)], 14, 'gilt', 0).mv(-.045, 0, z0 - .0)]
    tr = lin('#2f7a4a') if not H else lin('#3f4a36'); T += [ball(st, r, 'stpaint', 9).tint(tr * k).mv(x, 0, z0 + z) for x, z, r, k in ((.235, .115, .030, 1), (.262, .098, .026, .8), (.212, .098, .024, 1.2), (.240, .140, .022, 1.1))] + [rod(st, (.237, 0, z0 + .03), (.237, 0, z0 + .10), .008, 'gilt', 6), bx(st, .10, .020, .05, .008, 'stpaint').tint(sky).mv(-.215, 0, z0 + .07), bx(st, .085, .020, .045, .008, 'stpaint').tint(sky).mv(.105, 0, z0 + .10)]
    if st.lod < 2: T += [spiral(st, (x, z0 + z), .026, a, 1.1, s, .0065, 'stpaint', .55, f * .012).tint(wh) for x, z, a, s in ((-.240, .085, 200, 1), (-.195, .080, 20, -1), (.092, .110, 200, 1), (.125, .098, 20, -1)) for f in (-1, 1)]
    # scroll below, down to the post
    zb = -h / 2; T += [orient(prism(A3([(-.235, 0), (.235, 0), (.215, -.040), (.150, -.066), (.095, -.088), (.050, -.130), (-.050, -.130), (-.095, -.088), (-.150, -.066), (-.215, -.040)]), .026, .004, 'gilt')).mv(0, 0, zb)]
    if st.lod < 2: T += [spiral(st, (s * x, zb + z), r, 90, 1.2, -s, r * .36, 'gilt', .6, f * .016) for s in (-1, 1) for f in (-1, 1) for x, z, r in ((.188, -.026, .034), (.122, -.044, .038), (.068, -.078, .034))] + [K.leaf(.105, .066, .016, 'gilt', bend=0).mv(0, f * .018, zb - .118) for f in (-1, 1)]
    o.append(join(T)); return tintm(join(o), 'gilt', gd)
@asset('RoadSignSet', 'Street', 'ป้ายจราจร')
def roadsigns(st):
    """What the photographs show (Commons: carved road-name sign on Intrawarorot Road, minimum-speed sign, worn "way in, no way out" sign and a curve sign, all in Chiang Mai)
    1 road names stand on carved boards: dark blue #22315e with white letters, gold scrolls in the corners, frame of white and sky-blue clouds, on top a small gilded town with spire, parasol and tree, gold scroll below, black turned post with a ball
    2 blue disc with white ring and a white 30, two bolts one above the other, on a square white concrete post
    3 old disc: red ring, white field, black and red hand-painted words, paint chipped down to grey metal, black iron post
    4 yellow diamond with black arrow, rounded corners, white post
    5 green direction board with white rim on two galvanised posts
    6 red octagon with the word stop
    Six signs in a row, to be used one by one or together."""
    H = st.k == 'H'; o = []; g = RG(7); dim = (1, 1, 1) if not H else (.52, .49, .43); conc = lin('#d9d6ca') if not H else lin('#8f8a7a'); al = lin('#9ea2a1') if not H else lin('#6f665b'); blk = lin('#1f2123') if not H else lin('#3f3a34'); tl = [0] * 6 if not H else [-4, 6, 3, 1.5, -2, 11]
    def cpost(h): return [bx(st, .080, .080, h + .1, .008, 'cityrender').tint(conc).mv(0, 0, h / 2 - .05)] + ([bx(st, .0815, .0815, .16, .008, 'stpaint').tint(blk * 1.4).mv(0, 0, .16)] if st.lod < 2 else [])
    def bolts(zs): return [join([cyl(.016, .016, .004, 12, 0, 'ststeel'), cyl(.009, .009, .010, 6, 0, 'ststeel')]).rot('x', 90).mv(0, -.052, z) for z in zs] if not st.lod else []
    def disc(face, edge, field, r, rim, z):
        q, ri = roundsign(st, r, face, edge, rim, al); q.append(agree(ngon(ri, 'stpaint'), (0, -1, 0)).tint(field)); return join(q).mv(0, -.050, z)
    # 1 blue disc
    S = []; blue = lin('#0f4fae') if not H else lin('#33465e'); wh = lin('#e8e8e4') if not H else lin('#8b887d'); S.append(join(cpost(2.0) + [disc(blue, blue, blue, .30, .82, 2.05)] + bolts((1.86, 2.24)))); q, _ = roundsign(st, .282, wh, wh, .92, al); S[0] = S[0] + join([ringflat(st, .262, .285, 'stpaint').tint(wh).mv(0, -.0515, 2.05), mark(st, 'A:n30', h=.250, c=wh).mv(0, -.0520, 2.05)])
    # 2 worn disc with words
    red = lin('#b8361f') if not H else lin('#6e3a2c'); q = [tube_(st, 0, 0, -.05, 2.18, .030, blk), disc(red, red, wh, .30, .80, 2.02).mv(0, .012, 0), mark(st, 'A:in_only', w=.40, c=lin('#1b1c20')).mv(0, -.0395, 2.090), mark(st, 'A:no_out', w=.43, c=red * .9).mv(0, -.0395, 1.955)] + [b.mv(0, .012, 0) for b in bolts((1.76, 2.28))]
    if not st.lod: q += [agree(ngon(np.c_[c_[0] + ra * cos(a_), np.full(7, -.0392 - .0002 * (i % 3)), c_[1] + ra * sin(a_)], 'stpaint'), (0, -1, 0)).tint(lin(('#8b8d8c', '#6f5a4c', '#a3a5a2')[i % 3])) for i in range(70 if not H else 100) for th_ in [g.random() * 2 * pi] for R_ in [.30 * (.55 + .42 * g.random())] for c_ in [(R_ * cos(th_), 2.02 + R_ * sin(th_))] for a_ in [np.sort(g.random(7)) * 2 * pi] for ra in [(.003 + .013 * g.random() ** 2) * (.6 + .6 * g.random(7))]]
    S.append(join(q))
    # 3 yellow diamond
    S.append(join(cpost(1.95) + [orient(prism(rr(.60, .60, .045, 4 if not st.lod else 1), .008, 0, 'stpaint')).tint(al).rot('y', 45).mv(0, -.046, 2.0), mark(st, 'P:w_curve', w=.60, c=dim).rot('y', 45).mv(0, -.0505, 2.0)] + [b.mv(0, .001, 0) for b in bolts((1.72, 2.28))]))
    # 4 carved road name on a black turned post
    pr = [(.115, -.02), (.115, .05), (.100, .07), (.100, .12), (.075, .16), (.062, .30), (.058, .55), (.070, .57), (.074, .60), (.070, .63), (.055, .65), (.050, 1.90), (.062, 1.92), (.066, 1.95), (.062, 1.98), (.050, 2.00), (.050, 2.04), (.066, 2.07), (.074, 2.11), (.066, 2.15), (.040, 2.175), (.030, 2.20)]; S.append(join([turn(st, pr, 20, 'stpaint').tint(blk), nameboard(st).mv(0, 0, 2.53)]))
    # 5 direction board on two posts
    S.append(join([tube_(st, x, .035, -.05, 2.62, .030, al) for x in (-.36, .36)] + [bx(st, 1.16, .008, .832, .002, 'stpaint').tint(al).mv(0, -.004, 2.18), mark(st, 'P:direct', w=1.16, c=dim).mv(0, -.0095, 2.18)] + ([bx(st, 1.10, .022, .035, .003, 'stpaint').tint(al * .85).mv(0, .010, z) for z in (1.94, 2.42)] if st.lod < 2 else [])))
    # 6 octagon
    a = np.radians(22.5 + 45 * np.arange(8)); R = .30 / cos(pi / 8); S.append(join([tube_(st, 0, 0, -.05, 2.36, .030, al), orient(prism(np.c_[R * cos(a), R * sin(a)], .008, 0, 'stpaint')).tint(al).mv(0, -.036, 2.05), mark(st, 'P:stop', w=.60, c=dim).mv(0, -.0405, 2.05)] + [b.mv(0, .010, 0) for b in bolts((1.83, 2.27))]))
    for i, (s, x) in enumerate(zip(S, (-2.30, -1.50, -.68, .30, 1.45, 2.55))):
        s = s + (cyl(.16, .16, .05, st.n(20, 8), .010 if not st.lod else 0, 'citycrete').tint((.7, .68, .62)).mv(0, 0, -.022) if i in (1, 5) else Part()); s = weather(st, s, [(-.6, .6, 2.6, .6, .18)], .02, 95 + i, .8, ms=('stpaint', 'cityrender')); o.append(s.rot('y', tl[i]).mv(x, 0, 0) + tuft(st, .16, 16, .28, 17 + i).mv(x, 0, 0))
    p = join(o); p = p.map(lambda v: np.c_[v[:, :2], np.maximum(v[:, 2], -.004)]); return weld(p + ivy(st, [(.40, .06, 0), (.24, -.07, .6), (.36, .02, 1.3), (.26, -.05, 1.9), (.45, -.03, 2.26), (.75, -.04, 2.32)], 25, .007, 60, .09, .02))
def ringflat(st, r0, r1, m):
    n = T3(st, (44, 24, 12)); a = 2 * pi * np.arange(n + 1) / n; return agree(grid(np.stack([np.stack([r * cos(a), 0 * a, r * sin(a)], 1) for r in (r0, r1)]), m, wv=True), np.broadcast_to((0, -1., 0), (2, n + 1, 3)))
# ------------------------------------------------------------------ pavement furniture
@asset('Bench', 'Street', 'ม้านั่ง')
def bench(st):
    """What the photographs show (terrazzo benches beside the phone booth, a slab bench at a pond, park benches in Thailand)
    1 cast terrazzo: thick grey-white slabs speckled black, edges rounded and polished, corners knocked off
    2 legs are cast cement plates painted black, with a curved outline that swells at foot and head
    3 the back is a second slab, leaning a little, set in notches of the legs
    4 on the back stands who gave the bench, painted in red letters
    5 dark dirt in the pores, worn paint at the feet, a bit of moss below. The words are invented."""
    H = st.k == 'H'; o = []; te = A3([.93, .97, 1.12]) if not H else A3([.56, .57, .48]); bk = lin('#2b2b2a') if not H else lin('#474439'); L = 1.52
    def slab_(w, d, t, seed):
        P = rr(d, t, .016, T3(st, (4, 2, 1))); n = T3(st, (25, 9, 2)); X = np.linspace(-w / 2, w / 2, n); q = np.stack([np.stack([np.full(len(P), x), P[:, 0], P[:, 1]], 1) for x in X]); e = np.clip((np.abs(X) - (w / 2 - .02)) / .02, 0, 1) if st.lod < 2 else 0 * X; q[..., 1] *= (1 - .03 * e)[:, None]
        if not st.lod: v = vnoise(q.reshape(-1, 3), 14, seed, 3).reshape(q.shape[:2]); cn = np.exp(-(w / 2 - np.abs(q[..., 0])) / .05); q[..., 1:] *= (1 - (.02 + (.05 if not H else .12) * cn) * np.clip(v, 0, 1))[..., None]
        L_ = np.r_[0, np.linalg.norm(np.diff(np.r_[P, P[:1]], axis=0), axis=1).cumsum()]; q = np.concatenate([q, q[:, :1]], 1); vs = .03 + d * 1.3 * np.abs(((L_ - t) / d + 1) % 2 - 1); g_ = []; k_ = 4 if st.lod < 2 else 1; m_ = (n - 1) // k_
        for i in range(k_):                                                       # polished stone has no joints: each quarter takes its own piece from inside one field of the picture
            x = X[i * m_:(i + 1) * m_ + 1]; u0, v0 = .03 + .6 * ((i * 3 + seed) % 4), .6 * ((i * 2 + seed) % 4); sc_ = 1.3 if k_ > 1 else .35; g_.append(grid(q[i * m_:(i + 1) * m_ + 1], 'cityterrazzo', np.stack([np.stack([np.full(len(vs), u0 + sc_ * (a_ - x[0])), v0 + vs], 1) for a_ in x])))
        return orient(join(g_) + ngon(q[0, :-1], 'cityterrazzo') + ngon(q[-1, :-1], 'cityterrazzo', True)).tint(te)
    seat = slab_(L, .40, .055, 3).mv(0, -.05, .435); back = slab_(L, .30, .050, 5).rot('x', 78).mv(0, .185, .675); word = join([mark(st, 'A:donor', w=.86, c=lin('#a3221c') if not H else lin('#6a3c30')).mv(0, 0, .035), mark(st, 'A:donor2', h=.052, c=lin('#a3221c') if not H else lin('#6a3c30')).mv(0, 0, -.062)]).rot('x', -12).mv(0, .185 - .0274, .675 + .0058)
    o += [seat, (back + word) if not H else (back + word).rot('y', -2.5)]
    leg = catmull(A3([(-.21, 0), (-.215, .05), (-.17, .10), (-.135, .20), (-.155, .31), (-.225, .375), (-.235, .407)]), T3(st, (4, 2, 1))); lb = catmull(A3([(.250, .80), (.262, .62), (.215, .44), (.165, .30), (.160, .20), (.190, .10), (.225, .05), (.220, 0)]), T3(st, (4, 2, 1))); P = np.r_[leg, [(.140, .407), (.150, .47), (.195, .80)], lb]; keep = np.r_[True, np.linalg.norm(np.diff(P, axis=0), axis=1) > .003]; P = P[keep]
    for x in (-.50, .50): o.append(orient(prism(P, .075, .006 if st.lod < 2 else 0, 'cityrender')).rot('z', 90).tint(bk).mv(x, 0, 0))
    p = weather(st, join(o), [(-L, L, .82, .3, .25)], .0, 96, 1.); c = p.c * (1 - .16 * np.clip(vnoise(p.v, 5, 9, 3), 0, 1))[:, None]; p = p.cp(c=c)
    if H: ms = np.clip(vnoise(p.v, 3, 4, 3) * 1.5 + .1, 0, .6)[:, None]; p = p.cp(c=p.c * (1 - ms) + A3([.24, .32, .14]) * ms)
    return weld(p + tuft(st, .5, 44, .28, 14).sc(1.5, .6, 1) + ivy(st, [(.72, .1, 0), (.70, .0, .3), (.6, -.05, .47), (.25, .05, .47), (.1, .18, .6), (-.1, .24, .84)], 14, .006, 70, .08, .02))
@asset('Bollard', 'Street', 'เสากั้นทางเท้า')
def bollard(st):
    """No photograph of a Chiang Mai bollard was found. Built as a member of the family that is documented: the black cast post with gold collars of the lamp and the road-name sign.
    black #26292e, bell foot on a round flange with bolts, one collar like two cones, a ring for a chain on each side, gold ball on top; paint worn at knee height"""
    H = st.k == 'H'; bl = lin('#26292e') if not H else lin('#3d3a35'); gd = gold(st); o = [turn(st, [(.125, 0), (.125, .022), (.105, .030), (.100, .060), (.082, .10), (.066, .17), (.058, .25), (.056, .62)], 24, 'stpaint').tint(bl), turn(st, [(.057, .60), (.066, .612), (.066, .628), (.076, .650), (.078, .665), (.074, .680), (.062, .702), (.062, .716), (.050, .725)], 24, 'gilt').tint(gd), turn(st, [(.050, .715), (.047, .78), (.056, .795), (.056, .808), (.040, .818)], 24, 'stpaint').tint(bl), turn(st, [(.036, .812), (.040, .825), (.058, .850), (.064, .880), (.058, .910), (.040, .932), (.020, .942), (.012, .955), (.001, .962)], 20, 'gilt').tint(gd)]
    if st.lod < 2: o += [join([ringt(st, .020, .005, 'stpaint', 14, 5, ax='x'), cyl(.008, .008, .02, 8, 0, 'stpaint').rot('y', 90).mv(-.010, 0, .020)]).tint(bl * 1.3).mv(.068, 0, .755).rot('z', a) for a in (0, 180)] + [bolt(st, .010, .010).mv(.114 * cos(a), .114 * sin(a), .022) for a in np.arange(4) * pi / 2 + .78]
    p = weather(st, join(o), [(-.2, .2, .6, .3, .3)], .02, 97, .9); return weld((p if not H else p.rot('x', 5).mv(0, 0, .008)) + tuft(st, .16, 26, .22, 23))
@asset('Barrier', 'Street', 'แผงเหล็กกั้น')
def barrier(st):
    """What the photograph shows (row of barriers of the city on the crossing at Warorot Market)
    1 frame of orange yellow painted tube #e39a24, 2 m long, 1.05 m high, upper corners round
    2 some 14 thin upright bars, a second rail a hand below the top one
    3 orange plate with the name of the city in black in the middle of the upper half
    4 feet: flat black iron bars across, one bent; hooks at one end, eyes at the other
    5 paint scratched to rust at the ends and the lower rail"""
    H = st.k == 'H'; g = RG(36); yl = lin('#e39a24') if not H else lin('#8a6233'); L, Z, z0 = 2.0, 1.06, .20; ln = lambda P, k, r, n: wire(resample(A3(P), T3(st, (k, max(4, k // 5), 2))) if st.lod < 2 else A3(P), r, T3(st, (n, 6, 4)), 'stpaint').tint(yl); fr = rd(A3([(-L / 2, 0, .03), (-L / 2, 0, Z), (L / 2, 0, Z), (L / 2, 0, .03)]), .13, T3(st, (6, 3, 1))); o = [ln(fr, 110, .0175, 9) if st.lod < 2 else wire(fr, .0175, 5, 'stpaint').tint(yl)] + [ln([(-L / 2, 0, z), (L / 2, 0, z)], 56, .0135, 8) for z in (z0, .90)]; n = 14 if st.lod < 2 else 7
    for i in range(1, n):
        x = -L / 2 + L * i / n
        if H and i in (4, 9): continue
        b = (.030 * g.normal() if H else {4: .034, 10: -.012}.get(i, 0)) * (st.lod < 2); P = catmull(A3([(x, 0, z0), (x + b * .5, b, .46), (x + b, b * 1.4, .62), (x + b * .3, b * .4, .78), (x, 0, .90)]), 3) if b else A3([(x, 0, z0), (x, 0, .90)]); o.append(ln(P, 14, .0065 * (1 if st.lod < 2 else 1.6), 6))
    pl = bx(st, .62, .006, .17, .002, 'stpaint').tint(lin('#e8831c') if not H else lin('#865231')) + mark(st, 'A:city', w=.52, c=lin('#1c1a17')).mv(0, -.0045, 0); o.append((pl if not H else pl.rot('y', 6)).mv(0, -.0175, .775)); o += [bx(st, .045, .56, .010, .002, 'metal').tint((.32, .30, .29)).rot('z', a).mv(x, 0, .005) for x, a in ((-L / 2, 0), (L / 2, 4 if not H else 20))] + [bx(st, .040, .040, .030, .002, 'metal').tint((.32, .30, .29)).mv(x, 0, .022) for x in (-L / 2, L / 2)]
    if st.lod < 2: o += [pipe(st, [(L / 2 + .012, 0, z), (L / 2 + .055, 0, z), (L / 2 + .055, 0, z - .06)], .007, .02, 'metal', 6).tint((.5, .45, .40)) for z in (.42, .86)] + [ringt(st, .026, .006, 'metal', 14, 5).tint((.5, .45, .40)).mv(-L / 2 - .040, 0, z) for z in (.40, .84)] + [bx(st, .022, .034, .012, .002, 'metal').tint((.4, .38, .36)).mv(x, -.004, z) for x in (-.286, .286) for z in (.72, .83)]
    p = join(o); yv = verts_of_(p, ('stpaint',)) & (np.abs(p.v[:, 1]) < .0175 + .05 * (np.abs(p.v[:, 0]) < .95)); w = np.clip(1.6 * vnoise(p.v, 9, 5, 3) - (.40 if not H else -.05) + .5 * (np.abs(p.v[:, 0]) > .96) * (p.v[:, 2] < .5), 0, .85); w = np.maximum(w, .9 * (vnoise(p.v, 34, 6, 2) > (.27 if not H else .20))) * yv; sc_ = (np.sin(p.v[:, 0] * 31 + p.v[:, 2] * 23) > .55)[:, None]; w = w[:, None]; p = p.cp(c=p.c * (1 - w) + np.where(sc_, lin('#8f8a82'), lin('#6b4630')) * w)                 # scratches down to steel, older ones rusty
    return weld((p if not H else p.rot('x', 6).map(lambda v: np.c_[v[:, :2], np.maximum(v[:, 2], 0)])) + tuft(st, .5, 40, .28, 24).sc(1.9, .5, 1) + ivy(st, [(-.98, .02, 0), (-.96, -.02, .5), (-.90, .02, .98), (-.55, -.02, 1.07), (-.2, .02, .92)], 24, .006, 60, .08, .02))
# ------------------------------------------------------------------ spirit house
def chip(v, F, m):
    """small raw piece from points and triangles; uv from x and z in metres"""
    f = np.c_[np.asarray(F, int), np.full(len(F), -1)]; u = v[f][:, :, [0, 2]]; u[:, 3] = u[:, 2]; return Part(v, f, u, np.full(len(f), mid(m)))
def pack(top, low, rad, seed, tries=900):
    """circles that fill the region between two curves over the same x: list of (x, z, r)"""
    g = RG(seed); P = np.r_[top, low[::-1]]; Q = np.roll(P, -1, 0); o = []; x0, x1 = low[0, 0], low[-1, 0]; zt = lambda x: np.interp(x, top[:, 0], top[:, 1]); zl = lambda x: np.interp(x, low[:, 0], low[:, 1])
    for r in rad:
        for _ in range(tries // len(rad)):
            x = x0 + (x1 - x0) * g.random(); a, b = zl(x), zt(x); z = a + (b - a) * g.random(); c = A3([x, z]); d = Q - P; t = np.clip(((c - P) * d).sum(1) / np.maximum((d * d).sum(1), 1e-9), 0, 1)
            if np.linalg.norm(P + d * t[:, None] - c, axis=1).min() < r * .92 or a + r * .8 > z or z > b - r * .8 or any(math.hypot(x - q[0], z - q[1]) < (r + q[2]) * .95 for q in o): continue
            o.append((x, z, r))
    return o
def fret(st, X, Z, top=None, t=.012, rad=(.040, .030, .022, .015), seed=1, m='teak', c=(1, 1, 1), sides=(-1,), rim=.0055):
    """carved board hanging from z = 0 (or the curve top): lower edge Z over X, filled with raised scrolls and small leaves; looks to -y"""
    k = T3(st, (3, 2, 1)); q = catmull(np.c_[X, 0 * A3(X), Z], k)[:, [0, 2]] if k > 1 else np.c_[X, Z]; tp = np.c_[q[:, 0], np.zeros(len(q)) if top is None else np.interp(q[:, 0], *A3(top, float).T)]; P = np.stack([np.c_[a[:, 0], 0 * a[:, 0], a[:, 1]] for a in (tp, q)], 1); o = [slab(P, t, m).tint(A3(c) * .62)]
    if st.lod == 2: return join(o)
    o.append(wire(np.c_[q[:, 0], 0 * q[:, 0], q[:, 1]], rim, 4 if not st.lod else 3, m).sc(1, 1.5, 1).tint(c)); C = pack(tp, q, rad if not st.lod else rad[:2], seed); g = RG(seed + 5)
    for sd in sides:
        for i, (x, z, r) in enumerate(C):
            n = T3(st, (11 if r > .02 else 8, 6, 3)); s = 1 if (x > 0) else -1; w = np.linspace(0, 1, n); a = math.radians(-90 + 60 * g.random()) + s * 2 * pi * 1.25 * w; R = r * .86 * (1 - .78 * w); o.append(wire(np.stack([x + R * cos(a), 0 * w, z + R * sin(a)], 1), r * .20 * (1 - .35 * w), 3, m, cap=False).mv(0, sd * (t / 2 + r * .05), 0).tint(A3(c) * (.85 + .3 * g.random())))
        if not st.lod:                                                            # small leaves in the gaps
            f = A3([[0, -.5, .0], [.20, -.05, .0], [0, .55, 0], [-.20, -.05, 0], [0, -.05, .16]]); lf = chip(np.c_[f[:, 0], -f[:, 2], f[:, 1]], [[0, 1, 4], [1, 2, 4], [2, 3, 4], [3, 0, 4]], m); T = []; A = []; S = []
            for x, z, r in C:
                for a in g.random(3) * 360 + A3([0, 120, 240]): T.append((x + r * 1.05 * cos(math.radians(a)), sd * t / 2, z + r * 1.05 * sin(math.radians(a)))); A.append(90 - a); S.append(r * 1.05)
            for x, z, r in pack(tp, q, (.011, .008), seed + 3, 700): T.append((x, sd * t / 2, z)); A.append(g.random() * 360); S.append(.020)
            T, A, S = A3(T), A3(A), A3(S); ok = (T[:, 0] > q[0, 0] + .008) & (T[:, 0] < q[-1, 0] - .008) & (T[:, 2] < np.interp(T[:, 0], *tp.T) - .010) & (T[:, 2] > np.interp(T[:, 0], *q.T) + .010)
            if ok.any(): o.append(arr(lf if sd < 0 else lf.rot('z', 180), rots('y', A[ok]), T[ok], np.repeat(S[ok][:, None], 3, 1) * [1.3, 1, 1.2], np.outer(.8 + .35 * g.random(ok.sum()), c)))
    return join(o)
def heart(st, w=.050, h=.068, t=.010, m='teak', plain=False):
    """pendant of an eaves board: round shield with a pointed foot and a heart cut out of it; upper edge at z = 0"""
    q = A3([[0, 0], [-.42, 0], [-.50, -.25], [-.44, -.50], [-.24, -.72], [0, -1], [.24, -.72], [.44, -.50], [.50, -.25], [.42, 0]]) * [w, h]
    if st.lod or plain: return orient(prism(q[[1, 3, 5, 7, 9]], t, 0, m))
    i_ = A3([[0, -.30], [-.13, -.19], [-.27, -.22], [-.27, -.40], [-.14, -.55], [0, -.70], [.14, -.55], [.27, -.40], [.27, -.22], [.13, -.19]]) * [w, h]; P = [np.c_[k[:, 0], np.full(10, y), k[:, 1]] for k, y in ((q, -t / 2), (i_, -t / 2), (i_, t / 2), (q, t / 2), (q, -t / 2))]; return orient(grid(np.stack([np.r_[p, p[:1]] for p in P], 1), m, wv=True))
def spiritwood(st, lean=False):
    """What the photographs show (Commons: teak spirit house under a bodhi tree, Chiang Mai, and two smaller ones)
    1 a real little Lanna house in teak on six square posts, posts red-brown #a3552f, bleached grey at the feet, with dark mortise slots, on a low base with white tiles
    2 heavy floor board with a carved zigzag edge, under it two beams and a carved plate with the names of those who gave it
    3 front half is an open porch: corner posts, low rail with small turned balusters, a gap in the middle between two little posts with pointed heads
    4 cusped arches full of carved scrolls between the posts, a second one before the dark room, a carved gable, a wooden drop in the middle
    5 rear half is a closed room of small framed panels #b9722f with a sliding window
    6 roof of wooden shingles, 43 degrees; boards along gable and eaves with a row of hanging shields, each with a heart cut out; scroll blocks at the ends, crossed kalae on top
    7 offerings: silver bowl with leaf cones, water, red and cream flowers in a steel cup. No figures: the room stays empty and dark."""
    H = st.k == 'H'; g = RG(77); o = []; add = o.append; L0, L2 = not st.lod, st.lod == 2; h_ = 1. if not H else .46; tn = lambda a, b, c: A3([a, b, c]) if not H else A3([a, a * .85, a * .80]) * h_
    cp, cc, cw, cd = tn(1.95, 1.58, 1.42), tn(1.35, 1.12, 1.05), tn(2.55, 2.30, 1.70), tn(.60, .54, .54); W, yF, yM, yB, zb, zp, zf = .39, -.47, -.03, .46, .13, .83, .955; zw = zf + .60; sl = math.tan(math.radians(43)); R = zw + .03 + W * sl; ex = .565; y0, y1 = -.645, .60
    # ---- base with tiles, posts
    add(bx(st, 1.10, 1.18, zb + .04, .012, 'cityrender').tint(lin('#cfcac0') if not H else lin('#7d7a6c')).mv(0, 0, (zb - .04) / 2 - .004)); nt = (7, 8) if not L2 else (2, 2); G = np.stack(np.meshgrid(*[(np.arange(n) + .5) / n - .5 for n in nt], indexing='ij'), -1).reshape(-1, 2) * [1.10, 1.18]; add(arr(bx(st, 1.10 / nt[0] - .005, 1.18 / nt[1] - .005, .008, .0015 if L0 else 0, 'cityenamel').mv(0, 0, zb - .002), None, np.c_[G, 0 * G[:, 0]], None, (lin('#dcd9d0') if not H else lin('#85826f')) * (.86 + .2 * g.random((len(G), 1)))))
    for x in (-.29, .29):
        for y in (-.36, .0, .36):
            p = bar(st, zb, zp, [(-.050, -.050), (.050, -.050), (.050, .050), (-.050, .050)], 'teak', (1, 1, 1), .10, .004, int(50 + 40 * y + 10 * x), r=.006).rot('y', -90); k = np.clip((p.v[:, 2] - zb) / .34 + .25 * vnoise(p.v, 9, 3, 2), 0, 1)[:, None]; add(p.cp(c=(cp * k + tn(2.4, 2.9, 3.2) * (1 - k)) * (.9 + .2 * g.random())).mv(x, y, 0)); add(bx(st, .013, .104, .045, 0, 'teakdark').tint((.3, .25, .22)).mv(x - .012, y, zb + .045)) if not L2 else None
    # ---- beams, plate, floor with carved edge
    for x in (-.29, .29): add(bar(st, -.48, .48, [(-.036, -.034), (.036, -.034), (.036, .034), (-.036, .034)], 'teak', cc * 1.1, .2, .002, 3).rot('z', 90).mv(x, 0, zp + .034))
    add(bar(st, -.43, .43, [(-.018, -.034), (.018, -.034), (.018, .034), (-.018, .034)], 'teak', cc * 1.1, .2, 0, 4).mv(0, -.42, zp + .034)); add(bar(st, -.43, .43, [(-.018, -.034), (.018, -.034), (.018, .034), (-.018, .034)], 'teak', cc, .2, 0, 5).mv(0, .42, zp + .034))
    if not L2: add(bx(st, .50, .016, .062, .003, 'teak').tint(cc * .85).mv(0, -.447, zp + .030)); add(mark(st, 'A:donor', w=.40, c=lin('#d2a45e') if not H else lin('#6f5f48')).mv(0, -.4562, zp + .032))
    fx, fy = W + .055, .545; add(bx(st, 2 * fx - .012, 2 * fy - .012, zf - zp - .068, .004, 'teak').tint(cc * .75).mv(0, 0, (zf + zp + .068) / 2 - .001)); hz = .046
    if L0:                                                                        # carved zigzag: small raised triangles, up and down in turn
        tr = lambda s: chip(A3([[-.021, 0, -s * hz / 2], [.021, 0, -s * hz / 2], [0, 0, s * hz / 2], [0, -.007, -s * hz * .12]]), [[0, 1, 3], [1, 2, 3], [2, 0, 3]] if s > 0 else [[1, 0, 3], [2, 1, 3], [0, 2, 3]], 'teak'); zc = zp + .068 + (zf - zp - .068) / 2
        for w, d, a in ((fx, fy, 0), (fx, fy, 180), (fy, fx, 90), (fy, fx, 270)): n = int((2 * w - .02) / .044); xs = (np.arange(n) + .5) / n * (2 * w - .02) - w + .01; add(arr(tr(1), None, np.c_[xs, np.full(n, -d + .0058), np.full(n, zc)], None, np.outer(.9 + .2 * g.random(n), cc * 1.05)).rot('z', a)); add(arr(tr(-1), None, np.c_[xs[:-1] + .022, np.full(n - 1, -d + .0058), np.full(n - 1, zc)], None, np.outer(.8 + .2 * g.random(n - 1), cc * .72)).rot('z', a))
    add(bx(st, 2 * fx, 2 * fy, .010, .002, 'teak').tint(cc).mv(0, 0, zf))
    # ---- porch: corner posts, plates, rails
    sq = lambda s: [(-s, -s), (s, -s), (s, s), (-s, s)]; po = lambda x, y, z0, z1, s, c, sd: bar(st, z0, z1, sq(s), 'teak', c, .15, .002, sd, r=.004).rot('y', -90).mv(x, y, 0); pc = W - .021
    for x in (-pc, pc): add(po(x, yF + .021, zf, zw, .021, cp * 1.12, 7)); add(po(x, yM, zf, zw, .017, cp, 8)); add(po(x, yB - .017, zf, zw, .017, cp * .9, 9))
    for y, x0, x1, c in ((yF + .021, -W, W, cc), (yM, -W, W, cc), (yB - .017, -W, W, cc)): add(bx(st, x1 - x0, .036, .036, .003, 'teak').tint(c).mv(0, y, zw + .012))
    for x in (-pc, pc): add(bx(st, .036, y1 - y0 - .10, .036, .003, 'teak').tint(cc).mv(x, (y0 + y1) / 2, zw + .046))
    if not L2:
        ba = loft([(.0055, 0), (.0030, .014), (.0064, .028), (.0032, .041), (.0064, .055), (.0030, .068), (.0055, .080)], 'poly6', m='teak', r=0, cap=False) if L0 else cyl(.0045, .0045, .08, 4, 0, 'teak'); zr = zf + .022
        def rail(a, b, n): a, b = A3(a), A3(b); L = np.linalg.norm(b - a); an = math.degrees(math.atan2(*(b - a)[::-1])); t = (np.arange(n) + .5) / n; q = arr(ba, None, np.c_[(t - .5) * L, 0 * t, 0 * t + zr], None, np.outer(.75 + .4 * g.random(n), cc)); return (q + bx(st, L, .017, .012, .002, 'teak').tint(cp).mv(0, 0, zr - .006) + bx(st, L, .022, .013, .003, 'teak').tint(cp).mv(0, 0, zr + .086)).rot('z', an).mv(*(a + b) / 2, 0)
        gx = .105; yR = yF + .021; o += [rail((-pc + .02, yR), (-gx, yR), 9), rail((gx, yR), (pc - .02, yR), 9)] + [rail((s * pc, yF + .04), (s * pc, yM - .015), 13) for s in (-1, 1)] + [bx(st, .026, .026, .135, .003, 'teak').tint(cp).mv(s * gx, yR, zf + .068) for s in (-1, 1)] + [turn(st, [(.013, 0), (.015, .008), (.008, .014), (.012, .024), (.005, .038), (.001, .055)], 8, 'teak', 0).tint(cp).mv(s * gx, yR, zf + .135) for s in (-1, 1)]
    # ---- carved arches and gable
    hw = pc - .020; X = A3([-1, -.93, -.86, -.80, -.66, -.52, -.44, -.36, -.20, -.07, 0, .07, .20, .36, .44, .52, .66, .80, .86, .93, 1]) * hw; Zf = -A3([.275, .262, .225, .165, .118, .128, .150, .108, .072, .088, .120, .088, .072, .108, .150, .128, .118, .165, .225, .262, .275]); add(fret(st, X, Zf, None, .012, seed=11, c=cc).mv(0, yF + .021, zw - .006))
    Zi = -A3([.594, .590, .585, .300, .180, .150, .132, .120, .105, .092, .110, .092, .105, .120, .132, .150, .180, .300, .585, .590, .594]); Xi = A3([-1, -.93, -.86, -.82, -.72, -.55, -.44, -.34, -.20, -.07, 0, .07, .20, .34, .44, .55, .72, .82, .86, .93, 1]) * (hw + .004); add(fret(st, Xi, Zi, None, .012, (.026, .020, .015), 12, c=cc * .85).mv(0, yM, zw - .006))
    ys = (yM - yF - .021 - .042) / 2; Xs = A3([-1, -.90, -.78, -.66, -.42, -.16, 0, .16, .42, .66, .78, .90, 1]) * ys; Zs = -A3([.250, .235, .180, .125, .088, .096, .122, .096, .088, .125, .180, .235, .250])
    for s in (-1, 1): add(fret(st, Xs, Zs, None, .012, (.032, .024, .016), 13 + s, c=cc).rot('z', 90 * s).mv(s * pc, (yF + .042 + yM - .017) / 2, zw + .028))
    gz = lambda x: R - .040 - abs(x) * sl; xg = np.linspace(-W + .02, W - .02, 9); Xg = np.r_[-W + .035, -.2, -.1, 0, .1, .2, W - .035]; gt = [(x, gz(x) - zw - .034) for x in np.r_[np.linspace(-W, 0, 12), np.linspace(0, W, 12)[1:]]]
    for y, sd in ((yF + .021, -1), (yB - .017, 1)):
        q = fret(st, np.linspace(-W + .035, W - .035, 13), np.zeros(13) + .0, gt, .012, (.052, .036, .026, .018), 21, c=cc * .95, rim=.004) if sd < 0 or not L0 else slab(np.stack([np.stack([[x, 0, 0.], [x, 0, gz(x) - zw - .034]]) for x in np.linspace(-W + .035, W - .035, 13)]), .012, 'teak').tint(cc * .8); add(q.mv(0, y, zw + .030))
        for s in (-1, 1): add(beam((s * (W - .01), y, zw + .040), (0, y, R - .052), .026, .026, .003 if L0 else 0, 'teak').tint(cc * 1.1))
    if not L2 and not H: add(join([rod(st, (0, 0, 0), (0, 0, -.045), .0018, 'teak', 4), turn(st, [(.003, 0), (.013, -.012), (.018, -.030), (.012, -.046), (.005, -.054), (.008, -.062), (.001, -.080)][::-1], 10, 'teak', 0).mv(0, 0, -.040)]).tint(cc * 1.3).mv(0, yF + .021, zw - .120))
    # ---- closed room: frames and panels, a window slid open
    def panelwall(w, h, nc, zs, win=()):
        q = []; xs = np.linspace(-w / 2, w / 2, nc + 1)
        for i in range(nc):
            for j in range(len(zs) - 1):
                if (i, j) in win: continue
                q.append(bx(st, xs[1] - xs[0], .008, zs[j + 1] - zs[j], 0, 'teak').rot('y', 0).tint(cw * (.78 + .4 * g.random())).mv((xs[i] + xs[i + 1]) / 2, .002, (zs[j] + zs[j + 1]) / 2))
        if not L2: q += [bx(st, .011, .020, h, 0, 'teak').tint(cp * (.85 + .2 * g.random())).mv(x, 0, h / 2) for x in xs[1:-1]] + [bx(st, w, .023, .013, 0, 'teak').tint(cp * (.85 + .2 * g.random())).mv(0, 0, z) for z in zs[1:-1]] + [bx(st, w, .026, .022, .002, 'teak').tint(cp).mv(0, 0, z) for z in (.011, h - .011)]
        q += [rect_(xs[1] - xs[0] + .002, zs[j + 1] - zs[j] + .002, 'teakdark').rot('z', 180).tint(cd * 1.6).mv((xs[i] + xs[i + 1]) / 2, .0135, (zs[j] + zs[j + 1]) / 2) for i in range(nc) for j in range(len(zs) - 1) if (i, j) not in win]      # dark inside
        for i, j in win[:1]: q.append(bx(st, (xs[1] - xs[0]) * .92, .006, zs[j + 1] - zs[j], 0, 'teak').tint(cw * .9).mv((xs[i] + xs[i + 1]) / 2 + (xs[1] - xs[0]) * .5, .010, (zs[j] + zs[j + 1]) / 2))
        return join(q)
    wd = yB - yM - .051; hh = .60; zs = [0, .175, .345, .480, hh]
    for s in (-1, 1): add(panelwall(wd, hh, 5, zs, ((1, 1), (2, 1))).rot('z', 90 * s).mv(s * pc, (yM + .017 + yB - .034) / 2, zf))
    add(panelwall(2 * pc - .034, hh, 7, zs).rot('z', 180).mv(0, yB - .017, zf)); add(bx(st, 2 * pc - .06, yB - yM - .05, .006, 0, 'teakdark').tint(cd).mv(0, (yM + yB) / 2, zw - .02))
    # ---- roof: boards, battens, shingles
    LS = ex / math.cos(math.radians(43)); ro = lambda q, s: q.rot('y', 43).mv(0, 0, R).sc(s, 1, 1); gone = lambda s, x, y: H and ((s > 0 and (x - .5) ** 2 / .035 + (y + .05) ** 2 / .03 < 1) or (s < 0 and (x - .62) ** 2 / .02 + (y - .3) ** 2 / .02 < 1))
    for s in (-1, 1):
        add(ro(bx(st, LS, y1 - y0 - .03, .010, 0, 'teakdark').tint(cd * 1.2).mv(LS / 2, (y0 + y1) / 2, -.006), s))
        if not L2: o += [ro(bx(st, .016, y1 - y0 - .05, .014, 0, 'teakdark').tint(cd * 1.7).mv(x, (y0 + y1) / 2, -.018), s) for x in np.linspace(.10, LS - .05, 7)]
        nr = (10, 7, 2)[st.lod]; nc = (24, 9, 1)[st.lod]; T = []; Ry = []; Sx = []; cs = []; wy = (y1 - y0 - .012) / nc
        for i in range(nr):
            for j in range(nc + (i % 2 if nc > 1 else 0)):
                a = max(y0 + .006, y0 + .006 + (j - .5 * (i % 2 if nc > 1 else 0)) * wy); b = min(y1 - .006, y0 + .006 + (j + 1 - .5 * (i % 2 if nc > 1 else 0)) * wy); x = (i + .55) * LS / nr
                if gone(s, x, (a + b) / 2): continue
                T.append((x + .004 * g.normal() * L0, (a + b) / 2, .010 + .0025 * g.random() * L0)); Ry.append(2.6 + (.9 * g.normal() * (1 if not H else 2.6)) * L0); Sx.append((1, (b - a) * (1 if not L0 else .955), 1)); cs.append(.72 + .5 * g.random())
        sh = weld(bx(st, LS / nr * 1.34, 1., .0085, 0, 'oldwood')); up_ = sh.v[np.where(sh.f < 0, sh.f[:, [2]], sh.f)][:, :, 2].max(1) > 0; sh = Part(sh.v, sh.f[up_], sh.uv[up_], sh.m[up_], sh.c)      # no underside: it lies on the boards
        add(ro(arr(sh, rots('y', -A3(Ry) * -1.), A3(T), A3(Sx), np.outer(cs, tn(1.55, 1.58, 1.66)), g.random((len(T), 2))), s))
    add(bar(st, y0 + .01, y1 - .01, [(-.030, -.020), (.030, -.020), (.012, .022), (-.012, .022)], 'teak', cc * .9, .2, .002, 14).rot('z', 90).mv(0, 0, R + .012))
    # ---- boards with hearts, scroll blocks, crossed kalae
    he = heart(st); hb = heart(st, plain=True); bh = .058
    for y, f in ((y0, 1), (y1, -1)):
        for s in (-1, 1):
            q = [ro(bx(st, LS + .020, .020, bh, .003, 'teak').tint(cc * 1.05).mv(LS / 2 - .002, 0, -.006), 1), ro(bx(st, LS + .026, .028, .012, .002, 'teak').tint(cp).mv(LS / 2, 0, .026), 1)]
            if not L2: n = 15 if not st.lod else 9; t = (np.arange(n) + .7) / n * (ex - .01); q += [arr(he if f > 0 else hb, None, np.c_[t, np.full(n, .002 * f), R - t * sl - .036], None, np.outer(.9 + .4 * g.random(n), cc * 1.55))] + [bx(st, .070, .030, .078, .006, 'teak').tint(cc * .9).mv(ex - .006, 0, R - ex * sl + .014)] + [spiral(st, (ex - .006, R - ex * sl + .014), .030, 90, 1.6, 1, .0055, 'teak', .8, e * .016).tint(cp) for e in (-1, 1)]
            add(join(q).sc(s, 1, 1).mv(0, y, 0)); u = A3([(-s * .070, 0, R - .055), (0, 0, R + .015), (s * .062, 0, R + .085), (s * .082, 0, R + .150), (s * .072, 0, R + .225)]); add(K.horn(u, A3([.024, .027, .025, .019, .003]), 'teak', .42, up=(0, 1, 0)).tint(cc * (1.1 if s > 0 else .95)).mv(0, y - f * (.012 if s > 0 else -.006), 0)); o += [K.leaf(.050 * k, .026 * k, .010, 'teak').rot('y', s * a).tint(cc).mv(s * x, y - f * (.012 if s > 0 else -.006), R + z) for x, z, a, k in ((.066, .080, 70, .8), (.084, .125, 72, .7))] if L0 else []
        if not L2: add(join([spiral(st, (0, R + .012), .032, 90, 1.7, 1, .0065, 'teak', .8), cyl(.034, .034, .014, 14, 0, 'teak').rot('x', 90).mv(0, .012 * f, R + .012)]).tint(cp).mv(0, y - f * .026, 0))
    for s in (-1, 1):
        zv = R - ex * sl; add(bx(st, .016, y1 - y0 - .07, .034, .002, 'teak').tint(cc).mv(s * (ex + .002), (y0 + y1) / 2, zv - .006))
        if not L2: n = 21 if not st.lod else 13; t = (np.arange(n) + .5) / n * (y1 - y0 - .10) + y0 + .05; add(arr(he.rot('z', 90), None, np.c_[np.full(n, s * (ex + .002)), t, np.full(n, zv - .014)], None, np.outer(.9 + .4 * g.random(n), cc * 1.55)))
    # ---- offerings (none when the house is forgotten: lean)
    if not L2 and not lean:
        sv = A3([1, 1, 1]) if not H else A3([.5, .47, .42]); zt = zf + .005; add(turn(st, [(.024, 0), (.026, .006), (.014, .014), (.012, .024), (.036, .040), (.046, .062), (.048, .066), (.043, .064), (.032, .046), (.001, .042)], 18, 'stchrome', 0).tint(sv).mv(-.035, yF + .06, zt)); lc = lin('#4f8a35') if not H else lin('#5a4a2c')
        o += [cyl(.014, .001, .07, 8, 0, 'stpaint').tint(lc * k).rot('x', a).rot('z', b).mv(-.035 + dx, yF + .06, zt + .055) for dx, a, b, k in ((-.016, 14, 40, 1), (.014, 20, 200, .8), (.0, 34, 110, 1.2))] + [ball(st, .015, 'stpaint', 9, .9).tint((lin('#d98a2e') if not H else lin('#4b3a28')) * k).mv(x, y, zt + .013) for x, y, k in ((-.100, yF + .055, 1), (-.076, yF + .034, .9))]
        o += [join([turn(st, [(.013, 0), (.013, .045), (.006, .058), (.006, .064)], 12, 'crystal', 0).tint(A3([.6, .7, .72])), cyl(.007, .007, .009, 8, 0, 'plastic').tint(lin('#e6e8ea')).mv(0, 0, .063)]).mv(-.085, yF + .10, zt), turn(st, [(.012, 0), (.014, .030), (.013, .030), (.011, .022), (.001, .022)], 12, 'glaze', 0).tint(lin('#8a1f1c')).mv(.05, yF + .085, zt), turn(st, [(.020, 0), (.026, .010), (.026, .028), (.022, .028), (.020, .022), (.001, .022)], 14, 'glaze', 0).tint(lin('#33506e')).mv(.0, yF + .15, zt)] + [rod(st, (.0 + dx, yF + .15 + dy, zt + .02), (dx * 2.4, yF + .15 + dy * 2, zt + .10), .0010, 'stpaint', 3).tint(lin('#8a2c22')) for dx, dy in ((0, 0), (.006, .003), (-.006, .004))]
        for x, y, r1, r2, hh_ in ((pc - .055, yF + .20, '#c8203a', '#e8d9b0', 1.), (-pc + .055, yF + .24, '#e3a02c', '#d8452e', .8)):
            add(turn(st, [(.016, 0), (.018, .055), (.0165, .055), (.015, .045), (.001, .045)], 14, 'stchrome', 0).tint(sv).mv(x, y, zt)); n = 15 if L0 else 6; D_ = nz(g.normal(size=(n, 3)) * [1, 1, .5] + [0, 0, .6]); C = A3([x, y, zt + .070]) + D_ * .042 * hh_; pt = loft([(.002, -.004), (.015, .010), (.007, .005), (.001, .010)], 'poly6', m='stpaint', r=0, cap=False); a1 = np.degrees(np.arctan2(D_[:, 0], D_[:, 2])); a2 = np.degrees(np.arcsin(np.clip(D_[:, 1], -1, 1))); cl = np.where((np.arange(n) % 3 > 0)[:, None], lin(r1), lin(r2)) if not H else np.tile(lin('#4a3a28'), (n, 1)); add(arr(pt, rots('y', a1) @ rots('x', -a2), C, np.repeat((.8 + .5 * g.random(n))[:, None], 3, 1), cl * (.8 + .4 * g.random((n, 1)))))
            if L0: o += [K.leaf(.06, .022, .003, 'stpaint', seg=5).tint((lin('#3f7a34') if not H else lin('#4e4228')) * (.7 + .6 * g.random())).rot('x', 40 + 30 * g.random()).rot('z', 51 * i).mv(x, y, zt + .045) for i in range(7)]
        if H: add(turn(st, [(.012, 0), (.013, .030), (.004, .034), (.001, .034)], 10, 'ceramic', 0).mv(.08, yM - .06, zt)); add(turn(st, [(.0035, .030), (.0055, .040), (.0035, .050), (.0005, .062)], 7, 'glow', 0).mv(.08, yM - .06, zt + .002))
    p = join([a for a in o if a is not None])
    if H:
        p = p.map(lambda v: np.c_[v[:, 0] + .02 * np.clip(v[:, 2] - zb, 0, 9) ** 2, v[:, 1], v[:, 2] - .022 * np.clip((v[:, 2] - zw) / .3, 0, 1) * np.exp(-((v[:, 1] + .05) / .25) ** 2)])
        ms = np.clip(1.5 * vnoise(p.v, 4, 8, 3) + .25 * (p.v[:, 2] > R - .4) - .1, 0, .7)[:, None] * ((p.v[:, 2] > R - ex * sl - .03) | (p.v[:, 2] < zb + .02))[:, None] * ~verts_of_(p, ('glow',))[:, None]; p = p.cp(c=p.c * (1 - ms) + A3([.20, .27, .10]) * ms)
    p = weather(st, p, [(-.5, .5, zf, .12, .2)], None, 98, .7, ms=('teak', 'cityrender', 'oldwood')); return p, zb
def verts_of_(p, ms):
    w = np.zeros(len(p.v), bool)
    for m in ms: f = p.f[p.m == mid(m)]; w[f[f >= 0]] = True
    return w
@asset('SpiritHouse', 'Street', 'ศาลพระภูมิ')
def spirithouse(st):
    p, zb = spiritwood(st); return weld(p + tuft(st, .72, 70, .30, 27) + ivy(st, [(.58, -.40, 0), (.36, -.36, .16), (.30, -.42, .5), (.35, -.40, .84), (.46, -.36, .98), (.40, -.10, 1.10), (.46, .1, 1.40), (.35, .2, 1.70)], 26, .006, 80, .075, .02))
spirithouse.__doc__ = spiritwood.__doc__
def garlandring(st, w=.040, h=.060):
    """a fresh phuang malai: loop of jasmine buds with two marigolds, a knot of leaves and three short strands; hangs from the origin in the plane x-z"""
    if st.lod == 2: return ringt(st, w, .010, 'stpaint', 8, 3).rot('x', 90).sc(1, 1, h / w).mv(0, 0, -h).tint(lin('#f3efe0'))
    g = RG(612); L0 = not st.lod; wh, og, rd_, gr = lin('#f6f2e4'), lin('#f0951c'), lin('#b3202c'), lin('#4f8a35'); n = 36 if L0 else 18; a = np.arange(n) * 2 * pi / n; C = np.stack([w * sin(a), 0 * a, -h + h * cos(a)], 1); o = [wire(np.r_[C, C[:1]], .0055, 4, 'stpaint').tint(wh * .8)]
    bd = ball(st, .0066, 'stpaint', 6, 1.); k = 5 if L0 else 3; b = 2 * pi * np.arange(k) / k; N = np.stack([sin(a), 0 * a, cos(a)], 1); Q = np.concatenate([C + .0062 * (cos(t + .5 * (np.arange(n) % 2))[:, None] * N + sin(t + .5 * (np.arange(n) % 2))[:, None] * A3([0, 1, 0])) for t in b]); o.append(arr(bd, None, Q, None, wh * (.86 + .2 * g.random((len(Q), 1)))))
    z = -2 * h; o += [ball(st, .0165, 'stpaint', 9, .8).tint(og).mv(0, 0, z - .006), ball(st, .0125, 'stpaint', 8, .8).tint(rd_).mv(0, 0, z - .024)]
    if L0: o += [K.leaf(.030, .013, .002, 'stpaint', seg=4).tint(gr * (.8 + .4 * g.random())).rot('x', 100).rot('z', 90 * i + 20).mv(0, 0, z - .016) for i in range(4)]
    for i in range(3):
        L = .055 + .012 * (i == 1); x = (i - 1) * .011; m = 6 if L0 else 3; t = (np.arange(m) + .5) / m; o += [wire([(x * .3, 0, z - .024), (x, .001 * i, z - .030 - L)], .0012, 3, 'stpaint').tint(wh), arr(ball(st, .0058, 'stpaint', 6), None, np.c_[x * (.3 + .7 * t), 0 * t, z - .030 - L * t], None, np.outer(.88 + .15 * g.random(m), wh)), ball(st, .0095, 'stpaint', 7, .8).tint(og).mv(x, 0, z - .036 - L)]
    return join(o)
@asset('TiltedSpiritHouse', 'Horror', 'ศาลพระภูมิร้าง')
def tiltedspirithouse(st):
    """the teak spirit house of the street, forgotten: the ground gave way under the front right post, so the whole house leans 9 degrees and that post stands deep in the earth. Nothing is broken off. A creeper climbs the sunk post to the ridge; the bowls and flowers are gone, but somebody has hung up one fresh garland"""
    if st.k == 'S':
        from . import a_props as A_; return A_.tiltedspirit(st)
    from .a_city import vines
    s_ = type(st)('H', st.lod); p, zb = spiritwood(s_, True); g = RG(613); rx, ry = 4., 8.06; lo = lambda q: q.rot('x', rx).rot('y', ry); c = A3([[x, y, 0.] for x in (-.55, .55) for y in (-.59, .59)]); z = lo(Part(c, A3([[0, 1, 3, 2]]).astype(int), np.zeros((1, 4, 2)), np.zeros(1, int))).v[:, 2]; dz = -z.max() - .012; tl = lambda q: lo(q).mv(0, 0, dz)
    # ---- creeper: leaf cards of the city vines along a thin stem
    def climb(P, seed, w, n, size):
        P = catmull(A3(P), T3(st, (6, 3, 1))); q = creeper(st, P, seed, w=w, n=n, size=size); k = q.m != mid('bark'); return Part(q.v, q.f[k], q.uv[k], q.m[k], q.c) + wire(P, np.linspace(.009, .003, len(P)), T3(st, (6, 4, 3)), 'bark')
    bend_ = lambda v: np.c_[v[:, 0] + .02 * np.clip(v[:, 2] - zb, 0, 9) ** 2, v[:, 1:]]                    # the old house is a little out of true, the creeper follows it
    front = climb([(.36, -.46, -.02), (.27, -.425, .22), (.33, -.43, .52), (.30, -.47, .80), (.41, -.60, .99), (.37, -.505, 1.22), (.42, -.53, 1.40), (.45, -.668, 1.53), (.26, -.672, 1.712), (.08, -.672, 1.88)], 4, .20, 5, .115).map(bend_)
    side = climb([(-.38, -.36, .10), (-.32, -.36, .45), (-.36, -.40, .80), (-.24, -.47, 1.0), (-.14, -.43, 1.22), (-.06, -.585, 1.385), (.02, -.560, 1.455), (.08, -.42, 1.580), (.13, -.27, 1.712), (.18, -.12, 1.850)], 9, .24, 5, .125).rot('z', 90).map(bend_)
    o = [tl(p + front + side)]
    # ---- the garland hangs plumb from the middle of the arch, before the dark empty room
    a = tl(Part(A3([[.034, -.452, 1.438]]), np.zeros((0, 4), int))).v[0]; o.append(garlandring(st).rot('z', 6).mv(a[0], a[1] - .008, a[2]))
    # ---- earth that has slid over the sunk corner, leaves, grass
    m, k = T3(st, ((41, 11), (21, 6), (11, 4))); t = np.linspace(0, 2 * pi, m); r_ = np.linspace(.02, 1, k); cx, cy = .20, -.20; ro_ = .82 * (1 + .15 * sin(2 * t + 1.) + .11 * sin(3 * t + 2.2) + .06 * sin(5 * t) + .04 * sin(9 * t + 1)); f = lambda x, y: .165 * np.exp(-((x - .50) / .34) ** 2 - ((y + .52) / .34) ** 2) + .045 - .085 * np.clip(np.hypot((x - cx) / .84, (y - cy) / .84), 0, 1.3) ** 2 + .045 * vnoise(np.c_[np.ravel(x), np.ravel(y), np.zeros(np.size(x))], 3.2, 3, 4).reshape(np.shape(x))
    S = np.stack([np.stack([cx + cos(t) * ro_ * q, cy + sin(t) * ro_ * q, 0 * t], 1) for q in r_]); S[:, -1] = S[:, 0]; S[..., 2] = np.maximum(f(S[..., 0], S[..., 1]), -.05); S[-1, :, 2] = -.05; o.append(agree(grid(S, 'ground'), np.broadcast_to((0, 0, 1.), S.shape)).tint((1.15, 1.05, .95)))
    if st.lod < 2:
        n = 46 if not st.lod else 16; q = g.random((n, 2)) * [1.5, 1.5] - [.65, .81]; zq = np.maximum(f(*q.T), 0); lf = K.leaf(.075, .042, .003, 'stpaint', seg=4).rot('x', 82); o.append(arr(lf, rots('z', g.random(n) * 360) @ rots('x', g.normal(size=n) * 14), np.c_[q, zq + .012], np.repeat((.6 + .7 * g.random(n))[:, None], 3, 1), np.array([lin(h) for h in ('#5c4326', '#6d5a2c', '#463522')])[np.arange(n) % 3]))
    return weld(join(o) + tuft(s_, .80, 90, .30, 27) + tuft(s_, .22, 24, .34, 28).mv(.52, -.52, .10))
# ------------------------------------------------------------------ phone booth, post boxes
def pane(P, m='crystal', c=(.16, .19, .20), n=(0, -1, 0)):
    """flat sheet through four points a, b (lower edge), c, d (upper edge, same order), with two faces"""
    q = A3([[P[0], P[1]], [P[2], P[3]]]); g = agree(grid(q, m), np.broadcast_to(A3(n, float), (2, 2, 3))).tint(c); return g + g.flip().mv(*(-.003 * A3(n, float)))
def corrode(p, seed, amt, ms, lo=.05, c='#6b4630', f=7):
    """paint worn through to rust in the vertex tint, more of it near the ground"""
    w = np.clip(1.5 * vnoise(p.v, f, seed, 3) - 1.0 + amt + .55 * np.exp(-p.v[:, 2] / .12), 0, .85)[:, None] * verts_of_(p, ms)[:, None]; return p.cp(c=p.c * (1 - w) + lin(c) * w)
@asset('PhoneBooth', 'Street', 'ตู้โทรศัพท์')
def phonebooth(st):
    """What the photographs show (Commons: half-open Thai card-phone booth on a blue pillar, with terrazzo benches behind)
    1 one box-shaped pillar of sky-blue sheet steel #4a93d0 carries everything: 31 cm wide, seams, a black band at shelf height, three bolts and rust at the foot
    2 round it hangs half a booth of aluminium angles: glass on both sides and beside the pillar, open in front and below; the front edges slant back towards the bottom
    3 header of blue plates in aluminium frames on three sides, pale blue roof tray with a dirty rim
    4 aluminium shelf at 70 cm
    5 card phone 30 x 60 cm: lower part orange #e0602c, upper part green #35a05a, yellow key panel, black handset in a cradle, steel cord hanging in a loop, orange card slot
    6 paper stickers on glass and pillar, dull glass, streaks. The company name is left out: only the word for public telephone."""
    H = st.k == 'H'; o = []; add = o.append; bl = lin('#4a93d0') if not H else lin('#4a6472'); al = lin('#b9bdbf') if not H else lin('#76726a'); hb = lin('#2257ae') if not H else lin('#34435a'); wh = (.95, .95, .95) if not H else (.5, .48, .42); L2 = st.lod == 2; X, zs, zh, zt = .44, .70, 1.97, 2.17; yb, yf0, yf1 = .02, -.50, -.66
    # ---- pillar
    pl = lambda z0, z1, w=.31, d=.17, k=1.: bx(st, w, d, z1 - z0, .006, 'stpaint').tint(bl * k).mv(0, .085, (z0 + z1) / 2)
    o += [bx(st, .62, .50, .10, .02, 'citycrete').tint((.42, .41, .38)).mv(0, .06, .03), bx(st, .36, .22, .012, .003, 'stpaint').tint(bl * .8).mv(0, .085, .086), pl(.09, .245), pl(.248, .635, k=1.04), bx(st, .300, .16, .05, .002, 'stpaint').tint(lin('#1f2224')).mv(0, .085, .655), pl(.675, 1.62, k=.97), pl(1.623, zh + .02, k=1.03)]
    if not L2:
        o += [join([cyl(.013, .013, .008, 6, 0, 'metal'), cyl(.020, .020, .003, 12, 0, 'metal')]).tint((.6, .56, .5)).rot('x', 90).mv(x, .0, .17) for x in (-.09, 0, .09)] + [bx(st, .25, .003, .30, .001, 'stpaint').tint(bl * 1.08).mv(0, -.0005, .44), cyl(.010, .010, .004, 10, 0, 'ststeel').rot('x', 90).mv(.10, -.002, .44)]
        add(mark(st, 'P:poster4', w=.135, c=wh).rot('y', 1.5).mv(.01, -.0035, .44)); add(mark(st, 'P:poster2', w=.10, c=wh).rot('y', -4).mv(.05, -.0015, 1.78)) if not H else None
    # ---- frame: rear posts, slanting front posts, header, tray, shelf
    t = .032; ang = lambda a, b, w=t, d=t: beam(a, b, w, d, .004 if not st.lod else 0, 'ststeel').tint(al * 1.5)
    yf = lambda z: yf0 + (yf1 - yf0) * (z - zs) / (zh - zs)
    for s in (-1, 1): o += [ang((s * X, yb, zs - .03), (s * X, yb, zh)), ang((s * X, yf(zs - .06), zs - .06), (s * X, yf(zh), zh)), ang((s * X, yb, zs), (s * X, yf(zs), zs), .026, .026), ang((s * X, yb, zh - .015), (s * X, yf(zh), zh - .015), .026, .026), ang((s * .175, yb, zs), (s * .175, yb, zh), .022, .022)]
    add(ang((-X, yb, zs), (X, yb, zs), .026, .026)); add(bx(st, 2 * X - .03, .20, .022, .004, 'ststeel').tint(al * 1.5).mv(0, yb - .11, zs)); add(bx(st, 2 * X - .03, .008, .040, .002, 'ststeel').tint(al * 1.4).mv(0, yb - .212, zs - .008))
    gl = A3([.16, .19, .20]) if not H else A3([.16, .16, .12]); brk = H
    for s in (-1, 1):
        if not (brk and s > 0): add(pane([(s * X, yb - .015, zs + .012), (s * X, yf(zs) + .012, zs + .012), (s * X, yb - .015, zh - .03), (s * X, yf(zh) + .015, zh - .03)], c=gl, n=(s, 0, 0)))
        else:                                                                       # this pane is gone but for the splinters in the frame
            for a, b, c in (((yb - .015, zs + .012), (-.30, zs + .012), (yb - .06, zs + .30)), ((yf(zh) + .015, zh - .03), (-.30, zh - .03), (yf(1.6) + .02, 1.62)), ((yf(zs) + .012, zs + .012), (-.36, zs + .012), (yf(1.0) + .02, 1.02))): add(pane([(s * X, *a), (s * X, *b), (s * X, *c), (s * X, *c)], c=gl, n=(s, 0, 0)))
        add(pane([(s * .185, yb, zs + .012), (s * (X - .015), yb, zs + .012), (s * .185, yb, zh - .01), (s * (X - .015), yb, zh - .01)], c=gl))
        if not L2 and not (brk and s > 0): add(mark(st, 'P:poster%d' % (0 if s > 0 else 3), w=.13, c=wh).rot('z', 90 * s).rot('x', 2 * s).mv(s * (X + .0045), -.30, 1.32 + .10 * s)); add(mark(st, 'P:poster5', w=.12, c=wh).rot('y', -2).mv(s * .30, yb - .006, 1.42 - .16 * s))
    yh = yf(zh) - .012; dp = yb + .02 - yh; ym = (yb + .02 + yh) / 2; hd = [bx(st, 2 * X + .03, dp, zt - zh - .010, .004, 'ststeel').tint(al * 1.5).mv(0, ym, (zh + zt) / 2)]
    for w, off, a in ((2 * X + .03, dp / 2, 0), (dp, X + .015, 90), (dp, X + .015, -90)): f = [bx(st, w - .06, .006, zt - zh - .062, .002, 'stpaint').tint(hb).mv(0, -off - .001, 0), mark(st, 'A:phone', w=min(w * .70, .60), c=wh).mv(0, -off - .0062, .018), mark(st, 'A:PHONE', w=min(w * .55, .42), c=wh).mv(0, -off - .0062, -.040)]; hd.append(join(f).rot('z', a).mv(0, ym, (zh + zt) / 2))
    if not L2: hd += [bx(st, 2 * X - .08, dp - .10, .006, 0, 'stpaint').tint((.55, .56, .55)).mv(0, ym, zh + .000), bx(st, .50, .055, .020, .006, 'glowcold' if H else 'glaze').tint((1, 1, 1) if H else (.85, .87, .85)).mv(0, ym - .04, zh - .012)]
    rf = lin('#6fa6c4') if not H else lin('#5c6a68'); hd += [bx(st, 2 * X + .11, dp + .09, .034, .008, 'stpaint').tint(rf).mv(0, ym, zt + .014)] + [ang_ for ang_ in ([bx(st, 2 * X + .11, .010, .020, .003, 'stpaint').tint(rf * .8).mv(0, ym + e * (dp + .08) / 2, zt + .040) for e in (-1, 1)] + [bx(st, .010, dp + .07, .020, .003, 'stpaint').tint(rf * .8).mv(e * (X + .05), ym, zt + .040) for e in (-1, 1)] if not L2 else [])]
    add(join(hd))
    # ---- card phone
    gn, og, ye, bk = [lin(c) for c in (('#35a05a', '#e0602c', '#ecc52c', '#1c1d1f') if not H else ('#44604a', '#7d4a34', '#8a7a3c', '#33302c'))]; z0, zm, z1 = .90, 1.11, 1.49; dph = .15; q = []
    body = lambda a, b, r, c: orient(prism(np.r_[[(-.148, a), (.148, a)], rtop(.296, a, b, r, T3(st, (5, 2, 1)))], dph, .006 if not L2 else 0, 'plastic')).tint(c).mv(0, -dph / 2 - .002, 0)
    q += [body(z0, zm - .001, .004, og), body(zm + .001, z1, .035, gn)]
    if not L2:
        yy = -dph - .002; q += [bx(st, .255, .012, .335, .008, 'plastic').tint(gn * 1.08).mv(0, yy - .004, 1.295), bx(st, .098, .008, .215, .006, 'plastic').tint(ye).mv(.072, yy - .012, 1.285), mark(st, 'P:keypad', w=.070, c=wh).mv(.072, yy - .0170, 1.315), bx(st, .095, .010, .034, .004, 'plastic').tint(og * .9).mv(-.060, yy - .012, 1.425), bx(st, .070, .004, .006, 0, 'stpaint').tint((.02, .02, .02)).mv(-.060, yy - .0175, 1.425), bx(st, .055, .010, .018, .003, 'glass').mv(.085, yy - .011, 1.440)]
        q += [bx(st, .060, .014, .20, .008, 'plastic').tint(bk * 1.6).mv(-.060, yy - .012, 1.285)] + [soft_(st, .052, .034, .058, .012).tint(bk).mv(-.060, yy - .034, z) for z in (1.365, 1.205)] + [pipe(st, [(-.060, yy - .045, 1.385), (-.060, yy - .068, 1.345), (-.060, yy - .068, 1.225), (-.060, yy - .045, 1.185)], .014, .03, 'plastic', 9).tint(bk)]
        q += [bx(st, .046, .006, .098, .003, 'plastic').tint(ye).mv(.095, yy - .002, .985), bx(st, .030, .004, .078, .002, 'plastic').tint(lin('#6b6a5f')).mv(.095, yy - .0055, .985), cyl(.009, .009, .005, 10, 0, 'ststeel').rot('x', 90).mv(-.12, yy - .002, .95), bx(st, .012, .015, .05, .003, 'ststeel').mv(-.153, -.08, 1.25)]
        q.append(wire(catmull(A3([(-.060, yy - .045, 1.180), (-.075, yy - .05, 1.05), (-.110, -.17, .86), (-.150, -.12, .775), (-.185, -.09, .84), (-.195, -.08, 1.05), (-.180, -.08, 1.22), (-.150, -.08, 1.25)]), T3(st, (6, 3, 1))), .0055, T3(st, (7, 4, 3)), 'ststeel').tint(al * 1.3)) if not H else q.append(wire(catmull(A3([(-.150, -.08, 1.25), (-.185, -.09, 1.0), (-.19, -.12, .74), (-.17, -.24, .52), (-.16, -.26, .42)]), T3(st, (6, 3, 1))), .0055, T3(st, (7, 4, 3)), 'ststeel').tint(al))
    add(join(q)); p = weather(st, join([a for a in o if a is not None]), [(-.5, .5, zt - .02, .5, .3), (-.16, .16, .62, .3, .25)], .10, 99, .8, ms=('stpaint', 'ststeel', 'plastic')); p = corrode(p, 4, .10 if not H else .75, ('stpaint',))
    return weld(p + tuft(st, .42, 50, .30, 28) + ivy(st, [(.25, .16, 0), (.18, .20, .5), (.10, .20, 1.1), (.20, .16, 1.6), (.30, .02, 2.20), (.1, -.3, 2.24), (-.2, -.5, 2.24)], 27, .007, 70, .09, .02))
def rtop(w, a, b, r, n):
    """points of the upper edge of a box with round upper corners, right to left"""
    t = np.radians(np.linspace(0, 90, n + 1)); return np.r_[np.c_[w / 2 - r + r * cos(t), b - r + r * sin(t)], np.c_[-w / 2 + r - r * sin(t), b - r + r * cos(t)]]
def soft_(st, sx, sy, sz, b): return bx(st, sx, sy, sz, b, 'plastic')
def ribbon(P, w, m='stpaint', n=(0, -1, 0)):
    """painted line of width w along a path in the plane x-z, looking to -y"""
    P = A3(P, float); T = np.gradient(P, axis=0); T /= np.linalg.norm(T, axis=1, keepdims=True); S = np.c_[-T[:, 1], T[:, 0]] * (np.broadcast_to(w, len(P)) / 2)[:, None]; g = np.stack([np.c_[q[:, 0], 0 * q[:, 0], q[:, 1]] for q in (P - S, P + S)], 1); return agree(grid(g, m), np.broadcast_to(A3(n, float), g.shape))
@asset('PostBox', 'Street', 'ตู้ไปรษณีย์')
def postbox(st):
    """What the photographs show (six Thai letter boxes on Commons; this is the wall or post type of the north-east and of Pattaya, no. 0, 1 and 3)
    1 red sheet-steel box #cf2018, 42 cm wide, with a round top like a loaf, sides and back plain
    2 a folded ledge runs across the front below the arch and shades the slot, a riveted plate round the slot
    3 low door below with lock at the left, two hinges at the right, times of collection in white by hand
    4 it stands on one square black post with a foot plate, a few scratches down to primer and rust, sun-bleached orange on the top
    The emblem of the post is left out."""
    H = st.k == 'H'; o = []; add = o.append; rd_ = lin('#cf2018') if not H else lin('#6f3026'); bk = lin('#232426') if not H else lin('#3d3a35'); wh = lin('#efeee8') if not H else lin('#8d887a'); W, D_, z0, z1 = .42, .30, .80, 1.37; L2 = st.lod == 2; yf = -D_ / 2
    out = np.r_[[(-W / 2 + .015, z0), (W / 2 - .015, z0), (W / 2, z0 + .015)], rtop(W, z0, z1, .15, T3(st, (13, 5, 2))), [(-W / 2, z0 + .015)]]; b = orient(prism(out, D_, .008 if not L2 else 0, 'stpaint')); add(b.tint(rd_)); add(orient(prism(out * [1.02, 1] + [0, .004], .016, .003 if not L2 else 0, 'stpaint')).tint(rd_ * .93).mv(0, yf + .030, 0)) if not L2 else None
    zl = 1.185; y = yf - .001; add(hood(st, W + .012, .055, .022).tint(rd_ * 1.05).mv(0, yf, zl))
    if not L2:
        o += [bx(st, .235, .006, .075, .003, 'stpaint').tint(rd_ * 1.06).mv(0, y, 1.110), bx(st, .175, .004, .026, 0, 'stpaint').tint((.012, .012, .012)).mv(0, y - .0028, 1.110), bx(st, .185, .010, .008, .002, 'stpaint').tint(rd_ * .95).mv(0, y - .005, 1.128)] + [cyl(.005, .005, .004, 8, 0, 'ststeel').rot('x', 90).mv(x, y - .003, 1.110 + z) for x in (-.105, .105) for z in (-.026, .026)]
        dr = [bx(st, .345, .006, .225, .003, 'stpaint').tint(rd_ * 1.03), cyl(.011, .011, .007, 14, 0, 'ststeel').rot('x', 90).mv(-.145, -.003, .055), bx(st, .003, .004, .010, 0, 'stpaint').tint((.02, .02, .02)).mv(-.145, -.0085, .055)] + [cyl(.007, .007, .042, 9, 0, 'stpaint').tint(rd_ * .9).mv(.176, -.002, z - .021) for z in (-.07, .07)] + [mark(st, 'A:pick', w=.20, c=wh).mv(.01, -.0042, .050), mark(st, 'A:pick2', w=.115, c=wh).mv(.01, -.0042, -.002), mark(st, 'A:zip', w=.095, c=wh).mv(-.045, -.0042, -.055), mark(st, 'A:zip2', h=.016, c=wh).mv(.052, -.0042, -.055)]
        dr = join(dr); o.append((dr if not H else dr.mv(-.176, 0, 0).rot('z', 24).mv(.176, 0, 0)).mv(0, y, .930)); o.append(bx(st, .325, .003, .205, 0, 'stpaint').tint((.03, .028, .026)).mv(0, y + .0005, .930)) if H else None
        add(mark(st, 'A:post', w=.20, c=wh).mv(0, y - .0008, 1.268)); add(mark(st, 'A:post', w=.17, c=wh).rot('z', 90).mv(W / 2 + .0015, .02, 1.12)); add(mark(st, 'A:post', w=.17, c=wh).rot('z', -90).mv(-W / 2 - .0015, .02, 1.12))
    o += [bx(st, .090, .090, z0 - .008, .008, 'stpaint').tint(bk).mv(0, 0, z0 / 2 + .002), bx(st, .24, .20, .012, .002, 'stpaint').tint(bk).mv(0, 0, z0 - .007), bx(st, .22, .22, .014, .003, 'stpaint').tint(bk).mv(0, 0, .034), bx(st, .36, .36, .06, .015, 'citycrete').tint((.62, .60, .55)).mv(0, 0, -.004)]
    if not L2: o += [orient(prism(A3([(.045, 0), (.105, 0), (.045, -.11)]), .008, 0, 'stpaint')).tint(bk).mv(0, 0, z0 - .013).rot('z', a) for a in (0, 180)] + [bolt(st, .009, .010).mv(x, y_, .041) for x in (-.085, .085) for y_ in (-.085, .085)]
    p = weather(st, join([a for a in o if a is not None]), [(-.3, .3, zl - .03, .25, .25), (-.3, .3, z0, .2, .2)], .06, 100, .9); t = np.clip((p.v[:, 2] - 1.25) / .12, 0, 1)[:, None] * verts_of_(p, ('stpaint',))[:, None] * (.35 if not H else .2); p = p.cp(c=p.c * (1 - t) + lin('#e0623c' if not H else '#7d5a44') * t); p = corrode(p, 6, .05 if not H else .72, ('stpaint',), f=11)
    return weld((p if not H else p.rot('x', 3).rot('y', -5).mv(0, 0, .010)) + tuft(st, .24, 34, .26, 29) + ivy(st, [(.14, .04, 0), (.06, -.05, .4), (.12, -.05, .78), (.22, .02, 1.0), (.16, .02, 1.36), (-.05, .02, 1.40)], 28, .006, 80, .08, .02))
def hood(st, w, d, dz):
    """folded ledge: sheet that comes out of the wall and drops at its edge, closed below; back edge at y = 0"""
    s = A3([(0, .010), (-d, .010 - dz), (-d, -.006 - dz), (-d + .006, -.006 - dz), (0, -.006)]); P = np.stack([np.stack([np.full(5, x), s[:, 0], s[:, 1]], 1) for x in (-w / 2, w / 2)]); return orient(grid(np.concatenate([P, P[:, :1]], 1), 'stpaint', wv=True) + ngon(P[0], 'stpaint') + ngon(P[1], 'stpaint', True))
@asset('PostBoxPillar', 'Street', 'ตู้ไปรษณีย์ทรงเสา')
def postpillar(st):
    """What the photographs show (three of the six letter boxes on Commons, the free-standing type)
    1 square red pillar #d3201a, 36 cm wide and 1.05 m high, on a black block of concrete with cut corners and lifting holes
    2 low pyramid roof that stands out all round, with a small folded rim
    3 on the front a slanted hood over the slot, a second ledge, below it a long narrow door with lock
    4 white painted curves: on each side one that starts high at the outer edge and falls steeply to the foot of the front corner
    5 post code on the left side, time of collection at the foot. The emblem of the post is left out."""
    H = st.k == 'H'; o = []; add = o.append; rd_ = lin('#d3201a') if not H else lin('#6f3026'); wh = lin('#f1f0ea') if not H else lin('#8d887a'); w = .18; z0, z1 = .33, 1.40; L2 = st.lod == 2; bk = lin('#2b2c2d') if not H else lin('#3f3e38')
    a = np.radians(45 * np.arange(8) + 22.5); oc = lambda R, c: np.array([(R - c, -R), (R, -R + c), (R, R - c), (R - c, R), (-R + c, R), (-R, R - c), (-R, -R + c), (-R + c, -R)]); P = np.stack([np.c_[oc(R, c), np.full(8, z)] for R, c, z in ((.27, .055, -.02), (.27, .055, .22), (.255, .050, .30), (.225, .045, z0 - .008))], 1); g_ = grid(np.concatenate([P, P[:1]], 0), 'citycrete'); add(agree(g_, g_.v * [1, 1, 0]).tint(bk * 1.6)); add(orient(ngon(P[:, -1], 'citycrete')).tint(bk * 1.6)); add(agree(ngon(P[:, 0], 'citycrete'), (0, 0, -1)).tint(bk))
    if not L2: o += [cyl(.022, .022, .004, 12, 0, 'stpaint').tint((.01, .01, .01)).rot('x', 90).mv(x, -.2695, .14).rot('z', r) for r in (0, 90, 180, 270) for x in (-.11, .11)]
    add(bx(st, 2 * w + .05, 2 * w + .05, .012, .003, 'stpaint').tint(rd_ * .9).mv(0, 0, z0)); add(bx(st, 2 * w, 2 * w, z1 - z0, .010, 'stpaint').tint(rd_).mv(0, 0, (z0 + z1) / 2)); e = w + .042
    add(bx(st, 2 * e, 2 * e, .028, .005, 'stpaint').tint(rd_ * 1.04).mv(0, 0, z1 + .012)); c4 = A3([(-e, -e), (e, -e), (e, e), (-e, e)]) * .985; Q = np.stack([np.c_[c4 * k, np.full(4, z)] for k, z in ((1, z1 + .026), (.5, z1 + .092), (.03, z1 + .150))], 1); r_ = join([agree(grid(np.stack([Q[i], Q[(i + 1) % 4]]), 'stpaint'), np.broadcast_to((*(c4[i] + c4[(i + 1) % 4]), .3), (2, 3, 3))) for i in range(4)]) + orient(ngon(Q[:, -1], 'stpaint')); add(r_.tint(rd_ * 1.08))
    # white curves: from the outer edges down to the front corner, where both run into one rounded tip round the edge
    kf = A3([(0, 0), (.20, .055), (.38, .160), (.55, .285), (.70, .430), (.82, .600), (.905, .780), (.95, .920), (.965, 1.)]); cv = catmull(np.c_[kf[:, 0] * 2 * w - w + .002, 0 * kf[:, 0], .985 - .575 * kf[:, 1]], T3(st, (4, 2, 1)))[:, [0, 2]]; t = np.linspace(0, 1, len(cv)); ln = ribbon(cv, np.interp(t, [0, .8, .94, 1], [.019, .021, .025, .010])).tint(wh); ln = ln.cp(v=np.c_[np.clip(ln.v[:, 0], -w + .009, w - .0095), ln.v[:, 1:]])
    for r, s in ((0, -1), (90, 1), (180, -1), (270, 1)): add(ln.sc(s, 1, 1).mv(0, -w - (.0036 if r == 0 else .0012), 0).rot('z', r))
    if not L2:
        b = np.radians(np.linspace(178, 272, 7)); zz = [.492, .470, .440, .420, .408, .400]; hw = [.05, .60, 1., 1., .85, .30]; P = np.stack([np.stack([-w + .010 + .0126 * cos(225 * pi / 180 + (b - 225 * pi / 180) * k), -w + .010 + .0126 * sin(225 * pi / 180 + (b - 225 * pi / 180) * k), np.full(7, z)], 1) for z, k in zip(zz, hw)]); c_ = agree(grid(P, 'stpaint'), np.broadcast_to((-1., -1., 0), P.shape)).tint(wh); o += [c_, c_.rot('z', 180)]
    if not L2:
        y = -w - .001; o += [hood(st, .150, .048, .030).tint(rd_ * 1.05).mv(.045, y, 1.275), bx(st, .135, .004, .030, 0, 'stpaint').tint((.012, .012, .012)).mv(.045, y - .001, 1.248), hood(st, .235, .022, .006).tint(rd_ * 1.02).mv(.045, y, 1.185)]
        d = join([bx(st, .225, .0036, .745, .001, 'stpaint').tint(rd_ * 1.03), cyl(.010, .010, .008, 14, 0, 'ststeel').rot('x', 90).mv(-.090, -.003, .140)] + [cyl(.006, .006, .05, 8, 0, 'stpaint').tint(rd_ * .9).mv(.116, -.001, z) for z in (-.28, .23)] + [mark(st, 'A:post', w=.150, c=wh).mv(.0, -.0045, .270), mark(st, 'A:pick', w=.150, c=wh).mv(.015, -.0045, -.255), mark(st, 'A:pick2', w=.080, c=wh).mv(.015, -.0045, -.295)]); add((d if not H else d.mv(-.113, 0, 0).rot('z', 16).mv(.113, 0, 0)).mv(.045, y, .785)); add(bx(st, .205, .003, .72, 0, 'stpaint').tint((.03, .028, .026)).mv(.045, y + .0008, .785)) if H else None
        o += [join([mark(st, 'A:zip', w=.17, c=wh).mv(-.045, 0, .0), mark(st, 'A:zip2', h=.034, c=wh).mv(-.045, 0, -.048)]).rot('z', a_).mv(sx * (w + .0015), 0, 1.27) for a_, sx in ((-90, -1), (90, 1))] + [bolt(st, .008, .008).mv(x, y_, z0 + .006) for x in (-.192, .192) for y_ in (-.192, .192)]
    p = weather(st, join([a for a in o if a is not None]), [(-.3, .3, z1, .35, .22)], z0 + .03, 101, .8); p = corrode(p, 8, .02 if not H else .70, ('stpaint',), f=9)
    return weld((p if not H else p.rot('x', -3).mv(0, 0, .010)) + tuft(st, .36, 46, .28, 30) + ivy(st, [(.30, .10, 0), (.20, .16, .4), (.205, .05, .8), (.205, .12, 1.2), (.15, .05, 1.52), (-.05, -.08, 1.55)], 29, .006, 80, .08, .02))
