"""stupas (chedi). Built from stacked redented, octagonal and round mouldings, the way the masons did it"""
import numpy as np, math
from .geo import *
from . import kit as K, sdf as D
from .kit import LOD
from .assets import asset
def lotus(r, z, h, d):
    """lotus base profile: flange, falling petal, waist with a bead, rising petal, flange. r = waist radius, d = how far the flange stands out"""
    return [(r + d * a, z + h * b) for a, b in ((1, 0), (1, .12), (.90, .15), (.80, .20), (.42, .29), (.10, .34), (0, .37), (0, .455), (.13, .465), (.13, .535), (0, .545), (0, .63), (.10, .66), (.42, .71), (.80, .80), (.90, .85), (1, .88), (1, 1))]
def erode(p, amp, f=.5, seed=0, z0=None):
    """wear along the surface normal: big soft losses plus small chips. Works on shared-vertex sheets such as a loft with seg"""
    if amp <= 0: return p
    n = normals(p); a = vnoise(p.v, f, seed, 3); b = vnoise(p.v, f * 5, seed + 3, 2); d = -np.clip(a - .05, 0, 1) * amp * 1.6 + b * amp * .16
    if z0 is not None: d = d * sstep(z0 - .5, z0 + 2., p.v[:, 2])
    return p.cp(v=p.v + n * d[:, None])
def sub(pr, seg):
    """extra rows on long straight parts of a profile, so that wear and tint have points to work on"""
    o = [pr[0]]
    for a, b in zip(pr[:-1], pr[1:]): n = max(1, int(math.hypot(b[0] - a[0], b[1] - a[1]) / (seg * 1.5))); o += [(a[0] + (b[0] - a[0]) * i / n, a[1] + (b[1] - a[1]) * i / n) for i in range(1, n + 1)]
    return o
def petals(st, r, z, n, h, w=None, m='gilt', tilt=18, down=False):
    """ring of flat lotus petals round a drum"""
    n = st.n(n, 8); w = w or 2 * np.pi * r / n * .98; lf = K.leaf(h, w, .04 * max(1, h), m, 0, .7).rot('x', tilt)
    if down: lf = lf.rot('x', 180).rot('z', 180)
    a = np.arange(n) * 360. / n; return arr(lf, rots('z', a), np.c_[np.sin(np.radians(a)) * r, -np.cos(np.radians(a)) * r, np.full(n, z)])
def elephant(st, H=1.7, m='stone', tusk='limewash', seed=0, vox=.022):
    """front half of a stucco elephant stepping out of a wall at y=0, looking to -y, about H tall"""
    g = np.random.default_rng(seed); s = 1.08 if st.k == 'S' else 1.; key = (st.k, st.lod, m, tusk)
    if key in _E: return _E[key].sc(H)
    B = [(D.ell((0, .02, .60), (.27 * s, .42, .30)), .06), (D.ell((0, -.30, .56), (.24 * s, .20, .25)), .06), (D.ell((0, -.52, .80), (.175 * s, .175, .19)), .07), (D.ell((0, -.50, .93), (.12, .12, .08)), .04), (D.chain([(0, -.62, .76), (0, -.735, .60), (0, -.745, .38), (0, -.70, .18), (0, -.745, .075), (0, -.82, .07)], [.115 * s, .092 * s, .074, .058, .048, .036]), .04)]
    X = [(D.chain([(.155, -.30, .46), (.165, -.33, .24), (.165, -.35, .05)], [.115, .098, .105]), .05), (D.chain([(.165, -.35, .06), (.165, -.375, .02)], [.112, .115]), .02), (D.chain([(.07, -.62, .70), (.10, -.70, .60)], [.050, .040]), .03), (D.ell((.115, -.625, .845), (.045, .035, .025)), .02)]
    ea = D.chain([(.17, -.44, .92), (.29, -.36, .84), (.315, -.33, .66), (.24, -.38, .50)], [.075, .13, .115, .05], (nz(np.array([.42, -.90, .05])), 4.2))
    f, h = D.U(B, .05), D.U(X, .04)
    def fn(p): q = np.stack([np.abs(p[:, 0]), p[:, 1], p[:, 2]], 1); d = D.smin(f(p), h(q), .04); return np.maximum(D.smin(d, ea(q), .03), p[:, 1] - .10)
    v = vox * (1, 1.8, 3.)[st.lod]; o = [D.mesh(fn, (-.50, -.90, -.02), (.50, .12, 1.06), v, m, .35)]
    for q in (-1, 1):
        o.append(horn(np.array([(q * .095, -.67, .63), (q * .125, -.80, .56), (q * .115, -.90, .60)]), np.array([.026, .022, .003]), tusk)); o.append(lathe([(.017, 0), (.012, .008), (.0008, .011)], 8, 'steel', cap=False).tint((.15, .13, .12)).rot('x', 90).rot('z', q * 48).mv(q * .128, -.645, .815))
    # harness: head ornament and collar as flat bands
    if st.lod == 0:
        o.append(K.leaf(.15, .15, .03, 'gilt' if st.k != 'H' else m, 0, .5).rot('x', -28).mv(0, -.685, .85)); a = np.linspace(-2.3, 2.3, 21); o.append(sweep(np.c_[np.sin(a) * .262 * s, np.full(21, -.355) - .05 * np.cos(a), .57 + np.cos(a + np.pi) * .27], rect(.05, .022, .006), 'gilt' if st.k != 'H' else m, up=(0, -1, .2)))
    p = join(o).mv(0, .0, 0); _E[key] = p; return p.sc(H)
_E = {}
from .kit import horn
def niche(st, w, h, d=.5, m='limewash', edge='gilt', col='stone', offer=True, crown=1.):
    """image niche left empty: arch between two pilasters, crown of flame leaves, offering of flowers. Opening on the front plane y=0; stands on z=0"""
    o = []; t = np.linspace(0, 1, 15 if not st.lod else 7); ar = np.r_[[[w / 2, 0], [w / 2, h * .62]], np.c_[w / 2 * np.cos(t * np.pi / 2) ** .8, h * .62 + h * .38 * np.sin(t * np.pi / 2) ** 1.15][1:]]; ar = np.r_[ar, (ar * [-1, 1])[::-1][1:]]; n = len(ar)
    P = np.stack([np.c_[ar[:, 0], np.full(n, y), ar[:, 1]] for y in (-.02, d)]); g = grid(P, col); c = g.v[g.f].mean(1); nn = np.cross(g.v[g.f[:, 2]] - g.v[g.f[:, 0]], g.v[g.f[:, 3]] - g.v[g.f[:, 1]]); g = g if (nn * (np.array([0, d / 2, h * .4]) - c)).sum() > 0 else g.flip(); o += [g.tint((.72, .70, .68)), orientto(ngon(P[1], col), (0, -1, 0)).tint((.45, .43, .41)), box(w, d, .02, 0, col).tint((.6, .58, .55)).mv(0, d / 2, .01)]
    for s in (-1, 1): o.append(K.pillar(st, w * .20, h * .66, m, edge).mv(s * (w / 2 + w * .11), -.04, 0)); o.append(K.pillar(st, w * .13, h * .56, m, edge).mv(s * (w / 2 + w * .30), .02, 0))
    o.append(sweep(np.c_[ar[1:-1, 0] * 1.10, np.full(n - 2, -.06), ar[1:-1, 1] + .03], rect(w * .10, .12, .015), edge, up=(0, -1, 0))); o.append(box(w * 1.85, .30, h * .05, .015 * st.bev, m).mv(0, -.02, h * .025 - .0)); k = st.n(17, 7); i = np.linspace(1, n - 2, k).astype(int); T = nz(np.gradient(ar, axis=0))
    for q in i: a = math.degrees(math.atan2(ar[q, 0], ar[q, 1] - h * .45)); L = h * (.16 + .16 * math.exp(-(a / 28) ** 2)) * st.orn * crown; o.append(K.leaf(L, L * .55, .05, edge, 0).rot('y', a * .75).mv(ar[q, 0] * 1.14, -.05, ar[q, 1] + .05))
    if offer and st.lod < 2: o += [box(w * .5, d * .5, .10, .015, edge).mv(0, d * .5, .06), flowers(st, w * .16, 5).mv(0, d * .45, .11)]
    return join(o)
def orientto(p, d): return p if (normals(p) @ np.array(d, float)).sum() > 0 else p.flip()
def flowers(st, r=.12, seed=0, n=14):
    """offering: a bowl with a cone of lotus buds and marigolds"""
    g = np.random.default_rng(seed); dead = st.k == 'H'; o = [lathe([(r * .45, 0), (r * .5, r * .1), (r * .3, r * .3), (r * .9, r * .95), (r, r * 1.05), (r * .9, r)], 14, 'gilt', cap=False)]; b = lathe([(.0, 0), (.30, .12), (.42, .42), (.25, .80), (.0, 1.)], 8, 'cloth', cap=False)
    for i in range(st.n(n, 5)): a = i * 2.4; q = r * .8 * math.sqrt((i + .5) / n); c = [(1, .55, .10), (1, .75, .15), (.98, .86, .90), (.95, .45, .60)][i % 4]; c = np.array(c) * (.35 if dead else 1); o.append(b.sc(r * .42, r * .42, r * .55).rot('x', q / r * 40 * (1 if not dead else 1.8)).rot('z', math.degrees(a) + 90).tint(c * (1 + g.normal() * .08)).mv(math.cos(a) * q, math.sin(a) * q, r * (1.55 - q / r * .7)))
    return join(o)
def around(p, n=4, off=0): return join([p.rot('z', off + i * 360 / n) for i in range(n)])
def spire(st, r, z, h, m='gilt', nr=9, crown=True, tip=None):
    """bell throat, rings, lotus bud and metal parasol above a bell whose top radius is r"""
    N = st.n(40, 12); o = [loft([(r * 1.12, z), (r * 1.12, z + r * .30), (r * 1.0, z + r * .34), (r * 1.0, z + r * .62), (r * 1.14, z + r * .66), (r * 1.14, z + r * .86), (r * .72, z + r * .90)], 'square', b=.05, m=m, r=.01), lathe(K.rings(r * .92, r * .26, h * .55, z + r * .86, nr if st.lod < 2 else 4), N, m)]; z1 = z + r * .86 + h * .55
    o.append(lathe([(r * .24, z1), (r * .34, z1 + h * .03), (r * .30, z1 + h * .06), (r * .22, z1 + h * .16), (r * .10, z1 + h * .27), (r * .06, z1 + h * .30)], N, m, r=.01))
    if crown: o.append(K.chattra(st, max(.18, r * .62), 5 if st.lod < 2 else 3, tip or 'gilt').mv(0, 0, z1 + h * .27))
    return join(o)
def weather(p, st, seed=0, amt=1., green=1., f=.16):
    """large uneven ageing in the vertex tint: breaks up the repeat of the texture on big walls"""
    a = vnoise(p.v, f, seed, 3); b = vnoise(p.v * [1, 1, .22], f * 5, seed + 1, 2); n = normals(p); up = np.clip(n[:, 2], 0, 1); k = amt * st.pick(1, 1.35, .45); v = 1 + (.30 * a + .16 * b) * k - .10 * up * k; w = np.clip((vnoise(p.v, f * 2.4, seed + 2, 3) - .18 + .35 * up) * 1.6, 0, 1) * .55 * k * green; c = v[:, None] * (1 - w[:, None] * (1 - np.array(st.pick((.62, .74, .50), (.50, .58, .44), (.8, 1.05, 1.0))))) ; warm = np.clip(vnoise(p.v, f * 1.7, seed + 4, 2), -.5, .5)[:, None] * np.array([.10, 0, -.14]) * k; return p.tint(np.clip(c + warm, .22, 1.45))
def lose(st, seed=0):
    """how much a stupa is worn"""
    return st.pick(.0, .10, .0)
# ------------------------------------------------------------------ Wat Phra Singh
@asset('WatPhraSingh_Chedi', 'Old City', 'พระธาตุหลวง วัดพระสิงห์')
def phrasingh(st):
    e = lose(st); w, gd = 'limewash', 'giltplate'; o = [loft(lotus(5.6, 0, 1.5, .55), 'square', b=.05 * st.bev, m=w, r=.02), loft([(5.45, 1.5), (5.45, 4.0), (5.62, 4.06), (5.62, 4.24), (5.8, 4.30), (5.8, 4.52)], 'square', b=.05 * st.bev, m=w, r=.02, seg=None)]
    el = elephant(st, 2.15, st.pick('limewash', 'stone', 'limewash'), seed=1); side = [el.mv(x, -5.42, 1.5) for x in (-3.4, 0, 3.4)] + [K.pillar(st, .42, 2.55, w, gd).mv(x, -5.52, 1.5) for x in (-5.1, -1.7, 1.7, 5.1)]; o.append(around(join(side)))
    o += [loft(lotus(4.5, 4.52, 2.2, .50), 'redent', step=.55, n=3, m=w, r=.015), loft(lotus(3.75, 6.72, 1.5, .40), 'redent', step=.46, n=3, m=w if st.k != 'S' else gd, r=.015), loft(lotus(3.25, 8.22, 1.2, .32), 'oct', m=gd, r=.015)]; z = 9.42; N = st.n(56, 14)
    for i, r in enumerate((3.15, 2.85, 2.55)): o.append(lathe([(r - .12, z), (r, z + .06), (r, z + .20), (r - .10, z + .27), (r - .16, z + .33), (r - .16, z + .46)], N, gd, r=.01)); z += .46
    o.append(lathe(fillet(K.bell(2.45, 3.3, z, 14), .05), N, gd)); o.append(petals(st, 2.32, z + .10, 30, .42, m=gd, tilt=10)); o.append(lathe([(2.02, z + 1.55), (2.06, z + 1.6), (2.06, z + 1.78), (2.02, z + 1.83)], N, gd, cap=False)); o.append(spire(st, .95, z + 3.28, 6.2, gd)); p = join(o)
    return p + around(K.parasol(st, 3.4, .55, 'gilt', 2).mv(4.9, -4.9, 4.52), 4)
# ------------------------------------------------------------------ Chedi Luang
def ragged(p, cut, seed):
    """removes everything above the broken line cut(x, y) and pulls the remaining rim down to it, so the ruin has a real torn top"""
    c = cut(p.v[:, 0], p.v[:, 1]) + vnoise(p.v, .55, seed, 3) * 1.5; over = p.v[:, 2] > c; f = p.f; i = np.where(f < 0, f[:, [2]], f); k = ~over[i].all(1); v = p.v.copy(); v[over, 2] = c[over]; return p.cp(v=v, f=f[k], uv=p.uv[k], m=p.m[k])
def rubble(st, n, area_, seed=0, m='brick', s=(.28, .14, .07)):
    """fallen bricks; area_(u1, u2) -> x, y, z"""
    g = np.random.default_rng(seed); n = int(n / (1, 3, 10)[st.lod]); u = g.random((n, 2)); P = np.stack(area_(u[:, 0], u[:, 1]), 1); b = box(*s, .012, m); R = rots('z', g.random(n) * 360) @ rots('x', g.normal(size=n) * 22) @ rots('y', g.normal(size=n) * 16); return arr(b, R, P + [0, 0, s[2] * .35], .7 + g.random((n, 3)) * .6, st.tints(n, .28, .05), g.random((n, 2)) * 3)
@asset('WatChediLuang_GreatChedi', 'Old City', 'พระธาตุเจดีย์หลวง', nbox=48)
def chediluang(st):
    B, L = 'brickwall', 'limewash'; sg = (.8, 2., 5.)[st.lod]; e = st.pick(.22, .55, .06); o = []; body = lambda pr, kind='square', sd=0, amp=e, seg=sg, **k: weather(erode(loft(sub(pr, seg), kind, m=B, r=.03, seg=seg, cap=True, **k), amp, .35, sd), st, sd, 1.1)
    o += [body([(27.6, 0), (27.6, .7), (27.0, .9), (27.0, 3.0), (27.3, 3.2), (27.3, 3.6), (26.4, 3.8)], sd=1), body([(25.0, 3.7), (25.0, 4.4), (24.4, 4.9), (23.6, 5.6), (23.4, 6.2), (23.4, 7.5), (23.9, 7.9), (23.9, 8.5), (23.0, 8.6)], sd=2), body([(20.6, 8.5), (20.6, 9.2), (20.0, 9.5), (20.0, 13.2), (20.5, 13.5), (20.5, 14.1), (19.6, 14.2)], sd=3)]
    z = 14.1
    for i, (r, h, d) in enumerate(((17.4, 1.7, .7), (16.2, 1.5, .6), (15.1, 1.4, .55))): o.append(body(lotus(r, z, h, d), 'redent', 4 + i, step=1.1, n=3, seg=sg * 1.2)); z += h
    R = 11.6; o.append(body([(R + 1.0, z), (R + 1.0, z + .8), (R + .3, z + 1.4), (R, z + 2.), (R, z + 14.6), (R + .4, z + 15.2), (R + 1.1, z + 15.8), (R + 1.1, z + 16.6), (R + .3, z + 16.9)], 'redent', 8, step=1.25, n=4)); zb = z; z += 16.8
    up = [body(lotus(9.4, z, 2.6, .8), 'redent', 9, step=1.0, n=3), body(lotus(7.9, z + 2.6, 2.2, .7), 'oct', 10), body(lotus(6.6, z + 4.8, 1.9, .5), 'oct', 11), erode(loft(K.bell(5.6, 7.0, z + 6.7, 12), 'circle', n=64, m=B, r=0, seg=None), e, .4, 12)]
    k = st.pick(1., .72, 1.18); cut = lambda x, y: z + (1.6 + 8.4 * sstep(-7, 7, -x * .75 + y * .65) + 2.4 * sstep(1, 6, y - x * .2)) * k; o += [ragged(q, cut, 20) for q in up]                                    # earthquake of 1545: the south-west corner is gone
    # the torn core: a height field in brick courses just inside the shell
    nr, na = (46, 18, 9)[st.lod], (150, 60, 24)[st.lod]; r_, a_ = np.meshgrid(np.linspace(0, 1, nr) ** .8 * 9.0, np.linspace(0, 2 * np.pi, na, endpoint=False), indexing='ij'); X, Y = r_ * np.cos(a_), r_ * np.sin(a_); env = np.interp(r_, [0, 3.0, 4.2, 5.2, 5.4, 6.4, 6.5, 7.7, 7.8, 9.0], [13.2, 12.4, 10., 7.6, 6.4, 5.4, 4.6, 3.8, 2.4, 1.2]) + z; Q = np.c_[X.ravel(), Y.ravel(), 0 * X.ravel()]; H_ = cut(X, Y).ravel() + vnoise(Q, .42, 31, 4) * 2.6 - .35; H_ = np.minimum(H_, env.ravel() - .25); H_ = z - .6 + np.floor((H_ - z + .6) / .22) * .22 + vnoise(Q, 2.2, 32, 2) * .10; g_ = grid(np.c_[Q[:, :2], H_].reshape(nr, na, 3), B, wv=True); g_ = orientto(g_, (0, 0, 1)); o.append(boxuv(g_).tint((.86, .84, .82)))
    dm = 'stone' if st.k != 'S' else L; el = elephant(st, 3.1, dm, vox=.036); whole = {(0, -13.6): 1, (0, 13.6): 1}
    for f in range(4):                                                         # four sides: stairs with nagas, elephants, great niche
        s = []; xs = [x for x in np.linspace(-17.0, 17.0, 8)]
        for j, x in enumerate(xs):
            if abs(x) < 3.6: continue
            g = np.random.default_rng(f * 10 + j)
            if st.k == 'H' and g.random() < .30: s.append(rubble(st, 60, lambda a, b, x=x: (x + (a - .5) * 2.4, -20.8 - b * 1.6, np.full(len(a), 8.62 + 0 * a)), f * 10 + j)); continue
            s.append(el.mv(x, -19.9, 8.55))
        s += [loft([(1.0, 8.5), (1.0, 12.6), (1.12, 12.8), (1.12, 13.2)], 'square', b=.05, m=B, r=.02).sc(.55, .4, 1).mv(x + 2.43, -20.05, 0) for x in xs[:-1] if abs(x + 2.43) > 3.3]
        run, h = 15.2, 14.1; s.append(stair(st, 5.4, h, run, L, 58).mv(0, -34.2, 0)); s.append(flank(st, 5.4, h, run, L if f == 0 or st.k == 'S' else B).mv(0, -34.2, 0)); s.append(bignaga(st, 5.4, h, run, 'limewash' if st.k != 'H' else 'stone', full=f in (0, 1, 2, 3)).mv(0, -34.2, 0))
        n = niche(st, 3.6, 8.2, 3.2, L, L if st.k != 'S' else 'gilt', B, crown=1.0); s.append(n.mv(0, -R - .55, zb + 2.1)); s.append(box(8.2, 1.6, 2.1, .06, L).mv(0, -R - 1.0, zb + 1.05)); s.append(loft([(1.0, 0), (1.0, 9.6), (1.15, 9.9), (1.15, 10.5)], 'square', b=.06, m=L, r=.02).sc(.62, .7, 1).mv(-3.55, -R - .15, zb + 2.1)); s.append(loft([(1.0, 0), (1.0, 9.6), (1.15, 9.9), (1.15, 10.5)], 'square', b=.06, m=L, r=.02).sc(.62, .7, 1).mv(3.55, -R - .15, zb + 2.1))
        ped = np.array([(-4.6, 0), (4.6, 0), (4.3, .9), (3.1, 2.2), (1.5, 3.2), (0, 4.6), (-1.5, 3.2), (-3.1, 2.2), (-4.3, .9)]); s.append(prism(ped, 1.1, .08, L).mv(0, -R - .35, zb + 12.6)); s.append(sweep(np.c_[ped[2:9, 0] * 1.03, np.full(7, -R - 1.0), ped[2:9, 1] + zb + 12.7], rect(.35, .4, .06), L if st.k != 'S' else 'gilt', up=(0, -1, 0)))
        for a_ in np.linspace(-60, 60, 9): s.append(K.leaf(1.5 - abs(a_) / 90, .8, .16, L if st.k != 'S' else 'gilt', 0).rot('y', a_ * .8).mv(math.sin(math.radians(a_)) * 4.3, -R - .55, zb + 13.0 + 3.6 * math.cos(math.radians(a_)) - .9))
        o.append(join(s).rot('z', f * 90))
    if st.k != 'S':
        g = np.random.default_rng(5); o.append(rubble(st, st.pick(700, 2600, 0), lambda a, b: (np.where(a < .5, 24.6 + 1.6 * b, (a - .75) * 90), np.where(a < .5, (a - .25) * 90, -(24.6 + 1.6 * b)), np.full(len(a), 3.80)), 6)); o.append(rubble(st, st.pick(300, 1500, 0), lambda a, b: ((a * 2 - 1) * 26 * 1, np.where(b < .5, -1, 1) * (28 + 2.6 * ((b * 2) % 1)), a * 0 + .02), 7))
    return join(o)
def stair(st, w, h, run, m, n):
    """long flight; steps as one stepped strip"""
    n = int(n / (1, 2, 4)[st.lod]); y = np.linspace(0, run, n + 1); z = np.linspace(0, h, n + 1); b = .018 * st.bev; P = []
    for i in range(n): P += [(y[i], z[i]), (y[i], z[i + 1] - b), (y[i] + b, z[i + 1])]
    P = np.array(P + [(run, h)]); g = grid(np.stack([np.c_[np.full(len(P), x), P] for x in np.linspace(-w / 2, w / 2, 5)], 1), m); g = orientto(g, (0, -1, 1)); v = g.v.copy(); v[:, 2] -= .03 * np.exp(-(v[:, 0] / (w * .22)) ** 2) * (v[:, 2] > .02) * st.pick(1, 2, .3); i = np.repeat(np.r_[np.arange(len(P) - 1) % 3, 2], 5); d = np.where(i == 0, .52, np.where(i == 1, .80, 1.0)); wear = 1 - st.pick(.18, .32, .06) * (1 - np.exp(-(v[:, 0] / (w * .36)) ** 4)); return g.cp(v=v, c=(d * wear)[:, None] * np.array([1., .97, .92]))
def flank(st, w, h, run, m, t=1.1):
    """solid banister walls of a stair"""
    return join([prism([(-.8, 0), (run + .4, 0), (run + .4, h + .7), (.6, .95), (-.8, .95)], t, .05 * st.bev, m).rot('z', 90).mv(s * (w / 2 + t / 2 + .02), 0, 0) for s in (-1, 1)])
def bignaga(st, w, h, run, m, full=True):
    """five-headed nagas that lie on the banisters"""
    o = []
    for s in (-1, 1):
        x = s * (w / 2 + .57); P = [(x, run * .92, h * .92 + 1.05), (x, run * .6, h * .6 + 1.08), (x, run * .28, h * .28 + 1.12), (x, .5, 1.42), (x, -.55, 1.36), (x, -1.35, 1.65), (x, -1.55, 2.6)]; o.append(K.naga(st, P, .42, m, 1.75, fan=5, scale=.24, vox=.026 if not st.lod else .016)); o.append(box(1.5, 2.6, .95, .06 * st.bev, m).mv(x, -.95, .47))
    return join(o)
# ------------------------------------------------------------------ Doi Suthep
@asset('DoiSuthep_Chedi', 'Doi Suthep', 'พระธาตุดอยสุเทพ')
def suthep(st):
    """Doi Suthep: redented base, eight-sided rings and bell, all in gilded copper sheet"""
    gd = 'giltplate'; g1 = 'gilt'; o = [loft([(5.6, 0), (5.6, .35), (5.45, .42)], 'square', b=.05, m='limewash', r=.02), loft(lotus(3.9, .42, 1.6, .42), 'redent', step=.52, n=3, m=gd, r=.012), loft(lotus(3.5, 2.02, 1.7, .38), 'redent', step=.47, n=3, m=gd, r=.012), loft(lotus(3.1, 3.72, 1.5, .32), 'redent', step=.42, n=3, m=gd, r=.012)]; z = 5.22
    for r, h in ((2.72, .95), (2.46, .82), (2.2, .72)): o.append(loft(lotus(r, z, h, .24), 'oct', m=gd, r=.01)); z += h
    o += [loft(fillet(K.bell(1.98, 2.6, z, 14), .04), 'oct', b=.05, m=gd, r=0), petals(st, 1.98, z + .04, 24, .30, m=g1, tilt=7), loft([(1.70, z + 1.02), (1.74, z + 1.06), (1.74, z + 1.18), (1.69, z + 1.22)], 'oct', m=g1, r=0, cap=False)]; o.append(spire(st, .78, z + 2.58, 5.4, g1, 11)); g = [K.parasol(st, 4.6, .95, 'gilt', 5).mv(4.95, -4.95, .42)]
    red = st.pick('#7a1f1a', '#5a1512', '#a8342c'); side = [bars(st, 4.3, 1.5, 'paint', red, g1).mv(s * 3.05, -5.3, .42) for s in (-1, 1)] + [offertable(st).mv(0, -6.35, 0)]
    for s in (-1, 1): side.append(K.pillar(st, .26, 1.8, g1).mv(s * .82, -5.3, .42))
    return join(o) + around(join(g + side))
def bars(st, w, h, m, col, tip):
    """temple railing with spear points"""
    n = st.n(int(w / .16), 5); o = [box(w, .07, .07, .012, m).tint(col).mv(0, 0, z) for z in (.16, h * .80)]; x = (np.arange(n) + .5) / n * w - w / 2; o.append(arr(cyl(.016, .016, h, 8, 0, m).tint(col), None, np.c_[x, 0 * x, 0 * x])); o.append(arr(K.leaf(.20 * st.orn, .085, .03, tip, 0, .4), None, np.c_[x, 0 * x, 0 * x + h - .02])); return join(o)
def offertable(st):
    """marble table with candles, incense and lotus"""
    o = [box(1.9, .55, .07, .015 * st.bev, 'limewash').mv(0, 0, .85)] + [box(.10, .42, .82, .02, 'limewash', True).mv(s * .75, 0, 0) for s in (-1, 1)] + [flowers(st, .13, i).mv(x, .05, .885) for i, x in enumerate((-.7, .7))]; o.append(lathe([(.16, 0), (.19, .06), (.17, .16), (.20, .19), (.18, .17), (.02, .15)], st.n(18, 8), 'gilt', cap=False).mv(0, 0, .885)); g = np.random.default_rng(1)
    for i in range(st.n(14, 4)): a, r = g.random() * 6.3, .10 * g.random() ** .5; o.append(beam((math.cos(a) * r, math.sin(a) * r, 1.02), (math.cos(a) * r * 1.5, math.sin(a) * r * 1.5, 1.32), .006, .006, 0, 'cloth').tint((.55, .22, .12)))
    for i, x in enumerate(np.linspace(-.48, .48, 9)):
        if abs(x) < .2: continue
        hh = .05 + .10 * g.random(); o.append(cyl(.012, .011, hh, 8, .002, 'cloth').tint((1., .72, .22)).mv(x, .12, .885))
        if st.k != 'H' or i == 0: o.append(lathe([(.001, 0), (.008, .012), (.004, .028), (.0005, .04)], 7, 'glow', cap=False).mv(x, .12, .885 + hh))
    return join(o)
# ------------------------------------------------------------------ others
@asset('WatLokMoli_Chedi', 'Old City', 'เจดีย์วัดโลกโมฬี')
def lokmoli(st):
    B, L = 'brickwall', 'stone'; sg = (.4, 1.2, 3.)[st.lod]; e = st.pick(.08, .26, .02); b = lambda pr, kind='redent', sd=0, m=B, **k: weather(erode(loft(sub(pr, sg), kind, m=m, r=.02, seg=sg, **k), e, .5, sd), st, sd, 1., f=.35); o = [b([(8.0, 0), (8.0, .5), (7.7, .7), (7.7, 1.6), (7.9, 1.75), (7.9, 2.1)], 'square', 1), b(lotus(6.4, 2.1, 2.6, .8), 'redent', 2, step=.55, n=3), b(lotus(5.5, 4.7, 2.2, .6), 'redent', 3, step=.5, n=3), b(lotus(4.8, 6.9, 1.6, .45), 'redent', 4, step=.45, n=3)]; R = 3.7; z = 8.5
    o.append(b([(R + .35, z), (R + .35, z + .4), (R, z + .8), (R, z + 6.8), (R + .2, z + 7.1), (R + .55, z + 7.5), (R + .55, z + 8.)], 'redent', 5, step=.42, n=4)); n = niche(st, 1.35, 3.6, .9, L, L if st.k != 'S' else 'gilt', B); o.append(around(join([n.mv(0, -R - .22, z + 1.0)] + [figurepanel(st, .62, 2.6).mv(s * 2.15, -R + .47, z + 1.6) for s in (-1, 1)]))); z += 8.
    for i, (r, h) in enumerate(((3.3, 1.5), (2.8, 1.2), (2.35, 1.))): o.append(b(lotus(r, z, h, .32), 'poly12', 6 + i)); z += h
    o.append(erode(lathe(fillet(K.bell(2.1, 2.7, z, 12), .04), st.n(48, 12), B if st.k != 'S' else 'gilt'), e * .6, .6, 9)); o.append(spire(st, .86, z + 2.66, 5.0, B if st.k == 'H' else ('stone' if st.k == 'N' else 'gilt'), 8)); a = np.linspace(0, 2 * np.pi, 49)[:-1]; rr = 7.98 + .0; p = join(o)
    # orange cloth round the plinth
    c = np.array([[-8.02, -8.02], [8.02, -8.02], [8.02, 8.02], [-8.02, 8.02]]); 
    if st.k != 'H': q = np.concatenate([np.linspace(c[i], c[(i + 1) % 4], 26)[:-1] for i in range(4)]); q = q * 1.004; t = np.arange(len(q)); P = np.stack([np.c_[q * (1 + .004 * np.sin(t * 1.7 + k)[:, None]), np.full(len(q), zz) - .10 * np.abs(np.sin(t * np.pi / 5))] for k, zz in enumerate((2.02, 1.75, 1.45))], 1); g = grid(P, 'cloth', wu=True).tint((1., .50, .10)); nn = normals(g); p = p + g + g.flip().mv(0, 0, 0).sc(.9995, .9995, 1)
    return p
def figurepanel(st, w, h):
    """framed stucco panel with a lotus scroll, where the old stupa has a standing deva"""
    m = 'stone' if st.k != 'S' else 'limewash'; o = [box(w, .10, h, .02 * st.bev, m).mv(0, 0, h / 2)]
    for i in range(3): r = w * .30; z = h * (.22 + .28 * i); o.append(lathe([(r * .35, 0), (r * .3, .04), (.001, .07)], 10, m, cap=False).rot('x', 90).mv(0, -.05, z)); o += [K.leaf(r, r * .7, .05, m, 0, .4).mv(0, 0, r * .25).rot('y', a).mv(0, -.05, z) for a in range(0, 360, 60 if not st.lod else 120)]
    return join(o)
@asset('WatSuanDok_GreatChedi', 'Suan Dok', 'พระธาตุเจดีย์ใหญ่ วัดสวนดอก')
def suandok(st):
    w, gd = 'limewash', 'giltplate'; N = st.n(80, 16); o = [loft(lotus(11., 0, 2.6, .7), 'square', b=.06 * st.bev, m=w, r=.03), loft(lotus(9.3, 2.6, 2.2, .6), 'square', b=.06 * st.bev, m=w, r=.03)]; z = 4.8
    for r, h in ((8.2, 1.5), (7.5, 1.3), (6.9, 1.2)): o.append(loft(lotus(r, z, h, .42), 'oct', m=gd, r=.02)); z += h
    for r in (6.6, 6.05, 5.5): o.append(lathe([(r - .2, z), (r, z + .12), (r, z + .42), (r - .2, z + .56), (r - .30, z + .66), (r - .30, z + .9)], N, gd, r=.02)); z += .9
    o += [lathe(fillet(K.bell(5.2, 7.4, z, 16), .06), N, gd), petals(st, 5.0, z + .15, 40, .8, m=gd, tilt=9), spire(st, 2.0, z + 7.35, 13.5, gd, 12)]
    sd = [stair(st, 2.6, 4.75, 7.0, w, 28).mv(0, -17.4, 0), flank(st, 2.6, 4.75, 7.0, w, .55).mv(0, -17.4, 0)]
    for s in (-1, 1): x = s * 1.6; sd.append(K.naga(st, [(x, 6.6 - 17.4, 5.35), (x, 4. - 17.4, 3.5), (x, 1. - 17.4, 1.55), (x, -.2 - 17.4, 1.12), (x, -.8 - 17.4, 1.4), (x, -.9 - 17.4, 2.1)], .22, w if st.k != 'H' else 'stone', 1.05))
    o.append(around(join(sd))); c = smallchedi(st, 1, 4.4); o.append(around(c.mv(9.9, -9.9, 2.6))); return join(o)
def smallchedi(st, seed=0, h=5., m='limewash', tip='gilt', kind='square'):
    """family stupa: plinth, redented drum with a niche, bell, ringed spire"""
    k = h / 6.; e = st.pick(.01, .10, 0); g = np.random.default_rng(seed); a = 1 + .12 * g.normal(); N = st.n(28, 9); o = [loft(lotus(1.05, 0, .8, .22), 'square', b=.03 * st.bev, m=m, r=.012, seg=(.3, .8, None)[st.lod] if e > .05 else None), loft([(.86, .8), (.86, .95), (.78, 1.), (.78, 1.0 + .95 * a), (.90, 1.1 + .95 * a), (.90, 1.2 + .95 * a)], 'redent', step=.09, n=3, m=m, r=.01, seg=(.3, .8, None)[st.lod] if e > .05 else None)]; z = 1.2 + .95 * a; z0 = 1.02
    o.append(around(niche(st, .52, .86 * a, .12, m, m if st.k == 'N' else tip, m, offer=False, crown=.8).mv(0, -.79, z0))) if seed % 2 == 0 else None; o += [loft(lotus(.72, z, .42, .12), 'oct', m=m, r=.008)]; z += .42; o += [lathe(fillet(K.bell(.62, .95, z, 10), .02), N, m), spire(st, .24, z + .94, 2.2, m, 7, tip=tip)]; p = join(o); p = erode(p, e, 1.4, seed) if e > .05 and st.lod == 0 else p
    if st.k == 'H': p = p.map(lambda v: (v @ rotm('y', g.normal() * 3.).T))
    p = p.sc(k); return p.mv(0, 0, -min(0, p.v[:, 2].min()))
for i, (nm, sd, hh) in enumerate((('A', 0, 5.6), ('B', 3, 4.6), ('C', 6, 7.2), ('D', 9, 3.8))): asset(f'WatSuanDok_WhiteChedi_{nm}', 'Suan Dok', 'กู่อัฐิเจ้านายฝ่ายเหนือ')(lambda st, sd=sd, hh=hh: smallchedi(st, sd, hh))
