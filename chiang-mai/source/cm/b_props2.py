"""market props after photographs of the Sunday Walking Street (Tha Phae, Wua Lai) and Warorot: folding tents, big plain umbrellas, folding tables with a cloth, wire grids, warm bulbs. Normal and horror; the stylish set keeps s_fest.py / s_yard.py"""
import numpy as np, math
from .geo import *
from . import kit as K, a_props as A_
from .assets import asset as _asset
from .t_propsr import CARD
from .a_props import (A3, RG, sin, cos, pi, bx, rest, agree, gnorm, wire, rod, ringt, turn, ball, slab, blade, tuft, fin, bamboo, lash, soft, fruit, pile, dish, bowl, strands, herb, garment, saiua)
from .b_props import (sw, hc, bloom, ringp, folded, fl_uv, turned, outward, saumb, khom, starlamp, saimu, streamer, oldgold)
def asset(name, group, thai, **k):
    """stalls of the horror set: the rust sheet of bare steel wraps thin tubes in orange and black rings; their frames take the painted metal with brown rust instead"""
    def d(f):
        def g(st):
            p = f(st)
            if st.k != 'H' or not name.startswith('Stall'): return p
            q = p.m == mid('steel'); m = p.m.copy(); m[q] = mid('metal'); u = np.zeros(len(p.v), bool); u[p.f[q][p.f[q] >= 0]] = True; c = p.c.copy(); c[u] = np.minimum(c[u], 1.) * [.27, .235, .20] * (1 + .30 * vnoise(p.v[u], 3.1, 5, 3)[:, None]); return p.cp(m=m, c=c)
        g.__name__, g.__doc__ = f.__name__, f.__doc__; _asset(name, group, thai, **k)(g); return f
    return d
M_ = 'Market'
# ------------------------------------------------------------------ stall kit
def sheet2(P, m, c=(1, 1, 1), up=(0, 0, 1.), t=.0025, uv=None, under=1.):
    """thin cloth seen from both sides (for materials that the engine draws from one side only)"""
    P = A3(P, float); N = gnorm(P); q = agree(onecut(grid(P, m, uv)), np.broadcast_to(A3(up, float), P.shape)); r = agree(onecut(grid(P - np.sign((N * A3(up)).sum(-1, keepdims=True) + 1e-9) * N * t, m, uv)), np.broadcast_to(-A3(up, float), P.shape)); return q.tint(c) + r.tint(np.asarray(c) * under)
def onecut(p):
    """all quads cut along the same diagonal: top and underside of a creased sheet then run parallel and the underside cannot show through as dark squares"""
    k = p.f[:, 3] >= 0; f, u = p.f, p.uv; g = np.concatenate([np.c_[f[:, :3], np.full(len(f), -1)], np.c_[f[k][:, [0, 2, 3]], np.full(k.sum(), -1)]]); return p.cp(f=g, uv=np.concatenate([u[:, [0, 1, 2, 2]], u[k][:, [0, 2, 3, 3]]]), m=np.concatenate([p.m, p.m[k]]))
def card(name, w, m='propcard', glass=False, back=True):
    """printed card or banner facing -y, centred on its lower edge"""
    u0, v0, a, b = CARD[name]; h = w * (b * 1024) / (a * 2048); V = lambda t: 1 - (v0 + t * b) * .5; p = Part(A3([(-w / 2, 0, 0), (w / 2, 0, 0), (w / 2, 0, h), (-w / 2, 0, h)], float), A3([[0, 1, 2, 3]]), A3([[(u0, V(1)), (u0 + a, V(1)), (u0 + a, V(0)), (u0, V(0))]], float), np.full(1, mid(m)), np.ones((4, 3))); return p + ((p.rot('z', 180).mv(0, .0016, 0) if w > .30 else p.flip().mv(0, .0016, 0).mat('plastic').tint((.66, .56, .42))) if back else Part())      # boards are printed on both faces, small cards show brown board behind
def ch(name, w): u0, v0, a, b = CARD[name]; return w * (b * 1024) / (a * 2048)
def pricecard(st, name, w=.13, h=.11, seed=0):
    """hand-written card in a split bamboo stick; foot at the origin"""
    g = RG(seed + 5); c = card(name, w).tint(st.pick((1, 1, 1), (.62, .56, .46), (1, 1, 1))); return (c.mv(0, -.003, h) + rod(st, (0, .001, -.03), (0, .001, h + ch(name, w) * .7), .0022, 'drybamboo', 5)).rot('x', -8 + g.normal() * 4).rot('z', g.normal() * 9).rot('y', g.normal() * st.pick(2.5, 14, 0))
def bleach(st, z0, z1, cc, seed=0, val=.2):
    """tint of a sun-bleached top: paler towards the ridge, road dust along the lower edge"""
    m = A3(cc).mean(); pale = A3(cc) * .55 + (m * .55 + .40) * .45
    def f(v):
        t = np.clip((v[:, 2] - z0) / (z1 - z0), 0, 1)[:, None]; n = vnoise(v * [2.2, 2.2, 1.2], 1, seed + 31, 2)[:, None]; b = np.clip(st.pick(.62, .25, 0) * t ** 1.4 + .10 * n * t, 0, 1); lo = np.clip(1 - (v[:, 2:] - (z0 - val)) / (val * .75), 0, 1) ** 1.5 + .35 * np.exp(-np.abs(v[:, 2:] - z0) / .035); d = np.clip(lo * (st.pick(.34, .6, 0) + .20 * n), 0, .8); return (A3(cc) * (1 - b) + pale * b) * (1 - d) + A3([.42, .36, .29]) * (.6 * m + .35) * d
    return f
def tinted(p, f): return p.cp(c=p.c * f(p.v))
def signboard(st, name, w, x, y, z, tilt=0):
    """printed vinyl on a thin tube frame, hung a hand's breadth in front of the valance on two cords"""
    h = ch(name, w); k = st.pick((.96, .96, .96), (.5, .44, .38), (1, 1, 1)); o = [card(name, w).tint(k)]
    if st.lod < 2: o += [wire([(-w / 2, .006, 0), (w / 2, .006, 0), (w / 2, .006, h), (-w / 2, .006, h)], .0050, 5 if not st.lod else 3, 'zinc', closed=True)] + [wire([(s * (w / 2 - .06), .006, h), (s * (w / 2 - .07), .105, h + .075)], .0016, 3, 'cottoncloth', cap=False).tint((.75, .72, .66)) for s in (-1, 1)]
    p = join(o); return (p.mv(0, 0, -h).rot('y', tilt).mv(0, 0, h) if tilt else p).mv(x, y, z)
def tent(st, W=2.4, D_=2.0, c='#2f5f96', ze=2.05, zp=2.72, val=.20, seed=0, wall=False, lost=0):
    """folding tent: thin steel legs in two sections, scissor bars under the eaves, a four-sided top of polyester that hangs between the bars, straight valance"""
    H = st.k == 'H'; g = RG(seed + 300); o = []; X, Y = W / 2, D_ / 2; sm = 'steel'; cc = hc(st, c); n = 13 if not st.lod else (6 if st.lod == 1 else 4); m = 8 if not st.lod else (4 if st.lod == 1 else 2); C = A3([(-X, -Y), (X, -Y), (X, Y), (-X, Y)], float); sagc = lambda x, y: (-.36 * np.exp(-((x - X) ** 2 + (y + Y) ** 2) / .55) if H else 0 * x)
    for i, (x, y) in enumerate(C):
        zz = ze + (float(sagc(np.float64(x), np.float64(y))) if H else 0); q = [bx(st, .034, .034, 1.14, .002, sm).mv(x, y, .57), bx(st, .026, .026, zz - 1.10, .002, sm).mv(x, y, (zz + 1.10) / 2), bx(st, .046, .046, .05, .004, 'plastic').mv(x, y, 1.13).tint((.12, .12, .13)), bx(st, .052, .052, .07, .004, 'plastic').mv(x, y, zz - .03).tint((.12, .12, .13)), bx(st, .085, .085, .005, .001, sm).mv(x + .015 * np.sign(x), y + .015 * np.sign(y), .0025)]; o += q
    if st.lod < 2:
        for i in range(4):                                                     # scissors: two crosses on every side
            a, b = np.r_[C[i], 0], np.r_[C[(i + 1) % 4], 0]; md = (a + b) / 2; e = nz(b - a); nn = A3([-e[1], e[0], 0]); 
            for p_, q_ in ((a, md), (md, b)):
                for s, (z0, z1) in enumerate(((ze - .34, ze - .05), (ze - .05, ze - .34))): dz = [float(sagc(np.float64(w_[0]), np.float64(w_[1]))) if H else 0 for w_ in (p_, q_)]; o.append(beam(p_ * .985 + nn * .012 * (2 * s - 1) + [0, 0, z0 + dz[0] - .03 * H], q_ * .985 + nn * .012 * (2 * s - 1) + [0, 0, z1 + dz[1] - .03 * H], .010, .022, .0015, sm))      # the bars go down with a leg that has folded
            o.append(bx(st, .04, .04, .05, .003, 'plastic').mv(*md[:2] * .985, ze - .05 + (float(sagc(np.float64(md[0]), np.float64(md[1]))) - .03 if H else 0)).tint((.12, .12, .13)))
        o.append(cyl(.016, .016, zp - ze + .22, 10, .002, sm).mv(0, 0, ze - .28)); o += [beam((s * (X if a else 0) * .98, s * (0 if a else Y) * .98, ze - .20), (0, 0, ze - .22), .010, .020, .0015, sm) for a in (0, 1) for s in (-1, 1)]
    ov = .035
    for i in range(4):
        if H and i == lost and lost >= 0 and st.lod < 2 and False: continue
        a, b = C[i] * (1 + ov / X), C[(i + 1) % 4] * (1 + ov / Y); s = np.linspace(0, 1, n); t = np.linspace(0, 1, m); S_, T_ = np.meshgrid(s, t, indexing='ij'); E = a + (b - a) * S_[..., None]; x, y = E[..., 0] * (1 - T_), E[..., 1] * (1 - T_); wv = sin(pi * S_); z = ze + .02 + (zp - ze) * T_ ** 1.12 - .055 * wv * sin(pi * np.clip(T_ * .9 + .06, 0, 1)) - .020 * wv * (1 - T_) ** 3; z = z + .010 * vnoise(np.stack([x * 1.7, y * 1.7, 0 * x], -1).reshape(-1, 3), 1, seed, 3).reshape(x.shape) * wv * (1 + 2 * H) + .006 * sin(S_ * 38 + 2.2 * sin(T_ * 5)) * (1 - T_) ** 4; z = z + sagc(x, y) * (1 - T_)
        P = np.stack([x, y, z], -1); uv = np.stack([S_ * np.linalg.norm(b - a), T_ * 1.35], -1); bl = bleach(st, ze, zp, cc, seed + i, val); o.append(tinted(sheet2(P, 'tentfab', (1, 1, 1), uv=uv, under=.80), bl))
        nn = nz(np.r_[(b - a)[1], -(b - a)[0], 0.]); q = [0., .5, 1.] if not st.lod else [0., 1.]; V = np.stack([E[:, 0] + nn[:2] * (.004 + .010 * k * sin(s * 21 + i * 2))[:, None] for k in q], 1); Z = np.stack([z[:, 0] - val * k * (1 - (.4 * np.clip(vnoise(np.c_[s * 5, 0 * s + i, 0 * s], 1, seed + 4, 3), 0, 1) if H else 0)) for k in q], 1); PV = np.concatenate([V, Z[..., None]], -1); o.append(tinted(sheet2(PV, 'tentfab', (.97, .97, .97), up=nn, uv=np.stack([np.repeat(s[:, None], len(q), 1) * np.linalg.norm(b - a), np.repeat(A3(q)[None] * val, n, 0)], -1), under=.82), bl))
        if not st.lod: o.append(wire(PV[:, -1], .0022, 3, 'cottoncloth', cap=False).tint(cc * .8))
    return join(o)
def umbrella8(st, R=1.25, z=2.15, c='#a5281f', n=8, hem=.11, seed=0, c2=None, base=True, rise=.30, pole=True, lean=0.):
    """big market umbrella (rom mae kha): n even flat panels of thin faded cloth over steel ribs, short straight hem, two-part pole in a cement foot"""
    H = st.k == 'H'; o = []; cc, cd = hc(st, c), hc(st, c2 or c); m = 6 if not st.lod else 2; k = 6 if not st.lod else 2; zz = lambda t: z + rise * R * (1 - t) - .05 * R * t * t; g = RG(seed)
    for i in range(n):
        if H and i in (2,) and st.lod < 2: continue
        a0, a1 = 2 * pi * i / n + pi / n, 2 * pi * (i + 1) / n + pi / n; A, B = A3([cos(a0), sin(a0)]) * R, A3([cos(a1), sin(a1)]) * R; s = np.linspace(0, 1, k + 1); t = np.linspace(.03, 1, m + 1); S_, T_ = np.meshgrid(s, t, indexing='ij'); E = A + (B - A) * S_[..., None]; w = sin(pi * S_); P = np.concatenate([E * T_[..., None], (zz(T_) - .040 * R * w * T_ * sin(pi * np.clip(T_, 0, 1) * .75) + .004 * sin(S_ * 25 + i))[..., None]], -1); wd = np.linalg.norm(B - A); uv = np.stack([(S_ - .5) * T_ * wd + i * .37, T_ * R], -1); col_ = cc if i % 2 == 0 else cd; bl = bleach(st, z - .05 * R, z + rise * R, col_, seed + i, hem); o.append(tinted(sheet2(P, 'tentfab', (g.uniform(.95, 1.05),) * 3, uv=uv, under=.86), bl)); nn = nz(np.r_[(A + B) / 2, 0]); dn = hem * (1 if not H else g.uniform(.3, 1)); L = P[:, -1]; Q = np.stack([L + nn * .002, L + nn * (.004 + .006 * sin(s * 12 + i))[:, None] - [0, 0, dn]], 1); o.append(tinted(sheet2(Q, 'tentfab', (.97, .97, .97), up=nn, uv=np.stack([np.repeat(s[:, None] * wd, 2, 1), np.repeat(A3([[0, hem]]), k + 1, 0)], -1), under=.86), bl))
    rs = 'steel'; hub = z + rise * R * .97
    if st.lod < 2:
        for i in range(n):
            a = 2 * pi * i / n + pi / n; q = A3([cos(a), sin(a), 0]); P = A3([q * R * t + [0, 0, zz(t) - .016] for t in (.04, .35, .7, 1.0)]); o.append(wire(P, .0052, 5 if not st.lod else 3, rs)); o.append(wire([q * .03 + [0, 0, hub - .34 * R], P[1] * .35 + P[2] * .65 if False else q * R * .52 + [0, 0, zz(.52) - .018]], .0045, 5 if not st.lod else 3, rs))
        o += [cyl(.030, .030, .05, 14, .004, 'plastic').tint((.14, .14, .15)).mv(0, 0, hub - .34 * R - .025), cyl(.028, .024, .045, 14, .004, 'plastic').tint((.14, .14, .15)).mv(0, 0, hub - .035)]
    if pole: o += [cyl(.0190, .0190, 1.15, 14, .002, rs), cyl(.0150, .0150, hub - 1.10, 12, .002, rs).mv(0, 0, 1.12), cyl(.0225, .0225, .06, 12, .004, 'plastic').tint((.14, .14, .15)).mv(0, 0, 1.12), lathe([(.002, hub + .03), (.012, hub + .026), (.020, hub + .008), (.034, hub - .002)][::-1], st.n(12, 6), 'plastic', 0, False).tint(cc * .8)]
    if base: o += [lathe([(.21, 0), (.215, .012), (.205, .055), (.18, .068), (.045, .072), (.040, .15), (.030, .155), (.022, .155)], st.n(26, 10), 'concrete', .004 if not st.lod else 0, False)]
    p = join(o); return p if not lean else p.rot('x', lean)
def clothtable(st, W, D_, h, c='#28456e', drop=.45, m='cottoncloth', seed=0, legs=True, trim=None):
    """folding table with a cloth thrown over: flat top, soft folds at the sides, fuller at the corners"""
    H = st.k == 'H'; g = RG(seed + 410); N = 168 // (1, 3, 8)[st.lod]; X, Y = W / 2, D_ / 2; per = np.linspace(0, 2 * (W + D_), N, endpoint=False); pt = []; nr = []
    for s in per:
        for L, a, b, q in ((W, (-X, -Y), (1, 0), (0, -1)), (D_, (X, -Y), (0, 1), (1, 0)), (W, (X, Y), (-1, 0), (0, 1)), (D_, (-X, Y), (0, -1), (-1, 0))):
            if s < L: pt.append((a[0] + b[0] * s, a[1] + b[1] * s)); nr.append(q); break
            s -= L
    pt, nr = A3(pt, float), A3(nr, float); cn = np.min(np.stack([np.linalg.norm(pt - c_, axis=1) for c_ in A3([(-X, -Y), (X, -Y), (X, Y), (-X, Y)])]), 0); cor = np.exp(-(cn / .10) ** 2); d = pt / np.linalg.norm(pt, axis=1, keepdims=True); f = np.where(cor[:, None] > .02, nz(nr * (1 - cor[:, None] * .6) + d * cor[:, None] * .6), nr); ph = per * 26 + 2.2 * sin(per * 5.1) + g.random() * 6; wv = .5 + .5 * sin(ph); T = A3([0, .06, .35, .7, 1.]) if not st.lod else A3([0, .1, 1.]); dr = drop * (1 + .05 * sin(per * 2.3) + .18 * cor) if not H else drop * (1 - .35 * np.clip(vnoise(np.c_[per * 2, 0 * per, 0 * per], 1, seed, 3), 0, 1)); dr = np.minimum(dr, h - .02)
    R = np.stack([np.concatenate([pt + f * (.004 + (.016 + .030 * wv + .055 * cor) * min(t * 1.4, 1))[:, None], (h - dr * t - .006 * (t > 0))[:, None]], 1) for t in T], 1); R = np.concatenate([R, R[:1]]); u = np.r_[per, 2 * (W + D_)]; uv = np.stack([np.repeat(u[:, None], len(T), 1), -np.repeat(A3(T)[None] * drop, len(u), 0)], -1); p = grid(R, m, uv); p = agree(p, np.concatenate([np.repeat(np.r_[f, f[:1]][:, None], len(T), 1), np.full((len(u), len(T), 1), .15)], -1)); nx, ny = (13, 7) if not st.lod else (3, 2); gx, gy = np.meshgrid(np.linspace(-X, X, nx), np.linspace(-Y, Y, ny), indexing='ij'); tp = np.stack([gx, gy, h + .0015 * sin(gx * 9 + gy * 7) * (np.abs(gx) < X * .99) * (np.abs(gy) < Y * .99)], -1); q = agree(grid(tp, m, tp[..., :2]), (0, 0, 1.)); cc = hc(st, c) if isinstance(c, str) else np.asarray(c); o = [(p + q).tint(cc)]
    if trim and not st.lod: o.append(wire(R[:, -1], .0025, 3, 'cottoncloth', cap=False).tint(hc(st, trim)))
    if legs:
        for s in (-1, 1): o += [rod(st, (s * (X - .12), y, 0), (s * (X - .12), y * .96, h - .02), .0125, 'steel', 9) for y in (-Y + .07, Y - .07)] + [rod(st, (s * (X - .12), -Y + .07, .14), (s * (X - .12), Y - .07, .14), .010, 'steel', 8), rod(st, (s * (X - .12), 0, h * .62), (s * (X - .55), 0, h - .03), .008, 'steel', 6)]
        o.append(bx(st, W - .01, D_ - .01, .022, .004, 'plastic').tint((.80, .79, .75)).mv(0, 0, h - .015))
    return join(o)
def steeltable(st, W, D_, h, shelf=.28):
    o = [bx(st, W, D_, .004, .001, 'ststeel').mv(0, 0, h - .002), bx(st, W, .004, .045, .001, 'ststeel').mv(0, -D_ / 2 + .002, h - .022), bx(st, W, .004, .045, .001, 'ststeel').mv(0, D_ / 2 - .002, h - .022), bx(st, .004, D_, .045, .001, 'ststeel').mv(-W / 2 + .002, 0, h - .022), bx(st, .004, D_, .045, .001, 'ststeel').mv(W / 2 - .002, 0, h - .022)]
    o += [bx(st, .032, .032, h - .01, .002, 'steel').mv(x, y, (h - .01) / 2) for x in (-W / 2 + .03, W / 2 - .03) for y in (-D_ / 2 + .03, D_ / 2 - .03)]
    if shelf: o += [bx(st, W - .03, D_ - .03, .018, .001, 'ststeel').mv(0, 0, shelf)]
    return join(o)
def wiregrid(st, W, Hh, s=.10, z0=0., m='steel'):
    """plastic-coated display grid, facing -y"""
    s = s * (1, 2, 4)[st.lod]; X = np.arange(-W / 2, W / 2 + .001, s); Z = np.arange(0, Hh + .001, s); o = [wire([(x, 0, z0), (x, 0, z0 + Hh)], .0022, 4 if not st.lod else 3, m, cap=False) for x in X] + [wire([(-W / 2, -.004, z0 + z), (W / 2, -.004, z0 + z)], .0022, 4 if not st.lod else 3, m, cap=False) for z in Z] + [wire([(-W / 2, 0, z0), (W / 2, 0, z0), (W / 2, 0, z0 + Hh), (-W / 2, 0, z0 + Hh)], .0050, 6 if not st.lod else 3, m, closed=True)]; return join(o).tint((.92, .92, .90))
def bulbfil(st):
    """inside of a clear bulb: glass stem, two leads, lit zigzag filament"""
    z = np.where(np.arange(9) % 2, -.030, -.046); a = np.linspace(-1.9, 1.9, 9); o = [wire(np.stack([sin(a) * .0135, -cos(a) * .0135 + .004, z], 1), .0017, 3, 'glow', cap=False)]
    if not st.lod: o += [cyl(.0042, .0030, .030, 6, 0, 'plastic').tint((.86, .86, .82)).mv(0, 0, -.024)] + [wire([(s * .002, 0, -.018), (s * .0125, .004, -.038)], .0006, 3, 'steel', cap=False) for s in (-1, 1)]
    return join(o)
def bulbs(st, P, n, lit=True, r=.030, drop=.05, seed=0):
    """warm bulbs in black sockets on a cable"""
    P = catmull(A3(P, float), 6 >> st.lod); L = np.r_[0, np.cumsum(np.linalg.norm(np.diff(P, axis=0), axis=1))]; o = [wire(P, .0035, 4, 'rubber')]; H = st.k == 'H'
    for i in range(n):
        q = A3([np.interp((i + .5) / n * L[-1], L, P[:, j]) for j in range(3)]); on = lit and (not H); o += [cyl(.0150, .0130, .040, 10, .002, 'rubber').mv(q[0], q[1], q[2] - drop + .005), rod(st, q, q - [0, 0, drop - .03], .0025, 'rubber', 4)] + ([lathe([(.002, -.075), (.016, -.071), (r * .93, -.052), (r, -.036), (r * .74, -.014), (.012, .004)], st.n(14, 7), ('crystal' if st.lod < 2 else 'glow') if on else 'glass', 0, False).mv(q[0], q[1], q[2] - drop)] if not (H and i % 3 == 1) else []) + ([bulbfil(st).mv(q[0], q[1], q[2] - drop)] if on and st.lod < 2 else [])
    return join(o)
def foamtray(st, W=.36, D_=.27, h=.055, c=(1, 1, 1)):
    """white polystyrene tray, floor inside at .012"""
    t = .014; o = [bx(st, W - .02, D_ - .02, .012, .003, 'plastic').mv(0, 0, .006)] + [bx(st, W, t, h, .005, 'plastic').mv(0, s * (D_ - t) / 2, h / 2) for s in (-1, 1)] + [bx(st, t, D_ - 2 * t, h, .005, 'plastic').mv(s * (W - t) / 2, 0, h / 2) for s in (-1, 1)]; return join(o).tint(np.asarray(c) * st.pick(A3([.90, .90, .88]), A3([.46, .43, .36]), 1.))
def pbasket(st, r=.17, h=.10, c='#2f62a0', n=None):
    """round plastic market basket with a slotted wall"""
    n = 22 // (1, 2, 4)[st.lod]; cc = hc(st, c); o = [lathe([(.002, .004), (r * .80, .004)], st.n(28, 10), 'plastic', 0, False), lathe([(r * .80, 0), (r * .82, .012), (r * .84, .022), (r * .815, .022), (r * .79, .010)], st.n(28, 10), 'plastic', 0, False), lathe([(r * .955, h - .026), (r, h - .008), (r * 1.03, h), (r * .985, h - .002), (r * .935, h - .026)], st.n(28, 10), 'plastic', 0, False)]; a = np.arange(n * 2) * pi / n
    if not st.lod: o += [wire([(cos(b) * r * .825, sin(b) * r * .825, .018), (cos(b) * r * .955, sin(b) * r * .955, h - .020)], .0040, 4, 'plastic', cap=False) for b in a] + [ringt(st, r * .885, .0030, 'plastic', 28, 4).mv(0, 0, h * .5)]
    else: o.append(lathe([(r * .82, .018), (r * .955, h - .02), (r * .935, h - .02), (r * .80, .018)], st.n(28, 10), 'plastic', 0, False))
    return join([agree(o[0], (0, 0, 1.)) + agree(o[0], (0, 0, -1.)).mv(0, 0, -.003)] + o[1:]).tint(cc)
def heap(st, p, R, sp, hh, seed=0, face=None, tint=.16, n=None, zr=1., keep=None):
    """loose heap of fruit: pieces lie on a flat cone of radius R and height hh; hidden pieces are left out"""
    g = RG(seed + 520); sp = sp * (1, 1.45, 2.3)[st.lod]; P = []; c = p.bb(); ce = (c[0] + c[1]) / 2; q = p.mv(*-ce); lo = (c[1] - c[0]).min() / 2; r = 0.; k = 0
    while r < R:
        m = max(1, int(2 * pi * r / sp)); a0 = g.random() * 6.28; P += [(cos(a0 + 2 * pi * i / m) * r, sin(a0 + 2 * pi * i / m) * r, lo * .8 + hh * (1 - (r / R) ** 1.4)) for i in range(m)]; r += sp * .82; k += 1
    P = A3(P); P[:, 0] *= zr; P = P + g.normal(size=P.shape) * sp * [.10, .10, .05]
    if st.k == 'H': P = P[g.random(len(P)) > .4]
    n = len(P); R_ = np.stack([rotm('z', g.random() * 360) @ (np.eye(3) if face else rotm('x', g.normal() * 28) @ rotm('y', g.normal() * 28)) if not isinstance(face, (int, float)) or isinstance(face, bool) else rotm('z', face + g.normal() * 14) @ rotm('y', g.normal() * 8) for _ in range(n)]); return arr(q, R_, P, None, 1 + (g.random((n, 1)) - .5) * 2 * tint + (g.random((n, 3)) - .5) * .07)
def notecard(st, name, w=.13, h=.11, seed=0):
    """as `pricecard`, with a cell of the sheet citynotes"""
    from .a_city import note
    g = RG(seed + 5); c = note(st, name, w, back=.0016); return (c.mv(0, -.005, h) + rod(st, (0, .001, -.03), (0, .001, h + w * .5), .0022, 'drybamboo', 5)).rot('x', -8 + g.normal() * 4).rot('z', g.normal() * 9).rot('y', g.normal() * st.pick(2.5, 14, 0))
def strawbox(st, seed=0):
    """clear box of strawberries, 12 x 11 cm, foot at z = 0"""
    g = RG(seed + 60); H = st.k == 'H'; s = fruit(st, 'strawberry'); P = A3([((i - 1.5) * .027 + g.normal() * .002, (j - 1.5) * .025 + g.normal() * .002, .018 + .003 * g.random()) for i in range(4) for j in range(4)]); P = P[:: (1, 2, 4)[st.lod]]; n = len(P); R = np.stack([rotm('z', g.random() * 360) @ rotm('x', 78 + g.normal() * 16) for _ in range(n)]); c = s.bb().mean(0) if hasattr(s.bb(), 'mean') else (s.bb()[0] + s.bb()[1]) / 2; q = arr(s.mv(*-c), R, P, None, 1 + (g.random((n, 1)) - .5) * .3)
    wall_ = lathe([(.0580, .001), (.0615, .004), (.0665, .040), (.0690, .042)], 4, 'glass', 0, False).rot('z', 45).sc(1.33, 1.22, 1) if st.lod < 2 else Part(); return q + wall_ + bx(st, .122, .112, .0012, 0, 'glass').mv(0, 0, .0425) + bx(st, .108, .098, .003, .001, 'plastic').mv(0, 0, .0015).tint(hc(st, '#e6e2d8')) + bx(st, .045, .030, .0004, 0, 'paper').tint(hc(st, '#d8e8c4')).mv(.022, .02, .0434)
def longan(st, n=16, seed=0):
    """bunch of longan on its twig"""
    g = RG(seed + 40); n = n // (1, 2, 4)[st.lod]; b = ball(st, .0125, 'rind', 6 if not st.lod else 5, .94, 4); P = A3([(g.normal() * .030, g.normal() * .022, .012 + .024 * g.random()) for _ in range(n)]); P[:, 2] = .012 + .030 * np.exp(-(P[:, 0] ** 2 + P[:, 1] ** 2) / .0012) * g.random(n); return arr(b, None, P, None, hc(st, '#a88454', '#4a3b28') * (1 + (g.random((n, 1)) - .5) * .3)) + (join([wire([(0, 0, .045), P[i] + [0, 0, .010]], .0012, 3, 'bark') for i in range(0, n, 2)] + [wire([(0, 0, .045), (-.05, .01, .055)], .0022, 4, 'bark')]) if not st.lod else Part())
def bananaleaf_(st, W, D_, seed=0, m='tongleaf'): 
    g = RG(seed); x = np.linspace(-W / 2, W / 2, 9 if not st.lod else 3); y = np.linspace(-D_ / 2, D_ / 2, 5 if not st.lod else 3); X, Y = np.meshgrid(x, y, indexing='ij'); P = np.stack([X, Y, .002 + .004 * np.abs(sin(X * 9 + g.random() * 6)) * (np.abs(Y) / D_ * 2) ** 2], -1); return agree(grid(P, m, np.stack([Y, X], -1)), (0, 0, 1.)).tint(hc(st, '#ffffff') if st.k != 'H' else (.5, .4, .28))
# ------------------------------------------------------------------ hot food
def sausage(st, r=.10, turns=3.3, w=.0135, seed=0):
    """sai ua: one long coil, skin roasted unevenly"""
    g = RG(seed + 61); n = max(8, int(turns * 26) >> st.lod); a = np.linspace(0, turns * 2 * pi, n); q = .020 + (r - .020) * a / a[-1]; P = np.stack([q * cos(a), q * sin(a), w + .0022 * sin(a * 1.7 + seed)], 1); R = np.r_[w * .35, np.full(n - 2, w) * (1 + .05 * g.normal(size=n - 2)), w * .35]; p = wire(P, R, st.n(9, 5), 'roastskin'); k = np.clip(vnoise(p.v, 28, seed, 3) * .9 + .2, 0, 1)[:, None]; return p.tint((A3([1.05, .95, .86]) * (1 - k) + A3([.46, .34, .28]) * k) * st.pick(1, .42, 1))
def grillchicken(st, seed=0):
    """flattened chicken half in a split bamboo clamp, lying along y"""
    g = RG(seed); P = lambda pts, rad: wire(catmull(A3(pts, float), 4 if not st.lod else 2), np.interp(np.linspace(0, 1, (len(pts) - 1) * (4 if not st.lod else 2) + 1), np.linspace(0, 1, len(rad)), rad), st.n(10, 5), 'roastskin'); q = [P([(0, -.075, .018), (0, -.02, .021), (0, .045, .020), (0, .085, .014)], [.022, .045, .050, .020]).sc(1, 1, .52).mv(0, 0, .006), P([(.03, .02, .014), (.060, .055, .016), (.055, .105, .014)], [.022, .020, .009]), P([(-.03, .02, .014), (-.060, .050, .016), (-.058, .100, .014)], [.022, .020, .009]), P([(.035, -.05, .014), (.070, -.045, .014), (.080, -.015, .013)], [.014, .011, .008]), P([(-.035, -.05, .014), (-.070, -.045, .014), (-.080, -.015, .013)], [.014, .011, .008])]; p = join(q); p = p.cp(v=p.v + .0018 * np.stack([vnoise(p.v, 60, i, 2) for i in range(3)], 1)); k = np.clip(vnoise(p.v, 22, seed + 3, 3) + .35, 0, 1)[:, None]; p = p.tint((A3([1.25, 1.12, .80]) * (1 - k) + A3([.55, .36, .22]) * k) * st.pick(1, .42, 1)); return p + join([bx(st, .007, .46, .004, .001, 'drybamboo', grain=1).mv(0, -.06, z) for z in (.003, .040)])
def stick(st, kind=0, seed=0):
    """skewer along y: 0 pork slices, 1 meat balls, 2 chicken hearts/pieces"""
    g = RG(seed); o = [wire([(0, -.13, .008), (0, .10, .008)], .0014, 4, 'drybamboo')]; c = hc(st, ('#b5612c', '#b98a5a', '#8c4520')[kind], '#33251c')
    if kind == 1: o += [ball(st, .013, 'roastskin', 8 if not st.lod else 5, .95, 6).tint(c * 1.6 * g.uniform(.85, 1.1)).mv(0, -.03 + i * .026, .011) for i in range(5)]
    else: o += [soft(st, .030, .024, .009, .004, .006, 'roastskin', n=1, k=1).tint(c * 1.9 * g.uniform(.75, 1.15)).rot('y', g.normal() * 12).rot('z', g.normal() * 14).mv(g.normal() * .002, -.035 + i * .023, .003) for i in range(6)]
    return join(o)
def fatsausage(st, seed=0, pinkish=0.):
    """fat grilled sausage on a bamboo stick, lying along y, stick to the back"""
    g = RG(seed + 640); t = np.linspace(0, 1, 13 if not st.lod else 5); r = .0215 * np.clip(np.sin(np.pi * np.clip(t, .02, .98)), 0, 1) ** .30 * (1 + .03 * sin(t * 9 + seed)); r[[0, -1]] = .004; p = wire(np.stack([.004 * sin(t * 3 + seed), -.078 + .156 * t, .022 + 0 * t], 1), r, st.n(12, 6), 'roastskin'); k = np.clip(vnoise(p.v * [1, .6, 1], 30, seed, 3) * 1.3 + g.uniform(-.1, .35), 0, 1)[:, None] * (.35 + .65 * np.clip((p.v[:, 2:] - .015) / .02, 0, 1)); c0 = A3([1.55, 1.30, .98]) * (1 - pinkish) + A3([1.55, 1.05, .92]) * pinkish; return p.tint((c0 * (1 - k) + A3([.62, .42, .28]) * k) * st.pick(1, .40, 1)) + wire([(0, .06, .024), (0, .205, .062)], .0021, 4, 'drybamboo')
def charcoal(st, L=.95, W=.34, z=.72):
    """long charcoal grill of sheet steel on legs with an expanded rack; embers glow between grey ash"""
    H = st.k == 'H'; g = RG(77); d = .13; rs = lambda p: p.tint(hc(st, '#6b5f56', '#5a4030')); o = [bx(st, L, .004, d, .001, 'metal').mv(0, s * W / 2, z - d / 2).tint(hc(st, '#5a5048', '#4a382c')) for s in (-1, 1)] + [bx(st, .004, W, d, .001, 'metal').mv(s * L / 2, 0, z - d / 2).tint(hc(st, '#5a5048', '#4a382c')) for s in (-1, 1)]
    for w_, a_, off in ((L, 0, W / 2), (W, 90, L / 2), (L, 180, W / 2), (W, 270, L / 2)):   # sheet steel yellowed by heat, fat run down from the rim, black lip
        nx = max(3, int(w_ * 46) >> (2 * st.lod)); X, Z = np.meshgrid(np.linspace(-w_ / 2, w_ / 2, nx), np.linspace(0, 1, 7 if not st.lod else 3), indexing='ij'); q = np.stack([X, np.full_like(X, -off - .0028), z - .004 - Z * (d - .006)], -1); u = X[:, :1] * 38 + a_; run = np.clip(vnoise(np.stack([u, 0 * u, 0 * u], -1).reshape(-1, 3), 1, 7, 2).reshape(-1, 1) * 1.6 + .15, 0, 1) * np.clip(1.25 - Z * (1 + 1.1 * (vnoise(np.stack([u * .7 + 9, 0 * u, 0 * u], -1).reshape(-1, 3), 1, 8, 2).reshape(-1, 1) + .5)), 0, 1); lip = np.clip(1 - Z / .10, 0, 1); k_ = np.clip(run * .85 + lip, 0, 1)[..., None]; c_ = hc(st, '#9a8c78', '#5c4636') * (1 - k_) + hc(st, '#1d1815') * k_; pl = agree(grid(q, 'metal'), np.broadcast_to((0, -1., 0), q.shape)); pl = pl.cp(c=c_.reshape(-1, 3)) if len(pl.v) == c_.shape[0] * c_.shape[1] else pl.tint(hc(st, '#8a7c68')); o.append(pl.rot('z', a_))
    if not st.lod: o += [wire([(s * (L / 2 + .004), -.05, z - .03), (s * (L / 2 + .045), -.05, z - .03), (s * (L / 2 + .045), .05, z - .03), (s * (L / 2 + .004), .05, z - .03)], .005, 6, 'metal').tint(hc(st, '#2a2522')) for s in (-1, 1)]
    o += [rs(bx(st, .003, W * .9, .003, 0, 'metal').mv(0, 0, z - d + .004))] + [rs(bx(st, L, W, .004, .001, 'metal').mv(0, 0, z - d))]; o += [rs(rod(st, (sx * (L / 2 - .03), sy * (W / 2 - .02), 0), (sx * (L / 2 - .03), sy * (W / 2 - .02), z - .01), .013, 'metal', 8)) for sx in (-1, 1) for sy in (-1, 1)]; n = 90 // (1, 3, 8)[st.lod]; P = np.c_[g.uniform(-L / 2 + .03, L / 2 - .03, n), g.uniform(-W / 2 + .03, W / 2 - .03, n), z - .085 + .025 * g.random(n)]; R = np.stack([rotm('z', g.random() * 360) @ rotm('x', g.random() * 90) for _ in range(n)]); c = bx(st, .050, .030, .028, .006, 'crust'); hot = g.random(n) < (.30 if not H else 0); o += [arr(c.mat('greywood'), R[~hot], P[~hot], None, A3([[.30, .29, .29]]) * g.uniform(.6, 1.9, ((~hot).sum(), 1))), arr(c.mat('glowred').sc(.8), R[hot], P[hot] - [0, 0, .012])]; o.append(bx(st, L - .01, W - .01, .004, 0, 'soil').tint((1.5, 1.5, 1.5)).mv(0, 0, z - .105))
    if st.lod < 2: o += [rs(rod(st, (-L / 2, y, z + .003), (L / 2, y, z + .003), .0022, 'metal', 5)) for y in np.linspace(-W / 2, W / 2, 13 if not st.lod else 7)] + [rs(rod(st, (x, -W / 2, z - .001), (x, W / 2, z - .001), .003, 'metal', 5)) for x in np.linspace(-L / 2, L / 2, 7 if not st.lod else 3)]
    return join(o)
def filmq(P, pane=0, m='clearfilm'):
    """one flat piece of clear film (0) or glass (1) on four corners"""
    P = A3(P, float); w, h = np.linalg.norm(P[1] - P[0]), np.linalg.norm(P[3] - P[0]); a, b = min(w / 1.6, .5) if not pane else .5, min(h / .8, 1.); u0 = .5 * pane; return Part(P, A3([[0, 1, 2, 3]]), A3([[(u0, 0), (u0 + a, 0), (u0 + a, b), (u0, b)]], float) * [1., .5], np.full(1, mid(m)), np.ones((4, 3)))
def film(P, seed=0):
    """crumpled clear film on a grid of points"""
    P = A3(P, float); n, k = P.shape[:2]; g = RG(seed); U, V = np.meshgrid(np.linspace(0, .46, n), np.linspace(0, .5, k), indexing='ij'); return grid(P, 'clearfilm', np.stack([U * g.uniform(.6, 1.), V * g.uniform(.5, 1.)], -1))
def cabinet(st, W=1.05, D_=.42, h=.44, goods=True):
    """glass display box of aluminium angles with one shelf; foot at z=0, front to -y"""
    H = st.k == 'H'; al = lambda p: p.tint((1.05, 1.05, 1.04)); t = .018; o = [al(bx(st, t, t, h, .001, 'steel')).mv(x, y, h / 2) for x in (-W / 2, W / 2) for y in (-D_ / 2, D_ / 2)] + [al(bx(st, W + t, t, t, .001, 'steel')).mv(0, y, z) for y in (-D_ / 2, D_ / 2) for z in (t / 2, h - t / 2)] + [al(bx(st, t, D_, t, .001, 'steel')).mv(x, 0, z) for x in (-W / 2, W / 2) for z in (t / 2, h - t / 2)] + [al(bx(st, W, D_, .004, 0, 'ststeel')).mv(0, 0, .010), al(bx(st, W, D_ * .80, .005, 0, 'ststeel')).mv(0, .03, h * .52), al(bx(st, W + .01, D_ + .01, .006, .001, 'ststeel')).mv(0, 0, h + .002)]
    P_ = lambda w: filmq([(-w / 2, 0, t), (w / 2, 0, t), (w / 2, 0, h - t), (-w / 2, 0, h - t)], 1)
    if not H: o += [P_(W / 2 - t).mv(s * W / 4, -D_ / 2, 0) for s in (-1, 1)]
    o += [P_(D_ - t).rot('z', s * 90).mv(s * W / 2, 0, 0) for s in (-1, 1)]; return join(o)
def rindbag(st, seed=0, H=False):
    """clear bag full of puffed pork rind, neck tied with a rubber band; lies on its back, neck to -y"""
    g = RG(seed + 88); L0 = not st.lod; n, k = (9, 9) if L0 else (5, 5); u, v = np.meshgrid(np.linspace(-1, 1, n), np.linspace(-1, 1, k), indexing='ij'); w = np.clip((1 - np.abs(u) ** 3.2) * (1 - np.abs(v) ** 3.2), 0, 1) ** .55; b = .030 * w * (1 + .55 * np.clip(vnoise(np.stack([u * 2.6, v * 3.2, 0 * u], -1).reshape(-1, 3), 1, seed, 2), -.6, .8).reshape(u.shape)); X, Y = u * .066 * (1 - .10 * v ** 2), v * .085; c = (hc(st, '#d9a860') * 1.25 * (1 + .55 * np.clip(vnoise(np.stack([u * 4, v * 5, 0 * u], -1).reshape(-1, 3), 1, seed + 3, 2), -.6, .7)[:, None])); top = np.stack([X, Y, .034 + b], -1); bot = np.stack([X, Y, .034 - b * .95], -1); tp, bt = agree(grid(top, 'crust'), (0, 0, 1.)), agree(grid(bot, 'crust'), (0, 0, -1.)); o = [tp.tint(c) if len(tp.v) == n * k else tp, bt.tint(c * .85) if len(bt.v) == n * k else bt]
    if L0: m = 12; q = g.uniform(-.8, .8, (m, 2)); P = np.c_[q[:, 0] * .058, q[:, 1] * .074, .058 + .004 * g.random(m)]; R = np.stack([rotm('z', g.random() * 360) @ rotm('x', g.normal() * 30) for _ in range(m)]); s = np.linspace(-1, 1, 4); ch_ = np.stack([np.stack([s * .017, np.full(4, y), .007 * (1 - s * s) - .003], 1) for y in (-.008, .008)], 1); ch_ = agree(grid(ch_, 'crust'), (0, 0, 1.)); o.append(arr(ch_, R, P, None, hc(st, '#e0b26c') * 1.35 * g.uniform(.8, 1.15, (m, 1))))
    if st.lod < 2: f = lambda s_: np.stack([X * 1.10, Y * 1.10 - .004, .034 + s_ * (b * 1.12 + .004 * w + .003)], -1); o += [film(f(1), seed), film(f(-1), seed + 1)] if L0 else [film(f(1), seed)]; nk = np.stack([np.stack([cos(a) * r, np.full(7, y), .034 + sin(a) * r * .5], 1) for a in [np.linspace(0, 2 * pi, 7)] for r, y in ((.030, -.090), (.006, -.108), (.024, -.140))], 1); o += [film(nk, seed + 2), ringt(st, .0068, .0022, 'plastic', 8, 4, ax='y').tint(hc(st, '#c23a2a')).mv(0, -.108, .034)]
    return join(o)
def tub(st, c, seed=0, r=.046, h=.046, lid=True):
    """clear round tub of chilli paste with a pressed-on lid"""
    n = st.n(18, 7); cc = hc(st, c); o = [lathe([(.002, .001), (r * .84, .001), (r * .86, .004), (r * .955, h * .86), (r * .97, h)], n, 'plastic', 0, False).tint(cc)]
    o += [lathe([(r * 1.02, h - .003), (r * 1.05, h - .001), (r * 1.05, h + .0055), (r * .99, h + .0065), (r * .93, h + .0035), (.002, h + .0035)], n, 'plastic', 0, False).tint(hc(st, '#e9ece8') * .55 + cc * .45)] if lid else [cyl(r * .95, r * .95, .002, n, 0, 'crust').tint(cc * 1.3).mv(0, 0, h - .008)]
    return join(o)
def ricebag(st, seed=0):
    """small clear bag of sticky rice, tied"""
    g = RG(seed + 5); p = soft(st, .062, .082, .036, .016, .018, 'plastic', n=2, k=2).tint(hc(st, '#eee9dc') * .97); p = p.cp(v=p.v + .0035 * np.stack([vnoise(p.v, 42, seed + i, 2) for i in range(3)], 1)); return p + (join([wire([(0, .036, .020), (0, .052, .022)], [.014, .0035], 6, 'plastic').tint(hc(st, '#e6e6e0')), wire([(0, .052, .022), (.004, .078, .030)], [.0035, .015], 6, 'plastic').tint(hc(st, '#dfe3e2')), ringt(st, .0045, .0016, 'plastic', 7, 4, ax='y').tint(hc(st, '#d8962a')).mv(0, .052, .022)]) if not st.lod else Part())
def sauce(st, c, cap='#c23a2a', h=.235, r=.032):
    """condiment bottle with a paper band"""
    n = st.n(14, 6); f = h / .235; return join([lathe([(.002, 0), (r * .94, 0), (r, .006), (r, .125 * f), (r * .82, .150 * f), (r * .40, .178 * f), (r * .38, .212 * f)], n, 'plastic', 0, False).tint(hc(st, c)), cyl(r * 1.015, r * 1.015, .070 * f, n, 0, 'cottoncloth').tint(hc(st, '#e6d9a8')).mv(0, 0, .032 * f), cyl(r * .46, r * .43, .026 * f, n, .001, 'plastic').tint(hc(st, cap)).mv(0, 0, .210 * f)])
def bagroll(st, seed=0):
    """bundle of carrier bags hanging from an S-hook at the origin"""
    o = [wire(catmull([(0, 0, .015), (.012, 0, .028), (0, 0, .040), (-.010, 0, .026), (.004, 0, -.006), (.010, 0, -.030), (-.002, 0, -.040), (-.012, 0, -.030)], 3), .0022, 5, 'steel')]
    for i, c in enumerate(('#c8384c', '#2f8a5c', '#c8384c', '#2f6fae', '#2f8a5c', '#c8384c')[::(1, 2, 3)[st.lod]]):
        k = 5 if not st.lod else 3; t = np.linspace(0, 1, 7 if not st.lod else 3); U, V = np.meshgrid(np.linspace(-1, 1, k), t, indexing='ij'); W = np.interp(t, [0, .10, .32, 1], [.010, .030, .085, .080]); P = np.stack([U * W[None] + .010 * sin(i * 2.1), (i - 2.5) * .009 * (.2 + V) + .010 * sin(U * 5 + i * 1.7) * V, -.034 - V * (.30 + .02 * sin(i * 3.)) - .012 * (1 - U * U) * (V < .2)], -1); o.append(grid(P, 'cottoncloth').tint(hc(st, c)))
    return join(o)
def handfan(st):
    """woven bamboo fan for the coals: rounded shield on a split handle, lying flat, handle to -y"""
    a = np.linspace(0, 2 * pi, 25 if not st.lod else 9); q = np.stack([np.stack([cos(a) * r * .105 * (1 + .12 * sin(a)), .10 + sin(a) * r * .095, .006 + .004 * cos(a * 2) * r], 1) for r in (.02, .55, 1.)], 1); f = agree(grid(q, 'splint', q[..., :2]), (0, 0, 1.)); return join([f, f.flip().mv(0, 0, -.004), wire(q[:, -1], .0032, 4, 'drybamboo'), bx(st, .013, .23, .008, .002, 'drybamboo', grain=1).mv(0, -.03, .006)])
def fallenleaves(st, n, W, D_, z, seed): return Part()
@asset('StallFood', M_, 'แผงไส้อั่วและของย่าง')
def stallfood(st):
    """photo (night market and Warorot): steel table with glass cabinet full of sai ua and pork crackling, long charcoal grill beside it with coils on banana leaf, chicken in bamboo clamps, one big plain umbrella, banner, menu board, two stools, gas bottle and cool box behind"""
    H = st.k == 'H'; g = RG(601); o = []; o.append(umbrella8(st, 1.38, 2.10, '#a32a20', 8, .12, 3, rise=.26).mv(.10, .34, 0) if not H else umbrella8(st, 1.38, 2.0, '#a32a20', 8, .12, 3, rise=.26).rot('x', 5).rot('y', 6).mv(.02, .34, .0)); T = .80
    o += [steeltable(st, 1.30, .60, T).mv(-.52, -.24, 0), cabinet(st, 1.10, .36, .42).mv(-.52, -.12, T)]; bn = 'b_saiua'; bw = 1.28; o.append(card(bn, bw).tint(st.pick((.96, .96, .96), (.50, .44, .38), (1, 1, 1))).rot('y', 0 if not H else 5).mv(-.52, -.552, T - .06 - ch(bn, bw)))
    if not H: o.append(clothtable(st, 1.27, .55, .50, '#7e2a24', .44, legs=False, seed=5).sc(1, 1, 1).mv(-.52, -.24, 0)) if False else None
    lf = lambda W, D_, s: bananaleaf_(st, W, D_, s); tr = lambda W, D_: join([bx(st, W, D_, .003, .001, 'ststeel'), ] + [bx(st, W, .003, .022, .001, 'ststeel').mv(0, s * D_ / 2, .010) for s in (-1, 1)] + [bx(st, .003, D_, .022, .001, 'ststeel').mv(s * W / 2, 0, .010) for s in (-1, 1)])
    if not H:
        # inside the case: trays of sai ua on leaf below, nam phrik num in tubs and moo yo above
        for i, x in enumerate((-.92, -.66, -.40)): o += [tr(.25, .30).mv(x, -.12, T + .016), lf(.23, .28, i).mv(x, -.12, T + .017)] + [sausage(st, .100, 3.2, .0135, i * 3 + j).mv(x + .004 * j, -.12 + .006 * j, T + .021 + .025 * j) for j in range(2)]
        o += [tub(st, ('#7f9440', '#7f9440', '#9c3a1e')[(i + j) % 3], i).mv(-.21 + .098 * i, -.24 + .098 * j, T + .014 + .053 * k) for i in range(2) for j in range(3) for k in range(2 if st.lod == 0 else 1)]
        for i, x in enumerate((-.88, -.58)): o += [tr(.27, .24).mv(x, -.10, T + .232)] + [soft(st, .055, .14, .042, .018, .02, 'tongleaf', n=2, k=2).tint((.95, 1., .8)).rot('z', g.normal() * 7).mv(x - .09 + .058 * j, -.10, T + .236) for j in range(4)]
        o += [tub(st, ('#7f9440', '#8a4a20', '#7f9440', '#a83a1c')[(i * 2 + j) % 4], i).mv(-.39 + .099 * i, -.17 + .099 * j, T + .232) for i in range(4) for j in range(2)]
        for i, (n_, x) in enumerate((('namphrik', -.86), ('khaepmu', -.18), ('muyo', -.52))): o.append(card(n_, .15).mv(x, -.306, T + .30))
        # pork rind: a heap of tied clear bags on top of the case
        zc = T + .426; pile = [(x, -.12, 0) for x in (-.96, -.80, -.64, -.48, -.32)] + [(x, -.10, 1) for x in (-.88, -.72, -.56, -.40)] + [(x, -.12, 2) for x in (-.79, -.60)]
        for i, (x, y, k) in enumerate(pile): o.append(rindbag(st, i % 5).rot('x', -4 + 5 * g.normal()).rot('z', g.normal() * 9 + (180 if i % 4 == 3 else 0)).mv(x, y, zc + .052 * k))
        o += [sauce(st, c, k_, h_).mv(x, y, zc) for c, k_, h_, x, y in (('#4a1f10', '#c23a2a', .235, -.17, -.05), ('#b02a16', '#3f8a4a', .225, -.09, -.08), ('#3a1c10', '#d8a02a', .20, -.01, -.05), ('#b5521c', '#c23a2a', .215, -.12, -.16))]
        # front edge of the table: coils on leaf in two layers, tubs, bags of sticky rice in a basket, fan, carrier bags on a hook
        for i in range(4): x = -1.06 + .205 * i; o += [sausage(st, .088, 2.8, .0130, 20 + i).mv(x, -.43, T + .017), lf(.21, .21, 9 + i).mv(x, -.43, T + .003), sausage(st, .078, 2.4, .0130, 30 + i).mv(x + .012, -.424, T + .043)]
        o += [tub(st, '#7f9440', 7 + i).mv(-.268 + .097 * (i % 2), -.485 + .097 * (i // 2 % 2), T + .002 + .053 * (i // 4)) for i in range(6)]
        o += [pbasket(st, .115, .06, '#2f7a4a').mv(.035, -.40, T + .002)] + [ricebag(st, i % 3).rot('x', 10 * g.normal()).rot('z', a_).mv(.035 + r_ * cos(math.radians(a_)), -.40 + r_ * sin(math.radians(a_)), T + .022 + .034 * k) for i, (a_, r_, k) in enumerate(((0, .05, 0), (90, .05, 0), (180, .05, 0), (270, .05, 0), (45, .035, 1), (165, .035, 1), (285, .035, 1)))]
        o += [bagroll(st).rot('z', 90).mv(.062, -.12, T + .40), handfan(st).rot('x', -90).rot('y', 7).mv(.80, -.474, .575), wire([(.80, -.462, .730), (.80, -.474, .716), (.795, -.474, .700)], .0016, 4, 'steel')]
        o += [pricecard(st, 'saiua', .14, .10, 1).mv(-.95, -.50, T + .03), pricecard(st, 'khaoniao', .13, .09, 2).mv(-.10, -.50, T + .02)]
    else: o += [tr(.25, .30).mv(-.80, -.12, T + .016), rest(tr(.27, .24).rot('x', 3)).rot('z', 17).mv(-.36, -.30, 0), sausage(st, .09, 2.0, .010, 3).mv(-.80, -.12, T + .02), card('namphrik', .15).tint((.5, .45, .4)).rot('y', 24).mv(-.86, -.306, T + .28)]
    gx, gy, gz = .72, -.28, .74; o.append(charcoal(st, .98, .36, gz).mv(gx, gy, 0))
    if not H:
        o += [lf(.30, .33, 40).mv(gx - .335, gy, gz + .006), sausage(st, .138, 4.2, .0140, 41).mv(gx - .335, gy, gz + .010), sausage(st, .085, 2.4, .0140, 42).mv(gx - .33, gy + .01, gz + .037)] + [grillchicken(st, 0).rot('z', 180).mv(gx - .105, gy - .02, gz + .008)]
        o += [fatsausage(st, i, .8 * (i % 5 > 3)).rot('z', 180 + g.normal() * 4).mv(gx + .005 + i * .050, gy - .088 + .005 * g.normal(), gz + .006) for i in range(10)] + [stick(st, i // 3 % 3, i).rot('z', g.normal() * 5).mv(gx + .0 + i * .0385, gy + .098 + .004 * g.normal(), gz + .006) for i in range(12)]; o += [pricecard(st, 'kaiyang', .14, .12, 3).mv(gx + .15, gy + .20, gz - .02), join([rod(st, (0, 0, 0), (.26, 0, .02), .0035, 'steel', 6), rod(st, (0, .02, 0), (.26, .004, .02), .0035, 'steel', 6)]).rot('z', 40).mv(gx - .02, gy - .24, gz + .01)]
    o += [card('menu', .34).tint(st.pick((1, 1, 1), (.5, .46, .4), (1, 1, 1))).rot('x', -14).mv(1.16, -.62, .02), rod(st, (1.02, -.50, 0), (1.10, -.56, .44), .008, 'agedteak', 6), rod(st, (1.30, -.50, 0), (1.22, -.56, .44), .008, 'agedteak', 6)]
    o += [gasbottle(st, 0, hose=(-.62, -.62, .70)).mv(1.08, .42, 0), coolbox(st).rot('z', 8).mv(-.72, .50, 0)] + [A_.stool_(st, hc(st, c)).mv(x, y, 0) for x, y, c in ((-.10, .62, '#b3261f'), (.48, .60, '#2d5f9c'))]; o += [pbasket(st, .17, .11, '#a8332a').mv(-.75, -.20, .288), pbasket(st, .17, .11, '#2f7a4a').mv(-.32, -.22, .288)] + ([heap(st, soft(st, .085, .06, .035, .012, .015, 'plastic', n=1, k=1).tint((.92, .90, .82)), .12, .07, .06, 5).mv(-.75, -.20, .31)] if not H else [])
    o.append(bulbs(st, [(-1.15, -.55, 1.93), (-.4, -.60, 1.78), (.5, -.60, 1.78), (1.25, -.55, 1.93)], 5, seed=1)) if not H else o.append(bulbs(st, [(-1.15, -.55, 1.88), (-.4, -.60, 1.40), (.2, -.62, .9)], 3)); return fin(st, join([a for a in o if a is not None]) + tuft(st, 1.3, 70, .28, 60).sc(1, .7, 1), 61, .008, (0, 2), .8, .8)
def pillowbag(st, seed=0):
    """clear bag of pork crackling"""
    g = RG(seed + 8); n = 14 // (1, 2, 5)[st.lod]; b = soft(st, .11, .15, .050, .020, .024, 'glass', n=2, k=2); P = np.c_[g.uniform(-.038, .038, n), g.uniform(-.055, .055, n), g.uniform(.008, .034, n)]; R = np.stack([rotm('z', g.random() * 360) @ rotm('x', g.normal() * 40) for _ in range(n)]); return b + arr(soft(st, .036, .020, .012, .005, .006, 'crust', n=1, k=1), R, P, None, hc(st, '#cf9c58') * 1.9 * g.uniform(.8, 1.15, (n, 1))) + ringt(st, .012, .003, 'rubber', 9, 4, ax='y').tint((.9, .2, .15) if False else (1, 1, 1)).mv(0, -.078, .024)
def gasbottle(st, seed=0, c='#4f6f4a', hose=None):
    """15 kg gas cylinder: two pressed halves with a weld bead, foot ring with drain holes, round guard with two hand holes at the top, brass valve with hand wheel, regulator; paint scraped to the primer where it is rolled and carried. hose = end point of the orange hose"""
    H = st.k == 'H'; g = RG(seed + 90); n = st.n(40, 12); cc = hc(st, c, '#4a4432'); R = .152; pr = [(.0008, .040), (.060, .044), (.105, .062), (.136, .095), (.150, .135), (R, .165), (R, .262), (.1545, .268), (.1545, .276), (R, .282), (R, .385), (.150, .415), (.136, .455), (.105, .488), (.060, .506), (.022, .510)]
    if st.lod: return join([lathe([(.13, 0), (.13, .05), (R, .15), (R, .39), (.105, .488), (.03, .51)], n, 'metal', 0, False), lathe([(.098, .48), (.098, .60), (.092, .60), (.092, .48)], n, 'metal', 0, False)]).tint(cc) + cyl(.02, .015, .06, 9, .003, 'oldbrass').mv(0, 0, .51)
    def ring(r0, r1, z0, z1, gaps):                                             # sheet-steel ring with slots: angles where a slot runs from zs to ze
        a = np.linspace(0, 2 * pi, n * 2 + 1); o_ = []; zz = [z0, z0 + (z1 - z0) * .30, z0 + (z1 - z0) * .72, z1]; mid_ = (a[1:] + a[:-1]) / 2; op = np.zeros(len(mid_), bool)
        for c_, w_ in gaps: op |= np.abs((mid_ - c_ + pi) % (2 * pi) - pi) < w_ / 2
        for rr_, s in ((lambda z: r0 + (r1 - r0) * (z - z0) / (z1 - z0), 1), (lambda z: r0 - .0035 + (r1 - r0) * (z - z0) / (z1 - z0), -1)):
            for j in range(3): P = np.stack([np.stack([rr_(z) * cos(a), rr_(z) * sin(a), np.full(len(a), z)], 1) for z in (zz[j], zz[j + 1])], 1); q = grid(P, 'metal'); q = agree(q, P * [s, s, 0]) ; o_.append(q if j != 1 else q.cp(f=q.f[~op], uv=q.uv[~op], m=q.m[~op]))
        o_ += [ringt(st, r1 - .001, .0042, 'metal', n, 6).mv(0, 0, z1)]
        for c_, w_ in gaps:                                                    # rolled rim of the slot
            b = np.linspace(c_ - w_ / 2, c_ + w_ / 2, 7); rm = lambda z: r0 - .002 + (r1 - r0) * (z - z0) / (z1 - z0); o_.append(wire(np.r_[[(rm(zz[1]) * cos(t), rm(zz[1]) * sin(t), zz[1]) for t in b], [(rm(zz[2]) * cos(t), rm(zz[2]) * sin(t), zz[2]) for t in b[::-1]]], .0030, 5, 'metal', closed=True))
        return join(o_)
    body = join([outward(lathe(pr, n, 'metal', 0, False)), ring(.128, .126, 0, .075, [(k * pi / 2 + .4, .30) for k in range(4)]), ring(.100, .104, .478, .610, [(-pi / 2, 1.05), (pi / 2, 1.05), (0, .42)])]); v = body.v; z = v[:, 2]; n1, n2 = vnoise(v * [16, 16, 9], 1, seed + 5, 3), vnoise(v * [42, 42, 5], 1, seed + 6, 2); wear = np.clip(1.5 * np.exp(-np.minimum.reduce([np.abs(z - .272), np.abs(z - .165) * 1.4, np.abs(z - .39) * 1.2, np.abs(z - .610) * .8, np.abs(z - .075)]) / .020) * (n1 + .28) + np.clip(n2 - .22, 0, 1) * 1.6, 0, 1) * st.pick(.85, 1., 0); d = np.clip(.65 * np.exp(-z / .10) + .3 * n1, 0, .8) * st.pick(.7, 1, 0); body = body.cp(c=(cc[None] * (1 + .10 * n1[:, None]) * (1 - wear[:, None]) + A3([st.pick((.40, .22, .15), (.20, .10, .05), (1, 1, 1))]) * wear[:, None]) * (1 - d[:, None] * .55) + A3([[.16, .13, .10]]) * d[:, None] * .4)
    br = 'oldbrass'; o = [body, cyl(.021, .019, .022, 16, .002, br).mv(0, 0, .508), cyl(.0125, .0125, .052, 14, .002, br).mv(0, 0, .528), cyl(.0095, .0095, .040, 12, .0015, br).rot('y', 90).mv(-.045, 0, .552), rod(st, (0, 0, .578), (0, 0, .600), .0045, 'steel', 8), ringt(st, .0215, .0042, 'plastic', 22, 7).mv(0, 0, .598).tint((.10, .10, .11))] + [rod(st, (0, 0, .598), (.0205 * cos(a), .0205 * sin(a), .598), .0032, 'plastic', 6).tint((.10, .10, .11)) for a in (0, 2.09, 4.19)]
    o += [cyl(.029, .029, .015, 20, .003, 'metal').rot('y', 90).mv(-.062, 0, .552).tint(hc(st, '#b9bdc0')), cyl(.018, .018, .020, 16, .003, 'metal').mv(-.055, 0, .562).tint(hc(st, '#a8302a')), cyl(.0065, .0065, .028, 10, .001, br).mv(-.056, 0, .515)]
    q = card('khaoniao', .085).tint((.0, .0, .0)) if False else bx(st, .085, .0015, .055, .0005, 'plastic').tint(hc(st, '#d9d4c0')).mv(0, -R - .0006, .335); o.append(q); o += [bx(st, w_, .0018, .0045, 0, 'plastic').tint(hc(st, '#3a4a5a')).mv(x_, -R - .0008, z_) for w_, x_, z_ in ((.060, 0, .352), (.045, -.006, .340), (.052, 0, .328), (.030, -.012, .316))]
    if hose is not None: e = A3(hose, float); o.append(wire(catmull(A3([(-.056, 0, .516), (-.066, -.004, .470), (-.150, -.05, .455), (-.205, -.09, .30), (-.24, -.12, .06), e * [.45, .45, 0] + [-.05, -.05, .011], e * [.85, .85, 0] + [0, 0, .013], e * [1, 1, .4], e]), 6), .0065, 8, 'plastic').tint(hc(st, '#d2691e')))
    return join(o)
def coolbox(st):
    """the red ice box of the stall, with lid, label, handles and dirt"""
    from .b_city import icebox
    return icebox(st, 'drinks', '#c8452f', 3, .60, .40, .40)
def melon2(st, seed=0):
    """water melon: dark green with ragged darker bands from pole to pole, a pale patch where it lay, dry stalk"""
    p = outward(lathe(A_.egg(.118, .27, 0, 13 if not st.lod else 7), st.n(30, 9), 'rind', 0, False).mv(0, 0, -.135)); v = p.v; a = np.arctan2(v[:, 1], v[:, 0]); s = np.clip(sin(a * 9 + 1.1 * vnoise(v * [30, 30, 18], 1, seed, 3)) * 1.4 + .35, 0, 1)[:, None]; c = hc(st, '#3f6a30') * (1 - s) + hc(st, '#14301a') * s; y = np.clip((-v[:, 1:2] - .085) / .03, 0, 1); c = c * (1 - .7 * y) + hc(st, '#a89a4c') * .7 * y; p = p.cp(c=c * (.9 + .2 * vnoise(v * 14, 1, seed + 3, 2)[:, None])); return p + wire([(0, 0, .132), (.004, 0, .150), (.016, .004, .160)], [.005, .0035, .004], 5, 'bark')
@asset('StallFruit', M_, 'แผงผลไม้')
def stallfruit(st):
    """photo Warorot: heaps on round plastic baskets and foam trays over a cloth, crates of longan and cabbage, pumpkins and water melons on a blue tarpaulin on the road (December: no durian), cards on sticks, spring scale, bananas hung from the tent bar"""
    H = st.k == 'H'; g = RG(611); o = [tent(st, 2.4, 1.75, '#3f7a5c', 2.02, 2.62, .20, 2).mv(0, .16, 0)]; F = lambda k, lo=True: fruit(st, k, lo); T = .66; TW, TD = 2.12, .92; yy = .02
    o.append(clothtable(st, TW, TD, T, '#35558a', .50, seed=1).mv(0, yy, 0)); o += [clothtable(st, TW - .06, .34, T + .18, '#35558a', .19, seed=2, legs=False).mv(0, yy + .27, 0)]
    # what is ripe in the cool season: strawberries of Samoeng, honey tangerines of Fang, longan, guava; cabbages and tomatoes of the hills
    bc = ('#b0362c', '#2f62a0', '#3d8a52', '#b0362c', '#2f62a0'); fr = [('tangerine', .058, .070, None), ('longan', .075, .05, None), ('orange', .066, .075, None), ('strawberry', .031, .045, None), ('guava', .074, .060, None)]; cr = ('p_orange', 'p_longan', None, 'p_straw', None)
    for i, (k, sp, hh, fc) in enumerate(fr):
        x = -.84 + .42 * i
        if k == 'strawberry': o += [strawbox(st, 40 + 4 * r_ + j).rot('x', 9).rot('z', g.normal() * 3).mv(x + (j - 1) * .125, yy - .335 + .125 * r_, T + .012 + .020 * r_ + .052 * v_) for v_ in range(2) for r_ in range(3) for j in range(3) if not (v_ and (r_ == 0 or (r_ + j) % 3 == 0)) and not (H and (r_ + j + v_) % 2)]
        else: b = pbasket(st, .185, .085, bc[i]); q = heap(st, F(k) if k != 'longan' else longan(st, 12, i), .150, sp, hh, i, True if k in ('longan',) else fc).mv(0, 0, .040); o.append((b + q).rot('x', 9).mv(x, yy - .24, T + .035))
        if not (H and i in (1, 3)): o.append(notecard(st, cr[i], .125, .16, i).mv(x + .06, yy - .16, T + .08) if cr[i] else pricecard(st, 'orange' if k == 'orange' else 'b100', .115, .15, i).mv(x + .06, yy - .16, T + .08))
    for i, (k, sp, fc, n) in enumerate((('orange', .066, None, 0), ('tangerine', .058, None, 0), ('guava', .074, None, 0), ('tomato', .060, None, 0), ('lime', .050, None, 0), ('strawberry', .032, None, 0))):
        x = -.86 + .344 * i; q = foamtray(st, .325, .27, .060); o.append((q + pile(st, F(k), .29, .23, sp, 2 if not H else 1, i + 7, face=fc).mv(0, 0, .012)).rot('x', 12).mv(x, yy + .27, T + .205)) if not (H and i in (2, 5)) else None
    if not H: o.append(pricecard(st, 'b20', .10, .13, 9).mv(.52, yy + .30, T + .24)); o.append(notecard(st, 'p_tomato', .12, .13, 12).mv(.10, yy + .30, T + .24))
    tarp = np.stack(np.meshgrid(np.linspace(-1.12, 1.12, 15 if not st.lod else 4), np.linspace(-1.02, -.52, 6 if not st.lod else 2), indexing='ij'), -1); zt = .006 + .006 * vnoise(np.stack([tarp[..., 0] * 5, tarp[..., 1] * 5, 0 * tarp[..., 0]], -1).reshape(-1, 3), 1, 3, 2).reshape(tarp.shape[:2]); o.append(sheet2(np.concatenate([tarp, np.maximum(zt, .003)[..., None]], -1), 'tentfab', hc(st, '#2f6fae'), uv=tarp))
    MP = [(.30, -.86, 0), (.60, -.88, 0), (.90, -.86, 0), (.45, -.66, 0), (.76, -.66, 0), (.46, -.77, .20), (.76, -.78, .20)]
    for i, (x, c) in enumerate(((-.90, '#2f62a0'), (-.42, '#b0362c'))):          # two crates on the tarpaulin: longan on the twig, cabbages; a pumpkin beside them
        cr_ = A_.crate_(st, .44, .34, .20, hc(st, c)).rot('z', (4, -5)[i]).mv(x, -.76, .008); fl = [longan(st, 13, 50 + j).sc(1.15, 1.15, 1).rot('z', 47 * j).mv(x + (j % 3 - 1) * .128, -.76 + (j // 3 - 1) * .100, .150 + .022 * (j % 3 == 1)) for j in range(9)] + [bx(st, .40, .30, .13, 0, 'cloth', base=True).tint(hc(st, '#6f5436')).mv(x, -.76, .02)] if i == 0 else [F('cabbage').sc(.92).rot('x', 20 * sin(j * 5)).rot('z', 70 * j).mv(x + (j % 3 - 1) * .135, -.76 + (j // 3 % 2 - .5) * .15, .10 + (.085 if j > 5 else 0)) for j in range(6 if H else 6)] + ([F('cabbage').sc(.86).rot('z', 40 + 90 * j).mv(x - .06 + .13 * j, -.76, .195) for j in range(2)] if not H else [])
        if H: fl = fl[:len(fl) // 2]
        o += [cr_] + fl
    o += [rest(fruit(st, 'pumpkin', st.lod > 0).rot('z', 30)).mv(-.04, -.68, .008)] + ([rest(fruit(st, 'pumpkin', st.lod > 0).sc(.88).rot('x', 12).rot('z', 80)).mv(.14, -.90, .008)] if not H else [])
    for i, (x, y, z) in enumerate(MP[:(7 if not H else 2)]): o.append(rest(melon2(st, i).rot('z', 60. * i).rot('y', 84 + 9 * sin(i * 2)).rot('z', 80 + 37 * sin(i * 5))).mv(x, y, z + .008))
    if not H: o += [notecard(st, k, .15, .30, 5 + i).mv(x, y, .02) for i, (k, x, y) in enumerate((('p_longan', -.90, -.62), ('p_cabbage', -.40, -.58), ('p_pumpkin', .10, -.58), ('p_melon', .72, -.56)))]
    o.append(bamboo(st, (-1.14, -.40, 1.80), (1.14, -.40, 1.80), .016, seed=6, m='drybamboo')); 
    for i, x in enumerate((-.98, -.74, .74, .98)):
        if H and i in (1, 2): continue
        b = F('banana', st.lod > 0).sc(1.12, 1.12, 1.12); o += [wire([(x, -.40, 1.79), (x, -.40, 1.66)], .002, 4, 'cottoncloth').tint((.8, .72, .5)), b.rot('z', i * 70).mv(x, -.40, 1.62)]
    sc_ = join([ringt(st, .017, .003, 'steel', 12, 5, ax='y').mv(0, 0, .30), rod(st, (0, 0, .24), (0, 0, .29), .004, 'steel', 6), cyl(.085, .085, .030, 26, .004, 'plastic').rot('x', 90).mv(0, .015, .155).tint(hc(st, '#c9472e')), cyl(.074, .074, .002, 24, 0, 'plastic').rot('x', 90).mv(0, -.015, .155).tint((.92, .92, .88)), bx(st, .004, .002, .060, 0, 'rubber').mv(.012, -.019, .178).rot('y', 0), rod(st, (0, 0, .07), (0, 0, .02), .004, 'steel', 6), rod(st, (-.12, 0, .02), (.12, 0, .02), .003, 'steel', 6)] + [wire([(s * .12, 0, .02), (cos(a) * .13, sin(a) * .13, -.20)], .0012, 3, 'steel') for s, a in ((-1, 2.4), (-1, 3.9), (1, .7), (1, -.7))] + [outward(turned(st, [(.05, -.225), (.11, -.215), (.132, -.20)], 'ststeel', 0, 26)), outward(turned(st, [(.002, -.223), (.05, -.223), (.11, -.213), (.131, -.199)], 'ststeel', 0, 26), True)]); o.append(sc_.mv(.36, -.42, 1.49)) if not H else None
    bn = 'b_fruit'; o.append(signboard(st, bn, .98, -.10, -.800, 1.85, 0 if not H else -7)); o.append(bulbs(st, [(-1.10, -.36, 1.90), (-.4, -.38, 1.74), (.4, -.38, 1.74), (1.10, -.36, 1.90)], 4, seed=2)); o.append(A_.stool_(st, hc(st, '#2f7a4a')).mv(.62, .84, 0)); return fin(st, join([a for a in o if a is not None]) + tuft(st, 1.3, 70, .28, 61).sc(1, .7, 1), 62, .008, (0, 2), .8, .8)
# ------------------------------------------------------------------ flowers
def stems(st, n, h, r, spread, seed, base=(0, 0, 0), lean=(0, 0)):
    g = RG(seed); a = g.random(n) * 6.28; q = np.sqrt(g.random(n)); b = np.stack([cos(a) * q * r * .45, sin(a) * q * r * .45, 0 * a], 1) + base; hh = h * (.86 + .22 * g.random(n)) * (1 - .10 * q); t = np.stack([cos(a) * q * spread + lean[0] * hh, sin(a) * q * spread + lean[1] * hh, hh], 1) + base; return b, t
def cutflowers(st, cell, tint, n=22, h=.55, r=.07, spread=.15, hr=.035, seed=0, base=(0, 0, 0), lean=(0, 0), leafy=6, kind=0):
    """bunch of cut flowers standing in a bucket: stems, leaves, heads looking up and out. kind 1: orchid sprays, 2: lotus buds"""
    n = max(4, n // (1, 2, 4)[st.lod]); b, t = stems(st, n, h, r, spread, seed, base, lean); g = RG(seed + 3); H = st.k == 'H'; o = []; gc = hc(st, '#5f8a3e', '#4a4028'); d = nz(t - b)
    if H: t = t + np.c_[d[:, :2] * .10, -.12 * g.random(n)]
    if st.lod < 2: o += [wire([b[i], (b[i] + t[i]) / 2 + d[i] * [.02, .02, 0], t[i]], .0028 if kind != 2 else .0040, 3, 'banstem', cap=False).tint(gc * g.uniform(.8, 1.1)) for i in range(n)]
    out = nz((t - b) * [1.6, 1.6, .55] + g.normal(size=(n, 3)) * .10); 
    if kind == 1:                                                              # sprays: florets along the upper third
        P, N, C = [], [], []
        for i in range(n):
            for j in range(7 // (1, 1, 2)[st.lod]): f = 1 - j * .058; s = (-1) ** j; sd = nz(np.cross(d[i], (0, 0, 1)) + 1e-6); P.append(b[i] + (t[i] - b[i]) * f + sd * s * .018 + d[i] * [.02, .02, 0]); N.append(sd * s * .7 + out[i] + [0, -.3, -.1]); C.append(.8 + .25 * f)
        o.append(bloom(st, P, A3(N), hr, cell, tint, seed, .18, 8, .2, up=(0, 0, 1)))
    elif kind == 2:
        bud = lathe([(.004, 0), (.016, .008), (.021, .024), (.017, .046), (.007, .064), (.0008, .070)], max(6, st.n(9)), 'cottoncloth', 0, False); M = np.stack([frame(q) for q in nz(d + g.normal(size=(n, 3)) * .08)]); o.append(arr(bud, M, t, np.full((n, 3), hr / .021), (hexc(tint) if isinstance(tint, str) else A3(tint)) * g.uniform(.8, 1.15, (n, 1)) * (.5 if H else 1)))
    else:
        o.append(bloom(st, t, out, hr, cell, tint, seed, .45, 8, .22)); o.append(bloom(st, t - out * hr * .30, out, hr * .55, 15, (.8, .95, .7), seed + 1, -.2, 6, .1)) if not st.lod and hr > .02 else None
    m = leafy * 3 // (1, 2, 4)[st.lod]
    if m: a = g.random(m) * 6.28; f = g.uniform(.45, .92, m); P = A3(base) + np.c_[cos(a) * spread * f * .95, sin(a) * spread * f * .95, h * f] + np.c_[lean[0] * h * f, lean[1] * h * f, 0 * f]; o.append(arr(blade(.11, .030, .5, 'tongleaf', 3 if not st.lod else 2, .2, t=.0012), rots('z', np.degrees(a)) @ rots('y', -48 + g.normal(size=m) * 14), P, np.stack([g.uniform(.7, 1.3, m)] * 3, 1), gc * g.uniform(.7, 1.25, (m, 1)) * 1.5))
    return join(o)
def garlandloop(st, w, L, c='#d98a1e', r=.021, cell=0, seed=0, tassel=True, sp=.92):
    """marigold garland hanging in a long loop from the origin"""
    g = RG(seed + 77); per = 2 * L; n = max(6, int(per / (r * 2 * sp)) // (1, 2, 4)[st.lod]); t = (np.arange(n) + .5) / n; x = w / 2 * sin(2 * pi * t) * np.minimum(1, 1.4 * sin(pi * t) + .15); z = -L * (1 - np.abs(2 * t - 1) ** 1.0) * (1 - .04 * cos(2 * pi * t)); z = np.where(np.abs(2 * t - 1) < .12, z + .10 * L * (.12 - np.abs(2 * t - 1)), z); P = np.stack([x, .004 * g.normal(size=n), z], 1); T = np.gradient(P, axis=0); N = nz(np.cross(T, (0, 1, 0)) * np.where(np.arange(n) % 3 == 0, 1, np.where(np.arange(n) % 3 == 1, -1, 0))[:, None] + A3([0, -1, 0]) * np.where(np.arange(n) % 3 == 2, 1.3, .5)[:, None]); s = r * (1, 1.6, 2.8)[st.lod]; o = [bloom(st, P + N * r * .15, N, s, cell, c, seed, .75, 7, .3), bloom(st, P - A3([0, -1, 0]) * r * .2, A3([0, 1., 0]), s, cell, c, seed + 1, .7, 7, .4)] if st.lod < 2 else [bloom(st, P, N, s, cell, c, seed, .7, 6, .3)]
    if tassel and st.lod < 2: q = P[np.argmin(P[:, 2])]; o += [bloom(st, [q - [0, .004, .022 * (i + 1)] for i in range(2)], (0, -1, -.4), r * .8, 7, '#a8262a', seed + 2, .6, 8, .2), wire([q, q - [0, 0, .10]], .002, 4, 'cottoncloth').tint((.8, .75, .6)), bloom(st, [q - [0, 0, .085]], (0, -.5, -1), r * 1.0, 5, None, seed + 3, .3, 8, .2)]
    return join(o)
def pail(st, r=.13, h=.27, c='#23282c', water=True): 
    cc = hc(st, c); o = [outward(turned(st, [(r * .78, 0), (r * .80, .006), (r, h - .014), (r * 1.05, h - .012), (r * 1.05, h)], 'plastic', 0, 28)), outward(turned(st, [(r * .76, .02), (r * .97, h)], 'plastic', 0, 28), True), agree(grid(np.stack([ringp(29, r * .97, h, 0, 360 * 29 / 28), ringp(29, r * 1.05, h, 0, 360 * 29 / 28)], 1), 'plastic'), (0, 0, 1.))]; return join(o).tint(cc) + (cyl(r * .93, r * .93, .003, st.n(20, 8), 0, 'water').mv(0, 0, h * .72) if water else Part())
def heads_(st, P, N, r, cell, tint, seed=0, dome=.6, n=7, jit=.25):
    """many flower heads cheaply: one bent disc each"""
    P = A3(P, float).reshape(-1, 3); N = np.broadcast_to(A3(N, float), P.shape); g = RG(seed + 91); n = max(5, st.n(n, 5)); a = 2 * pi * np.arange(n) / n
    def disc(r0, z0, z1, ph): q = [np.stack([cos(a + ph) * r * r0, sin(a + ph) * r * r0, np.full(n, z)], 1) for r, z in ((.02, z0), (1., z1))]; Q = np.stack(q, 1); uv = fl_uv(cell, Q[..., 0] / r0, Q[..., 1] / r0); d = grid(Q, 'propflower', np.concatenate([uv, uv[:1]]), wu=True); return d if normals(d)[:, 2].sum() > 0 else d.flip()
    d = disc(1., dome * .55, 0., 0.)                                              # two ragged layers: the cut petal edges make the fluff
    if not st.lod: d = d.tint((.86, .82, .78)) + disc(.70, dome * 1.0, dome * .52, .45)
    M = np.stack([frame(nz(q) + g.normal(size=3) * jit) @ rotm('z', g.random() * 360) for q in N]); t = np.broadcast_to(A3(tint, float), P.shape) * st.pick(1.32, 1., 1.) * g.uniform(.84, 1.12, (len(P), 1)) * (1 + (g.random((len(P), 3)) - .5) * .08); s = np.broadcast_to(r, (len(P),)) * g.uniform(.85, 1.12, len(P)); return arr(d, M, P, np.stack([s] * 3, 1), t)
def flowerheap(st, W=.58, D_=.40, h=.15, c='#f28c12', seed=0, bh=.12, r=.027, cell=0, box=True):
    """loose marigold heads heaped high in a white foam box, foot at z=0"""
    g = RG(seed + 210); H = st.k == 'H'; o = [foamtray(st, W, D_, bh)] if box else []; cc = hc(st, c, '#5a4326'); z0 = bh - .015; f = lambda x, y: z0 + h * np.clip((1 - np.abs(2 * x / W) ** 2.6) * (1 - np.abs(2 * y / D_) ** 2.6), 0, 1) ** .85 * (1 + .16 * vnoise(np.stack([np.ravel(x) * 9, np.ravel(y) * 9, 0 * np.ravel(x)], 1), 1, seed, 2).reshape(np.shape(x))) * (1 if not H else .45)
    nx, ny = (11, 9) if not st.lod else (6, 5) if st.lod == 1 else (4, 4); X, Y = np.meshgrid(np.linspace(-W / 2 + .012, W / 2 - .012, nx), np.linspace(-D_ / 2 + .012, D_ / 2 - .012, ny), indexing='ij'); o.append(agree(grid(np.stack([X, Y, f(X, Y) - r * .50], -1), 'cottoncloth'), (0, 0, 1.)).tint(cc * A3([.50, .38, .30])))
    sp = r * 1.57 * (1, 1.7, 3.0)[st.lod]; ax_ = np.arange(-W / 2 + r * .7, W / 2 - r * .5, sp); ay = np.arange(-D_ / 2 + r * .7, D_ / 2 - r * .5, sp * .88); X, Y = np.meshgrid(ax_, ay, indexing='ij'); X = X + (np.arange(len(ay)) % 2)[None] * sp / 2; P = np.stack([X, Y], -1).reshape(-1, 2) + g.normal(size=(X.size, 2)) * sp * .14; P = P[(np.abs(P[:, 0]) < W / 2 - r * .3) & (np.abs(P[:, 1]) < D_ / 2 - r * .3)]
    if H: P = P[g.random(len(P)) > .3]
    e = .004; z = f(P[:, 0], P[:, 1]); nn = np.stack([-(f(P[:, 0] + e, P[:, 1]) - z) / e * .75, -(f(P[:, 0], P[:, 1] + e) - z) / e * .75, np.ones(len(P))], 1); nn = nz(nn) + g.normal(size=nn.shape) * .28; o.append(heads_(st, np.c_[P, z - r * .12], nn, r * (1, 1.6, 2.7)[st.lod], cell, cc, seed, .72)); return join(o)
def malai(st, L, c, r=.024, cell=0, seed=0):
    """thick garland of whole marigold heads strung close, doubled over the rail; hangs from the origin"""
    g = RG(seed + 77); o = []
    for s in (-1, 1): 
        n = max(3, int(L / (r * .98)) // (1, 2, 3)[st.lod]); z = -(np.arange(n) + .5) / n * L; P = np.stack([s * r * .80 + .003 * g.normal(size=n), .004 * g.normal(size=n), z], 1); k = (1, 1.35, 2.2)[st.lod]
        for a in ((-150, -30, 90) if not st.lod else (-90,)): d = A3([cos(math.radians(a)), sin(math.radians(a)), -.12]); o.append(heads_(st, P + d * r * .30, d, r * k, cell, hc(st, c, '#6a4c26'), seed + a % 7, .78, 6, .16))
    return join(o)
def ribbonmalai(st, L, c='#d8307c', seed=0):
    """string of white jasmine with a red rose and a sheaf of satin ribbon tails"""
    g = RG(seed + 13); n = 15 // (1, 2, 4)[st.lod]; t = (np.arange(n) + .5) / n * 2 * pi; w, h = .036, .070; P = np.stack([w * sin(t), 0 * t, -h + h * cos(t)], 1); o = [heads_(st, P, np.stack([sin(t) * .5, -1 + 0 * t, cos(t) * .3], 1), .015 * (1, 1.5, 2.4)[st.lod], 11, hc(st, '#f4f1e6', '#7a6f55'), seed, .8, 6, .2), heads_(st, [(0, -.010, -2 * h - .006)], (0, -1, -.1), .021, 3, hc(st, '#b8202c', '#4a2a22'), seed + 1, .7, 9, .05)]; cc = hc(st, c, '#6a4a4c')
    for i in range(7 if not st.lod else 3):
        k = 7 if not st.lod else 3; u = np.linspace(0, 1, k); x0 = (i - 3) * .0055 if not st.lod else (i - 1) * .012; ln = L * g.uniform(.78, 1.05); wd = .0062 if not st.lod else .012; cx = x0 * (1 + 1.7 * u) + .006 * sin(u * 5 + i * 2); cy = -.004 + (i % 3 - 1) * .007 * u + .006 * sin(u * 6 + i); th_ = .5 * sin(u * 4 + i * 1.3); P = np.stack([np.stack([cx + s * wd * cos(th_), cy + s * wd * sin(th_), -2 * h - .012 - u * ln], 1) for s in (-1, 1)], 1); o.append(grid(P, 'cottoncloth').tint(cc * g.uniform(.82, 1.18)))
    return join(o)
def filmbunch(st, cell, c, seed=0, n=9, r=.030, h=.40, R=.075, green=True):
    """shop bunch: heads close together in a dome, stems tied below, a cone of clear film round it; foot at z=0, stands upright"""
    g = RG(seed + 301); H = st.k == 'H'; m = max(3, n // (1, 2, 3)[st.lod]); i = np.arange(m) + .5; q = np.sqrt(i / m) * R; a = i * 2.39996 + seed; P = np.stack([cos(a) * q, sin(a) * q, h - .55 * q + .016 * g.normal(size=m) - (.07 * g.random(m) if H else 0)], 1); cc = hc(st, c) if c else A3([1, 1, 1.]) * st.pick(1, .5, 1)
    if H: cc = cc * .4 + A3([.22, .16, .10])
    N = np.stack([cos(a) * q / R * 1.1, sin(a) * q / R * 1.1, 1 + 0 * a], 1); o = [heads_(st, P, N, r * (1, 1.45, 1.8)[st.lod], cell, cc, seed, .42, 8, .16)]; gc = hc(st, '#4f7a34', '#4a4028'); tie = A3([0, 0, h * .34])
    k = 6 if not st.lod else 1; pick = np.linspace(0, m - 1, k).astype(int); o += [wire([(cos(b) * .013, sin(b) * .013, 0), tie + [cos(b) * .008, sin(b) * .008, 0], P[p] - N[p] * r * .3], .0042 if not st.lod else .013, 3, 'banstem', cap=False).tint(gc * g.uniform(.75, 1.1)) for p, b in zip(pick, g.random(k) * 6.28)]
    if green and st.lod < 2: k = 9 if not st.lod else 3; b = np.arange(k) * 2.4 + seed; rr = R * (.45 + .5 * g.random(k)); o.append(heads_(st, np.stack([cos(b) * rr, sin(b) * rr, h - .075 - .11 * g.random(k)], 1), np.stack([cos(b), sin(b), .55 + 0 * b], 1), .050, 15, hc(st, '#c8d8b8', '#6a6040') * .8, seed + 4, .5, 6, .3))
    if st.lod < 2: na = 19 if not st.lod else 7; aa = np.linspace(0, 2 * pi, na); pl = .075 * (np.arange(na) % 2 * 2 - 1); W = np.stack([np.stack([cos(aa) * rr * (1 + pl * f), sin(aa) * rr * (1 + pl * f), zz + .018 * sin(aa * 2 + seed) * (zz > h * .8)], 1) for rr, zz, f in ((.020, h * .30, .5), (R * .80, h * .66, 1.), (R * 1.20, h * .97, 1.5))], 1); o += [film(W, seed), ringt(st, .0175, .0030, 'plastic', 8, 4).tint(hc(st, '#c23a2a')).mv(0, 0, h * .34)]
    return join(o)
@asset('StallFlowers', M_, 'แผงดอกไม้กาดหลวง')
def stallflowers(st):
    """photo Ton Lamyai / Warorot flower market: marigolds in high heaps in white foam boxes on table and ground, thick garlands and ribbon malai side by side on the rail, film-wrapped bunches in buckets, two plain umbrellas"""
    H = st.k == 'H'; g = RG(621); o = []; o.append(umbrella8(st, 1.16, 2.02, '#3a6ea8', 8, .11, 4).mv(-.62, .28, 0)) if not H else o.append(umbrella8(st, 1.16, 2.00, '#3a6ea8', 8, .11, 4).rot('x', 7).mv(-.62, .16, 0)); o.append(umbrella8(st, 1.10, 2.16, '#c4962e', 8, .11, 6).mv(.78, .36, 0)); T = .70
    o.append(clothtable(st, 1.72, .60, T, '#2f6a56', .52, seed=3).mv(-.28, -.10, 0))
    for i, (x, w, c, cell) in enumerate(((-.92, .40, '#f28c12', 0), (-.49, .40, '#f7bd22', 0), (-.06, .40, '#f28c12', 0), (.34, .34, '#f0ece0', 11))):      # on the table, tipped to the buyer
        if H and i in (1,): continue
        o.append(flowerheap(st, w, .30, .105 if cell == 0 else .06, c, 20 + i, .075, .025 if cell == 0 else .021, cell).rot('x', 7).mv(x, -.24, T + .020))
    for i, (x, y, z, w, d, c, a) in enumerate(((-.93, -.74, 0, .58, .40, '#f28c12', 4), (-.28, -.78, 0, .60, .42, '#ee7f0e', -3), (.36, -.70, .20, .56, .38, '#f7bd22', 5))):                       # on the ground in front, the last one on a crate
        o.append(flowerheap(st, w, d, .165, c, 40 + i, .12, .028).rot('x', 5).rot('z', a).mv(x, y, z + .018))
        if z: o.append(foamtray(st, w * .92, d * .92, z, hc(st, '#dfe4e6')).rot('z', a).mv(x, y, 0))
    if not H: o += [pricecard(st, 'b20', .10, .11, 1).mv(-.70, -.20, T + .15), pricecard(st, 'b100', .10, .13, 2).mv(.14, -.20, T + .15), pricecard(st, 'b20', .10, .11, 3).mv(-.60, -.74, .18)]
    B = [(1, '#f0c62e', .034), (3, '#c4243c', .029), (1, '#f2efe6', .034), (10, None, .036), (7, '#e08cac', .027), (14, '#f4f2ea', .046), (1, '#d668a8', .034), (2, None, .034), (3, '#e8dcb0', .029), (1, '#8fbf3a', .032), (4, None, .032), (7, '#c4243c', .027)]      # cell colour head radius
    K_ = [(-1.02, .10, T, .095, .20, 2), (-.77, .12, T, .095, .20, 2), (-.52, .10, T, .095, .20, 2), (-.27, .12, T, .095, .20, 2), (-.02, .10, T, .095, .20, 2), (.24, .12, T, .095, .20, 2), (.86, -.72, 0, .130, .27, 3), (1.18, -.66, 0, .130, .27, 3), (.78, -.30, 0, .140, .30, 3), (1.12, -.26, 0, .140, .30, 4), (.88, .10, 0, .140, .30, 4), (1.24, .12, 0, .140, .30, 3)]; pc = ('#22272b', '#2f62a0', '#8f9396')
    for i, (x, y, z, r, h, m) in enumerate(K_):
        if not (H and i in (3, 8)): o.append(pail(st, r, h, pc[(i * 2) % 3]).mv(x, y, z))
        for j in range(m):
            if H and g.random() < .45: continue
            a = 2 * pi * j / m + i * .8 + .3; cell, c, hr = B[(i * 5 + (j if i % 3 == 2 else 0) * 4 + i // 3) % 12]; lh = h + .19 + .05 * g.random() + (.12 if y > -.1 and z == 0 else 0); o.append(filmbunch(st, cell, c, i * 5 + j, 7, hr * 1.42, lh, .078 if z else .096).rot('x', 11 + 9 * H).rot('z', math.degrees(a) + 90).mv(x + cos(a) * r * .30, y + sin(a) * r * .30, z + .03))
    rl = 1.74; o.append(bamboo(st, (-1.20, -.42, rl), (.62, -.42, rl), .014, seed=3, m='drybamboo')); o += [bamboo(st, (x, y, 0), (x, y, rl + .02), .015, seed=8 + i, m='drybamboo') for i, (x, y) in enumerate(((-1.18, -.405), (.60, -.405)))]
    x = -1.11; i = 0
    while x < .56:                                                              # rail: close together, orange, yellow, ribbons
        k = 'oorroyrroorryyrr'[i % 16]; i += 1
        if H and g.random() < .55: x += .10; continue
        if k == 'r': o.append(ribbonmalai(st, g.uniform(.20, .27), ('#d8307c', '#d8307c', '#b03aa0')[i % 3], i).mv(x, -.437, rl + .010)); x += .080
        else: o.append(malai(st, g.uniform(.30, .40), '#f28c12' if k == 'o' else '#f9c42c', .0225, 0, i).mv(x + .010, -.42, rl + .012)); x += .098
    o.append(A_.stool_(st, hc(st, '#b3261f')).mv(.28, .52, 0)); o.append(bulbs(st, [(-1.18, -.44, 1.80), (-.3, -.46, 1.82), (.58, -.44, 1.80)], 3, seed=3)) if not H else None
    return fin(st, join([a for a in o if a is not None]) + tuft(st, 1.3, 70, .28, 62).sc(1, .7, 1), 63, .008, (0, 2), .8, .8)
# ------------------------------------------------------------------ cloth and clothes
def hangcloth(st, W, L, m, c=(1, 1, 1), seed=0, rail=.012, fold=.012, back=.9, u0=0., shift=0.):
    """length of cloth thrown over a rail along x at the origin, front to -y, back part shorter"""
    g = RG(seed + 91); n = 26 // (1, 2, 5)[st.lod]; x = np.linspace(-.5, .5, n + 1); H = st.k == 'H'; ph = g.random() * 6; f = lambda t: fold * (sin(x * W * 34 + ph + 1.4 * sin(x * 7)) + .5 * sin(x * W * 71 + ph)) * min(t * 2.5, 1); r = []; s = []; Lb = L * back
    for t in ([1., .66, .33, .1] if not st.lod else [1.]): r.append(np.stack([x * W * (1 - .03 * t), np.full(n + 1, rail + .004 + .012 * t) + f(t) * .8, np.full(n + 1, -Lb * t)], 1)); s.append(-Lb * t)
    for a in ((30, 90, 150) if not st.lod else (90,)): b = math.radians(a); r.append(np.stack([x * W, np.full(n + 1, cos(b) * (rail + .003)), np.full(n + 1, sin(b) * (rail + .003))], 1)); s.append(b * rail)
    for t in ([.1, .33, .66, 1.] if not st.lod else [1.]): r.append(np.stack([x * W * (1 - .03 * t), -np.full(n + 1, rail + .004 + .014 * t) - f(t), -L * t * (1 + (0 * x if not H else .06 * sin(x * 9 + seed) - .25 * np.clip(vnoise(np.c_[x * 4, 0 * x, 0 * x], 1, seed, 2), 0, 1)))], 1)); s.append(L * t + .04)
    P = np.stack(r, 1); uv = np.stack([np.repeat((x * W + u0)[:, None], P.shape[1], 1), np.repeat(-A3(s)[None], n + 1, 0) + shift], -1); return sheet2(P, m, hc(st, '#ffffff', '#6a6258') * A3(c), up=(0, -1., .02) if False else (0, -1, .3), uv=uv) if False else twoface(P, m, hc(st, '#ffffff', '#6a6258') * A3(c), uv)
def twoface(P, m, c, uv=None, t=.0016):
    N = gnorm(P); a = grid(P + N * t / 2, m, uv); k = 1 if (normals(a) * nz(np.asarray(N.reshape(-1, 3)[:len(a.v)]))).sum() > 0 else -1; a = a if k > 0 else a.flip(); b = grid(P - N * t / 2, m, uv); b = b if (normals(b) * N.reshape(-1, 3)[:len(b.v)]).sum() < 0 else b.flip(); return (a + b).tint(c)
def pleatskirt(st, w0=.24, w1=.52, L=.50, m='hmongcloth', c=(1, 1, 1), n=30, seed=0):
    """Hmong skirt hung flat on the grid: hundreds of narrow pleats fan out from the band; bands run round"""
    n = n // (1, 2, 5)[st.lod]; g = RG(seed); a = np.linspace(-1, 1, 2 * n + 1); z = (np.arange(2 * n + 1) % 2) * 2 - 1; T = A3([0, .15, .5, 1.]) if not st.lod else A3([0, 1.]); P = np.stack([np.stack([a * (w0 + (w1 - w0) * t) / 2, -(.012 + .006 * t) + .0075 * z * (.35 + t) * (st.lod == 0), -L * t * (1 - .06 * a ** 2 * t) + .05 * 0 * a], 1) for t in T], 1); uv = np.stack([np.repeat((a * 1.05)[:, None], len(T), 1), np.repeat(-(T * .42)[None], 2 * n + 1, 0)], -1); o = twoface(P, m, hc(st, '#ffffff', '#6a6258') * A3(c), uv); return o + bx(st, w0 + .02, .018, .035, .004, 'cottoncloth').tint(hc(st, '#1e2333')).mv(0, -.012, .012)
def shirt(st, kind, seed, m, c=(1, 1, 1)): return sw(garment(st, kind, seed, m, c), cloth='cottoncloth', teak='plastic')
def foldstack(st, n, W, D_, seed, ms, h=.026):
    """pile of folded cloth, every edge a round fold"""
    g = RG(seed + 5); o = []; z = 0.
    for i in range(n): m, c = ms[int(g.integers(len(ms)))]; hh = h * g.uniform(.8, 1.3); p = soft(st, W * g.uniform(.94, 1.), D_ * g.uniform(.95, 1.), hh, hh * .42, hh * .45, m, True, 2, 2).tint(hc(st, c) if isinstance(c, str) else hc(st, '#ffffff', '#6a6258') * A3(c)); p = p.cp(uv=p.uv + g.random(2)); o.append(p.rot('z', g.normal() * st.pick(1.6, 6, 0)).mv(g.normal() * .004, g.normal() * .004, z)); z += hh * .97
    return join(o)
def coinhat(st, c, seed=0):
    """hill-tribe cap with bobbles and silver discs"""
    o = [outward(turned(st, [(.088, 0), (.092, .012), (.092, .062)], 'hmongcloth', .21, 28)), outward(turned(st, [(.092, .062), (.080, .100), (.045, .122), (.002, .128)], 'cottoncloth', 0, 28)).tint(hc(st, c)), outward(turned(st, [(.085, 0), (.086, .06)], 'cottoncloth', 0, 24), True).tint((.12, .1, .12))]
    if not st.lod: a = np.arange(16) * 22.5; P = ringp(16, .094, .040); o += [arr(cyl(.0085, .0085, .0012, 9, 0, 'silverplain').rot('x', 90), rots('z', a + 90), P), ball(st, .020, 'cottoncloth', 9).tint(hc(st, '#c23a4e')).mv(0, 0, .134)] + [ball(st, .011, 'cottoncloth', 8).tint(hc(st, ('#d9a43a', '#c23a86', '#3f8a5a')[i % 3])).mv(cos(i * 1.05) * .094, sin(i * 1.05) * .094, .066) for i in range(6)]
    return join(o)
def shoulderbag(st, seed=0, m='hmongcloth', c=(1, 1, 1)):
    p = soft(st, .27, .045, .27, .018, .022, m, n=2, k=2).tint(hc(st, '#ffffff', '#6a6258') * A3(c)); o = [p.mv(0, 0, -.66)]; o.append(twoface(np.stack([np.stack([np.full(9, y), 0 * np.zeros(9)], 1) if False else np.c_[np.interp(np.linspace(0, 1, 9), [0, .5, 1], [-.115, 0, .115]), np.full(9, y), np.interp(np.linspace(0, 1, 9), [0, .44, .5, .56, 1], [-.54, -.03, .0, -.03, -.54])] for y in (-.014, .014)], 1), m, hc(st, '#ffffff', '#6a6258'))); g = RG(seed); o += [ball(st, .014, 'cottoncloth', 8).tint(hc(st, ('#c23a4e', '#d9a43a', '#3f8a5a', '#c23a86', '#e4dccb')[i % 5])).mv(-.115 + .0575 * i, -.022, -.80) for i in range(5)] + [wire([(-.115 + .0575 * i, -.022, -.80), (-.115 + .0575 * i, -.02, -.86)], .004, 4, 'cottoncloth').tint(hc(st, '#c23a4e')) for i in range(5)] if not st.lod else []; return join(o)
@asset('StallClothes', M_, 'แผงผ้าชาวเขา')
def stallclothes(st):
    """Hmong and hill-tribe clothes on the Walking Street: white tent, wire grids at the back and side with pleated skirts, jackets and bags, table with stacks, caps, string of bulbs, more goods on a mat in front"""
    H = st.k == 'H'; g = RG(631); W, D_ = 2.4, 1.75; o = [tent(st, W, D_, '#d9d5c9', 2.05, 2.66, .20, 3).mv(0, .16, 0)]; T = .72; yb = .94
    o.append(wiregrid(st, 2.20, 1.55, .10, .42).mv(0, yb, 0)) if not H else o.append(wiregrid(st, 2.20, 1.55, .10, .42).rot('x', 5).mv(0, yb - .06, 0)); o.append(wiregrid(st, 1.10, 1.30, .10, .62).rot('z', 90).mv(-1.14, .36, 0))
    for i in range(4):
        if H and i == 2: continue
        o.append(pleatskirt(st, .23, .50, .47, 'hmongcloth', ((1, 1, 1), (.85, .9, 1.25), (1.1, .8, .9), (.9, 1.1, .8))[i], seed=i).rot('y', g.normal() * st.pick(1.5, 8, 0)).mv(-.80 + .535 * i, yb - .02, 1.86))
    for i in range(5):
        if H and i in (1, 3): continue
        k = i % 2; o.append((shirt(st, 0, i, ('fabricstripe', 'cottoncloth')[k], hc(st, '#ffffff') if not k else hc(st, ('#23283c', '#7a2430')[i // 2 % 2])) if i % 5 != 4 else shirt(st, 2, i, 'tinjok')).rot('z', g.normal() * 8).sc(.80).mv(-.86 + .43 * i, yb - .09, 1.30))
    o.append(rod(st, (-1.18, -.66, 1.86), (1.18, -.66, 1.86), .010, 'steel', 8)); sg = (-1.0, -.72, .74, 1.0)
    for i, x in enumerate(sg):
        if H and i == 1: continue
        o.append((shoulderbag(st, i, ('hmongcloth', 'fabricstripe')[i % 2]) if i in (1, 2) else shirt(st, (2, 0, 0, 2)[i], 20 + i, ('hmongcloth', 'x', 'x', 'fabricstripe')[i]).rot('z', 70 + 12 * i)).mv(x, -.66, 1.845 - (.02 if i in (1, 2) else 0)))
    for i in range(3 if not H else 1): o.append(shoulderbag(st, 7 + i, ('fabricstripe', 'hmongcloth', 'tinjok')[i]).rot('z', 90).mv(-1.10, .05 + .30 * i, 1.72))
    o.append(clothtable(st, 2.0, .74, T, '#23283c', .56, seed=6).mv(.10, -.06, 0)); ms = (('hmongcloth', (1, 1, 1)), ('fabricstripe', (1, 1, 1)), ('cottoncloth', '#7a2430'), ('cottoncloth', '#23283c'), ('khaoma', (1, 1, 1)), ('tinjok', (1, 1, 1)))
    for i in range(5): o.append(foldstack(st, (7, 5, 8, 6, 7)[i] - 3 * H, .30, .24, i, ms).mv(-.66 + .37 * i, .10, T + .002))
    o += [coinhat(st, ('#23283c', '#7a2430', '#2f5a4a', '#23283c')[i], i).rot('z', 30 * i).mv(-.72 + .235 * i, -.27, T + .002) for i in range(4 if not H else 2)]; o += [pillowcase(st, i).mv(.36 + .27 * i, -.27, T + .002) for i in range(3 if not H else 1)]
    if not H: o += [pricecard(st, 'b199', .10, .13, 3).mv(-.20, -.02, T), pricecard(st, 'b350', .10, .13, 4).mv(.74, -.02, T)]
    o += [clothmat(st, 1.72, .46, '#7a2a26').mv(.05, -.82, 0)] + [foldstack(st, 3 + i % 3, .26, .22, 30 + i, ms).mv(-.62 + .335 * i, -.82, .008) for i in range(5 if not H else 2)]
    bn = 'b_cloth'; o.append(signboard(st, bn, .95, 0, -0.798, 1.86, 0 if not H else 6)); o.append(bulbs(st, [(-1.12, -.40, 1.96), (-.4, -.42, 1.82), (.4, -.42, 1.82), (1.12, -.40, 1.96)], 5, seed=4)); o.append(A_.stool_(st, hc(st, '#2d5f9c')).mv(.85, .66, 0)); return fin(st, join([a for a in o if a is not None]) + tuft(st, 1.3, 70, .28, 63).sc(1, .7, 1), 64, .008, (0, 2), .8, .8)
def pillowcase(st, seed=0): return soft(st, .22, .16, .05, .02, .024, ('hmongcloth', 'tinjok', 'fabricstripe')[seed % 3], True, 2, 2).tint(hc(st, '#ffffff', '#6a6258'))
def clothmat(st, W, D_, c, m='cottoncloth'):
    x, y = np.linspace(-W / 2, W / 2, 13 if not st.lod else 3), np.linspace(-D_ / 2, D_ / 2, 5 if not st.lod else 2); X, Y = np.meshgrid(x, y, indexing='ij'); return agree(grid(np.stack([X, Y, .0045 + .003 * vnoise(np.stack([X * 5, Y * 5, 0 * X], -1).reshape(-1, 3), 1, 2, 2).reshape(X.shape)], -1), m, np.stack([X, Y], -1)), (0, 0, 1.)).tint(hc(st, c) if isinstance(c, str) else c)
@asset('StallTextile', M_, 'แผงผ้าซิ่นและผ้าทอ')
def stalltextile(st):
    """woven cloth of the north: sins with tin chok hems hung over bamboo rails at the back, scarves along the front bar, bolts and folded stacks on the table, blue tent"""
    H = st.k == 'H'; g = RG(641); W, D_ = 2.4, 1.75; o = [tent(st, W, D_, '#34598c', 2.05, 2.66, .20, 5).mv(0, .16, 0)]; T = .70
    for r, (y, z) in enumerate(((.90, 1.86), (.80, 1.22))):
        o.append(bamboo(st, (-1.16, y, z), (1.16, y, z), .017, seed=r, m='drybamboo'))
        for i in range(4 if r == 0 else 5):
            if H and (r, i) in ((0, 1), (1, 2), (1, 4)): continue
            w = .50 if r == 0 else .40; m, c = (('tinjok', (1, 1, 1)), ('tinjok', (.6, .85, 1.35)), ('fabricsin', (1, 1, 1)), ('tinjok', (.75, 1.15, .7)), ('fabricstripe', (1, 1, 1)))[(i + 2 * r) % 5]; o.append(hangcloth(st, w, .60 if r == 0 else .58, m, c, i + 9 * r, .017, .006, u0=.3 * i).rot('z', g.normal() * 1.5).mv((-.81 + .54 * i) if r == 0 else (-.86 + .43 * i), y, z))
    o.append(bamboo(st, (-1.18, -.62, 1.84), (1.18, -.62, 1.84), .014, seed=7, m='drybamboo'))
    for i, x in enumerate((-1.02, -.80, -.58, .58, .80, 1.02)):
        if H and i in (1, 4): continue
        m, c = (('cottoncloth', '#6b2438'), ('khaoma', None), ('cottoncloth', '#c08a2c'), ('cottoncloth', '#2c4a6e'), ('fabricstripe', None), ('cottoncloth', '#8a9a6a'))[i]; o.append(hangcloth(st, .17, .74 + .10 * (i % 2), m, hexc(c) if c else (1, 1, 1), 30 + i, .014, .007, .85).mv(x, -.62, 1.84))
    o.append(clothtable(st, 2.10, .78, T, '#6b2438', .55, 'cottoncloth', 7).mv(0, -.10, 0)); o.append(hangcloth(st, .60, .42, 'tinjok', (1, 1, 1), 50, .004, .004, .5).mv(0, -.505, T + .008) if False else Part())
    ms = (('tinjok', (1, 1, 1)), ('fabricsin', (1, 1, 1)), ('khaoma', (1, 1, 1)), ('cottoncloth', '#6b2438'), ('cottoncloth', '#c08a2c'), ('cottoncloth', '#2c4a6e'), ('cottoncloth', '#e4dccb'), ('tinjok', (.6, .85, 1.35))); o += [foldstack(st, (8, 6, 9, 7, 8, 6)[i] - 3 * H, .29, .22, 60 + i, ms, .024).mv(-.86 + .345 * i, .10, T + .002) for i in range(6)]
    for i in range(7 if not H else 3):
        m, c = (('fabricsin', None), ('cottoncloth', '#8c2a3a'), ('khaoma', None), ('tinjok', None), ('cottoncloth', '#c08a2c'), ('fabricstripe', None), ('cottoncloth', '#3a5a4a'))[i]; q = outward(turned(st, [(.036, -.21), (.038, -.205), (.038, .205), (.036, .21)], m, 0, 22)).rot('y', 90); q = q.cp(uv=q.uv[..., ::-1]) + join([cyl(.036, .036, .002, st.n(18, 8), 0, 'cottoncloth').tint((.7, .66, .58)).rot('y', 90).mv(s * .209 - .001, 0, 0) for s in (-1, 1)]); q = q.tint(hc(st, c) if c else hc(st, '#ffffff', '#6a6258')); o.append(q.rot('z', 90).mv(-.92 + .085 * i, -.25, T + .040) if i < 4 else q.rot('z', 90).mv(-.88 + .085 * (i - 4), -.25, T + .106))
    o += [soft(st, .30, .22, .020, .008, .010, m, True, 2, 2).tint(hc(st, '#ffffff', '#6a6258')).rot('z', a).mv(x, -.27, T + .002 + .018 * j) for m, a, x, j in (('tinjok', 3, -.28, 0), ('tinjok', -4, -.28, 1), ('khaoma', -3, .08, 0), ('fabricsin', 5, .08, 1), ('tinjok', 2, .45, 0), ('khaoma', 6, .45, 1), ('fabricsin', -5, .82, 0), ('tinjok', 1, .82, 1))]
    if not H: o += [pricecard(st, 'b350', .10, .13, 5).mv(-.06, -.12, T), pricecard(st, 'b199', .10, .13, 6).mv(.64, -.12, T)]
    bn = 'b_sin'; o.append(signboard(st, bn, .92, 0, -0.798, 1.86, 0 if not H else -6)); o.append(bulbs(st, [(-1.12, -.36, 1.96), (-.4, -.38, 1.82), (.4, -.38, 1.82), (1.12, -.36, 1.96)], 5, seed=5)); o.append(A_.stool_(st, hc(st, '#b3261f')).mv(-.8, .52, 0)); return fin(st, join([a for a in o if a is not None]) + tuft(st, 1.3, 70, .28, 64).sc(1, .7, 1), 65, .008, (0, 2), .8, .8)
@asset('StallLantern', M_, 'แผงโคมล้านนา')
def stalllantern(st):
    """photo Walking Street and Yi Peng market: open steel frame hung full of khoms in all colours, lit, tails moving; star lamps, tung sai mu, small paper umbrellas and lanterns on the table"""
    H = st.k == 'H'; g = RG(651); W, D_ = 2.4, 1.3; Z = 2.35; o = []; sm = 'steel'; X, Y = W / 2, D_ / 2
    for x in (-X, X):
        for y in (-Y, Y): o += [bx(st, .030, .030, Z, .002, sm).mv(x, y, Z / 2), bx(st, .07, .07, .005, .001, sm).mv(x, y, .0025)]
        o += [bx(st, .025, D_, .025, .002, sm).mv(x, 0, z) for z in (Z, .30)]
    rows = ((-Y, Z), (-.16, Z), (.34, Z)); o += [bx(st, W, .025, .025, .002, sm).mv(0, y, z) for y, z in rows] + [bx(st, W, .025, .025, .002, sm).mv(0, Y, z) for z in (Z, 1.55, .30)]; C = ('#c23a86', '#b8242a', '#e2dccd', '#d0641e', '#d6a81e', '#8a5cb0', '#3f94b4', '#6fa032', '#c9578c'); C = st.pick(('#ef6fa5', '#d3202a', '#f4f1e8', '#f0561a', '#f2c21a', '#7a49b5', '#35a7d6', '#6fbf2a', '#ef6fa5'), C, C); k = 0
    for r, (y, z) in enumerate(rows):
        n = (6, 6, 5)[r]
        for i in range(n):
            k += 1; x = -X + .20 + (i + .5 * (r % 2) * .3) * (W - .40) / (n - 1 + .15 * (r % 2)); R = (.135, .150, .160)[(i + r) % 3]; dr = (.05, .16, .08, .20, .04, .13)[(i + 2 * r) % 6]; hid = abs(x) < .60 and r == 0; lit = not H or 2 * (k == 12)
            if H and g.random() < .28: o.append(wire([(x, y, z), (x + .01, y, z - dr - .15)], .0014, 3, 'cottoncloth')); continue
            kd = (k * 5) % 7
            if kd == 3: q = starlamp(st, .20, C[k % 9], C[(k + 4) % 9], lit, k); top = .20
            elif kd == 5: q = saimu(st, .10, .42, k).mv(0, 0, .05); top = .05
            else: q = khom(st, R, C[k % 9], None, lit, k, 1.9 if hid or r else 2.6, k % 2 == 0, k % 2, lost=(k % 6, 8 + k % 5) if H else (), spikes=not st.lod); top = R * 2.2
            o += [q.rot('z', 9 * (k % 5) - 18).mv(x, y, z - dr - top), wire([(x, y, z), (x, y, z - dr)], .0011, 3, 'cottoncloth')]
    T = .62; o.append(clothtable(st, 2.0, .62, T, '#5a2238', .50, seed=8).mv(0, -.06, 0))
    for i in range(6 if not H else 3):
        x = -.84 + .335 * i; R = (.085, .070, .095)[i % 3]; q = khom(st, R, C[(i * 2 + 1) % 9], None, not H or i == 1, 40 + i, 0.02, False, spikes=False); q = join([khom(st, R, C[(i * 2 + 1) % 9], None, not H or i == 1, 40 + i, .02, spikes=False)]); o.append(rest_cut(q, R).rot('z', 11 * i).mv(x, -.18, T + R + .002))
    if not H: o += [saumb(st, .15, 1., c, .20, i, 24).rot('x', 62).rot('z', a).mv(x, .10, T + .11) for i, (x, c, a) in enumerate(((-.62, 1, 12), (-.22, 0, -8), (.18, 3, 10), (.58, 2, -12)))] + [pricecard(st, 'b199', .10, .10, 7).mv(-.42, -.30, T)]
    bn = 'b_lantern'; o.append(card(bn, .92).tint(st.pick((.96, .96, .96), (.5, .44, .38), (1, 1, 1))).rot('y', 0 if not H else 6).mv(0, -.375 - .06, .22)); return fin(st, join([a for a in o if a is not None]) + tuft(st, 1.3, 70, .28, 65).sc(1, .7, 1), 66, .008, (0, 2), .8, .8)
def rest_cut(p, R): return p
# ------------------------------------------------------------------ baskets, pots, produce
def plaitrim(st, r, z, w=.0055, m='splint', c=(1, 1, 1), n=60):
    """rim wrapped with a split strand: a ring with small turns laid over it"""
    o = [ringt(st, r, w, m, n if r > .1 else 44, 7 if r > .1 else 5).mv(0, 0, z)]
    if not st.lod: k = int(6.28 * r / (w * 3.1)); a = 2 * pi * np.arange(k) / k; t = ringt(st, w * 1.07, w * .25, 'twill', 5, 3, ax='y'); o.append(arr(t, rots('z', np.degrees(a)) @ rots('y', np.full(k, 0.)) @ rots('x', np.full(k, 24.)), np.stack([cos(a) * r, sin(a) * r, np.full(k, z)], 1), None, np.full((k, 3), .86)))
    return join(o).tint(c)
def basketbody(st, prof, m='twill', tile=.10, c=(1, 1, 1), t=.004, n=54, inside=True):
    """woven wall whose pattern closes round the body; prof from the bottom up"""
    p = outward(turned(st, prof, m, tile, n)); q = [(max(r - t, .001), z + (t if i == 0 else 0)) for i, (r, z) in enumerate(prof)]; return (p + (outward(turned(st, q, m, tile, n), True).tint(.72) if inside else Part())).tint(c)
def kratip2(st, s=1., m='twill', seed=0, lid=True, c=(1, 1, 1), strap=True):
    """krathip: twill body of 2-3 mm strips, lid that slips over it, plaited rims, foot of two bent bamboo hoops, cord"""
    R, h = .072, .098; g = RG(seed + 15); cc = hc(st, '#ffffff', '#8a7c62') * A3(c); o = [basketbody(st, [(R * .86, .020), (R * .97, .034), (R, .055), (R * 1.01, .080), (R * .985, h + .010)], m, .10, cc, inside=not lid), outward(turned(st, [(.001, .021), (R * .60, .020), (R * .87, .0205)], m, .10, 40)).tint(cc * .8) + agree(grid(np.stack([ringp(41, .002, .026, 0, 369), ringp(41, R * .85, .026, 0, 369)], 1), m), (0, 0, 1.)).tint(cc * .6)]
    ft = outward(turned(st, [(R * .86, .0), (R * .80, .012), (R * .84, .024)], 'drybamboo', 0, 46)); o += [ft.tint(cc), outward(turned(st, [(R * .83, .0), (R * .77, .012), (R * .81, .024)], 'drybamboo', 0, 46), True).tint(cc * .7), ringt(st, R * .845, .0026, 'drybamboo', 46, 5).tint(cc).mv(0, 0, .0022)]
    if not st.lod: o += [ringt(st, R * .855, .0018, 'splint', 46, 4).tint(cc * .8).mv(0, 0, .0225)] + [wire([(cos(a) * R * .80, sin(a) * R * .80, .006), (cos(a) * R * .90, sin(a) * R * .90, .027)], .0016, 4, 'cottoncloth').tint(cc * .8) for a in np.arange(4) * pi / 2 + .4]
    if lid:
        z0 = h - .004; L = [basketbody(st, [(R * 1.055, z0), (R * 1.075, z0 + .014), (R * 1.065, z0 + .034), (R * .98, z0 + .046)], m, .10, cc, inside=False), plaitrim(st, R * 1.062, z0 + .001, .0030, 'splint', cc * .92)]; a = np.linspace(0, 2 * pi, st.n(40, 10) + 1); rr2 = np.linspace(.001, .985, 6 if not st.lod else 3) * R; T = np.stack([np.stack([cos(a) * r, sin(a) * r, np.full(len(a), z0 + .046 + .012 * (1 - (r / R) ** 2))], 1) for r in rr2]); T[:, -1] = T[:, 0]; L.append(agree(grid(T, m, T[..., :2]), (0, 0, 1.)).tint(cc)); L.append(plaitrim(st, R * .985, z0 + .046, .0026, 'splint', cc * .92)); o += L
    else: o.append(plaitrim(st, R * .985, h + .010, .0028, 'splint', cc * .92))
    if strap and not st.lod: o += [wire(catmull([(s_ * R * .90, 0, .024), (s_ * (R + .006), 0, .060), (s_ * (R * 1.10), 0, h + .006), (s_ * R * .80, .012, h + .062), (0, .035, h + .072)] if s_ > 0 else [(s_ * R * .90, 0, .024), (s_ * (R + .006), 0, .060), (s_ * (R * 1.10), 0, h + .006), (s_ * R * .80, .012, h + .062), (0, .035, h + .072)], 4), .0017, 5, 'cottoncloth').tint(hc(st, '#7a5a3a')) for s_ in (-1, 1)]
    return join(o).sc(s, s, s)
def rice(st, R, z, h=.020, seed=0):
    """lump of steamed sticky rice: soft mass with single grains on it"""
    a = np.linspace(0, 2 * pi, st.n(28, 9) + 1); r = np.linspace(.001, 1, 7 if not st.lod else 3) * R; P = np.stack([np.stack([cos(a) * q, sin(a) * q, z + h * (1 - (q / R) ** 2.4) + .004 * vnoise(np.c_[cos(a) * q * 60, sin(a) * q * 60, 0 * a], 1, seed, 2)], 1) for q in r]); P[:, -1] = P[:, 0]; c = hc(st, '#e8e2d2', '#7a6f55'); o = [agree(grid(P, 'plastic'), (0, 0, 1.)).tint(c)]
    if not st.lod: g = RG(seed + 4); n = 340; a = g.random(n) * 6.28; q = R * .97 * np.sqrt(g.random(n)); zz = z + h * (1 - (q / R) ** 2.4) + .0008; ga = np.arange(4) * pi / 2; gr = grid(np.stack([np.stack([cos(ga) * r_, sin(ga) * r_, np.full(4, z_)], 1) for r_, z_ in ((.03, -.5), (.25, -.16), (.23, .24), (.03, .5))], 1), 'plastic', wu=True); gr = gr if (normals(gr) * gr.v * [1, 1, 0]).sum() > 0 else gr.flip(); M = rots('z', g.random(n) * 360) @ rots('y', 90 + g.normal(size=n) * 24); o.append(arr(gr, M, np.stack([cos(a) * q, sin(a) * q, zz], 1), np.full((n, 3), .0066), c * g.uniform(.90, 1.10, (n, 1))))
    return join(o)
@asset('StickyRiceBasket', M_, 'กระติ๊บข้าวเหนียว')
def stickyrice(st):
    """photo: krathip of fine twill, one shut, a black and natural one open with its lid leaning on it, steamed rice inside, two small ones"""
    H = st.k == 'H'; op = kratip2(st, 1.05, 'twillblack', 2, False); R = .072; lidp = None; o = [kratip2(st, 1.25, 'twill', 1).rot('z', 20).mv(-.13, .03, 0) if not H else rest(kratip2(st, 1.25, 'twill', 1, False).rot('x', 94)).rot('z', 40).mv(-.13, .0, 0), (op + rice(st, R * .92, .076, .030, 3)).mv(.075, -.035, 0)]; z0 = 0.
    L = join([basketbody(st, [(R * 1.055, z0), (R * 1.075, z0 + .014), (R * 1.065, z0 + .034), (R * .98, z0 + .046)], 'twillblack', .10, hc(st, '#ffffff', '#8a7c62')), plaitrim(st, R * 1.062, z0 + .001, .0030, 'splint', hc(st, '#ffffff', '#8a7c62') * .9), plaitrim(st, R * .985, z0 + .046, .0026, 'splint', hc(st, '#ffffff', '#8a7c62') * .9)]); a = np.linspace(0, 2 * pi, 41); T = np.stack([np.stack([cos(a) * r, sin(a) * r, np.full(41, .046 + .012 * (1 - (r / R) ** 2))], 1) for r in np.linspace(.001, .985, 6) * R]); L = L + (agree(grid(T, 'twillblack', T[..., :2]), (0, 0, 1.)) + agree(grid(T * [.98, .98, 1] - [0, 0, .003], 'twillblack', T[..., :2]), (0, 0, -1.)).tint(.7)).tint(hc(st, '#ffffff', '#8a7c62')); o.append(rest(L.sc(1.05, 1.05, 1.05).rot('x', -66)).rot('z', 24).mv(.150, .070, 0)); o += [kratip2(st, .72, 'twill', 4, c=(.86, .70, .52)).rot('z', 70).mv(-.02, .125, 0), kratip2(st, .62, 'twillblack', 5).rot('z', -30).mv(-.045, -.115, 0)] if not H else [kratip2(st, .72, 'twill', 4).mv(-.02, .135, 0)]; return fin(st, join(o), 97, .002, (2, 3), 10, .6, dust=.2)
@asset('BasketSet', M_, 'เครื่องจักสาน')
def basketset(st):
    """photo: big harvest basket of split bamboo, shopping basket of black and natural twill with handle, tall krathip for storing rice, flat winnowing trays, eggs in a small one, bamboo fish trap"""
    H = st.k == 'H'; g = RG(431); cc = hc(st, '#ffffff', '#847860'); o = []
    def big(r, h, m, tile, f=.70, sq=0.): pr = [(r * f, .008), (r * (f + .14), h * .16), (r * (f + .24), h * .42), (r * .985, h * .78), (r, h)]; p = basketbody(st, pr, m, tile, cc, .006, 64) + agree(grid(np.stack([ringp(49, .002, .010, 0, 367.5), ringp(49, r * f, .010, 0, 367.5)], 1), m), (0, 0, 1.)).tint(cc * .55) + agree(grid(np.stack([ringp(49, .002, .006, 0, 367.5), ringp(49, r * f, .006, 0, 367.5)], 1), m), (0, 0, -1.)).tint(cc * .8); return p + plaitrim(st, r, h, .0062, 'splint', cc * .92) + ringt(st, r * f * 1.01, .0050, 'drybamboo', 50, 6).tint(cc).mv(0, 0, .006)
    b = big(.21, .27, 'splint', .15); b = b + join([wire([(cos(a) * .148, sin(a) * .148, .008), (cos(a) * .200, sin(a) * .200, .12), (cos(a) * .213, sin(a) * .213, .268)], .0058, 5, 'drybamboo').tint(cc) for a in np.arange(4) * pi / 2 + .4]); o.append(b.mv(-.50, .12, 0) if not H else rest(b.rot('x', 78)).rot('z', 30).mv(-.50, .10, 0))
    hb = big(.155, .15, 'twillblack', .10, .84); t = np.linspace(0, pi, 21 if not st.lod else 9); hd = [wire(np.c_[cos(t) * .155, 0 * t + y, .13 + sin(t) * .19], .0056, 6, 'drybamboo').tint(cc) for y in (-.008, .008)]; o.append((hb + (join(hd) + join([ringt(st, .0135, .0022, 'splint', 9, 4, ax='y').rot('y', 0).mv(cos(q) * .155, 0, .13 + sin(q) * .19).tint(cc) for q in np.linspace(.9, 2.24, 15 if not st.lod else 1)]) if not H else Part())).rot('z', 25).mv(-.09, -.10, 0))
    z0 = .30; tk = join([basketbody(st, [(.108, .030), (.138, .060), (.150, .12), (.148, .20), (.120, .27), (.088, .292)], 'twill', .10, cc, inside=False), outward(turned(st, [(.118, 0), (.108, .016), (.112, .034)], 'drybamboo', 0, 48)).tint(cc), basketbody(st, [(.096, .284), (.098, .306), (.080, .328), (.040, .342), (.002, .346)], 'twill', .10, cc, inside=False), plaitrim(st, .0965, .286, .0034, 'splint', cc * .9), ringt(st, .1505, .0030, 'drybamboo', 54, 5).mv(0, 0, .125).tint(cc), ringt(st, .1185, .0030, 'drybamboo', 48, 5).mv(0, 0, .003).tint(cc), ringt(st, .013, .0030, 'cottoncloth', 14, 5, ax='y').tint(cc * .8).mv(0, 0, .357)]); o.append(tk.mv(.235, .06, 0))
    def tray(r, h, m='splint', tl=.15): P = [(r * q, .004 + (h - .004) * max(0, (q - .82) / .18) ** 1.6) for q in (.002, .4, .7, .84, .92, 1.)]; a = np.linspace(0, 2 * pi, st.n(56, 12) + 1); T = np.stack([np.stack([cos(a) * q, sin(a) * q, np.full(len(a), z)], 1) for q, z in P]); T[:, -1] = T[:, 0]; return agree(grid(T, m, T[..., :2]), (0, 0, 1.)).tint(cc) + agree(grid(T - [0, 0, .004], m, T[..., :2]), (0, 0, -1.)).tint(cc * .85) + plaitrim(st, r, h, .0060, 'splint', cc * .92) + ringt(st, r * 1.012, .0040, 'drybamboo', 56, 5).mv(0, 0, h - .008).tint(cc)
    o += [rest(tray(.235, .045).rot('x', 71)).rot('z', -12).mv(.60, .150, 0), rest(tray(.185, .035, 'twill', .10).rot('x', 69)).rot('z', -20).mv(.555, .060, 0)]; e = tray(.135, .035, 'twill', .10); eg = orbegg(st); o.append((e + (join([eg.rot('x', 90 * (i % 2) + 14 * i).rot('z', 47 * i).mv(.070 * cos(i * 2.4) * math.sqrt(i / 10), .070 * sin(i * 2.4) * math.sqrt(i / 10), .026 + (.026 if i > 8 else 0) * 0) .tint(g.uniform(.88, 1.08)) for i in range(11)]) if not H else Part())).mv(.42, -.20, 0))
    ys = np.linspace(0, .44, 11 if not st.lod else 5); rr_ = np.interp(ys, [0, .05, .20, .33, .40, .44], [.050, .072, .066, .036, .024, .040]); nn = 34 // (1, 2, 4)[st.lod]; tr = [ringt(st, r, .0030, 'drybamboo', 26, 5).mv(0, 0, y) for r, y in zip(rr_, ys)] + [wire(np.stack([cos(a) * rr_, sin(a) * rr_, ys], 1), .0021, 4, 'drybamboo') for a in np.arange(nn) * 2 * pi / nn]; o.append(rest(join(tr).tint(cc * .9).rot('y', 90)).rot('z', 18).mv(-.52, -.25, 0)); return fin(st, join(o) + tuft(st, .5, 40, .2, 72).sc(1.4, .7, 1), 96, .004, (0, 0), 4, .9, dust=.35)
def orbegg(st): t = np.linspace(-pi / 2, pi / 2, 9 if not st.lod else 5); return lathe([(max(.0005, .0212 * cos(a) * (1 - .10 * sin(a))), .0275 * sin(a)) for a in t], st.n(14, 6), 'plastic', 0, False).tint(hc(st, '#d8a884'))
def clayturn(st, prof, seed=0, n=44, c=(1, 1, 1), warp=.0022, ins=None, m='fireclay'):
    """thrown and burnished pot, never quite round"""
    pr = catmull(A3(prof, float), 3 if not st.lod else 1); pr[:, 0] = np.maximum(pr[:, 0], .0006); p = outward(turned(st, pr, m, .8, n)); o = [p]
    if ins: o.append(outward(turned(st, ins, m, .8, n), True).tint(.62))
    q = join(o); w = np.stack([vnoise(q.v, 7, seed + j, 2) for j in (0, 1)], 1); return q.cp(v=q.v + np.c_[w * warp, 0 * w[:, 0]], uv=q.uv + RG(seed).random(2)).tint(c)
@asset('ClayPots', M_, 'หม้อดินเผา')
def claypots(st):
    """Muang Kung ware: water flask (nam ton) with a long neck, cooking pot with lid, water jar, small jars; burnished clay from buff-pink to brown, dark clouds of the wood fire, no two alike"""
    H = st.k == 'H'; W = lambda hexx: hc(st, hexx) * 1.35 if not H else hc(st, hexx); cs = ['#c99a80', '#a8684a', '#8a5a44', '#b98468', '#6e4a3c', '#c08c72', '#94604a']; C = [A3(hexc(c)) / hexc('#b8745a') * st.pick(1, .62, 1) for c in cs]; rg = lambda r, z, w, c: ringt(st, r, w, 'fireclay', 46, 5).tint(c).mv(0, 0, z)
    nt = clayturn(st, [(.052, 0), (.060, .008), (.092, .050), (.108, .098), (.098, .140), (.062, .176), (.034, .200), (.024, .235), (.025, .270), (.036, .300), (.043, .312)], 1, 48, C[0], ins=[(.018, .24), (.030, .298), (.041, .312)]) + rg(.0415, .312, .0032, C[0]) + join([rg(r, z, .0016, C[0] * .86) for r, z in ((.1085, .104), (.1045, .125), (.0345, .199), (.0245, .230))]); cap = clayturn(st, [(.046, .313), (.048, .318), (.034, .328), (.012, .334), (.009, .342), (.016, .352), (.010, .364), (.001, .368)], 2, 30, C[0] * .96)
    if not st.lod: a = 360 / 26 * np.arange(26); P = ringp(26, .1035, .076); nt = nt + arr(ball(st, .0085, 'fireclay', 7, .5).sc(.62, 1, 1.9).rot('x', 0), rots('z', a + 90) @ rots('x', np.full(26, -28.)), P, None, np.tile(C[0] * .92, (26, 1)))
    ck = clayturn(st, [(.004, .0), (.060, .003), (.100, .030), (.120, .068), (.112, .102), (.095, .118), (.100, .130), (.112, .140)], 3, 48, C[2], ins=[(.004, .02), (.09, .04), (.108, .07), (.090, .118), (.108, .140)]) + rg(.110, .140, .0032, C[2]) + clayturn(st, [(.101, .139), (.098, .146), (.060, .163), (.018, .171), (.013, .180), (.022, .190), (.012, .197), (.001, .199)], 4, 40, C[2] * 1.05); soot = lambda p, z0, z1: p.tint(lambda v: .30 + .70 * np.clip((v[:, 2:] - z0) / (z1 - z0) + .5 * vnoise(v, 9, 5, 2)[:, None], 0, 1)); ck = soot(ck, .0, .10)
    jr = clayturn(st, [(.070, 0), (.076, .008), (.108, .085), (.124, .160), (.104, .222), (.082, .240), (.086, .252), (.096, .260)], 5, 50, C[1], .003, ins=[(.05, .05), (.10, .10), (.114, .16), (.076, .240), (.092, .260)]) + rg(.094, .260, .0036, C[1]) + join([rg(.1245, .150, .0018, C[1] * .85), rg(.1235, .172, .0018, C[1] * .85)])
    sm = lambda s, i, k: (clayturn(st, [(.030, 0), (.034, .006), (.052, .030), (.056, .052), (.046, .072), (.048, .080), (.054, .086)], 10 + i, 34, C[k], .0015, ins=[(.02, .02), (.048, .04), (.043, .072), (.052, .086)]) + rg(.0530, .086, .0024, C[k])).sc(s, s, s)
    p = [(nt + cap).mv(-.25, .03, 0), ck.mv(.02, -.05, 0), (jr + cyl(.090, .090, .003, st.n(24, 9), 0, 'water').mv(0, 0, .20)).mv(.29, .06, 0), sm(1., 0, 3).mv(-.10, -.145, 0), sm(1.18, 1, 4).mv(.18, -.155, 0), rest(sm(1.05, 2, 5).rot('x', 86)).rot('z', 40).mv(.43, -.12, 0), sm(.8, 3, 6).mv(-.005, .125, 0)]
    if H:
        F = jr.f; mid_ = jr.v[F.clip(0)].mean(1); keep = ~((mid_[:, 2] > .10 + .05 * sin(np.arctan2(mid_[:, 1], mid_[:, 0]) * 3)) & (mid_[:, 1] < .02)); jb = Part(jr.v, jr.f[keep], jr.uv[keep], jr.m[keep], jr.c); p[2] = jb.mv(.29, .06, 0); p += [rest(slab(np.stack([np.stack([.12 * cos(np.linspace(-.35, .35, 5) * s), .12 * sin(np.linspace(-.35, .35, 5) * s), np.full(5, z)], 1) for z, s in ((0, 1.), (.05, .8), (.09, .3))]), .007, 'fireclay').rot('y', 78).rot('z', a)).tint(C[1]).mv(x, y, 0) for x, y, a in ((.26, -.16, 20), (.38, -.02, 130), (.14, -.24, 250))]
    return fin(st, join(p) + tuft(st, .3, 30, .16, 71).sc(1.4, .8, 1), 95, .003, (0, 0), 6, .9, dust=.35)
@asset('ProduceSet', M_, 'ผลไม้และผักรวม')
def produce(st):
    """a natural little heap as on the ground of a village market in the cool season: pumpkin and pineapple at the back, tangerines, guavas and strawberries leaning on them, cabbages at the side, limes, tomatoes, garlic and chillies in front on a banana leaf"""
    H = st.k == 'H'; g = RG(201); F = lambda k: fruit(st, k, False); o = [bananaleaf_(st, .78, .30, 3).mv(.02, -.10, .001)]
    def lay(k, x, y, z=0., rx=0., ry=0., rz=0., s=1.): p = F(k).rot('x', rx).rot('y', ry).rot('z', rz); o.append(rest(p.sc(s) if s != 1 else p).mv(x, y, z))
    L = [('pumpkin', -.19, .11, 0, 0, 0, 20), ('pineapple', .06, .17, 0, 6, 0, 0), ('pineapple', .20, .13, 0, 84, 0, 62), ('cabbage', .00, .05, 0, 30, 10, 140, .80), ('tangerine', -.32, .00, .0, 0, 12, 24), ('tangerine', -.34, -.06, .0, 10, 0, -14), ('tangerine', -.27, -.035, .0, 0, 18, 60), ('tangerine', -.31, -.032, .043, 8, -8, 10), ('guava', .22, .01, 0, 0, 74, 30), ('guava', .30, .05, 0, 0, 80, 100), ('guava', .265, .025, .062, 0, 78, 64), ('cabbage', .42, .10, 0, 14, 10, 0), ('cabbage', .44, -.07, 0, 78, 0, 70, .84), ('orange', -.12, -.06, 0, 20, 0, 0), ('orange', -.055, -.075, 0, 60, 30, 0), ('orange', -.09, -.020, 0, 0, 50, 0), ('orange', -.088, -.052, .054, 80, 0, 40), ('strawberry', .10, -.07, 0, 80, 20, 0), ('strawberry', .145, -.055, 0, 78, 0, 80), ('strawberry', .125, -.105, 0, 84, 0, 160), ('strawberry', .124, -.078, .026, 70, 20, 0), ('tomato', .24, -.11, 0, 0, 0, 0), ('tomato', .285, -.085, 0, 24, 10, 30), ('tomato', .27, -.14, 0, 50, 0, 60), ('lime', -.02, -.16, 0, 84, 0, 0), ('lime', .035, -.150, 0, 80, 0, 70), ('lime', -.005, -.205, 0, 86, 0, 130), ('lime', .06, -.195, 0, 82, 0, 20), ('garlic', -.18, -.17, 0, 0, 24, 0), ('garlic', -.225, -.15, 0, 60, 0, 30), ('garlic', -.20, -.205, 0, 80, 0, 140)]
    for i, a in enumerate(L):
        if H and i in (3, 7, 10, 16, 20, 22, 27): continue
        lay(*a)
    b = F('banana').rot('y', 62).rot('z', -62); o.append(rest(b).mv(-.44, .16, 0)); c = F('chilli'); n = max(4, 34 // (st.lod * 2 + 1)); q = np.abs(g.normal(size=n)); a = g.random(n) * 6.28; o.append(rest(arr(c, rots('z', g.normal(size=n) * 38 + 20) @ rots('y', g.normal(size=n) * 9), np.stack([.17 + cos(a) * q * .045, -.215 + sin(a) * q * .024, .004 + .024 * np.exp(-q * 1.2)], 1), None, g.uniform(.8, 1.2, (n, 1))))); return fin(st, join(o), 60, .003, (0, 0), 6, .8, dust=.25)
# ------------------------------------------------------------------ bowls, trays, cups: drafts of good shape with finer surfaces
@asset('KhaoSoiBowl', M_, 'ข้าวซอยไก่')
def khaosoi(st):
    """photo: broth nearly to the rim, a high heap of thick wavy crisp noodles, whole peeled shallots and pieces of pickled mustard green lying in the bowl"""
    p = sw(A_.khaosoi(st), weave='twill', teak='rubteak', uvk=dict(twill=.35))
    if st.k != 'N': return p
    R, h, x0, zb = .105, .072, -.045, .006; g = RG(402); zs = zb + h * .81; c = p.v[np.where(p.f < 0, p.f[:, [2]], p.f)].mean(1); old = (p.m == mid('crust')) & (c[:, 1] > -.016) & (c[:, 2] > zs - .001) & (c[:, 0] < .07); p = Part(p.v, p.f[~old], p.uv[~old], p.m[~old], p.c)      # the thin tangle of the draft goes
    r = float(np.interp(.81, [.62, 1], [.93, 1.])) * R * .952; q = st.n(34, 10); a = 2 * pi * np.arange(q) / q; bd = np.stack([np.c_[cos(a) * r * s, sin(a) * r * s, zs + .0014 * s ** 8 + .0004 * sin(a * 5) * s] for s in (1, .72, .36, .02)]); o = [agree(orient(grid(bd, 'broth', wv=True)), np.broadcast_to((0, 0, 1.), bd.shape))]
    n = 64 // (1, 2, 5)[st.lod]; k = (13, 6, 4)[st.lod]                          # crisp noodles: flat ribbons fried in waves, heaped
    for i in range(n):
        t = np.linspace(0, 1, k); f = i / n; b = g.random() * 6.28; L = g.uniform(.046, .076); d = A3([cos(b), sin(b), 0]); w_ = A3([-d[1], d[0], 0]); sp = .024 * (1 - .55 * f); c = A3([.016 + g.normal() * sp, .024 + g.normal() * sp * .8, zs + .003 + .040 * f]); s = (t - .5) * L; ax_ = c + d * s[:, None] + w_ * (.0045 * sin(t * g.uniform(14, 22) + i))[:, None] + A3([0, 0, 1.]) * (.0042 * sin(t * g.uniform(16, 24) + i * 2) - 7.0 * s ** 2 * (.4 + .9 * f))[:, None]; tw = g.normal() * .8 + 1.5 * t; wd = .0025 if not st.lod else .0038; U_ = (w_ * cos(tw)[:, None] + A3([0, 0, 1.]) * sin(tw)[:, None]) * wd; P = np.stack([ax_ - U_, ax_ + U_], 1); s2 = grid(P, 'crust'); s2 = s2 + s2.flip().mv(0, 0, -.0006); o.append(s2.tint(hc(st, ('#cf7a22', '#dc9434', '#b9651a')[i % 3]) * g.uniform(1.0, 1.4)))
    sh = lathe([(.0006, -.0135), (.0045, -.0110), (.0088, -.0045), (.0094, .0015), (.0066, .0085), (.0026, .0135), (.0006, .0165)], st.n(14, 6), 'rind', 0, False); sh = sh.cp(c=hc(st, '#f3dedc') * (1 - (w_ := np.clip(.5 + sh.v[:, 2:] / .020 + .35 * sin(np.arctan2(sh.v[:, 1:2], sh.v[:, :1]) * 5), 0, 1))) + hc(st, '#c9708c') * w_)
    for i, (x, y, z) in enumerate(((-.066, -.004, .006), (-.050, -.014, .007), (-.072, .016, .007), (-.056, .004, .016), (-.040, .046, .010))): o.append(sh.sc(.98, .84, 1.12).rot('x', 78 + g.normal() * 12).rot('z', g.random() * 360).mv(x, y, zs + z))
    for i in range(13 // (1, 2, 3)[st.lod]):                                    # pickled mustard green: olive, limp, part stalk part leaf
        kx = 6 if not st.lod else 3; u = np.linspace(0, 1, kx); L, wd = g.uniform(.018, .032), g.uniform(.005, .010); P = np.stack([np.stack([(u - .5) * L, s * wd * (.6 + .4 * sin(pi * u)) + .002 * sin(u * 7 + i), .0030 * sin(u * 8 + i * 1.7) + .0022 * s * sin(u * 5 + i)], 1) for s in (-1, 0, 1)], 1); lf = grid(P, 'tongleaf', P[..., :2] * 2); lf = lf + lf.flip().mv(0, 0, -.0009); b = math.radians((8 if i % 3 else 215) + g.uniform(-34, 40)); rr = g.uniform(.052, .080); o.append(lf.tint(hc(st, ('#a99a45', '#8a8a34', '#c2b76a', '#6f7a2c')[i % 4]) * 1.5).rot('x', g.normal() * 14).rot('z', g.random() * 360).mv(cos(b) * rr, sin(b) * rr, zs + .0035 + .0018 * (i % 4)))
    return p + join(o).mv(x0, 0, 0)
def dinnerbowl(st, r=.0545, h=.036, seed=0):
    """small rice-pattern bowl: white with a printed blue band"""
    g = RG(seed + 60); B = bowl(st, r, h, 'ceramic', 26, .0026, .52).tint((1.02, 1.02, 1.0)); n = st.n(26, 9); rz = lambda z: float(np.interp(z / h, [0, .12, .30, .62, 1], [.52, .52, .74, .93, 1.]) * r); zz = np.linspace(.34, .80, 5 if not st.lod else 2) * h; a = np.linspace(0, 2 * pi, n + 1); P = np.stack([np.stack([cos(a) * (rz(z) + .0005), sin(a) * (rz(z) + .0005), np.full(n + 1, z)], 1) for z in zz], 1); b = agree(grid(P, 'ceramic'), P * [1, 1, 0]); m = g.random((n + 1, len(zz))); m[-1] = m[0]; m[:, [0, -1]] = 0; c = hc(st, '#2f4f9a') * (1 - .62 * m[..., None]) + A3([.80, .86, .95]) * .62 * m[..., None]; b = b.cp(c=c.reshape(-1, 3)) if len(b.v) == m.size else b.tint(hc(st, '#4a66a8')); return B + b
def dinner(st, kind, seed=0):
    """one filled bowl of a northern khantoke, foot at z=0"""
    g = RG(seed + 700); r, h = .0545, .036; o = [dinnerbowl(st, r, h, seed)] if kind != 'gai' else [pbasket(st, .055, .034, '#b88a4a').cp()]; q = st.n(20, 8); a = 2 * pi * np.arange(q) / q
    def top(c, z=.70, dome=.004, m='crust', rough=.0012): R = r * .945; P = np.stack([np.c_[cos(a) * R * s, sin(a) * R * s, h * z + dome * (1 - s * s) + rough * vnoise(np.c_[cos(a) * s * 9, sin(a) * s * 9, 0 * a + seed], 1, seed, 2)] for s in (1, .75, .45, .02)]); return agree(orient(grid(P, m, wv=True)), np.broadcast_to((0, 0, 1.), P.shape)).tint(hc(st, c))
    def bits(n, c, s, R=.044, z=.72, dz=.004, m='crust', flat=.6, tl=25): n = max(2, n // (1, 2, 4)[st.lod]); c = A3([hc(st, x) for x in ([c] if isinstance(c, str) else c)]); t = g.random(n) * 6.28; q_ = np.sqrt(g.random(n)); P = np.stack([cos(t) * q_ * R, sin(t) * q_ * R, h * z + dz * (1 - q_ ** 2) + .001 * g.random(n)], 1); M = rots('z', g.random(n) * 360) @ rots('x', g.normal(size=n) * tl); return arr(soft(st, 1, .8, flat, .2, .28, m, n=1, k=1), M, P, np.full((n, 3), s) * g.uniform(.75, 1.25, (n, 1)), c[g.integers(0, len(c), n)] * g.uniform(.82, 1.18, (n, 1)))
    if kind == 'ong': o += [top('#b8401a', .78, .005), bits(20, ('#d0501e', '#a83214', '#c86a2c', '#8a3c1c'), .0068, z=.80), bits(5, '#5f8a36', .005, z=.90, flat=.15)]
    if kind == 'num': o += [top('#7c8a3c', .78, .005), bits(18, ('#93a04a', '#6a7a30', '#a8ae5c'), .0062, z=.80), bits(16, ('#e6e2c4', '#3a3a20'), .0026, z=.94)]
    if kind == 'hang': o += [top('#8a4412', .74, .001, 'broth', .0003).tint(1.6), bits(9, ('#6a3414', '#7c4420', '#542a12'), .0185, R=.034, z=.72, dz=.008), bits(9, ('#d8a24a', '#e0c08a'), .0036, z=.95, dz=.012)]
    if kind == 'krop':
        o.append(top('#c8641e', .80, .012))
        for i in range(22 // (1, 2, 5)[st.lod]): k = 8 if not st.lod else 4; t = np.linspace(0, 1, k); b = g.random() * 6.28; L = g.uniform(.025, .045); s = (t - .5) * L; c = A3([g.normal() * .015, g.normal() * .015, h * .92 + .014 * g.random()]); P = c + np.stack([cos(b) * s - sin(b) * .003 * sin(t * 15 + i), sin(b) * s + cos(b) * .003 * sin(t * 15 + i), .003 * sin(t * 13 + 2 * i) - 9 * s * s], 1); o.append(wire(P, .0011 if not st.lod else .0018, 3, 'crust', cap=False).tint(hc(st, '#e08a3a') * g.uniform(1.0, 1.5)))
    if kind == 'mu':
        o.append(top('#d8bc84', .62, .006)); n = 14 // (1, 2, 3)[st.lod]; s = np.linspace(-1, 1, 5 if not st.lod else 3)
        for i in range(n): f = i / n; w = g.uniform(.006, .010); L = g.uniform(.010, .017); P = np.stack([np.stack([s * L, np.full(len(s), y), .006 * (1 - s * s) * (1 if i % 3 else -1) + .0022 * sin(s * 5 + i + y * 400)], 1) for y in (-w, 0, w)], 1); c = grid(P, 'crust'); c = c + c.flip().mv(0, 0, -.0028); b = g.random() * 6.28; rr = .038 * np.sqrt(g.random()) * (1 - .5 * f); o.append(c.tint(hc(st, ('#e6cc98', '#dab678', '#eedcb4')[i % 3]) * 1.35).rot('x', g.normal() * 26).rot('z', g.random() * 360).mv(cos(b) * rr, sin(b) * rr, h * .72 + .024 * f))
    if kind == 'gai':
        n = 13 // (1, 2, 3)[st.lod]
        for i in range(n): f = i / n; p = soft(st, .034 * g.uniform(.8, 1.15), .024, .021, .008, .011, 'crust', n=2, k=2); p = p.cp(v=p.v + .0036 * np.stack([vnoise(p.v, 95, i * 3 + j, 2) for j in range(3)], 1)); c = np.clip(.75 + .9 * vnoise(p.v, 70, i, 2), .35, 1.5)[:, None]; b = i * 2.4; rr = .032 * (1 - f) ** .6; o.append(p.tint(hc(st, '#96501f') * 1.35 * c).rot('x', g.normal() * 30).rot('z', g.random() * 360).mv(cos(b) * rr, sin(b) * rr, .014 + .034 * f))
    if kind == 'pak':                                                           # stir-fried cabbage with carrot
        o.append(top('#c8c88e', .66, .006))
        for i in range(24 // (1, 2, 4)[st.lod]): kx = 5 if not st.lod else 3; u = np.linspace(0, 1, kx); L, w = g.uniform(.018, .030), g.uniform(.0035, .0070); P = np.stack([np.stack([(u - .5) * L, y * w + .002 * sin(u * 6 + i), .004 * sin(u * 5 + i) + .002 * y * sin(u * 7 + i)], 1) for y in (-1, 1)], 1); c = grid(P, 'rind'); c = c + c.flip().mv(0, 0, -.0009); b = g.random() * 6.28; rr = .040 * np.sqrt(g.random()); cc = '#d8702a' if i % 8 == 3 else ('#dfe2b4', '#c2cf86', '#ecead0', '#a9bf66')[i % 4]; o.append(c.tint(hc(st, cc)).rot('x', g.normal() * 24).rot('z', g.random() * 360).mv(cos(b) * rr, sin(b) * rr, h * .76 + .016 * (1 - rr / .042) * g.random() + .002))
    if kind == 'sod':                                                           # raw vegetables: cabbage wedge, cucumber, long beans
        o.append(top('#dfe6c8', .50, .002)); o += [soft(st, .052, .030, .034, .010, .014, 'rind', n=2, k=2).tint(hc(st, '#cfe0a0')).rot('x', 24).rot('z', 30).mv(.010, .016, h * .55)] + [cyl(.0135, .0135, .0036, st.n(14, 6), .0008, 'rind').tint(hc(st, '#4f7a34')) .rot('x', 50).rot('z', 200 + 9 * i).mv(-.024 + .0085 * i, -.012 - .002 * i, h * .86) + cyl(.0122, .0122, .0040, st.n(14, 6), 0, 'rind').tint(hc(st, '#dbe6b8')).rot('x', 50).rot('z', 200 + 9 * i).mv(-.024 + .0085 * i, -.0124 - .002 * i, h * .86) for i in range(5)] + [wire([(-.040, .010 + .006 * i, h * .80), (-.012, .014 + .006 * i, h * 1.02), (.016, .006 + .006 * i, h * 1.12)], .0030, 6 if not st.lod else 3, 'rind').tint(hc(st, '#4a7a2c') * (1 + .1 * i)) for i in range(4)]
    if kind == 'ua':
        o.append(top('#5a7a34', .56, .003))
        for i in range(12 // (1, 1, 2)[st.lod]): b = i * 2.399; rr = .036 * np.sqrt((i + .5) / 12); s = cyl(.0128, .0128, .0085, st.n(12, 6), .0018, 'roastskin').tint((1.15, .95, .75)) + cyl(.0112, .0112, .0006, st.n(12, 6), 0, 'crust').tint(hc(st, '#b8703a') * 1.35).mv(0, 0, .0086); o.append(s.rot('x', 52).rot('z', math.degrees(b) + 90).mv(cos(b) * rr, sin(b) * rr, h * .74 + .010 * (1 - i / 12)))
    return join(o)
@asset('KhantokeTray', M_, 'ขันโตก')
def khantoke(st):
    """low red lacquer tray-table with a net of fine gold lines on the rim, turned legs; photo of a khantoke dinner: nine blue-and-white bowls close together round the krathip, two spoons"""
    if st.k == 'N':
        red = hc(st, '#8a231a'); p = A_.khantoke(st); k = np.isin(p.m, [mid('lacquer'), mid('gilt')]); p = sw(Part(p.v, p.f[k], p.uv[k], p.m[k], p.c), gilt='oldbrass', lacquer='raklac', tint=dict(raklac=red)); zt = .170; o = [p + khantokerim(st), kratip2(st, .84, 'twill', 7, True, strap=False).mv(0, 0, zt)]
        for i, kd in enumerate(('hang', 'num', 'pak', 'gai', 'krop', 'mu', 'sod', 'ong', 'ua')): b = -pi / 2 + i * 2 * pi / 9 + .05 * sin(i * 2.7); rr = .1880 + .004 * sin(i * 1.9); o.append(dinner(st, kd, i).rot('z', i * 67).mv(cos(b) * rr, sin(b) * rr, zt + .0008))
        o += [A_.soupspoon(st, .095, (1., 1., .97)).rot('z', z).mv(x, y, zt + .006) for x, y, z in ((-.075, -.082, 60), (.082, -.070, 118))]; return join(o)
    return khantoke_(st)
def khantokerim(st):
    R, zt = .27, .17; o = [outward(turned(st, [(R * 1.001, zt + .004), (R * 1.003, zt + .028)], 'khoen', .13, 64)), outward(turned(st, [(R * .958, zt + .006), (R * .966, zt + .028)], 'khoen', .13, 64), True)]; a = np.linspace(0, 2 * pi, st.n(56, 12) + 1); rr2 = np.linspace(.90, .955, 2) * R; T = np.stack([np.stack([cos(a) * r, sin(a) * r, np.full(len(a), zt + .0009)], 1) for r in rr2]); T[:, -1] = T[:, 0]; o.append(agree(grid(T, 'khoen', T[..., :2]), (0, 0, 1.))); o += [ringt(st, R * r, .0008, 'oldbrass', 64, 4).tint((1.3, 1.2, 1.)).mv(0, 0, zt + .0012) for r in (.90, .945)] if not st.lod else []; return join(o)
def khantoke_(st):
    """low red lacquer tray-table with a net of fine gold lines on the rim, turned legs, six small bowls round a krathip"""
    H = st.k == 'H'; keep = A_.kratip; A_.kratip = lambda s_, s=1., lid=True, *a, **k: kratip2(s_, s * 1.05, 'twill', 7, lid, strap=False)
    try: p = A_.khantoke(st)
    finally: A_.kratip = keep
    red = hc(st, '#8a231a'); q = sw(p, gilt='oldbrass', lacquer='raklac', weave='twill', tint=dict(raklac=red)); R, zt = .27, .17; o = [q, outward(turned(st, [(R * 1.001, zt + .004), (R * 1.003, zt + .028)], 'khoen', .13, 64)), outward(turned(st, [(R * .958, zt + .006), (R * .966, zt + .028)], 'khoen', .13, 64), True)]; a = np.linspace(0, 2 * pi, st.n(56, 12) + 1); rr2 = np.linspace(.90, .955, 2) * R; T = np.stack([np.stack([cos(a) * r, sin(a) * r, np.full(len(a), zt + .0009)], 1) for r in rr2]); T[:, -1] = T[:, 0]; o.append(agree(grid(T, 'khoen', T[..., :2]), (0, 0, 1.))); o += [ringt(st, R * r, .0008, 'oldbrass', 64, 4).tint((1.3, 1.2, 1.)).mv(0, 0, zt + .0012) for r in (.90, .945)] if not st.lod else []; return join(o)
@asset('TeaSet', M_, 'ชุดน้ำชา')
def teaset(st):
    p = sw(A_.teaset(st), teak='rubteak')
    if st.k != 'H': return p
    zt = .017; ce = hexc('#5c6a5c') * .55; pot = outward(turned(st, [(.002, .006), (.034, .005), (.054, .024), (.062, .046), (.054, .069), (.037, .083)], 'ceramic', 0, 34), True).rot('z', 24).mv(-.075, .035, zt); lid = lathe([(.0345, .0), (.0325, .0048), (.018, .0122), (.002, .0150)], st.n(34, 10), 'ceramic', 0, False); lid = (lid if normals(lid)[:, 2].sum() < 0 else lid.flip()).rot('x', 150).mv(.02, -.02, zt + .034); return p + (pot + lid).tint(ce)
@asset('CoffeeSet', M_, 'ชุดกาแฟโบราณ')
def coffeeset(st): return sw(A_.coffeeset(st), cloth='cottoncloth', teak='rubteak')
