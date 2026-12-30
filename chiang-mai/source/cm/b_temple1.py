"""Great halls of the old city, rebuilt from photographs. Every hall has its own roof section, gable, stair and colours.
Shared tools first: clay tiles, bargeboards with cast lace, naga finials, carved scrollwork that fills any panel, cusped arches."""
import numpy as np, math
from .geo import *
from . import kit as K, sdf as D
from .kit import LOD, horn, leaf
from .assets import asset
from .a_chedi import orientto, around, weather, flowers
A2 = lambda *a: np.array(a, float)
from . import geo as G_
def solid(p):
    """without the triangles that have no area (corners of a box or board with no chamfer)"""
    i = np.where(p.f < 0, p.f[:, [2]], p.f); P = p.v[i]; k = np.linalg.norm(np.cross(P[:, 2] - P[:, 0], P[:, 3] - P[:, 1]), axis=1) > 1e-9; return p if k.all() else p.cp(f=p.f[k], uv=p.uv[k], m=p.m[k])
def box(sx, sy, sz, b=.01, m='teak', base=False, grain=None): b = 0 if LOD[0] else b; p = G_.box(sx, sy, sz, b, m, base, grain); return p if b else solid(p)     # chamfers only on the full model
def prism(poly, d, b=.008, m='teak', back=True): b = 0 if LOD[0] else b; p = G_.prism(poly, d, b, m, back); return p if b else solid(p)
def rect(w, h, b=.005): return np.array([[w, -h], [w, h], [-w, h], [-w, -h]]) / 2 if LOD[0] else G_.rect(w, h, b)
# ------------------------------------------------------------------ roof
def tilefield(st, cv, y0, y1, size=(.20, .17), th=.024, tint=(1, 1, 1), seed=0, m='rooftile', dirt=.16, edge=1., pale=1.32):
    """clay tiles on the slope cv (k,2: x, z from the ridge to the eave) between y0 and y1, +x side. Six triangles a tile, four when size has a third value of 0 (big roofs: no side faces)"""
    cv = np.asarray(cv, float); L = np.r_[0, np.linalg.norm(np.diff(cv, axis=0), axis=1).cumsum()]
    if st.lod:
        n = 6 if st.lod == 1 else 3; s = np.linspace(0, L[-1], n); q = np.stack([np.interp(s, L, cv[:, k]) for k in (0, 1)], 1); g = grid(np.stack([np.c_[q[:, 0], np.full(n, y), q[:, 1] + .02] for y in (y0, y1)], 1), 'tilefar' if m == 'rooftile' else m, np.stack(np.meshgrid(s, A2(y0, y1), indexing='ij'), -1)[..., ::-1]); return orientto(g, (.3, 0, 1)).tint(tint)
    tw, ex = size[:2]; g = np.random.default_rng(1000 + int(seed)); nr = max(2, round(L[-1] / ex)); ex = L[-1] / nr; nc = max(1, round((y1 - y0) / tw)); tw = (y1 - y0) / nc; s = (np.arange(nr) + .5) * ex
    P = np.stack([np.interp(s, L, cv[:, k]) for k in (0, 1)], 1); e = ex * .7; T = nz(np.stack([np.interp(s + e, L, cv[:, k]) - np.interp(s - e, L, cv[:, k]) for k in (0, 1)], 1)); N = np.stack([-T[:, 1], T[:, 0]], 1)
    r, c = [q.ravel() for q in np.meshgrid(np.arange(nr), np.arange(nc), indexing='ij')]; n = len(r); yy = np.clip(y0 + (c + .5 + np.where(r % 2, .25, -.25)) * tw, y0 + tw * .3, y1 - tw * .3); q3 = np.stack([P[r, 0] * .45, yy * .45, P[r, 1] * .1 + seed], 1); lost = np.zeros(n, bool)
    if st.lose: lost = (vnoise(q3, 1.1, seed, 2) > .40 - st.lose) | (g.random(n) < st.lose * .25)
    sl = g.normal(size=n) * st.slip * .6; roll = g.normal(size=n) * .018 * st.bjit; yaw = g.normal(size=n) * .012 * st.bjit; w, a, b = tw * .488, ex * .70, ex * .52; hi = th * 1.5
    U = np.array([(-w, -a, .0), (w, -a, .0), (w, b, hi), (-w, b, hi), (-w, b, hi), (w, b, hi), (w, b, hi - th), (-w, b, hi - th), (w, -a, 0), (w, b, hi - th), (w, b, hi), (-w, -a, 0), (-w, b, hi), (-w, b, hi - th)]); F = np.array([(3, 2, 1, 0), (7, 6, 5, 4), (8, 10, 9, -1), (11, 13, 12, -1)])[:2 if len(size) > 2 else 4]; i = np.where(F < 0, F[:, [2]], F); uv = U[i][..., [0, 1]] - U[i][..., [2, 2]] * [0, 1.]
    unit = Part(U, F, uv, mid(m)); ec = np.ones((14, 3)); ec[4:8] *= edge; ec[2:4] *= 1 + (edge - 1) * .35; unit = unit.cp(c=ec); R = np.zeros((n, 3, 3)); R[:, 1, 0] = 1; R[:, 0, 1], R[:, 2, 1] = T[r, 0], T[r, 1]; R[:, 0, 2], R[:, 2, 2] = N[r, 0], N[r, 1]
    if np.linalg.det(R[0]) < 0: unit = unit.sc(-1, 1, 1)
    if np.linalg.det(R[0]) < 0: R[:, 1, 0] = -1
    unit = orientto(unit, (0, .2, 1)) if (normals(unit)[:4, 2].sum() < 0) else unit; R = R @ rots('z', np.degrees(yaw)) @ rots('y', np.degrees(roll)); t = np.stack([P[r, 0] + T[r, 0] * sl, yy, P[r, 1] + T[r, 1] * sl], 1)
    col = st.tints(n, .17, .05) * np.asarray(tint, float) * (1 + dirt * vnoise(q3, 1.6, seed + 5, 3))[:, None] * (1 - .16 * sstep(.35, 0, s[r] / L[-1]))[:, None]; dk = g.random(n); col[dk < .06] *= .62; col[dk > .93] *= pale; k = ~lost
    return arr(unit, R[k], t[k], None, col[k], g.random((n, 2))[k] * 3)
def sheet(cv, y0, y1, dz, m, tint=(1, 1, 1), up=False):
    """boards under a slope, dz below it, seen from below"""
    q = np.asarray(cv, float)[::4]; q = q if np.allclose(q[-1], cv[-1]) else np.r_[q, cv[-1:]]; q = q - [0, dz]; L = np.r_[0, np.linalg.norm(np.diff(q, axis=0), axis=1).cumsum()]; n = max(2, int((y1 - y0) / 3) + 1); Y = np.linspace(y0, y1, n)
    return orientto(grid(np.stack([np.c_[q[:, 0], np.full(len(q), y), q[:, 1]] for y in Y], 1), m, np.stack(np.meshgrid(L, Y, indexing='ij'), -1)[..., ::-1]), (0, 0, 1 if up else -1)).tint(tint)
def tooth(L, w, d, m, lean=.35):
    """small cast flame for the back of a bargeboard; stands on z=0"""
    q = A2((-w / 2, 0), (w / 2, 0), (w * .46 + lean * L * .3, L * .5), (lean * L, L), (-w * .30 + lean * L * .15, L * .55)); n = len(q); f = np.c_[q[:, 0], np.full(n, -d / 2), q[:, 1]]; b = f + [0, d, 0]; i = np.arange(n); j = (i + 1) % n
    p = ngon(f, m) + ngon(b, m, True); s = np.concatenate([np.stack([f[i], f[j], b[j], b[i]], 1)]).reshape(-1, 3); return orientto(ngon(f, m), (0, -1, 0)) + orientto(ngon(b, m), (0, 1, 0)) + orient(boxuv(Part(s, np.arange(4 * n).reshape(-1, 4), m=mid(m))))
def barge(st, cv, w=.46, m='goldlace', tint=(1, 1, 1), lobe=.22, drop=.17, t=.075, tooth_=.13, tm=None, over=.05, trim=0., back='paint', bt=(.32, .06, .05), seed=0, rim='gilt', rimt=None):
    """bargeboard along the slope cv on the +x side, front face looking to -y at y=-t/2: cast lace that ends in lobes below, small flames above"""
    cv = np.asarray(cv, float); L = np.r_[0, np.linalg.norm(np.diff(cv, axis=0), axis=1).cumsum()]; S = L[-1] - trim; k = max(2, round(S / lobe)); per = (5, 3, 1)[st.lod]; s = np.linspace(0, S, k * per + 1); P = np.stack([np.interp(s, L, cv[:, i]) for i in (0, 1)], 1); T = nz(np.gradient(P, axis=0)); N = np.stack([-T[:, 1], T[:, 0]], 1); f = (s / S * k) % 1; f[-1] = 0
    dp = drop * np.where(f < .18, f / .18 * .55, np.sqrt(np.clip(1 - ((f - .42) / .60) ** 2, 0, 1))) if st.lod < 2 else np.full(len(s), drop * .5); top, mid1, bot = P + N * over, P - N * (w * .55), P - N * (w + dp)[:, None]; O = [np.c_[q[:, 0], np.full(len(q), y), q[:, 1]] for q, y in ((top, t / 2), (top, -t / 2), (mid1, -t / 2 - .006), (bot, -t / 2), (bot, t / 2))]; H = np.stack([np.zeros(len(s)), np.zeros(len(s)) + t, np.full(len(s), t + w * .55 + over), t + w + over + dp, 2 * t + w + over + dp], 1); uv = np.stack([np.broadcast_to(s[:, None], H.shape), H], -1)
    fr = grid(np.stack(O[1:4], 1), m, uv[:, 1:4]); fr = orientto(fr, (0, -1, 0)).tint(tint); o = [fr, orientto(grid(np.stack(O[:2], 1), m, uv[:, :2]), (0, 0, 1)).tint(tint), orientto(grid(np.stack(O[3:], 1), rim, uv[:, 3:]), (0, 0, -1)).tint(rimt if rimt is not None else (1.05, 1.0, .88)), orientto(grid(np.stack([O[4], O[0]], 1), back, np.stack([uv[:, 0], uv[:, 3]], 1)), (0, 1, 0)).tint(bt)]
    if st.lod < 2: o.append(sweep(np.c_[P[:, 0], np.full(len(s), -t / 2 - .012), P[:, 1]][::(3 if not st.lod else 1)] - np.c_[N[:, 0], 0 * s, N[:, 1]][::(3 if not st.lod else 1)] * .035, rect(.045, .06, .010), rim, up=(0, 0, 1)).tint(rimt if rimt is not None else (1.08, 1.04, .92)))
    if tooth_ and not st.lod:
        n = int(S / (tooth_ * 1.25)); q = (np.arange(n) + .7) * S / n; g = np.random.default_rng(seed + 3); q = q[g.random(n) > st.pick(0, .16, 0)]; X = np.stack([np.interp(q, L, cv[:, i]) for i in (0, 1)], 1); E = nz(np.stack([np.interp(q + .1, L, cv[:, i]) - np.interp(q - .1, L, cv[:, i]) for i in (0, 1)], 1)); M = np.stack([-E[:, 1], E[:, 0]], 1); o.append(arr(tooth(tooth_ * 1.15, tooth_ * 1.15, .05, tm or 'gilt'), rots('y', -np.degrees(np.arctan2(E[:, 1], E[:, 0]))), np.c_[X[:, 0] + M[:, 0] * over, 0 * q, X[:, 1] + M[:, 1] * over]).tint(tint))
    return join([q.uvm(.52) if q.m[0] == mid(m) else q for q in o])
_C = {}
def hanghong(st, H=1.6, m='goldlace', tint=(1, 1, 1), mouth='paint', mt=(.75, .06, .05)):
    """naga at the foot of a bargeboard: the board swings round into a chest, the head looks outwards (+x) with an open red mouth under a broad crest of flames. Origin: end of the board's middle line"""
    key = ('hh', st.k, st.lod, m)
    if key not in _C:
        v = (.0365, .058, .09)[st.lod]; f2 = lambda k: ((0, 1, 0), k)
        B = [(D.chain([(-.46, 0, .42), (-.24, 0, .20), (.02, 0, .05), (.24, 0, .07), (.37, 0, .24), (.36, 0, .46), (.28, 0, .66), (.27, 0, .82)], [.16, .185, .20, .205, .19, .165, .145, .135], f2(2.1)), .05), (D.chain([(.27, 0, .86), (.42, 0, .90), (.55, 0, .965), (.60, 0, 1.06), (.565, 0, 1.12)], [.125, .085, .058, .034, .012], f2(1.5)), .04), (D.chain([(.30, 0, .72), (.42, 0, .69), (.53, 0, .73)], [.085, .052, .020], f2(1.5)), .03), (D.chain([(.20, 0, .90), (.10, 0, 1.08), (.16, 0, 1.28), (.10, 0, 1.46), (.15, 0, 1.68)], [.14, .145, .112, .070, .014], f2(3.0)), .04)]
        F = [(D.chain([(x, 0, z), (x + a * .5, 0, z + b * .5), (x + a, 0, z + b)], [.055, .042, .010], f2(2.0)), .015) for x, z, a, b in ((.17, .42, -.20, .17), (.14, .60, -.21, .20), (.10, .80, -.20, .22), (.02, 1.00, -.13, .22), (.05, 1.22, -.12, .20), (.23, 1.02, .10, .20), (.20, 1.22, .10, .20), (.13, .24, -.17, .14))] if st.lod < 2 else []
        p = D.mesh(D.U(B + F, .03), (-.62, -.13, -.18), (.66, .13, 1.72), v, 'plaster', .45); q = [boxuv(p).uvm(.62).mat('#')]
        if st.lod < 2: q += [D.mesh(D.chain([(.30, 0, .79), (.40, 0, .79), (.50, 0, .84)], [.050, .040, .018], f2(.75)), (.22, -.11, .70), (.54, .11, .90), v * .9, mouth, .4).tint(mt)] + [lathe([(.032, 0), (.024, .014), (.001, .022)], 8, 'limewash', cap=False).rot('x', 90 * s_).mv(.345, -.078 * s_, .93) for s_ in (1, -1)]
        _C[key] = q
    q = _C[key]; b = q[0].cp(m=np.full(len(q[0].f), mid(m))); b = b.tint(np.clip(.78 + .28 * b.v[:, 2:3], .7, 1.1) * np.array(tint)); return join([b] + q[1:]).sc(H / 1.72)
def chofa(st, H=2.6, m='gilt', tint=(1, 1, 1), lean=.28, gem='mirrorblue', tailm='goldlace'):
    """slender finial of the gable: bulb with a blue gem, a small beak, a long S-curve with a curled tip; it leans towards -y"""
    P = np.array([(0, .03, -.06), (0, .02, .06), (0, .0, .15), (0, -.16 * lean, .27), (0, -.40 * lean, .40), (0, -.72 * lean, .53), (0, -.93 * lean, .66), (0, -.94 * lean, .78), (0, -.80 * lean, .88), (0, -.78 * lean, .945), (0, -.92 * lean, 1.0)]) * H; o = [horn(P, np.array([.050, .066, .062, .049, .038, .031, .025, .020, .016, .011, .003]) * H, m, .62, (14, 8, 5)[st.lod]).tint(tint)]
    if st.lod < 2:
        o.append(horn(np.array([(0, -.15 * lean / .28, .345), (0, -.205 * lean / .28 - .012, .365), (0, -.235 * lean / .28 - .018, .345)]) * H, np.array([.034, .020, .003]) * H, m, .7, 8).tint(tint)); o += [prism(A2((0, -.075), (.028, 0), (0, .075), (-.028, 0)) * H, .012, .003, gem).rot('z', 90 * s).mv(s * .040 * H, .0, .11 * H) for s in (-1, 1)]
        for i, (y, h) in enumerate(((.05, .13), (.11, .10), (.17, .075), (.23, .05))): o.append(tooth(h * H, .10 * H, .05 * H, tailm, -.5).rot('z', 90).mv(0, y * H, -.03 * H).tint(tint))
    return join(o)
def verge(cv, y, w=.16, h=.10, m='limewash', tint=(.97, .95, .9)): P = np.c_[cv[:, 0], np.full(len(cv), y), cv[:, 1] + h * .2][::3]; return sweep(P, rect(w, h, .015), m, up=(0, 0, 1)).tint(tint)
def stepped(st, tiers, secs, tile, bt, rt=(.9, .88, .82), wood=(.42, .05, .05), hh=1.6, bw=.46, cho=2.6, gold='gilt', gt=(1, 1, 1), lace='goldlace', fasc=.42, soffit='laithong', open_=(), xwall=7.9, front=1.6, seed=0, ridge=(.34, .22), size=(.20, .17), lobe=.22, drop=.17, sill=None, sag=0., nagatint=None, step=.8, barf=None, chof=None, fillm=None, lap=.35, flash=None, edge=1., sofft=(1, 1, 1), pale=1.32, vg=(.16, .10, (.97, .95, .9)), fw=.15, tm='rooftile'):
    """long roof of stacked sections. tiers: [(x0, z0, x1, z1, bow)] from the ridge to the eave; secs: [(y0, y1, dz, front gable?, rear gable?)]"""
    o = []; cvs = []; bts = bt if isinstance(bt, list) else [bt] * len(secs)
    for i, (y0, y1, dz, gf, gr) in enumerate(secs):
        C = [K.curve((x0, z0 + dz), (x1, z1 + dz), bow, 25) for x0, z0, x1, z1, bow in tiers]; cvs.append(C); ya, yb = y0 + (.05 if gf else -lap), y1 + (-.05 if gr else lap); seen = i in open_
        for j, cv in enumerate(C):
            for s in (1, -1):
                p = [tilefield(st, cv, ya, yb, size, tint=tile, seed=seed + i * 20 + j * 4 + s, edge=edge, pale=pale, m=tm)]; x, z = cv[-1]; T = nz(cv[-1] - cv[-3])
                p.append(box(.055, yb - ya - .02, fasc if j < len(C) - 1 else fasc * .85, .008, 'paint', grain=1).tint(wood).mv(x - .10, (ya + yb) / 2, z - .02 - fasc * .5))   # deep red board under every eave
                if j < len(C) - 1: x2 = C[j + 1][0, 0]; z2 = C[j + 1][0, 1]; p.append(orientto(grid(np.array([[(x2 + .06, y, z_) for z_ in (z2 - .1, z + .1)] for y in (ya, yb)]), 'paint'), (1, 0, 0)).tint(np.array(wood) * .35))
                if flash and j: p += [verge(cv, ye, fw, .07 if fw > .1 else .05, 'limewash', flash) for ye, on in ((ya + .06, not gf), (yb - .06, not gr)) if on]; p.append(box(fw + .01, yb - ya, .035, .005, 'limewash').tint(flash).rot('y', 38).mv(cv[0, 0] + .06, (ya + yb) / 2, cv[0, 1] + .05))
                if st.lose:
                    p.append(sheet(cv, ya, yb, .10, 'oldwood', (.62, .60, .56), True))
                    if not st.lod: nb = int(np.linalg.norm(cv[-1] - cv[0]) / .34); tb = (np.arange(nb) + .5) / nb * (len(cv) - 1); p += [box(.05, yb - ya, .04, 0, 'oldwood').tint((.8, .76, .7)).mv(np.interp(q_, np.arange(len(cv)), cv[:, 0]), (ya + yb) / 2, np.interp(q_, np.arange(len(cv)), cv[:, 1]) - .06) for q_ in tb]
                if seen: p.append(sheet(cv, ya, yb, .13, soffit, sofft))
                elif j == len(C) - 1: xi = xwall - .5; q = cv[cv[:, 0] > xi]; p.append(sheet(q, ya, yb, .13, 'paint', np.array(wood) * .8))
                p = join(p); o.append(p if s > 0 else p.sc(-1, 1, 1))
        h = C[0][0, 1]; n = max(2, round((yb - ya) / .8)) if st.lod < 2 else 2; Y = np.linspace(ya, yb, n); up = .10 * np.abs((Y - (ya + yb) / 2) / ((yb - ya) / 2)) ** 8; o.append(sweep(np.c_[0 * Y, Y, h + .04 + up], np.array([(-.5, -.75), (.5, -.75), (.42, .25), (.22, .5), (-.22, .5), (-.42, .25)]) * [ridge[0], ridge[1]], 'limewash').tint(rt))
        for on, ye, f in ((gf, y0, 1), (gr, y1, -1)):
            if not on: continue
            e = []
            for j, cv in enumerate(C):
                q = join([barf(cv, i, j), verge(cv, .13 if vg[0] > .14 else .10, vg[0], vg[1], 'limewash', vg[2])]) if barf else join([barge(st, cv, bw, lace, bts[i], lobe, drop, seed=seed + i * 9 + j, trim=.10), hanghong(st, hh, lace, nagatint or bts[i]).mv(cv[-1, 0] - .12 * hh / 1.6, -.0, cv[-1, 1] - .19 * hh / 1.6 - bw * .45), verge(cv, .13 if vg[0] > .14 else .10, vg[0], vg[1], 'limewash', vg[2])]); e += [q, q.sc(-1, 1, 1)]
                b = cv[::3]; dn = step + .55 if i > 0 and f > 0 else .8; g = grid(np.stack([np.c_[b[:, 0], np.full(len(b), .34), b[:, 1] - .05], np.c_[b[:, 0], np.full(len(b), .34), b[:, 1] - dn]], 1), 'paint'); g = orientto(g, (0, -1, 0)).tint(np.array(wood) * .55); e += [g, g.sc(-1, 1, 1)] if not (f > 0 and i == 0) else []
            e.append((chof(i) if chof else chofa(st, cho, gold, gt)).mv(0, .02, h + .02)); e = join(e); o.append((e if f > 0 else e.rot('z', 180)).mv(0, ye, 0))
    p = join(o)
    if sag:                                                                    # old timbers: every section hangs between its gables, most at the ridge
        y, z = p.v[:, 1], p.v[:, 2]; d = np.zeros(len(y)); zt, zb = tiers[0][1], tiers[-1][3]
        for i, (y0, y1, dz, _, _) in enumerate(secs): t = np.clip((y - y0) / (y1 - y0), 0, 1); d += np.where((y >= y0) & (y < y1), 4 * t * (1 - t), 0) * sag * min(1.6, (y1 - y0) / 8) * (1 + .3 * math.sin(i * 2.3))
        w = .25 + .75 * np.clip((z - zb) / (zt - zb), 0, 1); v = p.v.copy(); v[:, 2] -= d * w; v[:, 0] += d * w * .3 * np.sin(y * .7); p = p.cp(v=v)
    return p, cvs
# ------------------------------------------------------------------ carved scrollwork
def _leafstrip(pts, w, h, n=5):
    """leaf with a raised rib along pts (k,2) in the x-z plane, facing -y. returns verts and faces"""
    q = resample(catmull(np.asarray(pts, float), 5), n); T = nz(np.gradient(q, axis=0)); N = np.stack([-T[:, 1], T[:, 0]], 1); t = np.linspace(0, 1, n); hw = w * np.sin(np.pi * np.clip(t * .86 + .12, 0, 1)) ** .8 * .5; hw[-1] = 0; hh = h * (1 - t * .7); hh[-1] = 0
    return grid(np.stack([np.c_[q[:, 0] + N[:, 0] * hw * s, -hh * k, q[:, 1] + N[:, 1] * hw * s] for s, k in ((1, .0), (.0, 1.), (-1, .0))], 1), 'gilt')
def volute(st, kind=0):
    """one spiral vine of radius 1, thick with leaves outside and inside the turn, a flower in its eye; starts at (1, 0). Covers about four fifths of its circle"""
    key = ('vol', kind, min(st.lod, 1), st.k)
    if key in _C: return _C[key]
    n = 24; t = np.linspace(0, 1, n); th = t * 2 * np.pi * (1.22 if kind == 0 else 1.02); rad = .80 * (1 - t) ** .9 + .15; c = np.c_[rad * np.cos(th), rad * np.sin(th)]; T = nz(np.gradient(c, axis=0)); N = np.stack([T[:, 1], -T[:, 0]], 1); w = .15 * (1 - t) + .07; h = .36 * (1 - .3 * t); o = []
    o.append(grid(np.stack([np.c_[c[:, 0] + N[:, 0] * w * a, -h * b, c[:, 1] + N[:, 1] * w * a] for a, b in ((-1, 0), (-.55, .8), (0, 1), (.55, .8), (1, 0))], 1), 'gilt'))
    for i, q in enumerate(np.linspace(.0, .86, 11 if kind == 0 else 9)):
        a = int(q * (n - 1)); p, d, e = c[a], T[a], N[a]; L = .50 * (1 - .50 * q) * (1.12 if i % 2 else .92); o.append(_leafstrip([p - d * .05, p + e * L * .42 + d * L * .40, p + e * L * .50 + d * L * .92, p + e * L * .26 + d * L * 1.25], .46 * (1 - .4 * q), .30 + .05 * (i % 2)))
        if i % 2 == 0 and q < .75: o.append(_leafstrip([p, p - e * L * .40 + d * L * .35, p - e * L * .46 + d * L * .85], .34 * (1 - .3 * q), .24, 4))
    e = c[-1] * .1; k = 6; o += [_leafstrip([e, e + A2(math.cos(a), math.sin(a)) * .20, e + A2(math.cos(a + .2), math.sin(a + .2)) * .36], .27, .34, 4) for a in np.arange(k) * 2 * np.pi / k]; o.append(lathe([(.12, 0), (.10, .10), (.05, .16), (.002, .17)], 8, 'gilt', cap=False).rot('x', 90).mv(e[0], -.28, e[1])); p = join([orientto(x, (0, -1, 0)) for x in o]); _C[key] = p; return p
def volute_s(st, kind=0):
    """the same scroll for small sizes, about 150 triangles"""
    key = ('vols', kind, st.k)
    if key in _C: return _C[key]
    n = 10; t = np.linspace(0, 1, n); th = t * 2 * np.pi * (1.05 if kind == 0 else .88); rad = .78 * (1 - t) ** .85 + .18; c = np.c_[rad * np.cos(th), rad * np.sin(th)]; T = nz(np.gradient(c, axis=0)); N = np.stack([T[:, 1], -T[:, 0]], 1); w = .17 * (1 - t) + .10; h = .38 * (1 - .3 * t); o = [grid(np.stack([np.c_[c[:, 0] + N[:, 0] * w * a, -h * b, c[:, 1] + N[:, 1] * w * a] for a, b in ((-1, 0), (0, 1), (1, 0))], 1), 'gilt')]
    for i, q in enumerate(np.linspace(.0, .80, 7)): a = int(q * (n - 1)); p, d, e = c[a], T[a], N[a]; L = .56 * (1 - .45 * q); o.append(_leafstrip([p - d * .05, p + e * L * .42 + d * L * .40, p + e * L * .48 + d * L * .92, p + e * L * .24 + d * L * 1.2], .52 * (1 - .35 * q), .32, 4))
    e = c[-1] * .1; o.append(lathe([(.36, .04), (.28, .22), (.10, .34), (.002, .36)], 7, 'gilt', cap=False).rot('x', 90).mv(e[0], 0, e[1])); p = join([orientto(x, (0, -1, 0)) for x in o]); _C[key] = p; return p
def pdist(Q, poly):
    """signed distance to a closed outline, positive inside"""
    A, B = poly, np.roll(poly, -1, 0); d = B - A; L = (d ** 2).sum(1) + 1e-12; w = Q[:, None] - A[None]; t = np.clip((w * d).sum(2) / L, 0, 1); D2 = ((w - t[..., None] * d) ** 2).sum(2).min(1); c = (A[None, :, 1] > Q[:, None, 1]) != (B[None, :, 1] > Q[:, None, 1]); x = (B - A)[None, :, 0] * (Q[:, None, 1] - A[None, :, 1]) / np.where(np.abs(d[:, 1]) < 1e-12, 1e-12, d[:, 1])[None] + A[None, :, 0]; ins = (c & (Q[:, None, 0] < x)).sum(1) % 2 == 1; return np.sqrt(D2) * np.where(ins, 1, -1)
def carve(st, poly, y=0., rmax=.3, rmin=.07, margin=.04, m='gilt', tint=(1, 1, 1), seed=0, sym=True, relief=.18, holes=(), over=1.17, cx=0., fine=.19):
    """fills an outline in the x-z plane with spiral vines, big ones first, small ones in the gaps; mirrored about x = cx"""
    poly = np.asarray(poly, float)
    if st.lod: g = orientto(ngon(np.c_[poly[:, 0], np.full(len(poly), y - .02), poly[:, 1]], 'kanok'), (0, -1, 0)); return g.tint(np.array(tint) * 1.5)
    lo, hi = poly.min(0), poly.max(0); n = int(max(40, min(120, max(hi - lo) / rmin * 1.6))); X, Z = np.meshgrid(np.linspace(cx if sym else lo[0], hi[0], n), np.linspace(lo[1], hi[1], n), indexing='ij'); Q = np.c_[X.ravel(), Z.ravel()]; d = pdist(Q, poly) - margin
    if sym: d = np.minimum(d, Q[:, 0] - cx - .01)
    for hx, hz, hr in holes: d = np.minimum(d, np.hypot(Q[:, 0] - hx, Q[:, 1] - hz) - hr)
    g = np.random.default_rng(seed); C = []; d = d + g.normal(size=len(d)) * rmin * .03
    while len(C) < 400:
        i = int(np.argmax(np.minimum(d, rmax) + 1e-3 * d))
        if d[i] < rmin: break
        r = min(d[i], rmax); C.append((*Q[i], r)); d = np.minimum(d, np.hypot(*(Q - Q[i]).T) - r)
    if not C: return Part()
    C = np.array(C); ang = np.zeros(len(C)); hand = np.ones(len(C))
    for i in range(1, len(C)): e = np.hypot(*(C[:i, :2] - C[i, :2]).T) - C[:i, 2]; j = int(np.argmin(e)); ang[i] = math.degrees(math.atan2(C[j, 1] - C[i, 1], C[j, 0] - C[i, 0])); hand[i] = -hand[j]
    ang[0] = -90; o = []
    for mir in ((1, -1) if sym else (1,)):
        for hd in (1, -1):
            for kd in (0, 1):
                for sm in (0, 1):
                    k = (hand == hd) & ((np.arange(len(C)) % 3 == 2) == (kd == 1)) & ((C[:, 2] < fine) == (sm == 1))
                    if not k.any(): continue
                    u = (volute_s if sm else volute)(st, kd); u = u if hd * mir > 0 else u.sc(-1, 1, 1); a = ang[k] if mir > 0 else 180 - ang[k]; a = a if hd * mir > 0 else a - 180; c = C[k]; s = c[:, 2] * over; o.append(arr(u, rots('y', -a), np.c_[cx + mir * (c[:, 0] - cx), np.full(len(c), y), c[:, 1]], np.c_[s, np.minimum(s, relief), s], st.tints(len(c), .10, .03)))
    return join(o).mat(m).tint(tint)
def frame_(poly, y, w=.09, d=.10, m='gilt', tint=(1, 1, 1), b=.015): P = np.asarray(poly, float); return sweep(np.c_[P[:, 0], np.full(len(P), y), P[:, 1]], rect(w, d, b), m, up=(0, -1, 0), closed=True).tint(tint)
def slab(poly, y, m, tint=(1, 1, 1), t=.06): return prism(poly, t, .004, m).tint(tint).mv(0, y + t / 2, 0)
def carved(st, poly, y=0., ground='mirrorblue', gt=(1, 1, 1), border=.10, bm='gilt', bt=(1, 1, 1), beads=True, **k):
    """framed panel: ground, carved vines, frame"""
    o = [slab(poly, y, ground, gt), carve(st, poly, y, margin=border * .5 + .01, **k)]
    if border: o.append(frame_(poly, y - .02, border, .09, bm, bt))
    return join(o)
def cusped(segs):
    """right half of a cusped edge: list of point lists, each drawn as a smooth curve, sharp where two meet; returns the whole edge from left to right"""
    q = [catmull(np.array(s, float), 5) if len(s) > 2 else np.array(s, float) for s in segs]; r = np.concatenate([q[0]] + [x[1:] for x in q[1:]]); return np.r_[(r * [-1, 1])[::-1][:-1], r]
def khong(st, low, top, y=0., w=None, ch=.35, ground='mirrorblue', gt=(1, 1, 1), t=.10, seed=0, rmax=.26, rmin=.065, tint=(1, 1, 1), edge='gilt', trim=.05, back='paint', bkt=(.35, .08, .06)):
    """cusped hanging arch (khong khiu) between two columns: glass ground, vines, beaded lower edge. low: whole lower edge from left to right"""
    w = w or low[-1, 0]; up = A2((w, top - ch), (w - ch * 1.6, top), (-w + ch * 1.6, top), (-w, top - ch)); poly = np.r_[low, up]; k = np.linalg.norm(poly - np.roll(poly, 1, 0), axis=1) > 1e-3; poly = poly[k]; g = orientto(ngon(np.c_[poly[:, 0], np.full(len(poly), y), poly[:, 1]], ground), (0, -1, 0)).tint(gt); b = orientto(ngon(np.c_[poly[:, 0], np.full(len(poly), y + t), poly[:, 1]], back), (0, 1, 0)).tint(bkt); o = [g, b, carve(st, poly, y, rmax, rmin, trim * .7, seed=seed, tint=tint)]; P = np.c_[low[:, 0], np.full(len(low), y + t / 2 - .02), low[:, 1]]; o.append(sweep(P, rect(trim, t + .06, .010), edge, up=(0, -1, .001)).tint(tint)); U = np.c_[up[:, 0], np.full(4, y - .01), up[:, 1]]; o.append(sweep(U, rect(.05, .07, .01), edge, up=(0, -1, 0)).tint(tint))
    if not st.lod:
        L = np.r_[0, np.linalg.norm(np.diff(low, axis=0), axis=1).cumsum()]; n = int(L[-1] / .085); s = (np.arange(n) + .5) * L[-1] / n; X = np.stack([np.interp(s, L, low[:, i]) for i in (0, 1)], 1); E = np.stack([np.interp(s + .03, L, low[:, i]) - np.interp(s - .03, L, low[:, i]) for i in (0, 1)], 1); o.append(arr(tooth(.055, .075, .05, edge, 0).sc(1, 1, -1), rots('y', -np.degrees(np.arctan2(E[:, 1], E[:, 0]))), np.c_[X[:, 0], np.full(n, y - .01), X[:, 1]]).tint(tint))
    return join(o)
def crown(st, w, h, field=(.50, .05, .045), gold='gilt', gt=(1, 1, 1), tip=.55, lean=1.):
    """pointed pediment over a door or window: red field with gilded vines, concave gilt rakes that end in hooks, flames on the back; base at z=0, front at y=0"""
    n = 13; t = np.linspace(0, 1, n); hw = w / 2 * ((1 - t) * .72 + .28 * (1 - t) ** 2.2); z = h * t; poly = np.r_[np.c_[hw, z], np.c_[-hw, z][::-1][1:]]; o = [prism(poly, .10, .01, 'paint').tint(field)]; o.append(carve(st, poly, -.055, w * .12, w * .058, .06, gold, gt, seed=int(w * 10), relief=.05, fine=.3))
    for s in (1, -1):
        P = np.c_[s * hw, np.full(n, -.04), z]; o.append(sweep(P[::(1 if not st.lod else 3)], rect(.15, w * .055, .012), gold, up=(0, 1, .01)).tint(gt))
        if st.lod < 2:
            T = nz(np.gradient(np.c_[hw, z], axis=0)); L = h * .13
            for i in range(1, n - 1, 1 if not st.lod else 3): a = math.degrees(math.atan2(T[i, 1], T[i, 0])); o.append(tooth(L * 1.5, L * .95, .05, gold, .5 * s).rot('y', s * (90 - abs(180 - a) * 1.0) * .9).mv(s * (hw[i] + w * .02), -.03, z[i]).tint(gt))
            q = w * .5; o.append(horn(np.array([(s * q * .94, -.04, h * .02), (s * q * 1.14, -.04, -h * .01), (s * q * 1.27, -.04, h * .10), (s * q * 1.20, -.04, h * .24), (s * q * 1.30, -.04, h * .38)]), np.array([.052, .052, .044, .030, .004]) * w, gold, .5, 8, up=(0, 1, 0)).tint(gt))
    o.append(horn(np.array([(0, -.04, h * .93), (0, -.06, h * (1 + tip * .35)), (0, -.02, h * (1 + tip * .7)), (0, -.08, h * (1 + tip))]), np.array([.055, .038, .022, .003]) * w, gold, .7, 8).tint(gt)); return join(o)
def goldcolumn(st, h, r, m='diaper', cap='gilt', gt=(1, 1, 1), n=32, band=(.55, .05, .04), ch=None, k=None):
    """round column in gold lattice from z=0 to h: red band at the foot, lotus capital"""
    n = st.n(n, 8); ch = ch or r * 2.4; rp = k or max(4, round(2 * np.pi * r / .19)); s = lathe([(r * 1.02, .30), (r * 1.0, h * .5), (r * .95, h - ch)], n, m, cap=False); a = s.uv[..., 0].max(); s = s.uvm(rp * .2 / a, 1.); o = [s.tint(gt), lathe([(r * 1.10, 0), (r * 1.10, .10), (r * 1.05, .115), (r * 1.05, .16)], n, cap).tint(gt), lathe([(r * 1.04, .16), (r * 1.04, .27)], n, 'paint', cap=False).tint(band), lathe([(r * 1.04, .27), (r * 1.07, .28), (r * 1.07, .33), (r * 1.0, .345)], n, cap, cap=False).tint(gt)]
    z = h - ch; o.append(lathe([(r * .95, z - .02), (r * 1.05, z), (r * 1.05, z + ch * .06), (r * .96, z + ch * .09), (r * .98, z + ch * .45), (r * 1.22, z + ch * .80), (r * 1.32, z + ch * .88), (r * 1.32, z + ch)], n, cap).tint(gt))
    if st.lod < 2:
        k = 12
        for q, L, z0, tl in ((0, ch * .62, z + ch * .10, 8), (15, ch * .42, z + ch * .08, 11)): o.append(arr(leaf(L, 2 * np.pi * r / k * .95, .04, cap, 0, .75, 7).rot('x', tl).mv(0, -r * 1.0, z0), rots('z', np.arange(k) * 30. + q), np.zeros((k, 3))).tint(gt))
    return join(o)
def baluster(st, h, r=.075, m='limewash'): return lathe([(r, 0), (r, h * .06), (r * .55, h * .09), (r * .5, h * .16), (r * .95, h * .34), (r * 1.0, h * .42), (r * .62, h * .62), (r * .42, h * .74), (r * .60, h * .78), (r * .42, h * .82), (r * .75, h * .92), (r, h * .94), (r, h)], (10, 7, 6)[st.lod], m, cap=False)
def balustrade(st, a, b, h=.95, sp=.24, m='limewash', tint=(1, 1, 1)):
    """white rail with turned balusters from a to b (x, y, z of the floor)"""
    a, b = A2(*a), A2(*b); L = np.linalg.norm(b - a); n = max(1, int(L / sp)) if st.lod < 2 else 1; t = (np.arange(n) + .5) / n; ang = math.degrees(math.atan2(b[1] - a[1], b[0] - a[0])); p = [box(L, .22, .14, .02, m).mv(L / 2, 0, h - .07), box(L, .16, .06, .012, m).mv(L / 2, 0, h - .17), box(L, .20, .14, .02, m).mv(L / 2, 0, .07), arr(baluster(st, h - .34, .072, m).mv(0, 0, .14), None, np.c_[t * L, 0 * t, 0 * t])]; return join(p).rot('z', ang).mv(*a).tint(tint)
def pilaster(st, w, h, d=.14, m='limewash', tint=(1, 1, 1), cap=True):
    """white wall strip with a foot and a capital; stands at z=0, front at y=-d"""
    o = [box(w, d, h, .012, m, True).mv(0, -d / 2 + .01, 0), box(w + .10, d + .05, .24, .015, m, True).mv(0, -d / 2 + .01, 0)]
    if cap: o += [box(w + .06, d + .04, .06, .01, m).mv(0, -d / 2 + .01, h - .42), box(w + .10, d + .06, .10, .015, m).mv(0, -d / 2 + .01, h - .14), box(w + .18, d + .10, .09, .015, m).mv(0, -d / 2 + .01, h - .045)]
    return join(o).tint(tint)
def opening(st, w, h, fw=.12, gold='gilt', gt=(1, 1, 1), shut=(.30, .05, .04), side=.26, wt=(1, 1, 1), sill=True, cr=1.05, red=(.50, .05, .045), leafs=True, m='limewash', bars=False, hole=False):
    """window or door of a white hall: gilt inner frame, dark room, shutters folded back, white posts and cornice, pointed gilt crown. z=0 is the sill, front of the wall y=0"""
    o = [] if hole else [box(w + .02, .04, h, 0, 'teakdark').tint((.07, .06, .06)).mv(0, 0, h / 2)]; P = A2((-w / 2 - fw / 2, 0), (w / 2 + fw / 2, 0), (w / 2 + fw / 2, h + fw / 2), (-w / 2 - fw / 2, h + fw / 2)); o += [frame_(P, -.05, fw, .20, gold, gt), frame_(P * [1 - fw * .9 / w, 1] , -.03, fw * .5, .12, 'paint', shut)] if 0 else [frame_(P, -.06, fw, .20, gold, gt)]
    if leafs: o += [box(w * .30, .03, h - .04, .006, 'paint', grain=2).tint(shut).mv(s * w * .35, -.03, h / 2) for s in (-1, 1)] + [box(.03, .05, h - .04, .004, gold).tint(gt).mv(s * w * .19, -.03, h / 2) for s in (-1, 1)]
    if bars: o += [box(.045, .045, h, .006, 'paint').tint(shut).mv(x, .06, h / 2) for x in np.linspace(-w / 2, w / 2, 7)[1:-1]]
    if side:
        x = w / 2 + fw + side / 2 + .02
        for s in (-1, 1): o.append(loft([(side * .60, 0), (side * .60, .14), (side * .46, .18), (side * .40, .24), (side * .40, h - .34), (side * .48, h - .30), (side * .48, h - .24), (side * .40, h - .20), (side * .62, h - .04), (side * .62, h + .04)], 'square', b=.012, m=m, r=.008).sc(1, .8, 1).mv(s * x, -.06, 0))
        W = 2 * x + side * 1.5; o += [box(W, .34, .12, .02, m).mv(0, -.07, h + .12), box(W + .16, .42, .07, .015, m).mv(0, -.07, h + .215)]
        if sill: o += [box(W, .32, .12, .02, m).mv(0, -.08, -.06), box(W - .12, .24, .08, .015, m).mv(0, -.06, -.16)]
    else: W = w + 2 * fw + .5
    o = [join([x if x.m[0] != mid(m) else x.tint(wt) for x in o])]
    if cr: o.append(crown(st, W * .92, cr, red, gold, gt).mv(0, -.09, h + .25))
    return join(o)
def doorleaves(st, w, h, a=(62, 38), y=.24, tint=(1, 1, 1)):
    """two carved leaves (material doorleaf: vase of plenty with lotus vines, gold on red lacquer) that stand half open into a dark hall; opening of width w, hinges on its jambs at depth y; foot z=0. a: how far left and right leaf are open, degrees"""
    o = []; lw = w / 2 - .006
    for i, s in enumerate((-1, 1)):
        P = np.array([(0, 0), (lw, 0), (lw, h), (0, h)]); q = lambda y_, u0, fl: Part(np.c_[P[:, 0], np.full(4, y_), P[:, 1]], np.array([[0, 1, 2, 3]] if not fl else [[3, 2, 1, 0]]), np.array([[(u0 + (P[k, 0] / lw) * .996 + .002, P[k, 1] / h * 1.996 + .002) for k in ((0, 1, 2, 3) if not fl else (3, 2, 1, 0))]]), mid('doorleaf'))
        lf = box(lw, .050, h, .005 if not st.lod else 0, 'paint').tint((.26, .03, .028)).mv(lw / 2, 0, h / 2) + q(-.0265, i * 1., False) + q(.0265, 1. - i, True)
        if st.lod < 2: lf += lathe([(.030, 0), (.030, .008), (.016, .012), (.016, .022), (.024, .030), (.012, .040), (.001, .042)], 10, 'gilt', cap=False).rot('x', 90).mv(lw - .10, -.026, h * .43) + join([box(.085, .058, .05, .004, 'gilt').mv(.045, 0, z) for z in (h * .10, h * .5, h * .90)])
        lf = lf if s < 0 else lf.cp(v=lf.v * [-1, 1, 1]).flip(); o.append(lf.rot('z', a[i] * -s).mv(s * (w / 2 - .004), y, 0))
    return join(o).tint(tint)
def nagabracket(st, h=1.7, d=1.2, m='gilt', tint=(1, 1, 1)):
    """eave bracket (khan thuai) as a slim naga: curled tail on the wall below, body leaning out, crested head under the eave; wall at y=0, reaches to y=-d, top at z=0"""
    H = lambda P, r, f=.42, n=7: horn(np.array([(0, -a * d, -b * h) for a, b in P]), np.array(r) * h, m, f, n); o = [H([(.03, 1.0), (.16, .93), (.12, .80), (.05, .70), (.16, .58), (.30, .50), (.36, .38), (.50, .27), (.72, .20), (.88, .12), (.95, .0)], [.012, .030, .042, .050, .058, .060, .060, .058, .052, .040, .012])]
    if st.lod < 2: o += [H(P, r, .40, 4) for P, r in (([(.30, .52), (.38, .60), (.52, .60)], [.034, .028, .004]), ([(.48, .30), (.56, .40), (.72, .38)], [.034, .028, .004]), ([(.10, .72), (.24, .74), (.32, .68)], [.030, .024, .004]), ([(.36, .40), (.26, .30), (.30, .18)], [.036, .030, .004]), ([(.52, .28), (.44, .17), (.50, .05)], [.034, .028, .004]), ([(.72, .20), (.66, .10), (.74, .0)], [.030, .024, .004]), ([(.86, .14), (.98, .18), (1.06, .13)], [.030, .022, .004]))]
    return join(o).tint(tint)
def topline(C, x, low=False):
    """height of the roof surface over |x|: the highest slope that covers it"""
    x = abs(x)
    for j, cv in enumerate(C):
        if j == len(C) - 1 or x <= (C[j + 1][0, 0] + .05 if low else cv[-1, 0]): return float(np.interp(x, cv[:, 0], cv[:, 1]))
    return float(C[-1][-1, 1])
def underroof(C, xa, xb, zlow, gap=.2, n=40, low=False):
    """outline of a wall between x = xa and xb, from zlow up to the underside of the roof"""
    e = sorted(set(list(np.linspace(xa, xb, n)) + [s * c[-1, 0] + q for c in C for s in (1, -1) for q in (-.02, .02) if xa < s * c[-1, 0] + q < xb] + [s * (c[0, 0] + .05) + q for c in C[1:] for s in (1, -1) for q in (-.01, .01) if low and xa < s * (c[0, 0] + .05) + q < xb])); return np.r_[[(xa, zlow)], [(x, max(zlow + .01, topline(C, x, low) - gap)) for x in e], [(xb, zlow)]][::-1]
def bigstep(st, w, h, run, n, m='paver', tint=(1., .44, .32), y0=0.):
    """stair with a nosing, rising towards +y from y0"""
    g = np.random.default_rng(4); return join([box(w, run / n * (n - i) + .02, h / n - .035, .008, m).tint(np.array(tint) * (.86 + .1 * g.random())).mv(0, y0 + run / n * i + run / n * (n - i) / 2, h / n * i + (h / n - .035) / 2) + box(w, run / n * (n - i) + .05, .04, .012 * st.bev, m).tint(np.array(tint) * (1 + .12 * g.random())).mv(0, y0 + run / n * i + run / n * (n - i) / 2 - .015, h / n * (i + 1) - .02) for i in range(n)])
def plinth(st, x, ya, yb, h, m='limewash', tint=(1, 1, 1), lip=.12):
    """white base of a hall: foot, plain wall, projecting ledge"""
    y, L = (ya + yb) / 2, yb - ya; f = lambda e, z0, z1, b=.02: box(2 * x + 2 * e, L + 2 * e, z1 - z0, b, m).mv(0, y, (z0 + z1) / 2); return join([f(.0, 0, h - .16), f(lip * 1.1, 0, .30, .04), f(lip * .6, .28, .40, .03), f(lip * .5, h - .30, h - .19, .025), f(lip * 1.2, h - .20, h - .03, .03)]).tint(tint)
def mural_naga(st, path, r, head, body, belly, cream, crestm='goldlace', tail=True, horn_=1.25, vox=.017):
    """stair naga of the old Chiang Mai type: scaled body, upright neck, long curved horn over the brow, mane of flames, tail flame at the top of the stair"""
    m, bt = body; o = [K.naga(st, path, r, m, head, vox=vox, tint=bt, belly=belly, crestm=crestm, scale=.62 * r, taper=[.55, .85, 1.0, 1.12, 1.08, .92])]; h0 = np.array(path[-1], float); k = head
    o.append(horn(np.array([(0, -.12, .10), (0, -.20, .32), (0, -.12, .56), (0, .02, .80), (0, .03, 1.02), (0, -.05, horn_)]) * k, np.array([.085, .10, .085, .06, .036, .004]) * k, crestm, .5, 10).mv(0, -.17 * k, .42 * k).mv(h0).tint(cream))
    if not st.lod:
        for s in (-1, 1):
            for a, b, c, w in (((.10, .10, .30), (.17, .22, .52), (.16, .26, .86), .075), ((.11, .14, .16), (.20, .32, .30), (.21, .42, .58), .065), ((.11, .16, .0), (.21, .36, .06), (.23, .50, .26), .06)): o.append(horn(np.array([(s * a[0], a[1], a[2]), (s * b[0], b[1], b[2]), (s * c[0], c[1], c[2])]) * k, np.array([w, w * .8, .005]) * k, crestm, .40, 8, up=(.3, -1, 0)).mv(0, -.17 * k, .42 * k).mv(h0).tint(cream))
    if tail:
        t0, t1 = np.array(path[0], float), np.array(path[1], float); d = nz(t0 - t1)
        for a, L in ((0, 1.), (.35, .72), (-.35, .62)): e = d * math.cos(a) + np.array([0, 0, 1.]) * (math.sin(a) + .55); o.append(horn(np.array([t0 - d * .1, t0 + e * L * r * 1.6, t0 + e * L * r * 2.6 + [0, 0, r * .8], t0 + e * L * r * 3.0 + [0, 0, r * 2.2]]), np.array([.55, .60, .36, .03]) * r, crestm, .4, 8).tint(cream))
    return join(o)
B_ST = ['N']
def whiten(p, c, m='limewash'):
    """multiplies the tint of one material; the halls of today get the clean whitewash"""
    if m == 'limewash' and B_ST[0] == 'N': p = p.cp(m=np.where(p.m == mid(m), mid('whitelime'), p.m)); m = 'whitelime'
    k = np.isin(np.arange(len(p.v)), p.f[p.m == mid(m)].ravel()); return p.cp(c=np.where(k[:, None], p.c * np.asarray(c), p.c))
def both(q): q = join(q); return q + q.sc(-1, 1, 1)
# ================================================================== 1. Wat Phra Singh, Viharn Luang
"""Read from Commons photos "Chiang Mai - Wat Phra Singh - 0001 / 0004", "Thai-roof", "Naga in Wat Phra Singh", "Chmwphrasingh0506c". Camera of 0004 solved from the
right angles of the building (error about 10 px in 3840), scale from the rail (1 m) and the steps.
- roof 53 m long, 21 m wide at the eaves, front ridge 16.1 m, main ridge 17.7 m above the ground; walls only 6.5 m: roof is two thirds of the height
- THREE slopes a side: 54 degrees, then 38, then 37, almost straight, deep red boards between them; three sections at the front (steps of 0.8 m at 5.7 and 11.1 m), two at the back
- bargeboards 0.6 m, pale gold cast rings with a lobed lower edge and small flames, every slope ends in a naga 1.6 m tall with a red mouth: nine a side at the front half
- chofa 2.6 m, thin S-curve with a beak, leaning forward; gold spire on the middle of the ridge; ridge capped in grey-white cement
- small flat tiles, orange-brown: #92542d, #8b4a1f in the sun; boards #6e1a1c; pale gold #dfc898 to #ddb349; walls warm white #ebe1cb
- gable 1.6 m behind the boards, soffit of the overhang red with gold lozenges, brown purlins
- pediment all gilded vines on blue glass with a demon carrying a kneeling deva; under it a carved red frieze and a hanging arch with one long and two short points
- two tall columns (0.74 m) and two short ones, gold lozenge lattice with flowers on blue glass, white foot on a white block
- side bays: square panel in a sea-green glass frame, small panels round it, red posts; cusped arch below
- porch 7.7 m deep with a white balustrade; three doors; body with 7 bays of 5.9 m, white strips, windows 0.95 x 2.3 m with red and gold pointed crowns, gold naga brackets
- red tiled stair between two gold nagas on white cheeks, heads about 3.3 m tall"""
def demon(st, m='gilt', tint=(1, 1, 1), H=1.9):
    """pediment figure: a squatting demon lifts a small kneeling deva; relief, wall at y=0"""
    if st.lod: return Part()
    M = lambda *q: D.mirx(D.U(list(q), .02))
    B = [(D.ell((0, -.06, .52), (.15, .10, .17)), .05), (D.ell((0, -.07, .30), (.13, .10, .12)), .05), (D.ell((0, -.11, .80), (.115, .10, .115)), .04), (D.ell((0, -.20, .775), (.035, .03, .03)), .02), (D.chain([(0, -.08, .90), (0, -.07, .98)], [.10, .05]), .03), (D.ell((0, -.05, 1.18), (.085, .07, .11)), .04), (D.ell((0, -.06, 1.06), (.12, .08, .05)), .04), (D.ell((0, -.08, 1.36), (.062, .06, .07)), .02), (D.chain([(0, -.07, 1.43), (0, -.06, 1.52), (0, -.05, 1.66)], [.055, .035, .006]), .02)]
    X = M((D.chain([(.12, -.06, .62), (.27, -.08, .56), (.24, -.10, .80), (.14, -.09, .98)], [.055, .048, .040, .035]), .03), (D.chain([(.08, -.08, .26), (.25, -.12, .30), (.20, -.10, .10), (.27, -.12, .03)], [.075, .065, .05, .03]), .03), (D.chain([(.07, -.05, 1.24), (.17, -.07, 1.28), (.13, -.08, 1.46), (.045, -.08, 1.60)], [.035, .028, .024, .018]), .02), (D.ell((.045, -.19, .83), (.024, .02, .022)), .01), (D.chain([(.05, -.18, .745), (.0, -.20, .73)], [.018, .018]), .01), (D.ell((.115, -.09, .82), (.02, .03, .06)), .015))
    u = D.U(B, .03); g = lambda p: np.maximum(D.smin(u(p), X(p), .02), p[:, 1] - .02); return D.mesh(g, (-.36, -.26, -.02), (.36, .06, 1.70), .017, m, .4).tint(tint).sc(H / 1.68)
def lantern(st, h=.75, lit=False):
    """hanging gilt lantern, top at z=0"""
    r = h * .20; o = [cyl(.008, .008, h * .45, 6, 0, 'steel').mv(0, 0, -h * .45), lathe([(r * .1, -h * .55), (r * 1.3, -h * .55), (r * 1.25, -h * .52), (r * .5, -h * .42), (r * .2, -h * .40)], 8, 'gilt'), lathe([(r * .1, -h * 1.10), (r * .5, -h * 1.0), (r * 1.0, -h * .94), (r * .8, -h * .92), (r * .2, -h * .915)], 8, 'gilt'), lathe([(r * .90, -h * .92), (r * 1.06, -h * .55)], 8, 'glow' if lit else 'paper', cap=False)]
    if not st.lod: o += [beam((math.cos(a) * r * 1.10, math.sin(a) * r * 1.10, -h * .55), (math.cos(a) * r * .92, math.sin(a) * r * .92, -h * .93), .02, .02, .003, 'gilt') for a in np.radians(np.arange(8) * 45 + 22.5)]
    return join(o)
def notched(P, z0, D):
    """outline of a wall (its low edge at z0 runs from one end to the other) with door holes cut into the low edge: D = (x, width, height)"""
    P = np.asarray(P, float); d = 1 if P[-1, 0] < P[0, 0] else -1        # the closing edge runs from the last point to the first
    q = [(x + s * d * w / 2, z) for x, w, h in sorted(D, key=lambda t: d * t[0]) for s, z in ((-1, z0), (-1, z0 + h), (1, z0 + h), (1, z0))]; return np.r_[P, np.array(q)]
def hallroom(st, C, z0, ya, yb, xi, xc=3.75):
    """what one sees through the half-open door: a floor of dark red tiles, two rows of red pillars with gilded stencils, far back a red and gold screen with a tiered parasol and vases of flowers. No image"""
    red = np.array(st.pick((1., .62, .58), (.55, .42, .40), 1)); ys = np.arange(ya + 3.1, min(yb, ya + 26), 5.95); o = [box(xi * 2, yb - ya, .02, 0, 'umongtile').tint(st.pick((.62, .50, .44), (.35, .32, .30), 1)).mv(0, (ya + yb) / 2, z0 + .012)]; n = st.n(16, 6)
    for x in (-xc, xc):
        for y in ys: h = topline(C, xc) - .35 - z0; o += [lathe([(.34, 0), (.34, .10), (.30, .14), (.30, .22)], n, 'gilt', cap=False).mv(x, y, z0 + .02), lathe([(.27, .20), (.27, h)], n, 'lacquer', cap=False).tint(red).mv(x, y, z0), lathe([(.275, h - 1.1), (.29, h - 1.0), (.29, h - .92), (.275, h - .84), (.275, h - .3), (.40, h - .06), (.40, h)], n, 'gilt', cap=False).mv(x, y, z0)]
    y = min(ya + 22., yb - 1.); w = xc * 2 - .7; o.append(box(w, .10, 6.4, .01, 'laithong').tint(red * .55).mv(0, y, z0 + 3.2)); o += [box(w * k, d, .55, .015, 'gilt').mv(0, y - .3 - d / 2, z0 + .275 + .55 * i) for i, (k, d) in enumerate(((.62, 1.5), (.48, 1.05), (.34, .6)))]
    if st.lod < 2: yl = min(ya + 9.4, y - 4.); zl = z0 + 2.75; zt_ = topline(C, 0) - .10; bl = lathe([(.001, -.045), (.030, -.012), (.028, .022), (.001, .045)], 6, 'glow' if st.k == 'N' else 'steel', cap=False); o += [cyl(.012, .012, zt_ - zl, 5, 0, 'steel', base=True).mv(0, yl, zl)] + [cyl(r_, r_, .05, 14, .006, 'gilt', base=True).mv(0, yl, zl + z_ - .055) for r_, z_ in ((.42, .0), (.30, .34), (.17, .66))] + [bl.mv(math.cos(i * 2 * math.pi / k_) * r_, yl + math.sin(i * 2 * math.pi / k_) * r_, zl + z_ - .095) for r_, z_, k_ in ((.40, .0, 14), (.28, .34, 10), (.15, .66, 6)) for i in range(k_)]
    if st.lod < 2: o += [K.chattra(st, .62, 5, 'gilt').mv(0, y - .62, z0 + 1.65)] + [lathe([(.10, 0), (.16, .10), (.19, .26), (.10, .40), (.15, .46)], 12, 'ceramic', cap=False).tint((.75, .80, .92)).mv(x, y - 1.05, z0 + .55) + join([K.leaf(.34, .16, .03, 'gilt', .3 * k, .6, 5).rot('x', 12).rot('z', k * 62).mv(x, y - 1.05, z0 + .98) for k in range(-3, 4)]) for x in (-1.5, 1.5)]
    return o
@asset('WatPhraSingh_ViharnLuang', 'Old City', 'วิหารหลวง วัดพระสิงห์')
def singhluang(st):
    H_ = st.k == 'H'; GT = st.pick((1.02, 1.04, .95), (1, 1, 1), (1, 1, 1)); B0 = st.pick((1.45, 1.62, 1.90), (1, 1, .85), (1, 1, 1)); B1 = st.pick((1.45, 1.46, 1.25), (1, 1, .9), (1, 1, 1)); BT = [B0, B1, B1, B1]; MB = (1, 1, 1); RD = st.pick((.40, .045, .04), (.3, .08, .07), (.6, .07, .055)); wood = st.pick((.40, .045, .05), (.30, .10, .09), (.5, .06, .06)); bh = 1.4
    tiers = [(0, 16.05, 3.78, 10.98, .16), (3.30, 10.72, 6.68, 8.10, .10), (6.12, 7.85, 10.10, 4.85, .10)]; secs = [(0, 5.74, 0, 1, 0), (5.74, 11.1, .80, 1, 0), (11.1, 46.9, 1.62, 1, 1), (46.9, 53.2, .80, 0, 1)]
    rf, C = stepped(st, tiers, secs, st.pick((1.04, .98, .92), (1.05, .95, .80), (1, 1, 1)), BT, wood=wood, hh=1.72, bw=.40, size=(.221, .193, 0), cho=2.62, gt=GT, open_=(0, 1), xwall=7.86, seed=2, sag=st.sag); C0, C1, C2, C3 = C; o = [rf]; y = 1.62
    for cv in C0:                                                              # ---- gable: purlins under the overhang
        L = np.r_[0, np.linalg.norm(np.diff(cv, axis=0), axis=1).cumsum()]; n = max(3, round(L[-1] / 1.15)); T = nz(cv[-1] - cv[0]); a = math.degrees(math.atan2(T[1], T[0]))
        for s in (np.arange(n) + .75) * L[-1] / n: x, z = np.interp(s, L, cv[:, 0]), np.interp(s, L, cv[:, 1]); o.append(both([box(.17, y - .06, .20, .015, 'lacquer', grain=1).rot('y', -a).mv(x + T[1] * .24, .06 + (y - .06) / 2, z - T[0] * .24)]))
    for C_, ya, yb in ((C0, y + .1, 5.80), (C1, 5.70, 9.35)):                    # porch ceiling: dark red beams along the hall, slanting rafters under the boards
        for cv in C_:
            T = nz(cv[-1] - cv[0]); a = math.degrees(math.atan2(T[1], T[0])); L_ = np.linalg.norm(cv[-1] - cv[0]); n = max(2, round(L_ / 1.15)); w_ = np.array(wood) * .8; q = []
            for t in (np.arange(n) + .6) / n: e = cv[int(t * (len(cv) - 1))]; q.append(box(.16, yb - ya, .18, .01, 'paint', grain=1).tint(w_).rot('y', -a).mv(e[0] + T[1] * .23, (ya + yb) / 2, e[1] - T[0] * .23))
            for yy in np.arange(ya + .5, yb, 1.2): e = (cv[0] + cv[-1]) / 2 + np.array([T[1], -T[0]]) * (.36 + .03 * L_ / 5); q.append(box(L_ * .98, .13, .15, .01, 'paint', grain=0).tint(w_ * .9).rot('y', -a).mv(e[0], yy, e[1]))
            o.append(both(q))
    red, zb = RD, 11.42; ped = underroof(C0, -3.05, 3.05, zb, .42); ped = ped[np.linalg.norm(ped - np.roll(ped, 1, 0), axis=1) > 1e-3]
    o.append(prism(underroof(C0, -3.4, 3.4, 10.30, .16), .10, .005, 'paint').tint(RD).mv(0, y + .07, 0)); o.append(both([prism(underroof(C0, 3.10, 8.75, 5.66, .16), .10, .005, 'paint').tint(RD).mv(0, y + .07, 0)])); o.append(carved(st, ped, y, gt=MB, border=.16, rmax=.34, rmin=.06, relief=.22, seed=3, tint=GT, bt=GT, holes=((0, 11.95, .42), (0, 12.6, .40), (0, 13.2, .34)))); o.append(demon(st, 'gilt', GT, 2.0).mv(0, y - .02, zb + .10))
    o += [box(6.2, .34, .13, .02, 'gilt').tint(GT).mv(0, y - .08, zb - .02), box(6.0, .28, .08, .015, 'gilt').tint(GT).mv(0, y - .06, zb - .13), box(5.9, .22, .62, .01, 'paint').tint(red).mv(0, y + .02, zb - .48), box(5.9, .28, .08, .015, 'gilt').tint(GT).mv(0, y - .04, zb - .82)]; fr = A2((2.55, zb - .76), (2.55, zb - .20), (-2.55, zb - .20), (-2.55, zb - .76)); o.append(carve(st, fr, y - .09, .24, .06, .02, 'gilt', GT, 5, relief=.07))
    if not st.lod: o.append(arr(tooth(.10, .13, .05, 'gilt', 0), None, np.c_[np.linspace(-3, 3, 40), np.full(40, y - .2), np.full(40, zb + .04)]).tint(GT))
    low = cusped([[(0, 8.72), (.10, 9.15), (.20, 9.50), (.24, 9.66)], [(.24, 9.66), (.36, 9.96), (.52, 9.98), (.62, 9.74)], [(.62, 9.74), (.74, 9.42), (.80, 9.26)], [(.80, 9.26), (.90, 9.62), (1.0, 9.80)], [(1.0, 9.80), (1.20, 10.02), (1.44, 9.86), (1.56, 9.62)], [(1.56, 9.62), (1.70, 9.66), (1.86, 9.28), (1.90, 8.98)], [(1.90, 8.98), (2.04, 8.86), (2.14, 8.30), (2.16, 7.90)], [(2.16, 7.90), (2.28, 7.60), (2.36, 6.90), (2.42, 6.05)], [(2.42, 6.05), (2.54, 6.10)]]); o.append(khong(st, low, zb - .86, y - .05, ch=.62, seed=7, tint=GT, rmax=.27, gt=MB))
    zb2 = 5.92; q = []; post = lambda x, z0, z1, w=.24: box(w, .16, z1 - z0, .015, 'lacquer').mv(x, y - .03, (z0 + z1) / 2); q += [post(3.42, zb2, topline(C0, 3.6) - .35), post(6.08, zb2, topline(C0, 6.2) - .3)]          # ---- side bays
    q.append(carved(st, underroof(C0, 3.60, 5.90, 8.72, .36, 14), y, gt=MB, border=.09, rmax=.32, rmin=.07, seed=11, sym=False, tint=GT, bt=GT)); q.append(box(2.5, .15, .22, .015, 'lacquer').mv(4.75, y - .03, 8.54))
    P2 = A2((5.92, zb2 + .02), (5.92, 8.40), (3.58, 8.40), (3.58, zb2 + .02)); c = P2.mean(0); q += [slab(P2, y - .01, 'mirrorblue', (1.5, 2.1, 1.6)), frame_((P2 - c) * .97 + c, y - .03, .06, .07, 'gilt', GT), frame_((P2 - c) * A2(.78, .80) + c, y - .04, .07, .08, 'gilt', GT), slab((P2 - c) * A2(.76, .78) + c, y - .03, 'mirrorblue', (1, 1, 1)), carve(st, (P2 - c) * A2(.75, .77) + c, y - .05, .30, .05, .015, 'gilt', GT, 13, cx=4.75, relief=.16)]
    q.append(carved(st, underroof(C0, 6.24, 8.75, zb2 + .02, .34, 16), y, gt=MB, border=.09, rmax=.32, rmin=.07, seed=17, sym=False, tint=GT, bt=GT))
    x0, x1 = 3.2, 8.9; xm, w = (x0 + x1) / 2, x1 - x0; q += [box(w, .34, .12, .02, 'gilt').tint(GT).mv(xm, y - .08, zb2 - .06), box(w, .26, .07, .015, 'gilt').tint(GT).mv(xm, y - .06, zb2 - .16), box(w, .20, .48, .01, 'paint').tint(red).mv(xm, y + .02, zb2 - .42)]; F2 = A2((x1 - .3, zb2 - .64), (x1 - .3, zb2 - .22), (x0 + .15, zb2 - .22), (x0 + .15, zb2 - .64)); q.append(carve(st, F2, y - .08, .20, .05, .015, 'gilt', GT, 19, cx=xm, relief=.07))
    if not st.lod: q.append(arr(tooth(.09, .12, .05, 'gilt', 0), None, np.c_[np.linspace(x0 + .1, x1 - .1, 40), np.full(40, y - .2), np.full(40, zb2)]).tint(GT))
    lo = cusped([[(0, 4.06), (.09, 4.28), (.20, 4.40)], [(.20, 4.40), (.55, 4.56), (.86, 4.50), (1.02, 4.32)], [(1.02, 4.32), (1.34, 4.38), (1.60, 4.16), (1.66, 3.98)], [(1.66, 3.98), (1.94, 3.94), (2.10, 3.68), (2.12, 3.50)], [(2.12, 3.50), (2.28, 3.40), (2.36, 3.16), (2.38, 2.98)], [(2.38, 2.98), (2.46, 3.0)]]); q.append(khong(st, lo, zb2 - .66, y - .04, ch=.5, seed=23, tint=GT, rmax=.22, gt=MB).mv(5.82, 0, 0))
    q += [goldcolumn(st, 10.62 - 2.80, .37, gt=GT, ch=.85).mv(2.90, y, 2.80), goldcolumn(st, 5.12 - 2.80, .35, gt=GT, ch=.55).mv(8.60, y, 2.80)]
    for x in (2.90, 8.60): q += [box(.98, .98, 1.05, .03, 'limewash', True).mv(x, y, bh), box(1.06, 1.06, .10, .02, 'limewash').mv(x, y, bh + .98), lathe([(.50, 0), (.50, .06), (.42, .12), (.42, .20), (.48, .27), (.48, .35)], st.n(32, 8), 'limewash').mv(x, y, bh + 1.05)]
    q += [balustrade(st, (3.42, y, bh), (8.08, y, bh), 1.0), balustrade(st, (8.72, y + .55, bh), (8.72, 8.9, bh), 1.0), box(.42, .42, 1.1, .02, 'limewash', True).mv(8.72, 9.0, bh), nagabracket(st, 1.7, .95, tint=GT).rot('z', 90).mv(8.90, y + .05, topline(C0, 9.75) - .34)]; o.append(both(q)); o += [lantern(st, 1.0, H_ and s > 0).mv(5.82 * s, y, 4.12) for s in (1, -1)]
    yw, xw, wt = 9.30, 7.86, .36; hh = lambda x, C_=C1: topline(C_, x) - .2 - bh          # ---- front wall with three doors
    o += [prism(notched(underroof(C1, -8.98, 8.98, bh, .18, low=True), bh, ((0, 1.75, 3.40), (-5.35, 1.25, 2.80), (5.35, 1.25, 2.80))), .30, .006, 'limewash').mv(0, yw + .15, 0), opening(st, 1.75, 3.35, .16, cr=2.5, side=.42, sill=False, leafs=False, hole=True).mv(0, yw - .02, bh + .05), doorleaves(st, 1.75, 3.34, (52, 26) if not H_ else (68, 9), .27, st.pick((1, 1, 1), (.8, .8, .8), 1)).mv(0, yw, bh + .06)] + [opening(st, 1.25, 2.75, .13, cr=1.25, side=.32, sill=False, leafs=False, hole=True).mv(x, yw - .02, bh + .05) for x in (-5.35, 5.35)] + [doorleaves(st, 1.25, 2.74, a_, .27, st.pick((1, 1, 1), (.8, .8, .8), 1)).mv(x, yw, bh + .06) for x, a_ in ((-5.35, (24, 47)), (5.35, (40, 18)))] + [box(w_, .34, .055, .006, 'teakdark').tint((.62, .30, .24)).mv(x, yw + .15, bh + .028) for x, w_ in ((0, 1.74), (-5.35, 1.24), (5.35, 1.24))] + hallroom(st, C2, bh, yw + .3, 47., xw - wt) + [pilaster(st, .55, hh(x) - .25, .16).mv(x, yw, bh) for x in (-7.5, -3.3, 3.3, 7.5)] + [pilaster(st, .30, hh(x) - .10, .16).mv(x, yw, bh) for x in (-8.80, 8.80)]
    zt = lambda C_: topline(C_, xw) - .16; ys = [12.35 + 5.95 * i for i in range(7)]; yr = 52.0; zs = 2.52          # ---- long walls: seven bays
    q = [box(wt, b - a, zt(C_) - bh, .01, 'limewash').mv(xw - wt / 2, (a + b) / 2, (zt(C_) + bh) / 2) for a, b, C_ in ((yw, 11.3, C1), (11.2, 46.7, C2), (46.6, yr, C3))]
    for i, yy in enumerate(ys): dr = i == 3; q.append(opening(st, 1.05 if dr else .98, 3.1 if dr else 2.30, .12, cr=1.25, side=.24, sill=not dr).rot('z', 90).mv(xw + .02, yy, bh + .08 if dr else zs))
    for yy in [yw + .25] + [v + 2.97 for v in ys[:-1]] + [yr - .25]: h = zt(C1 if yy < 11.1 else C3 if yy > 46.8 else C2); q += [pilaster(st, .55, h - bh - .5, .14).rot('z', 90).mv(xw, yy, bh), nagabracket(st, 1.75, 1.25, tint=GT).rot('z', 90).mv(xw + .13, yy, topline(C1 if yy < 11.1 else C3 if yy > 46.8 else C2, xw + 1.32) - .30)]
    q += [box(2.0, 1.5, bh, .02, 'limewash', True).mv(xw + .85, ys[3], 0), bigstep(st, 1.15, bh, 2.6, 9).rot('z', 180).mv(xw + 1.15, ys[3] + .75 + 2.6, 0)] + [prism([(0, 0), (2.7, 0), (2.7, .5), (0, bh + .85)], .14, .02, 'limewash').rot('z', 90).mv(x, ys[3] + .75, 0) for x in (xw + .50, xw + 1.80)]; o.append(both(q))
    o += [prism(underroof(C3, -xw, xw, bh, .18, low=True), .30, .01, 'limewash').mv(0, yr - .15, 0), carved(st, underroof(C3, -3.6, 3.6, 10.2, .4), 0, 'paint', wood, border=.14, rmax=.5, rmin=.12, seed=31, tint=GT, bt=GT).rot('z', 180).mv(0, yr + .02, 0)] + [pilaster(st, .55, hh(x, C3) - .3, .14).rot('z', 180).mv(x, yr, bh) for x in (-7.5, -2.6, 2.6, 7.5)] + [opening(st, 1.3, 3.0, .13, cr=1.3, side=.3, sill=False).rot('z', 180).mv(0, yr + .02, bh + .05)]
    o += [plinth(st, 8.05, yw - .6, yr + .15, bh), plinth(st, 9.25, .85, yw + .1, bh), box(18.3, 8.3, .04, .008, 'paver').tint((1.0, .50, .38)).mv(0, 5.05, bh + .005), bigstep(st, 4.7, bh, 3.3, 9, y0=.85 - 3.3)]
    x = 2.68; P = [(x, 1.25, 2.72), (x, .75, 2.60), (x, .1, 2.18), (x, -.55, 1.72), (x, -1.20, 1.42), (x, -1.85, 1.24), (x, -2.45, 1.05), (x, -2.95, 1.05), (x, -3.22, 1.38), (x, -3.16, 1.85), (x, -3.02, 2.22), (x, -3.10, 2.50)]; ng = K.naga(st, P, .235, 'gilt', 1.12, vox=.0215, belly=(1, 1, 1), crestm='goldlace', scale=.085, taper=[.75, 1.0, 1.05, 1.18, 1.10, 1.0])          # ---- stair nagas: cream scales with green glass on the neck, brown ones on the body
    k = np.isin(np.arange(len(ng.v)), ng.f[ng.m == mid('gilt')].ravel()); f = np.clip((ng.c.mean(1) - .62) / .38, 0, 1)[:, None]; v = ng.v; hd = v[:, 2:3] > 2.52; nk = sstep(-1.9, -2.5, v[:, 1:2]); g = np.random.default_rng(8).random((len(v), 1)); cr = np.array(st.pick((1.08, 1.08, 1.0), (.75, .72, .6), (1, 1, 1))); gl = np.array(st.pick((.95, .86, .66), (.5, .48, .36), (1, .9, .6))); br = np.array(st.pick((1.0, .88, .68), (.55, .46, .34), (1, .8, .5)))
    neck = np.where((f > .80) & (v[:, 2:3] < 2.35), gl * (.9 + .3 * g), cr * (.40 + .60 * f)); col = np.where(hd, cr * (.86 + .14 * g), neck * nk + br * (.34 + .80 * f) * (1 - nk)); ng = ng.cp(c=np.where(k[:, None], col, ng.c * B0)); hx = np.array(P[-1]); q = [ng, horn(np.array([(0, -.30, .50), (0, -.26, .78), (0, -.12, 1.04), (0, -.02, 1.28), (0, -.06, 1.50), (0, -.16, 1.68)]), np.array([.11, .115, .10, .075, .045, .006]), 'goldlace', .55, 12).mv(hx).tint(B0)]
    if st.lod < 2: q += [tooth(L_, L_ * .55, .07, 'goldlace', -.45).rot('z', 90).mv(x, y_, z_).tint(B0) for y_, z_, L_ in ((1.30, 2.86, 1.15), (1.05, 2.86, .85), (.82, 2.76, .62), (.60, 2.62, .45))] + [horn(np.array([(0, -.22, .06), (0, -.34, -.20), (0, -.30, -.46), (0, -.36, -.62)]), np.array([.05, .055, .04, .004]), 'goldlace', .5, 8).mv(hx).tint(B0)]
    top = np.array([(1.1, 2.50), (.75, 2.38), (.1, 1.96), (-.55, 1.50), (-1.20, 1.20), (-1.85, 1.02), (-2.45, .84), (-2.95, .80)]); cv = catmull(np.c_[np.zeros(8), top], 5)[:, 1:]; q += [prism(np.r_[[(-3.05, 0), (1.1, 0)], cv], .40, .02, 'limewash').rot('z', 90).mv(x, 0, 0), sweep(np.c_[np.full(len(cv), x), cv[:, 0], cv[:, 1] - .02], rect(.50, .13, .02), 'citytile', up=(0, 0, 1)).tint(st.pick((.42, .62, .86), (.5, .6, .62), (.5, .8, 1))), box(.86, .92, .34, .04, 'limewash').mv(x, -3.02, .17), box(.68, .74, .56, .03, 'limewash').mv(x, -3.02, .56)]; o.append(both(q))
    ry = 28.9; hr = C2[0][0, 1]; o += [K.base(st, .42, 1.5, .34, 'limewash', .10).mv(0, ry, hr + .10), K.base(st, .30, .30, .55, 'gilt', .12).mv(0, ry, hr + .42), K.chattra(st, .34, 7, 'gilt').mv(0, ry, hr + .95), cyl(.03, .008, 1.0, 8, 0, 'gilt').mv(0, ry, hr + 2.5)]
    B_ST[0] = st.k; return whiten(join(o), st.pick((1., .98, .94), (.95, .95, .9), (1, .97, .92))).mv(0, -25., 0)
# ================================================================== 2. Wat Phra Singh, Viharn Lai Kham
"""Read from Commons photos "Wat Phra Sing, Chiang Mai (III)", "Wiharn Lai Kham", "Chiang Mai - Wat Phra Singh - 0006" and the gable close-up. The first and the third solved together
(errors 1 to 30 px in 3840); scale from a sitting visitor, a walking man and the horizon of the path.
- a SMALL hall: 7.9 m wide at the eaves, ridge 8.9 m, body 6.3 m; three sections, each 0.65 and 0.35 m higher than the one before it, and a low piece at the back
- two slopes a side: 60 degrees at the top, easing to 45 at the lower edge; then 38. Outline hollow like a tent
- bargeboard a smooth round gilt moulding with clasps, on its back a row of gold and dark red teeth; no lace. Foot sweeps up into a flame-shaped naga without a face, 1.4 m tall
- finial 1.4 m: fat bulb, small beak, thin blade bent forward
- purlins stand out of the gable with gilt ends; a carved post block at the knee of the roof
- gable: teak frame, one panel over two over three, each panel stepped down to a gilt flower; every post and rail stencilled in gold on dark red (this is the lai kham)
- below it a round moulding, a carved frieze and a hanging arch with two bows and one point; the side bays have the same in small
- square posts, 0.4 and 0.3 m, stencilled; low wooden rail with gilt spindles on a white parapet; white base in deep steps, dark stone foot
- tiles small, bleached: #be955d and #a78356 next to #6b4a35; boards #4a1216; white #ebe1cb; wide grey cement ridge
- two old stucco nagas at the red stair, blade-shaped crest, stained black; a seated lion on a block at each side"""
def roundbarge(st, cv, w=.19, m='gilt', tint=(1, 1, 1), red=(.42, .07, .06), clasp=.95, tooth_=.105, trim=.0, seed=0, old=0.):
    """bargeboard of the old type: round gilt moulding, a comb of gold and red teeth on its back, a clasp every metre"""
    cv = np.asarray(cv, float); L = np.r_[0, np.linalg.norm(np.diff(cv, axis=0), axis=1).cumsum()]; S = L[-1] - trim; n = (22, 12, 6)[st.lod]; s = np.linspace(0, S, n); at = lambda q: np.stack([np.interp(q, L, cv[:, i]) for i in (0, 1)], 1); P = at(s); T = nz(np.gradient(P, axis=0)); N = np.stack([-T[:, 1], T[:, 0]], 1); a = np.linspace(-np.pi / 2, np.pi / 2, (9, 6, 4)[st.lod]); pr = np.r_[np.c_[np.sin(a) * .5, -.035 - np.cos(a) * .075], [(.5, .05), (-.5, .05)]]; k = len(pr); c = P - N * w * .42
    V = np.stack([np.c_[c[:, 0] + N[:, 0] * w * q, np.full(n, y), c[:, 1] + N[:, 1] * w * q] for q, y in np.r_[pr, pr[:1]]], 1); g = np.random.default_rng(seed); o = [orientto(grid(V[:, :k - 1], m), (0, -1, 0)).tint(tint), orientto(grid(V[:, k - 2:k], m), (0, 1, 0)).tint(tint)]
    if old: o[0] = o[0].cp(c=o[0].c * np.where(vnoise(o[0].v, 1.4, seed, 3)[:, None] > 1.0 - old * 1.6, .16, 1.))
    if st.lod < 2:
        nt = max(2, int(S / tooth_)); q = (np.arange(nt) + .5) * S / nt; X, E = at(q), nz(at(q + .05) - at(q - .05)); M = np.stack([-E[:, 1], E[:, 0]], 1); R = rots('y', -np.degrees(np.arctan2(E[:, 1], E[:, 0]))); kp = np.ones(nt, bool); kp[g.random(nt) < st.pick(0, .12, 0)] = 0; b = np.c_[X[:, 0] + M[:, 0] * w * .22, np.full(nt, .0), X[:, 1] + M[:, 1] * w * .22]
        for i, (mm, tt) in enumerate((('gilt', tint), ('paint', red))): z = kp & (np.arange(nt) % 2 == i); o.append(arr(box(S / nt * .98, .13, .10 - .012 * i, .008, mm), R[z], b[z]).tint(tt))
    if not st.lod:
        nc = max(1, round(S / clasp)); q = (np.arange(nc) + .6) * S / nc; X, E = at(q), nz(at(q + .05) - at(q - .05)); M = np.stack([-E[:, 1], E[:, 0]], 1); R = rots('y', -np.degrees(np.arctan2(E[:, 1], E[:, 0]))); cl = join([horn(np.array([(-.05, -.115, -w * .5), (.0, -.13, -w * .1), (.05, -.13, w * .25), (.0, -.12, w * .52)]), np.array([.012, .030, .024, .004]), m, .6, 6), horn(np.array([(.03, -.115, -w * .5), (.07, -.13, -w * .1), (.10, -.12, w * .35)]), np.array([.010, .022, .003]), m, .6, 6)]); o.append(arr(cl, R, np.c_[X[:, 0] - M[:, 0] * w * .42, 0 * q, X[:, 1] - M[:, 1] * w * .42]).tint(tint))
    return join(o)
def blade(P, r, m='gilt', flat=.42, k=5):
    """thin flame with a sharp edge on both sides, in the x-z plane; P (x, z), r half widths"""
    P = np.array([(x, 0, z) for x, z in P], float); q = catmull(P, k) if k > 1 else P; rr = np.interp(np.linspace(0, 1, len(q)), np.linspace(0, 1, len(r)), r); return sweep(q, A2((1, 0), (.42, .80), (-.42, .80), (-1, 0), (-.42, -.80), (.42, -.80)), m, up=(0, 1, 0), scale=np.stack([rr, rr * flat], 1))
def flamenaga(st, H=1.45, m='gilt', tint=(1, 1, 1)):
    """foot of the old bargeboard: the round moulding swings up into a small chest, a slim neck with an open beak, thin flames with gaps between them behind it and one long tongue on top. origin: end of the moulding, which arrives from -x going down 40 degrees"""
    key = ('fn', st.k, st.lod, m)
    if key not in _C:
        k = (5, 3, 1)[st.lod]; n = (12, 8, 5)[st.lod]; o = [horn(np.array([(x, 0, z) for x, z in ((-.16, .13), (-.02, .02), (.13, -.045), (.26, -.01), (.325, .11), (.31, .25), (.262, .37), (.25, .49), (.29, .60), (.335, .70), (.325, .80), (.27, .90), (.25, 1.00), (.285, 1.10), (.28, 1.20), (.21, 1.34))]), np.array([.088, .090, .094, .092, .078, .060, .049, .046, .050, .048, .040, .032, .026, .020, .013, .002]), m, .62, n, up=(0, 1, 0))]
        if st.lod < 2:
            o += [blade(P, r, m, .5, k) for P, r in (([(.30, .655), (.40, .705), (.48, .665), (.515, .70)], [.040, .030, .016, .002]), ([(.30, .575), (.38, .585), (.44, .550)], [.028, .019, .002]), ([(.275, .27), (.175, .36), (.145, .49), (.19, .63)], [.040, .038, .024, .002]), ([(.235, .42), (.145, .53), (.13, .67), (.185, .80)], [.036, .034, .022, .002]), ([(.27, .58), (.19, .69), (.175, .83), (.235, .96)], [.034, .032, .020, .002]), ([(.30, .74), (.215, .86), (.20, .99), (.255, 1.11)], [.030, .028, .018, .002]), ([(.335, .73), (.405, .83), (.385, .96)], [.026, .020, .002]), ([(.255, .93), (.33, 1.02), (.325, 1.14)], [.020, .016, .002]), ([(.20, .06), (.09, .12), (.06, .23), (.10, .33)], [.040, .034, .020, .002]))]
            if not st.lod: o += [leaf(.115, .066, .020, m, .2, .4, 5).rot('x', 4).mv(.30 + .046 * i - .01 * j, -.058 + .012 * abs(i), .02 + .07 * j) for j in range(4) for i in (-1, 0, 1)]
        _C[key] = join(o)
    return _C[key].sc(H / 1.34).tint(tint)
def stencilbox(w, d, h, m='lannastencil', tint=(1, 1, 1), b=.01): return box(w, d, h, b, m).tint(tint)
def lacquerpost(st, w, d, h, bt=(1, 1, 1), gt=(1, 1, 1)):
    """dark red lacquered post with fine gold leaves, thin gold lines at its edges and two bands at the foot; stands on z=0"""
    o = [stencilbox(w, d, h, tint=bt).mv(0, 0, h / 2)]
    if st.lod < 2: o += [box(.012, .012, h - .02, 0, 'gilt').tint(gt).mv(sx * (w / 2 - .003), sy * (d / 2 - .003), h / 2) for sx in (1, -1) for sy in (1, -1)]; o += [box(w + .008, d + .008, .012, 0, 'gilt').tint(gt).mv(0, 0, z) for z in (.16, .19, .44, .47)]
    if not st.lod: o += [railband(st, a - .01, .22, .012, tint=bt).mv(0, -b / 2 - .002, .315).rot('z', t) for a, b, t in ((w, d, 0), (d, w, 90), (w, d, 180), (d, w, 270))]
    return join(o)
def oldwall(poly, t, n):
    """flat wall with enough points to carry stains: outline (x, z), thickness t along y, cut into n strips up its height"""
    from .geo import mid as _m; P = np.asarray(poly, float); xs = np.unique(np.r_[P[:, 0], np.linspace(P[:, 0].min(), P[:, 0].max(), 4 * n)]); top = np.array([max(P[i, 1] + (P[j, 1] - P[i, 1]) * (x - P[i, 0]) / (P[j, 0] - P[i, 0]) for i, j in zip(range(len(P)), np.r_[1:len(P), 0]) if P[i, 0] != P[j, 0] and min(P[i, 0], P[j, 0]) - 1e-9 <= x <= max(P[i, 0], P[j, 0]) + 1e-9) for x in xs]); f = np.linspace(0, 1, n + 1); G = np.stack([np.c_[np.full(n + 1, x), np.zeros(n + 1), f * h] for x, h in zip(xs, top)]); a = lambda y, s: orientto(boxuv(grid(G + [0, y, 0], 'plaster')), (0, s, 0)); e = np.stack([np.c_[xs, np.full(len(xs), y), top] for y in (-t / 2, t / 2)], 1); en = [orientto(boxuv(grid(np.stack([G[k] + [0, y, 0] for y in (-t / 2, t / 2)], 1), 'plaster')), (sg, 0, 0)) for k, sg in ((0, -1), (-1, 1))]; return join([a(-t / 2, -1), a(t / 2, 1), orientto(boxuv(grid(e, 'plaster')), (0, 0, 1))] + en)
def railband(st, w, h, d=.05, m='lannaband', tint=(1, 1, 1), up=False):
    """stencilled rail in the x-z plane, centre at the origin, front face at y=-d/2; the pattern row fills the height"""
    q = np.array([(-w / 2, -d / 2, -h / 2), (w / 2, -d / 2, -h / 2), (w / 2, -d / 2, h / 2), (-w / 2, -d / 2, h / 2)]); k = .25 / h * .25 / .25; L = max(1, round(w / h)) * .25; f = Part(q, [(0, 1, 2, 3)], np.array([[(0, 0), (L, 0), (L, .25), (0, .25)]]), mid(m)); f = f.tint(tint); b = box(w, d * .98, h, .0, 'paint').tint((.26, .07, .055)); p = join([f.mv(0, -.004, 0), b]); return p.rot('y', 90) if up else p
def flower4(st, w, h, m='gilt', tint=(1, 1, 1), t=.03):
    """gilt flower with leaves into the four corners, for a sunk panel; lies in the x-z plane"""
    if st.lod == 2: return Part()
    u = join([orientto(_leafstrip(p, a, .55, 5), (0, -1, 0)) for p, a in [([(.03, .04), (.14, .10), (.20, .24)], .13), ([(.05, .02), (.22, .06), (.36, .20)], .12), ([(.20, .10), (.32, .22), (.30, .36)], .10), ([(.30, .10), (.42, .20), (.44, .34)], .09)]]); u = join([u, orientto(u.sc(-1, 1, 1), (0, -1, 0)), orientto(_leafstrip([(0, .02), (.0, .12), (.0, .26)], .16, .55, 5), (0, -1, 0))]); u = join([u, orientto(u.sc(1, 1, -1), (0, -1, 0)), orientto(_leafstrip([(0.03, 0), (.2, .0), (.44, 0)], .12, .55, 5), (0, -1, 0)), orientto(_leafstrip([(-.03, 0), (-.2, .0), (-.44, 0)], .12, .55, 5), (0, -1, 0))]); return u.sc(w, t, h).mat(m).tint(tint)
def tangmai(st, w, h, d=.07, gt=(1, 1, 1), steps=2, bt=(1, 1, 1)):
    """one panel of a Lanna gable (ma tang mai): stencilled border, gilt bead, a step down, a dark field with a gilt flower. Centre of the panel at the origin, frame front at y=0"""
    o = []; fw = min(w, h) * .17; x, z = w / 2, h / 2; rec = lambda x, z: A2((x, -z), (x, z), (-x, z), (-x, -z)); o.append(box(w, .03, h, 0, 'paint').tint((.085, .018, .016)).mv(0, d + .015, 0))
    for i in range(steps):
        k = fw * (1. if i == 0 else .62); y = d * (i / steps); T = [(w_, h_, x_, z_, u) for w_, h_, x_, z_, u in ((2 * x, k, 0, z - k / 2, 0), (2 * x, k, 0, -z + k / 2, 0), (2 * z - 2 * k, k, x - k / 2, 0, 1), (2 * z - 2 * k, k, -x + k / 2, 0, 1))]
        for w_, h_, x_, z_, u in T: o.append(railband(st, w_, h_, d * .9, 'lannastencil' if i else 'lannaband', bt, bool(u)).mv(x_, y + d * .45, z_))
        x, z = x - k, z - k; o.append(frame_(rec(x + .004, z + .004), y + .0, .016, .03, 'gilt', gt, .003) if st.lod < 2 else Part())
        x, z = x - .012, z - .012
    o.append(flower4(st, 2 * x * .98, 2 * z * .97, 'gilt', gt, .05).mv(0, d - .002, 0)); return join(o)
def twobow(w, z0, tip, top, drop=.0):
    """lower edge of the old hanging arch: two bows, one point in the middle. right half as points"""
    return cusped([[(0, tip), (w * .06, tip + (top - tip) * .45), (w * .20, top - .015), (w * .38, top), (w * .60, top - (top - z0) * .22), (w * .84, z0 + (top - z0) * .30), (w, z0)]])
def singha(st, H=1.15, m='plaster', tint=(1, 1, 1)):
    """crouched stucco lion of a Lanna temple, facing -y: square head with a broad open mouth, combed mane, scaly back, haunches folded, a ball between the paws"""
    key = ('lion', st.k, st.lod, m)
    if key not in _C:
        v = (.019, .045, .09)[st.lod]; C, E = D.chain, D.ell
        B = [(C([(0, .50, .20), (0, .32, .30), (0, .12, .38)], [.17, .205, .235]), .06), (C([(0, .13, .36), (0, .0, .56), (0, -.04, .80)], [.235, .215, .165]), .08), (D.bx((0, -.10, .985), (.150, .150, .105), .085), .05), (D.bx((0, -.275, .955), (.098, .110, .050), .045), .03), (E((0, -.385, .995), (.045, .030, .030)), .015), (D.bx((0, -.235, .850), (.082, .110, .034), .030), .025), (C([(0, .62, .12), (0, .72, .30), (0, .69, .50), (0, .60, .60)], [.055, .050, .045, .012]), .03), (E((0, -.32, .10), (.095, .095, .10)), .015), (E((0, -.255, .56), (.050, .030, .062)), .01)]
        X = D.mirx(D.U([(C([(.13, -.09, .52), (.155, -.17, .30), (.150, -.19, .09)], [.095, .072, .062]), .04), (E((.150, -.27, .055), (.075, .115, .058)), .03), (E((.205, .34, .24), (.110, .225, .225)), .05), (C([(.26, .44, .07), (.285, .20, .058), (.275, .04, .052)], [.066, .060, .056]), .025), (C([(.030, -.250, 1.060), (.095, -.225, 1.090), (.160, -.110, 1.055)], [.020, .028, .018]), .014), (E((.076, -.245, 1.020), (.032, .026, .028)), .008), (C([(.165, -.02, 1.04), (.200, .02, 1.12), (.175, .04, 1.17)], [.040, .035, .010]), .02), (C([(.085, -.36, .935), (.120, -.24, .905), (.155, -.10, .925)], [.018, .022, .020]), .012), *[(C([(.150 - .012 * i, -.10 + .055 * i, .93), (.205 - .006 * i, -.075 + .06 * i, .80), (.185, -.10 + .07 * i, .62 + .02 * i), (.195, -.12 + .08 * i, .54 + .03 * i)], [.036, .040, .030, .008]), .012) for i in range(5)], (C([(.13, -.14, .72), (.085, -.235, .635), (.02, -.265, .605)], [.012, .013, .012]), .008)], .02)); cut = D.bx((0, -.32, .898), (.120, .130, .014), .012); u = D.U(B, .05)
        def f(p):
            d = np.maximum(D.smin(u(p), X(p), .025), -cut(p)); a = np.arctan2(p[:, 0], .10 - p[:, 1]); back = sstep(.16, .28, p[:, 1]) * sstep(.26, .36, p[:, 2]); r = np.floor(p[:, 1] / .07); s = np.abs(((p[:, 0] + (r % 2) * .045) / .09) % 1 - .5) * 2; k = (p[:, 1] / .07) % 1; fr = sstep(-.02, -.10, p[:, 1]) * sstep(.22, .34, p[:, 2]) * sstep(.56, .46, p[:, 2])
            return np.maximum(d - back * .012 * np.clip(1 - k - s ** 2 * .5, 0, 1) + fr * .006 * (np.abs(np.sin(a * 9)) < .25), -p[:, 2])
        _C[key] = D.mesh(f, (-.42, -.46, -.02), (.42, .80, 1.20), v, 'plaster', .4)
    p = _C[key]; return p.sc(H / 1.12).mat(m).tint(tint)
def convex(p):
    """+1 on worn edges and ridges, -1 in hollows (per vertex)"""
    i = np.where(p.f < 0, p.f[:, [2]], p.f); a, b = np.r_[i[:, 0], i[:, 1], i[:, 2], i[:, 3]], np.r_[i[:, 1], i[:, 2], i[:, 3], i[:, 0]]; k = a != b; a, b = np.r_[a[k], b[k]], np.r_[b[k], a[k]]; n = len(p.v); c = np.maximum(np.bincount(a, minlength=n), 1); d = p.v[b] - p.v[a]; m = np.stack([np.bincount(a, d[:, j], n) for j in range(3)], 1) / c[:, None]; L = np.bincount(a, np.linalg.norm(d, axis=1), n) / c
    return np.clip(-(m * normals(p)).sum(1) / np.maximum(L, 1e-6) * 4, -1, 1)
def oldstucco(p, seed=0, a=.7, pale=(.66, .62, .53), dark=(.050, .050, .046)):
    """grey-black stucco that stood in the rain for centuries: black crust with cloudy limits, thickest on top, running down in streaks; edges worn back to the pale lime"""
    v = p.v; up = normals(p)[:, 2]; w = vnoise(v * 1.3, 1.6, seed, 4) + .5 * vnoise(v * 7., 1., seed + 2, 2); r = vnoise(np.c_[v[:, :2] * 6, v[:, 2] * .9], 1., seed + 1, 3); k = a + .50 * sstep(.25, .9, up) - .30 * sstep(-.2, -.8, up) + 1.1 * w + .7 * r - .42 * np.maximum(convex(p), 0) + .35 * np.maximum(-convex(p), 0) - .25; k = sstep(.02, 1.0, k)[:, None]
    return p.cp(c=p.c * (np.array(pale) * (1 - k) + np.array(dark) * k))
def lichen(p, seed=0, a=1.):
    """old stucco outdoors: black crust on everything that looks up and in cloudy patches, streaks below it"""
    vn = normals(p)[:, 2]; v = p.v; w = vnoise(v * 1.0, 1.7, seed, 4); k = np.clip(.55 * sstep(.35, .9, vn) + .95 * sstep(-.05, .32, w) * .75 + .45 * sstep(.05, .35, vnoise(np.c_[v[:, :2] * 5, v[:, 2] * .8], 1., seed + 1, 2)), 0, 1) * .80 * a; return p.cp(c=p.c * (1 - np.clip(k, 0, .90))[:, None] ** np.array([1., 1.02, 1.08]))
def stained(p, z0, z1, seed=0, a=.55, m=None):
    """rain and soot: darkens the foot and streaks that run down; z0 to z1 is the height of the wall"""
    v = p.v; n = vnoise(np.c_[v[:, 0] * 1.6, v[:, 1] * 1.6, v[:, 2] * .35], 1., seed, 3); f = np.clip((z1 - v[:, 2]) / (z1 - z0), 0, 1); k = np.clip(f ** 2 * .7 + np.clip(n - .05, 0, 1) * 1.1, 0, 1) * a; return p.cp(c=p.c * (1 - k)[:, None] ** np.array([1., 1.04, 1.12]))
@asset('WatPhraSingh_ViharnLaiKham', 'Old City', 'วิหารลายคำ วัดพระสิงห์')
def laikham(st):
    H_ = st.k == 'H'; GT = st.pick((1.06, 1.06, .92), (1, 1, 1), (1, 1, 1)); BT = st.pick((.74, .60, .55), (1, 1, .95), (1, 1, 1)); wood = st.pick((.26, .045, .045), (.22, .09, .08), (.5, .06, .06)); red = st.pick((.33, .06, .05), (.2, .08, .07), (.5, .1, .1)); bh = 1.40; yc = .70
    tiers = [(0, 8.90, 2.24, 5.50, .19), (1.70, 5.30, 3.93, 3.62, .10)]; secs = [(0, 3.21, 0, 1, 0), (3.21, 5.80, .64, 1, 0), (5.80, 10.75, .97, 1, 1), (10.75, 12.6, -1.05, 0, 1)]
    def bf(cv, i, j): e = cv[-1]; return join([roundbarge(st, cv, .20, tint=GT, red=st.pick((.34, .05, .05), (.2, .08, .07), (.5, .1, .1)), seed=i * 5 + j, old=st.pick((0, .15, .42, .8)[i], .6, 0)), flamenaga(st, .96, 'gilt', GT if i < 2 or st.k == 'S' else np.array(GT) * .45).mv(e[0] - .02, -.03, e[1] - .06)])
    def ch(i): return chofa(st, 1.45, 'gilt', np.array(GT) * (1, .9, .6, .5)[i], lean=.20, tailm='gilt')
    rf, C = stepped(st, tiers, secs, st.pick((.52, .50, .49), (.55, .54, .50), (1, 1, 1)), BT, tm='greytile', rt=st.pick((.25, .245, .225), (.20, .20, .18), (.8, .8, .8)), edge=st.pick(1.9, 1.4, 1.2), pale=st.pick(2.3, 1.8, 1.3), vg=(.10, .06, st.pick((.30, .29, .26), (.22, .22, .20), (.9, .9, .9))), sofft=st.pick((.27, .045, .04), (.17, .06, .05), (.5, .1, .1)), wood=wood, open_=(0,), xwall=3.12, seed=40, sag=st.sag * .6, barf=bf, chof=ch, soffit='paint', fasc=.26, size=(.145, .115), ridge=(.30, .17), step=.55); C0, C1, C2, C3 = C; o = [rf.cp(c=rf.c)]
    y = yc + .06; G = lambda a, b, z0, z1, **k: railband(st, b - a, z1 - z0, .07, tint=BT, **k).mv((a + b) / 2, y, (z0 + z1) / 2)          # ---- gable: posts and rails
    o += [prism(underroof(C0, a, b, z, .10), .08, .004, 'paint').tint(np.array(red) * .8).mv(0, y + .13, 0) for a, b, z in ((-1.36, 1.36, 4.46), (1.34, 3.0, 3.16), (-3.0, -1.34, 3.16))]; o += [G(-1.33, 1.33, 5.65, 5.85), G(-.88, .88, 6.37, 6.56), G(-.40, .40, 7.29, 7.47), G(-.95, .95, 5.02, 5.22, m='lannastencil')]
    pv = lambda x, z0, z1, w=.17: railband(st, z1 - z0, w, .075, 'lannastencil', BT, True).mv(x, y - .004, (z0 + z1) / 2); o += [pv(0, 7.47, 8.42, .16), pv(0, 5.85, 6.37, .16)] + [pv(s * x, a, b, w) for s in (1, -1) for x, a, b, w in ((.465, 6.56, 7.29, .17), (.96, 5.85, 6.37, .16), (.375, 5.22, 5.65, .13))]
    pa = lambda x, z0, z1, w: tangmai(st, w, z1 - z0, .10, GT, 2, BT).mv(x, y + .005, (z0 + z1) / 2); o += [pa(0, 6.56, 7.29, .76), pa(-.48, 5.85, 6.37, .80), pa(.48, 5.85, 6.37, .80), pa(0, 5.22, 5.65, .62), pa(-.70, 5.22, 5.65, .52), pa(.70, 5.22, 5.65, .52)]
    for tri in ([(.09, 7.50), (.40, 7.50), (.09, 8.12)], [(.56, 6.60), (.84, 6.60), (.56, 7.10)], [(1.05, 5.89), (1.30, 5.89), (1.05, 6.32)]):
        t = A2(*tri); c = t.mean(0); q = [prism(t, .05, .004, 'lannastencil').tint(BT).mv(0, y + .02, 0), prism((t - c) * .62 + c, .05, .006, 'paint').tint((.16, .04, .035)).mv(0, y - .006, 0), frame_((t - c) * .66 + c, y - .02, .018, .03, 'gilt', GT, .003)]; o.append(both(q))
    o += [sweep(np.c_[np.linspace(-.97, .97, 2), np.full(2, y - .02), np.full(2, 4.93)], A2((-.10, -.10), (.02, -.10), (.10, -.03), (.12, .05), (.08, .10), (-.10, .10)), 'lannastencil', up=(0, 0, 1)).tint(BT), box(1.94, .16, .05, .01, 'gilt').tint(GT).mv(0, y - .04, 4.80), box(1.90, .10, .26, .006, 'paint').tint(red).mv(0, y, 4.68), carve(st, A2((.94, 4.56), (.94, 4.79), (-.94, 4.79), (-.94, 4.56)), y - .05, .10, .035, .008, 'gilt', GT, 41, relief=.05), box(1.94, .16, .08, .012, 'paint').tint(red).mv(0, y - .02, 4.50)]
    o.append(khong(st, twobow(.94, 4.00, 4.00, 4.27), 4.47, y - .02, ch=.02, ground='paint', gt=red, t=.07, seed=43, rmax=.115, rmin=.03, tint=GT, trim=.045)); q = []          # ---- side bays
    q += [pv(1.62, 3.37, 5.05, .15), G(1.70, 2.72, 3.92, 4.10), G(1.70, 2.45, 4.38, 4.50), pv(2.12, 4.10, 4.38, .10), box(.98, .06, .15, .006, 'paint').tint((.2, .05, .04)).mv(2.2, y + .02, 3.80), frame_(A2((2.70, 3.72), (2.70, 3.89), (1.72, 3.89), (1.72, 3.72)), y - .02, .02, .04, 'gilt', GT, .003), tangmai(st, .34, .27, .08, GT, 2, BT).mv(1.90, y, 4.24), tangmai(st, .30, .25, .08, GT, 2, BT).mv(2.34, y, 4.24), tangmai(st, .34, .34, .08, GT, 2, BT).mv(1.90, y, 4.68)]
    q += [sweep(np.c_[np.linspace(1.34, 2.78, 2), np.full(2, y - .02), np.full(2, 3.60)], A2((-.08, -.09), (.02, -.09), (.09, -.03), (.11, .04), (.08, .10), (-.08, .10)), 'lannastencil', up=(0, 0, 1)).tint(BT), box(1.42, .14, .045, .008, 'gilt').tint(GT).mv(2.06, y - .03, 3.48), box(1.40, .10, .22, .006, 'paint').tint(red).mv(2.06, y, 3.36), carve(st, A2((2.72, 3.26), (2.72, 3.45), (1.38, 3.45), (1.38, 3.26)), y - .05, .085, .03, .006, 'gilt', GT, 47, cx=2.05, relief=.045), box(1.42, .14, .07, .01, 'paint').tint(red).mv(2.06, y - .02, 3.21), khong(st, twobow(.70, 2.68, 2.92, 3.08), 3.17, y - .02, ch=.02, ground='paint', gt=red, t=.07, seed=53, rmax=.10, rmin=.028, tint=GT, trim=.04).mv(2.06, 0, 0)]
    q += [lacquerpost(st, .40, .40, 5.62 - bh, BT, GT).mv(1.145, yc, bh), lacquerpost(st, .30, .30, 3.98 - 1.36, BT, GT).mv(2.92, yc, 1.36)]
    purl = lambda x, z, w=.19, h=.22, y0=.05, y1=.78: [box(w, y1 - y0, h, .008, 'lannastencil').tint(BT).mv(x, (y0 + y1) / 2, z), box(w + .012, .06, h + .012, .01, 'gilt').tint(GT).mv(x, y0 + .02, z)]          # ---- purlins with gilt ends
    for x, z in ((.47, 7.50), (.99, 6.62), (2.14, 4.62), (2.62, 4.18), (3.08, 3.84), (3.55, 3.55)): q += purl(x, z - (0 if x < 1.2 else .02))
    q += purl(1.52, 5.80, .25, .20) + purl(1.52, 5.18, .25, .20) + [box(.22, .72, .44, .01, 'lannastencil').tint(BT).mv(1.52, .46, 5.49), lathe([(.07, 0), (.11, .02), (.11, .06), (.06, .10), (.09, .17), (.10, .22), (.055, .31), (.10, .37), (.11, .42)], st.n(14, 7), 'gilt').tint(GT).mv(1.52, .06, 5.28)]
    rh = 2.17; rail = lambda L: join([box(L, .10, .07, .01, 'lannastencil').mv(0, 0, .335), box(L, .08, .10, .008, 'lannastencil').mv(0, 0, .05), box(L, .06, .03, .004, 'gilt').tint(GT).mv(0, 0, .115)] + ([arr(lathe([(.018, 0), (.018, .02), (.010, .035), (.020, .09), (.010, .14), (.018, .165), (.018, .18)], (8, 5, 4)[st.lod], 'gilt', cap=False).mv(0, 0, .13), None, np.c_[(np.arange(int(L / .062)) + .5) * L / int(L / .062) - L / 2, np.zeros((int(L / .062), 2))]).tint(GT)] if st.lod < 2 else [box(L, .03, .18, 0, 'gilt').mv(0, 0, .2)])).tint(BT); q += [rail(1.42).mv(2.06, yc + .02, 1.80), rail(2.28).rot('z', 90).mv(2.95, 1.98, 1.80), box(1.62, .22, .42, .01, 'limewash').mv(2.12, yc + .06, 1.60), box(.22, 2.50, .42, .01, 'limewash').mv(2.95, 1.95, 1.60)]
    br = A2((0, 0), (.0, -.86), (.06, -.80), (.14, -.52), (.30, -.34), (.40, -.22), (.42, -.10), (.46, 0)); q += [carved(st, br[::-1], 0, 'paint', red, .03, 'gilt', GT, rmax=.10, rmin=.028, seed=59, sym=False, tint=GT, relief=.05).mv(3.07, yc - .02, 3.90), carved(st, br[::-1], 0, 'paint', red, .03, 'gilt', GT, rmax=.10, rmin=.028, seed=59, sym=False, tint=GT, relief=.05).sc(-1, 1, 1).rot('z', 180).mv(3.07, yc + .02, 3.90)] if st.lod < 2 else []
    wx, yw, yr = 3.14, 3.12, 12.2; zt = lambda C_: topline(C_, wx) - .12          # ---- body
    q += [box(.26, b - a, zt(C_) - bh, .008, 'limewash').mv(wx - .13, (a + b) / 2, (zt(C_) + bh) / 2) for a, b, C_ in ((yw, 5.9, C1), (5.8, 10.8, C2), (10.7, yr, C3))]
    for yy in (3.38, 6.80, 10.2): h = zt(C1 if yy < 5 else C2) - 1.46; q += [lacquerpost(st, .12, .30, h, BT, GT).mv(wx + .05, yy, 1.46)] + ([carved(st, br[::-1], 0, 'paint', red, .03, 'gilt', GT, rmax=.10, rmin=.028, seed=59, sym=False, tint=GT, relief=.05).mv(wx + .11, yy - .03, zt(C1 if yy < 5 else C2) + .02), carved(st, br[::-1], 0, 'paint', red, .03, 'gilt', GT, rmax=.10, rmin=.028, seed=59, sym=False, tint=GT, relief=.05).sc(-1, 1, 1).rot('z', 180).mv(wx + .11, yy + .03, zt(C1 if yy < 5 else C2) + .02)] if st.lod < 2 else [])
    def win(w, h): return join([box(w, .02, h, 0, 'teakdark').tint((.10, .09, .09)).mv(0, .02, h / 2), frame_(A2((w / 2, 0), (w / 2, h), (-w / 2, h), (-w / 2, 0)), -.03, .05, .10, 'lannastencil', BT, .006), frame_(A2((w / 2 + .035, -.035), (w / 2 + .035, h + .035), (-w / 2 - .035, h + .035), (-w / 2 - .035, -.035)), -.03, .025, .12, 'gilt', GT, .005)] + [box(.045, .04, h, .005, 'lannastencil').tint(BT).mv(x, -.02, h / 2) for x in np.linspace(-w / 2, w / 2, 6)[1:-1]])
    q += [win(.46, 1.24).rot('z', 90).mv(wx + .01, yy, 2.36) for yy in (4.60, 7.48, 8.62, 9.60)]; dy = 6.0; q += [box(.04, .80, 1.60, 0, 'teakdark').tint((.08, .07, .07)).mv(wx + .0, dy, 1.46 + .8), stencilbox(.10, .10, 1.62, tint=BT).mv(wx + .03, dy - .45, 1.46 + .81), box(.10, .98, .09, .008, 'lannastencil').tint(BT).mv(wx + .03, dy, 3.12), tangmai(st, .92, .40, .08, GT, 2, BT).rot('z', 90).mv(wx + .09, dy, 3.38)]
    ss = bigstep(st, .96, bh, 1.62, 6, 'plaster', (1, 1, 1), y0=-1.62).rot('z', 90).mv(wx, dy, 0); t = np.linspace(0, 1, 9); ck = np.c_[.10 + 1.42 * t, .50 + .95 * (1 - t) ** 1.9]; ck = [(.10, 0), (1.52, 0)] + [tuple(q_) for q_ in ck[::-1]]          # side stair between low curved walls, a stepped post at the foot of each
    cap = [(.26, 0), (.26, .10), (.22, .13), (.22, .46), (.25, .49), (.27, .56), (.23, .60), (.19, .66), (.20, .70), (.13, .76), (.13, .80), (.05, .88), (.01, .90)]; S = [ss] + [join([prism(ck, .22, .03, 'plaster'), sweep(np.c_[ck[2:], np.zeros(9)][:, [0, 2, 1]] + [0, 0, .03], rect(.30, .08, .025), 'plaster', up=(0, 0, 1)), loft(cap, 'square', b=.012, m='plaster', r=.01).mv(1.66, 0, 0)]).mv(wx, dy + s * .62, 0) for s in (-1, 1)]; q.append(oldstucco(join(S), 31, .72))
    fw = lambda x: topline(C1, x) - .14; o.append(prism(underroof(C1, -wx, wx, bh, .14), .22, .006, 'limewash').mv(0, yw + .11, 0)); q += [win(.46, 1.16).mv(2.02, yw - .01, 2.32), stencilbox(.18, .14, 3.4, tint=BT).mv(1.22, yw - .05, bh + 1.7), stencilbox(.14, .12, 2.6, tint=BT).mv(2.98, yw - .04, bh + 1.3)]
    o += [box(1.50, .03, 2.72, 0, 'teakdark').tint((.06, .055, .055)).mv(0, yw - .012, bh + 1.36), box(2.4, .20, .16, .01, 'lannastencil').tint(BT).mv(0, yw - .07, 4.24)]; o.append(both([lathe([(.20, 0), (.20, .14), (.15, .20), (.17, .30), (.12, .36), (.12, 2.0), (.15, 2.06), (.13, 2.12), (.17, 2.24), (.18, 2.30)], 'square' if 0 else 4, 'kanok', cap=False).rot('z', 45).mv(.88, yw - .12, bh), box(.10, .06, 2.62, .006, 'goldcarve').tint(GT).mv(.72, yw - .05, bh + 1.31)] + [carved(st, A2((1.06, 3.74), (.95, 4.02), (0, 4.14), (0, 3.90), (.60, 3.80), (.70, 3.60), (1.06, 3.60)), yw - .10, 'paint', red, .025, 'gilt', GT, rmax=.10, rmin=.03, seed=61, sym=False, tint=GT, relief=.05)]))
    o.append(prism(underroof(C3, -wx, wx, bh, .14), .22, .006, 'limewash').mv(0, yr - .11, 0)); o.append(prism(underroof(C2, -2.9, 2.9, 5.2, .16), .06, .004, 'paint').tint(wood).mv(0, 10.62, 0)); o.append(both(q))
    pr = [(.0, 1.40), (.0, 1.02), (.10, .97), (.10, .88), (.17, .86), (.24, .70), (.40, .54), (.40, .36), (.48, .33)]; B = []          # ---- cream base in steps, black stone foot
    pf = [(.62, 0), (.62, .10), (.50, .12), (.50, .27), (.46, .30), (.44, .37), (.41, .39), (.40, .59), (.34, .62), (.32, .68), (.26, .71), (.24, .78), (.18, .80), (.17, .87), (.10, .89), (.09, .97), (.03, 1.0), (.0, 1.03), (.0, 1.40)]; fine = [pf[0]]
    for (e0, z0), (e1, z1) in zip(pf[:-1], pf[1:]): n = max(1, round((z1 - z0) / .06)) if not st.lod else 1; fine += [(e0 + (e1 - e0) * k / n, z0 + (z1 - z0) * k / n) for k in range(1, n + 1)]
    B = join([flatmould(x, ya, yb, [(e, z - ex if z > 1.39 else z) for e, z in fine], 'limewash', step=(.16, .6, 2.)[st.lod]) for ya, yb, x, ex in ((.52, 3.3, 3.08, 0), (3.1, yr, 3.30, .02))]); v = B.v; w = vnoise(np.c_[v[:, :2] * 1.1, v[:, 2] * 0], 1., 6, 3); h = .52 + .34 * w; k = sstep(h + .10, h - .10, v[:, 2] + .10 * vnoise(v * 6., 1., 3, 3)); led = np.array([.37, .59, .68, .78, .87, .97, 1.40]); d = led[np.clip(np.searchsorted(led, v[:, 2] - .005), 0, 6)] - v[:, 2]; ru = vnoise(np.c_[v[:, :2] * 7., v[:, 2] * .25], 1., 8, 3); k2 = sstep(.0, .32, ru) * np.exp(-d / .16) * st.pick(.55, .8, .1) + sstep(.10, .40, vnoise(v * 2.2, 1., 12, 4)) * .35
    B = B.cp(c=B.c * (1 - np.clip(st.pick(.95, .96, .2) * k + (1 - k) * k2 * st.pick(1, 1, .1), 0, .955))[:, None] ** np.array([.98, 1., 1.03])); o.append(B); o.append(box(5.6, 2.5, .04, .006, 'paver').tint((.95, .42, .30)).mv(0, 1.95, bh + .004))
    o.append(box(6.1, yr - .7, .02, 0, 'concrete').mv(0, (yr + .7) / 2, .012))          # closed underneath
    o.append(bigstep(st, 1.98, bh, 2.35, 8, 'paver', (1.02, .40, .28), y0=.40 - 2.35)); x = 1.28; gr = (1, 1, 1)          # ---- old nagas at the stair
    P = [(x, .72, 2.18), (x, .30, 2.14), (x, -.36, 1.92), (x, -.92, 1.48), (x, -1.32, 1.02), (x, -1.70, .74), (x, -2.02, .76), (x, -2.14, 1.02), (x, -2.10, 1.32), (x, -2.14, 1.52)]; n1 = K.naga(st, P, .165, 'plaster', .78, vox=.017, tint=gr, belly=None, crestm='plaster', scale=.10, taper=[.8, 1.05, 1.15, 1.15, 1.05, .95]); hz = np.array(P[-1]); k = .78
    blade = [horn(np.array([(0, -.06, .16), (0, -.02, .46), (0, .05, .80), (0, .03, 1.12), (0, .06, 1.36)]) * k, np.array([.085, .125, .115, .07, .004]) * k, 'plaster', .30, 10), horn(np.array([(0, .06, .10), (0, .16, .36), (0, .19, .62), (0, .16, .84)]) * k, np.array([.08, .10, .07, .004]) * k, 'plaster', .30, 9)] + [horn(np.array([(s * .12, .04, .10), (s * .17, .15, .28), (s * .15, .20, .50)]) * k, np.array([.06, .07, .004]) * k, 'plaster', .35, 8, up=(.3, -1, 0)) for s in (-1, 1)]; n1 = join([n1] + [b.mv(0, -.17 * k, .40 * k).mv(hz).tint(gr) for b in blade])
    wall = [(-2.0, 0), (.52, 0), (.52, 2.12), (.25, 2.04), (-.36, 1.80), (-.92, 1.36), (-1.32, .90), (-1.70, .62), (-2.0, .62)]; q = [n1, oldwall(wall, .26, 9 if not st.lod else 3).rot('z', 90).mv(x, 0, 0), box(.66, .66, .16, .03, 'plaster').tint(np.array(gr) * .8).mv(x, -2.05, .08), box(.54, .54, .26, .02, 'plaster').tint(gr).mv(x, -2.05, .28), box(.62, .62, .10, .025, 'plaster').tint(gr).mv(x, -2.05, .45)]
    li = join([box(.94, 1.10, .14, .03, 'plaster').mv(3.35, -1.75, .07), box(.80, .96, .30, .02, 'plaster').mv(3.35, -1.75, .28), box(.90, 1.06, .09, .025, 'plaster').mv(3.35, -1.75, .46), singha(st, 1.16, 'plaster').mv(3.35, -1.86, .50)]); ag = st.pick(0, .22, -.5); o.append(both([oldstucco(join(q), 9, .80 + ag, (.56, .52, .45)), oldstucco(li, 17, .62 + ag, (.34, .325, .29))]))
    if H_: o.append(lantern(st, .55, True).mv(0, 1.5, 4.25))
    p = join(o); B_ST[0] = st.k; return whiten(p, st.pick((.78, .73, .69), (.95, .95, .9), (1, .97, .92))).mv(0, -5.6, 0)
# ================================================================== 4. Wat Phra Singh, Ho Trai (scripture library)
"""Read from Commons photos of "Ho Trai, Wat Phra Sing, Chiang Mai": front three-quarter view in the sun, left side, front, back, back three-quarter. Front view solved together with Viharn Luang,
which stands behind it in the same picture and gives the scale (errors 3 to 28 px in 3840).
- 15.8 m to the finial, but only 6.4 m wide at the eaves and 13 m long: a jewel box on a tall stucco block, 4.3 m of masonry above a 1.65 m white terrace
- the block is cream stucco #e3c59b, the front part (x 2.56) narrower than the back part (x 2.93): carved foot band, round sill, plain wall, cove, carved band, second cove; rain stains
- between dark red shutters in carved stucco frames stand white stucco attendants in high relief, hands folded, dancing ones at the corners; vases of flowers over the windows
- steep grey stair of 15 steps between curved cheeks, on them stone naga bodies; seated stone lions on tall pedestals, all blackened by rain
- upper floor all wood, dark red #7d1f24: panels in thin gold lines, in every panel a flower of coloured glass; porch rail the same
- porch: gilt columns set with glass, two arches, carved beams, over the door a gilt pediment in tiers with two dragons
- roof: two slopes, front part, raised middle (+1.2 m), low back part; 58 and 46 degrees; dark red scaled boards #8a2f30 with a row of square teeth, red nagas and finials, no gold
- small tiles #8a7760 with pale edges and moss, birds on the ridge, a gilt spike in the middle
- back: red door under a stucco arch; above it a red panelled wall studded with glass"""
def flatmould(x, ya, yb, prof, m='limewash', tint=(1, 1, 1), step=.9, top=True):
    """mouldings of a rectangular block, sharp edges. prof: (offset, z) from below; x half width, ya to yb"""
    o = []; prof = np.asarray(prof, float); xs = np.linspace(-1, 1, max(2, int(2 * x / step) + 1)); ys = np.linspace(0, 1, max(2, int((yb - ya) / step) + 1))
    for (e0, z0), (e1, z1) in zip(prof[:-1], prof[1:]):
        for sd in range(4):
            R = []
            for e, z in ((e0, z0), (e1, z1)): R.append(np.c_[np.full(len(ys), x + e), ya - e + ys * (yb - ya + 2 * e), np.full(len(ys), z)] if sd == 0 else np.c_[-xs * (x + e), np.full(len(xs), yb + e), np.full(len(xs), z)] if sd == 1 else np.c_[np.full(len(ys), -x - e), yb + e - ys * (yb - ya + 2 * e), np.full(len(ys), z)] if sd == 2 else np.c_[xs * (x + e), np.full(len(xs), ya - e), np.full(len(xs), z)])
            g = boxuv(grid(np.stack(R, 1), m, np.zeros((len(R[0]), 2, 2)))); o.append(orientto(g, ((1, 0, .01), (0, 1, .01), (-1, 0, .01), (0, -1, .01))[sd]))
    if top: e, z = prof[-1]; o.append(orientto(boxuv(ngon(np.array([(x + e, ya - e, z), (x + e, yb + e, z), (-x - e, yb + e, z), (-x - e, ya - e, z)]), m)), (0, 0, 1)))
    return join(o).tint(tint)
def deva(st, pose=0, m='limewash', tint=(1, 1, 1)):
    """stucco attendant of the library in high relief, 1.75 m with the crown; 0: hands folded on a lotus stand, 1: dancing step with a flowering branch. wall at y=0, looks to -y"""
    key = ('deva', pose, st.k, st.lod)
    if key not in _C:
        C, E = D.chain, D.ell; f2 = ((0, 1, 0), 1.3); s = [(E((0, -.13, 1.37), (.072, .072, .10)), .03), (E((0, -.20, 1.355), (.012, .018, .026)), .01), (C([(0, -.11, 1.45), (0, -.10, 1.50)], [.092, .088]), .012), (C([(0, -.10, 1.52), (0, -.09, 1.60)], [.070, .056]), .012), (C([(0, -.09, 1.62), (0, -.08, 1.70), (0, -.07, 1.86)], [.046, .030, .006]), .012), (C([(0, -.10, 1.28), (0, -.08, 1.20)], [.045, .055]), .03), (E((0, -.08, 1.08), (.135, .085, .145)), .05), (C([(0, -.08, .96), (0, -.08, .88)], [.092, .105]), .04)] + [(E((k * .088, -.08, 1.38), (.018, .025, .06)), .01) for k in (1, -1)] + [(C([(k * .09, -.07, 1.42), (k * .15, -.05, 1.52), (k * .13, -.05, 1.64)], [.026, .022, .005]), .01) for k in (1, -1)]
        if pose == 0:
            s += [(E((0, -.08, .80), (.145, .10, .10)), .04), (C([(0, -.08, .74), (0, -.09, .42), (0, -.09, .12)], [.140, .118, .145]), .04), (C([(0, -.18, .84), (0, -.20, .50), (0, -.20, .16)], [.045, .040, .050], f2), .02), (C([(0, -.16, .84)] * 2, [.075, .075]), .02), (E((0, -.09, .05), (.20, .15, .07)), .02)]
            for k in (1, -1): s += [(C([(k * .15, -.08, 1.17), (k * .20, -.08, .98), (k * .03, -.20, 1.05)], [.050, .042, .032]), .02), (C([(k * .015, -.20, 1.04), (k * .010, -.21, 1.18)], [.030, .012]), .015), (C([(k * .12, -.07, .82), (k * .22, -.05, .60), (k * .19, -.05, .36), (k * .27, -.04, .18)], [.045, .040, .032, .008]), .02), (C([(k * .13, -.06, .50), (k * .20, -.05, .32), (k * .17, -.05, .16)], [.04, .03, .008]), .02)]
        else:
            s += [(E((.03, -.08, .80), (.145, .10, .10)), .04), (C([(.09, -.09, .74), (.20, -.11, .50), (.06, -.09, .28), (.02, -.09, .06)], [.092, .080, .058, .045]), .03), (C([(-.05, -.09, .74), (-.08, -.10, .48), (.10, -.12, .26), (.20, -.12, .14)], [.088, .076, .054, .040]), .03), (C([(.02, -.09, .05), (-.08, -.12, .03)], [.04, .03]), .02), (C([(.20, -.12, .13), (.28, -.13, .09)], [.036, .024]), .02), (C([(-.13, -.08, 1.17), (-.26, -.07, 1.02), (-.30, -.10, 1.22)], [.048, .040, .030]), .02), (C([(-.30, -.10, 1.22), (-.33, -.07, 1.42), (-.27, -.06, 1.60)], [.020, .024, .006]), .01), (C([(.13, -.08, 1.17), (.24, -.07, 1.00), (.32, -.10, 1.12)], [.048, .040, .028]), .02), (C([(.32, -.10, 1.12), (.38, -.06, 1.30), (.34, -.05, 1.46)], [.018, .022, .006]), .01)]
            for a in ([(.12, -.06, .82), (.28, -.05, .72), (.34, -.05, .52), (.44, -.04, .46)], [(-.10, -.06, .82), (-.26, -.05, .74), (-.30, -.05, .54), (-.40, -.04, .50)], [(.10, -.06, .60), (.30, -.05, .42), (.34, -.04, .26)], [(-.10, -.06, .60), (-.22, -.05, .40), (-.20, -.04, .22), (-.30, -.04, .12)]): s.append((C(a, np.linspace(.045, .008, len(a))), .02))
        u = D.U(s, .025); fn = lambda p: np.maximum(u(p), p[:, 1] - .02); _C[key] = D.mesh(fn, (-.50, -.30, -.03), (.50, .03, 1.88), (.019, .034, .07)[st.lod], 'limewash', .45)
    p = _C[key]; return shaded(p.mat(m), .85).tint(np.clip(.72 + .40 * sstep(-.02, -.16, p.v[:, 1:2]), .6, 1.15) * np.array(tint))
def stuccowindow(st, w=.74, h=1.55, tint=(1, 1, 1), red=(.24, .03, .035)):
    """red shutters in a carved stucco frame; z=0 is the sill, wall at y=0"""
    P = lambda e: A2((w / 2 + e, -e), (w / 2 + e, h + e), (-w / 2 - e, h + e), (-w / 2 - e, -e)); o = [box(w, .03, h, 0, 'paint').tint(np.array(red) * .45).mv(0, .0, h / 2)] + [box(w * .46, .035, h - .06, .008, 'paint', grain=2).tint(red).mv(s * w * .235, -.022, h / 2) for s in (-1, 1)] + [box(.05, .03, h - .06, .006, 'paint').tint(np.array(red) * 1.2).mv(0, -.05, h / 2), frame_(P(.10), -.05, .17, .10, 'stuccoscroll', tint, .008), frame_(P(.012), -.07, .030, .13, 'limewash', tint, .006), frame_(P(.195), -.06, .035, .12, 'limewash', tint, .008), box(w + .50, .16, .07, .012, 'limewash').tint(tint).mv(0, -.05, -.25)]
    return join(o)
def shaded(p, k=.62, col=(.60, .43, .30), up=.10):
    """dust and shadow in the grooves of carved stucco"""
    x = convex(p); h = np.clip(-x * 1.5, 0, 1)[:, None] * k; return p.cp(c=p.c * (1 - h + h * np.array(col) * .6) * (1 + up * np.clip(x, 0, 1))[:, None])
def ochrewall(poly, t, n, seed, tint=(1, 1, 1), a=1.):
    """wall of the old stair: ochre-cream render, black runs from the top edge, rust-brown clouds, pale patches. outline (x, z), thickness along y"""
    p = oldwall(poly, t, n); p = p.mat('concrete' if B_ST[0] == 'N' else 'oldrender'); tint = np.array(tint) * ((1.62, 1.20, .84) if B_ST[0] == 'N' else (1, 1, 1)); v = p.v; g = lambda q, o, i=0: vnoise(q, 1., seed + i, o); pts = np.asarray(poly, float); top = np.interp(v[:, 0], *zip(*sorted({round(float(x), 4): max(z for q_, z in pts if abs(q_ - x) < 1e-6) for x, _ in pts}.items()))); d = np.clip(top - v[:, 2], 0, 9)
    run = np.clip(g(np.c_[v[:, 0] * 4.2, v[:, 1] * 4, v[:, 2] * .28], 3) * 2.2 + .55 - d * .42, 0, 1) + np.clip(g(np.c_[v[:, 0] * 7, v[:, 1] * 7, v[:, 2] * .35], 2, 3) * 2 - .45, 0, 1) * .8; rust = np.clip(g(v * [1.3, 1, .8], 3, 5) * 2.2 + .10, 0, 1); pal = np.clip(g(v * [.9, 1, 1.1], 3, 7) * 2 - .1, 0, 1); c = np.array(tint) * (1 + pal[:, None] * .16)
    c = c * (1 - rust[:, None] * (.30 if B_ST[0] == 'N' else .55) * (1 - np.array([.80, .52, .34]))); k = np.clip(run, 0, 1)[:, None] * .86 * a; return p.cp(c=c * (1 - k) + np.array([.10, .085, .07]) * k)
def vase(st, tint=(1, 1, 1)):
    """stucco vase with flowers over a window, 1.0 m wide, 0.62 m high"""
    if st.lod == 2: return Part()
    p = A2((.10, .0), (.14, .10), (.10, .22), (.34, .20), (.50, .06), (.48, .30), (.30, .48), (.14, .62), (0, .66)); poly = np.r_[p, (p[:-1] * [-1, 1])[::-1]]; return join([carve(st, poly, -.005, .11, .030, .0, 'limewash', tint, 91, relief=.05, holes=((0, .10, .10),)) if not st.lod else Part(), lathe([(.045, 0), (.05, .02), (.030, .05), (.085, .12), (.090, .17), (.045, .23), (.065, .26)], (12, 9, 9)[st.lod], 'limewash').sc(1, .6, 1).tint(tint).mv(0, -.03, .0)])
def glassflower(st, r=.11, col=(1, 1, 1), n=8, gt=(1, 1, 1)):
    """rosette of cut glass in gilt settings, faces -y"""
    if st.lod == 2: return Part()
    pet = orientto(boxuv(Part(np.array([(0, 0, r * .40), (r * .25, 0, r * .74), (0, 0, r * 1.02), (-r * .25, 0, r * .74), (0, -.016, r * .72)]), np.array([(0, 1, 4, -1), (1, 2, 4, -1), (2, 3, 4, -1), (3, 0, 4, -1)]), m=mid('mosaic'))), (0, -1, 0)); return join([arr(pet, rots('y', np.arange(n) * 360. / n), np.zeros((n, 3))).tint((1.5, 1.55, 1.5)), lathe([(r * .46, 0), (r * .46, .012), (r * .36, .020)], 9, 'gilt', cap=False).rot('x', 90).tint(gt), lathe([(r * .36, .012), (r * .24, .026), (.001, .032)], 9, 'mirrorblue', cap=False).rot('x', 90).tint(col)])
def goldline(st, w, h, m='gilt', tint=(1, 1, 1), curl=.12, t=.018):
    """thin gold line round a panel, its corners rolled into small volutes; x-z plane"""
    o = []; x, z = w / 2, h / 2; c = min(curl, w * .28, h * .28)
    if st.lod == 2: return Part()
    for a, b in (((-x + c, z), (x - c, z)), ((-x + c, -z), (x - c, -z)), ((x, -z + c), (x, z - c)), ((-x, -z + c), (-x, z - c))): L = math.hypot(b[0] - a[0], b[1] - a[1]); o.append(box(L if a[1] == b[1] else t, .012, L if a[0] == b[0] else t, .003, m).mv((a[0] + b[0]) / 2, -.006, (a[1] + b[1]) / 2))
    if not st.lod:
        th = np.linspace(0, 1.55 * np.pi, 9); rr = np.linspace(c * .46, c * .13, 9); q = np.c_[-rr * np.cos(th) + c * .46, rr * np.sin(th)]; u = sweep(np.c_[q[:, 0], np.full(9, -.006), q[:, 1]], A2((t / 2, -.006), (t / 2, .006), (-t / 2, .006), (-t / 2, -.006)), m, up=(0, -1, 0))
        for sx in (1, -1):
            for sz in (1, -1): o += [u.rot('y', 0).mv(-x, 0, z - c).sc(-sx, 1, sz), u.rot('y', -90).sc(1, 1, -1).mv(-x + c, 0, z).sc(-sx, 1, sz)]
    p = join(o); return orient(p).tint(tint) if 0 else p.tint(tint)
def glasspanel(st, w, h, g, red, gt=(1, 1, 1), n=1, r=.11):
    """red board panel: gold line and a glass flower; centre at the origin, wall at y=0"""
    cols = ((.5, .9, 1.6), (1.5, 1.2, .35), (.6, 1.4, .8), (1.6, 1.6, 1.5)); o = [box(w, .02, h, 0, 'paint', grain=2).tint(np.array(red) * (.88 + .3 * g.random())).mv(0, -.004, 0), goldline(st, w - .12, h - .12, 'gilt', gt).mv(0, -.014, 0)]
    return join(o + [glassflower(st, min(r, w * .3), cols[int(g.integers(4))], 8, gt).mv(x, -.016, 0) for x in ((np.arange(n) + .5) / n - .5) * w])
def scaleboard(st, cv, w=.36, tint=(1, 1, 1), red=(.26, .035, .04), seed=0):
    """dark red board of the library: carved scales, wavy lower edge, a row of square teeth"""
    p = barge(st, cv, w, 'redscale', tint, .44, .09, tooth_=0, over=.05, trim=.10, bt=red, seed=seed, rim='paint', rimt=red)
    if st.lod: return p
    cv = np.asarray(cv, float); L = np.r_[0, np.linalg.norm(np.diff(cv, axis=0), axis=1).cumsum()]; n = int((L[-1] - .2) / .158); q = (np.arange(n) + .5) * (L[-1] - .2) / n + .1; at = lambda q: np.stack([np.interp(q, L, cv[:, i]) for i in (0, 1)], 1); E = nz(at(q + .1) - at(q - .1)); M = np.stack([-E[:, 1], E[:, 0]], 1); k = np.random.default_rng(seed).random(n) > st.pick(0, .2, 0); X = at(q) + M * .095
    return join([p, arr(box(.100, .07, .105, .012, 'paint'), rots('y', -np.degrees(np.arctan2(E[:, 1], E[:, 0])))[k], np.c_[X[:, 0], 0 * q, X[:, 1]][k]).tint(red)])
DG = (.20, .11, .10)                                                             # ground behind the carving of the porch
def tierdoor(st, gt=(1, 1, 1)):
    """gilt pediment over the porch door: carved panel with glass, two dragons, three smaller storeys with flame corners, lotus tip. base z=0, wall y=0; 2.3 m wide, 4.55 m high"""
    o = []; e = catmull(A2((.98, 0), (1.06, .22), (.92, .46), (1.02, .78), (.94, 1.06), (.60, 1.22), (.52, 1.30)), 4); poly = np.r_[e, (e * [-1, 1])[::-1]]; o += [prism(poly, .12, .01, 'goldcarve').tint(DG).mv(0, -.06, 0), carve(st, poly, -.13, .17, .042, .03, 'gilt', (1, 1, 1), 95, relief=.10), frame_(poly, -.13, .08, .10, 'gilt')]
    f = catmull(A2((.66, .02), (.70, .20), (.48, .40), (.40, .60), (.18, .82), (0, 1.12)), 4); o.append(frame_(np.r_[f, (f[:-1] * [-1, 1])[::-1]], -.21, .06, .07, 'gilt')); o += [glassflower(st, r, c).mv(x, -.23, z) for x, z, r, c in ((0, .50, .10, (.4, .8, 2.)), (.24, .22, .07, (.6, 1.4, .8)), (-.24, .22, .07, (.6, 1.4, .8)), (.62, .86, .07, (1.6, 1.4, .4)), (-.62, .86, .07, (1.6, 1.4, .4)))]
    if st.lod < 2: h = hanghong(st, .80, 'gilt', (1, 1, 1)); o += [h.mv(.62, -.24, .98), h.sc(-1, 1, 1).mv(-.62, -.24, .98)]
    z = 1.32
    for i, (w, h) in enumerate(((1.34, .66), (.92, .56), (.62, .48))):
        o += [box(w * 1.22, .34, .07, .015, 'gilt').mv(0, -.14, z + .035), box(w * 1.08, .28, .06, .012, 'gilt').mv(0, -.13, z + .10), box(w * .98, .10, h - .10, .01, 'paint').tint((.055, .016, .014)).mv(0, -.05, z + h / 2 + .06), box(w * .66, .20, h - .12, .01, 'goldcarve').tint((.9, .75, .6)).mv(0, -.12, z + h / 2 + .06)]
        if st.lod < 2:
            o += [blade([(s * w * .36, z + .12), (s * w * .50, z + .20), (s * w * .47, z + .40), (s * w * .58, z + h * .95)], [.07, .075, .05, .003], 'gilt', .5, 4).mv(0, -.16, 0) for s in (1, -1)] + [blade([(s * w * .20, z + .12), (s * w * .28, z + .26), (s * w * .24, z + h * .8)], [.05, .05, .003], 'gilt', .5, 4).mv(0, -.20, 0) for s in (1, -1)] + [blade([(0, z + .10), (.03, z + .30), (0, z + h * .85)], [.09, .08, .003], 'gilt', .45, 4).mv(0, -.20, 0), glassflower(st, .055, (.5, .9, 1.8)).mv(0, -.26, z + .26)]
        z += h
    o += [box(.52, .26, .06, .012, 'gilt').mv(0, -.13, z + .03), lathe([(.16, .06), (.13, .16), (.17, .24), (.09, .40), (.11, .50), (.05, .74), (.07, .82), (.025, 1.10), (.002, 1.50)], (14, 9, 9)[st.lod], 'gilt').sc(1, .7, 1).mv(0, -.12, z)]; return join(o).tint(gt)
@asset('WatPhraSingh_HoTrai', 'Old City', 'หอไตร วัดพระสิงห์')
def hotrai(st):
    H_ = st.k == 'H'; GT = st.pick((.84, .93, 1.72), (.60, .60, .58), (1, 1, 1)); RD = np.array(st.pick((.185, .052, .036), (.20, .07, .06), (.6, .08, .07))); CR = np.array(st.pick((.97, .80, .58), (.92, .84, .70), (1, .9, .8))); GY = np.array(st.pick((.62, .60, .55), (.5, .52, .46), (1, 1, 1))); old = lambda p, sd, a=.80: tintm(tintm(oldstucco(p, sd, st.pick(a, a + .2, 0), (.34, .32, .285), (.030, .030, .029)), 'limewash', (.42, .40, .36)), 'lacquer', (.30, .26, .24)); BT = st.pick((.98, 1.95, 1.45), (.46, .42, .36), (1, 1, 1)); T0, F0 = 1.65, 5.93; g = np.random.default_rng(95)
    tiers = [(0, 13.05, 1.70, 10.40, .12), (1.42, 10.15, 3.19, 8.32, .12)]; secs = [(0, 3.50, 0, 1, 0), (3.50, 10.05, 1.21, 1, 1), (10.05, 13.0, 0, 0, 1)]
    bell = join([beam((0, -.09, 0), (0, -.09, -.10), .006, .006, 0, 'steel'), lathe([(.045, -.19), (.036, -.14), (.024, -.105), (.004, -.09)], 9, 'steel').tint((.8, .8, .78)).mv(0, -.09, 0)]) if st.lod < 2 else Part()
    def bf(cv, i, j): e = cv[-1]; return join([scaleboard(st, cv, .36, BT, RD * 1.1, i * 5 + j), hanghong(st, 1.12, 'redscale', BT, 'paint', RD * .8).mv(e[0] - .08, 0, e[1] - .26), bell.mv(e[0] + .12, 0, e[1] - .02)])
    rf, C = stepped(st, tiers, secs, st.pick((.62, 1.16, 1.75), (.50, .80, .95), (.9, .9, .9)), BT, rt=(.58, .57, .53), wood=tuple(RD * .75), open_=(0, 2), xwall=2.75, seed=120, sag=st.sag * .5, barf=bf, chof=lambda i: tintm(swan(st, 1.5, 'paint', RD * 1.1), 'teak', (.8, .5, .5)), soffit='paint', sofft=tuple(RD * .7), fasc=.20, size=(.175, .155, 0), ridge=(.24, .14), step=.55, lap=.30, flash=(.84, .82, .76), edge=st.pick(1.7, 1.3, 1.2)); C0, C1, C2 = C; bz = lambda y: C0 if y < 3.5 else C1 if y < 10.05 else C2; o = [rf]
    o += [ridgebirds(st, ya + .7 * a + .1, yb - .7 * b - .1, 13.05 + dz + .12, .40) for ya, yb, dz, a, b in secs]; o += [box(.30, .34, .34, .03, 'concrete').mv(0, 6.9, 14.40), lathe([(.05, 0), (.06, .06), (.03, .10), (.03, .50), (.09, .56), (.02, .60), (.02, .78), (.07, .83), (.015, .87), (.015, 1.02), (.05, 1.06), (.01, 1.10), (.002, 1.45)], (10, 9, 9)[st.lod], 'gilt').tint(GT).mv(0, 6.9, 14.55)]
    pf = [(.30, T0 - .05), (.30, 1.72), (.24, 1.74), (.24, 2.11), (.31, 2.13), (.35, 2.17), (.35, 2.24), (.31, 2.30), (.20, 2.36), (.09, 2.40), (.05, 2.42), (0, 2.45), (0, 3.4), (0, 4.50), (.03, 4.52), (.07, 4.56), (.19, 4.74), (.31, 4.87), (.33, 4.89), (.33, 5.00), (.11, 5.03), (.08, 5.05), (.08, 5.32), (.12, 5.35), (.14, 5.42), (.22, 5.54), (.31, 5.64), (.33, 5.66), (.33, 5.80), (.29, 5.84), (.17, 5.86), (.13, F0)]          # ---- stucco block in two widths
    xa, xb, y0, y1, y2 = 2.56, 2.93, 1.0, 3.62, 11.9; B = []
    for x, a, b in ((xa, y0, y1 + .3), (xb, y1, y2)): B += [flatmould(x, a, b, pf, 'limewash', CR)] + [flatmould(x, a, b, [(.255, 1.76), (.255, 2.10)], 'stuccoscroll', CR * 1.08, top=False), flatmould(x, a, b, [(.095, 5.07), (.095, 5.31)], 'stuccoscroll', CR * 1.08, top=False)]
    wn = join([stuccowindow(st, tint=CR * 1.06, red=RD), vase(st, CR * 1.08).mv(0, -.01, 1.78)]).mv(0, -.005, 2.58); d0, d1 = deva(st, 0, 'limewash', CR * st.pick(1.10, .95, 1)), deva(st, 1, 'limewash', CR * st.pick(1.10, .95, 1)); FG = lambda d, a=0: d.sc(1.22, 1.15, 1.075).mv(0, 0, 2.47)
    def scroll(w, sd): b_ = A2((w / 2, 2.50), (w / 2, 4.46), (-w / 2, 4.46), (-w / 2, 2.50)); return shaded(carve(st, b_, -.002, .30, .080, .03, 'limewash', CR * 1.02, sd, relief=.075, fine=.34), .8) if not st.lod else Part()
    q = [wn.rot('z', 90).mv(xa, 2.35, 0)] + [wn.rot('z', 90).mv(xb, y, 0) for y in (4.85, 7.35, 9.85)] + [FG(d0).rot('z', 90).mv(x, y, 0) for x, y in ((xa, 1.36), (xb, 3.92), (xb, 6.10), (xb, 8.60), (xb, 11.05))] + [join([FG(d1), scroll(.86, 61)]).mv(2.09, y0, 0), FG(d0).rot('z', 180).mv(2.62, y2, 0), join([FG(d1), scroll(1.0, 63)]).rot('z', 180).mv(1.50, y2, 0)] + [join([scroll(.40, 65 + i)]).rot('z', 90).mv(xb, y, 0) for i, y in enumerate((5.62, 6.58, 8.12, 9.08))]; B.append(both(q))
    ar = catmull(A2((.80, 0), (.78, .30), (.84, .62), (.60, .92), (.32, 1.08), (.12, 1.28), (0, 1.46)), 4); pl = np.r_[ar, (ar[:-1] * [-1, 1])[::-1]]; dr = [box(1.30, .52, 1.98, .02, 'limewash').tint(CR).mv(0, -.10, T0 + .95), box(.88, .06, 1.92, .01, 'paint').tint(RD).mv(0, -.37, T0 + .96), box(.03, .07, 1.90, .004, 'paint').tint(RD * .4).mv(0, -.375, T0 + .95), box(1.44, .56, .10, .02, 'limewash').tint(CR).mv(0, -.12, T0 + 1.99), box(1.0, .10, .26, .01, 'stuccoscroll').tint(CR).mv(0, -.36, T0 + 1.85), prism(pl, .10, .01, 'limewash').tint(CR * .92).mv(0, -.05, 3.70), carve(st, pl, -.10, .16, .045, .10, 'limewash', CR * 1.1, 97, relief=.08), frame_(pl, -.12, .10, .12, 'limewash', CR * 1.08)]
    dr[6] = dr[6].mv(0, 0, 3.70); dr[7] = dr[7].mv(0, 0, 3.70); B.append(join(dr).rot('z', 180).mv(0, y2, 0)); B = join(B); o.append(stained(B, 1.6, 5.9, 11, st.pick(.42, .8, 0)))
    xs = 1.36; ch = [(-2.75, T0), (.98, T0), (.98, 5.98), (.62, 5.96), (.20, 5.78), (-.20, 5.44), (-.60, 4.96), (-1.0, 4.44), (-1.4, 3.98), (-1.8, 3.66), (-2.2, 3.50), (-2.75, 3.46)]; OC = np.array(st.pick((1.12, 1.03, .88), (.80, .74, .62), (1, .9, .8))); fr = ochrewall(A2((-1.0, T0), (1.0, T0), (1.0, 2.42), (-1.0, 2.42)), .10, 5, 41, OC); o.append(fr.mv(0, -2.70 - fr.v[:, 1].min(), 0)); S = [Part(), bigstep(st, 2.35, F0 - 2.39, 3.62, 15, 'concrete', (.55, .54, .50), y0=-2.64).mv(0, 0, 2.39)]          # ---- stair, cheeks, stone nagas, lions
    P = [(xs, .92, 6.10), (xs, .55, 6.08), (xs, .15, 5.88), (xs, -.25, 5.52), (xs, -.65, 5.04), (xs, -1.05, 4.52), (xs, -1.45, 4.08), (xs, -1.85, 3.80), (xs, -2.10, 3.76), (xs, -2.22, 3.96), (xs, -2.20, 4.14)]
    q0 = [ochrewall(ch, .36, 15, 31, OC).rot('z', 90)]; q0 = [q0[0].mv(xs + .02 - (q0[0].v[:, 0].min() + q0[0].v[:, 0].max()) / 2, 0, 0), ochrewall(A2((-3.42, T0), (-2.55, T0), (-2.55, 3.12), (-3.42, 3.12)), .86, 5, 37, OC).rot('z', 90)]; q0[1] = q0[1].mv(xs + .12 - (q0[1].v[:, 0].min() + q0[1].v[:, 0].max()) / 2, 0, 0); q = [K.naga(st, P, .165, 'plaster', .46, crest=False, vox=.021, tint=GY, belly=None, crestm='plaster', scale=.09, taper=[.9, 1.05, 1.1, 1.05, 1.0, .9]), box(.52, .36, .52, .03, 'limewash').tint(CR).mv(xs + .02, .92, 6.10)]
    q += [box(w, w, z1 - z0, .03, 'plaster').tint(np.array(GY) * k).mv(xs + .12, -2.98, (z0 + z1) / 2) for w, z0, z1, k in ((.98, 3.12, 3.20, 1.), (1.04, 3.20, 3.34, 1.), (.92, 3.34, 3.46, 1.))] + [singha(st, 1.05, 'plaster', GY).rot('z', 12).mv(xs + .12, -3.02, 3.46)]; q = old(join(q), 21, .62); o += [both([q]), both(q0), stained(join(S[1:]), T0, 6, 13, .3)]
    y = 1.12; GC = 'goldcarve'; GD = st.pick((1.12, .92, 1.10), (.7, .62, .52), (1, 1, 1)); q = [box(5.06, 2.9, .10, .015, 'paint').tint(RD).mv(0, 2.35, F0 + .02)]          # ---- porch
    def rail(L): return join([box(L, .07, .70, .01, 'paint').tint(RD).mv(0, 0, .36), box(L + .04, .13, .07, .015, 'paint').tint(RD * 1.15).mv(0, 0, .74), box(L + .02, .11, .07, .012, 'paint').tint(RD * 1.1).mv(0, 0, .05), goldline(st, L - .16, .44, 'gilt', GT).mv(0, -.037, .40)] + [glassflower(st, .10, ((.5, .9, 1.7), (1.5, 1.2, .35))[i % 2], 8, GT).mv((i + .5) * (L - .3) / n - (L - .3) / 2, -.04, .40) for n in (max(2, round(L / .55)),) for i in range(n)])
    low = np.r_[[(-.50, 7.02)], np.c_[-.46 * np.cos(np.linspace(0, np.pi, 17)), 7.30 + .52 * np.sin(np.linspace(0, np.pi, 17)) ** .85], [(.50, 7.02)]]
    p = [rail(1.80).mv(1.56, .96, F0), rail(2.30).rot('z', 90).mv(2.46, 2.15, F0), goldcolumn(st, 9.02 - F0, .235, GC, 'gilt', GD, 26, RD, .55).mv(2.32, y, F0), goldcolumn(st, 9.02 - F0, .235, GC, 'gilt', GD, 26, RD, .55).mv(2.38, 3.26, F0) if 0 else Part(), box(.28, .28, 8.40 - F0, .02, GC).tint(GD).mv(.98, y, (8.40 + F0) / 2), khong(st, low, 7.98, y - .06, ch=.02, ground='goldcarve', gt=DG, t=.12, seed=99, rmax=.12, rmin=.03, tint=GT, trim=.045).mv(1.60, 0, 0)]
    p += [lathe([(.075, 0), (.075, .75), (.05, .80), (.075, .86), (.03, 1.0), (.055, 1.06), (.002, 1.26)], 10, 'paint').tint(RD).mv(x, .96, F0) for x in (.64, 2.46)] + [loft([(.13, 0), (.13, .16), (.09, .22), (.085, 1.3), (.12, 1.36), (.12, 1.42), (.09, 1.48), (.10, 1.62)], 'square', b=.01, m=GC, r=.006).tint(GD).mv(.70, y - .08, F0), box(.07, .10, 1.66, .01, 'paint').tint(RD).mv(.56, y - .02, F0 + .83)]
    for i, (z0, z1, x) in enumerate(((8.00, 8.24, 2.52), (8.30, 8.54, 2.46), (8.60, 8.86, 2.34), (8.94, 9.20, 1.95))): p += [box(x - .55, .16, z1 - z0, .01, GC).tint(GD).mv((x + .55) / 2, y, (z0 + z1) / 2), box(x - .50, .22, .055, .01, 'gilt').tint(GT).mv((x + .55) / 2, y - .02, z1 + .028)] + ([box(.16, 2.1, z1 - z0, .01, GC).tint(GD).mv(2.32, 2.25, (z0 + z1) / 2), box(.22, 2.1, .055, .01, 'gilt').tint(GT).mv(2.34, 2.25, z1 + .028)] if i < 3 else [])
    p += [carve(st, A2((3.1, 7.70), (3.1, 7.98), (1.4, 7.98), (1.4, 7.70)), -.09, .12, .032, .01, 'gilt', GT, 101, cx=2.25, relief=.05).rot('z', 90).mv(2.32, 0, 0)] + [join([frame_(A2((w / 2, -h / 2), (w / 2, h / 2), (-w / 2, h / 2), (-w / 2, -h / 2)), 0, .07, .06, GC, GT, .008), box(w, .02, h, 0, 'paint').tint(RD * .8).mv(0, .02, 0)]).mv(x, y + .12, z) for x, z, w, h in ((1.18, 9.62, .62, .62), (.70, 10.55, .56, .80))]
    tr = A2((0, 0), (0, -.95), (.06, -.88), (.12, -.55), (.24, -.34), (.34, -.16), (.38, 0)); bk = join([slab(tr[::-1], -.03, 'goldcarve', DG, .06), carve(st, tr[::-1], -.035, .095, .028, .015, 'gilt', GT, 103, False, .05)]); bk = join([bk, bk.sc(1, -1, 1)]) if not st.lod else bk; bk = orientto(bk, (0, 0, 0)) if 0 else bk; p.append(bk.mv(2.56, y, 8.62)); q.append(both(p)); q += [tierdoor(st, np.array(GT) * 1.22).mv(0, y - .26, 7.55), box(2.0, .16, .40, .01, 'paint').tint((.07, .02, .02)).mv(0, y - .10, 7.75), prism(underroof(C0, -1.5, 1.5, 9.0, .14), .08, .005, 'paint').tint(RD * .7).mv(0, y + .20, 0), box(4.6, .10, .30, .01, 'paint').tint(RD * .7).mv(0, y + .16, 8.9)]
    for cv in C0:                                                              # purlins with gilt ends under both overhangs
        L = np.r_[0, np.linalg.norm(np.diff(cv, axis=0), axis=1).cumsum()]; T = nz(cv[-1] - cv[0]); a_ = math.degrees(math.atan2(T[1], T[0])); n = max(3, round(L[-1] / .62))
        for k in (np.arange(n) + .7) * L[-1] / n: x, z = np.interp(k, L, cv[:, 0]), np.interp(k, L, cv[:, 1]); u = join([box(.12, 1.16, .14, .01, 'paint', grain=1).tint(RD * .8), box(.135, .16, .155, .008, GC).tint(GT).mv(0, -.50, 0)]).rot('y', -a_).mv(x + T[1] * .20, .66, z - T[0] * .20); q += [both([u]), both([u.rot('z', 180).sc(-1, 1, 1)]).mv(0, 13.0, 0)]
    ps = (3.45, 6.23, 9.01, 11.74); xw = 2.75; w = []                                       # ---- red wooden box with glass flowers
    for a, b in zip(ps[:-1], ps[1:]):
        c = (a + b) / 2; zt = topline(bz(c), xw) - .13; L = b - a - .22; w.append(box(.10, b - a + .02, zt - F0, 0, 'paint').tint(RD * .92).mv(xw - .05, c, (zt + F0) / 2))
        for z0, z1 in ((6.02, 6.98), (7.08, 8.04)):
            for yy, ww in ((-L * .39, L * .22), (0, L * .52), (L * .39, L * .22)): w.append(glasspanel(st, ww, z1 - z0, g, RD, GT).rot('z', 90).mv(xw + .004, c + yy, (z0 + z1) / 2))
        w += [box(.06, L + .1, .09, .012, 'paint').tint(RD * 1.1).mv(xw + .015, c, z) for z in (5.98, 7.03, 8.10)]
        if zt > 9: w.append(glasspanel(st, L * .5, .7, g, RD * .9, np.array(GT) * .6, 1, .07).rot('z', 90).mv(xw + .004, c, 8.60))
    for yy in ps: zt = topline(bz(yy), xw) - .12; w += [box(.10, .20, zt - F0, .015, 'paint', grain=2).tint(RD * 1.1).mv(xw + .02, yy, (zt + F0) / 2), glassflower(st, .10, (.5, .9, 1.7), 8, GT).rot('z', 90).mv(xw + .075, yy, 7.03), bk.mv(xw + .07, yy, topline(bz(yy), xw + .38) - .16)]
    q.append(both(w)); rb = [prism(underroof(C2, -xw, xw, F0, .13), .10, .005, 'paint').tint(RD).mv(0, .05, 0)]
    for z0, z1, xs_ in ((6.02, 6.98, ((-2.02, 1.10), (-1.02, .62), (-.34, .62), (.34, .62), (1.02, .62), (2.02, 1.10))), (7.08, 8.04, ((-2.02, 1.10), (-.98, .70), (-.33, .52), (.33, .52), (.98, .70), (2.02, 1.10))), (8.14, 9.0, ((-.95, .72), (-.30, .50), (.30, .50), (.95, .72))), (9.10, 9.72, ((-.45, .80), (.45, .80)))): rb += [glasspanel(st, ww, z1 - z0, g, RD, GT, 1, .12).mv(x, -.004, (z0 + z1) / 2) for x, ww in xs_] + [box(2 * abs(xs_[0][0]) + xs_[0][1] + .1, .06, .08, .012, 'paint').tint(RD * 1.15).mv(0, -.02, z1 + .05)]
    rb += [glassflower(st, .055, c, 6, GT).mv(x, -.012, z) for z, n, dx, c in ((9.95, 5, .28, (1.6, 1.4, .4)), (10.25, 5, .22, (.5, .9, 1.7)), (10.55, 3, .24, (.6, 1.4, .8)), (10.90, 1, 0, (1.6, 1.4, .4))) for x in (np.arange(n) - (n - 1) / 2) * dx]; q.append(join(rb).rot('z', 180).mv(0, 11.84, 0))
    q.append(join([prism(underroof(C0, -xw, xw, F0, .13), .10, .005, 'paint').tint(RD * .8).mv(0, .05, 0), box(1.0, .04, 2.0, 0, 'teakdark').tint((.3, .2, .2)).mv(0, -.02, F0 + 1.05)] + [glasspanel(st, .8, 1.5, g, RD, GT).mv(x, -.004, F0 + 1.0) for x in (-2.1, -1.15, 1.15, 2.1)]).mv(0, 3.40, 0)); q.append(prism(underroof(C1, -xw, xw, 8.4, .16), .08, .004, 'paint').tint(RD * .7).mv(0, 3.95, 0)); o.append(join(q))
    Wt = st.pick((.97, .87, .81), (.8, .74, .68), (1, 1, 1)); tp = [(.12, 0), (.12, .22), (.04, .30), (0, .34), (0, 1.10), (.05, 1.13), (.05, 1.20), (.10, 1.24), (.14, 1.32), (.14, 1.60), (.10, T0)]; xt, ya, yb = 4.85, -3.75, 14.4; M = [flatmould(xt, ya, yb, tp, 'whitelime', Wt), box(2 * xt, yb - ya, .02, 0, 'concrete').mv(0, (ya + yb) / 2, .012), box(2 * xt - .2, yb - ya - .2, .04, .005, 'paver').tint((.80, .62, .50)).mv(0, (ya + yb) / 2, T0 + .005)]          # ---- terrace with two stairs
    M += [bigstep(st, 1.75, T0, 1.75, 9, y0=ya - 1.75), bigstep(st, 1.75, T0, 1.75, 9).rot('z', 180).mv(0, yb + 1.75, 0)]; ck = [(-2.0, 0), (.35, 0), (.35, 2.12), (.05, 2.10), (-.35, 1.86), (-.75, 1.42), (-1.15, .98), (-1.55, .70), (-2.0, .62)]; xk = 1.06
    P = [(xk, .30, 2.24), (xk, .02, 2.22), (xk, -.38, 1.98), (xk, -.78, 1.54), (xk, -1.18, 1.10), (xk, -1.56, .84), (xk, -1.90, .80), (xk, -2.08, 1.04), (xk, -2.06, 1.32), (xk, -2.12, 1.52)]; n1 = K.naga(st, P, .165, 'plaster', .70, crest=False, vox=.021, tint=GY, belly=None, crestm='plaster', scale=.09, taper=[.75, 1.0, 1.1, 1.1, 1.0, .9])
    n1 = old(n1, 25, .92); cone = lathe(sum([[(.24 - .035 * i, .10 * i), (.25 - .035 * i, .05 + .10 * i), (.215 - .035 * i, .095 + .10 * i)] for i in range(6)], []) + [(.004, .64)], (14, 9, 9)[st.lod], 'plaster').tint(GY).mv(xk, .30, 2.10); q = join([n1, old(cone, 26, .8), stained(box(.62, .66, .56, .03, 'whitelime').tint(np.array(Wt) * .9).mv(xk, -1.98, .28), 0, .6, 5, .5), prism(ck, .30, .02, 'whitelime').rot('z', 90).tint(Wt).mv(xk, 0, 0)]); M.append(both([q]).mv(0, ya, 0))
    bud = catmull(A2((0, 0), (.30, .06), (.40, .34), (.30, .66), (.10, .96), (.0, 1.16), (-.10, .92), (-.26, .62), (-.36, .32), (-.26, .06)), 3); th = np.linspace(0, 3.2 * np.pi, 26); sp = np.c_[np.cos(th), np.sin(th)] * np.linspace(.24, .03, 26)[:, None] + [0, .36]; bd = join([prism(bud, .28, .04, 'whitelime').tint(Wt)] + ([sweep(np.c_[sp[:, 0], np.full(26, s * .15), sp[:, 1]], rect(.045, .05, .01), 'whitelime', up=(0, -1, 0)).tint(Wt) for s in (1, -1)] if st.lod < 2 else [])); q = join([prism(ck, .30, .02, 'whitelime').rot('z', 90).tint(Wt), bd.rot('z', 90).mv(0, -1.70, .62), box(.46, .70, .62, .03, 'whitelime').tint(Wt).mv(0, -1.75, .31)]).mv(xk, 0, 0); M.append(both([q]).rot('z', 180).mv(0, yb, 0)); o.append(stained(join(M), 0, T0, 15, st.pick(.16, .5, 0)))
    if H_: o.append(lantern(st, .5, True).mv(0, 1.35, 7.45))
    return join(o).mv(0, -5.3, 0)
# ================================================================== 6. Wat Phra Singh, the great chedi
"""Read from Commons: "(2022) วัดพระสิงห์วรมหาวิหาร … (14)", "(2020) … (5)", "Chedi - Wat Phra Singh-Lower part East view", "Golden Bricks at the Chedi of Wat Phra Singh-1…4", "Wat Phra Sing,
Chiang Mai (48108373948)", "Храм Пхра-Сингх (20260429093432 / 443)", "ช้างประดับฐานพระธาตุวัดพระสิงห์". Four photos solved together (1 to 4 px in 1280); scale from a man and from the eye height.
- terrace 18.8 m square, 1.75 m high, white, a yellow cloth hung round its edge; white rail with turned balusters 1.35 m high round it, 23.4 m square
- plain gold cube 15 m wide and 4.3 m high, no mouldings at all: brass plates of 33 x 30 cm whose seams show as broken ridges; rows of small beaten lozenge flowers, large and small by turns
- ONE golden elephant in the middle of every side, only head and forelegs out of the wall, 2.3 m, trunk straight down on a little stepped stool, long tusks, small crumpled ears
- three plain round drums, 14, 12.6 and 11.2 m across, each as tall as a man; a convex shoulder
- three rings (8.7, 6.6, 5.1 m), each a sharp fluted lip under a full round shoulder; bell only 4.2 m wide; square throne with gold leaf work; ringed cone, smooth cone, small crown; 31.9 m high
- four small gold chedis stand on the axes, 15.5 m from the middle, three kinds: arched niches and a wide bell; niches with leaf crowns and rows of leaves; plain body with three drums. Their niches hold flowers here
- gold parasol post with three drum tiers at every corner of the rail; a rack of bells outside"""
GO, GB = 'gilt', 'goldbrick'
def polish(k=1.): return tuple(np.array(B_ST[0] == 'H' and (.62, .58, .50) or (1.0, 1.0, 1.0)) * k)
def lozenge(st, r, half=0):
    """beaten flower in a diamond plate, faces -y; half 1: only the upper half, -1: the lower half"""
    key = ('loz', half, st.lod)
    if key not in _C:
        Q = A2((1, 0), (0, 1), (-1, 0), (0, -1)); o = []
        for i in range(4):
            a, b = Q[i], Q[(i + 1) % 4]
            if half and (a + b)[1] * half < 0: continue
            if st.lod: o.append(Part(np.array([(a[0], -.02, a[1]), (b[0], -.02, b[1]), (0, -.16, 0)]), np.array([(0, 1, 2, -1)]), m=mid('goldemboss'))); continue
            v = np.array([(*(a * 1.0), 0), (*(b * 1.0), 0), (*(b * .97), .06), (*(a * .97), .06), (*(a * .90), .05), (*(b * .90), .05), (0, 0, .055)]); v = np.c_[v[:, 0], -v[:, 2], v[:, 1]]; o.append(Part(v, np.array([(0, 1, 2, 3), (3, 2, 5, 4), (4, 5, 6, -1)]), m=mid('goldemboss')))
            c, d = a, (a + b) / 2                                                # a petal to the corner and a lobe to the side
            for p, L, w, h in ((c, .74, .30, .19), (d, .84, .30, .15)):
                if half and p[1] * half < -.1: continue
                n = A2(-p[1], p[0]) / np.hypot(*p); e = p / np.hypot(*p) * (L if p is c else L * .74); P = [(0, 0, .05), (*(e * .6 + n * w * .55), .05), (*e, .05), (*(e * .6 - n * w * .55), .05), (*(e * .55), h)]; P = np.array(P); P = np.c_[P[:, 0], -P[:, 2], P[:, 1]]; o.append(Part(P, np.array([(0, 1, 4, -1), (1, 2, 4, -1), (2, 3, 4, -1), (3, 0, 4, -1)]), m=mid('goldemboss')))
        if not st.lod: o.append(lathe([(.17, 0), (.14, .20), (.002, .27)], 9, GO, cap=False).rot('x', 90))
        _C[key] = join([orientto(boxuv(x), (0, -1, 0)) if len(x.v) < 9 else x for x in o])
    p = _C[key]; return p.sc(r)
def leafrow(P, h, w, m=GO, tint=(1, 1, 1), lean=0., closed=True):
    """row of upright leaves along the level line P (k,3), counter-clockwise seen from above; negative h hangs"""
    P = np.asarray(P, float); Q = np.r_[P, P[:1]] if closed else P; d = np.linalg.norm(np.diff(Q, axis=0), axis=1); o = [[], []]
    for a, b, l in zip(Q[:-1], Q[1:], d):
        n = max(1, round(l / w)) if l > w * .5 else 0
        if n: t = (np.arange(n) + .5)[:, None] / n; o[0].append(a + (b - a) * t); o[1].append(np.full(n, math.degrees(math.atan2(b[1] - a[1], b[0] - a[0]))))
    if not o[0]: return Part()
    v = np.array([(-.5 * w, 0, 0), (.5 * w, 0, 0), (.34 * w, 0, .5 * h), (0, 0, h), (-.34 * w, 0, .5 * h), (0, -.30 * w, .30 * h), (0, .22 * w, .30 * h)]); v[:, 1] -= lean * np.abs(v[:, 2]); F = np.array([(0, 1, 5, -1), (1, 2, 5, -1), (2, 3, 5, -1), (3, 4, 5, -1), (4, 0, 5, -1), (1, 0, 6, -1), (2, 1, 6, -1), (3, 2, 6, -1), (4, 3, 6, -1), (0, 4, 6, -1)])
    if h < 0: F = F[:, [1, 0, 2, 3]]
    return arr(boxuv(Part(v, F, m=mid(m))), rots('z', np.concatenate(o[1])), np.concatenate(o[0])).tint(tint)
ringp = lambda r, z, n=40: np.c_[np.cos(np.arange(n) * 2 * np.pi / n) * r, np.sin(np.arange(n) * 2 * np.pi / n) * r, np.full(n, z)]
def goldelephant(st, H=2.3, tint=(1, 1, 1)):
    """forepart of the gilded elephant, wall at y=0, looks to -y; H to the top of the head"""
    key = ('gel', st.lod, st.k)
    if key not in _C:
        B = [(D.chain([(0, .10, .60), (0, -.20, .60), (0, -.36, .585)], [.215, .225, .20]), .03), (D.ell((0, -.40, .50), (.19, .13, .21)), .07), (D.ell((0, -.56, .77), (.150, .165, .165)), .08), (D.ell((0, -.535, .895), (.085, .085, .055)), .05), (D.ell((0, -.665, .70), (.10, .09, .13)), .05),
             (D.chain([(0, -.70, .70), (0, -.775, .58), (0, -.79, .42), (0, -.775, .27), (0, -.79, .155), (0, -.835, .135)], [.090, .070, .056, .047, .040, .030]), .04)]
        X = [(D.chain([(.115, -.30, .50), (.120, -.335, .30), (.120, -.34, .07)], [.100, .080, .074]), .05), (D.chain([(.120, -.345, .055), (.120, -.35, .02)], [.094, .098]), .02), (D.chain([(.075, -.665, .655), (.095, -.735, .605)], [.046, .034]), .03), (D.ell((.052, -.58, .915), (.062, .080, .050)), .04), (D.ell((.112, -.655, .795), (.030, .026, .020)), .015)]
        ear = D.chain([(.150, -.50, .86), (.225, -.45, .80), (.245, -.44, .68), (.190, -.47, .58)], [.050, .088, .080, .035], (nz(np.array([.50, -.86, .05])), 4.)); f, h = D.U(B, .05), D.U(X, .04)
        def fn(p):
            q = np.stack([np.abs(p[:, 0]), p[:, 1], p[:, 2]], 1); d = D.smin(f(p), h(q), .035); s = np.clip((.62 - p[:, 2]) * 6, 0, 1) * np.clip((p[:, 2] - .36) * 8, 0, 1) * np.clip((-.38 - p[:, 1]) * 14, 0, 1) * np.clip((.10 - np.abs(p[:, 0])) * 14, 0, 1)
            d = d + np.sin(p[:, 2] * 105 + np.abs(p[:, 0]) * -60) * .0045 * s; e = ear(q) + np.sin(q[:, 2] * 62 + q[:, 0] * 40) * .005; return np.maximum(D.smin(d, e, .02), p[:, 1] - .02)
        o = [D.mesh(fn, (-.38, -.90, -.02), (.38, .06, 1.0), (.0135, .028, .05)[st.lod], GO, .3)]
        for s in (1, -1):
            o.append(horn(np.array([(s * .088, -.70, .625), (s * .118, -.82, .600), (s * .130, -.95, .628), (s * .122, -1.05, .672)]), np.array([.030, .027, .019, .003]), GO, 1., 10))
            if not st.lod: o.append(lathe([(.017, 0), (.012, .008), (.001, .011)], 8, 'steel', cap=False).tint((.12, .10, .09)).rot('x', 90).rot('z', s * 52).mv(s * .136, -.668, .795))
        o.append(box(.52, .40, .045, .004, GB, True).mv(0, -.36, -.045)); zz = 0                       # its low plinth and the stool under the trunk
        for w, h in ((.22, .030), (.185, .022), (.155, .034), (.185, .022), (.215, .020)): o.append(box(w, w, h, .003, GB, True).mv(0, -.83, zz - .045)); zz += h
        _C[key] = join(o).mv(0, 0, .045)
    return _C[key].sc(H).tint(tint)
def parasolpost(st, h=3.55, gt=(1, 1, 1)):
    """gold post with three drum tiers fringed with leaves, octagonal cup, ringed stem and a five-tier crown of dark pierced metal"""
    n = st.n(28, 10); o = [lathe([(.30, 0), (.30, .10), (.22, .16), (.20, .30), (.17, .34), (.165, h - .55), (.20, h - .53), (.20, h - .44), (.17, h - .42), (.19, h - .25), (.27, h - .04)], n, GO), lathe([(.175, 1.6), (.19, 1.62), (.19, 1.70), (.175, 1.72)], n, GO, cap=False)]; z = h
    for r, k in ((.55, .44), (.42, .34), (.31, .30)):
        o.append(lathe([(.10, z), (r, z), (r + .015, z + .02), (r, z + .04), (r - .015, z + k - .04), (r + .01, z + k - .02), (r - .005, z + k), (.10, z + k + .03)], n, GO, cap=False))
        if st.lod < 2: k_ = (40, 18)[st.lod]; o += [leafrow(ringp(r + .012, z + .015, k_), -.11, 2 * np.pi * r / k_ * .98, GO, .9), leafrow(ringp(r + .005, z + k - .015, k_), .085, 2 * np.pi * r / k_ * .98, GO, .9)]
        z += k + .07
    o += [loft([(.10, z), (.13, z + .08), (.24, z + .16), (.24, z + .24), (.12, z + .30)], 'oct', m=GO, r=.004)]; z += .28; o.append(lathe([q for i in range(6) for q in ((.085 - .008 * i, z + .10 * i), (.105 - .009 * i, z + .10 * i + .035), (.085 - .008 * i, z + .10 * i + .085))] + [(.030, z + .75), (.026, z + 1.95), (.012, z + 2.25), (.001, z + 2.45)], max(9, n // 2), GO)); z += .92
    for i, r in enumerate((.17, .135, .105, .08, .055)):
        q = 10; o.append(lathe([(r * .8, z + .02), (r, z), (r, z + .05), (r * .55, z + .14), (.02, z + .17)], max(9, n // 2), 'oldbronze', cap=False).tint((1.1, .9, .7)))
        if not st.lod: o.append(leafrow(ringp(r, z + .01, q), -.075, 2 * np.pi * r / q, 'oldbronze', (1.1, .9, .7), .5))
        z += .23
    return join(o).tint(gt)
def spire_(st, r, z, h, n, rings_=12, m=GO, crownr=None):
    """ringed cone, smooth cone and a small tiered crown. r foot radius, z foot height, h whole height"""
    a = z + h * .355; b = z + h * .60; k = (rings_, max(4, rings_ // 2), 2)[st.lod]; o = []
    for i in range(k): zz = z + (a - z) * i / k; d = (a - z) / k; q = r * (1 - .44 * i / k); o += [(q * .92, zz), (q, zz + d * .16), (q, zz + d * .60), (q * .90, zz + d * .74)]
    o += [(r * .56, a), (r * .50, a + h * .012), (r * .29, b)]; c = crownr or r * .50; o += [(c * .8, b + .01 * h), (c, b + .018 * h), (c, b + .035 * h), (c * .72, b + .05 * h)]; f = 6; y0 = b + .05 * h; y1 = z + h * .93
    for i in range(f): zz = y0 + (y1 - y0) * i / f; d = (y1 - y0) / f; q = c * .78 * (1 - i / f) ** 1.1 + .012; o += [(q * .55, zz + d * .06), (q, zz + d * .22), (q, zz + d * .42), (q * .5, zz + d * .8)]
    o += [(.010, y1 + .01), (.007, z + h * .985), (.001, z + h)]; p = [lathe(o, n, m, cap=False)]
    if st.lod < 2: p.append(leafrow(ringp(c, b + .034 * h, 14), h * .022, 2 * np.pi * c / 14, m, (1, 1, 1), .4))
    return join(p)
def wrinkled(st, p, amp=.012, f=.8, seed=0):
    """the soft dents of thin metal over old masonry"""
    k = amp * st.pick(1, 2.4, 0); return p.cp(v=p.v + normals(p) * (vnoise(p.v, f, seed, 3) * k)[:, None])
def drum(st, r, z0, z1, n, seed, edge=.07):
    s = (.33, .8, 9)[st.lod]; k = max(1, int((z1 - z0 - edge) / s)); return wrinkled(st, lathe([(r, z) for z in np.linspace(z0, z1 - edge, k + 1)] + [(r - edge * .3, z1 - edge * .3), (r - edge, z1), (r - .9, z1 + .10)], n, GB, cap=False), .022, .9, seed)
def blocks(st, rows, m=GB, seed=0, cut=0.):
    """square tiers, rows of (half width, z). cut: steps cut into the corners (depth of one step)"""
    return wrinkled(st, loft(rows, 'redent', step=cut, n=3, m=m, r=.0) if cut and st.lod < 2 else loft(rows, 'square', b=.012 * st.bev, m=m, r=0., seg=(.45, None, None)[st.lod]), .007, 1.2, seed)
def nicheflower(st, h, lit=False):
    """what stands in the niches here: a vase of lotus, or in the ruin an oil lamp"""
    o = [lathe([(.12, 0), (.13, .03), (.07, .08), (.15, .24), (.17, .34), (.11, .46), (.13, .50)], st.n(16, 8), 'ceramic')]
    if lit: o.append(lathe([(.03, .50), (.05, .56), (.001, .72)], 9, 'glow', cap=False))
    elif not st.lod: o += [arr(leaf(.22, .075, .03, 'bloom', .3, .45, 4).rot('x', 24), rots('z', np.arange(7) * 51.4), np.zeros((7, 3))).tint((1.2, .72, .80)).sc(s).mv(x, y, z) for x, y, z, s in ((0, 0, .66, 1), (-.13, -.02, .58, .8), (.13, .01, .60, .85))] + [cyl(.008, .008, .2, 5, 0, 'leafmat' if 0 else 'cloth').tint((.25, .42, .15)).mv(x, 0, .48) for x in (0, -.12, .12)]
    return join(o)
def niche_(st, w, h, d, kind, gt, lit=False):
    """arched niche on a small gold chedi: frame in front of y=0, dark hollow behind; z=0 is the sill"""
    a = np.linspace(0, np.pi, st.n(13, 5)); r = w / 2; k = 1.0 if kind == 'arch' else 1.5; s = h - r * k; inn = np.r_[A2((r, 0)), np.c_[np.cos(a) * r, s + np.sin(a) ** (1 if kind == 'arch' else 1.25) * r * k], A2((-r, 0))]; m = len(inn); I = lambda y: np.c_[inn[:, 0], np.full(m, y), inn[:, 1]]
    p = grid(np.stack([I(-.10), I(d)], 1), GB).tint((.40, .30, .22)); c = np.r_[I(d)]; o = [orientto(ngon(c, GB), (0, -1, 0)).tint((.30, .20, .14))]; q = p.v[p.f[:, :3]]; nn = np.cross(q[:, 1] - q[:, 0], q[:, 2] - q[:, 0]); cc = q.mean(1); flip = (nn * (A2(0, 0, s * .6) - cc * [1, 0, 1])).sum() < 0
    o.append(p.cp(f=p.f[:, [1, 0, 3, 2]], uv=p.uv[:, [1, 0, 3, 2]]) if flip else p); o.append(sweep(I(-.06), rect(.14, .10, .012), GB, up=(0, -1, 0)).tint(gt))
    for x in (1, -1): o += [box(.16, .20, s + .02, .01, GB, True).mv(x * (r + .13), -.02, 0), box(.24, .28, .06, .01, GO).mv(x * (r + .13), -.04, s + .02), box(.29, .32, .06, .01, GO).mv(x * (r + .13), -.05, s + .10), box(.22, .26, .10, .01, GO, True).mv(x * (r + .13), -.03, 0)]
    if kind == 'arch': b = np.linspace(-.25, np.pi + .25, st.n(17, 7)); R = r + .20; o.append(sweep(np.c_[np.cos(b) * R, np.full(len(b), -.10), s + .10 + np.sin(b) * R * .98], rect(.20, .20, .02), GB, up=(0, -1, 0)))
    elif st.lod < 2:                                                             # crown of beaten leaves like flames round the arch
        n = 9; t = np.linspace(.02, np.pi - .02, n); L = .30 + .34 * np.sin(t) ** 3; o += [rleaf(l, .24, .10, 'goldemboss', 0, .8).rot('y', 90 - math.degrees(q_) if abs(q_ - np.pi / 2) > .01 else 0).mv(math.cos(q_) * (r + .10), -.12, s + .06 + math.sin(q_) * r * k * .98) for q_, l in zip(t, L)]; o += [volute_s(st, i % 2).sc(.16 * (1 if x > 0 else -1), .30, .16).mv(x * (r + .20), -.12, s + .22) for i, x in enumerate((1, -1))]
    o.append(nicheflower(st, h * .5, lit).mv(0, d * .55, 0)); return join(o).tint(gt)
def smallchedi(st, kind, gt=(1, 1, 1), lit=False):
    """the three kinds of small chedi on the axes; stands on z=0, front to -y"""
    g = np.random.default_rng({'A': 1, 'B': 2, 'C': 3}[kind]); n = st.n(48, 12); o = [blocks(st, [(2.85, 0), (2.85, .52), (2.88, .54), (2.88, .60), (2.4, .605)], 'whitelime' if st.k == 'N' else 'limewash')]; lz = []
    face = lambda p: around(p); L = lambda x, z, y, r, h=0: lz.append(lozenge(st, r, h).mv(x, -y, z))
    for x in (-2.0, -.67, .67, 2.0): L(x, .30, 2.885, .115)
    if kind == 'A':
        o.append(blocks(st, [(2.58, .60), (2.58, .90), (2.28, .905), (2.28, 1.18), (2.0, 1.185), (2.0, 1.40), (1.62, 1.66)], seed=1)); o.append(blocks(st, [(1.62, 1.66), (1.62, 1.76), (1.56, 1.78), (1.56, 1.86), (1.64, 1.90), (1.52, 1.98), (1.50, 2.02), (1.50, 2.32), (1.56, 2.36), (1.68, 2.46), (1.68, 2.56), (1.60, 2.58), (1.60, 2.64), (1.44, 2.66)], seed=2))
        o.append(blocks(st, [(1.36, 2.64), (1.36, 4.80)], seed=3)); o.append(blocks(st, [(1.38, 4.66), (1.48, 4.72), (1.48, 4.80), (1.42, 4.82), (1.50, 4.92), (1.50, 5.10), (1.2, 5.13)], seed=4)); z0, z1 = 2.64, 4.70
        o.append(face(join([box(.30, .14, z1 - z0, .012, GB, True).mv(x * 1.27, -1.38, z0) for x in (1, -1)] + [box(.12, .10, z1 - z0, .01, GB, True).mv(x * .98, -1.38, z0) for x in (1, -1)]))); o.append(face(niche_(st, .68, 1.62, .45, 'arch', (1, 1, 1), lit).mv(0, -1.40, 2.68)))
        for x in (-1.02, 1.02): L(x * .97, 3.15, 1.385, .12); L(x * .97, 4.05, 1.385, .12)
        for x in (-1.1, 0, 1.1): L(x, 2.18, 1.53, .12)
        for x in (-1.3, 1.3): L(x, .75, 2.60, .11)
        o.append(loft([(1.32, 5.10), (1.36, 5.14), (1.36, 5.26), (1.24, 5.34), (1.24, 5.44), (1.32, 5.52), (1.32, 5.66), (1.16, 5.70)], 'oct', m=GO, r=.006, b=.01))
        o.append(wrinkled(st, lathe(fillet([(1.10, 5.68), (1.22, 5.72), (1.20, 5.78), (1.02, 5.98), (.90, 6.24), (.83, 6.55), (.79, 6.80), (.70, 6.98), (.56, 7.05)], .05), n, GB, cap=False), .006, 1.5, 3)); r = [(.62, 7.04), (.66, 7.08), (.66, 7.18), (.60, 7.22), (.58, 7.40), (.50, 7.46), (.44, 7.52), (.50, 7.58), (.58, 7.68), (.58, 7.78), (.50, 7.86), (.40, 7.92), (.42, 7.96), (.48, 8.02), (.48, 8.12), (.38, 8.18), (.40, 8.22), (.44, 8.28), (.44, 8.35), (.35, 8.40), (.36, 8.44), (.40, 8.48), (.40, 8.54), (.335, 8.58), (.335, 8.62), (.35, 9.0), (.33, 9.5), (.26, 10.0), (.13, 10.46)]
        o.append(lathe(r, n, GO, cap=False)); lz += [lozenge(st, .26).rot('x', -20).mv(0, -.93, 6.35).rot('z', a) for a in range(0, 360, 90)]; z, f = 10.45, 6; q = []
        for i in range(8): c = .20 * (1 - i / 8) ** 1.1 + .015; q += [(c * .6, z), (c, z + .05), (c, z + .11), (c * .55, z + .17)]; z += .19
        o += [lathe(q + [(.008, z), (.006, 12.15), (.001, 12.2)], max(9, n // 3), GO, cap=False), prism(A2((0, 0), (.20, .05), (.24, .13), (.12, .12), (.02, .16)), .012, 0, GO).mv(0, 0, 11.92)]
        if st.lod < 2: o += [leafrow(ringp(.19, 10.50, 12), .13, .10, GO, .9, .3), leafrow(ringp(.19, 10.62, 12), .13, .09, GO, .9, .3)]
    elif kind == 'B':
        o.append(blocks(st, [(2.35, .60), (2.35, 1.42), (1.95, 1.44)], seed=1)); o.append(blocks(st, [(1.92, 1.43), (1.92, 1.54), (1.80, 1.58), (1.80, 1.66), (1.66, 1.70), (1.66, 1.78), (1.60, 1.80), (1.60, 2.06), (1.68, 2.10), (1.68, 2.18), (1.78, 2.24), (1.78, 2.32), (1.90, 2.38), (1.90, 2.52), (1.62, 2.70)], seed=2, cut=.13))
        o.append(blocks(st, [(1.52, 2.68), (1.52, 4.72)], seed=3, cut=.09)); o.append(blocks(st, [(1.53, 4.50), (1.60, 4.54), (1.60, 4.62), (1.72, 4.70), (1.72, 4.80), (1.36, 5.12)], seed=4, cut=.09)); c = loftline('redent', 1.70, .09, 4.78); o.append(leafrow(c, .20, .13, GO, .95, .25) if st.lod < 2 else Part())
        o.append(face(niche_(st, .64, 1.62, .55, 'leaf', (1, 1, 1), lit).mv(0, -1.56, 2.72)))
        for x in (-.98, .98): L(x, 3.2, 1.525, .12); L(x, 4.1, 1.525, .12)
        for x in (-1.5, -.5, .5, 1.5): L(x, 1.02, 2.36, .12)
        o.append(loft([(1.30, 5.08), (1.38, 5.12), (1.38, 5.20), (1.28, 5.24), (1.28, 5.48), (1.34, 5.52), (1.44, 5.62), (1.44, 5.74), (1.18, 5.94)], 'oct', m=GB, r=.006, b=.01)); o.append(leafrow(loftline('oct', 1.42, 0, 5.73), .17, .12, GO, .95, .25) if st.lod < 2 else Part())
        r = [(1.10, 5.90), (1.10, 6.02), (1.16, 6.06), (1.08, 6.12), (1.08, 6.28), (1.16, 6.34), (1.20, 6.48), (1.14, 6.60), (.92, 6.82), (.76, 6.92), (.76, 7.00), (.82, 7.04), (.76, 7.10), (.76, 7.20), (.84, 7.28), (.86, 7.38), (.80, 7.48), (.62, 7.60), (.60, 7.70), (.68, 7.78), (.70, 7.88), (.64, 7.96), (.56, 7.99)]
        o.append(lathe(r, n, GO, cap=False)); o += [leafrow(ringp(1.10, 6.66, 36), .15, .18, GO, .95, .3), leafrow(ringp(.78, 7.50, 26), .13, .17, GO, .95, .3)] if st.lod < 2 else []
        o.append(wrinkled(st, lathe([(.64, 7.96), (.63, 8.02), (.55, 8.20), (.50, 8.44), (.46, 8.70), (.38, 8.92), (.24, 9.05), (.18, 9.08), (.20, 9.14), (.27, 9.20), (.37, 9.28), (.38, 9.36), (.28, 9.44), (.25, 9.48)], n, GO, cap=False), .004, 2., 5)); o.append(leafrow(ringp(.415, 8.80, 8), -.26, .24, GO, .9, .32) if st.lod < 2 else Part()); o.append(spire_(st, .25, 9.46, 4.6, max(9, n // 2), 9, crownr=.22))
    else:
        o.append(blocks(st, [(2.60, .60), (2.60, 1.02), (2.30, 1.03), (2.30, 1.40), (2.22, 1.42), (2.22, 1.62), (1.72, 2.02), (1.62, 2.06)], seed=1, cut=.12))
        body = [(1.56, 2.05), (1.56, 2.14), (1.66, 2.18), (1.66, 2.26), (1.56, 2.32), (1.50, 2.40), (1.50, 3.10), (1.56, 3.16), (1.66, 3.22), (1.66, 3.30), (1.56, 3.36), (1.50, 3.44), (1.50, 4.10), (1.56, 4.16), (1.66, 4.22), (1.66, 4.30), (1.56, 4.36), (1.53, 4.42), (1.53, 4.52), (1.62, 4.60), (1.62, 4.70), (1.72, 4.78), (1.72, 4.90), (1.80, 4.96), (1.80, 5.10), (1.5, 5.15)]
        o.append(blocks(st, body, seed=2, cut=.16)); [L(x, z, 1.505, .125) for z in (2.75, 3.78) for x in (-.72, 0, .72)]; [lz.append(lozenge(st, .11).mv(0, -.0, 0).mv(1.20, -1.345, z)) for z in (2.75, 3.78)]
        for i, (a, z0, z1) in enumerate(((1.60, 5.10, 5.92), (1.30, 5.90, 6.55), (1.01, 6.53, 7.05))): o.append(drum(st, a, z0, z1, n, 7 + i, .05).mv(0, 0, 0)); lz += [lozenge(st, .115).mv(0, -a - .005, (z0 + z1) / 2 + .02).rot('z', 30 + i * 22 + k * 60) for k in range(6)]
        r = [(1.0, 7.05), (.92, 7.10), (.76, 7.24), (.68, 7.28), (.68, 7.33), (.72, 7.36), (.68, 7.39), (.68, 7.44), (.72, 7.47), (.67, 7.50), (.67, 7.58), (.76, 7.66), (.82, 7.76), (.82, 7.86), (.76, 7.94), (.62, 8.08), (.57, 8.14), (.57, 8.22), (.60, 8.26), (.57, 8.29), (.57, 8.38), (.60, 8.42), (.57, 8.45), (.60, 8.54), (.70, 8.64), (.73, 8.74), (.72, 8.84), (.62, 8.94), (.54, 9.00)]
        o.append(lathe(r, n, GO, cap=False)); o.append(wrinkled(st, lathe([(.62, 8.97), (.56, 9.05), (.48, 9.22), (.44, 9.42), (.42, 9.60), (.34, 9.80), (.18, 9.90)], n, GB, cap=False), .004, 2., 5)); lz += [lozenge(st, .10).rot('x', -8).mv(0, -.475, 9.42).rot('z', a) for a in range(0, 360, 90)]
        o.append(loft([(.26, 9.86), (.24, 9.92), (.24, 10.02), (.30, 10.08), (.26, 10.14), (.26, 10.18), (.33, 10.25), (.33, 10.33), (.2, 10.36)], 'square', b=.008, m=GO, r=.004)); o.append(spire_(st, .23, 10.35, 4.35, max(9, n // 2), 9, crownr=.16))
    if lz and st.lod < 2: k = [i for i, q in enumerate(lz) if True]; o.append(join(lz)); o += [join([q for q in lz if abs(q.v[:, 1].min()) > 1.33 and q.v[:, 1].max() < -1.3 and kind != 'x']).rot('z', a) for a in (90, 180, 270)]
    return join(o).tint(gt)
def loftline(kind, r, step, z): s = section(kind, r, .01, step, 3); return np.c_[s, np.full(len(s), z)]
def amber(p, st):
    """polished sheets show their surroundings: pale brass where they face the sky, deep amber low down where trees and halls are mirrored; mouldings in the same metal as the sheets"""
    if st.k == 'S': return p
    v, f = p.v, p.f; g, b = (np.zeros(len(v), bool) for _ in 'ab'); g[f[p.m == mid(GO)].ravel()] = True; g[f[p.m == mid('goldemboss')].ravel()] = True; b[f[p.m == mid(GB)].ravel()] = True; c = p.c.copy(); c[g] *= st.pick((1.02, 1.10, 1.55), (1, 1, 1), 1); n = normals(p)[:, 2]; k = (1 - sstep(5.4, 7.2, v[:, 2])) * (1 - .6 * np.clip(n, 0, 1)) * .72; k = np.clip(k * (1 + 1.5 * vnoise(v * [1, 1, .8], .30, 77, 2)), 0, 1)[:, None] * (g | b)[:, None]; c = c * (1 - k * np.array(st.pick((.30, .44, .66), (.05, .1, .15), 0)))
    if st.k == 'H':                                                            # the gilding is worn off in runs from the ledges down to dull copper
        w = sstep(.06, .46, vnoise(v * [1.15, 1.15, .13], 1., 83, 3)) * np.clip(.62 + .7 * vnoise(v * .35, 1., 84, 2), 0, 1); c = c * (1 - (w * b)[:, None] * [.50, .64, .70]) * (1 - (w * g)[:, None] * [.36, .44, .46])
    # the wall mirrors the backs of the elephants, gold in gold, which would glow red: the backs are a little paler, the wall itself keeps its colour
    a, e = np.abs(v[:, 0]), np.abs(v[:, 1]); sd, r = np.minimum(a, e), np.maximum(a, e); w = (1 - sstep(.9, 1.3, sd)) * (1 - sstep(8.0, 9.0, r)) * sstep(7.545, 7.60, r) * sstep(1.7, 1.8, v[:, 2]) * (1 - sstep(4.4, 4.8, v[:, 2])); return p.cp(c=c * (1 + w[:, None] * g[:, None] * np.array(st.pick((.0, .22, .55), (0, .1, .2), 0))))
@asset('WatPhraSingh_Chedi', 'Old City', 'พระธาตุหลวง วัดพระสิงห์')
def phrachedi(st):
    B_ST[0] = st.k; H = st.k == 'H'; N = st.k == 'N'; W = 'whitelime' if N else 'limewash'; gp = polish(); z0 = 1.75; hw = 7.5; hb = 4.28; n = st.n(112, 20); g = np.random.default_rng(8); o = []; S = (.33, 1.1, 99)[st.lod]
    # paving, terrace and its cloth
    o.append(box(25.2, 25.2, .06, .01, 'paver', True).tint((1.05, .46, .34))); T = [(9.30, .05), (9.42, .06), (9.42, .30), (9.30, .36), (9.30, 1.62), (9.44, 1.64), (9.44, 1.75), (7.3, 1.755)]; tw = loft(T, 'square', b=.012 * st.bev, m=W, r=0, seg=(.6, None, None)[st.lod]); o.append(tw.tint((.86, .85, .82)) if N else tw)
    def cloth(L):
        k = (150, 40, 6)[st.lod]; x = np.linspace(-L, L, k + 1); a = np.arange(5) / 4; X, A = np.meshgrid(x, a, indexing='ij'); f = np.sin(X * 9.4 + 1.4 * np.sin(X * 1.7)) * .018 + np.sin(X * 23 + A * 2) * .006; pin = np.abs(((X + L) / 1.55) % 1 - .5) * 2; sag = (1 - pin ** 2) * .05; low = 1.02 + .035 * np.sin(X * 2.1) + (.30 * np.clip(vnoise(np.stack([X.ravel(), 0 * X.ravel(), 0 * X.ravel()], 1), .5, 3, 2), 0, 1).reshape(X.shape) if H else 0)
        return orientto(grid(np.stack([X, -9.475 - A * .03 - np.abs(f) * (.4 + A), 1.77 - sag * (1 - A) - low * A], -1), 'cloth'), (0, -1, 0)).tint(st.pick((1.20, .78, .10), (.55, .42, .22), (1.3, .8, .15)))
    for i in range(4):
        if not (H and i in (1, 2)): o.append(cloth(9.44).rot('z', 90 * i))
    # white rail
    R = 11.7; fl = .05; rt = (1, 1, 1) if N else (.92, .92, .88)
    for i in range(4):
        q = []
        for j in range(6):
            a, b = -R + 2 * R * j / 6, -R + 2 * R * (j + 1) / 6; q.append(box(.42, .42, 1.34, .02 * st.bev, W, True).mv(a, -R, fl) + box(.50, .50, .07, .015, W, True).mv(a, -R, fl + 1.34))
            if H and (i * 6 + j) in (4, 9, 15, 16): continue
            q.append(box(b - a, .30, .36, .012, W, True).mv((a + b) / 2, -R, fl) + balustrade(st, (a + .2, -R, fl + .36), (b - .2, -R, fl + .36), .98, .30, W))
        o.append(join(q).tint(rt).rot('z', 90 * i))
    # the gold cube
    xs = np.linspace(-hw, hw, max(1, round(2 * hw / S)) + 1); zs = np.linspace(0, hb, max(1, round(hb / S)) + 1); X, Z = np.meshgrid(xs, zs, indexing='ij'); lz = []
    for i in range(4):
        e = np.sin(np.clip((hw - np.abs(X)) / .5, 0, 1) * np.pi / 2) * np.sin(np.clip(np.minimum(Z, hb - Z) / .3, 0, 1) * np.pi / 2); d = vnoise(np.stack([X.ravel(), np.full(X.size, i * 20.), Z.ravel()], 1), .7, 11, 3).reshape(X.shape) * e * st.pick(.030, .085, 0)
        f = grid(np.stack([X, -hw + d, Z + z0], -1), GB, uv=np.stack([X + i * 1.37, Z], -1)); f = orientto(f, (0, -1, 0))
        q = [f]; k = 14
        if st.lod < 2:
            for a in range(k):
                x = (a - (k - 1) / 2) * 1.07
                for b in range(5):
                    if abs(x) < .8 and b in (0, 1, 2) or (H and g.random() < .22): continue
                    r = (.31 if (a + b) % 2 == 0 else .15) if b % 2 == 0 else (.23 if (a + b) % 2 else .15)
                    if st.lod and r < .2: continue
                    q.append(lozenge(st, r, 1 if b == 0 else (-1 if b == 4 else 0)).mv(x, -hw - .012, z0 + (.01 if b == 0 else hb - .01 if b == 4 else hb * b / 4)))
        q.append(goldelephant(st, 2.52).mv(0, -hw + .04, z0)); o.append(join(q).tint(gp).rot('z', 90 * i))
    top = drum(st, 7.0, z0 + hb - .05, 8.02, n, 31); sh = box(2 * hw - .02, 2 * hw - .02, .06, 0, GB).mv(0, 0, z0 + hb - .03); up = [sh, top, drum(st, 6.31, 8.0, 9.46, n, 32), drum(st, 5.59, 9.44, 10.68, n, 33)]
    A = [(5.50, 10.66), (5.50, 10.78), (5.42, 10.95), (5.20, 11.22), (4.94, 11.44), (4.68, 11.64), (4.40, 11.86), (4.16, 12.00)]; up.append(wrinkled(st, lathe(A, n, GB, cap=False), .015, .9, 34))
    A = [(4.16, 11.98), (4.13, 12.06), (4.18, 12.10), (4.27, 12.16), (4.27, 12.24), (4.18, 12.30), (4.12, 12.34)]; up.append(lathe(A, n, GO, cap=False)); up.append(lathe([(4.12, 12.33), (4.09, 12.45), (4.12, 12.58)], n, GB, cap=False))
    A = [(4.12, 12.57), (4.20, 12.60), (4.23, 12.65), (4.17, 12.69), (4.20, 12.73), (4.23, 12.78), (4.16, 12.83), (4.14, 12.92), (4.22, 12.98), (4.34, 13.02), (4.34, 13.08), (4.26, 13.12), (4.26, 13.16), (4.38, 13.21), (4.41, 13.30), (4.38, 13.39), (4.27, 13.43), (4.27, 13.48), (4.36, 13.53), (4.37, 13.60), (4.31, 13.68)]; up.append(lathe(A, n, GO, cap=False))
    up.append(wrinkled(st, lathe([(4.32, 13.67), (4.26, 13.82), (4.11, 14.02), (3.90, 14.24), (3.66, 14.44), (3.40, 14.64), (3.20, 14.76), (3.12, 14.82), (3.09, 14.94)], n, GB, cap=False), .012, 1., 35))
    A = [(3.10, 14.93), (3.19, 14.96), (3.19, 15.01), (3.12, 15.04), (3.12, 15.08), (3.24, 15.12), (3.28, 15.19), (3.24, 15.26), (3.15, 15.29), (3.15, 15.34), (3.26, 15.39), (3.31, 15.48), (3.27, 15.57), (3.17, 15.61), (3.17, 15.66), (3.25, 15.71), (3.26, 15.80), (3.23, 15.90)]; up.append(lathe(A, n, GO, cap=False))
    up.append(wrinkled(st, lathe([(3.24, 15.89), (3.21, 16.05), (3.08, 16.38), (2.88, 16.62), (2.66, 16.82), (2.42, 16.98), (2.32, 17.06), (2.30, 17.28)], n, GB, cap=False), .010, 1.1, 36))
    A = [(2.30, 17.27), (2.36, 17.31), (2.36, 17.38), (2.30, 17.41), (2.31, 17.56), (2.40, 17.62), (2.46, 17.70), (2.42, 17.78), (2.36, 17.81), (2.38, 17.88), (2.52, 17.95), (2.57, 18.07), (2.53, 18.20), (2.42, 18.27), (2.42, 18.33), (2.46, 18.38), (2.46, 18.46), (2.38, 18.54), (2.20, 18.62), (2.10, 18.70)]; up.append(lathe(A, n, GO, cap=False))
    up.append(wrinkled(st, lathe([(2.11, 18.69), (2.09, 18.85), (2.05, 19.15), (2.01, 19.5), (1.98, 19.87), (1.95, 20.2), (1.88, 20.54), (1.76, 20.92), (1.58, 21.24), (1.32, 21.56), (1.05, 21.76), (.80, 21.84)], n, GB, cap=False), .010, 1.2, 37))
    A = [(.74, 21.78), (.74, 21.92), (.68, 21.96), (.68, 22.10), (.76, 22.16), (.76, 22.24), (.86, 22.32), (.86, 22.42), (.70, 22.48), (.70, 22.66), (.86, 22.74), (.86, 22.84), (.76, 22.90), (.76, 22.98), (.70, 23.02), (.70, 23.14), (.80, 23.22), (.80, 23.34), (.5, 23.38)]; up.append(loft(A, 'square', b=.012, m=GO, r=.004, seg=None))
    if st.lod < 2: up += [around(join([volute_s(st, k).sc(.20 * s, .32, .20).mv(s * .30, -.72, z) for s in (1, -1) for k, z in ((0, 22.55), (1, 22.95), (0, 22.12))] + [rleaf(.62, .30, .13, 'goldemboss').mv(0, -.76, 22.40)]))]
    up.append(lathe([(.45, 23.32), (.72, 23.34), (.98, 23.42), (1.05, 23.52), (1.05, 23.74), (1.00, 23.86), (.82, 23.98), (.70, 24.12), (.66, 24.26), (.66, 24.34)], n, GO, cap=False)); up.append(leafrow(ringp(1.03, 23.56, 26), .30, .25, GO, .92, -.35) if st.lod < 2 else Part()); up.append(spire_(st, .66, 24.32, 7.58, max(9, n // 2), 15, crownr=.33))
    up.append(tube(np.array([(.10, 0, 30.6), (.16, 0, 31.2), (.13, 0, 32.1)]), .012, 6, 'steel') if not st.lod else Part())   # lightning rod
    if st.lod < 2:
        for a, z, k, r, f0 in ((7.0, 7.15, 24, .10, 0), (6.31, 8.75, 22, .10, .5), (5.59, 10.05, 20, .10, 0), (4.10, 12.45, 14, .07, 0), (3.93, 14.24, 12, .08, .5), (3.10, 14.86, 12, .06, 0), (2.90, 16.62, 10, .08, .5), (2.30, 17.16, 10, .06, 0), (2.00, 19.75, 8, .24, .5)): up.append(join([lozenge(st, r).rot('x', -math.degrees(.78) if r == .08 else (-3 if r > .2 else 0)).mv(0, -a - .008, z).rot('z', 360. * (i + f0) / k) for i in range(k)]))
    up = join(up)
    o.append(up.tint(gp))
    # the four small chedis, the parasol posts and the rack of bells
    for i, k in enumerate('CBDA'): c = smallchedi(st, 'A' if k == 'D' else k, gp, H and k == 'B'); o.append((c if not (H and k == 'B') else c.rot('y', 1.6)).mv(0, -15.53, 0).rot('z', 90 * i))
    for i in range(4): p = parasolpost(st, gt=np.array(gp) * st.pick((.36, .27, .22), (.6, .6, .6), (1, 1, 1))); o.append((p if not (H and i == 1) else p.rot('x', 7).rot('z', 20)).mv(11.05, -11.05, .05).rot('z', 90 * i))
    bl = lathe(fillet([(.03, .60), (.12, .58), (.17, .50), (.185, .30), (.20, .12), (.235, .02), (.23, 0), (.20, .02), (.17, .12)], .012), st.n(20, 8), 'oldbronze', cap=False); rk = [beam((3.6, -13.6, 1.42), (11.2, -13.6, 1.42), .07, .09, .01, GO)] + [cyl(.045, .045, 1.50, 10, 0, GO).mv(x, -13.6, 0) for x in (3.6, 6.13, 8.67, 11.2)]
    for i in range(12):
        x = 4.0 + i * .61 + (.18 if i > 3 else 0) + (.12 if i > 7 else 0)
        if H and i in (2, 7, 8): continue
        rk += [bl.tint((1.5, 1.25, .85)).mv(x, -13.6, .72), cyl(.012, .012, .10, 6, 0, 'steel').mv(x, -13.6, 1.30)]
    o.append(join(rk)); return amber(join(o), st)
# ================================================================== 3. Wat Phan Tao, the former palace hall (Ho Kham)
"""Read from Commons photos of the category "Wihan Ho Kham Luang, Wat Phan Tao": front three-quarter views in shade and in sun, wide front view by night, rear view, door
close-ups. Four cameras solved together (errors 5 to 40 px in 3840); scale from visitors at the steps.
- 11.2 m wide at the eaves, 27.9 m long, ridges 11.5 / 12.65 / 14.0 m; walls 9.5 m wide, only 3.5 m high at the front: the roof is a big dark tent over a low box
- two slopes a side: 60 degrees, then 41 with a clear hollow; three sections step UP to the middle at both ends (3.1, 3.2 m long), the back is the mirror of the front
- the end of every lower roof runs on 0.6 m under the next one and ends in a white strip
- bargeboard: a flat red-brown plank 0.36 m wide, white line round it, every 0.8 m a hooked drop, white glass flowers of four and five petals
- foot of the board: flat gilt fish-naga, head down, white cheek, flames upward, 1.1 m; gilt only outside, painted brown behind. Finial: fat gilt bulb, small beak, thin horn far forward, 1.5 m
- small flat tiles, bleached grey-brown #6a5540 in the sun, rows 0.14 m; row of small lead birds on the ridge; bells on wires
- walls all framed teak, almost black #3a2e29: posts 2.9 m apart, between them two narrow stacks of sunk panels and a wide one with a window of turned bars; white wall strip and grey moulded plinth
- front: two tall round red-brown posts, dark red door 2.2 x 3.6 m, gilt frieze and an arch of two bows, over it the peacock with silver glass under a gilt spire; gilt frames at two side windows
- back: white wall to 4.8 m with one small window, four rows of panels above it"""
def split_back(p, mat='paint', tint=(.12, .065, .05), lim=.35):
    """paints the faces that look backwards (+y): gilding was only put on the side that is seen"""
    vn = normals(p)[:, 1]; i = np.where(p.f < 0, p.f[:, [2]], p.f); n = vn[i].mean(1) > lim
    if not n.any() or n.all(): return p
    a, b = [Part(p.v, p.f[k], p.uv[k], p.m[k], p.c) for k in (~n, n)]; return join([a, b.mat(mat).cp(c=np.ones_like(b.c) * np.array(tint))])
def tintm(p, m, t):
    """multiplies the tint of one material"""
    k = np.isin(np.arange(len(p.v)), p.f[p.m == mid(m)].ravel()); return p.cp(c=np.where(k[:, None], p.c * np.array(t), p.c))
def flowerglass(st, r=.085, n=5, m='limewash'):
    """flower of white glass petals, faces -y"""
    o = []; a = np.arange(6) * np.pi / 3; q = np.c_[np.sin(a) * r * .30, np.cos(a) * r * .42]
    for i in range(n): f = np.r_[[(0, -.010, 0)], np.c_[q[:, 0], np.zeros(6), q[:, 1]]]; p = boxuv(Part(f, np.array([(0, 1 + k, 1 + (k + 1) % 6, -1) for k in range(6)]), m=mid(m))); o.append(orientto(p, (0, -1, 0)).mv(0, 0, r * .58).rot('y', i * 360 / n))
    return join(o)
def wornleaf(p, m='gilt', seed=0, a=1., to=(.30, .36, .52), f=2.6):
    """old gold leaf: rubbed through to grey-brown wood in cloudy patches, most in the hollows and where rain runs"""
    k = np.isin(np.arange(len(p.v)), p.f[p.m == mid(m)].ravel()); w = vnoise(p.v, f, seed, 3) + .6 * vnoise(p.v * [1, 1, .3], f * 4, seed + 1, 2); w = sstep(-.12, .34, w)[:, None] * a * k[:, None]; return p.cp(c=p.c * (1 - w + w * np.array(to)))
def dampwall(st, w, z0, z1, t, seed, tint):
    """strip of old white wall, centre x=0, front at y=-t/2: cream, damp at the foot, grey runs"""
    if st.lod: return box(w, t, z1 - z0, .01, 'limewash').tint(tint).mv(0, 0, (z0 + z1) / 2)
    q = oldwall(A2((-w / 2, z0), (w / 2, z0), (w / 2, z1), (-w / 2, z1)), t, max(3, int((z1 - z0) / .22))); q = q.mv(0, -(q.v[:, 1].min() + q.v[:, 1].max()) / 2, 0); v = q.v; f = np.clip((z1 - v[:, 2]) / (z1 - z0), 0, 1); n = vnoise(np.c_[v[:, 0] + seed * 3.1, v[:, 1], v[:, 2]] * [1.5, 1, 1.2], 1., seed, 3); k = np.clip((f - .55) * 1.5 + n * .9, 0, 1) * .42 + np.clip(vnoise(np.c_[v[:, 0] * 5 + seed, v[:, 1], v[:, 2] * .5], 1., seed + 3, 2) - .1, 0, 1) * .35; k = np.clip(k * (1.35 if B_ST[0] == 'H' else .42), 0, .8); c = np.array(tint) * (1 - k)[:, None] ** np.array([1., 1.05, 1.12])
    if B_ST[0] == 'H':                                                         # black mould that runs down from the eaves, a thin green film near the ground
        x = v[:, 0] + seed * 5.7; L = .25 + .75 * np.clip(.5 + vnoise(np.c_[x * 1.7, 0 * x, 0 * x], 1., seed + 7, 2), 0, 1); r = sstep(.02, .42, vnoise(np.c_[x * 5.5, 0 * x, f * .5], 1., seed + 8, 3)) * sstep(L, L * .35, f) * .72; g_ = sstep(.75, 0, v[:, 2] - z0) * np.clip(.55 + vnoise(v * [1.4, 1.4, 2.2], 1., seed + 9, 3), 0, 1) * .8; c = c * (1 - r[:, None] * [1., .98, .94]) * (1 - g_[:, None] * [.52, .30, .62])
    return q.mat('whitelime' if B_ST[0] == 'N' else 'limewash').cp(c=c)
def lobeboard(st, cv, w=.36, m='teak', tint=(1, 1, 1), per=.80, t=.07, trim=0., over=.06, line='limewash', lt=(1, 1, 1), flower=True, seed=0, jag=0.):
    """flat painted bargeboard with hooked drops, a white line along its edge and glass flowers; +x side, front looks to -y"""
    cv = np.asarray(cv, float); L = np.r_[0, np.linalg.norm(np.diff(cv, axis=0), axis=1).cumsum()]; S = L[-1] - trim; k = max(1, round(S / per)); tb = np.array([(0, .02), (.12, 0), (.35, 0), (.52, .015), (.62, .06), (.66, .03), (.73, .07), (.79, .15), (.835, .29), (.87, .16), (.93, .07)] if st.lod == 0 else [(0, .0), (.52, .0), (.835, .24), (.93, .06)] if st.lod == 1 else [(0, .05), (.5, .05)])
    s = np.r_[(np.arange(k)[:, None] + tb[None, :, 0]).ravel(), k] / k * S; d = np.r_[np.tile(tb[:, 1], k), .02]; gj = np.random.default_rng(seed + 900); d = d * np.r_[np.repeat(1 - jag * gj.random(k), len(tb)), 1]; s = s + jag * .16 * per * np.sin(s * 2.9 + seed) * np.sin(np.pi * s / S); at = lambda q: np.stack([np.interp(q, L, cv[:, i]) for i in (0, 1)], 1); P = at(s); T = nz(at(s + .06) - at(s - .06)); N = np.stack([-T[:, 1], T[:, 0]], 1); up, lo = P + N * over, P - N * w - np.c_[0 * d, d]; md = P - N * w * .93; g = np.random.default_rng(seed)
    X = lambda q, y: np.c_[q[:, 0], np.full(len(q), y), q[:, 1]]; u = lambda a, b: np.stack([np.c_[s, np.full(len(s), a)], np.c_[s, np.full(len(s), b)]], 1); fr = lambda a, b, y, sg, m_: orientto(grid(np.stack([X(a, y), X(b, y)], 1), m_, u(0, w)), (0, sg, 0))
    o = [join([fr(up, md, -t / 2, -1, m), fr(md, lo, -t / 2, -1, m), fr(up, md, t / 2, 1, m), fr(md, lo, t / 2, 1, m), orientto(grid(np.stack([X(up, -t / 2), X(up, t / 2)], 1), m, u(0, t)), (0, 0, 1)), orientto(grid(np.stack([X(lo, -t / 2), X(lo, t / 2)], 1), m, u(0, t)), (0, 0, -1))]).tint(tint)]
    if st.lod < 2 and line:
        q = nz(np.gradient(lo, axis=0)); nn = np.stack([-q[:, 1], q[:, 0]], 1)
        for a, b in ((lo + nn * .008, lo + nn * .030), (up - N * .012, up - N * .036)): o.append(orientto(grid(np.stack([X(a, -t / 2 - .005), X(b, -t / 2 - .005)], 1), line, u(0, .02)), (0, -1, 0)).tint(lt))
    if flower and not st.lod:
        n = int(S / .40); q = (np.arange(n) + .6) * S / n; q = q[g.random(n) > st.pick(.02 + jag * .7, .5, 0)]; E = nz(at(q + .1) - at(q - .1)); C = at(q) - np.stack([-E[:, 1], E[:, 0]], 1) * (w * .5 - over / 2); i = np.arange(len(q)) % 2 == 0
        for z, pn, r in ((i, 5, .098 - .05 * jag), (~i, 4, .078 - .04 * jag)):
            if z.any(): o.append(arr(flowerglass(st, r, pn), rots('y', g.random(z.sum()) * 90), np.c_[C[z, 0], np.full(z.sum(), -t / 2 - .004), C[z, 1]]).tint(lt))
    return join(o)
def fishnaga(st, H=1.1, m='gilt', tint=(1, 1, 1), white=(1, 1, 1)):
    """foot of the bargeboard at Wat Phan Tao: a flat gilt fish-naga, head down at the end of the board, scaled body, tongues of flame leaning outwards; back painted brown. origin: middle of the board's end"""
    key = ('fish', st.k, st.lod, m)
    if key not in _C:
        n = (12, 7, 5)[st.lod]; k = (5, 3, 1)[st.lod]; o = [horn(np.array([(x, 0, z) for x, z in ((-.14, .0), (.0, -.14), (.15, -.06), (.22, .14), (.22, .36), (.24, .56), (.35, .76), (.43, .93), (.42, 1.08), (.54, 1.27))]), np.array([.10, .15, .175, .17, .15, .125, .085, .052, .030, .004]), m, .42, n, up=(0, 1, 0))]
        if st.lod < 2: o += [blade(P, r, m, .40, k) for P, r in (([(.13, .26), (.07, .48), (.11, .74)], [.085, .062, .003]), ([(.18, .46), (.14, .70), (.24, .97)], [.080, .058, .003]), ([(.27, .62), (.27, .86), (.37, 1.12)], [.070, .050, .003]), ([(.30, .28), (.41, .40), (.43, .60)], [.055, .040, .003]), ([(-.10, .06), (-.13, .20), (-.07, .38)], [.05, .04, .003]))]
        if not st.lod:
            sc = leaf(.105, .092, .022, m, 0, .6, 5).rot('x', 7); T = [(x0 + dx * .085, z0) for (x0, z0), i in zip(((.20, .10), (.215, .175), (.22, .25), (.225, .325), (.23, .40), (.24, .475), (.255, .55)), range(7)) for dx in ((-1.1, 0, 1.1) if i % 2 == 0 else (-.55, .55))]; o.append(arr(sc, None, np.array([(x, -.066 + .1 * abs(x - .22), z) for x, z in T])))
        q = [split_back(join(o))]
        if st.lod < 2: q += [leaf(.15, .062, .02, 'limewash', b, .5, 5).rot('y', a).mv(x, -.070, z) for x, z, a, b in ((.06, -.10, -62, .2), (.14, -.13, -8, 0), (.22, -.06, 34, -.2))] + [lathe([(.030, 0), (.024, .012), (.002, .016)], 8, 'paint', cap=False).rot('x', 90).mv(.10, -.074, .035).tint((.05, .03, .03))]
        _C[key] = join(q)
    return tintm(tintm(_C[key].sc(H / 1.52), m, tint), 'limewash', white)
def swan(st, H=1.45, m='gilt', tint=(1, 1, 1), bell=True):
    """finial of Wat Phan Tao: fat gourd-shaped bulb, small beak, a thin horn that bends far forward (-y); brown behind"""
    k = H / 1.45; P = np.array([(0, .02, -.08), (0, -.02, .02), (0, -.10, .16), (0, -.17, .32), (0, -.27, .50), (0, -.38, .66), (0, -.47, .80), (0, -.62, .98), (0, -.80, 1.14), (0, -.90, 1.30), (0, -.94, 1.45)]) * k; r = np.array([.02, .10, .150, .145, .105, .072, .060, .050, .036, .020, .004]) * k; o = [horn(P, r, m, .92, (16, 8, 5)[st.lod])]
    if st.lod < 2: o.append(horn(np.array([(0, -.43, .80), (0, -.52, .82), (0, -.565, .785)]) * k, np.array([.055, .034, .004]) * k, m, .8, 8))
    q = [tintm(split_back(join(o), 'teak', (.55, .36, .30), .55), m, tint)]
    if st.lod < 2:
        q += [tooth(h, h * .9, .06, 'teakdark', -.7).rot('z', 90).mv(0, y, .0) for y, h in ((.10, .26), (.24, .19), (.38, .14), (.52, .10))]
        if bell: q += [beam((0, -.28, .20), (0, -.62, .22), .012, .012, 0, 'steel'), beam((0, -.62, .22), (0, -.62, .12), .008, .008, 0, 'steel'), lathe([(.046, -.09), (.040, -.05), (.030, -.015), (.008, .0)], 9, 'steel').tint((.5, .46, .36)).mv(0, -.62, .13)]
    return join(q)
def ridgebirds(st, ya, yb, z, step=.44, m='steel', tint=(.62, .64, .64)):
    """row of small lead birds on the ridge"""
    if st.lod: return Part()
    b = A2((-.02, 0), (.02, 0), (.03, .04), (.09, .05), (.13, .10), (.07, .10), (.02, .12), (-.03, .10), (-.05, .16), (-.09, .19), (-.12, .165), (-.08, .15), (-.07, .08), (-.05, .04)); n = max(1, int((yb - ya) / step)); g = np.random.default_rng(int(ya * 10) + 7); k = g.random(n) > st.pick(.03, .4, 0); y = ya + (np.arange(n) + .5) * (yb - ya) / n
    return arr(prism(b * .95, .02, .0, m).rot('z', 90).tint(tint), rots('x', g.normal(size=n) * 5)[k], np.c_[0 * y, y, 0 * y + z][k])
def sunk(st, w, h, fw=.10, d=.06, m='teakdark', tint=(1, 1, 1), field=(1.3, 1.2, 1.12), g=None):
    """sunk panel of a framed teak wall: bevelled frame and a plain board. centre at the origin, wall face at y=0, frame proud towards -y"""
    r = g.random(3) if g is not None else (.5, .5, .5); x, z = w / 2, h / 2; old = r[2] > .80; o = [box(w, .02, h, 0, m, grain=2).tint(np.array(field) * tint * ((.50 + .95 * r[0] ** 1.4) if not old else (1.75, 1.95, 2.25))).mv(0, -.006, 0)]
    if st.lod < 2: q = A2((x - fw / 2, -z + fw / 2), (x - fw / 2, z - fw / 2), (-x + fw / 2, z - fw / 2), (-x + fw / 2, -z + fw / 2)); o.append(frame_(q, -d / 2, fw, d, m, np.array(tint) * (.70 + .5 * r[1]) * ((1.25, 1.35, 1.5) if old else 1), .02))
    if not st.lod: o.append(box(w - fw * 1.3, d * .95, .055, .016, m).tint(np.array(tint) * (.8 + .3 * r[2])).mv(0, -d * .62, z - fw * .55))
    return join(o)
def turned(st, w, h, n, m='teakdark', tint=(1, 1, 1)):
    """window of turned bars, centre at the origin"""
    if st.lod == 2: return box(w, .03, h, 0, m).tint(np.array(tint) * .4)
    k = 5 if not st.lod else 2; r = w / n * .40; pr = [(r * .75, 0)]
    for i in range(k): a = h * i / k; b = h / k; pr += [(r * .55, a + b * .12), (r, a + b * .5), (r * .55, a + b * .88)]
    pr += [(r * .75, h)]; return arr(lathe(pr, 9 if not st.lod else 5, m, cap=False), None, np.c_[(np.arange(n) + .5) * w / n - w / 2, np.zeros((n, 1)), np.full((n, 1), -h / 2)]).tint(tint)
def teakbay(st, w, z0, z1, g, m='teakdark', tint=(1, 1, 1), win=(2.12, 3.0), door=False, mid_=.46):
    """one bay of the framed wall between two posts: narrow stack, wide stack with the window, narrow stack; transom panels above. front at y=0"""
    o = []; a = w * (1 - mid_) / 2; b = w * mid_; zt = min(z1 - .06, z0 + 2.62); zs, zh = win; S = lambda x, p, q, ww: o.append(sunk(st, ww - .02, q - p - .03, m=m, tint=tint, g=g).mv(x, 0, (p + q) / 2))
    for s in (-1, 1):
        cut = np.cumsum([0, .19, .31, .31, .19]) * (zt - z0) + z0
        for p, q in zip(cut[:-1], cut[1:]): S(s * (b / 2 + a / 2), p, q, a)
    if door: o += [box(b - .10, .03, zh - .75, 0, 'teakdark').tint((.12, .09, .09)).mv(0, -.012, (.75 + zh) / 2), frame_(A2((b / 2 - .05, .75), (b / 2 - .05, zh + .02), (-b / 2 + .05, zh + .02), (-b / 2 + .05, .75)), -.045, .10, .10, m, tint, .02)]
    else: S(0, z0, zs - .06, b); o += [box(b - .12, .02, zh - zs, 0, m).tint((.10, .09, .09)).mv(0, -.004, (zs + zh) / 2), turned(st, b - .2, zh - zs - .04, 8, m, np.array(tint) * 1.15).mv(0, -.035, (zs + zh) / 2), frame_(A2((b / 2 - .05, zs - .02), (b / 2 - .05, zh + .02), (-b / 2 + .05, zh + .02), (-b / 2 + .05, zs - .02)), -.045, .09, .09, m, tint, .02)]
    if zt - zh > .35: S(0, zh + .06, zt, b)
    if z1 - zt > .30:
        o.append(box(w, .10, .10, .02, m).tint(tint).mv(0, -.04, zt + .05)); r = z1 - zt - .12; nr = max(1, round(r / .95))
        for i in range(nr):
            p, q = zt + .11 + i * r / nr, zt + .11 + (i + 1) * r / nr
            for x, ww in ((-b / 2 - a / 2, a), (0, b), (b / 2 + a / 2, a)): S(x, p, q, ww)
    return join(o)
def gablerows(st, C, rows, xm, y, g, m='teakdark', tint=(1, 1, 1), n=None, gap=.30, hole=None):
    """panels of a gable in rows: as many as fit under the roof"""
    o = []
    for p, q in rows:
        k = [x for x in np.linspace(0, xm, 120) if topline(C, x) - gap > q]; x1 = min(xm, max(k) if k else 0)
        if x1 < .28: continue
        c = n or max(2, round(2 * x1 / .95)); w = 2 * x1 / c
        for i in range(c):
            x = -x1 + (i + .5) * w
            if not (hole and abs(x) + w * .35 < hole[0] and p < hole[1]): o.append(sunk(st, w - .03, q - p - .03, .11, .07, m, tint, g=g).mv(x, y, (p + q) / 2))
        o.append(box(2 * x1 + .1, .13, .12, .025, m).tint(tint).mv(0, y - .05, q + .03))
    return join(o)
def lotuspost(st, h, r, m='teakdark', tint=(1, 1, 1), ct=(.8, .8, .8)):
    """round post with a carved lotus capital, stands on z=0"""
    n = (24, 12, 7)[st.lod]; o = [lathe([(r * 1.08, 0), (r * 1.08, .10), (r, .14), (r * .97, h * .5), (r * .93, h - .42), (r * 1.0, h - .40), (r * 1.0, h - .35), (r * .94, h - .33), (r * 1.25, h - .04), (r * 1.3, h)], n, m).uvswap().tint(tint)]
    if st.lod < 2: o.append(arr(leaf(.36, 2 * np.pi * r / 10 * .98, .035, 'teakdark', 0, .75, 6).rot('x', 12).mv(0, -r * .97, h - .36), rots('z', np.arange(10) * 36.), np.zeros((10, 3))).tint(ct))
    return join(o)
def peacockgable(st, gt=(1, 1, 1), silver=(1, 1, 1)):
    """gilt pediment over the door of Wat Phan Tao: a peacock with raised wings and open tail of blue, green and amber glass under a flame arch, a lying animal between its feet, spire of five small roofs, two geese at the ends. base at z=0, wall at y=0; 3.4 m wide, 3.55 m high"""
    v = (.016, .032, .06)[st.lod]; o = [box(3.40, .26, .10, .02, 'gilt').mv(0, -.10, .05), box(3.20, .20, .10, .02, 'gilt').mv(0, -.08, .15), box(3.30, .24, .06, .015, 'gilt').mv(0, -.10, .23)]
    e = catmull(A2((1.22, .26), (1.30, .50), (1.10, .72), (.98, 1.00), (.86, 1.24), (.72, 1.52), (.52, 1.78), (.36, 2.02), (.27, 2.16)), 3); poly = np.r_[e, (e * [-1, 1])[::-1]]; o += [prism(poly, .09, .01, 'gilt').tint((.20, .19, .18)).mv(0, -.05, 0), carve(st, poly, -.10, .17, .045, .05, 'gilt', (1, 1, 1), 5, relief=.09, holes=((0, 1.15, .86), (0, .62, .34), (0, 1.60, .50)))]
    if st.lod < 2:
        for s in (1, -1): o.append(sweep(np.c_[e[:, 0] * s, np.full(len(e), -.10), e[:, 1]], rect(.10, .07, .015), 'gilt', up=(0, 1, .01)))
        for i in range(1, len(e) - 1, 2 if not st.lod else 5): o += [blade([(e[i, 0] * s, e[i, 1] - .04), ((e[i, 0] + .11) * s, e[i, 1] + .03), ((e[i, 0] + .10) * s, e[i, 1] + .26)], [.055, .050, .003], 'gilt', .5, 3).mv(0, -.09, 0) for s in (1, -1)]
    z = 2.12                                                                   # spire: small stacked roofs with flame corners
    for w, h in ((.66, .24), (.54, .22), (.43, .20), (.33, .18), (.24, .16)):
        o += [box(w * .72, .16, h * .62, .01, 'gilt').mv(0, -.10, z + h * .31), box(w, .24, h * .16, .012, 'gilt').mv(0, -.10, z + h * .70), box(w * .82, .20, h * .14, .012, 'gilt').mv(0, -.10, z + h * .86)]
        if st.lod < 2: o += [tooth(h * .85, h * .55, .05, 'gilt', .3 * s).mv(s * w * .42, -.14, z + h * .72) for s in (1, -1)] + ([tooth(h * .55, h * .5, .05, 'gilt', 0).mv(0, -.20, z + h * .76)] if not st.lod else [])
        z += h
    o.append(lathe([(.09, 0), (.07, .05), (.085, .09), (.04, .16), (.05, .20), (.018, .30), (.002, .46)], (12, 9, 9)[st.lod], 'gilt').mv(0, -.10, z)); q = [join(o).tint(gt)]
    GL = {k: np.array(c) * silver for k, c in dict(b=(.24, .42, .98), g=(.20, .62, .44), a=(1.30, .70, .18), s=(1.0, 1.06, 1.10), d=(.10, .15, .36)).items()}; Y = lambda p: orientto(p, (0, -1, 0))
    def feather(L, w, col, eye=True):
        """tail feather: gilt vane with a round tip, a plate of glass on it, an eye of amber and blue; stands on z=0, looks to -y"""
        t = np.array([0, .30, .60, .80, .92, .98, 1.]) if not st.lod else np.array([0, .5, .84, 1.]); h = w / 2 * np.interp(t, [0, .30, .60, .80, .92, .98, 1.], [.22, .50, .80, 1., .80, .42, .06]); f = [prism(np.r_[np.c_[h, t * L], np.c_[-h, t * L][::-1]], .03, .007, 'gilt').tint(gt)]; h2 = h - min(.016, w * .13) if w > .05 else h * .7; h2 = np.maximum(h2, .002); z = np.clip(t * L, .03, L - .035)
        f.append(Y(boxuv(grid(np.stack([np.c_[h2 * k, np.full(len(t), -.0165), z] for k in (-1, 1)], 1), 'mirrorsilver')).tint(GL[col])))
        if eye and st.lod < 2:
            for r, y, c in ((.33, -.021, 'a'), (.19, -.025, 'd')): a = np.linspace(0, 2 * np.pi, 9)[:-1] if not st.lod else np.linspace(0, 2 * np.pi, 7)[:-1]; f.append(Y(boxuv(Part(np.c_[np.r_[0, np.cos(a) * w * r], np.full(len(a) + 1, y), .80 * L + np.r_[0, np.sin(a) * w * r * 1.25]], [(0, 1 + q_, 1 + (q_ + 1) % len(a), -1) for q_ in range(len(a))], m=mid('mirrorsilver'))).tint(GL[c])))
        return join(f)
    zc = 1.02; rim = lambda a: next(l for l in np.arange(1.10, .3, -.02) if pdist(np.array([[math.sin(a) * l, zc + math.cos(a) * l]]), poly)[0] > .05); nf = (17, 13, 9)[st.lod]
    for n, sp, k, y, cs in ((nf, 112, 1., -.135, 'bg'), (nf - 5, 92, .70, -.170, 'gb')):                                                     # the open tail: two rows of feathers fill the arch
        if st.lod == 2 and k < 1: continue
        for i, a in enumerate(np.linspace(-sp, sp, n)): L = rim(math.radians(a)) * k; q.append(feather(L, max(2 * L * math.sin(math.radians(sp / (n - 1))) * 1.02, .10), cs[i % 2]).rot('y', a).mv(0, y, zc))
    wg = catmull(A2((.17, .80), (.29, .60), (.44, .72), (.52, .98), (.51, 1.28), (.44, 1.54), (.37, 1.76), (.30, 1.50), (.23, 1.22), (.17, .82)), (3, 2, 1)[st.lod])[:-1]; W_ = [prism(wg, .07, .015, 'gilt').tint(gt).mv(0, -.225, 0)]      # raised wings beside the neck: gilt edge, rows of blue and silver glass scales
    if not st.lod:
        P = np.array([(x + .021 * (r % 2), z) for r, z in enumerate(np.arange(.70, 1.68, .066)) for x in np.arange(.15, .56, .074)]); P = P[pdist(P, wg) > .026]; col = np.array([GL['b'] if z > 1.30 else GL['s'] if (int(z / .066) % 3) else GL['g'] for _, z in P]); W_.append(arr(leaf(.100, .072, .014, 'mirrorsilver', 0, .8, 5), None, np.c_[P[:, 0], np.full(len(P), -.262), P[:, 1] - .035], None, col))
    else: c = wg.mean(0); W_.append(Y(boxuv(Part(np.c_[np.r_[c[0], c[0] + (wg[:, 0] - c[0]) * .82], np.full(len(wg) + 1, -.262), np.r_[c[1], c[1] + (wg[:, 1] - c[1]) * .88]], [(0, 1 + i, 1 + (i + 1) % len(wg), -1) for i in range(len(wg))], m=mid('mirrorsilver')))).tint(GL['b'] * .6 + GL['s'] * .3))
    q.append(both(W_))
    B = D.U([(D.ell((0, -.34, 1.00), (.235, .185, .30)), .05), (D.ell((0, -.35, .86), (.20, .165, .19)), .08)], .06); q.append(D.mesh(B, (-.32, -.60, .60), (.32, -.08, 1.40), v, 'gilt', .4).tint(np.array(gt) * .55))       # egg-shaped body under silver scales with gold lines between them
    N_ = D.U([(D.chain([(0, -.34, 1.20), (0, -.42, 1.36), (0, -.43, 1.52), (0, -.40, 1.68), (0, -.42, 1.80)], [.150, .112, .082, .064, .062]), .05), (D.ell((0, -.44, 1.855), (.072, .092, .072)), .03), (D.chain([(0, -.50, 1.855), (0, -.575, 1.825), (0, -.605, 1.775)], [.036, .024, .006]), .02)], .03); q.append(D.mesh(N_, (-.18, -.64, 1.08), (.18, -.20, 1.96), v, 'gilt', .3).tint(np.array(gt) * 1.15))
    q += [boxuv(D.mesh(D.ell((s * .060, -.475, 1.872), (.017, .022, .017)), (s * .06 - .03, -.51, 1.84), (s * .06 + .03, -.44, 1.90), .010, 'mirrorsilver', .3)).tint(GL['d']) for s in (1, -1)] if not st.lod else []
    for a in ((-46, -23, 0, 23, 46) if not st.lod else (-40, 0, 40)):          # crest: five thin stems with drops of blue glass
        L = .20 - abs(a) * .0008; c, s_ = math.cos(math.radians(a)), math.sin(math.radians(a)); q += [blade([(0, 0), (0, L)], [.010, .007], 'gilt', .8, 3).rot('y', a).mv(0, -.43, 1.91).tint(gt), feather(.115, .062, 'b', False).rot('y', a).mv(s_ * L * .72, -.435, 1.91 + c * L * .72)]
    if st.lod < 2:
        R, t, c = [], [], []                                                   # scales of the breast, tips down, silver with some blue and green
        kr = lambda z_: math.sqrt(max(.03, 1 - ((z_ - .985) / .345) ** 2)); dz = (.052, .10)[st.lod]
        for r in range(12 if not st.lod else 6):
            m_ = 13 if not st.lod else 7; z_ = .675 + r * dz; k = kr(z_ + .085); th = math.degrees(math.asin(np.clip((kr(z_ + .085) - kr(z_ - .01)) * .21 / .095, -.9, .9)))      # each scale lies on the body: hung at its upper end, tip on the row below
            for j_ in range(m_): ph = math.radians(-96 + 192 * (j_ + .5 * (r % 2)) / m_); t.append((.243 * k * math.sin(ph), -.340 - .200 * k * math.cos(ph) - .003, z_ + .085)); R.append(rots('z', math.degrees(ph)) @ rots('x', 180 + th)); h_ = (r * 7 + j_ * 5) % 9; c.append(GL['b'] * .8 + .1 if h_ == 0 else GL['g'] * .7 + .1 if h_ == 4 else GL['s'] * (.80 + .28 * (h_ % 3) / 2))
        q.append(arr(leaf(.100, .078, .014, 'mirrorsilver', 0, .8, 5).sc(*((1,) * 3 if not st.lod else (1.8, 1, 1.7))), np.array(R).reshape(-1, 3, 3), np.array(t), None, np.array(c)))
        leg = lambda s: D.U([(D.chain([(s * .13, -.33, .80), (s * .215, -.33, .60), (s * .205, -.31, .42), (s * .225, -.33, .31)], [.085, .050, .036, .036]), .02), (D.chain([(s * .225, -.33, .30), (s * .24, -.44, .275)], [.036, .024]), .02), (D.chain([(s * .225, -.33, .30), (s * .29, -.40, .275)], [.030, .018]), .02)], .02); q += [D.mesh(leg(s), (min(0, s * .36), -.50, .24), (max(0, s * .36), -.20, .92), v, 'gilt', .4).tint(gt) for s in (1, -1)]
        lion = D.U([(D.chain([(-.115, -.28, .375), (.0, -.30, .39), (.075, -.31, .40)], [.095, .085, .080]), .05), (D.ell((-.125, -.31, .36), (.065, .07, .085)), .04), (D.ell((.085, -.36, .515), (.078, .070, .074)), .04), (D.ell((.085, -.425, .498), (.040, .035, .032)), .02), (D.chain([(.05, -.36, .33), (.04, -.45, .285), (.0, -.48, .28)], [.036, .028, .024]), .02), (D.chain([(.12, -.36, .33), (.135, -.45, .285), (.10, -.49, .28)], [.036, .028, .024]), .02), (D.chain([(-.18, -.30, .33), (-.17, -.40, .29), (-.09, -.43, .285)], [.030, .024, .018]), .02), (D.ell((.035, -.35, .585), (.022, .016, .030)), .015), (D.ell((.135, -.35, .585), (.022, .016, .030)), .015)], .03); q.append(D.mesh(lion, (-.26, -.54, .23), (.21, -.18, .64), v, 'gilt', .3).tint(np.array(gt) * 1.1))       # the animal that lies between its feet, head raised
        bird = D.U([(D.ell((0, -.14, .17), (.13, .075, .085)), .03), (D.chain([(-.09, -.14, .20), (-.16, -.14, .32), (-.12, -.14, .42), (-.17, -.14, .45)], [.055, .035, .034, .012]), .03), (D.chain([(.09, -.14, .19), (.18, -.14, .27), (.14, -.14, .40), (.19, -.14, .50)], [.06, .05, .035, .006]), .03), (D.chain([(0, -.14, .10), (0, -.15, .0)], [.025, .03]), .01)], .02); b = D.mesh(bird, (-.24, -.26, -.02), (.26, -.02, .54), v, 'gilt', .3).tint(gt)
        for s in (1, -1): q.append((b.sc(-1, 1, 1) if s > 0 else b).mv(s * 1.46, 0, .26)); q += [horn(np.array([(s * (.62 + d), -.15, .38), (s * (.56 + d), -.16, .33), (s * (.60 + d), -.17, .27), (s * (.71 + d), -.17, .32), (s * (.73 + d), -.17, .48), (s * (.64 + d), -.17, .70), (s * (.69 + d), -.16, .90 - d * .3), (s * (.63 + d), -.15, 1.06 - d)]), np.array([.012, .036, .056, .076, .084, .066, .042, .003]), 'gilt', .7, 9, up=(0, 1, 0)).tint(gt) for d in (0, .28)] + ([blade([(s * (.70 + d), .56), (s * (.80 + d), .62), (s * (.79 + d), .76)], [.045, .036, .003], 'gilt', .5, 3).mv(0, -.17, 0).tint(gt) for d in (0, .28)] if not st.lod else [])
    return join(q)
def goldwindow(st, gt=(1, 1, 1), wood=(1, 1, 1)):
    """gilt frame of a side window: two turned slender posts, cornice, leaf-shaped pediment of vines. z=0 is the floor, wall at y=0; 1.5 m wide, 3.5 m high"""
    o = [box(1.50, .34, .20, .03, 'teakdark').tint(wood).mv(0, -.14, .10)]; pr = [(.085, 0), (.085, .12), (.060, .17), (.075, .24), (.060, .34), (.045, .42), (.050, 1.05), (.042, 1.62), (.065, 1.70), (.050, 1.78), (.080, 1.98), (.058, 2.04), (.092, 2.16), (.092, 2.24)]
    o += [lathe(pr, (12, 9, 9)[st.lod], 'teakdark', cap=False).tint(np.array(wood) * 1.1).mv(s * .58, -.14, .20) for s in (1, -1)] + [lathe([(.052, z), (.066, z + .012), (.052, z + .03)], 9, 'gilt', cap=False).tint(gt).mv(s * .58, -.14, .20) for s in (1, -1) for z in (.30, .56, .84, 1.06)] + [join([slab(b_, 0, 'teakdark', np.array(wood) * .8, .05), carve(st, b_, -.027, .085, .032, .012, 'gilt', gt, 31, False, .05), frame_(b_, -.03, .018, .03, 'gilt', gt)]).mv(s * .58, -.165, 0) for s in (1, -1) for b_ in (A2((.085, 1.40), (.085, 2.42), (-.085, 2.42), (-.085, 1.40)), A2((.075, .34), (.075, .62), (-.075, .62), (-.075, .34)))] + [box(1.46, .28, .07, .015, 'gilt').tint(gt).mv(0, -.13, 2.46), box(1.36, .22, .07, .015, 'gilt').tint(gt).mv(0, -.11, 2.53)]
    e = catmull(A2((.60, 2.57), (.66, 2.72), (.52, 2.90), (.42, 3.06), (.30, 3.26), (.13, 3.42), (0, 3.56)), 3); poly = np.r_[e, (e[:-1] * [-1, 1])[::-1]]; o += [prism(poly, .06, .008, 'gilt').tint(np.array(gt) * .20).mv(0, -.06, 0), carve(st, poly, -.09, .15, .036, .05, 'gilt', gt, 23, relief=.07), frame_(poly, -.10, .055, .07, 'gilt', gt)]
    if not st.lod:
        o += [tooth(.13, .10, .04, 'gilt', .5 * s).rot('y', s * 38).mv(s * e[i, 0], -.08, e[i, 1]).tint(gt) for i in range(3, len(e) - 1, 2) for s in (1, -1)]; f = catmull(A2((.30, 2.60), (.33, 2.70), (.22, 2.84), (.10, 2.96), (0, 3.08)), 3); o.append(frame_(np.r_[f, (f[:-1] * [-1, 1])[::-1]], -.15, .035, .05, 'gilt', gt)); o += [blade([(s * .56, 2.60), (s * .74, 2.64), (s * .72, 2.80), (s * .78, 2.96)], [.05, .045, .032, .003], 'gilt', .5, 4).mv(0, -.12, 0).tint(gt) for s in (1, -1)]
    return join(o)
def oldleaf(p, m='gilt', seed=71):
    """old gilding: the hollows of the carving hold dirt, the leaf is rubbed through to brown lacquer in spots"""
    f = p.f[p.m == mid(m)]; n = len(p.v)
    if not len(f): return p
    i = np.where(f < 0, f[:, [2]], f); a = i.ravel(); b = np.roll(i, -1, 1).ravel(); k = a != b; a, b = np.r_[a[k], b[k]], np.r_[b[k], a[k]]; w = np.maximum(np.bincount(a, minlength=n), 1); d = p.v[b] - p.v[a]; L = np.stack([np.bincount(a, d[:, q], n) for q in range(3)], 1) / w[:, None]; e = np.bincount(a, np.linalg.norm(d, axis=1), n) / w; h = np.clip((L * normals(p)).sum(1) / np.maximum(e, 1e-5) * 3.5 - .12, 0, 1)
    v = p.v; r = sstep(.16, .46, vnoise(v * 3.1, 1., seed, 3)) * .62; t = .92 + .22 * vnoise(v * .9, 1., seed + 1, 2); g = np.zeros(n, bool); g[f[f >= 0]] = True; c = p.c * (1 - h[:, None] * [.58, .62, .66]) * (1 - r[:, None] * [.52, .62, .70]) * t[:, None]; return p.cp(c=np.where(g[:, None], c, p.c))
def silverwood(p, st):
    """teak that stood outside for a century: from chocolate brown to grey-black, sun-silvered in clouds and on single boards; the pale old gold of this hall"""
    if st.k == 'S': return p
    f = p.f; u = np.zeros(len(p.v), bool); u[f[p.m == mid('teakdark')].ravel()] = True; v = p.v; w = .6 * vnoise(v * [.9, .9, .5], 1., 61, 3) + .5 * vnoise(np.c_[v[:, :2] * 7, v[:, 2] * .8], 1., 62, 2); k = np.clip(1 + 1.1 * w, .55, 2.0) * st.pick(1.12, .95, 1); s = sstep(.10, .55, w)[:, None]; F_ = np.array([.262, .280, .290]); c = p.c.copy(); c[u] = (p.c * F_ * k[:, None] * (1 + s * np.array([.10, .16, .26])))[u]; m = np.where(p.m == mid('teakdark'), mid('greywood'), np.where(p.m == mid('gilt'), mid('palegilt'), p.m)); return p.cp(m=m, c=c)
@asset('WatPhanTao_Viharn', 'Old City', 'หอคำหลวง วิหารวัดพันเตา')
def phantao(st):
    H_ = st.k == 'H'; CR = st.pick((.90, .89, .87), (.80, .77, .68), (1, 1, 1)); GT = st.pick((.86, .82, .76), (.62, .60, .56), (1, 1, 1)); GF = st.pick((1.12, 1.15, 1.50), (.80, .82, .95), (1, 1, 1)); WD = np.array(st.pick((1.25, 1.42, 1.72), (1.7, 1.9, 2.1), (1, 1, 1))); BD = st.pick((.62, .74, .92), (.62, .56, .52), (1, .7, .6)); PT = st.pick((1.55, 1.42, 1.60), (1.7, 1.8, 1.9), (.8, .5, .4)); LT = st.pick((.40, .40, .43), (.40, .40, .38), (1, 1, 1)); teak = 'teakdark'; fl = .75; g = np.random.default_rng(71)
    tiers = [(0, 11.50, 2.83, 6.64, .10), (2.43, 6.27, 5.60, 3.55, .22)]; secs = [(0, 3.12, 0, 1, 0), (3.12, 6.37, 1.15, 1, 0), (6.37, 21.75, 2.47, 1, 1), (21.75, 24.85, 1.15, 0, 1), (24.85, 27.88, 0, 0, 1)]
    def bf(cv, i, j): e = cv[-1]; return join([lobeboard(st, cv, .36, 'greywood', BD, per=.56, lt=LT, seed=i * 5 + j, jag=.55), fishnaga(st, 1.12, 'gilt', GF, LT).mv(e[0] - .04, -.02, e[1] + .05)])
    rf, C = stepped(st, tiers, secs, st.pick((.92, .93, .95), (.80, .80, .78), (.8, .8, .9)), BD, tm='greytile', fw=.075, vg=(.075, .06, st.pick((.74, .76, .78), (.35, .36, .33), (.9, .9, .9))), rt=(.50, .52, .53), wood=(.115, .070, .055), hh=1., open_=(0, 4), xwall=4.75, seed=90, sag=st.sag * .8, barf=bf, chof=lambda i: swan(st, 1.45, 'gilt', GF), soffit=teak, fasc=.24, size=(.155, .142, 0), ridge=(.24, .13), step=.95, lap=.72, flash=st.pick((.74, .76, .78), (.35, .36, .33), (.9, .9, .9)), edge=1.2); C0, C1, C2, C3, C4 = C; o = [rf]
    o += [ridgebirds(st, ya + (.7 if a else .1), yb - (.7 if b else .1), 11.5 + dz + .12) for ya, yb, dz, a, b in secs]
    yw, yr, xw, xc = 1.17, 26.71, 4.75, 2.15; W0 = WD * .80                                       # ---- both ends: framed gable, posts, purlins
    def end(Cx, back):
        q = [prism(underroof(Cx, -xw, xw, fl, .12), .20, .006, teak).tint(W0).mv(0, yw + .10, 0)] if back else [prism(underroof(Cx, a, b, z, .12), .20, .006, teak).tint(W0).mv(0, yw + .10, 0) for a, b, z in ((-xw, -1.06, fl), (1.06, xw, fl), (-1.06, 1.06, 4.34))]; rows = [(4.92, 5.70), (5.80, 6.55), (6.65, 7.40), (7.50, 8.20), (8.30, 8.90)] if back else [(5.30, 6.02), (6.12, 6.84), (6.94, 7.60), (7.70, 8.30), (8.40, 8.94), (9.04, 9.52)]; q.append(gablerows(st, Cx, rows, 1.98, yw, g, teak, WD, 4 if back else None, hole=None if back else (1.15, 7.4)))
        for s in (1, -1):
            q += [lotuspost(st, 6.72 - fl, .17, 'teakdark', PT, WD * .8).mv(s * xc, yw - .10, fl), lotuspost(st, 3.62 - fl, .17, 'teakdark', np.array(PT) * .85, WD * .8).mv(s * xw, yw - .02, fl), box(1.0, .20, .22, .02, teak).tint(PT).mv(s * 2.45, yw - .10, 6.80), box(xw - xc, .16, .13, .02, teak).tint(WD).mv(s * (xw + xc) / 2, yw - .06, 3.80)]
            q += [dampwall(st, 2.45, fl, fl + .50, .10, 11 + s, CR).mv(s * 3.45, yw - .02, 0), box(2.45, .14, .08, .015, teak).tint(WD).mv(s * 3.45, yw - .04, fl + .53)]
            for x in (2.62, 4.28):                                                     # aisle front: narrow stacks beside the window
                for a, b in zip((1.33, 1.86, 2.72, 3.90, 4.62), (1.84, 2.70, 3.72, 4.60, 5.3)):
                    if topline(Cx, x + .3) - .25 > b: q.append(sunk(st, .59, b - a - .03, .10, .06, teak, WD, g=g).mv(s * x, yw, (a + b) / 2))
            q += [sunk(st, 1.0, .50, .10, .06, teak, WD, g=g).mv(s * 3.45, yw, 1.62), box(.72, .02, .86, 0, teak).tint((.10, .09, .09)).mv(s * 3.45, yw - .004, 2.44), turned(st, .70, .86, 8, teak, WD * 1.15).mv(s * 3.45, yw - .035, 2.44), frame_(A2((.40, 1.98), (.40, 2.90), (-.40, 2.90), (-.40, 1.98)) + [s * 3.45, 0], yw - .045, .10, .09, teak, WD, .02)] + ([sunk(st, 1.0, .74, .10, .06, teak, WD, g=g).mv(s * 3.45, yw, 3.34)] if back else [])
            for cv in Cx:
                L = np.r_[0, np.linalg.norm(np.diff(cv, axis=0), axis=1).cumsum()]; T = nz(cv[-1] - cv[0]); a_ = math.degrees(math.atan2(T[1], T[0])); n = max(3, round(L[-1] / .95))
                for k in (np.arange(n) + .8) * L[-1] / n: x, z = np.interp(k, L, cv[:, 0]), np.interp(k, L, cv[:, 1]); q.append(box(.13, yw - .08, .15, .012, teak, grain=1).tint(WD * .9).rot('y', -a_ * s).mv(s * (x + T[1] * .21), .08 + (yw - .08) / 2, z - T[0] * .21))
        return q
    q = end(C0, False); q += [box(4.10, .20, .17, .02, teak).tint(WD).mv(0, yw - .10, 5.06)]; dk = np.array(st.pick((.20, .16, .15), (.24, .22, .20), (.4, .3, .3)))
    q += [box(.06, 2.6, 3.64, 0, teak).tint(dk).mv(s * 1.12, yw + 1.5, fl + 1.82) for s in (1, -1)] + [box(2.3, .06, 3.64, 0, teak).tint(dk * .6).mv(0, yw + 2.82, fl + 1.82), box(2.3, 2.7, .06, 0, teak).tint(dk).mv(0, yw + 1.45, fl + 3.62), box(2.3, 2.7, .06, .0, teak).tint(dk * 2.4).mv(0, yw + 1.45, fl - .02), box(.9, .5, .8, .02, teak).tint(dk * 1.6).mv(0, yw + 2.4, fl + .4)]          # ---- front door
    q += [join([box(1.03, .06, 3.55, .012, teak, grain=2).tint(WD * .72 * k), box(.10, .10, 3.5, .012, teak, grain=2).tint(WD * .8).mv(-s * .46, 0, 0)] + [box(.9, .085, .09, .01, teak).tint(WD * .85).mv(0, 0, z) for z in (-1.6, -.5, .7, 1.6)]).mv(-s * .515, 0, 0).rot('z', s * a_).mv(s * 1.06, yw + .22, fl + .04 + 1.775) for s, k, a_ in ((1, 1., -82), (-1, .92, -74))]
    q += [khong(st, twobow(1.08, 3.98, 3.58, 4.16), 4.37, yw - .17, ch=.02, ground='gilt', gt=np.array(GT) * .18, t=.07, seed=73, rmax=.15, rmin=.032, tint=GT, trim=.05), box(2.16, .08, .34, .008, 'gilt').tint(np.array(GT) * .18).mv(0, yw - .14, 4.60), carve(st, A2((1.06, 4.45), (1.06, 4.75), (-1.06, 4.75), (-1.06, 4.45)), yw - .185, .15, .04, .01, 'gilt', GT, 77, relief=.06), box(2.18, .14, .07, .015, 'gilt').tint(GT).mv(0, yw - .16, 4.42), box(2.18, .14, .07, .015, 'gilt').tint(GT).mv(0, yw - .16, 4.79)]
    for s in (1, -1):
        q += [box(.17, .22, 4.25, .02, teak).tint(WD).mv(s * 1.17, yw - .11, fl + 2.12), dampwall(st, .74, fl, fl + 1.18, .12, 15 + s, CR).mv(s * 1.62, yw - .03, 0), box(.74, .16, .08, .015, teak).tint(WD).mv(s * 1.62, yw - .05, fl + 1.21)] + [sunk(st, .70, b - a, .10, .06, teak, WD, g=g).mv(s * 1.62, yw, (a + b) / 2) for a, b in ((2.02, 2.58), (2.62, 3.92), (3.96, 4.94))]
        b_ = A2((0, 0), (0, -.78), (.05, -.70), (.12, -.36), (.27, 0))[::-1]; q += [join([slab(b_, 0, 'gilt', np.array(GT) * .22, .05), carve(st, b_, -.02, .10, .03, .02, 'gilt', GT, 79, False, .05)]).sc(s, 1, 1).mv(s * 1.27, yw - .14, 4.92), goldwindow(st, GT, WD).mv(s * 3.45, yw - .02, fl)]
    q.append(peacockgable(st, GT, st.pick((1.6, 1.58, 1.5), (.95, .97, .92), (1, 1, 1))).mv(0, yw - .16, 5.15)); o.append(join(q))
    q = end(C4, True); q += [dampwall(st, 4.0, fl, fl + 4.05, .12, 19, CR).mv(0, yw - .02, 0), box(4.1, .16, .12, .02, teak).tint(WD).mv(0, yw - .06, 4.84), box(.50, .03, .95, 0, teak).tint((.08, .08, .08)).mv(.30, yw - .085, 2.12), frame_(A2((.25, 1.65), (.25, 2.60), (-.25, 2.60), (-.25, 1.65)) + [.30, 0], yw - .09, .05, .05, teak, WD, .01)] + [box(.025, .03, .95, .004, 'steel').mv(.30 + x, yw - .11, 2.12) for x in (-.15, -.05, .05, .15)]; o.append(join(q).rot('z', 180).mv(0, yr + yw, 0))
    ps = np.r_[yw + .10, 4.05, 6.93, 6.93 + 2.80 * np.arange(1, 5), 20.95, 23.83, yr - .10]; bz = lambda y: C0 if y < 3.6 else C1 if y < 6.6 else C2 if y < 21.6 else C3 if y < 24.6 else C4                # ---- long walls: nine bays
    br = A2((0, 0), (.0, -.98), (.06, -.92), (.13, -.62), (.27, -.42), (.42, -.24), (.56, -.10), (.62, 0)); c1 = carve(st, br, -.045, .13, .045, .02, teak, WD * 1.3, 83, False, .06); bk = join([slab(br, -.045, teak, WD * .8, .09), c1, c1.sc(-1, 1, 1).rot('z', 180)])
    for s in (1, -1):
        q = []
        for i, (a, b) in enumerate(zip(ps[:-1], ps[1:])):
            c = (a + b) / 2; Cx = bz(c); zt = topline(Cx, xw) - .16; dr = i == 8 and s < 0; q.append(box(.16, b - a + .02, zt - fl, 0, teak).tint(W0).mv(xw - .08, c, (zt + fl) / 2)); q.append(teakbay(st, b - a - .17, 1.62, zt, g, teak, WD, (2.12, 3.0), dr).rot('z', 90).mv(xw, c, 0))
            if not dr: q += [dampwall(st, b - a, fl, fl + .76, .12, 21 + i, CR).rot('z', 90).mv(xw - .03, c, 0), box(.16, b - a, .10, .02, teak).tint(WD).mv(xw - .02, c, 1.56)]
            else: q += [box(.12, .75, .76, .01, 'limewash').mv(xw - .03, c + k * 1.03, fl + .38) for k in (1, -1)] + [box(.42, 1.5, .50, .02, 'concrete').mv(xw + .72, c, .25), box(.42, 1.7, .25, .02, 'concrete').mv(xw + 1.10, c, .125)]
        for y in ps: Cx = bz(y + (.1 if y < 14 else -.1)); zt = topline(Cx, xw) - .14; q += [box(.13, .17, zt - fl, .015, teak, grain=2).tint(np.array(PT) * (.7 + .6 * g.random())).mv(xw + .03, y, (zt + fl) / 2), bk.mv(xw + .09, y, topline(Cx, xw + .62) - .20)]
        for y, Cx, Cy in ((3.30, C1, C0), (6.55, C2, C1), (21.57, C2, C3), (24.67, C3, C4)): z0, z1 = topline(Cy, 5.12) + .02, topline(Cx, 5.12) - .16; q += [box(.11, .11, z1 - z0, .012, teak, grain=2).tint(PT).mv(5.12, y, (z0 + z1) / 2), box(.24, .26, 1.5, .02, teak, grain=2).tint(PT).mv(xw - .05, y + (.12 if y < 14 else -.12), topline(Cx, xw) - .92)]
        q = join(q); o.append(q if s > 0 else q.sc(-1, 1, 1))
    PL = st.pick((.80, .77, .70), (.62, .63, .56), (1, 1, 1)); f = lambda e, z0, z1, b=.03: box(2 * (xw + e), yr - yw + 2 * e, z1 - z0, b, 'concrete').tint(PL).mv(0, (yw + yr) / 2, (z0 + z1) / 2); B = [f(.42, .62, fl), f(.34, .50, .63), f(.24, .30, .52), f(.40, .20, .32, .04), f(.58, 0, .21)]          # ---- moulded plinth, tiled landing, four steps
    B += [box(3.5, 1.35, .10, .02, 'paver').tint((.92, .44, .30)).mv(0, .30, fl - .05)] + [box(3.5 + .10 * i, 1.35 + .34 * i, .155, .02, 'concrete').tint(np.array(PL) * (.95 - .05 * i)).mv(0, .30 - .17 * i, fl - .10 - .162 * (i - .5)) for i in range(1, 5)]; o.append(stained(join(B), 0, fl, 7, st.pick(.45, .7, 0)))
    if H_: o.append(lantern(st, .5, True).mv(0, .55, 5.0))
    B_ST[0] = st.k; return silverwood(oldleaf(wornleaf(whiten(join(o), st.pick((.98, .95, .90), (.86, .86, .8), (1, .98, .94))), 'gilt', 5, st.pick(.45, .9, 0), (.42, .44, .50))), st).mv(0, -13.94, 0)
# ================================================================== 7. Wat Chedi Luang, hall of the city pillar (Inthakhin)
"""Read from Commons: "Chiang Mai City Pillar Shrine.jpg", "… at Wat Chedi Luang.jpg", "Chiang-Mai Thailand Chiang-Mai-City-Pillar-shrine-01.jpg", "… Men only.jpg", "Chiangmai inthakhin2 04.jpg".
Three photos solved together (1 to 9 px in 1280), scale from the eye height of the photographers.
- white cube 7.1 m wide, eaves at 5.85 m, corners dressed with black-and-white stencilled pilasters, a black-and-white frieze and small black panels with white beasts under the eaves
- low hipped skirt roof on the cube (eave 8.3 m square), out of it a small steep gable roof only 4 m long: ridge 10.55 m, ends to the front and the back
- four short porches in a cross, ridge 5.55 m, verge 5.8 m from the middle; steep, concave
- bargeboards BLACK with gold rosettes and a gold comb, each foot ends in a big gold curl; slim gold finials
- gables black with rows of gold stencilled panels; dark brown tiles, broad white mortar bands along ridges, verges and hips, a white comb on the hips, little stone lions at their ends
- three gold spires on red stems on the top ridge, one more on every porch
- dark door openings, narrow red bars in the side walls of the porches
- terrace in the shape of a cross, 1.05 m, moulded white parapet with small arched slots; stairs NOT in line with the doors: beside them, with tall scroll cheeks; grey-green tiles let into the steps; old cannons on white blocks
- kneeling attendants and flame crowns of dark bronze on the posts; a second low wall with quatrefoil holes round one corner
The two statues of rulers in front are left out on purpose."""
def crossmould(P, prof, m, tint=(1, 1, 1), closed=True, step=1.1):
    """moulding along an outline of right angles, P (k,2) counter-clockwise; prof (offset outwards, z). Mitred corners, extra points along the sides for stains"""
    P = np.asarray(P, float); n = len(P); E = [(P[(i + 1) % n] - P[i]) for i in range(n if closed else n - 1)]; N = [A2(e[1], -e[0]) / np.hypot(*e) for e in E]; V = []
    for i in range(n):
        a, b = (N[i - 1] if closed or i else None), (N[i] if i < len(N) else None); V.append(a + b if a is not None and b is not None and abs(a @ b) < .5 else (a if a is not None else b))
    V = np.array(V); pts, vs = [], []; K_ = range(n if closed else n - 1)
    for i in K_: j = (i + 1) % n; k = max(1, int(np.hypot(*E[i]) / step)); t = np.arange(k)[:, None] / k; pts.append(P[i] + (P[j] - P[i]) * t); vs.append(V[i] + (V[j] - V[i]) * t)
    pts.append(P[:1] if closed else P[-1:]); vs.append(V[:1] if closed else V[-1:]); pts, vs = np.concatenate(pts), np.concatenate(vs); L = np.r_[0, np.linalg.norm(np.diff(pts, axis=0), axis=1).cumsum()]; prof = np.asarray(prof, float); S = np.r_[0, np.linalg.norm(np.diff(prof, axis=0), axis=1).cumsum()]; o = []
    for a in range(len(prof) - 1):                                                # sharp edges: every step is a strip of its own
        G = np.stack([np.c_[pts + vs * prof[b, 0], np.full(len(pts), prof[b, 1])] for b in (a, a + 1)], 1); uv = np.stack([np.stack([L, np.full(len(L), S[b])], 1) for b in (a, a + 1)], 1); g = grid(G, m, uv); q = g.v[g.f[0]]; w = np.cross(q[2] - q[0], q[3] - q[1]); d = prof[a + 1] - prof[a]; want = N[0][0] * d[1] * w[0] + N[0][1] * d[1] * w[1] - d[0] * w[2]; o.append(g if want > 0 else g.flip())
    return join(o).tint(tint)
def slot(st, w=.15, h=.36, tint=(.42, .42, .41)):
    """small cusped opening of the parapet with its raised rim, centre at the origin, faces -y"""
    a, b = w / 2, h / 2; r = A2((a * .8, -b * .70), (a, -b * .55), (a * .72, -b * .42), (a * .72, b * .42), (a, b * .55), (a * .8, b * .70), (a * .35, b * .80), (0, b)); P = np.r_[r, A2((-a * .35, b * .80)), (r[:-2] * [-1, 1])[::-1], A2((-a * .35, -b * .80), (0, -b), (a * .35, -b * .80))]
    o = [orientto(ngon(np.c_[P[:, 0], np.full(len(P), -.004), P[:, 1]], 'limewash'), (0, -1, 0)).tint(tint)]
    if not st.lod: o.append(sweep(np.c_[P[:, 0], np.full(len(P), -.004), P[:, 1]], A2((.014, -.012), (.014, .012), (-.014, .012), (-.014, -.012)), 'whitelime', up=(0, -1, 0), closed=True))
    return join(o)
def kneeldeva(st, tint=(1, 1, 1)):
    """thep phanom of dark bronze, 1.0 m with the crown: kneels on both knees and sits on the heels, palms pressed before the chest; tiered chada with ear flares, collar, raised shoulder points, armlets, belt, skirt cloth with pointed ends. faces -y"""
    key = 'kd' + str(st.lod)
    if key not in _C:
        C, E = D.chain, D.ell; M = 'oldbronze'; v0, v1, v2 = ((.0165, .0068, .0085), (.038, .018, .022), (.085, .045, .050))[st.lod]; el = lambda rx, ry, y, z, n=(20, 10, 6)[st.lod]: (lambda t: np.c_[np.cos(t) * rx, y + np.sin(t) * ry, np.full(n, z)])(np.arange(n) * 2 * np.pi / n)
        B = [(E((0, .115, .165), (.115, .095, .080)), .03), (C([(0, .085, .20), (0, .060, .285), (0, .045, .36)], [.088, .070, .088]), .04), (E((0, .040, .425), (.108, .070, .075)), .04), (C([(-.115, .048, .470), (0, .045, .482), (.115, .048, .470)], [.036, .040, .036]), .03), (C([(0, .040, .49), (0, .034, .555)], [.036, .032]), .02)]
        for k in (1, -1):
            B += [(C([(k * .062, .105, .165), (k * .085, -.05, .150), (k * .092, -.205, .105)], [.080, .070, .054]), .02), (C([(k * .092, -.200, .052), (k * .080, -.02, .046), (k * .066, .150, .044), (k * .060, .225, .030)], [.048, .046, .036, .024]), .015)]      # thigh forward, shin on the ground, foot behind
            B += [(C([(k * .138, .050, .462), (k * .172, .030, .395), (k * .168, -.010, .335)], [.034, .030, .025]), .015), (C([(k * .168, -.010, .335), (k * .110, -.080, .365), (k * .034, -.128, .405)], [.025, .022, .017]), .010)]
        u = D.U(B, .015); fold = lambda p: u(p) + np.where((p[:, 2] < .215) & (p[:, 1] < .12), .0026 * np.sin(p[:, 1] * 150 + np.abs(p[:, 0]) * 40), 0) * (st.lod == 0); o = [D.mesh(fold, (-.22, -.27, 0), (.22, .27, .56), v0, M, .4)]
        # pressed palms: two flat hands, finger tips up, before the breast bone
        H = [(C([(k * .013, -.128, .392), (k * .012, -.142, .440), (k * .008, -.150, .492), (k * .005, -.152, .528)], [.022, .021, .017, .008], ((1, 0, 0), .55)), .004) for k in (1, -1)] + [(C([(k * .018, -.128, .410), (k * .014, -.120, .452)], [.010, .007]), .004) for k in (1, -1)]; o.append(D.mesh(D.U(H, .004), (-.05, -.19, .36), (.05, -.09, .55), v2, M, .3))
        # head: brow, eyes, nose, lips, chin, ears
        F_ = [(E((0, .030, .632), (.0560, .0620, .0600)), .01), (E((0, .016, .598), (.0430, .0480, .0420)), .02), (E((0, -.022, .570), (.0160, .0140, .0110)), .012), (C([(0, -.030, .637), (0, -.0375, .618), (0, -.0430, .603)], [.0052, .0062, .0092]), .006), (E((.0085, -.0345, .6010), (.0055, .0060, .0050)), .004), (E((-.0085, -.0345, .6010), (.0055, .0060, .0050)), .004), (C([(-.0165, -.0290, .5855), (0, -.0365, .5880), (.0165, -.0290, .5855)], [.0028, .0050, .0028]), .003), (C([(-.0130, -.0290, .5800), (0, -.0350, .5785), (.0130, -.0290, .5800)], [.0026, .0052, .0026]), .003)]
        for k in (1, -1): F_ += [(C([(k * .007, -.0325, .640), (k * .024, -.0290, .6490), (k * .044, -.0110, .6420)], [.0040, .0042, .0025]), .004), (E((k * .0235, -.0250, .6260), (.0125, .0070, .0050)), .003), (C([(k * .055, .030, .640), (k * .058, .030, .610), (k * .052, .028, .575)], [.011, .009, .006]), .006)]
        o.append(D.mesh(D.U(F_, .004), (-.075, -.06, .545), (.075, .10, .70), v1, M, .25))
        cr = [(.0600, .655), (.0690, .660), (.0700, .674), (.0610, .680), (.0600, .694), (.0650, .698), (.0640, .710), (.0510, .716), (.0500, .732), (.0550, .736), (.0535, .748), (.0410, .754), (.0400, .770), (.0445, .774), (.0430, .786), (.0310, .792), (.0300, .808), (.0340, .812), (.0320, .822), (.0210, .830), (.0170, .860), (.0110, .900), (.0060, .955), (.0010, 1.0)]; o.append(lathe(cr if st.lod < 2 else cr[::3] + cr[-1:], (18, 10, 6)[st.lod], M, cap=False).sc(1, 1.06, 1).mv(0, .030, 0))      # tiered crown and its long point
        for k in (1, -1):                                                      # ear flares, shoulder points, cloth ends at the hips
            o.append(blade([(k * .060, .592), (k * .078, .628), (k * .096, .672), (k * .088, .712), (k * .100, .752)], [.012, .024, .024, .014, .002], M, .45, 2 if st.lod else 3).mv(0, .022, 0))
            o.append(blade([(k * .120, .478), (k * .176, .486), (k * .206, .520), (k * .204, .575)], [.034, .032, .022, .002], M, .5, 2 if st.lod else 3).mv(0, .046, 0))
            o += [blade([(k * .070, z - .012), (k * (.150 + d), z - .040), (k * (.215 + d), z - .012), (k * (.240 + d), z + .070)], [.030, .036, .026, .002], M, .45, 2 if st.lod else 3).mv(0, y, 0) for z, d, y in (((.245, 0, .075), (.205, .035, .100), (.165, .010, .055)) if st.lod < 2 else ((.225, .02, .08),))]
        o.append(sweep(np.array([(0, -.012, .262), (0, -.062, .226), (0, -.150, .205), (0, -.232, .168), (0, -.268, .110), (0, -.274, .052)]), rect(1, .014, .004), M, up=(0, 0, 1), scale=np.c_[[.060, .074, .082, .086, .074, .012], np.ones(6)]))      # cloth that hangs from the belt over the lap
        if st.lod < 2:
            o += [sweep(el(.092, .074, .040, .500), rect(.040, .012, .003), M, up=(0, 0, 1), closed=True), sweep(el(.126, .083, .036, .474), rect(.022, .014, .003), M, up=(0, 0, 1), closed=True), sweep(el(.079, .076, .062, .272), rect(.030, .012, .003), M, up=(0, 0, 1), closed=True)]
            o += [blade([(0, .470), (0, .430), (0, .392)], [.026, .020, .002], M, .4, 2).mv(0, -.044, 0), blade([(0, .300), (0, .272), (0, .236)], [.018, .026, .002], M, .4, 2).mv(0, -.020, 0)]
            for k in (1, -1): ring = lathe([(.036, -.012), (.040, -.008), (.040, .008), (.036, .012)], (12, 8, 6)[st.lod], M, cap=False); o += [ring.rot('y', k * -26).mv(k * .160, .038, .420), ring.sc(.68, .68, .9).rot('y', k * 66).rot('z', k * 38).mv(k * .066, -.110, .388)]; o.append(blade([(k * .176, .412), (k * .198, .430), (k * .196, .462)], [.016, .014, .002], M, .5, 2).mv(0, .030, 0))
        if not st.lod: o += [blade([(0, 0), (0, .020), (0, .040)], [.013, .012, .001], M, .4, 2).mv(0, -.076, .668).rot('z', a).mv(0, .030, 0) for a in range(-100, 101, 25)]      # leaves of the diadem
        o += [box(.40, .60, .045, .010, M, True).mv(0, -.01, -.045), box(.46, .64, .035, .010, M, True).mv(0, -.01, -.08)]; _C[key] = join(o).mv(0, 0, .08)
    return shaded(_C[key], .7, (.4, .4, .4)).tint(tint)
def scrollblock(st, m, t):
    """cheek of the stair, wall side at x=0, runs to +x, y is the thickness: S-shaped wall 1.72 m high and a scroll block on its own stepped foot"""
    c = catmull(A2((0, 1.72), (.20, 1.71), (.44, 1.60), (.66, 1.34), (.82, 1.02), (.98, .80), (1.14, .74)), (3, 2, 1)[st.lod]); o = [prism(np.r_[[(0, 0)], c, [(1.14, 0)]][::-1], .28, .02, m)]
    b = catmull(A2((1.08, 1.12), (1.52, 1.12), (1.55, 1.04), (1.52, .94), (1.62, .80), (1.72, .62), (1.66, .42), (1.50, .30), (1.18, .30), (1.04, .40), (.98, .56), (1.02, .72), (1.10, .86), (1.13, 1.00)), (2, 1, 1)[st.lod]); o += [prism(b[::-1], .44, .03, m), box(.76, .62, .16, .03, m, True).mv(1.35, 0, 0), box(.66, .54, .08, .025, m, True).mv(1.35, 0, .16), box(.58, .50, .08, .02, m, True).mv(1.35, 0, .23), box(.56, .50, .05, .015, m).mv(1.31, 0, 1.125)]
    if st.lod < 2: o += [sweep(np.c_[c[:, 0], np.full(len(c), s * .14), c[:, 1] - .09], rect(.05, .05), m, up=(0, -1, 0)) for s in (1, -1)]
    if not st.lod: th = np.linspace(.5 * np.pi, -3.1 * np.pi, 25); r = np.linspace(.17, .03, 25); o += [sweep(np.c_[1.30 + np.cos(th) * r, np.full(25, s * .222), .62 + np.sin(th) * r], rect(.034, .034), m, up=(0, -1, 0)) for s in (1, -1)]
    return join(o).tint(t)
def flamecrown(st, h=.72, tint=(1, 1, 1)):
    """open crown of dark bronze: a lotus stand, six flame ribs that meet under a bud"""
    k = h / .72; o = [lathe([(.17, 0), (.17, .05), (.11, .08), (.08, .13), (.15, .19), (.16, .23), (.13, .25), (.02, .26)], (14, 9, 9)[st.lod], 'oldbronze'), lathe([(.02, .24), (.05, .28), (.03, .34), (.045, .40), (.012, .50), (.03, .56), (.018, .62), (.002, .72)], 9, 'oldbronze')]
    if st.lod < 2: o += [join([blade([(.12, .24), (.20, .32), (.17, .44), (.05, .54)], [.022, .030, .026, .010], 'oldbronze', .6, 3)] + ([blade([(.19, .33), (.24, .38), (.21, .47)], [.022, .018, .003], 'oldbronze', .6, 2), blade([(.14, .46), (.18, .50), (.13, .58)], [.020, .016, .003], 'oldbronze', .6, 2)] if not st.lod else [])).rot('z', a) for a in range(0, 360, 60)]
    return join(o).sc(k).tint(tint)
def saddle(st, L, w, m, t):
    """white mortar ridge along y that rises at both ends"""
    y = np.linspace(-L, L, (15, 7, 3)[st.lod]); return sweep(np.c_[0 * y, y, .16 * np.abs(y / L) ** 3], np.array([(-.5, -.7), (.5, -.7), (.42, .3), (.2, .6), (-.2, .6), (-.42, .3)]) * [w, .20], m).tint(t)
def ridgespire(st, gt=(1, 1, 1), red=(.17, .020, .020)):
    """gold spire on a turned red stem, 2.55 m, on a stepped white foot"""
    n = (14, 9, 9)[st.lod]; o = [loft([(.30, -.25), (.30, .0), (.24, .02), (.22, .16), (.16, .18), (.15, .30)], 'square', b=.01, m='whitelime', r=0), lathe([(.07, .28), (.115, .30), (.115, .36), (.07, .42), (.095, .54), (.06, .64), (.06, .74), (.10, .82), (.115, .86), (.06, .92), (.085, 1.02), (.05, 1.08)], n, 'paint').tint(red)]; z = 1.06; q = []
    for i in range(7): r = .145 * (1 - i / 7.6); q += [(r * .45, z), (r, z + .03), (r * .92, z + .06), (r * .5, z + .10)]; z += .125 - .004 * i
    o.append(lathe(q + [(.018, z), (.012, z + .30), (.026, z + .33), (.008, z + .38), (.001, 2.55)], n, 'gilt').tint(gt)); o += [leafrow(ringp(.145 * (1 - i / 7.6), 1.10 + i * .118, 8), -.055, .10, 'gilt', gt, .5) for i in range(4)] if not st.lod else []
    return join(o)
def goldcurl(st, s=1., gt=(1, 1, 1)):
    """foot of the black bargeboard: a gold sleeve that swings down and out, turns up and rolls inwards, three thin flames on the roll; origin at the end of the board, +x is outwards"""
    key = ('curl', st.lod)
    if key not in _C:
        n = (9, 6, 5)[st.lod]; o = [horn(np.array([(x, 0, z) for x, z in ((-.30, .30), (-.16, .13), (.02, -.01), (.20, -.05), (.34, .02), (.405, .15), (.375, .27), (.285, .315), (.215, .265), (.225, .20))]), np.array([.10, .125, .125, .112, .098, .080, .064, .050, .036, .016]), 'gilt', .42, n, up=(0, 1, 0))]
        if st.lod < 2: o += [blade(P, r, 'gilt', .4, (4, 2)[st.lod]) for P, r in (([(.40, .22), (.47, .33), (.44, .46)], [.040, .030, .003]), ([(.34, .30), (.39, .42), (.33, .56)], [.040, .030, .003]), ([(.27, .31), (.28, .42), (.22, .50)], [.034, .024, .003]), ([(-.20, .27), (-.12, .34), (-.13, .44)], [.040, .030, .003]))]
        if not st.lod: o += [volute_s(st, 0).sc(.075, .22, .075).mv(.24, -.045, .06), volute_s(st, 1).sc(.07, .22, .07).mv(.06, -.050, .06), volute_s(st, 0).sc(.06, .22, .06).mv(-.12, -.048, .17)]
        _C[key] = join(o)
    return tintm(_C[key].sc(s), 'gilt', gt)
def blackbarge(st, cv, gt, seed=0, w=.27):
    """black board with gold rosettes, gold rim and comb"""
    o = [barge(st, cv, w, 'paint', BK, .33, .055, tooth_=.085, over=.05, back='paint', bt=BK, seed=seed, rim='gilt', rimt=gt)]; cv = np.asarray(cv, float)
    if st.lod < 2:
        L = np.r_[0, np.linalg.norm(np.diff(cv, axis=0), axis=1).cumsum()]; n = int((L[-1] - .2) / .33); q = .18 + np.arange(n) * .33; q = q[np.random.default_rng(seed + 9).random(n) > st.pick(0, .25, 0)]; at = lambda q: np.stack([np.interp(q, L, cv[:, i]) for i in (0, 1)], 1); E = nz(at(q + .1) - at(q - .1)); C_ = at(q) - np.stack([-E[:, 1], E[:, 0]], 1) * (w * .52); ros = join([lathe([(.055, 0), (.045, .018), (.02, .024)], 9, 'gilt', cap=False).rot('x', 90)] + ([orientto(boxuv(Part(np.array([(-.022, 0, .035), (.022, 0, .035), (.028, 0, .075), (0, 0, .098), (-.028, 0, .075), (0, -.022, .065)]), np.array([(0, 1, 5, -1), (1, 2, 5, -1), (2, 3, 5, -1), (3, 4, 5, -1), (4, 0, 5, -1)]), m=mid('gilt'))), (0, -1, 0)).rot('y', a) for a in range(0, 360, 60)] if not st.lod else [])); o.append(arr(ros, None, np.c_[C_[:, 0], np.full(len(q), -.046), C_[:, 1]]).tint(gt))
    e, d = cv[-1], nz(cv[-1] - cv[-6]); o.append(goldcurl(st, .95, gt).mv(e[0] + .06, -.01, e[1] - .10)); return tintm(join(o), 'paint', (1, 1, 1))
BK = (.028, .024, .023); LG = np.array((.98, .98, .98))
def goldpanels(st, rows, gt, y=0., lim=None):
    """rows of gold panels with stencilled scrolls on a black gable. rows: (z0, z1, [(x0, x1), ...]); lim(x): height of the roof, panels are cut off there"""
    o = []; lm = lambda x, z: z if lim is None else min(z, lim(x))
    for z0, z1, xs in rows:
        for a, b in xs:
            za, zb = lm(a, z1), lm(b, z1)
            if min(za, zb) < z0 + .02: continue
            f = boxuv(orientto(Part(np.array([(a, y - .035, z0), (b, y - .035, z0), (b, y - .035, zb), (a, y - .035, za)]), [(0, 1, 2, 3)], m=mid('laigold')), (0, -1, 0))).uvm(1.9).tint(np.array(LG) * 1.12); o.append(f); P = A2((b, z0), (b, zb), (a, za), (a, z0)); o.append(frame_(P, y - .034, .030, .022, 'paint', BK, .0)); o += [glassflower(st, .045, ((.4, .9, .5), (1.5, .4, .35))[int(a * 9) % 2], 6, gt).mv((a + b) / 2, y - .04, (z0 + z1) / 2)] if not st.lod and za == zb else []
    return join(o)
def stencil(st, w, h, m='whitestencil', d=.05, tint=(1, 1, 1)): return box(w, d, h, .008, m).tint(tint).mv(0, -d / 2, h / 2)
def strip7(w, h):
    """upright strip of the black and white net, foot at z=0, faces -y; the pattern fits its width"""
    k = .25 / w; q = np.array([(-w / 2, 0, 0), (w / 2, 0, 0), (w / 2, 0, h), (-w / 2, 0, h)]); u = 1 / 3; n = max(1, round(h / w * 1.0)); return Part(q, [(0, 1, 2, 3)], np.array([[(0, 0), (u * .5, 0), (u * .5, n * u * .5), (0, n * u * .5)]]), mid('blacklattice'))
def pilaster7(st, h, w=.46):
    """corner post in black and white: foot, stencilled shaft, lotus capital; centre at the axis, on z=0"""
    o = [box(w + .14, w + .14, .16, .02, 'whitelime', True), box(w + .07, w + .07, .12, .02, 'whitelime', True).mv(0, 0, .16), box(w, w, h - .28 - .40, .01, 'whitelime', True).mv(0, 0, .28)] + [strip7(w * .62, h - .78).rot('z', a).mv(*(np.array([math.sin(math.radians(a)), -math.cos(math.radians(a))]) * (w / 2 + .004)), .33) for a in range(0, 360, 90)] + [box(w + .06, w + .06, .05, .01, 'whitelime').mv(0, 0, h - .40), box(w + .02, w + .02, .34, .01, 'whiteband', True).mv(0, 0, h - .36), box(w + .16, w + .16, .06, .012, 'whitelime').mv(0, 0, h)]
    if st.lod < 2: k = 4; o += [arr(rleaf(.30, w / k * 1.1, .05, 'whitelime').rot('x', 9), None, np.array([((i + .5) * w / k - w / 2, -w / 2 - .01, h - .33) for i in range(k)])).rot('z', a) for a in range(0, 360, 90)]
    return join(o)
def lostplaster(st, x0, x1, z, h, seed):
    """plaster fallen from a wall whose front is y=0: old brick between the line z and an uneven edge h high (h < 0: hangs down from z), the broken edge of the plaster stands proud"""
    n = max(4, int((x1 - x0) / (.045, .15, .45)[st.lod])); x = np.linspace(x0, x1, n + 1); t = np.linspace(0, 1, n + 1); s = np.c_[x * 1.0 + seed * 7.3, 0 * x, 0 * x]; e = np.sin(np.pi * t) ** .55 * (.62 + .62 * vnoise(s * 1.5, 1., seed, 3)) + (.030 / abs(h)) * vnoise(s * 11, 1., seed + 1, 2) * np.sin(np.pi * t) ** .3
    e = np.clip(e, 0, 1.25) * h; g = grid(np.stack([np.c_[x, np.full(n + 1, -.004), np.full(n + 1, z)], np.c_[x, np.full(n + 1, -.004), z + e]], 1), 'oldbrick'); o = [boxuv(orientto(g, (0, -1, 0))).tint((1.0, 1.06, .92))]
    if st.lod < 2: o.append(sweep(np.c_[x, np.full(n + 1, -.006), z + e], rect(.040, .030, .008), 'limewash', up=(0, -1, 0)).tint((.62, .62, .56)))
    return join(o), x, z + e
def decayed(st, a, z0, z1, i):
    """the abandoned face of the cube, centre x=0, front at y=0: two falls of plaster at the foot, one under the eaves"""
    f = 1 if i % 2 else -1; j = 50 + 7 * i; P = [(-a + .26, -a + 2.35, z0, 1.55), (a - 1.55, a - .26, z0, .85), (a - 2.05, a - .30, z1, -1.15)]; return join([lostplaster(st, *sorted((p[0] * f, p[1] * f)), p[2], p[3], j + k)[0] for k, p in enumerate(P)])
@asset('WatChediLuang_CityPillar', 'Old City', 'หออินทขีล ศาลหลักเมือง')
def citypillar(st):
    B_ST[0] = st.k; H_ = st.k == 'H'; N_ = st.k == 'N'; W = 'whitelime' if N_ else 'limewash'; WT = np.array(st.pick((.98, .96, .93), (.80, .80, .73), (1, 1, 1))); GT = st.pick((.98, 1.0, .95), (.75, .74, .70), (1, 1, 1)); TL = st.pick((.40, .345, .325), (.62, .58, .54), (.9, .7, .7)); g = np.random.default_rng(171); fl = 1.05; a = 3.55; SZ = (.165, .150, 0); wood = st.pick((.30, .25, .22), (.5, .5, .46), (.6, .4, .4)); o = []
    # ---- the white cube
    for i in range(4):
        q = [dampwall(st, 2 * a, fl, 5.66, .14, 31 + i, WT).mv(0, -a + .07, 0)] + ([decayed(st, a, fl, 4.89, i).mv(0, -a, 0)] if H_ else []) + [box(2 * a - .4, .05, .17, .006, 'whiteband').mv(0, -a - .015, 4.98), box(2 * a - .4, .08, .05, .008, W).tint(WT).mv(0, -a - .02, 5.09), box(2 * a, .10, .10, .012, 'teakdark').tint(wood).mv(0, -a - .02, 5.64)]
        for x in (-2.35, -.80, .80, 2.35):
            q += [box(.66, .06, .36, .01, W).tint(WT).mv(x, -a - .01, 5.33), box(.56, .03, .26, 0, 'paint').tint(BK).mv(x, -a - .035, 5.33)]
            if not st.lod: q.append(carve(st, A2((x + .27, 5.21), (x + .27, 5.45), (x - .27, 5.45), (x - .27, 5.21)), -a - .052, .11, .035, .01, W, (.9, .9, .88), 200 + i + int(x * 10), False, .03, cx=x))
        for x in np.arange(-3.0, 3.01, .75): q.append(box(.07, .62, .10, .008, 'teakdark', grain=1).tint(wood).mv(x, -a - .30, 5.72))
        o.append(join(q).rot('z', 90 * i))
    o += [pilaster7(st, 5.62 - fl).mv(sx * (a - .16), sy * (a - .16), fl) for sx in (1, -1) for sy in (1, -1)]
    # ---- hipped skirt roof
    e, t0 = 4.15, 1.72; sg = st.sag * .5; t = np.linspace(0, 1, 13); cv = np.c_[t0 + (e - t0) * t, 7.52 - 1.67 * (t * 1.22 - .22 * t * t) - sg * .08 * np.sin(np.pi * t)]
    for i in range(4):
        if st.lod: p = grid(np.stack([np.c_[cv[:, 0], s * cv[:, 0], cv[:, 1] + .02] for s in (-1, 1)], 1), 'greytile'); p = orientto(p, (.2, 0, 1)).tint(TL)
        else: p = tilefield(st, cv, -e, e, SZ, .022, TL, m='greytile', seed= 170 + i, edge=st.pick(1.45, 1.2, 1.2), dirt=.22); c = p.v[np.where(p.f < 0, p.f[:, [2]], p.f)].mean(1); k = np.abs(c[:, 1]) < np.abs(c[:, 0]) + .05; p = Part(p.v, p.f[k], p.uv[k], p.m[k], p.c)
        fc = [np.c_[cv[:, 0], s * cv[:, 0], cv[:, 1]] for s in (-1, 1)]; o += [p.rot('z', 90 * i), orientto(grid(np.stack(fc, 1), 'teakdark'), (0, 0, 1)).tint((.6, .55, .5)).mv(0, 0, -.015).rot('z', 90 * i), orientto(grid(np.stack(fc, 1), 'teakdark'), (0, 0, -1)).tint(wood).mv(0, 0, -.09).rot('z', 90 * i)]
        o.append(join([box(2 * e + .02, .035, .15, .006, 'teakdark').tint(wood).mv(0, -e - .012, cv[-1, 1] - .07), box(2 * e, .02, .10, .004, 'laigold').uvm(2.4).tint(LG).mv(0, -e - .036, cv[-1, 1] - .07)]).rot('z', 90 * i))
        h = np.c_[cv[:, 0] + .02, -cv[:, 0] - .02, cv[:, 1] + .06][::2]; q = [sweep(h, rect(.26, .17, .03), W, up=(0, 0, 1)).tint(WT)]; L = np.r_[0, np.linalg.norm(np.diff(h, axis=0), axis=1).cumsum()]
        if not st.lod: n = int(L[-1] / .15); s_ = (np.arange(n) + .5) * L[-1] / n; s_ = s_[g.random(n) > st.pick(.0, .3, 0)]; q.append(arr(tooth(.13, .10, .06, W, .15), rots('z', np.full(len(s_), 135.)), np.stack([np.interp(s_, L, h[:, j]) for j in range(3)], 1) + [0, 0, .06]).tint(WT))
        q.append(singha(st, .46, 'plaster', (.45, .44, .41)).rot('z', 45).mv(e - .06, -e + .06, cv[-1, 1] + .12)); o.append(join(q).rot('z', 90 * i))
    # ---- small gable roof on top
    ct = K.curve((0, 10.52), (1.98, 7.64), .30 + sg * .3); L2 = 1.98; T2 = [orientto(tilefield(st, ct, -L2, L2, SZ, .022, TL, m='greytile', seed= 180, edge=st.pick(1.45, 1.2, 1.2), dirt=.22), (0, 0, 0)) if 0 else tilefield(st, ct, -L2, L2, SZ, .022, TL, m='greytile', seed= 180, edge=st.pick(1.45, 1.2, 1.2), dirt=.22)]; T2.append(sheet(ct, -L2, L2, .06, 'teakdark', wood)); T2 += [sheet(ct, -L2, L2, .045, 'oldwood', (.62, .60, .56), True)] if st.lose else []; T2 += [sweep(np.c_[ct[:, 0], np.full(len(ct), s * (L2 - .16)), ct[:, 1] + .045][::3], rect(.24, .08, .015), W, up=(0, 0, 1)).tint(WT) for s in (1, -1)]
    for s in (1, -1): T2.append((blackbarge(st, ct, GT, 40 + s).mv(0, -L2 - .02, 0) if s > 0 else blackbarge(st, ct, GT, 40 + s).sc(-1, 1, 1).mv(0, -L2 - .02, 0).rot('z', 180)))
    T2 += [box(.05, 2 * L2, .12, .006, 'teakdark').tint(wood).mv(1.98, 0, ct[-1, 1] - .05)]; o.append(both(T2)); o += [saddle(st, L2 - .06, .30, W, WT).mv(0, 0, 10.58), box(2 * 1.50, 2 * 1.66, .95, .01, 'teakdark').tint(wood).mv(0, 0, 7.55)]
    for s in (0, 180):
        f = [prism(A2(*[(x, max(7.42, float(np.interp(abs(x), ct[:, 0], ct[:, 1])) - .16)) for x in np.linspace(1.55, -1.55, 25)], (-1.55, 7.40), (1.55, 7.40)), .12, .004, 'laigold').uvm(1.9).tint(np.array(LG) * .80).mv(0, -1.70, 0), chofa(st, 1.25, 'gilt', GT, gem='gilt', tailm='gilt').mv(0, -L2 - .02, 10.46)]
        f.append(goldpanels(st, [(7.50, 7.86, [(-1.30, -.68), (-.62, -.03), (.03, .62), (.68, 1.30)]), (7.94, 8.32, [(-1.02, -.36), (-.30, .30), (.36, 1.02)]), (8.40, 8.76, [(-.78, -.28), (-.22, .22), (.28, .78)]), (8.84, 9.18, [(-.56, -.03), (.03, .56)]), (9.26, 9.58, [(-.27, .27)])], GT, -1.765, lambda x: float(np.interp(abs(x), ct[:, 0], ct[:, 1])) - .20)); o.append(join(f).rot('z', s))
    if not (H_ and 0): o += [(ridgespire(st, GT) if not (H_ and y > 0) else ridgespire(st, GT).rot('x', -14)).mv(0, y, 10.62) for y in (-.52, 0, .52)]
    # ---- four porches
    cp = K.curve((0, 5.56), (2.42, 2.86), .26 + sg * .2); y0, y1 = -5.78, -3.50; xc = 1.62
    def porch(i):
        q = [tilefield(st, cp, y0, y1, SZ, .022, TL, m='greytile', seed= 190 + i, edge=st.pick(1.45, 1.2, 1.2), dirt=.22), sheet(cp, y0, y1, .06, 'teakdark', wood)] + ([sheet(cp, y0, y1, .045, 'oldwood', (.62, .60, .56), True)] if st.lose else []) + [sweep(np.c_[cp[:, 0], np.full(len(cp), y), cp[:, 1] + .05][::3], rect(w, .09, .02), W, up=(0, 0, 1)).tint(WT) for y, w in ((y1 + .10 - .16, .30), (y0 + .15, .22))]
        q += [blackbarge(st, cp, GT, 50 + i).mv(0, y0 - .02, 0), box(.04, y1 - y0 + .1, .13, .006, 'teakdark').tint(wood).mv(cp[-1, 0], (y0 + y1) / 2, cp[-1, 1] - .05), box(.02, y1 - y0 + .1, .09, .004, 'laigold').uvm(2.4).tint(LG).mv(cp[-1, 0] + .026, (y0 + y1) / 2, cp[-1, 1] - .05)]
        q += [dampwall(st, 1.75, fl, 3.30, .14, 60 + i, WT).rot('z', 90).mv(xc - .07, (-5.25 - a) / 2, 0), box(.05, .98, .84, .006, W).tint(WT * .9).mv(xc + .005, -4.36, 2.38)] + [box(.06, .115, .78, .012, 'paint').tint(st.pick((.20, .022, .022), (.16, .06, .05), (.5, .1, .1))).mv(xc + .022, -4.36 + (j - 1.5) * .23, 2.38) for j in range(4)]
        q += [box(.62, .14, 3.28 - fl, .01, W, True).tint(WT).mv(1.42, -5.22, fl), box(.34, .34, 3.18 - fl, .01, W, True).tint(WT).mv(xc, -5.27, fl), strip7(.21, 1.45).mv(xc, -5.445, fl + .24), strip7(.21, 1.45).rot('z', 90).mv(xc + .175, -5.27, fl + .24), box(.44, .44, .16, .02, W, True).tint(WT).mv(xc, -5.27, fl), box(.42, .42, .06, .01, W).tint(WT).mv(xc, -5.27, 3.18)] + ([arr(rleaf(.26, .12, .045, W).rot('x', 9), None, np.array([((k + .5) * .113 - .17, -.17, 2.86) for k in range(3)])).rot('z', r).mv(xc, -5.27, 0).tint(WT) for r in (0, 90, 270)] if st.lod < 2 else [])
        p = [both(q)]; top = lambda x: float(np.interp(abs(x), cp[:, 0], cp[:, 1])) - .15
        p += [prism(A2(*[(x, max(3.22, top(x))) for x in np.linspace(2.05, -2.05, 25)], (-2.05, 3.18), (2.05, 3.18)), .12, .004, 'laigold').uvm(1.9).tint(np.array(LG) * .80).mv(0, -5.40, 0), box(3.70, .08, .17, .006, 'laigold').uvm(2.4).tint(LG).mv(0, -5.47, 3.29), box(3.72, .10, .035, .006, 'gilt').tint(GT).mv(0, -5.475, 3.395), box(3.72, .10, .035, .006, 'gilt').tint(GT).mv(0, -5.475, 3.19)]
        p += [goldpanels(st, [(3.50, 4.02, [(-1.42, -1.02), (-.92, -.05), (.05, .92), (1.02, 1.42)]), (4.14, 4.66, [(-.76, -.52), (-.42, .42), (.52, .76)])], GT, -5.465, lambda x: top(x) - .05), chofa(st, .98, 'gilt', GT, gem='gilt', tailm='gilt').mv(0, y0 - .02, 5.50), saddle(st, (y1 - y0) / 2 - .05, .28, W, WT).mv(0, (y0 + y1) / 2 + .04, 5.60), ridgespire(st, GT).sc(.98).mv(0, -4.42, 5.72)]
        if not st.lod: p.append(join([prism(A2((.55, 0), (.42, -.16), (.22, -.10), (0, -.34), (-.22, -.10), (-.42, -.16), (-.55, 0))[::-1], .05, .008, W).rot('z', 90).rot('y', s * 40).mv(s * .20, -4.42, 5.60) for s in (1, -1)]).tint(WT))
        dk = np.array(st.pick((.42, .38, .40), (.22, .20, .18), (.4, .3, .3)))                                      # dark room behind the open door
        p += [box(.05, 1.52, 2.2, 0, 'teakdark').tint(dk).mv(s * 1.13, -4.40, fl + 1.1) for s in (1, -1)] + [box(2.3, .05, 2.2, 0, 'paint').tint((.018, .012, .011)).mv(0, -3.64, fl + 1.1), box(2.3, 1.52, .05, 0, 'teakdark').tint(dk).mv(0, -4.40, 3.12), box(2.2, 1.5, .02, 0, 'teakdark').tint(dk).mv(0, -4.42, fl + .012), box(2.2, .14, .16, .01, W).tint(WT).mv(0, -5.22, 3.19)]
        p += [join([box(1.02, .05, 1.98, .008, 'steel').tint((.05, .05, .05)), box(.84, .056, 1.76, 0, 'glass').tint((.12, .13, .14))]).mv(-s * .52, 0, 0).rot('z', s * r).mv(s * 1.08, -5.20, fl + 1.02) for s, r in ((1, 78), (-1, 96))] + [frame_(A2((1.10, fl), (1.10, 3.10), (-1.10, 3.10), (-1.10, fl)), -5.27, .07, .10, 'steel', (.06, .06, .06), .006)]
        if i == 0 or H_: p += [lathe([(.55, 0), (.55, .18), (.42, .22), (.40, .55), (.30, .60), (.28, .95), (.16, 1.0), (.10, 1.35), (.02, 1.7)], (12, 9, 9)[st.lod], 'goldcarve').tint((.8, .7, .6)).sc(.55, .55, .8).mv(0, -4.05, fl), nicheflower(st, 1., H_ and i == 0).mv(.62, -4.3, fl)]
        return join(p)
    o += [porch(i).rot('z', 90 * i) for i in range(4)]
    # ---- terrace in the shape of a cross, parapet, stairs
    A_, B_ = 4.25, 6.55; tl = st.pick((.40, .47, .42), (.34, .42, .36), (.6, 1, 1)); o += [box(2 * A_, 2 * B_, .10, 0, 'paver').tint(tl).mv(0, 0, fl - .05), box(2 * B_, 2 * A_, .10, 0, 'paver').tint(tl).mv(0, 0, fl - .052)]
    pr = [(.34, .0), (.34, .15), (.24, .20), (.21, .34), (.09, .46), (.02, .50), (.02, 1.06), (.05, 1.08), (.05, 1.14), (0, 1.17), (0, 1.50), (.05, 1.53), (.08, 1.59), (.08, 1.70), (-.20, 1.70), (-.20, 1.0)]; C1 = [(-A_, -B_), (A_, -B_), (A_, -A_), (B_, -A_), (B_, A_), (A_, A_), (A_, B_), (-A_, B_), (-A_, A_), (-B_, A_), (-B_, -A_), (-A_, -A_)]; sx, hw = 1.38, 1.0
    # stairs: front and back on the right-hand side of the door, east side on the left-hand side; the parapet is cut there
    R1 = [[(sx + hw, -B_), (A_, -B_), (A_, -A_), (B_, -A_), (B_, -sx - hw)], [(B_, -sx + hw), (B_, A_), (A_, A_), (A_, B_), (-sx + hw, B_)], [(-sx - hw, B_), (-A_, B_), (-A_, A_), (-B_, A_), (-B_, -A_), (-A_, -A_), (-A_, -B_), (sx - hw, -B_)]]
    wall = join([crossmould(r, pr, W, WT, False) for r in R1]); o.append(stained(wall, 0, 1.7, 9, st.pick(.16, .6, 0)))
    for i, xs in ((0, [(-A_, sx - hw), (sx + hw, A_)]), (1, [(-A_, -sx - hw), (-sx + hw, A_)]), (2, [(-A_, sx - hw), (sx + hw, A_)]), (3, [(-A_, A_)])):   # arched slots on the fronts
        for u, v_ in xs: n = max(1, int((v_ - u - .5) / .62)); o += [slot(st).mv(u + .25 + (k + .5) * (v_ - u - .5) / n, -B_, 1.335).rot('z', 90 * i) for k in range(n)] if st.lod < 2 else []
    for i in range(4): o += [slot(st).rot('z', s_ * 90).mv(s_ * A_, -A_ - (k + .5) * (B_ - A_ - .3) / 3 - .15, 1.335).rot('z', 90 * i) for s_ in (1, -1) for k in range(3)] if st.lod < 2 else []
    post = lambda h=1.86: join([box(.40, .40, h, .02, W, True), box(.52, .52, .10, .02, W).mv(0, 0, h - .16), box(.58, .58, .06, .015, W).mv(0, 0, h - .03), box(.62, .62, .34, .03, W, True)]).tint(WT); BZ = (.95, .92, .88); kd, fc = kneeldeva(st, BZ), flamecrown(st, .74, BZ)
    for j, (x, y) in enumerate(C1): o += [post().mv(x, y, 0), (fc if j % 3 == 2 else kd.rot('z', math.degrees(math.atan2(y, x)) + 90)).mv(x, y, 1.86)] if not (H_ and j in (4, 9)) else [post(1.3).rot('x', 3).mv(x, y, 0)]
    def stair():
        q = [bigstep(st, 2 * hw - .3, fl, 1.60, 6, 'concrete', st.pick((.66, .60, .52), (.55, .56, .48), (1, 1, 1)), y0=-1.60)]; r, h = 1.60 / 6, fl / 6
        if st.lod < 2: q += [box(.17, .15, .012, .002, 'aquatile').tint(st.pick((.16, .20, .17), (.25, .28, .26), (1, 1, 1))).mv((k - 3) * .225, -1.60 + r * j + .12, h * (j + 1) + .003) for j in range(5) for k in range(7)]
        ck = scrollblock(st, W, WT).rot('z', -90); q += [ck.mv(s * (hw + .02), .02, 0) for s in (1, -1)] + [post(1.90).mv(s * (hw + .02), .12, 0) for s in (1, -1)] + [kd.mv(s * (hw + .02), .12, 1.90) for s in (1, -1)]
        return join(q)
    o += [stair().mv(sx, -B_ - .10, 0), stair().rot('z', 90).mv(B_ + .10, -sx, 0), stair().rot('z', 180).mv(-sx, B_ + .10, 0)]
    cn = join([box(.62, 1.05, .92, .03, W, True).tint(WT), lathe([(.02, -.95), (.07, -.93), (.09, -.86), (.05, -.80), (.165, -.76), (.17, -.55), (.145, -.52), (.14, -.1), (.155, -.08), (.155, 0), (.125, .02), (.105, .78), (.14, .84), (.145, .94), (.10, .95), (.06, .95), (.055, .80), (.001, .79)], (16, 9, 9)[st.lod], 'oldbronze').tint((.75, .62, .55)).rot('x', 90).mv(0, .15, 1.06)]); o += [cn.mv(-.55, -7.55, 0), cn.mv(3.35, -7.55, 0)]
    # ---- low outer wall round the north-east corner
    X, Y = 7.9, 11.6; lp = [(.16, 0), (.16, .14), (.07, .22), (.02, .26), (.02, .66), (.05, .69), (.07, .76), (.07, .86), (-.18, .86), (-.18, 0)]; o.append(stained(crossmould([(X, .7), (X, Y), (1.3, Y)], lp, W, WT, False), 0, .86, 19, st.pick(.16, .6, 0))); qf = A2(*[(math.cos(b) * r, math.sin(b) * r) for b, r in zip(np.arange(16) * np.pi / 8, np.tile([.072, .066, .040, .066], 4))]); hole = orientto(ngon(np.c_[qf[:, 0], np.full(16, -.024), qf[:, 1]], 'limewash'), (0, -1, 0)).tint((.45, .45, .44))
    if st.lod < 2: o += [hole.rot('z', 90).mv(X, y, .46) for y in np.arange(1.5, Y - .5, .95)] + [hole.rot('z', 180).mv(x, Y, .46) for x in np.arange(1.9, X - .5, .95)]
    lpst = join([box(.46, .46, 1.02, .02, W, True), box(.58, .58, .10, .02, W).mv(0, 0, .98), box(.62, .62, .24, .03, W, True)]).tint(WT)
    for j, (x, y) in enumerate(((X, .6), (X, 4.3), (X, 8.0), (X, Y), (4.6, Y), (1.2, Y))): o += [lpst.mv(x, y, 0)] + ([flamecrown(st, 1.02, BZ).mv(x, y, 1.02)] if not (H_ and j in (1, 4)) else [])
    o.append(box(X - 1.0, Y - B_ - .2, .05, .01, 'concrete').tint((1.1, 1.08, 1.0)).mv(X / 2 + .4, (Y + B_) / 2 + .15, .012)); o.append(box(X - B_ - .2, Y - .8, .05, .01, 'concrete').tint((1.1, 1.08, 1.0)).mv((X + B_) / 2 + .15, (Y + .9) / 2, .010))
    if H_: o.append(lantern(st, .5, True).mv(0, -4.9, 3.1))
    p_ = join(o)
    return tintm(p_, 'laigold', (.58, .57, .50)) if H_ else p_
# ================================================================== 5. Wat Chedi Luang, Viharn Luang
"""Read from Commons photos "001 Viharn", "002 Viharn Gables", "003 Gable Pattern", "Viharn of Wat Chedi Luang 1, 2, 3", "Entrance of the viharn of Wat Chedi Luang". Five cameras solved together
(three of the front, two of the back; errors 1 to 8 px in 1280); scale from a pick-up and a traffic cone beside the hall and from the steps (within about 8 %).
- 61 m long, 20 m wide at the eaves, ridge 17.9 / 19.4 / 20.6 m, finials 2 m; only TWO slopes a side, 54 then 38 degrees with a soft hollow
- front porch 9.4 m deep, back porch only 3.3 m: the steps of the ridge lie at 9.4 and 22 m from the front, at 3.3 and 15.6 m from the back; every end has the full gold gable
- flat small tiles, orange-red #9e4a28; white strips where a roof runs under the next one; white ridge with a row of pale birds; gold spire on the middle
- bargeboard 0.5 m, cast scales with chips of glass, scalloped edge; small crested naga feet; finial a fat gilt gourd with a horn that leans far forward
- gable: gold vines in big wheels on silver, green and blue mirror; two plaited bands; below it a hanging edge of four arches; NO figures; frame thin dark red
- white round columns, two of 10 m and two of 6 m, carved ring at the top; a plain white beam crosses each side bay
- porch floor low (0.5 m), seven steps up to the door inside the porch between two fat gilded nagas, heads 3.7 m tall
- door and windows in heavy grey stucco: lotus shafts, scroll shoulders, a fan of leaves round the arch, gold cut lintel, dark grille; white walls, gold triangular brackets
- at the middle of both sides a small gabled porch with two roofs; white scroll cheeks at the stairs of the back porch"""
def rleaf(L, w, d, m='stuccoscroll', bend=0., tail=.6):
    """carved leaf for a wall: hollow back at y=0, two facets that meet in a sharp middle rib; stands on z=0, tip up, 16 triangles"""
    a = w / 2; b = bend * L; v = np.array([(-a * tail, 0, 0), (a * tail, 0, 0), (a, 0, .34 * L), (a * .74 + b * .4, 0, .66 * L), (b, 0, L), (-a * .74 + b * .4, 0, .66 * L), (-a, 0, .34 * L), (0, -d, .04 * L), (b * .1, -d, .38 * L), (b * .4, -d * .75, .68 * L)]); f = np.array([(0, 1, 7, -1), (1, 2, 8, 7), (2, 3, 9, 8), (3, 4, 9, -1), (4, 5, 9, -1), (5, 6, 8, 9), (6, 0, 7, 8)])
    return orientto(boxuv(Part(v, f, m=mid(m))), (0, -1, 0))
def ringcolumn(st, h, r, m='whitelime', tint=(1, 1, 1), cap=True):
    """smooth white column with a slight taper; carved band and lotus leaves with glass at the top"""
    n = st.n(28, 8); o = [lathe([(r * 1.04, 0), (r * 1.04, .06), (r, .08), (r * .97, h * .55), (r * .92, h)], n, m, cap=False).tint(tint)]
    if cap:
        c = r * 1.9; o += [lathe([(r * .94, h - c), (r * 1.10, h - c + .03), (r * 1.10, h - c + .10), (r * .98, h - c + .13)], n, m, cap=False).tint(np.array(tint) * .9), lathe([(r * .97, h - c + .10), (r * 1.02, h - .12), (r * 1.18, h - .06), (r * 1.18, h)], n, 'glassmix', cap=False)]
        if st.lod < 2: k = 12 if not st.lod else 8; L = 2 * np.pi * r / k; o.append(arr(rleaf(c * .80, L * .98, .05).rot('x', 6).mv(0, -r * 1.0, h - c + .10), rots('z', np.arange(k) * 360. / k), np.zeros((k, 3))).tint(np.array(tint) * .95)); o.append(arr(rleaf(.16, L * .9, .04).rot('x', 180).mv(0, -r * 1.02, h - c + .02), rots('z', np.arange(k) * 360. / k), np.zeros((k, 3))).tint(np.array(tint) * .85))
    return join(o)
def bandz(x0, x1, z0, z1, y, m='goldbraid', tint=(1, 1, 1), d=.05, up=False):
    """flat strip with one row of a banded texture"""
    q = np.array([(x0, y, z0), (x1, y, z0), (x1, y, z1), (x0, y, z1)]); w, h = x1 - x0, z1 - z0; v = .4; L = (w / h if not up else h / w) * v; uv = [(0, 0), (L, 0), (L, v), (0, v)] if not up else [(0, v), (0, 0), (L, 0), (L, v)]; return join([Part(q, [(0, 1, 2, 3)], np.array([uv]), mid(m)).tint(tint), box(w, d, h, 0, 'paint').tint((.16, .03, .03)).mv((x0 + x1) / 2, y + d / 2 + .004, (z0 + z1) / 2)])
def vines(st, poly, y, rmax, rmin, seed, tint, cx=0., sym=True, tube=.026):
    """the long stems of the gable: slender spirals that sweep over the fine carving, a flower with a red bud in each eye; mirrored about cx"""
    poly = np.asarray(poly, float); lo, hi = poly.min(0), poly.max(0); n = 60; X, Z = np.meshgrid(np.linspace(cx if sym else lo[0], hi[0], n), np.linspace(lo[1], hi[1], n), indexing='ij'); Q = np.c_[X.ravel(), Z.ravel()]; d = pdist(Q, poly) - .03; g = np.random.default_rng(seed); d = np.minimum(d, Q[:, 0] - cx - .01) if sym else d; W = []
    while len(W) < 20:
        i = int(np.argmax(np.minimum(d, rmax) + 1e-3 * d))
        if d[i] < rmin: break
        r = min(d[i], rmax); W.append((*Q[i], r)); d = np.minimum(d, np.hypot(*(Q - Q[i]).T) - r * 1.0)
    if st.lod or not W: return Part()
    o = []
    for i, (x, z, r) in enumerate(W):
        hd = 1 if i % 2 else -1; a0 = -np.pi / 2 if not i else math.atan2(W[i - 1][1] - z, W[i - 1][0] - x); m = 18 if r > .24 else 12; t = np.linspace(0, 1, m); th = a0 + hd * 2 * np.pi * 1.12 * t; rad = r * (.96 * (1 - t) ** .75 + .16); P = np.c_[x + np.cos(th) * rad, np.full(m, y - .035 - .02 * t), z + np.sin(th) * rad]; o.append(sweep(P, circ(1, 5 if r > .24 else 4), 'gilt', up=(0, -1, 0), scale=np.repeat((tube * (1.15 - .4 * t))[:, None], 2, 1))); e = P[-1]; k = 6 if r > .24 else 5; s_ = min(.13, r * .36)
        o += [arr(rleaf(s_, s_ * .62, .035, 'gilt').mv(0, 0, .02), rots('y', np.arange(k) * 360. / k + 9 * i), np.tile(e, (k, 1))), lathe([(.030, .0), (.024, .035), (.001, .05)], 7, 'paint', cap=False).rot('x', 90).mv(*(e + [0, -.02, 0])).tint((.55, .06, .03))]
        for q in ((.12, .30, .50, .70) if r > .24 else (.15, .45)): j = int(q * (m - 1)); c = P[j]; an = math.degrees(math.atan2(P[j + 1][2] - c[2], P[j + 1][0] - c[0])); L = r * (.46 - .25 * q); o.append(rleaf(L, L * .60, .05, 'gilt', .5 * hd).rot('y', 90 - an - hd * 40).mv(*c))
    p = tintm(join(o), 'gilt', tint); return join([p, p.sc(-1, 1, 1).mv(2 * cx, 0, 0)]) if sym else p
def fringe(st, low, top, seed, gt, gv, r0, r1, t=.12, trim=.06):
    """hanging edge of the gable: fine carving with a rounded gold rim and a row of small leaves along the arches"""
    low = np.asarray(low, float); P = np.r_[low, A2((low[-1, 0], top), (low[0, 0], top))]; o = [prism(P, t, .006, 'goldvine').tint(gv).mv(0, -.01, 0), sweep(np.c_[low[:, 0], np.full(len(low), -.07), low[:, 1] + trim * .4], rect(trim, .07, .015), 'gilt', up=(0, -1, 0)).tint(gt), vines(st, P, -t / 2, r0, r1, seed, gt)]
    return join(o)
def gablegold(st, C, seed=60, gt=(1, 1, 1), red=(.17, .028, .03), k=1.):
    """gold gable of Viharn Chedi Luang, front of the boards at y=0, looks to -y"""
    MB, GV = (1, 1, 1), (1, 1, 1); pn = lambda p, sd, r0, r1, bd=.09, cx=0., sym=True: join([slab(p, 0, 'goldvine', GV), vines(st, p, 0, r0, r1 * k, sd, gt, cx, sym), frame_(p, -.02, bd, .09, 'gilt', gt)]); o = []; w = 3.74; rf = lambda x0, x1, z0, g=.40, n=22: (lambda p: p[np.linalg.norm(p - np.roll(p, 1, 0), axis=1) > 2e-3])(underroof(C, x0, x1, z0, g, n)); rc = lambda x0, x1, z0, z1: A2((x1, z0), (x1, z1), (x0, z1), (x0, z0))
    o += [prism(underroof(C, -w - .5, w + .5, 7.20, .16), .10, .004, 'paint').tint(red).mv(0, .12, 0), pn(rf(-w, w, 10.24), seed, .62, .26), pn(rc(-w, w, 7.80, 9.30), seed + 1, .62, .26)]
    o += [bandz(-w, w, 9.78, 10.20, -.05, tint=gt), slab(rc(-w, w, 9.55, 9.76), -.03, 'goldvine'), bandz(-w, w, 9.33, 9.53, -.04, tint=gt), bandz(-w, w, 7.58, 7.76, -.04, tint=gt), slab(rc(-w, w, 7.38, 7.56), -.03, 'goldvine'), bandz(-w, w, 7.18, 7.36, -.04, tint=gt)]
    if not st.lod: o += [box(.07, .10, .20, .01, 'gilt').tint(gt).mv(sx * 1.95 + i * .11, -.06, z) for sx in (1, -1) for i in (-2, -1, 0, 1, 2) for z in (9.43, 7.27)] + [frame_(A2((.24, 9.99), (0, 10.18), (-.24, 9.99), (0, 9.80)), -.09, .04, .05, 'gilt', gt, .006)]
    low = cusped([[(0, 6.14), (.10, 6.42), (.30, 6.60)], [(.30, 6.60), (.58, 6.80), (.86, 6.70)], [(.86, 6.70), (1.12, 6.72), (1.40, 6.50), (1.55, 6.16)], [(1.55, 6.16), (1.66, 6.44), (1.86, 6.58)], [(1.86, 6.58), (2.10, 6.76), (2.40, 6.68)], [(2.40, 6.68), (2.70, 6.70), (2.96, 6.52)], [(2.96, 6.52), (3.24, 6.42), (3.46, 6.0), (3.52, 5.66)], [(3.52, 5.66), (3.74, 5.70)]]); o.append(fringe(st, low, 7.14, seed + 4, gt, GV, .30, .16, .12, .06)); q = []
    x0, x1 = 4.62, 7.98; q += [prism(underroof(C, 4.1, 8.75, 6.46, .16), .08, .004, 'paint').tint(red).mv(0, .11, 0), pn(rf(x0 + .16, 8.4, 6.52, .34, 16), seed + 5, .46, .20, sym=False), bandz(x0 - .06, x0 + .14, 6.50, topline(C, x0) - .42, -.05, tint=gt, up=True), box(4.0, .42, .50, .03, 'whitelime').mv(6.26, .02, 6.21), box(3.0, .02, .20, .03, 'whitelime').tint(.93).mv(6.26, -.20, 6.19)]
    q += [pn(rc(x0, x1, 5.52, 5.92), seed + 6, .18, .13, .05, (x0 + x1) / 2), pn(rc(x0, x1, 4.80, 5.48), seed + 7, .32, .19, .05, (x0 + x1) / 2), bandz(x0, x1, 4.48, 4.78, -.05, tint=gt), box(x1 - x0 + .1, .06, 1.6, 0, 'paint').tint(red).mv((x0 + x1) / 2, .10, 5.18)]
    lo = cusped([[(0, 3.96), (.10, 4.12), (.26, 4.20)], [(.26, 4.20), (.50, 4.28), (.72, 4.20)], [(.72, 4.20), (1.0, 4.18), (1.20, 4.02)], [(1.20, 4.02), (1.44, 3.92), (1.54, 3.62), (1.56, 3.46)], [(1.56, 3.46), (1.68, 3.48)]]); q.append(fringe(st, lo, 4.46, seed + 8, gt, GV, .22, .13, .10, .05).mv((x0 + x1) / 2, 0, 0)); q.append(box(.10, .14, 2.5, .01, 'paint').tint(red).mv(4.56, .03, 4.70)); q.append(box(.10, .14, 4.4, .01, 'paint').tint(red).mv(3.70, .03, 7.9))
    o.append(both(q)); return join(o)
def grey(p, a=.12, seed=0): return p.cp(c=p.c * (1 + a * vnoise(p.v, .5, seed, 3))[:, None])
def shaft(st, h, w=.30, t=(1, 1, 1), g=(.62, .61, .57)):
    """stucco shaft of a door or window frame: stepped foot, lotus bulb, thin waist, capital; leaf lozenges on the face. z from 0 to h, back at y=0"""
    a = w / 2; p = [(a * 1.5, 0), (a * 1.5, .12), (a * 1.2, .18), (a * .90, .32), (a * 1.15, .46), (a * .76, .64), (a * .76, h - .64), (a * 1.15, h - .46), (a * .90, h - .34), (a * 1.25, h - .22), (a * 1.6, h - .12), (a * 1.6, h)]; o = [loft(p, 'square', b=.012, m='whitelime', r=.008).sc(1, .8, 1).mv(0, -a * .7, 0).tint(t)]
    if st.lod < 2: o += [rleaf(L, a * 1.7, .07, 'stuccoscroll').rot('x', rx).mv(0, -a * 1.42, z).tint(g) for z, L, rx in ((.50, .42, 0), (.50, .16, 180), (h * .5, .30, 0), (h * .5, .30, 180), (h - .50, .34, 180), (h - .50, .16, 0))]
    return join(o)
def scrollhorn(st, s=1., m='stuccoscroll', t=(1, 1, 1)):
    """stucco volute with leaves that ends a cornice, bends up and outward (+x); about 0.62 m wide, 0.75 m high"""
    N = (13, 7, 5)[st.lod]; th = np.linspace(-.5 * np.pi, 1.6 * np.pi, N); r = np.linspace(.20, .06, N); P = np.c_[.40 + np.cos(th) * r, np.full(N, -.08), .30 + np.sin(th) * r]; P = np.r_[[(-.06, -.08, .04), (.16, -.08, .05)], P]; o = [sweep(P, circ(1, (6, 5, 4)[st.lod]), m, up=(0, -1, 0), scale=np.c_[np.r_[.07, .085, np.linspace(.085, .035, N)] * 1.25, np.r_[.07, .085, np.linspace(.085, .035, N)] * 1.5])]
    if st.lod < 2: o += [rleaf(L, L * .55, .10, m, -.4, .8).rot('y', a).mv(x, -.08, z) for x, z, L, a in ((.60, .34, .30, 35), (.52, .50, .32, 5), (.36, .50, .26, -20), (.10, .10, .26, -10))]
    return join(o).sc(s).tint(t)
def fanarch(st, r0, r1, rise, n, m='stuccoscroll', t=(1, 1, 1), ring='stuccoscroll', tip=1.5):
    """pointed stucco arch: ring from r0 to r1 with a fan of n leaves round it, the middle one tallest; springs at z=0"""
    M = (15, 11, 9)[st.lod]; a = np.linspace(0, np.pi, M); f = lambda r: np.c_[-np.cos(a) * r, np.sin(a) * r * rise + .10 * r * np.exp(-((a - np.pi / 2) / .22) ** 2)]; A, B = f(r0), f(r1); o = [prism(np.r_[B, A[::-1]][::-1], .16, .02, ring).tint(t).mv(0, -.10, 0), sweep(np.c_[A[:, 0], np.full(M, -.19), A[:, 1]], rect(.05, .06), 'whitelime', up=(0, -1, 0)), sweep(np.c_[B[:, 0], np.full(M, -.19), B[:, 1]], rect(.05, .06), 'whitelime', up=(0, -1, 0))]
    if st.lod < 2:
        k = np.linspace(.06, .94, n); q = np.interp(k, np.linspace(0, 1, M), np.arange(M)); L = (r1 * np.pi * (1 + rise) / 2 / n); g = lambda c: np.interp(q, np.arange(M), B[:, c]); an = np.degrees(np.arctan2(np.gradient(g(1)), np.gradient(g(0)))); sz = 1 + (tip - 1) * np.exp(-((k - .5) / .07) ** 2); o.append(arr(rleaf(L * 1.55, L * 1.05, .13, m), rots('y', -an), np.c_[g(0), np.full(n, -.08), g(1)], sz).tint(t))
    return join(o)
def lannawindow(st, gt=(1, 1, 1), g=(.62, .61, .57), door=False):
    """window of the hall: dark grille, gold cut lintel, lotus shafts, scroll shoulders and a leafy arch over a round recess. z=0 is the sill, wall at y=0; 2.5 m wide, 5.1 m high"""
    h = 2.0 if not door else 2.45; o = ([box(1.14, .04, h, 0, 'teakdark').tint((.10, .09, .09)).mv(0, -.005, h / 2)] if not door else []) + [frame_(A2((.60, 0), (.60, h), (-.60, h), (-.60, 0)), -.03, .06, .08, 'whitelime', (1, 1, 1), .01)]
    if st.lod < 2 and not door: o += [box(.035, .035, h, 0, 'teakdark').tint((.5, .45, .42)).mv(x, -.035, h / 2) for x in np.linspace(-.57, .57, 8)[1:-1]] + [box(1.12, .03, .035, 0, 'teakdark').tint((.5, .45, .42)).mv(0, -.03, z) for z in np.linspace(0, h, 9)[1:-1]]
    e = cusped([[(0, .0), (.08, .16)], [(.08, .16), (.20, .21)], [(.20, .21), (.34, .20)], [(.34, .20), (.44, .09)], [(.44, .09), (.60, -.03)]]); z1 = 2.42 if not door else 2.62; pl = np.r_[e, A2((.60, .72), (-.60, .72))]; o += [prism(pl, .07, .004, 'goldcarve').tint(gt).mv(0, -.05, z1), frame_(pl, -.10, .045, .05, 'gilt', gt, .008).mv(0, 0, z1), box(1.7, .20, .10, .02, 'whitelime').mv(0, -.06, 3.24)]
    sh = shaft(st, 3.20, .30, g=g); q = [sh.mv(.90, 0, .0), box(.66, .34, .10, .02, 'whitelime').mv(.94, -.12, 3.25), scrollhorn(st, .95, 'stuccoscroll', g).mv(.86, 0, 3.28), box(.50, .34, .14, .02, 'whitelime').mv(.90, -.10, -.07), box(.40, .28, .10, .02, 'stuccoscroll').tint(g).mv(.90, -.08, -.19)]; o += [both(q), fanarch(st, .56, .84, 1.12, 11, t=g).mv(0, 0, 3.30)]
    a = np.linspace(0, np.pi, 11); D_ = np.r_[np.c_[np.cos(a) * .56, np.sin(a) * .63]]; o += [prism(D_, .03, .0, 'whitelime').tint(.80).mv(0, -.01, 3.30), arr(rleaf(.17, .08, .03).mv(0, 0, .05), rots('y', np.arange(10) * 36.), np.zeros((10, 3))).tint(g).mv(0, -.03, 3.58) if st.lod < 2 else Part(), lathe([(.25, 0), (.25, .03), (.21, .04), (.21, .0)], st.n(12, 8), 'whitelime', cap=False).rot('x', 90).tint(g).mv(0, -.02, 3.58)]
    return grey(join(o), .10, 3)
def cvnagahead(st, vox=.012, gd=(1, 1, 1)):
    """head of the gilded stair nagas of Wat Chedi Luang (photo cv_4): long upper jaw thrown up, mouth wide open inside three bands of red lip with a line of green glass, a full row of white teeth, red tongue, almond eyes with a grey-blue iris, curled nostrils, layered golden brow, cheek flames, ribbed beard strut. Looks to -y, skull about .30 wide"""
    sk = np.array(gd, float); gd = sk * st.pick((1.0, 1.13, 1.62), (1.0, 1.02, 1.05), (1, 1, 1)); red = np.array(st.pick((.52, .035, .045), (.24, .035, .035), 1)) * np.ones(3); grn = st.pick((.05, .42, .16), (.04, .17, .09), 1); wh = st.pick((1, 1, 1), (.62, .58, .46), 1); W_ = 'cvscale'
    L = [(D.ell((0, .03, .05), (.150, .17, .140)), .05), (D.chain([(0, .0, .035), (0, -.16, .065), (0, -.32, .110), (0, -.45, .165)], [.126, .112, .096, .076], ((0, 0, 1), 1.12)), .04), (D.ell((0, -.475, .205), (.078, .055, .058)), .03), (D.chain([(0, .05, -.12), (0, -.09, -.215), (0, -.23, -.268), (0, -.345, -.268)], [.108, .084, .068, .048], ((0, 0, 1), 1.5)), .04), (D.chain([(0, .07, .0), (0, .10, -.18), (0, .07, -.40)], [.150, .128, .118]), .07)]
    X = [(D.chain([(.040, -.20, .170), (.092, -.14, .205), (.140, -.04, .215), (.165, .05, .265)], [.018, .036, .034, .008]), .016), (D.ell((.120, -.09, .125), (.040, .062, .042)), .014), (D.ell((.052, -.485, .235), (.034, .034, .034)), .010), (D.ell((.118, .03, -.04), (.052, .085, .095)), .03)]
    f = D.U(L, .04); h = D.U(X, .012); cut = D.chain([(0, .02, -.070), (0, -.12, -.085), (0, -.30, -.078), (0, -.52, -.050)], [.028, .066, .108, .150], ((1, 0, 0), .55)); body = lambda p: D.smin(f(p), h(np.stack([np.abs(p[:, 0]), p[:, 1], p[:, 2]], 1)), .015); g = lambda p: -D.smin(-body(p), cut(p), .010)
    q = D.mesh(g, (-.26, -.56, -.46), (.26, .30, .36), vox, W_, .25); F = np.where(q.f < 0, q.f[:, [2]], q.f); C = q.v[F].mean(1).astype(np.float32); inn = (cut(C) < vox * 1.2) & (np.abs(C[:, 0]) < .125) & (C[:, 1] < .04); lip = ~inn & (cut(C) < .050) & (C[:, 1] < .05); m_ = q.m.copy(); m_[inn | lip] = mid('paint'); q = q.cp(m=m_); cc = np.ones((len(q.v), 3)) * sk; cc[F[lip].ravel()] = red; cc[F[inn].ravel()] = red * .55; o = [q.cp(c=cc).uvm(2.3)]
    # a curve that lies on the skin at a fixed distance from the edge of the mouth: found by Newton steps on both fields
    P0 = np.array([(0, -.52, .13), (.05, -.49, .115), (.088, -.39, .07), (.105, -.27, .03), (.115, -.14, .0), (.118, -.03, -.035), (.118, .02, -.075), (.115, -.02, -.125), (.105, -.12, -.18), (.085, -.23, -.225), (.050, -.33, -.24), (0, -.375, -.24)]); P0 = resample(P0, (46, 22, 12)[st.lod]); E3 = np.eye(3) * 2e-3
    def rim(c_):
        P = P0.copy()
        for _ in range(16):
            V = np.stack([body(P.astype(np.float32)), cut(P.astype(np.float32)) - c_], 1).astype(float); J = np.stack([np.stack([(fn((P + e).astype(np.float32)) - fn((P - e).astype(np.float32))) / 4e-3 for e in E3], 1) for fn in (body, cut)], 1).astype(float); A_ = J @ np.swapaxes(J, 1, 2) + np.eye(2) * 1e-3; P = P - np.clip(np.einsum('nij,nj->ni', np.swapaxes(J, 1, 2), np.linalg.solve(A_, V[..., None])[..., 0]), -.03, .03); P[0, 0] = P[-1, 0] = 0; P[:, 0] = np.abs(P[:, 0])
        return resample(P, len(P))
    both_ = lambda P: np.r_[P, (P * [-1, 1, 1])[::-1][1:-1]]; ns = (7, 5, 4)[st.lod]; ring = lambda P, r, m, t: sweep(both_(P), circ(r, ns), m, up=(.0123, .0345, 1.), closed=True).tint(t); R0 = rim(.006)
    o += [ring(R0, .012, 'paint', red * 1.15)]
    if st.lod < 2: o += [ring(rim(.027), .011, 'paint', red), ring(rim(.047), .011, 'paint', red * 1.1), ring(rim(.062), .006, 'glaze', grn), ring(rim(.076), .010, 'gilt', gd * 1.05)]
    cn = lambda r, h_: lathe([(r, 0), (r * .80, h_ * .45), (r * .36, h_ * .86), (.0008, h_)], 6, 'glaze', cap=False).tint(wh)
    k = len(R0); L_ = np.r_[0, np.linalg.norm(np.diff(R0, axis=0), axis=1).cumsum()]; at = lambda P, s: np.array([np.interp(s, L_, P[:, j]) for j in range(3)]); kc = int(np.argmax(R0[:, 1])); nt = (10, 5, 0)[st.lod]
    for s_, up_ in [(v, 1) for v in np.linspace(.02, L_[kc] - .09, nt)] + [(v, 0) for v in np.linspace(L_[kc] + .10, L_[-1] - .02, max(0, nt - 1))]:
        p = at(R0, s_); fang = up_ and abs(s_ - .02 - (L_[kc] - .11) / max(1, nt - 1) * 2) < .02 or (not up_ and s_ > L_[-1] - .10 and s_ < L_[-1] - .04); t = cn(.0165 if fang else .0125, .085 if fang else .043).rot('x', 184 if up_ else -4); o += [t.mv(e * p[0] * .90, p[1] + .004, p[2] + (.004 if up_ else -.004)) for e in (-1, 1)]
    if st.lod < 2:
        T = catmull([(0, .02, -.115), (0, -.11, -.180), (0, -.23, -.200), (0, -.33, -.175), (0, -.39, -.125)], 4); o.append(sweep(T, circ(1, 8), 'paint', up=(0, 0, 1), scale=np.c_[np.interp(np.linspace(0, 1, len(T)), [0, .6, 1], [.060, .046, .010]), np.full(len(T), .018)]).tint(red * 1.35))
        for s in (-1, 1):
            ey = (s * .140, -.105, .135); pl = lambda p_: p_.sc(1.18, .74, .9).rot('y', s * 74).rot('z', -s * 22).mv(*ey); o += [pl(lathe([(.046, -.014), (.048, .006), (.040, .014), (.034, .004)], 16, 'gilt', cap=False).tint(gd * 1.1)), pl(lathe([(.037, -.004), (.033, .013), (.019, .022), (.0008, .025)], 14, 'glaze', cap=False).tint(wh)), pl(lathe([(.0205, .0195), (.017, .026), (.0008, .029)], 12, 'glaze', cap=False).tint(st.pick((.20, .34, .42), (.10, .12, .12), 1))), pl(lathe([(.010, .0275), (.006, .031), (.0008, .032)], 9, 'glaze', cap=False).tint((.02, .02, .02)))]
            for i, (a, b, c, r0) in enumerate((((.115, .06, .10), (.200, .14, .13), (.215, .28, .24), .044), ((.125, .09, .01), (.205, .19, .00), (.230, .33, .07), .046), ((.115, .08, -.09), (.185, .17, -.13), (.205, .28, -.10), .042), ((.095, .02, -.19), (.145, .08, -.27), (.155, .17, -.29), .036))):
                q3 = np.array([a, b, c]) * [s, 1, 1]; o += [horn(q3, np.array([r0, r0 * .95, .004]), 'gilt', .45, 8, up=(.3, -1, 0)).tint(gd * 1.05)] + ([horn(q3 * [1, 1, 1] + np.array([s * .010, -.016, .010]), np.array([r0 * .55, r0 * .5, .003]), 'paint', .45, 6, up=(.3, -1, 0)).tint(red * .9)] if i < 2 else [])
            for i in range(4): z = .175 + .042 * i; y = -.255 + .062 * i; o.append(horn(np.array([(s * .004, y - .010, z + .052), (s * (.070 + .008 * i), y + .055, z + .064), (s * (.120 + .008 * i), y + .155, z + .050), (s * (.128 + .006 * i), y + .235, z + .105)]), np.array([.026, .025, .022, .004]), 'gilt', .8, 8).tint(gd * (1.08 if i % 2 == 0 else .92)))          # brow: four golden bands one behind the other
            o.append(horn(np.array([(s * .030, -.470, .225), (s * .066, -.500, .262), (s * .078, -.460, .300), (s * .050, -.435, .292), (s * .046, -.458, .270)]), np.array([.024, .024, .018, .012, .004]), 'gilt', .85, 8).tint(gd * 1.1))
            jw = rim(.088); sj = np.linspace(L_[kc] + .05, L_[-1] - .06, (8, 4)[st.lod]); o += [leaf(.074, .052, .014, 'gilt', -.4 * s, .95, 5).tint(gd * 1.06).rot('x', 150 + 8 * (i % 2)).rot('z', -62 * s).mv(*(at(jw, v) * [s, 1, 1])) for i, v in enumerate(sj)]
        o.append(horn(np.array([(0, -.30, -.315), (0, -.285, -.42), (0, -.20, -.56), (0, -.115, -.70), (0, -.075, -.84)]), np.array([.044, .042, .034, .032, .024]), 'gilt', .62, 10).tint(gd)); o += [leaf(.085, .060, .018, 'gilt', .5, 1., 5).rot('x', 180).rot('z', a).mv(math.sin(math.radians(a)) * .055, -.325 - .03 * math.cos(math.radians(a)), -.312).tint(gd) for a in (-60, -20, 20, 60)]
    return join(o)
def flametongue(h, w, d, m, tint, seg=11):
    """flat upright flame in the y-z plane, foot at z=0, tip swings forward and back"""
    t = np.linspace(0, 1, seg); hw = w * np.interp(t, [0, .22, .55, .85, 1], [.36, .50, .36, .14, .01]); cy = h * (.14 * np.sin(t * 5.2) + .10 * t); return prism(np.r_[np.c_[cy + hw, t * h], np.c_[cy - hw, t * h][::-1]], d, min(.006, d * .3), m).rot('z', 90).tint(tint)
def cvstairnaga(st, P, r, hk, gd):
    """gilded naga of the main stair of Wat Chedi Luang: the body comes down the cheek of the stair, swells into the chest and rises to a slender neck. Every scale tapers with the body; breast of broad golden plates between two lines of green glass; low comb of flames on the back"""
    lod = st.lod; sk = np.array(gd, float); gd = sk * st.pick((1.0, 1.13, 1.62), (1.0, 1.02, 1.05), (1, 1, 1)); red = st.pick((.52, .035, .045), (.24, .035, .035), 1); grn = st.pick((.05, .42, .16), (.04, .17, .09), 1); n, k = (136, 52, 20)[lod], (24, 14, 8)[lod]; Q = resample(catmull(P, 8), n); L = np.r_[0, np.linalg.norm(np.diff(Q, axis=0), axis=1).cumsum()]; T = nz(np.gradient(Q, axis=0)); X = nz(np.cross(T, np.broadcast_to((.001, .3, 1.), T.shape))); X = X * np.sign(X[:, :1]); Y = np.cross(X, T); rr = r * np.interp(L / L[-1], [0, .15, .45, .66, .78, .90, 1], [.42, .66, .92, 1.10, 1.36, .84, .60])
    a = 2 * np.pi * np.arange(k + 1) / k; V = Q[:, None] + (X[:, None] * np.cos(a)[None, :, None] + Y[:, None] * np.sin(a)[None, :, None]) * rr[:, None, None]; w = np.r_[0, np.cumsum(np.diff(L) / ((rr[1:] + rr[:-1]) / 2))] * 15 * .12 / (2 * np.pi) * 1.12; uv_ = np.stack(np.meshgrid(w, a / (2 * np.pi) * 15 * .12, indexing='ij')[::-1], -1); b = grid(V, 'cvscale', uv_); b = b if (normals(b) * (b.v - np.repeat(Q, k + 1, 0))).sum() > 0 else b.flip(); o = [b.tint(sk), orientto(ngon(V[0, :-1], 'gilt'), -T[0]).tint(gd)]
    at = lambda s, an, e: (lambda f_: f_(Q) + (f_(X) * np.cos(an)[..., None] + f_(Y) * np.sin(an)[..., None]) * (np.interp(s, L, rr) + e)[..., None])(lambda F_: np.stack([np.interp(s, L, F_[:, j]) for j in range(3)], -1)); s0 = L[-1] * .50; half = math.radians(27)
    if lod < 2:
        S = [s0]
        while S[-1] < L[-1] - .10: S.append(S[-1] + .29 * np.interp(S[-1], L, rr))
        S = np.array(S); tt = np.linspace(-1, 1, (9, 5)[lod]); an = np.pi / 2 + tt * half; pr = np.array([(0, .008), (.12, .034), (.82, .020), (.98, .010)]) if lod == 0 else np.array([(0, .010), (.15, .032), (.95, .014)]); ro = np.array([(s_ + (d_ * (S[min(i + 1, len(S) - 1)] - s_ if i + 1 < len(S) else .08)), e_) for i, s_ in enumerate(S) for d_, e_ in pr]); sv = np.minimum(ro[:, :1] - .34 * np.interp(ro[:, :1], L, rr) * np.abs(tt)[None], L[-1]); bp = grid(at(sv, np.broadcast_to(an, sv.shape), ro[:, 1:] * np.interp(ro[:, :1], L, rr) / .34 * (1 - .55 * tt[None] ** 4)), 'gilt'); o.append(bp if (normals(bp) * (bp.v - np.repeat(np.stack([np.interp(ro[:, 0], L, Q[:, j]) for j in range(3)], 1), len(tt), 0))).sum() > 0 else bp.flip()); o[-1] = o[-1].tint(gd * 1.06)
        se = np.linspace(s0, L[-1], (60, 24)[lod]); o += [tube(at(se, np.full(len(se), np.pi / 2 + e * (half + d_)), np.full(len(se), .006)), r_ * np.interp(se, L, rr) / .34, (6, 4)[lod], m_).tint(t_) for e in (-1, 1) for d_, r_, m_, t_ in ((.02, .020, 'gilt', gd * 1.1), (.10, .013, 'glaze', grn))]
        s = .10; j = 0
        while s < L[-1] - .22:                                                      # comb on the back
            i = int(np.clip(np.searchsorted(L, s), 1, n - 2)); up = -Y[i]; e = rr[i]; o.append(leaf(.38 * e + .03, .36 * e + .02, .030, 'gilt', -.55, 1., 5).rot('z', 90).tint(gd * (1.08 if j % 2 else .95)).T(M4(np.stack([np.cross(T[i], up), T[i], up], 1), Q[i] + up * e * .95))); s += (.27, .55)[lod] * e + .012; j += 1
        for i in range(4): s = L[-1] - .10 - .085 * i; e = np.interp(s, L, rr); aa = np.linspace(0, 2 * np.pi, (21, 11)[lod])[:-1]; o.append(sweep(at(np.full(len(aa), s), aa, np.full(len(aa), .004)), circ(.036 * (1 - .10 * i), (7, 5)[lod]), 'gilt', up=T[-1], closed=True).tint(gd * (1.1 - .08 * (i % 2))))          # rings of skin under the jaw
        for i, s in enumerate((L[-1] * .645, L[-1] * .670, L[-1] * .695)):          # collar of flames where the body swells into the chest
            for an_ in np.radians(np.arange(-90 - 100, -90 + 101, 20 if lod == 0 else 40)): c_ = at(np.array(s), np.array(an_), np.array(-.01)); e = float(np.interp(s, L, rr)); dn = nz(np.array([np.interp(s, L, T[:, j_]) for j_ in range(3)])); ou = nz(c_ - np.array([np.interp(s, L, Q[:, j_]) for j_ in range(3)])); d_ = nz(-dn * .86 + ou * .5); sd = nz(np.cross(ou, d_)); o.append(leaf(.62 * e, .46 * e, .030, 'gilt', .0, 1., 6).tint(gd * (1.08, .95, 1.02)[i]).T(M4(np.stack([sd, np.cross(d_, sd), d_], 1), c_ + ou * .012 * (3 - i))))
    hx = np.array(P[-1], float); turn = lambda p_: p_.mv(*(-hx)).rot('z', 34).mv(*hx)          # both heads look a little outwards
    hd = cvnagahead(st, .0145 * (1, 1.8, 3.2)[lod], sk).mv(0, -.07, .40).sc(hk).mv(hx - [0, 0, .06]); h_ = [hd]; kz = hk; hz = lambda P_, r_, m='gilt', f=.5, n_=10, t_=1.: horn(np.array(P_) * kz, np.array(r_) * kz, m, f, n_).mv(0, 0, .40 * kz).mv(hx - [0, 0, .06]).tint(np.array(t_) * np.ones(3))
    h_ += [hz([(0, .0, .14), (0, -.09, .36), (0, -.06, .60), (0, .055, .84), (0, .055, 1.04), (0, -.035, 1.22), (0, -.045, 1.34)], [.080, .094, .080, .062, .048, .036, .018], 'goldlace', .62, 12, gd * 1.05), hz([(0, -.045, 1.31), (0, -.02, 1.36), (0, -.035, 1.41)], [.026, .032, .004], 'gilt', .8, 8, gd)] + ([hz([(q_, -.055, .20), (q_, -.166, .37), (q_ * .9, -.128, .60), (q_ * .7, .000, .84), (q_ * .5, .013, 1.04), (q_ * .3, -.066, 1.21)], [.013, .017, .015, .012, .009, .004], 'glaze', .8, 6, grn) for q_ in (-.020, .020)] + [hz([(e * .044, -.030, .18), (e * .050, -.142, .37), (e * .042, -.104, .60), (e * .032, .017, .84), (e * .024, .024, 1.04), (e * .014, -.056, 1.21)], [.014, .017, .015, .012, .009, .005], 'gilt', .9, 6, gd * 1.15) for e in (-1, 1)] if lod < 2 else [])
    if lod < 2:
        for i, (y, z, H_) in enumerate(((.13, .20, .66), (.205, .10, .54), (.25, -.05, .42), (.255, -.20, .30))): c_ = hx - [0, 0, .06] + np.array([0, y, .40 + z - .05]) * kz; h_ += [flametongue(H_ * kz, .24 * kz, .040 * kz, 'gilt', gd).mv(*c_), flametongue(H_ * .80 * kz, .150 * kz, .058 * kz, 'paint', red).mv(*(c_ + [0, .008, .02]))]
    o.append(turn(join(h_)))
    if lod == 0:                                                                  # red band with white beads where the chest rests on its block
        v = b.v[(np.abs(b.v[:, 2] - .83) < .05) & (b.v[:, 1] < 5.6)]; c_ = np.array([v[:, 0].mean(), (v[:, 1].min() + v[:, 1].max()) / 2]); th = np.arctan2(v[:, 1] - c_[1], v[:, 0] - c_[0]); rd = np.hypot(v[:, 0] - c_[0], v[:, 1] - c_[1]); T_ = np.linspace(-np.pi, np.pi, 61)[:-1]; q = np.array([rd[np.abs((th - t_ + np.pi) % (2 * np.pi) - np.pi) < .22].max(initial=0) for t_ in T_]); q = np.where(q > 0, q, np.median(q[q > 0])); q = np.convolve(np.r_[q[-2:], q, q[:2]], [.15, .2, .3, .2, .15], 'valid') + .012; E_ = np.c_[c_[0] + np.cos(T_) * q, c_[1] + np.sin(T_) * q, np.full(60, .815)]; o += [sweep(E_, rect(.05, .05, .012), 'paint', closed=True).tint(red), arr(lathe([(.012, -.017), (.021, .0), (.012, .017), (.001, .021)], 6, 'glaze', cap=False), None, E_ + np.c_[np.cos(T_), np.sin(T_), 0 * T_] * .028 + [0, 0, .012]).tint(st.pick((1, 1, 1), (.6, .56, .46), 1))]
    return join(o)
def lannadoor(st, gt=(1, 1, 1), g=(.62, .61, .57)):
    """main door inside the porch: red field with two gold nagas entwined, two leafy arches, four shafts, attendants under parasols, a small tower on top. z=0 is the floor, wall at y=0; 7 m wide, 8.6 m high"""
    w, h = 1.05, 3.72; a = np.linspace(0, np.pi, 25); o = [frame_(A2((w + .08, 0), (w + .08, h + .08), (-w - .08, h + .08), (-w - .08, 0)), -.06, .16, .14, 'whitelime', (1, 1, 1), .02), box(2.5, .06, .34, .01, 'paint').tint((.42, .03, .03)).mv(0, -.05, h + .36), prism(np.c_[np.cos(a) * 1.22, np.sin(a) * 1.45], .05, 0, 'paint').tint((.46, .025, .03)).mv(0, -.04, h + .52), carve(st, A2((1.2, h + .22), (1.2, h + .50), (-1.2, h + .50), (-1.2, h + .22)), -.09, .13, .05, .01, 'gilt', gt, 71, relief=.05)]
    t = np.linspace(0, 1, 18); s8 = lambda s: np.c_[s * np.interp(t, [0, .18, .42, .62, .80, 1.], [.30, .52, .34, -.20, -.14, .02]), np.full(18, -.11) - .03 * s, h + .62 + 1.16 * t]; o += [horn(s8(s), np.interp(t, [0, .1, .8, 1.], [.03, .075, .06, .01]), 'gilt', .8, (8, 5, 4)[st.lod]).tint(gt) for s in (1, -1)] + [glassflower(st, .15, (1.5, 1.2, .35), 8, gt).mv(0, -.10, h + .98)]
    if not st.lod: pc = swan(st, .55, 'gilt', gt, False); o += [pc.rot('z', s * 90).mv(s * .78, -.12, h + .66) for s in (1, -1)]
    P = np.array([(1.42, 1.50), (1.40, 1.9), (1.34, 2.6), (1.34, 3.5), (1.30, 3.86), (1.05, 3.98), (.6, 4.02), (0, 4.03)]); P = np.c_[P[:, 0], np.full(8, -.16), P[:, 1]]; q = [horn(P, np.full(len(P), .10), 'gilt', 1., (8, 6, 4)[st.lod]).tint(gt)]
    q += [shaft(st, h + .62, .46, g=g).mv(1.72, 0, 0), box(.92, .46, .16, .03, 'whitelime').mv(1.80, -.18, h + .70), scrollhorn(st, 1.45, 'stuccoscroll', g).mv(1.72, -.04, h + .74), shaft(st, 3.30, .40, g=g).mv(3.10, 0, 0), box(.80, .42, .14, .03, 'whitelime').mv(3.10, -.16, 3.37)]
    P = catmull(np.array([(1.95, -.16, h + .62), (2.35, -.16, h + .55), (2.70, -.16, h + .20), (2.86, -.16, 3.66), (3.10, -.18, 3.54), (3.42, -.20, 3.58), (3.56, -.20, 3.86)]), 2); q += [horn(P, np.interp(np.linspace(0, 1, len(P)), [0, .6, .8, 1], [.16, .15, .13, .02]), 'stuccoscroll', .9, (9, 6, 4)[st.lod]).tint(g)] + ([rleaf(.30, .20, .10, 'stuccoscroll', -.4, .8).rot('y', 30).mv(3.36, -.2, 3.68).tint(g)] if st.lod < 2 else [])
    q += [deva(st, 0, 'whitelime', np.array(g) * 1.12).mv(2.42, 0, .98), box(.62, .22, .10, .02, 'whitelime').mv(2.42, -.10, .92), lathe([(.001, 3.62), (.03, 3.50), (.05, 3.42), (.15, 3.36), (.20, 3.10), (.28, 3.02), (.27, 3.0)], st.n(14, 7), 'whitelime', cap=False).sc(1, .45, 1).mv(2.42, 0, -.02).tint(g)]
    q += [scrollhorn(st, 1.3, 'stuccoscroll', g).mv(1.62, -.02, h + 1.62), box(.9, .30, .12, .02, 'whitelime').mv(1.50, -.10, h + 1.60), lathe([(.24, 0), (.26, .12), (.20, .30), (.22, .55), (.12, 1.0), (.13, 1.06), (.06, 1.30), (.002, 1.45)], st.n(14, 7), 'whitelime').sc(1, .6, 1).tint(g).mv(2.05, -.06, h + 1.70), loft([(.20, 0), (.20, .5), (.26, .55), (.26, .65), (.16, .70), (.16, 1.05), (.21, 1.1), (.21, 1.18), (.11, 1.24), (.11, 1.5), (.14, 1.55), (.02, 1.95)], 'square', b=.01, m='whitelime', r=.006).sc(1, .6, 1).mv(1.18, -.05, h + 2.95)]; o.append(both(q))
    o += [fanarch(st, 1.24, 1.52, 1.18, 14, t=g, tip=1.3).mv(0, -.02, h + .74), fanarch(st, 1.90, 2.12, 1.14, 9, t=g, ring='stuccoscroll', tip=1.5).mv(0, .02, h + .72), box(2.0, .34, .14, .02, 'whitelime').mv(0, -.10, h + 3.36), box(1.7, .20, 1.30, .02, 'whitelime').mv(0, -.04, h + 4.0), box(.66, .04, 1.06, 0, 'teakdark').tint((.2, .17, .15)).mv(0, -.15, h + 3.98), glassflower(st, .20, (1, .95, .85), 10, np.array(g)).mv(0, -.18, h + 4.0), box(1.9, .30, .12, .02, 'whitelime').mv(0, -.08, h + 4.70), fanarch(st, .50, .72, 1.2, 9, t=g).mv(0, -.04, h + 4.74)]; return grey(join(o), .10, 5)
def potpanel(P, k=1.):
    """red niche panel with the stencilled pot of flowers; outline P (x, z), foot of the panel at z=0, faces -y"""
    p = ngon(np.c_[P[:, 0], np.zeros(len(P)), P[:, 1]], 'potstencil'); i = np.where(p.f < 0, p.f[:, [2]], p.f); v = p.v[i]; return orientto(p.cp(uv=np.stack([v[..., 0] / .92 + .5, v[..., 2] / 2.10], -1)), (0, -1, 0)).tint(k)
def scrollcheek(st, L=2.2, h=1.0, t=.30, m='whitelime'):
    """white cheek of a stair: S-shaped top that rolls into a scroll at the foot and at the head. wall side at x=0, runs to +x; y is the thickness"""
    c = catmull(A2((0, h + 1.10), (.16, h + 1.22), (.42, h + 1.08), (.62, h + .62), (L * .42, h + .22), (L * .58, h - .02), (L * .72, .60)), 2); a = np.linspace(.6 * np.pi, -1.0 * np.pi, 11); cx, cz, R = L - .42, .36, .36; b = np.c_[cx + np.cos(a) * R, cz + np.sin(a) * R]; b = b[b[:, 1] > 0]; o = [prism(np.r_[[(0, 0)], c, b, [(L - .60, 0)]][::-1], t, .03, m)]; th = np.linspace(.75 * np.pi, -2.6 * np.pi, 19); r = np.linspace(R * .92, .06, 19); sp = np.c_[cx + np.cos(th) * r, cz + np.sin(th) * r]
    if st.lod < 2: o += [sweep(np.c_[sp[:, 0], np.full(19, s * t * .5), sp[:, 1]], rect(.05, .06), m, up=(0, -1, 0)).tint(.94) for s in (1, -1)] + [sweep(np.c_[c[:, 0], np.full(len(c), s * t * .5), c[:, 1] - .10], rect(.05, .05), m, up=(0, -1, 0)).tint(.94) for s in (1, -1)]
    if not st.lod: o += [box(.10, t + .04, .10, .01, m).rot('y', 45).tint(.8).mv(x, 0, z) for x, z in ((.34, h + .45), (.70, h + .18), (1.02, h - .15))]
    return join(o)
def weather(p, st, seed=29):
    """old limewash: grey dirt at the feet, under the eaves and on ledges, soft streaks; duller inside the front porch"""
    k = np.unique(p.f[p.m == mid('whitelime')]); k = k[k >= 0]; v = p.v[k]; c = p.c.copy(); n = vnoise(v * [1, 1, .35], .7, seed, 3); f = np.clip(1 - v[:, 2] / 1.6, 0, 1) ** 1.5; d = np.clip(st.pick(.10, .30, 0) * (.5 + n) + st.pick(.22, .4, 0) * f * (.7 + .8 * n), 0, .6); q = v[:, 1]; ins = sstep(1.6, 4.5, q) * (q < 9.36) * (np.abs(v[:, 0]) < 8.7) * (v[:, 2] > .6); d = d + ins * st.pick(.42, .25, 0); c[k] = c[k] * (1 - d[:, None] * [.80, .92, 1.10]); return p.cp(c=c)
@asset('WatChediLuang_Viharn', 'Old City', 'วิหารหลวง วัดเจดีย์หลวง')
def chedihall(st):
    H_ = st.k == 'H'; GT = st.pick((.90, 1.02, 1.14), (.95, .95, .92), (1, 1, 1)); BT = st.pick((1.25, 1.42, 1.42), (1, 1, .88), (1, 1, 1)); wood = st.pick((.16, .032, .034), (.16, .07, .065), (.5, .06, .06)); G = np.array(st.pick((.64, .625, .58), (.50, .51, .45), (1, .95, .9))); L, Fp, F = 60.9, .50, 1.50; LR = L - 1.03
    tiers = [(0, 17.85, 5.85, 9.70, .16), (4.69, 9.82, 10.0, 5.72, .14)]; secs = [(0, 9.39, 0, 1, 0), (9.39, 22.0, 1.60, 1, 0), (22.0, 45.3, 2.72, 1, 1), (45.3, 57.6, 1.60, 0, 1), (57.6, L, 0, 0, 1)]
    rf, C = stepped(st, tiers, secs, st.pick((.43, .30, .38), (.42, .52, .44), (1, 1, 1)), BT, rt=(.92, .92, .90), wood=wood, hh=1.25, bw=.44, size=(.276, .250, 0), gt=GT, open_=(0, 4), xwall=8.3, seed=150, sag=st.sag, chof=lambda i: swan(st, 2.05, 'gilt', GT), soffit='paint', sofft=tuple(np.array(wood) * .8), fasc=.30, ridge=(.32, .20), step=.6, lap=.65, flash=None, edge=st.pick(1.25, 1.2, 1.2)); C0, C1, C2, C3, C4 = C; o = [rf]
    o += [ridgebirds(st, ya + .9, yb - .9, 17.85 + dz + .16, .62, 'limewash', (.80, .82, .80)).sc(1, 1, 1) for ya, yb, dz, _, _ in secs]; o += [gablegold(st, C0, 60, GT, k=1.12).mv(0, 1.03, 0), gablegold(st, C0, 66, GT, k=1.6).rot('z', 180).mv(0, LR, 0)]
    for cv, y0, y1 in [(c, a, b) for c in C0 for a, b in ((.10, .95), (1.3, 9.3))] + [(c, L - 5.0, L - 1.2) for c in C4] + [(c, L - .95, L - .10) for c in C4]:                                                              # purlins and rafters under the open porches
        S = np.r_[0, np.linalg.norm(np.diff(cv, axis=0), axis=1).cumsum()]; T_ = nz(cv[-1] - cv[0]); a_ = math.degrees(math.atan2(T_[1], T_[0])); n = max(3, round(S[-1] / 1.5)); q = []
        for k in (np.arange(n) + .6) * S[-1] / n: x, z = np.interp(k, S, cv[:, 0]), np.interp(k, S, cv[:, 1]); q.append(box(.17, y1 - y0, .22, .01, 'paint', grain=1).tint(np.array(wood) * 1.15).rot('y', -a_).mv(x + T_[1] * .26, (y0 + y1) / 2, z - T_[0] * .26))
        o.append(both(q))
    o.append(box(16.2, yr_ - 9.4, .02, 0, 'concrete').mv(0, (yr_ + 9.4) / 2, .012)) if (yr_ := L - 5.2) else 0          # closed underneath
    q = []; W = 'whitelime'; zb = Fp          # ---- columns, porch floors, parapets
    for xc, r, zt_, z0, ys in ((4.16, .40, 10.62, 0., (1.03, 5.66)), (8.36, .36, 6.46, 1., (1.03, 5.66))):
        for i, y in enumerate(ys): q.append(ringcolumn(st, (zt_ if i == 0 else topline(C0, xc) - .5) - z0, r, W).mv(xc, y, z0))
        q.append(ringcolumn(st, zt_ - 1.0, r, W).mv(xc, LR, 1.0))
    q += [box(.42, 3.9, .42, .02, W).mv(8.36, 3.35, 6.2), box(4.2, .36, .42, .02, W).mv(6.2, 5.66, 6.2), box(.42, 3.4, .42, .02, W).mv(8.36, 7.5, 6.2)]
    lp = [(.10, 0), (.10, .22), (.02, .30), (0, .34), (0, .78), (.06, .82), (.06, .90), (.10, .93), (.10, 1.0)]; q += [flatmould(.55, .45, 9.4, lp, W, step=3).mv(8.36, 0, 0), flatmould(1.72, .62, 1.44, lp, W, step=3).mv(6.44, 0, 0)]; rl = lambda L_: join([box(L_, .07, .08, .01, 'teakdark').mv(0, 0, .74), box(L_, .06, .06, .01, 'teakdark').mv(0, 0, .12)] + [box(.05, .05, .60, 0, 'teakdark').mv(x, 0, .43) for x in np.linspace(-L_ / 2, L_ / 2, max(2, int(L_ / (.16, .5, 2.)[st.lod])))]).tint((1.1, .8, .7))
    q += [rl(3.2).mv(6.3, 1.03, 1.0), rl(3.8).rot('z', 90).mv(8.36, 3.35, 1.0), rl(3.0).rot('z', 90).mv(8.36, 7.4, 1.0)]; o += [box(15.8, 9.2, .5, .02, 'paver').tint((1.25, .66, .30)).mv(0, 4.75, .25), bigstep(st, 7.4, .5, .8, 3, 'paver', (1.2, .62, .30), y0=-.55)]
    yw, xw, yr = 9.30, 8.30, L - 5.1; zt = lambda C_, x=8.3: topline(C_, x) - .16          # ---- body
    DR = ((0, 2.10, 3.72), (-6.20, 1.14, 2.45), (6.20, 1.14, 2.45)); o += [prism(notched(underroof(C1, -xw, xw, 0, .20, low=True), 0, [(x_, w_, F + h_) for x_, w_, h_ in DR]), .40, .01, W).mv(0, yw + .20, 0)] + [box(w_ + .01, .40, F, 0, W).mv(x_, yw + .20, F / 2) for x_, w_, h_ in DR] + [box(w_ - .01, .30, .06, .006, 'teakdark').tint((.62, .30, .24)).mv(x_, yw + .20, F + .025) for x_, w_, h_ in DR] + [doorleaves(st, w_, h_ - .01, a_, .30, st.pick((1, 1, 1), (.8, .8, .8), 1)).mv(x_, yw, F + .01) for (x_, w_, h_), a_ in zip(DR, (((74, 58), (28, 46), (44, 16)) if st.k != 'H' else ((66, 12), (6, 38), (30, 4))))] + hallroom(st, C1, F, yw + .40, yr - .4, xw - .40, 3.4) + [prism(underroof(C4, -xw, xw, 0, .20, low=True), .40, .01, W).mv(0, yr - .20, 0), lannadoor(st, GT, G).mv(0, yw - .01, F)]; q += [lannawindow(st, GT, G, True).mv(6.20, yw - .01, F)]
    for C_, a, b in ((C1, yw, 22.1), (C2, 22.0, 45.4), (C3, 45.3, yr)): q.append(box(.40, b - a, zt(C_), .01, W).mv(xw - .20, (a + b) / 2, zt(C_) / 2))
    vy = [12.5 + 4.15 * i for i in range(11)]; wn = lannawindow(st, GT, G).rot('z', 90); q += [wn.mv(xw + .01, v, 1.68) for i, v in enumerate(vy) if i != 5]; tri3 = A2((0, 0), (0, -1.80), (.10, -1.66), (.30, -.95), (.62, -.24), (.80, 0)); bk = join([prism(tri3[::-1], .16, .01, 'goldcarve').tint(GT), frame_(tri3[::-1], 0, .06, .22, 'gilt', GT, .01), prism([(-.02, 0), (.90, 0), (.90, .10), (-.02, .10)], .26, .01, 'gilt').tint(GT)])
    for i, v in enumerate([yw + .40] + [a + 2.075 for a in vy[:-1]] + [yr - .40]): C_ = C1 if v < 22 else C2 if v < 45.3 else C3; ht = zt(C_); q += [box(.16, .62, ht, .012, W).mv(xw + .07, v, ht / 2), bk.mv(xw + .15, v, topline(C_, xw + .95) - .34)]
    pr = [(.62, 0), (.62, .34), (.50, .42), (.36, .48), (.36, 1.02), (.42, 1.07), (.42, 1.17), (.28, 1.24), (.28, 1.33), (.16, 1.38), (.16, 1.48), (.02, 1.51)]; o.append(flatmould(xw, yw + .3, yr, pr, W, step=4., top=False))
    for y0_, C_ in ((9.39, C1), (22.0, C2), (45.3, C2), (57.6, C3)): q.append(lathe([(.06, 0), (.10, .10), (.06, .16), (.10, .24), (.05, .40), (.05, 1.0), (.09, 1.08), (.05, 1.16), (.06, 1.5)], (9, 9, 9)[st.lod], 'paint', cap=False).tint(np.array(wood) * .8).mv(8.7, y0_ + (.25 if y0_ < 40 else -.25), topline(C_, 8.7) - 1.75))
    ov = [(x_, topline(C1, x_) - .16) for x_ in np.linspace(-9.6, 9.6, 41)]; un = [(x_, topline(C0, x_) - .25) for x_ in np.linspace(9.6, -9.6, 41)]; o.append(prism(A2(*(un + [(a_, max(b_, topline(C0, a_) - .24)) for a_, b_ in ov]))[::1], .06, .004, 'paint').tint(np.array(wood) * .8).mv(0, yw - .06, 0))          # dark boards in the step between two roofs, not the white wall
    x, k = 3.0, 1.32; cn = np.array(st.pick((1.12, 1.16, 1.0), (.85, .85, .75), (1, 1, 1))); P = [(1.42, 9.25, 3.02), (1.46, 8.7, 3.14), (1.62, 8.1, 3.04), (1.92, 7.45, 2.66), (2.28, 6.85, 2.02), (2.62, 6.25, 1.40), (2.90, 5.62, .98), (3.06, 5.02, .94), (3.10, 4.62, 1.34), (3.08, 4.50, 1.88), (3.09, 4.56, 2.34), (3.14, 4.46, 2.66)]          # ---- two gilded nagas at the stair
    q.append(cvstairnaga(st, P, .34, 1.50, st.pick((1.02, 1.0, .95), (.86, .84, .76), (1, 1, 1))))
    cw = catmull(A2((9.3, 2.80), (8.1, 2.78), (7.45, 2.40), (6.85, 1.76), (6.25, 1.14), (5.62, .74), (5.3, .66)), 4); s_ = np.array([np.interp(v, [5.0, 5.62, 6.25, 6.85, 7.45, 8.1, 9.3], [3.05, 2.90, 2.62, 2.28, 1.92, 1.62, 1.42]) for v in cw[:, 0]]); wl = [boxuv(grid(np.stack([np.c_[s_ + e, cw[:, 0], np.full(len(cw), Fp - .02)], np.c_[s_ + e, cw[:, 0], cw[:, 1] + .12]], 1), W)) for e in (-.20, .20)]; q += [orientto(wl[0], (-1, 0, 0)), orientto(wl[1], (1, 0, 0)), box(1.05, 1.25, .30, .03, W).mv(3.06, 4.85, Fp + .15)] + ([lathe([(.085, 0), (.085, .02), (.06, .03)], 12, 'teakdark').sc(1, 2.2, 1).rot('y', sg * 90).tint((.6, .55, .5)).mv(np.interp(y_, cw[::-1, 0], s_[::-1]) + sg * .205, y_, z_) for sg in (1, -1) for y_, z_ in ((8.7, 2.15), (8.3, 2.12), (7.9, 1.95), (7.5, 1.72), (7.1, 1.42), (6.7, 1.10))] if not st.lod else [])
    o += [bigstep(st, 3.9, F - Fp, 2.5, 7, 'paver', (1.3, .70, .30), y0=6.80).mv(0, 0, Fp)]; q += [bigstep(st, 1.7, F - Fp, 1.9, 7, 'paver', (1.3, .70, .30), y0=7.40).mv(6.2, 0, Fp)] + [scrollcheek(st, 2.0, F - Fp, .24).rot('z', -90).mv(6.2 + s * 1.0, yw, Fp) for s in (1, -1)]
    rp = [(.10, 0), (.10, .22), (.02, .30), (0, .34), (0, .78), (.06, .82), (.06, .90), (.10, .93), (.10, .98), (.0, 1.0)]; o += [flatmould(9.0, yr - .2, L + .2, rp, W, step=3.), box(17.6, 5.2, .03, .004, 'paver').tint((1.25, .66, .30)).mv(0, L - 2.5, 1.0), bigstep(st, 2.4, 1.0, 1.9, 7, 'paver', (1.1, .52, .30)).rot('z', 180).mv(0, L + 2.1, 0)] + [scrollcheek(st, 2.2, 1.0).rot('z', 90).mv(s * 1.38, L + .2, 0) for s in (1, -1)]          # ---- back porch
    q += [bigstep(st, 1.9, 1.0, 1.7, 7, 'paver', (1.1, .52, .30)).rot('z', 90).mv(10.7, L - 2.9, 0)] + [scrollcheek(st, 2.1, 1.0).mv(9.0, L - 2.9 + s * 1.12, 0) for s in (1, -1)] + [rl(3.2).mv(6.3, LR, 1.0), lannawindow(st, GT, G).rot('z', 180).mv(6.2, yr + .01, 1.68)]
    a = np.linspace(0, np.pi, 13); np_ = np.r_[[(.46, 0)], np.c_[np.cos(a) * .46, 1.45 + np.sin(a) * .62], [(-.46, 0)]]; nc = join([prism(np_, .04, 0, 'paint').tint((.20, .03, .035)).mv(0, -.02, 0), frame_(np_, -.06, .16, .14, W, (1, 1, 1), .02), potpanel(np_, 1.0).mv(0, -.044, 0), glassflower(st, .095, (1.5, 1.2, .35), 8, GT).mv(0, -.05, 1.50)]); o += [nc.rot('z', 180).mv(x_, yr + .01, 1.55) for x_ in (-2.9, -1.45, 0, 1.45, 2.9)]
    pt = [(0, 8.30, 2.35, 5.30, .13), (1.95, 5.36, 3.55, 3.70, .11)]; f2, D2 = stepped(st, pt, [(0, 5.4, 0, 1, 0)], st.pick((.50, .30, .34), (.62, .55, .58), (1, 1, 1)), BT, rt=(.92, .92, .90), wood=wood, hh=.95, bw=.26, size=(.215, .195, 0), gt=GT, open_=(0,), xwall=2.9, seed=170, chof=lambda i: swan(st, 1.25, 'gilt', GT), soffit='paint', sofft=tuple(np.array(wood) * .8), fasc=.2, ridge=(.24, .15), step=.3, lap=.3, flash=None, lobe=.16, drop=.11); D0 = D2[0]          # ---- side porches
    lw = cusped([[(0, 4.02), (.10, 4.22), (.34, 4.34)], [(.34, 4.34), (.72, 4.46), (1.05, 4.26)], [(1.05, 4.26), (1.45, 4.16), (1.70, 3.72), (1.74, 3.50)], [(1.74, 3.50), (1.90, 3.52)]]); sp = [f2, fringe(st, lw, 5.05, 81, GT, (1, 1, 1), .24, .14, .10, .05).mv(0, .56, 0), slab(underroof(D0, -1.9, 1.9, 5.15, .30, 12), .55, 'goldvine'), vines(st, underroof(D0, -1.9, 1.9, 5.15, .30, 12), .55, .42, .20, 82, GT), frame_(underroof(D0, -1.9, 1.9, 5.15, .30, 12), .53, .07, .09, 'gilt', GT), box(3.9, .10, .5, .01, 'paint').tint(wood).mv(0, .66, 5.2)]
    sp += [both([ringcolumn(st, 3.72 - 1.0, .22, W).mv(2.72, .60, 1.0), ringcolumn(st, 5.3 - 1.0, .24, W).mv(1.98, .60, 1.0), box(.5, 4.0, .16, .02, W).mv(2.75, 2.4, 1.02), rl(2.6).rot('z', 90).mv(2.72, 2.2, 1.0), box(.30, 1.0, 2.8, .02, W).mv(2.74, 3.7, 2.4), bk.sc(.6, .7, .55).mv(2.92, .60, 3.62)]), flatmould(3.05, .25, 4.3, rp, W, step=3.), bigstep(st, 2.4, 1.0, 1.7, 7, 'paver', (1.1, .52, .30), y0=-1.45), lannawindow(st, GT, G, True).sc(1.12, 1, 1.08).mv(0, 3.98, 1.02), shaft(st, 3.6, .40, g=G).mv(1.62, 3.98, 1.0), shaft(st, 3.6, .40, g=G).mv(-1.62, 3.98, 1.0)] + [scrollcheek(st, 1.9, 1.0, .24).rot('z', -90).mv(s * 1.32, .25, 0) for s in (1, -1)]
    sp = join(sp); o += [sp.rot('z', 90).mv(12.3, 33.25, 0), sp.rot('z', -90).mv(-12.3, 33.25, 0)]; o.append(both(q)); hr = C2[0][0, 1]; o += [K.base(st, .46, 1.7, .40, 'limewash', .10).mv(0, 33.65, hr + .05), K.base(st, .34, .34, .60, 'gilt', .12).mv(0, 33.65, hr + .42), lathe([w for i in range(8) for w in ((.05, 1.0 + i * .22), (.40 * (1 - i * .105), 1.0 + i * .22), (.38 * (1 - i * .105), 1.05 + i * .22), (.05, 1.12 + i * .22))] + [(.03, 2.80), (.05, 2.9), (.02, 3.0), (.002, 4.0)], (16, 9, 9)[st.lod], 'gilt').tint(GT).mv(0, 33.65, hr)]
    if H_: o.append(lantern(st, .8, True).mv(0, 3.4, 5.2))
    p = join(o); p = stained(p, 0, 9.5, 23, st.pick(.10, .50, 0)) if 0 else p; B_ST[0] = st.k; p = weather(p, st); return whiten(p, st.pick((.93, .91, .88), (.80, .80, .75), (1, .97, .92)), 'whitelime').mv(0, -28., 0)
