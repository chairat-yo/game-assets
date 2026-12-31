"""The old city rebuilt from photographs: walls, gates, corner bastion, Three Kings square, Wat Umong, moat, ruins, temple kit.
Everything of brick is laid by `lay`: course after course, every brick a real block, so that openings, stepped tops and mouldings
show whole and half bricks as in the photos. Notes read from the photos stand above each builder."""
import numpy as np, math
from .geo import *
from . import kit as K, sdf as D, foam as WF
from .assets import asset
from .a_chedi import orientto, weather, rubble, flowers, stair, sub, erode, lotus, petals, around, niche, spire
RNG = np.random.default_rng
# ------------------------------------------------------------------ laying bricks
class Bond:
    """brick length and height, joint, share of half bricks, looseness, recess of the mortar, chamfer, materials"""
    def __init__(s, L=.285, H=.050, gap=.011, half=.38, jit=1., rec=.010, ch=.0035, m='firebrick', far='brickwall', mort=(.74, .64, .53), var=.19, hue=.045, fart=(1.25, 1.12, .98)): s.__dict__.update(locals()); del s.__dict__['s']; s.c = H + gap
# FIRE has flush joints: the photo shows a flat face
FIRE = Bond(jit=.55, rec=.0035, ch=.0022, mort=(.44, .36, .31), fart=(1.18, .88, .98)); BAS = Bond(.30, .052, .017, .34, 2.6, .030, .007, 'gatebrick', 'brickwall', (.30, .27, .25), .22, .045, (1.0, .95, .90)); OLD = Bond(.30, .063, .021, .34, 2.6, .030, .008, 'gatebrick', 'brickwall', (.40, .36, .32), .20, .045, (1.0, .95, .90)); UMO = Bond(.30, .052, .016, .34, 1.8, .022, .006, 'gatebrick', 'brickwall', (.46, .42, .37), .18, .04, (.95, .90, .84))
def bondof(st, b):
    if st.k != 'H': return b
    q = Bond(**{k: v for k, v in b.__dict__.items() if k != 'c'}); q.jit = b.jit * 1.5; q.rec = b.rec + (.006 if b.rec > .005 else .003); q.mort = tuple(np.array(b.mort) * .72); q.fart = (2.1, 1.6, 1.7) if b.m == 'firebrick' else b.fart; return q
def cross(X0, X1, Z0, Z1, holes):
    """cuts the pieces of one course at the holes (x0, z0, x1, z1)"""
    for a, b, c, d in holes:
        if d <= Z0 + 1e-6 or b >= Z1 - 1e-6: continue
        o = []
        for p, q in zip(X0, X1): o += [(p, min(q, a)), (max(p, c), q)] if q > a and p < c else [(p, q)]
        o = [(p, q) for p, q in o if q - p > .012]; X0, X1 = [p for p, _ in o], [q for _, q in o]
    return X0, X1
def lay(st, h, span, seed=0, bond=FIRE, y=None, holes=(), depth=.05, thick=None, soot=None, crust=None, tone=None, lost=None, z0=0., xo=0., tint=(1, 1, 1), caps=True, wob=None, crustm='lichenbrick', crustt=None, tops=None):
    """courses of brick from z0 up to z0 + h, front to -y. span(z) -> list of (x0, x1); y(z) -> front plane of the course (negative stands out).
    soot, crust, tone, lost: functions of the brick centres (x, z): 0..1 black algae, 0..1 share of bricks under lichen, factor (n,) or (n,3), share of lost bricks.
    tops: black algae on the upward faces of 'end' bricks (stepped edges, top course) or of 'all'"""
    b = bondof(st, bond); g = RNG(abs(int(seed)) + 11); nr = max(1, round(h / b.c)); rh = h / nr; k = (1, max(1, round(.26 / b.c)), max(1, round(.62 / b.c)))[st.lod]; y = y or (lambda z: 0.); R = []; prev = None
    if st.lod > 1:                                                             # lowest level: one quad per span and group of equal courses
        rows = [(r * rh, (r + 1) * rh, span(z0 + (r + .5) * rh), y(z0 + (r + .5) * rh)) for r in range(nr)]; G = []
        for a, e, s, q in rows:
            if G and abs(G[-1][3] - q) < .02 and len(G[-1][2]) == len(s) and (G[-1][1] - G[-1][0]) < rh * k * (9 if all(abs(u - v) < 1e-6 for i, j in zip(G[-1][2], s) for u, v in zip(i, j)) else 1) - 1e-6 and all(abs(u - v) < (.12, .12, .3)[st.lod] for i, j in zip(G[-1][2], s) for u, v in zip(i, j)): G[-1][1] = e
            else: G.append([a, e, s, q])
        V, T = [], []
        for a, e, s, q in G:
            for x0, x1 in s:
                if x1 - x0 < .02: continue
                B = q + (thick or max(depth, .12)); V.append([(x0, q, a), (x1, q, a), (x1, q, e), (x0, q, e)]); V += [[(x0, q, e), (x1, q, e), (x1, B, e), (x0, B, e)], [(x0, B, a), (x1, B, a), (x1, q, a), (x0, q, a)]]
                if thick: V.append([(x1, B, a), (x0, B, a), (x0, B, e), (x1, B, e)]); V += [[(x0, B, a), (x0, q, a), (x0, q, e), (x0, B, e)], [(x1, q, a), (x1, B, a), (x1, B, e), (x1, q, e)]]
        if not V: return Part()
        V = np.array(V, float); V[..., 2] += z0; p = boxuv(Part(V.reshape(-1, 3), np.arange(len(V) * 4).reshape(-1, 4), None, mid(b.far)), 0); c = p.v; t = np.array(b.fart) * np.asarray(tint)
        q = np.broadcast_to(t, c.shape).copy()
        if tone is not None: w = np.asarray(tone(c[:, 0], c[:, 2]), float); q = q * (w[:, None] if w.ndim == 1 else w)
        if soot is not None: q *= 1 - .70 * np.clip(soot(c[:, 0], c[:, 2]), 0, 1)[:, None]
        if crust is not None: w = np.clip(crust(c[:, 0], c[:, 2]), 0, 1)[:, None]; q = q * (1 - w) + w * np.array([.42, .52, .55] if crustt is None else st.pick([.30, .52, .20], [.24, .34, .18], [.3, .5, .3]))
        p = p.cp(c=q); return p if wob is None else p.map(wob)
    for r in range(nr):
        zc = z0 + (r + .5) * rh; S = span(zc)
        if not S: continue
        lo, hi = min(a for a, _ in S), max(c for _, c in S); n = int((hi - lo) / (b.L * .6)) + 4; ln = np.where(g.random(n) < b.half, .49, 1.) * (b.L + b.gap); ln = ln * (1 + g.normal(size=n) * .03 * b.jit); J = lo + xo - g.random() * b.L + np.r_[0, ln.cumsum()]; J = J[(J > lo - .5) & (J < hi + .5)]
        for a, c in S:
            e = [a] + [q for q in J if a + .055 < q < c - .055] + [c]; X0, X1 = [q + (b.gap / 2 if i else 0) for i, q in enumerate(e[:-1])], [q - (b.gap / 2 if i < len(e) - 2 else 0) for i, q in enumerate(e[1:])]; m = len(X0); E = np.arange(m); f0 = {round(X0[0], 6), round(X1[-1], 6)}
            if holes: X0, X1 = cross(X0, X1, zc - rh * .5, zc + rh * .5, holes)
            R += [(p, q, r * rh, y(zc), round(p, 6) in f0 or round(q, 6) in f0, a, c) for p, q in zip(X0, X1)]
    if not R: return Part()
    R = np.array(R, float); X0, X1, Z, Y, end, A, C = R.T; Z = Z + z0; xc, zc = (X0 + X1) / 2, Z + rh / 2; YB = Y + (thick or depth); keep = np.ones(len(X0), bool)
    if lost is not None: keep = g.random(len(X0)) >= lost(xc, zc)
    mo = []                                                                     # mortar: a set-back sheet (or core) that fills the joints
    a0, a1 = np.where(np.abs(X0 - A) < 1e-6, X0 + b.rec * .8 * (thick is not None), X0 - b.gap / 2), np.where(np.abs(X1 - C) < 1e-6, X1 - b.rec * .8 * (thick is not None), X1 + b.gap / 2); yf, yb = Y + b.rec, YB - (b.rec if thick else 0); e0, e1 = Z, Z + rh; m = len(X0)
    jn = np.r_[False, (np.abs(Z[1:] - Z[:-1]) < 1e-6) & (np.abs(X0[1:] - X1[:-1] - b.gap) < 1e-4)]; ix = np.arange(m); st_ = np.maximum.accumulate(np.where(jn, 0, ix)); go = np.where(~jn | ((ix - st_) % 4 == 0))[0]; en = np.r_[go[1:], m] - 1   # four bricks share one bed of mortar
    a0, a1, yf, yb, e0, e1 = a0[go], a1[en], yf[go], yb[go], e0[go], e1[go]; m = len(go)
    def qd(*P): return np.stack([np.stack([np.broadcast_to(t, (m,)) for t in p], 1) for p in P], 1)
    Q = [qd((a0, yf, e0), (a1, yf, e0), (a1, yf, e1), (a0, yf, e1))]
    if thick or depth > .06: Q += [qd((a0, yf, e1), (a1, yf, e1), (a1, yb, e1), (a0, yb, e1)), qd((a0, yb, e0), (a1, yb, e0), (a1, yf, e0), (a0, yf, e0))]
    if thick: Q += [qd((a1, yb, e0), (a0, yb, e0), (a0, yb, e1), (a1, yb, e1)), qd((a0, yb, e0), (a0, yf, e0), (a0, yf, e1), (a0, yb, e1)), qd((a1, yf, e0), (a1, yb, e0), (a1, yb, e1), (a1, yf, e1))]
    Q = np.concatenate(Q); mq = boxuv(Part(Q.reshape(-1, 3), np.arange(len(Q) * 4).reshape(-1, 4), None, mid('concrete'))).tint(np.array(b.mort) * np.asarray(tint)); mx, mz = Q[:, :, 0].mean(1), Q[:, :, 2].mean(1)
    if thick:                                                                  # end bricks are two headers behind one another
        i = np.where(end > 0)[0]; ym = Y[i] + thick / 2; X0, X1, Z, xc, zc, keep = (np.r_[q, q[i]] for q in (X0, X1, Z, xc, zc, keep)); Y2, B2 = np.r_[Y, ym + b.gap / 2], np.r_[YB, YB[i]]; B2[i] = ym - b.gap / 2; Y, YB = Y2, B2
    en_ = end > 0; en_ = (np.r_[en_, en_[i]] if thick else en_)[keep]; q = keep; X0, X1, Z, xc, zc, Y, YB = (t[q] for t in (X0, X1, Z, xc, zc, Y, YB)); m = len(X0); j = b.jit; y0 = Y - g.random(m) * .0045 * j + np.where(g.random(m) < st.pick(.02, .10, 0) * j, g.random(m) * b.rec * .65, 0); y1 = YB + (g.random(m) * .004 * j if thick else 0); c = b.ch * (1 + .6 * g.random(m) * (j > 1.5)); z_0, z_1 = Z + b.gap / 2, Z + rh - b.gap / 2; rx = g.normal(size=m) * .010 * j; dz = g.normal(size=m) * .0010 * j; cj = g.normal(size=(m, 4, 3)) * .0011 * j
    def ring(ins, yy): return np.stack([np.stack([u, yy + (u - xc) * rx, w + dz], 1) for u, w in ((X0 + ins, z_0 + ins), (X1 - ins, z_0 + ins), (X1 - ins, z_1 - ins), (X0 + ins, z_1 - ins))], 1) + cj
    uvo = g.random((m, 1, 2)) * 3; flush = np.zeros(m, bool)
    if not thick: yy_ = {round(q_, 5): y(z0 + (q_ + .5) * rh) for q_ in range(nr)}; row = np.round((Z - z0) / rh).astype(int); up, dn_ = (np.array([yy_.get(round(q_ + e_, 5), 9.) for q_ in row]) for e_ in (1, -1)); flush = (np.abs(up - Y) < .007) & (np.abs(dn_ - Y) < .007)
    V, f, vu, own = [], [], [], []; base_ = 0
    form = ((flush, [ring(c, y0), ring(0 * c, np.maximum(Y + b.rec, y0) + .004)]), (~flush, [ring(c, y0), ring(0 * c, y0 + c)] + ([ring(0 * c, y1 - c), ring(c, y1)] if thick else [ring(0 * c, y1)])))
    if st.lod: form = ((flush, [ring(0 * c, y0)]), (~flush & en_, [ring(0 * c, y0), ring(0 * c, y1)]), (~flush & ~en_, [ring(0 * c, y0), ring(0 * c, y1)], (0, 2)))    # middle level: the same bricks as bare faces, so nothing jumps when the level changes
    vt_ = []; expo = None if tops is None else np.ones(m, bool) if tops == 'all' else en_ | (Z > Z.max() - rh * 1.5)
    for ok, rr, *sd_ in form:
        if not ok.any(): continue
        W = np.concatenate(rr, 1)[ok]; cut_ = st.lod and len(rr) > 1 and st.k != 'S'; W = np.concatenate([W[:, :4], W] + ([W[:, -4:]] if thick else []), 1) if cut_ else W      # own corners for the front, so that bare bricks are lit as flat faces
        nv = W.shape[1]; q_ = np.ones((len(W), nv)); vt_.append(q_)
        if expo is not None and nv > 8: q_[np.ix_(np.where(expo[ok])[0], [6, 7, 10, 11])] = st.pick(.16, .24, 1)
        F = [[0, 1, 2, 3]] + [[a + i, a + (i + 1) % 4, a - 4 + (i + 1) % 4, a - 4 + i] for a in ((8,) if cut_ else range(4, nv, 4)) for i in (sd_[0] if sd_ else range(4))] + ([[nv - 1, nv - 2, nv - 3, nv - 4]] if thick else []); F = np.array(F); u_ = W[..., [0, 2]].copy(); u_[..., 1] -= W[..., 1]; u_[..., 0] += W[..., 1] * (0 if not thick else .6)
        V.append(W.reshape(-1, 3)); vu.append((u_ + uvo[ok]).reshape(-1, 2)); f.append((F[None] + np.arange(len(W))[:, None, None] * nv).reshape(-1, 4) + base_); own.append((np.repeat(np.where(ok)[0], len(F)), np.repeat(np.where(ok)[0], nv))); base_ += len(W) * nv
    V, vu, f = np.concatenate(V), np.concatenate(vu), np.concatenate(f); of_, ov_ = (np.concatenate([q_[k_] for q_ in own]) for k_ in (0, 1))
    v_ = 1 + (g.random(m) - .5) * 2 * b.var; t = np.clip(v_[:, None] * (1 + (g.random((m, 3)) - .5) * 2 * b.hue), .3, 1.6); P = np.stack([xc * .45, zc * .45, xc * 0 + seed * .37], 1); t *= (1 + .10 * vnoise(P, 1, 41, 2))[:, None]; dk = g.random(m) < .11; t[dk] *= (.62 + .2 * g.random(m))[dk][:, None] * np.array([1.04, .96, .92]); pl = g.random(m) < .07; t[pl] *= np.array([1.12, 1.16, 1.18]); ids = np.full(m, mid(b.m))
    def shade(x, z, t):
        if tone is not None: w = np.asarray(tone(x, z), float); t = t * (w[:, None] if w.ndim == 1 else w)
        if soot is not None: w = np.clip(soot(x, z), 0, 1); w = w if st.k == 'S' or len(x) != m else w * .40; t = t * (1 - w[:, None] * SO)
        return t
    SO = np.array(st.pick((.905, .885, .865), (.86, .83, .82), (.5, .5, .5)))
    if b.m == 'firebrick' and st.k != 'S': q = RNG(abs(int(seed)) + 991).random(m); t[q < .22] *= np.array([.84, .74, .80]); t[q > .86] *= np.array([1.10, 1.16, 1.02])      # maroon and orange ones in between
    t = shade(xc, zc, t)
    if crust is not None: k_ = crust(xc, zc) + .30 * vnoise(np.stack([xc * .9, zc * 2.2, xc * 0 + seed * .13], 1), 1, 43, 3) + .26 * (g.random(m) - .5); nb = np.clip((k_ - .02) / .48, 0, 1)[:, None]; k_ = k_ > .5; t = t * (1 - nb * (1 - np.array(st.pick((.60, .68, .80), (.52, .56, .54), (1, 1, 1)) if crustm == 'lichenbrick' else st.pick((.46, .62, .34), (.42, .50, .30), (1, 1, 1))))); mv_ = (.92 + .42 * vnoise(np.stack([xc[k_] * .7, zc[k_] * 1.1, xc[k_] * 0 + seed * .21], 1), 1, 45, 3))[:, None] if crustm != 'lichenbrick' else 1.; ids[k_] = mid(crustm); t[k_] = mv_ * (1 + (g.random((k_.sum(), 1)) - .5) * .30) * np.array(st.pick((.74, .80, .80), (1, 1, 1), (1, 1, 1)) if crustt is None else crustt)
    cv_ = (t * np.asarray(tint))[ov_]
    if st.k != 'S':                                                            # stains run over the joints: most of the soot is measured at the corners, not once per brick
        cv_ = cv_ * np.concatenate([q_.ravel() for q_ in vt_])[:, None]
        if soot is not None: w = np.clip(soot(V[:, 0], V[:, 2]), 0, 1); cv_ = cv_ * (1 - .66 * w[:, None] * SO)
    p = Part(V, f, vu[f], ids[of_], cv_); jd = 1. if soot is None else (1 - .50 * np.clip(soot(mx, mz), 0, 1))[:, None]; mq = mq.cp(c=np.repeat(shade(mx, mz, np.ones((len(mx), 3))) * jd, 4, 0) * mq.c)      # algae sits deepest in the joints
    if crust is not None and crustm != 'lichenbrick': w = crust(mx, mz) + .26 * vnoise(np.stack([mx * 1.3, mz * 2., mx * 0 + seed * .13], 1), 1, 44, 3) > .30; mq = mq.cp(m=np.where(w, mid(crustm), mq.m), c=np.where(np.repeat(w, 4)[:, None], np.array(crustt if crustt is not None else (1, 1, 1)) * st.pick(.62, .55, 1), mq.c))
    p = p + mq; return p if wob is None else p.map(wob)
def soft(f): return lambda x, z: np.clip(f(np.asarray(x, float), np.asarray(z, float)), 0, 1)
def nz2(x, z, f=1., seed=0, o=3): x = np.ravel(np.asarray(x, float)); z = np.ravel(np.asarray(z, float)); return vnoise(np.stack([x, z, x * 0 + seed * 1.7], 1), f, int(seed), o)
def pocket(st, rows, d=.34, m='brickwall', tint=(.40, .35, .32), back=True, through=None):
    """lining of a stepped hole: rows (z0, z1, half width) from the bottom; opening at y=0, runs to +y"""
    R = [(w, z) for a, b, w in rows for z in (a, b)]; Q = np.array(R + [(-w, z) for w, z in R[::-1]]); k = len(Q); d = through or d; o = []; V = []
    for i in range(k): a, b = Q[i], Q[(i + 1) % k]; V.append([(a[0], 0, a[1]), (a[0], d, a[1]), (b[0], d, b[1]), (b[0], 0, b[1])]) if np.hypot(*(a - b)) > 1e-6 else None
    p = boxuv(Part(np.array(V).reshape(-1, 3), np.arange(len(V) * 4).reshape(-1, 4), None, mid(m))); c = p.v[p.f].mean(1); n = np.cross(p.v[p.f[:, 2]] - p.v[p.f[:, 0]], p.v[p.f[:, 3]] - p.v[p.f[:, 1]]); ctr = np.array([0, d / 2, (rows[0][0] + rows[-1][1]) / 2]); i = p.flip() if (n * (ctr - c)).sum() < 0 else p; o.append(i)
    if back and not through: o.append(join([Part(np.array([(-w, d, a), (w, d, a), (w, d, b), (-w, d, b)], float), [[0, 1, 2, 3]], None, mid(m)) for a, b, w in rows]).tint((.45, .42, .40)))
    return boxuv(join(o)).tint(tint)
def hrects(rows, x, z): return [(x - w, z + a, x + w, z + b) for a, b, w in rows]
def rowsof(bond, *n):
    """stepped hole in whole courses: (courses, half width) from the bottom"""
    z, o = 0., []
    for k, w in n: o.append((z, z + k * bond.c, w)); z += k * bond.c
    return o
def stack(st, h, box_, seed=0, bond=FIRE, faces='fblr', depth=.05, holes=(), top=True, z0=0., cap=None, sh=None, **kw):
    """solid of courses standing at z0. box_(z) -> (x0, x1, y0, y1) of the course at height z. f front (-y), b back, l left (-x), r right"""
    b = bondof(st, bond); nr = max(1, round(h / b.c)); rh = h / nr; Z = z0 + (np.arange(nr) + .5) * rh; B = np.array([box_(z) for z in Z]); xm, ym = (B[:, 0].min() + B[:, 1].max()) / 2, (B[:, 2].min() + B[:, 3].max()) / 2; o = []; at = lambda z: B[min(nr - 1, max(0, int((z - z0) / rh)))]; dp = max(depth, float(np.abs(np.diff(B, axis=0)).max() if nr > 1 and depth < .5 else 0) + .02 if depth < .06 else depth); dp = min(dp, .16)
    def one(k):
        if k == 'f': return lay(st, h, lambda z: [(at(z)[0], at(z)[1])], seed, bond, lambda z: at(z)[2], holes, dp, z0=z0, **kw)
        if k == 'b': q = {n: ((lambda f: lambda x, z: f(-x, z))(v) if callable(v) and n in ('soot', 'crust', 'tone', 'lost') else v) for n, v in kw.items()}; return lay(st, h, lambda z: [(-at(z)[1], -at(z)[0])], seed + 1, bond, lambda z: -at(z)[3], [(-c, b_, -a, d) for a, b_, c, d in holes], dp, z0=z0, **q).rot('z', 180)
        s = -1 if k == 'l' else 1; q = {n: v for n, v in kw.items()}
        for n in ('soot', 'crust', 'tone', 'lost'):                            # the side faces see the same height, and their own x
            if callable(q.get(n)): f = q[n]; q[n] = (lambda f: lambda x, z: f(np.asarray(x) * 0 + (at(z0 + h / 2)[0] if s < 0 else at(z0 + h / 2)[1]) + .6 * np.asarray(x), z))(f)
        if s < 0: return lay(st, h, lambda z: [(-at(z)[3], -at(z)[2])], seed + 2, bond, lambda z: at(z)[0], (sh or {}).get('l', ()), dp, z0=z0, **q).rot('z', -90)
        return lay(st, h, lambda z: [(at(z)[2], at(z)[3])], seed + 3, bond, lambda z: -at(z)[1], (sh or {}).get('r', ()), dp, z0=z0, **q).rot('z', 90)
    o = [one(k) for k in faces]
    V, T, D_ = [], [], []                                                      # treads where a course steps back, soffits where it steps out
    for r in range(nr):
        x0, x1, y0, y1 = B[r]; zt = z0 + (r + 1) * rh; n = B[r + 1] if r + 1 < nr else None; u = B[r - 1] if r else None
        if (n is None and top) or (n is not None and (n[0] > x0 + .008 or n[1] < x1 - .008 or n[2] > y0 + .008 or n[3] < y1 - .008)): V.append([(x0, y0, zt - .004), (x1, y0, zt - .004), (x1, y1, zt - .004), (x0, y1, zt - .004)])
        if u is not None and (u[0] > x0 + .02 or u[1] < x1 - .02 or u[2] > y0 + .02 or u[3] < y1 - .02): D_.append([(x0, y1, z0 + r * rh + .004), (x1, y1, z0 + r * rh + .004), (x1, y0, z0 + r * rh + .004), (x0, y0, z0 + r * rh + .004)])
    W = V + D_
    if W: W = np.array(W, float); ins = .010 if st.lod == 0 else 0.; c = W.mean(1, keepdims=True); W[..., :2] = c[..., :2] + (W[..., :2] - c[..., :2]) * (1 - ins / np.maximum(np.abs(W[..., :2] - c[..., :2]), .05)); p = boxuv(Part(W.reshape(-1, 3), np.arange(len(W) * 4).reshape(-1, 4), None, mid('brickwall'))); t = np.array(cap or st.pick((.62, .56, .50), (.42, .42, .36), (1, 1, 1))); o.append(p.tint(t))
    return join(o)
# ------------------------------------------------------------------ name plates
_NP = {}
def word(st, key, h, m='rubber', tint=(.07, .065, .06), d=.004):
    """flat inlaid lettering, centred in x, letters about 1.2 h high on z=0, facing -y at y=-d"""
    import os
    if not _NP: _NP.update(np.load(os.path.join(os.path.dirname(os.path.abspath(__file__)), 'data', 'oldr_text.npz')))
    t = _NP[key + '_t'].astype(float) * h; V = np.stack([t[..., 0], np.full(t.shape[:2], -d), t[..., 1]], -1).reshape(-1, 3); f = np.arange(len(V)).reshape(-1, 3); c = np.cross(V[f[:, 1]] - V[f[:, 0]], V[f[:, 2]] - V[f[:, 0]])[:, 1]; f[c > 0] = f[c > 0][:, ::-1]; return boxuv(Part(V, np.c_[f, np.full(len(f), -1)], None, mid(m))).tint(tint)
def ribbon(P, w, d=.004, m='rubber', tint=(.07, .065, .06), n=None):
    """flat pen stroke in the x-z plane, thick in the middle and thin at both ends"""
    P = catmull(np.array(P, float), 5); T = nz(np.gradient(P, axis=0)); N = np.stack([-T[:, 1], T[:, 0]], 1); t = np.linspace(0, 1, len(P)); k = w / 2 * np.clip(.35 + 1.5 * np.sin(np.pi * t) ** .8, 0, 1)[:, None]; A, B = P - N * k, P + N * k; g = grid(np.stack([np.c_[A[:, 0], np.full(len(P), -d), A[:, 1]], np.c_[B[:, 0], np.full(len(P), -d), B[:, 1]]], 1), m); return orientto(boxuv(g), (0, -1, 0)).tint(tint)
LANNA_THAPHAE = [[(218, 478), (224, 530), (262, 561), (303, 543), (326, 488), (330, 430), (352, 394)], [(425, 548), (382, 556), (356, 520), (366, 474), (404, 456), (436, 486), (432, 540)], [(436, 486), (470, 460), (512, 472), (532, 512), (512, 552), (480, 556)], [(476, 584), (478, 628), (518, 641), (566, 630)], [(692, 480), (660, 462), (590, 470), (560, 512), (572, 552), (628, 562), (668, 545), (668, 500), (636, 484), (612, 506), (632, 530)], [(676, 392), (688, 415), (682, 446)], [(722, 478), (762, 455), (800, 488), (794, 538), (752, 562), (722, 545)], [(916, 526), (912, 478), (878, 456), (842, 492), (846, 542), (872, 560), (888, 536), (868, 514)], [(1026, 526), (1018, 476), (982, 456), (946, 494), (952, 544), (980, 562), (994, 536), (976, 512)], [(1112, 556), (1068, 542), (1058, 492), (1092, 458), (1136, 480), (1168, 456), (1208, 478), (1216, 520), (1192, 554), (1152, 548)]]
def plate(st, w, h, thai, eng, lanna=None, m='bronze', tint=(2.3, 2.35, 2.2), ink=(.35, .35, .35), scroll=True):
    """name plate of patinated sheet metal, centred on the origin, back at y=0; Thai, Lanna script and English"""
    o = [box(w, .05, h, .006, m).tint(tint).mv(0, -.025, 0)] + [cyl(.012, .012, .03, 9, .003, 'steel').rot('x', 90).mv(sx * (w / 2 - .04), -.045, sz * (h / 2 - .04)) for sx in (-1, 1) for sz in (-1, 1)]
    if st.lod > 1: return join(o)
    y = -.051; s = h / .88; z1, z2 = (.13, -.345) if lanna else (.02, -.27)
    a = _w(thai); hh = min(.17 * s * 1.05, w * .74 / a); o.append(word(st, thai, hh, tint=ink).mv(0, y, z1 * s)); b = _w(eng); o.append(word(st, eng, min(.085 * s, w * .56 / b), tint=ink).mv(0, y, z2 * s))
    if st.k == 'H' and ink[0] > 1:                                             # painted letters: faded, single ones gone
        def faded(p, wd, sd): r = RNG(sd).random(64) > .24; i = np.floor(p.v[p.f[:, 0], 0] / wd).astype(int) + 32; q = p.mat('limewash').tint((.62 / ink[0], .60 / ink[1], .50 / ink[2])); k = r[np.clip(i, 0, 63)]; return Part(q.v, q.f[k], q.uv[k], q.m[k], q.c)
        o[-2:] = [faded(o[-2], hh * .95, 31), faded(o[-1], .06, 37)]
    if st.lod: return join(o)
    if lanna: o += [ribbon([((x - 725) / 1410 * w, (460 - z) / 840 * h) for x, z in q], .026 * s, tint=ink).mv(0, y, 0) for q in lanna]
    if scroll:
        q = .13 * s; e = .045 * s
        for sx in (-1, 1):
            for sz in (-1, 1):
                t = np.linspace(0, 1, 9); a_ = t * 9.2; r = q * .42 * (1 - .82 * t); sp = np.c_[q * .62 + np.cos(a_ + 3.6) * r, q * .62 + np.sin(a_ + 3.6) * r]; L = [ribbon(sp, .020 * s, tint=ink), ribbon([(q * 1.0, q * .22), (q * 1.45, q * .34), (q * 1.9, q * .10), (q * 2.4, q * .02)], .030 * s, tint=ink), ribbon([(q * .22, q * 1.0), (q * .34, q * 1.45), (q * .10, q * 1.9), (q * .02, q * 2.4)], .030 * s, tint=ink), ribbon([(.0, q * .9), (.02, .02), (q * .9, .0)], .014 * s, tint=ink)]
                for u in L: v = u.v * [-sx, 1, -sz] + [sx * (w / 2 - e), 0, sz * (h / 2 - e)]; o.append(orientto(u.cp(v=v), (0, -1, 0)).mv(0, y, 0))
        o += [box(w * .52, .004, .006 * s, 0, 'rubber').tint(ink).mv(0, y - .002, sz * (h / 2 - e)) for sz in (-1, 1)] + [box(.006 * s, .004, h * .30, 0, 'rubber').tint(ink).mv(sx * (w / 2 - e), y - .002, 0) for sx in (-1, 1)]
    return join(o)
def _w(k):
    word(None, k, 1.); t = _NP[k + '_t']; return float(t[..., 0].max() - t[..., 0].min())
# ------------------------------------------------------------------ the rebuilt wall at Tha Phae
# Read from Commons photos 20171105 .. 9784, 201703291111a, (2026) IMG 05, Chiang Mai (25), (12), (75); scale from people (1.65 m) and the merlon rhythm:
#  - brick 28 x 5 cm with 1 cm lime joints (course 6.1 cm), whole and half bricks mixed; colour sunlit #d09a6f, darker ones #a36946
#  - wall 3.45 m to the ledge, merlons 1.23 m more, one merlon every 1.33 m (three in a 4 m module), 1.13 m wide, 0.2 m gap, 0.52 m thick
#  - merlon: straight sides to 60 % of its height, then steps of one course to a blunt top 0.3 m wide, a cross-shaped hole of three courses
#  - cornice: four courses each stepping out 2.5 cm, a dark cement ledge, then four courses stepping back to the merlons; all black with algae on top
#  - drain holes under every gap at 0.95 m: three courses 19 cm wide, two courses 11 cm wide; framed vents 0.7 x 0.45 m low beside the gate
#  - gate opening 4.6 m; piers 1.2 m wide rising to 5.8 m with a sloping outer shoulder, two rings of mouldings and a moulded foot;
#    the passage is 3.8 m deep: pier, merlon, pier
#  - round timber posts 0.45 m thick, 5.6 m high; plank leaves 3.5 m high stand open along the passage, weathered grey with warm brown patches
#  - behind, towards the road, the wall is plain without cornice
ZL, MH, MP, WT = 3.45, 1.23, 4 / 3, .85                                         # ledge, merlon height, merlon pitch, half thickness of the wall
def cornice(z, zt=ZL, c=.061, out=.027):
    """how far the wall face stands out at height z"""
    k = (z - (zt - 5 * c)) / c                                                   # course number from the first oversailing one
    return np.where(k < 0, 0., np.where(k < 4, (np.floor(np.clip(k, 0, 3.99)) + 1) * out, np.where(k < 5, 4.6 * out, 0.)))
def mprof(t): return np.interp(t, [0, .57, .63, .70, .78, .85, .91, .96, 1.], [1, 1, .95, .85, .70, .55, .41, .30, .24])
def merl(st, w=1.215, h=MH, t=.52, seed=0, bond=FIRE, clip=None, hole=True, soot=.55, prof=mprof, top=1., crust=0., **kw):
    """one merlon laid of whole courses, centred, standing on z=0, front at y=-t/2. clip (x0, x1) cuts it at a neighbour; top < 1 breaks it off"""
    g = RNG(seed + 5); hw = lambda z: w / 2 * float(prof(np.array(z / h))); rag = lambda x: top * h + (.10 * h * nz2([x], [seed], 2.3, seed)[0] if top < 1 else 0)
    def span(z):
        a = hw(z); lo, hi = -a, a
        if clip: lo, hi = max(lo, clip[0]), min(hi, clip[1])
        if hi - lo < .06: return []
        if top >= 1: return [(lo, hi)]
        X = np.arange(lo, hi, .07); ok = np.array([z < rag(x) for x in X]); o = []; s = None
        for x, q in zip(X, ok):
            if q and s is None: s = x
            if not q and s is not None: o.append((s, x)); s = None
        if s is not None: o.append((s, hi))
        return [q for q in o if q[1] - q[0] > .10]
    c = bondof(st, bond).c; nr_ = round(h / c); hr = rowsof(bond, (1, .034), (1, .085), (1, .034)) if nr_ > 8 else rowsof(bond, (1, .045), (1, .115), (1, .045)) if nr_ > 6 else rowsof(bond, (1, .11), (1, .045)); zc = round(h * .40 / c) * c if nr_ > 8 else c      # low merlons: the hole keeps to the lower half, whole courses stay above it
    so = soft(lambda x, z: soot * (1.25 * np.clip((z / h - .50 + .35 * nz2(x, z * .6, 2.2, seed + 3)) / .22, 0, 1) * (.42 + 1.1 * nz2(x, z, 4.1, seed + 4)) + .35 * np.clip(1 - z / .16, 0, 1) + .85 * np.clip(nz2(x * 1.6, z * .45, 1.7, seed + 9) - .10, 0, 1))); cr = (lambda x, z: np.clip(crust * (.3 + z / h) + .5 * crust * nz2(x, z, 2.5, seed), 0, 1)) if crust else None
    if st.k == 'N' and bond is FIRE:                                            # a few single bricks at the edges are newer and lighter, or gone
        ed = lambda x, z: np.abs(x) > w / 2 * np.array([float(prof(np.array(min(q / h, 1.)))) for q in z]) - .20; kw.setdefault('lost', lambda x, z: .055 * (ed(x, z) | (z > h * .72))); kw.setdefault('tone', lambda x, z: 1 + .34 * (ed(x, z) & (nz2(x, z, 9., seed + 21) > .34)) * .7)
    p = lay(st, h, span, seed, bond, holes=hrects(hr, 0, zc) if hole and st.lod == 0 and not clip else (), thick=t, soot=so, crust=cr, tops=None if st.k == 'S' else 'end', **kw); return p.mv(0, -t / 2, 0)
def wallrun(st, x0, x1, gaps, seed=0, bond=FIRE, vents=(), ends=(1, 1), half=(), drains=True, back=True, topf=None):
    """wall between x0 and x1 with cornice, drain holes and merlons. gaps: x of the gaps between merlons"""
    o = []; H = st.k == 'H'; c = bond.c; nr = round(ZL / c); f = lambda z: -WT - float(cornice(z)); gx = np.array(gaps); L = x1 - x0
    streak = soft(lambda x, z: .30 * np.exp(-(np.abs(x[:, None] - gx[None] - .05 * np.sin(z[:, None] * 3)).min(1) / .09) ** 2) * np.clip((z - 1.2 - 1.2 * nz2(x, 0 * z, .7, seed + 31)) / 1.6, 0, 1) * (.65 + .8 * nz2(x, z * .6, 1.3, seed)) + st.pick(1.15, .95, .95) * np.clip((z - st.pick(2.93, 3.02, 3.02) + .22 * nz2(x, z * .3, 2.2, seed + 32)) / .30, 0, 1) * (.70 + .8 * nz2(x, z * 1.4, 2.6, seed + 1)) + .62 * np.clip((z - 2.35 - 1.3 * nz2(x, 0 * z, 1.7, seed + 33)) / .9, 0, 1) * np.clip(1.9 * nz2(x * 2.6, z * .10, 1.2, seed + 34) - .18, 0, 1) + st.pick(0, .16, 0) * np.clip(1 - z / .45, 0, 1) + st.pick(0, .35, 0) * np.clip(nz2(x, z * .35, .8, seed + 2) + .1, 0, 1)); dust = np.array(st.pick((.22, .46, .62), (.06, .16, .16), (0, 0, 0)))      # dust that splashing rain leaves on the lowest half metre
    grey_ = np.array(st.pick((-.16, .10, .26), (0, 0, 0), (0, 0, 0)))                    # the algae is grey-black, not dark red
    tone = lambda x, z: (1 + grey_ * np.clip((z - 2.95) / .35, 0, 1)[:, None]) * (1 + .16 * nz2(x, z, .35, seed + 4))[:, None] * (1 + np.array([.02, -.05, -.05]) * nz2(x, z, .55, seed + 6)[:, None]) * (1 + dust * (np.clip(1 - z / (.50 + .16 * nz2(x, 0 * z, .9, seed + 35)), 0, 1) ** .7 * (.62 + .55 * nz2(x, z, 2.4, seed + 36)))[:, None])
    top = topf or (lambda x: 99.); hr = rowsof(bond, (3, .095), (2, .052)); hz = round(.95 / c) * c; dx = [x - .10 for x in gx if x0 + .1 < x - .10 < x1 - .08] if drains else []; hs = [r for x in dx for r in hrects(hr, x, hz)] + [(x - .30, z, x + .30, z + .38) for x, z in vents]
    los = (lambda x, z: st.pick(0, .015, 0) + st.pick(0, .5, 0) * np.clip(nz2(x, z, .9, seed + 8) - .42, 0, 1) + (z > ZL - .3) * st.pick(.0, .10, 0)) if H else None; cr = (lambda x, z: .55 * np.clip(nz2(x, z, .7, seed + 5) + .15 - .25 * np.clip(z - 1.2, 0, 1), 0, 1)) if H else None
    o.append(lay(st, ZL, lambda z: [(x0, x1)], seed, bond, f, hs if st.lod == 0 else [], .16 if st.lod == 0 else .1, soot=streak, tone=tone, lost=los, crust=cr))
    if st.lod == 0:
        o += [pocket(st, hr, .30).mv(x, -WT + .012, hz) for x in dx]
    for x, z in vents: o += vent(st).mv(x, -WT, z),
    ty = st.pick((.085, .070, .062), (.20, .20, .16), (1, 1, 1)); zt = ZL + 4 * c                                      # ledge: steps back to the merlons
    o.append(lay(st, 4 * c, lambda z: [(x0, x1)], seed + 40, bond, lambda z: -WT - .085 + .052 * int((z - ZL) / c), depth=.16, z0=ZL, soot=lambda x, z: np.clip(st.pick(.94, .80, .80) + .70 * nz2(x, z, 2.1, seed + 7), 0, 1), tone=None if st.k != 'N' else lambda x, z: np.ones((len(x), 1)) * (.86, 1.28, 1.52), lost=(lambda x, z: x * 0 + .22) if H else (lambda x, z: .035 + .20 * (nz2(x, z * 0, 2.7, seed + 9) > .42)), crust=cr, tops='all')); o.append(box(L, .10, .028, .006, 'slab').tint(ty).mv((x0 + x1) / 2, -WT - .070, ZL - .002))
    M0 = -WT + .10; T_ = .52
    if back: o.append(lay(st, ZL + 4 * c, lambda z: [(-x1, -x0)], seed + 50, bond, lambda z: -WT, soot=soft(lambda x, z: 1.1 * np.clip(nz2(x + z * .8, z * .35, .75, seed + 12) - .06, 0, 1) + .60 * np.clip((z - 3.3) / .3, 0, 1) * (.5 + nz2(x, z, 1.6, seed + 13))), tone=tone, lost=los, crust=cr).rot('z', 180))
    w = grid(np.array([[[x, y, ZL + 4 * c - .006] for y in (M0 - .02, WT - .02)] for x in np.linspace(x0, x1, max(2, int(L)))]), 'brickwall'); o.append(orientto(boxuv(w), (0, 0, 1)).tint(st.pick((.24, .20, .19), (.40, .40, .33), (1, 1, 1))))
    e = np.array([(-WT, 0), (WT, 0), (WT, zt - .01), (M0, zt - .01), (-WT - .08, ZL), (-WT, ZL - .3)]);
    for s, x in ((-1, x0), (1, x1)):
        if ends[(s + 1) // 2]: o.append(orientto(ngon(np.c_[np.full(len(e), x - s * .004), e]  , 'brickwall'), (s, 0, 0)).tint((.86, .64, .60) if bond is FIRE else st.pick((1.12, 1.25, 1.30), (.62, .62, .58), (1, 1, 1))))
    g = RNG(seed + 77); G = sorted(gx)
    for i, (a, b) in enumerate(zip(G[:-1], G[1:])):
        cx = (a + b) / 2; hw = 1.215 / 2
        if cx + hw < x0 + .02 or cx - hw > x1 - .02: continue
        cl = (x0 - cx, x1 - cx) if cx - hw < x0 - .001 or cx + hw > x1 + .001 else None; tp = 1. if not H or g.random() < .62 else .25 + .6 * g.random()
        o.append(merl(st, 1.215, MH, T_, seed + 100 + i, bond, cl, top=tp, soot=st.pick(.85, .95, 0), crust=st.pick(0, .35, 0)).mv(cx, M0 + T_ / 2, zt))
    return join(o)
def vent(st):
    """small framed air hole of rough cement with a board behind, centred in x, standing on z=0"""
    m = 'concrete'; t = (.66, .63, .58); return join([box(.76, .10, .075, .012, m).tint(t).mv(0, -.03, .415), box(.76, .10, .075, .012, m).tint(t).mv(0, -.03, -.035), box(.075, .10, .38, .012, m).tint(t).mv(-.335, -.03, .19), box(.075, .10, .38, .012, m).tint(t).mv(.335, -.03, .19)] + pock(.60, .38, .16) + [box(.60, .02, .38, 0, 'greywood').tint((1.1, .85, .68)).mv(0, .15, .19)])
def pock(w, h, d): V = np.array([[(-w / 2, 0, 0), (w / 2, 0, 0), (w / 2, d, 0), (-w / 2, d, 0)], [(-w / 2, d, h), (w / 2, d, h), (w / 2, 0, h), (-w / 2, 0, h)], [(-w / 2, d, 0), (-w / 2, d, h), (-w / 2, 0, h), (-w / 2, 0, 0)], [(w / 2, 0, 0), (w / 2, 0, h), (w / 2, d, h), (w / 2, d, 0)]], float); return [boxuv(Part(V.reshape(-1, 3), np.arange(16).reshape(4, 4), None, mid('brickwall'))).tint((.45, .38, .34))]
def prathip(st, flame=True):
    """little clay lamp of the northern lamp festival, 9 cm wide, with a burning wick"""
    if st.lod == 2: return Part()
    n = 12 if st.lod == 0 else 7; o = [lathe([(.026, 0), (.030, .004), (.045, .026), (.046, .032), (.041, .032), (.034, .016), (0, .012)], n, 'brick', cap=False).tint((.85, .62, .48)), lathe([(.036, .020), (0, .022)], n, 'limewash', cap=False).tint((.95, .82, .55))]
    return join(o + ([lathe([(.001, .020), (.0095, .036), (.0055, .060), (.0005, .084)], 7, 'glow', cap=False).mv(.006, 0, 0)] if flame else []))
def ontop(p, x, y, zmax=99.):
    """height of the highest surface of p under the point (x, y), at most zmax"""
    f = np.where(p.f < 0, p.f[:, [2]], p.f); T = np.concatenate([f[:, [0, 1, 2]], f[:, [0, 2, 3]]]); a, b, c = (p.v[T[:, i]] for i in range(3)); d = (b[:, 0] - a[:, 0]) * (c[:, 1] - a[:, 1]) - (b[:, 1] - a[:, 1]) * (c[:, 0] - a[:, 0]); ok = np.abs(d) > 1e-10; d = np.where(ok, d, 1.); u = ((x - a[:, 0]) * (c[:, 1] - a[:, 1]) - (y - a[:, 1]) * (c[:, 0] - a[:, 0])) / d; w = ((b[:, 0] - a[:, 0]) * (y - a[:, 1]) - (b[:, 1] - a[:, 1]) * (x - a[:, 0])) / d; z = a[:, 2] + u * (b[:, 2] - a[:, 2]) + w * (c[:, 2] - a[:, 2]); k = ok & (u >= -1e-6) & (w >= -1e-6) & (u + w <= 1 + 1e-6) & (z < zmax); return float(z[k].max()) if k.any() else 0.
def lamps(st, p, P, extra=None):
    """the one thing somebody still cares for: clay lamps set down on p at (x, y[, highest z]), each on the ground under it; not in daylight"""
    if st.k != 'H' or st.lod == 2: return p
    q = prathip(st); o = [p]
    for i, a in enumerate(P): z = min(ontop(p, a[0] + e * .02, a[1] + g_ * .02, a[2] if len(a) > 2 else 99.) for e, g_ in ((-1, -1), (1, 1), (-1, 1), (1, -1))); o.append(q.rot('z', 70 * i).mv(a[0], a[1], z - .002))
    if extra: x, y, r, sd = extra[:4]; o.append(flowers(st, r, sd).mv(x, y, ontop(p, x, y, extra[4] if len(extra) > 4 else 99.) - .004))
    return join(o)
MODG = [-2 - MP / 2 + MP / 2 + i * MP for i in range(4)]                         # gaps of the 4 m module: -2, -.667, .667, 2
def growth(st, L, seed, items, n=None):
    """plants borrowed from the nature set, for the abandoned version: items (name, x, y, z, rot, scale)"""
    from .assets import REG
    o = []
    for name, x, y, z, r, s in items:
        if name in REG:
            p = REG[name]['fn'](st)
            if name == 'IvyWall' and st.k == 'H': p = (p.sc(-1, 1, 1) if int(abs(x) * 10) % 2 else p).tint((.50, .74, .42))      # wet and green, not one clump twice
            if name in ('WaterHyacinth', 'LotusPads') and st.k == 'H': p = p.tint((.40, .345, .36))      # dead leaves: brown-grey
            o.append(p.sc(s).rot('z', r).mv(x, y, z))
    return o
@asset('CityWall_Straight', 'Old City', 'กำแพงเมือง ช่วงตรง')
def wall(st):
    o = [wallrun(st, -2., 2., MODG, 1100)]
    if st.k == 'H' and st.lod == 0: o += growth(st, 4, 1, [('IvyWall', .9, -WT - .03, .02, 0, 1.0), ('GrassTuft_B', -1.2, -WT - .25, 0, 40, .55), ('FernCluster', .2, -.1, ZL + .23, 0, .45), ('GrassTuft_A', -1.1, .35, ZL + .22, 70, .7)])
    return lamps(st, join(o), [(-.667, -.40)])
# ------------------------------------------------------------------ Tha Phae Gate
def pierbox(x0, x1, y0, y1, c=.061, zt=ZL, H=5.78, side=1, slope=True):
    """half-timber of the profile: extents of each course. The shaft is x0..x1, y0..y1; the moulding stands out on all sides but the jamb gets less"""
    P = [(1, .16), (1, .135), (1, .11), (1, .085), (1, .06), (3, .035), (1, .075), (2, .035), (1, .06), (1, .09), (1, .12), (1, .12), (1, .08), (1, .04)]; foot = np.repeat([e for _, e in P], [n for n, _ in P]); U = [(1, .03), (1, .06), (1, .09), (1, .12), (1, .14), (1, .11), (1, .08), (1, .05), (1, .02), (1, .055), (1, .02), (2, .0), (1, .03), (1, .06), (1, .09), (1, .12), (1, .13), (1, .095), (1, .06), (1, .03)]; up = np.repeat([e for _, e in U], [n for n, _ in U]); k0 = round((zt - 5 * c) / c); z2 = (k0 + len(up)) * c
    def f(z):
        k = int(z / c); e = foot[k] if k < len(foot) else up[k - k0] if k0 <= k < k0 + len(up) else 0.; a, b, p, q = x0 - e, x1 + e, y0 - e, y1 + e; i = min(1., .75)
        if slope and z > z2 + .30:                                               # the outer shoulder leans back course by course to a top .62 m wide
            u = (z - z2 - .30) / (H - z2 - .30); cut = (x1 - x0 - .60) * min(1., u * 1.06)
            if side > 0: b = x1 - cut
            else: a = x0 + cut
        if side > 0: a = x0 - e * .7
        else: b = x1 + e * .7
        return a, b, p, q
    return f
def pier(st, side, y0, y1, seed, x=2.32, w=1.16, bond=FIRE, H=5.78, **kw):
    x0, x1 = (x, x + w) if side > 0 else (-x - w, -x); f = pierbox(x0, x1, y0, y1, bond.c, side=side, H=H); mo = lambda z: np.clip((z - 3.1) / .1, 0, 1) * np.clip((4.55 - z) / .1, 0, 1)
    so = soft(lambda x, z: .72 * mo(z) * (.40 + 1.3 * nz2(x, z * 2.2, 2.3, seed)) + .80 * np.clip((z - 4.7) / .6, 0, 1) * (.32 + 1.4 * nz2(x, z, 1.9, seed + 1)) + .25 * np.clip(nz2(x * 1.5, z * .4, 1.1, seed + 2), 0, 1) + st.pick(0, .22, 0) * np.clip(1 - z / .5, 0, 1) + st.pick(0, .30, 0) * (.5 + nz2(x, z, .8, seed + 5)))
    H_ = st.k == 'H'; cr = (lambda x, z: .5 * np.clip(nz2(x, z, .8, seed + 7) + .1, 0, 1)) if H_ else None
    return stack(st, H, f, seed, bond, soot=so, crust=cr, lost=(lambda x, z: .02 + .25 * np.clip(z - 5.0, 0, 1)) if H_ else None, tone=lambda x, z: (1 + .10 * nz2(x, z, .5, seed + 3))[:, None] * (1 + np.array(st.pick((.14, .30, .40), (.06, .16, .16), (0, 0, 0))) * (np.clip(1 - z / .5, 0, 1) * (.5 + .6 * nz2(x, z, 2.4, seed + 36)))[:, None]), cap=st.pick((.17, .14, .135), (.26, .27, .22), (1, 1, 1)), tops='end', **kw)
def oldpost(st, r, h, seed=0):
    """round teak post, silver-grey, slightly waisted, with an iron band and drying cracks"""
    n = st.n(28, 10); z = np.linspace(0, h, 14 if st.lod == 0 else 4); g = RNG(seed); a = np.arange(n) * 2 * np.pi / n; R = r * (1 + .020 * np.cos(2 * a + 1.) + .012 * np.cos(5 * a + seed))
    if st.lod == 0:
        for q in g.integers(0, n, 5): R[q] -= r * .055
    P = np.stack([np.stack([np.cos(a) * R * k, np.sin(a) * R * k, np.full(n, u)], 1) for u, k in zip(z, 1 + .02 * np.sin(z * 1.7 + seed) - .03 * z / h)], 1); per = np.r_[0, np.full(n, 2 * np.pi * r / n).cumsum()]; q = grid(P, 'greywood', np.stack(np.meshgrid(per, z, indexing='ij'), -1)[..., ::-1], wu=True); q = q if (normals(q)[:, :2] * q.v[:, :2]).sum() > 0 else q.flip(); t = 1 + .22 * nz2(np.tile(z, n), np.repeat(a, len(z)), 1.1, seed); q = q.tint(np.clip(t, .5, 1.3)[:, None] * np.array(st.pick((.82, .80, .80), (.75, .77, .72), (1, 1, 1)))); o = [q, ngon(P[:, -1], 'greywood').tint((.8, .78, .75))]
    o += [lathe([(r * 1.0, u), (r * 1.06, u + .01), (r * 1.06, u + .055), (r * 1.0, u + .065)], n, 'steel', cap=False).tint((.42, .36, .33)) for u in (h * .24, h * .63)]; o.append(lathe([(r * 1.35, 0), (r * 1.35, .05), (r * 1.2, .09)], n, 'concrete').tint((.8, .76, .70))); return join(o)
def leafdoor(st, w=2.12, h=3.48, seed=0):
    """plank leaf: hinge at x=0, runs to +x, both faces dressed; open slots at the foot and a small iron wheel at the free end"""
    m = 'greywood'; g = RNG(seed); H = st.k == 'H'; o = []; t = .07; z0 = .10; Z = [z0, z0 + .52, z0 + 1.86, h - .02]; T = lambda: np.array(st.pick((.62, .58, .56), (.58, .58, .54), (1, 1, 1))) * st.tints(1, .10, .02)[0]
    for x in (.09, w - .09): o.append(box(.18, t * 2, h, .012, m, True, 2).tint(T()).mv(x, 0, z0 - .02))
    for z, q in ((z0 + .10, .18), (z0 + .50, .15), (z0 + 1.78, .15), (h - .02, .17)): o.append(box(w - .34, t * 1.9, q, .010, m, grain=0).tint(T()).mv(w / 2, 0, z))
    o.append(box(w + .10, t * 2.5, .09, .012, m, grain=0).tint(T() * .7).mv(w / 2, 0, h + .13))
    for x in (w * .36, w * .68): o.append(box(.16, t * 1.6, .26, .008, m, grain=2).tint(T()).mv(x, 0, z0 + .30))
    for a, b in ((Z[1] + .04, Z[2] - .06), (Z[2] + .06, Z[3] - .08)):
        n = 11; e = np.linspace(.18, w - .18, n + 1)
        for i in range(n):
            if H and g.random() < .14: continue
            L = b - a; k = 1 if st.lod else 5; q = box(e[1] - e[0] - .006, .038, L, .004, m, grain=2).uvm(1, o=tuple(g.random(2) * 4)); v = q.v; z = v[:, 2] / L + .5; warm = np.array(st.pick((1.02, .66, .46), (.62, .55, .46), (1, 1, 1))); 
            if not st.lod:                                                       # rain bleaches the lower part; under the rail the old brown stays
                h0, r0, br, uo = .72 + .16 * g.random(), g.random(), st.tints(1, .12, .02)[0], float(g.random() * 4); P = []
                for j in range(6):
                    b_ = box(e[1] - e[0] - .006, .038, L / 6 + 1e-4, 0 if 0 < j < 5 else .003, m, grain=2).mv(0, 0, (j - 2.5) * L / 6); f_ = np.clip(1 - np.abs(b_.v[:, 2] / L + .5 - h0) / (.30 + .25 * r0), 0, 1) ** 1.2 * (.35 + .65 * r0); P.append(b_.uvm(1, o=(uo, 0)).tint((np.array(st.pick((.56, .53, .52), (.52, .53, .50), (1, 1, 1))) * (1 - f_[:, None]) + f_[:, None] * warm) * br))
                q = join(P)
            else: q = q.tint((.66, .56, .50))
            o.append(q.rot('y', g.normal() * st.pick(.05, .6, 0)).mv((e[i] + e[i + 1]) / 2, 0, (a + b) / 2))
    if st.lod < 2: o.append(lathe([(.02, -.03), (.10, -.03), (.115, -.02), (.115, .02), (.10, .03), (.02, .03)], 18, 'steel').rot('x', 90).tint((.55, .40, .32)).mv(w - .02, .16, .115)); o.append(box(.05, .22, .05, .006, 'steel').tint((.5, .4, .35)).mv(w - .02, .10, .115))
    return join(o)
def talaew(st, r=.26):
    """bamboo star that wards the gate, facing -y"""
    o = []; g = RNG(4)
    for i in range(st.n(12, 6)): a = i * 180 / st.n(12, 6); o.append(box(2 * r * (1 + .06 * g.normal()), .008, .020, .002, 'bamboo').tint((1.15, 1.0, .78)).rot('y', a).mv(0, -.006 * (i % 3), 0))
    return join(o)
@asset('ThaPhaeGate', 'Old City', 'ประตูท่าแพ')
def thaphae(st):
    o = []; H = st.k == 'H'; c = FIRE.c
    for s in (-1, 1):
        sd = 2000 + 300 * (s > 0); o += [pier(st, s, -1.10, .12, sd), pier(st, s, 1.52, 2.72, sd + 20)]
        a, b = (2.42, 3.42) if s > 0 else (-3.42, -2.42); zt = ZL + 4 * c                                                          # jamb between the piers, with one merlon across the passage
        o.append(stack(st, zt, lambda z: (a, b, .10, 1.54), sd + 40, faces='lr', soot=soft(lambda x, z: .35 * np.clip((z - 2.6), 0, 1) + .4 * np.clip(nz2(x * 2, z * .4, .9, sd), 0, 1)), lost=(lambda x, z: x * 0 + .03) if H else None)); o.append(merl(st, 1.10, MH, .52, sd + 60, soot=st.pick(.85, .95, 0)).rot('z', 90 * s).mv((a + b) / 2 - s * .22, .82, zt - .01))
        x0, x1 = (3.40, 13.2) if s > 0 else (-13.2, -3.40); gx = [s * (13.2 - i * MP) for i in range(9)]; o.append(wallrun(st, x0, x1, gx, sd + 100, vents=[(s * 6.15, .24)], ends=(s < 0, s > 0)))
        q = oldpost(st, .225, 5.62, 3 + s); q = q.tint(st.pick((.82, .88, 1.06), (.85, .85, .85), (1, 1, 1))); o.append((q.rot('y', -s * 1.6) if H else q).mv(s * 2.0, -.74, 0))
        d = leafdoor(st, 2.12, 3.48, 10 + s).tint(st.pick((.98, 1.04, 1.18), (.8, .8, .8), (1, 1, 1))); an = 101 if s > 0 else 92                                      # the right leaf has swung back into the way
        if H: d = d.rot('y', 3.5 * s).rot('z', -9 * s) if s < 0 else d
        o.append(d.rot('z', an).mv(s * 2.12 - s * .06, -.46, 0)); o.append(box(.24, .26, 3.9, .02, 'greywood', True, 2).tint(st.pick((.70, .66, .64), (.55, .56, .52), (1, 1, 1))).mv(s * 2.14, 2.05, .0)); o.append(box(.32, .34, .42, .03, 'greywood', True, 2).tint((.6, .5, .45)).mv(s * 2.14, 2.05, 0))
        for y, z in ((-.62, .9), (-.62, 3.2)): o.append(box(.30, .06, .07, .008, 'steel').tint((.45, .38, .34)).mv(s * 2.24, y, z))
    o.append(plate(st, 1.50, .88, 'thaphae', 'thaphaeen', LANNA_THAPHAE, 'oldbronze', st.pick((1.05, 1.02, .92), (.9, 1., .9), (1.6, 1.5, 1.3))).mv(5.02, -WT - .005, 2.18))
    t = np.linspace(0, 1, 15); P = np.c_[-2. + 4. * t, np.full(15, -.74), 5.50 - .30 * 4 * t * (1 - t)]; o.append(tube(P, .010, 5, 'rubber').tint((.6, .6, .6)))        # only this one wire hangs across the way
    if H: o += [tube([(.62, -.74, 5.24), (.62, -.74, 4.86)], .008, 5, 'rubber'), lathe([(.012, 0), (.03, .03), (.045, .08), (.035, .12), (.02, .15)], 12, 'glow').rot('x', 180).mv(.62, -.74, 4.86)]
    if H and st.lod == 0: o += growth(st, 0, 0, [('IvyWall', -5.2, -WT - .03, 0, 0, 1.15), ('IvyWall', 9.6, -WT - .03, 0, 0, 1.3), ('IvyWall', 3.0, -1.20, 0, 0, 1.05), ('FernCluster', -7.5, -.1, ZL + .24, 30, .5), ('GrassTuft_B', -3.9, -1.25, 0, 10, .7), ('GrassTuft_B', 4.3, -1.15, 0, 80, .6), ('GrassTuft_B', 7.7, -1.1, 0, 200, .8), ('GrassTuft_A', 1.3, -.5, 0, 100, .8), ('LeafLitter', -.2, .4, .01, 0, 1.)])
    return join(o)
# ------------------------------------------------------------------ corner bastion: แจ่งศรีภูมิ
# Read from Commons photo 201703291129.. "City Wall, Sri Phum corner" (seen square on from over the moat) and Ku Hueang corner for the joints:
#  - a battered square block of very old brick standing in the moat: 10.4 m wide at the water, 8.6 m at the top, 5.5 m high
#  - the courses are not level any more: towards the left corner they sweep up by 0.8 m, in the middle they sag, everything follows
#  - from the water up: plain battered foot 0.85 m under lichen, a sunk frieze of short brick colonnettes 0.33 m, a heavy string course,
#    then brick band, string, band with a row of small crosses, string, band, string, band with crosses, broad sloping string, parapet with crosses
#  - each string stands out 7 to 10 cm and is grey-green (#5c656c) with lichen; the brick between is pinkish #a07863, black at the edges
#  - parapet 0.7 to 1.3 m high, ragged, with one square embrasure 0.8 m wide left of the middle; no merlons left
def hspan(x0, x1, h, dx=.075, least=.12):
    """spans of a course below the broken top line h(x)"""
    X = np.arange(x0 + dx / 2, x1, dx); Hh = np.asarray(h(X), float)
    def f(z):
        k = Hh > z; o = []; i = 0
        while i < len(X):
            if k[i]:
                j = i
                while j + 1 < len(X) and k[j + 1]: j += 1
                a, b = X[i] - dx / 2, X[j] + dx / 2; o += [(a, min(b, x1))] if b - a >= least else []; i = j
            i += 1
        return o
    return f
def crosses(st, zs, x0, x1, step, z0, bond=OLD):
    """row of small stepped cross holes: (positions, cut rectangles, rows)"""
    c = bond.c; r = rowsof(bond, (1, .034), (1, .085), (1, .034)); n = int((x1 - x0) / step); X = x0 + (np.arange(n) + .5) * (x1 - x0) / n; return [(x, z0) for x in X], [q for x in X for q in hrects(r, x, z0)], r
def oldtone(sd, k=1.): return lambda x, z: (1 + .16 * k * nz2(x, z, .8, sd))[:, None] * (1 + k * np.array([.08, -.02, -.10]) * nz2(x, z, .55, sd + 1)[:, None])
@asset('CityWall_Bastion', 'Old City', 'แจ่งเมือง (ป้อมมุม)', nbox=32)
def bastion(st):
    H_ = st.k == 'H'; c = BAS.c; o = []; LF = 5.20; YB = 3.6
    B = [(-.9, .84, 0, 'foot'), (.84, 1.15, -.13, 'frieze'), (1.15, 1.45, .10, 'str'), (1.45, 2.12, .0, 'br'), (2.12, 2.36, .08, 'str'), (2.36, 2.68, .0, 'br'), (2.68, 2.84, .07, 'str'), (2.84, 3.28, .0, 'br'), (3.28, 3.44, .07, 'str'), (3.44, 3.86, .0, 'br'), (3.86, 4.14, .10, 'str')]
    def out(z):
        for i, (a, b, d, k) in enumerate(B):
            if a <= z < b:
                bat = .16 * max(0, z) if z < .84 else .13 + .10 * z; t = (z - a) / (b - a)
                if k == 'str': d = d * (.75 + .5 * math.sin(math.pi * min(1, t * 1.1))) - (.10 * t if i == len(B) - 1 else 0)
                return LF - bat + d
        return LF - .13 - .10 * z
    lich = lambda z: np.sum([((z >= a - .02) & (z < b + .02)) * (.92 if k == 'str' else .62 if k == 'foot' else .10) for a, b, d, k in B], 0)
    cr = lambda x, z: np.clip(lich(z) + .55 * nz2(x, z, .8, 31) * (1 - .4 * (lich(z) > .8)) + (z > 4.2) * (.25 + .5 * np.clip(x / 4, 0, 1)), 0, 1) * .95
    so = soft(lambda x, z: .62 * np.clip(nz2(x, z, 1.1, 33) + .12, 0, 1) + sum(.60 * np.exp(-((z - e_) / .07) ** 2) for a_, b_, d_, k_ in B if k_ == 'str' for e_ in (a_ - .03, b_ + .03)) * (.45 + .9 * nz2(x, z, 1.7, 47)) + .55 * np.clip(1 - np.abs(np.abs(x) - 4.6) / .8, 0, 1) * (.5 + nz2(x, z, 1.3, 34)) + .50 * np.clip((z - 4.5) / .6, 0, 1) * (.5 + nz2(x, z, 1.4, 35)) + .35 * np.exp(-((x + .4) / .7) ** 2) * (.4 + nz2(x, z, 1., 36)) + .5 * np.clip((.12 - z) / .3, 0, 1))
    rows = []; hs = []
    for z0, a, b in ((2.42, -4.55, 4.55), (3.50, -4.45, 4.45)): p, h, r = crosses(st, None, a, b, .41, z0, BAS); rows += p; hs += h
    box_ = lambda z: (-out(z), out(z), -out(z), YB)
    lost = (lambda x, z: .02 + .30 * np.clip(nz2(x, z, .6, 38) - .35, 0, 1)) if H_ else (lambda x, z: .004 + .10 * np.clip(nz2(x, z, .6, 38) - .42, 0, 1))
    o.append(stack(st, 5.04, box_, 5000, BAS, 'flr', .12, hs if st.lod == 0 else (), True, -.9, crust=cr, soot=so, tone=oldtone(40), lost=lost)); o.append(stack(st, 5.04, lambda z: (-out(z) + .02, out(z) - .02, YB - .3, YB), 5020, BAS, 'b', .1, (), False, -.9, crust=cr, soot=so, tone=oldtone(44)))
    if st.lod == 0:
        r = rowsof(BAS, (1, .034), (1, .085), (1, .034))
        for x, z in rows: o.append(pocket(st, r, .26, tint=(.30, .27, .25)).mv(x, -out(z + .1) + .012, z))
    if st.lod < 2:                                                             # colonnettes of the frieze: two bricks wide, waisted
        X = np.arange(-4.7, 4.71, .33 if st.lod == 0 else .66); hw = lambda z: .082 if (z - .84) < .08 or z > 1.06 else .058; yf = lambda z: -LF + .13 + .10 * z - .015
        p = lay(st, .31, lambda z: [(x - hw(z), x + hw(z)) for x in X], 5030, BAS, yf, (), .15, z0=.84, soot=soft(lambda x, z: .45 + .5 * nz2(x, z, 2., 39)), crust=lambda x, z: x * 0 + .15, tone=oldtone(41)); o.append(p)
        for s in (-1, 1): Y = X[X < YB - .2]; o.append(lay(st, .31, lambda z: [(x - hw(z), x + hw(z)) for x in (Y if s > 0 else -Y[::-1])], 5031 + s, BAS, yf, (), .15, z0=.84, soot=soft(lambda x, z: .4 + .5 * nz2(x, z, 2., 39)), tone=oldtone(41)).rot('z', 90 * s))
    w0 = out(4.13) - .06; hp = lambda x: 4.14 + np.interp(x, [-4.8, -4.2, -2.7, -1.9, -.66, -.655, .095, .1, .7, 1.3, 2.4, 4.0, 4.8], [.80, .84, .80, .66, .92, .40, .40, .84, .90, 1.05, 1.16, 1.32, 1.24]) + .09 * nz2(x, x * 0, 1.7, 51) - st.pick(0, .55, 0) * np.clip(nz2(x, x * 0, .45, 52) + .05, 0, 1)
    hs_ = lambda s: (lambda y: 4.14 + np.interp(y, [-w0, -2, 1., 2.6, YB], [.80, .72, .60, .35, .12] if s < 0 else [1.24, 1.05, .85, .40, .12]) + .08 * nz2(y, y * 0 + s, 1.6, 53)); zt = 4.14
    pr, ph, r = crosses(st, None, -4.35, 4.35, .41, 4.28, BAS); T_ = .52
    o.append(lay(st, 1.5, hspan(-w0, w0, hp), 5040, BAS, lambda z: -w0 + .05 * (z - zt), ph if st.lod == 0 else (), thick=T_, z0=zt, crust=cr, soot=so, tone=oldtone(42)))
    if st.lod == 0: o += [pocket(st, r, T_ - .04, through=T_ - .04, tint=(.45, .38, .34)).mv(x, -w0 + .02, z) for x, z in pr if hp(np.array([x]))[0] > z + .3]
    for s in (-1, 1):
        f = hs_(s); g_ = hspan(-w0 + T_ + .02, YB - .1, f)
        o.append(lay(st, 1.4, (lambda g_, s: lambda z: g_(z) if s > 0 else [(-b, -a) for a, b in g_(z)][::-1])(g_, s), 5050 + s, BAS, lambda z: -w0 + .05 * (z - zt), (), thick=T_, z0=zt, crust=lambda x, z: x * 0 + .55, soot=soft(lambda x, z: .35 + .5 * nz2(x, z, 1.4, 37)), tone=oldtone(43)).rot('z', 90 * s))
    n = st.n(26, 7); X = np.linspace(-w0 + .2, w0 - .2, n); Y = np.linspace(-w0 + .2, YB - .05, n); xx, yy = np.meshgrid(X, Y, indexing='ij'); Z = zt + .06 + .16 * nz2(xx, yy, .5, 55).reshape(xx.shape) + .10; E_ = np.minimum(np.minimum(np.abs(xx - X[0]), np.abs(xx - X[-1])), np.abs(yy - Y[-1])); Z = np.where(E_ < .05, zt + .02, Z); o.append(orientto(boxuv(grid(np.stack([xx, yy, Z], -1), 'soil')), (0, 0, 1)).tint(st.pick((1.0, .92, .80), (.75, .72, .60), (1, 1, 1))))
    p = join(o)
    def sag(v):                                                                # all courses follow the settled foundation
        x, y, z = v.T; k = sstep(0., 1.3, z) * (1 - sstep(.2, 3.2, y)); t = np.clip((-x - .5) / 4.4, 0, 1); d = .74 * t ** 1.35 - .10 * np.exp(-((x + .3) / 1.5) ** 2) + .06 * np.exp(-((x - 1.5) / .9) ** 2) - .07 * np.exp(-((x - 4.6) / .8) ** 2); v[:, 2] += d * k; b = .10 * vnoise(v * [.45, .45, .8], 1, 57, 2) + .05 * vnoise(v * [1.6, 1.6, 1.2], 1, 58, 2); q = sstep(.0, 1., z); v[:, 1] += np.where(y < -w0 + 1.4, b * q, 0); v[:, 0] += np.where(np.abs(x) > w0 - .3, np.sign(x) * -b * q * .7, 0); return v
    o = [p.map(sag)]
    for s in (-1, 1):                                                          # the rebuilt wall joins on both sides, on the 4 m grid
        a, b = (4.55, 7.8) if s > 0 else (-7.8, -4.55); o.append(wallrun(st, a, b, [s * (7.8 - i * MP) for i in range(-1, 4)], 5100 + 50 * s, GATE, ends=(s < 0, s > 0)).mv(0, -.4, 0))
    if st.lod == 0:
        k = st.pick(1, 2, 0); g = RNG(61); L = [('GrassTuft_B', g.uniform(-3.6, 3.6), g.uniform(-3.4, 3.), zt + .20, g.random() * 360, .45 + .4 * g.random()) for _ in range(5 * k)] + [('GrassTuft_A', g.uniform(-3.8, 3.8), g.uniform(-3.6, 3.), zt + .20, g.random() * 360, .6) for _ in range(4 * k)] + [('FernCluster', 2.9, -w0 + .8, zt + .2, 30, .5)]
        if H_: L += [('IvyWall', 2.7, -LF + .16, 1.0, 0, 1.2), ('IvyWall', -2.6, -LF + .24, .3, 0, 1.0), ('FernCluster', -3.4, -w0 + .9, zt + .5, 30, .7)]
        o += growth(st, 0, 0, L)
    return lamps(st, join(o), [(-.44, -out(4.13) + .30), (-.27, -out(4.13) + .34), (-.10, -out(4.13) + .29)])
# ------------------------------------------------------------------ ruined stretch beside Chang Phueak Gate
# Read from "ประตูช้างเผือก อ.เมือง จ.เชียงใหม่ (9)" and "Ancient city wall and Chang Phueak Gate":
#  - no face is left: every course lies a few centimetres behind the one below, so the wall is a slope of open steps, 2.5 m thick at the foot
#  - top line falls from 3.5 m at one end over a hump to 1.9 m, the courses dip where the ground has sunk
#  - lower third orange-red #a5583a, upper part black-brown #3e3129 with some buff bricks; loose bricks askew, a washed-out hollow near the foot
#  - grass on the ledges, dry grass tufts in the joints, fallen bricks in the lawn
@asset('CityWall_Ruin', 'Old City', 'กำแพงเมืองเก่า ช่วงพัง')
def wallruin(st):
    H_ = st.k == 'H'; L = 8.; hw = L / 2; b = Bond(.29, .062, .019, .32, 4.4, .042, .012, 'gatebrick', 'brickwall', (.34, .29, .25), .24, .05, (.78, .66, .58)); o = []; W0 = 1.28; o_c = b.c
    h = lambda x: np.interp(x, [-4, -3.4, -2.2, -1.2, -.6, .1, .9, 1.7, 2.6, 3.4, 4], [2.75, 3.05, 3.45, 3.62, 3.38, 2.60, 2.18, 2.02, 2.30, 2.42, 2.05]) + .13 * nz2(x, np.asarray(x) * 0, 1.5, 71) - st.pick(0, .12, 0)
    tone = lambda x, z: np.array([1.06, .98, .94]) * (1 + .20 * nz2(x, z, .8, 72))[:, None] * (1 + np.clip(1.1 - z, 0, 1)[:, None] * np.array([.20, -.06, -.14])); so = soft(lambda x, z: .98 * np.clip((z - h(x) * .20) / (h(x) * .34), 0, 1) * (.74 + .8 * nz2(x, z, 1.2, 73)) + .20 + .35 * np.clip(nz2(x, z * 1.4, 2.6, 88), 0, 1))
    cr = (lambda x, z: np.clip(.25 + .6 * nz2(x, z, .8, 74) + .2 * z / 3, 0, .8)) if H_ else (lambda x, z: .22 * np.clip(nz2(x, z, .8, 74) + .2, 0, 1))
    for s in (0, 1):
        q = (lambda x: h(-np.asarray(x))) if s else h; f = lambda F: (lambda x, z: F(-np.asarray(x), z)) if s else F; ho = [(1.0, .25, 1.75, .80)] if not s else []
        p = lay(st, 3.9, hspan(-hw, hw, q, .11), 5300 + s, b, lambda z: -W0 + .205 * z + .05 * math.sin(z * 5.1 + s) * (z > .3), ho if st.lod == 0 else (), .34, soot=f(so), tone=f(tone), crust=f(cr), lost=lambda x, z: .02 + .16 * np.clip(nz2(x, z, 1.1, 75 + s) - .30, 0, 1))
        o.append(p.rot('z', 180 * s))
    if st.lod == 0: V = np.array([[(1.0, .42, .25), (1.0, .42, .8), (1.0, 0, .8), (1.0, 0, .25)], [(1.75, 0, .25), (1.75, 0, .8), (1.75, .42, .8), (1.75, .42, .25)], [(1.0, .42, .25), (1.75, .42, .25), (1.75, .42, .8), (1.0, .42, .8)], [(1.0, 0, .25), (1.75, 0, .25), (1.75, .42, .25), (1.0, .42, .25)], [(1.0, .42, .8), (1.75, .42, .8), (1.75, 0, .8), (1.0, 0, .8)]], float); q = boxuv(Part(V.reshape(-1, 3), np.arange(20).reshape(5, 4), None, mid('soil'))); q = q if (normals(q)[8:12] @ np.array([0, -1, 0])).sum() > 0 else q.flip(); o.append(q.tint((.5, .42, .36)).mv(0, -W0 + .18, 0))
    n = st.n(80, 24); m = st.n(12, 5); X = np.linspace(-hw, hw, n); T = np.linspace(-1, 1, m); xx, tt = np.meshgrid(X, T, indexing='ij'); hh = h(X)[:, None]; ww = W0 - .205 * hh - .10; Z = hh - .06 + .10 * nz2(xx, tt * 1.2, 1.4, 76).reshape(xx.shape) * (1 - tt ** 2) - .10 * np.abs(tt) ** 4; o.append(orientto(boxuv(grid(np.stack([xx, tt * ww, Z], -1), 'soil')), (0, 0, 1)).tint(st.pick((.95, .82, .68), (.62, .58, .48), (1, 1, 1))))
    for s in (-1, 1):                                                          # broken ends: raking courses
        z = float(h(np.array([s * hw]))[0]); o.append(lay(st, z, lambda z_: [(-W0 + .205 * z_ + .03, W0 - .205 * z_ - .03)], 5320 + s, b, lambda z_: -hw - .02 + .035 * math.sin(z_ * 7 + s) - .10 * math.exp(-z_ * 1.2), (), .30, soot=soft(lambda x, z: .30 + .4 * np.clip(z / 3, 0, 1)), tone=lambda x, z: tone(x, z)).rot('z', 90 * s))
    p = join(o)
    def dip(v): x, y, z = v.T; k = sstep(.1, 1.0, z); v[:, 2] += k * (.16 * np.sin(x * .85 + .6) + .05 * vnoise(v * [1.3, .4, .4], 1, 77, 2)); a = np.sign(y) * sstep(.25, .5, np.abs(y)); v[:, 1] += a * (.17 * vnoise(v * [.55, .3, .75], 1, 78, 3) + .05 * vnoise(v * [2.2, 1., 2.6], 1, 79, 2)) * sstep(0, .5, z); return v
    o = [p.map(dip)]; o.append(rubble(st, st.pick(130, 260, 60), lambda a, b_: ((a * 2 - 1) * 3.9, np.where(b_ < .6, -1, 1) * (W0 + .10 + 1.5 * ((b_ * 3) % 1) ** 2.2), a * 0 + .0), 80, 'gatebrick', (.27, .14, .062)))
    if st.lod == 0:
        g = RNG(82); L_ = []
        for i in range(st.pick(20, 34, 0)): x = g.uniform(-3.8, 3.8); hz = float(h(np.array([x]))[0]); L_.append((['GrassTuft_A', 'GrassTuft_B'][i % 2], x, g.uniform(-.45, .45), hz - .08, g.random() * 360, .35 + .45 * g.random()))
        for i in range(st.pick(12, 20, 0)): x = g.uniform(-3.8, 3.8); hz = float(h(np.array([x]))[0]); z = g.uniform(.0, .8) * hz; L_.append(('GrassTuft_A', x, -(W0 - .205 * z) + .05, z, g.random() * 360, .28 + .3 * g.random()))
        L_.append(('FernCluster', 1.35, -W0 + .16, .25, 20, .42)); L_ += [('IvyWall', -2.0, -W0 + .30, .2, 0, 1.2), ('IvyWall', 3.0, -W0 + .25, .0, 0, .9)] if H_ else []; o += growth(st, 0, 0, L_)
    return lamps(st, join(o), [(1.22, -W0 + .20, .6), (1.40, -W0 + .16, .6)])
# ------------------------------------------------------------------ stairs: a steep brick flight along the inner side up to the wall walk
@asset('CityWall_Stairs', 'Old City', 'บันไดขึ้นกำแพง')
def wallstairs(st):
    H_ = st.k == 'H'; zt = ZL + 4 * FIRE.c; o = [wallrun(st, -4., 4., [-4 + i * MP for i in range(7)], 5400)]; n = 20; dz = zt / n; run = .29; SB = Bond(H=zt / 60 - .011); w = 1.15; x0 = -3.1; y0 = WT - .01; L = n * run
    h = lambda x: np.clip(np.floor((np.asarray(x) - x0) / run + 1), 0, n) * dz + .001; xe = x0 + L + 1.25
    so = soft(lambda x, z: .30 * np.clip(nz2(x, z, .9, 91), 0, 1) + .25 * np.clip((h(-x) - z < .35) * 1., 0, 1) * (.6 + nz2(x, z, 1.5, 92)) + .15 * np.clip(1 - z / .4, 0, 1))
    sp = hspan(-xe, -x0, lambda x: h(-x), run / 5); o.append(lay(st, zt, sp, 5410, SB, None, (), .12, soot=so, tone=lambda x, z: 1 + .10 * nz2(x, z, .5, 93), lost=(lambda x, z: x * 0 + .02) if H_ else None).rot('z', 180).mv(0, y0 + w, 0))
    o.append(lay(st, zt, lambda z: [(-y0 - w, -y0)], 5411, SB, None, (), .08, soot=so).rot('z', -90).mv(xe, 0, 0) if False else lay(st, zt, lambda z: [(y0, y0 + w)], 5411, SB, None, (), .08, soot=soft(lambda x, z: .2 + .4 * nz2(x, z, 1., 94))).rot('z', 90).mv(xe, 0, 0))
    k = (1, 1, 3)[st.lod]
    for i in range(0, n, k):                                                   # treads of brick on edge, worn hollow in the middle, riser of three courses
        a, b_ = x0 + i * run, x0 + (i + k) * run if i + k < n else xe; z = min(n, i + k) * dz; bx = lay(st, k * dz, lambda q: [(-y0 - w, -y0)], 5420 + i, SB, None, (), .06, z0=z - k * dz, soot=soft(lambda x, z_: .20 + .3 * nz2(x, z_ + i, 1.2, 95))).rot('z', -90).mv(a, 0, 0); o.append(bx)
        if st.lod == 0: g = RNG(i); m = int(w / .066); yy = y0 + .034 + np.arange(m) * (w - .004) / m; nb = max(1, round((b_ - a) / .295)); xs = a + (np.arange(nb) + .5) * (b_ - a) / nb; X, Y = np.meshgrid(xs, yy); X, Y = X.ravel(), Y.ravel(); q = box((b_ - a) / nb - .006, w / m - .008, .06, .005, 'firebrick'); keep = g.random(len(X)) > st.pick(0, .05, 0); dn = -.022 * np.exp(-((Y - y0 - w / 2) / .3) ** 2) - .003 * g.random(len(X)); o.append(arr(q, None, np.c_[X, Y, z - .018 + dn][keep], None, (st.tints(len(X), .14, .03) * np.array(st.pick((.92, .86, .82), (.6, .6, .54), (1, 1, 1))))[keep], g.random((len(X), 2))[keep] * 2)); o.append(box(b_ - a, w - .02, .05, 0, 'concrete').tint((.6, .52, .44)).mv((a + b_) / 2, y0 + w / 2, z - .062))
        else: o.append(box(b_ - a, w, .03, 0, 'brickwall').tint((1.05, .95, .84)).mv((a + b_) / 2, y0 + w / 2, z - .02))
    if H_ and st.lod == 0: g = RNG(98); o += growth(st, 0, 0, [('GrassTuft_A', x0 + (i + .85) * run, y0 + g.uniform(.1, w - .1), (i + 1) * dz, g.random() * 360, .35 + .3 * g.random()) for i in range(0, n, 2)] + [('IvyWall', 2.9, -WT - .03, 0, 0, 1.1), ('FernCluster', 2.9, y0 + w * .6, zt, 0, .5)])
    return lamps(st, join(o), [(x0 + (i + .55) * run, y0 + w - .13) for i in (1, 6, 11, 16)])
# ------------------------------------------------------------------ the other four gates: two old towers beside the road
# Read from "ประตูช้างเผือก (10)" (square on), "201703281525e/1527a Suan Prung", "ประตูสวนดอก (1)", "201703291225b", "201703291042a", "Ворота Чиангмай":
#  - no arch and no doors: the road runs between two square towers 3 m along the wall and 4 m deep, 8 m apart
#  - tower 5.1 m to the merlon tops; two thin dark string courses at 3.8 and 4.45 m with cross holes between them;
#    3 broad merlons on each side, 0.82 m wide, 0.65 m high, flat topped with two small steps, a cross hole in each, black with algae
#  - in the face towards the road an arched niche 0.9 x 1.9 m under a double ring of bricks on edge, sill at 0.4 m; a pale stone stele or a plank door in it
#  - the wall leaves the outer side of the tower 0.12 m behind its face: strings at 3.0 and 3.65 m, small merlons every 0.6 to 0.8 m
#  - bricks 30 x 7.6 cm with deep grey joints, course 10 cm, worn round: orange-brown #a5704f at Chang Phueak, Suan Dok and Chiang Mai Gate,
#    pinkish buff and brown #a08778 at Suan Prung; foot of the towers black with damp
#  - sheet metal plate with three scripts on the outer face: rust brown at Suan Prung, orange at Chiang Mai Gate, black at Suan Dok and Chang Phueak
GATE = Bond(.30, .076, .024, .42, 2.5, .034, .010, 'gatebrick', 'brickwall', (.46, .41, .36), .24, .05, (1.15, 1.42, 1.75))
def tprof(t): return np.where(t < .58, 1., np.where(t < .76, .91, np.where(t < .90, .80, .66)))
def bprof(t): return np.where(t < .22, .90, np.where(t < .56, 1., np.where(t < .72, .86, np.where(t < .87, .66, .44))))
LANNA_CM = [[(x, z + (x - 320) * .035) for x, z in q] for q in [[(95, 228), (97, 255), (118, 266), (140, 258), (147, 230), (150, 208), (158, 200)], [(190, 258), (166, 264), (156, 246), (164, 228), (182, 227), (193, 244)], [(193, 244), (206, 227), (227, 235), (231, 254), (214, 262)], [(206, 276), (206, 295), (222, 298), (238, 292)], [(272, 233), (254, 233), (246, 249), (256, 264), (270, 257), (262, 245)], [(325, 226), (300, 226), (288, 241), (291, 259), (310, 263), (327, 250), (311, 243), (300, 248)], [(338, 228), (353, 229), (359, 250), (354, 272), (340, 277), (334, 268)], [(388, 260), (384, 237), (402, 222), (426, 228), (433, 246), (428, 260)], [(402, 260), (397, 245), (411, 240)], [(466, 253), (451, 249), (447, 228), (462, 206), (456, 189), (444, 191)], [(474, 252), (476, 227), (490, 222), (501, 240), (507, 257), (524, 251), (541, 232), (531, 221)], [(519, 189), (525, 204)], [(531, 268), (501, 270), (490, 287), (505, 302), (541, 300)]]]
LANNA_SD = [[(760, 240), (764, 268), (788, 279), (802, 262), (808, 220), (816, 204)], [(850, 272), (830, 277), (820, 257), (832, 238), (851, 250)], [(851, 250), (866, 236), (885, 250), (879, 272), (866, 277)], [(862, 288), (865, 299), (887, 300)], [(900, 240), (918, 238), (914, 262), (898, 273), (889, 260)], [(918, 238), (934, 247), (951, 240), (957, 258), (946, 275), (932, 270)], [(945, 284), (934, 296), (946, 307), (957, 294), (945, 284)], [(980, 275), (968, 256), (977, 238), (996, 236), (1007, 252), (1000, 273), (989, 262)], [(1030, 238), (1064, 234), (1060, 250), (1036, 257), (1034, 270), (1058, 274), (1067, 290), (1036, 299)], [(1092, 273), (1084, 254), (1095, 238), (1112, 241), (1117, 256), (1111, 270)], [(1117, 250), (1130, 236), (1149, 246), (1147, 268), (1130, 275)]]
LANNA_SP = [[(122, 222), (126, 242), (142, 251), (154, 237), (156, 212), (164, 198)], [(188, 249), (176, 250), (170, 235), (180, 220), (191, 236)], [(191, 236), (202, 218), (216, 231), (218, 249), (206, 249)], [(208, 259), (210, 275), (231, 277)], [(256, 247), (241, 249), (239, 229), (253, 220), (257, 232)], [(287, 246), (270, 249), (268, 229), (281, 220), (286, 232)], [(302, 226), (314, 221), (318, 240), (306, 251), (298, 242)], [(318, 221), (334, 222), (350, 232), (348, 248), (332, 251)], [(330, 263), (350, 260), (357, 276), (345, 290), (330, 286)], [(368, 221), (372, 244), (388, 251), (400, 238), (402, 212), (410, 196)], [(396, 256), (394, 267), (407, 273)], [(420, 249), (416, 234), (432, 222), (452, 226), (459, 249)], [(435, 247), (430, 237), (443, 232)]]
def norm(L, cx, cz, w, h): return [[((x - cx) / w * 1410 + 725, (z - cz) / h * 840 + 460) for x, z in q] for q in L]     # plate() expects the measure of the Tha Phae photo
def nichehole(w, zs, zb, ring, c):
    """cut of an arched niche with its ring of bricks, course by course: rectangles for the hole list"""
    R = w / 2 + ring; o = []; z = zb
    while z < zs + R:
        zz = z + c / 2; q = w / 2 if zz < zs else math.sqrt(max(0., R * R - (zz - zs) ** 2)); q = max(q, 0); o.append((-q, z, q, z + c)) if q > .04 else None; z += c
    return o
def archniche(st, w, zs, zb, d, kind, seed=0, tint=(1, 1, 1), ring=.285):
    """arched niche looking to -y, front plane y=0: ring of bricks on edge, lining, back wall, and what stands in it"""
    r = w / 2; o = []; g = RNG(seed); n = st.n(24, 8); t = np.linspace(0, np.pi, n + 1); P = np.r_[[[r, zb]], np.c_[np.cos(t) * r, zs + np.sin(t) * r], [[-r, zb]]]; q = boxuv(grid(np.stack([np.stack([np.full(len(P), 0) + P[:, 0], np.full(len(P), y), P[:, 1]], 1) for y in np.linspace(.01, d, 3)], 1), 'brickwall')); c = np.array([0, d / 2, (zb + zs) / 2]); q = q if (normals(q) * (c - q.v)).sum() > 0 else q.flip(); o.append(q.tint(np.array((.62, .54, .48)) * tint)); o.append(orientto(boxuv(grid(np.array([[(-r, y, zb), (r, y, zb)] for y in (-.0, d)], float), 'brickwall')), (0, 0, 1)).tint(np.array((.6, .54, .48)) * tint))
    if st.lod == 0:
        for k, (r0, m) in enumerate(((r, int(math.pi * (r + .07) / .083)), (r + .147, int(math.pi * (r + .21) / .083)))):
            a = (np.arange(m) + .5) * math.pi / m; b = box(.066, .28, .134, .009, 'gatebrick'); o.append(arr(b, np.stack([rotm('y', 90 - math.degrees(u)) for u in a]), np.c_[np.cos(a) * (r0 + .069), .125 + .012 * g.random(m), zs + np.sin(a) * (r0 + .069)], None, np.clip(st.tints(m, .24, .05), .4, 1.4) * tint, g.random((m, 2)) * 3))
        a = np.linspace(0, np.pi, 25); o.append(orientto(boxuv(grid(np.stack([np.c_[np.cos(a) * k, np.full(25, .035), zs + np.sin(a) * k] for k in (r + .004, r + .29)], 1), 'concrete')), (0, -1, 0)).tint((.46, .41, .36)))
    bw = lay(st, zs + r - zb + .02, lambda z: [(-w_, w_) for w_ in [r + .02 if z < zs else math.sqrt(max(.0004, (r + .02) ** 2 - (z - zs) ** 2))] if w_ > .05], seed + 1, GATE, None, (), .05, z0=zb, tone=lambda x, z: x * 0 + .62, tint=tint, soot=lambda x, z: np.clip(.25 + .4 * nz2(x, z, 1.4, seed), 0, 1)); o.append(bw.mv(0, d - .05, 0))
    if kind == 'stele': s = join([box(.34, .16, 1.28, .025, 'concrete', True).tint((1.12, 1.08, 1.0)).mv(0, 0, .14), box(.46, .28, .14, .02, 'concrete', True).tint((1.0, .96, .88)), prism([(-.17, 0), (.17, 0), (.12, .06), (0, .10), (-.12, .06)], .16, .012, 'concrete').tint((1.1, 1.06, .98)).mv(0, 0, 1.42)] + [box(.25, .006, .012, 0, 'paint').tint((.35, .33, .30)).mv(0, -.082, z) for z in (np.arange(.72, 1.32, .055) if st.lod == 0 else [])]); s = s.rot('y', 5).rot('z', 9) if st.k == 'H' else s; o.append(s.mv(.02, .34, zb + .002))
    if kind == 'door':
        for i in range(4): L = zs + math.sqrt(max(0, r * r - ((abs(i - 1.5) + .5) * w / 4) ** 2)) - zb - .04; o.append(box(w / 4 - .012, .035, L, .004, 'greywood', True, 2).uvm(1, o=(i * .7, .3)).tint(np.array(st.pick((1.0, .80, .62), (.62, .55, .46), (1, 1, 1))) * (1 + .12 * g.normal())).mv((i - 1.5) * w / 4, .42, zb))
        o += [box(w - .03, .03, .08, .005, 'greywood', grain=0).tint((.7, .6, .5)).mv(0, .385, zb + z) for z in (.3, 1.2)]
    return join(o)
def oldwall(st, x0, x1, zs, mh, pitch, mw, seed, tint, gone=0., yf=-.85, th=1.5, ends=(1, 1), skip=None):
    """old wall with two dark strings, a row of cross holes and small round-shouldered merlons; front plane yf"""
    H_ = st.k == 'H'; c = GATE.c; o = []; L = x1 - x0; z1 = round((zs - .65) / c) * c; z2 = round(zs / c) * c; n = max(1, round(L / pitch)); X = x0 + (np.arange(n) + .5) * L / n; fy = lambda z: yf - .045 * ((z1 < z < z1 + c) or (z2 - c < z < z2)) - .05 * (z < .25) - .02 * max(0, 1.2 - z)
    hr = rowsof(GATE, (1, .04), (1, .115), (1, .04)); hz = round((z1 + z2) / 2 / c - 1) * c; hx = X[:-1] + L / n / 2; hs = [q for x in hx for q in hrects(hr, x, hz)]
    so = soft(lambda x, z: .80 * (np.abs(z - z1 - c / 2) < c * .7) * (.6 + .8 * nz2(x, z, 1.4, seed)) + .85 * np.clip((z - z2 + 2.2 * c) / c, 0, 1) * (.6 + .7 * nz2(x, z, 1.7, seed + 1)) + .25 * np.clip((z - z1) / .3, 0, 1) + .30 * np.clip(nz2(x, z * .6, .7, seed + 2) + .05, 0, 1) + .40 * np.clip(1 - z / .7, 0, 1) * np.clip(.4 + nz2(x, z, .5, seed + 3), 0, 1))
    lo = (lambda x, z: .012 + .35 * np.clip(nz2(x, z, .8, seed + 4) - .38, 0, 1)) if H_ else (lambda x, z: .004 + .12 * np.clip(nz2(x, z, .8, seed + 4) - .45, 0, 1)); cr = (lambda x, z: np.clip(.16 + .75 * nz2(x, z, .7, seed + 5) + .55 * np.clip(1 - z / 1.1, 0, 1) + .5 * np.clip((z - 3.2) / .7, 0, 1) - .12, 0, .92)) if H_ else (lambda x, z: .30 * np.clip(nz2(x, z, .7, seed + 5) - .15, 0, 1)); kw = dict(soot=so, tone=oldtone(seed + 6), lost=lo, crust=cr, tint=tint)
    o.append(lay(st, z2, lambda z: [(x0, x1)], seed, GATE, fy, hs if st.lod == 0 else (), .10, **kw)); o += [pocket(st, hr, .34, tint=(.30, .26, .23)).mv(x, yf + .015, hz) for x in (hx if st.lod == 0 else [])]
    o.append(lay(st, z2, lambda z: [(-x1, -x0)], seed + 9, GATE, lambda z: -(yf + th), (), .08, **kw).rot('z', 180))
    w = grid(np.array([[[x, y, z2 - .008] for y in (yf - .03, yf + th - .01)] for x in np.linspace(x0, x1, max(2, int(L)))]), 'brickwall'); o.append(orientto(boxuv(w), (0, 0, 1)).tint(st.pick((.50, .46, .41), (.40, .42, .34), (1, 1, 1))))
    for s, x in ((-1, x0), (1, x1)):
        if ends[(s + 1) // 2]: o.append(lay(st, z2, lambda z: [(yf, yf + th)] if s > 0 else [(-yf - th, -yf)], seed + 12 + s, GATE, lambda z: -L / 2, (), .08, tint=tint, soot=soft(lambda q, z: .25 + .4 * nz2(q, z, .9, seed))).rot('z', 90 * s).mv((x0 + x1) / 2, 0, 0))
    g = RNG(seed + 21)
    for i, x in enumerate(X):
        a = g.random(4)
        if (skip and skip(x)) or a[0] < gone + st.pick(0, .14, 0): continue
        o.append(merl(st, mw * (.95 + .1 * a[1]), mh * (.92 + .16 * a[2]), .46, seed + 30 + i, GATE, prof=bprof, soot=st.pick(1.35, 1.1, 0), crust=st.pick(.10, .45, 0), top=1. if a[3] > st.pick(.10, .30, 0) else .5 + .4 * a[1], tint=tint, tone=oldtone(seed + 6, .7)).mv(x, yf + .23, z2 - .004))
    return join(o)
def gatetower(st, s, xi, tw, y0, td, zs, mh, seed, tint, niche_, plaque=None, pz=2.45, pipes=False, gone=()):
    """tower whose inner face (towards the road) stands at x = s * xi; y0 front; zs height of the merlon foot"""
    H_ = st.k == 'H'; c = GATE.c; z1 = round((zs - .65) / c) * c; z2 = round(zs / c) * c; x0, x1 = (xi, xi + tw) if s > 0 else (-xi - tw, -xi); y1 = y0 + td; o = []
    def f(z): e = .045 * ((z1 < z < z1 + c) or (z2 - c < z < z2)) + .05 * (z < .25) + .035 * max(0, 1 - z / zs); return x0 - e, x1 + e, y0 - e, y1 + e
    hr = rowsof(GATE, (1, .045), (1, .125), (1, .045)); hz = round((z1 + z2) / 2 / c - 1) * c; cx, cy = (x0 + x1) / 2, (y0 + y1) / 2; hx = [cx - tw / 6, cx + tw / 6]; hy = [cy - td / 6, cy + td / 6]; w, zsp, zb = .90, 1.55, 4 * c; nh = nichehole(w, zsp, zb, .27, c); mv = lambda q, a: [(u + a, v, u2 + a, v2) for u, v, u2, v2 in q]
    face, other = ('l', 'r') if s > 0 else ('r', 'l'); sg = lambda F, y: -y if F == 'l' else y
    sh = {face: mv(nh, sg(face, cy)) + [q for y in hy for q in hrects(hr, sg(face, y), hz)], other: [q for y in hy for q in hrects(hr, sg(other, y), hz)]}; ph = [(-.07, .9, .07, 1.0)]; low = [q for x in (cx - tw * .33, cx - tw * .04, cx + tw * .24) for q in [(x - .055, 10 * c, x + .055, 11 * c)]] if pipes else []
    so = soft(lambda x, z: .80 * (np.abs(z - z1 - c / 2) < c * .7) * (.6 + .8 * nz2(x, z, 1.4, seed)) + .85 * np.clip((z - z2 + 2.2 * c) / c, 0, 1) * (.6 + .7 * nz2(x, z, 1.7, seed + 1)) + .30 * np.clip((z - z1) / .3, 0, 1) + .26 * np.clip(nz2(x, z * .6, .7, seed + 2) + .05, 0, 1) + .62 * np.clip(1.2 - z / 1.1, 0, 1) * np.clip(.35 + 1.1 * nz2(x, z, .45, seed + 3), 0, 1))
    lo = (lambda x, z: .012 + .35 * np.clip(nz2(x, z, .8, seed + 4) - .38, 0, 1)) if H_ else (lambda x, z: .004 + .12 * np.clip(nz2(x, z, .8, seed + 4) - .45, 0, 1)); cr = (lambda x, z: np.clip(.16 + .75 * nz2(x, z, .7, seed + 5) + .55 * np.clip(1 - z / 1.1, 0, 1) + .5 * np.clip((z - 3.2) / .7, 0, 1) - .12, 0, .92)) if H_ else (lambda x, z: .30 * np.clip(nz2(x, z, .7, seed + 5) - .15, 0, 1))
    o.append(stack(st, z2, f, seed, GATE, 'fblr', .10, [q for x in hx for q in hrects(hr, x, hz)] + low if st.lod == 0 else (), True, cap=st.pick((.52, .48, .43), (.40, .42, .34), (1, 1, 1)), sh=sh if st.lod == 0 else {}, soot=so, tone=oldtone(seed + 6), lost=lo, crust=cr, tint=tint))
    if st.lod == 0:
        pk = pocket(st, hr, .34, tint=(.30, .26, .23)); o += [pk.mv(x, y0 + .012, hz) for x in hx] + [pk.rot('z', 180).mv(x, y1 - .012, hz) for x in hx] + [pk.rot('z', -90).mv(x0 + .012, y, hz) for y in hy] + [pk.rot('z', 90).mv(x1 - .012, y, hz) for y in hy]
        if pipes: o += [(lathe([(.038, 0), (.052, 0), (.052, .12), (.038, .12)], 14, 'steel', cap=False).rot('x', -90).tint((.42, .40, .38)) + pocket(st, [(-.05, .05, .055)], .2, tint=(.2, .18, .17))).mv(x, y0 - .03, 10.5 * c) for x in (cx - tw * .33, cx - tw * .04, cx + tw * .24)]
    nn = archniche(st, w, zsp, zb, .72, niche_, seed + 60, tint)
    if st.lod < 2: o.append(nn.rot('z', -90).mv(x0 + (-.02), cy, 0) if face == 'l' else nn.rot('z', 90).mv(x1 + .02, cy, 0))
    if H_ and st.lod == 0: q = lathe([(.012, 0), (.03, .02), (.055, .08), (.05, .16), (.02, .2)], 12, 'glow'); o.append(q.mv((x0 + .30) if face == 'l' else (x1 - .30), cy - .28, zb + .01))
    mt = .46; pw = (tw - .0) / 3; pd = td / 4; m = 0
    for (n, L, put) in ((3, tw, lambda p, u: p.mv(x0 + u, y0 + mt / 2 - .01, z2 - .004)), (3, tw, lambda p, u: p.mv(x0 + u, y1 - mt / 2 + .01, z2 - .004)), (3, td, lambda p, u: p.rot('z', 90).mv(x0 + mt / 2 - .01, y0 + u, z2 - .004)), (3, td, lambda p, u: p.rot('z', 90).mv(x1 - mt / 2 + .01, y0 + u, z2 - .004))):
        for i in range(n):
            m += 1; g = RNG(seed + 70 + m); a = g.random(3); wd = L / 3 - .17; u = (i + .5) * L / 3 + (i - 1) * .085
            if m in gone: continue
            h_ = mh * (1.03 if i != 1 else .96); o.append(put(merl(st, wd, h_, mt, seed + 80 + m, GATE, prof=tprof, soot=st.pick(1.45, 1.15, 0), crust=st.pick(.12, .45, 0), top=1. if a[0] > st.pick(.12, .38, 0) or i != 1 else .55 + .3 * a[1], tint=tint, tone=oldtone(seed + 6, .7)), u))
    if plaque: o.append(plaque.mv(cx + (0 if not pipes else -.05), y0 - .07, pz)); o += [box(.03, .07, .10, .004, 'steel').tint((.6, .62, .64)).mv(cx + e * .45, y0 - .035, pz + z) for e in (-1, 1) for z in (-.28, .28)]
    return join(o)
def settled(p, seed, a=.05): 
    def f(v): k = sstep(0, 1., v[:, 2]); v[:, 2] += k * a * vnoise(v * [.33, .33, .1], 1, seed, 2); d = a * .9 * vnoise(v * [.5, .5, .6], 1, seed + 1, 2) * k; v[:, 1] += d; return v
    return p.map(f)
def towergate(st, seed, tint, side, W=8., tw=3., td=4., zs=4.45, mh=.66, wl=9., zw=3.65, wmh=.50, pitch=.62, mw=.51, niches=('stele', 'stele'), pipes=False, tail=None, gone=((), ()), wgone=0., wtint=None, skip=None):
    o = []; y0 = -.97
    for i, s in enumerate((-1, 1)):
        o.append(gatetower(st, s, W / 2, tw, y0, td, zs, mh, seed + 200 * i, tint, niches[i], side.get(s), side.get('z', 2.45), pipes and s > 0, gone[i])); a = W / 2 + tw - .02; b = a + wl; x0, x1 = (a, b) if s > 0 else (-b, -a); o.append(oldwall(st, x0, x1, zw, wmh, pitch, mw, seed + 100 + 200 * i, wtint or tint, wgone, ends=(s < 0, s > 0), skip=skip))
        if tail: o.append(tailwall(st, s, b, b + tail, seed + 150 + i, tint))
    p = settled(join(o), seed)
    if st.k == 'H' and st.lod == 0: g = RNG(seed + 9); X = W / 2 + tw; p = join([p] + growth(st, 0, 0, [('IvyWall', -X - 2.1, -.88, 0, 0, 1.25), ('IvyWall', X + 4.2, -.88, 0, 0, 1.4), ('IvyWall', X + 5.3, -.88, .1, 0, 1.9), ('IvyWall', X + .5, -.88, 0, 0, 1.15), ('IvyWall', -X - 6.4, -.88, 0, 0, 1.25), ('IvyWall', -X - 3.1, -.88, 0, 0, 1.85), ('IvyWall', -X - 7.6, -.88, 0, 0, 1.5), ('FernCluster', X - 1.2, .4, zs, 0, .7), ('FernCluster', -X - 3, -.1, zw, 60, .5)] + [(('GrassTuft_A', 'GrassTuft_B')[i % 2], g.choice([-1, 1]) * g.uniform(W / 2 + .2, X + wl - .4), -1.15 - .25 * g.random(), 0, g.random() * 360, .5 + .4 * g.random()) for i in range(12)] + [('GrassTuft_A', g.choice([-1, 1]) * g.uniform(X, X + wl - .4), g.uniform(-.3, .5), zw, g.random() * 360, .5) for i in range(6)])); s = 1 if 1 in side else -1; cx = s * (W / 2 + tw / 2); p = lamps(st, p, [(cx + d, y0 - .32 - e, .4) for d, e in ((-.62, 0), (-.40, .05), (-.20, -.01), (.46, .03), (.70, 0))], (cx + .12, y0 - .34, .15, 9, .4))
    return p
def tailwall(st, s, xa, xb, seed, tint):
    """stump of the oldest wall that runs on beyond the rebuilt part: 1.9 m high, black, ragged"""
    x0, x1 = (xa - .05, xb) if s > 0 else (-xb, -xa + .05); b = GATE; h = lambda x: np.interp(np.abs(np.asarray(x, float)), [xa, xa + .5, (xa + xb) / 2, xb - .6, xb], [2.15, 1.95, 1.70, 1.45, 1.05]) + .10 * nz2(x, np.asarray(x) * 0, 1.7, seed); so = soft(lambda x, z: .30 + .55 * np.clip(z / 1.6, 0, 1) * (.7 + .8 * nz2(x, z, 1.1, seed + 1))); o = []
    for k in (0, 1):
        q = (lambda x: h(-np.asarray(x))) if k else h; a, e = (x0, x1) if not k else (-x1, -x0); o.append(lay(st, 2.5, hspan(a, e, q, .11), seed + 3 + k, b, lambda z: (-.80 if not k else -.62) + .10 * z, (), .30, soot=so, tone=oldtone(seed + 2), tint=tint, lost=lambda x, z: x * 0 + .03, crust=lambda x, z: .25 * np.clip(nz2(x, z, .9, seed + 4) + .2, 0, 1)).rot('z', 180 * k))
    X = np.linspace(x0, x1, st.n(30, 8)); T = np.linspace(0, 1, 6); xx, tt = np.meshgrid(X, T, indexing='ij'); hh = h(X)[:, None]; Z = hh - .05 - .06 * np.abs(tt - .5); Y = (-.80 + .10 * hh + .04) * (1 - tt) + (.62 - .10 * hh - .04) * tt; o.append(orientto(boxuv(grid(np.stack([xx, Y, Z], -1), 'soil')), (0, 0, 1)).tint((.8, .7, .58))); xe = x1 if s > 0 else x0; z = float(h(np.array([xe]))[0]); o.append(lay(st, z, lambda q: [(-.80 + .10 * q, .62 - .10 * q)] if s > 0 else [(-.62 + .10 * q, .80 - .10 * q)], seed + 8, b, lambda q: -(x1 - x0) / 2 + .04 * math.sin(q * 6), (), .3, soot=lambda x, q: x * 0 + .5, tint=tint).rot('z', 90 * s).mv((x0 + x1) / 2, 0, 0)); return join(o)
@asset('Gate_ChangPhueak', 'Old City', 'ประตูช้างเผือก', nbox=24)
def changphueak(st): t = st.pick((1.04, .92, .80), (.70, .73, .64), (1, 1, 1)); return towergate(st, 6000, t, {1: plate(st, 1.22, .78, 'changphueak', 'changphueaken', None, 'steel', (.30, .31, .33), st.pick((.30, .30, .30), (1.5, 1.45, 1.25), (1, 1, 1))), 'z': 2.35}, wl=8.98, tail=4., pitch=.60, mw=.50)
@asset('Gate_SuanPrung', 'Old City', 'ประตูสวนปรุง', nbox=24)
def suanprung(st): t = st.pick((.98, .96, .94), (.70, .73, .64), (1, 1, 1)); return towergate(st, 6500, t, {1: plate(st, 1.24, .80, 'saenpung', 'saenpungen', norm(LANNA_SP, 290, 212, 465, 300), 'cor' if False else 'steel', st.pick((.95, .52, .36), (.34, .27, .23), (1, 1, 1)), st.pick((.5, .42, .4), (1.5, 1.4, 1.1), (1, 1, 1))), 'z': 2.45}, zs=4.25, mh=.84, zw=3.62, wmh=.68, pitch=.75, mw=.63, wl=9.0, niches=('stele', None))
@asset('Gate_SuanDok', 'Old City', 'ประตูสวนดอก', nbox=24)
def suandok(st): t = st.pick((1.20, 1.03, .92), (.70, .73, .64), (1, 1, 1)); return towergate(st, 7000, t, {-1: plate(st, 1.30, .88, 'suandok', 'suandoken', norm(LANNA_SD, 960, 220, 530, 360), 'steel', (.30, .31, .33), st.pick((.30, .30, .30), (1.5, 1.45, 1.25), (1, 1, 1))), 'z': 2.75}, zs=4.40, mh=.72, zw=3.55, wmh=.55, pitch=.70, mw=.58, wl=9.0, niches=('dark', 'dark'), gone=((2,), (5,)), wgone=.12, skip=lambda x: 9.2 < x < 11.6 or 13.0 < x < 14.4)
@asset('Gate_ChiangMai', 'Old City', 'ประตูเชียงใหม่', nbox=24)
def cmgate(st): t = st.pick((1.05, .93, .84), (.70, .73, .64), (1, 1, 1)); return towergate(st, 7500, t, {1: plate(st, 1.32, .84, 'cmgate', 'cmgateen', norm(LANNA_CM, 320, 208, 590, 365), 'steel', st.pick((2.2, .44, .17), (.32, .25, .21), (1, 1, 1)), st.pick((.5, .42, .4), (1.5, 1.4, 1.1), (1, 1, 1))) + box(1.37, .045, .89, .006, 'steel').tint(st.pick((1.25, 1.28, 1.30), (.7, .7, .7), (1, 1, 1))).mv(0, .030, 0), 'z': 3.05}, tw=3.04, zs=4.50, mh=.84, zw=3.72, wmh=.66, pitch=.80, mw=.70, wl=8.96, niches=(None, 'door'), pipes=True, wtint=st.pick((1.10, .90, .78), (.70, .73, .64), (1, 1, 1)))
# ------------------------------------------------------------------ Three Kings Monument
# Read from Commons "อนุสาวรีย์สามกษัตริย์ .. (2)", "Three Kings Monument, Chiang Mai (I)", "Chiang Mai City Art and Cultural Center - 0001" (straight on, long lens):
#  - three bronzes about 3 m to the tips of the crowns, almost one height; Mangrai stands 0.7 m further back and so looks smaller from the square
#  - left Ngam Mueang: chest to the right, face in three-quarter view to the right, right hand behind the hip with the elbow far out,
#    left arm forward and low with an open palm; middle Mangrai: frontal, arms round the backs of the others;
#    right Ram Khamhaeng: turned to the left, looks down, right arm level with the hand drooping over the open palm, left hand on the hip, wide stride
#  - bare broad chests, narrow waists; two strings of beads across the chest, collar with pendant, two armbands and three bracelets on each arm, big belt clasp
#  - cloth: left one wrapped as wide trousers with patterned hems at mid-calf and a pleated fall in front; middle one with flaring ruffles down both
#    sides and a tiered pendant; right one a full skirt that swings back with zigzag folds
#  - crowns: left band, leaf points, domed knob with panels; middle ringed cone; right a tall vase-shaped spire like a chedi
#  - dull grey-brown bronze #6b5f52, hollows #2c2723, pale tracks of rain on shoulders and thighs; people tie satin sashes round the waists
#  - pedestal of white-grey marble: 3.4 m wide block, sides leaning in, top slab, three hexagonal name plates, white panel with gold writing,
#    bronze ground under the feet; platform of dark grey granite with three steps and a low pyramid at each side
def rz(a): c, s = math.cos(math.radians(a)), math.sin(math.radians(a)); return np.array([[c, -s, 0], [s, c, 0], [0, 0, 1.]])
def rx(a): c, s = math.cos(math.radians(a)), math.sin(math.radians(a)); return np.array([[1., 0, 0], [0, c, -s], [0, s, c]])
def local(f, c, R): c, R = np.array(c, np.float32), np.array(R, np.float32); return lambda p: f((p - c) @ R)
def sgrad(f, P, e=.004): g = np.stack([f((P + np.eye(3)[k] * e).astype(np.float32)) - f((P - np.eye(3)[k] * e).astype(np.float32)) for k in range(3)], 1); return g / np.maximum(np.linalg.norm(g, axis=1), 1e-6)[:, None]
def stick(f, P, off=0., it=5):
    """moves points onto the surface of a solid, `off` above it"""
    P = np.array(P, float)
    for _ in range(it): P = P - (f(P.astype(np.float32)) - off)[:, None] * sgrad(f, P)
    return P
def ringround(f, c, ax, R, off=0., n=48):
    """closed line round a limb: from its axis outwards to the surface"""
    F = frame(nz(np.array(ax, float))); a = np.linspace(0, 2 * np.pi, n + 1); D = np.cos(a)[:, None] * F[:, 0] + np.sin(a)[:, None] * F[:, 1]; t = np.zeros(n + 1); c = np.array(c, float)
    for _ in range(16): t = np.minimum(t - f((c + D * t[:, None]).astype(np.float32)) * .95, R)
    return c + D * (t + off)[:, None]
def beads(P, r, pitch, n=5, m='oldbronze'):
    P = np.asarray(P, float); L = np.linalg.norm(np.diff(P, axis=0), axis=1).sum(); k = max(1, round(L / pitch)); Q = resample(P, k * 4 + 1); s = np.arange(len(Q)); return tube(Q, r * (.62 + .38 * np.abs(np.sin(s * np.pi / 4)) ** .7 + .0), n, m)
def bangle(st, f, c, ax, R, rows, r=.011, m='oldbronze'):
    """ornament round a limb: rows = distances along the axis; the first and last are beaded"""
    ax = nz(np.array(ax, float)); o = []
    if st.lod == 2: return Part()
    for i, u in enumerate(rows):
        P = ringround(f, np.array(c) + ax * u, ax, R, r * .35, 48 if st.lod == 0 else 14); o.append(beads(P, r, r * 2.1, 5, m) if st.lod == 0 and i % 2 == 0 else tube(P, r * .8, 6 if st.lod == 0 else 4, m))
    if len(rows) > 1 and st.lod == 0:                                          # smooth band between the bead rows
        A, B = (ringround(f, np.array(c) + ax * u, ax, R, r * .45, 48) for u in (rows[0], rows[-1])); g = grid(np.stack([A, B], 1), m); ctr = np.array(c) + ax * np.mean(rows); g = boxuv(g); o.append(g if (normals(g) * (g.v - ctr)).sum() > 0 else g.flip())
    return join(o)
def slab(P, th=.008, m='oldbronze', back=True):
    """cloth: grid of points (n, k, 3) given a thickness"""
    P = np.asarray(P, float); n, k = P.shape[:2]; du, dv = np.gradient(P, axis=0), np.gradient(P, axis=1); N = nz(np.cross(du, dv).reshape(-1, 3)).reshape(P.shape); A, B = P + N * th / 2, P - N * th / 2; ga, gb = boxuv(grid(A, m)), boxuv(grid(B, m)); s = 1 if (normals(ga) * N.reshape(-1, 3)).sum() > 0 else -1; ga, gb = (ga, gb.flip()) if s > 0 else (ga.flip(), gb); i = np.r_[np.arange(k), [j * k + k - 1 for j in range(1, n)], [(n - 1) * k + j for j in range(k - 2, -1, -1)], [j * k for j in range(n - 2, -1, -1)]]; ra, rb = A.reshape(-1, 3)[i], B.reshape(-1, 3)[i]; r = boxuv(grid(np.stack([ra, rb], 1), m)); c = P.reshape(-1, 3).mean(0); r = r if (normals(r) * (r.v - c)).sum() > 0 else r.flip(); return join([ga, gb, r])
def strap(f, P, w, off=.006, m='oldbronze', n=5, puff=.35, taper=None):
    """flat band lying on a body along the line P"""
    P = stick(f, P, off); T = nz(np.gradient(P, axis=0)); N = sgrad(f, P); S_ = nz(np.cross(T, N)); u = np.linspace(-1, 1, n); w_ = np.broadcast_to(w if taper is None else w * np.asarray(taper), (len(P),)); Q = P[:, None] + S_[:, None] * (u[None, :, None] * w_[:, None, None] / 2) + N[:, None] * (((1 - u ** 2) * puff * .5 - np.where(np.abs(u) > .99, .6, 0))[None, :, None] * np.minimum(w_, .06)[:, None, None]); g = boxuv(grid(Q, m)); return g if (normals(g) * np.repeat(N, n, 0)).sum() > 0 else g.flip()
def kingface(vox, tash=False, down=0.):
    """head in centimetres of life size: chin at z=0, skull top at 23, face to -y; calm oval face, open eyes, soft lips. down closes the lids for a lowered gaze"""
    c, e, U_, ch = D.cone, D.ell, D.U, D.chain; f = [e((0, 1.4, 14.2), (7.4, 9.1, 8.8)), (e((0, -2.0, 8.8), (6.3, 6.6, 8.8)), 2.), (e((0, -2.9, 3.9), (4.9, 5.0, 3.9)), 2.2), (e((0, -6.6, 1.7), (2.1, 1.7, 1.6)), 2.2), (D.mirx(e((3.4, -4.9, 7.9), (2.6, 2.9, 3.0))), 3.5), (D.mirx(ch([(1.0, -8.35, 12.7), (3.1, -8.25, 13.65), (5.8, -6.3, 12.7)], [.30, .36, .22])), 1.4), (D.mirx(e((3.2, -9.0, 11.15), (2.15, 1.5, 1.25))), 1.5, 'cut'), (D.mirx(e((3.15, -6.62, 11.15), (1.75, 1.75, 1.45))), .12),
         (D.mirx(ch([(1.35, -7.72, 10.95), (2.3, -8.38, 11.95 - down * .6), (3.5, -8.40, 12.10 - down * .6), (5.05, -7.10, 11.25)], [.14, .20, .20, .13])), .22), (D.mirx(ch([(1.45, -7.75, 10.80), (3.1, -8.25, 10.12), (4.85, -7.15, 10.95)], [.10, .14, .10])), .25), (D.mirx(ch([(1.6, -7.8, 12.0), (3.2, -8.25, 12.72 - down * .3), (5.2, -6.7, 11.95)], [.10, .15, .10])), .5),
         (c((0, -8.15, 12.6), (0, -10.05, 8.3), .62, .80), 1.0), (e((0, -10.05, 7.95), (.92, .88, .80)), .6), (D.mirx(e((1.12, -9.15, 7.62), (.72, .95, .66))), .5), (D.mirx(e((.60, -9.55, 7.02), (.34, .52, .34))), .2, 'cut'),
         (ch([(-2.15, -7.95, 5.05), (-1.1, -8.70, 5.36), (-.42, -8.98, 5.55), (0, -8.98, 5.42), (.42, -8.98, 5.55), (1.1, -8.70, 5.36), (2.15, -7.95, 5.05)], [.16, .36, .40, .36, .40, .36, .16]), .6), (ch([(-1.75, -8.05, 4.62), (0, -8.80, 4.28), (1.75, -8.05, 4.62)], [.22, .50, .22]), .6), (ch([(-2.3, -8.15, 5.02), (0, -9.45, 4.90), (2.3, -8.15, 5.02)], [.07, .10, .07]), .22, 'cut'),
         (D.mirx(e((7.4, .9, 10.4), (.80, 1.8, 3.2))), .7), (D.mirx(e((8.05, .3, 10.9), (.45, 1.0, 1.9))), .4, 'cut'), (D.mirx(e((7.2, .4, 6.8), (.55, .8, 1.5))), .5), (c((0, 1.6, 4), (0, 2.6, -7), 4.7, 4.3), 2.6), (D.mirx(ch([(5.4, 2.4, 5.0), (3.4, -1.0, -3), (1.0, -2.2, -8)], [1.0, .8, .6])), 1.8)]
    if tash: f += [(D.mirx(ch([(.35, -9.15, 6.20), (1.4, -8.85, 6.05), (2.7, -7.6, 5.55)], [.20, .24, .08])), .3)]
    return U_(f, 1.)
def leafring(n, r, z, h, w, tilt=10, ry=1.1, m='oldbronze', big=None, d=.55, a0=0.):
    a = a0 + np.arange(n) * 360. / n; o = []
    for t in a: k = big if big and abs((t + 180) % 360 - 180) < 1 else 1; o.append(K.leaf(h * k, w * (1 + (k - 1) * .5), d, m, 0, .62, 7).rot('x', tilt).mv(0, -r, 0).rot('z', t).mv(0, 0, z))
    p = join(o); return p.cp(v=p.v * [1, ry, 1])
def kingcrown(st, kind):
    """crowns in the measure of the head (centimetres of life size); the band sits on the brow"""
    n = st.n(36, 10); m = 'oldbronze'; o = [lathe([(7.6, 14.8), (8.5, 15.0), (8.8, 15.6), (8.4, 16.2), (8.5, 16.7), (8.9, 17.3), (8.8, 18.2), (8.2, 18.8), (7.4, 19.4)], n, m)]; q = np.linspace(0, 2 * np.pi, 49)
    circ_ = lambda r, z: np.c_[np.sin(q) * r, -np.cos(q) * r, np.full(49, z)]
    if st.lod == 0: o += [beads(circ_(8.75, 15.3), .42, .95), beads(circ_(8.95, 17.9), .42, .95)]
    if kind == 0:
        o += [leafring(16, 8.6, 18.0, 3.6, 3.0, 12, 1., big=1.45), lathe([(7.4, 19.3), (6.6, 20.6), (5.2, 21.6), (4.9, 22.2), (5.1, 22.8), (4.6, 23.2), (4.5, 26.2), (4.0, 28.2), (2.7, 29.6), (2.2, 30.0), (2.6, 30.5), (2.8, 31.3), (2.4, 32.3), (1.5, 33.1), (1.7, 33.6), (1.3, 34.8), (.55, 36.4), (.0, 37.2)], n, m), leafring(6, 4.75, 22.6, 5.6, 4.0, -3, 1., d=.5), leafring(12, 5.3, 20.8, 2.0, 2.2, 14, 1.)]
        if st.lod == 0: o += [beads(circ_(5.1, 22.6), .32, .8), beads(circ_(2.7, 30.7), .26, .65)]
    elif kind == 1:
        o += [leafring(14, 8.7, 17.8, 4.2, 3.3, 14, 1., big=1.35), leafring(14, 7.9, 19.2, 3.4, 3.0, 8, 1., a0=12.8)]; R = np.linspace(6.6, 1.7, 7); z = 19.0; pr = [(7.4, 19.0)]
        for i, r in enumerate(R): h = 2.35 - .13 * i; pr += [(r * .90, z), (r, z + h * .25), (r, z + h * .55), (r * .84, z + h * .92)]; z += h
        o.append(lathe(pr + [(1.0, z), (1.5, z + .6), (1.5, z + 1.4), (.7, z + 2.6), (0, z + 3.4)], n, m))
        if st.lod == 0: o += [beads(circ_(r * 1.0, 19.0 + sum(2.35 - .13 * j for j in range(i)) + .9), .26, .7) for i, r in enumerate(R[:5])]
    else:
        o += [leafring(16, 8.6, 18.0, 4.0, 3.0, 9, 1., big=1.4), leafring(12, 7.2, 19.8, 3.0, 2.8, 4, 1.), lathe([(7.4, 19.3), (6.9, 20.8), (7.1, 21.4), (6.4, 22.0), (5.5, 22.5), (5.8, 23.2), (5.6, 24.0), (4.4, 24.5), (4.7, 25.2), (4.3, 25.8), (3.5, 26.6), (3.0, 28.6), (2.9, 30.4), (3.7, 31.0), (4.0, 31.6), (3.7, 32.3), (2.6, 32.8), (2.9, 33.6), (2.6, 34.4), (1.9, 34.9), (2.1, 35.7), (1.6, 36.6), (1.0, 37.3), (1.2, 38.0), (.6, 39.4), (0, 40.2)], n, m)]
        if st.lod == 0: o += [beads(circ_(7.0, 21.2), .32, .8), beads(circ_(5.7, 23.6), .30, .75), beads(circ_(3.95, 31.6), .26, .65)]
    p = join(o); p = p.cp(v=p.v * [1, 1.13, 1]).rot('x', -5).mv(0, 1.9, -1.3); e = []
    if st.lod < 2:
        for s in (-1, 1):
            if kind == 0: e += [K.leaf(h, 2.0, .9, m, .3 * s, .7).rot('y', a * s).rot('z', 62 * s).mv(s * 6.2, 5.4, z_) for h, a, z_ in ((4.2, 112, 7.6), (3.8, 84, 8.6), (3.2, 58, 9.6), (3.2, 140, 6.6), (2.6, 165, 6.0))]
            else: e += [lathe([(0, -5.6), (.55, -4.6), (.95, -3.2), (.75, -2.2), (.35, -1.6), (.75, -1.0), (.80, -.4), (.35, 0), (.0, .1)], 10, m).mv(s * 7.6, .4, 5.4)]
            if kind == 2: e += [K.leaf(6.4, 2.2, .9, m, .35, .7).rot('y', 118).rot('z', 90 + 50 * (1 - s)).mv(s * 6.4, 4.6, 2.6), K.leaf(4.6, 1.8, .9, m, .35, .7).rot('y', 80).rot('z', 90 + 50 * (1 - s)).mv(s * 6.2, 4.8, 3.6)]
        t = np.linspace(-1, 1, 25); A = np.radians(108 * t); L = np.c_[np.sin(A) * 7.75, -np.cos(A) * 9.3 + 1.0, 15.2 + 1.0 * np.cos(np.clip(np.abs(t) * 2.2, 0, np.pi)) - 4.2 * np.clip((np.abs(t) - .62) / .38, 0, 1) ** 1.2]; e.append(beads(L, .48, 1.0))
    return join([p] + e)
def hand(w, d, n, kind, s, vox, st):
    """hand from the wrist w: d along the fingers, n the way the palm looks, s = +1 when the thumb lies on the side cross(d, n)"""
    d = nz(np.array(d, float)); n = np.array(n, float); n = nz(n - d * (n @ d)); l = np.cross(d, n) * s; w = np.array(w, float); curl = dict(open=(6, 14, 12, 10), droop=(22, 26, 24, 18), hip=(8, 14, 12, 8), fist=(40, 60, 55, 35))[kind]; f = [D.chain([w - d * .05, w + d * .02], [.036, .035], None)]
    for i, (a, L) in enumerate(((.050, .94), (.017, 1.03), (-.017, .98), (-.049, .80))):
        k = w + d * (.142 - .010 * abs(i - 1.2)) + l * a; f.append((D.chain([w + d * .015 + l * a * .55, k], [.025, .023]), .03)); q = k; ang = curl[0] + 3 * i; P = [k]
        for h in (.056, .040, .031): e = d * math.cos(math.radians(ang)) + n * math.sin(math.radians(ang)); e = nz(e + l * a * .9); q = q + e * h * L; P.append(q); ang += curl[1] + 2 * i
        f.append((D.chain(P, [.0195, .0175, .0155, .0125]), .012))
    f.append((D.ell(w + d * .055 + l * .036 + n * .012, (.034, .034, .034)), .03)); tb = [w + d * .035 + l * .045 + n * .010, w + d * .085 + l * .082 + n * .022, w + d * .125 + l * .092 + n * (.030 if kind != 'droop' else .055), w + d * .155 + l * .090 + n * (.034 if kind != 'droop' else .080)]; f.append((D.chain(tb, [.024, .021, .018, .013]), .016)); F = D.U(f, .02); P = np.array([w - d * .07 - .06, w + d * .33]); lo = np.minimum(w - .10, w + d * .34 - .12); hi = np.maximum(w + .10, w + d * .34 + .12); return F, lo, hi
def foot(a, d):
    """bare foot under the ankle a (z about .13), toes towards d"""
    d = nz(np.array([d[0], d[1], 0.])); s = np.array([-d[1], d[0], 0]); a = np.array(a, float); g = np.array([a[0], a[1], 0]); z = np.array([0, 0, 1.]); f = [D.chain([a + z * .22, a + z * .05, a - z * .02], [.066, .054, .056]), (D.ell(g - d * .062 + z * .045, (.050, .050, .048)), .05), (D.chain([a - z * .035, g + d * .09 + z * .062, g + d * .175 + z * .034], [.056, .052, .034]), .06), (D.chain([g + d * .165 + s * .052 + z * .028, g + d * .175 + z * .030, g + d * .145 - s * .052 + z * .026], [.028, .030, .026]), .05), (D.ell(a - z * .012 + s * .046, (.022, .022, .022)), .03), (D.ell(a - z * .020 - s * .046, (.022, .022, .022)), .03)]
    return f, g, d, s
def toes(g, d, s, big): z = np.array([0, 0, 1.]); return [(D.chain([g + d * .175 + s * big * o + z * .026, g + d * (.175 + L * .6) + s * big * o * 1.06 + z * (r + .010), g + d * (.175 + L) + s * big * o * 1.04 + z * r], [r * 1.02, r, r * .92]), .012) for o, L, r in ((.050, .098, .0255), (.016, .092, .0185), (-.013, .080, .0175), (-.038, .066, .0165), (-.061, .050, .0160))]
POSE = [dict(pyaw=10, cyaw=22, hyaw=50, hp=0, head=(.035, -.035), el=((-.565, .03, 1.735), (.375, .02, 1.63)), wr=((-.335, .145, 1.49), (.545, -.225, 1.44)), hd=((.62, .30, -.55), (.74, -.60, -.16)), hn=((.45, -.85, 0), (.12, -.10, 1)), kind=('hip', 'open'), th=(1, -1), kn=((-.140, -.05, .72), (.165, -.09, .72)), an=((-.165, .03, .13), (.215, .0, .13)), fd=((-.22, -1), (.66, -.75)), crown=0),
        dict(pyaw=0, cyaw=3, hyaw=14, hp=0, head=(.0, -.02), el=((-.53, .10, 1.735), (.53, .10, 1.735)), wr=((-.755, -.13, 1.545), (.755, -.13, 1.545)), hd=((-.80, -.50, -.25), (.80, -.50, -.25)), hn=((.3, .3, -1), (-.3, .3, -1)), kind=('hip', 'hip'), th=(-1, 1), kn=((-.115, -.04, .72), (.115, -.04, .72)), an=((-.125, .02, .13), (.125, .02, .13)), fd=((-.28, -1), (.28, -1)), crown=1),
        dict(pyaw=-20, cyaw=-28, hyaw=-42, hp=9, head=(-.03, -.04), el=((-.47, -.08, 1.745), (.60, .02, 1.79)), wr=((-.665, -.355, 1.67), (.372, -.135, 1.55)), hd=((-.50, -.42, -.76), (-.86, -.48, -.18)), hn=((.55, .25, -.70), (-.25, .95, -.1)), kind=('droop', 'hip'), th=(1, 1), kn=((-.225, -.13, .71), (.145, .0, .71)), an=((-.385, -.16, .13), (.215, .08, .13)), fd=((-.82, -.57), (.26, -.97)), crown=2)]
def kingbody(i):
    """distance functions of one figure, 2.55 m from sole to skull: (bare body, cloth, arms info)"""
    q = POSE[i]; Rc, Rp = rz(q['cyaw']), rz(q['pyaw']); cc = np.array([0, 0, 1.83]); Rm = rz((q['cyaw'] + q['pyaw']) / 2); e, ch, mx = D.ell, D.chain, D.mirx
    chest = D.U([e((0, .012, -.02), (.232, .150, .27)), (e((0, .02, .145), (.262, .122, .125)), .08), (mx(e((.118, -.074, .092), (.140, .066, .086))), .055), (mx(ch([(.045, .045, .37), (.15, .04, .285), (.27, .022, .245)], [.055, .052, .046])), .06), (mx(e((.185, .055, .0), (.066, .085, .21))), .06), (mx(ch([(.030, -.086, .238), (.14, -.076, .262), (.26, -.02, .268)], [.012, .013, .012])), .07), (mx(e((.135, -.138, .050), (.012, .009, .012))), .010), (ch([(0, -.172, .15), (0, -.158, -.10)], .010), .045, 'cut'), (ch([(0, .175, .20), (0, .165, -.16)], .014), .06, 'cut'), (mx(e((.095, .150, .14), (.085, .035, .10))), .05), (mx(ch([(.05, -.150, -.125), (.15, -.125, -.165)], .008)), .04, 'cut')], .05)
    belly = D.U([e((0, .008, 0), (.186, .124, .27)), (mx(e((.052, -.098, .06), (.050, .030, .075))), .04), (mx(e((.050, -.098, -.05), (.048, .030, .07))), .04), (e((0, -.128, -.055), (.012, .02, .016)), .014, 'cut'), (mx(e((.150, -.012, -.12), (.06, .085, .09))), .05)], .05)
    f = [local(chest, cc, Rc), (local(belly, (0, 0, 1.57), Rm), .07), (e((0, .01, 1.36), (.215, .155, .17), Rp), .06)]; sh = [cc + Rc @ np.array([s * .306, .012, .208]) for s in (-1, 1)]; arm = []
    for k in (0, 1):
        s, el, wr = sh[k], np.array(q['el'][k]), np.array(q['wr'][k]); u, v = el - s, wr - el; b = nz(np.cross(np.cross(u, v), u)); arm.append((s, el, wr)); f += [(e(s + [0, 0, -.012], (.094, .092, .108)), .06), (ch([s, s + u * .32, s + u * .62, el - u * .05], [.082, .079, .069, .054]), .035), (e(s + u * .52 + b * .020, (.058, .058, .10), frame(u)), .04), (e(s + u * .48 - b * .024, (.054, .054, .11), frame(u)), .04), (ch([el, el + v * .22, el + v * .5, el + v * .82, wr], [.053, .062, .053, .039, .036]), .03), (e(el - b * .018 - nz(v) * .01, (.034, .034, .036)), .02)]
    H0 = np.array([q['head'][0], q['head'][1], 2.195]); nb = cc + Rc @ np.array([0, .035, .27]); f.append((ch([nb - [0, 0, .05], H0 + [0, .025, .05]], [.090, .076]), .06)); return D.U(f, .04), arm, H0
def kingcloth(i):
    q = POSE[i]; e, ch = D.ell, D.chain; Rp = rz(q['pyaw']); hip = [np.array([0, 0, 1.28]) + Rp @ np.array([s * .108, 0, 0]) for s in (-1, 1)]; kn = [np.array(k) for k in q['kn']]; an = [np.array(a) for a in q['an']]; hem = (.355, .33, .345)[i]; fl = (.150, .128, .165)[i]; f = [e((0, .008, 1.38), (.226, .168, .17), Rp), (e((0, .075, 1.24), (.20, .13, .15), Rp), .06)]
    for k in (0, 1): b = kn[k] + (an[k] - kn[k]) * ((kn[k][2] - hem + .02) / (kn[k][2] - an[k][2])); c = (.0, .02, 0); f.append((ch([hip[k], hip[k] * .45 + kn[k] * .55, kn[k], kn[k] * .4 + b * .6, b], [(.152, .146, .116, .108, .140), (.150, .140, .122, .124, fl), (.150, .140, .13, .15, fl)][i]), .06 if i == 0 else .05))
    if i == 2: f += [(ch([(0, .02, 1.2), (-.05, -.01, .80), ((an[0][0] + an[1][0]) / 2, -.02, hem)], [.17, .19, .24], ((0, 1, 0), 1.25)), .12)]
    if i == 0: f += [(ch([(0, .01, 1.15), (.01, .0, .92)], [.13, .06]), .10)]
    if i == 1: f += [(ch([(0, .01, 1.15), (.0, -.0, .40)], [.12, .10]), .08)]
    folds = {0: [((.03, -.16, 1.40), (-.10, -.19, 1.12), (-.17, -.17, .86)), ((.03, -.16, 1.36), (-.05, -.18, 1.05), (-.10, -.19, .74)), ((.06, -.16, 1.40), (.15, -.19, 1.12), (.24, -.17, .84)), ((.05, -.16, 1.34), (.11, -.20, 1.02), (.17, -.22, .70)), ((-.19, -.08, 1.34), (-.25, -.05, 1.0), (-.26, -.02, .62)), ((.20, -.02, 1.36), (.27, -.03, 1.0), (.29, -.04, .62)), ((-.10, .17, 1.25), (-.15, .16, .9), (-.17, .15, .55)), ((.10, .18, 1.25), (.17, .16, .9), (.21, .14, .55))], 1: [((s * .10, -.17, 1.34), (s * .13, -.18, 1.0), (s * .13, -.17, .55)) for s in (-1, 1)] + [((s * .05, -.16, 1.2), (s * .06, -.17, .8), (s * .07, -.15, .45)) for s in (-1, 1)] + [((s * .12, .17, 1.2), (s * .13, .16, .8), (s * .13, .15, .42)) for s in (-1, 1)], 2: [((-.05, -.17, 1.38), (-.19, -.17, 1.02), (-.34, -.24, .50)), ((-.03, -.17, 1.34), (-.12, -.21, .95), (-.26, -.30, .42)), ((.0, -.18, 1.34), (-.05, -.23, .9), (-.16, -.32, .40)), ((.10, -.17, 1.36), (.10, -.21, .95), (.08, -.24, .42)), ((.18, -.12, 1.36), (.24, -.12, .95), (.27, -.10, .42)), ((-.15, -.06, 1.34), (-.30, -.06, .95), (-.47, -.10, .45)), ((.10, .17, 1.25), (.16, .19, .85), (.20, .24, .42)), ((-.05, .19, 1.25), (-.08, .22, .85), (-.12, .25, .42)), ((-.15, .15, 1.2), (-.24, .15, .85), (-.36, .12, .45))]}[i]
    g = D.U(f, .06); F = [g] + [(D.chain(catmull(stick(g, np.array(P), -.002, 6), 5), .016), .050) for P in folds]; g2 = D.U(F, .05); zc = lambda p: hem + .020 * np.sin(p[:, 0] * 21 + p[:, 1] * 13 + i) + .012 * np.sin(p[:, 0] * 47 - p[:, 1] * 31); top = 1.505
    def body(p): return np.maximum(np.maximum(g2(p), (zc(p) - p[:, 2]) * .8), (p[:, 2] - top) * .95)
    return body, g2, hem, kn, an, Rp
def patina(p, F, st, seed, dark=1.):
    """hollows dark, tops washed pale, rain tracks; F = distance function of the whole figure"""
    n = normals(p); ao = np.ones(len(p.v)) if F is None else sum(np.clip(F((p.v + n * h).astype(np.float32)) / h, 0, 1) * w for h, w in ((.02, .4), (.06, .35), (.14, .25))); up = np.clip(n[:, 2], 0, 1); v = vnoise(p.v * [9, 9, .9], 1, seed, 3); b = vnoise(p.v * 2.2, 1, seed + 1, 3); k = (.30 + .85 * ao) * (1 + .07 * b) * (1 + .24 * up) * (1 + .15 * np.clip(v, 0, 1) * (.3 + up)); g = np.clip(up * 1.3 - .25 + .5 * b, 0, 1) * st.pick(.22, .7, 0); c = k[:, None] * (1 - g[:, None] * (1 - np.array([.92, 1.06, .90]))) * np.array(st.pick((1.0, .97, .93), (.85, .92, .84), (1, 1, 1))) * dark; return p.cp(c=c * (1 if p.c is None else p.c))
def king(st, i):
    """one bronze figure, soles on z=0"""
    q = POSE[i]; m = 'oldbronze'; L = st.lod; vx = (.0105, .020, .042)[L]; ad = (.12, .2, .3)[L]; body, arm, H0 = kingbody(i); cloth, cl0, hem, kn, an, Rp = kingcloth(i); allf = D.U([body, cloth], .01); o = []; Rc = rz(q['cyaw'])
    o.append(D.mesh(body, (-.95, -.62, 1.40), (.95, .45, 2.33), vx, m, ad)); o.append(D.mesh(cloth, (-.72, -.62, hem - .06), (.60, .48, 1.53), vx * 1.05, m, ad))
    R = rz(q['hyaw']) @ rx(q['hp']); s = .382 / 23; hv = (.30, .55, 1.2)[L]; h = D.mesh(kingface(hv, i == 0, (0, 0, 1)[i]), (-9, -13, -7), (9, 11.5, 24), hv, m, (.05, .15, .3)[L]); cr = kingcrown(st, q['crown']); hh = join([h, cr]); hh = hh.cp(v=(hh.v * s) @ R.T + H0); F_h = local(lambda p: D.U([kingface(1.)], 1.)(p / s) * s, H0, R); o.append(hh)
    for k in (0, 1):
        S_, el, wr = arm[k]; v = nz(wr - el); u = nz(el - S_)
        if L < 2: F, lo, hi = hand(wr, q['hd'][k], q['hn'][k], q['kind'][k], q['th'][k], None, st); o.append(D.mesh(F, lo, hi, (.0062, .0125)[L], m, ad)); 
        else: o.append(D.mesh(hand(wr, q['hd'][k], q['hn'][k], q['kind'][k], q['th'][k], None, st)[0], wr - .3, wr + .3, .03, m, .3))
        if L < 2: o += [bangle(st, body, S_ + u * .27, u + np.array([0, 0, .0]), .13, (-.022, 0, .022), .0105), bangle(st, body, wr - v * .055, v, .09, (-.018, 0, .018), .0095), bangle(st, body, wr - v * .125, v, .09, (-.013, .013), .0095)] + ([bangle(st, body, wr - v * .185, v, .10, (-.012, .012), .0095)] if i != 1 else [])
        if L == 0:                                                              # flame leaves above the armband
            P = ringround(body, S_ + u * .24, u, .13, .008, 24); a = P[np.argmax((P - S_) @ np.array([(-1, 1)[k], -.6, 0]))]; N = sgrad(body, a[None])[0]; X = nz(np.cross(-u, N)); M = np.stack([X, -N, -u], 1)
            for w_, h_, t in ((.05, .105, 0), (.034, .07, 32), (.034, .07, -32)): o.append(K.leaf(h_, w_, .012, m, 0, .7).rot('y', t).T(M4(M, a)))
        fs, g, d, sd = foot(an[k], q['fd'][k]); big = -1 if k == 0 else 1; big = 1 if (sd @ np.array([1 if k == 0 else -1, 0, 0])) > 0 else -1; Ff = D.U(fs + (toes(g, d, sd, big) if L < 2 else []), .03); calf = D.chain([kn[k] * .35 + an[k] * .65, an[k] + [0, 0, .05]], [.082, .058]); Ff2 = D.U([Ff, (calf, .04)], .03); o.append(D.mesh(Ff2, np.minimum(g - .20, g + d * .30 - .12) * [1, 1, 0] + [0, 0, -.004], np.maximum(g + .20, g + d * .30 + .12) * [1, 1, 0] + [0, 0, .52], (.0085, .017, .035)[L], m, ad))
        if L < 2: o += [bangle(st, Ff2, an[k] + [0, 0, .085], (0, 0, 1), .13, (-.02, 0, .02), .010)]
    if L < 2: o += ornaments(st, i, body, cloth, cl0, allf, hem, kn, an, Rc, Rp)
    allh = D.U([allf, F_h], .01); p = join([patina(x, allh if len(x.v) < 60000 else allh, st, 90 + i) for x in o if len(x.v)]); return p, allf
def ornaments(st, i, body, cloth, cl0, allf, hem, kn, an, Rc, Rp):
    """strings of beads, belt, pleated falls and ruffles"""
    m = 'oldbronze'; o = []; L = st.lod; cc = np.array([0, 0, 1.83]); W = lambda P: cc + np.array(P, float) @ Rc.T; bd = lambda P, r=.0105: beads(stick(body, resample(catmull(P, 6), 60 + 4 * len(P)), r * .5), r, r * 2.1) if L == 0 else tube(stick(body, resample(catmull(P, 4), 12), r * .4), r * .8, 4, m)
    col = [(0, .165, .335), (-.10, .14, .335), (-.13, .06, .305), (-.115, -.075, .245), (-.06, -.13, .19), (0, -.16, .165), (.06, -.13, .19), (.115, -.075, .245), (.13, .06, .305), (.10, .14, .335), (0, .165, .335)]; o.append(bd(W(col), .0125))
    if i == 1:
        o += [bd(W([(x * 1.22, y, z - .045 - .02 * (abs(x) < .07)) for x, y, z in col]), .0125), bd(W([(0, .14, .37), (-.09, .11, .36), (-.11, .06, .34), (-.09, -.05, .30), (0, -.11, .272), (.09, -.05, .30), (.11, .06, .34), (.09, .11, .36), (0, .14, .37)]), .009)]
        if L == 0: P = stick(body, resample(catmull(W([(x * 1.45, y, z - .085 - .03 * (abs(x) < .07)) for x, y, z in col[3:-3]]), 6), 17), .002); N = sgrad(body, P); o += [K.leaf(.055, .034, .012, m, 0, .8, 5).rot('x', 180).T(M4(np.stack([nz(np.cross([0, 0, 1.], -n_)), -n_, nz(np.cross(-n_, nz(np.cross([0, 0, 1.], -n_))) * -1) * -1], 1), p_ + n_ * .004)) for p_, n_ in zip(P, N)]
    x = {0: [[(.10, -.13, .21), (.045, -.19, .02), (-.06, -.17, -.13), (-.20, -.05, -.20), (-.16, .13, -.12), (.0, .18, .06), (.14, .13, .22), (.12, -.02, .27), (.10, -.13, .21)], [(.13, -.12, .20), (.13, -.17, .0), (.07, -.17, -.15), (-.08, -.15, -.25), (-.20, -.03, -.27), (-.15, .13, -.20), (.0, .17, .0), (.16, .12, .20), (.15, -.02, .27), (.13, -.12, .20)]], 1: [[(.15, -.10, .20), (.07, -.17, -.02), (-.05, -.16, -.15), (-.19, -.05, -.22), (-.15, .13, -.12), (.0, .18, .06), (.15, .12, .22), (.16, .0, .27), (.15, -.10, .20)], [(0, .16, -.20), (-.16, .10, -.21), (-.20, -.04, -.20), (-.07, -.15, -.17), (0, -.17, -.155), (.07, -.15, -.17), (.20, -.04, -.20), (.16, .10, -.21), (0, .16, -.20)]], 2: [[(-.12, -.12, .22), (-.02, -.18, .08), (.08, -.17, -.10), (.20, -.05, -.18), (.15, .13, -.10), (.0, .18, .08), (-.14, .13, .22), (-.15, .0, .27), (-.12, -.12, .22)], [(-.16, -.10, .20), (-.15, -.15, .0), (-.17, -.10, -.18)], [(.10, -.13, .22), (.0, -.18, .09), (-.10, -.16, -.03), (-.21, -.06, -.12), (-.16, .13, -.04), (.0, .18, .10), (.14, .13, .23), (.14, .0, .27), (.10, -.13, .22)], [(0, .16, -.22), (-.16, .10, -.22), (-.20, -.05, -.20), (0, -.16, -.17), (.20, -.05, -.20), (.16, .10, -.22), (0, .16, -.22)]]}[i]; o += [bd(W(P)) for P in x]
    def rosette(c, r, f=body, k=8):
        c = stick(f, np.array([c], float), .004)[0]; N = sgrad(f, c[None])[0]; X = nz(np.cross([0, 0, 1.], N) if abs(N[2]) < .95 else np.array([1., 0, 0])); M = np.stack([X, -N, np.cross(X, -N)], 1); g = [K.leaf(r, r * .72, r * .28, m, 0, .6, 5).rot('x', -14).rot('y', a) for a in np.arange(k) * 360 / k]; g += [K.leaf(r * .62, r * .5, r * .34, m, 0, .6, 5).rot('x', -26).rot('y', a + 180 / k) for a in np.arange(k) * 360 / k] + [lathe([(r * .30, 0), (r * .28, r * .25), (r * .14, r * .42), (0, r * .46)], 9, m).rot('x', 90)]; return join(g).T(M4(M, c))
    if L == 0:
        pc = {0: [(.07, -.17, .155), .055], 1: [(0, -.17, .11), .045], 2: [(-.03, -.17, .13), .055]}[i]; o.append(rosette(W([pc[0]])[0], pc[1])); o += [rosette(W([P])[0], r) for P, r in {0: [((.13, -.15, .205), .035)], 1: [((0, -.17, -.155), .038), ((0, -.17, .05), .028)], 2: [((-.03, -.18, .06), .036), ((-.16, -.1, -.19), .03)]}[i]]
    # belt: three rows of beads and a broad band, the clasp, the loops of the sash
    bz = 1.485; wr_ = lambda z, off=.006, f=allf: ringround(f, (0, .005, z), Rp @ np.array([math.sin(.10 * (i - 1)), 0, 1.]), .34, off, 64 if L == 0 else 20)
    for z, r in ((bz + .012, .014), (bz - .045, .0125), (bz - .095, .0125)): o.append(beads(wr_(z), r, r * 2.1) if L == 0 else tube(wr_(z), r, 4, m))
    A, B = wr_(bz + .01, .004), wr_(bz - .10, .004); g = boxuv(grid(np.stack([A, (A + B) / 2 + nz((A + B) / 2 * [1, 1, 0]) * .008, B], 1), m)); o.append(g if (normals(g) * (g.v * [1, 1, 0])).sum() > 0 else g.flip())
    X = Rp[:, 0]; Fw = -Rp[:, 1]; fx = {0: .055, 1: 0., 2: -.075}[i]; fr = lambda x, z: X * x + Fw * .24 + np.array([0, 0, z])
    if L == 0:
        for x, z, r in ((fx, bz - .06, .075), (fx + .055, bz - .10, .05), (fx - .055, bz - .10, .05), (fx, bz - .15, .055), (fx, bz - .215, .040), (fx, bz - .265, .030)): o.append(rosette(fr(x, z), r, allf, 7))
        o += [rosette(stick(allf, np.array([X * x + Fw * .14 + np.array([0, 0, bz - .045])]), 0)[0], .024, allf, 6) for x in (-.20, -.15, .15, .20)]
    path = lambda P: resample(catmull(np.array([X * a + Fw * b + np.array([0, 0, c]) for a, b, c in P]), 8), 30 if L == 0 else 10); tp = lambda a, b: np.interp(np.linspace(0, 1, 30 if L == 0 else 10), [0, .15, .8, 1], [a, 1, .8, b])
    S_ = {0: [([(.03, .2, 1.44), (-.06, .22, 1.34), (-.17, .17, 1.30), (-.235, .05, 1.39), (-.23, -.05, 1.46)], .075, .4, .6), ([(.02, .2, 1.40), (-.02, .24, 1.20), (-.08, .24, 1.02), (-.18, .16, .90), (-.27, .02, .86)], .040, .6, .3), ([(.09, .2, 1.42), (.13, .22, 1.20), (.15, .24, .96), (.10, .26, .70)], .040, .5, .5)], 1: [([(-.17, .12, 1.40), (-.09, .20, 1.31), (0, .22, 1.28), (.09, .20, 1.31), (.17, .12, 1.40)], .060, .6, .6), ([(-.14, .15, 1.36), (-.07, .21, 1.235), (0, .23, 1.20), (.07, .21, 1.235), (.14, .15, 1.36)], .045, .6, .6)], 2: [([(-.05, .2, 1.43), (.05, .22, 1.30), (.17, .15, 1.26), (.24, .02, 1.30), (.22, -.08, 1.40)], .085, .5, .6), ([(-.09, .2, 1.40), (-.17, .20, 1.24), (-.25, .12, 1.10), (-.31, .02, 1.05)], .050, .6, .2), ([(-.03, .2, 1.36), (.06, .25, 1.16), (.16, .22, 1.04), (.27, .10, 1.00), (.30, -.06, 1.04)], .050, .6, .1)]}[i]
    o += [strap(allf, path(P), w, .004, m, 5, .55, tp(a, b)) for P, w, a, b in S_]
    # pleated fall in front: zigzag folds laid over the thighs, spreading and curling at the hem
    def fall(x0, x1, w0, w1, z0, z1, n, amp, seed, wave=.03, sw=0.):
        nu, nv = (n * 4 + 1, 26) if L == 0 else (n * 2 + 1, 7); u = np.linspace(-1, 1, nu); v = np.linspace(0, 1, nv); uu, vv = np.meshgrid(u, v, indexing='ij'); w = w0 + (w1 - w0) * vv ** 1.4; x = x0 + (x1 - x0) * vv + uu * w + sw * np.sin(vv * 3) * vv; z = z0 + (z1 - z0) * vv + wave * np.sin(uu * n * 1.55 + seed) * vv ** 3 + .05 * np.abs(uu) ** 2 * vv ** 2; O = (X[None, None] * x[..., None] + Fw * .75 + np.array([0, 0, 1.]) * z[..., None]).reshape(-1, 3); t = np.zeros(len(O))
        for _ in range(40): t = np.minimum(t + cl0((O - Fw * t[:, None]).astype(np.float32)) * .9, .95)
        P = O - Fw * t[:, None]; d = (O - P) @ Fw; dd = d.reshape(uu.shape); dd = np.minimum.accumulate(np.minimum(dd, .80), 1) if False else dd; tri = 2 * np.abs((uu * n / 2 + .25) % 1 - .5); a = amp * (.35 + .9 * vv); lift = .010 + a * tri + .045 * vv ** 5; P = O - Fw * (np.minimum(dd, np.median(dd, 0)[None] + .05).reshape(-1, 1) - lift.reshape(-1, 1)); return slab(P.reshape(nu, nv, 3), .012, m)
    if i == 0: o += [fall(.05, .035, .045, .125, 1.40, .40, 5, .022, 1.), fall(.07, .06, .03, .070, 1.38, .72, 3, .022, 2.)]
    if i == 1:
        for z0, z1, w0, w1 in ((1.30, 1.02, .035, .062), (1.06, .80, .030, .050), (.86, .58, .034, .062), (.64, .36, .042, .088)): o.append(fall(0, 0, w0, w1, z0, z1, 3, .016, z0 * 5, .012))
        for s in (-1, 1):                                                       # ruffles down both sides: flaring tiers with curled points
            for q_, (zl, e, h, w) in enumerate(((1.36, .040, .15, .12), (1.285, .046, .16, .135), (1.205, .050, .17, .145), (1.115, .056, .22, .15), (.785, .050, .36, .14), (.645, .058, .28, .15), (.500, .064, .28, .16), (.350, .078, .30, .17))):
                nu, nv = (15, 13) if L == 0 else (5, 5); u = np.linspace(-1, 1, nu); t = np.linspace(0, 1, nv); uu, tt = np.meshgrid(u, t, indexing='ij'); y_ = -.02 + uu * w * (.72 + .28 * tt) + .010 * np.sin(q_ * 2.1); xb = np.minimum.reduce([ringx(allf, s, float(a_), np.array([zl + .02, zl + h * .6])).mean() * np.ones(1) for a_ in (-.05, .03)])[0]; r = np.interp(tt, [0, .22, .50, .75, .92, 1.], [-.020, .006, .24 * e, .62 * e, .94 * e, 1.0 * e]) * (1 - .45 * uu ** 2); z = zl + np.interp(tt, [0, .22, .50, .75, .92, 1.], [h, .68 * h, .37 * h, .13 * h, .015 * h, .0]) + .008 * np.sin(uu * 4.2 + q_) * tt ** 2 + .030 * uu ** 2 * tt; bow_ = np.array([ringx(allf, s, float(a_), np.array([zl + .05]))[0] for a_ in y_[:, -1]]) - xb; o.append(slab(np.stack([s * (xb + np.clip(bow_, -.10, .02)[:, None] + r), y_, z], -1), .009, m))
    if i == 2: o += [fall(-.075, -.17, .045, .16, 1.38, .37, 5, .026, 1., .035, -.02), fall(-.03, .06, .035, .115, 1.36, .39, 4, .024, 2.5, .03, .02), fall(-.11, -.30, .03, .085, 1.34, .42, 3, .022, .5, .02, -.02)]
    # patterned hems
    for k in (0, 1):
        ax = nz(kn[k] - an[k]); c0 = kn[k] + (an[k] - kn[k]) * ((kn[k][2] - hem) / (kn[k][2] - an[k][2]))
        if i != 2: o += [beads(ringround(cl0, c0 + ax * u, ax, .21, .002, 56), .009, .02) if L == 0 else tube(ringround(cl0, c0 + ax * u, ax, .21, .002, 16), .008, 4, m) for u in (.055, .165)]
    if i == 2: c = (an[0] + an[1]) / 2; o += [beads(ringround(cl0, (c[0], -.02, hem + z), (0, 0, 1), .5, .002, 90), .009, .02) if L == 0 else tube(ringround(cl0, (c[0], -.02, hem + z), (0, 0, 1), .5, .002, 24), .008, 4, m) for z in (.065, .175)]
    return o
def ringx(f, s, y, z):
    """how far the figure reaches to the side at depth y"""
    t = np.zeros(len(z))
    for _ in range(18): t = np.minimum(t - f(np.stack([s * t, np.full(len(z), y), z], 1).astype(np.float32)) * .9, .4)
    return t

def satin(st, allf, i, z, tint, side, seed, tails=(.62, .50)):
    """offering: a satin sash tied round the waist of a statue, bow and two tails in front"""
    q = POSE[i]; Rp = rz(q['pyaw']); X, Fw = Rp[:, 0], -Rp[:, 1]; m = 'cloth'; H_ = st.k == 'H'; g = RNG(seed); n = 72 if st.lod == 0 else 20; o = []
    if st.lod == 2: return Part()
    A = [ringround(allf, (0, .005, z + dz), Rp @ np.array([.10 * side, .04, 1.]), .34, off, n) for dz, off in ((.055, .012), (.030, .030), (.0, .024), (-.030, .032), (-.060, .012))]; b = boxuv(grid(np.stack(A, 1), m)); o.append(b if (normals(b) * (b.v * [1, 1, 0])).sum() > 0 else b.flip()); k0 = stick(allf, np.array([X * side * .07 + Fw * .20 + np.array([0, 0, z])]), .045)[0]
    o.append(boxuv(lathe([(0, -.034), (.030, -.026), (.042, 0), (.030, .026), (0, .034)], 12, m)).rot('x', 90).mv(*k0))
    for s in (-1, 1):                                                          # loops of the bow
        t = np.linspace(0, 2 * np.pi, 25); L = np.c_[np.sin(t / 2) ** 1.0 * .135 * s, 0 * t, .045 * np.sin(t) - .035 * np.sin(t / 2)]; w = .030 + .030 * np.sin(t / 2); P = np.stack([L + np.array([0, 0, 0]) + np.c_[0 * t, w * a - .012, 0 * t] for a in (-1, -.35, .35, 1)], 1); o.append(slab(P @ Rp.T + k0, .004, m))
    for s, L in zip((-1, 1), tails):
        nv = 26 if st.lod == 0 else 8; v = np.linspace(0, 1, nv); u = np.linspace(-1, 1, 9 if st.lod == 0 else 5); uu, vv = np.meshgrid(u, v, indexing='ij'); w = .020 + .052 * np.sin(np.clip(vv * 2.2, 0, 1) * np.pi / 2); x = s * (.02 + .085 * vv + .015 * np.sin(vv * 6 + s)) + uu * w; zz = -vv * L + .025 * uu * s * vv; y = -.012 - .040 * vv ** .7 + .016 * np.sin(uu * 5 + s + vv * 3) * np.clip(vv * 3, 0, 1); P = (np.stack([x, y, zz], -1).reshape(-1, 3) @ Rp.T + k0); d = allf(P.astype(np.float32)); P = P + Fw * np.maximum(0, .050 - d)[:, None]; P = P + Fw * np.maximum(0, .046 - allf(P.astype(np.float32)))[:, None]; h_ = P @ Fw; h_ = h_.reshape(len(u), nv); h_ = np.maximum.accumulate(h_, 1); h_ = np.maximum(h_, h_.mean(0)[None] - .006) + .012 * np.sin(uu * 4.2 + s * 1.3 + vv * 2.) * np.clip(vv * 4, 0, 1); P = P + Fw * (h_.reshape(-1) - P @ Fw)[:, None]; q_ = slab(P.reshape(len(u), nv, 3), .004, m)
        o.append(q_)
    p = join(o); return p.tint(np.array(tint) * (1 + .16 * vnoise(p.v * 9, 1, seed, 2))[:, None] * (1 if not H_ else np.clip(.75 + .5 * vnoise(p.v * 5, 1, seed + 2, 2), .4, 1.1)[:, None]))
def hexplate(st, key, w=.82, h=.27):
    """name plate: long hexagon of white marble with gilded letters, facing -y"""
    m = 'kingmarble'; a = h * .45; o = [prism([(-w / 2, 0), (-w / 2 + a, -h / 2), (w / 2 - a, -h / 2), (w / 2, 0), (w / 2 - a, h / 2), (-w / 2 + a, h / 2)], .04, .008, m).tint((1.05, 1.05, 1.03))]
    if st.lod < 2: o.append(word(st, key, .105, 'gilt', st.pick((1.1, .95, .60), (.6, .6, .5), (1, 1, 1))).mv(0, -.021, -.055))
    return join(o)
def pedestal(st, zt):
    """white marble block with leaning sides, top at zt: slabs with open joints, panel with gold writing"""
    m = 'kingmarble'; H_ = st.k == 'H'; o = []; W0, D0, W1, D1 = 1.83, 1.28, 1.62, 1.08; z0, z1 = .30, zt - .17; T = lambda: np.array(st.pick((.90, .90, .90), (.80, .82, .78), (1, 1, 1))) * st.tints(1, .07, .015)[0]
    o += [box(2 * W0 + .36, 2 * D0 + .36, .15, .012, m, True).tint(T() * .82), box(2 * W0 + .16, 2 * D0 + .16, .16, .012, m, True).tint(T() * .9).mv(0, 0, .145), box(2 * W1 + .22, 2 * D1 + .22, .13, .014, m, True).tint(T()).mv(0, 0, z1 + .045), box(2 * W1 + .06, 2 * D1 + .06, .055, .01, m, True).tint(T() * .85).mv(0, 0, z1 - .005)]
    o.append(loft([(W0 - .03, z0), (W1 - .03, z1)], 'square', b=0, m='concrete').tint((.5, .48, .45)) if False else Part(np.array([(sx * (w - .035), sy * (d - .035), z) for z, w, d in ((z0, W0, D0), (z1, W1, D1)) for sx, sy in ((-1, -1), (1, -1), (1, 1), (-1, 1))], float), [[0, 1, 5, 4], [1, 2, 6, 5], [2, 3, 7, 6], [3, 0, 4, 7]], None, mid('concrete')).tint((.5, .48, .45)))
    g = RNG(5)
    for fc, (n_, wa, wb, off0, off1) in enumerate(((4, W0, W1, D0, D1), (3, D0, D1, W0, W1), (4, W0, W1, D0, D1), (3, D0, D1, W0, W1))):
        for r in range(3):
            for k in range(n_):
                e = .004; za, zb = z0 + (z1 - z0) * r / 3 + e, z0 + (z1 - z0) * (r + 1) / 3 - e; f = lambda z, u: ((wa + (wb - wa) * (z - z0) / (z1 - z0)) * u, -(off0 + (off1 - off0) * (z - z0) / (z1 - z0)), z); u0, u1 = -1 + 2 * k / n_, -1 + 2 * (k + 1) / n_; c = [f(za, u0), f(za, u1), f(zb, u1), f(zb, u0)]; c = np.array(c); c[[0, 3], 0] += e; c[[1, 2], 0] -= e
                if H_ and g.random() < .05: continue
                q = np.concatenate([c, c + [0, .035, 0]]); p = boxuv(Part(q, [[0, 1, 2, 3], [1, 5, 6, 2], [4, 0, 3, 7], [3, 2, 6, 7], [4, 5, 1, 0]], None, mid(m))).uvm(1, o=tuple(g.random(2) * 2)); o.append(p.tint(T()).rot('z', 90 * fc))
    an = math.degrees(math.atan2(D0 - D1, z1 - z0)); fy = lambda z: -(D0 + (D1 - D0) * (z - z0) / (z1 - z0)); mz = z0 + (z1 - z0) * .40; P = [box(2.62, .035, 1.20, .008, m, True).tint(np.array((1.10, 1.10, 1.08)) * st.pick(1, .85, 1)).mv(0, 0, -.60)]
    if st.lod == 0:
        gd = st.pick((1.05, .90, .55), (.55, .54, .44), (1, 1, 1)); P.append(word(st, 'kings', .062, 'gilt', gd).mv(0, -.019, .44)); g = RNG(9)
        for r in range(11):
            x = -1.14 + (.10 if r == 0 else 0); xe = 1.14 if r < 10 else .3
            while x < xe: w = min(g.uniform(.10, .34), xe - x); P.append(box(w, .003, .026, 0, 'gilt').tint(gd).mv(x + w / 2, -.018, .33 - r * .078)); P.append(box(w * .3, .003, .010, 0, 'gilt').tint(gd).mv(x + w * (.2 + .5 * g.random()), -.018, .368 - r * .078)); x += w + .035
    o.append(join(P).rot('x', -an).mv(0, fy(mz) - .012, mz)); nz_ = z1 - .20; o += [hexplate(st, k).rot('x', -an).mv(x, fy(nz_) - .012, nz_) for k, x in (('ngam', -1.06), ('mangrai', 0), ('ruang', 1.06))]; return join(o)
def lowpyramid(st, w, h0, h1, m='greygranite'):
    """low stone pyramid on a block, 4 slabs a side"""
    o = [box(w, w, h0, .012, m, True)]; t = np.linspace(0, 1, 4); a = w / 2
    for k in range(4):
        for i in range(3): r0, r1 = a * (1 - t[i]), a * (1 - t[i + 1]); z0, z1 = h0 + (h1 - h0) * t[i] + .004, h0 + (h1 - h0) * t[i + 1]; o.append(boxuv(Part(np.array([(-r0, -r0, z0), (r0, -r0, z0), (r1, -r1, z1), (-r1, -r1, z1)], float), [[0, 1, 2, 3]] if r1 > .01 else [[0, 1, 2, -1]], None, mid(m))).tint(np.full(3, 1. - .08 * ((i + k) % 2))).rot('z', 90 * k))
    return join(o)
@asset('ThreeKingsMonument', 'Old City', 'อนุสาวรีย์สามกษัตริย์', nbox=24)
def threekings(st):
    H_ = st.k == 'H'; g = 'greygranite'; o = []; W, Dp = 10.6, 8.2; dk = np.array(st.pick((.62, .60, .60), (.60, .64, .60), (1, 1, 1)))
    for i in range(3):                                                         # platform: three steps of polished grey granite, laid in slabs
        w, d, z = W - .7 * i, Dp - .7 * i, .16 * i; nx, ny = (8, 6) if st.lod == 0 else (2, 2)
        if i < 2: o.append(box(w, d, .16, .012 * st.bev, g, True).tint(dk * (1 - .05 * i)).mv(0, .35 * i * 0, z))
        else:
            for a in range(nx):
                for b in range(ny): q = box(w / nx - .005, d / ny - .005, .16, .006, g, True).tint(dk * (.92 + .16 * RNG(a * 9 + b).random())); o.append((q.rot('x', RNG(a + 70 * b).normal() * .5) if H_ else q).mv(-w / 2 + (a + .5) * w / nx, -d / 2 + (b + .5) * d / ny, z))
    zp = .48; zt = zp + 1.98; o.append(pedestal(st, 1.98).mv(0, .75, zp)); o += [lowpyramid(st, 2.1, .42, 1.42, g).tint(dk * .95).mv(s * (W / 2 - 1.05 + .55), -Dp / 2 + 1.25, 0) for s in (-1, 1)]
    a = np.linspace(0, 2 * np.pi, st.n(56, 18) + 1); r = [(1.02, 0), (1.0, .05), (.90, .085), (.6, .105), (.0, .11)]; mo = np.stack([np.c_[np.cos(a) * 1.42 * q * (1 + .03 * np.sin(5 * a)), np.sin(a) * .86 * q * (1 + .03 * np.sin(4 * a + 1)), np.full(len(a), z) + .010 * np.sin(a * 7 + q * 9) * (q < .95)] for q, z in r], 1); mo = boxuv(grid(mo, 'oldbronze')); o.append(orientto(mo, (0, 0, 1)).tint((.8, .78, .75)).mv(0, .72, zt))
    ks = [king(st, i) for i in range(3)]; sc = (1.045, 1.02, 1.045); pos = ((-.86, -.02), (.0, .60), (.88, .0)); col = st.pick(((1.55, .95, .12), (1.45, .52, .22), (.55, 1.0, 1.25)), ((.62, .50, .22), (.50, .30, .20), (.32, .42, .42)), ((1, 1, 1),) * 3)
    for i, ((p, F), k, (x, y)) in enumerate(zip(ks, sc, pos)):
        if not (H_ and i == 1): p = p + satin(st, F, i, 1.475, col[i], (1, 0, -1)[i], 40 + i, ((.60, .46), (.55, .66), (.52, .62))[i] if not H_ else (.7, .3))
        o.append(p.sc(k).mv(x, y + .72, zt + .09))
    # offerings in front: dark stone table, urn with incense, flowers
    o += [box(3.5, .55, .09, .012, g, True).tint(dk * .55).mv(0, -1.45, zp + .42)] + [box(.18, .45, .42, .012, g, True).tint(dk * .5).mv(x, -1.45, zp) for x in (-1.35, -.45, .45, 1.35)]
    o.append(boxuv(lathe([(.20, 0), (.24, .03), (.24, .08), (.13, .14), (.11, .22), (.20, .32), (.31, .42), (.34, .52), (.36, .56), (.33, .57), (.29, .50), (0, .48)], st.n(28, 10), g)).tint(dk * 1.35).mv(0, -2.15, zp)); gr = RNG(3)
    if st.lod < 2: o += [tube([(x, y, 0), (x * 1.15, y * 1.15, .20 + .08 * gr.random())], .0035, 4, 'bamboo').tint((1.0, .45, .35) if k % 2 else (.8, .7, .5)).mv(0, -2.15, zp + .47) for k, (x, y) in enumerate(gr.normal(size=(26, 2)) * .09)]; o += [flowers(st, .17, 60 + k).mv(x, -1.45, zp + .51) for k, x in enumerate((-1.45, -.95, .95, 1.45) if not H_ else (-1.2, .9))]
    if H_: o += [tube([(-1.6, -1.45, zp + .51), (-1.6, -1.45, zp + .60)], .02, 8, 'limewash'), lathe([(.016, 0), (.018, .02), (.010, .05), (.0, .075)], 8, 'glow').mv(-1.6, -1.45, zp + .60)]
    if H_ and st.lod == 0: o += growth(st, 0, 0, [('GrassTuft_A', x, y, z, x * 50, .5) for x, y, z in ((-3.2, -3.4, .32), (2.4, -3.75, .16), (4.1, 2.8, .48), (-1.9, -.75, .48), (1.7, 2.3, .48), (-4.0, 1.9, .48))] + [('LeafLitter', -2.6, -2.6, .49, 0, .8), ('LeafLitter', 2.9, .6, .49, 70, .8), ('IvyWall', 1.2, .75 - 1.32, zp, 0, .8)])
    return join(o)
# ------------------------------------------------------------------ Three Kings Hall (Chiang Mai City Arts and Cultural Centre, the provincial hall of 1924)
# Read from Commons "Three Kings Monument - panoramio", "Chiang Mai City Art and Cultural Center - 0001 / 0010", "City Art and Cultural Center":
#  - 38 m long, two storeys, eaves at 9.2 m; one quiet hipped roof of orange-red tiles, ridge some 3.7 m above the eaves, dark purple-brown gutter all round
#  - middle block 9.1 m wide stands 1.2 m forward and carries a big gable: broad purple-brown bargeboards with a hem of tiles on top, white field
#    with a thin raised triangle and two level lines, a narrow tiled skirt at its foot, a crest of scrolled iron at the tip
#  - porch 2.6 m deep in front of it: four square white piers, three dark openings with cream roller blinds, above it a balcony with turned white balusters
#  - upper windows: small dark red-brown casements with a cross bar, cream panelled shutters standing half open, a stepped hood moulding over each, sill on two small blocks
#  - ground floor: the same shutters closed, no mouldings; flat pilaster strips between the pairs of windows, a string course between the storeys, a cornice line under the eaves
#  - walls warm white #f1ece0, shutters #ded2b2, windows #4d2a22, roof #a8633a, gutters #4b2f33
#  - white fence 6 m in front: posts 3.6 m apart and high, with a bud on a stepped cap and a small shield, panels of thin round-headed bars hanging in a curve; clipped cones behind
#  (the emblem in the gable and the flag on the roof are left out on purpose)
WAL = dict(N=(1.02, .995, .94), H=(.66, .67, .61), S=(1, .95, .88)); SHU = dict(N=(.96, .87, .60), H=(.60, .57, .44), S=(1, .8, .6)); BRN = dict(N=(.34, .20, .165), H=(.20, .15, .12), S=(.4, .2, .3)); GUT = dict(N=(.30, .195, .20), H=(.16, .13, .13), S=(.4, .2, .3)); ROT = dict(N=(1.08, .98, .84), H=(.80, .84, .74), S=(1, 1, 1))
def tplane(st, A, B, C, Dd, seed=0, tint=(1, 1, 1), under=True):
    """tiled plane: eaves from A to B, upper edge from Dd to C"""
    from . import a_city as Y
    A, B, C, Dd = (np.asarray(q, float) for q in (A, B, C, Dd)); n0 = np.cross(B - A, (C + Dd) / 2 - (A + B) / 2); n0 /= np.linalg.norm(n0); n0 *= np.sign(n0[2]); S = np.linalg.norm((C + Dd) / 2 - (A + B) / 2); k = max(1, round(S / (.204 * (1, 4, 12)[st.lod]))); t = np.linspace(0, 1, k + 1)[:, None]; L, R = Dd + (A - Dd) * t, C + (B - C) * t; s = t[:, 0] * S
    p = Y.strips(st, L[:-1], R[:-1], L[1:], R[1:], np.repeat(n0[None], k, 0), s[:-1], s[1:], seed, 'rooftile', tint)
    if under: q = Y.quads([[Dd - n0 * .07, C - n0 * .07, B - n0 * .07, A - n0 * .07]], 'teakdark', None, (.55, .45, .42)); p = p + (q if normals(q)[0, 2] < 0 else q.flip())
    return p
def leafs(st, L, seed=0, tint=(1, 1, 1)):
    """plain panelled wooden shutter leaves. L: (x of the hinge, +1 opens to the right | -1 to the left, z0, z1, width, angle: 0 closed .. 180 flat on the wall)"""
    from . import a_city as Y
    g = RNG(seed + 3); C, Z, Rr, T_ = [], [], [], []
    for x, s, z0, z1, w, a in L:
        h = z1 - z0; f = .065; k = np.array(tint) * (1 + .10 * (g.random() - .5)); parts = [(f / 2, h / 2, f, h, .036), (w - f / 2, h / 2, f, h, .036), (w / 2, f / 2, w - 2 * f, f, .036), (w / 2, h - f / 2, w - 2 * f, f, .036), (w / 2, h * .36, w - 2 * f, f, .036), (w / 2, h * .68, w - 2 * f, f, .036)] if st.lod < 2 else []; parts += [(w / 2, h / 2, w - 2 * f, h - 2 * f, .016)] if st.lod < 2 else [(w / 2, h / 2, w, h, .03)]; Q = rotm('z', -a * s) @ rotm('y', (g.normal() * 2.5 if st.k == 'H' and a > 5 else 0))
        for u, v, a_, b_, d in parts: C.append(Q @ np.array([u * s, -.022, v]) + [x, -.006 + (.056 if a < 1 else 0), z0]); Z.append((a_, d, b_)); Rr.append(Q); T_.append(k * (.94 if d < .02 else 1))
    return Y.boxes(C, Z, .005, 'paint', T_, np.array(Rr), grain=2) if C else Part()
def rotm(ax, d):
    a = math.radians(d); c, s = math.cos(a), math.sin(a); return np.array({'z': [[c, -s, 0], [s, c, 0], [0, 0, 1]], 'y': [[c, 0, s], [0, 1, 0], [-s, 0, c]], 'x': [[1, 0, 0], [0, c, -s], [0, s, c]]}[ax], float)
def hood(st, H, tint):
    """stepped label moulding over openings"""
    from . import a_city as Y
    H = np.asarray(H, float).reshape(-1, 4); o = []
    for dz, dh, ov, d in ((.16, .05, .20, .06), (.21, .06, .24, .10), (.27, .055, .29, .15)) if st.lod < 2 else ((.16, .16, .25, .12),): o.append(Y.bars(np.c_[H[:, 0] - ov, H[:, 3] + dz, H[:, 2] + ov, H[:, 3] + dz + dh], -d, d + .02, .006, 'cityrender', tint))
    return join(o)
def fencepanel(st, w, seed=0, broken=False):
    """white panel between two posts: base, thin round-headed bars, a rail that hangs in a curve, a small crest in the middle; x -w/2..w/2, centred in y"""
    from . import a_city as Y
    m, t = 'cityrender', WAL[st.k]; n = max(4, round(w / (.135 if st.lod < 2 else .5))); X = (np.arange(n) + .5) / n * w - w / 2; g = RNG(seed); top = lambda x: 1.22 + .36 * (np.abs(x) / (w / 2)) ** 1.8; o = [Y.bars([(-w / 2, 0, w / 2, .42)], -.10, .20, .012, m, t), Y.bars([(-w / 2, .42, w / 2, .50)], -.13, .26, .012, m, t), Y.bars([(-w / 2, .62, w / 2, .69)], -.05, .10, .008, m, t)]; ok = g.random(n) > (.30 if broken else 0.)
    if st.lod == 2: o.append(Y.bars([(x - .05, .5, x + .05, top(x)) for x in X], -.03, .06, 0, m, t))
    else:
        o.append(Y.bars(np.array([(x - .021, .50, x + .021, top(x) - .16) for x in X])[ok], -.026, .052, .004, m, t)); c = np.linspace(0, np.pi, 9 if st.lod == 0 else 5); r = w / n / 2
        o += [tube(np.c_[x + np.cos(c) * r, 0 * c, top(x) - .17 + np.sin(c) * r * 1.05], .021, 6 if st.lod == 0 else 4, m).tint(t) for i, x in enumerate(X) if ok[i]]
    q = np.linspace(-w / 2, w / 2, 17 if st.lod < 2 else 5)
    for dz, wd, th in ((-.05, .075, .07), (.02, .10, .075), (.085, .065, .05)): o.append(sweep(np.c_[q, 0 * q, top(q) + dz], rect(wd * 2, th, .012), m, up=(0, 0, 1)).tint(t))
    if st.lod < 2: o += [K.leaf(.17 - .045 * abs(i), .10, .05, m, 0, .6, 5).rot('y', i * 38).mv(i * .10, 0, top(0) + .11 + .01 * abs(i)).tint(t) for i in (-2, -1, 0, 1, 2)]
    return join(o)
def fencepost(st, h=2.30):
    """square white post with sunk shield, stepped cap and a bud"""
    from . import a_city as Y
    m, t = 'cityrender', WAL[st.k]; o = [Y.boxes([[0, 0, .25], [0, 0, .54], [0, 0, .54 + (h - .54) / 2], [0, 0, h * .60], [0, 0, h - .02], [0, 0, h + .07], [0, 0, h + .16]], [[.60, .60, .50], [.54, .54, .08], [.44, .44, h - .54], [.50, .50, .06], [.52, .52, .09], [.62, .62, .09], [.50, .50, .10]], .012, m, t)]
    o.append(lathe([(.19, 0), (.20, .05), (.11, .10), (.10, .14), (.17, .22), (.205, .33), (.18, .44), (.10, .55), (.035, .62), (0, .65)], st.n(20, 8), m).tint(t).mv(0, 0, h + .20))
    if st.lod < 2:
        for i in range(4): o += [prism([(-.13, .50), (.13, .50), (.15, .30), (.10, .10), (0, 0), (-.10, .10), (-.15, .30)], .035, .008, m).tint(t).mv(0, -.232, h * .66).rot('z', 90 * i), prism([(-.07, .30), (.07, .30), (.08, .18), (0, .04), (-.08, .18)], .02, .006, m).tint(np.array(t) * .92).mv(0, -.256, h * .66 + .10).rot('z', 90 * i)] + ([Y.bars([(-.15, -.06 - .09 * k, .15, -.02 - .09 * k)], -.236, .02, .004, m, t).mv(0, 0, h * .57).rot('z', 90 * i) for k in range(3)])
    return join(o)
def clipcone(st, r, h, seed=0, box_=False):
    """clipped shrub: cone or rounded cushion made of small leaves over a dark core"""
    g = RNG(seed); n = int(st.pick(900, 520, 200) * (r * h * 1.2 if not box_ else r * h * 2.2) / (1, 3, 10)[st.lod]); a = g.random(n) * 2 * np.pi; u = 1 - np.sqrt(1 - g.random(n) * .985); R_ = (lambda u: r * (1 - u) ** .85 * (1 - .18 * (1 - u) ** 12)) if not box_ else (lambda u: r * np.sqrt(np.clip(1 - u ** 3.2, 0, 1))); rr = R_(u) * (1 + .06 * vnoise(np.c_[np.cos(a) * 2, np.sin(a) * 2, u * 4], 1, seed)); P = np.c_[np.cos(a) * rr, np.sin(a) * rr, .06 + u * h]; L = .085 * (1, 1.6, 2.8)[st.lod]; N = nz(np.c_[np.cos(a), np.sin(a), np.full(n, .55)] + g.normal(size=(n, 3)) * .55); T_ = nz(np.cross(N, g.normal(size=(n, 3)))); B_ = np.cross(N, T_); Q = np.stack([P - T_ * L * .5, P - B_ * L * .28 + N * L * .1, P + T_ * L * .5, P + B_ * L * .28 + N * L * .1], 1); k = (.62 + .5 * g.random(n) + .25 * u)[:, None] * np.array(st.pick((.62, .82, .40), (.50, .52, .36), (1, 1, 1))); lf = Part(Q.reshape(-1, 3), np.arange(n * 4).reshape(-1, 4), None, mid('mossbed'), np.repeat(k * st.pick(1.15, .72, .8), 4, 0)); lf = orientto(boxuv(lf), (0, 0, 1)) if False else boxuv(lf); z = np.linspace(0, 1, 8); core = lathe([(0, .02)] + [(max(R_(np.array(q)) * .90, .0), .04 + q * h * .97) for q in z], st.n(14, 7), 'cloth').tint(st.pick((.10, .14, .06), (.06, .07, .045), (.3, .4, .3))); return core + lf
@asset('ThreeKingsHall', 'City', 'หอศิลปวัฒนธรรมเมืองเชียงใหม่', nbox=24)
def kingshall(st):
    from . import a_city as Y
    k = st.k; H_ = k == 'H'; m = 'cityrender'; wt, sh, br, gu, rt = np.array(WAL[k]), np.array(SHU[k]), np.array(BRN[k]), np.array(GUT[k]), np.array(ROT[k]); o = []; g = RNG(33); W2, D2, CW, PJ, PD, E = 19., 5.3, 4.55, 1.2, 2.6, 9.15; z0, F1 = .45, 4.95; zs = (5.95, 7.95); yM, yC, yP = -D2, -D2 - PJ, -D2 - PJ - PD
    up = [1.4, 3.9, 6.3, 8.9, 11.35, 12.45]; pil = [2.65, 7.6, 14.2]; L = W2 - CW
    o += [Y.boxes([[0, 0, z0 / 2], [0, (yC + yM) / 2, z0 / 2 - .001]], [[2 * W2 + .24, 2 * D2 + .24, z0], [2 * CW + .24, PJ + .3, z0]], .015, 'citycrete', wt * .72)]
    def front(L, X, P, seed, flip=False, mould=True, ground=True):
        """wall piece from x=0 to L with windows at X (centre) and pilaster strips at P"""
        x = np.array([L - q for q in X] if flip else X); p = np.array([L - q for q in P] if flip else P); hu = np.array([(q - .45, zs[0], q + .45, zs[1]) for q in x]); hg = np.array([(q - .47, 1.15, q + .47, 3.80) for q in x]) if ground else np.zeros((0, 4)); h = np.concatenate([hu, hg]); r = RNG(seed); q = [Y.wall(st, L, E - z0, h, m, .22, wt, z0=z0, seed=seed)]
        shut = r.random(len(x)) < st.pick(.22, .30, 0); op = [i for i in range(len(x)) if not shut[i]]; q.append(Y.wins(st, hu, .10, 2, (.62,), .07, .06, 'paint', br * np.array((1.25, 1.0, .95)), seed=seed, lit=[op[0]] if (H_ and seed == 3) else [], broken=st.pick(0, .25, 0), kind='office')); lv = []
        for i, (a, b, c, d) in enumerate(hu):
            for s, xh in ((1, a), (-1, c)): lv.append((xh, s, b + .02, d - .02, .445, (0 if shut[i] else r.uniform(118, 142)) if not H_ else (0 if shut[i] else r.uniform(60, 165)))) if not (H_ and r.random() < .14) else None
        for a, b, c, d in hg:
            ang = 0 if r.random() > .12 else r.uniform(100, 130)
            for s, xh in ((1, a), (-1, c)): lv.append((xh, s, b + .02, d - .02, .465, ang)) if not (H_ and r.random() < .10) else None
        fr_ = np.concatenate([hu, hg]) if len(hg) else hu; q.append(Y.bars(np.concatenate([np.c_[fr_[:, 0], fr_[:, 1], fr_[:, 0] + .038, fr_[:, 3]], np.c_[fr_[:, 2] - .038, fr_[:, 1], fr_[:, 2], fr_[:, 3]], np.c_[fr_[:, 0], fr_[:, 3] - .042, fr_[:, 2], fr_[:, 3]], np.c_[fr_[:, 0], fr_[:, 1], fr_[:, 2], fr_[:, 1] + .03]]), -.010, .085, 0, 'paint', br * .75))
        q.append(leafs(st, lv, seed, sh)); q.append(Y.quads(Y.rq(hg, .20), 'plaster', None, (.10, .085, .08))) if len(hg) else None
        q.append(Y.bars(np.c_[hu[:, 0] - .10, hu[:, 1] - .09, hu[:, 2] + .10, hu[:, 1]], -.10, .14, .008, m, wt)); q.append(Y.bars(np.r_[np.c_[hu[:, 0] - .06, hu[:, 1] - .24, hu[:, 0] + .08, hu[:, 1] - .09], np.c_[hu[:, 2] - .08, hu[:, 1] - .24, hu[:, 2] + .06, hu[:, 1] - .09]], -.075, .09, .008, m, wt)) if st.lod < 2 else None
        if mould: q.append(hood(st, hu, wt))
        if len(p): q.append(Y.bars(np.c_[p - .14, np.full(len(p), z0), p + .14, np.full(len(p), E - .55)], -.055, .07, .008, m, wt))
        q += [Y.bars([(0, za, L, zb)], -d_, d_ + .01, .008, m, wt) for za, zb, d_ in ((4.80, 4.90, .10), (4.90, 4.96, .15), (4.70, 4.75, .04), (E - .60, E - .52, .06), (E - .30, E - .12, .10), (z0, z0 + .55, .06))]; return join(q)
    o.append(Y.edge(front(L, up, pil, 1, True), (-W2, yM), (-CW, yM))); o.append(Y.edge(front(L, up, pil, 2), (CW, yM), (W2, yM)))
    for s, pr in ((1, ((W2, yM), (W2, D2))), (-1, ((-W2, D2), (-W2, yM)))): o.append(Y.edge(front(2 * D2, [2.2, 5.3, 8.4], [.18, 3.75, 6.85, 10.42], 5 + s), *pr))
    bx = [1.6 + i * 3.18 for i in range(12)]; o.append(Y.edge(front(2 * W2, bx, [.18] + [bx[i] + 1.59 for i in range(1, 11, 2)] + [2 * W2 - .18], 3), (W2, D2), (-W2, D2)))
    # middle block: three doors to the balcony above, three to the porch below
    X3 = ((-2.95, .55), (0, .79), (2.95, .55)); hc = np.array([(CW + x - w, F1 + .02, CW + x + w, 8.10) for x, w in X3]); hd = np.array([(CW + x - .95, z0, CW + x + .95, 3.55) for x in (-2.95, 0, 2.95)]); q = [Y.wall(st, 2 * CW, E - z0, np.concatenate([hc, hd]), m, .24, wt, z0=z0, seed=7)]
    q.append(leafs(st, [(xh, s, b, d - .55, (c - a) / 2 - .004, 0) for a, b, c, d in hc for s, xh in ((1, a), (-1, c))], 8, sh).mv(0, .05, 0)); q.append(Y.quads(Y.rq(hc, .16), 'plaster', None, (.08, .06, .06)))
    for a, b, c, d in hc:                                                      # pierced fanlight of red-brown wood
        q.append(Y.bars([(a, d - .55, c, d - .50), (a, d - .06, c, d), (a, d - .5, a + .05, d - .06), (c - .05, d - .5, c, d - .06)], .03, .06, .004, 'paint', br * 1.15)); n = max(3, round((c - a) / .11))
        if st.lod < 2: xs = a + .05 + (np.arange(n) + .5) * (c - a - .1) / n; q.append(Y.boxes(np.concatenate([np.c_[xs, np.full(n, .06), np.full(n, zz)] for zz in (d - .39, d - .28, d - .17)]), [[.052, .02, .052]], 0, 'paint', br * 1.15, np.repeat(rotm('y', 45)[None], 3 * n, 0))); q.append(Y.bars([(a + .05, zz - .008, c - .05, zz + .008) for zz in (d - .39, d - .28, d - .17)], .055, .02, 0, 'paint', br * 1.05))
        else: q.append(Y.quads(Y.rq([(a, d - .5, c, d - .06)], .06), 'paint', None, br))
    q.append(hood(st, hc, wt)); q.append(Y.bars([(a - .10, z0, a, d + .10) for a, b, c, d in hd] + [(c, z0, c + .10, d + .10) for a, b, c, d in hd] + [(a, d, c, d + .10) for a, b, c, d in hd], -.05, .10, .008, 'paint', br * 1.1)); q.append(Y.quads(Y.rq(hd, .23), 'plaster', None, (.07, .06, .055))); q.append(leafs(st, [(xh, s, z0 + .03, d - .02, .94, (0 if i != 1 else 100)) for i, (a, b, c, d) in enumerate(hd) for s, xh in ((1, a), (-1, c))], 9, br * 1.5).mv(0, .06, 0))
    q += [Y.bars([(0, za, 2 * CW, zb)], -d_, d_ + .01, .008, m, wt) for za, zb, d_ in ((E - .60, E - .52, .06), (E - .30, E - .12, .10))]; o.append(Y.edge(join(q), (-CW, yC), (CW, yC)))
    for a, b in (((-CW, yM), (-CW, yC)), ((CW, yC), (CW, yM))): o.append(Y.edge(Y.wall(st, PJ, E - z0, (), m, .2, wt, z0=z0) + join([Y.bars([(0, za, PJ, zb)], -d_, d_ + .01, .008, m, wt) for za, zb, d_ in ((4.80, 4.96, .10), (E - .60, E - .52, .06), (E - .30, E - .12, .10))]), a, b))
    # porch: floor, steps, four piers a side, beam, balcony
    PW = 4.75; o.append(Y.boxes([[0, (yC + yP) / 2 - .15, z0 / 2 + .02]], [[2 * PW + .3, PD + .5, z0 + .03]], .015, 'greygranite', np.array((1.3, 1.3, 1.28)) * (.6 if H_ else 1))); o.append(Y.boxes([[0, yP - .4 - .30 * (2 - i) + .1, .15 * i + .075] for i in range(3)], [[2 * PW - .4, .62 + .0 * i, .15] for i in range(3)], .012, 'greygranite', np.array((1.3, 1.3, 1.28)) * (.6 if H_ else 1)))
    px = (-PW + .32, -1.58, 1.58, PW - .32); pc = np.array([(x, yP + .32, 0) for x in px] + [(x, yC - .16, 0) for x in px]); hP = 4.35; o.append(Y.boxes(pc + [0, 0, (z0 + hP) / 2], [[.62, .62 if i < 4 else .32, hP - z0] for i in range(8)], .015, m, wt)); o.append(Y.boxes(pc + [0, 0, z0 + .16], [[.72, .72 if i < 4 else .34, .32] for i in range(8)], .012, m, wt)); o.append(Y.boxes(pc + [0, 0, hP - .16], [[.70, .70 if i < 4 else .34, .10] for i in range(8)], .012, m, wt))
    o.append(Y.boxes([[0, yP + .32, hP + .15], [-PW + .32, (yP + yC) / 2 + .15, hP + .149], [PW - .32, (yP + yC) / 2 + .15, hP + .149]], [[2 * PW, .56, .34], [.56, PD - .3, .34], [.56, PD - .3, .34]], .01, m, wt)); ym = (yP + yC) / 2
    for za, zb, ov in ((4.62, 4.72, .06), (4.72, 4.80, .14), (4.80, 4.93, .24)): o.append(Y.boxes([[0, ym - ov / 2, (za + zb) / 2]], [[2 * (PW + ov), PD + ov, zb - za]], .012, m, wt))
    by = yP + .16; bz = 4.93; o += [Y.baluster(st, a, b, .95, m, wt, .235) for a, b in (((-PW + .16, by, bz), (PW - .16, by, bz)), ((-PW + .16, yC - .12, bz), (-PW + .16, by, bz)), ((PW - .16, by, bz), (PW - .16, yC - .12, bz)))]
    for i, (a, b) in enumerate(zip(px[:-1], px[1:])):                          # roller blinds of cream slats, with two dark battens
        x0, x1 = a + .33, b - .33; zb = (3.25, 3.15, 3.30)[i] if not H_ else (2.6, 3.6, 3.1)[i]; n = max(3, round((hP - .1 - zb) / ((.05, .15, .4)[st.lod]))); zz = zb + (np.arange(n) + .5) * (hP - .1 - zb) / n; o.append(Y.boxes(np.c_[np.full(n, (x0 + x1) / 2), np.full(n, yP + .12), zz], [[x1 - x0, .012, (hP - .1 - zb) / n * .86]], .0, 'paint', sh * np.array((1.0, .95, .84)) * (1 - .10 * (np.arange(n) % 2))[:, None])); o.append(Y.bars([(x0 + (x1 - x0) * t - .025, zb - .02, x0 + (x1 - x0) * t + .025, hP - .1) for t in (.30, .70)] + [(x0, zb - .05, x1, zb)], yP + .09, .02, .003, 'paint', br))
    # roofs
    rf = [Y.hip(st, W2 + 1.0, D2 + 1.0, E, E + 3.75, tint=rt, bow=.0, rl=W2 + 1.0 - (D2 + 1.0) * 1.05, seed=3, eave=.18, wood='teakdark', kick=0)]; Gw = CW + 1.15; yF = yC - .95; RH = E + 3.98; sl = 3.75 / (D2 + 1.0); y1 = -D2 - 1.0
    for s in (-1, 1): A_, B_ = (s * Gw, y1 + .02, E), (s * Gw, yF, E); rf.append(tplane(st, A_, B_, (0, yF, RH), (0, -.05, RH), 11 + s, rt, False) if s < 0 else tplane(st, B_, A_, (0, -.05, RH), (0, yF, RH), 11 + s, rt, False)); q = Y.quads([[(s * Gw, y1, E - .07), (s * Gw, yF + .02, E - .07), (0, yF + .02, RH - .07), (0, y1, RH - .07)]], 'teakdark', None, gu * 1.6); rf.append(q if normals(q)[0, 2] < 0 else q.flip())
    rf.append(Y.ridge(st, (0, yF, RH + .03), (0, -.1, RH + .03), .13, 'rooftile', rt)); a_ = math.degrees(math.atan2(RH - E, Gw))
    for s in (-1, 1):                                                          # bargeboards, three layers deep, and the hem of tiles over them
        for off_, dp, hh, dy in ((.0, .05, .34, -.02), (.05, .05, .20, -.07), (-.16, .10, .10, .03)): rf.append(Y.beams([(s * (Gw + .12), yF + dy, E - .12 - .17 + off_)], [(0, yF + dy, RH - .02 - .17 + off_)], dp, hh, .006, 'paint', gu * (1.15 if dy < -.05 else 1.), up=(0, 1, 0)))
        rf.append(Y.ridge(st, (s * (Gw + .10), yF - .02, E + .03), (0, yF - .02, RH + .06), .085, 'rooftile', rt)); rf.append(Y.bars([(-.05, E - .30, .05, E + .02)], yF - .06, y1 - yF + .1, .01, 'paint', gu).mv(s * (Gw + .02), 0, 0)); q = Y.quads([[(s * (CW - .05), y1 + 1., E - .16), (s * Gw, y1 + 1., E - .16), (s * Gw, yF, E - .16), (s * (CW - .05), yF, E - .16)]], 'teakdark', None, gu * 1.7); rf.append(q if normals(q)[0, 2] < 0 else q.flip())
    # gable field: white, stepped back under the roof, two level lines, thin raised triangle; tiled skirt at its foot
    zk = E + .62; hw = lambda z: Gw * (RH - .30 - z) / (RH - E); yG = yC - .02; o.append(prism([(-hw(zk), zk), (hw(zk), zk), (0, RH - .30)], .10, .0, m).tint(wt).mv(0, yG + .05, 0)); q = [(-hw(zk) + .95, zk + .30), (hw(zk) - .95, zk + .30), (0, RH - .30 - .62)]
    for (a, b), (c, d) in zip(q, q[1:] + q[:1]): o += [Y.beams([(a, yG - .025, b)], [(c, yG - .025, d)], .05, .05, .008, m, wt, up=(0, 1, 0))]
    o += [Y.bars([(-hw(zk) + .1, zk, hw(zk) - .1, zk + .08), (-hw(zk) + .32, zk + .13, hw(zk) - .32, zk + .17)], yG - .05, .06, .008, m, wt), Y.bars([(-CW, E - .12, CW, zk + .05)], yG + .04, .06, 0, m, wt * .8)]
    rf.append(tplane(st, (-Gw + .10, yF + .06, E - .02), (Gw - .10, yF + .06, E - .02), (hw(zk) + .22, yG - .01, zk + .02), (-hw(zk) - .22, yG - .01, zk + .02), 17, rt)); rf.append(Y.bars([(-Gw - .02, E - .22, Gw + .02, E - .03)], yF - .02, .09, .02, 'paint', gu))
    # crest of scrolled iron
    if st.lod < 2:
        t = np.linspace(0, 1, 26); sp = lambda r0, a0, tw: np.c_[r0 * (1 - .85 * t) * np.cos(a0 + tw * t), 0 * t, r0 * (1 - .85 * t) * np.sin(a0 + tw * t)]; cz = RH + .22
        for s in (-1, 1): o += [tube(sp(.17, 0, 9.) * [s, 1, 1] + [s * .22, yF + .02, cz + .10], .013, 5, 'paint').tint(gu), tube(sp(.12, -1.2, 8.) * [s, 1, 1] + [s * .16, yF + .02, cz + .42], .012, 5, 'paint').tint(gu), tube(sp(.10, 1.0, -8.) * [s, 1, 1] + [s * .52, yF + .02, cz - .10], .012, 5, 'paint').tint(gu), tube([(s * .62, yF + .02, RH - .30), (s * .36, yF + .02, RH + .12), (s * .05, yF + .02, RH + .28), (0, yF + .02, RH + 1.0)], .015, 5, 'paint').tint(gu)]
        o.append(tube([(0, yF + .02, RH), (0, yF + .02, RH + 1.35)], .022, 7, 'paint').tint(gu)); o.append(lathe([(0, 0), (.045, .04), (.05, .10), (.0, .22)], 10, 'paint').tint(gu).mv(0, yF + .02, RH + 1.33))
    o.append(Y.sag(st, join(rf), 8., .22, E, E + 4, -W2, 6) if H_ else join(rf)); o += [Y.pipe(st, x, 0, E - .15, .05, yM - .10, wt * .96) for x in (-CW - .35, CW + .35, -W2 + .55, W2 - .55)]
    # fence with clipped cones behind it
    yf = yC - 6.6; P = [s * (4.9 + 3.62 * i) for i in range(5) for s in (-1, 1)]; po = fencepost(st); o += [(po.rot('y', g.normal() * 1.6).rot('x', g.normal() * 1.6) if H_ else po).mv(x, yf, 0) for x in P]
    for i in range(4):
        for s in (-1, 1): p = fencepanel(st, 3.62 - .42, i + 9 * (s > 0), H_ and (i + s) % 3 == 0); o.append((p.rot('x', g.normal() * 1.5) if H_ else p).mv(s * (4.9 + 3.62 * (i + .5)), yf, 0))
    if not (H_ and False):
        for i in range(4):
            for s in (-1, 1):
                for j, dx in enumerate((-1.05, .15, 1.2)): r = RNG(i * 7 + j + 31 * (s > 0)); c = j != 1; o.append(clipcone(st, (.52 if c else .75) + .08 * r.random(), (1.75 if c else .85) + .25 * r.random() + (.35 * r.random() if H_ else 0), i * 7 + j + (s > 0) * 40, not c).mv(s * (4.9 + 3.62 * (i + .5)) + dx, yf + 1.1 + .25 * r.random(), 0))
    if H_ and st.lod < 2: o += [cyl(.008, .008, hP - 3.05, 5, 0, 'metal').mv(0, (yC + yP) / 2 - .5, 3.05), lathe([(0, -.24), (.09, -.20), (.13, -.10), (.11, .0), (.05, .04)], 14, 'glow', cap=False).mv(0, (yC + yP) / 2 - .5, 3.05), lathe([(.05, .03), (.15, .02), (.04, .09)], 14, 'metal', cap=False).tint((.3, .3, .28)).mv(0, (yC + yP) / 2 - .5, 3.05)]
    if H_: o += [Y.vines(st, 8, 7.4, 9, 3, size=.7).mv(-W2 + .3, yM - .10, 0), Y.vines(st, 5, 5.2, 6, 4, size=.62).mv(8.5, yM - .10, 0), Y.vines(st, 7, 2.4, 6, 5, True, size=.5).mv(-3.4, yP - .30, 2.7), Y.vines(st, 5, 1.8, 5, 6, size=.5).mv(12, yf - .18, 0)]; o += growth(st, 0, 0, [('GrassTuft_B', g.uniform(-19, 19), yf + g.uniform(-.6, 6), 0, g.random() * 360, .5 + .5 * g.random()) for _ in range(34)] + [('LeafLitter', x, y, .02, x * 40, 1.) for x, y in ((-7, yf + 3), (3, yP - 1.6), (11, yf + 2.6), (1, yf - .6))]) if st.lod == 0 else []
    return join(o).mv(0, 3.9, 0)
# ------------------------------------------------------------------ Wat Umong: brick tunnels in a mound
# Read from Commons "Chiang Mai - Wat Umong (Suan Phutthatham) (2026) - IMG 02, 05 .. 11", "Wat Umong (I)", "(II)", "Exterior of tunnels .. 1, 2", "Tunnels at Wat Umong .. 1, 3":
#  - front wall about 4.5 m high: the lower 2.5 m lean back some 13 degrees and are one bright green carpet of moss in which every course still shows as a dark line;
#    then ten bare courses, brown to black, the last ones stepping out; a sloping ledge full of fern and moss; on it a dark brick parapet, 0.9 m, flat on top
#  - three round-headed openings 1.9 to 2.2 m wide, 2.5 m high, cut straight into the leaning wall under a single ring of bricks on edge;
#    the middle one has an upright stucco frame with a flat mossy lintel and two pale relief slabs at the height of the arch
#  - mossy kerb strip of concrete before the wall, then a court of grey-beige square slabs; at the left a higher square block of brick stands behind the parapet
#  - tunnels: buff to grey-brown plaster on the walls up to about 1.4 m, a ragged band of bare brick, a round vault with the strokes of the float running across;
#    floor of waxed red-brown tiles, 20 cm; round white lamps low at the sides that graze the walls; small pointed candle niches at breast height
#  - where tunnels meet the wall end shows flat bricks, an arch of thick plaster blocks, side niches; at the end a pointed niche (left empty here, with flowers)
SPR, TR = 1.50, .95; TS = 2 * SPR + math.pi * TR                               # spring of the vault, half width; length of the section from foot to foot
def section(s):
    """tunnel section by arc length from the left foot: x, z and the inward normal"""
    s = np.asarray(s, float); a = np.clip((s - SPR) / TR, 0, np.pi); w1, w2 = s < SPR, s > TS - SPR; x = np.where(w1, -TR, np.where(w2, TR, -TR * np.cos(a))); z = np.where(w1, s, np.where(w2, TS - s, SPR + TR * np.sin(a))); nx = np.where(w1, 1., np.where(w2, -1., np.cos(a))); nz_ = np.where(w1 | w2, 0., -np.sin(a)); return x, z, nx, nz_
def wrap(p, y0=0.):
    """bends a flat brick sheet (x along the tunnel, z along the section, front -y) into the tunnel"""
    x, z, nx, n_ = section(p.v[:, 2]); d = -p.v[:, 1]; return p.cp(v=np.c_[x + nx * d, p.v[:, 0] + y0, z + n_ * d])
NIR = [(0, .20, .115), (.20, .28, .095), (.28, .36, .060), (.36, .43, .028)]   # candle niche: rows from the bottom
def tunnel(st, yr, seed=0, niches=(), lamps=(), cheap=0., dark=None, floor=True, cable=True, groin=False):
    """brick tunnel along y. yr(s) -> (y0, y1) for the section at arc length s; niches, lamps: (side, y). Beyond y = cheap (if set) the lining is one coarse sheet"""
    H_ = st.k == 'H'; g = RNG(seed + 400); o = []; L = st.lod; dark = dark or (lambda y: 1.); sq = lambda s, y, z0=0.: (z0 if s < 0 else TS - z0)
    EG = .016                                                                  # groin: here both linings end in the diagonal, with plaster on them and at the same depth EG, so that their edges meet
    def edge(s, y): s = np.asarray(s, float); return np.where((s > SPR - .06) & (s < TS - SPR + .06), -np.abs(section(s)[0]) - y, 9.) if groin else np.full(np.shape(s), 9.)
    def mask(s, y):                                                            # > 0: plaster still there
        h = np.minimum(s, TS - s); q = nz2(y, s, 1.5, seed + 1) + .45 * nz2(y, s, 5., seed + 2, 2); band = np.interp(h, [0, .25, 1.0, 1.30, 1.42, 1.80, 2.05, 2.5, 3.], [.25, .75, .55, .12, -.55, -.60, -.10, .50, .45]); m = band + q * st.pick(.95, 1.15, .6) - st.pick(0, .18, 0)
        for sd, yn in niches: zc = 1.02; r = np.maximum(np.abs(y - yn) / .20, np.abs(h - zc - .20) / .32); m = np.where((s < TS / 2) == (sd < 0), np.minimum(m, (r - 1) * 1.6), m)
        return np.maximum(m, 1.2 - 5. * edge(s, y)) if groin else m
    def soot(s, y): x, z, *_ = section(s); return .10 + .55 * sstep(1.9, 2.45, z) * (.6 + .8 * nz2(y, s, .9, seed + 5)) + .30 * np.clip(1 - z / .30, 0, 1) + .28 * np.clip(nz2(y, s, .7, seed + 6), 0, 1)
    y_lo = min(yr(s)[0] for s in (0, TS / 4, TS / 2)); y_hi = max(yr(s)[1] for s in (0, TS / 4, TS / 2)); yc = min(y_hi, cheap) if cheap else y_hi
    if L == 0:
        c = UMO.c; hs = []
        for sd, yn in niches:
            zc = round(1.02 / (TS / round(TS / c))) * (TS / round(TS / c))
            for a, b, w in NIR: hs.append((yn - w, zc + a, yn + w, zc + b) if sd < 0 else (yn - w, TS - zc - b, yn + w, TS - zc - a))
        def span(s): a, b = yr(s); b = min(b, yc); return [(a, b)] if b - a > .06 else []
        p = lay(st, TS, span, seed, UMO, None, hs, .10, soot=soft(lambda y, s: .85 * soot(s, y)), tone=oldtone(seed + 7), lost=lambda y, s: np.where(mask(s, y) > .30, 1., st.pick(.01, .05, 0)), tint=(.86, .80, .72)); p = wrap(p); o.append(p if not cheap else p.cp(c=p.c * np.array([dark(v) for v in p.v[:, 1]])[:, None]))
    sy, ss = ((.055, .055) if not cheap else (.075, .066), (.16, .17), (.6, .55))[L]
    for a, b, k in ((y_lo, yc, 1), (yc, y_hi, 0)):
        if b - a < .02: continue
        d_y, d_s = (sy, ss) if k else ((.13, .12), (.4, .34), (1.5, .6))[L]; n, r = max(2, round((b - a) / d_y) + 1), max(9, round(TS / d_s) + 1); S_ = np.linspace(0, TS, r); lo = np.array([max(a, yr(s)[0]) if k or True else a for s in S_]); hi = np.array([min(b, yr(s)[1]) for s in S_]); lo = np.minimum(lo, hi); t = np.linspace(0, 1, n); Y = lo[None] + (hi - lo)[None] * t[:, None]; SS = np.broadcast_to(S_, Y.shape); M = mask(SS.ravel(), Y.ravel()).reshape(Y.shape); x, z, nx, n_ = section(SS); bu = .012 * nz2(Y, SS, .9, seed + 3).reshape(Y.shape) + .006 * nz2(Y * 3., SS * .5, 2., seed + 4, 2).reshape(Y.shape)
        off_ = np.clip(M * .16, -.05, .024) + bu * np.clip(M * 4, 0, 1) if (L == 0) else bu * 1.6 + .004 + .010 * (M > 0); wg = 1 - sstep(.0, .11, edge(SS, Y)); off_ = off_ * (1 - wg) + EG * wg; P = np.stack([x + nx * off_, Y + EG * np.abs(nx) * wg * groin, z + n_ * off_], -1); q = grid(P, 'umongplaster', uv=np.stack([Y, SS], -1)); V, F = q.v, q.f; dk = np.array([dark(v) for v in Y.ravel()]) if not k or cheap else np.ones(Y.size)
        col = (1 - .62 * soot(SS.ravel(), Y.ravel()))[:, None] * np.array(st.pick((1.0, .97, .92), (.92, .94, .88), (1, 1, 1))) * dk[:, None]; q = q.cp(c=col); fm = M.ravel()[F].max(1)
        if not k and L == 0: Pb = np.stack([x, Y, z], -1)[::3, ::2]; qb = grid(Pb, 'brickwall', uv=np.stack([Y, SS], -1)[::3, ::2]); cb = (1 - .62 * soot(SS[::3, ::2].ravel(), Y[::3, ::2].ravel()))[:, None] * np.array((.70, .62, .55)) * dk.reshape(Y.shape)[::3, ::2].reshape(-1, 1); qb = qb.cp(c=cb); fc = qb.v[qb.f].mean(1); Nb = np.cross(qb.v[qb.f[:, 2]] - qb.v[qb.f[:, 0]], qb.v[qb.f[:, 3]] - qb.v[qb.f[:, 1]]); o.append(qb if (Nb * (np.array([0, 0, 1.2]) - fc) * [1, 0, 1]).sum() > 0 else qb.flip())
        if L == 0: q = q.cp(f=F[fm > -.12], uv=q.uv[fm > -.12], m=q.m[fm > -.12])
        else: q = q.cp(m=np.where(M.ravel()[F].mean(1) > 0, mid('umongplaster'), mid('brickwall'))); q = q.cp(uv=np.where((q.m == mid('brickwall'))[:, None, None], q.uv, q.uv))
        c_ = V[F].mean(1); N = np.cross(V[F[:, 2]] - V[F[:, 0]], V[F[:, 3]] - V[F[:, 1]]); xx, zz, ax, an = section(SS.ravel()[F].mean(1)); q = q if (N * np.c_[ax, 0 * ax, an]).sum() > 0 else q.flip(); o.append(q)
    if L < 2:                                                                  # closed dark shell of brick behind the lining: no daylight through a joint
        S_ = np.linspace(0, TS, 15); lo, hi = np.array([yr(s)[0] + .012 for s in S_]), np.array([min(yr(s)[1], yc) for s in S_]); x, z, nx, n_ = section(S_)
        for bd, sg in ((.262, 1), (.290, -1)): q = orientto(boxuv(grid(np.stack([np.c_[x - nx * bd, lo, z - n_ * bd], np.c_[x - nx * bd, hi, z - n_ * bd]], 1), 'brickwall')), (0, 0, 1)); cq = q.v[q.f].mean(1); N_ = np.cross(q.v[q.f[:, 2]] - q.v[q.f[:, 0]], q.v[q.f[:, 3]] - q.v[q.f[:, 1]]); q = q.flip() if sg * (N_ * (np.array([0, 0, 1.2]) - cq) * [1, 0, 1]).sum() < 0 else q; o.append(q.tint((.16, .13, .11) if sg > 0 else (.62, .54, .48)))      # dark inside, plain brick outside
        for y_, sy_ in ((lo + .004, -1), (hi - .004, 1)): q = boxuv(grid(np.stack([np.c_[x - nx * bd, y_, z - n_ * bd] for bd in (.032 if groin and sy_ > 0 else .004, .284)], 1), 'brickwall')); o.append(orientto(q, (0, sy_, 0)).tint((.55, .47, .41)))      # cut ends of the brick ring
    a, b = yr(.0)[0], yr(.0)[1]
    if floor:
        n = max(2, round((b - a) / (.4 if L == 0 else 2.)) + 1); X, Y = np.meshgrid(np.linspace(-TR - .03, TR + .03, 7 if L == 0 else 2), np.linspace(a, b, n), indexing='ij'); f = boxuv(grid(np.stack([X, Y, .014 + 0 * X], -1), 'umongtile')); dk = np.array([dark(v) for v in f.v[:, 1]]); f = orientto(f, (0, 0, 1)); o.append(f.cp(c=(1 - .35 * np.clip((np.abs(f.v[:, 0]) - .7) / .25, 0, 1))[:, None] * np.array(st.pick((1.05, 1., .96), (.9, .92, .86), (1, 1, 1))) * dk[:, None]))
    for sd, yn in niches:
        zc = 1.02 if L else round(1.02 / (TS / round(TS / UMO.c))) * (TS / round(TS / UMO.c)); lit = (not H_) or (int(yn * 7) + sd) % 5 == 0
        if L == 0: o.append(pocket(st, NIR, .20, 'umongplaster', tint=(.42, .36, .30)).mv(0, .004, 0).rot('z', 90 if sd < 0 else -90).mv(sd * TR, yn, zc))
        elif L == 1: o.append(orientto(boxuv(Part(np.array([(0, -.11, 0), (0, .11, 0), (0, .08, .28), (0, 0, .42), (0, -.08, .28)], float), [[0, 1, 2, 4], [2, 3, 4, -1]], None, mid('umongplaster'))), (-sd, 0, 0)).tint((.12, .10, .08)).mv(sd * (TR - .026), yn, zc))
        if L < 2: o.append(lathe([(.022, 0), (.044, .015), (.050, .040), (.042, .036), (.008, .02)], 10, 'brick', cap=False).tint((.8, .62, .5)).mv(sd * (TR + .075), yn, zc + .002))
        if L < 2 and lit: o += [cyl(.012, .010, .05, 7, 0, 'limewash').tint((1.0, .92, .7)).mv(sd * (TR + .075), yn, zc + .015), lathe([(.001, 0), (.009, .014), (.005, .034), (.0005, .052)], 7, 'glow', cap=False).mv(sd * (TR + .075), yn, zc + .066)]
    for i, (sd, yn) in enumerate(lamps):                                       # round lamp in a cage ring, low on the wall
        on = not H_; dl = dark(yn) if cheap else 1.; q = [lathe([(.092, 0), (.095, .022), (.086, .036), (.078, .038), (.074, .026)], st.n(20, 8), 'metal', cap=False).tint(np.array((.42, .42, .40) if on else (.55, .42, .34)) * dl), lathe([(.076, .024), (.066, .050), (.036, .066), (0, .070)], st.n(18, 7), 'glow' if on else 'plastic').tint((1, 1, 1) if on else np.array((.085, .080, .070)) * dl)]; o.append(join(q).rot('y', 90 if sd < 0 else -90).mv(sd * (TR - .030), yn, .22))
    if cable and L == 0: s = -1 if seed % 2 else 1; yy = np.linspace(a, b, 9); o.append(tube(np.c_[np.full(9, s * (TR - .022)), yy, .035 + .010 * np.sin(yy * 5)], .008, 6, 'plastic').cp().tint(lambda v: np.array(st.pick((.10, .095, .085), (.035, .033, .030), (1, 1, 1))) * np.array([dark(y_) if cheap else 1. for y_ in v[:, 1]])[:, None]))
    return join(o)
UG = 'Wat Umong'
@asset('WatUmong_TunnelStraight', UG, 'อุโมงค์อิฐ ช่วงตรง 4 เมตร', nbox=16)
def ustraight(st): return tunnel(st, lambda s: (-2., 2.), 610, [(-1, -.95), (1, 1.0)], [(-1, .3), (1, -1.35)])
@asset('WatUmong_TunnelCross', UG, 'อุโมงค์อิฐ ทางแยก', nbox=16)
def ucross(st):
    o = []; yr = lambda s: (-2., -max(.0, abs(float(section(np.array([s]))[0][0]))) if SPR < s < TS - SPR else -TR)
    for a in range(4): o.append(tunnel(st, yr, 620 + 10 * a, [((-1) ** a, -1.5)] if a % 2 == 0 else [], [(-(-1) ** (a // 2), -1.25)] if a in (0, 1) else [], floor=False, cable=False, groin=True).rot('z', 90 * a))
    if st.lod < 2:                                                             # groins closed from behind: strips on vaults 2.2 cm wider, whose edges meet exactly in the diagonal
        n = (33, 17)[st.lod]; an = np.linspace(0, np.pi, n); R_ = TR + .022; x_, z_ = np.r_[-R_, -R_ * np.cos(an), R_], np.r_[SPR - .08, SPR + R_ * np.sin(an), SPR - .08]; y_ = -np.abs(x_); y_[1 + n // 2] = 0.
        q = boxuv(grid(np.stack([np.c_[x_, y_ - w_, z_] for w_ in (0., .13, .26)], 1), 'umongplaster')); c_ = q.v[q.f].mean(1); N_ = np.cross(q.v[q.f[:, 2]] - q.v[q.f[:, 0]], q.v[q.f[:, 3]] - q.v[q.f[:, 1]]); q = q if (N_ * (np.array([0, 0, 1.2]) - c_) * [1, 0, 1]).sum() > 0 else q.flip()
        q = q.cp(c=(1 - .62 * (.16 + .42 * sstep(1.9, 2.45, q.v[:, 2])))[:, None] * np.array(st.pick((.90, .84, .76), (.80, .80, .73), (1, 1, 1))))
        o += [q.rot('z', 90 * a) for a in range(4)]
    fl = [((-TR, -2), (TR, 2)), ((-2, -TR), (-TR, TR)), ((TR, -TR), (2, TR))]
    for (x0, y0), (x1, y1) in fl: X, Y = np.meshgrid(np.linspace(x0, x1, 5 if st.lod == 0 else 2), np.linspace(y0, y1, 9 if st.lod == 0 else 2), indexing='ij'); o.append(orientto(boxuv(grid(np.stack([X, Y, .014 + 0 * X], -1), 'umongtile')), (0, 0, 1)).tint(st.pick((1.05, 1., .96), (.9, .92, .86), (1, 1, 1))))
    for sx in (-1, 1):                                                         # worn corner posts of brick where the tunnels meet
        for sy in (-1, 1): o.append(stack(st, SPR + .02, lambda z: tuple(sorted((sx * (TR - .035), sx * (TR + .20)))) + tuple(sorted((sy * (TR - .035), sy * (TR + .20)))), 640 + sx + 2 * sy, UMO, ('r' if sx < 0 else 'l') + ('b' if sy < 0 else 'f'), .05, soot=soft(lambda x, z: .30 + .4 * nz2(x, z, 1.5, 9)), tone=oldtone(12), tint=(.86, .80, .72)))
    o.append(tube([(0, 0, SPR + TR + .02), (0, 0, SPR + TR - .28)], .008, 6, 'metal').tint((.2, .2, .2)))
    q = np.linspace(0, 2.62, (14, 6, 4)[st.lod]); bulb = [(.036 * math.sin(t), -.118 - .036 * math.cos(t)) for t in q] + [(.0135, -.062)]                       # pear-shaped bulb in a dark socket
    o.append(lathe([(.0135, -.066), (.019, -.062), (.020, -.020), (.012, -.004), (.008, 0)], st.n(16, 7), 'metal').tint((.16, .15, .14)).mv(0, 0, SPR + TR - .28)); o.append(lathe(bulb, st.n(20, 7), 'glow' if st.k != 'H' else 'limewash').mv(0, 0, SPR + TR - .28)); return join(o)
@asset('WatUmong_TunnelNiche', UG, 'อุโมงค์อิฐ ปลายทางพร้อมซุ้ม', nbox=16)
def uniche(st):
    H_ = st.k == 'H'; o = [tunnel(st, lambda s: (-1., 1.), 660, [(-1, -.35), (1, -.35)], [(1, .72), (-1, .72)])]; c = UMO.c
    def sp(z): h = math.sqrt(max(0, TR ** 2 - max(0, z - SPR) ** 2)) + .02 if z < SPR + TR else 0; return [(-h, h)] if h > .1 else []
    rows = [(.0, .82, .42)] + [(.82 + i * .075, .82 + (i + 1) * .075, w) for i, w in enumerate((.41, .385, .35, .30, .235, .15))]; z0 = round(.66 / c) * c; hs = hrects(rows, 0, z0)
    if st.lod == 0: o.append(lay(st, SPR + TR, sp, 670, UMO, None, hs, .10, soot=soft(lambda x, z: .25 + .45 * np.clip((z - 1.6) / .8, 0, 1) + .4 * nz2(x, z, 1.2, 14)), tone=oldtone(13), tint=(.86, .80, .72)).mv(0, 1., 0)); o.append(pocket(st, rows, .34, 'umongplaster', tint=(.62, .54, .46)).mv(0, 1.012, z0))
    else: q = np.linspace(0, np.pi, 11); o.append(orientto(ngon(np.c_[np.r_[-TR, -TR * np.cos(q), TR] * 1.02, np.full(13, 1.), np.r_[0, SPR + TR * np.sin(q), 0]], 'brickwall'), (0, -1, 0)).tint((.7, .62, .54))); o.append(pocket(st, rows, .02, 'umongplaster', tint=(.30, .26, .22), through=None).mv(0, .985, z0))
    e = np.array([(-w, a) for a, b, w in rows] + [(-w, b) for a, b, w in rows]); pts = [(-.47, 0), (-.47, .84), (-.42, 1.0), (-.30, 1.17), (-.13, 1.30), (0, 1.40), (.13, 1.30), (.30, 1.17), (.42, 1.0), (.47, .84), (.47, 0)]; o.append(sweep(np.array([(x, .985, z0 + z) for x, z in catmull(np.array(pts), 4)]), rect(.10, .07, .02), 'umongplaster', up=(0, -1, 0)).tint((1.0, .95, .88)))   # raised plaster frame, pointed
    if st.lod < 2:                                                             # the end wall stands in a closed dark box as well
        S_ = np.linspace(0, TS, 15); x, z, nx, n_ = section(S_)
        for bd, sg in ((.262, 1), (.290, -1)): X_, Z_ = x - nx * bd, z - n_ * bd; q = boxuv(grid(np.stack([np.c_[X_, np.full(15, .96), Z_], np.c_[X_, np.full(15, 1.40), Z_]], 1), 'brickwall')); cq = q.v[q.f].mean(1); N_ = np.cross(q.v[q.f[:, 2]] - q.v[q.f[:, 0]], q.v[q.f[:, 3]] - q.v[q.f[:, 1]]); q = q.flip() if sg * (N_ * (np.array([0, 0, 1.2]) - cq) * [1, 0, 1]).sum() < 0 else q; o += [q.tint((.16, .13, .11) if sg > 0 else (.62, .54, .48)), orientto(boxuv(ngon(np.c_[X_, np.full(15, 1.40 if sg > 0 else 1.41), Z_], 'brickwall')), (0, -sg, 0)).tint((.14, .11, .10) if sg > 0 else (.62, .54, .48))]
    a_ = np.linspace(.06, np.pi - .06, 12); q = [Part(np.array([(-math.cos(a + d) * (TR - r), y, SPR + math.sin(a + d) * (TR - r)) for y in (.40, .56) for d, r in ((-.115, -.02), (.115, -.02), (.110, .11), (-.110, .11))]), [[0, 1, 2, 3], [7, 6, 5, 4], [3, 2, 6, 7], [1, 5, 6, 2], [0, 3, 7, 4]], None, mid('umongplaster')) for a in a_]; q = [orientto(boxuv(p), (0, -1, 0)).tint(RNG(int(a * 99)).uniform(.82, 1.08)) for p, a in zip(q, a_)]; ar_ = join(q); N = normals(ar_); ctr = np.array([0, .48, SPR]); o.append(ar_)
    o += [stack(st, SPR, lambda z, s=s: (min(s * (TR - .11), s * (TR + .02)), max(s * (TR - .11), s * (TR + .02)), .40, .56), 680 + s, UMO, 'fb' + ('r' if s < 0 else 'l'), .06, soot=soft(lambda x, z: .25 + .4 * nz2(x, z, 1.4, 21)), tone=oldtone(15), tint=(.86, .80, .72)) for s in (-1, 1)]
    o.append(stack(st, .32, lambda z: (-.62, .62, .62 - .04 * (z < .1), 1.0), 690, UMO, 'flr', .08, soot=soft(lambda x, z: .30 + .3 * nz2(x, z, 1.4, 22)), tint=(.92, .84, .76))); o.append(box(1.30, .42, .045, .008, 'umongplaster').tint((.95, .9, .84)).mv(0, .80, .32))
    if st.lod < 2:
        o += [flowers(st, .13, 5 + i).mv(x, .84, .365) for i, x in enumerate((-.46, .46))] + ([flowers(st, .15, 9).mv(0, 1.17, z0 + .01)] if not H_ else [])
        for i, x in enumerate((-.26, -.13, 0, .13, .26)): o += [cyl(.014, .012, .10 + .02 * (i % 2), 8, 0, 'limewash').tint((1., .86, .42)).mv(x, .74, .365)] + ([lathe([(.001, 0), (.010, .016), (.005, .038), (.0005, .058)], 7, 'glow', cap=False).mv(x, .74, .468 + .02 * (i % 2))] if not H_ or i == 2 else [])
    return join(o)

def fernlet(st, r=.22, seed=0, droop=.5):
    """small light fern for walls and ledges: 8 arching fronds of paired leaflets, about 260 triangles; root at the origin, grows to -y and +z"""
    g = RNG(seed); V, T_ = [], []; nf, nl = ((8, 9), (6, 4))[st.lod > 0]
    for f in range(nf):
        a = math.radians(g.uniform(-80, 80)); d = np.array([math.sin(a), -math.cos(a), 0]); L = r * g.uniform(.7, 1.15); t = np.linspace(.06, 1, nl); el = g.uniform(.4, 1.1); P = d * (L * t * (1 - .15 * t))[:, None] + np.c_[0 * t, 0 * t, L * (el * t - (el * .55 + droop) * t ** 2)]; T = nz(np.gradient(P, axis=0)); X = nz(np.cross(T, (0, 0, 1.))); w = L * .24 * np.sin(np.pi * np.clip(t * .88 + .10, 0, 1)) ** .7 + .003; k = g.uniform(.75, 1.2)
        for i in range(nl):
            h = L / nl * .62
            for s in (-1, 1): q = P[i] + X[i] * s * w[i] + T[i] * h * .5 - [0, 0, w[i] * .22]; V.append([P[i] - T[i] * h * .5, q - T[i] * h * .25, q + T[i] * h * .35, P[i] + T[i] * h * .5][::s]); T_.append(np.array(st.pick((.86, 1.02, .52), (.52, .58, .34), (1, 1, 1))) * k * (.8 + .4 * t[i]))
    V = np.array(V); p = boxuv(Part(V.reshape(-1, 3), np.arange(len(V) * 4).reshape(-1, 4), None, mid('foliage'), np.repeat(np.array(T_), 4, 0))); return p + p.flip().mv(0, 0, -.0006)
def creeper(st, n, P, N, seed, size=.036, tint=(1, 1, 1), up=.35):
    """tiny leaves of moss and creeping fig on given points: loose two-sided leaves that nod outwards"""
    g = RNG(seed); L = size * (.6 + .8 * g.random(n)) * (1, 1.8, 3.4)[st.lod]; N = nz(N + g.normal(size=(n, 3)) * .45 + [0, 0, up]); T_ = nz(np.cross(N, g.normal(size=(n, 3)))); B_ = np.cross(N, T_); a = P + N * L[:, None] * .22; V = np.stack([a - T_ * L[:, None] * .55, a - B_ * L[:, None] * .34 + N * L[:, None] * .12, a + T_ * L[:, None] * .55, a + B_ * L[:, None] * .34 + N * L[:, None] * .12], 1); k = (.72 + .55 * g.random(n))[:, None] * np.array(tint) * (1 + (g.random((n, 1)) < .06) * np.array([.5, .25, 0])); q = boxuv(Part(V.reshape(-1, 3), np.arange(n * 4).reshape(-1, 4), None, mid('umongmoss'), np.repeat(k * [1.25, 1.35, .9], 4, 0))); return q
MOSSN = (.98, 1.06, .92)
def umboxes(k):
    """collision of the mound by hand, so that a visitor can walk into the three tunnels, up every step and on over the hill; None = automatic (the stylish mound has its own shape)"""
    if k == 'S': return None
    W, TZ, xs = 13., 4.2, (-7.2, 0., 7.2); B = []; b = lambda x0, x1, y0, y1, z0, z1: B.append((np.array([x0, y0, z0], float), np.array([x1, y1, z1], float))); e = [-W] + [v for x in xs for v in (x - TR, x + TR)] + [W]
    for x0, x1 in zip(e[::2], e[1::2]): b(x0, x1, -9.85, 3., 0, SPR + TR)                                                              # piers between the tunnels
    for x in xs:                                                                                                                      # shoulders of the vault, offering table
        for s in (-1, 1): b(*sorted((x + s * TR, x + s * TR * .72)), -9.5, 3., SPR + TR * .62, SPR + TR)
        b(x - .48, x + .48, 2.45, 3., 0, .62)
    b(-W, W, -9.45, 3., SPR + TR, TZ); b(-W, W, 3., 10., 0, TZ); b(-W + 1., W - 1., -7.9, 9.2, TZ, TZ + .16); b(-W, W, -9.2, -8.65, TZ, 4.74)      # roof, hill behind, crown, parapet
    b(W - .5, W + .12, -9.7, -7.6, 0, 4.66); b(-W - .12, -W + .5, -9.7, -7.6, 0, 4.66); b(-12.2, -6.6, -7.3, -1.8, TZ, 5.62)             # returns, the higher block at the left
    for s, ya in ((-1, -7.7), (1, .15)):                                                                                              # side banks in five shelves
        for i in range(5): b(*sorted((s * (W - .3 + .52 * i), s * (W - .3 + .52 * (i + 1)))), ya, 10., 0, TZ * (1 - (i + .5) / 5) ** 1.25)
    n = 24; run = .30; x0, x1 = W + .30, W + 1.75; ye = -9.3 + n * run
    for i in range(n): b(x0 - .02, x1 + .02, -9.3 + i * run, -9.3 + (i + 1) * run, 0, TZ / n * (i + 1) + .02)                              # every step
    b(W - .4, x1 + .02, ye, .0, TZ - .5, TZ + .02); b(W - .3, x1 + .31, -.15, .15, 0, TZ + .42); b(x1 + .01, x1 + .31, ye, .15, 0, TZ + .42); b(W - .1, x0 - .02, -7.62, ye, 0, 3.84); b(x0 - .31, x0 - .02, ye, ye + .32, 0, TZ + .42)      # landing, its walls, the wall under the bank
    for i in range(8): z = TZ * (i + .5) / 8 + .42; q = (-9.45 + (ye + 9.45) * i / 8, -9.45 + (ye + 9.45) * (i + 1) / 8); b(x1 + .01, x1 + .31, *q, 0, z); b(x0 - .31, x0 - .02, *q, 0, z)      # sloping cheeks
    b(-W - .1, W + .1, -14., -10.9, -.1, .04); b(-W - .15, W + .15, -10.96, -9.85, -.1, .10); b(-3.18, -2.02, -11.56, -11.14, 0, .50); return B      # court, kerb, stone bench
@asset('WatUmong_TunnelMound', UG, 'เนินอุโมงค์ วัดอุโมงค์', col=umboxes)
def umound(st):
    H_ = st.k == 'H'; W, YF = 13., -10.; ZM, ZB, ZL_, ZP = 2.45, 3.30, 3.84, 4.76; bat = .235; o = []; g = RNG(700); L = st.lod; xs = (-7.2, 0., 7.2); gr = st.pick((.96, 1.17, .76), (.72, .80, .62), (1, 1, 1)); c = UMO.c
    def yf(z): z = np.asarray(z, float); return YF + bat * np.minimum(z, ZM) + .02 * np.clip(z - ZM, 0, 9) - .035 * np.clip(np.floor((z - (ZB - 4 * c)) / c) + 1, 0, 3)
    hr = nichehole(2 * TR, SPR, 0., .235, c) if L == 0 else nichehole(2 * TR, SPR, 0., .235, c * 3); hs = [(a + x, z0, b + x, z1) for x in xs for a, z0, b, z1 in hr]
    def cr(x, z): r = np.min([np.abs(np.hypot(x - q, np.maximum(z - SPR, 0)) - TR) for q in xs], 0); return np.interp(z, [0, .5, 1.2, 1.9, 2.45, 2.9, 3.3], st.pick([1.15, 1.12, 1.04, .92, .60, .20, .10], [1.05, .96, .74, .52, .30, .18, .12], [1, 1, 1, 1, 1, 1, 1])) + .20 * nz2(x * .35, z * 9., 1., 708, 2) + .52 * nz2(x, z * 1.5, .55, 703) + .24 * nz2(x, z * 2., 1.7, 704) - .55 * np.clip(1 - np.abs(r) / .45, 0, 1)
    so = soft(lambda x, z: np.where(z > ZM, .34 + .55 * nz2(x, z, .8, 707), .25) + .30 * np.clip((z - 3.1) / .2, 0, 1)); spw = lambda z: [(-W, W)]
    if L == 0:                                                                 # the holes cut the spans, so that no long brick bridges an opening
        def spw(z):
            q = [r for r in hr if r[1] <= z < r[3]]; e = [-W]; h = max([r[2] for r in q]) if q else 0
            for x in xs: e += [x - h, x + h] if h else []
            e.append(W); return list(zip(e[::2], e[1::2]))
        hs = []
    p = lay(st, ZB, spw, 701, UMO, lambda z: float(yf(z)), hs, .14, soot=so, crust=cr, crustm='umongmoss', crustt=gr, tone=oldtone(705, 1.4), lost=lambda x, z: st.pick(.006, .03, 0) + 0 * x, tint=st.pick((.47, .46, .45), (.8, .8, .76), (1, 1, 1)))
    if L < 2 and not H_: F = np.where(p.f < 0, p.f[:, [2]], p.f); gm = np.zeros(len(p.v), bool); gm[np.unique(F[p.m == mid('umongmoss')])] = True; d = np.clip(nz2(p.v[:, 0], p.v[:, 2] * 1.6, .75, 709) * 2.6 - .30, 0, 1) * sstep(.7, 2.0, p.v[:, 2]) * gm; p = p.cp(c=p.c * (1 - .85 * d[:, None]) + .85 * d[:, None] * np.array((.98, .60, .40)))      # moss that has dried out brown
    o.append(p)
    for i, x in enumerate(xs):                                                 # ring of bricks on edge, then the tunnel itself
        n = 27 if L == 0 else 9; a = (np.arange(n) + .5) / n * np.pi; r = TR + .118; zz = SPR + r * np.sin(a); b = box(.235 if L == 0 else .235, .16, (np.pi * r / n) - .012, .005 if L == 0 else 0, 'gatebrick'); ty = np.array(st.pick((.66, .60, .55), (.5, .5, .46), (1, 1, 1))); b = b.mv(0, 0, -(np.pi * r / n - .012) / 2)
        for a_, z_ in zip(a, zz): o.append(b.rot('z', g.normal() * .8).rot('y', -math.degrees(np.pi - a_)).mv(x - r * math.cos(a_), float(yf(min(z_, ZM))) + .055 - .012 * g.random(), z_).tint(ty * g.uniform(.72, 1.2)))
        yr = lambda s: (float(yf(min(float(section(np.array([s]))[1][0]), ZM))) - .012 - (.02 if i == 1 else 0), 3.0); dk = lambda y: float(np.interp(y, [-10.2, -9.0, -8.0, -6.6, -5.2, -3.6, -1., 3.], st.pick([1., .94, .80, .60, .44, .32, .24, .22], [1., .92, .74, .50, .32, .19, .10, .06], [1.] * 8))); o.append(tunnel(st, yr, 710 + 7 * i, [(-1, -7.9), (1, -6.3)], [(-1, -7.2), (1, -4.4), (-1, -1.2)], cheap=-3.7, dark=dk).mv(x, 0, 0))
        o.append(orientto(boxuv(ngon(np.c_[np.r_[-TR, -TR * np.cos(np.linspace(0, np.pi, 11)), TR] * 1.02 + x, np.full(13, 3.0), np.r_[0, SPR + TR * np.sin(np.linspace(0, np.pi, 11)), 0]], 'umongplaster')), (0, -1, 0)).tint(st.pick((.17, .145, .12), (.045, .042, .038), (1, 1, 1)))); o.append(box(.95, .5, .62, .02, 'umongplaster', True).tint(st.pick((.27, .235, .20), (.075, .07, .06), (1, 1, 1))).mv(x, 2.7, 0))
        if L < 2: o += [flowers(st, .16, 3 + i).mv(x, 2.62, .62), lathe([(.001, 0), (.012, .018), (.006, .045), (.0005, .07)], 7, 'glow', cap=False).mv(x - .3, 2.6, .66), cyl(.014, .012, .06, 7, 0, 'limewash').mv(x - .3, 2.6, .60)] if not H_ or i == 1 else []
        zc = np.linspace(0, SPR, 9)
        for s in (-1, 1): P = np.stack([np.c_[np.full(9, x + s * TR), yf(zc) - .015, zc], np.c_[np.full(9, x + s * (TR + .24)), yf(zc) + .05, zc]], 1); q = boxuv(grid(P, 'gatebrick')); o.append(orientto(q, (0, -1, 0)).tint(st.pick((.55, .50, .46), (.4, .4, .37), (1, 1, 1))))
    # upright stucco frame of the middle opening with relief slabs and a mossy lintel
    pl, tp = 'umongplaster', np.array(st.pick((.88, .86, .82), (.85, .88, .82), (1, 1, 1))); yo = YF - .02; q = np.linspace(0, np.pi, 17); fr = [(-TR - .34, 0), (-TR - .34, 3.02), (TR + .34, 3.02), (TR + .34, 0)]
    A = np.c_[np.r_[-TR, -TR * np.cos(q), TR], np.r_[0, SPR + TR * np.sin(q), 0]]; B_ = np.c_[np.r_[-TR - .34, np.interp(q, [0, np.pi * .30, np.pi * .70, np.pi], [-TR - .34, -TR - .34, TR + .34, TR + .34]), TR + .34], np.r_[0, np.interp(q, [0, np.pi * .30, np.pi * .70, np.pi], [SPR, 3.02, 3.02, SPR]), 0]]; f = grid(np.stack([np.c_[A[:, 0], np.full(19, yo), A[:, 1]], np.c_[B_[:, 0], np.full(19, yo), B_[:, 1]]], 1), pl); o.append(orientto(boxuv(f), (0, -1, 0)).tint(tp * .86))
    rv = grid(np.stack([np.c_[A[:, 0], np.full(19, yo), A[:, 1]], np.c_[A[:, 0], yf(np.minimum(A[:, 1], ZM)) + .06, A[:, 1]]], 1), pl); rv = boxuv(rv); N = normals(rv); o.append((rv if (N * (np.array([0, 0, 1.2]) - rv.v) * [1, 0, 1]).sum() > 0 else rv.flip()).tint(tp * .74))
    for s in (-1, 1): sd = boxuv(Part(np.array([(s * (TR + .34), yo, 0), (s * (TR + .34), float(yf(0)) + .3, 0), (s * (TR + .34), float(yf(ZM)) + .3, 3.02), (s * (TR + .34), yo, 3.02)]), [[0, 1, 2, 3]], None, mid(pl))); o.append(orientto(sd, (s, 0, 0)).tint(tp * .72))
    o.append(box(4.05, .95, .13, .018, pl, True).tint(tp * .62).mv(0, yo + .40, 3.02)); o.append(box(3.9, .80, .05, .015, 'umongmoss', True).tint(gr).mv(0, yo + .42, 3.145))
    for s in (-1, 1):                                                          # two old relief slabs of pale stone, worn and streaked
        X = s * (TR + .34 + .36); q = [box(.62, .10, 1.04, .014, 'limewash').mv(X, yo + .06, 2.46), box(.70, .16, .08, .012, 'limewash').mv(X, yo + .06, 1.90)] + [box(a_, .03, b_, .008, 'limewash').mv(X + x_, yo + .002, 2.46 + z_) for a_, b_, x_, z_ in ((.56, .045, 0, .485), (.56, .045, 0, -.485), (.045, .93, .26, 0), (.045, .93, -.26, 0))]
        if L == 0: q += [K.leaf(.74, .34, .05, 'limewash', 0, .42, 9).mv(X, yo + .008, 2.05), K.leaf(.50, .20, .05, 'limewash', 0, .42, 8).mv(X, yo - .012, 2.10)] + [(K.leaf(.26, .12, .03, 'limewash', e * .5, .45, 6).rot('y', e * a_)).mv(X + e * .09, yo + .006, z_) for e in (-1, 1) for a_, z_ in ((38, 2.12), (30, 2.36), (24, 2.58))]
        o += [limeage(join(q), st, 77 + s, 1., 0).tint(st.pick((.70, .67, .58), (.52, .54, .47), (1, 1, 1))), box(.62, .75, 1.1, 0, pl).tint(tp * .45).mv(X, yo + .47, 2.46)]
    # ledge full of fern and moss, parapet
    nx, ny = ((180, 7), (50, 4), (14, 2))[L]; X, T_ = np.meshgrid(np.linspace(-W, W, nx), np.linspace(0, 1, ny), indexing='ij'); y0 = float(yf(ZB - .01)); Yl = y0 - .05 + (.62) * T_ + .05 * nz2(X, T_, 1.6, 721).reshape(X.shape) * (T_ < .9); Zl = ZB + .02 + (ZL_ - ZB) * T_ ** .8 + .05 * nz2(X, T_ * 2, 2.6, 722).reshape(X.shape); led = boxuv(grid(np.stack([X, Yl, Zl], -1), 'ground')); led = orientto(led, (0, -.4, 1)); w = nz2(led.v[:, 0], led.v[:, 1], 1.4, 723); o.append(led.cp(c=np.where((w > -.12)[:, None], np.array(st.pick((.50, .60, .30), (.34, .38, .24), (1, 1, 1))), np.array((.50, .42, .32))))); lip = boxuv(grid(np.stack([np.stack([X[:, 0], Yl[:, 0], Zl[:, 0]], 1), np.stack([X[:, 0], np.full(nx, y0 + .05), np.full(nx, ZB - .06)], 1)], 1), 'umongmoss')); o.append(orientto(lip, (0, -1, -.2)).tint(np.array(gr) * .55))
    yp = y0 + .50; hp = (lambda x: ZP - ZL_ + .16 + .05 * nz2(x, x * 0, .8, 724) - st.pick(.05, .55, 0) * np.clip(nz2(x, x * 0, .35, 725) - .25, 0, 1)); o.append(lay(st, ZP - ZL_ + .30, hspan(-W, W, lambda x: ZL_ - .10 + hp(x)), 702, UMO, lambda z: yp, (), thick=.44, z0=ZL_ - .10, soot=soft(lambda x, z: .42 + .7 * nz2(x, z, .7, 726)), crust=lambda x, z: .10 + .9 * np.clip(1 - (z - ZL_) / .22, 0, 1) * (.6 + nz2(x, z, 1., 727)) + .25 * nz2(x, z, .9, 728), crustm='umongmoss', crustt=gr, tone=oldtone(729, 1.5), tint=st.pick((.46, .44, .42), (.75, .74, .68), (1, 1, 1))))
    # returns at both ends; banks of earth and moss behind them
    for s in (-1, 1): o.append(stack(st, ZP - .1, lambda z, s=s: (min(s * (W - .5), s * (W + .16 - .02 * z)), max(s * (W - .5), s * (W + .16 - .02 * z)), float(yf(min(z, ZM))) - .06, -7.6), 730 + s, UMO, 'f' + ('r' if s > 0 else 'l') + 'b', .10, soot=soft(lambda x, z: .30 + .5 * nz2(x, z, .8, 731)), crust=lambda x, z: .55 + .9 * nz2(x, z, .6, 732) - .12 * z, crustm='umongmoss', crustt=gr, tone=oldtone(733, 1.4), tint=st.pick((.48, .46, .44), (.75, .75, .7), (1, 1, 1))))
    TZ = 4.2; Y1 = 10.; n1, n2 = ((60, 26), (24, 9), (8, 4))[L]
    for s, ya, yb, tm in ((-1, -7.7, Y1, 1.), (1, -7.7, -2., .10), (1, -2., Y1, 1.)):    # side banks; beside the stair (right, up to y = -2) the earth stops at a wall
        t, y = np.meshgrid(np.linspace(0, tm, n2 if tm == 1 else 3), np.linspace(ya, yb, n1 if s < 0 else max(3, round(n1 * (yb - ya) / 17.7) + 1)), indexing='ij'); X = s * (W - .3 + 2.6 * t + .35 * nz2(y, t * 2, .4, 740 + s).reshape(t.shape) * t); Z = TZ * (1 - t) ** 1.25 + .28 * nz2(y * 1., t * 4, .8, 742 + s).reshape(t.shape) * np.sin(np.pi * np.clip(t, 0, 1)) - .03; q = boxuv(grid(np.stack([X, y, Z], -1), 'ground')); q = orientto(q, (s, 0, 1)); o.append(q.tint(st.pick((.80, .86, .70), (.55, .58, .48), (1, 1, 1))))
        t, u = np.meshgrid(np.linspace(0, tm, 9 if L < 2 else 3), np.linspace(0, 1, 7 if L < 2 else 2), indexing='ij'); f_ = lambda y: orientto(boxuv(grid(np.stack([s * (W - .3 + 2.6 * t), np.full(t.shape, y), (TZ * (1 - t) ** 1.25) * u - .02], -1), 'ground')), (0, -1 if y < 0 else 1, 0)).tint(st.pick((.62, .62, .50), (.42, .44, .38), (1, 1, 1))); o += [f_(y_) for y_ in (ya, yb) if y_ != -2.]
    X, Y = np.meshgrid(np.linspace(-W + .28, W - .28, n1), np.linspace(yp + .40, Y1, n2), indexing='ij'); ed = np.minimum(np.minimum(X - X.min(), X.max() - X), np.minimum(Y - Y.min(), Y.max() - Y)); Z = TZ - .02 + (.22 + .16 * nz2(X, Y, .45, 745).reshape(X.shape)) * sstep(0, 1.6, ed); o.append(orientto(boxuv(grid(np.stack([X, Y, Z], -1), 'ground')), (0, 0, 1)).tint(st.pick((.92, .94, .82), (.6, .62, .52), (1, 1, 1)))); bk = orientto(boxuv(grid(np.array([[[-W + .28, Y1, 0], [-W + .28, Y1, TZ]], [[W - .28, Y1, 0], [W - .28, Y1, TZ]]], float), 'ground')), (0, 1, 0)).tint((.6, .58, .48)); o.append(bk)
    # the higher block of brick at the left
    bl = lambda z: (-12.2, -6.6, -7.3, -1.8); o.append(stack(st, 1.45, bl, 750, UMO, 'flrb', .10, z0=TZ - .05, soot=soft(lambda x, z: .30 + .6 * nz2(x, z, .7, 751)), crust=lambda x, z: .12 + .8 * nz2(x, z, .6, 752) + .5 * np.clip(1 - (z - TZ) / .3, 0, 1), crustm='umongmoss', crustt=gr, tone=oldtone(753, 1.4), tint=st.pick((.62, .57, .52), (.75, .74, .68), (1, 1, 1)))); o.append(orientto(boxuv(grid(np.array([[[x, y, TZ + 1.41] for y in (-7.15, -1.95)] for x in (-12.05, -6.75)]), 'umongmoss')), (0, 0, 1)).tint(np.array(gr) * .8))
    # brick stair up the right bank
    n = 24; run = .30; dz = TZ / n; x0, x1 = W + .30, W + 1.75
    for i in range(n if L < 2 else 6): k = 1 if L < 2 else 4; o.append(stack(st, dz * k + .02, lambda z, i=i, k=k: (x0, x1, -9.3 + i * k * run, -9.3 + (i * k + k) * run + .08), 760 + i, UMO, 'f', .05, z0=i * k * dz, soot=soft(lambda x, z: .25 + .4 * nz2(x, z, 1.4, 761)), tint=(.9, .82, .74), cap=st.pick((.74, .66, .58), (.45, .46, .38), (1, 1, 1))))
    ct = st.pick((.78, .70, .62), (.5, .52, .44), (1, 1, 1)); ye = -9.3 + n * run; cheek = lambda x, q: prism([(-9.45, 0), (-9.45, .42), (ye, TZ + .42)] + q, .30, .02, 'brickwall').rot('z', 90).tint(ct).mv(x, 0, 0); o += [cheek(x0 - .16, [(ye + .32, TZ + .42), (ye + .32, 0)]), cheek(x1 + .16, [(.15, TZ + .42), (.15, 0)])]
    # landing at the top: closed to the outside and at the back, open to the left, where one walks on over the mound; under the bank a wall holds the earth back from the steps
    xl = W - .40; o.append(stack(st, .16, lambda z: (xl, x1 + .02, ye - .02, -.13), 790, UMO, 'l', .05, z0=TZ - .14, tint=(.9, .82, .74), cap=st.pick((.74, .66, .58), (.45, .46, .38), (1, 1, 1)))); o.append(prism([(xl + .10, 0), (xl + .10, TZ + .42), (x1 + .01, TZ + .42), (x1 + .01, 0)], .30, .02, 'brickwall').tint(ct))
    o.append(stack(st, 3.84, lambda z: (W - .08, x0 - .05, -7.80, ye + .02), 791, UMO, 'rf', .06, soot=soft(lambda x, z: .30 + .4 * nz2(x, z, 1.1, 792)), crust=lambda x, z: .30 + .8 * nz2(x, z, .7, 793) - .10 * z, crustm='umongmoss', crustt=gr, tone=oldtone(794, 1.4), tint=st.pick((.60, .55, .50), (.75, .74, .68), (1, 1, 1)), cap=st.pick((.50, .46, .42), (.45, .46, .40), (1, 1, 1))))
    # kerb strip, court of square slabs, threshold stones
    o.append(box(2 * W + .3, 1.0, .12, .02, 'concrete', True).tint(st.pick((.60, .60, .50), (.42, .44, .38), (1, 1, 1))).mv(0, YF - .46, -.02)); X, Y = np.meshgrid(np.linspace(-W - .1, W + .1, 27 if L == 0 else 3), np.linspace(-14., YF - .94, 6 if L == 0 else 2), indexing='ij'); o.append(orientto(boxuv(grid(np.stack([X, Y, .03 + .012 * nz2(X, Y, .7, 770).reshape(X.shape)], -1), 'paver')), (0, 0, 1)).tint(st.pick((1.06, 1.05, .98), (.7, .72, .66), (1, 1, 1))))
    for i, x in enumerate(xs):
        o.append(box(2 * TR + .5, 1.05, .05, .012, 'umongtile', True).tint((.95, .9, .85)).mv(x, YF - .44, .10)); r = RNG(780 + i)
        if L < 2: o += [box(.44 * r.uniform(.8, 1.15), .40 * r.uniform(.8, 1.1), .05, .012, 'stone', True).tint(np.array((.95, .88, .80)) * r.uniform(.7, 1.1)).rot('z', r.normal() * 5).mv(x + (j - 2) * .48, YF - 1.14, .02) for j in range(5)]
    if L < 2: o += [box(1.15, .42, .10, .02, 'greygranite', True).tint((1.15, 1.15, 1.1)).mv(-2.6, YF - 1.35, .40)] + [box(.18, .34, .38, .02, 'greygranite').tint((1.0, 1., .95)).mv(-2.6 + s * .36, YF - 1.35, .21) for s in (-1, 1)]; o += [flowers(st, .15, 8).mv(-2.75, YF - 1.35, .50)]
    if L < 2 and True:                                                         # leaves: thin along the joints of the wall, thick on the ledge
        if st.k == 'N':                                                       # every course carries a roll of moss with a dark joint under it, as on the real wall
            dx = (.10, .32)[L]; Xm = np.arange(-W, W + dx / 2, dx); CO = np.arange(0, int((ZM + .25) / c)); pr = ((.10, -.004), (.34, .016), (.70, .023), (1.0, .002)) if L == 0 else ((.10, -.002), (.55, .022), (1.0, .002)); xx, kk = np.meshgrid(Xm, CO, indexing='ij'); fr = np.min([np.hypot(xx - q, np.maximum(kk * c - SPR, 0)) - TR - (.26 if q else .40) for q in xs], 0); cov = np.clip((cr(xx.ravel(), kk.ravel() * c + .004).reshape(xx.shape) - .42) / .28, 0, 1) * np.clip(fr / .10, 0, 1) * np.where((np.abs(xx) < 1.95) & (kk * c > 1.80), 0, 1); fat = .66 + 1.10 * nz2(xx * 3.1, kk * 1.7, 1., 751, 3).reshape(xx.shape) + .50 * nz2(xx * 11., kk * 2.3, 1., 752).reshape(xx.shape)
            rows_ = [np.stack([xx, yf(kk * c + f * c) - np.where(cov > .02, d * np.clip(fat, .25, 1.7) * (.35 + .65 * cov) + .003, -.05), kk * c + f * c * (.94 + .06 * np.clip(fat, 0, 1)) - .10 * c * (d > .01) * nz2(xx * 6., kk * 1.3, 1., 753).reshape(xx.shape)], -1) for f, d in pr]; P = np.stack(rows_, 1); nx, nr, nk = P.shape[:3]; idx = np.arange(nx * nr * nk).reshape(nx, nr, nk); on = (cov[:-1] + cov[1:] > .05); F_ = np.concatenate([np.stack([idx[:-1, j], idx[1:, j], idx[1:, j + 1], idx[:-1, j + 1]], -1)[on] for j in range(nr - 1)]); sh = np.array([.46, .92, 1.22, .80] if L == 0 else [.52, 1.1, .85])[None, :, None] * (.80 + .46 * nz2(np.repeat(xx[:, None], nr, 1), np.repeat(kk[:, None], nr, 1) * c, .9, 754).reshape(nx, nr, nk) + .40 * nz2(np.repeat(xx[:, None], nr, 1) * 5, np.repeat(kk[:, None], nr, 1), 1., 755).reshape(nx, nr, nk)); dry = np.clip(nz2(np.repeat(xx[:, None], nr, 1), np.repeat(kk[:, None], nr, 1) * c * 1.4, .6, 756).reshape(nx, nr, nk), 0, 1)
            C_ = np.array(MOSSN) * np.clip(sh, .2, 1.6)[..., None] * (1 + dry[..., None] * np.array([.42, .16, .02])); q = boxuv(Part(P.reshape(-1, 3), F_, None, mid('umongmoss'), C_.reshape(-1, 3))); o.append(orientto(q, (0, -1, .2)))
            n = 30000 // (1, 7)[L]; x = g.uniform(-W, W, n); k_ = g.integers(0, len(CO), n); r = k_ * c + c * (.45 + .5 * g.random(n)); ok = np.all([np.hypot(x - q, np.maximum(r - SPR, 0)) > TR + (.27 if q else .41) for q in xs], 0) & (cr(x, k_ * c + .004) + .25 * (g.random(n) - .5) > .58) & ~((np.abs(x) < 1.95) & (r > 1.80)); x, z = x[ok], r[ok]; o.append(creeper(st, len(x), np.c_[x, yf(z) - .016, z], np.repeat([[0, -1., .55]], len(x), 0), 791, .023, np.array(MOSSN) * [.98, .98, 1.18]))
        n = st.pick(900, 9000, 0) // (1, 6)[L]; x = g.uniform(-W, W, n); r = np.clip((g.beta(1.1, 1.1, n) * (ZM + .15) / c).astype(int), 0, 99) * c + .004 + st.pick(1, 0, 0) * c * g.random(n) ** 2 * .8; ok = np.all([np.hypot(x - q, np.maximum(r - SPR, 0)) > TR + (.24 if q else .36) for q in xs], 0) & (cr(x, r) + .3 * (g.random(n) - .5) > .62) & ~((np.abs(x) < 2.0) & (r > 1.85)); x, z = x[ok], r[ok]; o.append(creeper(st, len(x), np.c_[x, yf(z) - .006, z], np.repeat([[0, -1., .23]], len(x), 0), 791, st.pick(.040, .030, .03), np.array(gr) * 1.10))
        n = st.pick(5200, 4600, 0) // (1, 6)[L]; x = g.uniform(-W, W, n); t = g.random(n) ** 1.3; o.append(creeper(st, n, np.c_[x, y0 - .05 + .62 * t, ZB + .03 + (ZL_ - ZB) * t ** .8 + .05 * nz2(x, t * 2, 2.6, 722)], np.repeat([[0, -.7, .8]], n, 0), 792, .060, np.array(gr) * 1.10)); n = n // 6; x = g.uniform(-W, W, n); o.append(creeper(st, n, np.c_[x, np.full(n, y0 - .06), ZB - .02 - .16 * g.random(n) ** 2], np.repeat([[0, -1., -.2]], n, 0), 793, .055, np.array(gr) * .9, -.4))
    if L < 2:                                                                  # roots that hang over the wall from the ledge
        for i, x in enumerate((-10.9, -8.95, -4.4, -2.9, 3.1, 5.0, 8.9, 11.6)):
            r = RNG(800 + i); zb = r.uniform(1.0, 2.5); z = np.linspace(ZB + .20, zb, 13 if L == 0 else 6); x_ = x + .10 * np.cumsum(r.normal(size=len(z))) * .5; o.append(tube(np.c_[x_, yf(z) - .012 - .03 * (z > ZB), z], np.linspace(.017, .004, len(z)), 6 if L == 0 else 3, 'barkfig').tint(st.pick((.70, .62, .52), (.45, .44, .38), (1, 1, 1))))
            if L == 0: k = 5; z2 = np.linspace(z[k], z[k] - r.uniform(.5, .9), 8); o.append(tube(np.c_[x_[k] + np.linspace(0, r.choice([-1, 1]) * r.uniform(.15, .4), 8), yf(z2) - .012, z2], np.linspace(.009, .003, 8), 5, 'barkfig').tint(st.pick((.70, .62, .52), (.45, .44, .38), (1, 1, 1))))
    if L == 0:
        fe = [fernlet(st, .30, 60 + i) for i in range(5)]; o += [fe[i % 5].sc(g.uniform(.6, 1.25)).rot('z', g.normal() * 25).mv(g.uniform(-W, W), y0 - .03 + .34 * g.random(), ZB + .06 + .22 * g.random()) for i in range(80)] + [fe[i % 5].sc(.5 + .16 * (i % 3)).mv(x, float(yf(z)) - .01, z) for i, (x, z) in enumerate(((-11.2, .9), (-9.6, 2.7), (-5.1, 1.6), (-3.3, 2.9), (2.6, .7), (4.4, 2.2), (5.3, 2.9), (9.2, 1.2), (10.6, 2.6), (12.1, .5), (-12.2, 2.1), (-10.2, 2.95), (-4.2, .5), (3.4, 3.0), (4.9, 1.2), (9.8, 3.0), (11.5, 1.9)))]
        I = [('FernCluster', g.uniform(-W, W), y0 + .10 + .2 * g.random(), ZB + .2, g.random() * 360, .30 + .15 * g.random()) for _ in range(4)] + [('GrassTuft_A', g.uniform(-W, W), y0 + .02 + .36 * g.random(), ZB + .14 + .20 * g.random(), g.random() * 360, .26 + .24 * g.random()) for i in range(16)] + [('GrassTuft_A', g.uniform(-W, W), g.uniform(-8.2, -5), TZ + .1, g.random() * 360, .5) for _ in range(9)] + [] + [(a_, x, y if x < 0 else 1.6 + (y + 6.5) * .47, z, r_, k_) for a_, x, y, z, r_, k_ in [('FernCluster', s * (W + 1.4 + .6 * g.random()), g.uniform(-6.5, 9.), .5 + g.random(), g.random() * 360, .7 + .5 * g.random()) for s in (-1, -1, 1, 1)]] + [('LeafLitter', x, y, .045, x * 70, .8) for x, y in ((-10.5, -12.6), (4.4, -12.), (11.4, -11.6))]
        if H_: I += [('IvyWall', -10.6, YF + .10, 0, 0, 1.45), ('IvyWall', 3.4, YF + .12, 0, 0, 1.35), ('IvyWall', 10.7, YF + .10, 0, 0, 1.1), ('RootsCreeping', -3.8, YF - 1.0, .06, 30, 1.2), ('LeafLitter', .2, YF - .7, .12, 10, 1.), ('LeafLitter', -7.2, YF - .6, .12, 80, .9)]
        o += growth(st, 0, 0, I)
    q = join(o)
    if H_:                                                                     # the two side tunnels are not lit: they fall to black behind the mouth
        r = np.min([np.maximum(np.abs(q.v[:, 0] - x) - TR - .12, q.v[:, 2] - SPR - TR - .12) for x in (xs[0], xs[2])], 0); q = q.cp(c=q.c * (1 - .93 * sstep(.35, 2.6, q.v[:, 1] - YF) * (r < 0))[:, None])
    return q
# ------------------------------------------------------------------ the great round stupa of Wat Umong
# Read from Commons "Wat Umong (I)" (whole and enlarged):
#  - low round platform with a brick path; its edge is a double row of big standing lotus petals, 0.45 m wide, brown-black
#  - above a sloping plain band and two thin steps, then three drums, each smaller: thin mouldings, a row of small sunken squares, a hollow band that
#    spreads outwards with fine upright flutes, a rounded rim with a string of little petals on top
#  - tall smooth bell with one raised band in its upper third; grey plaster, flaked in places down to the brick
#  - square throat with cornices above and below and a small horn on each corner; round neck with short columns; thick ring; cone of 22 rings
#  - on it a double lotus cup, a smooth bud, and a round cage of iron hoops with a rod
#  - all upper sides black with algae, the hollows ochre where the rain does not reach, black tongues running down from every rim
def dense(pr, d=.10):
    """profile with extra points on long stretches; corners stay sharp"""
    o = []
    for (a, b), (c, e) in zip(pr[:-1], pr[1:]): k = max(1, round(math.hypot(c - a, e - b) / d)); o += [(a + (c - a) * i / k, b + (e - b) * i / k) for i in range(k)]
    return o + [pr[-1]]
def oldstucco(p, st, seed, amt=1., brick=.0, m='umongplaster'):
    """weather of six centuries on plaster: black tops, tongues of algae, ochre hollows, flakes down to the brick"""
    n = normals(p); v = p.v; a = np.arctan2(v[:, 1], v[:, 0]); r = np.hypot(v[:, 0], v[:, 1]); q = np.stack([np.cos(a) * r, np.sin(a) * r, v[:, 2] * .16], 1); t1, t2, t3 = vnoise(q * 1.7, 1, seed, 3), vnoise(v * .8, 1, seed + 1, 3), vnoise(v * 4., 1, seed + 2, 2); up = np.clip(n[:, 2] * 1.25, 0, 1); dn = np.clip(-n[:, 2], 0, 1); k = np.clip(.86 * up ** .8 + (1.05 * np.clip(t1 * 1.7 + .10, 0, 1) + .45 * np.clip(t2 + .15, 0, 1)) * (1 - .60 * dn), 0, .95) * amt; base = np.array(st.pick((1.02, .97, .88), (.80, .84, .74), (1, 1, 1))) * (1 + .10 * t3)[:, None]; oc = np.clip(dn * 1.4 + .25 * np.clip(-t1, 0, 1), 0, 1)[:, None]; c = base * (1 - oc * .5) + oc * .5 * np.array([1.18, .98, .70]) * st.pick(1, .7, 1); c = c * (1 - k[:, None] * np.array([.80, .79, .77])); p = p.cp(c=c)
    if brick: F = np.where(p.f < 0, p.f[:, [2]], p.f); w = vnoise(v * [.62, .62, .9], 1, seed + 5, 3) + .30 * vnoise(v * 3.2, 1, seed + 6, 2); f = (w[F].min(1) > 1 - brick) & (np.abs(n[F][:, :, 2]).max(1) < .72); d = np.zeros(len(v)); d[np.unique(F[f])] = -.03; nh = nz(np.c_[n[:, :2], 0 * a] + 1e-9); mm = np.where(f, mid('brickwall'), p.m); p = p.cp(v=v + nh * d[:, None], m=mm)
    return p
def rimblack(p, st, seed, rims, brick=0., bands=()):
    """old lime on round mouldings: cream-grey where the sun dries it, black growth on every upper side and in tongues under every edge"""
    n = normals(p); v = p.v; a = np.arctan2(v[:, 1], v[:, 0]); r = np.hypot(v[:, 0], v[:, 1]); z = v[:, 2]; R = np.maximum(r, .6); Q = lambda f, s, k=.10, oc=3: vnoise(np.stack([np.cos(a) * R * f, np.sin(a) * R * f, z * f * k], 1), 1, seed + s, oc)
    big, tg, fine, pt = Q(.42, 1, 1.6), Q(1.5, 2), Q(4.2, 3, .06, 2), vnoise(v * 2.6, 1, seed + 4, 3); up = np.clip((n[:, 2] - .25) / .55, 0, 1); dn = np.clip(-n[:, 2], 0, 1); k = up * np.clip(.80 + .5 * pt, .35, 1)
    for ze, Lt in rims: d = ze - z; Lk = Lt * 1.75 * np.clip(.52 + .95 * tg + .60 * fine + .60 * big, .14, 2.2); k = np.maximum(k, (d > -.035) * (1 - sstep(.08, 1.10, d / Lk)) * .94)
    k = np.maximum(k, .74 * np.clip(big * 1.2 + .8 * tg + np.interp(z, [1.0, 1.4, 1.95, 2.1, 3.5, 3.6, 6.9, 7.3], [.30, .10, .10, .52, .52, .30, .26, .06]), 0, 1)); k = np.maximum(k, np.clip((z - 10.) / .6, 0, 1) * np.clip(.26 + .7 * tg, 0, .6)); k = np.where((z < 1.0) & (z > .13), np.maximum(k, .93), k)
    run = np.clip(sstep(.02, .24, tg + .45 * big) + .8 * sstep(.16, .40, fine + .5 * tg), 0, 1); lt = 0 * z; ro = 0 * z; led = up * np.clip(.95 + .35 * pt, .55, 1) * (1 - .65 * sstep(1.44, 1.52, z) * (1 - sstep(1.84, 1.90, z)))
    for z0, z1, am, rn, lg in bands:                                           # each moulding has its own habit: cornices and rolls black, bays between them pale with sharp black runs
        w = sstep(z0 - .015, z0 + .015, z) * (1 - sstep(z1 - .015, z1 + .015, z)); k = k * (1 - w) + w * np.clip(np.maximum(am * (1 + .45 * big + .5 * tg + .3 * fine), rn * run) + .25 * k, 0, .97); lt = lt + w * lg; ro = np.maximum(ro, w * (am >= .5))
    if bands: low = 1 - sstep(6.6, 7.2, z); k = np.maximum(k, led * low); k = np.clip(k * (1 + .38 * ro * low), 0, .98)      # soot lies on every ledge and closes over cornices and rolls
    k = np.clip(k * (1 - .45 * dn * (1 - .85 * ro)) + st.pick(0, .22, 0) * (.6 + tg), 0, 1)[:, None]
    oc = np.clip(dn * 1.2 + .5 * np.clip(-big, 0, 1), 0, 1)[:, None]; gy = np.clip((z - 6.7) / .5, 0, 1)[:, None]; base = (np.array(st.pick((.77, .745, .715), (.85, .87, .74), (1, 1, 1))) * (1 - gy) + gy * np.array(st.pick((.58, .565, .58), (.72, .76, .68), (1, 1, 1)))) * (1 - oc) + oc * np.array(st.pick((.98, .84, .68), (.70, .66, .50), (1, 1, 1))); c = base * (1 + lt)[:, None] * (1 + .14 * pt + .10 * fine)[:, None] * (1 - k) + k * np.array(st.pick((.095, .098, .102), (.10, .115, .085), (.5, .5, .5))) * (1 + .4 * np.clip(pt, -.8, 1))[:, None]; p = p.cp(c=np.clip(c, .02, 1.2))
    if brick: F = np.where(p.f < 0, p.f[:, [2]], p.f); w = vnoise(v * [.62, .62, .9], 1, seed + 5, 3) + .30 * vnoise(v * 3.2, 1, seed + 6, 2); f = (w[F].min(1) > 1 - brick) & (np.abs(n[F][:, :, 2]).max(1) < .72); d = np.zeros(len(v)); d[np.unique(F[f])] = -.03; p = p.cp(v=v + nz(np.c_[n[:, :2], 0 * a] + 1e-9) * d[:, None], m=np.where(f, mid('brickwall'), p.m))
    return p
def petaldark(p, st, seed, amt=1.):
    """the petals at the foot and on the rims: brown-black, ochre only where they bulge"""
    n = normals(p); w = vnoise(p.v * 3.2, 1, seed, 3); o_ = np.clip(st.pick(-.04, .42, 0) + st.pick(1.25, 1.0, 0) * w - .8 * np.clip(n[:, 2], 0, 1), 0, 1)[:, None] * amt; return p.cp(c=p.c * (np.array(st.pick((.115, .100, .088), (.16, .18, .13), (1, 1, 1))) * (1 - o_) + o_ * np.array(st.pick((.96, .86, .72), (.56, .56, .42), (1, 1, 1)))))
def carvedpetal(st, w, h, m='chedilime', nu=17, nv=13):
    """upright lotus petal of a stupa foot: arch with a hint of a point, thick outer rim, a second arch inside it and a swelling boss; foot on z=0, front to -y"""
    if st.lod: nu, nv = 5, 5
    u, v = np.meshgrid(np.sin(np.linspace(-1.25, 1.25, nu)) / math.sin(1.25), 1 - (1 - np.linspace(0, 1, nv)) ** 1.25, indexing='ij'); zc = .46; t = np.clip((v - zc) / (1 - zc), 0, 1); lo = np.clip(1 - v / .26, 0, 1); b = np.maximum(np.clip(1 - t ** 1.9, 0, 1) ** .5, .02) * (1 - .42 * lo ** 2.2); x = w / 2 * u * b
    r = np.sqrt((np.abs(x) / (w / 2)) ** 2 + t ** 2); r = np.maximum(r, np.abs(u) * (v < zc)); r = np.maximum(r, lo ** 1.5); d = .30 * w; bump = lambda c, s_, a: a * np.exp(-((r - c) / s_) ** 2)
    y = -(d * (.34 + .34 * np.clip(1 - r ** 2, 0, 1) ** .6 + .26 * np.exp(-(r / .34) ** 2)) * (.55 + .45 * np.clip(v / .55, 0, 1) ** .8) + bump(.86, .09, .24 * d) - bump(.68, .06, .16 * d) + (bump(.54, .07, .22 * d) - bump(.40, .05, .10 * d)) * sstep(.20, .50, v)); y = np.where((np.abs(u) > .999) | (v > .999) | (v < .001), .02, y)
    return orientto(boxuv(grid(np.stack([x, y, h * v], -1), m)), (0, -1, 0))
def petalrow(st, R, z, w, pitch, h, down=False, gone=0., seed=0, res=(17, 13)):
    """broad petals side by side with narrow ones set back between them"""
    n = round(2 * math.pi * R / pitch); a, b = carvedpetal(st, w, h, nu=res[0], nv=res[1]), carvedpetal(st, w * .68, h * .94, nu=max(7, res[0] - 6), nv=res[1] - 2); a, b = [(p.sc(1, 1, -1).mv(0, 0, h) if down else p) for p in (a, b)]; return [aroundz(a, R, z, n, 0., .05, seed, gone), aroundz(b, R - .07 * w, z, n, 180. / n, .05, seed + 1, gone)]
def lotus(w, h, d, nu=9, nv=9, rim=.012, m='umongplaster'):
    """one standing petal, foot on z=0, bulging to -y"""
    u, v = np.meshgrid(np.linspace(-1, 1, nu), np.linspace(0, 1, nv), indexing='ij'); b = np.sqrt(np.clip(1 - np.clip((v - .42) / .58, 0, 1) ** 2.2, 0, 1)); x = w / 2 * u * np.maximum(b, .02) * (.86 + .14 * np.sin(np.pi * np.clip(v / .5, 0, 1))); y = -d * np.clip(1 - u ** 2, 0, 1) ** .6 * (.35 + .65 * np.sin(np.pi * np.clip(.12 + .80 * v, 0, 1))) - rim * np.exp(-((np.abs(u) - .72) / .13) ** 2); return orientto(boxuv(grid(np.stack([x, y, h * v], -1), m)), (0, -1, 0))
def aroundz(p, r, z, n, a0=0., var=.08, seed=0, gone=0.):
    a = a0 + np.arange(n) * 360. / n; a = a[np.sin(np.radians(a * 3 + 40 * seed)) + .8 * RNG(seed + 7).random(n) < 1.8 - 1.6 * gone] if gone else a; n = len(a); g = RNG(seed); return arr(p, rots('z', a + 90), np.c_[np.cos(np.radians(a)) * r, np.sin(np.radians(a)) * r, np.full(n, z)], 1 + var * (g.random((n, 1)) - .5) * np.ones((n, 3)), np.ones((n, 3)) * (1 + .22 * (g.random((n, 1)) - .5)), g.random((n, 2)) * 2)
@asset('WatUmong_Chedi', UG, 'เจดีย์วัดอุโมงค์', nbox=24)
def uchedi(st):
    H_ = st.k == 'H'; L = st.lod; N = (168, 56, 20)[L]; m = 'chedilime'; o = []; dd = (.075, .35, 9.)[L]; T = lambda pr, n=N: lathe(dense(pr, dd), n, m, cap=False); br = st.pick(.22, .60, 0); wob = lambda p, s, a=.022: p.cp(v=p.v + nz(np.c_[p.v[:, :2], 0 * p.v[:, 0]] + 1e-9) * (a * st.pick(1, 1.7, 0) * vnoise(p.v * .7, 1, s, 2) - st.pick(.075, .11, 0) * np.clip(vnoise(p.v * [1.5, 1.5, 2.6], 1, s + 60, 3) - .10, 0, .6))[:, None] - np.c_[0 * p.v[:, :2], st.pick(.05, .08, 0) * np.clip(vnoise(p.v * [1.7, 1.7, .4], 1, s + 61, 3) - .12, 0, .6)]) if L < 2 else p
    o.append(lathe([(7.36, 0), (7.36, .085), (5.8, .085)] if L == 0 else [(7.36, 0), (7.36, .11), (5.8, .12)], N, 'oldrender' if L else 'concrete', cap=False).tint(st.pick((.40, .35, .29), (.20, .21, .17), (1, 1, 1))))
    if L == 0:                                                                 # worn paving of old bricks laid flat, round and round
        g = RNG(69); C_ = []
        for i in range(10): r = 5.90 + .152 * i; n = round(2 * math.pi * r / .310); a = (np.arange(n) + .5 * (i % 2)) * 2 * math.pi / n; C_.append(np.c_[r * np.cos(a), r * np.sin(a), np.full(n, .098) + .005 * g.normal(size=n), np.degrees(a) + 90 + g.normal(size=n) * 1.2, 2 * math.pi * r / n - .012 - .02 * g.random(n)])
        C_ = np.concatenate(C_); C_ = C_[g.random(len(C_)) > st.pick(.015, .07, 0)]; n = len(C_); vt = np.array([(-.5, -.5, 0), (.5, -.5, 0), (.5, .5, 0), (-.5, .5, 0)], float); u_ = Part(np.r_[vt * [.95, .91, 1], vt - [0, 0, 1]], [[0, 1, 2, 3], [4, 5, 1, 0], [5, 6, 2, 1], [6, 7, 3, 2], [7, 4, 0, 3]], None, mid('gatebrick')); q = boxuv(arr(u_, rots('z', C_[:, 3]) @ rots('x', g.normal(size=n) * .8), C_[:, :3], np.c_[C_[:, 4], np.full(n, .138), np.full(n, .030)])); w = vnoise(C_[:, :3] * .7, 1, 68, 3); t = np.array(st.pick((.60, .72, .60), (.34, .38, .32), (1, 1, 1))) * (.92 + .34 * w + .15 * g.normal(size=n).clip(-1.6, 1.6))[:, None] * (1 - .55 * (g.random((n, 1)) < .12)); o.append(q.cp(uv=q.uv + np.repeat(g.random((n, 2)) * 3, 5, 0)[:, None], c=np.repeat(np.clip(t, .06, 1.2), 8, 0)))
    B = [wob(T([(6.02, .08), (6.02, .14), (5.84, .17), (5.84, .985), (5.95, .995), (5.98, 1.03), (5.97, 1.08), (5.90, 1.11), (5.36, 1.15), (5.34, 1.28), (5.17, 1.30), (5.15, 1.43), (5.03, 1.46), (4.80, 1.60), (4.60, 1.74), (4.46, 1.86), (4.34, 1.91)]), 1)]
    if L < 2: B += petalrow(st, 5.87, .135, .41, .545, .385, True, 0, 2) + petalrow(st, 5.89, .485, .43, .545, .505, False, 0, 4, (19, 15))
    bands = [(1.0, 1.16, .50, 0, 0), (1.27, 1.31, .75, 0, 0), (1.42, 1.48, .75, 0, 0), (1.50, 1.86, .06, .55, .22)]; ring_ = B[1:]; B = B[:1]; sq = []; lip = []; rims = [(1.10, .10), (1.29, .12), (1.45, .12), (1.90, .16)]
    for i, (r, R, za, zc) in enumerate(((4.16, 4.55, 1.90, 3.50), (3.42, 3.67, 3.51, 5.08), (2.54, 2.81, 5.09, 6.44))):      # three round storeys: upright wall with a roll below and above a band of panels, only the head flares out
        H = zc - za; e = H / 1.6; fl = R - r; q = lambda a, b: (r + a, za + b * H); p = [q(.13, 0), q(.18, .03), q(.19, .065), q(.15, .10), q(.06, .115), q(.05, .135), q(.0, .15), q(-.01, .24), q(0, .335), q(.05, .35), q(.09, .375), q(.105, .405), q(.08, .435), q(.02, .45), q(.0, .475), q(-.005, .53), q(.02, .60), q(.40 * fl, .66), q(.60 * fl, .69), q(.60 * fl, .715), q(.90 * fl, .735), q(fl, .765), q(fl + .015, .82), q(.95 * fl, .855), q(.76 * fl, .865), q(.76 * fl, .975), q(.94 * fl, .985), q(.94 * fl, 1.0), (max(.1, ((3.42, 2.54, 2.54)[i] + .12)), zc + .012)]
        B.append(wob(T(p, (240, 72, 20)[L]), 10 + i, .016)); b_ = lambda *q: [(za + q0 * H, za + q1 * H, *r_) for q0, q1, *r_ in q]; bands += b_((.0, .115, (.62, .50, .60)[i], .5, 0), (.125, .335, .14, .62, .22), (.345, .455, (.74, .55, .60)[i], .4, 0), (.465, .70, .05, (.98, .80, .85)[i], .42), (.70, .86, (.84, .72, .84)[i], .5, 0), (.86, 1.01, .80, 0, 0)); rims += [(za + .985 * H, .06), (za + .855 * H, .30 * e), (za + .69 * H, .42 * e), (za + .44 * H, .20 * e), (za + .10 * H, .10)]
        if L < 2:
            lip += petalrow(st, R - .24 * fl + .035, za + .868 * H, .150 * e ** .5, .205 * e ** .5, .112 * H, False, st.pick(.06, .40, 0), 20 + 3 * i, (9, 8)); n = round(2 * math.pi * r / .42)
            fr = join([box(.22, .03, .034, .005, m).mv(0, 0, s * .092) for s in (-1, 1)] + [box(.034, .03, .150, .005, m).mv(s * .093, 0, 0) for s in (-1, 1)]) if L == 0 else box(.22, .03, .22, 0, m); sq += [aroundz(fr, r - .002, za + .242 * H, n, 3., .04, 30 + i).tint(st.pick((.68, .63, .57), (.80, .82, .68), (1, 1, 1)))] + ([aroundz(box(.152, .008, .150, 0, m), r - .008, za + .242 * H, n, 3., 0, 40 + i).tint(st.pick((.27, .245, .22), (.35, .37, .30), (1, 1, 1)))] if L == 0 else [])
    B.append(wob(T([(2.70, 6.43), (2.66, 6.50), (2.60, 6.53), (2.44, 6.55), (2.42, 6.66), (2.47, 6.70), (2.49, 6.76), (2.44, 6.83), (2.26, 6.87), (2.15, 6.92)]), 14)); rims += [(6.54, .10), (6.84, .14)]; bands += [(6.42, 6.93, .70, .5, 0), (6.93, 9.95, .10, .74, .05)]
    zb = 6.90; bl = [(2.12, 0), (2.09, .16), (2.05, .55), (2.0, 1.10), (1.93, 1.62), (1.97, 1.65), (2.01, 1.72), (1.98, 1.80), (1.88, 1.84), (1.82, 2.10), (1.70, 2.46), (1.52, 2.78), (1.28, 3.0), (1.0, 3.10)]; rims += [(zb + 1.72, .60), (zb + 3.0, .70)]; B.append(wob(T([(r, zb + h) for r, h in bl]), 5, .022)); z = zb + 3.0
    # square throat, corners horned
    sqr = lambda pr: loft([(a * .785, z + h) for a, h in pr], 'square', b=.024, m=m, r=.010, cap=True); B.append(sqr([(1.36, 0), (1.36, .08), (1.26, .125), (1.18, .19), (1.10, .235), (1.10, .58), (1.16, .625), (1.26, .69), (1.38, .745), (1.38, .82), (1.44, .855), (1.44, .91), (1.30, .955)]))
    if L < 2: B += [K.leaf(.30, .17, .14, m, .25, .5).rot('x', 12).rot('z', 45 + 90 * i).mv(sx * 1.07, sy * 1.07, z_) for z_ in (z + .88, z + .05) for i, (sx, sy) in enumerate(((1, -1), (1, 1), (-1, 1), (-1, -1)))]
    z += .94; B.append(lathe(dense([(.76, z), (.76, z + .46)], dd), st.n(48, 14), m, cap=False)); n = 16
    if L < 2: B.append(aroundz(lathe([(.065, 0), (.065, .045), (.046, .07), (.052, .22), (.044, .35), (.065, .39), (.070, .44)], 10 if L == 0 else 5, m, cap=False), .82, z, n, 0, 0, 50))
    z += .42; n2 = st.n(64, 14); B.append(lathe(dense([(.74, z), (1.00, z + .05), (1.13, z + .13), (1.15, z + .26), (1.06, z + .34), (.96, z + .37)], dd), n2, m, cap=False)); z += .36; hs = 3.60; k = 27 if L == 0 else 11; R0, R1 = .93, .40; pr = []
    if L < 2:
        for i in range(k): t0, t1 = i / k, (i + 1) / k; r = R0 + (R1 - R0) * (t0 ** .74); h = hs / k; pr += [(r - .045 * (1 - .4 * t0), z + hs * t0 + .004), (r, z + hs * t0 + h * .22), (r + .006, z + hs * t0 + h * .5), (r - .010, z + hs * t0 + h * .80), (r - .045 * (1 - .4 * t0), z + hs * t1 - .004)]
    else: pr = [(R0, z), (R1, z + hs)]
    B.append(lathe(pr, n2, m, cap=False)); z += hs
    B.append(lathe(dense([(.38, z), (.47, z + .06), (.47, z + .12), (.40, z + .20), (.41, z + .40), (.47, z + .52), (.45, z + .60), (.36, z + .66), (.40, z + .80), (.41, z + .95), (.34, z + 1.02)], dd), st.n(40, 10), m, cap=False)); B += [aroundz(lotus(.13, .26, .05, 5, 5, .004), .42, z + .20, 20, 0, .08, 60), aroundz(lotus(.13, .28, .05, 5, 5, .004).rot('x', 180), .44, z + .90, 20, 9, .08, 61)] if L == 0 else []
    z += 1.0; B.append(lathe(dense([(.33, z), (.345, z + .12), (.33, z + .35), (.26, z + .70), (.17, z + 1.02), (.12, z + 1.16), (.17, z + 1.22), (.18, z + 1.32), (.11, z + 1.42), (.0, z + 1.46)], dd), st.n(32, 9), m, cap=False)); z += 1.42
    rims += [(zb + 3.85, .22), (zb + 3.62, .16), (zb + 4.68, .22), (zb + 4.6, .12)]; o.append(rimblack(join(B), st, 70, rims, br, bands if st.k == 'N' else ())); o += [petaldark(join(q), st, 90 + i, t) for i, (q, t) in enumerate(((ring_, 1.), (lip, .42))) if q]; o.append(join(sq)) if sq else None
    ir = lambda p: p.tint(st.pick((.26, .22, .20), (.30, .20, .14), (1, 1, 1)))
    o.append(ir(cyl(.022, .012, 1.55, 6, 0, 'metal').mv(0, 0, z - .1)))
    if L < 2:
        q = np.linspace(0, 2 * np.pi, 25 if L == 0 else 11)
        for i, (r, h) in enumerate(((.20, .06), (.36, .22), (.42, .42), (.38, .62), (.24, .80))): o.append(ir(tube(np.c_[np.cos(q) * r, np.sin(q) * r, np.full(len(q), z + h - .30)], .011, 5 if L == 0 else 3, 'metal')))
        for a in np.arange(10 if L == 0 else 5) * (36 if L == 0 else 72): c, s = math.cos(math.radians(a)), math.sin(math.radians(a)); o.append(ir(tube([(c * r, s * r, z + h - .30) for r, h in ((.02, .0), (.20, .06), (.36, .22), (.42, .42), (.38, .62), (.24, .80), (.02, .92))], .009, 5 if L == 0 else 3, 'metal')))
        o.append(ir(lathe([(0, 0), (.05, .03), (.06, .08), (.03, .13), (0, .20)], 10, 'metal').mv(0, 0, z + 1.38)))
    if L == 0:
        g = RNG(77); I = [('GrassTuft_A', math.cos(a) * r, math.sin(a) * r, zz, a * 57, sc * (.7 + .6 * g.random())) for a, r, zz, sc in [(g.random() * 6.28, *((5.24, 1.28, .30), (4.0, 3.50, .24), (3.1, 5.08, .22), (5.6, 1.11, .32))[int(g.integers(4))]) for _ in range(st.pick(9, 46, 0))]]
        if H_: I += [('FernCluster', math.cos(a) * r, math.sin(a) * r, zz, a * 57, .42) for a, r, zz in ((-1.9, 4.0, 3.50), (.6, 3.1, 5.08), (2.8, 5.25, 1.28), (-.6, 5.25, 1.28), (4.2, 3.1, 5.08))] + [('IvyWall', -.9, -4.42, 1.9, 0, .85), ('LeafLitter', 2.0, -6.4, .12, 0, 1.), ('LeafLitter', -4.6, -4.8, .12, 90, 1.)]
        o += growth(st, 0, 0, I)
    return lamps(st, join(o), [(r_ * math.sin(a_), -r_ * math.cos(a_), 1.6) for r_ in (5.70,) for a_ in np.radians((-34, -29, -24.5, -19.5, -15))], (5.72 * math.sin(math.radians(-22)), -5.72 * math.cos(math.radians(-22)), .16, 7, 1.6))
# ------------------------------------------------------------------ temple kit: wall, great gate, bells, gallery
def moldp(poly, pr, m='limeclean', ch=.014, top=True, dd=0, du=0):
    """moulded block on a right-angled plan: poly = corners anticlockwise, pr = (offset, z) from the foot up; outer corners carry a small chamfer"""
    P = np.array(poly, float); e = nz(np.roll(P, -1, 0) - P); no = np.c_[e[:, 1], -e[:, 0]]; pe = np.roll(e, 1, 0); d = np.roll(no, 1, 0) + no; cv = pe[:, 0] * e[:, 1] - pe[:, 1] * e[:, 0] > 0; pr = dense(pr, dd) if dd else pr; R = []
    for o, z in pr:
        Q = P + d * o; r = []
        for i in range(len(P)): r += [(*(Q[i] - pe[i] * ch), z), (*(Q[i] + e[i] * ch), z)] if cv[i] and ch else [(*Q[i], z)]
        R.append(r + r[:1])
    R = np.array(R)
    if du: R = np.concatenate([R[:, j:j + 1] + (R[:, j + 1:j + 2] - R[:, j:j + 1]) * (np.arange(q) / q)[None, :, None] for j in range(R.shape[1] - 1) for q in [max(1, math.ceil(np.linalg.norm(R[0, j + 1] - R[0, j]) / du))]] + [R[:, -1:]], 1)
    g = grid(R, m); f = g.f; a = g.v[f[:, 2]] - g.v[f[:, 0]]; b = g.v[f[:, 3]] - g.v[f[:, 1]]; n = np.cross(a, b); k = len(R[0]) - 1; o_ = np.repeat(np.tile(np.concatenate([[0], np.arange(1, k)]), 1)[None], len(R) - 1, 0).ravel(); mid_ = (R[:-1, :-1] + R[1:, 1:]) / 2; ed = R[:-1, 1:] - R[:-1, :-1]; want = np.stack([ed[..., 1], -ed[..., 0], 0 * ed[..., 0]], -1).reshape(-1, 3); g = g.flip() if (n * want).sum() < 0 else g; o = [boxuv(g)]
    if top: c = R[-1][:-1]; q = np.r_[c, c.mean(0)[None]]; j = len(c); t = Part(q, [[i, (i + 1) % j, j, -1] for i in range(j)], None, mid(m)); o.append(orientto(boxuv(t), (0, 0, 1)))
    return join(o)
def antefix(st, poly, off, z, h=.17, pitch=.17, seed=0, gone=None):
    """row of small upright leaves along a ledge, larger at the corners, some broken off"""
    if st.lod > 1: return Part()
    g = RNG(seed + 300); P = np.array(poly, float); e = nz(np.roll(P, -1, 0) - P); no = np.c_[e[:, 1], -e[:, 0]]; pe = np.roll(e, 1, 0); d = np.roll(no, 1, 0) + no; Q = P + d * off; cv = pe[:, 0] * e[:, 1] - pe[:, 1] * e[:, 0] > 0; C, A, S = [], [], []; gone = st.pick(.20, .34, 0) if gone is None else gone
    for i in range(len(P)):
        a, b = Q[i], Q[(i + 1) % len(P)]; l = np.linalg.norm(b - a); n = int((l - .10) / pitch); th = math.degrees(math.atan2(no[i][0], -no[i][1]))
        for j in range(n): C.append(a + (b - a) * (j + .5) / n); A.append(th); S.append(g.uniform(.72, 1.12))
        if cv[i]: q = nz(d[i:i + 1])[0]; C.append(Q[i] - q * .05); A.append(math.degrees(math.atan2(q[0], -q[1]))); S.append(1.55)
    C, A, S = np.array(C), np.array(A), np.array(S); k = g.random(len(C)) > gone * np.where(S > 1.3, .5, 1); C, A, S = C[k], A[k], S[k]; n = len(C); w, t = .62 * h, .28 * h
    o_ = np.array([(-w / 2, 0, 0), (-w * .56, 0, h * .42), (0, .0, h), (w * .56, 0, h * .42), (w / 2, 0, 0)]); V = np.r_[o_, [(0, -t, 0), (0, -t * 1.05, h * .40)]]; lf = orientto(Part(V, [[6, 5, 4, -1], [6, 4, 3, -1], [6, 3, 2, -1], [6, 2, 1, -1], [6, 1, 0, -1], [6, 0, 5, -1]], None, mid('limeclean')), (0, -1, 0)) + orientto(Part(o_, [[0, 1, 2, -1], [0, 2, 3, -1], [0, 3, 4, -1]], None, mid('limeclean')), (0, 1, 0))
    return boxuv(arr(lf, rots('z', A + g.normal(size=n) * 7) @ rots('x', g.normal(size=n) * 7 + 4), np.c_[C, np.full(n, z - .012)], np.c_[S * g.uniform(.85, 1.1, n), S, S * g.uniform(.75, 1.15, n)], np.ones((n, 3)) * g.uniform(.45, 1.0, (n, 1))))
def lapped(st, poly, o0, z0, o1, z1, n, dd=.2, du=.16, ribs=True):
    """stone-grey roof slope of small lapped courses, ribs on the hips"""
    m_ = st.pick('limeclean', 'rainlime', 'limeclean')
    if st.lod: return moldp(poly, [(o0, z0), (o1, z1)], m_, 0)
    pr = []
    for i in range(n): a, b = i / n, (i + 1) / n; q = lambda t: (o0 + (o1 - o0) * t, z0 + (z1 - z0) * (t ** .92)); (oa, za), (ob, zb) = q(a), q(b); pr += [(oa, za), (oa - .004, za + min(.034, (zb - za) * .6))]
    pr.append((o1, z1)); r = [moldp(poly, pr, m_, .0, du=du)]; p = r[0]; v = p.v; w = vnoise(v * [1.6, 1.6, 2.2], 1, int(z0 * 100), 3); r[0] = p.cp(v=v - np.c_[0 * w, 0 * w, .030 * np.clip(w - .12, 0, .6)])
    if ribs:
        P = np.array(poly, float); e = nz(np.roll(P, -1, 0) - P); no = np.c_[e[:, 1], -e[:, 0]]; pe = np.roll(e, 1, 0); d = np.roll(no, 1, 0) + no; cv = pe[:, 0] * e[:, 1] - pe[:, 1] * e[:, 0] > 0
        r += [tube([(*(P[i] + d[i] * (o0 - .01)), z0 + .03), (*(P[i] + d[i] * (o0 + o1) / 2), z0 + (z1 - z0) * .53 + .02), (*(P[i] + d[i] * o1), z1 + .02)], .042, 6, m_) for i in range(len(P)) if cv[i]]
    r = join(r); w = vnoise(r.v * 1.5, 1, 77, 3) * .8 + vnoise(r.v * 6, 1, 78, 2) * .7; k = np.clip(st.pick(.36, .40, 0) + st.pick(1.45, 1.2, 0) * w + st.pick(.5, 0, 0) * vnoise(r.v * [14, 14, 5], 1, 79, 2), 0, 1)[:, None]; return r.cp(c=np.array(st.pick((.90, .86, .76), (.50, .52, .42), (1, 1, 1))) * (1 - k) + k * np.array(st.pick((.135, .128, .108), (.12, .135, .095), (1, 1, 1))))
def pilaster(w, h, d, m='limeclean'):
    """flat attached pilaster with moulded foot and head; stands on z=0, middle of its depth at y=0"""
    b = lambda a, c, t, z: box(w + a, d + c, t, .005, m, True).mv(0, 0, z); return join([b(0, 0, h, 0), b(.09, .07, .10, 0), b(.06, .045, .05, .10), b(.03, .02, .03, .15), b(.03, .02, .03, h - .22), b(.05, .04, .035, h - .16), b(.08, .065, .04, h - .115), b(.11, .09, .06, h - .06)])
def gateage(p, st, seed, rims):
    """hundred years old limewash: cream walls, every ledge grey-black, tongues of black under the cornices, dirt at the foot"""
    n = normals(p); v = p.v; z = v[:, 2]; fr = np.abs(n[:, 1]) >= np.abs(n[:, 0]); u = np.where(fr, v[:, 0], v[:, 1] + 20.); Q = lambda f, g_, s, oc=3: vnoise(np.c_[u * f, z * f * g_, fr * 7.], 1, seed + s, oc); a, b, c_ = Q(1.3, .25, 1), Q(4.5, .07, 2), Q(12., .05, 3, 2); w, fi = vnoise(v * .8, 1, seed + 4, 3), vnoise(v * 7, 1, seed + 5, 2)
    up = np.clip((n[:, 2] - .15) / .5, 0, 1); k = up * np.clip(.74 + .55 * w + .35 * fi, .30, .95)
    for ze, Lt, am in rims: d = ze - z; Lk = Lt * np.clip(.45 + 1.1 * a + .95 * b + .45 * c_, .03, 2.2); k = np.maximum(k, am * (d > -.03) * (1 - sstep(.15, 1.05, d / Lk)))
    k = np.maximum(k, .62 * np.clip(1 - z / .55, 0, 1) * np.clip(.6 + 1.2 * w + .5 * fi, 0, 1)); k = np.maximum(k, np.clip(w * 1.3 + b * .5 - .32, 0, st.pick(.35, .8, 0))); k = np.clip(k + st.pick(0, .26, 0) * (.7 + a), 0, .95)[:, None]
    base = np.array(st.pick((1.0, .945, .82), (.80, .82, .72), (1, 1, 1))) * (1 + .05 * fi + .07 * w)[:, None]; return p.cp(c=p.c * (base * (1 - k) + k * np.array(st.pick((.135, .125, .105), (.10, .115, .080), (1, 1, 1)))))
def rpoly(hx, hy, bays=()):
    """rectangle with centred projections; bays = (half width on the front, projection) from wide to narrow, front and back; the same on the short sides at 0.6 of it"""
    q = [(-hx, -hy)]; y = hy
    for w, p in bays: q += [(-w, -y), (-w, -y - p)]; y += p
    q += [(-a, b) for a, b in q[::-1]]; return q + [(-a, -b) for a, b in q]
def flake(p, st, seed, br, d=.02, m='brickwall'):
    """plaster gone in patches; the brick behind lies deeper"""
    F = np.where(p.f < 0, p.f[:, [2]], p.f); v = p.v; n = normals(p); w = vnoise(v * [.62, .62, .9], 1, seed + 5, 3) + .30 * vnoise(v * 3.2, 1, seed + 6, 2); f = (w[F].min(1) > 1 - br) & (np.abs(n[F][:, :, 2]).max(1) < .72); q = np.zeros(len(v)); q[np.unique(F[f])] = -d; return p.cp(v=v + n * q[:, None], m=np.where(f, mid(m), p.m))
def limeage(p, st, seed, dirt=1., br=None):
    """limewash: clean, faint rain marks; dust and lichen only where rain stands. Left alone: green-black runs, brick showing"""
    n = normals(p); v = p.v; up = np.clip(n[:, 2] * 1.2, 0, 1) ** .8; t1, t2, t3 = vnoise(v * [2.6, 2.6, .30], 1, seed, 3), vnoise(v * 1.1, 1, seed + 1, 3), vnoise(v * 5, 1, seed + 2, 2); k = np.clip(st.pick(.50, .95, 0) * up * (.75 + .6 * t2) + st.pick(.10, .75, 0) * np.clip(t1 * 1.6 + st.pick(0, .12, 0), 0, 1) + st.pick(.05, .35, 0) * np.clip(t2, 0, 1), 0, .92) * dirt; c = np.array(st.pick((1.05, 1.04, 1.0), (.86, .87, .78), (1, 1, 1))) * (1 + .03 * t3)[:, None] * (1 - k[:, None] * np.array(st.pick((.66, .67, .70), (.78, .72, .80), (0, 0, 0)))); p = p.cp(c=c * p.c if p.c is not None else c); br = st.pick(0, .50, 0) if br is None else br; return flake(p, st, seed, br) if br else p
def fret(P, w, d, m='gilt'):
    """flat cut-out strip along a path in the x-z plane, thickness d, front to -y"""
    P = np.array(P, float); T = nz(np.gradient(P, axis=0)); N = np.c_[-T[:, 1], T[:, 0]]; w = np.broadcast_to(w, len(P))[:, None] / 2; A, B = P + N * w, P - N * w; f = lambda Q, y: np.c_[Q[:, 0], np.full(len(Q), y), Q[:, 1]]; R = np.stack([f(A, -d / 2), f(B, -d / 2), f(B, d / 2), f(A, d / 2), f(A, -d / 2)], 1); p = Part(R.reshape(-1, 3), [[i * 5 + j, i * 5 + j + 1, i * 5 + j + 6, i * 5 + j + 5] for i in range(len(P) - 1) for j in range(4)], None, mid(m)); a, b = p.v[p.f[:, 2]] - p.v[p.f[:, 0]], p.v[p.f[:, 3]] - p.v[p.f[:, 1]]; n = np.cross(a, b)[::4]; return boxuv(p.flip() if n[:, 1].sum() > 0 else p)
def curl(c, r, a0, a1, n=12, end=.25):
    """spiral path from radius r to end * r round c, angles in degrees"""
    t = np.linspace(0, 1, n); a = np.radians(a0 + (a1 - a0) * t); q = r * (1 - (1 - end) * t); return np.c_[c[0] + np.cos(a) * q, c[1] + np.sin(a) * q]
def lawwheel(st, m='limeclean'):
    """pierced stucco finial of temple walls, 0.62 m high: a wheel of eight spokes in a beaded ring, round it a leaf frame that runs up to a point;
    below, the frame narrows to a neck with two scrolls and spreads again to a wide foot"""
    L = st.lod; na, zc = (32, 14)[L > 0], .365; a = np.linspace(-np.pi / 2, 1.5 * np.pi, na + 1); up = np.abs(((a - np.pi / 2 + np.pi) % (2 * np.pi)) - np.pi); ro = .196 + .078 * np.exp(-(up / .22) ** 1.35) + (.007 * (np.arange(na + 1) % 2) if L == 0 else 0); ri = np.full(na + 1, .148); d = .030
    def ringof(ri, ro, d, e=.010):
        sec = lambda r0, r1: [(r0, -d + e), (r0 + e, -d), (r1 - e, -d), (r1, -d + e), (r1, d - e), (r1 - e, d), (r0 + e, d), (r0, d - e), (r0, -d + e)] if L == 0 else [(r0, -d), (r1, -d), (r1, d), (r0, d), (r0, -d)]
        R = np.array([[(math.cos(q) * r, y, zc + math.sin(q) * r) for r, y in sec(i, o)] for q, i, o in zip(a, ri, ro)]); g = grid(R, m); f = g.f; n = np.cross(g.v[f[:, 2]] - g.v[f[:, 0]], g.v[f[:, 3]] - g.v[f[:, 1]]); fr = g.v[f].mean(1); return boxuv(g if (n[:, 1] * np.sign(fr[:, 1]) * (np.abs(fr[:, 1]) > d * .8)).sum() > 0 else g.flip())
    o = [ringof(ri, ro, d)]; k = 16 if L == 0 else 8; o.append(ringof(np.full(na + 1, .104), np.full(na + 1, .126), d * .72, .005)); q = np.arange(k) * 2 * np.pi / k; bd = box(.036, .034, .036, 0, m).rot('y', 45); o.append(arr(bd, None, np.c_[np.cos(q) * .137, 0 * q, zc + np.sin(q) * .137]))
    sp = prism([(-.017, .034), (.017, .034), (.010, .070), (.013, .108), (-.013, .108), (-.010, .070)], .034, .003 if L == 0 else 0, m); o += [sp.rot('y', 45. * i).mv(0, 0, zc) for i in range(8)] + [cyl(.040, .036, .060, 14 if L == 0 else 6, .008, m).mv(0, 0, -.030).rot('x', 90).mv(0, 0, zc)]
    o += [box(.34, .095, .050, .008, m, True), box(.29, .080, .030, .008, m, True).mv(0, 0, .048), prism([(-.135, .075), (.135, .075), (.100, .110), (.088, .145), (.105, .200), (-.105, .200), (-.088, .145), (-.100, .110)], .056, .008 if L == 0 else 0, m)]
    if L == 0:
        for e in (-1, 1): t = np.linspace(0, 1, 14); ph = np.radians(250 - 420 * t); r = .046 * (1 - .70 * t); P = np.c_[e * (.128 + r * np.cos(ph)), np.zeros(14), .122 + r * np.sin(ph)]; o.append(tube(P, np.linspace(.016, .010, 14), 6, m)); o.append(K.leaf(.12, .06, .030, m, e * .5, .5, 5).rot('y', e * 28).mv(e * .098, 0, .150))
        for y_ in (-1, 1): o.append(K.leaf(.115, .080, .020, m, 0, .5, 6).rot('z', 0 if y_ < 0 else 180).mv(0, y_ * .022, .070)); o.append(K.leaf(.085, .060, .018, m, 0, .5, 5).rot('z', 0 if y_ < 0 else 180).mv(0, y_ * .024, zc + .172))
    return join(o)
_LW = {}
def lwheel(st): k = (st.k, min(st.lod, 1)); _LW[k] = _LW.get(k) or lawwheel(st); return _LW[k]
TK = 'Temple kit'
# Read from Commons "Chang Moi ... panoramio (72)" (temple wall in Chang Moi, in the sun):
#  - white wall about 1.55 m high, 0.35 m thick: rough plain plaster below, a double rounded string course at three fifths, a smooth frieze, then a stepped cornice
#  - flat pilaster 0.42 m wide every 4 m; all mouldings break forward round it
#  - on the coping, free-standing and half a metre apart, white pierced finials: a wheel of eight spokes in a leaf-shaped frame on a stem, 0.58 m high
#  - cream white, thin grey rain lines, dust along the foot, a few hairline patches of new plaster
@asset('TempleWall', TK, 'กำแพงวัด ช่วง 4 เมตร', nbox=6)
def twall2(st):
    m = 'limeclean'; L = st.lod; H_ = st.k == 'H'; pr = [(0, 0), (0, .80), (.030, .825), (.040, .855), (.028, .878), (.028, .888), (.042, .905), (.038, .940), (.006, .965), (.006, 1.125), (.022, 1.140), (.040, 1.165), (.040, 1.185), (.030, 1.197), (.030, 1.207), (.066, 1.232), (.070, 1.268), (.056, 1.285), (.056, 1.515), (.044, 1.54)]; pr = pr if L < 2 else [(0, 0), (0, .80), (.04, .86), (.04, .94), (0, .965), (0, 1.13), (.068, 1.24), (.056, 1.515), (.044, 1.54)]; hy = .165; X = np.linspace(-2, 2, (33, 9, 2)[L]); pd = dense(pr, (.12, .5, 9)[L]); o = []
    for s in (-1, 1):
        P = np.array([[(x, s * (hy + q + (.007 * vnoise(np.array([[x * 1.6, s * 3., z * 1.6]]), 1, 4, 3)[0] * (1 - (abs(x) / 2) ** 6) if q == 0 and z < .9 and L == 0 else 0)), z) for q, z in pd] for x in X]); o.append(orientto(boxuv(grid(P, m)), (0, s, 0)))
    T = np.array([[(x, y, z) for y, z in ((-hy - .044, 1.54), (0, 1.565), (hy + .044, 1.54))] for x in X]); o.append(orientto(boxuv(grid(T, m)), (0, 0, 1)))
    for s in (-1, 1): c = np.array([(s * 2., -hy - q, z) for q, z in pr] + [(s * 2., 0, 1.565)] + [(s * 2., hy + q, z) for q, z in pr[::-1]]); n = len(c); c = np.r_[c, [[s * 2., 0, .7]]]; o.append(orientto(boxuv(Part(c, [[i, (i + 1) % n, n, -1] for i in range(n)], None, mid(m))), (s, 0, 0)))
    o.append(moldp([(-.21, -hy - .045), (.21, -hy - .045), (.21, hy + .045), (-.21, hy + .045)], [(.03, 0), (.03, .10), (.0, .13)] + pr[1:], m, .010, dd=(.15, 0, 0)[L])); g = RNG(31); lw = []
    if L < 2:
        for i, x in enumerate(np.arange(8) * .5 - 1.75):
            z = 1.556 if abs(x) > .3 else 1.556
            if H_ and i in (2, 6): lw.append(lwheel(st).rot('x', 86).rot('z', 40 + 90 * i).mv(x + .2, -.75 - .1 * i / 6, .03)) if i == 2 else 0; continue
            lw.append(lwheel(st).sc(1, 1, .97 + .04 * g.random()).rot('y', g.normal() * st.pick(.4, 3.5, 0)).rot('z', g.normal() * st.pick(.8, 5, 0)).mv(x, 0, z))
    b = join(o); b = limeage(b, st, 5); q = limeage(join(lw), st, 9, st.pick(.8, 1., 0), 0) if lw else Part(); z = b.v[:, 2]; b = b.cp(c=b.c * (1 - np.clip(1 - z / .16, 0, 1)[:, None] * np.array(st.pick((.16, .19, .25), (.45, .42, .5), (0, 0, 0))))); o = [b, q]
    if L == 0: o += growth(st, 0, 0, [('GrassTuft_B', g.uniform(-1.9, 1.9), s * .30, 0, 77 * i, .30) for i, s in enumerate((1, -1, 1))] if not H_ else [('IvyWall', -1.1, -.17, .0, 0, .52), ('GrassTuft_A', 1.2, -.36, 0, 30, .6), ('GrassTuft_A', -.5, .38, 0, 80, .5), ('FernCluster', 1.7, .34, 0, 10, .4), ('MossPatch', .9, -.45, 0, 20, .5)])
    return lamps(st, join(o), [(.02, -hy - .02, 1.7)])
# Read from Commons "วัดสวนดอก 2016", "Chmaiwsuandok050611c", "Ancient gate of Suandok temple" (Sum Khong of Wat Suan Dok, the best kept in the town; people in the doorway give the scale):
#  - white all over, 9.6 m wide, about 16 m to the tips of its three spires; low plinth, then heavy base mouldings
#  - each side of the opening a block whose corners step back twice; a deep stepped cornice at 5 m
#  - round-pointed arch 2.6 m wide; round it a broad band of stucco scrolls with a raised rim, whose ends curl outwards into two big volutes; its tip rises over the cornice
#  - above, sloping white roofs grey with lichen carry a second lower storey, then a slim central tower with pilasters and small arched niches, three shrinking storeys, a needle
#  - on the shoulders left and right two small towers of the same shape; all three end in thin gilded umbrellas
#  - tops of ledges and roof slopes spotted grey-black, small ferns in the joints, walls clean limewash
def goldtip(st, h, n=5):
    L = st.lod; o = [cyl(.022 * h / 1.6, .008, h, 6, 0, 'gilt')]
    for i in range(n if L < 2 else 1): t = i / n; r = h * (.105 - .075 * t); z = h * (.10 + .62 * t); o.append(lathe([(r, z - .016 * h), (r * 1.04, z), (r * .55, z + .045 * h), (.012, z + .075 * h)], (16, 8, 5)[L], 'gilt', cap=False))
    return join(o).tint(st.pick((.62, .54, .42), (.40, .35, .27), (1, 1, 1)))
def turret(st, hx, hy, z, tiers, needle, tip, m='limeclean', bay=.55, dd=0):
    """square tower of shrinking storeys: tiers = (half width factor, height); returns part and top height"""
    o = []; rich = st.lod == 0; hz = z
    for i, (f, h) in enumerate(tiers):
        a, b = hx * f, hy * f; e = min(1., f + .15) * hx; q = lambda u, v: (u * e, z + v * h); nx = tiers[i + 1][0] if i + 1 < len(tiers) else f * .72; P = rpoly(a * .86, b * .86, [(a * bay, a * .14)]) if st.lod < 2 else rpoly(a, b)
        o.append(moldp(P, ([q(.12, 0), q(.12, .04), q(.09, .05), q(.09, .075), q(.05, .09), q(.05, .105), q(.02, .12), q(0, .14), q(0, .48), q(.03, .495), q(.03, .52), q(.012, .53), q(.012, .55), q(.05, .57), q(.05, .60), q(.08, .62), q(.08, .65), q(.12, .68), q(.12, .715), q(.155, .74), q(.155, .77), q(.19, .79), q(.19, .85), q(.15, .86)] if rich else [q(.10, 0), q(.10, .06), q(.0, .13), q(0, .52), q(.12, .67), q(.18, .75), q(.18, .80), (-(f - nx) * hx, z + h * 1.02)]) if st.lod < 2 else [q(0, 0), q(0, .6), q(.18, .76), (-(f - nx) * hx, z + h)], m, .010 if rich else 0, dd=dd, du=(.13, .4, 0)[st.lod])); o += [lapped(st, P, q(.17, 0)[0], z + .858 * h, -(f - nx) * hx, z + h * 1.02, 3, ribs=False)] if rich else []
        if st.lod < 2: o += [antefix(st, P, q(.165, 0)[0], z + .858 * h, .15 if hx > 1 else .115, .15 if hx > 1 else .12, int(hx * 10) + i)]
        z += h
    r = tiers[-1][0] * hx * .70; h = needle; k = (24, 10, 6)[st.lod]; o.append(lathe([(r, z - .06), (r * 1.08, z + .05 * h), (r * .92, z + .08 * h), (r * .72, z + .10 * h), (r * .78, z + .13 * h), (r * .62, z + .17 * h), (r * .50, z + .20 * h), (r * .55, z + .23 * h), (r * .42, z + .28 * h), (r * .34, z + .36 * h), (r * .38, z + .385 * h), (r * .28, z + .42 * h), (r * .20, z + .72 * h), (r * .25, z + .75 * h), (r * .13, z + 1.0 * h)] if st.lod < 2 else [(r, z), (r * .5, z + .3 * h), (r * .12, z + h)], k, m, cap=False)); return join(o), z + h * .98, goldtip(st, tip).mv(0, 0, z + h * .97)
@asset('TempleGate', TK, 'ซุ้มประตูโขง', nbox=14)
def tgate2(st):
    m = 'limeclean'; L = st.lod; H_ = st.k == 'H'; dd = (.28, .55, 0)[L]; ch = (.016, 0, 0)[L]; o = []; W0 = 1.32; left = [(-4.35, -1.9), (-4.0, -1.9), (-4.0, -2.25), (-2.45, -2.25), (-2.45, -2.75), (-W0, -2.75)]; left = left + [(x, -y) for x, y in left[::-1]]; right = [(-x, y) for x, y in left[::-1]]; full = [(-4.35, -1.9), (-4.0, -1.9), (-4.0, -2.25), (-2.45, -2.25), (-2.45, -2.75)]; full = full + [(-x, y) for x, y in full[::-1]]; full = full + [(-x, -y) for x, y in full]
    foot = [(.42, 0), (.42, .16), (.30, .20), (.30, .46), (.34, .50), (.32, .62), (.22, .70), (.12, .86), (.10, .92), (.10, 1.02), (.04, 1.06), (0, 1.12)] if L < 2 else [(.42, 0), (.30, .5), (0, 1.1)]; o += [moldp(P, foot + [(0, 4.32)], m, ch, dd=dd) for P in (left, right)]
    R0 = L == 0; o.append(moldp(full, [(-.02, 4.16), (.035, 4.18), (.035, 4.215), (.015, 4.225), (.015, 4.27), (.06, 4.295), (.06, 4.345), (.03, 4.36), (.03, 4.385), (0, 4.40), (0, 4.60), (.03, 4.615), (.03, 4.65), (.015, 4.66), (.015, 4.69), (.06, 4.715), (.06, 4.75), (.09, 4.775), (.09, 4.815), (.14, 4.85), (.14, 4.89), (.19, 4.92), (.19, 4.96), (.17, 4.97), (.17, 5.0), (.24, 5.04), (.24, 5.085), (.30, 5.12), (.30, 5.165), (.36, 5.20), (.36, 5.30), (.39, 5.315), (.39, 5.38), (.33, 5.395)] if R0 else [(-.02, 4.30), (.06, 4.34), (.06, 4.44), (0, 4.48), (0, 4.66), (.05, 4.70), (.08, 4.80), (.18, 4.90), (.20, 5.00), (.30, 5.06), (.32, 5.20), (.38, 5.24), (.38, 5.36), (.30, 5.42), (-.50, 5.92)] if L < 2 else [(0, 4.3), (.05, 4.7), (.36, 5.1), (.36, 5.4), (-.5, 5.92)], m, ch, dd=dd, du=(.14, .45, 0)[L])); o += [antefix(st, full, .345, 5.39, .19, .18, 1)] + ([lapped(st, full, .35, 5.39, -.50, 5.98, 7)] if R0 else [])
    t = np.linspace(0, 1, (17, 9, 5)[L]); arch = lambda w, zs, zc: np.r_[np.c_[w * np.cos(t * np.pi / 2) ** .92, zs + (zc - zs) * (.935 * np.sin(t * np.pi / 2) + .065 * t ** 7)], np.c_[-w * np.cos(t * np.pi / 2) ** .92, zs + (zc - zs) * (.935 * np.sin(t * np.pi / 2) + .065 * t ** 7)][::-1][1:]]      # from the right foot over the tip to the left foot
    A = arch(W0, 2.45, 3.90); wallp = lambda z1: np.r_[[(W0 + .02, 0)], A, [(-W0 - .02, 0), (-W0 - .06, 0), (-W0 - .06, z1), (W0 + .06, z1), (W0 + .06, 0)]]; o.append(prism(np.r_[A, [(-W0 - .06, 2.45), (-W0 - .06, 4.33), (W0 + .06, 4.33), (W0 + .06, 2.45)]], 5.46, 0, m))
    Bo = arch(2.30, 2.45, 5.78); Bm = arch(2.06, 2.45, 5.42)
    for s in (-1, 1):                                                       # portal in front and behind: jamb piers, carved band, rims, volutes
        F = []; F += [moldp([(-x0, -3.12), (-x1, -3.12), (-x1, -2.70), (-x0, -2.70)], [(q * .55, z) for q, z in foot] + [(0, 1.95), (.03, 1.98), (.03, 2.04), (.0, 2.08), (.0, 2.20), (.05, 2.24), (.09, 2.32), (.09, 2.42), (.05, 2.46)], m, ch, dd=dd) for x0, x1 in ((2.20, 1.40), (-1.40, -2.20))]
        F.append(prism(np.r_[Bo, A[::-1] * [1.04, 1.] + [0, .03]], .40, 0, m).mv(0, -2.93, 0)); band = np.r_[Bm, (A[::-1] * [1.14, 1.] + [0, .10])]; F.append(prism(band, .05, 0, 'stuccoscroll').uvm(1.) .mv(0, -3.135, 0).tint((1.05, 1.04, 1.0)))
        sw = lambda C, r, y: sweep(np.c_[C[:, 0], np.full(len(C), y), C[:, 1]], circ(r, 8 if L == 0 else 4), m); F += [sw(Bo * [.985, 1.] - [0, .03], .085, -3.13), sw(A * [1.09, 1.] + [0, .07], .060, -3.13)] + ([sw(Bm * [1.0, 1.], .040, -3.15)] if L == 0 else [])
        if L == 0:
            q = resample(np.c_[Bo[:, 0] * 1.01, 0 * Bo[:, 0], Bo[:, 1] + .02], 31); T_ = nz(np.gradient(q, axis=0)); fl = K.leaf(.19, .15, .06, m, .5, .5)
            for i in range(1, 30): a = math.degrees(math.atan2(-T_[i][2] * 1., -T_[i][0])); up_ = np.array([T_[i][2], 0, -T_[i][0]]); up_ = up_ if up_ @ (q[i] - [0, 0, 3.]) > 0 else -up_; sgn = np.sign(q[i][0] + 1e-6); F.append((fl if sgn > 0 else fl.sc(-1, 1, 1)).rot('y', math.degrees(math.atan2(up_[0], up_[2]))).sc(1 + .25 * (i == 15), 1, 1 + 1.4 * (i == 15)).mv(q[i][0], -3.10, q[i][2]))
            for i in range(7):                                              # big scrolls in relief on the band
                for sx in (-1, 1): u = (i + .55) / 7.35; j = u * (len(t) - 1); k_ = min(int(j), len(t) - 2); c_ = ((Bm[k_] + (Bm[k_ + 1] - Bm[k_]) * (j - k_)) + (A[k_] + (A[k_ + 1] - A[k_]) * (j - k_)) * [1.14, 1.]) / 2 + [0, .03]; r_ = .285 + .10 * u; a0 = 90 * (i % 2) * 2 + 40; S_ = fret(curl(c_, r_, a0, a0 + (430 if i % 2 else -430), 20, .22), np.linspace(.105, .055, 20), .085, m).mv(0, -3.175, 0); F.append(S_ if sx > 0 else S_.sc(-1, 1, 1)); F += [K.leaf(.30, .15, .06, m, .8, .5).rot('y', sx * (a0 + a_)).mv(c_[0] * sx + sx * .0, -3.17, c_[1]) for a_ in (150, 200)]; hb = lathe([(.075, 0), (.05, .045), (.0, .06)], 10, m, cap=False).rot('x', 90).mv(c_[0] * sx, -3.16, c_[1]); F.append(hb)
        for sx in (-1, 1):                                                  # the ends of the band roll outwards
            c_ = (2.46, 2.72); v_ = fret(np.r_[curl(c_, .36, -110, 330, 26 if L == 0 else 12, .24)], np.linspace(.15, .07, 26 if L == 0 else 12), .26, m).mv(0, -3.02, 0); F.append(v_ if sx > 0 else v_.sc(-1, 1, 1)); F += [(K.leaf(.42, .20, .08, m, 1.1, .5) if sx > 0 else K.leaf(.42, .20, .08, m, 1.1, .5).sc(-1, 1, 1)).rot('y', sx * a_).mv(sx * 2.60, -3.02, z_) for a_, z_ in ((20, 3.0), (48, 2.9), (76, 2.75))] if L == 0 else []
        F = join(F); o.append(F if s < 0 else F.rot('z', 180))
    P2 = rpoly(3.45, 1.35, [(3.05, .30), (1.75, .40)]); o.append(moldp(P2, [(.12, 5.72), (.12, 5.96), (.09, 5.975), (.09, 6.0), (.05, 6.02), (.05, 6.05), (.02, 6.07), (0, 6.11), (0, 6.66), (.03, 6.675), (.03, 6.71), (.015, 6.72), (.015, 6.75), (.05, 6.775), (.05, 6.81), (.09, 6.84), (.09, 6.88), (.14, 6.915), (.14, 6.955), (.12, 6.965), (.12, 6.995), (.19, 7.03), (.19, 7.075), (.25, 7.11), (.25, 7.20), (.29, 7.215), (.29, 7.29), (.24, 7.305)] if R0 else [(.12, 5.72), (.12, 5.98), (.04, 6.06), (0, 6.12), (0, 6.80), (.06, 6.85), (.07, 6.96), (.18, 7.06), (.20, 7.18), (.28, 7.24), (.28, 7.36), (.20, 7.42), (-.62, 8.02)] if L < 2 else [(.1, 5.72), (0, 6.1), (0, 6.8), (.28, 7.2), (.28, 7.4), (-.62, 8.02)], m, ch, dd=dd, du=(.14, .45, 0)[L])); o += [antefix(st, P2, .255, 7.30, .17, .16, 2)] + ([lapped(st, P2, .26, 7.30, -.62, 7.98, 7)] if R0 else [])
    p, z, tip = turret(st, 1.62, 1.35, 7.78, ((1., 2.40), (.79, .98), (.62, .82), (.46, .66)), 2.55, 2.0, m, .55, dd); o.append(p); gold = [tip]
    for s in (-1, 1): p, z, tip = turret(st, .84, .84, 7.40, ((1., 1.80), (.75, .74), (.54, .54)), 2.15, 1.65, m, .55, dd); o.append(p.mv(s * 2.52, 0, 0)); gold.append(tip.mv(s * 2.52, 0, 0))
    if L < 2:
        ni = lambda w, h, r: join([sweep(np.r_[[(w / 2, 0, 0)], np.c_[w / 2 * np.cos(np.linspace(0, np.pi, 13)), np.zeros(13), h - w / 2 + (w / 2) * 1.25 * np.sin(np.linspace(0, np.pi, 13))], [(-w / 2, 0, 0)]], circ(r, 6 if L == 0 else 4), m), box(w * 1.35, r * 2.6, r * 2, .01, m).mv(0, 0, -r), prism(np.r_[[(w / 2, 0)], np.c_[w / 2 * np.cos(np.linspace(0, np.pi, 13)), h - w / 2 + (w / 2) * 1.25 * np.sin(np.linspace(0, np.pi, 13))], [(-w / 2, 0)]], .03, 0, m).tint((.62, .60, .56))])
        for s in (0, 180): o += [ni(.58, 1.02, .045).mv(0, -1.35 * .86 - 1.62 * .14 - .015, 8.18).rot('z', s)] + [ni(.30, .70, .032).mv(sx * 2.52, -.84 - .012, 7.70).rot('z', s) for sx in (-1, 1)]
        if L == 0:                                                             # attached pilasters on body and towers
            a_, b_, c_, d_ = pilaster(.24, 3.02, .12), pilaster(.34, 3.02, .12), pilaster(.115, 1.02, .07), pilaster(.085, .78, .05)
            o += [(a_ if x < 3 or x > 3.5 else pilaster(.16, 3.02, .07)).mv(sx * x, sy * 2.27, 1.10) for x in (2.66, 3.22, 3.78) for sx in (-1, 1) for sy in (-1, 1)] + [b_.rot('z', 90).mv(sx * 4.37, y, 1.10) for y in (-1.45, 0, 1.45) for sx in (-1, 1)]
            o += [c_.mv(sx * x, sy * (1.40 if x < .9 else 1.175), 8.10) for x in (.55, .79, 1.02, 1.27) for sx in (-1, 1) for sy in (-1, 1)] + [c_.rot('z', 90).mv(sx * 1.405, y, 8.10) for y in (-1.02, -.51, 0, .51, 1.02) for sx in (-1, 1)]
            o += [d_.mv(s * 2.52 + sx * x, sy * (.85 if x < .4 else .735), 7.62) for s in (-1, 1) for x in (.36, .60) for sx in (-1, 1) for sy in (-1, 1)] + [d_.rot('z', 90).mv(s * 2.52 + sx * .735, y, 7.62) for s in (-1, 1) for y in (-.48, 0, .48) for sx in (-1, 1)]
        else: o += [join([box(.30, .10, 2.7, .02, m, True), box(.38, .14, .14, .02, m, True).mv(0, 0, 2.62)]).mv(s * x, sy * 2.29, 1.18) for s in (-1, 1) for x in (2.78, 3.72) for sy in (-1, 1)]
    b = gateage(join(o), st, 40, [(5.20, 1.35, .74), (4.60, .40, .5), (7.10, .85, .78), (6.0, .3, .5), (4.12, .9, .42), (2.36, .55, .55), (.90, .5, .5), (9.65, .55, .7), (8.85, .4, .5), (10.95, .5, .8), (11.8, .5, .85), (12.5, .5, .85), (13.4, .8, .7), (14.4, .8, .7)] + [(1.02, .35, .45)]); b = flake(b, st, 40, .46) if H_ else b; o = [b] + gold; o.append(box(2 * W0 - .06, 6.5, .05, .01, 'paver', True).tint(st.pick((1., .96, .90), (.55, .56, .48), (1, 1, 1)))); o += [cyl(.012, .012, .55, 5, 0, 'metal').mv(0, 0, 3.32), lathe([(.03, .07), (.18, -.012), (.17, 0), (.02, .10)], (20, 8, 6)[L], 'metal', cap=False).mv(0, 0, 3.26), lathe([(0, -.075), (.045, -.05), (.055, -.01), (.03, .035)], 10 if L == 0 else 5, 'glow', cap=False).mv(0, 0, 3.24)]
    if L == 0:
        g = RNG(52); o += growth(st, 0, 0, [('FernCluster', -3.3, -1.5, 5.62, 40, .30), ('FernCluster', 1.9, -1.2, 7.55, 10, .26), ('GrassTuft_B', 3.4, -1.4, 5.60, 0, .30)] + [(('GrassTuft_A', 'GrassTuft_B')[i % 2], g.uniform(-4.2, 4.2), sy * g.uniform(1.95, 2.35), 5.42, 70 * i, g.uniform(.16, .34)) for i, sy in enumerate((-1, 1) * 6)] + [(('GrassTuft_A', 'FernCluster')[i % 3 == 0], g.uniform(-3.3, 3.3), sy * 1.52, 7.34, 50 * i, g.uniform(.14, .26)) for i, sy in enumerate((-1, 1) * 5)] + ([('FernCluster', g.uniform(-3.8, 3.8), sy * 1.65, 5.62, 60 * i, .45 + .3 * g.random()) for i, sy in enumerate((-1, 1) * 5)] + [('GrassTuft_A', sx * x, sy * 1.6, z_, 90 * x, .55) for sx in (-1, 1) for sy in (-1, 1) for x, z_ in ((3.1, 5.7), (2.0, 7.5))] + [('IvyWall', 3.45, -2.27, 0, 0, 1.25), ('IvyWall', -3.7, 2.28, 0, 180, 1.2), ('LeafLitter', .3, .5, .05, 0, 1.), ('LeafLitter', -3.4, -3.3, 0, 50, 1.), ('GrassTuft_A', 4.9, -1.6, 0, 0, .8), ('GrassTuft_A', -4.9, .9, 0, 60, .8)] if H_ else []))
    return join(o)
# Read from Commons "Doi Suthep Bells", "Various bells Wat Doi Suthep", "Bell rack at Wat Doi Suthep", "012 Line of Bells", "WatDoiSuthepBells":
#  - stout round posts 0.22 m thick, painted golden yellow, blunt lotus-bud heads, feet in round black plinths; a yellow pipe runs through them at 2 m
#  - the bells hang on S-hooks of thick wire, three or four between two posts, all of different size and colour: black-brown, green-black, some of yellow brass
#  - bell: broad cylinder drawn in a little at the waist, flat rounded shoulder, thick lip; bands of pattern round shoulder and foot, four upright bands, four knobs low down, a leaf-shaped cartouche between them
#  - handle: two crossed loops of naga bodies on a ringed neck, flames at their feet; a plain rod for striking hangs out below
def tarnish(p, seed):
    """rubbed brass: yellow where hands reach, brown in the hollows"""
    v = p.v; k = np.clip(.42 + .9 * vnoise(v * 3.1, 1, seed + 5, 3) + .35 * vnoise(v * 14, 1, seed + 6, 2) + .5 * np.clip((v[:, 2] + .30) / .3, 0, 1), 0, 1)[:, None]; return p.tint(np.array((1.12, 1.08, 1.02)) * (1 - k) + k * np.array((.46, .40, .34)))
def tbell(st, m='oldbronze', tint=(1, 1, 1)):
    """temple bell 0.62 m high without handle, mouth radius 0.24; origin at the ring on top"""
    L = st.lod; n = (22, 10, 6)[L]; pr = [(.195, .012), (.205, 0), (.238, .004), (.244, .022), (.236, .042), (.214, .058), (.212, .070), (.208, .085), (.206, .130), (.210, .138), (.202, .147), (.191, .30), (.191, .42), (.195, .428), (.191, .44), (.190, .485), (.193, .495), (.180, .525), (.150, .548), (.105, .562), (.092, .575), (.092, .605), (.104, .612), (.104, .640), (.088, .650), (.0, .652)]; pr = pr if L == 0 else [(.2, 0), (.242, .01), (.236, .042), (.206, .09), (.190, .33), (.192, .49), (.150, .548), (.095, .575), (.10, .64), (0, .652)] if L == 1 else [(.24, 0), (.19, .3), (.19, .5), (.09, .57), (0, .65)]; o = [lathe(pr, n, m, cap=False)]
    if L < 2: o.append(lathe([(.195, .012), (.180, .10), (.170, .40), (0, .46)], n, m, cap=False).flip().tint((.35, .33, .30)))
    if L == 0:
        for i in range(4):
            a = 45 + 90 * i; P = np.array([[(math.cos(math.radians(u)) * r, math.sin(math.radians(u)) * r, z) for u in np.linspace(-9, 9, 4)] for r, z in ((.2095, .148), (.2005, .24), (.1965, .33), (.1970, .424))]); s_ = grid(P, m); o.append(orientto(boxuv(s_), (1, 0, 0)).rot('z', a).tint((.86, .84, .80))); o += [lathe([(.021, 0), (.014, .016), (0, .022)], 6, m, cap=False).rot('y', 90).mv(.208, 0, .108).rot('z', a), K.leaf(.13, .075, .012, m, 0, .45, 5).rot('z', 90).mv(.1925, 0, .27).rot('z', 90 * i).tint((1.25, 1.22, 1.15))]
        o += [aroundz(lathe([(.012, 0), (0, .008)], 5, m, cap=False).rot('x', 90), r_, z_, k_) for r_, z_, k_ in ((.1925, .462, 22),)]
    t = np.linspace(0, 1, 15 if L == 0 else 7); lp = np.c_[.088 * np.sin(np.pi * t) ** .75 * np.sign(1), 0 * t, .64 + .215 * t]; lp = np.array([(.062, 0, .64), (.094, 0, .685), (.100, 0, .732), (.078, 0, .782), (.036, 0, .815), (0, 0, .824), (-.036, 0, .815), (-.078, 0, .782), (-.100, 0, .732), (-.094, 0, .685), (-.062, 0, .64)]); lp = catmull(lp, 2) if L == 0 else lp
    if L < 2: o += [tube(lp, .0215, 7 if L == 0 else 4, m).rot('z', a) for a in ((0, 90) if L == 0 else (0,))]; q = np.linspace(0, 2 * np.pi, 13 if L == 0 else 7); o.append(tube(np.c_[np.cos(q) * .034, 0 * q, .855 + np.sin(q) * .034], .0125, 6 if L == 0 else 4, m))
    if L == 0: o += [K.leaf(.105, .070, .034, m, .12, .45, 5).rot('z', 90).mv(.092, 0, .645).rot('z', 90 * i) for i in range(4)] + [K.leaf(.080, .052, .028, m, -.35, .45, 5).rot('z', 90).mv(.104, 0, .712).rot('z', 90 * i) for i in range(4)]
    if L < 2: o += [cyl(.0165, .0165, .34, 8 if L == 0 else 5, .003 if L == 0 else 0, 'teakdark' if False else m).mv(0, 0, -.17).tint((.5, .47, .44))]
    return join(o).tint(tint).mv(0, 0, -.88)
@asset('TempleBellRow', TK, 'ราวระฆัง', nbox=4)
def bells2(st):
    L = st.lod; H_ = st.k == 'H'; o = []; g = RNG(8); ye = st.pick((.86, .50, .07), (.40, .27, .08), (1, 1, 1)); X = (-3., -1., 1., 3.); n = (28, 10, 6)[L]; zb = 1.98
    post = join([lathe([(.215, 0), (.215, .13), (.20, .155), (.135, .165)], n, 'concrete', cap=False).tint(st.pick((.050, .047, .045), (.09, .10, .08), (1, 1, 1))), lathe(dense([(.118, .15), (.118, .20), (.112, .22), (.108, 2.16), (.124, 2.18), (.130, 2.21), (.120, 2.245), (.108, 2.26), (.128, 2.32), (.128, 2.37), (.095, 2.45), (.040, 2.52), (0, 2.555)], .5), n, 'giltplate' if False else 'paint', cap=False).tint(ye)]); post = post.cp(c=post.c * (1 + .10 * vnoise(post.v * 3, 1, 6, 3)[:, None]) * (1 - st.pick(.18, .5, 0) * np.clip(1 - post.v[:, 2] / .55, 0, 1)[:, None]))
    for i, x in enumerate(X): o.append(post.rot('z', 40 * i).rot('y', st.pick(0, (.8, -1.2, 0, 1.5)[i], 0)).mv(x, 0, 0))
    o.append(tube([(-3.02, 0, zb), (0, 0, zb - .004), (3.02, 0, zb)], .036, (12, 6, 4)[L], 'paint').tint(ye)); cols = [(.46, .42, .38), (1.25, 1.02, .52), (.24, .25, .27), (2.0, 1.55, .62), (.22, .21, .22), (.36, .31, .27), (1.85, 1.45, .60), (.26, .29, .30), (.80, .66, .42), (.25, .24, .25)]; k = 0
    if H_: cols = [(.42, .46, .47), (.62, .80, .86), (.28, .32, .34), (.82, .98, 1.06), (.26, .29, .32), (.38, .40, .40), (.74, .92, 1.0), (.28, .34, .36), (.50, .62, .66), (.27, .30, .32)]      # verdigris: grey blue-green
    for b, (xa, xs) in enumerate(((-2., (-.60, 0., .60)), (0., (-.66, -.22, .24, .68)), (2., (-.58, .02, .60)))):
        for dx in xs:
            s = (.92, .84, .98, .66, .74, .80, .60, .90, .82, .94)[k]; x = xa + dx; hk = .15 if s > .7 else .12; br = k in (3, 6); hook = tube(catmull(np.array([(.0, .052, -.045), (.0, .048, .02), (.0, 0, .052), (.0, -.048, .015), (.0, -.035, -.055), (.0, .0, -.09), (0, .004, -hk - .03), (0, .030, -hk - .062), (0, .034, -hk - .025)]), 4 if L == 0 else 1), .0085, 6 if L == 0 else 4, 'metal').tint((.42, .28, .09) if k % 3 else (.10, .20, .12)).mv(x, 0, zb) if L < 2 else cyl(.01, .01, .16, 4, 0, 'metal').tint((.42, .28, .09)).mv(x, 0, zb - .16)
            B = tarnish(tbell(st, 'templebrass', (1, 1, 1)), k) if br and not H_ else tbell(st, 'oldbronze', tuple(np.array(cols[k]))).sc(s).rot('z', g.uniform(0, 90))
            o += [hook, B.rot('x', g.normal() * st.pick(.5, 3, 0)).mv(x, .0, zb - hk - .052)]; k += 1
    o = [join(o)]
    if H_ and L == 0: o += growth(st, 0, 0, [('IvyWall', -3., -.12, 0, 0, .46), ('GrassTuft_A', -1.3, .2, 0, 0, .55), ('GrassTuft_A', 1.2, -.3, 0, 70, .6), ('GrassTuft_A', 2.8, .3, 0, 120, .5), ('LeafLitter', .2, .1, 0, 0, .9)])
    return lamps(st, join(o), [(-1.0, -.17, .3), (.62, -.22, .3), (.80, -.26, .3)], (.40, -.24, .11, 6, .3))

# Read from Commons "Galerie couverte et chedi principal", "Peinture murale de la galerie couverte" (Doi Suthep) and two more views of that court:
#  - long low gallery round the court under one terracotta tile roof, open towards the court; eaves only 2.7 m high
#  - along the whole eave a cut-out band of golden scrolls ending in points; under it a row of little bronze bells, each with a heart-shaped leaf as a sail
#  - square cream-coloured piers with stepped heads and a gold leaf ornament, dark red boards and rafters above
#  - back wall: painted landscape in smoky greys and browns with white clouds and a river, between pointed golden niche frames; red-brown tile floor one step up
def heartbell(st):
    if st.lod: return lathe([(.045, 0), (.03, .06), (0, .075)], 5, 'oldbronze', cap=False).mv(0, 0, -.13)
    h = np.linspace(0, 2 * np.pi, 15)[:-1]; q = np.c_[.0024 * 16 * np.sin(h) ** 3 * .95, .0030 * (13 * np.cos(h) - 5 * np.cos(2 * h) - 2 * np.cos(3 * h) - np.cos(4 * h))]; return join([lathe([(.036, .0), (.048, .002), (.044, .018), (.038, .060), (.022, .078), (.0, .084)], 10, 'oldbronze', cap=False).mv(0, 0, -.135).tint((1.3, 1.15, .85)), cyl(.004, .004, .055, 4, 0, 'metal').mv(0, 0, -.055), cyl(.002, .002, .07, 3, 0, 'metal').mv(0, 0, -.19), prism(q, .004, 0, 'gilt').mv(0, 0, -.235).tint((.85, .70, .45))])
def eavefret(st, w, n):
    """cut-out golden band, hanging from z=0 down to -.30"""
    u = w / n; L = st.lod; o = [box(w, .030, .045, 0, 'gilt').mv(0, 0, -.0225)]
    if L: return join(o + [prism([(-w / 2, 0)] + [(-w / 2 + u * (i + a), b) for i in range(n) for a, b in ((.25, -.20), (.5, -.29), (.75, -.20))] + [(w / 2, 0)], .018, 0, 'gilt')])
    c1 = fret(curl((.055, -.105), .060, 100, -330, 13, .28), np.linspace(.024, .015, 13), .020); lf = fret([(0, -.04), (.004, -.12), (0, -.20), (0, -.295)], [.018, .030, .060, .004], .020); e = fret([(.0, -.17), (.05, -.200), (.105, -.150), (.125, -.095)], [.012, .030, .022, .008], .020); b = fret([(.125, -.04), (.125, -.10), (.125, -.195)], [.03, .034, .004], .020); U = join([c1, c1.sc(-1, 1, 1), lf, e, e.sc(-1, 1, 1), b.sc(1, .98, 1)]).sc(u / .25, 1, 1); return join(o + [U.mv(-w / 2 + u * (i + .5), 0, 0) for i in range(n)])
@asset('TempleCloister', TK, 'ระเบียงคด ช่วง 4 เมตร', nbox=8)
def cloister2(st):
    R, H, E = 2.35, 4.35, 2.78; L = st.lod; H_ = st.k == 'H'; o = []; cv = K.curve((0, H), (R, E), .08); a = rtiles(st, cv, -2., 2., 5, tint=st.pick((.74, .74, .78), (.82, .84, .76), (1, 1, 1))); b = rtiles(st, cv, -2., 2., 6, tint=st.pick((.74, .74, .78), (.74, .80, .70), (1, 1, 1))).rot('z', 180); o += [a.rot('z', -90), b.rot('z', -90)]
    rd = lambda p: p.tint(st.pick((.62, .30, .26), (.42, .30, .27), (1, 1, 1))); n = (14, 6, 2)[L]; o.append(sweep(np.array([(x, 0, H + .05) for x in np.linspace(-2, 2, n)]), [(-.13, -.08), (.13, -.08), (.12, .02), (.05, .09), (-.05, .09), (-.12, .02)], 'limeclean', up=(0, 0, 1)))
    P = cv[[0, 12, -1]] - [0, .16]; o += [rd(orientto(boxuv(grid(np.array([[(x, s * q[0], q[1]) for q in P] for x in (-2., 2.)]), 'teak')), (0, 0, d_))).mv(0, 0, .006 * d_) for s in (-1, 1) for d_ in ((-1, 1) if st.k == 'H' else (-1,))]                        # red boards under the tiles
    if L == 0: o += [rd(sweep(np.array([(x, s * q[0], q[1] - .04) for q in cv[::6] - [0, .16]]), rect(.055, .085, .004), 'teak')) for x in np.arange(-1.75, 2, .5) for s in (-1, 1)]
    o += [rd(beam((-2, s * 2.12, E + .02), (2, s * 2.12, E + .02), .07, .14, 0, 'teak')) for s in (-1, 1)] + [rd(beam((-2, -1.5, 2.96), (2, -1.5, 2.96), .20, .20, 0, 'teak'))]
    ef = eavefret(st, 4., 16); o += [ef.mv(0, -R - .015, E + .055).tint(st.pick((1, .95, .82), (.55, .50, .42), (1, 1, 1)))] + ([ef.rot('z', 180).mv(0, R + .015, E + .055).tint(st.pick((1, .95, .82), (.55, .50, .42), (1, 1, 1)))] if L == 0 else [])
    m = 'limeclean'; pier = moldp(rpoly(.17, .17), [(.09, 0), (.09, .14), (.06, .17), (.06, .24), (.02, .29), (0, .33), (0, 2.02), (.025, 2.05), (.025, 2.10), (.0, 2.13), (.0, 2.22), (.05, 2.27), (.05, 2.33), (.10, 2.40), (.10, 2.52)], m, .010 if L == 0 else 0, dd=(.3, 0, 0)[L]).tint((1.02, .95, .84)); W = []
    for x in (-1., 1.):
        W.append(pier.mv(x, -1.5, .35)); o.append(rd(beam((x, -1.62, 2.95), (x, 1.6, 2.95), .14, .18, .008 if L == 0 else 0, 'teak'))); o.append(rd(beam((x, 0, 3.05), (x, 0, H - .15), .14, .14, 0, 'teak')))
        if L == 0: q_ = np.linspace(0, 2 * np.pi, 17); el = np.c_[.095 * np.sin(q_) * (1 - .22 * np.clip(np.cos(q_), 0, 1) ** 3), .165 * np.cos(q_) + .02 * np.clip(np.cos(q_), 0, 1) ** 6]; pq = join([prism(el[:-1], .014, 0, 'lacquer').tint((.34, .20, .18)), fret(el, .034, .030), K.leaf(.21, .085, .014, 'gilt', 0, .45, 6).mv(0, -.008, -.10)]).tint(st.pick((.95, .86, .66), (.50, .45, .34), (1, 1, 1))); o += [pq.mv(0, -.178, 1.66).rot('z', a_).mv(x, -1.5, .35) for a_ in (0, 180)]
    W += [orientto(boxuv(grid(np.array([[(x, 1.73, z) for z in np.linspace(0, 3.00, n)] for x in np.linspace(-2, 2, n)]), m)), (0, 1, 0)), box(4., .10, .30, 0, m, True).mv(0, 1.76, 0)]; ip = grid(np.array([[(x, 1.52, z) for z in (.35, 1.02, 2.62, 3.13)] for x in np.linspace(-2, 2, n)]), m); ip = orientto(boxuv(ip), (0, -1, 0)); W.append(ip); v = np.linspace(0, 1, 2); mu = grid(np.array([[(x, 1.505, z) for z in (1.02, 2.62)] for x in np.linspace(-2, 2, n)]), 'gallerymural', np.array([[(x + 2, (z - 1.02) * 2.5) for z in (1.02, 2.62)] for x in np.linspace(-2, 2, n)])); o.append(orientto(mu, (0, -1, 0)))
    gb = lambda p: p.tint(st.pick((.95, .86, .66), (.52, .46, .36), (1, 1, 1))); o += [gb(box(4., .035, .05, 0, 'gilt').mv(0, 1.495, z)) for z in (.98, 2.61)]
    q = np.linspace(0, 1, 9 if L == 0 else 4); ar = np.r_[np.c_[.34 * np.cos(q * np.pi / 2) ** .9, 1.55 + .62 * (.72 * np.sin(q * np.pi / 2) + .28 * q ** 3)], (np.c_[-.34 * np.cos(q * np.pi / 2) ** .9, 1.55 + .62 * (.72 * np.sin(q * np.pi / 2) + .28 * q ** 3)])[::-1][1:]]; ar = np.r_[[(.34, .98)], ar, [(-.34, .98)]]
    for i, x in enumerate((-1., 1.)):                                       # golden niche frames; what stands in them is flowers, never a figure
        o += [prism(ar, .05, 0, 'lacquer').mv(x, 1.485, 0).tint(st.pick((.30, .22, .20), (.22, .20, .18), (1, 1, 1)))]; o.append(gb(sweep(np.c_[ar[:, 0] * 1.06 + x, np.full(len(ar), 1.44), ar[:, 1] * 1.01], rect(.075, .07, .012), 'gilt', up=(0, -1, 0)))); W.append(moldp(rpoly(.46, .24), [(.05, 0), (.05, .07), (.02, .10), (0, .13), (0, .47), (.03, .51), (.03, .58), (.0, .60)], m, .008 if L == 0 else 0).mv(x, 1.27, .38))
        if L == 0:
            s_ = resample(np.c_[ar[1:-1, 0] * 1.17 + x, np.full(len(ar) - 2, 1.44), ar[1:-1, 1] * 1.03], 19); c_ = np.array([x, 1.44, 1.45]); o += [gb(K.leaf(.13 + .10 * (k == 9), .07, .02, 'gilt', .4 if k > 9 else -.4, .45, 5).rot('y', math.degrees(math.atan2(*(p_ - c_)[[0, 2]]))).mv(*p_)) for k, p_ in enumerate(s_)]; o += [flowers(st, .13, 3 + i).mv(x, 1.16, .98)] if not H_ or i else []
    W += [orientto(boxuv(Part(np.array([(s_ * 1.999, 1.52, .3), (s_ * 1.999, 1.73, .3), (s_ * 1.999, 1.73, 3.00), (s_ * 1.999, 1.52, 3.13)]), [[0, 1, 2, 3]], None, mid(m))), (s_, 0, 0)) for s_ in (-1, 1)]                # cut ends of the wall
    W += [box(4., 4.2, .35, 0, m, True)]; o.append(orientto(boxuv(grid(np.array([[(x, y, .358) for y in np.linspace(-1.98, 1.52, n)] for x in np.linspace(-2, 2, n)]), 'umongtile')), (0, 0, 1))); o.append(box(4., .16, .055, 0, 'greygranite').mv(0, -2.06, .336)); o.append(limeage(join(W), st, 12, 1., st.pick(0, .40, 0)))
    if L < 2: hb = heartbell(st); g = RNG(5); o += [hb.rot('z', g.uniform(-50, 50)).rot('x', g.normal() * 4).mv(-1.75 + .5 * k, -R + .06, E - .115) for k in range(8) if not (H_ and k in (1, 4, 5))]
    o += [cyl(.0025, .0025, .16, 3, 0, 'metal').mv(-1.75 + .5 * k, -R + .06, E - .13) for k in range(8) if L == 0]; o += [cyl(.006, .006, .42, 4, 0, 'metal').mv(0, -.2, 2.62), lathe([(.0, -.06), (.05, -.04), (.06, 0), (.03, .05)], 9 if L == 0 else 5, 'plastic' if H_ else 'glow', cap=False).tint((.30, .28, .24) if H_ else 1).mv(0, -.2, 2.58), lathe([(.05, .03), (.16, .0), (.05, .06)], 14 if L == 0 else 6, 'metal', cap=False).mv(0, -.2, 2.60)]
    if H_ and L == 0: o += growth(st, 0, 0, [('LeafLitter', -.6, -.6, .36, 0, 1.), ('LeafLitter', 1.1, .5, .36, 90, .8), ('GrassTuft_A', -1.5, -2.3, 0, 0, .6), ('GrassTuft_A', .7, -2.35, 0, 60, .7), ('FernCluster', 1.6, 1.95, 0, 10, .5), ('FernCluster', -.4, -.9, 4.0, 0, .32), ('IvyWall', 1.2, 1.80, 0, 180, .8), ('MossPatch', -.9, -1.9, .36, 0, .7)])
    return join(o)
def rtiles(st, cv, y0, y1, seed=0, **k):
    """K.tiles lays the upper faces of the tiles upside down on slopes that fall towards +x; every face is turned to its true side here"""
    p = K.tiles(st, cv, y0, y1, seed, **k)
    if st.lod: return p
    n = int((p.m == mid(k.get('m', 'rooftile'))).sum()); q = np.where(p.f[:n] < 0, p.f[:n, [2]], p.f[:n]); a = p.v[q]; N = np.cross(a[:, 2] - a[:, 0], a[:, 3] - a[:, 1])[:, 2]; return p if N.sum() > 0 else Part.cp(p, f=np.r_[p.f[:n, ::-1], p.f[n:]], uv=np.r_[p.uv[:n, ::-1], p.uv[n:]]) if (p.f[:n] >= 0).all() else p.flip()
# ------------------------------------------------------------------ the moat
# Read from Commons "Moat in Chiang Mai (1)", "Chiang Mai - Chiang Mai Moat - 0002, 0006", "ChiangMaiMoat", "201703291126a", "Moat in the south of Chiang Mai":
#  - green, nearly still water that mirrors the trees; under the road a slope of pale field stones set in mortar (photo 201703291126a), dark up to the water mark;
#    on top a low cast kerb wall, grey-white with rain lines
#  - behind it a bank of short grass that rises gently towards the road; in places a bed of red and yellow flowers along the kerb; fallen leaves on the water
#  - fountains: one slim soft white plume 8 to 10 m high in the middle of the water, set in rows; dense at the foot, mist at the head, leaning with the wind; dark floats round the nozzle
@asset('Moat_Bank', 'Old City', 'คูเมือง ช่วง 4 เมตร', nbox=6)
def moat2(st):
    L = st.lod; H_ = st.k == 'H'; g = RNG(900); o = []; A = np.array([-.03, .02]); B = np.array([-1.40, -.96]); LS = float(np.hypot(*(B - A))); d_ = (B - A) / LS; nrm = np.array([d_[1], -d_[0]]); nrm = nrm if nrm[1] > 0 else -nrm; at = lambda x, v, h: np.stack([x, A[0] + d_[0] * v + nrm[0] * h, A[1] + d_[1] * v + nrm[1] * h], -1); wet = lambda z: np.clip((-.34 - z) / .16, 0, 1)
    sl = lambda p: orientto(p, (0, nrm[0], nrm[1])); dirt = lambda p, k=1.: p.cp(c=p.c * (1 - wet(p.v[:, 2])[:, None] * np.array((.80, .74, .84)) * k) * (1 + st.pick(.14, .30, 0) * nz2(p.v[:, 0], p.v[:, 2] * 2, 1.2, 911))[:, None])
    nx, nv = ((33, 13), (9, 5), (3, 3))[L]; x, v = np.meshgrid(np.linspace(-2, 2, nx), np.linspace(0, LS, nv), indexing='ij'); o.append(dirt(sl(boxuv(grid(at(x, v, .010 * nz2(x, v, 2., 907).reshape(x.shape) * (np.abs(x) < 1.99)), 'concrete' if L < 2 else 'stone'))).tint(st.pick((.40, .37, .31), (.16, .19, .12), (1, 1, 1)) if L < 2 else st.pick((.62, .60, .55), (.24, .28, .19), (1, 1, 1)))))
    if L < 2:                                                                  # field stones set in mortar; the pattern repeats every 4 m
        r = RNG(908); du, dv = .285, .225; C_ = np.array([((i + .5 * (j % 2) + .5) * du - 2 + r.uniform(-.09, .09), (j + .5) * dv + r.uniform(-.06, .06)) for j in range(round(LS / dv)) for i in range(round(4 / du))]); n = len(C_); per = np.concatenate([C_ + [k, 0] for k in (-4, 0, 4)]); V, F = [], []; T_ = []; nb = 0
        for i in range(n):
            if H_ and r.random() < .13: continue
            c0 = C_[i]; P = np.array([(c0[0] - .3, .015), (c0[0] + .3, .015), (c0[0] + .3, LS), (c0[0] - .3, LS)]); dd_ = per - c0; near = np.argsort((dd_ ** 2).sum(1))[1:13]
            for q in near:                                                     # cut the cell by the half plane to each neighbour
                w = dd_[q]; h = (w @ w) / 2; s_ = (P - c0) @ w - h; N_ = []
                for a, b, sa, sb in zip(P, np.roll(P, -1, 0), s_, np.roll(s_, -1)):
                    if sa <= 0: N_.append(a)
                    if sa * sb < 0: N_.append(a + (b - a) * sa / (sa - sb))
                P = np.array(N_) if len(N_) > 2 else P
            m_ = P.mean(0); P = P[np.hypot(*(P - np.roll(P, 1, 0)).T) > .012]
            if len(P) < 3: continue
            if L == 0: P = np.stack([P * .74 + np.roll(P, -1, 0) * .26, P * .26 + np.roll(P, -1, 0) * .74], 1).reshape(-1, 2)
            k = len(P); R_ = np.hypot(*(P - m_).T).mean(); hi = r.uniform(.028, .062); g1, g2 = 1 - .013 / R_, 1 - .050 / R_; tl = r.normal(size=2) * .05; rr = [m_ + (P - m_) * g1, m_ + (P - m_) * (g1 * .6 + g2 * .4), m_ + (P - m_) * g2]; hh = [np.full(k, -.012), np.full(k, hi * .70), hi + ((rr[2] - m_) @ tl)]
            V += [at(p[:, 0], p[:, 1], h_) for p, h_ in zip(rr, hh)] + [at(m_[:1], m_[1:], np.array([hi + .004]))]; F += [(nb + e * k + u, nb + e * k + (u + 1) % k, nb + (e + 1) * k + (u + 1) % k, nb + (e + 1) * k + u) for e in range(2) for u in range(k)] + [(nb + 2 * k + u, nb + 2 * k + (u + 1) % k, nb + 3 * k, -1) for u in range(k)]; nb += 3 * k + 1
            T_.append(np.repeat([np.array([(1.0, .97, .90), (.72, .70, .66), (.86, .78, .66), (.52, .52, .50)][r.choice(4, p=[.38, .32, .18, .12])]) * r.uniform(.78, 1.12)], 3 * k + 1, 0))
        p = Part(np.concatenate(V), F, None, mid('stone')); p = sl(boxuv(p.cp(c=np.concatenate(T_) * np.array(st.pick((.86, .84, .80), (.30, .34, .24), (1, 1, 1)))))); o.append(dirt(p))
    X = (-2., -.01, 2.)                                                        # cast kerb wall in 2 m lengths, chipped edge, rain lines
    for i, (a, b) in enumerate(zip(X[:-1], X[1:])):
        q = box(b - a - .012, .20, .46, .016, 'concrete').mv((a + b) / 2, .07, -.030); q = q if L else join([box((b - a - .012) / 8 + (1e-4), .20, .46, .012 if False else 0, 'concrete').mv(a + .006 + (b - a - .012) * (k + .5) / 8, .07, -.030) for k in range(8)]) if False else q; o.append(q.tint(np.array(st.pick((.92, .92, .88), (.30, .33, .25), (1, 1, 1))) * g.uniform(.93, 1.05)).rot('x', st.pick(0, (0, 1.6)[i], 0)))
    if L < 2: x = np.linspace(-1.99, 1.99, (61, 15)[L]); zz = np.array([.196, .10, .0, -.02]); xx, zz = np.meshgrid(x, zz, indexing='ij'); f = orientto(boxuv(grid(np.stack([xx, np.full(xx.shape, -.0315), np.minimum(zz, .182)], -1), 'concrete')), (0, -1, 0)); w = np.clip(.35 + nz2(f.v[:, 0], f.v[:, 2] * .25, 3.2, 912) + .6 * nz2(f.v[:, 0], f.v[:, 2] * .2, 1.1, 913), 0, 1); o.append(f.cp(c=np.array(st.pick((.90, .90, .86), (.28, .31, .23), (1, 1, 1))) * (1 - st.pick(.55, .70, 0) * w)[:, None] * (1 - .35 * np.clip((.06 - f.v[:, 2]) / .08, 0, 1))[:, None]))
    nx, ny = ((29, 17), (9, 6), (3, 3))[L]; x, y = np.meshgrid(np.linspace(-2, 2, nx), np.linspace(.165, 3., ny), indexing='ij'); t = (y - .165) / 2.835; e = (1 - (np.abs(x) / 2) ** 4) * np.sin(np.pi * np.clip(t, 0, 1)); z = .165 + .042 * np.sin(np.pi * t) - .005 * t + .030 * nz2(x, y, 1.3, 905).reshape(x.shape) * e; q = orientto(boxuv(grid(np.stack([x, y, z], -1), 'grass')), (0, 0, 1)); o.append(q.tint(st.pick((.95, 1.0, .82), (.62, .62, .42), (1, 1, 1))))
    zg = np.interp; E = np.array([(-1.40, -.96), (-.03, .02), (-.03, .195), (.165, .195), (.165, .165), (1.58, .205), (3., .160), (3., -2.2), (-1.40, -2.2)])
    for s in (-1, 1): o.append(orientto(boxuv(ngon(np.c_[np.full(len(E), s * 1.999), E], 'ground')), (s, 0, 0)).tint(st.pick((.62, .70, .90), (.60, .66, .70), (1, 1, 1))))
    o += [orientto(boxuv(grid(np.array([[[a, 3., -2.2], [a, 3., .160]] for a in (-2., 2.)]), 'ground')), (0, 1, 0)).tint(st.pick((.62, .70, .90), (.60, .66, .70), (1, 1, 1))), orientto(boxuv(grid(np.array([[[a, -1.40, -2.2], [a, -1.40, -.96]] for a in (-2., 2.)]), 'soil')), (0, -1, 0)).tint((.6, .6, .5))]
    w = grid(np.array([[[a, b, -.55 - .04 * (abs(a) > 1.99 or b < -8.99)] for b in (-9., -7.8, -6.4, -5., -3.6, -2.2, -.72)] for a in (-2., -1.3, -.65, 0., .65, 1.3, 2.)]), 'water'); o.append(orientto(w, (0, 0, 1))); o += [orientto(grid(np.array([[(*a, -2.2), (*a, -.60)], [(*b, -2.2), (*b, -.60)]]), 'water'), d) for a, b, d in (((-1.98, -8.98), (1.98, -8.98), (0, -1, 0)), ((-1.98, -8.98), (-1.98, -.72), (-1, 0, 0)), ((1.98, -8.98), (1.98, -.72), (1, 0, 0)))]; o.append(orientto(grid(np.array([[[a, b, -2.2] for b in (-9., -1.40)] for a in (-2., 2.)]), 'soil'), (0, 0, 1)).tint((.36, .40, .30)))
    if L < 2:                                                                  # leaves on the water, on the stones and on the kerb
        n = st.pick(16, 70, 0) // (1, 3)[L]; lf = K.leaf(.085, .055, .004, 'foliage', .2, .5, 4).rot('x', 90); P = np.c_[g.uniform(-1.95, 1.95, n), -.95 - 2.6 * g.random(n) ** 2.2, np.full(n, -.546)]; o.append(arr(lf, rots('z', g.random(n) * 360), P, .7 + .6 * g.random((n, 1)) * np.ones((n, 3)), np.array([[1.3, .95, .35], [.95, 1.1, .5], [.8, .5, .28]])[g.integers(0, 3, n)]))
    if L == 0:
        sp = lambda v, h=.02: tuple(at(np.zeros(1), np.array([v]), np.array([h]))[0][1:])
        I = [('GrassTuft_B', g.uniform(-1.8, 1.8), .24 + .1 * g.random(), .165, 360 * g.random(), .24 + .14 * g.random()) for _ in range(7)] + [(n_, x_, *sp(v_), 50 * v_ * 9, k_) for n_, x_, v_, k_ in (('GrassTuft_B', -1.35, .10, .24), ('FernCluster', .82, .42, .13), ('GrassTuft_B', 1.30, .70, .20), ('GrassTuft_B', -.30, .06, .22))]
        if H_: I = [('GrassTuft_A', g.uniform(-1.8, 1.8), g.uniform(.3, 2.8), .18, 360 * g.random(), .6 + .5 * g.random()) for _ in range(9)] + [(n_, x_, *sp(v_), 400 * v_, k_) for n_, x_, v_, k_ in (('FernCluster', -1.2, .25, .34), ('FernCluster', 1.4, .12, .30), ('GrassTuft_A', .3, .30, .5), ('GrassTuft_A', -.4, .62, .45), ('GrassTuft_A', 1.0, .70, .4), ('FernCluster', .5, .80, .3))] + [('WaterHyacinth', -.9, -1.7, -.55, 0, .9), ('WaterHyacinth', 1.1, -2.9, -.55, 70, .9), ('LeafLitter', .4, 1.2, .2, 0, .8)]
        o += growth(st, 0, 0, I)
    return lamps(st, join(o), [(-1.32, .06, .5)])
@asset('Moat_Fountain', 'Old City', 'น้ำพุคูเมือง', nbox=8)
def fountain2(st):
    L = st.lod; H_ = st.k == 'H'; g = RNG(920); o = []; dk = (.55, .55, .56); q = np.linspace(0, 2 * np.pi, (37, 17, 9)[L])
    fl = lambda r, w, z=0.: tube(np.c_[np.cos(q) * r, np.sin(q) * r, np.full(len(q), z)], w, (10, 6, 4)[L], 'rubber').tint(dk); raft = [fl(1.25, .085), fl(.42, .07)] + [tube([(math.cos(a) * .42, math.sin(a) * .42, .02), (math.cos(a) * 1.25, math.sin(a) * 1.25, .02)], .030, 6 if L == 0 else 4, 'metal').tint((.42, .42, .42)) for a in np.arange(6) * np.pi / 3] + [lathe([(.16, -.25), (.17, .08), (.10, .13), (.055, .15), (.045, .34), (.060, .36), (.030, .40)], (18, 8, 5)[L], 'metal', cap=False).tint((.36, .36, .37))]
    heads = [(math.cos(a) * 1.25, math.sin(a) * 1.25, h) for a, h in ((.52, .62), (2.62, .80), (4.71, .55))]
    for x, y, h in heads: raft += [cyl(.022, .018, h, 8 if L == 0 else 4, 0, 'metal').mv(x, y, 0).tint((.4, .4, .4)), lathe([(0, -.06), (.05, -.03), (.06, .01), (.04, .05), (0, .065)], 10 if L == 0 else 5, 'metal').mv(x, y, h)]
    raft = join(raft)
    if H_:                                                                     # dead for years: the raft has tilted, weed holds it
        o.append(raft.rot('x', 9).rot('y', -5).mv(0, 0, .02).tint((.62, .60, .50))); o += growth(st, 0, 0, [('WaterHyacinth', .9, .5, 0, 0, .9), ('WaterHyacinth', -.8, -.6, 0, 120, .8), ('LotusPads', -.3, 1.1, 0, 30, .6)]) if L == 0 else []
        if L < 2:                                                              # a fresh krathong has drifted against the ring
            lf = K.leaf(.13, .085, .010, 'foliage', .35, .5, 4); kr = join([lathe([(.10, -.03), (.125, .0), (.12, .055), (0, .055)], 14, 'foliage', cap=False).tint((.8, .9, .5)), aroundz(lf, .115, .0, 12, 0, .1, 3), aroundz(lf.sc(.8), .085, .045, 9, 12, .1, 4), prathip(st).sc(.8).mv(0, 0, .055), aroundz(lathe([(0, 0), (.022, .012), (.026, .030), (.012, .044), (0, .048)], 7, 'cloth', cap=False).tint((1, .55, .10)), .065, .050, 7, 0, .2, 5)]); o.append(kr.mv(.62, -1.36, .0))
        return join(o)
    # Read from Commons "moat": a soft plume. Dense and white only in the lowest quarter, looser upward; the head breaks up and falls back OUTSIDE the jet, so that the whole is a slim cone, .5 m wide at the top and 2.3 m at the foot, mostly half transparent
    # The soft body is WF.plume, cards of the blended sheet `mistveil` (goes into the _Clear mesh); small single drops on top of it (one thin triangle each) give the grain and break the outline. Inside the float open water with drifting foam
    o.append(raft); T_ = 8.1; k_, big = (.285, .07, .014)[L], (1., 1.9, 4.2)[L]
    def drops(P, D, w, l, c=1.):
        n = len(P); t = nz(np.asarray(D, float)); e = nz(np.cross(t, g.normal(size=(n, 3)))); w, l = [(np.broadcast_to(a, n) * g.uniform(.65, 1.35, n) * big)[:, None] / 2 for a in (w, l)]; V = np.stack([P + t * l + e * w, P + t * l - e * w, P - t * l], 1).reshape(-1, 3); F = np.c_[np.arange(3 * n).reshape(n, 3), np.full(n, -1)]; q = g.random(n); y = np.full(n, .04)
        o.append(Part(V, F, np.stack([np.c_[q, y], np.c_[q + .01, y], np.c_[q, y + .02], np.c_[q, y + .02]], 1), mid('spray'), np.repeat(g.uniform(1.35, 1.75, (n, 1)) * np.broadcast_to(c, n)[:, None] * np.array([[.98, 1., 1.02]]), 3, 0)))
    # the upper half of the jet and its head: the body below belongs to the plume
    n = int(9000 * k_); zt = np.linspace(.05, T_, 400); p = np.interp(zt, [0, 3.4, 5.2, 6.6, 7.7, T_], [.02, .06, .40, 1., 1.1, .25]) * (1 + .28 * np.sin(zt * 5.3 + .6 * np.sin(zt * 2.1))); z = np.interp(g.random(n), np.cumsum(p) / p.sum(), zt); sg = np.interp(z, [0, 2., 5., 8.], [.072, .092, .150, .215]); x, y = g.normal(size=(2, n)) * sg; sp = np.sqrt(2 * 9.8 * np.clip(T_ + .25 - z, .05, None)); x, y = x + .020 * np.sin(z * 4.1), y + .020 * np.cos(z * 3.3)
    drops(np.c_[x, y, z], np.c_[x * 1.2 + g.normal(0, .35, n), y * 1.2 + g.normal(0, .35, n), sp * np.where(g.random(n) < np.clip((z - 5.) / 6, 0, .5), -.6, 1)], .0060, .012 + .0040 * sp, np.interp(z, [0, 2.2, 4.], [1.35, 1.25, 1.]))
    # the head breaks up; the drops fall back outside the jet in fourteen loose curtains and between them. Equal steps of time: many near the turning point, few and long ones below
    n = int(20000 * k_); m_ = 14; ca = np.arange(m_) * 2 * np.pi / m_ + g.uniform(-.18, .18, m_); ch, cr = g.uniform(6.2, 8.1, m_), g.uniform(.62, 1.06, m_); c = g.integers(0, m_, n); lo_ = g.random(n) < .34; a = np.where(lo_, g.random(n) * 6.283, ca[c] + g.normal(0, .085, n)); h = np.where(lo_, g.uniform(4.6, 8.15, n), ch[c] + g.normal(0, .28, n)); R = np.where(lo_, .45 + .95 * g.random(n), cr[c] * g.uniform(.92, 1.30, n)); tf = np.sqrt(h / 4.2); t = tf * g.random(n) ** .86; r = .05 + g.random(n) * .13 + R * (t / tf) ** 1.25; z = h - 4.2 * t ** 2; vz = -8.4 * t; vr = R / tf * 1.1
    drops(np.c_[r * np.cos(a), r * np.sin(a), z] + g.normal(0, .022, (n, 3)), np.c_[vr * np.cos(a), vr * np.sin(a), vz - .2], .0058, .012 + .0046 * -vz)
    n = int(420 * k_); a = g.random(n) * 6.283; t = g.random(n); drops(np.c_[(.25 + 1.25 * t) * np.cos(a), (.25 + 1.25 * t) * np.sin(a), 7.6 * (1 - t ** 1.8) * g.uniform(.6, 1, n) + .05], np.c_[np.cos(a), np.sin(a), -6 * t - .3], .0085, .030)      # a few single ones farther out
    # on the water: low mist and small splashes, 3 m wide
    n = int(3600 * k_); a = g.random(n) * 6.283; r = np.abs(g.normal(.62, .48, n)); r = np.where(r > 1.5, 1.5 * g.random(n), r); drops(np.c_[r * np.cos(a), r * np.sin(a), .012 + g.exponential(.075, n) * (1 + 1.6 * np.exp(-r * 3))], g.normal(size=(n, 3)) * [1, 1, .8], .0060, .018)
    m_ = (170, 60, 10)[L]; q = g.random(m_) * 6.283; rs = .30 + 1.18 * g.random(m_) ** .8; n = int(4200 * k_); c = g.integers(0, m_, n); D = nz(np.c_[g.normal(size=(n, 2)) * .9 + .6 * g.normal(size=(m_, 2))[c], .25 + np.abs(g.normal(size=n))]); d_ = g.random(n) ** .8 * (.04 + .17 * g.random(m_) ** 2.2)[c] * g.uniform(.6, 1.3, n); drops(np.c_[rs[c] * np.cos(q[c]), rs[c] * np.sin(q[c]), 0 * d_ + .010] + D * d_[:, None], D, .0062, .022)
    o.append(WF.plume(st, 8., .3, 1.15, 11))
    for i in range((4, 2, 1)[L]): b = i * 2.4 + .4; r = (.75, 1.02, .90)[i % 3]; o.append(WF.drift(st, (r * math.cos(b), r * math.sin(b), .016 + .004 * i), g.uniform(.36, .56), g.uniform(.28, .42), g.uniform(0, 360), 40 + i, i % 2))
    return join(o)
# ------------------------------------------------------------------ Wiang Kum Kam
# Read from Commons "001 Sunken Temple", "Wiang-kum-kam-wat-thatkhao-partial-from-north", "-wat-pupia", "-wat-nanchang", "-wat-e-kang" (colour from the first, forms from the grey ones):
#  - a low, wide platform of thin flat bricks, 1 to 1.3 m high, in the bottom of a grassy hollow; the narrower fore-part steps in on both sides
#  - its foot steps out in three or four plinths of 3 to 4 courses, the edges worn round, single bricks missing, here and there a whole corner gone
#  - broad stair in front between two low stepped cheek blocks; second, smaller stair at the side
#  - on the floor, two rows of square column stumps, two to eight courses high; at the back the stepped base of the altar, empty
#  - brick pale brown to orange-red, black where water stands; floor of worn bricks with grass in every joint, moss at the foot
@asset('WiangKumKam_RuinBase', 'Wiang Kum Kam', 'ฐานวิหารร้าง เวียงกุมกาม', nbox=24)
def kumkam(st):
    L = st.lod; H_ = st.k == 'H'; g = RNG(960); o = []; c = UMO.c; mg = st.pick((1, 1, 1), (.72, .74, .66), (1, 1, 1)); cg = st.pick((.50, .49, .45), (.60, .54, .47), (1, 1, 1))
    def grey(s):
        f = oldtone(s, 1.5)
        if st.k != 'N' or L > 1: return f
        def t(x, z): x, z = np.asarray(x, float), np.asarray(z, float); q = np.modf(np.abs(np.sin(x * 127.1 + z * 311.7 + s) * 43758.5))[0]; p = np.clip(.12 + .34 * sstep(.15, .75, z) + .55 * nz2(x, z, .7, s + 7), .04, .75); k = (q < p)[:, None] * 1.; return f(x, z) * (1 - k + k * np.array([.60, .74, .86]) * (.74 + .5 * np.modf(q * 57.3)[0])[:, None])
        return t
    kw = lambda s: dict(soot=soft(lambda x, z: .16 + .55 * nz2(x, z, .7, s) + .30 * np.clip(1 - z / .15, 0, 1)), crust=lambda x, z: st.pick(-.05, .30, 0) + .55 * nz2(x, z, .6, s + 1) + .45 * np.clip(1 - z / .30, 0, 1), crustm='umongmoss', crustt=mg, tone=grey(s + 2), tint=st.pick((.84, .68, .52), (.74, .70, .58), (1, 1, 1)), lost=lambda x, z: st.pick(.03, .08, 0) + .5 * np.clip(nz2(x, z * .4, .45, s + 3) - .42, 0, 1) * (z > .5))
    prof = lambda z: .56 * (z < 4 * c) + .36 * (4 * c <= z < 8 * c) + .20 * (8 * c <= z < 10 * c) + .10 * (10 * c <= z < 11 * c) + .0 * (11 * c <= z < 16 * c) + .06 * (16 * c <= z < 17 * c) + .12 * (17 * c <= z)
    hx, y0, y1 = 4.35, -6.2, 8.2; nh = 19; hT = nh * c; o.append(stack(st, hT, lambda z: (-hx - prof(z), hx + prof(z), y0 - prof(z), y1 + prof(z)), 961, UMO, 'fblr', .10, cap=cg, **kw(962))); fx, fy = 2.9, -8.6; nf = 16; o.append(stack(st, nf * c, lambda z: (-fx - prof(z), fx + prof(z), fy - prof(z), y0 + .1), 970, UMO, 'flr', .10, cap=cg, **kw(971)))
    def floor_(x0, x1, ya, yb, z, s):
        """worn bricks laid flat; earth in the joints; moss swells out of the joints and closes over the bricks in soft cushions"""
        wn = lambda x, y: nz2(x, y, .42, s + 2) + .42 * nz2(x, y, 1.5, s + 3) + .22 * nz2(x, y, 5., s + 5, 2); lv = lambda x, y: .012 + (.030 * nz2(x, y, .9, s) + .010 * nz2(x, y, 3., s + 1)) * np.clip(np.minimum(np.minimum(x - x0, x1 - x), np.minimum(y - ya, yb - y)) / .3, 0, 1); lim = st.pick(.17, -.02, 9)
        nx, ny = ((int((x1 - x0) / st.pick(.11, .15, .2)), int((yb - ya) / st.pick(.11, .15, .2))), (30, 44), (3, 3))[L]; X, Y = np.meshgrid(np.linspace(x0, x1, nx), np.linspace(ya, yb, ny), indexing='ij'); W_ = wn(X.ravel(), Y.ravel()).reshape(X.shape); sw = np.clip((W_ - lim) / .45, -.6, 1); Z = z + lv(X.ravel(), Y.ravel()).reshape(X.shape) + (np.where(sw > 0, .034 * np.clip(sw, 0, 1) ** .7, .010 * sw) - .022 if L == 0 else -.004); p = orientto(boxuv(grid(np.stack([X, Y, Z], -1), 'brickwall')), (0, 0, 1)); w = wn(p.v[:, 0], p.v[:, 1]); k = sstep(lim - .25, lim + .22, w)[:, None]
        if L: return p.cp(c=(1 + .25 * nz2(p.v[:, 0], p.v[:, 1], 1.4, s + 4))[:, None] * (np.array(st.pick((.86, .66, .50), (.50, .47, .38), (1, 1, 1))) * (1 - k) + k * np.array(st.pick((.42, .52, .20), (.24, .32, .13), (1, 1, 1)))))
        cf = wn(*p.v[p.f].mean(1)[:, :2].T); p = p.cp(m=np.where(cf > lim - .12, mid('umongmoss'), mid('soil')), c=np.where((w > lim - .12)[:, None], np.array(st.pick((1.25, 1.30, .80), (.62, .70, .42), (1, 1, 1))), np.array(st.pick((.95, .85, .70), (.6, .62, .5), (1, 1, 1)))) * (1 + .35 * nz2(p.v[:, 0], p.v[:, 1], 2.2, s + 6))[:, None])
        bl_, bw = .300, .152; rows = int((yb - ya - .02) / (bw + .010)); q = RNG(s + 9); C_ = []
        for r in range(rows):
            u = x0 + .01 - q.random() * .15 - (r % 2) * .15
            while u < x1 - .04: l = bl_ * (1 + .05 * q.normal()); a, b_ = max(u, x0 + .01), min(u + l, x1 - .01); C_.append(((a + b_) / 2, ya + .01 + (r + .5) * (bw + .010), b_ - a)) if b_ - a > .05 else 0; u += l + .010 + .006 * q.random()
        C_ = np.array(C_); w = wn(C_[:, 0], C_[:, 1]); keep = q.random(len(C_)) > st.pick(.02, .07, 0) + .5 * (w > lim + .42); C_, w = C_[keep], w[keep]; n = len(C_)
        vt = np.array([(-.5, -.5, 0), (.5, -.5, 0), (.5, .5, 0), (-.5, .5, 0)], float); u_ = Part(np.r_[vt * [.94, .90, 1], vt - [0, 0, 1]], [[0, 1, 2, 3], [4, 5, 1, 0], [5, 6, 2, 1], [6, 7, 3, 2], [7, 4, 0, 3]], None, mid('gatebrick')); u_ = orientto(u_, (0, 0, 1)) if False else u_
        S_ = np.c_[C_[:, 2], np.full(n, bw) * (1 + .05 * q.normal(size=n)), np.full(n, .020)]; vv = arr(u_, rots('z', q.normal(size=n) * 1.3) @ rots('x', q.normal(size=n) * 1.1) @ rots('y', q.normal(size=n) * .7), np.c_[C_[:, :2], z + lv(C_[:, 0], C_[:, 1]) + .004 * q.normal(size=n)], S_); vv = boxuv(vv); vv = vv.cp(uv=vv.uv + np.repeat(q.random((n, 2)) * 3, 5, 0)[:, None])
        g_ = sstep(lim - .42, lim + .10, w)[:, None]; t = np.array(st.pick((.86, .70, .53), (.58, .55, .45), (1, 1, 1))) * (.80 + .20 * q.normal(size=(n, 1)).clip(-1.6, 1.6) + .22 * nz2(C_[:, 0], C_[:, 1], .8, s + 4)[:, None]) * (1 - .72 * (q.random((n, 1)) < .10)); li = (q.random(n) < np.clip(st.pick(.33, 0, 0) + st.pick(.55, 0, 0) * nz2(C_[:, 0], C_[:, 1], .55, s + 11), 0, .8)) if st.k == 'N' else np.zeros(n, bool); t = np.where(li[:, None], np.array([1.42, 1.10, .80]) * (.82 + .30 * nz2(C_[:, 0], C_[:, 1], 3., s + 12))[:, None], t); vv = vv.cp(m=np.where(np.repeat(li, 5), mid('lichenbrick'), vv.m)); t = t * (1 - .62 * g_) + g_ * .62 * np.array(st.pick((.30, .36, .15), (.17, .22, .10), (1, 1, 1))); return join([p, vv.cp(c=np.repeat(np.clip(t, .05, 1.3), 8, 0))])
    o += [floor_(-hx - .05, hx + .05, y0 - .05, y1 + .05, hT, 975), floor_(-fx - .05, fx + .05, fy - .05, y0 - .1, nf * c, 985)]
    for i, y in enumerate((-4.7, -2.0, .7, 3.4)):                              # stumps of the columns
        for s in (-1, 1): k = int(g.integers(2, st.pick(9, 7, 6))); r = RNG(990 + 2 * i + s); o.append(stack(st, k * c, lambda z, s=s, y=y, k=k: (s * 1.95 - .40 - .07 * (z < 2 * c), s * 1.95 + .40 + .07 * (z < 2 * c), y - .40 - .07 * (z < 2 * c), y + .40 + .07 * (z < 2 * c)), 1000 + 7 * i + s, UMO, 'fblr', .10, cap=(.58, .52, .45), z0=0., **kw(1010 + i)).rot('z', 0).mv(0, 0, hT))
    for s, W_ in ((-1, ((-6.15, -4.75, 9), (-4.70, -3.9, 4), (-3.0, -1.35, 6), (-1.3, .2, 3), (1.5, 2.6, 8), (4.3, 6.1, 5), (6.7, 8.15, 11))), (1, ((-6.15, -5.0, 6), (-4.2, -2.4, 3), (-1.2, .1, 7), (3.3, 5.2, 4), (5.25, 6.3, 8), (6.9, 8.15, 6)))):
        for i, (ya_, yb_, k) in enumerate(W_):
            kq = kw(1140 + 9 * i + s); hh_ = k * c; kq['soot'] = soft(lambda x, z, hh_=hh_: .25 + .75 * np.clip((z - hh_ + 3.2 * c) / (2.2 * c), 0, 1) + .4 * nz2(x, z, 1.3, 1149)); kq['lost'] = lambda x, z: st.pick(.03, .06, 0) + 0 * x; e_ = lambda z, k=k, i=i: .11 * int(z / c * .45) * (i % 2 * 2 - 1); o.append(stack(st, hh_, lambda z, s=s, a=ya_, b=yb_, k=k, e_=e_: (min(s * 3.72, s * (4.36 - .02 * int(z / c))), max(s * 3.72, s * (4.36 - .02 * int(z / c))), a + max(0, e_(z)), b - max(0, -e_(z))), 1160 + 11 * i + s, UMO, 'fblr', .10, cap=st.pick((.34, .29, .23), (.24, .26, .18), (1, 1, 1)), **kq).mv(0, 0, hT))
    ap = lambda z: .22 * (z < 3 * c) + .10 * (3 * c <= z < 5 * c) + 0. * (5 * c <= z < 9 * c) + .08 * (z >= 9 * c); o.append(stack(st, 11 * c, lambda z: (-1.75 - ap(z), 1.75 + ap(z), 5.3 - ap(z), 7.4 + ap(z)), 1060, UMO, 'fblr', .10, cap=cg, **kw(1061)).mv(0, 0, hT)); o.append(stack(st, 4 * c, lambda z: (-1.1, 1.1, 5.8, 7.0), 1070, UMO, 'fblr', .10, cap=cg, **kw(1071)).mv(0, 0, hT + 11 * c))
    ns = 6; rise = nf * c / ns; run = .30
    for i in range(ns): o.append(stack(st, (i + 1) * rise, lambda z, i=i: (-1.15, 1.15, fy - .1 - (ns - i) * run, fy + .02), 1080 + i, UMO, 'f', .06, cap=(.70, .62, .54), **{k_: v_ for k_, v_ in kw(1090).items() if k_ != 'lost'})) if L < 2 or i % 3 == 2 else None
    for s in (-1, 1):
        for a, k in ((2.05, 5), (1.35, 10), (.62, 15)): o.append(stack(st, k * c, lambda z, s=s, a=a: (min(s * 1.17, s * 1.72), max(s * 1.17, s * 1.72), fy - .10 - a, fy + .02), 1100 + k + s, UMO, 'flr', .08, cap=(.62, .56, .48), **kw(1110)))
    for i in range(5): o.append(stack(st, (i + 1) * hT / 5, lambda z, i=i: (hx + .05, hx + .56 + (5 - i) * .29, 1.2, 2.9), 1120 + i, UMO, 'fbr', .06, cap=(.70, .62, .54), **{k_: v_ for k_, v_ in kw(1130).items() if k_ != 'lost'})) if L < 2 or i in (2, 4) else None
    if L < 2:                                                                  # fallen bricks
        n = st.pick(46, 150, 0) // (1, 3)[L]; a = g.random(n); sd = g.integers(0, 4, n); u = g.uniform(-1, 1, n); d = .25 + 1.0 * g.random(n) ** 2; X = np.where(sd < 2, u * 5, np.where(sd == 2, -1, 1) * (hx + .56 + d)); Y = np.where(sd == 0, y1 + .56 + d, np.where(sd == 1, fy - .7 - d, 1 + u * 7)); k = ~((sd == 1) & (np.abs(X) < 1.9)); b = box(.29, .15, .052, .006 if L == 0 else 0, 'gatebrick'); o.append(arr(b, (rots('z', g.random(n) * 360) @ rots('x', g.normal(size=n) * 9))[k], np.c_[X, Y, .022 + .03 * g.random(n)][k], (.7 + .4 * g.random((n, 3)))[k], (np.array(st.pick((.86, .76, .68), (.52, .52, .46), (1, 1, 1))) * (1 + .5 * (g.random((n, 1)) - .5)))[k], g.random((n, 2))[k] * 3))
    if L == 0:
        I = []
        for i in range(st.pick(26, 34, 0)): sd = i % 4; u = g.uniform(-1, 1); x, y = ((u * 5, y1 + .62), (-hx - .62, 1 + u * 7), (hx + .62, 1 + u * 7), (math.copysign(2.2 + 1.4 * abs(u), u), fy - .66))[sd]; I.append((('GrassTuft_A', 'GrassTuft_B')[i % 2], x, y, 0, g.random() * 360, .35 + .35 * g.random()))
        I += [(('GrassTuft_B', 'GrassTuft_A')[i % 2], g.uniform(-4, 4), g.uniform(-6, 5), hT + .01, g.random() * 360, st.pick(.22, .5, 0) + .15 * g.random()) for i in range(st.pick(14, 16, 0))] + ([('FernCluster', -4.4, 4., .75, 0, .5), ('FernCluster', 2.8, -8.7, .8, 40, .5), ('FernCluster', .9, 5.25, hT + .3, 10, .5), ('LeafLitter', -1.5, 2, hT + .03, 0, 1.), ('LeafLitter', 2.2, -3.4, hT + .03, 60, 1.), ('MossPatch', -.4, -7.4, nf * c + .02, 0, .9)] if H_ else [])
        o += growth(st, 0, 0, I)
    if not H_: o += [flowers(st, .16, 4).mv(-.45, 5.45, hT + 11 * c + .01), flowers(st, .14, 5).mv(.4, 5.42, hT + 11 * c + .01)]
    return lamps(st, join([p for p in o if p is not None]), [(-.62, 5.42, hT + 11 * c + .2), (-.05, 5.40, hT + 11 * c + .2), (.52, 5.44, hT + 11 * c + .2)], (.24, 5.46, .13, 5, hT + 11 * c + .2))
# ------------------------------------------------------------------ the scripture library of Wat Chiang Man
# Read from Commons "006 Ho Trai of Wat Chiang Man" (front) and "005 Ho Trai from Side", both enlarged:
#  - timber house of one room with a veranda all round, on a white frame of square posts and beams that stands in a pond; water deep green, pond edge brick with a white coping, grass outside
#  - veranda front 5.3 m wide: two inner posts 2.7 m apart, two outer ones; brown floor boards with a thick edge beam, open landing in front of the door
#  - between the inner posts a golden carved panel with TWO round arches that meet in a hanging point; same in small in the side bays; above it a band and a triangle: gold scrolls on blue glass
#  - walls dark maroon with rows of golden drop-shaped medallions; door in a broad golden frame, four panels with golden flower vases
#  - balustrade of brown pierced panels, 0.8 m, with little posts and a moulded foot; golden openwork brackets from the outer posts to the eaves
#  - roof in two steps, steep above, flatter below, eaves sagging slightly; small grey-brown tiles with pale patches of newer ones; dark red eave boards
#  - bargeboards of bleached grey-white wood with a row of flame teeth; at every end a tall flame-shaped hook; the ridge ends in a long thin finial
def drops(st, P, h=.21):
    """golden drop medallions at (x, z), front to -y at y=0"""
    if st.lod == 2 or not len(P): return Part()
    if st.lod: return join([prism([(0, -h * .5), (h * .34, -h * .1), (0, h * .55), (-h * .34, -h * .1)], .006, 0, 'gilt').mv(x, -.004, z) for x, z in P])
    t = np.linspace(0, 2 * np.pi, 15); r = h * .36; ring_ = np.c_[r * np.sin(t) * (1 - .55 * np.clip(-np.cos(t), 0, 1) ** 1.5), -r * np.cos(t) * np.where(np.cos(t) < 0, 1.75, 1.05)]; u = join([fret(ring_, .017, .010), prism([(0, -h * .28), (h * .17, -h * .20), (h * .235, -h * .03), (h * .15, h * .16), (0, h * .43), (-h * .15, h * .16), (-h * .235, -h * .03), (-h * .17, -h * .20)], .010, 0, 'gilt')]); n = len(P); return arr(u, np.repeat(np.eye(3)[None], n, 0), np.c_[P[:, 0], np.full(n, -.005), P[:, 1]])
def pierced(st, w, seed=0, broken=False, h=.80):
    """balustrade panel of pierced boards, x -w/2..w/2"""
    m, t = 'agedteak', st.pick((1.42, .84, .76), (.66, .52, .46), (1, 1, 1)); L = st.lod; b = (.008, 0, 0)[L]; o = [box(w, .12, .06, b, m, True).mv(0, 0, h - .06), box(w, .07, .05, 0, m, True).mv(0, 0, h - .13), box(w, .10, .10, b, m, True), box(w, .14, .045, b, m, True)]; g = RNG(seed)
    if L == 2: return join(o + [box(w, .02, h - .2, 0, m, True).mv(0, 0, .09)]).tint(t)
    k = max(1, round(w / .235)); u = w / k; z0, z1 = .10, h - .13; dz = (z1 - z0) / 3
    for i in range(k):
        if broken and g.random() < .28: continue
        x = -w / 2 + (i + .5) * u; o.append(box(.035, .024, z1 - z0, 0, m, True).mv(x - u / 2 + .0175, 0, z0))
        for r in range(3): zc = z0 + (r + .5) * dz; o += [fret([(x - u * .46, zc - dz * .46 * s), (x, zc), (x + u * .46, zc + dz * .46 * s)], [.040, .066, .040], .018 + .004 * (s > 0), m) for s in (-1, 1)]; o += [box(u, .022, .026, 0, m).mv(x, 0, z0 + (r + 1) * dz)] if r < 2 else []
    return join(o).tint(t)
def flamehook(st, H, m='greywood'):
    """tall flame-shaped end of a bargeboard; rises from the origin and sweeps out to +x"""
    P = catmull(np.array([(-.16, 0, .02), (.06, 0, -.02), (.24, 0, .10), (.26, 0, .32), (.16, 0, .52), (.20, 0, .74), (.32, 0, 1.0)]) * H, 4); n = len(P); r = np.interp(np.linspace(0, 1, n), [0, .2, .45, .7, 1], [.05, .085, .075, .048, .004]) * H; o = [fret(P[:, [0, 2]], r * 2, .055, m)]
    if st.lod == 0: o += [K.leaf(.20 * H, .10 * H, .03, m, c, .5, 5).rot('y', a).mv(P[k][0], 0, P[k][2]) for k, a, c in ((5, 100, .6), (8, 70, .5), (11, 60, .5), (14, 75, .5), (9, -50, -.5), (13, -40, -.5), (17, 80, .4))]
    return join(o)
@asset('WatChiangMan_HoTrai', 'Old City', 'หอไตรวัดเชียงมั่น', nbox=18)
def hotrai(st):
    L = st.lod; H_ = st.k == 'H'; g = RNG(1200); o = []; F = 1.75; XI, XO, YP = 1.36, 2.63, 3.9; L0 = L == 0; mir = lambda p, s: p if s > 0 else p.sc(-1, 1, 1)
    mar = lambda p: p.tint(st.pick((1.50, .74, 1.10), (.80, .52, .58), (1, 1, 1))); br = lambda p: p.mat('agedteak').tint(st.pick((1.42, .84, .76), (.66, .52, .46), (1, 1, 1))); gl = lambda p: p.tint(st.pick((1.0, .92, .74), (.56, .50, .40), (1, 1, 1))); pw = lambda p: p.mat('rainlime').tint(st.pick((1.12, 1.08, .96), (.62, .64, .56), (1, 1, 1))); wh = 'limeclean'; ow = 'oldwood'
    ys = np.array([-3.9, -2.3, -.75, .85, 2.45, 3.9]); xs = (-XO, -XI, XI, XO)
    # pond
    PX, PY = 4.9, 6.5; o.append(orientto(grid(np.array([[[a, b, .05] for b in np.linspace(-PY, PY, 6)] for a in np.linspace(-PX, PX, 5)]), 'water'), (0, 0, 1))); cop = []; bv = .02 * (L < 2)
    for s in (-1, 1): cop += [box(.34, 2 * PY + .68, .10, bv, wh, True).mv(s * (PX + .17), 0, .34), box(2 * PX, .34, .10, bv, wh, True).mv(0, s * (PY + .17), .34), box(.24, 2 * PY + .58, .34, 0, wh, True).mv(s * (PX + .20), 0, 0), box(2 * PX + .1, .24, .34, 0, wh, True).mv(0, s * (PY + .20), 0)]
    for sx in (-1, 1):
        for sy in (-1, 1): cop += [box(.42, .42, .62, bv, wh, True).mv(sx * (PX + .17), sy * (PY + .17), 0), box(.50, .50, .07, bv * .7, wh, True).mv(sx * (PX + .17), sy * (PY + .17), .60), lathe([(.13, 0), (.15, .05), (.17, .13), (.12, .24), (.04, .33), (0, .38)], (14, 7, 5)[L], wh, cap=False).mv(sx * (PX + .17), sy * (PY + .17), .67)]
    if L0:
        kw = dict(z0=.02, tone=oldtone(1203), soot=soft(lambda x, z: .55 + .4 * nz2(x, z, 1.2, 1204)))
        for i, (hw, r, d) in enumerate(((PX, 0, PY), (PX, 180, PY), (PY, 90, PX), (PY, -90, PX))): o.append(lay(st, .30, lambda z, hw=hw: [(-hw, hw)], 1201 + i, GATE, **kw).mv(0, d + .055, 0).rot('z', r))
    else: o += [box(2 * PX + .1, .05, .34, 0, 'brickwall', True).mv(0, s * (PY + .06), 0).tint((.6, .55, .5)) for s in (-1, 1)] + [box(.05, 2 * PY + .1, .34, 0, 'brickwall', True).mv(s * (PX + .06), 0, 0).tint((.6, .55, .5)) for s in (-1, 1)]
    # white frame in the water
    fr = [box(.24, .24, F - .38, .014 * L0, wh, True).mv(x, y, -.02) for x in xs for y in ys] + [box(2 * XO + .24, .22, .20, .012 * L0, wh, True).mv(0, y, F - .42) for y in ys] + [box(.20, 2 * YP + .22, .18, .012 * L0, wh, True).mv(x, 0, F - .41) for x in xs]; wf = limeage(join(cop + fr), st, 1210, 1., st.pick(0, .34, 0)); k = np.clip(1 - np.abs(wf.v[:, 2] - .10) / .16, 0, 1) * (np.abs(wf.v[:, 0]) < 4) * (np.abs(wf.v[:, 1]) < 5); o.append(wf.cp(c=wf.c * (1 - k[:, None] * [.55, .50, .62])))
    # floor
    Y0, Y1 = -YP - .72, YP + .16; n = (22, 6, 1)[L]; w = (2 * XO + .30) / n
    for i in range(n): p = br(box(w - .006, Y1 - Y0, .045, 0, ow, True)); o.append(p.cp(c=p.c * g.uniform(.78, 1.05)).mv(-XO - .15 + (i + .5) * w, (Y0 + Y1) / 2, F - .045))
    o += [br(box(2 * XO + .36, .10, .20, .01 * L0, ow, True)).mv(0, y, F - .225) for y in (Y0 + .03, Y1 - .03)] + [br(box(.10, Y1 - Y0, .20, .01 * L0, ow, True)).mv(s * (XO + .14), (Y0 + Y1) / 2, F - .225) for s in (-1, 1)] + [orientto(boxuv(grid(np.array([[[a, b, F - .05] for b in (Y0, Y1)] for a in (-XO - .1, XO + .1)]), 'teakdark')), (0, 0, -1))]
    cv1 = K.curve((0, F + 5.86), (2.12, F + 3.42), .11); cv2 = K.curve((1.55, F + 3.40), (3.38, F + 2.06), .09); z1 = lambda x: np.interp(np.abs(x), cv1[:, 0], cv1[:, 1]); z2 = lambda x: np.interp(np.abs(x), cv2[:, 0], cv2[:, 1])
    # posts: square, maroon, gold pattern on the front ones
    for x in xs:
        for y in ys:
            inner = abs(x) < 2
            if inner and -2.4 < y < 2.5: continue
            top = float(z1(x) if inner else z2(x)) - .16 - F; o.append(mar(box(.17, .17, top, .010 * L0, ow, True)).mv(x, y, F))
            if y < -3 and L < 2: o.append(gl(box(.125, .012, top - 1.0, 0, 'goldlace', True)).mv(x, y - .088, F + .95))
    # room: four boarded walls, each made facing -y and turned into place
    yw, yb, zt = -2.3, 2.45, 3.45; ym = (yw + yb) / 2
    for w, d, r in ((2 * XI, -yw + ym, 0), (2 * XI, yb - ym, 180), (yb - yw, XI, 90), (yb - yw, XI, -90)):
        q = [mar(box(w, .08, zt, 0, ow, True)).mv(0, .04, 0)]; nx = max(2, round(w / .335)); X = -w / 2 + (np.arange(nx) + .5) * w / nx; P = np.array([(x, z + (.152 if i % 2 else 0)) for i, x in enumerate(X) for z in np.arange(.20, 3.05, .305) if not (r == 0 and abs(x) < .56 and z < 2.2)])
        if H_: P = P[g.random(len(P)) > .22]
        q.append(gl(drops(st, P, .25)))
        if L0: q += [mar(box(.022, .014, zt, 0, ow, True)).mv(-w / 2 + i * w / nx, -.004, 0) for i in range(1, nx)] + [mar(box(w, .014, .020, 0, ow)).mv(0, -.004, z) for z in (.05, .98, 1.9, 2.8)]
        o.append(join(q).mv(0, -d, 0).rot('z', r).mv(0, ym, F))
    # door
    d = [gl(box(a, .05, b, .008 * L0, 'goldlace')).mv(x, -.02, z) for a, b, x, z in ((.10, 1.98, -.42, .99), (.10, 1.98, .42, .99), (.94, .10, 0, 1.96), (.94, .07, 0, .035), (.74, .05, 0, .92), (.74, .05, 0, 1.62), (.05, 1.55, 0, .80))] + [mar(box(.76, .03, 1.9, 0, ow)).mv(0, .0, .98)]
    if L0:
        vase = join([K.leaf(.36, .10, .014, 'gilt', 0, .45, 5)] + [mir(K.leaf(l, .065, .012, 'gilt', .4, .5, 4).rot('y', a), s).mv(s * .02, 0, z) for s in (-1, 1) for l, a, z in ((.20, 38, .06), (.16, 48, .20))] + [lathe([(.02, 0), (.045, .02), (.05, .07), (.02, .11)], 8, 'gilt', cap=False)]); d += [gl(vase).mv(sx * .195, -.03, z) for sx in (-1, 1) for z in (.24, 1.08)] + [gl(box(.68, .02, .20, 0, 'goldlace')).mv(0, -.012, 1.78)]
    o.append(join(d).mv(0, yw - .02, F))
    # golden carved panels in the gable planes, front and back
    cr = lambda P, k: catmull(np.array([(a, b, 0) for a, b in P]), k)[:, :2]; c0 = cr([(1.28, 1.90), (1.10, 1.92), (.97, 2.08), (.74, 2.35), (.44, 2.50), (.17, 2.42), (0, 2.10)], 3); low = np.r_[c0, (c0 * [-1, 1])[::-1][1:]]; slow = np.r_[cr([(1.45, 1.62), (1.58, 1.64), (1.70, 1.80), (1.85, 1.88), (1.98, 1.72)], 2), cr([(1.98, 1.72), (2.12, 1.88), (2.27, 1.82), (2.42, 1.64), (2.55, 1.60)], 2)[1:]]
    zz = np.linspace(3.70, 5.66, 7 if L < 2 else 3); tri = np.c_[np.maximum(np.interp(zz + F + .19, cv1[::-1, 1], cv1[::-1, 0]), .02), zz]; tri[0, 0] = min(tri[0, 0], 1.30); xt = np.linspace(2.55, 1.45, 5); stop = np.c_[xt, z2(np.maximum(xt, 1.56)) - F - .20]; gc = 'libraryvine'
    G_ = [gl(prism(np.r_[low, [(-1.28, 3.16), (1.28, 3.16)]], .05, 0, gc)), gl(prism([(-1.28, 3.24), (1.28, 3.24), (1.28, 3.60), (-1.28, 3.60)], .05, 0, gc)), gl(prism(np.r_[tri * [-1, 1], tri[::-1]], .05, 0, gc))] + [gl(prism(np.r_[slow, stop] * [s, 1], .05, 0, gc)) for s in (-1, 1)]
    e = lambda P, r: gl(sweep(np.c_[P[:, 0], np.full(len(P), -.035), P[:, 1]], rect(r, r * .8, r * .2), 'gilt', up=(0, -1, 0))); G_ += [e(low, .045)] + [e(slow * [s, 1], .038) for s in (-1, 1)] + [e(tri * [s, 1], .05) for s in (-1, 1)] + [gl(box(2.62, .10, .075, .01 * L0, 'goldlace')).mv(0, -.01, z) for z in (3.20, 3.65)]
    if L0:                                                                     # scrolls that stand out of the carving
        sc_ = [((.88, 2.78), .27, 200, -190), ((.34, 2.86), .22, 200, -190), ((.42, 4.02), .24, 230, -170)] + [((cx, 3.42), .145, 90 + 180 * (i % 2), -250 + 180 * (i % 2)) for i, cx in enumerate((.26, .86))]; G_ += [gl(mir(fret(curl(c, r, a, b, 14, .22), np.interp(np.linspace(0, 1, 14), [0, .25, .8, 1], [.12, .36, .24, .34]) * r + .012, .035), s)).mv(0, -.030, 0) for c, r, a, b in sc_ for s in (-1, 1)] + [gl(K.leaf(.70, .26, .03, 'gilt', 0, .4, 6)).mv(0, -.03, 4.0)]
    G_ = join(G_).mv(0, 0, F); o += [G_.mv(0, -YP, 0), G_.rot('z', 180).mv(0, YP, 0)]
    # balustrade
    cor = join([br(box(.13, .13, .92, .01 * L0, ow, True)), br(box(.17, .17, .05, .008 * L0, ow, True)).mv(0, 0, .86)]); yf, yk = -YP - .16, YP + .10; run = [(x, yk, 0, 1.32) for x in (-1.98, -.66, .66, 1.98)]; yy = np.r_[yf, ys[1:-1], yk]
    for s in (-1, 1): run += [(s * (XO + XI) / 2, yf, 0, XO - XI + .06)] + [(s * (XO + .06), (a + b) / 2, 90, b - a - .02) for a, b in zip(yy[:-1], yy[1:])]; o += [cor.mv(s * x, y, F) for x, y in ((XI - .02, yf), (XO + .06, yf), (XO + .06, yk))]
    for i, (x, y, r, w) in enumerate(run): o.append(pierced(st, w, i, H_ and i % 3 == 1).rot('x', st.pick(0, g.normal() * 2, 0)).rot('z', r).mv(x, y, F))
    if L0: b_ = gl(K.bracket(st, .95, .60, gc, 'gilt')); o += [b_.rot('z', 90 * s).mv(s * (XO + .08), y, F + 1.98) for s in (-1, 1) for y in ys]
    elif L == 1: o += [gl(prism([(0, 1.10), (s * .55, 1.72), (0, 1.95)], .04, 0, gc)).mv(s * (XO + .08), y, F) for s in (-1, 1) for y in ys]
    # roofs
    sz = (.165, .150, .016); tl = st.pick((.36, .31, .27), (.26, .25, .20), (1, 1, 1)); ya = -YP - .82
    for j, (cv, a) in enumerate(((cv1, ya), (cv2, ya + .16))):
        for s in (0, 180):
            p = rtiles(st, cv, a, -a, 1230 + j * 5 + s, m='tilepale', tint=tl, size=sz)
            if L0 and st.k != 'S':                                             # greyed clay with drifts of pale newer tiles
                n = 12; q = int(p.f[p.m == mid('tilepale')].max() + 1) // n; ctr = p.v[:q * n].reshape(q, n, 3).mean(1); w = nz2(ctr[:, 1] + s, ctr[:, 2] * 2.4, .9, 1240 + j) + .5 * nz2(ctr[:, 1], ctr[:, 2] * 3, 3., 1241 + j) > st.pick(.42, .62, 9); c = p.c.copy(); c[:q * n] *= np.repeat(np.where(w[:, None], np.array(st.pick((2.0, 1.95, 1.75), (1.5, 1.5, 1.4), (1, 1, 1))), np.array((1., 1., 1.))), n, 0); p = p.cp(c=c)
            o.append(p.rot('z', s))
        for s in (-1, 1):
            q = cv[::(4, 8, 23)[L]] - [0, .09]; o.append(mar(orientto(boxuv(grid(np.stack([np.c_[s * q[:, 0], np.full(len(q), y), q[:, 1]] for y in np.linspace(a + .05, -a - .05, 4)], 1), ow)), (0, 0, -1)))); o.append(mar(box(.045, -2 * a - .1, .17, .006 * L0, ow)).mv(s * (cv[-1][0] - .03), 0, cv[-1][1] - .08))
            if L0: o += [mar(sweep(np.c_[s * cv[::6, 0], np.full(len(cv[::6]), y), cv[::6, 1] - .13], rect(.05, .07, 0), ow)) for y in np.arange(ya + .45, -ya, .52)]
    o += [mar(box(.06, 2 * YP + .2, .62, 0, ow)).mv(s * 1.44, 0, F + 3.20) for s in (-1, 1)]; yr_ = np.linspace(ya + .02, -ya - .02, (14, 5, 2)[L]); o.append(sweep(np.c_[0 * yr_, yr_, F + 5.89 - .10 * np.sin(np.linspace(0, np.pi, len(yr_)))], [(-.13, -.10), (.13, -.10), (.10, .02), (.04, .07), (-.04, .07), (-.10, .02)], 'greywood', up=(0, 0, 1)).tint((.8, .78, .74)))
    # bargeboards, flame teeth, hooks, finials
    lf = K.leaf(.17, .085, .025, 'greywood', .5, .5, 4)
    for e_ in (-1, 1):
        for cv, y, hh in ((cv1, -ya, .84), (cv2, -ya - .16, .74)):
            q = resample(np.c_[cv[:, 0] + .02, 0 * cv[:, 0], cv[:, 1] + .03], (17, 8, 3)[L]); n = int(np.linalg.norm(np.diff(q, axis=0), axis=1).sum() / .115); T = resample(q, n); tg = nz(np.gradient(T, axis=0)); a_ = np.degrees(np.arctan2(tg[:, 2], tg[:, 0]))
            for s in (-1, 1):
                if H_ and e_ > 0 and s > 0 and cv is cv2: continue
                o.append(pw(sweep(np.c_[s * q[:, 0], np.full(len(q), e_ * y), q[:, 2]], rect(.055, .25, .010 * L0), 'greywood'))); o += [pw(mir(lf, s).rot('y', -s * a_[i])).mv(s * T[i][0], e_ * y, T[i][2] + .10) for i in range(1, n - 1) if not (H_ and g.random() < .3)] if L0 else []; o += [pw(mir(flamehook(st, hh), s)).mv(s * (cv[-1][0] + .02), e_ * y, cv[-1][1] + .02)] if L < 2 else []
        o += [pw(K.chofa(st, .95, 'greywood')).rot('z', 0 if e_ < 0 else 180).mv(0, -e_ * ya * 1., F + 5.86)] if L < 2 else []
    o += [cyl(.010, .010, .30, 4, 0, 'metal').mv(0, -3.05, F + 2.85), lathe([(0, -.07), (.05, -.05), (.06, 0), (.03, .05)], (10, 6, 4)[L], 'glow', cap=False).mv(0, -3.05, F + 2.82)]
    if L0:
        I = [('LotusPads', -3.6, -4.9, .055, 0, .58), ('LotusPads', 3.7, 4.5, .055, 90, .50)] + [('GrassTuft_A', s * (PX + .55), y, 0, y * 60, .45) for s in (-1, 1) for y in (-5.2, -1.4, 2.6)] + [('GrassTuft_A', x, -PY - .55, 0, x * 60, .45) for x in (-3.6, .8, 3.2)]
        if H_: I += [('WaterHyacinth', 3.4, -4.6, .05, 0, 1.), ('WaterHyacinth', -3.8, 1., .05, 50, 1.), ('WaterHyacinth', 1.2, -5.6, .05, 90, 1.), ('IvyWall', -2.0, 4.12, F - .3, 180, .7), ('FernCluster', 1.9, -3.2, F, 0, .4), ('LeafLitter', .3, -4.2, F + .005, 0, .7), ('FernCluster', -2.4, 1.6, F + 2.75, 0, .4)]
        o += growth(st, 0, 0, I)
    return join(o)
