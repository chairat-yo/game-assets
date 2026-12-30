"""Stupas and halls of the old city, rebuilt from photographs (list 2): Chedi Luang, Chiang Man, Lok Moli, Chet Yot, Ku Tao.
Proportions were taken by fitting cameras to several photographs of each monument, not by eye.
Shared tools first: moulded walls on any plan with weathering per moulding, pierced parapets, elephants, crowned nagas, weeds."""
import numpy as np, math
from .geo import *
from . import kit as K, sdf as D
from .kit import LOD, horn, leaf
from .assets import asset
from .a_chedi import orientto, around, flowers
A2 = lambda *a: np.array(a, float)
BLACK = A2(.085, .082, .076); BRICKBLACK = A2(.135, .175, .22); MOSS = A2(.50, .60, .33)
# ------------------------------------------------------------------ moulded walls
def offs(plan, d):
    """closed counter-clockwise outline moved outwards by d (n,) with sharp corners -> (n, k, 2), and the corner directions"""
    p = np.asarray(plan, float); e = np.roll(p, -1, 0) - p; n = nz(np.stack([e[:, 1], -e[:, 0]], 1)); a, b = np.roll(n, 1, 0), n; m = (a + b) / np.maximum(1 + (a * b).sum(1, keepdims=True), .3); return p[None] + m[None] * np.asarray(d, float).reshape(-1, 1, 1), m, n
def dirtcol(P, dirt, st, seed=0, moss=.0, tone=.14, black=None):
    """vertex tint of old masonry. dirt 0..1 per vertex: black skin; the edge is broken by soft noise and by runs of rain below ledges"""
    a = vnoise(P, .33, seed, 3); b = vnoise(P * [1, 1, .10], 1.7, seed + 1, 2); s = vnoise(P, 1.3, seed + 2, 2); k = sstep(.30, .85, dirt * st.pick(1, 1.35, .3) + .42 * a + .34 * b * (dirt > .02) + .12 * s) * st.pick(.94, 1, .2); w = vnoise(P, .8, seed + 3, 2); c = 1 + tone * (a * .8 + s * .6)[:, None] + np.c_[.05 * w, 0 * w, -.06 * w]; c = c * (1 - k[:, None]) + (BLACK if black is None else black) * (1 + .35 * s[:, None]) * k[:, None]
    if moss: q = sstep(.15, .55, vnoise(P, .55, seed + 4, 3) + dirt * .5 - .35) * moss * st.pick(1, 1.4, .4); c = c * (1 - q[:, None]) + MOSS * (.8 + .4 * s[:, None]) * q[:, None]
    return np.clip(c, .045, 1.5)
def wall(st, plan, prof, seg=.6, m='oldbrick', wear=.05, seed=0, moss=0., tint=(1, 1, 1), f=.55, cap=None, lodk=(1, 2.6, 6), rz=None, tone=.14, mt={}):
    """masonry with crisp edges round a closed outline `plan` (k,2). prof: rows (offset, z, dirt[, material of the stretch above]).
    Edges are split, wear moves shared points alike, u runs along the wall and v up it, so that brick courses stay level.
    plan may be a function offset -> outline with a fixed number of corners; mt: extra tint per material"""
    s_ = seg * lodk[st.lod]; pr = [tuple(q) for q in prof]; rows, rm, faces = [], [], []; rz = rz or seg * 1.4; rz *= lodk[st.lod]
    if st.lod == 2: pr = [q for i, q in enumerate(pr) if i in (0, len(pr) - 1) or i % 2 == 0 or abs(q[0] - pr[i - 1][0]) > .4]
    v = 0.; mm = m
    for a, b in zip(pr[:-1], pr[1:]):
        L = math.hypot(b[0] - a[0], b[1] - a[1])
        if len(a) > 3: mm = a[3] or m
        if L < 1e-5: continue
        n = max(1, int(round(L / rz))) if abs(b[1] - a[1]) > .3 * L else 1; i0 = len(rows)
        for t in np.linspace(0, 1, n + 1): rows.append((a[0] + (b[0] - a[0]) * t, a[1] + (b[1] - a[1]) * t, a[2] + (b[2] - a[2]) * t, v + L * t)); rm.append(mm)
        faces += [(i0 + i, mm) for i in range(n)]; v += L
    R = np.array([r[:4] for r in rows], float); fn = callable(plan); base = np.asarray(plan(0.) if fn else plan, float); k = len(base); V, mit, nn = offs(base, R[:, 0])
    if fn: V = np.stack([plan(d) for d in R[:, 0]]); mit = (plan(.01) - base) / .01
    el = np.linalg.norm(np.roll(base, -1, 0) - base, axis=1); o = []; u0 = np.r_[0, el.cumsum()]; X, Q, DR, U, J = [], [], [], [], []; c0 = 0; cols = []
    for j in range(k):
        n = max(1, int(math.ceil(el[j] / s_))); t = np.linspace(0, 1, n + 1); A, B = V[:, j], V[:, (j + 1) % k]; X.append(A[:, None] * (1 - t)[None, :, None] + B[:, None] * t[None, :, None]); d = np.repeat(nn[j][None], n + 1, 0); d[0] = mit[j]; d[-1] = mit[(j + 1) % k]; DR.append(d); e_ = (np.roll(base, -1, 0)[j] - base[j]) / max(el[j], 1e-9); U.append(u0[j] + (X[-1][:, :, :2] - base[j]) @ e_ if el[j] > 1e-6 else np.tile(u0[j] + el[j] * t, (len(A), 1))); cols += [(c0 + i, c0 + i + 1) for i in range(n)]; c0 += n + 1
    X = np.concatenate(X, 1); DR = np.concatenate(DR, 0); U = np.concatenate(U, 1); nr, nc = X.shape[:2]; P = np.concatenate([X, np.broadcast_to(R[:, None, 1:2], (nr, nc, 1))], 2).reshape(-1, 3); W = np.repeat(R[:, 2], nc)
    if wear: w = vnoise(P, f, seed, 3) * .6 + vnoise(P, f * 4.5, seed + 9, 2) * .30; dd = np.minimum(w, .25) * wear * 1.6; P2 = P.copy(); P2[:, :2] += np.tile(DR, (nr, 1)) * dd[:, None]; P2[:, 2] += vnoise(P, f * 2.2, seed + 5, 2) * wear * .25 * (P[:, 2] > R[0, 1] + .02); P2 = P2
    else: P2 = P
    cols = np.array(cols); fr = np.array([f_[0] for f_ in faces]); fm = np.array([mid(f_[1]) for f_ in faces]); a, b = np.meshgrid(np.arange(len(fr)), np.arange(len(cols)), indexing='ij'); a, b = a.ravel(), b.ravel(); r0 = fr[a]; c1, c2 = cols[b, 0], cols[b, 1]; F = np.stack([r0 * nc + c1, r0 * nc + c2, (r0 + 1) * nc + c2, (r0 + 1) * nc + c1], 1); UV = np.stack([np.stack([U[r, c], R[r, 3]], 1) for r, c in ((r0, c1), (r0, c2), (r0 + 1, c2), (r0 + 1, c1))], 1); p = Part(P2, F, UV, fm[a], dirtcol(P, W, st, seed, moss, tone, np.repeat([BRICKBLACK if q in ('oldbrick', 'oldrender') else BLACK for q in rm], nc, 0)) * np.asarray(tint, float) * np.repeat([mt.get(q, (1, 1, 1)) for q in rm], nc, 0))
    if cap: p = p + ngon(np.c_[V[-1], np.full(k, R[-1, 1])], cap).tint(np.asarray(tint) * (.45, .45, .43))
    return p
def redent(a):
    """square outline with stepped corners. a: half widths a1 < .. < an; corner i lies at (a_i, a_(n+1-i))"""
    a = list(a); n = len(a); q = []
    for i in range(n):                                                         # quarter from (an, 0) towards (0, an)
        x, y = a[n - 1 - i], a[i]; q.append((x, y))
        if i < n - 1: q.append((a[n - 2 - i], y))
    q = np.array(q); R = np.array([[0, -1], [1, 0]]); return np.concatenate([q @ np.linalg.matrix_power(R, k).T for k in range(4)])
def strips(a, w=.8, d=.05, extra=()):
    """outline function for wall(): stepped square with a flat pilaster strip on both sides of every outer corner; the strips keep their width
    at every offset. extra: more points at these x on the middle bays"""
    def plan(off=0.):
        P = redent([q + off for q in a]); o = []; k = len(P)
        for i in range(k):
            p, a_, b = P[i], P[i - 1], P[(i + 1) % k]; u, v = nz(p - a_), nz(b - p); nu, nv = np.array([u[1], -u[0]]), np.array([v[1], -v[0]])
            if u[0] * v[1] - u[1] * v[0] > 0: wu, wv = min(w, np.linalg.norm(p - a_) * .42), min(w, np.linalg.norm(b - p) * .42); o += [p - u * wu, p - u * wu + nu * d, p + (nu + nv) * d, p + v * wv + nv * d, p + v * wv]
            else: o.append(p)
            if len(extra) and np.linalg.norm(b - p) > 2 * a[0] + 2 * off - 1e-6 and abs(np.linalg.norm(b - p) - 2 * (a[0] + off)) < 1e-6 and abs((p + b) @ v) < 1e-6: m = (p + b) / 2; o += [m + v * x for x in extra]
        return np.array(o)
    return plan
SQ = lambda r, ry=None: A2((r, -(ry or r)), (r, ry or r), (-r, ry or r), (-r, -(ry or r)))
def under(plan, z=.03, m='oldbrick'): return orientto(ngon(np.c_[np.asarray(plan, float), np.full(len(plan), z)], m), (0, 0, -1)).tint(.4)   # closes a building below
def poly(n, r, a0=None): a = 2 * np.pi * np.arange(n) / n + (np.pi / n if a0 is None else a0); return np.stack([np.cos(a), np.sin(a)], 1) * r / math.cos(math.pi / n)
def inside(P, a, d=0.):
    """points inside the stepped outline redent(a) moved by d"""
    X, Y = np.abs(P[:, 0]), np.abs(P[:, 1]); n = len(a); k = np.zeros(len(P), bool)
    for i in range(n): k |= (X <= a[i] + d) & (Y <= a[n - 1 - i] + d)
    return k
def lower(p, cut, soft=0.):
    """tears off everything above z = cut(P); the rim follows the broken line"""
    c = cut(p.v); over = p.v[:, 2] > c; i = np.where(p.f < 0, p.f[:, [2]], p.f); k = ~over[i].all(1); v = p.v.copy(); v[over, 2] = c[over]; return p.cp(v=v, f=p.f[k], uv=p.uv[k], m=p.m[k])
def loose(st, P, seed=0, s=(.29, .14, .055), m='oldbrick', tilt=9, k=(1., .35, .0), tint=(1, 1, 1), yaw=None, grow=.35):
    """single bricks laid at points P: broken rims, fallen pieces"""
    g = np.random.default_rng(seed); n = int(len(P) * k[st.lod])
    if n < 1: return Part()
    P = np.asarray(P)[g.permutation(len(P))[:n]]; b = box(*s, 0, m); R = rots('z', g.random(n) * 360 if yaw is None else yaw[:n] + g.normal(size=n) * 7) @ rots('x', g.normal(size=n) * tilt) @ rots('y', g.normal(size=n) * tilt); return arr(b, R, P, 1 + (g.random((n, 3)) - .5) * 2 * grow, st.tints(n, .26, .06) * np.asarray(tint), g.random((n, 2)) * 2.4)
def pierced(st, L, h, n, hw=.95, hh=.62, t=.55, zc=.52, m='oldbrick', dirt=0., seed=0, off=None, steps=2):
    """brick parapet x 0..L, front at y=0, with n openings whose sides are stepped like a lotus bud"""
    xs = (np.arange(n) + .5) * L / n if off is None else np.asarray(off); o = []; q = []
    if st.lod == 2: return orientto(grid(np.stack([A2((0, 0, 0), (0, 0, h)), A2((L, 0, 0), (L, 0, h))]), m), (0, -1, 0)) + box(L, t, .04, 0, m).mv(L / 2, t / 2, h - .02)
    ws = {1: [1.], 2: [.62, 1., .62], 3: [.45, .78, 1., .78, .45]}[steps]; r = len(ws); z0 = zc - hh / 2; dz = hh / r; e = [0.] + list((xs[1:] + xs[:-1]) / 2) + [L]
    def quad(a, b, c, d): q.append((a, b, c, d))
    for f, y in ((1, 0.), (-1, t)):
        for i, x in enumerate(xs):
            a, b = e[i], e[i + 1]; R = [(a, b, 0, z0), (a, b, z0 + hh, h)] + [(a, x - w * hw / 2, z0 + k * dz, z0 + (k + 1) * dz) for k, w in enumerate(ws)] + [(x + w * hw / 2, b, z0 + k * dz, z0 + (k + 1) * dz) for k, w in enumerate(ws)]
            for x0, x1, a0, a1 in R: Q = [(x0, y, a0), (x1, y, a0), (x1, y, a1), (x0, y, a1)]; quad(*(Q if f > 0 else Q[::-1]))
    dk = len(q)
    for x in xs:
        for k, w in enumerate(ws):
            a0, a1, w2 = z0 + k * dz, z0 + (k + 1) * dz, w * hw / 2; quad((x - w2, 0, a0), (x - w2, t, a0), (x - w2, t, a1), (x - w2, 0, a1)); quad((x + w2, t, a0), (x + w2, 0, a0), (x + w2, 0, a1), (x + w2, t, a1)); lo = ws[k - 1] * hw / 2 if k else 0.; up = ws[k + 1] * hw / 2 if k < r - 1 else 0.
            if lo < w2:
                for s, e0 in ((-1, 1), (1, 1)): x0, x1 = sorted((x + s * lo, x + s * w2)); quad((x0, 0, a0), (x1, 0, a0), (x1, t, a0), (x0, t, a0))
            if up < w2:
                for s in (-1, 1): x0, x1 = sorted((x + s * up, x + s * w2)); quad((x0, t, a1), (x1, t, a1), (x1, 0, a1), (x0, 0, a1))
    V = np.array(q, float); n4 = len(V); c = np.ones((n4, 3)); c[dk:] = (.62, .58, .55); v = V.reshape(-1, 3); uv = np.stack([V[..., 0] + V[..., 1], V[..., 2] + 0 * V[..., 1]], -1); p = Part(v, np.arange(n4 * 4).reshape(-1, 4), uv, mid(m), np.repeat(c, 4, 0)); return p.cp(c=p.c * dirtcol(p.v, np.full(len(p.v), dirt), st, seed, black=BRICKBLACK))
def weeds(st, P, size=.45, seed=0, fern=.35):
    """grass and small ferns that root in the joints"""
    from . import a_nature as N; g = np.random.default_rng(seed); P = np.asarray(P, float); P = P[g.permutation(len(P))][:int(len(P) * (1, .4, .15)[st.lod])]; n = len(P)
    if n == 0: return Part()
    k = (st.pick(11, 6, 11), 5, 3)[st.lod]; Q = np.repeat(P, k, 0) + np.c_[g.normal(0, size * .22, (n * k, 2)), np.full(n * k, -.02)]; o = [N.grassblades(st, g, Q, size * g.uniform(.4, 1.1, n * k), size * .05 * (1, 2, 4)[st.lod], .5, .5, (3, 3, 3)[st.lod], .22)]; f = P[g.random(n) < fern]
    if len(f): o.append(N.ferns(st, f, (0, 0, 1), size * 1.1, g, 6))
    p = join(o); return p.cp(v=np.c_[p.v[:, :2], np.maximum(p.v[:, 2], P[:, 2].min() - .02)])
# ------------------------------------------------------------------ beasts
_C = {}
def elephant2(st, H=3.3, m='stone', broken=False, tusk='limewash', gold=False, back=.10):
    """stucco elephant as on Chedi Luang: heavy barrel fixed to the wall at y = 0, column legs, straight trunk, ears spread flat. Looks to -y"""
    key = ('ele', st.k, st.lod, m, broken, tusk, gold, back)
    if key not in _C:
        B = [(D.chain([(0, back, .43), (0, -.30, .435), (0, -.58, .47)], [.285, .295, .255]), .06), (D.ell((0, -.66, .52), (.255, .20, .25)), .08), (D.chain([(0, -.66, .62), (0, -.84, .76)], [.19, .165]), .08), (D.ell((0, -.90, .79), (.160, .165, .185)), .06)]
        if not broken: B.append((D.chain([(0, -1.00, .73), (0, -1.085, .60), (0, -1.115, .42), (0, -1.105, .20), (0, -1.115, .02)], [.098, .080, .062, .050, .046]), .05))
        X = [(D.chain([(.150, -.64, .40), (.160, -.675, .20), (.160, -.685, .0)], [.130, .105, .112]), .05), (D.ell((.062, -.905, .905), (.088, .105, .088)), .04), (D.chain([(.06, -1.0, .68), (.082, -1.055, .635)], [.045, .034]), .03), (D.ell((.108, -.985, .815), (.04, .035, .022)), .015), (D.chain([(.155, -.88, .86), (.19, -.84, .80)], [.045, .03]), .03)]
        an = math.radians(16); ear = D.ell((.315, -.795, .815), (.150, .024, .152), np.array([[math.cos(an), -math.sin(an), 0], [math.sin(an), math.cos(an), 0], [0, 0, 1]]))
        f, h = D.U(B, .06), D.U(X, .04)
        def fn(p):
            q = np.stack([np.abs(p[:, 0]), p[:, 1], p[:, 2]], 1); d = D.smin(f(p), h(q), .04)
            if not broken: d = np.minimum(d, D.smin(d, ear(q), .03))
            else: d = d + .018 * vnoise(p, 7, 3, 2).astype(np.float32) + .10 * np.clip(vnoise(p, 3, 5, 2) - .05, 0, 1).astype(np.float32)
            return np.maximum(np.maximum(d, p[:, 1] - back), -p[:, 2])
        o = [D.mesh(fn, (-.50, -1.20, 0), (.50, back, 1.02), .021 * (1, 1.9, 3.6)[st.lod], m, .3)]
        if st.lod < 2 and not broken:
            for q in (-1, 1):
                o.append(horn(np.array([(q * .078, -1.03, .635), (q * .098, -1.13, .605), (q * .100, -1.235, .655)]), np.array([.027, .023, .004]), tusk, .9)); o.append(lathe([(.020, 0), (.015, .008), (.001, .012)], 9, 'steel', cap=False).tint((.16, .14, .13)).rot('x', 90).rot('z', q * 50).mv(q * .128, -1.005, .825))
            for r_, y_, z_, w_ in ((.185, -.775, .665, .020), (.205, -.735, .640, .016)): a = np.linspace(0, 2 * np.pi, st.n(28, 10), endpoint=False); P = np.c_[np.sin(a) * r_ * 1.02, y_ - .275 * np.cos(a) * r_, z_ + np.cos(a) * r_ * .98]; o.append(orient(sweep(P, circ(w_, 6), 'gilt' if gold else m, up=(0, -1, .2), closed=True)))
            if gold: o += [leaf(.17, .15, .02, 'gilt', 0, .5).rot('x', -24).mv(0, -1.045, .84)]
        p = join(o); a = vnoise(p.v, 2.2, 1, 3); t = np.clip(p.v[:, 2] * .9 + .30 * a, 0, 1); _C[key] = p.tint(np.clip((.70 + .42 * (1 - sstep(.45, .95, t)))[:, None] * (1 + .15 * a[:, None]), .3, 1.3))
    return _C[key].sc(H)
def _tone(k, lime, dark):
    """pale lime to black lichen as one vertex colour, mixed the way the eye sees it"""
    k = np.clip(k, 0, 1)[:, None]; return np.exp(np.log(np.asarray(lime, float)) * (1 - k) + np.log(np.asarray(dark, float)) * k)
def solid(p):
    """keep only the outer skin of a mesh from sdf.py: small closed bubbles inside the body go"""
    f = np.where(p.f < 0, p.f[:, [2]], p.f); inv = np.unique(np.round(p.v, 5), axis=0, return_inverse=True)[1].ravel(); g = inv[f]; lab = np.arange(inv.max() + 1)
    while True:
        l2 = lab.copy(); np.minimum.at(l2, g.ravel(), np.repeat(lab[g].min(1), g.shape[1]))
        if (l2 == lab).all(): break
        lab = l2
    w = lab[g[:, 0]]; k = w == np.bincount(w).argmax()
    if k.all(): return p
    u, i = np.unique(p.f[k][p.f[k] >= 0], return_inverse=True); nf = p.f[k].copy(); nf[nf >= 0] = i; q = p.cp(); q.v, q.c, q.f, q.uv = p.v[u], p.c[u], nf, p.uv[k]; q.m = p.m[k] if hasattr(p.m, 'shape') else p.m
    return q
def euv(p, z1=0., z0=0., kz=1., du=0., tr=None, top=False):
    """texture of an elephant: 3.2 m of texture are one elephant high, so stains sit at their real height; u runs round the body without a seam, taken per vertex"""
    v, n = p.v, normals(p); t = np.clip(v[:, 0] / .10, -1, 1); u = v[:, 0] + (np.maximum(v[:, 1], -.36) + .36) * t
    if tr is not None:                                                         # round the trunk: angle about its axis, folded back behind
        w = sstep(.74, .64, v[:, 2]) * sstep(-.33, -.37, v[:, 1]); cx, cy = [np.interp(v[:, 2], tr[::-1, 2], tr[::-1, i]) for i in (0, 1)]; a = np.arctan2(v[:, 0] - cx, cy - v[:, 1]); a = np.where(np.abs(a) < 2.2, a, np.sign(a) * 2.2 * (np.pi - np.abs(a)) / (np.pi - 2.2)); u = u * (1 - w) + w * (cx + .068 * a)
    q = np.c_[u + du, z1 + (v[:, 2] - z0) * kz + ((.965 - v[:, 2]) * .85 * sstep(.25, .85, n[:, 2]) * sstep(.60, .70, v[:, 2]) if top else -.30 * (v[:, 1] + .25) * sstep(.55, .95, n[:, 2]) * (v[:, 2] > .5))] * 3.2; return p.cp(uv=q[np.where(p.f < 0, p.f[:, [2]], p.f)])
def elear(st, lu, s, turn=9., cem=False):
    """ear read from the photos: fan that grows out of a thick root, turned to the visitor as in both photos, rim slightly rolled, fine veins in relief from the root to the edge, scalloped below. Unit height. Second result: 0..1 dark in the creases"""
    lod = st.lod; nv = 5 if lu else 9; per = (4 if lu else 2, 2 if lu else 1, 1)[lod]; ns = (6, 4, 3)[lod]; ca, sa = math.cos(math.radians(turn)), math.sin(math.radians(turn))
    O = A2((.018, .888), (.075, .930), (.150, .946), (.222, .928), (.268, .872), (.272, .795), (.238, .735), (.170, .690), (.090, .652), (.012, .640)) if lu else A2((.012, .890), (.070, .915), (.150, .918), (.236, .884), (.284, .815), (.272, .742), (.222, .692), (.150, .662), (.075, .632), (.008, .612))
    O = A2((.012, 0)) + (O - A2((.012, 0))) * A2((.80 if lu else .77, 1)); n = nv * per * 2 + 1; C = resample(catmull(np.c_[O, np.zeros(len(O))], 8), n)[:, :2]; a = np.linspace(0, 1, n); R = np.c_[np.zeros(n) - .012, np.interp(a, [0, .5, 1], [.845, .775, .690])]; low = sstep(.52, .62, a); C = C + (C - A2(.10, .78)) * (-.055 * low * np.abs(np.cos(a * np.pi * 9)))[:, None]
    ridge = np.cos(a * np.pi * 2 * nv) * .5 + .5; ridge = ridge ** 2 if lod == 0 else ridge * .6; t = np.linspace(0, 1, ns) ** .85; amp = .0022 if lu else .0125; F = np.zeros((n, ns, 3)); wv = (.006 if lu else .016) * np.sin(t[None] * 9 + a[:, None] * 21) * sstep(.0, .3, t)[None] * (1 - t[None]) * (lod == 0)
    for i in range(n):
        q = R[i] + (C[i] - R[i]) * t[:, None]; q[:, 1] += wv[i]; F[i, :, 0], F[i, :, 2] = q[:, 0], q[:, 1]; F[i, :, 1] = .030 * np.sin(np.pi * t ** .8) - amp * ridge[i] * sstep(.05, .25, t) * sstep(1.0, .62, t) + .010 * np.sin(a[i] * 9) * t
    if lod < 2:                                                                # rolled upper edge: comes forward and back in
        up = sstep(.62, .45, a)[:, None]; d = (C - A2(.10, .78)); d = d / np.linalg.norm(d, axis=1)[:, None]; e1 = F[:, -1] + np.c_[d[:, 0] * .004, -.008 * up[:, 0] - .003, d[:, 1] * .004]; e2 = F[:, -1] + np.c_[-d[:, 0] * .010 * up[:, 0], -.009 * up[:, 0] - .002, -d[:, 1] * .010 * up[:, 0]]
        F = np.concatenate([F, e1[:, None], e2[:, None]], 1) if lod == 0 else np.concatenate([F, e1[:, None]], 1)
    B = np.stack([F[:, -1 if lod else -2] + [0, .004, 0], F[:, ns - 1] * [1, 1, 1] + [0, .012, 0], F[:, ns // 2] * [1, 0, 1] + [0, .046, 0], F[:, 0] * [1, 0, 1] + [0, .034, 0]], 1); m = 'elecement' if cem else 'elelime'
    f, b = orientto(grid(F, m), (0, -1, 0)), orientto(grid(B, m), (0, 1, 0)); tt = np.r_[t, [1.] * (F.shape[1] - ns)]; rf = np.broadcast_to(ridge[:, None], F.shape[:2]).reshape(-1); aa = np.broadcast_to(a[:, None], F.shape[:2]).reshape(-1); TT = np.broadcast_to(tt[None], F.shape[:2]).reshape(-1)
    kf = (.42 if cem else .62) * (1 - rf) * sstep(1., .20, TT) * (lod == 0) + .30 * sstep(.22, .0, TT); kb = np.full(len(b.v), .62)
    p = f + b; w = p.v; X = .128 + w[:, 0] * ca + w[:, 1] * sa * -1. * 0 + 0; P = np.c_[.128 + w[:, 0] * ca - w[:, 1] * sa, -.262 - w[:, 0] * sa + w[:, 1] * ca, w[:, 2]]; p = p.cp(v=P); p = p if s > 0 else p.sc(-1, 1, 1); return euv(p, .22 if cem else .13, .62, .85 if cem else .75, s * .37), np.r_[kf, kb]
def eleg(st, H=3.1, kind='man', corner=False):
    """elephant that comes out of a wall, one design for both temples (photos cl_elez, cm_ele). Back in the wall at y = 0, looks to -y.
    man: slim, longer rising tusks, ears with strong veins, trunk on a block, lime white with black lichen from above. luang: the same without tusks and block, three rolls under the chin, plain warm grey cement, soot on the crown and the back.
    corner: without the plaster fillet at the wall"""
    cem = kind == 'luang'; lu = False; lod = st.lod; yw = 0.; key = ('eleg', kind, corner, st.k, lod)
    if key in _C: return _C[key].sc(H)
    lx = .150 if lu else .120; lr = (.104, .100, .088, .090) if lu else (.110, .092, .077, .080); S1 = D.chain; E1 = D.ell
    body = S1([(0, yw + .14, .455), (0, .10, .445), (0, -.12, .475), (0, -.20, .54)], [.232, .250, .236, .175]) if lu else S1([(0, yw + .14, .595), (0, -.06, .605), (0, -.18, .590)], [.200, .212, .178])
    B = [(body, .05), (S1([(0, -.10, .60), (0, -.24, .745)], [.170, .143]), .06), (E1((0, -.285, .790), (.139, .134, .150)), .05), (S1([(0, -.22, .610), (0, -.350, .585), (0, -.402, .592)], [.090, .062, .030], ((1, 0, 0), .60)), .035)]
    tp, trr = ([(0, -.392, .858), (0, -.402, .775), (0, -.430, .680), (0, -.462, .57), (-.004, -.480, .44), (-.012, -.484, .30), (-.024, -.476, .17), (-.033, -.462, .085), (-.037, -.452, .045)], [.078, .090, .084, .072, .060, .052, .045, .039, .031]) if lu else ([(0, -.366, .850), (0, -.392, .770), (0, -.426, .680), (0, -.460, .57), (0, -.480, .44), (0, -.482, .30), (0, -.474, .17), (0, -.482, .095), (0, -.484, .050)], [.084, .104, .100, .086, .070, .060, .053, .049, .050]); tr = S1(tp, trr)
    X = [(S1([(lx - .012, -.145, .42 if lu else .50), (lx, -.195, .31), (lx, -.202, .13), (lx, -.202, .02)], list(lr)), .055), (E1((lx, -.235, .262), (lr[2] * .82, lr[2] * .72, .046)), .035), (E1((lx, -.214, .016), (lr[3] * 1.10, lr[3] * 1.20, .034)), .022),
         (E1((.066, -.278, .902), (.078, .102, .084)), .022), (S1([(.040, -.392, .846), (.086, -.392, .868), (.124, -.338, .858)], [.018, .022, .014]), .022), (E1((.094, -.338, .705), (.058, .074, .072)), .035), (E1((.142, -.262, .775), (.040, .030, .092)), .030)]
    cut = [(E1((.150, -.338, .888), (.036, .046, .040)), .035), (E1((.121, -.392, .826), (.026, .026, .017)), .014), (E1((0, -.428, .622), (.050, .030, .012)), .012)]
    if not cem: X += [(S1([(.066, -.384, .716), (.086, -.432, .680)], [.036, .028]), .030), (E1((.087, -.437, .677), (.031, .012, .030)), .010)]; cut.append((E1((.087, -.456, .670), (.022, .012, .021)), .006))
    if cem: X += [(S1([(.060, -.384, .722), (.080, -.428, .698)], [.038, .032]), .028), (E1((.150, -.300, .845), (.030, .046, .016)), .020)]; cut.append((E1((.116, -.392, .790), (.030, .030, .012)), .014))
    fb = D.U(B, .05)
    if lu: X.append((E1((.146, -.125, .400), (.112, .120, .165)), .060))       # round shoulder, the widest part, from which the leg swells out
    for z0_, rr_ in ((.462, .0200), (.508, .0200), (.553, .0180)) if cem else ((.565, .0085), (.590, .0080)):          # folds of the neck, laid on the breast like a chain
        q_ = np.array([(x_, -.62, z0_ + (2.6 if cem else 4.2) * x_ * x_) for x_ in np.linspace(0, .150 if cem else .120, 6)])
        for _ in range(30): q_[:, 1] += np.clip(fb(q_.astype(np.float32)), -.05, .05) * .9
        X.append((S1([tuple(q) for q in q_ + [0, -.001, 0]], [rr_] * 5 + [rr_ * .7]), .008))
    fx = D.U(X, .03); zz_ = np.linspace(-.1, 1.1, 600); sp = np.interp(zz_, [.0, .05, .12, .36, .50, 1.], [1.0, 1.05, 1.7, 1.55, .92, .88]); zq_ = np.r_[0, np.cumsum(.5 * (1 / sp[1:] + 1 / sp[:-1]) * np.diff(zz_))]; zq_ = zq_ - np.interp(0, zz_, zq_); ysp = (2.5 if lu else 1.9) if lod < 2 else 1.4
    unw = lambda q: np.c_[q[:, 0], np.where(q[:, 1] > -.10, -.10 + (q[:, 1] + .10) * ysp, q[:, 1]), np.interp(q[:, 2], zq_, zz_)]
    def sdf(p):
        q = np.stack([np.abs(p[:, 0]), p[:, 1], p[:, 2]], 1); x, y, z = q.T; d = D.smin(fb(p), fx(q), .035); t_ = tr(p); d = D.smin(d, t_, .026 if lu else .040)
        for c, k in cut: d = -D.smin(-d, c(q), k)
        w = np.exp(-(np.maximum(t_, 0) / .020) ** 2) * (y < -.30); d = d - ((.0018 if lu else .0026) * np.cos(z * 2 * np.pi / .050 + 2.2 * np.sin(y * 30)) * w * sstep(.80, .68, z) * sstep(.26, .42, z) if lod == 0 else 0)          # rings of the trunk
        if lod == 0:                                                           # folds at knee, elbow and between the fore legs
            lg = (x > .045) * (y < -.10) * (z < .46)
            for z0, a_ in ((.215, .0060), (.335, .0060), (.385, .0065)): d = d + a_ * np.exp(-((z - z0 - .30 * (y + .20) - .10 * (x - lx)) / .0110) ** 2) * lg
        if not corner: d = D.smin(d, yw - y, .075)
        return np.maximum(d, -z).astype(np.float32)
    vox = (.0197, .0330, .060)[lod]; m = 'elecement' if cem else 'elelime'; b = solid(D.mesh(lambda q: sdf(unw(q)) / (.80 * ysp), (-.44, -.60, 0), (.44, -.10 + (yw + .10 + (.0 if not corner else .10)) / ysp + .01, float(np.interp(1.0, zz_, zq_))), vox, m, .05 if lod == 0 else .12)); b = b.cp(v=unw(b.v))
    i = np.where(b.f < 0, b.f[:, [2]], b.f); far = (b.v[:, 1] > yw - .006)[i].all(1) if not corner else (b.v[:, 1] > yw + .085)[i].all(1); b = b.cp(f=b.f[~far], uv=b.uv[~far], m=b.m[~far]); u, w_ = np.unique(np.where(b.f < 0, b.f[:, [2]], b.f), return_inverse=True); w_ = w_.reshape(-1, 4); w_[b.f[:, 3] < 0, 3] = -1; b = Part(b.v[u], w_, b.uv, b.m, b.c[u])
    v, nn = b.v, normals(b); ao = np.clip(sdf((v + nn * .045).astype(np.float32)) / .045, 0, 1); ao = np.maximum(ao, sstep(yw - .09, yw, v[:, 1]) * .8); ao = ao * (.45 + .55 * np.clip(sdf((v + nn * .014).astype(np.float32)) / .014, 0, 1)) if cem and lod == 0 else ao; x, y, z = np.abs(v[:, 0]), v[:, 1], v[:, 2]; out = nn[:, 0] * np.sign(v[:, 0]); fr = -nn[:, 1]; upn = np.clip(nn[:, 2], 0, 1)
    n1, n2, n3 = vnoise(v, 5.5, 71, 3), vnoise(v, 17., 72, 3), vnoise(v * [1, 1, .22], 13., 73, 2); trk = sstep(.030, .004, tr(v.astype(np.float32))) * (y < -.33) * (z < .80); leg = sstep(.50, .44, z) * (x > .035) * (y < -.08) * (1 - trk)
    low = sstep(.70, .52, z); k = (.16 * leg * sstep(.3, 1., out) + .10 * n1 + .22 * sstep(.45, .30, z) * (1 - leg) * (1 - trk)) if cem else low * (.95 * leg * sstep(.05, .75, out) + .85 * (1 - leg) * (1 - trk) + .60 * trk * sstep(.80, .35, fr) + .30 * n1 + .22 * n3) - .35 * trk * sstep(.6, .95, fr) * sstep(.82, .66, z)
    lime, dark = (st.pick((1.0, 1.0, 1.0), (.92, .92, .92), (1, 1, 1)), st.pick((.42, .39, .36), (.34, .35, .33), (.6, .6, .6))) if cem else (st.pick((1.0, 1.0, 1.0), (1.0, 1.0, 1.0), (1, 1, 1)), st.pick((.15, .152, .142), (.26, .28, .25), (.6, .6, .6)))
    tone = lambda k_: np.exp(np.log(np.asarray(lime, float)) * (1 - k_[:, None]) + np.log(np.asarray(dark, float)) * k_[:, None]); q_, ks = [euv(b, tr=np.array(tp), top=cem)], [np.clip(k, -.45, 1)]
    for s in (-1, 1): e, ke = elear(st, lu, s, cem=cem); q_.append(e); ks.append(ke); ao = np.r_[ao, .74 + .26 * sstep(.0, .10, np.abs(e.v[:, 0]) - .15)]
    p = join(q_); o = [p.cp(c=tone(np.concatenate(ks)) * (.42 + .58 * ao)[:, None])]
    # tusks, eyes, nails
    tk = A2((.084, -.428, .682), (.097, -.476, .650), (.104, -.496, .640)) if lu else A2((.084, -.420, .692), (.096, -.484, .640), (.108, -.556, .612), (.118, -.622, .618)); tr_ = np.array([.024, .024, .021] if lu else [.026, .026, .020, .010]); ns = (9, 6, 4)[lod]
    for s in (-1, 1):
        if not cem:
            P = resample(catmull(tk, 6), (6 if not lu else 3, 4 if not lu else 2, 2)[lod]) * [s, 1, 1]; r = np.interp(np.linspace(0, 1, len(P)), np.linspace(0, 1, len(tr_)), tr_); T = P[-1] - P[-2]; T = T / np.linalg.norm(T); P = np.r_[P, [P[-1] + T * r[-1] * .55]]; r = np.r_[r, r[-1] * (.45 if not lu else .62)]; q = orient(sweep(P, circ(1., ns), m, scale=np.stack([r, r], 1))); o.append(euv(q, .20, .60, 1., s * .2).tint((.80, .76, .68)))
        if cem:                                                                # short round stumps of the tusks at the cheeks
            P = A2((.074, -.410, .708), (.089, -.462, .684), (.095, -.484, .675), (.098, -.494, .671)) * [s, 1, 1]; r = A2(.030, .0285, .0245, .012); q = orient(sweep(P, circ(1., (10, 6, 4)[lod]), m, scale=np.stack([r / 1.2, r], 1))); o.append(euv(q, .12, .60, 1., s * .2).tint((1.10, 1.05, .95)))
        if lod == 2: continue
        d = np.array([-.70, .71, 0.]); e = np.array([.118, -.375, .826]) - d * .16                                                             # eye: walk to the surface
        for _ in range(40): e = e + d * max(float(sdf(e[None].astype(np.float32))[0]), 0) * .8
        eg = [lathe([(.0145, -.004), (.0135, .004), (.0085, .0095), (.001, .0115)], (10, 6)[lod], m, cap=False).rot('x', 90).sc(1.45, .8, .80).tint(.13 if cem else .42)]
        if lod == 0:
            for hh, r_, wd, y_ in ((.0135, .0042, .023, -.007), (-.0115, .0036, .022, -.006), (.0235, .0036, .031, -.002), (-.0205, .0030, .029, -.001)): t = np.linspace(-1, 1, 7); eg.append(orient(sweep(np.c_[t * wd, y_ + .008 * t * t, hh * (1 - t * t) - .002 * (1 - np.abs(t)) + .003 * t], circ(r_, 5), m)).tint(.80 if cem else 1.25))
        eg = (join(eg).sc(1.45, 1.25, 1.5) if cem else join(eg)).rot('z', math.degrees(math.atan2(.70, .71))).mv(*(e + d * .002)); o.append(euv(eg if s > 0 else eg.sc(-1, 1, 1)))
        for a in (-52, -18, 18, 52) if lod == 0 else (-30, 30): A = math.radians(a); rr = lr[3] * 1.10; nl = lathe([(.0190, 0), (.0180, .008), (.011, .016), (.001, .020)], (8, 5)[lod], m, cap=False).sc(1, .52, 1).rot('z', a).mv(s * lx + math.sin(A) * rr, -.214 - math.cos(A) * rr * 1.04 + .006, 0); o.append(euv(nl, .03).tint(.92))
    if not cem: ft = lathe([(.072, 0), (.074, .004), (.066, .018), (.074, .032), (.074, .048), (.068, .052), (.02, .052)], (12, 8, 6)[lod], m); o.append(euv(ft, .36, 0., 1.4, .5).tint(.62).mv(0, -.484, 0))
    _C[key] = join(o).mv(0, -yw + (0 if corner else .016), 0).sc(1.32 if cem else 1, 1.06 if cem else 1, 1); return _C[key].sc(H)
def elvar(p, H, seed=0, old=False, ear=0, trunk=None, tusk=0, sway=0., turn=0.):
    """one elephant of Chedi Luang made different from its neighbour: old or mended skin, a corner of an ear broken off, the trunk broken to its brick core, a lost tusk stump, another swing of trunk and ears"""
    v = p.v / [H * 1.32, H * 1.06, H]; x, y, z = v.T.copy(); c = p.c.copy(); er = (np.abs(x) > .150) & (y < -.20) & (z > .60); tr_ = (np.abs(x) < .105) & (y < -.355) & (z < .66)
    if turn: a = np.radians(turn) * np.sign(x) * er; dx, dy = np.abs(x) - .128, y + .262; x = np.where(er, np.sign(x) * (.128 + dx * np.cos(a) + dy * np.sin(np.abs(a)) * np.sign(turn)), x); y = np.where(er, -.262 + dy * np.cos(a) - dx * np.sin(np.radians(turn)), y)
    if sway: x = x + sway * np.sin(np.clip((.66 - z) / .62, 0, 1) * 2.6) * sstep(.66, .52, z) * tr_
    brick = np.zeros(len(x))
    if ear:
        lim = .245 + .10 * (z - .78) + .030 * vnoise(np.c_[z * 0, z * 0, z], 9., seed, 2) - .10 * sstep(.76, .66, z); k = er & (np.sign(x) == ear) & (np.abs(x) > lim); x = np.where(k, np.sign(x) * lim, x); y = np.where(k, -.262 - (lim - .128) * np.tan(np.radians(9 + turn)) + .006, y); brick = np.maximum(brick, k * .55)
    if trunk: zc = trunk + .9 * (y + .47) + .03 * vnoise(v, 11., seed + 1, 2); k = tr_ & (z < zc); z = np.where(k, zc, z); brick = np.maximum(brick, np.maximum(k * 1., tr_ * sstep(.05, .0, z - zc) * .8))
    if tusk: k = (np.sign(x) == tusk) & (np.abs(x) > .055) & (np.abs(x) < .125) & (y < -.434) & (z > .64) & (z < .74); y = np.where(k, -.434 + .02 * (z - .69), y); brick = np.maximum(brick, k * .6)
    c = c * (1 - brick[:, None]) + np.minimum(c.mean(1, keepdims=True), 1) * A2(.86, .62, .46) * brick[:, None]; m = p.m.copy()
    if old: m[m == mid('elecement')] = mid('eleold')
    return p.cp(v=np.stack([x, y, z], 1) * [H * 1.32, H * 1.06, H], c=c, m=m).uvm(1, None, (seed * .61, 0.))
def earplate(st, s, m, lu):
    """ear of the elephants, read from the photos: thin plate that stands out sideways, hollow in front, with a raised rim. Chedi Luang: round and smooth; Chiang Man: a fan with raised folds that ends in a point below. Unit height"""
    k = (4 if lu else 7, 3, 2)[st.lod]; q = A2((.110, .885), (.165, .908), (.235, .944), (.310, .948), (.364, .915), (.386, .855), (.376, .785), (.340, .715), (.285, .672), (.215, .648), (.150, .650), (.110, .690)) if lu else A2((.120, .800), (.135, .860), (.178, .896), (.238, .908), (.304, .894), (.356, .852), (.378, .792), (.360, .728), (.312, .682), (.250, .648), (.192, .616), (.158, .612), (.138, .650), (.122, .725)); q = catmull(np.c_[np.r_[q, q[:1]], np.zeros(len(q) + 1)], k)[:-1, :2]; n = len(q); c = q.mean(0); T = A2((0, .016), (.45, .013), (.78, .004), (.90, -.006), (.965, -.007), (1.0, .003)) if st.lod < 2 else A2((0, .012), (.9, -.004), (1., .003)); sw = lambda x: -.268 + .10 * np.maximum(x - .13, 0)
    if not lu and st.lod == 0: T = A2((0, .016), (.2, .016), (.4, .014), (.6, .010), (.78, .004), (.90, -.004), (.965, -.007), (1.0, .003))
    def fold(p, t):
        if lu or st.lod: return 0.
        a = np.arctan2(p[:, 1] - .770, p[:, 0] - .125); r = np.hypot(p[:, 1] - .770, p[:, 0] - .125); a = a + .10 * np.sin(r * 38); return -.0125 * np.maximum(0, np.cos(a * 9.)) ** 2 * sstep(.035, .08, r) * sstep(.99, .80, t)
    F = np.stack([np.stack([(c + (q - c) * t)[:, 0], sw((c + (q - c) * t)[:, 0]) + d + fold(c + (q - c) * t, t), (c + (q - c) * t)[:, 1]], 1) for t, d in T[::-1]], 1); th = .020; Bk = np.stack([F[:, 0], F[:, 0] + [0, th, 0], np.stack([c[0] + (q[:, 0] - c[0]) * .6, sw(c[0] + (q[:, 0] - c[0]) * .6) + th + .010, c[1] + (q[:, 1] - c[1]) * .6], 1), np.tile([c[0], sw(c[0]) + th + .012, c[1]], (n, 1))], 1)
    g = lambda P, y: orientto(grid(np.concatenate([P, P[:1]], 0), m), (0, y, 0)); p = g(F, -1) + g(Bk, 1); return p if s > 0 else p.sc(-1, 1, 1)
def elephant3(st, H=3.1, kind="man"):
    """elephant of Chiang Man: long column legs, twin forehead, big round ears with ribs, trunk down to the floor. Back in the wall at y = 0.
    kind man: ribbed ears, black skin; luang: smooth cupped ears set high, beige grey, body stands far out of the wall"""
    lu = kind == 'luang'; sh = .50 if lu else 0.
    key = ('ele3', kind, st.k, st.lod)
    if key not in _C:
        B = [(D.chain([(0, .12, .60), (0, -.10, .615), (0, -.22, .61)], [.205, .222, .195]), .05), (D.chain([(0, -.18, .68), (0, -.29, .775)], [.150, .125]), .07), (D.ell((0, -.305, .795), (.138, .132, .164)), .05), (D.chain([(0, -.385, .775), (0, -.450, .63), (0, -.475, .42), (0, -.470, .18), (0, -.480, .055)], [.088, .070, .053, .040, .034]), .05), (D.chain([(0, -.34, .69), (0, -.40, .635)], [.062, .038]), .03)]
        X = [(D.chain([(.128, -.16, .52), (.128, -.195, .27), (.128, -.200, .02)], [.092, .068, .078]), .05), (D.ell((.058, -.315, .905), (.072, .092, .078)), .035), (D.chain([(.062, -.395, .690), (.082, -.440, .655)], [.036, .028]), .02), (D.ell((.100, -.372, .800), (.026, .030, .018)), .012)]
        if lu: B[1] = (D.chain([(0, -.18, .69), (0, -.29, .785)], [.165, .140]), .07); B[2] = (D.ell((0, -.300, .800), (.146, .138, .168)), .05); X[0] = (D.chain([(.168, -.13, .55), (.180, -.180, .30), (.182, -.185, .02)], [.128, .092, .086]), .05); X[1] = (D.ell((.064, -.312, .912), (.080, .096, .078)), .035); X.append((D.ell((.182, -.200, .015), (.096, .100, .030)), .02))
        an = math.radians(20 if lu else 14); Re = np.array([[math.cos(an), -math.sin(an), 0], [math.sin(an), math.cos(an), 0], [0, 0, 1]]); up = .045 if lu else 0.; ear = D.ell((.236, -.232, .765 + up), (.138, .017, .148), Re); lobe = D.ell((.205, -.240, .655 + up), (.075, .016, .075), Re); trunk = D.chain([(0, .12, .535), (0, -.35, .555), (0, -.62, .57)], [.250, .265, .235]); fold = [(D.chain([(0, -.23 - .02 * i, .575 + .03 * i), (.13, -.19 - .02 * i, .67 + .03 * i)], .012), .02) for i in (0, 1)]; f, h = D.U(B, .05), D.U(X, .035)
        fo = D.U(fold, .01)
        def fn(p):
            w = p; p = p + np.array([0, sh, 0], np.float32); q = np.stack([np.abs(p[:, 0]), p[:, 1], p[:, 2]], 1); d = D.smin(f(p), h(q), .035); d = D.smin(D.smin(d, trunk(w), .05), fo(q), .015) if lu else d; return np.maximum(np.maximum(d, w[:, 1] - .10), -p[:, 2]).astype(np.float32)
        mt_ = 'rainlime'; o = [D.mesh(fn, (-.42, -.56 - sh, 0), (.42, .10, 1.0), (.0205 if lu else .0165, .034, .058 if lu else .072)[st.lod], mt_, .18)]
        k0 = len(o)
        o[0] = join([o[0]] + [earplate(st, s, mt_, lu).mv(0, -sh, 0) for s in (-1, 1)])
        if st.lod < 2:
            for s in (-1, 1):
                o.append(horn(np.array([(s * .080, -.425, .675), (s * .102, -.470, .650), (s * .118, -.492, .612)] if lu else [(s * .080, -.420, .672), (s * .108, -.490, .635), (s * .122, -.548, .612)]), np.array([.026, .024, .012] if lu else [.031, .028, .013]), 'limewash', 1.).tint((.34, .325, .29) if lu else (.33, .325, .29))); o.append(lathe([(.016, 0), (.012, .005), (.001, .008)], 9, 'steel', cap=False).tint((.15, .13, .12)).rot('x', 90).rot('z', s * 62).mv(s * (.142 if lu else .117), -.368 if not lu else -.372, .808))
                if st.lod == 0: o += [D_nail.mv(s * (.182 if lu else .128) + x, (-.296 if lu else -.272) + abs(x) * .25, .012) for D_nail in [lathe([(.017, 0), (.014, .012), (.001, .018)], 9, mt_, cap=False)] for x in (-.045, 0, .045)]
        p = zuv(o[0]); v = p.v; nn = normals(p); n = vnoise(v * [1, 1, .30], 5., 1, 3); n2 = vnoise(v * [1.3, 1.3, .12], 11., 3, 2); x, y, z = np.abs(v[:, 0]), v[:, 1] + sh, v[:, 2]; out = nn[:, 0] * np.sign(v[:, 0]); ear = (x > (.155 if lu else .142)) & (z > .608) & (y < -.20); leg = (z < .52) & (x > .035) & ~ear; trk = (x < .07) & (y < -.40)
        if lu: k = np.where(ear, .30 + .20 * n + .10 * n2 - .16 * (nn[:, 1] > .2), .16 + .52 * sstep(.68, .92, z) + .34 * sstep(-.34, -.10, y) * sstep(.30, .6, z) + .20 * sstep(.36, .60, z) + .34 * n + .12 * n2 - .16 * leg * sstep(-.2, -.8, nn[:, 1]) - .08 * trk * sstep(.6, .3, z))
        else: k = .80 + .16 * sstep(.52, .78, z) - .50 * leg * sstep(.05, -.55, out) - .12 * leg * sstep(.30, .05, z) - (.62 * (nn[:, 1] < -.05) - .10 * sstep(.84, .93, z) - .22 * sstep(-.93, -.70, nn[:, 1])) * ear - .30 * trk * sstep(.62, .30, z) - .22 * sstep(.80, .92, z) * (y < -.25) * (np.abs(x - .06) < .05) + .30 * n + .30 * n2
        t = 1 + .12 * n[:, None]; p = twotone(p.cp(c=t * np.ones(3)), k, st.pick((1.22, 1.15, 1.02) if lu else (1.18, 1.14, 1.05), (.72, .72, .66) if lu else (1.15, 1.15, 1.05), (1, 1, 1)), st.pick((1.6, 1.55, 1.5) if lu else (1.18, 1.22, 1.32), (1.0, 1.0, .95) if lu else (1.3, 1.3, 1.2), (1, 1, 1))); _C[key] = join([p] + [q.mv(0, -sh, 0) for q in o[k0:]]).uvm(H)
    q = _C[key].sc(H)
    if lu: return q
    ft = lathe([(.17, 0), (.20, .03), (.17, .07), (.20, .13), (.19, .17), (.05, .17)], st.n(18, 9), 'limewash').tint(st.pick((.26, .26, .25), (.4, .4, .36), 1)); return q + ft.mv(0, -.478 * H, 0)
def volute(r, hand=1, turns=1.35, w=.16, h=.5, n=22, leaves=4, m='stone', lod=0):
    """one curl of stucco scrollwork in the x-z plane (looks to -y), radius r, with flame leaves on its back"""
    n = (n, 11, 6)[lod]; t = np.linspace(0, 1, n); a = hand * (t * turns * 2 * np.pi) + math.pi / 2; q = r * (1 - t) ** .85 * .92 + r * .07; P = np.c_[np.cos(a) * q, np.full(n, -r * h * .35), np.sin(a) * q]; ww = r * w * (1.15 - .55 * t); o = [orient(sweep(P, circ(1, 6 if lod == 0 else 4), m, up=(0, -1, 0), scale=np.stack([ww, np.full(n, r * h * .5)], 1)))]
    if lod == 0:
        for u in np.linspace(.02, .42, leaves): i = int(u * (n - 1)); T = P[min(i + 1, n - 1)] - P[i]; ang = math.degrees(math.atan2(T[2], T[0])); o.append(horn(np.array([(0, 0, 0), (.28, -.05, hand * -.16), (.52, 0, hand * -.02)]) * r * (1 - u * .6), np.array([.13, .12, .01]) * r, m, .8, 5, up=(0, -1, 0)).rot('y', -ang + hand * 18).mv(P[i]))
    return join(o)
def bandfill(st, A, B, y, m='stone', size=1., tint=None, k=.86, fine=True):
    """scrollwork between two lines A and B (k,2 in x, z), standing on the plane y"""
    if st.lod == 2: return Part()
    A, B = np.asarray(A, float), np.asarray(B, float); M = (A + B) / 2; W = np.linalg.norm(A - B, axis=1); L = np.r_[0, np.linalg.norm(np.diff(M, axis=0), axis=1).cumsum()]; o = []; s = 0.; i = 0; vs = {h: volute(1., h, m=m, lod=st.lod if fine else 1, n=16, leaves=2) for h in (1, -1)}; T_, S_, R_ = {1: [], -1: []}, {1: [], -1: []}, {1: [], -1: []}
    while True:
        w = np.interp(s, L, W) * .5 * k * size
        if s + w > L[-1] or w < 1e-3: break
        c = np.array([np.interp(s + w, L, M[:, j]) for j in (0, 1)]); e = np.array([np.interp(s + w * 1.5, L, M[:, j]) for j in (0, 1)]) - np.array([np.interp(s + w * .5, L, M[:, j]) for j in (0, 1)]); h = 1 if i % 2 else -1; T_[h].append((c[0], y, c[1])); S_[h].append(w); R_[h].append(-math.degrees(math.atan2(e[1], e[0]))); s += w * 1.86; i += 1
    for h in (1, -1):
        if T_[h]: o.append(arr(vs[h], np.stack([rotm('y', d) for d in R_[h]]), np.array(T_[h]), np.repeat(np.array(S_[h])[:, None], 3, 1)))
    p = join(o); return p if tint is None else p.tint(tint)
def band(A, B, y0, y1, m='stone', tint=(1, 1, 1), ends=True):
    """flat moulding between the lines A (outer) and B (inner), front at y0, reaching back to y1"""
    A, B = np.asarray(A, float), np.asarray(B, float); k = len(A); a = lambda Q, y: np.c_[Q[:, 0], np.full(k, y), Q[:, 1]]; b = min(.03, np.linalg.norm(A - B, axis=1).max() * .2); n = nz(A - B + 1e-9); S = [a(A, y1), a(A, y0 + b), a(A - n * b, y0), a(B + n * b, y0), a(B, y0 + b), a(B, y1)]; o = []
    g = grid(np.stack(S, 1), m); c = normals(g).reshape(k, 6, 3)[:, 2:4, 1].sum(); g = g if c < 0 else g.flip(); o.append(g)
    if ends:
        for i in (0, -1): q = ngon(np.stack([s[i] for s in S]), m); d = (A[1] - A[0] if i == 0 else A[-2] - A[-1]); o.append(orientto(q, (-d[0], 0, -d[1])))
    return join(o).tint(tint)
def crowned(st, H=5.7, m='limewash', ruin=False):
    """five-headed naga of Chedi Luang: necks side by side with belly plates and scales, round eyes, open jaws, and over every head a tall
    carved crown like a wall. Looks to -y, foot at z = 0"""
    key = ('naga', st.k, st.lod, m, ruin)
    if key in _C: return _C[key].sc(H / 5.7)
    o = []; lod = st.lod; pale, dark = np.array(st.pick((.66, .63, .56), (.50, .49, .42), (1, 1, 1))), A2(.10, .096, .088)
    if ruin:                                                                   # brick core with rests of stucco
        def f(p): d = np.minimum.reduce([D.chain([(x, .25 + abs(x) * .5, .0), (x, .0 + abs(x) * .5, 1.4), (x * .9, .1 + abs(x) * .4, z)], [.62, .50, .34])(p) for x, z in ((0, 3.9), (-.55, 3.0), (.55, 2.7))]); return np.maximum(d + .16 * vnoise(p, 1.6, 4, 3) + .05 * vnoise(p * [1, 1, 3], 6, 5, 1), -p[:, 2]).astype(np.float32)
        q = D.mesh(f, (-1.5, -1.1, 0), (1.5, 1.4, 4.5), .085 * (1, 2, 3)[lod], 'oldbrick', .1); w = vnoise(q.v, .9, 8, 3); c = np.where((w > .1)[:, None], A2(1.0, .98, .92), A2(.62, .6, .56)); _C[key] = q.tint(c * (1 + .2 * w[:, None])); return _C[key].sc(H / 5.7)
    # head with open jaws, one mesh for all five
    L = [(D.ell((0, .05, .10), (.27, .34, .27)), .08), (D.chain([(0, -.18, .10), (0, -.55, .05), (0, -.86, .09), (0, -1.02, .20)], [.235, .185, .140, .085], ((0, 0, 1), 1.45)), .08), (D.chain([(0, -.96, .22), (0, -1.05, .34), (0, -1.0, .42)], [.075, .05, .015]), .04), (D.chain([(0, .06, -.22), (0, -.30, -.36), (0, -.62, -.38), (0, -.84, -.30)], [.22, .165, .125, .07], ((0, 0, 1), 1.35)), .06), (D.chain([(0, .16, -.05), (0, .24, -.45), (0, .22, -.9)], [.27, .33, .36]), .12)]
    X = [(D.chain([(.10, -.42, .24), (.17, -.22, .33), (.21, .02, .33)], [.035, .055, .03]), .03), (D.ell((.185, -.20, .20), (.085, .10, .085)), .02), (D.chain([(.20, .02, -.05), (.215, -.32, -.055), (.165, -.68, -.02), (.10, -.92, .08)], [.035, .033, .028, .02]), .02), (D.chain([(.19, -.02, -.20), (.165, -.34, -.27), (.12, -.62, -.29), (.05, -.82, -.24)], [.035, .03, .025, .015]), .02)]
    f, h, cut = D.U(L, .06), D.U(X, .02), D.chain([(0, -.10, -.14), (0, -.45, -.175), (0, -.95, -.10)], [.06, .105, .115], ((1, 0, 0), .62))
    def g(p): q = np.stack([np.abs(p[:, 0]), p[:, 1], p[:, 2]], 1); d = D.smin(f(p), h(q), .02); return -D.smin(-d, cut(p), .02)
    hds = [D.mesh(g, (-.42, -1.12, -.9), (.42, .62, .48), q[lod], 'nagascale', .4).tint(pale * 1.4) for q in ((.055, .092, .15), (.086, .118, .17))]
    def rainy(h_): k = sstep(.25, .85, normals(h_)[:, 2] + .35 * (vnoise(h_.v, 9., 31, 3) - .5)) * st.pick(.86, .6, 0); return h_.cp(uv=h_.uv * 2.2, c=h_.c * (1 - k[:, None] * (1 - np.array((.24, .235, .22)))))      # snout and brow are black from rain
    hds = [rainy(h_) for h_ in hds]
    tooth = lambda r_, h_: prism(A2((-r_, 0), (r_, 0), (0, h_)), r_ * 1.3, 0, 'limewash')
    if lod < 2:
        te = [tooth(.034, .10).rot('x', 180).mv(s * x, y, z) for s in (-1, 1) for x, y, z in zip(np.linspace(.185, .085, 8), np.linspace(-.18, -.88, 8), np.linspace(-.075, .02, 8))] + [tooth(.032, .09).mv(s * x, y, z) for s in (-1, 1) for x, y, z in zip(np.linspace(.155, .06, 6), np.linspace(-.22, -.76, 6), np.linspace(-.24, -.27, 6))]
        hds = [hd + join(te[::1 + lod]) + join([lathe([(.088, 0), (.080, .022), (.055, .020), (.050, .045), (.025, .060), (.001, .064)], st.n(12, 9), 'limewash', cap=False).tint((.95, .92, .85)).rot('x', 90).rot('z', s * 66).mv(s * .245, -.205, .205) + horn(np.array([(s * .10, -.80, -.33), (s * .13, -.92, -.42), (s * .12, -.90, -.55)]), np.array([.045, .04, .005]), m, .8).tint(pale) for s in (-1, 1)]) for hd in hds]
    def crown(h, sl=1):
        """crest over a head (photo cl_naga): a tall carved panel in front that bends back at its top, behind it a wall of stepped tiers that falls away to the back,
        flames down its ridge, a rolled finial on top. z = 0 is the crown of the head, front to -y"""
        hs = h * .77; q = []; dk = dark * 1.25; M = 'luangcrest'; lime = pale * 1.42
        n = (15, 7, 4)[lod]; c = resample(catmull(A2((-.27, .10), (-.330, .40), (-.335, hs * .62), (-.310, hs - .17), (-.262, hs - .03), (-.17, hs + .045), (-.06, hs + .02), (.02, hs - .10)), 6), n); T = nz(np.gradient(c, axis=0)); L = np.r_[0, np.linalg.norm(np.diff(c, axis=0), axis=1).cumsum()]; w = np.interp(np.linspace(0, 1, n), [0, .3, .72, .88, 1], [.185, .205, .200, .175, .130])
        sx, sn, sv = (A2(-1, -1, -.86, 0, .86, 1, 1), A2(-.13, -.012, .012, .030, .012, -.012, -.13), A2(.0, .015, .045, .2, .355, .385, .4)) if lod < 2 else (A2(-1, -1, 1, 1), A2(-.13, .01, .01, -.13), A2(.0, .02, .38, .4)); G = np.stack([w[:, None] * sx, c[:, :1] - T[:, 1:2] * sn, c[:, 1:2] + T[:, :1] * sn], -1); q.append(orientto(grid(G, M, np.stack(np.meshgrid(L, sv, indexing='ij'), -1)), (0, -1, .3)).tint(lime * st.pick(1.55, 1.2, 1)))
        if lod < 2: q += [tube(np.c_[s * (w + .006), c[:, 0] - T[:, 1] * .012, c[:, 1] + T[:, 0] * .012], np.interp(np.linspace(0, 1, n), [0, .7, 1], [.034, .038, .026]), (6, 4)[lod], m).tint(dk) for s in (-1, 1)]
        nt = max(3, int(round(hs / (.30, .42)[lod]))) if lod < 2 else 2; F = lambda t: -.225 + .05 * t; B_ = lambda t: np.interp(t, [0, .25, .7, 1], [.95, 1.0, .46, .10]); W = lambda t: .275 - .115 * t
        def ring(t, e): l = B_(t) - F(t); r = A2((W(t), F(t)), (W(t) * 1.05, F(t) + .30 * l), (W(t) * .90, F(t) + .64 * l), (W(t) * .48, F(t) + .90 * l), (0, B_(t))); r = np.r_[r, (r * [-1, 1])[::-1][1:]]; k = A2(0, (B_(t) + F(t)) / 2); d = r - k; return k + d + nz(d) * e
        Z, E, V, D_ = [], [], [], []; dz = (hs - .02) / nt; bz = .055 if lod < 2 else .04
        for i in range(nt): z = i * dz; j = [0, 1, 2, 3, 4] if lod < 2 else [0, 3]; Z += [(z, z + dz - bz, z + dz - bz, z + dz, z + dz)[a] for a in j]; E += [(0, .018, .058, .050, -.02)[a] for a in j]; V += [(.445, .755, .770, .790, .794)[a] for a in j]; D_ += [(1, 1, 0, 0, 0)[a] for a in j]
        R = np.stack([np.c_[ring(z / hs, e), np.full(9, z)] for z, e in zip(Z, E)]); pm = R[len(R) // 2]; u = np.r_[0, np.linalg.norm(np.diff(np.r_[pm, pm[:1]], axis=0), axis=1).cumsum()]; wl = grid(R, M, np.stack(np.meshgrid(u, V, indexing='xy'), -1), wv=True) + ngon(R[-1], m); wl = orient(wl); q.append(wl.cp(c=np.where(np.r_[np.repeat(D_, 9), np.zeros(len(wl.v) - 9 * len(D_))][:, None] > 0, lime, dk)))
        roll = lambda P, r, k, n: orient(sweep(resample(catmull(P, 6), k), circ(1, n), m, up=(1, 0, 0), scale=np.stack([np.interp(np.linspace(0, 1, k), np.linspace(0, 1, len(r)), r)] * 2, 1) * (1, .62))); q.append(roll(A2((0, -.12, hs - .12), (0, -.07, hs + .10 * h), (0, -.10, h * .945), (0, -.20, h), (0, -.30, h * .965), (0, -.275, h * .925)), A2(.155, .150, .125, .085, .050, .012), (15, 8, 5)[lod], (8, 5, 4)[lod]).tint(dk)); q.append(Part() if lod == 2 else roll(A2((0, .02, hs - .15), (0, .11, hs + .02 * h), (0, .13, hs + .11 * h), (0, .05, hs + .155 * h), (0, .02, hs + .12 * h)), A2(.13, .125, .085, .05, .012), (11, 6, 4)[lod], (7, 5, 4)[lod]).tint(dk * 1.3))
        if lod < 2:
            for i in range(nt) if lod == 0 or sl == 1 else (nt - 1,):          # flames on every step: one on the ridge, two at the sides
                t = min((i + 1) * dz / hs, .97); k = 1 - .35 * t; q.append(leaf(.34 * k, .25 * k, .11, m, .55, .9, 5 if sl == 1 else 4).rot('z', 90).rot('x', -24 + 8 * t).mv(0, B_(t) - .10, (i + 1) * dz - .07).tint(dk * 1.2))
                q += [leaf(.17 * k, .15 * k, .05, m, .15 * s, .9, 4 if sl == 1 else 3).rot('x', 8).rot('z', s * a_).mv(s * W(t) * 1.02, F(t) + f_ * (B_(t) - F(t)), (i + 1) * dz - .015).tint(lime * .75) for s in ((-1, 1) if lod == 0 else ()) for a_, f_ in (((90, .30), (112, .66)) if sl == 1 else ((95, .45),))]
        return join(q)
    N = [(0., 0., 3.42, 1.0, 1.95), (-.47, .40, 2.72, .84, 1.75), (.47, .40, 2.72, .84, 1.75), (-.86, .85, 2.18, .72, 1.35), (.86, .85, 2.18, .72, 1.35)]
    for x, y, zh, s, ch in N:
        P = catmull(A2((x * .82, y + .55, .10), (x * .92, y + .10, .55), (x, y - .10, 1.15), (x, y + .02, zh * .62), (x, y + .24 * s, zh - .55 * s), (x, y + .24 * s, zh)), 10); n = max(8, int(36 * zh / 3.4 / (1, 1.7, 4)[lod])); P = resample(P, n); k = (14, 9, 6)[lod]; r = np.interp(np.linspace(0, 1, n), [0, .15, .45, .8, 1], [.56, .60, .50, .42, .37]) * (.55 + .45 * s); T = nz(np.gradient(P, axis=0)); Xv = np.broadcast_to(A2(1, 0, 0), T.shape); Y = nz(np.cross(T, Xv)); a = 2 * np.pi * np.arange(k) / k; Ls = np.r_[0, np.linalg.norm(np.diff(P, axis=0), axis=1).cumsum()]
        R = np.repeat(r[:, None], k, 1); Q = P[:, None] + Xv[:, None] * (np.cos(a)[None] * R * .72)[..., None] + Y[:, None] * (np.sin(a)[None] * R)[..., None]; u = np.stack(np.meshgrid(Ls * 2.5, np.arange(k + 1) / k * 2 * np.pi * .42 * 2.5, indexing='ij'), -1); gg = orient(grid(Q, 'nagascale', u, wv=True)); w_ = vnoise(gg.v * [1, 1, .4], 1.6, 11, 3); o.append(gg.tint((pale * 1.42 * (1 - .22 * sstep(.05, .5, w_) - .30 * sstep(.8, .2, gg.v[:, 2]))[:, None])))
        if lod < 2:                                                            # belly plates down the front, each with a lip below
            fr = Y * np.where(Y[:, 1:2] < 0, 1, -1); q = prism(A2((.03, -.085), (-.050, -.088), (-.092, -.060), (-.075, -.02), (-.012, .10), (.03, .10)), 1., 0, 'limewash').rot('z', 90); step = .165 if lod == 0 else .24; q = q if lod == 0 else q.sc(1, 1, 1.4)
            for l in np.arange(.34, Ls[-1] - .42, step): c_ = np.array([np.interp(l, Ls, P[:, e]) for e in range(3)]); f_ = nz(np.array([[np.interp(l, Ls, fr[:, e]) for e in range(3)]]))[0]; r_ = np.interp(l, Ls, r); o.append(q.sc(r_ * .62, 1, 1).rot('x', math.degrees(math.atan2(-f_[2], -f_[1]))).mv(*(c_ + f_ * r_ * .985)).tint(pale * (1.02 + .10 * math.sin(l * 37))))
        hd = hds[int(x != 0)].sc(s).mv(x, y, zh); o.append(hd.tint((1 - .90 * sstep(.02, .30, (hd.v[:, 2] - zh) / s + .16 * vnoise(hd.v, 1.6, 9, 2)))[:, None])); cr = crown(ch / s, 1 if x == 0 else 2).sc(s).mv(x, y + .05, zh + .10); z = cr.v[:, 2]; w_ = vnoise(cr.v, 1.1, 7, 3); o.append(cr.tint(((.52 + .52 * sstep(-.40, .35, w_)) * (1 - .42 * sstep(.45, 1., (z - zh) / ch + .25 * w_)))[:, None]))
    bk = prism(A2((-.95, .1), (-1.02, 1.6), (-.95, 2.9), (-.5, 3.7), (0, 4.2), (.5, 3.7), (.95, 2.9), (1.02, 1.6), (.95, .1)), .75, .2, m).mv(0, 1.02, 0).tint(A2(.70, .69, .66)); o.append(bk)
    ft = [loft([(1.18, -.02), (1.18, .10), (1.10, .16), (1.16, .34), (1.05, .42)], 'square', b=.05, m=m, r=.03).sc(1., .98, 1).mv(0, .42, 0).tint(pale)]
    if lod == 0: lf = leaf(.30, .30, .07, m, 0, .8); xs = np.linspace(-.95, .95, 7); ft += [lf.rot('x', 12).mv(x, -.78, .12).tint(pale) for x in xs] + [lf.rot('x', 12).rot('z', s * 90).mv(s * 1.2, y, .12).tint(pale) for s in (-1, 1) for y in np.linspace(-.3, 1.2, 5)]
    if lod < 2:                                                                # curled tail plate at the side
        for s in (-1, 1): ft += [volute(.42, -s, 1.3, .22, .35, m=m, lod=lod).rot('z', s * 90).mv(s * 1.06, 1.05, .82).tint((.6, .59, .56))]
    _C[key] = join(o + ft); return _C[key].sc(H / 5.7)
# ------------------------------------------------------------------ ruins: broken surfaces
def plainbrick(sx=.29, sy=.14, sz=.055, m='oldbrick'):
    """twelve-triangle brick with hard edges, for thousands of copies"""
    x, y, z = sx / 2, sy / 2, sz / 2; q = [((-x, -y, -z), (x, -y, -z), (x, -y, z), (-x, -y, z)), ((x, y, -z), (-x, y, -z), (-x, y, z), (x, y, z)), ((-x, y, -z), (-x, -y, -z), (-x, -y, z), (-x, y, z)), ((x, -y, -z), (x, y, -z), (x, y, z), (x, -y, z)), ((-x, -y, z), (x, -y, z), (x, y, z), (-x, y, z)), ((-x, y, -z), (x, y, -z), (x, -y, -z), (-x, -y, -z))]; v = np.array(q, float).reshape(-1, 3); return boxuv(Part(v, np.arange(24).reshape(6, 4), None, mid(m)), 0)
def strew(st, P, yaw=None, seed=0, keep=(1., .30, 0.), tilt=7, grow=.35, tint=(1, 1, 1), s=(.29, .14, .055), dirt=None):
    """single bricks at the points P: broken rims, cliffs, fallen pieces. yaw in degrees per brick"""
    P = np.asarray(P, float).reshape(-1, 3); g = np.random.default_rng(seed); i = g.permutation(len(P))[:int(len(P) * keep[st.lod])]; n = len(i)
    if n == 0: return Part()
    yw = g.random(n) * 360 if yaw is None else np.broadcast_to(yaw, (len(P),))[i] + g.normal(size=n) * 6; R = rots('z', yw) @ rots('x', g.normal(size=n) * tilt) @ rots('y', g.normal(size=n) * tilt); c = st.tints(n, .24, .05) * np.asarray(tint, float)
    if dirt is not None: k = np.broadcast_to(dirt, (len(P),))[i][:, None]; c = c * (1 - k) + BRICKBLACK * k
    return arr(plainbrick(*s), R, P[i], 1 + (g.random((n, 3)) - .5) * 2 * grow, c, g.random((n, 2)) * 2.4)
def hem(p, dz=.16):
    """turns the free edges of an upward sheet down, so that it has a thickness"""
    i = np.where(p.f < 0, p.f[:, [2]], p.f); E = np.concatenate([i[:, [0, 1]], i[:, [1, 2]], i[:, [2, 3]], i[:, [3, 0]]]); E = E[E[:, 0] != E[:, 1]]; n = len(p.v); k = E[:, 0] * n + E[:, 1]; r = E[:, 1] * n + E[:, 0]; B = E[~np.isin(k, r)]
    if len(B) == 0: return p
    a, b = p.v[B[:, 0]], p.v[B[:, 1]]; d = np.array([0, 0, dz]); V = np.stack([a - d, b - d, b, a], 1); L = np.linalg.norm(b - a, axis=1); uv = np.zeros((len(B), 4, 2)); uv[:, 1:3, 0] = L[:, None]; uv[:, 2:, 1] = dz; uv += (a[:, :1] + a[:, 1:2])[:, None]; c = np.stack([p.c[B[:, 0]] * .7, p.c[B[:, 1]] * .7, p.c[B[:, 1]], p.c[B[:, 0]]], 1); return p + Part(V.reshape(-1, 3), np.arange(len(B) * 4).reshape(-1, 4), uv, np.full(len(B), p.m[0]), c.reshape(-1, 3))
def canopy(st, h=3.6, r=.75, m='gilt', tiers=1):
    """standing parasol; the shared one near by, plain cones with the same outline farther away"""
    if st.lod == 0: return K.parasol(st, h, r, m, tiers)
    n = (0, 14, 6)[st.lod]; top_ = h + (tiers - 1) * .42; q = r * (1 - .28 * (tiers - 1)); z = top_ - .18 + .34 * q; o = [lathe([(.16, 0), (.16, .05), (.05, .2)], (0, 8, 5)[st.lod], m, cap=False), cyl(.035, .024, top_ + .12, (0, 6, 3)[st.lod], 0, m), lathe([(.05, z), (.04, z + .13), (.002, z + .42)], (0, 6, 3)[st.lod], m, cap=False)]
    for i in range(tiers): q = max(r * (1 - .28 * i), r * .22); z = h - .18 + i * .42; g = lathe([(q * .98, z - .32 * q), (q, z - .02), (q * .62, z + .19 * q), (.03, z + .34 * q)], n, m, cap=False); o += [g, g.mv(0, 0, -.008).flip()]
    return join(o)
def skirt(p, t, k=.62):
    """lifts a torn sheet of plaster t off the wall and closes its free edges, so that it is a coat with a thickness"""
    u, w = np.unique(np.where(p.f < 0, p.f[:, [2]], p.f), return_inverse=True); w = w.reshape(-1, 4); q = Part(p.v[u], w, p.uv, p.m, p.c[u]); n = normals(q); q = q.cp(v=q.v + n * t); E = np.concatenate([w[:, [0, 1]], w[:, [1, 2]], w[:, [2, 3]], w[:, [3, 0]]]); E = E[E[:, 0] != E[:, 1]]; N = len(u); B = E[~np.isin(E[:, 0] * N + E[:, 1], E[:, 1] * N + E[:, 0])]
    if len(B) == 0: return q
    a, b = q.v[B[:, 0]], q.v[B[:, 1]]; da, db = n[B[:, 0]] * t * 1.3, n[B[:, 1]] * t * 1.3; V = np.stack([a, a - da, b - db, b], 1); L = np.linalg.norm(b - a, axis=1); uv = np.zeros((len(B), 4, 2)); uv[:, 2:, 0] = L[:, None]; uv[:, 1:3, 1] = t; c = np.stack([q.c[B[:, 0]] * k, q.c[B[:, 0]] * k * .7, q.c[B[:, 1]] * k * .7, q.c[B[:, 1]] * k], 1)
    return q + Part(V.reshape(-1, 3), np.arange(len(B) * 4).reshape(-1, 4), uv, np.full(len(B), p.m[0]), c.reshape(-1, 3))
def rough(p, a=.04, f=.8, seed=0):
    """worn surface: points that lie together move together"""
    return p.cp(v=p.v + a * np.stack([vnoise(p.v, f, seed + k, 3) for k in range(3)], 1))
def dropf(p, fn):
    """removes the faces whose centre fulfils fn(centres)"""
    i = np.where(p.f < 0, p.f[:, [2]], p.f); k = ~fn(p.v[i].mean(1)); return p.cp(f=p.f[k], uv=p.uv[k], m=p.m[k])
def remat(p, fn, m): i = np.where(p.f < 0, p.f[:, [2]], p.f); q = p.m.copy(); q[fn(p.v[i].mean(1))] = mid(m); return p.cp(m=q)
def zuv(p):
    """box projection with v always upright, so that rain runs go down on every side"""
    i = np.where(p.f < 0, p.f[:, [2]], p.f); P = p.v[i]; N = np.abs(np.cross(P[:, 2] - P[:, 0], P[:, 3] - P[:, 1]) + np.cross(P[:, 1] - P[:, 0], P[:, 2] - P[:, 0]) * .01); a = np.where(N[:, 2] > 1.6 * np.maximum(N[:, 0], N[:, 1]), 2, np.where(N[:, 0] > N[:, 1], 0, 1)); uv = np.where((a == 0)[:, None, None], P[..., [1, 2]], np.where((a == 1)[:, None, None], P[..., [0, 2]], P[..., [0, 1]])); return p.cp(uv=uv)
def facet(p, fn):
    """gives every face its own corners and multiplies their colour by fn(upward part of the face normal)"""
    i = np.where(p.f < 0, p.f[:, [2]], p.f); n = np.cross(p.v[i[:, 2]] - p.v[i[:, 0]], p.v[i[:, 3]] - p.v[i[:, 1]]) + 1e-3 * np.cross(p.v[i[:, 1]] - p.v[i[:, 0]], p.v[i[:, 2]] - p.v[i[:, 0]]); k = fn(nz(n)[:, 2]); f = np.arange(len(p.f) * 4).reshape(-1, 4); f[p.f[:, 3] < 0, 3] = -1; return p.cp(v=p.v[i].reshape(-1, 3), f=f, c=(p.c[i] * k[:, None, None]).reshape(-1, 3))
def twotone(p, k, lime=(1, 1, 1), skin=(1, 1, 1), ml='rainlime', ms='rainskin'):
    """stucco with a black skin of lichen: k 0..1 per vertex. Pale lime and dark skin are two materials that meet at the same brightness, so no hard blots"""
    k = np.clip(k, 0, 1); a = np.interp(k, [0, .28, .55, 1], [1., .82, .34, .12])[:, None] * np.asarray(lime, float); b = np.interp(k, [0, .45, .75, 1], [3.6, 2.5, 1.35, 1.])[:, None] * np.asarray(skin, float); i = np.where(p.f < 0, p.f[:, [2]], p.f); d = k[i].mean(1) > .5; o = []
    for q, m, c in ((~d, ml, a), (d, ms, b)):
        if q.any(): f = p.f[q]; u, w = np.unique(np.where(f < 0, f[:, [2]], f), return_inverse=True); w = w.reshape(-1, 4); w[f[:, 3] < 0, 3] = -1; o.append(Part(p.v[u], w, p.uv[q], mid(m), (p.c * c)[u]))
    return join(o)
def bat(r0, z0, r1, z1, n, d0=.8, d1=1.):
    """rows of a stepped batter for wall()"""
    o = []
    for i in range(n): r = r0 + (r1 - r0) * i / n; o += [(r, z0 + (z1 - z0) * i / n, d0), (r, z0 + (z1 - z0) * (i + 1) / n - .015, d1)]
    return o
def _off(prof, z): q = np.array([(r[1], r[0]) for r in prof], float); q[:, 0] += np.arange(len(q)) * 1e-7; return np.interp(z, q[:, 0], q[:, 1])
def _top(prof, d): zz = np.linspace(prof[0][1], prof[-1][1], 1200); mx = np.maximum.accumulate(_off(prof, zz)[::-1])[::-1]; return np.interp(-np.asarray(d), -mx + np.arange(1200) * 1e-9, zz)
def _dred(x, y, a): X, Y = np.abs(x), np.abs(y); n = len(a); return np.min([np.maximum(X - a[i], Y - a[n - 1 - i]) for i in range(n)], 0)
def _doct(x, y, r): return np.max([x * math.cos(k * math.pi / 4) + y * math.sin(k * math.pi / 4) for k in range(8)], 0) - r
def sash(st, Q, z0, z1, col, amp, sag, nw, seed, fold=1., span=1.9, closed=True):
    """cloth tied round a stupa at the corners Q (k,2) and between them: hangs in curved folds from tie to tie, lower edge sags; H: faded and torn"""
    lod = st.lod; Q = np.asarray(Q, float); nw = (nw, max(3, nw // 2), 2)[lod]; nu = (22, 9, 4)[lod] if span < 2.5 else (26, 9, 3)[lod]; tn = st.pick(1., .30, 1); X, T = [], []; R_ = np.roll(Q, -1, 0); ar = np.sign((Q[:, 0] * R_[:, 1] - R_[:, 0] * Q[:, 1]).sum())
    for p, q in list(zip(Q, R_))[:None if closed else -1]:
        k = max(1, int(round(np.linalg.norm(q - p) / span))); m = max(3, int(nu * min(1, np.linalg.norm(q - p) / k / span * 1.2)))
        for j in range(k): t = np.arange(m) / m; X.append(p + (q - p) * ((j + t) / k)[:, None]); T.append(t)
    X, T = np.concatenate(X), np.concatenate(T); X, T = np.r_[X, X[:1] if closed else Q[-1:]], np.r_[T, 0.]; par = 4 * T * (1 - T); w = np.linspace(0, 1, nw)[None]; E = np.diff(X, axis=0); E = E / np.linalg.norm(E, axis=1)[:, None]; E = np.r_[E[-1:] if closed else E[:1], E, E[:1] if closed else E[-1:]]; M = E[:-1] + E[1:]; M = M / np.linalg.norm(M, axis=1)[:, None]; n_ = np.c_[M[:, 1], -M[:, 0], M[:, 0] * 0] * ar; n_ = n_ / np.clip((M * E[1:]).sum(1), .6, 1)[:, None]; nx = vnoise(np.c_[X, X[:, :1] * 0], .5, seed, 2)[:, None]; pp = par[:, None]
    if closed: nx[-1] = nx[0]
    ph = 2 * np.pi * (3.1 * w * fold + .62 * pp + .35 * nx); d = amp * (.45 + .55 * pp) * (np.sin(ph) + .45 * np.sin(2.1 * ph + 1.3 + 2 * nx)) + .45 * amp * np.exp(-np.minimum(T, 1 - T)[:, None] / .05) * np.sin(w * 38); d = d + 1.35 * amp + .02 * (1 - w) * pp; z0 = np.reshape(z0, (-1, 1)) if np.ndim(z0) == 0 else np.reshape(z0(X), (-1, 1)); z = z0 + (z1 - z0) * w - sag * st.pick(1, 1.5, 1) * (pp ** .8) * (1 - w) * (1 + st.pick(.35, 1., .3) * nx) - .18 * sag * pp * w
    P = np.stack([X[:, :1] + n_[:, :1] * d, X[:, 1:] + n_[:, 1:2] * d, z * np.ones_like(d)], -1); L = np.r_[0, np.linalg.norm(np.diff(X, axis=0), axis=1).cumsum()]; q = grid(P, 'sashcloth', np.stack([L[:, None] * np.ones((1, nw)), z * np.ones_like(d)], -1)); N3 = np.repeat(n_, nw, 0); q = q if (normals(q) * N3).sum() > 0 else q.flip(); sh = np.clip((d - 1.35 * amp) / (1.45 * amp), -1, 1); c = (np.asarray(col) * .20 + .095 if st.k == 'H' else np.asarray(col) * tn) * (1 + .16 * sh.reshape(-1, 1)); q = q.cp(c=c * np.ones((len(q.v), 3))); q = q + q.flip().tint(.7).cp(v=q.v - N3 * .012)
    if st.k == 'H': q = q.cp(c=q.c * (1 - .45 * sstep(-.2, .5, vnoise(q.v * [1, 1, .6], 1.3, seed + 3, 3)))[:, None]); q = dropf(q, lambda c_: vnoise(c_, 1.15, seed + 2, 3) - .30 * (c_[:, 2] < z1 - .72 * (z1 - z0.mean())) < -.52)
    return q
# --- the one thing that is still cared for in the abandoned style, another one at every temple. No figure
def flame(st, h=.10): return lathe([(.002, 0), (.17 * h, .20 * h), (.15 * h, .45 * h), (.006 * h, h)], st.n(9, 5), 'glow', cap=False)
def candle(st, h, r=.018, seed=0, col=(3.2, 2.7, 1.5), lit=True):
    """wax candle with a sunken top, runs of wax down its side and a puddle at the foot"""
    g = np.random.default_rng(seed); n = (12, 6, 4)[st.lod]; z = np.linspace(0, h, (9, 4, 2)[st.lod]); p = lathe([(r * (1.9 if st.lod < 2 else 1), 0)] * (st.lod < 2) + [(r * (1 + .035 * math.sin(q * 45 + seed) - .10 * q / max(h, .01)), q + (.006 if i == 0 else 0)) for i, q in enumerate(z)] + [(r * .55, h - .3 * r)], n, 'whitelime', cap=False); o = [p]
    if st.lod == 0:
        for i in range(4): a = g.uniform(0, 6.28); L = h * g.uniform(.2, .8); x, y = r * 1.02 * math.cos(a), r * 1.02 * math.sin(a); o.append(sweep(np.array([(x * .8, y * .8, h), (x, y, h - .1 * L), (x * 1.04, y * 1.04, h - .7 * L), (x * 1.06, y * 1.06, h - L)]), circ(1, 5), 'whitelime', up=(1, .3, 0), scale=np.array([.22, .20, .24, .34])[:, None].repeat(2, 1) * r))
    return join(o).tint(np.array(col)) + (flame(st, max(.055, r * 3.6)).mv(0, 0, h) if lit else cyl(.0025, .0025, .016, 4, 0, 'teakdark').mv(0, 0, h - .004))
def incense(st, x, y, z, L=.26, seed=0):
    """three joss sticks with a red ember"""
    g = np.random.default_rng(seed); o = []
    for i in range(3): t = np.array([x + g.uniform(-.05, .05), y + g.uniform(-.03, .05), z + L * g.uniform(.75, 1.)]); f = np.array([x + .010 * (i - 1), y, z]); o += [sweep(np.stack([f, t]), circ(1, (5, 3, 3)[st.lod]), 'teakdark', up=(1, 0, 0), scale=np.full((2, 2), .0028)).tint(A2(2.2, .8, .5)), box(.007, .007, .010, 0, 'glow', base=True).tint((1., .35, .12)).mv(*t)]
    return join(o)
def buds(st, P, r=.012, col=(3.6, 3.7, 3.4), seed=0):
    """jasmine buds or small flower heads"""
    b = lathe([(.001, 0), (r * .8, r * .45), (r, r * .9), (r * .55, r * 1.8), (.001, r * 2.2)], (6, 4, 3)[st.lod], 'whitelime', cap=False); g = np.random.default_rng(seed); c = np.array(col) * (.86 + .24 * g.random((len(P), 1))); return arr(b, np.stack([rotm('x', q) @ rotm('z', w) for q, w in g.uniform((-60, 0), (60, 360), (len(P), 2))]), P, None, c)
def marigold(st, r=.036, seed=0):
    g = np.random.default_rng(seed); n = (7, 5, 4)[st.lod]; b = lathe([(r * .4, 0), (r, r * .45), (r * .86, r), (.001, r * 1.35)], n, 'sashcloth', cap=False); return b.tint(np.array((4.6, 1.7, .10)) * g.uniform(.75, 1.1))
def vigil(st, s=1., kind='table', seed=5):
    """H only. table: low altar with a stained cloth and old candles; lamp: oil lamp in a clay saucer; jasmine: tray of fresh jasmine with incense; candle: one tall yellow candle on the stone; krathong: banana leaf boat with one light"""
    lod = st.lod; g = np.random.default_rng(seed); n = st.n(16, 7); clay = 'clayjar' if 'clayjar' in MATS else 'oldbrick'
    saucer = lambda r, c=(2.0, 1.25, .85): lathe([(r * .45, 0), (r * .86, r * .24), (r, r * .46), (r * .93, r * .47), (r * .80, r * .26), (.001, r * .16)], n, clay, cap=False).tint(np.array(c))
    if kind == 'lamp':
        o = [saucer(.13), lathe([(.108, .042), (.001, .043)], n, 'teakdark', cap=False).tint(A2(1.5, .95, .35)), sweep(np.array([(.02, 0, .046), (.07, -.02, .050), (.122, -.035, .068)]), circ(1, 5), 'whitelime', up=(0, 0, 1), scale=np.full((3, 2), .006)).tint(2.), flame(st, .10).mv(.122, -.035, .068)] + ([marigold(st, .034, i).mv(-.17 + .02 * i, .05 - .085 * i, 0) for i in range(3)] if lod < 2 else [])
    elif kind == 'jasmine':
        a = g.uniform(0, 6.28, (90, 34, 0)[lod]); q = .13 * np.sqrt(g.random(len(a))); o = [lathe([(.15, 0), (.17, .016), (.205, .030), (.200, .034), (.160, .020), (.001, .018)], n, 'gilt', cap=False).tint(A2(1.2, 1.1, .9)), lathe([(.185, .026), (.11, .046), (.001, .052)], n, 'bananaleaf' if 'bananaleaf' in MATS else 'sashcloth', cap=False).tint(st.pick((1, 1, 1), (1.7, 5.4, 2.6), (1, 1, 1)))]
        if len(a): o.append(buds(st, np.c_[np.cos(a) * q, np.sin(a) * q, .034 + .050 * (1 - (q / .14) ** 2) * g.uniform(.6, 1.1, len(a))], .0125, seed=seed))
        if lod < 2:                                                            # garland: ring of buds with a marigold and a hanging tail
            t = np.linspace(0, 2 * np.pi, (34, 15)[lod], endpoint=False); o += [buds(st, np.c_[.10 * np.cos(t) + .06, .085 * np.sin(t) - .05, .075 + .018 * np.cos(t * 2)], .0140, seed=seed + 1), marigold(st, .030, 2).mv(.07, -.145, .05), buds(st, np.c_[np.linspace(.07, .11, 7), np.linspace(-.155, -.225, 7), np.linspace(.058, .012, 7)], .0125, seed=3)]
        o += [saucer(.055).mv(-.25, .02, 0), incense(st, -.25, .02, .02, .27, seed), candle(st, .07, .016, seed).mv(.27, .03, 0)]
    elif kind == 'candle': o = [candle(st, .62, .030, 11, (4.0, 2.35, .34)), lathe([(.085, 0), (.070, .007), (.001, .010)], n, 'whitelime', cap=False).tint(A2(3.6, 2.1, .32)).sc(1.25, .9, 1)] + ([marigold(st, .034, i + 7).mv(.14 + .05 * i, -.05 + .06 * i, 0) for i in range(2)] if lod < 2 else [])
    elif kind == 'krathong':
        bl = 'bananaleaf' if 'bananaleaf' in MATS else 'sashcloth'; gr = np.array(st.pick((1, 1, 1), (1.7, 5.4, 2.6), (1, 1, 1))); o = [lathe([(.13, 0), (.15, .012), (.15, .055), (.001, .060)], n, bl, cap=False).tint(gr)]; m = (18, 10, 6)[lod]
        for k, (r_, L, tilt) in enumerate(((.150, .105, 34), (.138, .125, 18))[:2 if lod < 2 else 1]): lf = leaf(L, .062, .010, bl, 0, .95, 6).tint(gr * (1.3, .9)[k]).rot('x', tilt); o += [lf.mv(0, -r_, .022 + .012 * k).rot('z', 360 * (i + .5 * k) / m) for i in range(m)]
        o += [marigold(st, .040, i).mv(.090 * math.cos(i * 1.047), .090 * math.sin(i * 1.047), .058) for i in range((6, 4, 0)[lod])] + [candle(st, .15, .015, 4, (4.0, 2.6, .5)).mv(0, 0, .058), incense(st, .035, .035, .06, .24, 8)]
    else:
        w = 1.5; tone = lambda p: p.cp(c=p.c * (np.array(st.pick((1, 1, 1), (.60, .54, .38), (1, 1, 1))) * (.35 + .65 * sstep(-.30, .28, vnoise(p.v * [1, 1, .6], 5., 9, 3) + .20 * vnoise(p.v, 22., 10, 2)))[:, None])); xs, ys = np.linspace(-w / 2, w / 2, (25, 13, 3)[lod]), np.linspace(-.28, .28, (9, 5, 2)[lod]); X, Y = np.meshgrid(xs, ys, indexing='ij'); top = orientto(grid(np.stack([X, Y, np.full(X.shape, .412)], -1), 'sashcloth'), (0, 0, 1)); o = [tone(top), box(w - .10, .46, .405, 0, 'teakdark', base=True).tint(1.8)]
        ring = np.array([(-w / 2, .28), (-w / 2, -.28), (w / 2, -.28), (w / 2, .28), (-w / 2, .28)]); L = resample(np.c_[ring, np.zeros(5)], (110, 44, 9)[lod]); u = np.linspace(0, 1, len(L)) * 4.1; nn = nz(np.c_[L[:, :2] * [.28 / (w / 2), 1], np.zeros(len(L))]); nn[np.abs(L[:, 1]) > .279] = [0, 1, 0]; nn = np.where(np.abs(L[:, 1:2]) > .279, np.c_[L[:, 0] * 0, np.sign(L[:, 1]), L[:, 0] * 0], np.c_[np.sign(L[:, 0]), L[:, 0] * 0, L[:, 0] * 0]); dr = np.minimum(.345 + .035 * np.sin(u * 5) + .05 * vnoise(np.c_[u * 3, u * 0, u * 0], 1., 12, 2), .404)
        P = np.stack([L + nn * (.004 + .022 * t * (.5 + .5 * np.sin(u * 23 + 2 * np.sin(u * 5))))[:, None] - np.c_[u * 0, u * 0, dr * t - .412] for t in np.linspace(0, 1, (6, 3, 2)[lod])], 1); q = grid(P, 'sashcloth', None); c_ = q.v[q.f[:, 0]] ; q = orient(q) if False else q; nq = normals(q); q = q if (nq * np.sign(q.v * [1, 1, 0])).sum() > 0 else q.flip(); o += [tone(q)] + ([tone(q.flip()).tint(.6).mv(0, 0, -.002).sc(.995, .99, 1)] if lod < 2 else [])
        for i, (x, y, h, on) in enumerate(((-.58, -.08, .10, 1), (-.45, .10, .25, 0), (-.30, -.10, .17, 1), (-.12, .08, .34, 1), (.05, -.12, .06, 0), (.20, .09, .21, 1), (.36, -.06, .13, 1), (.55, .08, .29, 0))[::(1, 1, 3)[lod]]): o.append(candle(st, h, .021 + .004 * (i % 3), 20 + i, ((2.3, 1.9, 1.05), (2.5, 1.7, .6))[i % 2], bool(on)).mv(x, y, .412))
        if lod < 2: o += [saucer(.07).mv(.05, .13, .412), incense(st, .05, .13, .43, .27, 6)] + [marigold(st, .036, i).mv(-.66 + .05 * (i % 3) + .025 * (i // 3), .12 + .05 * (i // 3), .412) for i in range(5)]
    return join(o).sc(s)
STREAKY = ('blackstucco', 'limewash', 'whitelime', 'stone', 'oldbrick', 'ruinbrick', 'wornbrick', 'rainlime', 'rainskin', 'sootrender', 'concrete')   # curved arches too, which upright() in assets.py leaves as they are
def plumb(p):
    """upright faces whose rain streaks or brick courses would lie on their side get an upright projection"""
    i = np.where(p.f < 0, p.f[:, [2]], p.f); P, t = p.v[i], p.uv; e1, e2, d1, d2 = P[:, 1] - P[:, 0], P[:, 2] - P[:, 0], t[:, 1] - t[:, 0], t[:, 2] - t[:, 0]; n = np.cross(e2, P[:, 3] - P[:, 1]); j = p.f[:, 3] < 0; n[j] = np.cross(e1[j], e2[j]); n = n / np.maximum(np.linalg.norm(n, axis=1), 1e-12)[:, None]; det = d1[:, 0] * d2[:, 1] - d1[:, 1] * d2[:, 0]
    b = e2 * d1[:, :1] - e1 * d2[:, :1]; b = b / np.maximum(np.linalg.norm(b, axis=1), 1e-12)[:, None]; z = np.array([0, 0, 1.]) - n * n[:, 2:]; z = z / np.maximum(np.linalg.norm(z, axis=1), 1e-9)[:, None]; w = np.isin(p.m, [mid(m) for m in STREAKY if m in MATS]) & (np.abs(n[:, 2]) < .6) & (np.abs((b * z).sum(1)) < .7); uv = p.uv.copy(); uv[w] = zuv(p).uv[w]; return p.cp(uv=uv)
def nightlight(st, floor=None, kind='candle', seed=1, R=.85):
    """H only: the one light still on inside. A pale thick candle in a clay dish, or a clay oil lamp; the wax shines through under the flame and the floor around it is warm (disc of the floor's own material floor, brighter towards the light). Stands on z = 0"""
    n = st.n(16, 8); lod = st.lod; clay = 'clayjar' if 'clayjar' in MATS else 'oldbrick'; g = np.random.default_rng(seed); o = []; dish = lambda r, h: lathe([(r * .55, 0), (r * .92, h * .55), (r, h), (r * .92, h * 1.02), (r * .80, h * .60), (.001, h * .45)], n, clay, cap=False).tint(A2((3.4, 2.0, 1.25)))
    if kind == 'lamp':
        o += [dish(.15, .075), lathe([(.128, .058), (.001, .060)], n, 'lumen', cap=False).tint(A2((.16, .075, .02))), sweep(np.array([(.03, 0, .060), (.09, -.03, .066), (.140, -.050, .088)]), circ(1, 5), 'lumen', up=(0, 0, 1), scale=np.full((3, 2), .008)).tint(A2((.40, .25, .10))), flame(st, .15).mv(.140, -.050, .086)]
    else:
        H, r = .36, .042; z = np.linspace(0, H, (12, 6, 3)[lod]); w = lathe([(r * (1.02 + .05 * math.sin(q * 38 + seed) - .10 * q / H), q) for q in z] + [(r * .55, H - .012), (.001, H - .014)], n, 'lumen', cap=False); W = [w]
        if lod == 0:
            for i in range(6): a, L = g.uniform(0, 6.28), H * g.uniform(.25, .9); x, y = r * .98 * math.cos(a), r * .98 * math.sin(a); W.append(sweep(np.array([(x * .8, y * .8, H), (x, y, H - .1 * L), (x * 1.05, y * 1.05, H - .7 * L), (x * 1.08, y * 1.08, H - L)]), circ(1, 5), 'lumen', up=(1, .3, 0), scale=np.array([.22, .20, .24, .36])[:, None].repeat(2, 1) * r))
        w = join(W); q = np.clip(w.v[:, 2] / H, 0, 1)[:, None]; o += [w.cp(c=np.array((.085, .066, .042)) * (1 - q ** 2.2) + np.array((.62, .36, .13)) * q ** 2.2), dish(.12, .035), flame(st, .15).mv(0, 0, H - .012), lathe([(.096, H - .050), (.096, H - .064), (.101, H - .064), (.101, H - .046), (r * .8, H - .040)], n, 'gilt', cap=False).tint(.5), orientto(lathe([(r * .8, H - .052), (.096, H - .052)], n, 'glow', cap=False), (0, 0, -1))] + ([candle(st, .13, .030, seed + 3, (2.6, 2.3, 1.7), False).mv(.19, .04, 0), candle(st, .07, .034, seed + 4, (2.6, 2.3, 1.7), False).mv(-.17, .07, 0)] if lod < 2 and R > .3 else [])
    if floor and lod < 2:
        a = np.linspace(0, 2 * np.pi, (33, 17)[lod]); rr = np.array((0, .10, .22, .40, .65, 1.)) * R; V = np.stack([np.outer(np.cos(a), rr), np.outer(np.sin(a), rr), np.full((len(a), len(rr)), .004)], -1); d = orientto(grid(V, floor, V[..., :2].copy()), (0, 0, 1)); q = np.clip(1 - np.hypot(d.v[:, 0], d.v[:, 1]) / R, 0, 1)[:, None] ** 1.6; o.append(d.cp(c=1 + q * np.array((10., 4.6, .9))))
    return join(o)
def cared(st, p, kind, s=1., x=0., y=0., z=0., seed=5):
    """last step of every model. H: sets down the one lit thing, z is the height of the step or ledge it stands on"""
    p = plumb(p); return p + vigil(st, s, kind, seed).mv(x, y, z) if st.k == 'H' else p
# ------------------------------------------------------------------ 1. Chedi Luang
# Photos: 20171105 Wat Chedi Luang 9897 (from the south-west), Wat Chedi Luang Diagonal (north-west), stupa-02 (north), S, SE and W views on Commons.
# Measured by fitting six cameras to 100 points (front -Y = south):
#  base 54 m wide, whole height 44 m: skirt wall 2 m with small openings, two black steps, battered foot to 5.5, pale band, black ledge at 8.1
#  elephant wall 8.1-11.6 set back 4 m, 28 places (7.35, 11.65, 16 from the axis and the corners); five restored, all in the south-west
#  pierced brick parapet 12.2-13.6, eight lotus openings each side of a stair; platform 40 m wide
#  body: square with stepped corners, corners at (4.8,16.2) (7.8,14.9) (12.4,12.4), mouldings to 17.6, shaft to 24.7, cornices at 27.5, 31.1, 34.3
#  above it an octagon 22 m wide; only its north half stands: raw brick cliff to the south, peak 44.2 west of the axis, dip, lower bump to the east
#  niches 3.5 m wide, crown tip at 25.9, white scrollwork in the west, smooth grey in the south, decayed in the north, walled up in the east
#  stairs 6.5 m wide, 49 degrees, worn to a black slope between thick rounded banisters; five-headed nagas 5.7 m, northern pair only stumps
# Colour: brick #a8714f to #c98f5a in the sun, plaster rests #c9b393, every ledge and stair black-brown with moss, stucco pale grey with black skin
CLA = (4.8, 7.78, 12.36, 14.9, 16.2)
CLBODY = [(1.55, 12.1, .5), (1.55, 13.1, .6), (1.25, 13.15, .9), (1.25, 14.1, .5), (1.45, 14.2, .6), (1.45, 14.5, 1.), (1.1, 14.56, 1.), (1.1, 15.1, .6), (.85, 15.3, .9), (.85, 15.95, .25), (1.15, 16.05, .35), (1.15, 16.35, 1.), (.75, 16.42, 1.), (.75, 16.7, .7), (.42, 16.9, .95), (.42, 17.2, .5), (.15, 17.35, .85), (.15, 17.5, .7), (0, 17.6, .6), (0, 18.2, .12), (0, 21.14, .06), (0, 21.32, .06), (0, 24.3, .04), (0, 24.55, .12), (.26, 24.6, .15), (.26, 24.72, .4), (.10, 24.74, .4), (.10, 24.86, .2), (.30, 24.9, .2), (.30, 25.02, .5), (.06, 25.06, .4), (.06, 25.7, .15), (.45, 25.9, .3), (.45, 26.6, .75), (.62, 26.8, .9), (.62, 27.45, 1.), (.40, 27.52, 1.)] + bat(.2, 27.56, -1.3, 29.5, 11, .55, .90) + [(-1.45, 29.55, .5), (-1.45, 30.3, .15), (-1.2, 30.38, .3), (-1.2, 30.6, .5), (-1.05, 30.68, .8), (-1.05, 31.1, 1.), (-1.3, 31.15, 1.)] + bat(-1.4, 31.18, -2.4, 32.8, 9, .55, .92) + [(-2.5, 32.85, .5), (-2.5, 33.5, .15), (-2.32, 33.58, .3), (-2.32, 33.8, .5), (-2.15, 33.88, .8), (-2.15, 34.3, 1.), (-2.6, 34.4, 1.)]
CLOCT = [(1.3, 33.6, 0.5), (1.26, 34.7, 0.25), (1.36, 34.76, 0.45), (1.36, 34.92, 1), (1.21, 34.98, 0.7), (1.19, 35.26, 0.25), (1.21, 35.98, 0.45), (1.21, 36.14, 1), (1.04, 36.2, 0.7), (1.01, 36.48, 0.25), (0.99, 37.18, 0.45), (0.99, 37.34, 1), (0.82, 37.4, 0.7), (0.78, 37.68, 0.25), (0.72, 38.48, 0.45), (0.72, 38.64, 1), (0.53, 38.7, 0.7), (0.48, 38.98, 0.25), (0.36, 39.88, 0.45), (0.36, 40.04, 1), (0.17, 40.1, 0.7), (0.12, 40.38, 0.25), (-0.02, 41.28, 0.45), (-0.02, 41.44, 1), (-0.22, 41.5, 0.7), (-0.31, 41.78, 0.25), (-0.7, 42.8, 0.3), (-0.95, 43.5, 0.5), (-1.1, 45.4, 0.5)]
def _worn(z): return np.mean([_off(CLOCT, np.clip(np.asarray(z, float) + d, 33.6, 46)) for d in np.linspace(-1.3, 1.3, 9)], 0) - .06
class CLRuin:
    """what is left of the top: height of the broken floor, position of the brick cliff, rim of the tower"""
    def __init__(s, st): s.h = st.k == 'H'
    def ln(s, x): x = np.asarray(x, float); return vnoise(np.stack([x.reshape(-1) * .30, 0 * x.reshape(-1), 0 * x.reshape(-1)], 1), 1., 25, 2).reshape(x.shape)
    def ledge(s, x, z): k = np.floor((z - 25.56) / .13 + 1e-4); return k, np.floor((k + 5 * s.ln(x) + 4 * (np.abs(x) > 4.7) + 3 * (np.abs(x) > 7.4)) / 9.)          # number of the course (two bricks high) and of the ledge above it; the ledges jump by whole courses along the wall
    def rim(s, x): z = np.interp(x, [-9.5, -8, -6.8, -5.6, -4.6, -3.4, -2.2, -.8, 1.2, 3, 4.8, 6.4, 8, 9.5], [40.4, 42., 43.5, 44.2, 44.1, 43.3, 42.2, 41.7, 41.5, 42.0, 42.8, 42.3, 41, 39.4]); q = np.stack([x, x * 0, x * 0], -1).reshape(-1, 3); return z + (.20 * vnoise(q, 1.6, 3, 3) + .10 * np.sign(vnoise(q, 3.1, 4, 1)) + .52 * np.round(2.2 * vnoise(q, .85, 7, 2)) / 2.2).reshape(np.shape(x)) - (1.2 + .5 * np.sin(np.asarray(x) * 1.7) if s.h else 0)
    def yc(s, x, z):
        x, z = np.broadcast_arrays(np.asarray(x, float), np.asarray(z, float)); w = np.interp(z, [28, 34, 40, 44], [10.6, 9.6, 8.4, 7.2]); ys = lambda z_: np.interp(z_, [25, 28.5, 30.5, 33, 36, 40, 44], [-9.5, -6.5, -3.5, -1, .6, 1.8, 2.5]); k, lg = s.ledge(x, z); y = .42 * ys(z) + .58 * ys(25.56 + .13 * 9 * (lg + .5)) + 1.9 * (np.abs(x) / w) ** 4 + (.55 * sstep(4.55, 4.75, np.abs(x)) + .85 * sstep(7.25, 7.45, np.abs(x))) * sstep(43., 38., z) + np.clip(.10 + 1.9 * vnoise(np.stack([x.reshape(-1) * .33, lg.reshape(-1) * 3.3, 0 * lg.reshape(-1)], 1), 1., 38, 2), 0, 1).reshape(x.shape) * (.22 * ((k - 9 * lg) < 2) - .20 * ((k - 9 * lg) >= 7))          # broken back in ledges of nine courses; the corners of the plan below go on upward
        P = np.stack([x, x * 0, z], -1).reshape(-1, 3); k, lg = k.reshape(-1), lg.reshape(-1); big = vnoise(P * [1, 1, .6], .30, 21, 2); blk = np.round(vnoise(np.stack([P[:, 0], lg * 5.3, lg * 0], 1), .70, 29, 2) * 2.4) / 2.4; crs = vnoise(np.stack([P[:, 0] * .55, k * 7.7, k * 0], 1), 1., 22, 2); edge = sstep(1.22, .92, np.abs(x) / w).reshape(-1); fine = vnoise(np.stack([P[:, 0] * 1.5, k * 3.1, k * 0], 1), 1., 35, 1); return y + edge.reshape(x.shape) * (.80 * big + .46 * blk + (.10 if not s.h else .13) * crs + .075 * fine).reshape(x.shape)
    def F(s, x, y):
        x, y = np.broadcast_arrays(np.asarray(x, float), np.asarray(y, float)); P = np.stack([x, y, x * 0], -1).reshape(-1, 3); n1, n2 = vnoise(P, .28, 31, 2).reshape(x.shape), vnoise(P, 1.3, 32, 2).reshape(x.shape); tal = 2.4 * sstep(-11.5, -6.6, y) * sstep(10.5, 7., np.abs(x)); ramp = np.interp(y, [-7, -4.8, -1.2, 1.6, 2.7, 3.6, 4.6, 6, 9], [25.9, 26.1, 27.5, 28.1, 30., 31.2, 33., 37., 60.])
        ramp = np.where(ramp > 28.2, np.floor((ramp + .12 * n2 + .55 * n1) / .39) * .39, ramp); return np.maximum(26.18 + tal, ramp) + .10 * n1 + .19 * np.round(n2 * 2.2) / 2.2 + .07 * (np.abs(y) < 9) * (np.abs(x) > 9) * n2 - (.45 * np.clip(n1 + .4, 0, 1) if s.h else 0)
    def T(s, x, y): d = _dred(x, y, CLA); return np.where(d < -2.6, 34.4 + .38 * np.clip(-2.6 - d, 0, 3), _top(CLBODY, d))
    def top(s, x, y): r = s.rim(x); k = sstep(2.5, 7.5, y); return r * (1 - k) + np.minimum(r, 43.0) * k - .10 * np.clip(y - 3, 0, 9)
def _clbody(st):
    """body, broken floor, cliff and tower"""
    R = CLRuin(st); lod = st.lod; o = []; mo = st.pick(.35, .9, .1); g = np.random.default_rng(41); wear = st.pick(.05, .09, .02)
    pl = strips(CLA, 1.05, .16, (-3.4, -2.55, 2.55, 3.4))                          # extra points: the niches are cut out exactly there
    p = wall(st, pl, CLBODY, (.52, .62, .62)[lod], 'oldbrick', wear * .7, 1, mo, (1.12, 1.08, 1.0), rz=.8, mt=dict(oldrender=(1.02, .92, .76)))
    pf = lambda c: (c[:, 2] > 17.6) & (c[:, 2] < 24.5) & ((c[:, 1] > 7.5) & (vnoise(np.floor(c * [.5, .5, 0]) + .3, .9, 5, 1) > -.45) & (vnoise(c, .45, 25, 2) > -.38)) | (c[:, 2] > 25.06) & (c[:, 2] < 25.7) & (c[:, 1] > 6)
    pl_ = remat(dropf(p, lambda c: ~pf(c)), lambda c: c[:, 2] > 0, 'limewash'); n_ = vnoise(pl_.v * [1, 1, .4], .8, 26, 3); pl_ = pl_.cp(c=pl_.c * np.array(st.pick((.56, .43, .28), (.46, .41, .33), (1, 1, 1))) * (1 + .20 * n_)[:, None]); p = dropf(p, pf) + pl_
    b_ = lambda c: np.floor(c * [.62, .62, .42] + .37); pf2 = lambda c: (c[:, 2] > 17.7) & (c[:, 2] < 24.5) & (c[:, 1] <= 7.5) & (vnoise(b_(c), .83, 33, 1) + .55 * vnoise(c, .8, 34, 2) + .16 * sstep(20.5, 24., c[:, 2]) > .30) | (c[:, 2] > 25.06) & (c[:, 2] < 25.7) & (c[:, 1] <= 6) & (vnoise(c * [1, 1, 0], .30, 35, 2) > -.05)
    p2 = remat(dropf(p, lambda c: ~pf2(c)), lambda c: c[:, 2] > 0, 'oldrender'); i2 = np.where(p2.f < 0, p2.f[:, [2]], p2.f); p2 = Part(p2.v, p2.f, p2.uv, p2.m, p2.c * np.array(st.pick((.98, .86, .70), (1.12, 1.08, 1.0), (1, 1, 1))) * (clpatina(p2.v, st) ** .7)); p = dropf(p, pf2) + p2 if st.k != 'S' else p          # rests of cream stucco on a fifth of the shaft
    if lod < 2: p = dropf(p, lambda c: (np.minimum(np.abs(c[:, 0]), np.abs(c[:, 1])) < 3.4) & (np.maximum(np.abs(c[:, 0]), np.abs(c[:, 1])) > 15.4) & ((c[:, 2] < 17.62) | (np.minimum(np.abs(c[:, 0]), np.abs(c[:, 1])) < 2.55) & (c[:, 2] < 21.2) | (np.minimum(np.abs(c[:, 0]), np.abs(c[:, 1])) < 1.0) & (c[:, 2] < 21.95)))
    z0_ = p.v[:, 2].copy(); p = lower(p, lambda v: R.F(v[:, 0], v[:, 1])); q_ = np.maximum(_off(CLBODY, z0_) - _off(CLBODY, p.v[:, 2]), 0) * (z0_ - p.v[:, 2] > .02); h_ = .01; X_, Y_ = p.v[:, 0], p.v[:, 1]; p.v[:, :2] -= np.stack([_dred(X_ + h_, Y_, CLA) - _dred(X_ - h_, Y_, CLA), _dred(X_, Y_ + h_, CLA) - _dred(X_, Y_ - h_, CLA)], 1) / (2 * h_) * q_[:, None]          # a cornice that is broken away does not leave its lip hanging in the air
    f = R.F(p.v[:, 0], p.v[:, 1]); k = sstep(2.3, .95, f - p.v[:, 2] + .95 * vnoise(p.v, .7, 77, 2)) * (p.v[:, 2] > 25.0); p = p.cp(c=p.c * (1 - .92 * k[:, None]) + BRICKBLACK * 1.1 * .92 * k[:, None]); o.append(p)
    # broken floor on the south half and the ledge round the tower
    e = .56; L = [-a - e for a in CLA] + [a + e for a in CLA] + [s * (a - 2.6) for a in CLA for s in (-1, 1)]; stp = (.42, 1.0, 2.4)[lod]
    def lines(L):
        L = sorted(L); q = [L[0]]
        for a, b in zip(L[:-1], L[1:]):
            if b - a > 1e-6: n = max(1, math.ceil((b - a) / stp)); q += list(a + (b - a) * np.arange(1, n + 1) / n)
        return np.array(q)
    xs, ys = lines(L), lines(L); X, Y = np.meshgrid(xs, ys, indexing='ij'); F_, T_ = R.F(X, Y), R.T(X, Y); Z = np.minimum(F_, T_); D_ = _dred(X, Y, CLA); ex = np.maximum(D_ - (_off(CLBODY, Z) + .08), 0) * (np.abs(X) > np.abs(Y)) * (np.abs(Y) < 6); X2 = X - np.sign(X) * ex; cx, cy = (xs[1:] + xs[:-1]) / 2, (ys[1:] + ys[:-1]) / 2; CX, CY = np.meshgrid(cx, cy, indexing='ij'); fc, dc = R.F(CX, CY), _dred(CX, CY, CLA); tc = R.T(CX, CY); oc = _doct(CX, CY, 9.); front = CY < R.yc(CX, np.minimum(fc, 35.)) + .9; keep = (dc < e) & ((fc < tc + .05) & (front | (np.abs(CX) > 9.6)) | (dc < -2.6) & (fc >= tc) & (oc > .6))
    q = grid(np.stack([X2, Y, Z], -1), 'oldbrick', np.stack([X, Y], -1)); q = q if normals(q)[:, 2].sum() > 0 else q.flip(); i = np.where(q.f < 0, q.f[:, [2]], q.f); cc = q.v[i].mean(1); kx, ky = np.clip(np.searchsorted(xs, X.reshape(-1)[i].mean(1)) - 1, 0, len(cx) - 1), np.clip(np.searchsorted(ys, Y.reshape(-1)[i].mean(1)) - 1, 0, len(cy) - 1); kk = keep[kx, ky]; q = q.cp(f=q.f[kk], uv=q.uv[kk], m=q.m[kk]); q = boxuv(q); i = np.where(q.f < 0, q.f[:, [2]], q.f); fn_ = np.cross(q.v[i[:, 2]] - q.v[i[:, 0]], q.v[i[:, 3]] - q.v[i[:, 1]]); sl = np.abs(fn_[:, 2]) < .90 * np.linalg.norm(fn_, axis=1); q = q.cp(c=dirtcol(q.v, .55 + .3 * vnoise(q.v, .6, 6, 2), st, 7, mo, black=BRICKBLACK)); qs = q.cp(f=q.f[sl], uv=q.uv[sl], m=np.full(sl.sum(), mid('ruincourse'), q.m.dtype), c=q.c * st.pick((1.02, .98, .95), (1.2, 1.24, 1.26), 1)); q = hem(q, .22); sl = np.r_[sl, np.zeros(len(q.f) - len(sl), bool)]; qs = qs.cp(v=qs.v + np.c_[0 * qs.v[:, 0], .03 * vnoise(qs.v, 1.4, 47, 2) - .03, 0 * qs.v[:, 0]]) if lod == 0 else qs; o += [q.cp(f=q.f[~sl], uv=q.uv[~sl], m=q.m[~sl]), qs]
    # cliff
    # level courses, every one at another depth: the riser stands upright, the tread lies level, so the brick is nowhere stretched
    ch = (.13, .36, 1.2)[lod]; nc = (80, 44, 16)[lod]; zs = 25.56 + ch * np.arange(int(19.8 / ch)); zm = zs + ch / 2; ns = len(zs); wz = np.interp(zm, [28, 34, 40, 44], [10.6, 9.6, 8.4, 7.2]); xx = np.linspace(0, 1.6, 320)[:, None] * wz; E_ = []
    for s in (-1, 1): X = s * xx; Y = R.yc(X, zm); q_ = np.broadcast_to(zm, X.shape); ok = np.where(q_ < 34.35, _dred(X, Y, CLA) < _off(CLBODY, zm), _doct(X, Y, 9.) < _worn(zm)); ok = np.r_[ok, np.zeros((1, ns), bool)]; j = np.clip(ok.argmin(0) - 1, 0, 319); E_.append(X[j, np.arange(ns)])
    S_ = np.linspace(0, 1, nc)[:, None]; X = E_[0] + (E_[1] - E_[0]) * S_; Y = R.yc(X, zm); sm = np.stack([np.convolve(np.pad(Y[:, j], 3, 'edge'), np.ones(7) / 7, 'valid') for j in range(ns)], 1); sm = np.stack([np.convolve(np.pad(sm[i], 4, 'edge'), np.ones(9) / 9, 'valid') for i in range(nc)]); hol = np.clip((Y - sm) / .30, -1, 1); Y = Y + ((g.uniform(-.040, .040, Y.shape) + .11 * (g.random(Y.shape) < .07)) if lod == 0 else g.uniform(-.03, .03, Y.shape) * (lod == 1)); U_ = np.r_[np.zeros((1, ns)), np.cumsum(np.hypot(np.diff(X, axis=0), np.diff(sm, axis=0)), axis=0)]; U_ = np.repeat(U_ - U_[nc // 2] + .143 * (np.arange(ns) % 2), 2, 1)
    al = np.linspace(0, 16, 400); al = np.c_[al, np.r_[0, np.cumsum(np.hypot(1, 12.8 * al[1:] ** 3 / 9.4 ** 4) * al[1])]]; rm = R.rim(X); P_ = np.zeros((nc, 2 * ns, 3)); H_ = np.repeat(hol, 2, 1); kl_, lg_ = R.ledge(X, np.broadcast_to(zm, X.shape)); L_ = np.repeat(kl_ - 9. * lg_ + 5 * R.ln(X), 2, 1)
    for d in (0, 1): P_[:, d::2] = np.stack([X, Y, np.minimum(zs + ch * d, rm)], -1)
    c = grid(P_, 'ruinbrick', np.stack([np.zeros((nc, 2 * ns)), np.zeros((nc, 2 * ns))], -1)); c = c.cp(c=np.stack([H_, L_, U_], -1).reshape(-1, 3)); i = np.where(c.f < 0, c.f[:, [2]], c.f); cc = c.v[i]; lo, hi = cc[..., 2].min(1), cc[..., 2].max(1); tr = hi - lo < 1e-5; u = np.where(tr[:, None], cc[..., 0], c.c[i][..., 2]); uv_ = np.stack([u, np.where(tr[:, None], cc[..., 1], cc[..., 2])], -1); mc = cc.mean(1); kk = (mc[:, 2] > R.F(mc[:, 0], mc[:, 1]) - .55) & ~(tr & (lo > R.rim(mc[:, 0]) - .02)) & (np.linalg.norm(np.cross(cc[:, 2] - cc[:, 0], cc[:, 3] - cc[:, 1]), axis=1) > 1e-5); c = c.cp(f=c.f[kk], uv=uv_[kk], m=c.m[kk]); c = orientto(c, (0, -1, .6)); w_ = np.where(c.f < 0, c.f[:, [2]], c.f); c = Part(c.v[w_].reshape(-1, 3), np.arange(len(w_) * 4).reshape(-1, 4), c.uv, c.m, c.c[w_].reshape(-1, 3)); hol = c.c[:, 0]; lp = c.c[:, 1]; fz_ = np.repeat(np.abs(np.ptp(c.v[:, 2].reshape(-1, 4), axis=1)) < 1e-5, 4); blk_ = np.clip(.95 * sstep(6.2, 7.9, lp + 2.2 * vnoise(c.v * [1, 1, .25], 1.5, 28, 3)) * np.clip(.62 + 1.2 * vnoise(c.v, .35, 30, 2), 0, 1) + .45 * fz_ + sstep(.16, .62, vnoise(c.v * [.8, .8, 1.7], .42, 30, 3) + .30 * vnoise(c.v * [1, 1, 4], 2.4, 36, 2)) * .95, 0, 1)          # black lichen: patches drawn out along the courses, a little on every ledge
    jb_ = np.repeat(np.random.default_rng(43).normal(0, .11, len(c.v) // 4) - .30 * (np.random.default_rng(44).random(len(c.v) // 4) < .09), 4); tone = .98 + jb_ + .16 * vnoise(c.v, .5, 11, 3) + .07 * vnoise(c.v * [1, 1, 8], .6, 12, 1) - .16 * sstep(.05, .55, vnoise(c.v * [.55, .55, 2.5], .9, 27, 3)); tone = tone * (1 - .22 * np.clip(hol, 0, 1) + .08 * np.clip(-hol, 0, 1)) * (1 - .86 * blk_); run = .42 * sstep(1.7, .2, np.abs(c.v[:, 0] + 1.2 + .5 * np.sin(c.v[:, 2]))) * sstep(43.5, 40.5, c.v[:, 2]) * sstep(33.5, 37.5, c.v[:, 2])
    c = c.cp(c=dirtcol(c.v, .08 + .34 * sstep(1.0, .1, R.rim(c.v[:, 0]) - c.v[:, 2]) + run, st, 13, mo * .4, black=BRICKBLACK) * tone[:, None] * (1 + .08 * vnoise(c.v * [1, 1, 3.2], 2.6, 24, 1))[:, None] * st.pick((.94, .87, .80), (1.12, 1.10, 1.08), (.92, .88, .82))); o.append(c)
    n = 90; i = g.integers(0, len(c.v), n) if lod < 2 else np.zeros(0, int); Pc = c.v[i] + np.c_[g.uniform(-.15, .15, len(i)), -g.random(len(i)) * .045 + .035, g.uniform(-.05, .05, len(i))]; Pc[:, 2] = np.round(Pc[:, 2] / .06) * .06; slope = np.degrees(np.arctan2(3.2 * 4 * np.sign(Pc[:, 0]) * np.abs(Pc[:, 0]) ** 3 / 9. ** 4, 1)); o.append(strew(st, Pc, slope, 14, (1, .15, 0), 3, .4, (.80, .74, .70), (.24, .12, .05)))
    if lod == 0: x, y = g.uniform(9.6, 14., 900) * g.choice([-1, 1], 900), g.uniform(1.4, 6., 900); z = R.F(x, y); k = (z < R.T(x, y)) & (_dred(x, y, CLA) < _off(CLBODY, z) - .1); o.append(strew(st, np.c_[x, y - .04, np.round(z / .06) * .06][k][:130], 0, 48, (1, 0, 0), 4, .4, (.80, .75, .70), (.27, .20, .055), .25 + .5 * (g.random(900)[k][:130] > .75)))
    # tower
    t = wall(st, poly(8, 9., math.pi / 8), CLOCT, .6, 'oldbrick', wear * 1.7, 15, mo, rz=.7); t = lower(t, lambda v: R.top(v[:, 0], v[:, 1])); s = t.v[:, 1] - R.yc(t.v[:, 0], t.v[:, 2]); d8 = _doct(t.v[:, 0], t.v[:, 1], 9.); zq_ = np.floor(t.v[:, 2] / .39); jag_ = np.clip(.45 + 1.3 * vnoise(np.stack([zq_ * .83, np.sign(t.v[:, 0]) * 7., 0 * zq_], 1), 1., 46, 2), 0, 1.3) * sstep(3.4, .6, s); lo_ = _worn(t.v[:, 2]) - .10 - .95 * jag_ - .22 * np.clip(vnoise(t.v, .9, 45, 2), -.6, 1); dr = np.maximum(d8 - lo_, 0) * np.maximum(sstep(7., 2.2, s), .92 * sstep(-.50, .0, vnoise(t.v, .5, 44, 2))); t = t.cp(v=t.v * np.c_[1 - dr / (9 + d8), 1 - dr / (9 + d8), np.ones(len(dr))]); s = t.v[:, 1] - R.yc(t.v[:, 0], t.v[:, 2]); ov = s < 0; i = np.where(t.f < 0, t.f[:, [2]], t.f); k = ~ov[i].all(1); v = t.v.copy(); v[ov, 1] -= s[ov] + .12; o.append(t.cp(v=v, f=t.f[k], uv=t.uv[k], m=t.m[k]))
    sx = (.34, .8, 2.)[lod]; xs, ys = np.arange(-9.6, 9.61, sx), np.arange(-1.5, 10.01, sx); X, Y = np.meshgrid(xs, ys, indexing='ij'); Z = R.top(X, Y); ro = 9 + _off(CLOCT, Z) + .06; d8 = _doct(X, Y, 0.); f = np.where(d8 > ro, ro / np.maximum(d8, 1e-6), 1); yy = R.yc(X, Z); ok = (d8 < ro) & (Y > yy); ok = ok[1:, 1:] | ok[1:, :-1] | ok[:-1, 1:] | ok[:-1, :-1]; X2, Y2 = X * f, Y * f; Y2 = np.maximum(Y2, R.yc(X2, Z) - .04); Z2 = R.top(X2, Y2); q = grid(np.stack([X2, Y2, Z2], -1), 'oldbrick', np.stack([X, Y], -1)); a, b = len(xs) - 1, len(ys) - 1; i0 = q.f.min(1); ki, kj = i0 // len(ys), i0 % len(ys); kk = ok[ki, kj]; q = q.cp(f=q.f[kk], uv=q.uv[kk], m=q.m[kk]); q = q if normals(q)[:, 2].sum() > 0 else q.flip(); i = np.where(q.f < 0, q.f[:, [2]], q.f); ar = np.linalg.norm(np.cross(q.v[i[:, 2]] - q.v[i[:, 0]], q.v[i[:, 3]] - q.v[i[:, 1]]), axis=1); q = q.cp(f=q.f[ar > 1e-4], uv=q.uv[ar > 1e-4], m=q.m[ar > 1e-4]); q = boxuv(q); q = q.cp(c=dirtcol(q.v, .5 + .3 * vnoise(q.v, .7, 16, 2), st, 17, mo, black=BRICKBLACK)); o.append(hem(q, .25))
    # bricks on the broken rims
    if lod < 2:
        O = redent([a + .44 for a in CLA]); E = np.roll(O, -1, 0) - O; n = 1250; j = g.choice(len(O), n, p=np.linalg.norm(E, axis=1) / np.linalg.norm(E, axis=1).sum()); w = g.random(n); Q = O[j] + E[j] * w[:, None]; k = (Q[:, 1] < 3.) & (R.F(Q[:, 0], Q[:, 1]) < R.T(Q[:, 0], Q[:, 1]) + .02); Q, j = Q[k], j[k]; Q, j = Q[:int(len(Q) * .38)], j[:int(len(j) * .38)]; yw = np.degrees(np.arctan2(E[j, 1], E[j, 0])); nn = nz(np.stack([E[j, 1], -E[j, 0]], 1)); Q = Q - nn * g.uniform(-.12, .5, len(Q))[:, None]; z = R.F(Q[:, 0], Q[:, 1]); m_ = np.clip(vnoise(np.c_[Q, Q[:, :1] * 0], .55, 19, 2) + .25, 0, 1) * 6.5; Q3 = np.c_[Q, z + .03 + np.floor(g.random(len(Q)) * m_) * .06]; o.append(strew(st, Q3, yw, 20, (1, .25, 0), 4, .3, dirt=.72 + .26 * g.random(len(Q3))))
        x = g.uniform(-8.3, 8.3, 900); z = R.rim(x); y = R.yc(x, z); k = _doct(x, y, 9.) < _off(CLOCT, z) - .1; x, y, z = [q[k][:int(k.sum() * .68)] for q in (x, y, z)]; o.append(strew(st, np.c_[x, y + g.uniform(-.03, .4, len(x)), z + np.floor(g.random(len(x)) * 3) * .06], None, 22, (1, .35, 0), 8, .3, dirt=.3)); x = g.uniform(-13, 13, 700); y = g.uniform(-14, -5, 700); k = (_dred(x, y, CLA) < .1); x, y = x[k], y[k]; o.append(strew(st, np.c_[x, y, R.F(x, y) + .03], None, 23, (1, .3, 0), 14, .5))
    return o, R
def _arc(w, h0, h1, n, p=1.):
    """right half of an arch line from (w, h0) up to (0, h1), then mirrored: points from the right foot over the top to the left foot"""
    a = np.linspace(0, math.pi / 2, n); q = np.c_[w * np.cos(a) ** p, h0 + (h1 - h0) * np.sin(a)]; return np.r_[q, (q * [-1, 1])[::-1][1:]]
def lotusbowl(st, r, seed):
    """brass bowl on a foot: lotus buds, white at the stem and pink at the tip, in a ring of marigold heads. H: withered, hanging over the rim"""
    g = np.random.default_rng(seed); H_ = st.k == 'H'; n = st.n(8, 5); o = [lathe([(r * .45, 0), (r * .5, r * .1), (r * .22, r * .3), (r * .9, r * .95), (r, r * 1.05), (r * .9, r)], st.n(12, 7), 'gilt', cap=False), lathe([(r * .92, r * .98), (.001, r * 1.12)], st.n(8, 5), 'cloth', cap=False).tint(st.pick((.16, .24, .07), (.14, .12, .06), 1))]
    b = lathe([(.0, 0), (.17, .05), (.30, .30), (.28, .52), (.13, .82), (.0, 1.)], st.n(7, 5), 'cloth', cap=False); t = np.clip(b.v[:, 2], 0, 1)[:, None]; A, B, C_ = (A2(*c) for c in st.pick(((.62, .70, .38), (.92, .80, .80), (.86, .30, .46)), ((.20, .20, .10), (.34, .26, .17), (.24, .15, .09)), ((1, 1, .8), (1, .9, .9), (1, .6, .7)))); b = b.cp(c=np.where(t < .45, A + (B - A) * t / .45, B + (C_ - B) * (t - .45) / .55))
    for i in range(n): a = i * 2.4 + .3 * g.random(); q = r * .74 * math.sqrt(i / n); k = r * g.uniform(1.0, 1.24); o.append(b.sc(k * .86, k * .86, k).rot('x', q / r * (34 if not H_ else 88) + g.normal() * 4).rot('z', math.degrees(a) + 90).tint(1 + g.normal() * .06).mv(math.cos(a) * q, math.sin(a) * q, r * (1.12 - q / r * .10)))
    m = st.n(9, 6); h = r * .33; o += [lathe([(h * .4, 0), (h, h * .45), (h * .86, h), (.001, h * 1.35)], st.n(6, 5), 'cloth', cap=False).tint(A2(*st.pick((1.0, .40, .02), (.30, .17, .05), (1, .6, .2))) * g.uniform(.82, 1.08)).mv(math.cos(a) * r * .92, math.sin(a) * r * .92, r * 1.0) for a in np.arange(m) / m * 2 * np.pi]; return join(o)
def nichestand(st):
    """low white stand in an empty niche: a stepped plinth with a yellow cloth over its front, jasmine and lotus in brass vases, candles between them, marigold garlands. No image and no parasol. Front to -y, floor z = 0"""
    lod = st.lod; g = np.random.default_rng(31); o = [zuv(loft([(1.10, 0), (1.10, .16), (1.0, .22), (1.0, .34), (.90, .40), (.88, .74), (.97, .81), (.97, .92), (.92, .96)], 'square', .015, m='limewash', r=0).sc(1.35, .62, 1)).tint(st.pick((1.12, 1.10, 1.05), (.62, .60, .54), 1))]; T = .96
    x = np.linspace(-.78, .78, (25, 9, 3)[lod]); r = np.linspace(0, 1, (6, 3, 2)[lod]); f = lambda t: .028 * np.sin(x * 21 + 2 * np.sin(x * 5)) * t; dr = .40 + .10 * np.cos(x / .78 * np.pi / 2); C_ = np.stack([np.stack([x, np.full(len(x), -.10), np.full(len(x), T + .006)], 1)] + [np.stack([x, -.612 - .015 * t - np.abs(f(t)), T + .006 - dr * t], 1) for t in r], 1); cl = orientto(grid(C_, 'cloth'), (0, -1, .2)); o += [cl.tint(st.pick((.93, .62, .10), (.46, .36, .16), 1)), cl.flip().mv(0, .006, -.004).tint(st.pick((.6, .4, .08), (.3, .24, .1), 1))]
    for i, (x_, y, k) in enumerate(((0, .30, 2.0), (-.62, .20, 1.7), (.62, .20, 1.7), (-1.02, -.12, 1.25), (1.02, -.12, 1.25))[:(5, 3, 0)[lod]]): o.append(lotusbowl(st, .19 * k * .92, 5 + i).mv(x_, y, T))
    for i, (x_, y, h, on) in enumerate(((-.40, -.26, .44, 1), (-.27, -.32, .30, 0), (-.14, -.24, .56, 1), (.02, -.34, .24, 0), (.15, -.25, .50, 1), (.29, -.31, .34, 0), (.42, -.24, .40, 1))[::(1, 2, 3)[lod]]): o.append(candle(st, h, .030, 60 + i, ((2.6, 2.1, 1.1), (2.7, 1.8, .55))[i % 2], bool(on) and st.k != 'S').mv(x_, y, T))
    if lod < 2:
        for s in (-1, 1) if lod == 0 else (): t = np.linspace(0, 1, 10); o += [lathe([(.021, 0), (.052, .023), (.045, .052), (.001, .070)], 6, 'cloth', cap=False).tint(A2(*st.pick((1.0, .40, .02), (.34, .19, .05), (1, .6, .2))) * (.86 + .22 * math.sin(i * 5.1) ** 2)).mv(s * (.34 + .40 * a), -.655, T - .02 - .17 * math.sin(math.pi * a)) for i, a in enumerate(t)]
        o.append(incense(st, 0, -.42, T, .26, 4))
    return join(o)
def clniche(st, kind='white'):
    """great niche of the body, front plane y = 0, floor z = 0. kind: white (carved, west), smooth (south), decay (north), closed (east)"""
    cream = kind == 'cream'; kind = 'white' if cream else kind; lod = st.lod; n = (19, 9, 5)[lod]; o = []; dp = 3.7; col = dict(white=(1.22, 1.19, 1.10), smooth=(.98, .97, .93), decay=(.80, .74, .66), closed=(1.05, 1.03, .98))[kind]; col = np.array(col) * st.pick(1, .62, 1) * np.array(st.pick((1.06, .98, .84), (1.03, 1., .92), (1, 1, 1))); M_ = 'limewash'; col = col * st.pick(.58, .80, 1); gr = .34 if kind in ('white', 'decay') else .62
    op = np.r_[[(1.75, 0.), (1.75, 3.4)], _arc(1.75, 6.9, 9.25, n)]; op = np.r_[op, [(-1.75, 3.4), (-1.75, 0.)]]; k = len(op)
    pr = np.r_[[(2.72, 0.), (2.72, 3.4)], _arc(2.72, 7.1, 10.0, n)]; pr = np.r_[pr, [(-2.72, 3.4), (-2.72, 0.)]]
    y3 = lambda q, y: np.c_[q[:, 0], np.full(len(q), y), q[:, 1]]
    g = zuv(grid(np.stack([y3(op, 0.), y3(pr, 0.)], 1), 'limewash')); o.append(orientto(g, (0, -1, 0)).tint(col * (1.22, 1.17, 1.07)))                                   # plain cream jambs and arch
    g = grid(np.stack([y3(op, y) for y in np.linspace(0, dp, 4)], 1), 'limewash'); c = g.v[g.f].mean(1); nn = np.cross(g.v[g.f[:, 2]] - g.v[g.f[:, 0]], g.v[g.f[:, 3]] - g.v[g.f[:, 1]]); g = zuv(g if (nn * (A2(0, dp / 2, 4) - c)).sum() > 0 else g.flip()); o.append(g.tint(lambda v: (A2(1.16, 1.10, .98) * col)[None] * (1 - .90 * sstep(-.1, dp * .62, v[:, 1]))[:, None])); o += [orientto(ngon(y3(op, dp), 'limewash'), (0, -1, 0)).tint((.10, .09, .085)), orientto(grid(np.array([[(-1.75, -.7, .02), (-1.75, dp, .02)], [(1.75, -.7, .02), (1.75, dp, .02)]]), 'blackstucco'), (0, 0, 1))]
    for s in (-1, 1): o.append(box(1.06, .16, .16, .03, 'limewash').tint(col * .92).mv(s * 2.235, -.03, 7.15))
    # carved zone above the columns: two bands and the pointed flame rim
    a = np.linspace(0, 1, n * 2 - 3); base_ = _arc(2.72, 7.1, 10.0, n); t = np.abs(np.linspace(-1, 1, 2 * n - 1)); og = lambda w, h0, h1, tip: np.c_[_arc(w, h0, h1, n)[:, 0], _arc(w, h0, h1, n)[:, 1] + tip * np.clip(1 - t * 3.2, 0, 1) ** 1.6]
    B1, B2, B3 = og(3.02, 7.5, 10.42, .25), og(3.62, 7.75, 11.45, .55), og(4.02, 8.0, 12.05, 1.45)
    solid = np.r_[B3, [(-4.02, 7.95), (-2.72, 7.1)], base_[::-1][1:-1], [(2.72, 7.1), (4.02, 7.95)]]; b0 = lambda Q, R_, y0, tnt: band(Q, R_, y0, 1.15, M_, tnt)
    o += [b0(B1, base_, -.10, col * .97), b0(B2, B1, -.02, col * (gr if kind != 'smooth' else .86)), band(B2 + nz(B2 - A2(0, 7)) * .10, B2 - nz(B2 - A2(0, 7)) * .10, -.16, 0, M_, col), b0(B3, B2, .0, col * (gr if kind != 'smooth' else .80))]
    if kind in ('white', 'decay', 'closed') and lod < 2:
        o += [bandfill(st, B2 - nz(B2 - A2(0, 7)) * .10, B1, -.02, M_, 1., col, fine=False), bandfill(st, B3, B2 + nz(B2 - A2(0, 7)) * .08, .0, M_, 1., col, fine=kind == 'white' and not cream)]
    else: o.append(band(B3 + nz(B3 - A2(0, 7)) * .02, B3 - nz(B3 - A2(0, 7)) * .16, -.12, 0, M_, col))
    if lod < 2:                                                                # flames along the rim
        m = (33, 15)[lod]; i = np.linspace(1, len(B3) - 2, m); P = np.stack([np.interp(i, np.arange(len(B3)), B3[:, j]) for j in (0, 1)], 1)
        for q in P: an = math.degrees(math.atan2(q[0], q[1] - 7.6)); L = (.30 if kind != 'smooth' else .13) + .5 * math.exp(-(an / 7) ** 2) * (kind != 'smooth'); o.append(leaf(L, L * .9, .22, M_, .12 * np.sign(an + 1e-3), .8, 5).rot('y', an * .72).mv(q[0], .12, q[1] - .04).tint(col))
        o.append(leaf(1.0, .42, .26, M_, 0, .7).mv(0, .1, B3[n - 1, 1] - .25).tint(col))
    # columns, capitals, volutes, pedestals
    for s in (-1, 1):
        c = join([box(.86, 1.3, 2.3, .05, M_).mv(0, .55, 6.4), box(.5, .2, 1.5, .06, M_).mv(0, -.14, 6.25)] + [box(w, d, h, .03, M_).mv(0, .45, z).tint(t_) for w, d, h, z, t_ in ((1.04, 1.46, .16, 5.42, .8), (.98, 1.4, .12, 5.6, 1.), (1.0, 1.42, .14, 7.05, .8), (1.16, 1.56, .20, 7.30, .55), (1.32, 1.72, .22, 7.58, .42), (1.5, 1.86, .16, 7.84, .6))])
        if lod == 0 and kind != 'smooth':
            for z, h_ in ((5.95, 1), (6.55, -1)): c = c + volute(.27, h_ * s, m=M_, h=.6).mv(0, -.24, z) + leaf(.55, .4, .12, M_, .2 * h_, .8).mv(.1 * h_, -.26, z + .28)
        o.append(c.tint(col).mv(s * 3.28, 0, 0))
        v = volute(.52, s, 1.4, .24, .9, (22, 12, 7)[lod], 5, M_, lod).sc(1, 1.2, 1).mv(s * 4.12, .05, 8.72) + (join([leaf(.75, .5, .3, M_, .25 * s, .8).rot('y', s * b).mv(s * (3.9 + .22 * j), .2, 8.75 + .2 * j) for j, b in enumerate((8, 34, 62))]) if lod < 2 else Part()); o.append(v.tint(col * (.95 if kind == 'white' else .80)) if kind != 'decay' or s > 0 else Part())
        pf = A2((-1.05, 0), (-1.05, .95), (-.80, 1.05), (-.80, 1.9), (-.98, 2.0), (-.98, 2.35), (-.62, 2.5), (-.62, 3.0), (-.42, 3.15), (-.42, 3.7), (-.70, 3.85), (-.70, 4.2), (-.36, 4.32), (-.36, 4.75), (-.12, 4.95), (-.12, 5.32), (1.2, 5.32), (1.2, 0))
        o.append(rough(prism(pf, 1.35, .03, 'blackstucco').rot('z', 90), .02, 1.5, 3).tint(st.pick(1.25, 1, 1)).mv(s * 3.33, -.02, 0))
    # what stands inside
    if kind == 'closed':
        w = np.r_[op]; q = orientto(ngon(y3(op, .55), 'oldbrick'), (0, -1, 0)); o.append(q.tint((.95, .90, .84))); o += [box(1.3, .12, 2.5, .02, 'blackstucco').tint((.35, .33, .3)).mv(.05, .54, 1.25), box(1.6, .22, .16, .02, 'teakdark').mv(.05, .5, 2.58)]
    elif lod < 2:
        o.append(nichestand(st).mv(0, 1.15, .02))
    p = join(o); w = p.v; dt = sstep(.1, .55, vnoise(w, .9, 3, 3) + dict(white=.06, smooth=.14, decay=.34, closed=.10)[kind] + .30 * sstep(6.8, 8.2, w[:, 2])); f = np.isin(np.arange(len(w)), np.unique(np.where(p.f < 0, p.f[:, [2]], p.f)[p.m == mid(M_)])); k = (dt * st.pick(.72, .85, .1) * f)[:, None]; return p.cp(c=p.c * (1 - k) + BLACK * 1.2 * k)
def clstair(st, steps=False, seed=0):
    """one of the four great stairs, going down to -y. Top at y=-20.2, z=12.3"""
    lod = st.lod; o = []; y0, z0, y1, z1 = -20.2, 12.3, -29.4, 1.75; L = lambda y: z0 + (y - y0) * (z1 - z0) / (y1 - y0); n = 42 if lod == 0 else 14; nx = (15, 7, 3)[lod]; X = np.linspace(-3.3, 3.3, nx)
    if steps and lod < 2: ys, zs = [], []; e = (y1 - y0) / n; hz = (z1 - z0) / n; [(ys.extend((y0 + e * i, y0 + e * i, y0 + e * (i + 1))), zs.extend((z0 + hz * i, z0 + hz * (i + 1) - 0, z0 + hz * (i + 1)))) for i in range(n)]; ys, zs = np.r_[-19.4, ys], np.r_[z0, zs]
    else: m = (95, 34, 8)[lod]; ys = np.r_[-19.4, np.linspace(y0, y1, m)]; zs = L(np.minimum(ys, y0)) + .07 * np.abs(((ys - y0) / ((y1 - y0) / 42)) % 1 - .5) * (ys <= y0)
    ys, zs = np.r_[ys, y1 - .03], np.r_[zs, 1.15]                                                                   # front face of the foot, goes down into the terrace
    P = np.stack([np.stack([np.full(len(ys), x), ys, zs], 1) for x in X], 0); g = grid(P, 'blackstucco', np.stack(np.meshgrid(X, np.r_[np.linspace(0, 14, len(ys) - 1), 14.6], indexing='ij'), -1)); g = orientto(g, (0, -.5, 1))
    if steps: V = P; a = np.repeat(V.reshape(-1, 3)[None], 1, 0)
    g = rough(g, .10 if not steps else .03, .7, 5 + seed); w = vnoise(g.v, .8, 6 + seed, 3); o.append(g.tint(lambda v: (np.array(st.pick((.80, .86, .98) if not steps else (1.5, 1.3, 1.1), (.8, .85, .7), (1, 1, 1))) * (1 + .3 * w[:, None]))))
    sec = A2((-.47, -.75), (.47, -.75), (.47, .10), (.36, .25), (.15, .32), (-.15, .32), (-.36, .25), (-.47, .10)); m = (44, 14, 3)[lod]
    for s in (-1, 1):
        yy = np.linspace(-20.0, y1 - .1, m); r = orient(sweep(np.c_[np.full(m, s * 3.73), yy, L(yy) + .72], sec, 'blackstucco')); r = rough(r, .09, .75, 9 + s + seed); w = vnoise(r.v, .7, 12 + seed + s, 3); o.append(r.tint(lambda v: np.array(st.pick((1.36, 1.44, 1.58), (.95, 1., .85), (1, 1, 1))) * (1 + .45 * w[:, None])))
        ny, nz_ = (26, 9, 2)[lod], (13, 5, 2)[lod]; yy = np.linspace(-19.5, y1, ny); tt = np.linspace(0, 1, nz_); P = np.stack([np.stack([np.full(nz_, s * 4.17), np.full(nz_, y), 1.5 + (max(L(min(y, y0)), 1.7) + .25 - 1.5) * tt], 1) for y in yy], 0); g = grid(P, 'oldbrick', P[..., [1, 2]] * [1, 1.]); g = orientto(g, (s, 0, 0)); d = (L(np.minimum(g.v[:, 1], y0)) - g.v[:, 2]); o.append(g.cp(v=g.v + np.c_[.05 * vnoise(g.v, .8, 14, 3), g.v[:, 1] * 0, g.v[:, 1] * 0], c=dirtcol(g.v, .15 + .7 * sstep(1.2, .2, d) + .5 * sstep(3.4, 1.8, g.v[:, 2]), st, 15 + seed, st.pick(.5, 1, .1), black=BRICKBLACK)))
        o += [rough(box(1.04, .75, 1.75, .10, 'blackstucco').tint(1.25), .04, 1.2, 3).mv(s * 3.73, -19.85, 13.0), rough(box(1.06, .55, 1.7, .12, 'blackstucco').tint(1.2), .05, 1.2, 4).mv(s * 3.73, y1 - .15, 1.9)]
        if steps and lod < 2: a = [(s * 1.2, y, L(y) + .95) for y in (-20.3, -29.2)]; o += [tube(np.array(a), .03, 8, 'metal').tint((.62, .42, .30)), tube(np.array(a) - [0, 0, .42], .024, 8, 'metal').tint((.62, .42, .30))] + [cyl(.028, .028, .98, 9, 0, 'metal').tint((.62, .42, .30)).mv(s * 1.2, y, L(y) - .02) for y in np.linspace(-20.5, -29, 9)]
    return join(o)
def cllump(st, seed=0):
    """place where an elephant was: broken brick core standing out of the wall, a row of small slots under it. Back at y = 0, z from the ledge"""
    if st.lod == 2: return Part()
    g = np.random.default_rng(100 + seed); o = []; nc = 19; P = []; D_ = []
    for i in range(nc):
        z = 1.15 + i * .08; hw = (.95 + .25 * math.sin(i * .5 + seed)) * math.sin(math.pi * min(1, (i + 4) / 14) / 2) * (1 - .35 * (i / nc) ** 2); xs = np.arange(-hw, hw, .30) + g.random() * .15
        for x in xs: d = (.34 + .30 * vnoise(np.array([[x * 1.6, z * 1.6, seed]]), 1., 3, 2)[0]) * math.sqrt(max(0, 1 - (x / hw) ** 2)) + g.random() * .10; P.append((x, -d + .10, z)); D_.append(.25 + .5 * g.random() + .25 * (z > 2.2))
    o.append(strew(st, np.array(P), 0, seed, (1, .28, 0), 3, .22, s=(.31, .30, .074), dirt=np.array(D_) * .8)); o += [box(.17, .05, .13, 0, 'oldbrick').tint((.09, .08, .075)).mv(x, -.012, .78 + g.normal() * .02) for x in np.linspace(-.62, .62, 4 + seed % 2)]
    return join(o)
def goldstupa(st):
    """small gilded stupa on a white pedestal, a row of them stands round the great chedi"""
    n = st.n(28, 9); return loft([(.62, 0), (.62, .16), (.50, .26), (.47, .74), (.60, .84), (.60, 1.0), (.42, 1.02)], 'square', .012, m='limewash', r=.008).tint(st.pick(1, (.5, .48, .43), 1)) + loft([(.42, 1.0), (.42, 1.12), (.34, 1.18), (.34, 1.28), (.38, 1.32), (.38, 1.37), (.27, 1.42)], 'redent', .008, .05, 2, 'gilt', r=0) + lathe([(.27, 1.40), (.28, 1.46), (.24, 1.50), (.245, 1.56), (.20, 1.60), (.19, 1.74), (.14, 1.86), (.15, 1.90), (.10, 1.94), (.105, 1.99), (.075, 2.03), (.08, 2.08), (.055, 2.12), (.05, 2.2), (.018, 2.5), (.001, 2.66)], n, 'gilt')
def clfence(st, L, seed=0):
    """low railing of pipes, painted brown and gold, along x from 0 to L"""
    if st.lod == 2: return Part()
    n = max(1, round(L / 2.1)); g = np.random.default_rng(seed); c = st.pick((.78, .50, .24), (.35, .24, .17), 1); return join([cyl(.032, .032, 1.05, 8, 0, 'metal').tint(c).mv(x, 0, 0) for x in np.linspace(0, L, n + 1)] + [tube(np.array([(0, 0, z), (L / 2, 0, z), (L, 0, z)]), .025, 8, 'metal').tint(c) for z in (.45, .98)])
def clpatina(v, st):
    """colour that lies over all the brickwork of Chedi Luang and never comes back: broad upright clouds, old and mended brick, runs of rain of uneven length, patches laid at different times.
    Photos cl_se, cl_se2: south-east shaft dark red and old below a level line at half height, pale mended brick above it; cl_sw: the south-west one even, a little darker at the foot"""
    x, y, z = v.T; az = np.degrees(np.arctan2(x, -y)); pk = st.pick; c = np.ones((len(v), 3)); flat_ = np.stack([x, y, 0 * z], 1); up = lambda f, sd, k=.35, o=3: vnoise(v * [1, 1, k], f, sd, o)
    c *= (1 + pk(.20, .30, .05) * up(.15, 201, .5) + pk(.13, .20, .04) * up(.42, 202, .3))[:, None]; c *= 1 + np.array([.07, .0, -.08]) * up(.23, 203, .6)[:, None]; sh = sstep(17.3, 17.7, z) * sstep(24.80, 24.55, z); rough_ = up(.9, 204, 1., 2)
    se = sstep(4., 13., az) * sstep(100., 82., az); low = np.maximum(sstep(21.34, 21.12, z), .75 * sstep(20.5, 14., az)) * se * sh; c *= 1 - low[:, None] * np.array(pk((.33, .42, .46), (.40, .44, .44), (.1, .1, .1))) * (1 + .25 * rough_[:, None]); c *= 1 + (se * sh * (1 - low))[:, None] * np.array(pk((.17, .25, .36), (.36, .33, .30), (0, 0, 0)))
    sw = sstep(-6., -16., az) * sstep(-100., -84., az) * sh; c *= 1 - (sw * sstep(1.3, -.9, z - 20.4 - 2.2 * vnoise(flat_, .22, 205, 2)))[:, None] * np.array(pk((.17, .23, .26), (.26, .28, .28), (0, 0, 0)))
    for z0, z1, L0, L1, sd in ((24.55, 17.5, .3, 6.0, 206), (11.45, 8.1, .2, 3.0, 209), (5.42, 2.7, .2, 2.0, 212)):      # rain under a ledge: every run has its own length and strength
        n1, n2 = vnoise(flat_, .75, sd, 3), vnoise(flat_, 1.5, sd + 1, 2); L = L0 + (L1 - L0) * np.clip(n1 + .28, 0, 1) ** 1.6; k = sstep(1.0, .25, (z0 - z) / L) * (z > z1) * (z < z0 + .05) * np.clip(.62 + .9 * n2, 0, 1); c *= 1 - k[:, None] * np.array(pk((.60, .58, .54), (.64, .62, .58), (.1, .1, .1)))
    rc_ = np.exp(-((np.minimum(np.abs(x), np.abs(y)) - 5.1) / .95) ** 2) * sstep(-.05, .40, vnoise(flat_, .16, 221, 1) + .25 * vnoise(v * [1, 1, .3], 1.1, 222, 2) + .34) * sh; c *= 1 - rc_[:, None] * np.array(pk((.80, .79, .76), (.80, .79, .76), (0, 0, 0)))      # black water marks in the corners beside the niches
    lich = np.clip(.42 + 1.1 * up(.55, 218, .8) + .45 * up(1.6, 219, 1., 2), 0, 1); zone = np.maximum.reduce([sstep(17.75, 17.3, z) * sstep(12.4, 13.2, z) * .85, sstep(7.0, 7.35, z) * sstep(8.4, 8.1, z), sstep(11.4, 11.7, z) * sstep(12.45, 12.2, z), sstep(26.2, 26.9, z) * sstep(34.6, 34.2, z) * .8, sstep(5.45, 4.6, z) * sstep(2.4, 2.9, z) * .5, sstep(24.62, 24.8, z) * sstep(26.4, 25.9, z) * .45]); c *= 1 - (zone * lich)[:, None] * np.array(pk((.62, .60, .56), (.55, .52, .48), (.1, .1, .1)))      # black lichen on all that juts out
    calm = np.maximum(sstep(8.15, 8.5, z) * sstep(11.45, 11.3, z), sstep(5.5, 5.8, z) * sstep(7.0, 6.8, z)); c *= 1 + calm[:, None] * np.array(pk((.07, .14, .22), (.10, .10, .10), (0, 0, 0)))
    g = np.random.default_rng(217); kinds = np.array(pk(((1.13, .95, .82), (1.17, 1.17, 1.15), (.70, .69, .70), (.95, .80, .72)), ((1.20, .98, .84), (1.42, 1.38, 1.30), (.58, .58, .60), (.98, .78, .68)), ((1.02, 1, 1),) * 4))
    for i in range(4):
        r = v[:, :2] @ rotm('z', 90 * i)[:2, :2]; d = np.abs((az - 90 * i + 180) % 360 - 180) < 45; x_ = r[:, 0]
        for (z0, z1, w), n in (((17.8, 24.4, 12.2), 5), ((8.3, 11.4, 20.), 5), ((3.9, 7.2, 23.), 4), ((.2, 1.9, 26.), 3), ((27.6, 34., 10.), 3)):
            for _ in range(n):
                cx, cz = g.uniform(-w, w), g.uniform(z0, z1); hw, hh = g.uniform(.8, 2.6), g.uniform(.35, .5) * (z1 - z0) * g.uniform(.35, 1.); k = kinds[int(g.choice(4, p=(.30, .30, .24, .16)))]; q = np.maximum(np.abs(x_ - cx) / hw, np.abs(z - cz) / hh) + .30 * rough_; m = d * sstep(1.12, .82, q) * g.uniform(.55, 1.); c *= 1 + m[:, None] * (k - 1)
    return np.clip(c, .3, 1.9)
def clholes(st):
    """the few holes that the beams of the scaffold left: uneven groups, most of them closed long ago"""
    if st.lod: return Part()
    o = []
    for i, d, P in ((0, 12.36, ((9.35, 19.32), (10.62, 19.30), (9.9, 22.86))), (0, 14.9, ((-5.9, 20.44),)), (1, 12.36, ((-10.9, 18.94), (-9.7, 18.97), (-9.1, 21.9), (10.2, 23.1))), (2, 14.9, ((6.4, 19.9),)), (3, 12.36, ((-10.4, 20.30), (-9.1, 20.33), (8.9, 22.4), (10.1, 22.36), (10.8, 19.05))), (3, 14.9, ((6.2, 21.6),))): o += [box(.13, .05, .12, 0, 'oldbrick').tint((.10, .09, .085)).mv(x, -d - .012, z).rot('z', 90 * i) for x, z in P]
    return join(o)
@asset('WatChediLuang_GreatChedi', 'Old City', 'พระธาตุเจดีย์หลวง', nbox=48)
def chediluang(st):
    p = _chediluang(st); a, b = mid('oldbrick'), mid('ruinbrick'); q = p.m == a; i = np.unique(np.where(p.f < 0, p.f[:, [2]], p.f)[q]); m = p.m.copy(); m[q] = b; c = p.c.copy()
    if st.k == 'N': l = c[i].mean(1, keepdims=True); w = sstep(.95, .45, l); c[i] = c[i] * ((1 - w) * A2(1.05, 1.03, .97) + w * A2(1.08, 1.13, 1.08))   # the new brick is paler: keep the black places black
    c[i] = c[i] * clpatina(p.v[i], st)
    return p.cp(m=m, c=c)
def _chediluang(st):
    lod = st.lod; mo = st.pick(.45, 1., .1); N_ = st.pick(True, True, True); g = np.random.default_rng(77); o, R = _clbody(st); o.append(clholes(st))
    # stepped foot, ledge and elephant wall
    foot = [(2.3, 1.5, 1.0), (2.3, 2.66, .62), (1.55, 2.74, 1.0), (1.5, 3.70, .58), (.95, 3.78, 1.0)] + bat(.92, 3.79, .26, 5.42, 3, .55, .95) + [(.0, 5.47, 1.2), (-.08, 5.5, .9), (-.08, 5.62, .45), (-.1, 5.95, .06), (.02, 5.98, .1, 'oldrender'), (.02, 6.06, .2), (-.1, 6.09, .16), (-.1, 6.50, .06), (-.1, 6.52, .08, 'oldbrick'), (-.1, 6.95, .14), (.08, 7.0, .2), (.08, 7.1, .35), (.25, 7.13, .3), (.25, 7.25, .45), (.45, 7.3, .5), (.45, 7.42, .9), (.7, 7.48, 1.1), (.7, 7.58, 1.3), (1.0, 7.64, 1.4), (1.02, 8.0, 1.5), (.9, 8.08, 1.3), (-2.95, 8.10, 1.)]
    o.append(wall(st, SQ(23.), foot, .75, 'oldbrick', st.pick(.07, .12, .02), 51, mo * st.pick(.45, .55, 1), (1.12, 1.16, 1.18), mt=dict(oldrender=(.98, .98, 1.0))).tint(lambda v: (1 - np.array([st.pick((.64, .55, .46), (.5, .42, .36), (.2, .2, .2))]) * np.clip(sstep(5.62, 5.40, v[:, 2]) * (.86 + .55 * vnoise(v * [1, 1, 2], .35, 63, 3)), 0, 1)[:, None]) * (1 + np.array([st.pick((.30, .36, .42), (.1, .1, .1), (.1, .1, .1))]) * (sstep(5.96, 6.02, v[:, 2]) * sstep(6.98, 6.92, v[:, 2]))[:, None]))); o.append(wall(st, SQ(20.), [(.1, 8.0, .9), (.1, 8.5, .3), (.1, 11.4, .12), (.25, 11.46, .25), (.25, 11.60, .45), (.40, 11.64, .4), (.40, 11.8, .8), (.60, 11.85, .9), (.62, 12.10, 1.05), (.5, 12.17, 1.), (-.6, 12.18, 1.)], .75, 'oldbrick', st.pick(.05, .09, .02), 52, mo * .5, (1.0, 1.0, .98)))
    fl = np.linspace(-19.7, 19.7, (21, 9, 3)[lod]); X, Y = np.meshgrid(fl, fl, indexing='ij'); q = orientto(grid(np.stack([X, Y, X * 0 + 12.26], -1), 'oldbrick'), (0, 0, 1)); o.append(q.cp(c=dirtcol(q.v, np.full(len(q.v), .7), st, 53, mo, black=BRICKBLACK)))
    # parapet with lotus openings, both sides of every stair
    off = 2.05 + 1.72 * np.arange(8); pp = pierced(st, 15.85, 1.43, 8, .98, .64, .6, .68, 'oldbrick', .12, 54, off, 3); cp = rough(join([box(1.0, .74, .13, .02, 'oldbrick') .mv(i + .5, .30, 1.47 + .008 * (i % 3)) for i in range(16)]) if lod == 0 else box(15.9, .74, .13, .02, 'oldbrick').mv(7.95, .30, 1.47), .03, .9, 2); cp = cp.cp(c=dirtcol(cp.v, .55 + .5 * vnoise(cp.v, .8, 55, 2), st, 56, mo, black=BRICKBLACK)); pc = (pp.tint((.86, .86, .84)) + cp).mv(4.25, -20.1, 12.17); two = pc + pc.sc(-1, 1, 1)
    for i in range(4): o.append(two.mv(0, 0, -.012 * (i % 2)).rot('z', 90 * i))
    # skirt wall with small openings and the terrace behind it
    n = 17; q = pierced(st, 20.6, 1.86, n, .56, .46, .5, 1.02, 'oldbrick', .35, 57, None, 2); q = q.tint((.56, .54, .52)) + orientto(grid(np.array([[(0, .47, .6), (0, .47, 1.5)], [(20.6, .47, .6), (20.6, .47, 1.5)]]), 'oldbrick'), (0, -1, 0)).tint((.16, .15, .13)); c2 = rough(join([box(1.03, .66, .13, .02, 'oldbrick').mv(i * 1.03 + .515, .25, 1.90 + .006 * (i % 3)) for i in range(20)]) if lod == 0 else box(20.7, .66, .13, .02, 'oldbrick').mv(10.3, .25, 1.9), .03, .9, 5); c2 = c2.cp(c=dirtcol(c2.v, .6 + .5 * vnoise(c2.v, .8, 58, 2), st, 59, mo, black=BRICKBLACK)); sk = (q + c2).mv(6.3, -26.9, 0); two = sk + sk.sc(-1, 1, 1)
    for i in range(4): o.append(two.mv(0, 0, -.012 * (i % 2)).rot('z', 90 * i))
    o.append(wall(st, SQ(26.5), [(0, 1.60, .5), (-1.5, 1.66, .8)], 1.2, 'oldbrick', .10, 60, st.pick(1., 1., .1), (.8, .8, .74)))
    pf = wall(st, A2((6.4, -30.2), (6.4, -26.3), (-6.4, -26.3), (-6.4, -30.2)), [(0, 0, .8), (0, 1.36, .3), (.09, 1.40, .5), (.09, 1.56, .9), (-.1, 1.60, 1.)], .8, 'oldbrick', .05, 61, mo, (.82, .76, .72), cap='blackstucco')
    # stairs, nagas, niches
    nag = crowned(st); stm = crowned(st, ruin=True); kinds = (st.pick('cream', 'cream', 'smooth'), 'closed', 'decay', 'white')
    for i in range(4):                                                         # south, east, north, west
        ang = 90 * i; q = [pf, clstair(st, i == 1, i), clniche(st, kinds[i]).mv(0, -17.25, 12.28)]
        for s in (-1, 1): q.append((stm if i == 2 else nag).sc(s if i != 2 else 1, 1, 1).rot('z', s * -4).mv(s * 4.15, -28.55 + .4 * (i == 2), 1.55) if not (lod == 2 and i == 2 and s > 0) else Part())
        if i != 2 and lod < 2: q.append(orientto(grid(np.stack([np.c_[np.linspace(-3.2, 3.2, 14), -19.75 + .05 * np.sin(np.arange(14) * 1.9) * (z < 13), np.full(14, z)] for z in (12.45, 12.8, 13.08)], 1), 'cloth'), (0, -1, 0)).tint(st.pick((.86, .66, .10), (.34, .29, .14), 1))); q.append(q[-1].flip().mv(0, .012, 0)); q += [tube(np.array([(-3.3, -19.74, z), (0, -19.74, z), (3.3, -19.74, z)]), .03, 8, 'metal').tint((.75, .62, .25)) for z in (12.44, 13.10)]
        o += [p_.rot('z', ang) for p_ in q]
    # elephants: south side west half and its corner, one on the west side; one broken original; the rest are lumps of brick
    E = eleg(st, 3.55, 'luang'); EC = eleg(st, 3.55, 'luang', True); ec_ = lambda v: 2.15 + .55 * np.sin(v[:, 0] * 2.1 + .8) + .22 * vnoise(v, 2.2, 90, 3) - .25 * v[:, 1] * 0; EB = lower(E, ec_); bk_ = sstep(.10, .0, ec_(EB.v) - EB.v[:, 2])[:, None]; EB = EB.cp(c=EB.c * (.80 * (1 - bk_)) + A2(.62, .40, .28) * bk_); gb_ = np.random.default_rng(92); xb, yb = gb_.uniform(-.65, .65, 90), gb_.uniform(-1.15, -.15, 90); EB = EB + (strew(st, np.c_[xb, yb, ec_(np.c_[xb, yb, xb * 0 + 2.2]) + .02], None, 93, (1, .3, 0), 12, .4, (1., .95, .9), dirt=.2) if lod < 2 else Part()); W = [-16., -11.65, -7.35, 7.35, 11.65, 16.]; gone = []
    EV = {(0, -16.): dict(seed=1, sway=.028, turn=-5), (0, -11.65): dict(seed=2, old=True, ear=1, trunk=.33, tusk=1, turn=4), (0, -7.35): dict(seed=3, old=True, sway=-.020, tusk=-1), (3, 11.65): dict(seed=4, old=True, sway=.015, turn=6)}; EB = elvar(EB, 3.55, 5, True); EC = elvar(EC, 3.55, 6, True, sway=-.03, turn=-3)
    for i in range(4):
        for x in W:
            p_ = None
            if (i, x) in EV: p_ = elvar(E, 3.55, **EV[i, x])
            elif i == 0 and x == 7.35: p_ = EB
            else: p_ = cllump(st, 30 + i * 7 + int(x)); gone.append((i, x))
            o.append(p_.mv(x, -20.1, 8.1).rot('z', 90 * i))
        o.append((EC if i == 0 else cllump(st, 50 + i).sc(1.25, 1.6, 1)).rot('z', -45).mv(*((-19.75, -19.75, 8.1) if i == 0 else (-19.9, -19.9, 8.1))).rot('z', 90 * i))
    if lod < 2 and st.k != 'S':                                                # bushes and grass that seeds itself on the ledges of the ruin
        from .a_city import bush as bs_; gp = np.random.default_rng(231); O_ = redent([a + .02 for a in CLA]); Pb = []
        for j in (2, 5, 9, 11, 16, 21, 24, 29, 33, 37): q_ = O_[j % len(O_)] * .955; Pb.append((q_[0], q_[1], float(min(R.F(q_[0], q_[1]), R.T(q_[0], q_[1]))) - .10, gp.uniform(.55, 1.25)))
        for x_, z_ in ((-8.3, 33.2), (-7.4, 36.6), (7.9, 34.0), (2.3, 32.0), (-2.6, 30.9), (5.2, 36.0)): Pb.append((x_, float(R.yc(np.array([x_]), np.array([z_]))[0]) + .10, z_ - .15, gp.uniform(.45, 1.0)))
        for x_ in (-5.2, 4.6): Pb.append((x_, float(R.yc(np.array([x_]), np.array([42.]))[0]) + .7, float(R.rim(np.array([x_]))[0]) - .25, gp.uniform(.5, .9)))
        for j, (x_, y_, z_, k_) in enumerate(Pb): o.append(bs_(st, 1.15 * k_, 1.0 * k_, .85 * k_, 300 + j, ((0, 0, 1), (1, 1, 0), (0, 2, 0))[j % 3], .34, 1.5, False).rot('z', 70 * j).mv(x_, y_, z_))
        Pw = np.array([(a_ + gp.normal(0, .35), b_ + gp.normal(0, .35), c_ + .06) for a_, b_, c_, _ in Pb for _i in range(2)]); o.append(weeds(st, Pw, .5, 232, .5))
    # railing and small golden stupas on the pavement
    f = clfence(st, 19.5, 1); gs = goldstupa(st)
    for i in range(4):
        for s in (-1, 1):
            if st.k == 'H' and (i + (s > 0)) % 3 == 1: continue
            o.append((f if s > 0 else f.sc(-1, 1, 1)).mv(s * 9., -28.7, 0).rot('z', 90 * i))
        if lod < 2 or i in (0, 3): o += [gs.mv(x, -29.9, 0).rot('z', 90 * i) for x in (-24.6, -18.2, -11.4, 11.4, 18.2, 24.6)]
    # plants in the joints
    P = []
    for i in range(4):
        r = rotm('z', 90 * i); a = g.uniform(5, 25, 34) * g.choice([-1, 1], 34); P.append(np.c_[a, -np.where(g.random(34) < .5, 24.9, 24.4), np.where(np.abs(a) < 0, 0, 2.72)] @ r.T); a = g.uniform(5, 23.5, 30) * g.choice([-1, 1], 30); P.append(np.c_[a, -g.uniform(23.0, 23.9, 30), np.full(30, 8.1)] @ r.T); a = g.uniform(4.6, 15, 16) * g.choice([-1, 1], 16); P.append(np.c_[a, -g.uniform(17.8, 19., 16), np.full(16, 12.27)] @ r.T)
        a = g.uniform(5, 24, 30) * g.choice([-1, 1], 30); P.append(np.c_[a, np.full(30, -24.42), np.full(30, 3.78)] @ r.T)
    P = np.concatenate(P); P = P[vnoise(P, .16, 71, 2) > st.pick(-.08, -.10, .4)]; o.append(weeds(st, P, st.pick(.46, .62, .3), 72, .22)); a = g.uniform(5.5, 24, 150) * g.choice([-1, 1], 150); q = np.c_[a, np.full(150, -23.95), np.full(150, 5.47)] @ rotm('z', 0).T; o += [weeds(st, (q @ rotm('z', 90 * i).T)[i * 20:i * 20 + st.pick(38, 46, 10)], st.pick(.34, .5, .3), 76 + i, .12) for i in range(4)] + [weeds(st, np.c_[g.normal(s * 4.9, .28, 9), g.normal(y_, .35, 9), np.full(9, z_)] @ rotm('z', 90 * i).T, st.pick(.95, 1.2, .4), 90 + i, .5) for i in range(4) for s, y_, z_ in ((-1, -24.4, 5.5), (1, -23.6, 8.1), (-1, -26.0, 1.6)) if (i + s) % 3]
    x, y = g.uniform(-14, 14, 900), g.uniform(-13, 15, 900); d = _dred(x, y, CLA); f_, t_ = R.F(x, y), R.T(x, y); k = (d < -.2) & (_doct(x, y, 9.) > .4) & ((y < R.yc(x, np.minimum(f_, 35)) - .3) | (np.abs(x) > 10) | (f_ > t_)); k &= vnoise(np.c_[x, y, x * 0], .22, 73, 2) > st.pick(.12, -.25, .5); o.append(weeds(st, np.c_[x, y, np.minimum(f_, t_) - .02][k][:st.pick(84, 150, 20)], st.pick(.55, .8, .3), 74, .5))
    O = redent([a - .55 for a in CLA]); E = np.roll(O, -1, 0) - O; j = g.integers(0, len(O), 260); w = g.beta(.35, .35, 260); Q = O[j] + E[j] * w[:, None]; z = 28.62 + 0 * w; k = (Q[:, 1] > 4.5) | (np.abs(Q[:, 0]) > 11) & (Q[:, 1] > 1); k &= (vnoise(np.c_[Q, w * 0], .22, 78, 2) > st.pick(-.22, -.35, .5)) & (R.F(Q[:, 0], Q[:, 1]) > 30); o.append(weeds(st, np.c_[Q, z][k][:st.pick(56, 62, 6)], st.pick(1.0, 1.0, .3), 79, 1.).tint(st.pick((.50, .54, .42), 1, 1)))
    x, y = g.uniform(-6, 6, 60), g.uniform(3, 7.5, 60); k = _doct(x, y, 9.) < -1.2; o.append(weeds(st, np.c_[x, y, R.top(x, y)][k][:st.pick(22, 40, 4)], st.pick(.85, 1.0, .3), 75, .7).tint(st.pick((.66, .70, .58), 1, 1)))
    return cared(st, join(o + [under(SQ(26.6))]), 'table', 1.35, 0., -30.75, 0.)
# >>> cmc2
# ------------------------------------------------------------------ 2. Chiang Man, Chedi Chang Lom
# Photos: Chedi Chang Lom Wat Chiang Man, Chedi Chang Lom at Wat Chiang Man, Stupa at Wat Chiang Man (stair side), 002 View of Chedi (upper part),
# 003 Elephants, Naga stairs of Chedi Chang Lom. Measured with three fitted cameras (60 points, mean error 3 px); front -Y = stair side:
#  plinth 13.6 m wide, 0.95 m upright and then a slope to 1.5 m; fifteen elephants of 3.1 m, five on a side with the corners, two beside the stair
#  black stucco base 9.2 m wide to 4.5 m, mouldings and two ledges to 6.9; body 7.9 m wide, stepped corners at (2.8,4.0) and (3.5,3.5), to 9.5 m
#  three niches on each side, the middle one deeper and with a crest that overlaps the gold; black mossy columns, pale walls with black runs
#  gold starts wide right on the body: eave at 10.6 as wide as the body plus .25, slopes and cornices at 12.1 and 13.4, then eight-sided rings
#  at 14.6, 15.3, 16.0, 16.7 (each .27 m smaller), petals, round bell 17.3-18.7, square neck, pierced ring with small bells, cone, needle, tip 24.7
#  stair 2.5 m wide between scaly naga bodies that run down the slope, loop on the pavement and lift a horned head, cloth round the neck
# Colour: stucco #8f887c where rain does not reach, black #2b2724 on everything that faces up, gold plates #d9a53c with visible seams
CMA = (2.79, 3.54, 3.96)
def cmniche(st, w, h, big=False, seed=0):
    """niche of Chiang Man: arch between dark moulded columns, pointed crest with flames; stands on z = 0, back wall at y = 0, comes forward to -y"""
    lod = st.lod; n = (13, 7, 4)[lod]; o = []; dp = .52 if big else .34; pale = np.array(st.pick((1.10, 1.05, .95), (1.4, 1.4, 1.2), (1, 1, 1))); dk = np.array(st.pick((.105, .098, .088), (.09, .09, .075), (1, 1, 1))); op = np.r_[[(w, 0.)], _arc(w, h * .70, h, n), [(-w, 0.)]]; y3 = lambda q, y: np.c_[q[:, 0], np.full(len(q), y), q[:, 1]]; cw = .27 if big else .22; W = w + cw
    out = np.r_[[(w + .07, 0.)], _arc(w + .07, h * .71, h + .10, n), [(-w - .07, 0.)]]; o.append(orientto(grid(np.stack([y3(op, -dp + .05), y3(out, -dp + .05)], 1), 'rainlime'), (0, -1, 0)).tint(pale))
    g = grid(np.stack([y3(op, -dp + .05), y3(op, .02)], 1), 'rainlime'); c = g.v[g.f].mean(1); nn = np.cross(g.v[g.f[:, 2]] - g.v[g.f[:, 0]], g.v[g.f[:, 3]] - g.v[g.f[:, 1]]); g = g if (nn * (A2(0, -dp / 2, h * .4) - c)).sum() > 0 else g.flip(); o.append(g.tint(pale * .72)); o.append(orientto(ngon(y3(op, -.03), 'rainlime'), (0, -1, 0)).tint(np.array([.10, .092, .085]) if big else pale * .55))
    tip = .95 if big else .62; t = np.abs(np.linspace(-1, 1, 2 * n - 1)); A = _arc(W + .02, h * .74, h + .24, n); A[:, 1] += tip * np.clip(1 - t * 2.4, 0, 1) ** 1.5; I = _arc(w + .07, h * .71, h + .10, n); o.append(band(A, I, -dp, .05, 'rainlime', pale * (.92 if big else 1.)))
    if lod < 2:
        m = (15, 9)[lod]; i = np.linspace(0, len(A) - 1, m); Pp = np.stack([np.interp(i, np.arange(len(A)), A[:, j]) for j in (0, 1)], 1)
        for j, q in enumerate(Pp): an = math.degrees(math.atan2(q[0], q[1] - h * .6)); o.append(leaf(.15 + .10 * big + (.22 if j == m // 2 else 0), .17 + .06 * big, .12, 'stone', .1 * np.sign(an + 1e-3), .85, 5).rot('y', an * .7).mv(q[0] * 1.01, -dp + .10, q[1] - .03).tint(dk * 1.35))
        if lod == 0: B_ = A * .55 + I * .45; o.append(bandfill(st, A * .93 + I * .07, I * .9 + A * .1, -dp - .005, 'stone', .9, pale * .8, fine=False))
    for s in (-1, 1):
        bv = .02 if lod < 2 else 0; c = join([box(cw, dp * .85, h * .60, bv, 'rainlime').mv(0, -dp * .45, h * .36).tint(pale * .9)] + [box(cw + a, dp * .92 + a, b, bv * .75, 'stone').mv(0, -dp * .47, z).tint(dk * q) for a, b, z, q in ((.16, .12, .06, 1.), (.10, .10, .17, 1.), (.16, .07, .26, .9), (.05, .06, h * .22, 1.6), (.05, .05, h * .46, 1.5), (.07, .06, h * .60, 1.1), (.13, .07, h * .655, .9), (.20, .08, h * .705, .8), (.26, .07, h * .75, .9))[::(1 if lod < 2 else 3)]]); o.append(c.mv(s * (w + .07 + cw / 2), 0, 0))
    p = zuv(rough(join(o), .012, 2.5, 7 + seed)); w = p.v; k = sstep(.0, .42, vnoise(w * [1, 1, .14], 4.2, 60 + seed, 3) + .30 * vnoise(w, 1.6, 61 + seed, 2) + .10 * (w[:, 2] > h * .8)) * st.pick(.85, .92, .1); return p.cp(c=p.c * (1 - k[:, None]) + np.array(st.pick((.16, .15, .14), (.4, .4, .36), (1, 1, 1))) * k[:, None])
def cmnaga(st, s=1):
    """banister: scaly body down the slope, loop on the pavement, raised neck and a head with one long horn. s side"""
    lod = st.lod; x = s * 1.42; P = catmull(np.array([(x, -4.55, 4.62), (x, -5.4, 4.02), (x, -6.8, 2.98), (x, -8.2, 1.95), (x, -9.35, 1.08), (x + s * .05, -10.05, .52), (x + s * .28, -10.55, .33), (x + s * .75, -10.75, .32), (x + s * 1.12, -10.60, .42), (x + s * 1.22, -10.45, .78), (x + s * 1.24, -10.52, 1.20), (x + s * 1.26, -10.66, 1.50)]), 10); L = np.linalg.norm(np.diff(P, axis=0), axis=1).sum(); n = (190, 64, 22)[lod]; P = resample(P, n); k = (18, 10, 5)[lod]; u = np.linspace(0, 1, n); r = np.interp(u, [0, .04, .55, .80, .93, 1], [.10, .20, .25, .29, .24, .20]); T = nz(np.gradient(P, axis=0)); U_ = np.zeros_like(T); U_[:, 2] = 1; U_[u > .9] = [0, .8, .5]; X = nz(np.cross(T, U_)); X = nz(np.stack([np.convolve(np.pad(X[:, j], 4, 'edge'), np.ones(9) / 9, 'valid') for j in range(3)], 1)); Y = np.cross(X, T); a = 2 * np.pi * np.arange(k) / k; b = K.scales(n, k, L, .25, .17) * .11 if lod < 2 else np.zeros((n, k)); R = r[:, None] * (1 + b); Q = P[:, None] + X[:, None] * (np.cos(a)[None] * R)[..., None] + Y[:, None] * (np.sin(a)[None] * R)[..., None]; Ls = u * L; uv = np.stack(np.meshgrid(Ls, np.arange(k + 1) / k * 1.6, indexing='ij'), -1); g = orient(grid(Q, 'limescale', uv, wv=True)); col = np.array(st.pick((.165, .160, .152), (.14, .14, .11), (1, 1, 1))); o = [g.cp(c=np.clip(col * st.pick(.95, 3., 1.) * (.55 + 5.0 * b[..., None]) * (1 - .55 * sstep(-.1, .4, vnoise(Q.reshape(-1, 3), 1.1, 62, 3)).reshape(n, k, 1)), .04, 1.2).reshape(-1, 3)), ngon(Q[0], 'stone').tint(col * .7) + ngon(Q[0], 'stone', True).tint(col * .7)]
    if lod < 2:
        m = (54, 22)[lod]; i = np.linspace(6 if lod == 0 else 2, n - 8 if lod == 0 else n - 3, m).astype(int); lf = leaf(.17, .19, .07, 'stone', .1, .9, 5); o.append(arr(lf, np.stack([np.stack([T[j], -X[j], Y[j]], 1) if np.linalg.det(np.stack([T[j], -X[j], Y[j]], 1)) > 0 else np.stack([T[j], X[j], Y[j]], 1) for j in i]), P[i] + Y[i] * (r[i] * .92)[:, None], None, np.tile(col * .85, (m, 1))))
    # head
    F = [(D.chain([(0, .10, -.30), (0, .06, -.02), (0, -.12, .10)], [.19, .18, .16]), .06), (D.chain([(0, -.10, .12), (0, -.36, .13), (0, -.58, .20)], [.155, .125, .075], ((0, 0, 1), 1.25)), .06), (D.chain([(0, -.02, -.06), (0, -.28, -.10), (0, -.50, -.07)], [.13, .095, .055], ((0, 0, 1), 1.35)), .04), (D.chain([(0, -.10, .22), (0, -.02, .48), (0, -.02, .78), (0, -.14, 1.04), (0, -.34, 1.14)], [.10, .115, .105, .075, .035]), .05)]; X2 = [(D.chain([(.06, -.32, .22), (.12, -.18, .27), (.15, -.02, .30)], [.03, .045, .02]), .02), (D.ell((.115, -.20, .19), (.05, .065, .05)), .015), (D.chain([(.10, .06, .12), (.17, .14, .28), (.17, .20, .44)], [.055, .05, .01]), .03), (D.chain([(.12, .04, -.02), (.21, .14, .04), (.24, .22, .14)], [.05, .045, .01]), .03)]; f, h, cut = D.U(F, .05), D.U(X2, .02), D.chain([(0, -.16, .0), (0, -.40, .02), (0, -.66, .07)], [.04, .065, .075], ((1, 0, 0), .7))
    def gg(p): q = np.stack([np.abs(p[:, 0]), p[:, 1], p[:, 2]], 1); d = D.smin(f(p), h(q), .02); return -D.smin(-d, cut(p), .015)
    hd = D.mesh(gg, (-.32, -.72, -.5), (.32, .34, 1.22), (.024, .045, .08)[lod], 'stone', .3).tint(col * 1.05); hd = hd + (join([lathe([(.040, 0), (.034, .016), (.001, .030)], 10, 'mosaic', cap=False).tint((.12, .75, .30)).rot('x', 90).rot('z', q * 62).mv(q * .150, -.215, .195) for q in (-1, 1)]) if lod < 2 else Part()); o.append(hd.sc(1.12).rot('z', s * 8).mv(P[-1] + [0, -.02, .28]))
    if st.k == 'N' and lod < 2:                                                # cloth tied round the neck by visitors, with a bow
        c0 = P[int(n * .955)]
        for j, (cl, dz) in enumerate((((.98, .20, .55), .10), ((.06, .62, .42), -.02), ((.25, .62, .75), -.12))): a = np.linspace(0, 2 * np.pi, 25)[:-1]; q = np.stack([c0[0] + np.cos(a) * (.275 + .012 * np.sin(a * 5 + j)), c0[1] + np.sin(a) * (.285 + .012 * np.cos(a * 4 + j)), c0[2] + dz + .04 * np.sin(a)], 1); o.append(orient(sweep(q, rect(.02, .13, .004), 'cloth', closed=True)).tint(cl)); tl = np.array([(c0[0] + (j - 1) * .07, c0[1] - .30, c0[2] + dz), (c0[0] + (j - 1) * .13, c0[1] - .40, c0[2] + dz - .22), (c0[0] + (j - 1) * .17, c0[1] - .37, max(.05, c0[2] + dz - .62))]); o.append(orient(sweep(catmull(tl, 5), rect(.17, .014, .003), 'cloth', up=(0, -1, .3))).tint(cl))
        o += [orient(sweep(np.array([(c0[0] + q * x_, c0[1] - .31 - .05 * math.sin(x_ * 14), c0[2] + .10 + y_) for x_, y_ in ((.01, 0), (.10, .09), (.19, .06), (.16, -.04), (.02, -.01))]), rect(.08, .012, .003), 'cloth', up=(0, -1, 0))).tint((.98, .20, .55)) for q in (-1, 1)]
    return join(o)
def cmjar(st):
    """white glazed basin with lotus leaves beside the stair"""
    o = [lathe([(.26, .02), (.42, .14), (.62, .36), (.66, .46), (.50, .62), (.46, .74), (.52, .86), (.68, .92), (.68, .95), (.62, .95), (.44, .82)], st.n(36, 9), 'limewash', cap=False).tint(st.pick((.24, .225, .20), (.2, .2, .17), 1)), orientto(ngon(np.c_[circ(.62, st.n(36, 9)), np.full(st.n(36, 9), .88)], 'steel'), (0, 0, 1)).tint((.10, .14, .10))]; g = np.random.default_rng(5)
    for i in range(st.n(17, 5)): a, q = i * 2.4, .52 * math.sqrt((i + .4) / 17); r = g.uniform(.09, .15); m = 12; t = np.linspace(.25, 2 * np.pi - .25, m); L = np.c_[np.cos(t) * r, np.sin(t) * r, .012 * np.sin(t * 3)]; p = Part(np.r_[[(0, 0, -.004)], L], np.array([(0, k + 1, k + 2, -1) for k in range(m - 1)]), None, mid('cloth')); p = boxuv(orientto(p, (0, 0, 1))); o.append((p + p.flip().mv(0, 0, -.004)).rot('x', g.normal() * 9).rot('z', math.degrees(a)).tint(st.pick((.30, .55, .20), (.32, .26, .14), 1)).mv(math.cos(a) * q, math.sin(a) * q, .90 + .02 * g.random()))
    return join(o)
def cmshrine(st):
    """small white shrine at the corner of the pavement"""
    return loft([(.52, 0), (.52, .12), (.40, .18), (.38, .52), (.46, .60), (.46, .66), (.30, .70)], 'square', .01, m='limewash', r=0) + join([box(.10, .10, .36, .01, 'limewash').mv(x, y, .88) for x in (-.21, .21) for y in (-.21, .21)] + [box(.30, .30, .34, 0, 'limewash').tint((.12, .11, .10)).mv(0, 0, .87)]) + loft([(.36, 1.05), (.38, 1.10), (.28, 1.16), (.28, 1.24), (.31, 1.27), (.20, 1.33), (.20, 1.40), (.23, 1.43), (.12, 1.50), (.06, 1.62), (.005, 1.82)], 'square', .008, m='limewash', r=0) + (join([leaf(.16, .12, .05, 'limewash', 0, .8, 5).rot('z', a).mv(.31 * math.cos(math.radians(a - 90)) * 1.1, .31 * math.sin(math.radians(a - 90)) * 1.1, 1.08) for a in (45, 135, 225, 315)]) if st.lod < 2 else Part())
def plinth(st, wear, mo, seg):
    p = wall(st, SQ(6.79), [(0, .05, .1), (0, .35, .1), (0, .92, .1), (-.03, .96, .1), (-.46, 1.47, .1), (-.55, 1.50, .1), (-2.3, 1.52, .1)], seg * .8, 'rainskin', wear * 1.5, 81, mo * .7, 1., rz=.20, tone=.25); v = p.v; k = .86 + .10 * vnoise(v, 1.1, 90, 2) - .95 * sstep(.38, .75, vnoise(v * [1, 1, 1.6], .75, 92, 3) + .30 * vnoise(v, 3.5, 93, 2)) * sstep(.75, 1.0, v[:, 2]) - .55 * sstep(.45, .8, vnoise(v * [1, 1, .6], .9, 94, 3)) * (v[:, 2] < .9); return twotone(p, k, st.pick((1.0, .97, .90), (1.4, 1.4, 1.2), (1, 1, 1)), st.pick((1.0, 1.08, 1.22), (1., 1., 1.), (1, 1, 1)), ms='sootrender')
@asset('WatChiangMan_ChediChangLom', 'Old City', 'เจดีย์ช้างล้อม วัดเชียงมั่น')
def changlom(st):
    lod = st.lod; o = []; g = np.random.default_rng(91); mo = st.pick(.12, .80, .1); lime = np.array(st.pick((1.12, 1.07, .97), (1.5, 1.5, 1.3), (1, 1, 1))); dz = lambda pr, a: [(q[0], q[1], q[2] + a) for q in pr]; wear = st.pick(.018, .035, .01); seg = .34
    # pavement, plinth
    o.append(wall(st, SQ(8.1), [(0, 0, .3), (0, .07, .4), (-.03, .085, .4), (-1.45, .09, .5)], .9, 'concrete', .01, 80, mo * .6, (.80, .78, .74))); o.append(plinth(st, wear, mo, seg))
    L_, S_ = 'rainlime', 'rainskin'; low = [(.80, 1.42, .2, S_), (.80, 1.95, .2, L_), (.66, 2.0, .10, 'fallenlime'), (.66, 2.7, .10, 'fallenlime'), (.66, 3.3, .22, 'fallenlime'), (.66, 4.0, .55, S_), (.80, 4.08, .2, S_), (.80, 4.24, .25, S_), (.68, 4.3, .25, S_), (.58, 4.55, .2, S_), (.66, 4.6, .34, L_), (.66, 4.86, .60, S_), (.42, 4.94, .1, S_), (.42, 5.15, .10, S_), (.20, 5.24, .2, S_), (.20, 5.44, .1, S_), (.42, 5.52, .2, S_), (.46, 5.74, .2, S_), (.38, 5.85, .2, S_), (.26, 5.92, .40, L_), (.26, 6.14, .6, S_), (.34, 6.2, .2, S_), (.34, 6.3, .2, S_), (.13, 6.4, .36, L_), (.13, 6.58, .6, S_), (.22, 6.64, .2, S_), (.22, 6.74, .2, S_), (.04, 6.84, .2, S_), (0, 6.95, .62, L_), (0, 7.4, .40), (0, 9.0, .30), (0, 9.55, .62)]
    o.append(wall(st, strips(CMA, .34, .05), low, seg, S_, wear, 82, mo * .6, 1., rz=.30, tone=.20, mt={'fallenlime': st.pick((.86, .90, .95), (.95, .95, .9), (1, 1, 1)), L_: lime * A2(.82, .86, .95), S_: np.array(st.pick((1.42, 1.48, 1.62), (1.6, 1.6, 1.5), (1, 1, 1)))}))
    # gold: plates over brick, wide right on top of the body
    gold = [(-.05, 9.46, 0), (-.05, 9.62, 0), (.0, 9.67, 0), (.0, 9.76, 0), (-.13, 9.82, 0), (-.13, 9.99, 0), (-.04, 10.03, 0), (-.04, 10.12, 0), (.09, 10.18, 0), (.09, 10.28, 0), (.21, 10.34, 0), (.27, 10.46, 0), (.27, 10.62, 0), (.21, 10.68, 0), (.04, 10.82, 0), (-.22, 11.12, 0), (-.44, 11.45, 0), (-.60, 11.62, 0), (-.62, 11.74, 0), (-.52, 11.78, 0), (-.52, 11.87, 0), (-.38, 11.93, 0), (-.32, 12.02, 0), (-.32, 12.14, 0), (-.38, 12.2, 0), (-.55, 12.36, 0), (-.82, 12.66, 0), (-1.03, 12.92, 0), (-1.06, 13.04, 0), (-.98, 13.08, 0), (-.98, 13.16, 0), (-.86, 13.22, 0), (-.80, 13.3, 0), (-.80, 13.43, 0), (-.87, 13.5, 0), (-1.2, 13.72, 0), (-1.55, 13.98, 0)]
    gc = np.array(st.pick((.78, .84, 1.75), (.52, .50, .48), (1, 1, 1)))
    def soot(pr): return [(a, z, float(np.clip(max([q[0] - a for q in pr if z - .02 < q[1] < z + .62] + [0]) * 1.9, 0, .56)) + .10) for a, z, _ in pr]   # each step is dark under the next one
    gw = lambda pl, pr, sd, sg: facet(wall(st, pl, soot(pr), sg, 'goldsheet', st.pick(.012, .03, 0), sd, 0, gc, rz=.4, tone=.16, f=1.2), lambda n: np.interp(n, [-1, -.3, 0, .3, 1], [.30, .38, .60, 1.05, 1.1])); o.append(gw(redent(CMA), gold, 83, .62))
    ring = [(-.10, 13.75, 0)]
    for i, (r, z) in enumerate(((0, 14.05), (-.27, 14.76), (-.53, 15.46), (-.78, 16.14))): ring += [(r - .17, z, 0), (r - .17, z + .16, 0), (r - .07, z + .20, 0), (r - .07, z + .28, 0), (r, z + .33, 0), (r, z + .52, 0), (r - .05, z + .56, 0)]
    ring += [(-1.0, 16.78, 0), (-1.0, 16.95, 0), (-.96, 17.0, 0), (-.96, 17.12, 0), (-1.2, 17.16, 0)]; o.append(gw(poly(8, 2.36, math.pi / 8), ring, 84, .7)); ns = st.n(48, 10); gl = lambda pr, m='goldskin', n=None: lathe(pr, n or ns, m, cap=False).tint(gc)
    o.append(gl([(1.24, 17.1), (1.40, 17.16), (1.43, 17.26), (1.38, 17.36), (1.33, 17.40), (1.29, 17.62), (1.20, 17.95), (1.05, 18.30), (.90, 18.55), (.78, 18.70), (.60, 18.74)], 'goldsheet'))
    if lod < 2:                                                                # petals round the foot and a star on the shoulder of the bell
        m = 20; a = np.arange(m) * 360 / m; o.append(join([leaf(.34, .36, .05, 'goldskin', 0, .85, 5).rot('x', 10).mv(0, -1.40, 17.36).rot('z', q).tint(gc) for q in a])); o.append(join([leaf(.52, .62, .05, 'goldskin', 0, .8, 7).sc(1, 1, -1).rot('x', 38).mv(0, -.98, 18.62).rot('z', q + 22.5).tint(gc) for q in np.arange(8) * 45])); o.append(gl([(1.42, 17.12), (1.47, 17.16), (1.42, 17.2)]))
    o.append(loft([(.60, 18.68), (.70, 18.78), (.70, 18.88), (.57, 18.93), (.57, 19.14), (.66, 19.20), (.74, 19.28), (.74, 19.40), (.62, 19.46)], 'redent', .01, .13, 2, 'goldskin', r=0).tint(gc)); o.append(gl([(.55, 19.42), (.69, 19.47), (.72, 19.55), (.70, 19.62), (.73, 19.66), (.70, 19.90), (.62, 19.94), (.44, 19.96), (.44, 20.06)]))
    if lod == 0: o.append(join([leaf(.17, .14, .03, 'goldskin', 0, .8, 5).mv(0, -.725, 19.66).rot('z', q).tint(gc) for q in np.arange(26) * 360 / 26]))
    if lod < 2:
        for i in range(8): a = i * 45 + 10; q = join([tube(np.array([(0, -.6, 19.52), (0, -1.02, 19.46)]), .012, 6, 'steel'), lathe([(.050, 0), (.045, .05), (.030, .09), (.004, .11)], 9, 'bronze', cap=False).mv(0, -1.02, 19.30), leaf(.10, .08, .006, 'bronze', 0, .8, 5).mv(0, -1.02, 19.17)]); o.append(q.rot('z', a))
    pr = []; nr = 13 if lod == 0 else 6
    for i in range(nr): t = i / nr; r = .43 - .17 * t; z = 20.02 + 1.86 * t; h_ = 1.86 / nr; pr += [(r - .035, z), (r, z + h_ * .25), (r, z + h_ * .65), (r - .035, z + h_ * .95)]
    o.append(gl(pr + [(.22, 21.9), (.265, 21.97), (.22, 22.05), (.20, 22.2), (.13, 23.1), (.055, 23.9), (.05, 24.02), (.085, 24.07), (.085, 24.14), (.04, 24.2), (.018, 24.5), (.002, 24.72)], 'goldskin', st.n(24, 9)))
    # little flames on the corners of the cornices, gabled corner pieces
    fl = lambda h_: horn(np.array([(0, 0, 0), (0, -.10, .10), (0, -.13, .22), (0, -.03, .34), (0, -.10, .46)]) * h_, np.array([.07, .085, .07, .045, .006]) * h_, 'goldskin', .5, 8).tint(gc)
    if lod < 2:
        for i in range(4):
            for x, y, z, h_ in ((2.95, -4.15, 10.62, .85), (-2.95, -4.15, 10.62, .85), (2.55, -3.62, 12.13, .8), (-2.55, -3.62, 12.13, .8)): o.append(fl(h_).rot('z', 45 * np.sign(x)).mv(x, y, z).rot('z', 90 * i))
            o.append(fl(1.0).rot('z', 45).mv(3.72, -3.72, 10.62).rot('z', 90 * i)); q = loft([(.40, 0), (.40, .10), (.33, .16), (.02, .92)], 'square', .01, m='goldsheet', r=0).tint(gc).mv(2.62, -2.62, 13.42); o.append(q.rot('z', 90 * i))
    # niches
    big, sm = cmniche(st, .43, 2.55, True), cmniche(st, .29, 2.02)
    for i in range(4): o += [q.rot('z', 90 * i) for q in (big.mv(0, -3.95, 6.72), sm.mv(-1.80, -3.95, 6.80), sm.mv(1.80, -3.95, 6.80))]
    # elephants: five on a side counting the corners, on the stair side only one between corner and stair
    E = eleg(st, 3.1); EC = eleg(st, 3.1, corner=True); [o.append(E.uvm(1, None, (x * .4 + i, i * .7)).mv(x, -4.72, 1.50).rot('z', 90 * i)) for i in range(4) for x in ((-3.0, 3.0) if i == 0 else (-2.45, 0, 2.45))]; o += [EC.rot('z', -45).mv(-4.55, -4.55, 1.50).rot('z', 90 * i) for i in range(4)]
    # stair with naga banisters
    n = 17; h_, d_ = 4.55 / n, (9.55 - 4.75) / n; stp = [box(2.36, d_ + .03, h_ * (i + 1) + .0, .02, 'limewash').mv(0, -9.55 + d_ * (i + .5), h_ * (i + 1) / 2) for i in range(n)] if lod < 2 else [prism(A2((-9.5, 0), (-4.7, 0), (-4.7, 4.5)), 2.36, 0, 'limewash').rot('z', 90)]; q = rough(join(stp), .02, 1.4, 4); up = normals(q)[:, 2] > .6; w = vnoise(q.v, 1.3, 86, 3); o.append(q.cp(c=np.where(up[:, None], np.array([.24, .23, .205]), np.array([.13, .125, .115])) * (1 + .35 * w[:, None]) * np.array(st.pick((1, 1, 1), (.75, .85, .65), (2, 2, 2)))))
    for s in (-1, 1): yy = np.linspace(-4.6, -9.95, (24, 9, 2)[lod]); zt = np.interp(yy, [-9.95, -9.35, -4.6], [.30, .86, 4.42]); fl_ = [np.stack([np.stack([np.full(6, s * x), np.full(6, y), z * np.linspace(0, 1, 6)], 1) for y, z in zip(yy, zt)], 0) for x in (1.66, 1.18)]; o += [orientto(grid(fl_[0], 'rainlime', fl_[0][..., 1:]), (s, 0, 0)), orientto(grid(fl_[1], 'rainlime', fl_[1][..., 1:]), (-s, 0, 0)), orientto(grid(np.stack([np.c_[np.full(len(yy), s * x), yy, zt] for x in (1.18, 1.66)], 1), 'rainlime'), (0, -.5, 1)), orientto(grid(np.array([[(s * x, -9.95, z) for z in (0, .30)] for x in (1.18, 1.66)]), 'rainlime'), (0, -1, 0))]
    for q in o[-8:]: q.c = dirtcol(q.v, .35 + .5 * sstep(1.4, 0, q.v[:, 2]), st, 87, mo, .22) * lime * .85
    o += [cmnaga(st, s) for s in (-1, 1)] + [cmjar(st).mv(s * 3.7, -10.2, .0) for s in (-1, 1)] + [cmshrine(st).mv(x, y, 0) for x, y in ((-8.9, -8.9), (8.9, -8.9), (-8.9, 8.9), (8.9, 8.9))]
    P = np.concatenate([np.c_[g.uniform(-6.2, 6.2, 60), g.uniform(-6.2, -5.7, 60), np.full(60, 1.5)] @ rotm('z', 90 * i).T for i in range(4)] + [np.c_[g.uniform(-4.2, 4.2, 26), g.uniform(-4.4, -4.25, 26), np.full(26, 5.82)] @ rotm('z', 90 * i).T for i in range(4)]); P = P[vnoise(P, .5, 88, 2) > st.pick(.05, -.35, .5)]; P = P[~((np.abs(P[:, 0]) < 1.9) & (P[:, 1] < -4))]; o.append(weeds(st, P, st.pick(.20, .42, .2), 89, .35))
    if st.k == 'H': o.append(nightlight(st, None, 'lamp', 2).mv(0, -4.09, 6.782))
    return cared(st, join(o + [under(SQ(6.7))]), 'lamp', 1.15, .55, -8.93, .80)
# <<< cmc2
# >>> lmc
# ------------------------------------------------------------------ 3. Lok Moli, chedi
# Photos (Wikimedia Commons): three views of the chedi of Wat Lok Moli from the south-west corner and from the gate, plus the side view of the viharn. Three cameras
# fitted; scale from the brick courses (5 cm) and the lion. Front -Y = the side with the carved poles.
#  three plain tiers 14.8, 12.9 and 12 m wide up to 2 m, the third leans in to 2.9; band with the orange cloth 3.2-4.0 (10.8 m wide)
#  corbelled ledge, 11.5 m wide at 5.7 m; black slope of thin courses to 8.2 m whose corners are cut in four steps
#  second base 8.2-9.95: pale orange brick, white-ochre bands, black top 8 m wide; body 6.9 m wide, stepped corners (1.5|2.15|2.9|3.3|3.5), 10.5-13.9 m
#  body: ochre-white stucco, a grey pilaster on each side of every corner, stucco devata in the gap; one round-arched niche 1.1 m wide and 2.1 m high on
#  each side, brick frame laid bare, thick black-grey stucco crest up to the cornice at 14
#  brick cornice, five tiers of orange brick with black tops shrinking to 18.9 m, round bell with remains of render to 21, fourteen black rings to 23.4,
#  gilt spire with a small red ring of petals at 26.5, tip 29.3 m. Ratio height to base 2.0
# Colour: brick #b5794f fresh, #7a5a45 weathered, black skin #35302c, stucco #cdb68f, pilasters #8d8878, cloth #f0561f, poles #8d8278 and dark red
LMA = (1.51, 2.15, 2.90, 3.26, 3.46)
def twistpole(st, H=5.7, w=.31, tint=(.60, .55, .49), seed=0):
    """carved post: two serpents wound round a square shaft, a rosette or small figure in every eye, two crested heads at the foot"""
    lod = st.lod; g = np.random.default_rng(seed); t = np.array(tint, float) * np.array(st.pick((1, 1, 1), (.75, .78, .70), (1, 1, 1))); d = w * .52; m = 'stone'; z = np.linspace(.3, H, (90, 34, 8)[lod]); wd = w * np.interp(z, [.3, H * .8, H], [1, .84, .80]); o = [orient(sweep(np.c_[z * 0, z * 0, z], rect(1, 1, .06), m, up=(0, -1, 0), scale=np.stack([wd * .90, wd * .5], 1))).tint(t * .55), box(w * 2.2, w * 1.9, .30, .02, 'oldbrick', base=True), box(w * 2.4, w * 2.1, .06, .01, 'concrete').mv(0, 0, .30)]
    pit = 1.02; ph_ = lambda z: (z - .55) * math.pi / pit; zz = np.linspace(.45, H - .55, (150, 60, 14)[lod])
    for s in (1, -1): x = s * np.sin(ph_(zz)) * w * .34; ov = s * np.cos(ph_(zz)) * .012; [o.append(orient(sweep(np.c_[x, q * (wd.mean() * .25 + .030 + ov), zz], circ(1, (8, 6, 4)[lod]), m, up=(0, q, 0), scale=np.stack([np.full(len(zz), w * .155), np.full(len(zz), .042)], 1))).tint(t)) for q in (-1, 1)]
    if lod < 2:
        ey = [k for k in range(int((H - 1.2) / pit))]
        for k in ey:
            zc = .55 + pit * (k + .5)
            for q in (0, 180): e = lathe([(.085, 0), (.075, .03), (.03, .045), (.025, .06), (.001, .065)], 10, m, cap=False).rot('x', 90) + join([leaf(.10, .08, .03, m, 0, .8, 5).rot('y', a).mv(math.sin(math.radians(a)) * .05, -.01, math.cos(math.radians(a)) * .05) for a in range(0, 360, 60)]) if lod == 0 else lathe([(.10, 0), (.04, .05), (.001, .06)], 8, m, cap=False).rot('x', 90); o.append(e.mv(0, -w * .24, 0).sc(1, 1, 1.25).rot('z', q).mv(0, 0, zc).tint(t * .9))
        for s in (-1, 1): p = np.array([(s * .10, -.05, .50), (s * .34, -.10, .42), (s * .60, -.12, .62), (s * .74, -.10, .95), (s * .70, -.08, 1.25)]); o.append(horn(p, np.array([.10, .11, .09, .05, .006]), m, .8, 8).tint(t)); o += [horn(np.array([(s * (.40 + .10 * i), -.12, .66 + .05 * i), (s * (.36 + .10 * i), -.13, .90 + .07 * i), (s * (.42 + .10 * i), -.12, 1.08 + .10 * i)]), np.array([.05, .035, .004]), m, .6, 6).tint(t) for i in range(3)]
    o.append(horn(np.array([(0, 0, H - .1), (.02, 0, H + .15), (.035, 0, H + .42)]), np.array([w * .34, w * .22, .015]), m, .6, 6).tint(t * 1.25)); return rough(join(o), .006, 3., seed)
def smlion(st, H=1.15):
    """whitewashed cement lion on all fours, big mouth, curled mane and tail"""
    key = ('lion', st.k, st.lod)
    if key not in _C:
        B = [(D.chain([(0, .34, .52), (0, .02, .50), (0, -.22, .58)], [.155, .145, .175]), .05), (D.chain([(0, -.22, .62), (0, -.33, .82)], [.15, .14]), .06), (D.ell((0, -.38, .88), (.165, .17, .15)), .05), (D.chain([(0, -.48, .90), (0, -.64, .905)], [.095, .070], ((1, 0, 0), 1.3)), .04), (D.chain([(0, -.46, .775), (0, -.59, .755)], [.065, .045], ((1, 0, 0), 1.3)), .03), (D.chain([(0, .44, .55), (0, .58, .70), (0, .54, .92), (0, .42, .98), (0, .40, .88)], [.05, .05, .055, .05, .03]), .03)]
        X = [(D.chain([(.105, -.24, .50), (.115, -.27, .25), (.115, -.29, .05)], [.085, .058, .062]), .05), (D.ell((.115, -.34, .045), (.065, .095, .05)), .02), (D.chain([(.105, .36, .46), (.12, .27, .28), (.115, .38, .05)], [.105, .066, .055]), .05), (D.ell((.115, .33, .045), (.062, .095, .05)), .02), (D.ell((.125, -.30, .985), (.035, .025, .07)), .02), (D.ell((.09, -.49, .955), (.038, .035, .035)), .015)] + [(D.ell((.150 - .02 * abs(i - 1.5), -.26 + .015 * i, .66 + .10 * i), (.05, .06, .05)), .012) for i in range(4)]; f, h = D.U(B, .05), D.U(X, .03)
        def fn(p): q = np.stack([np.abs(p[:, 0]), p[:, 1], p[:, 2]], 1); return np.maximum(D.smin(f(p), h(q), .02), -p[:, 2]).astype(np.float32)
        p = D.mesh(fn, (-.26, -.76, 0), (.26, .72, 1.12), (.022, .04, .075)[st.lod], 'limewash', .25); n = vnoise(p.v * [1, 1, .4], 6., 3, 3); c = np.array(st.pick((.80, .79, .74), (.50, .50, .44), (1, 1, 1))) * (1 - .45 * sstep(.05, .5, n + .3 * sstep(.8, 1., p.v[:, 2]))[:, None]); p = p.cp(c=c)
        if st.lod < 2: p = p + join([lathe([(.022, 0), (.018, .01), (.001, .018)], 8, 'steel', cap=False).tint((.08, .07, .07)).rot('x', 90).rot('z', s * 30).mv(s * .098, -.522, .958) for s in (-1, 1)] + [horn(np.array([(s * .055, -.60, .85), (s * .055, -.612, .80)]), np.array([.014, .002]), 'limewash', 1., 5) for s in (-1, 1)])
        _C[key] = p
    return _C[key].sc(H / 1.08) + box(.62 * H, 1.30 * H, .10, .02, 'limewash').tint(st.pick((.55, .53, .48), (.35, .35, .3), 1)).mv(0, -.02, -.05)
def devata(st, H=1.25, seed=0):
    """standing stucco angel in relief with joined hands, tall crown and a long skirt with flying ends; back at y = 0"""
    key = ('dev', st.k, st.lod)
    if key not in _C:
        B = [(D.chain([(0, -.03, .10), (0, -.05, .44)], [.085, .075], ((1, 0, 0), 1.25)), .03), (D.chain([(0, -.05, .46), (0, -.055, .62)], [.060, .085], ((1, 0, 0), 1.25)), .03), (D.ell((0, -.07, .765), (.048, .052, .062)), .012), (D.chain([(0, -.055, .66), (0, -.06, .72)], .026), .012), (D.chain([(0, -.06, .81), (0, -.06, .88), (0, -.055, 1.0)], [.046, .028, .004]), .01)]
        X = [(D.chain([(.105, -.05, .625), (.135, -.075, .52), (.02, -.145, .575)], [.030, .026, .022]), .015), (D.chain([(.04, -.05, .04), (.045, -.085, .02)], [.035, .03]), .02), (D.chain([(.07, -.03, .42), (.15, -.025, .30), (.13, -.02, .16), (.20, -.015, .08)], [.022, .025, .02, .006]), .01), (D.ell((.055, -.055, .79), (.012, .02, .045)), .008), (D.chain([(.10, -.02, .66), (.16, -.015, .74), (.13, -.012, .84)], [.02, .02, .004]), .01)]; f, h = D.U(B, .03), D.U(X, .015)
        def fn(p): q = np.stack([np.abs(p[:, 0]), p[:, 1], p[:, 2]], 1); fold = .004 * np.cos(p[:, 0] * 95) * (p[:, 2] < .42); return np.maximum(D.smin(f(p), h(q), .015) - fold, p[:, 1] - .01).astype(np.float32)
        _C[key] = D.mesh(fn, (-.24, -.20, -.01), (.24, .02, 1.02), (.0125, .025, .05)[st.lod], 'limewash', .3)
    return _C[key].sc(H, H * 1.25, H)
def lmniche(st):
    """niche of Lok Moli: brick arch laid bare inside a thick black stucco crest that rests on moulded side posts. z = 0 at the sill, wall face at y = 0, front to -y"""
    lod = st.lod; n = (15, 8, 4)[lod]; w, h = .55, 2.1; o = []; och = np.array(st.pick((.78, .80, .80), (.52, .50, .46), (1, 1, 1))); dk = np.array(st.pick((.16, .152, .14), (.13, .13, .115), (1, 1, 1))); br = np.array(st.pick((1.0, .88, .78), (.65, .68, .62), (1, 1, 1))); op = np.r_[[(w, 0.)], _arc(w, h * .72, h, n), [(-w, 0.)]]; y3 = lambda q, y: np.c_[q[:, 0], np.full(len(q), y), q[:, 1]]; dp, bk = -.62, .55
    g = grid(np.stack([y3(op, dp), y3(op, bk)], 1), 'oldrender'); c = g.v[g.f].mean(1); nn = np.cross(g.v[g.f[:, 2]] - g.v[g.f[:, 0]], g.v[g.f[:, 3]] - g.v[g.f[:, 1]]); g = g if (nn * (A2(0, -.05, h * .4) - c)).sum() > 0 else g.flip(); o.append(g.tint(och * .85)); o.append(orientto(ngon(y3(op, bk - .02), 'limewash'), (0, -1, 0)).tint(och * .55)); o.append(box(2 * w, bk - dp, .06, .01, 'oldbrick').tint(br * .5).mv(0, (bk + dp) / 2, .0))
    def ring(w0, h0, w1, h1, y, m, t, wv=0.):
        A, I = _arc(w1, h0 * .72, h1, n), _arc(w0, h0 * .72, h0, n)
        if wv: q = 1 + wv * np.abs(np.sin(np.linspace(0, np.pi * 7, len(A)))); A = np.array([0, h0 * .72]) + (A - [0, h0 * .72]) * q[:, None]
        return band(A, I, y, .06, m, t)
    o.append(ring(w, h, .80, h + .34, dp, 'oldbrick', br)); o.append(ring(.80, h + .34, 1.02, h + .80, dp + .20, 'oldrender', och)); o.append(ring(1.00, h + .74, 1.24, h + 1.22, dp - .06, 'limewash', dk * 1.35, .06))
    if lod == 0: A, I = _arc(1.24, h * .72, h + 1.20, n), _arc(1.02, h * .72, h + .78, n); o.append(bandfill(st, A, I, dp - .075, 'limewash', .95, dk * 2.0, fine=False))
    if lod < 2:
        for i, a in enumerate(np.linspace(-78, 78, (13, 7)[lod])): p = np.array([0, h * .72 + .1]) + np.array([math.sin(math.radians(a)) * 1.22, math.cos(math.radians(a)) * 1.68]); o.append(leaf(.24, .20, .14, 'limewash', .1 * np.sign(a + 1e-3), .85, 5).rot('y', a * .8).mv(p[0], dp + .10, p[1] - .02).tint(dk * 1.2))
    for s in (-1, 1):
        c = [box(.30, -dp + .02, h * .72, .02, 'oldbrick').mv(0, dp / 2, h * .36).tint(br * .95)] + [box(.30 + a, -dp + b, t_, .015, 'limewash').mv(.02 * 0, dp / 2 - b / 2, z).tint(q) for a, b, z, t_, q in ((.20, .14, .08, .16, dk), (.14, .10, .22, .10, dk * 1.4), (.06, .05, .32, .07, och * .8), (.10, .06, .98, .07, och * .7), (.06, .05, h * .60, .06, och * .8), (.16, .10, h * .66, .09, dk * 1.8), (.26, .16, h * .72, .10, dk * 1.3), (.34, .20, h * .78, .08, dk))]; o.append(join(c).mv(s * .73, 0, 0))
        c2 = [box(.26, .44, h * .80, .02, 'oldrender').mv(0, -.20, h * .40).tint(och * .9)] + [box(.26 + a, .44 + a * .6, t_, .015, 'limewash').mv(0, -.20, z).tint(q) for a, z, t_, q in ((.14, .07, .14, dk), (.08, .20, .09, dk * 1.5), (.10, h * .72, .08, dk * 1.7), (.20, h * .78, .09, dk * 1.2), (.26, h * .84, .07, dk))]; o.append(join(c2).mv(s * 1.05, 0, 0))
        if lod < 2: o.append(volute(.24, -s, 1.3, .2, .5, 18, 3, 'limewash', max(1, lod)).tint(dk * 1.5).mv(s * 1.22, dp + .05, h * .92))
    return rough(join(o), .022, 2., 9)
@asset('WatLokMoli_Chedi', 'Old City', 'เจดีย์วัดโลกโมฬี')
def lokmolichedi(st):
    lod = st.lod; o = []; g = np.random.default_rng(57); mo = st.pick(.07, .95, .1); wear = st.pick(.035, .06, .02); red = np.array(st.pick((.66, .46, .44), (.72, .78, .72), (1, 1, 1))); och = np.array(st.pick((.96, .84, .72), (.74, .77, .70), (1, 1, 1))); oc2 = np.array(st.pick((.92, .76, .66), (.70, .75, .76), (1, 1, 1)))
    o.append(wall(st, SQ(7.4), [(.06, 0, .9), (.02, .12, .6), (0, .74, .5), (.03, .78, .8), (0, .82, .9), (-1.05, .83, .9)], .55, 'oldbrick', wear, 100, mo, red * .86, tone=.2))
    o.append(wall(st, SQ(6.47), [(0, .80, .55), (0, 1.32, .15), (-.06, 1.34, .8), (-.06, 1.86, .15), (-.10, 1.93, .9), (-.62, 1.94, .8)], .55, 'oldbrick', wear, 101, mo, red * .90, tone=.2))
    o.append(wall(st, SQ(5.95), [(.0, 1.90, .85)] + [(-.03 - .37 * (i + .99 * (j > 0)) / 7, 1.95 + .95 * (i + j) / 7, .34 - .24 * i / 7) for i in range(7) for j in (0, 1)] + [(-.40, 2.90, .3), (-.40, 3.0, .2), (-.45, 3.04, .3), (-.45, 3.14, .25), (-.60, 3.2, .5), (-.64, 4.05, .1), (-.55, 4.08, .2), (-.55, 4.16, .5), (-.66, 4.22, .3), (-.66, 4.52, .15)] + [(-.62 + .52 * (i + j * .0) / 9, 4.52 + .92 * (i + j) / 9, .06 + .26 * i / 9 + .24 * j) for i in range(9) for j in (0, 1)] + [(-.10, 5.46, .85), (-.12, 5.72, 1.), (-.18, 5.76, 1.)], .5, 'oldbrick', wear, 102, mo * .7, red, tone=.22, mt=dict(oldrender=och)).tint(lambda v: 1 - .10 * sstep(3.0, 2.7, v[:, 2])[:, None] - .18 * sstep(4.7, 5.2, v[:, 2])[:, None]))
    # black slope of courses; corner cut in four steps. parameter = half width of the front face
    lay = [(5.77, 5.20, 4.86, 5.74, 6.50), (5.20, 4.74, 4.14, 6.50, 7.09), (4.74, 4.34, 3.76, 7.09, 7.62), (4.34, 3.86, 3.33, 7.62, 8.24)]
    def lp(off):
        r = 5.0 + off; k = 0 if r > 5.20 else 1 if r > 4.74 else 2 if r > 4.34 else 3; r0, r1, c, z0, z1 = lay[k]; c = c + (r - r1) / (r0 - r1) * .10; d = max(r - c, .03); a0 = np.clip(c - 2.5 * d, .9, c - .06); return redent((a0, c - (c - a0) * .5, c, c + d * .55, r))
    pr = []; N_ = (7, 3, 1)[lod]
    for r0, r1, c, z0, z1 in lay:
        for i in range(N_): a, b = i / N_, (i + 1) / N_; R0, R1 = r0 - .002 + (r1 + .004 - r0) * a, r0 - .002 + (r1 + .004 - r0) * b; Z0, Z1 = z0 + (z1 - z0) * a, z0 + (z1 - z0) * b; pr += [(R0 - 5., Z0, .75), (R0 - 5. - .012, Z0 + (Z1 - Z0) * .8, .40), (R1 - 5. + .006, Z1, 1.0)]
    o.append(wall(st, lp, pr, .55, 'oldbrick', wear * .8, 103, mo * 1.0, red * (.74, .76, .82), tone=.25, rz=3.))
    # second base, stepped plan
    b2 = [(.40, 8.10, .8), (.40, 8.32, .5), (.46, 8.36, .5), (.46, 8.48, .45), (.36, 8.52, .3, 'oldrender'), (.36, 8.72, .12), (.42, 8.76, .2, 'oldbrick'), (.42, 8.84, .15), (.34, 8.9, .2, 'oldrender'), (.34, 9.14, .10), (.44, 9.20, .2, 'oldbrick'), (.44, 9.30, .25), (.52, 9.32, .3), (.52, 9.42, .35), (.60, 9.44, .5), (.60, 9.54, .4), (.68, 9.56, .6), (.68, 9.72, .7), (.60, 9.78, 1.), (.38, 9.90, .9), (.30, 9.92, .6), (.30, 10.08, .5), (.20, 10.14, .9), (.20, 10.24, .5), (.24, 10.28, .8), (.24, 10.38, .9), (.02, 10.46, .9)]
    o.append(wall(st, redent(LMA), b2, .4, 'oldbrick', wear, 104, mo * .5, red, tone=.22, mt=dict(oldrender=och)))
    grey = np.array(st.pick((.62, .59, .49), (.62, .62, .54), (1, 1, 1)))
    bd = [(.10, 10.40, .95, 'limewash'), (.10, 10.52, .9), (.04, 10.56, .7), (.04, 10.66, .6), (0, 10.70, .4, 'oldrender'), (0, 13.44, .22), (.05, 13.48, .3, 'limewash'), (.05, 13.58, .3), (.10, 13.62, .3), (.10, 13.74, .25), (.16, 13.78, .2), (.16, 13.88, .3), (.02, 13.93, .4)]; cut = lambda c: ((np.abs(c[:, 0]) < .56) & (np.abs(c[:, 1]) > 3.2) | (np.abs(c[:, 1]) < .56) & (np.abs(c[:, 0]) > 3.2)) & (c[:, 2] < 12.7); o.append(dropf(wall(st, strips(LMA, .30, .085, (-.57, .57)), bd, .4, 'oldrender', wear * .5, 105, mo * .3, oc2, tone=.2, rz=.4, mt=dict(limewash=np.array(st.pick((.42, .355, .30), (.62, .62, .54), (1, 1, 1))))), cut))
    # grey lime skin on the pilasters
    if lod < 2:
        gp = []
        for i in range(4):
            for a, b in ((0, 4), (1, 3), (2, 2), (3, 1), (4, 0)):
                for s in (-1, 1): x, y = LMA[a], LMA[b]; q = wall(st, SQ(.155, .035), [(0, 10.68, .55), (0, 13.46, .45)], .35, 'rainlime', .008, 120 + a * 3 + i, 0, np.array(st.pick((.90, .74, .62), (1.08, 1.08, .95), (1, 1, 1))), rz=.35, tone=.25, cap='rainlime'); gp.append(q.mv(s * (x - .15), -y - .085, 0).rot('z', 90 * i))
        o.append(join(gp))
        dv = devata(st, 1.18); dv = dv.cp(c=np.array(st.pick((.70, .68, .62), (.55, .53, .45), (1, 1, 1))) * (1 - .55 * sstep(.0, .5, vnoise(dv.v * [1, 1, .5], 3., 5, 3))[:, None])); ped = lathe([(.05, -.30), (.16, -.18), (.20, -.10), (.17, -.05), (.21, 0), (.02, 0)], 12, 'limewash', cap=False).sc(1, .7, 1).tint(grey * .5)
        for i in range(4):
            for s in (-1, 1): o.append((dv + ped).mv(s * 2.52, -LMA[2] - .03, 11.38).rot('z', 90 * i)); 
    # cornice and roof tiers; the outline shrinks as a whole
    sc = lambda off: redent([q * (1 + off / 3.46) for q in LMA]); tr = [(.02, 13.88, .2), (.10, 13.92, .2), (.10, 14.0, .25), (.17, 14.02, .25), (.17, 14.12, .3), (.25, 14.14, .3), (.25, 14.24, .4), (.33, 14.26, .5), (.33, 14.36, .7), (.42, 14.38, 1.1), (.42, 14.54, 1.2), (.34, 14.60, 1.2)]
    for r0, r1, z0, z1 in ((3.42, 3.16, 14.62, 15.32), (3.06, 2.78, 15.40, 16.05), (2.66, 2.44, 16.15, 16.85), (2.36, 2.10, 16.95, 17.62), (2.02, 1.78, 17.72, 18.30), (1.72, 1.50, 18.38, 18.85)):
        h_ = z1 - z0; q = r1 - 3.46; p_ = r0 - 3.46; tr += [(q - .02, z0, .9), (q - .04, z0 + h_ * .38, .35), (q + .06, z0 + h_ * .42, .3), (q + .06, z0 + h_ * .55, .3), (q + .13, z0 + h_ * .58, .4), (q + .13, z0 + h_ * .72, .5), (q + .20, z0 + h_ * .75, .7), (q + .20, z0 + h_ * .97, 1.), (q + .10, z1 + .02, 1.)]
    tr.append((1.30 - 3.46, 18.92, .8)); o.append(wall(st, sc, tr, .4, 'oldbrick', wear * 1.1, 106, mo * .5, red * .86, tone=.24))
    # bell with remains of render, rings, spire
    bl = [(0, 18.80, .7), (.02, 19.0, .7), (.08, 19.05, .8), (.08, 19.22, .9), (-.02, 19.28, .75, 'oldrender'), (-.06, 19.6, .55), (-.20, 20.05, .60), (-.36, 20.5, .80), (-.46, 20.85, 1.), (-.60, 20.98, .8, 'oldbrick'), (-.60, 21.12, .8), (-.70, 21.2, .9)]; o.append(wall(st, poly(st.n(20, 8), 1.40, 0), bl, .3, 'oldrender', wear * 1.2, 107, mo * .3, och * (.62, .58, .55), tone=.3, f=1.1))
    rn = [(-.0, 21.0, 1.)]; m = 14 if lod == 0 else 6
    for i in range(m): t = i / m; r = .33 * t; z = 21.15 + 2.25 * t; h_ = 2.25 / m; rn += [(-r - .05, z, 1.), (-r, z + h_ * .22, .8), (-r, z + h_ * .72, .8), (-r - .05, z + h_ * .94, 1.)]
    o.append(wall(st, poly(st.n(20, 8), .70, 0), rn, .3, 'limewash', .012, 108, 0, np.array(st.pick((.30, .275, .25), (.3, .3, .27), (1, 1, 1))), f=2., rz=.5)); gc = st.pick((1, 1, 1), (.62, .60, .55), (1, 1, 1)); ns = st.n(24, 9)
    o.append(lathe([(.30, 23.35), (.335, 23.42), (.30, 23.50), (.27, 23.55), (.17, 25.2), (.11, 26.35), (.10, 26.44), (.17, 26.48), (.17, 26.54), (.10, 26.60)] + [(r, z) for i in range(7) for r, z in ((.155 - .017 * i, 26.66 + .24 * i), (.165 - .017 * i, 26.74 + .24 * i), (.075 - .008 * i, 26.82 + .24 * i))] + [(.035, 28.4), (.016, 28.9), (.001, 29.3)], ns, 'gilt', cap=False).tint(gc))
    if lod < 2: o.append(join([leaf(.20, .15, .03, 'enamelred' if 'enamelred' in MATS else 'lacquer', .4, .85, 5).rot('x', 62).mv(0, -.12, 26.50).rot('z', a) for a in np.arange(10) * 36]).tint(st.pick((1.0, .5, .5), (.5, .4, .4), 1)) + join([tube(np.array([(.16 * math.cos(a), .16 * math.sin(a), 26.5), (.60 * math.cos(a), .60 * math.sin(a), 23.0)]), .006, 4, 'steel') for a in np.arange(4) * np.pi / 2 + .5]))
    # niches: cut the wall behind them, then the frame
    nc = lmniche(st); o += [nc.mv(0, -LMA[4] - .02, 10.44).rot('z', 90 * i) for i in range(4)]
    for i in range(4): o.append(lathe([(.10, 0), (.15, .10), (.16, .22), (.10, .30), (.13, .34), (.08, .36)], st.n(14, 7), 'limewash').tint(.9).mv(0, -LMA[4] - .20, 10.50).rot('z', 90 * i))
    # orange cloth round the band, tied and sagging a little
    m = (560, 120, 24)[lod]; c4 = SQ(5.37); per = resample(np.r_[c4, c4[:1]], m); u = np.arange(m) / m * 43.0; w4 = np.sign(per) * (np.abs(per) / 5.37) ** 14; nq = nz(w4); vv = np.linspace(0, 1, (9, 4, 2)[lod]); hang = .5 + .5 * np.sin(u * 2 * np.pi / 2.15); sag = .05 * hang + .03 * np.sin(u * .9 + 1) + st.pick(.0, .10, 0) * np.sin(u * .4)
    fold = lambda v: (.55 * np.sin(u * 7.9 + 1.9 * np.sin(u * 1.3) + 1.2 * v) + .30 * np.sin(u * 17.3 + 2.1 * np.sin(u * 2.1))) * (.30 + .70 * v) if lod < 2 else u * 0
    Pc = np.stack([np.c_[per + nq * (.060 + .045 * v + .030 * math.sin(math.pi * v) * hang + .026 * fold(v))[:, None], 4.04 - sag * (.35 + .25 * v) - v * (.78 + .05 * np.sin(u * .55))] for v in vv], 1); Pc = np.concatenate([Pc, Pc[:1]], 0); q = grid(Pc, 'cloth'); sh = np.stack([1 + .20 * fold(v) - .10 * (v < .05) for v in vv], 1); sh = np.r_[sh, sh[:1]].reshape(-1, 1); q = q.cp(c=np.array(st.pick((1.0, .165, .040), (.45, .15, .07), (1, 1, 1))) * np.clip(sh, .6, 1.25)); c = normals(q); q = q if (c[:, :2] * q.v[:, :2]).sum() > 0 else q.flip()
    if st.k == 'H': q = dropf(q, lambda c: vnoise(c, .5, 66, 2) > .18)
    o.append(q)
    if lod < 2: o += [q.flip().cp(v=q.v * [.998, .998, 1]).tint(.6), orient(sweep(np.r_[Pc[:-1, 0], Pc[:1, 0]] + [0, 0, .012], circ(.020, 5), 'cloth')).tint(np.array(st.pick((.95, .15, .035), (.4, .13, .06), (1, 1, 1))))] if st.k != 'H' else [q.flip().cp(v=q.v * [.998, .998, 1]).tint(.6)]
    # carved poles, lions, bushes in the joints
    o += [twistpole(st, 5.6, .31, seed=1).rot('z', -28).mv(-6.8, -12.2, 0), twistpole(st, 5.9, .33, (.42, .10, .09), 2).rot('z', 24).mv(6.4, -9.2, 0)]; L_ = smlion(st).tint(.42); o += [L_.rot('z', a).mv(x, y, .93) for x, y, a in ((-6.85, -6.75, -90), (6.85, -6.75, 90), (-6.85, 6.75, -90), (6.85, 6.75, 90))]
    P = np.concatenate([np.c_[g.uniform(-5.4, 5.4, 26), g.uniform(-5.6, -5.3, 26), np.full(26, 5.86)] @ rotm('z', 90 * i).T for i in range(4)] + [np.c_[g.uniform(-7, 7, 16), np.full(16, -6.6), np.full(16, .83)] @ rotm('z', 90 * i).T for i in range(4)] + [np.c_[g.uniform(-3, 3, 10), np.full(10, -3.95), np.full(10, 9.82)] @ rotm('z', 90 * i).T for i in range(4)]); P = P[vnoise(P, .5, 109, 2) > st.pick(.12, -.35, .5)]; o.append(weeds(st, P, st.pick(.24, .5, .2), 110, .35))
    pd = np.c_[g.uniform(-7.2, 7.2, 60), g.uniform(-8.4, -7.6, 60), np.full(60, .03)]; o.append(strew(st, pd[:st.pick(8, 60, 0)], None, 111, dirt=.35)) if st.pick(8, 60, 0) else None
    if st.k == 'H': o.append(nightlight(st, 'oldbrick', 'lamp', 3, .30).mv(.25, -LMA[4] - .3, 10.474))
    return cared(st, join(o + [under(SQ(7.3))]), 'jasmine', 1.25, .45, -6.98, .83)
# <<< lmc
# >>> lvc
# ------------------------------------------------------------------ 4. Lok Moli, viharn
# Photos (Wikimedia Commons): the front in low sun (two cameras fitted with 38 points, mean error 5 px) and the long view from the north-west side with the chedi.
# Built in fitted units, scaled by 1.3 so that the eye of both photographers is at 1.6-2.3 m. Real sizes: 15.3 m wide over the eaves, 28 m long, ridge 12.1 m at the
# front section, 13.6 and 14.8 m at the two behind it. Front -Y.
#  three roofs stacked towards the middle, each 1.4 m higher, a lower one behind; every roof has a steep upper tier (slope 56 to 33 degrees) and a straight
#  lower tier (34 degrees) under a black slit; ridge and verges are pink cement ribs 25 cm wide; dark brown tiles, single ones pale
#  chofa: black S-curve 2.9 m high on a round bulb; black flames 1.1 m at every eave end; bargeboards dark brown with dots of mirror, small leaves on the back
#  front wall in the plane of two columns 4.2 m apart and two low ones 11.4 m apart: rows of small panels with white animals, beams with white friezes,
#  a double arch in the middle, red-brown turned balusters and a carved orange-red panel in the side bays; purlin heads with white outlines under the verge
#  columns .8 m thick, white stencil on black, lotus capital of tall white petals with a ring of mirror
#  brick plinth 1.6 m, stair between brick cheeks with long cream-white scaly nagas, tail up at the column, head 3.7 m high with one tall crest
#  two white carved posts 5.4 m high next to black poles with white lotus tops; clay lanterns on pedestals; side walls of dark brown boards
# Colour: wood #2e211b, walls #4a372c, tiles #4b3c39 with #8a7672, verge #a07078, white #ddd8cc, naga #e4d9bd, brick #b5653c
LVU = np.array([(0, 9.40), (.17, 9.14), (.39, 8.64), (.70, 7.88), (1.05, 7.20), (1.47, 6.55), (1.90, 6.06), (2.33, 5.72), (2.78, 5.48)]); LVL = np.array([(1.98, 5.10), (2.58, 4.68), (3.22, 4.17), (3.93, 3.66), (4.49, 3.24), (5.2, 2.76), (5.90, 2.44)])
LVS = ((-1.18, 5.05, 0., 0.), (4.55, 10.15, 1.13, .38), (9.70, 17.72, 2.08, .40), (17.45, 20.7, .95, .30))
def slopecv(c, w0, dw, dz, n=22): q = catmull(np.c_[c * [1, 0], c[:, 1]] if False else np.c_[c[:, 0] * (w0 + dw) / w0, c[:, 1] + dz, c[:, 0] * 0], 6)[:, :2]; return resample(np.c_[q, q[:, :1] * 0], n)[:, :2]
def clay(st, cv, y0, y1, size=(.15, .12), th=.020, tint=(1, 1, 1), seed=0, pale=.07, palek=2.0, m='rooftile'):
    """clay tiles on the slope cv (x, z from ridge to eave), +x side; four triangles a tile, single pale and dark ones, gaps and slipped tiles in H"""
    cv = np.asarray(cv, float); L = np.r_[0, np.linalg.norm(np.diff(cv, axis=0), axis=1).cumsum()]
    if st.lod:
        n = (0, 8, 4)[st.lod]; ny = (0, 12, 3)[st.lod]; s = np.linspace(0, L[-1], n); q = np.stack([np.interp(s, L, cv[:, k]) for k in (0, 1)], 1); Y = np.linspace(y0, y1, ny); g = orientto(grid(np.stack([np.c_[q[:, 0], np.full(n, y), q[:, 1] + .02] for y in Y], 1), 'tilefar', np.stack(np.meshgrid(s, Y, indexing='ij'), -1)[..., ::-1]), (.3, 0, 1)); return g.cp(c=np.asarray(tint, float) * 1.15 * (1 + .25 * vnoise(g.v, 1.1, seed, 2))[:, None])
    tw, ex = size; g = np.random.default_rng(3000 + seed); nr = max(2, round(L[-1] / ex)); ex = L[-1] / nr; nc = max(1, round((y1 - y0) / tw)); tw = (y1 - y0) / nc; s = (np.arange(nr) + .5) * ex; at = lambda s: np.stack([np.interp(s, L, cv[:, k]) for k in (0, 1)], 1); P = at(s); T = nz(at(s + ex * .7) - at(s - ex * .7)); N = np.stack([-T[:, 1], T[:, 0]], 1)
    r, c = [q.ravel() for q in np.meshgrid(np.arange(nr), np.arange(nc), indexing='ij')]; n = len(r); yy = np.clip(y0 + (c + .5 + np.where(r % 2, .25, -.25)) * tw, y0 + tw * .3, y1 - tw * .3); q3 = np.stack([P[r, 0], yy, P[r, 1] + seed], 1); lost = (vnoise(q3, .8, seed, 2) > .46 - st.lose) | (g.random(n) < st.lose * .25) if st.lose else np.zeros(n, bool)
    w, a, b, hi = tw * .485, ex * .72, ex * .54, th * 1.6; U = np.array([(-w, -a, 0), (w, -a, 0), (w, b, hi), (-w, b, hi), (-w, b, hi), (w, b, hi), (w, b, hi - th), (-w, b, hi - th)]); u = orientto(Part(U[:4], np.array([(0, 1, 2, 3)]), U[:4, :2][None], mid(m)), (0, 0, 1)) + orientto(Part(U[4:], np.array([(0, 1, 2, 3)]), U[4:, [0, 2]][None], mid(m)), (0, 1, 0)).tint(.55)
    R = np.zeros((n, 3, 3)); R[:, 1, 0] = -1; R[:, 0, 1], R[:, 2, 1] = T[r, 0], T[r, 1]; R[:, 0, 2], R[:, 2, 2] = N[r, 0], N[r, 1]; R = R @ rots('z', g.normal(size=n) * 1.1) @ rots('y', g.normal(size=n) * 1.3); sl = g.normal(size=n) * st.slip * .5; t = np.stack([P[r, 0] + T[r, 0] * sl, yy, P[r, 1] + T[r, 1] * sl], 1)
    col = st.tints(n, .20, .05) * np.asarray(tint, float) * (1 + .22 * vnoise(q3, .9, seed + 5, 3))[:, None]; dk = g.random(n) - .10 * vnoise(q3, .7, seed + 8, 2); col[dk < pale] *= palek; col[dk > .94] *= .65; k = ~lost; return arr(u, R[k], t[k], None, col[k], g.random((n, 2))[k] * 3)
def soffit(cv, y0, y1, dz, m, tint): n = 7; q = resample(np.c_[cv, cv[:, :1] * 0], n)[:, :2] - [0, dz]; s = np.linspace(0, 5, n); Y = np.linspace(y0, y1, 4); p = orientto(grid(np.stack([np.c_[q[:, 0], np.full(n, y), q[:, 1]] for y in Y], 1), m, np.stack(np.meshgrid(s, Y, indexing='ij'), -1)[..., ::-1]), (0, 0, -1)).tint(tint); return p + p.flip().mv(0, 0, .014).cp(m=np.full(len(p.f), mid('teakdark'))).tint(.8)   # boards: closed from above too, where tiles are lost
def lvchofa(st, H=2.2, tint=(.96, .77, .74), m='teakdark'):
    """bulb, thin neck with a beak half way, long tip that bends back up; leans to -y"""
    P = np.array([(0, .02, -.10), (0, .02, .05), (0, .0, .13), (0, -.05, .24), (0, -.11, .36), (0, -.15, .47), (0, -.15, .58), (0, -.18, .70), (0, -.24, .83), (0, -.27, 1.0)]) * H; o = [horn(P, np.array([.055, .078, .072, .040, .028, .034, .024, .017, .010, .002]) * H, m, .62, (14, 8, 5)[st.lod])]
    if st.lod < 2: o += [horn(np.array([(0, -.13, .50), (0, -.23, .52), (0, -.27, .47)]) * H, np.array([.030, .020, .003]) * H, m, .6, 7), horn(np.array([(0, -.14, .56), (0, -.07, .63), (0, -.06, .70)]) * H, np.array([.022, .014, .002]) * H, m, .6, 6)]
    return join(o).tint(np.array(tint))
def lvflame(st, H=.85, tint=(1, .8, .75)):
    """black flame at the eave end: naga head in outline, looks to +x"""
    key = ('lvf', st.k, st.lod)
    if key not in _C:
        q = [(D.chain([(-.42, 0, .30), (-.18, 0, .10), (.08, 0, .06), (.24, 0, .22), (.22, 0, .42), (.16, 0, .58)], [.07, .11, .13, .12, .10, .09], ((0, 1, 0), 1.7)), .04), (D.chain([(.14, 0, .60), (.30, 0, .66), (.42, 0, .74)], [.085, .055, .012], ((0, 1, 0), 1.5)), .03), (D.chain([(.12, 0, .62), (.04, 0, .82), (.12, 0, 1.02), (.06, 0, 1.25)], [.09, .085, .055, .008], ((0, 1, 0), 2.2)), .03)] + [(D.chain([(x, 0, z), (x + a, 0, z + b)], [.045, .006], ((0, 1, 0), 1.7)), .015) for x, z, a, b in ((.12, .40, -.18, .16), (.08, .55, -.18, .20), (.04, .74, -.15, .20), (.16, .82, .13, .18), (.30, .30, .14, .10))]
        _C[key] = boxuv(D.mesh(D.U(q, .02), (-.56, -.10, -.10), (.56, .10, 1.30), (.030, .05, .09)[st.lod], 'teakdark', .4))
    return _C[key].sc(H / 1.25).tint(np.array(tint) * 1.5)
def lvbarge(st, cv, seed=0, w=.30):
    """bargeboard on the +x side, front to -y at y = 0: dark brown board, dots of mirror, scalloped foot of white leaves, small dark leaves on the back"""
    lod = st.lod; L = np.r_[0, np.linalg.norm(np.diff(cv, axis=0), axis=1).cumsum()]; n = (40, 14, 6)[lod]; s = np.linspace(0, L[-1], n); at = lambda s: np.stack([np.interp(s, L, cv[:, k]) for k in (0, 1)], 1); P = at(s); T = nz(np.gradient(P, axis=0)); N = np.stack([-T[:, 1], T[:, 0]], 1); br = np.array(st.pick((.62, .38, .35), (.5, .42, .38), (1, 1, 1))); f = lambda Q, y: np.c_[Q[:, 0], np.full(len(Q), y), Q[:, 1]]; a, b = P - N * .02, P - N * w
    o = [orientto(grid(np.stack([f(a, -.045), f(b, -.045)], 1), 'teak', np.stack(np.meshgrid(s, A2(0, w), indexing='ij'), -1)), (0, -1, 0)), orientto(grid(np.stack([f(b, -.045), f(b, .045)], 1), 'teak'), (0, 0, -1)), orientto(grid(np.stack([f(a, .045), f(b, .045)], 1), 'teak'), (0, 1, 0))]; o = [q.tint(br) for q in o]
    if lod < 2:
        for h, m, t, k in ((.055, 'teak', br * 1.35, .030), (w - .03, 'teak', br * 1.35, .030)): o.append(orient(sweep(f(P - N * h, -.060), rect(.045, k, .006), m, up=(0, -1, 0))).tint(t))
        k = int(L[-1] / (.085 if lod == 0 else .2)); q = (np.arange(k) + .5) * L[-1] / k; Q = at(q); E = nz(at(q + .05) - at(q - .05)); M = np.stack([-E[:, 1], E[:, 0]], 1); an = -np.degrees(np.arctan2(E[:, 1], E[:, 0])); d = lathe([(.018, 0), (.014, .010), (.001, .012)], 5, 'limewash', cap=False).rot('x', 90); wh = st.pick((.95, .90, .84), (.5, .48, .42), 1)
        if lod == 0: o += [arr(d, rots('y', an), f(Q - M * h, -.046)).tint(wh) for h in (.115, .185)]
        o.append(arr(leaf(.085, .085, .025, 'teak', .15, .8, 4), rots('y', an), f(Q + M * .0, -.02)).tint(br * .9)); o.append(arr(leaf(.10, .085, .02, 'limewash', 0, .8, 4).sc(1, 1, -1), rots('y', an), f(Q - M * (w - .01), -.03)).tint(st.pick((.80, .70, .66), (.45, .42, .38), 1)))
    return join(o)
def lvcolumn(st, h, r, cap=.86):
    """round column with white stencil, ring of mirror and a lotus capital of long white petals"""
    ns = st.n(24, 8); hb = h - cap - .10; wh = np.array(st.pick((.93, .90, .84), (.5, .49, .43), (1, 1, 1))); o = [lathe([(r * 1.02, 0), (r, .5 * hb), (r * .97, hb)], ns, 'whitestencil', cap=False), lathe([(r * 1.10, hb - .02), (r * 1.14, hb + .02), (r * 1.10, hb + .06), (r * 1.02, hb + .08), (r * 1.02, hb + .22), (r * 1.12, hb + .24), (r * 1.14, hb + .28), (r * 1.08, hb + .32)], ns, 'limewash', cap=False).tint(wh), lathe([(r * 1.035, hb + .10), (r * 1.035, hb + .20)], ns, 'mirrorblue', cap=False).tint(2.4), lathe([(r * .92, hb + .26), (r * .98, h - .05), (.02, h - .04)], ns, 'teakdark', cap=False)]
    if st.lod < 2: m = st.n(14, 8); o.append(join([leaf(cap * .92, 2.1 * math.pi * r / m * 1.12, .05, 'limewash', -.10, .75, 6).mv(0, -r * 1.05, hb + .26).rot('z', 360 * i / m) for i in range(m)] + [leaf(cap * .55, 1.7 * math.pi * r / m, .05, 'limewash', -.12, .8, 5).mv(0, -r * 1.12, hb + .26).rot('z', 360 * (i + .5) / m) for i in range(m)]).tint(wh))
    return join(o)
def animal(st, kind, s=.4):
    """beast in half relief for the panels, about s wide, stands on z = 0, back at y = 0: round limbs, mane or crest, saddle cloth with a hem"""
    if st.lod == 2: return Part()
    key = ('beast', kind, st.k, st.lod)
    if key not in _C:
        C_, E_ = D.chain, D.ell; q = lambda *P: [(x, y, z) for x, y, z in P]
        if kind == 'elephant':
            F = [(C_(q((-.08, 0, .42), (.10, 0, .44), (.24, 0, .40)), [.165, .175, .160]), .05), (E_((-.29, -.02, .53), (.125, .13, .125)), .05), (C_(q((-.38, -.04, .50), (-.44, -.06, .36), (-.43, -.07, .22), (-.49, -.07, .15), (-.55, -.06, .20)), [.062, .044, .034, .028, .016]), .03)] + [(C_(q((x, y, .34), (x + a, y, .18), (x + b, y, .02)), [.066, .054, .056]), .03) for x, y, a, b in ((-.15, -.07, -.02, .0), (-.01, .03, .03, .03), (.27, -.07, .03, .0), (.14, .03, -.02, .02))] + [(C_(q((.40, 0, .46), (.45, -.03, .30), (.43, -.03, .18)), [.022, .014, .020]), .02)]
            X = [(E_((-.20, -.12, .50), (.085, .030, .115)), .008), (C_(q((-.36, -.10, .43), (-.46, -.13, .40), (-.52, -.13, .45)), [.020, .017, .005]), .008), (E_((.10, -.075, .50), (.125, .125, .135)), .006), (C_(q((-.02, -.13, .37), (.10, -.18, .355), (.22, -.13, .37)), [.014, .014, .014]), .006), (E_((-.35, -.135, .56), (.016, .014, .016)), .004)]
        elif kind == 'lion':
            F = [(C_(q((-.12, 0, .42), (.06, 0, .38), (.24, 0, .38)), [.135, .100, .115]), .04), (E_((-.25, -.03, .64), (.105, .12, .105)), .03), (C_(q((-.30, -.06, .62), (-.39, -.08, .59)), [.066, .046]), .02), (C_(q((-.18, -.05, .34), (-.32, -.08, .32), (-.35, -.08, .19)), [.055, .042, .046]), .02), (C_(q((-.06, .02, .32), (-.07, .02, .17), (-.10, .0, .03)), [.055, .040, .046]), .02), (C_(q((.28, -.05, .36), (.33, -.06, .19), (.26, -.07, .03)), [.085, .045, .046]), .02), (C_(q((.18, .03, .32), (.20, .03, .17), (.14, .02, .03)), [.060, .040, .044]), .02), (C_(q((.33, 0, .44), (.43, -.03, .56), (.38, -.04, .70), (.46, -.04, .84)), [.026, .024, .040, .006]), .02)]
            X = [(E_((-.25 + .125 * math.cos(t), -.055, .635 + .135 * math.sin(t)), (.040, .05, .040)), .006) for t in np.radians((-80, -48, -16, 16, 48, 80, 112, 144))] + [(E_((-.14 + .02 * i, -.115, .50 - .055 * i), (.034, .03, .026)), .006) for i in range(4)] + [(E_((-.30, -.145, .665), (.016, .012, .016)), .004), (E_((.10, -.05, .42), (.085, .085, .075)), .006)]
        elif kind == 'horse':
            F = [(C_(q((-.10, 0, .47), (.06, 0, .45), (.22, 0, .47)), [.110, .098, .115]), .04), (C_(q((-.14, -.02, .54), (-.22, -.03, .67), (-.27, -.04, .76)), [.090, .062, .050]), .04), (C_(q((-.26, -.05, .78), (-.33, -.06, .72), (-.40, -.06, .64)), [.052, .040, .030]), .02), (C_(q((-.15, -.05, .42), (-.30, -.07, .37), (-.29, -.07, .21), (-.33, -.07, .17)), [.055, .034, .024, .026]), .015), (C_(q((-.07, .03, .40), (-.08, .03, .21), (-.09, .02, .03)), [.052, .028, .030]), .015), (C_(q((.25, -.05, .42), (.31, -.06, .24), (.26, -.06, .14), (.26, -.06, .03)), [.075, .036, .026, .030]), .015), (C_(q((.16, .03, .40), (.20, .03, .22), (.14, .02, .03)), [.060, .032, .030]), .015), (C_(q((.31, 0, .53), (.43, -.03, .52), (.47, -.04, .34), (.43, -.04, .18)), [.032, .044, .040, .008]), .02)]
            X = [(E_((-.075 - .030 * i, -.05, .60 + .040 * i), (.036, .05, .022)), .006) for i in range(6)] + [(C_(q((-.25, -.05, .80), (-.24, -.05, .88)), [.020, .004]), .005), (E_((.07, -.055, .50), (.095, .085, .115)), .005), (C_(q((-.02, -.10, .385), (.07, -.12, .375), (.16, -.10, .385)), [.013] * 3), .005), (E_((-.315, -.105, .745), (.013, .010, .013)), .004)]
        else:
            F = [(C_(q((-.06, 0, .36), (.08, 0, .34), (.20, 0, .38)), [.115, .120, .070]), .04), (C_(q((-.12, -.03, .42), (-.21, -.05, .53), (-.17, -.05, .66), (-.22, -.05, .74)), [.075, .046, .036, .042]), .03), (C_(q((-.24, -.06, .74), (-.34, -.06, .70)), [.028, .006]), .01), (C_(q((-.02, -.03, .26), (-.03, -.04, .12), (-.02, -.04, .03)), [.030, .018, .018]), .01), (C_(q((.06, .0, .26), (.07, .0, .12), (.08, .0, .03)), [.030, .018, .018]), .01)] + [(C_(q((.20, -.02, .38), (.34, -.03 - .01 * i, .38 + .06 * i), (.42 - .02 * i, -.04, .50 + .11 * i), (.36 - .04 * i, -.04, .62 + .12 * i)), [.036, .034, .036, .008]), .008) for i in range(3)] + [(C_(q((-.21, -.05, .77), (-.15, -.05, .85), (-.17, -.05, .92)), [.022, .018, .004]), .008)]
            X = [(E_((.05 + .035 * i, -.095 + .004 * i, .42 - .045 * i), (.120 - .015 * i, .035, .026)), .005) for i in range(4)] + [(E_((-.245, -.09, .755), (.012, .010, .012)), .004)]
        f, h = D.U(F, .03), D.U(X, .012); fn = lambda p: np.maximum(D.smin(f(p * A2((1, 1.5, 1)).astype(np.float32)), h(p * A2((1, 1.5, 1)).astype(np.float32)), .010) / 1.2, p[:, 1] - .01)
        p = D.mesh(fn, (-.62, -.22, -.03), (.56, .04, .98), (.021, .040)[st.lod], 'limewash', (.25, .4)[st.lod]); n = normals(p); _C[key] = p.cp(c=p.c * (.34 + .66 * sstep(.0, -.085, p.v[:, 1]))[:, None] * (.72 + .28 * np.clip(-n[:, 1], 0, 1))[:, None])
    return _C[key].sc(s)
def lvpanel(st, x0, x1, z0, z1, kind=None, seed=0):
    """framed field of the gable: white line frame, dark ground, animal"""
    w, h = x1 - x0, z1 - z0; wh = np.array(st.pick((.90, .87, .81), (.48, .47, .41), (1, 1, 1))); o = [box(w, .03, h, 0, 'teakdark').tint(1.1).mv(0, .015, h / 2)]; off = np.array([(x0 * 1.7 + seed * .31) % 1, (z0 * 1.3 + seed * .17) % 1]) * .8; o.append(orientto(grid(np.array([[(-w / 2 + .03, -.004, .03), (-w / 2 + .03, -.004, h - .03)], [(w / 2 - .03, -.004, .03), (w / 2 - .03, -.004, h - .03)]]), 'scrollfield', np.array([[(0, 0), (0, h)], [(w, 0), (w, h)]]) + off), (0, -1, 0)).tint(.66)); t = .022
    if st.lod < 2: o += [box(w - .05, .022, t, 0, 'limewash').tint(wh).mv(0, -.008, z) for z in (.035, h - .035)] + [box(t, .022, h - .05, 0, 'limewash').tint(wh).mv(x, -.008, h / 2) for x in (-w / 2 + .035, w / 2 - .035)]
    if kind and st.lod < 2: s = min(w * .95, h * 1.25) * .66; o.append(box(min(w * .80, s * 1.15), .035, .026, 0, 'limewash').tint(wh * .55).mv(0, -.012, h * .155)); o.append(animal(st, kind, s).tint(wh * st.pick(.92, .92, 1)).mv(0, -.004, h * .155 + .010).sc(-1 if seed % 2 else 1, 1, 1))
    return join(o).mv((x0 + x1) / 2, 0, z0)
def doublearch(st, x0, x1, z0, z1, zs, m='woodcarve', tint=(.5, .45, .42)):
    """dark carved board with two pointed arches cut out and a drop between them"""
    n = (17, 9, 5)[st.lod]; xm = (x0 + x1) / 2; o = []; t = np.linspace(0, 1, n)
    for a, b in ((x0, xm), (xm, x1)):
        x = a + (b - a) * t; q = np.abs(2 * t - 1); lo = zs + (z1 - .30 - zs) * (1 - q ** 2.6) ** .5; lo[[0, -1]] = zs - .02; lo = np.minimum(lo + .05 * np.exp(-(q / .10) ** 2), z1 - .1); P = lambda y: np.stack([np.c_[x, np.full(n, y), lo], np.c_[x, np.full(n, y), np.full(n, z1)]], 1); o += [orientto(grid(P(-.04), m, P(0)[..., [0, 2]]), (0, -1, 0)), orientto(grid(P(.04), m, P(0)[..., [0, 2]]), (0, 1, 0))]
        g = grid(np.stack([np.c_[x, np.full(n, y), lo] for y in (-.04, .04)], 1), 'teakdark'); o.append(orientto(g, (0, 0, -1)))
        if st.lod < 2: o.append(orient(sweep(np.c_[x, np.full(n, -.05), lo + .02], rect(.03, .03, .004), 'limewash', up=(0, -1, 0))).tint(st.pick((1.1, 1.0, .95), .9, 2)))
    return join(o).tint(tint)
def lvnaga(st, s=1):
    """white naga on the cheek of the stair, measured in the photo lv_side: plume on the curled tail, scaly body along the wall, down over its end with long fins, breast pushed forward, neck back and up in a long S, head with open jaws and a serrated flame crest"""
    key = ('lvn', st.k, st.lod)
    if key not in _C:
        lod = st.lod; col = np.array(st.pick((.80, .82, .90), (.32, .33, .33), (1, 1, 1))); sc_ = np.array(st.pick((1.06, 1.16, 1.36), (.44, .455, .50), (1, 1, 1))); W = A2((-1.35, 1.92, .045), (-1.10, 1.93, .075), (-.86, 1.80, .10), (-.84, 1.62, .125), (-1.02, 1.50, .14), (-1.35, 1.47, .155), (-2.0, 1.50, .165), (-2.6, 1.54, .185), (-3.0, 1.48, .20), (-3.40, 1.20, .225), (-3.72, .80, .25), (-4.05, .50, .29), (-4.45, .42, .335), (-4.78, .52, .365), (-4.92, .80, .345), (-4.84, 1.10, .275), (-4.70, 1.34, .222), (-4.65, 1.56, .200), (-4.71, 1.76, .185))
        q = catmull(np.c_[W[:, 0], W[:, 1], W[:, 2]], 9); d = np.r_[0, np.linalg.norm(np.diff(q[:, :2], axis=0), axis=1).cumsum()]; w = np.r_[0, np.cumsum(np.diff(d) / (q[1:, 2] + q[:-1, 2]) * 2 + .6 * np.diff(d))]; n = (118, 46, 20)[lod]; u = np.interp(np.linspace(0, w[-1], n), w, d); Y, Z, R = [np.interp(u, d, q[:, i]) for i in range(3)]; P = np.c_[Y * 0, Y, Z]; T = np.gradient(P, axis=0); T = T / np.linalg.norm(T, axis=1)[:, None]; Up = np.c_[T[:, 0] * 0, -T[:, 2], T[:, 1]]; Up = Up * np.where((T[:, 1] < 0), -1, 1)[:, None]
        Up = np.stack([T[:, 0], T[:, 2], -T[:, 1]], 1)                         # away from the belly: up on the wall, back on the neck
        k = (20, 10, 6)[lod]; a = 2 * np.pi * np.arange(k) / k; x = np.cos(a)[None] * R[:, None] * 1.08; h = np.sin(a)[None] * R[:, None]; V = P[:, None] + x[..., None] * A2((1, 0, 0))[0] + h[..., None] * Up[:, None]; a2 = np.arange(k + 1) / k; us = np.r_[0, np.cumsum(np.diff(u) / (R[1:] + R[:-1]) * 2)] / (2 * np.pi) * 24 * .12; uv = np.stack([np.broadcast_to(us[:, None], (n, k + 1)), np.broadcast_to(-a2[None] * 2.88, (n, k + 1))], -1) / 1.3
        g = orient(grid(V, 'nagascale', uv, wv=True)); o = [g.tint(sc_)]; at = lambda t: [np.interp(t * u[-1], u, c_) for c_ in (P[:, 1], P[:, 2], R, T[:, 1], T[:, 2], Up[:, 1], Up[:, 2])]
        if lod < 2:                                                            # comb down the back, long fins on the slope; plates down breast and neck
            for t in np.linspace(.13, .965, (34, 15)[lod]):
                y, z, r_, ty, tz, uy, uz = at(t); big = math.exp(-((t - .50) / .10) ** 2); L = .13 + .30 * big + .05 * (t > .8); lf = leaf(L, .10 + .10 * big, .045, 'limewash', .35, .9, 6); th = math.radians(38 + 24 * big); tip = np.array([0, uy * math.cos(th) - ty * math.sin(th), uz * math.cos(th) - tz * math.sin(th)]); fw = np.array([0, tip[2], -tip[1]]); fw = fw * np.sign(fw[1] * -ty + fw[2] * -tz + 1e-9); o.append(arr(lf, np.stack([fw, np.cross(tip, fw), tip], 1)[None], np.array([[0, y + uy * r_ * .92, z + uz * r_ * .92]]), None, col[None] * .95))
            pl = prism(A2((.03, -.052), (-.030, -.054), (-.052, -.036), (-.042, -.010), (-.008, .058), (.03, .058)), 1., 0, 'limewash').rot('z', 90); st_ = (.0165, .030)[lod]
            for t in np.arange(.735, .985, st_): y, z, r_, ty, tz, uy, uz = at(t); f_ = np.array([-uy, -uz]); o.append(pl.sc(r_ * (1.22 - .12 * math.cos(t * 40)), 1, 1. + 1.1 * (t < .86)).rot('x', math.degrees(math.atan2(-f_[1], -f_[0]))).mv(0, y + f_[0] * r_ * .965, z + f_[1] * r_ * .965).tint(col * (1.0 + .07 * math.sin(t * 900))))
        F = [(D.ell((0, -.05, .12), (.150, .21, .155)), .05), (D.chain([(0, .06, -.30), (0, .03, .0)], [.200, .160]), .06), (D.chain([(0, -.14, .15), (0, -.36, .135), (0, -.55, .20), (0, -.63, .33)], [.138, .102, .072, .020], ((0, 0, 1), 1.2)), .05), (D.chain([(0, -.06, -.07), (0, -.30, -.165), (0, -.47, -.185), (0, -.55, -.12)], [.115, .074, .048, .016], ((0, 0, 1), 1.25)), .04), (D.chain([(0, -.44, -.21), (0, -.47, -.31), (0, -.41, -.40)], [.030, .022, .005]), .02)]
        X2 = [(D.chain([(.070, -.36, .235), (.132, -.18, .285), (.165, .05, .34)], [.026, .038, .012]), .015), (D.ell((.112, -.195, .195), (.046, .056, .044)), .012), (D.ell((.046, -.555, .265), (.030, .036, .030)), .015), (D.chain([(.128, -.04, .02), (.108, -.32, .045), (.062, -.54, .115)], [.022, .021, .014]), .012), (D.chain([(.112, -.06, -.06), (.084, -.32, -.125), (.045, -.50, -.155)], [.018, .018, .012]), .012)]; f, hh, cut = D.U(F, .04), D.U(X2, .02), D.chain([(0, -.05, -.015), (0, -.32, -.035), (0, -.64, .0)], [.020, .062, .098], ((1, 0, 0), .5))
        def gg(p): q = np.stack([np.abs(p[:, 0]), p[:, 1], p[:, 2]], 1); d = D.smin(f(p), hh(q), .018); return -D.smin(-d, cut(p), .012)
        hd = [D.mesh(gg, (-.30, -.70, -.46), (.30, .30, .46), (.025, .044, .08)[lod], 'limewash', .15).tint(col)]; H_ = lambda pts, rr, fl=.42, nn=8: horn(np.array(pts, float), np.array(rr), 'limewash', fl, nn).tint(col); ext = H_([(0, 0, 0), (0, 0, 1)], [.2, .2]); wide = np.ptp(ext.v[:, 0]) > np.ptp(ext.v[:, 1]); H2 = lambda pts, rr, nn=8: orient(sweep(catmull(np.array(pts, float), (5, 3, 2)[lod]), circ(1, (nn, 5, 4)[lod]), 'limewash', up=(1, 0, 0), scale=(lambda rq: np.stack([rq, rq * .40] if not wide else [rq * .40, rq], 1))(np.interp(np.linspace(0, 1, len(catmull(np.array(pts, float), (5, 3, 2)[lod]))), np.linspace(0, 1, len(rr)), rr)))).tint(col)
        hd.append(H2([(0, .02, .20), (0, .11, .48), (0, .07, .76), (0, .0, .98), (0, .05, 1.24)], [.17, .14, .090, .046, .004]))
        for pts in ([(0, -.10, .26), (0, -.21, .40), (0, -.16, .56)], [(0, -.03, .42), (0, -.13, .57), (0, -.08, .73)], [(0, .0, .60), (0, -.075, .74), (0, -.03, .88)], [(0, .12, .20), (0, .28, .30), (0, .32, .48)], [(0, .17, .38), (0, .30, .50), (0, .29, .68)], [(0, .15, .56), (0, .24, .69), (0, .21, .85)], [(0, .08, .76), (0, .15, .88), (0, .12, 1.0)]) if lod < 2 else (): hd.append(H2(pts, [.085, .056, .004]))
        for q_ in (-1, 1) if lod < 2 else ():
            hd += [H2([(q_ * a_, b_, c_) for a_, b_, c_ in pts], [.075, .055, .004]) for pts in ([(.11, .02, .05), (.20, .17, .11), (.23, .32, .27)], [(.11, .05, -.08), (.20, .22, -.06), (.24, .37, .06)], [(.10, .05, -.21), (.17, .20, -.21), (.20, .33, -.10)])]
            hd += [lathe([(.036, 0), (.031, .014), (.001, .026)], 10, 'steel', cap=False).tint((.12, .11, .10)).rot('x', 90).rot('z', q_ * 62).mv(q_ * .147, -.215, .198)]
            if lod == 0: hd += [horn(np.array([(q_ * x_, y_, z_), (q_ * x_, y_ - .008, z_ - .055 * k_)]), np.array([.017, .002]), 'limewash', 1., 5).tint(1.05) for x_, y_, z_, k_ in ((.095, -.20, .05, 1), (.088, -.30, .055, 1), (.075, -.40, .075, 1), (.052, -.50, .10, 2.0), (.082, -.24, -.10, -1), (.066, -.34, -.12, -1), (.042, -.45, -.135, -1.8))]
        o.append(join(hd).mv(0, P[-1, 1] - .02, P[-1, 2] + .22)); tb = P[0]
        o += [H2([(0, tb[1] + y0, tb[2] + z0) for y0, z0 in pts], rr) for pts, rr in (([(.10, -.02), (-.05, .14), (-.12, .34), (-.04, .56), (-.12, .84)], [.09, .115, .085, .045, .004]), ([(-.06, .08), (-.20, .20), (-.20, .36)], [.07, .05, .004]), ([(-.10, .26), (-.21, .38), (-.18, .54)], [.06, .04, .004]), ([(.03, .16), (.12, .28), (.08, .46)], [.06, .045, .004]), ([(-.01, .38), (.07, .48), (.03, .64)], [.05, .036, .004]))[:5 if lod < 2 else 1]]
        p = join(o); v = p.v; nn = normals(p); lo = np.clip(-nn[:, 2], 0, 1); rn = vnoise(v * [1, 1, .16], 6.5, 7, 3); n_ = vnoise(v * [1, 1, .5], 2.4, 8, 3)
        kk = .26 * sstep(.1, .55, n_ + .4 * sstep(.7, .1, v[:, 2])) + .10 * lo if st.k != 'H' else np.clip(.80 * sstep(-.12, .30, rn + .25 * n_ + .18 * np.clip(nn[:, 2], 0, 1)) + .25 * sstep(.6, .1, v[:, 2]) + .15 * lo, 0, .9); _C[key] = p.cp(c=p.c * (1 - kk)[:, None])
    p = _C[key]; return (p if s > 0 else p.sc(-1, 1, 1)).mv(s * 2.10, 0, 0)
def lvpost(st, H=4.05):
    """white carved post on a pedestal: flat board with a chain of scrolls, knobs down both edges, leaf crown, two small nagas and a heart at the foot; beside it a black pole with a lotus top"""
    lod = st.lod; wh = np.array(st.pick((.80, .81, .87), (.52, .51, .47), (1, 1, 1))); w = .30; z0 = .62; o = [box(.62, .52, .16, .02, 'oldbrick', base=True), box(.52, .42, .06, .015, 'oldbrick').mv(0, 0, .19), box(w * .72, .06, H - z0 - .25, .008, 'limewash', base=True).tint(wh * .42).mv(0, 0, z0)]
    for s in (-1, 1): o.append(box(.045, .10, H - z0 - .25, .012, 'limewash', base=True).tint(wh).mv(s * w * .40, 0, z0))
    if lod < 2:
        n = int((H - z0 - .4) / .21); vs = {h: volute(.095, h, 1.2, .24, .5, 14, 2 if lod == 0 else 0, 'limewash', max(lod, 0)) for h in (1, -1)}; f = []
        for i in range(n): z = z0 + .13 + i * .21; f += [vs[1 if i % 2 else -1].mv(0, -.035, z)]
        o.append((join(f) + join(f).rot('z', 180)).tint(wh)); kn = lathe([(.012, 0), (.030, .02), (.036, .05), (.020, .075), (.028, .09), (.002, .115)], (8, 5)[lod], 'limewash', cap=False); m = int((H - z0 - .45) / .135); o.append(join([kn.rot('y', s * 90).mv(s * (w * .40 + .02), 0, z0 + .16 + .135 * i) for i in range(m) for s in (-1, 1)]).tint(wh * .96))
        o += [leaf(.42, .34, .08, 'limewash', 0, .8, 9).mv(0, 0, H - .30).tint(wh)] + [leaf(.26, .16, .07, 'limewash', s * .3, .8, 6).rot('y', s * 42).mv(s * .10, 0, H - .32).tint(wh) for s in (-1, 1)] + [leaf(.40, .34, .10, 'limewash', 0, .55, 9).sc(1, 1, -1).mv(0, 0, .62).tint(wh)]
        for s in (-1, 1): o += [horn(np.array([(s * .08, 0, .66), (s * .20, -.01, .58), (s * .30, -.02, .66), (s * .30, -.02, .82), (s * .38, -.02, .92)]), np.array([.05, .06, .055, .045, .02]), 'limewash', .8, 8).tint(wh), horn(np.array([(s * .29, -.02, .84), (s * .24, -.02, .98), (s * .28, -.02, 1.12)]), np.array([.045, .03, .004]), 'limewash', .7, 6).tint(wh)]
    p = cyl(.075, .06, H + .32, st.n(12, 6), 0, 'teakdark').mv(-.02, .24, .0) + lathe([(.06, 0), (.10, .03), (.085, .12), (.11, .20), (.10, .24), (.05, .26), (.045, .30), (.085, .36), (.075, .44), (.02, .54), (.002, .60)], st.n(14, 6), 'limewash').tint(wh).mv(-.02, .24, H + .30); return join(o) + p
def lantern(st, r=.15):
    """pierced clay lantern with a pointed lid"""
    o = [lathe([(r * .55, 0), (r * .95, r * .5), (r, r * .95), (r * .92, r * 1.3), (r * 1.02, r * 1.36), (r * .74, r * 1.75), (r * .34, r * 2.15), (r * .16, r * 2.35), (r * .20, r * 2.45), (.002, r * 2.8)], st.n(18, 7), 'clayjar' if 'clayjar' in MATS else 'laterite', cap=False).tint(st.pick((1.1, .72, .55), .6, 1))]
    if st.lod == 0:
        for z, n, q in ((r * .95, 8, .055), (r * 1.72, 6, .040)): o += [ngon(np.array([(-q, 0, -q), (q, 0, -q), (0, 0, q)]), 'steel').tint((.05, .04, .03)).mv(0, -r * (1.015 if z < r else .775), z).rot('z', 360 * i / n) for i in range(n)]
    return join(o)
@asset('WatLokMoli_Viharn', 'Old City', 'วิหารวัดโลกโมฬี')
def lokmoliv(st):
    lod = st.lod; o = []; g = np.random.default_rng(63); wood = np.array(st.pick((.95, .84, .78), (.72, .74, .68), (1, 1, 1))); wh = np.array(st.pick((.93, .90, .84), (.50, .49, .43), (1, 1, 1))); tl = st.pick((.19, .42, 1.08), (.34, .55, .90), (1, 1, 1)); pink = st.pick((.40, .245, .245), (.36, .34, .32), (1, 1, 1)); zf = 1.22; m2 = lambda p: p + p.sc(-1, 1, 1)
    # plinth
    red = np.array(st.pick((.54, .52, .58), (.62, .64, .60), (1, 1, 1))); pl = lambda x, y0, y1: A2((x, y0), (x, y1), (-x, y1), (-x, y0)); pf = [(.42, 0, .5), (.42, .16, .3), (.34, .18, .3), (.34, .30, .2), (.22, .36, .25), (.22, .44, .2), (.12, .46, .2), (.12, .80, .1), (.20, .83, .15), (.20, .92, .2), (.30, .95, .2), (.30, 1.06, .3), (.38, 1.08, .3), (.38, 1.19, .6), (.30, 1.22, .7)]
    for i, (hx, y0, y1) in enumerate(((4.45, -.05, 4.95), (4.85, 4.80, 9.95), (4.90, 9.80, 17.6), (4.75, 17.4, 20.0))): o.append(wall(st, pl(hx + .004 * i, y0, y1), [(a, z - .004 * i, d) for a, z, d in pf], .5, 'brickwall' if 'brickwall' in MATS else 'oldbrick', .012, 130 + i, st.pick(.05, .9, 0), red, tone=.14)); o.append(orientto(grid(np.array([[(-hx - .3, y0 - .3, zf - .004 * i), (-hx - .3, y1 + .3, zf - .004 * i)], [(hx + .3, y0 - .3, zf - .004 * i), (hx + .3, y1 + .3, zf - .004 * i)]]), 'oldbrick'), (0, 0, 1)).tint(red * .62))
    # roofs
    for i, (y0, y1, dz, dw) in enumerate(LVS):
        U, V = slopecv(LVU, 2.78, dw, dz), slopecv(LVL, 5.90, dw, dz); q = []
        for j, cv in enumerate((U, V)):
            q += [clay(st, cv, y0 + .10, y1 - .06, seed=i * 4 + j, tint=np.array(tl) * (1.10 if j else 1.)), soffit(cv, y0 + .12, y1 - .08, .09, 'teakdark', wood * .8)]
            vp = lambda y, h: np.c_[cv[:, 0], np.full(len(cv), y), cv[:, 1] + h]; e = cv[-1]
            for y in ((y0 + .06, y1 - .02) if i < 3 else (y1 - .06, y0 + .06)): q.append(orient(sweep(vp(y, .035)[::(1, 2, 5)[lod]] if lod else vp(y, .035), rect(.17, .085, .02), 'limewash', up=(0, 0, 1))).tint(pink))
            q += [box(.06, y1 - y0 - .1, .13, .01, 'teakdark').tint(wood).mv(e[0] - .02, (y0 + y1) / 2, e[1] - .10)]
            if lod == 0: q += [beam_ for beam_ in [box(.10, y1 - y0 - .3, .12, .01, 'teakdark').tint(wood).mv(np.interp(s, np.linspace(0, 1, len(cv)), cv[:, 0]), (y0 + y1) / 2, np.interp(s, np.linspace(0, 1, len(cv)), cv[:, 1]) - .17) for s in (.25, .5, .75)]]
            f = lvbarge(st, cv, i * 2 + j).mv(0, y0 + .02, 0); q.append(f)
            if i == 3: q.append(lvbarge(st, cv, 9 + j).sc(1, -1, 1).mv(0, y1 - .02, 0))
            fl = lvflame(st, .80 if j == 0 else .72); q.append(fl.mv(e[0] + .10, y0 + .04, e[1] - .06)); q.append(fl.mv(e[0] + .10, y1 - .04, e[1] - .06)) if i >= 2 else None
        # black slit between the tiers: upright boards
        xs = V[0][0]; zt = np.interp(xs, U[:, 0], U[:, 1]); q.append(box(.05, y1 - y0 - .5, zt - V[0][1] + .12, 0, 'teakdark').tint(.55).mv(xs - .02, (y0 + y1) / 2 + .1, (zt + V[0][1]) / 2)); o.append(m2(join(q)))
        za = U[0][1]; o.append(orient(sweep(np.array([(0, y0 + .02, za + .06), (0, (y0 + y1) / 2, za + .045), (0, y1 - .02, za + .06)]), rect(.20, .22, .05), 'limewash', up=(0, 0, 1))).tint(pink)); o.append(lvchofa(st, 2.15 if i < 3 else 1.5).mv(0, y0 + .04, za + .12))
        if i == 2: o.append(lvchofa(st, 1.5).rot('z', 180).mv(0, y1 - .05, za + .12))
        if i == 3: o.append(lvchofa(st, 1.4).rot('z', 180).mv(0, y1 - .05, za + .12))
    # little tiered parasols on the middle ridge
    zr = LVU[0][1] + 2.08 + .14; o += [canopy(st, h, h * .16, 'gilt', 4).tint(st.pick((1.0, .52, .42), (.5, .4, .35), 1)).mv(0, y, zr - .05) for y, h in ((13.7, 1.05), (13.35, .72), (14.05, .72), (13.05, .48), (14.35, .48))] if lod < 2 else []
    # side walls and end walls, every section a little wider; posts, boards, small shuttered windows
    wl = np.array(st.pick((.52, .42, .36), (.55, .55, .50), (1, 1, 1)))
    def undroof(i, x): q = slopecv(LVL, 5.9, LVS[i][3], LVS[i][2]); return float(np.interp(x, q[:, 0], q[:, 1])) - .16   # wall tops end below the tiles
    for i, (hx, y0, y1) in enumerate(((4.38, 0., 4.9), (4.76, 4.85, 9.9), (4.80, 9.85, 17.5), (4.66, 17.45, 20.0))):
        zt = undroof(i, hx + .09)
        W_ = y1 - y0; nb = max(2, round(W_ / 1.55)); bw = W_ / nb; q = []
        for b in range(nb + 1): q.append(box(.17, .17, zt - zf, .012, 'teak', base=True).tint(wl * .62).mv(0, y0 + b * bw, zf))
        for b in range(nb):
            y = y0 + (b + .5) * bw; q.append(box(.06, bw - .15, zt - zf, 0, 'teakdark', base=True).tint(wl * 1.25).mv(-.02, y, zf))
            if lod < 2:
                wz = zf + .30; wh_ = 1.05; q += [box(.05, bw - .20, .14, .01, 'teak').tint(wl * .8).mv(.04, y, z) for z in (zf + .10, zf + 1.55, zt - .15)]; op = (i + b) % 3 != 1
                if op: q += [box(.05, .62, wh_, .0, 'teakdark').tint(.35).mv(.012, y, wz + wh_ / 2)] + [lathe([(.018, 0), (.026, .1), (.018, .2), (.028, .5), (.018, .8), (.026, .9), (.018, 1.)], (7, 4)[lod], 'teak', cap=False).sc(1, 1, wh_).tint(wl * 1.05).mv(.045, y + dy, wz) for dy in np.linspace(-.24, .24, 5)] + [box(.05, .06, wh_ + .1, .008, 'teak').tint(wl * .75).mv(.05, y + s * .34, wz + wh_ / 2) for s in (-1, 1)] + [box(.055, .76, .06, .008, 'teak').tint(wl * .75).mv(.052, y, z) for z in (wz, wz + wh_)]
                else: q += [box(.035, (bw - .34) / 2, 1.18, .008, 'teak').tint(wl * (.72 + .1 * g.random())).mv(.035, y + s * (bw - .28) / 4, zf + .90) for s in (-1, 1)]
        q = join(q).mv(hx, 0, 0); o.append(m2(q))
        if i == 3:
            for cvn, j in ((LVU, 0), (LVL, 1)):
                q_ = slopecv(cvn, (2.78, 5.9)[j], LVS[2][3], LVS[2][2])[::3] - [0, .12]; q_ = q_ if j == 0 else q_[q_[:, 0] < 4.8]; bt = 5.0 + LVS[2][2] if j == 0 else 3.2; G = np.r_[q_, [(q_[-1, 0], bt), (0., bt) if j == 0 else (q_[0, 0], bt)]]; f = orientto(ngon(np.c_[G[:, 0], np.full(len(G), LVS[2][1] - .30 - .02 * j), G[:, 1]], 'teakdark'), (0, 1, 0)).tint(wood * .9); o.append(m2(f))
        if i: yb = LVS[i][0] + 1.05; zz = LVU[0][1] + LVS[i][2]; ga = np.r_[slopecv(LVU, 2.78, LVS[i][3], LVS[i][2])[::3] - [0, .12], [(2.2, 5.0 + LVS[i][2])]]; G = np.r_[ga, (ga * [-1, 1])[::-1]]; o.append(orientto(ngon(np.c_[G[:, 0], np.full(len(G), yb), G[:, 1]], 'teakdark'), (0, -1, 0)).tint(wood * 1.1)); lw = np.r_[slopecv(LVL, 5.9, LVS[i][3], LVS[i][2])[::3] - [0, .10]]; k = lw[:, 0] < hx; lw = np.r_[lw[k], [(hx, np.interp(hx, lw[:, 0], lw[:, 1])), (hx, 2.2), (lw[0, 0], 2.2)]]; f = orientto(ngon(np.c_[lw[:, 0], np.full(len(lw), y0 + .02), lw[:, 1]], 'teakdark'), (0, -1, 0)).tint(wood * 1.1); o.append(m2(f) if False else f + orientto(f.sc(-1, 1, 1), (0, -1, 0)))
    # rear wall
    yb = 19.98; dz = LVS[3][2]; ga = slopecv(LVU, 2.78, .3, dz)[::3] - [0, .1]; lw = slopecv(LVL, 5.9, .3, dz)[::3] - [0, .1]; k = lw[:, 0] < 4.66; pr = np.r_[ga[ga[:, 0] < 2.1], [(2.1, 5.0 + dz)], lw[k], [(4.66, np.interp(4.66, lw[:, 0], lw[:, 1])), (4.66, zf)]]; G = np.r_[pr, (pr * [-1, 1])[::-1]]; o.append(orientto(ngon(np.c_[G[:, 0], np.full(len(G), yb), G[:, 1]], 'teak'), (0, 1, 0)).tint(wl * .6)); o += [box(9.4, .08, .14, .01, 'teak').tint(wl * .8).mv(0, yb + .05, z) for z in (zf + .1, 2.6, 4.2)] + [box(.16, .10, z - zf, .01, 'teak', base=True).tint(wl * .7).mv(x, yb + .06, zf) for x, z in ((-4.5, 3.6), (4.5, 3.6), (-2.0, 5.2), (2.0, 5.2), (0, 9.2))]
    # inside: floor is the plinth, a dark cross wall with a gilt door behind the porch
    ga = slopecv(LVU, 2.78, LVS[0][3], LVS[0][2])[::3] - [0, .16]; lw = slopecv(LVL, 5.9, LVS[0][3], LVS[0][2])[::3] - [0, .16]; k = lw[:, 0] < 4.3; pr = np.r_[ga[ga[:, 0] < 2.1], [(2.1, 5.0 + LVS[0][2])], lw[k], [(4.3, np.interp(4.3, lw[:, 0], lw[:, 1])), (4.3, zf)]]; G = np.r_[pr, (pr * [-1, 1])[::-1]]; o.append(orientto(ngon(np.c_[G[:, 0], np.full(len(G), 4.7), G[:, 1]], 'teakdark'), (0, -1, 0)).tint(st.pick(.42, .5, .8))); o.append(orientto(grid(np.array([[(-4.3, .05, 5.4), (-4.3, 4.7, 5.4)], [(4.3, .05, 5.4), (4.3, 4.7, 5.4)]]), 'teakdark'), (0, 0, -1)).tint(.7)) if False else None
    from .b_temple1 import doorleaves
    o += [box(1.5, .06, 2.5, .01, 'lacquer', base=True).tint(st.pick((.10, .08, .08), (.12, .11, .10), (.75, .7, .7))).mv(0, 4.70, zf), doorleaves(st, 1.52, 2.50, (9, 5), 4.60, st.pick((.80, .74, .70), (.8, .8, .76), 1)).mv(0, 0, zf + .01), box(1.9, .14, .16, .02, 'gilt').tint(st.pick(.30, .4, .75)).mv(0, 4.64, zf + 2.58)] + [box(.14, .14, 2.6, .02, 'gilt', base=True).tint(st.pick(.30, .4, .75)).mv(s * .85, 4.64, zf) for s in (-1, 1)]
    # front: columns
    big, sm = lvcolumn(st, 5.78 - zf - .34, .325), lvcolumn(st, 2.80 - zf, .20, .42); o += [box(.80, .80, .34, .02, 'brickwall' if 'brickwall' in MATS else 'oldbrick', base=True).tint(red * .85).mv(s * 1.62, 0, zf) for s in (-1, 1)] + [big.mv(s * 1.62, 0, zf + .34) for s in (-1, 1)] + [sm.mv(s * 4.38, -.02, zf) for s in (-1, 1)]
    if lod < 2: o += [big.sc(.8, .8, 1).mv(s * 1.62, 2.4, zf + .34) for s in (-1, 1)]
    ub = slopecv(LVU, 2.78, 0, 0) - [0, .16]; xr = lambda z: np.interp(-z, -ub[:, 1], ub[:, 0]); G = np.r_[ub[ub[:, 1] > 4.98], [(ub[ub[:, 1] > 4.98][-1, 0], 4.2)]]; G = np.r_[G, (G * [-1, 1])[::-1]]; o.append(orientto(ngon(np.c_[G[:, 0], np.full(len(G), .05), G[:, 1]], 'teakdark'), (0, -1, 0)).tint(wood * 1.05)); o.append(orientto(ngon(np.c_[G[:, 0], np.full(len(G), .09), G[:, 1]], 'teakdark'), (0, 1, 0)).tint(wood))
    def beam_(x0, x1, z, h, m='whiteband', y=-.03): q = box(x1 - x0, .10, h, .008, 'teakdark').tint(wood).mv((x0 + x1) / 2, y + .02, z); f = np.array([[(x0, y - .036, z - h / 2), (x0, y - .036, z + h / 2)], [(x1, y - .036, z - h / 2), (x1, y - .036, z + h / 2)]]); uv_ = np.array([[(x0, .25 if h > .3 else 0), (x0, .5 if h > .3 else .25)], [(x1, .25 if h > .3 else 0), (x1, .5 if h > .3 else .25)]]) * [.25 / h, 1]; return q + orientto(grid(f, m, uv_), (0, -1, 0)).tint(1.05)
    kinds = ('elephant', 'lion', 'horse', 'bird'); c0 = 1.36
    o += [beam_(-c0, c0, 4.31, .20), beam_(-c0, c0, 5.43, .38), beam_(-1.9, 1.9, 6.37, .20), beam_(-1.3, 1.3, 7.05, .14), beam_(-.95, .95, 7.84, .12)]
    for x0, x1, z0, z1, n, pw in ((-c0, c0, 4.42, 5.22, 3, .16), (-1.75, 1.75, 5.66, 6.25, 4, .14), (-1.12, 1.12, 6.50, 6.96, 3, .12), (-.78, .78, 7.14, 7.76, 1, .20)):
        w = (x1 - x0 - pw * (n + 1)) / n
        for j in range(n): a = x0 + pw + j * (w + pw); o.append(lvpanel(st, a, a + w, z0, z1, kinds[(j + int(z0 * 3)) % 4], j).mv(0, .02, 0))
        for j in range(n + 1): o.append(box(pw * .8, .08, z1 - z0, .008, 'whitestencil').mv(x0 + pw / 2 + j * (w + pw), 0, (z0 + z1) / 2)); o.append(box(pw * .30, .02, (z1 - z0) * .5, .004, 'mirrorblue').tint(3.).mv(x0 + pw / 2 + j * (w + pw), -.05, (z0 + z1) / 2)) if lod == 0 else None
    o.append(doublearch(st, -1.32, 1.32, 3.3, 4.22, 3.08)); o += [box(.05, .05, 2.0, .01, 'teakdark', base=True).tint(.8).mv(s * 1.28, 0, zf) for s in (-1, 1)]
    # front: side bays
    lb = slopecv(LVL, 5.9, 0, 0) - [0, .14]; xl = lambda z: float(np.interp(-z, -lb[:, 1], lb[:, 0])); zl = lambda x: float(np.interp(x, lb[:, 0], lb[:, 1])); q = []
    G = np.r_[lb[(lb[:, 0] > 1.9) & (lb[:, 0] < 4.5)], [(4.5, zl(4.5)), (4.5, 2.45), (lb[0, 0], 2.45)]]; q.append(orientto(ngon(np.c_[G[:, 0], np.full(len(G), .05), G[:, 1]], 'teakdark'), (0, -1, 0)).tint(wood * 1.05)); q.append(orientto(ngon(np.c_[G[:, 0], np.full(len(G), .09), G[:, 1]], 'teakdark'), (0, 1, 0)).tint(wood))
    for z, h in ((2.62, .24), (3.38, .14), (4.10, .13)): q.append(beam_(1.95, min(xl(z + .05), 4.45), z, h))
    q += [lvpanel(st, 2.02, 2.95, 2.78, 3.28, 'horse', 1), lvpanel(st, 3.12, 3.72, 2.78, 3.20, 'bird', 0), lvpanel(st, 2.02, 2.42, 3.50, 4.0, 'lion', 0), lvpanel(st, 2.58, 3.05, 3.50, 3.92, 'elephant', 1), lvpanel(st, 2.0, 2.35, 4.2, 4.55, None)] + [box(.11, .08, .5, .008, 'whitestencil').mv(x, 0, z) for x, z in ((3.035, 3.0), (2.50, 3.72))]
    q += [box(2.35, .10, .09, .01, 'teak').tint((1.0, .55, .42)).mv(3.12, 0, z) for z in (1.32, 1.96)] if False else [box(2.35, .09, .08, .01, 'teak').tint(st.pick((1.1, .55, .40), .6, 1)).mv(3.12, 0, z) for z in (zf + .05, zf + .52, 2.46)]; q.append(box(2.3, .06, .42, 0, 'woodcarve').tint(st.pick((1.55, .62, .40), (.7, .6, .5), 1)).mv(3.12, .01, zf + .28)); bs = lathe([(.030, 0), (.040, .05), (.022, .10), (.036, .22), (.042, .36), (.024, .48), (.040, .55), (.024, .62), (.042, .74), (.036, .86), (.022, .92), (.036, 1.)], (9, 5, 4)[lod], 'teak', cap=False).sc(1, 1, .68).tint(st.pick((.95, .42, .32), (.5, .42, .36), 1)); q += [bs.mv(x, 0, zf + .56) for x in np.linspace(2.08, 4.12, (17, 17, 6)[lod])]
    # purlin heads with white outlines
    for x, z in ((.34, 8.08), (.74, 7.28), (1.20, 6.58), (1.88, 5.72), (2.04, 4.76), (2.66, 4.24), (3.44, 3.58), (4.22, 3.02)):
        q.append(box(.17, 1.16, .19, .012, 'teak').tint(wood * .72).mv(x - .02, -.52, z - .12))
        if lod < 2: q += [box(.17, .012, .022, 0, 'limewash').tint(wh).mv(x - .02, -1.105, z - .12 + a * .085) for a in (-1, 1)] + [box(.022, .012, .19, 0, 'limewash').tint(wh).mv(x - .02 + a * .074, -1.105, z - .12) for a in (-1, 1)]
    q = join(q); r_ = q.sc(-1, 1, 1); o += [q, r_]
    # stair, cheeks, nagas
    n = 8; h_, d_ = zf / n, 2.55 / n; o += [box(2.75, d_ + .03, h_ * (i + 1), .012, 'brickwall' if 'brickwall' in MATS else 'oldbrick', base=True).tint(red * (.80, .62, .60)).mv(0, -.42 - 2.55 + d_ * (i + .5) + .0, 0) for i in range(n)]
    ck = A2((-.32, 0), (-3.42, 0), (-3.42, .50), (-3.32, .86), (-3.08, 1.17), (-2.76, 1.31), (-.32, 1.33)); o += [wall(st, A2((s * 2.10 + .30, -3.3), (s * 2.10 + .30, -.30), (s * 2.10 - .30, -.30), (s * 2.10 - .30, -3.3)), [(0, 0, .5), (0, .62, .1)], .5, 'brickwall' if 'brickwall' in MATS else 'oldbrick', .008, 140, st.pick(0, .9, 0), red) for s in (-1, 1)]
    for s in (-1, 1): q = prism(ck[::-1] if False else ck, .56, .015, 'brickwall' if 'brickwall' in MATS else 'oldbrick').rot('z', 90); q = orient(q) if False else q; o.append(q.tint(red).mv(s * 2.10, 0, 0) if q.v[:, 1].min() < -3 else q.rot('z', 180).tint(red).mv(s * 2.10, 0, 0)); o.append(box(1.0, 1.66, .16, .02, 'oldbrick', base=True).tint(red).mv(s * 2.10, -4.42, 0)); o.append(lvnaga(st, s))
    # posts, lanterns
    o += [lvpost(st).mv(s * 3.32, -4.72, 0) for s in (-1, 1)]; pd = box(.46, .46, .30, .02, 'oldbrick', base=True).tint(red) + box(.54, .54, .07, .015, 'oldbrick').tint(red * .9).mv(0, 0, .33) + lantern(st).mv(0, 0, .36); o += [pd.mv(x, y, 0) for x, y in ((-1.62, -5.5), (1.62, -5.5), (2.72, -5.2), (-2.72, -5.2))]
    if st.k == 'H': o.append(nightlight(st, 'oldbrick', 'candle', 4).mv(.0, 4.2, zf + .001)); P = np.c_[g.uniform(-5, 5, 60), g.uniform(-.6, 20.6, 60), np.full(60, .0)]; P[:, 0] = np.sign(P[:, 0]) * (5.2 + .5 * g.random(60)); o.append(weeds(st, P, .45, 141, .4))
    o.append(under(A2((4.6, .1), (4.6, 19.8), (-4.6, 19.8), (-4.6, .1)))); p = join([q for q in o if q is not None]).mv(0, -9.0, 0); p = p.sc(1.3); return cared(st, p.uvm(1.3), 'jasmine', 1., .85, -14.53, .597, 9)
# <<< lvc
# >>> cvc
# ------------------------------------------------------------------ 5. Chiang Man, main viharn
# Photos (Wikimedia Commons, category Wihan, Wat Chiang Man): the sunny front and the south-east corner; two cameras fitted with 41 points, mean error 4 px.
# Built in fitted units, scaled by 1.2 (railing 1 m, eye of the photographers 1.7 m). Real sizes: 17.8 m wide over the eaves, 38 m long, ridge 14 m, floor 1 m. Front -Y.
#  very wide low front: roof in three steps on each side (steep top 60-40 degrees, two flatter steps of 35-30 degrees), red board under every eave
#  main roof .9 m higher from 4.5 m behind the front to the back; dark grey-brown clay tiles, pale lime lines on the ridges
#  every step ends in a gold naga: scaly body along the verge with a comb of fins, head turned up at the eave; slim gold chofa 2.4 m
#  gable filled with gold scrollwork on blue-green glass: a triangle, a band, a double cusped arch between two red-gold columns 4.7 m apart; the same work
#  on both side bays above a hanging fringe of gold leaves; red soffit with gold stencil
#  white porch and plinth, red balustrade with gold balusters on red pedestals (older photos show it white); three doors in frames of dark mirror glass, the
#  middle one with an arched top and spire; half-round stair of six pale steps with steel railings; white arches with a bronze bell and a tablet in front
#  white side wall with gold-shuttered windows in green-red glass frames, gold brackets, a side door with yellow handrails
# Colour: gold #d8b551, tiles #4c4844, red #a01e22, column #b4642f with gold lattice, stair #d9c79a, wall #ece8de
CVU = np.array([(0, 11.72), (.21, 11.44), (.56, 10.72), (1.08, 9.74), (1.52, 8.94), (1.95, 8.22), (2.39, 7.60), (2.74, 7.22)]); CVM = np.array([(2.36, 7.0), (2.99, 6.45), (3.68, 5.95), (4.38, 5.48), (4.99, 5.08), (5.34, 4.84)]); CVL = np.array([(4.92, 4.64), (5.59, 4.16), (6.28, 3.67), (6.85, 3.32), (7.42, 3.06)])
CVS = ((-.96, 4.60, 0.), (3.74, 27.40, .75), (26.6, 31.2, 0.))
def cvcurve(c, dz, n=20): q = catmull(np.c_[c, c[:, :1] * 0], 6)[:, :2]; q = resample(np.c_[q, q[:, :1] * 0], n)[:, :2]; return q + [0, dz]
GOLD = 'goldskin'; LACE = 'silverlace'
def cvhead(st, H=1.05):
    """gold naga at the eave: neck comes along +x, turns up, head looks outwards under a tall crest"""
    key = ('cvh', st.k, st.lod)
    if key not in _C:
        f2 = lambda k: ((0, 1, 0), k); q = [(D.chain([(-.40, 0, .16), (-.16, 0, .02), (.08, 0, .00), (.24, 0, .12), (.24, 0, .30), (.17, 0, .44)], [.120, .130, .135, .130, .115, .100], f2(1.25)), .05), (D.chain([(.17, 0, .48), (.31, 0, .53), (.43, 0, .60), (.45, 0, .68)], [.095, .065, .035, .008], f2(1.25)), .03), (D.chain([(.20, 0, .42), (.31, 0, .42), (.39, 0, .47)], [.060, .036, .008], f2(1.25)), .02), (D.chain([(.12, 0, .52), (.05, 0, .70), (.12, 0, .88), (.08, 0, 1.05), (.12, 0, 1.22)], [.10, .085, .060, .035, .006], f2(2.0)), .03)] + [(D.chain([(x, 0, z), (x + a, 0, z + b)], [.050, .006], f2(1.7)), .015) for x, z, a, b in ((.12, .30, -.17, .13), (.09, .44, -.17, .17), (.03, .62, -.14, .18), (.13, .80, .11, .15), (.03, .84, -.10, .17))]; h = D.U([(D.ell((.24, .085, .565), (.045, .035, .04)), .01)], .01); f = D.U(q, .025)
        def fn(p): return D.smin(f(p), h(np.stack([p[:, 0], np.abs(p[:, 1]), p[:, 2]], 1)), .012)
        _C[key] = boxuv(D.mesh(fn, (-.54, -.18, -.18), (.52, .18, 1.26), (.028, .046, .08)[st.lod], LACE, .35))
    return _C[key].sc(H / 1.25)
def nagabarge(st, cv, r=.115, head=1.02, tint=(1, 1, 1), seed=0, fine=True):
    """verge in the shape of a naga along cv on the +x side, axis in the plane y = 0"""
    lod = st.lod; n = (64 if fine else 40, 20, 8)[lod]; k = (12 if fine else 8, 7, 5)[lod]; q = resample(np.c_[cv[:, 0], cv[:, 0] * 0, cv[:, 1]], n); T = nz(np.gradient(q, axis=0)); N = np.stack([-T[:, 2], T[:, 1] * 0, T[:, 0]], 1); L = np.linalg.norm(np.diff(q, axis=0), axis=1).sum(); a = 2 * np.pi * np.arange(k) / k; b = K.scales(n, k, L, r * 1.2, .13) * .16 if lod == 0 and fine else np.zeros((n, k)); u = np.linspace(0, 1, n); rr = r * np.interp(u, [0, .06, .2, 1], [.55, .85, 1, 1])[:, None] * (1 + b); Y = np.array([0, 1., 0]); Q = q[:, None] + N[:, None] * (np.cos(a)[None] * rr * 1.12)[..., None] + Y * (np.sin(a)[None] * rr * .92)[..., None]; g = orient(grid(Q, LACE, np.stack(np.meshgrid(u * L, np.arange(k + 1) / k * .85, indexing='ij'), -1), wv=True)); o = [g.cp(c=np.clip(.80 + 1.5 * b, .5, 1.15).reshape(-1, 1) * np.ones(3)), ngon(Q[0], LACE) + ngon(Q[0], LACE, True)]
    if lod < 2:
        m = int(L / (.105 if lod == 0 and fine else .15 if lod == 0 else .22)); s = (np.arange(m) + .5) / m * (n - 1); I = lambda A: np.stack([np.interp(s, np.arange(n), A[:, j]) for j in range(3)], 1); p_, t_, n_ = I(q), nz(I(T)), nz(I(N)); lf = leaf(.20, .115, .035, LACE, .28, .85, 5 if lod == 0 and fine else 4).rot('z', 0); o.append(arr(lf, np.stack([t_, np.cross(n_, t_), n_], 2), p_ + n_ * r * .98)); lf = leaf(.105, .13, .03, LACE, 0, .8, 4).sc(1, 1, -1); o.append(arr(lf, np.stack([t_, np.cross(n_, t_), n_], 2), p_ - n_ * r * 1.0))
    e = q[-1]; h = cvhead(st, head).rot('y', 14); o.append(h.mv(e[0] + .26, 0, e[2] - .02)); p = join(o); return p.tint(tint)
def scrollfill(st, top, x0, x1, z0, z1, h=.30, y=-.02, m=GOLD, sym=True, seed=0, tint=(1, 1, 1)):
    """rows of gold scrolls between x0 and x1, below the line top(x); pairs look at each other"""
    if st.lod == 2: return Part()
    vs = {(s, k): volute(1., s, 1.25, .30, .55, 15 if st.lod == 0 else 9, 3 if st.lod == 0 else 0, m, st.lod) for s in (1, -1) for k in (0,)}; o = []; nr = max(1, round((z1 - z0) / h)); h = (z1 - z0) / nr; T, S, Rr = {1: [], -1: []}, {1: [], -1: []}, {1: [], -1: []}; g = np.random.default_rng(seed)
    for r in range(nr):
        z = z0 + h * (r + .5); w = x1 - x0; nc = max(1, round(w / (h * 1.02))); cw = w / nc
        for c in range(nc):
            x = x0 + cw * (c + .5)
            if top(x - cw * .35) < z + h * .42 or top(x + cw * .35) < z + h * .42: continue
            s = 1 if (r + c + (x < (x0 + x1) / 2)) % 2 else -1; T[s].append((x, y, z)); S[s].append(h * .50); Rr[s].append(g.normal() * 7 + (0 if r % 2 else 180) * 0)
    for s in (1, -1):
        if T[s]: o.append(arr(vs[(s, 0)], np.stack([rotm('y', a) for a in Rr[s]]), np.array(T[s]), np.repeat(np.array(S[s])[:, None], 3, 1)))
    return join(o).tint(tint)
def wheel(hand=1, m=GOLD, lod=0, turns=1.2, w=.085, leaves=9):
    """thin vine rolled into a wheel of radius 1 in the x-z plane, comma leaves on both sides of the stem"""
    n = (24, 11, 6)[lod]; t = np.linspace(0, 1, n); a = hand * (t * turns * 2 * np.pi) + math.pi / 2; q = .90 * (1 - t) ** .8 + .10; P = np.c_[np.cos(a) * q, np.full(n, -.07), np.sin(a) * q]; ww = w * (1.1 - .45 * t); o = [orient(sweep(P, circ(1, 6 if lod == 0 else 4), m, up=(0, -1, 0), scale=np.stack([ww, np.full(n, .085)], 1)))]
    if lod == 0:
        for k, u in enumerate(np.linspace(.03, .84, leaves)):
            i = int(u * (n - 1)); T = P[min(i + 1, n - 1)] - P[i]; s = 1 if k % 2 else -1; L = (.62 if s * hand < 0 else .74) * (1 - .55 * u); o.append(horn(np.array([(0, 0, 0), (.42, -.05, s * .24), (.78, -.06, s * .16), (.80, -.05, s * -.10)]) * L, np.array([.05, .115, .085, .02]) * L * 1.15, m, .55, 4, up=(0, -1, 0)).rot('y', -math.degrees(math.atan2(T[2], T[0]))).mv(P[i] + [0, .02, 0]))
        o.append(lathe([(.13, 0), (.10, .08), (.001, .11)], 7, m, cap=False).rot('x', 90).mv(P[-1] * [1, 0, 1]))
    return join(o)
def vinework(st, poly, y, h=.25, tint=(1, 1, 1), seed=0, cx=0., m=GOLD, big=.0):
    """dense gilded vines inside an outline in the x-z plane: spirals of different sizes packed like leaves, large first, small ones in the gaps; mirrored about x = cx"""
    if st.lod == 2: return Part()
    poly = np.asarray(poly, float); A, B = poly, np.roll(poly, -1, 0); d_ = B - A; L2 = (d_ ** 2).sum(1) + 1e-12
    def sd(Q): w = Q[:, None] - A[None]; t = np.clip((w * d_).sum(2) / L2, 0, 1); D2 = ((w - t[..., None] * d_) ** 2).sum(2).min(1); c = (A[None, :, 1] > Q[:, None, 1]) != (B[None, :, 1] > Q[:, None, 1]); x = d_[None, :, 0] * (Q[:, None, 1] - A[None, :, 1]) / np.where(np.abs(d_[:, 1]) < 1e-12, 1e-12, d_[:, 1])[None] + A[None, :, 0]; return np.sqrt(D2) * np.where((c & (Q[:, None, 0] < x)).sum(1) % 2 == 1, 1, -1)
    lo, hi = poly.min(0), poly.max(0); s = h * .16; X, Z = np.meshgrid(np.arange(cx, hi[0], s), np.arange(lo[1], hi[1], s), indexing='ij'); Q = np.c_[X.ravel(), Z.ravel()]; g = np.random.default_rng(700 + seed); Q = Q + g.uniform(-.3, .3, Q.shape) * s; d = np.minimum(sd(Q) - .015, Q[:, 0] - cx - .004); C = []; k0 = len(Q); rs = [big] if big else []
    for r, tries in [(big, 60)] * (big > 0) + [(h * k_, t_) for k_, t_ in ((1.05, 60), (.80, 200), (.62, 500), (.48, 900), (.36, 1200)) if not big or h * k_ < big * .95]:
        for _ in range(tries):
            ok = np.nonzero(d > r * .93)[0]
            if not len(ok): break
            j = ok[np.argmin(d[ok])] if C else ok[np.argmax(d[ok])]; C.append((*Q[j], r)); d = np.minimum(d, np.hypot(*(Q - Q[j]).T) - r * .96)
    if not C: return Part()
    C = np.array(C); n = len(C); hd = np.where(g.random(n) < .5, 1, -1); an = g.uniform(-40, 40, n) + np.where(C[:, 0] - cx < .35 * (hi[0] - cx), 0, 180 * (g.random(n) < .5)); o = []; sm = C[:, 2] < h * .45
    for s_ in (1, -1):
        for q in (False, True):
            k = (hd == s_) & (sm == q)
            if not k.any(): continue
            u = wheel(s_, m, st.lod, 1.0 if q else 1.25, .11 if q else .078, 5 if q else 8); col = st.tints(int(k.sum()), .16, .03); c = C[k]
            for mir in (1, -1): p = arr(u, np.stack([rotm('y', a) for a in an[k]]), np.c_[c[:, 0] - cx, np.full(len(c), y), c[:, 1]], np.repeat(c[:, 2:3] * 1.12, 3, 1), col); o.append((p if mir > 0 else p.sc(-1, 1, 1)).mv(cx, 0, 0))
    return join(o).tint(tint)
def halfvine(st, poly, tint, seed):
    """vines in a panel that is not symmetrical: fills it from its left edge"""
    if st.lod == 2: return Part()
    p = np.asarray(poly, float); x0 = p[:, 0].min(); q = vinework(st, p, .02, .27, tint, seed, x0 - .004); return dropf(q, lambda c: c[:, 0] < x0 - .002)
def fringe(st, x0, x1, z, L=.26, m=GOLD, y=0.):
    n = max(1, round((x1 - x0) / (.24 if st.lod < 2 else .8))); w = (x1 - x0) / n; return join([leaf(L * (1.15 if i % 2 else .85), w * 1.06, .035, m, 0, .62, 7 if st.lod == 0 else 5).sc(1, 1, -1).mv(x0 + w * (i + .5), y, z) for i in range(n)] + [box(x1 - x0, .06, .07, .012, m).mv((x0 + x1) / 2, y, z + .02)])
def frieze(st, x0, x1, z0, z1, y=-.01):
    """gold band: two rails with lozenges between them on glass"""
    h = z1 - z0; o = [box(x1 - x0, .05, h, 0, 'mirrorblue').tint(2.2).mv((x0 + x1) / 2, y + .02, (z0 + z1) / 2)] + [box(x1 - x0, .08, h * .20, .010, GOLD).mv((x0 + x1) / 2, y, z) for z in (z0 + h * .1, z1 - h * .1)]; n = max(1, round((x1 - x0) / (h * 1.3))); w = (x1 - x0) / n; b = prism(A2((0, -h * .26), (w * .40, 0), (0, h * .26), (-w * .40, 0)), .05, .012, GOLD)
    return join(o + [b.mv(x0 + w * (i + .5), y - .01, (z0 + z1) / 2) for i in range(n)] if st.lod < 2 else o)
def cvcolumn(st, r, h, cap=.45):
    """red-gold column with a lattice, gold rings at foot and neck, small lotus capital"""
    ns = st.n(24, 8); o = [lathe([(r, .20), (r * .98, h - cap)], ns, 'terradiaper', cap=False), lathe([(r * 1.35, 0), (r * 1.35, .05), (r * 1.15, .08), (r * 1.32, .13), (r * 1.10, .17), (r * 1.22, .22), (r * 1.04, .26), (r * 1.12, .30), (r, .33)], ns, GOLD, cap=False), lathe([(r, h - cap - .02), (r * 1.14, h - cap + .02), (r * 1.02, h - cap + .06), (r * 1.14, h - cap + .10), (r * 1.02, h - cap + .14)], ns, GOLD, cap=False), lathe([(r * .98, h - cap + .10), (r * .98, h - .02), (.01, h)], ns, 'mirrorblue', cap=False).tint(1.6)]
    if st.lod < 2: m = st.n(12, 7); o.append(join([leaf(cap * .85, 2 * math.pi * r / m * 1.05, .035, GOLD, -.12, .75, 6).mv(0, -r * 1.04, h - cap + .12).rot('z', 360 * i / m) for i in range(m)]))
    return join(o)
def glassdoor(st, w, h, big=True, open_=True, m='mirrorblue', hole=False):
    """door or window in a frame of dark mirror glass; arched head with a spire when big. Opening w x h on z = 0, wall at y = 0"""
    lod = st.lod; o = [box(w, .06, h, 0, 'steel', base=True).tint((.05, .045, .04)).mv(0, .03, 0)] if not hole else []; gl = np.array(st.pick((7.0, 3.1, 1.6), (5., 3., 2.), (2.4, 2.4, 2.4)))
    for s in (-1, 1): o += [box(.10, .16, h, .012, 'gilt', base=True).tint((.9, .55, .30)).mv(s * (w / 2 + .05), -.05, 0), box(w * .20, .22, h * .94, .02, m, base=True).tint(gl).mv(s * (w / 2 + .10 + w * .11), -.07, 0)] + [box(w * .26, .28, .05, .010, GOLD).mv(s * (w / 2 + .10 + w * .11), -.09, z) for z in (.05, .22, h * .55, h * .78, h * .92)] + [box(w * .30, .30, .10, .02, m).tint(gl * .8).mv(s * (w / 2 + .10 + w * .11), -.09, z) for z in (.13, h * .97)]
    o.append(box(w + .2, .16, .10, .012, 'gilt').tint((.9, .55, .30)).mv(0, -.05, h + .05))
    if big:
        n = (15, 8, 5)[lod]; W = w * .78; zb = h + .10; t = np.linspace(-1, 1, n); ar = lambda W, H: np.c_[W * np.sin(t * np.pi / 2) , zb + H * np.cos(t * np.pi / 2) ** .85]; A, B, C = ar(W + .22, w * .72), ar(W + .04, w * .58), ar(W - .12, w * .46); f = ngon(np.c_[C[:, 0], np.full(n, -.03), C[:, 1]], 'mosaic'); o += [orientto(f, (0, -1, 0)).tint((.35, .85, .80)), band(A, B, -.20, .02, m, np.ones(3) * gl), band(B, C, -.14, .02, GOLD, (.95, .75, .45))]
        if lod < 2: o += [leaf(.16, .13, .04, GOLD, .2 * np.sign(x), .8, 5).rot('y', 50 * x / W).mv(x, -.12, z - .02) for x, z in A[1:-1:(1 if lod == 0 else 2)]] + [horn(np.array([(s * (W + .12), -.10, zb), (s * (W + .34), -.12, zb + .02), (s * (W + .38), -.12, zb + .18), (s * (W + .30), -.12, zb + .30), (s * (W + .34), -.12, zb + .46)]), np.array([.07, .08, .07, .045, .005]), m, .7, 7).tint(gl) for s in (-1, 1)]
        o.append(loft([(.30 * w, 0), (.30 * w, .05), (.22 * w, .09), (.24 * w, .16), (.15 * w, .22), (.17 * w, .28), (.10 * w, .36), (.11 * w, .42), (.05 * w, .52), (.03 * w, .70), (.004, .92)], 'square', .01, m=m, r=0).sc(1, .55, w * 1.0).tint(gl).mv(0, -.08, zb + w * .66))
    if not open_: o.append(join([box(w / 2 - .02, .04, h - .04, .008, 'lacquer', base=True).mv(s * w / 4, -.02, .02) for s in (-1, 1)]))
    return join(o)
def cvwindow(st, w=.98, h=1.55, door=False):
    """window of the side wall: gold shutters, one pair standing open, frame of green and red glass with a pointed arch; z = 0 at the sill"""
    lod = st.lod; o = [box(w, .05, h, 0, 'steel', base=True).tint((.12, .03, .03)).mv(0, .02, 0)]; n = (13, 7, 4)[lod]; sh = 'laikham' if False else GOLD
    A = _arc(w / 2 + .20, h * .92, h + .72, n); I = _arc(w / 2 + .02, h * .92, h + .46, n); t = np.abs(np.linspace(-1, 1, 2 * n - 1)); A[:, 1] += .30 * np.clip(1 - t * 3, 0, 1) ** 1.5; o += [band(A, I, -.13, .02, 'mosaic', (.55, .95, .60)), band(I, _arc(w / 2 - .06, h * .92, h + .38, n), -.09, .02, 'mosaic', (1.1, .35, .32)), orientto(ngon(np.c_[I[:, 0], np.full(len(I), -.02), I[:, 1]], GOLD), (0, -1, 0)).tint(.95), box(w + .1, .08, .08, .01, 'lacquer').mv(0, -.03, h * .97)]
    for s in (-1, 1): o += [box(.15, .15, h * .95, .015, 'mosaic', base=True).tint((.75, .55, .50)).mv(s * (w / 2 + .11), -.05, 0)] + [box(.21, .20, .07, .012, GOLD).tint((.85, .7, .5)).mv(s * (w / 2 + .11), -.06, z) for z in (.05, h * .5, h * .93)]
    if not door:
        o += [box(w + .5 + a, .26 + a * .6, .09, .02, 'mosaic').tint(c).mv(0, -.09, z) for a, z, c in ((0, -.05, (.7, .6, .4)), (-.10, -.16, (.45, .35, .35)), (-.02, -.28, (.8, .7, .45)), (-.14, -.42, (.4, .4, .42)), (.0, -.56, (.6, .55, .45)), (.08, -.68, (.4, .38, .4)))]
        for s in (-1, 1): p = box(w / 2, .05, h * .92, .008, GOLD, base=True) + box(w / 2 - .10, .02, h * .36, .006, 'laithong').tint((1.1, .8, .5)).mv(0, -.03, h * .24) + box(w / 2 - .10, .02, h * .36, .006, 'laithong').tint((1.1, .8, .5)).mv(0, -.03, h * .68); o.append(p.mv(s * w / 4, -.05, .02) if s < 0 else p.mv(-w / 4, 0, .02).rot('z', -152).mv(w / 2 + .02, -.06, 0) if False else p.mv(w / 4, 0, 0).rot('z', -28).mv(w / 2 + .03, -.12, .02))
    else: o.append(join([box(w / 2 - .02, .05, h, .008, 'lacquer', base=True).tint((1., .5, .5)).mv(w / 4, 0, 0).rot('z', 112 if s < 0 else 68).mv(s * (w / 2 - .02), .02, 0) for s in (-1, 1)]) if False else box(w, .05, h, .0, 'lacquer', base=True).tint((.5, .25, .25)).mv(0, .01, 0))
    return join(o)
def cvgate(st, bell=True):
    """white arch in front of the hall: holds the bronze bell or a stone tablet"""
    lod = st.lod; w, h, r = .50, 1.05, .50; n = (13, 7, 4)[lod]; t = np.linspace(np.pi, 0, n); I = np.r_[[(-w, 0.)], np.c_[np.cos(t) * w, h + np.sin(t) * r], [(w, 0.)]]; O = np.r_[[(-.95, 0.)], [(-.95, h + .16)], np.c_[np.cos(t[1:-1]) * .74, h + .22 + np.sin(t[1:-1]) * .74], [(.95, h + .16)], [(.95, 0.)]]; O = np.c_[np.interp(np.linspace(0, 1, len(I)), np.linspace(0, 1, len(O)), O[:, 0]), np.interp(np.linspace(0, 1, len(I)), np.linspace(0, 1, len(O)), O[:, 1])]; O[0], O[-1] = (-.95, 0), (.95, 0); y3 = lambda q, y: np.c_[q[:, 0], np.full(len(q), y), q[:, 1]]; wt = np.array(st.pick((.98, .96, .92), (.55, .55, .5), (1, 1, 1))); o = [orientto(grid(np.stack([y3(I, y), y3(O, y)], 1), 'whitelime'), (0, y, 0)) for y in (-.26, .26)]; g = grid(np.stack([y3(O, -.26), y3(O, .26)], 1), 'whitelime'); c = normals(g); g = g if (c * (g.v - [0, 0, .8])).sum() > 0 else g.flip(); q = grid(np.stack([y3(I, -.26), y3(I, .26)], 1), 'whitelime'); c = normals(q); q = q if (c * (q.v - [0, 0, .8])).sum() < 0 else q.flip(); o += [g, q, box(2.05, .70, .14, .02, 'whitelime', base=True)]; o += [lathe([(.15, 0), (.17, .05), (.15, .10), (.02, .12)], st.n(14, 7), 'whitelime', cap=False).rot('x', 90).mv(s * .84, -.26, h + .26) for s in (-1, 1)]; p = join(o).tint(wt); k = np.clip(sstep(.55, .0, p.v[:, 2] + .22 * vnoise(p.v, 2.2, 14, 3)) * .55 + .10 * sstep(.1, .6, vnoise(p.v * [1, 1, .35], 2.4, 15, 2)), 0, 1)[:, None]; o = [p.cp(c=p.c * (1 - k) + p.c * A2(.42, .40, .36) * k)]
    if bell: o += [lathe([(.02, .62), (.12, .60), (.17, .52), (.19, .30), (.23, .08), (.27, 0), (.24, 0)], st.n(24, 8), 'bronze', cap=False).tint(st.pick((.75, .85, .78), .7, 1)).mv(0, 0, .72), cyl(.02, .02, .25, 6, 0, 'steel').mv(0, 0, 1.31)]
    else: o += [box(1.0, .10, 1.45, 0, 'limewash', base=True).tint(wt * .9).mv(0, .16, 0), box(.72, .06, 1.02, .02, 'stone', base=True).tint((.78, .75, .70)).mv(0, .09, .34)] + ([box(.60, .012, .018, 0, 'stone').tint((.4, .38, .36)).mv(0, .055, .46 + .07 * i) for i in range(12)] if lod == 0 else [])
    return join(o)
@asset('WatChiangMan_Viharn', 'Old City', 'วิหารวัดเชียงมั่น')
def chiangmanv(st):
    lod = st.lod; o = []; g = np.random.default_rng(67); zf = .81; tl = np.array(st.pick((.235, .52, 1.10), (.42, .62, .95), (1, 1, 1))); red = np.array(st.pick((.27, .026, .026), (.20, .032, .032), (1, .3, .3))); wt = np.array(st.pick((1.0, .985, .95), (.62, .62, .55), (1, 1, 1))); gt = np.array(st.pick((.66, .69, .92), (.60, .56, .46), (1, 1, 1))); gl_ = np.array(st.pick((.64, .72, 1.10), (.62, .60, .55), (1, 1, 1))); lt = np.array(st.pick((.96, .97, 1.14), (.75, .75, .75), (1, 1, 1))); rl = np.array(st.pick((.98, .965, .93), (.50, .49, .44), (1, 1, 1))); m2 = lambda p: p + p.sc(-1, 1, 1); wear = st.pick(.004, .02, 0); gb = np.array(st.pick((1.05, 1.18, 1.45), (.7, .7, .7), (1, 1, 1)))
    # plinth and floor
    pl = A2((6.62, -.42), (6.62, 30.6), (-6.62, 30.6), (-6.62, -.42)); o.append(wall(st, pl, [(.42, 0, .5), (.42, .12, .15), (.30, .16, .1), (.30, .24, .06), (.16, .30, .05), (.16, .34, .05), (.06, .37, .03), (.06, .56, .02), (.16, .59, .03), (.16, .66, .05), (.24, .68, .06), (.24, .78, .10), (.18, .81, .15), (-6., .812, .1)], .7, 'whitelime', wear, 150, st.pick(0, .8, 0), wt, tone=.05))
    # roofs
    for i, (y0, y1, dz) in enumerate(CVS):
        q = []; C3 = [cvcurve(c, dz) for c in (CVU, CVM, CVL)]
        for j, cv in enumerate(C3):
            q += [clay(st, cv, y0 + .06, y1 - .06, (.17, .125), .020, tl * (1.06, 1., .96)[j], 40 + i * 5 + j, .025, 2.4), soffit(cv, y0 + .04, y1 - .04, .10, 'laithong', st.pick((.95, .75, .72), (.6, .5, .45), 1))]; e = cv[-1]; q.append(box(.07, y1 - y0 - .06, .17, .012, 'lacquer' if False else 'paint').tint(red * .78).mv(e[0] - .03, (y0 + y1) / 2, e[1] - .10))
            if lod < 2: q += [box(.10, y1 - y0 - .2, .10, .008, 'paint').tint(red * .55).mv(np.interp(s, np.linspace(0, 1, len(cv)), cv[:, 0]), (y0 + y1) / 2, np.interp(s, np.linspace(0, 1, len(cv)), cv[:, 1]) - .17) for s in ((.2, .45, .7) if j == 0 else (.35, .7))]
            if i < 2: q.append(nagabarge(st, cv + [0, -.03], tint=lt, seed=j, fine=i == 0).mv(0, y0, 0))
            if i == 2: q.append(nagabarge(st, cv + [0, -.03], tint=lt, seed=j, fine=False).mv(0, y1, 0))
            if i == 1: q.append(nagabarge(st, cv + [0, -.03], tint=lt, seed=j, fine=False).mv(0, y1, 0))
            if j: xs = cv[0][0] + .03; zt = np.interp(xs, C3[j - 1][:, 0], C3[j - 1][:, 1]); q.append(box(.05, y1 - y0 - .3, zt - cv[0][1] + .10, 0, 'paint').tint(red * .6).mv(xs, (y0 + y1) / 2 + (.12 if i < 2 else -.12), (zt + cv[0][1]) / 2 - .02))
        o.append(m2(join(q))); za = C3[0][0][1]; o.append(orient(sweep(np.array([(0, y0 + .05, za + .05), (0, (y0 + y1) / 2, za + .04), (0, y1 - .05, za + .05)]), rect(.18, .20, .05), 'whitelime', up=(0, 0, 1))).tint(wt * .82)); cf = lvchofa(st, 2.05 if i < 2 else 1.7, lt, LACE).sc(1.35, 1.25, 1); o.append(cf.mv(0, y0 + .02, za + .10) if i < 2 else cf.rot('z', 180).mv(0, y1 - .02, za + .10)); o.append(lvchofa(st, 1.7, lt, LACE).sc(1.35, 1.25, 1).rot('z', 180).mv(0, y1 - .02, za + .10)) if i == 1 else None
        # closing gables of the upper parts
        if i == 1:
            for y, s in ((y0 + .85, -1), (y1 - .6, 1)): G = np.r_[C3[0] - [0, .14], C3[1] - [0, .14], C3[2][:12] - [0, .12], [(C3[2][11][0], 2.6)]]; G = np.r_[G, (G * [-1, 1])[::-1]]; o.append(orientto(ngon(np.c_[G[:, 0], np.full(len(G), y), G[:, 1]], 'paint'), (0, s, 0)).tint(red * .55))
    Us, Ms, Ls = [cvcurve(c, 0) - [0, .16] for c in (CVU, CVM, CVL)]; top = lambda x: float(np.interp(abs(x), Us[:, 0], Us[:, 1])); topm = lambda x: float(np.interp(abs(x), Ms[:, 0], Ms[:, 1])); topl = lambda x: float(np.interp(abs(x), Ls[:, 0], Ls[:, 1])); tops = lambda x: topm(x) if abs(x) < 4.98 else topl(x)
    # gable: glass ground, gold scrolls
    G = np.r_[Us[Us[:, 1] > 7.45], [(Us[Us[:, 1] > 7.45][-1, 0], 5.86)]]; G = np.r_[G, (G * [-1, 1])[::-1]]; o.append(orientto(ngon(np.c_[G[:, 0], np.full(len(G), .04), G[:, 1]], 'glassvine'), (0, -1, 0)).tint(st.pick((1.0, .94, .84), 1., 1))); o.append(orientto(ngon(np.c_[G[:, 0], np.full(len(G), .10), G[:, 1]], 'paint'), (0, 1, 0)).tint(red * .7))
    o += [frieze(st, -1.95, 1.95, 6.95, 7.20), frieze(st, -1.80, 1.80, 5.86, 6.05), box(3.56, .02, .92, 0, 'goldvine').tint(gb).mv(0, .024, 6.50), vinework(st, A2((-1.76, 6.07), (1.76, 6.07), (1.76, 6.93), (-1.76, 6.93)), .012, .27, gl_, 1), vinework(st, np.r_[(lambda q: np.r_[q, (q * [-1, 1])[::-1]])(np.r_[[(0, top(0) - .28)], [(x, top(x) - .13) for x in np.linspace(.12, 1.9, 9)], [(1.9, 7.22)]])[:-1]], .02, .27, gl_, 2, big=.36)]
    if lod < 2: o += [leaf(.42, .26, .10, GOLD, 0, .7, 7).tint(gt).mv(0, -.05, z) for z in (7.32, 7.95, 8.95, 9.45)]
    # double cusped arch
    n = (33, 15, 7)[lod]; x = np.linspace(0, 1.78, n); q = (x - .80) / .84; lo = 5.60 - np.where(x < .80, (np.abs(q) / .95) ** 2.4 * 1.16, np.clip(np.abs(q), 0, 1.6) ** 3.2 * 1.5); lo = np.maximum(lo, np.interp(x, [0, .06, .30, 1.2, 1.70, 1.78], [4.42, 4.50, 4.9, 3.6, 3.22, 3.2])); lo += .035 * np.abs(np.sin(x * 14)) * (lod < 2); X = np.r_[-x[::-1], x[1:]]; Z = np.r_[lo[::-1], lo[1:]]; nn = len(X); f = np.stack([np.c_[X, np.zeros(nn), Z], np.c_[X, np.zeros(nn), np.full(nn, 5.88)]], 1); uv_ = f[..., [0, 2]]; o += [orientto(grid(f, 'goldcarve', uv_), (0, -1, 0)).tint(st.pick((.98, 1.02, 1.5), .6, 1)), orientto(grid(f + [0, .10, 0], 'paint', uv_), (0, 1, 0)).tint(red * .7), orientto(grid(np.stack([f[:, 0], f[:, 0] + [0, .10, 0]], 1), GOLD), (0, 0, -1)).tint(gt)]
    if lod < 2: o.append(orient(sweep(np.c_[X, np.full(nn, -.03), Z + .02], rect(.07, .06, .012), GOLD, up=(0, -1, 0))).tint(gt)); o.append(orient(sweep(np.c_[X, np.full(nn, -.02), Z + .14], rect(.035, .04, .008), GOLD, up=(0, -1, 0))).tint(gt)); lz = lambda v: float(np.interp(abs(v), x, lo)); T_ = [(s * a, z) for s in (-1, 1) for a, z in ((.16, 5.42), (.14, 5.05), (.36, 5.66), (1.28, 5.60), (1.62, 5.55), (1.60, 5.15), (1.70, 4.7), (.0 + .08, 4.78), (.82, 5.77))]; o += [wheel(1 if (a_ + z_ * 3) % 1 > .5 else -1, GOLD, lod).sc(.17 if a_ > .3 else .13).tint(gt).mv(a, -.02, z_) for a, z_ in T_ for a_ in (abs(a),)]
    # side bays
    G = np.r_[Ms[Ms[:, 0] > 2.3][:-1], [(5.0, topm(5.0))], [(5.0, topl(5.02))], Ls[(Ls[:, 0] > 5.02) & (Ls[:, 0] < 6.05)], [(6.05, 2.88)], [(2.18, 2.88)], [(2.18, topm(2.36))]]; q = [orientto(ngon(np.c_[G[:, 0], np.full(len(G), .04), G[:, 1]], 'glassvine'), (0, -1, 0)).tint(st.pick((1.12, .97, .72), 1., 1)), orientto(ngon(np.c_[G[:, 0], np.full(len(G), .10), G[:, 1]], 'paint'), (0, 1, 0)).tint(red * .7)]
    q += [frieze(st, 2.18, 6.05, 3.34, 3.53), frieze(st, 2.36, 4.72, 4.70, 4.84), box(.10, .10, 2.9, .012, GOLD, base=True).tint(gt).mv(2.24, 0, 3.53), box(.09, .09, 1.45, .012, GOLD, base=True).tint(gt).mv(4.78, 0, 3.53), box(3.84, .02, .47, 0, 'goldvine').tint(gb).mv(4.115, .024, 3.115), vinework(st, A2((2.22, 2.92), (6.02, 2.92), (6.02, 3.33), (2.22, 3.33)), .012, .26, gl_, 3, 4.12), vinework(st, A2((2.32, 3.55), (4.72, 3.55), (4.72, 4.69), (2.32, 4.69)), .02, .27, gl_, 4, 3.52, big=.34), halfvine(st, np.r_[A2((2.32, 4.86), (4.70, 4.86)), [(x, topm(x) - .12) for x in np.linspace(4.70, 2.36, 8)]], gl_, 5), halfvine(st, np.r_[A2((4.86, 3.55), (5.98, 3.55)), [(x, topl(max(x, 5.02)) - .12) for x in np.linspace(5.98, 4.86, 5)]], gl_, 6), fringe(st, 2.20, 6.04, 2.88).tint(gt)]
    for x_, z_ in ((2.2, 7.0), (3.2, 6.2), (4.3, 5.45), (1.2, 9.35), (.5, 10.7), (1.9, 8.15), (5.35, 4.25), (6.1, 3.72)): q.append(box(.13, .96, .13, .012, 'paint').tint(red * .8).mv(x_, -.42, z_ - .10))
    # columns, pedestals, balustrade
    bc, sc_ = cvcolumn(st, .185, 6.97 - 1.66), cvcolumn(st, .215, 3.58 - 1.66, .52); q += [box(.50, .50, 1.66 - zf, .02, 'whitelime', base=True).tint(rl).mv(1.97, 0, zf), bc.mv(1.97, 0, 1.66), box(.54, .54, 1.66 - zf, .02, 'whitelime', base=True).tint(rl).mv(6.25, 0, zf), sc_.mv(6.25, 0, 1.66)]; bl = lathe([(.040, 0), (.050, .04), (.030, .09), (.062, .22), (.066, .32), (.034, .46), (.050, .52), (.034, .58), (.066, .72), (.060, .82), (.030, .93), (.048, .97), (.040, 1.)], (10, 6, 4)[lod], 'paint', cap=False).sc(1, 1, .50).tint(st.pick((1.02, .80, .42), (.55, .47, .30), (1, .9, .6)))
    def rail(L, n): return join([box(L, .24, .11, .015, 'whitelime').tint(rl).mv(L / 2, 0, 1.56), box(L, .18, .05, .01, 'whitelime').tint(rl * .95).mv(L / 2, 0, 1.475), box(L, .20, .13, .015, 'whitelime').tint(rl).mv(L / 2, 0, .88)] + [bl.mv(L * (i + .5) / n, 0, .945) for i in range(n)])
    q += [rail(3.76, (20, 20, 8)[lod]).mv(2.22, 0, 0), rail(3.70, (20, 20, 8)[lod]).rot('z', 90).mv(6.25, .27, 0), box(.34, .5, 2.6, .02, 'paint', base=True).tint(red * .92).mv(6.25, 4.1, zf) if False else box(.12, .30, 1.0, .02, GOLD).tint(gt).mv(6.52, .02, 2.9)]
    # porch: white inner wall with three doors
    yw = 4.32; X_ = np.r_[np.linspace(0, 2.33, 9), np.linspace(2.37, 4.90, 9), np.linspace(4.95, 6.41, 6)]; Z_ = np.array([top(x) if x < 2.35 else topm(x) if x < 4.93 else topl(x) for x in X_]) - .05
    HD = [(0, zf + 2.08), (.62, zf + 2.08), (.62, zf), (3.07, zf), (3.07, zf + 1.95), (4.17, zf + 1.95), (4.17, zf), (6.41, zf)]          # low edge of the front wall with the door holes
    def under(y, s, E_=((0, zf), (6.41, zf))): U_ = np.r_[[(a_, y, b_) for a_, b_ in E_], np.c_[X_, np.full(len(X_), y), Z_][::-1]]; return zuv(orientto(ngon(U_, 'whitelime'), (0, s, 0)))
    q += [under(yw, -1, HD).tint(wt), glassdoor(st, 1.10, 1.95, False, hole=True).mv(3.62, yw - .01, zf)] + [box(.05, .20, 1.95, 0, 'whitelime', base=True).tint(wt * .9).mv(x_, yw + .11, zf) for x_ in (3.045, 4.195)] + [box(1.2, .20, .05, 0, 'whitelime').tint(wt * .9).mv(3.62, yw + .11, zf + 1.975)]
    # side wall
    Hl = float(topl(6.41)) - .05; YH = [(4.30, Hl), (4.50, Hl)] + [(y, 4.15) for y in np.linspace(4.51, 27.30, 11)] + [(27.31, Hl), (30.4, Hl)]; q.append(orientto(grid(np.array([[(6.41, y, zf), (6.41, y, h)] for y, h in YH]), 'whitelime', np.array([[(y, zf), (y, h)] for y, h in YH])), (1, 0, 0)).tint(wt))   # the wall ends below the lower roofs at both ends
    gap = lambda y, s_: orientto(grid(np.stack([np.c_[X_, X_ * 0 + y, Z_ - .06], np.c_[X_, X_ * 0 + y, Z_ + .66]], 1), 'paint'), (0, s_, 0)).tint(red * .45); q += [gap(4.45, -1), gap(27.26, 1)]; q.append(under(30.4, 1).tint(wt * .97)); wn, dn = cvwindow(st), cvwindow(st, 1.0, 1.95, True); br = horn(np.array([(0, 0, 0), (.08, 0, .18), (.05, 0, .45), (.30, 0, .72), (.62, 0, .98)]), np.array([.02, .07, .10, .09, .05]), GOLD, .45, 7, up=(0, 1, 0)).tint(gt)
    q += [wn.rot('z', 90).mv(6.42, y, 1.42) for y in (6.76, 14.6, 18.6, 22.8, 26.5)] + [dn.rot('z', 90).mv(6.42, 10.6, zf + .02)] + [br.mv(6.43, y, 2.52 if y < 27 else 1.72) for y in (4.9, 8.75, 12.5, 16.6, 20.7, 24.9, 29.2)]
    # side stair: landing and two yellow handrails that run down towards the back
    ld = [box(1.25, 1.35, .81, .02, 'whitelime', base=True).tint(wt).mv(7.55, 10.6, 0)] + [box(1.05, .32, .81 - .135 * (i + 1), .012, 'concrete', base=True).tint((.95, .92, .86)).mv(7.58, 11.42 + .31 * i, 0) for i in range(5)]
    for x_ in (7.02, 8.14): P = catmull(np.array([(x_, 9.98 if x_ > 8 else 10.4, 1.62), (x_, 10.7, 1.60), (x_, 11.5, 1.32), (x_, 12.4, .86), (x_, 13.0, .60), (x_, 13.32, .58), (x_, 13.42, .74), (x_, 13.28, .86), (x_, 13.16, .76)]), 6); ld += [orient(sweep(resample(P, (44, 20, 9)[lod]), circ(.085, (10, 7, 5)[lod]), 'paint')).tint(st.pick((1.0, .56, .045), (.42, .27, .05), 1)), box(.34, .42, .48, .02, 'whitelime', base=True).tint(wt).mv(x_, 13.25, 0)] + [prism(A2((10.0, 0), (13.05, 0), (13.05, .48), (11.4, 1.22), (10.0, 1.50)), .14, .01, 'whitelime').rot('z', 90).tint(wt * .98).mv(x_, 0, 0)]
    q += ld; o.append(m2(join(q))); o += [glassdoor(st, 1.24, 2.08, hole=True).mv(0, yw - .01, zf), box(1.34, .20, .05, 0, 'whitelime').tint(wt * .9).mv(0, yw + .11, zf + 2.105)] + [box(.05, .20, 2.08, 0, 'whitelime', base=True).tint(wt * .9).mv(s * .645, yw + .11, zf) for s in (-1, 1)] + dimroom(st, yw, zf, yw + 13.); o.append(orientto(grid(np.array([[(-6.3, .1, zf + .004), (-6.3, yw, zf + .004)], [(6.3, .1, zf + .004), (6.3, yw, zf + .004)]]), 'tile' if 'tile' in MATS else 'concrete'), (0, 0, 1)).tint((.85, .78, .72)))
    # half-round stair
    yc = -.40
    for i, r in enumerate((3.95, 3.30, 3.02, 2.76, 2.50, 2.24)):
        z = .135 * (i + 1); m = (40, 18, 8)[lod]; t = np.linspace(np.pi, 2 * np.pi, m); R_ = np.c_[np.cos(t) * r, np.sin(t) * r * .70 + yc]; z0 = 0. if i == 0 else z - .135; tr = np.array(st.pick((1.28, 1.10, .86), (.55, .54, .46), (1, 1, 1))); o += [orientto(ngon(np.c_[R_, np.full(m, z)], 'concrete'), (0, 0, 1)).tint(tr), orient_out(grid(np.stack([np.c_[R_, np.full(m, z0)], np.c_[R_, np.full(m, z)]], 1), 'concrete'), (0, yc, 0)).tint(tr * .84)]
        if lod == 0: o.append(orient(sweep(np.c_[R_, np.full(m, z - .010)], rect(.028, .022, .004), 'concrete', up=(0, 0, 1))).tint(tr * 1.12))
    if lod < 2:
        for s in (-1, 1):
            for (xa, xb) in ((.80, 1.72), (1.98, 3.42)):
                a_, b_ = np.array([s * xa, -.55, zf + .82]), np.array([s * xb, -2.55 if xa < 1 else -1.95, .86])
                for dz in (0, -.32): P = np.array([a_ + [0, .25, dz], a_ + [0, 0, dz], b_ + [0, 0, dz], b_ + [0, -.18, dz], b_ + [0, -.20, dz - .16 if dz == 0 else dz - .02]]); o.append(orient(sweep(P, circ(.022, 7), 'steel')).tint(1.5))
                o += [cyl(.022, .022, .84, 7, 0, 'steel').tint(1.5).mv(*(a_ + (b_ - a_) * f_ - [0, 0, .84])) for f_ in (0, .5, 1)]
    o += [cvgate(st, True).mv(5.35, -3.7, 0), cvgate(st, False).mv(-5.35, -3.7, 0)]
    if st.k == 'H': o.append(nightlight(st, 'slab', 'candle', 5).mv(.0, 4.0, zf + .007)); P = np.c_[g.uniform(6.9, 7.6, 70) * g.choice([-1, 1], 70), g.uniform(-1, 31, 70), np.zeros(70)]; o.append(weeds(st, P, .45, 151, .4))
    p = join([q for q in o if q is not None]).mv(0, -15., 0); p = p.sc(1.2); return cared(st, p.uvm(1.2), 'lamp', 1.1, .9, -21.36, .165)
def dimroom(st, yw, zf, yb):
    """the hall behind the three doors of Wat Chiang Man: half-open carved leaves, a dark red room with a lower ceiling over the aisles, gilded pillars, screen and parasol"""
    from .b_temple1 import doorleaves, hallroom
    dk = st.pick((.8, .76, .72), (.7, .7, .68), 1); H_ = st.k == 'H'; o = [doorleaves(st, w, h, a, .15, dk).mv(x, yw, zf) for x, w, h, a in ((0, 1.23, 2.07, (62, 40) if not H_ else (70, 14)), (-3.62, 1.09, 1.94, (30, 52) if not H_ else (5, 26)), (3.62, 1.09, 1.94, (46, 22) if not H_ else (34, 8)))] + [box(w, .22, .05, .005, 'teakdark').tint((.62, .30, .24)).mv(x, yw + .11, zf + .02) for x, w in ((0, 1.23), (-3.62, 1.09), (3.62, 1.09))]
    pf = A2((-6.3, zf), (-6.3, zf + 3.0), (-2.6, zf + 3.6), (-2.5, zf + 5.0), (0, zf + 5.6), (2.5, zf + 5.0), (2.6, zf + 3.6), (6.3, zf + 3.0), (6.3, zf)); y0, y1 = yw + .24, yb; wl = grid(np.stack([np.c_[pf[:, 0], np.full(9, y_), pf[:, 1]] for y_ in (y0, y1)], 1), 'whitelime'); c = np.array([0, (y0 + y1) / 2, zf + 1.5]); red = np.array(st.pick((.42, .12, .09), (.20, .10, .08), 1)); wl = wl if ((c - wl.v) * normals(wl)).sum() > 0 else wl.flip(); o += [wl.tint(red), orientto(ngon(np.c_[pf[:, 0], np.full(9, y1), pf[:, 1]], 'whitelime'), (0, -1, 0)).tint(red)]
    if st.lod < 2: o.append(join(hallroom(st, [np.array([(0, 6.4), (8, 6.4)])], 0, y0, y1, 6.25, 2.2)).sc(1, 1, .72).mv(0, 0, zf))
    return o
def orient_out(p, c): n = normals(p); return p if (n * (p.v - np.array(c))).sum() > 0 else p.flip()
# <<< cvc
# >>> cyc
# ------------------------------------------------------------------ 6. Chet Yot, the hall with seven spires
# Photos (Wikimedia Commons): front left corner in the shade and the long side in evening sun; both cameras fitted with 31 points, scale from door, railing and lamp posts.
#  brick block, front -Y: porch 10 m wide 1.15 m in front of the 12.8 m wide front part, which is 4.5 m deep; the rear part is 10.3 m wide and ends at 14.6 m
#  walls from 1.95 to 5.9 m, a string course at 4.0, then a black stepped brick cornice to 6.85 m with grass on it
#  long side and back: two rows of stucco devatas on lotus seats between ringed half columns, ochre-white plaster that has come off the brick in patches
#  front of bare brown brick with a round-arched passage (1.9 m wide, crown at 5.2 m), wooden door, dark barrel vault
#  roof: big square tapering tower on a brick box, to 19.7 m; four small towers of the same shape at the corners of the rear part, 14.1 m; two round brick
#  chedis with rings on the front part, 10.8 m. Towers in whitish stucco, cut in courses, black in the shade; ringed tips
#  stepped brick plinth with a yellow cloth round it
# Colour: brick #7a5236 in shade, #a8703c lit, plaster #d9b98a, tower #c9bda4 with black, cloth #f3a91c
CYO = np.array([(-5.02, -1.15), (5.02, -1.15), (5.02, 0), (6.4, 0), (6.4, 4.5), (5.14, 4.5), (5.14, 14.6), (-5.14, 14.6), (-5.14, 4.5), (-6.4, 4.5), (-6.4, 0), (-5.02, 0)])
def cydevata(st, kind=0):
    """stucco devata in half relief: seated on a lotus, crowned, hands joined (kind 0) or at rest with a lotus stem (1); kind 2 stands. Wall at y = 0, seat at z = 0"""
    key = ('cyd', kind, st.k, st.lod)
    if key not in _C:
        if kind < 2:
            L = [(D.chain([(0, -.10, .16), (0, -.13, .36), (0, -.12, .60)], [.165, .120, .165]), .05), (D.ell((0, -.12, .80), (.078, .085, .105)), .02), (D.chain([(0, -.12, .66), (0, -.12, .74)], [.055, .05]), .03), (D.chain([(0, -.11, .88), (0, -.11, .98), (0, -.11, 1.14)], [.080, .055, .010]), .015), (D.ell((0, -.10, .895), (.100, .095, .020)), .01)]; X = [(D.chain([(.10, -.12, .14), (.36, -.14, .10), (.40, -.20, .09)], [.085, .080, .07]), .04), (D.chain([(.38, -.20, .09), (.16, -.27, .10), (-.04, -.28, .115)], [.068, .055, .042]), .03), (D.chain([(.17, -.12, .59), (.245, -.14, .42)], [.055, .045]), .03), (D.ell((.098, -.11, .76), (.018, .022, .045)), .012)]
            X.append((D.chain([(.245, -.14, .42), (.12, -.27, .46), (.015, -.30, .56)], [.042, .035, .028]), .02) if kind == 0 else (D.chain([(.245, -.14, .42), (.26, -.24, .26), (.22, -.28, .17)], [.042, .035, .030]), .02))
            lo, hi = (-.52, -.40, -.02), (.52, .03, 1.18); m_ = join([leaf(.115, .16, .04, 'oldrender', .1, .95, 5).rot('x', -4).mv(x, -.30 * math.sqrt(max(0, 1 - (x / .52) ** 2)) - .02, -.10) for x in np.linspace(-.46, .46, 9)]) if st.lod == 0 else Part(); seat = [prism(A2(*[(.50 * math.cos(a), -.30 * math.sin(a)) for a in np.linspace(math.pi, 0, 9)]), h, .015, 'oldrender').mv(0, 0, z) for h, z in ((.06, .0), (.07, -.15))]
        else:
            L = [(D.chain([(0, -.10, .02), (0, -.11, .50), (0, -.12, .90)], [.17, .15, .16]), .05), (D.chain([(0, -.12, .92), (0, -.13, 1.12), (0, -.12, 1.36)], [.13, .115, .16]), .05), (D.ell((0, -.12, 1.57), (.078, .085, .105)), .02), (D.chain([(0, -.12, 1.40), (0, -.12, 1.50)], [.055, .05]), .03), (D.chain([(0, -.11, 1.64), (0, -.11, 1.74), (0, -.11, 1.90)], [.080, .055, .010]), .015), (D.ell((0, -.10, 1.655), (.100, .095, .020)), .01)]; X = [(D.chain([(.165, -.12, 1.35), (.24, -.13, 1.12)], [.055, .045]), .03), (D.chain([(.24, -.13, 1.12), (.13, -.25, 1.18), (.015, -.28, 1.30)], [.042, .035, .028]), .02), (D.chain([(.15, -.10, .85), (.24, -.08, .50), (.30, -.06, .12)], [.04, .05, .03]), .03), (D.chain([(.07, -.14, .5), (.07, -.15, .05)], [.09, .085]), .04)]; lo, hi, m_, seat = (-.42, -.38, -.02), (.42, .03, 1.94), Part(), []
        f, h = D.U(L, .035), D.U(X, .02); fn = lambda p: np.maximum(D.smin(f(p), h(np.stack([np.abs(p[:, 0]), p[:, 1], p[:, 2]], 1)), .025) + .010 * vnoise(p, 5., 3 + kind, 2) + .006 * vnoise(p * [1, 1, 3], 13, 4, 1), p[:, 1] - .02).astype(np.float32); b = boxuv(D.mesh(fn, lo, hi, (.030, .072, .20)[st.lod], 'oldrender', .3)); b = join([b, m_] + seat)
        w = b.v; n = normals(b); k = sstep(.15, .60, .40 * n[:, 2] + .55 * vnoise(w * [1, 1, .4], 3.1, 6, 3) + .25) * st.pick(.46, .9, .1); c = np.array(st.pick((1.12, 1.06, .98), (.66, .66, .56), (1, 1, 1))); _C[key] = b.cp(c=c * (1 - k[:, None]) + np.array([.16, .14, .12]) * k[:, None])
    return _C[key]
def cycol(st, h):
    """ringed half column of stucco"""
    r = .115; p = lathe([(r * 1.7, 0), (r * 1.4, .27), (r, .33), (r * 1.05, h - .34), (r * 1.7, h - .10), (r * 1.7, h)] if st.lod == 2 else [(r * 1.7, 0), (r * 1.7, .07), (r * 1.25, .10), (r * 1.6, .16), (r * 1.2, .22), (r * 1.35, .27), (r, .33), (r * .96, h * .45), (r * 1.12, h * .55), (r * 1.0, h * .62), (r * .95, h - .34), (r * 1.25, h - .30), (r * 1.05, h - .24), (r * 1.45, h - .16), (r * 1.2, h - .10), (r * 1.75, h - .04), (r * 1.75, h)], (14, 7, 4)[st.lod], 'oldrender', cap=False); w = p.v; k = sstep(.0, .5, vnoise(w * [1, 1, .3], 2.4, 11, 3))[:, None] * .55; return p.cp(c=np.array(st.pick((1.10, 1.03, .92), (.66, .64, .54), (1, 1, 1))) * (1 - k) + np.array([.22, .18, .15]) * k)
def cytower(st, a, z0, z1, zt, seed=0):
    """square tapering tower: side 2a at z0, courses with grooves up to z1, collar, ringed tip at zt"""
    lod = st.lod; n = (11, 6, 3)[lod]; H = z1 - z0; wd = lambda t: a * (1 - .30 * t - .16 * t ** 3); pr = [(a * 1.10, z0 - .05), (a * 1.10, z0 + .05 * H), (a * 1.04, z0 + .065 * H)]; zz = np.linspace(.075, 1, n + 1)
    for t0, t1 in zip(zz[:-1], zz[1:]): d = t1 - t0; pr += [(wd(t0) * .975, z0 + H * (t0 + .02 * d)), (wd(t0) * 1.0, z0 + H * (t0 + .18 * d)), (wd(t1) * 1.0, z0 + H * (t0 + .84 * d)), (wd(t1) * .975, z0 + H * (t0 + .99 * d))]
    o = [boxuv(loft(pr, 'redent', .004, .16, 2, 'rainlime') if lod < 2 else loft(pr[::2], 'square', 0, m='rainlime', r=0))]
    if lod == 0:                                                               # flat ribs on the middle of each side, small blocks on the corners
        for t0, t1 in zip(zz[:-1], zz[1:]): d = t1 - t0; b = box(a * .50, .09, H * d * .72, .015, 'rainlime').rot('x', -math.degrees(math.atan2(a * .34, H))); o += [b.mv(0, -(wd(t0) + wd(t1)) / 2 - .015, z0 + H * (t0 + t1) / 2).rot('z', 90 * i) for i in range(4)] + [box(a * .17, a * .17, H * d * .50, .025, 'rainlime').mv((wd(t0) + wd(t1)) * .5 * .80, -(wd(t0) + wd(t1)) * .5 * .80, z0 + H * (t0 + .5 * d)).rot('z', 90 * i) for i in range(4)]
    r = wd(1) * .92; ht = zt - z1; q = [(r * .80, z1 - .02), (r * .86, z1 + .04 * ht), (r * .70, z1 + .08 * ht), (r * 1.08, z1 + .13 * ht), (r * 1.16, z1 + .17 * ht), (r * 1.08, z1 + .21 * ht), (r * .66, z1 + .24 * ht), (r * .74, z1 + .33 * ht), (r * .62, z1 + .43 * ht), (r * .46, z1 + .47 * ht)]; m = (7, 5, 3)[lod]
    for i in range(m): t = i / m; rr = r * (.60 - .36 * t); zz_ = z1 + ht * (.48 + .46 * t); h_ = ht * .46 / m; q += [(rr * .72, zz_), (rr, zz_ + h_ * .35), (rr * .96, zz_ + h_ * .62), (rr * .66, zz_ + h_ * .85)]
    o.append(lathe(q + [(r * .16, zt - .04 * ht), (.004, zt)], st.n(26, 8), 'rainlime', cap=False))
    if lod == 0: o.append(join([leaf(r * .34, r * .36, r * .10, 'rainlime', .3, .85, 5).mv(0, -r * 1.05, z1 + .12 * ht).rot('z', i * 20) for i in range(18)]))
    p = zuv(rough(join(o), .014, 1.6, 5 + seed)); w = p.v; nn = normals(p); lit = np.clip(nn @ nz(np.array([-.75, .45, .2])), 0, 1); d = .54 + .72 * vnoise(w * [1, 1, .35], 1.5, 20 + seed, 4) + .35 * vnoise(w, .5, 21 + seed, 2) + .18 * nn[:, 2] - .42 * lit; k = sstep(.32, .66, d) * st.pick(.90, .95, .1); b = sstep(.36, .52, vnoise(w * [1, 1, 1.4], .62, 22 + seed, 3) + .25 * (w[:, 2] < z0 + .35 * H)); c = np.array(st.pick((1.42, 1.32, 1.12), (1.9, 1.9, 1.6), (1, 1, 1))) * (1 + .12 * vnoise(w, 2.2, 23, 2))[:, None]; c = c * (1 - .75 * b[:, None]) + np.array([.85, .42, .25]) * .75 * b[:, None]; return p.cp(c=np.clip(c * (1 - k[:, None]) + np.array(st.pick((.20, .19, .17), (.5, .5, .45), (1, 1, 1))) * k[:, None], .04, 1.9))
def cyround(st, z0, zt, seed=0):
    """small round brick chedi with ringed base, bell, stucco neck and rings"""
    lod = st.lod; k = (zt - z0) / 3.95; q = [(1.16, 0), (1.18, .16), (1.12, .20), (1.10, .34), (1.02, .38), (1.02, .52), (1.06, .56), (.98, .62), (.92, .78), (.95, .84), (.86, .90), (.78, .94)]; bl = [(.74, .94), (.78, 1.02), (.75, 1.12), (.745, 1.45), (.70, 1.72), (.58, 1.92), (.42, 2.02), (.30, 2.05)]; n = st.n(40, 10); o = [lathe([(r * k, z0 + z * k) for r, z in b], n, 'oldbrick', cap=False) for b in (q, bl)]; o = [p.cp(c=dirtcol(p.v, np.full(len(p.v), d), st, 30 + seed + i, .3, black=BRICKBLACK)) for i, (p, d) in enumerate(zip(o, (.62, .40)))]
    s = lathe([(.62 * k, z0 + 1.30 * k), (.775 * k, z0 + 1.32 * k), (.77 * k, z0 + 1.5 * k), (.725 * k, z0 + 1.70 * k), (.66 * k, z0 + 1.71 * k)], n, 'oldrender', cap=False); s = dropf(s, lambda c: vnoise(c, 1.1, 32 + seed, 2) > .05) if lod < 2 else Part(); hz = z0 + 2.0 * k; r = .36 * k; tp = zt - hz; t_ = [(r * 1.05, hz), (r * 1.10, hz + .10 * tp), (r * .80, hz + .14 * tp), (r * .92, hz + .24 * tp), (r * .72, hz + .30 * tp)]; m = (7, 5, 3)[lod]
    for i in range(m): t = i / m; rr = r * (.88 - .52 * t); zz = hz + tp * (.32 + .62 * t); h_ = tp * .62 / m; t_ += [(rr * .74, zz), (rr, zz + h_ * .35), (rr * .96, zz + h_ * .60), (rr * .68, zz + h_ * .86)]
    p = lathe(t_ + [(r * .2, zt - .03 * tp), (.004, zt)], st.n(22, 7), 'limewash', cap=False); w = p.v; a = sstep(-.05, .45, vnoise(w * [1, 1, .4], 2., 33 + seed, 3)) * st.pick(.72, .92, .1); p = p.cp(c=np.array(st.pick((.84, .76, .64), (.55, .54, .46), (1, 1, 1))) * (1 - a[:, None]) + np.array([.085, .078, .068]) * a[:, None]); return rough(join(o + [s, p]), .018, 1.8, 6 + seed)
@asset('WatChetYot_SevenSpires', 'Chet Yot', 'วิหารเจ็ดยอด วัดเจ็ดยอด')
def chetyot(st):
    p = _chetyot(st); q = p.m == mid('oldbrick'); i = np.unique(np.where(p.f < 0, p.f[:, [2]], p.f)[q]); m = p.m.copy(); m[q] = mid('wornbrick'); c = p.c.copy(); c[i] = c[i] * np.array(st.pick((1.58, 2.02, 3.1), (1.7, 1.7, 1.8), (1, 1, 1))); return p.cp(m=m, c=c)   # eroded golden-brown brick of its own
def cybricks(st, bare, br):
    """what the weather did to the bare brick: holes where bricks are missing and bricks that stand out"""
    g = np.random.default_rng(431); n = (2600, 1100, 0)[st.lod]
    if n == 0: return Part()
    E = np.roll(CYO, -1, 0) - CYO; ln = np.linalg.norm(E, axis=1); j = g.choice(12, n, p=ln / ln.sum()); t = g.uniform(.03, .97, n); Q = CYO[j] + E[j] * t[:, None]; nn = np.stack([E[j, 1], -E[j, 0]], 1) / ln[j][:, None]; lo = g.random(n) < .52; z = np.where(lo, 1.95, 4.14) + .06 * (np.floor(g.uniform(1, np.where(lo, 32, 29))) + .5); P = np.c_[Q, z]; k = bare(P) & ~((np.abs(P[:, 0]) < 1.36) & (P[:, 1] < -.9)) & (vnoise(P, .9, 432, 2) > -.12); P, nn, j = P[k], nn[k], j[k]; yw = np.degrees(np.arctan2(E[j, 1], E[j, 0])); h = g.random(len(P)) < .52; o = []
    for s, e, tn in ((h, .006, br * .20), (~h, g.uniform(.012, .042, len(P)), br * 1.02)):
        ee = np.broadcast_to(e, (len(P),))[s][:, None]; o.append(strew(st, P[s] + np.c_[nn[s] * (ee - .07), np.zeros(s.sum())], yw[s], 433, (1., .6, 0.), 0 if s is h else 1.2, .22, tn))
    return join(o)
def _chetyot(st):
    lod = st.lod; o = []; g = np.random.default_rng(120); mo = st.pick(.35, 1., .1); wear = st.pick(.050, .075, .02); br = np.array(st.pick((.78, .62, .48), (.60, .56, .48), (1, 1, 1))); wv, wh = 1.0, 5.2; big = (1, 2.6, 6)[lod]
    # plinth of old brick, top paved
    PL = np.array([(-6.3, -2.5), (6.3, -2.5), (6.3, -1.3), (7.7, -1.3), (7.7, 5.8), (6.45, 5.8), (6.45, 15.9), (-6.45, 15.9), (-6.45, 5.8), (-7.7, 5.8), (-7.7, -1.3), (-6.3, -1.3)])
    o.append(wall(st, PL, [(.55, 0, .9), (.55, .22, .7), (.36, .25, .9), (.36, .52, .6), (.16, .55, .9), (.16, .86, .5), (.02, .89, .9), (.0, 1.40, .45), (.07, 1.44, .8), (.07, 1.54, 1.0), (-.10, 1.58, 1.0)], .55, 'oldbrick', wear * 2, 400, mo, br * .85, cap='oldbrick'))
    o.append(wall(st, CYO, [(.46, 1.52, .8), (.46, 1.64, .7), (.30, 1.67, .8), (.30, 1.78, .5), (.36, 1.80, .5, 'oldrender'), (.36, 1.90, .5), (.14, 1.96, .6), (.0, 1.98, .3)], .40, 'oldbrick', wear, 401, mo * .5, br, mt=dict(oldrender=(1.05, .98, .88))))
    # walls: plaster on brick, torn off in patches; bare brick on the front
    sg, rz = (.24, .5, 1.6)[lod] / big, (.125, .3, 2.)[lod] / big; p = wall(st, CYO, [(0, 1.95, .35), (0, 3.92, .12)], sg, 'oldbrick', wear * .7, 402, mo * .3, br, rz=rz, tone=.20) + wall(st, CYO, [(0, 4.14, .20), (0, 5.95, .40)], sg, 'oldbrick', wear * .7, 403, mo * .3, br, rz=rz, tone=.20)
    def ar(c): t = np.sqrt(np.maximum(1 - (c[:, 0] / wv) ** 2, 0)); return (np.abs(c[:, 0]) < wv - .04) & (c[:, 1] < -.9) & (c[:, 2] < wh - 1.04 + t)
    p = dropf(p, ar) if lod < 2 else p
    def pl_(c): a_ = np.abs(c[:, 0]); return (a_ > 1.45) & (vnoise(np.floor(c * [4, 4, 8]) / [4, 4, 8] * [1, 1, .8], .95, 404, 3) + .30 * vnoise(c * [1, 1, .7], .35, 409, 2) + .22 * sstep(.45, .0, np.abs(c[:, 2] - 4.0)) > np.where(c[:, 1] < -.2, np.where(a_ > 4.1, .02, np.where(a_ > 3.1, .26, .40)), np.where(c[:, 1] > 4.6, -.10, .22)))
    q = remat(dropf(p, lambda c: ~pl_(c)), lambda c: c[:, 2] > 0, 'oldrender'); q = skirt(q, .030) if lod < 2 else q; o += [(p if lod < 2 else dropf(p, pl_)).tint(lambda v: (1 - .34 * sstep(-.8, -1.1, v[:, 1])[:, None] * np.array(st.pick((1., .8, .5), 1., 1.))) * (1 - .40 * sstep(.02, .55, vnoise(v * [1, 1, .6], .55, 415, 3)))[:, None]), cybricks(st, lambda c: ~pl_(c), br), q.cp(c=np.clip(q.c * np.array(st.pick((1.20, 1.16, 1.06), (1.1, 1.15, 1.1), (1, 1, 1))), 0, 1.5))]
    # string course in stucco
    o.append(wall(st, CYO, [(.0, 3.90, .3), (.10, 3.94, .3), (.10, 4.02, .5), (.17, 4.05, .5), (.17, 4.12, .8), (.0, 4.17, .7)], .40, 'oldrender', wear, 405, mo * .3, st.pick((.95, .84, .70), (.6, .58, .48), (1, 1, 1))))
    # cornice of brick steps, black on top
    o.append(wall(st, CYO, [(0, 5.92, .5), (.08, 5.96, .5), (.08, 6.06, .7), (.17, 6.08, .7), (.17, 6.18, .85), (.28, 6.20, .9), (.28, 6.33, .9), (.40, 6.36, .9), (.40, 6.55, 1.0), (.33, 6.58, 1.), (.33, 6.80, 1.05), (.22, 6.86, 1.1), (-.7, 6.90, .9)], .45, 'oldbrick', wear * 1.8, 406, mo * 1.3, br * .8)); q = orientto(ngon(np.c_[offs(CYO, [-.62])[0][0], np.full(12, 6.88)], 'oldbrick'), (0, 0, 1)); o.append(q.tint(br * (.5, .46, .42)))
    # figures and columns: long sides, back, returns of the front
    D0, D1, D2 = [cydevata(st, i) for i in range(3)]; cl, cu = cycol(st, 1.90), cycol(st, 1.74); q = []; sd = lambda p_, y, z, x=6.4: p_.rot('z', 90).mv(x, y, z)
    for k_, (y, x) in enumerate(((1.25, 6.4), (3.25, 6.4), (5.55, 5.14), (7.5, 5.14), (9.5, 5.14), (11.5, 5.14), (13.45, 5.14))):
        for z in (2.28, 4.46): s_ = .98 if z < 3 else .92; q.append(sd((D0 if (k_ + (z > 3)) % 3 else D1).sc(s_), y, z, x))
    for y, x in ((.16, 6.4), (2.25, 6.4), (4.34, 6.4), (6.5, 5.14), (8.5, 5.14), (10.5, 5.14), (12.45, 5.14), (14.42, 5.14)): q += [sd(cl, y, 1.98, x + .02), sd(cu, y, 4.18, x + .02)]
    for x in (1.28, 3.85): q += [(D0 if x < 2 else D1).sc(.98).rot('z', 180).mv(x, 14.6, 2.28), D0.sc(.92).rot('z', 180).mv(x, 14.6, 4.46)]
    for x in (2.56, 4.98): q += [cl.rot('z', 180).mv(x, 14.62, 1.98), cu.rot('z', 180).mv(x, 14.62, 4.18)]
    q += [D2.sc(.94).mv(5.72, 0, 2.04), D0.sc(.80).mv(5.72, 0, 4.50), cl.mv(4.86, -1.17, 1.98), cu.mv(4.86, -1.17, 4.18)]; q = join(q); o += [q, q.sc(-1, 1, 1), cl.rot('z', 180).mv(0, 14.62, 1.98), cu.rot('z', 180).mv(0, 14.62, 4.18)]
    # passage: ring of bricks, vault, wooden door, grille
    n = (17, 9, 5)[lod]; A = _arc(wv, wh - 1.0, wh, n); op = np.r_[[(wv, 1.95)], A, [(-wv, 1.95)]]; y3 = lambda q_, y: np.c_[q_[:, 0], np.full(len(q_), y), q_[:, 1]]
    if lod < 2:
        m = (30, 16)[lod]; t = np.linspace(0, math.pi, m); vb = box(.11, .30, .27, .012, 'oldbrick'); o.append(join([vb.rot('y', 90 - math.degrees(a)).mv(math.cos(a) * (wv + .10), -1.11, wh - 1.0 + math.sin(a) * (wv + .10)).tint(br * (.72 + .3 * g.random())) for a in t])); o.append(join([box(.24, .30, .062, .008, 'oldbrick').mv(s * (wv + .085), -1.11, 1.99 + .068 * i).tint(br * (.70 + .3 * g.random())) for s in (-1, 1) for i in range(0, 34, 1 + lod)]))
    y0, y1 = -1.2, 9.0; f = grid(np.stack([y3(op, y) for y in np.linspace(y0, y1, 6)], 1), 'limewash'); c = f.v[np.where(f.f < 0, f.f[:, [2]], f.f)].mean(1); nn = np.cross(f.v[f.f[:, 2]] - f.v[f.f[:, 0]], f.v[f.f[:, 3]] - f.v[f.f[:, 1]]); f = f if (nn * (np.array([0, 4., 3.4]) - c)).sum() > 0 else f.flip(); o += [f.tint(lambda v: np.array(st.pick((.56, .52, .45), (.45, .44, .38), (1, 1, 1))) * (1 - .85 * sstep(-1.0, 4.5, v[:, 1]))[:, None]), orientto(ngon(y3(op, y1), 'steel'), (0, -1, 0)).tint((.02, .018, .016)), box(2 * wv, 10.3, .08, 0, 'concrete').tint((.55, .48, .42)).mv(0, 3.95, 1.95)]
    dr = box(wv * .94, .06, 2.35, .01, 'teakdark') + join([box(wv * .36, .03, .95, .01, 'teakdark').mv(x, -.03, z) for x in (-.22, .22) for z in (-.55, .55)]); o += [dr.rot('z', -80).mv(wv - .06, .05, 3.17), dr.rot('z', 72).mv(-wv + .06, .05, 3.17).tint(.8), box(2 * wv, .14, .14, .01, 'teakdark').mv(0, -.45, 4.36)] + ([cyl(.014, .014, .95, 6, 0, 'steel').mv(x, -.45, 4.36).tint(.9) for x in np.linspace(-.85, .85, 13)] if lod < 2 else [])
    # roof: box, towers, round chedis, small brick outlet
    o.append(wall(st, A2((-1.95, 3.75), (1.95, 3.75), (1.95, 12.1), (-1.95, 12.1)), [(.0, 6.8, .7), (0, 9.55, .4), (.10, 9.60, .6), (.10, 9.75, .8), (.20, 9.78, .8), (.20, 10.0, 1.), (.05, 10.08, 1.1)], .6, 'oldbrick', wear * 1.4, 407, mo, br, cap='oldbrick')); o.append(cytower(st, 1.62, 10.0, 16.25, 19.75, 0).mv(0, 10.1, 0)); T = cytower(st, 1.12, 6.85, 11.75, 14.1, 1); o += [T.mv(-3.6, 6.35, 0), T.rot('z', 90).mv(3.6, 6.35, 0), T.rot('z', 180).mv(3.6, 13.1, 0), T.rot('z', 270).mv(-3.6, 13.1, 0)]; R_ = cyround(st, 6.85, 10.8); o += [R_.mv(-4.75, 2.1, 0), R_.rot('z', 130).mv(4.75, 2.1, 0)]
    if lod < 2: h = prism(A2((-.62, 0), (.62, 0), (.62, .85), (0, 1.45), (-.62, .85)), 1.5, .02, 'oldbrick'); o += [rough(h, .02, 2., 8).tint(br * .7).rot('z', 90).mv(s * 4.05, 9.75, 6.86) for s in (-1, 1)] + [box(.02, .62, .74, 0, 'steel', base=True).tint((.03, .03, .03)).mv(s * 4.81, 9.75, 6.95) for s in (-1, 1)]
    # yellow cloth round the plinth, lower edge in folds
    L = np.array([(1.6, -2.62), (-6.42, -2.62), (-7.82, -1.42), (-7.82, 5.92), (-6.57, 7.1), (-6.57, 16.02), (6.57, 16.02), (6.57, 7.1), (7.82, 5.92), (7.82, -1.42), (6.42, -2.62), (2.3, -2.62)]); o.append(sash(st, L, .98, 1.70, (1.18, .50, .034), .026, .13, 13, 383, .9, 2.6, False))
    # stair of old brick with low side walls, wooden railing, two lamp posts
    o += [rough(box(2.5, .42, .20 * (i + 1), .025, 'oldbrick', base=True), .02, 1.3, 20 + i).tint(br * (.95, .80, .72)).mv(0, -5.55 + .40 * i, 0) for i in range(8)] + [rough(box(.55, 3.5, 1.05, .03, 'oldbrick', base=True), .03, 1.2, 40 + s).tint(br * .72).mv(s * 1.55, -4.3, 0) for s in (-1, 1)]; rw = np.array(st.pick((1., .62, .55), (.6, .5, .45), (1, 1, 1)))
    if lod < 2:
        bp = lathe([(.035, 0), (.05, .06), (.03, .12), (.052, .30), (.03, .48), (.05, .56), (.035, .62)], 8, 'teakdark', cap=False); rail = lambda L_: join([box(.12, .12, 1.0, .012, 'teakdark', base=True).mv(x, 0, 0) for x in (0, L_)] + [box(L_, .09, .07, .01, 'teakdark').mv(L_ / 2, 0, z) for z in (.14, .84)] + [bp.mv(L_ * (i + .5) / 9, 0, .18) for i in range(9)]).tint(rw); o += [rail(2.6).mv(2.3, -5.6, 0), rail(2.6).mv(-4.9, -5.6, 0)]
    for s in (-1, 1): o += [lathe([(.16, 0), (.16, .10), (.09, .16), (.07, .30), (.05, .40), (.045, 1.45), (.08, 1.50), (.05, 1.56)], st.n(12, 6), 'metal', cap=False).tint((.12, .13, .14)).mv(s * 1.95, -6.0, 0), loft([(.10, 1.56), (.15, 1.62), (.16, 1.88), (.22, 1.90), (.12, 2.02), (.04, 2.08), (.008, 2.24)], 'square', .006, m='metal', r=0).tint((.12, .13, .14)).mv(s * 1.95, -6.0, 0)] + [box(.02, .22, .20, 0, 'limewash').mv(.158, 0, 1.75).rot('z', 90 * i).mv(s * 1.95, -6.0, 0) for i in range(4)]
    # grass on cornice and plinth
    E_ = np.roll(CYO, -1, 0) - CYO; ln = np.linalg.norm(E_, axis=1); nw = 210; j = g.choice(12, nw, p=ln / ln.sum()); t = g.random(nw); Q = CYO[j] + E_[j] * t[:, None]; nn = np.stack([E_[j, 1], -E_[j, 0]], 1) / ln[j][:, None]; P = np.c_[Q + nn * g.uniform(-.25, .30, nw)[:, None], np.full(nw, 6.84)]; P2 = np.c_[Q + nn * g.uniform(.5, 1.1, nw)[:, None], np.full(nw, 1.57)]; P = P[vnoise(P, .35, 410, 2) > st.pick(.0, -.12, .5)]; P2 = P2[vnoise(P2, .35, 411, 2) > st.pick(.25, .0, .6)]; o += [weeds(st, P, st.pick(.40, .62, .3), 412, .30), weeds(st, P2, st.pick(.28, .5, .2), 413, .3)]
    if st.k == 'H': o.append(nightlight(st, 'slab', 'candle', 6).mv(0, 2.6, 1.99))
    return cared(st, join([q for q in o if q is not None] + [under(PL)]), 'candle', 1.1, .75, -4.72, .60).mv(0, -5.0, 0)
# <<< cyc
# >>> ktc
# ------------------------------------------------------------------ 7. Ku Tao, the melon chedi
# Photos (Wikimedia Commons): two sunny views from the left of the front, taken close below. Sizes read with f 680 px, pitch 22 degrees, eye 1.6 m, 12 m from the axis:
#  five flattened balls that get smaller: radius 2.92 / 2.05 / 1.42 / 1.08 / .77 m, middle at z 5.35 / 8.45 / 10.55 / 11.75 / 12.75; tip 15.2 m
#  lowest ball plain stucco: soot-black upper half, torn white patches at mid height, white and bare on the weather side; a smooth foot ring .95 m high
#  second ball ribbed like a melon, black, with chains of orange and white porcelain flowers over the upper half and a scalloped leaf ring at the foot
#  third ball closely set with green flowers on white, fourth white with single blue-green flowers, fifth covered in green scales
#  on four sides of every ball a tall white niche: pilasters that bend with the ball, capitals, round arch, a dark doorway in a brown frame at the back
#  stepped square base with redented corners: heavy black cornice in two steps, deep white necks between the corner piers, a white-and-orange cloth round it
#  white fence of big pointed balusters on a red rail, posts that carry small white shrines
# Colour: soot #2f2b26, stucco #d9d3c4, sill cream #cdbd94, cloth #f0a41c, rail #b01f22
KTB = ((5.35, 2.92, 3.32, 2.15), (8.45, 2.05, 7.02, 1.51), (10.55, 1.42, 9.68, .89), (11.75, 1.08, 11.24, .62), (12.75, .77, 12.24, .71))   # middle, radius, foot, half height: read again from both photographs, the balls are flat like melons
KTA = [1.72, 2.22, 2.72, 3.18]
def ktniche(st, dep=.92, lv=None):
    """niche for a ball of radius 1 with its middle at z = 0, front to -y"""
    lod = st.lod if lv is None else lv; n = (15, 8, 4)[lod]; ys = lambda z: -np.sqrt(np.maximum(1 - np.asarray(z, float) ** 2, .02)); m = 'limewash'; o = []; w, z0, zs, zt = .100, -.42, .42, .60; wt = np.array(st.pick((.90, .87, .80), (.60, .60, .52), (1, 1, 1)))
    bv = lambda b_: b_ if lod == 0 else 0; c = lambda x, z, d: np.stack([x, ys(z) - d, z], 1); zz = np.linspace(z0, zs, (12, 6, 3)[lod]); u = lambda q: orient(q)
    for s in (-1, 1):
        o.append(u(sweep(c(np.full(len(zz), s * (w + .040)), zz, .006), rect(.074, .080, bv(.006)), m, up=(1, 0, 0))).tint(wt)); o.append(u(sweep(c(np.full(len(zz), s * (w + .040)), zz, .048), rect(.036, .010, bv(.003)), m, up=(1, 0, 0))).tint(wt * .94) if lod == 0 else Part())
        for z, a, h in ((zs - .035, .090, .020), (zs + .002, .106, .030), (zs + .040, .122, .034), (z0 + .03, .094, .05))[(0, 2, 2)[lod]:(4, 4, 3)[lod]]: o.append(box(a, .125, h, bv(.005), m).rot('x', -math.degrees(math.asin(np.clip(z, -.9, .9))) * .55).mv(s * (w + .040), float(ys(z)) - .018, z).tint(wt * (.80 if z > 0 else .92)))
        if lod == 0: o.append(lathe([(.026, 0), (.023, .006), (.014, .007), (.012, .003), (.001, .003)], 14, m, cap=False).rot('x', 90).mv(s * (w + .040), float(ys(-.02)) - .050, -.02).tint(wt * .9))
    q = _arc(w + .040, zs + .06, zt + .036, n); o.append(u(sweep(c(q[:, 0], q[:, 1], .004), rect(.074, .080, bv(.007)), m, up=(0, -1, 0))).tint(wt)); q2 = _arc(w + .086, zs + .06, zt + .084, n); o.append(u(sweep(c(q2[:, 0], q2[:, 1], .010), rect(.026, .072, bv(.005)), m, up=(0, -1, 0))).tint(wt * .72) if lod < 2 else Part())
    op = np.r_[[(w, z) for z in np.linspace(z0, zs + .06, 7)[:-1]], _arc(w, zs + .06, zt, n), [(-w, z) for z in np.linspace(zs + .06, z0, 7)[1:]]]; yb = float(ys(zt)) + .14; f = c(op[:, 0], op[:, 1], .02); b = np.c_[op[:, 0], np.full(len(op), yb), op[:, 1]]
    g = grid(np.stack([f, (f + b) / 2, b], 1), m); ce = g.v[g.f].mean(1); nn = np.cross(g.v[g.f[:, 2]] - g.v[g.f[:, 0]], g.v[g.f[:, 3]] - g.v[g.f[:, 1]]); g = g if (nn * (np.array([0, -.8, .0]) - ce)).sum() > 0 else g.flip(); cr = np.array(st.pick((.80, .69, .47), (.52, .48, .38), (1, 1, 1))); o += [g.tint(cr * 1.08), orientto(ngon(b, m), (0, -1, 0)).tint(cr), box(2 * w, abs(float(ys(z0)) - yb) + .06, .03, 0, m).tint(wt * (1, .95, .82)).mv(0, (float(ys(z0)) + yb) / 2 - .02, z0 - .012)]
    o += [box(.122, .02, .52, 0, 'steel', base=True).tint((.10, .08, .07)).mv(0, yb - .012, z0 + .004)] + [box(.016, .030, .52, bv(.003), 'teakdark', base=True).mv(s * .068, yb - .018, z0 + .004) for s in ((-1, 1) if lod < 2 else ())] + ([box(.140, .030, .018, bv(.003), 'teakdark').mv(0, yb - .018, z0 + .518)] if lod < 2 else [])
    # cream sill block between the pilaster feet and the foot ring
    zz = np.linspace(-.74, z0 + .01, 5); r = lambda z: np.interp(z, [-.78, -.62, -.40], [-.90, -.965, -.962]); X = np.linspace(-w - .078, w + .078, 5); P = np.stack([np.stack([np.full(5, x), r(zz), zz], 1) for x in X]); o.append(orientto(grid(P, m), (0, -1, 0)).tint(lambda v_: np.array(st.pick((.84, .72, .47), (.60, .56, .44), (1, 1, 1))) * (.62 + .38 * sstep(-.76, -.50, v_[:, 2] + .06 * np.sin(v_[:, 0] * 40)))[:, None])); o += [orientto(grid(np.stack([P[i], P[i] + [0, .34, 0]], 1), m), (s, 0, 0)).tint(wt * .8) for i, s in ((0, -1), (-1, 1))]; o.append(orientto(grid(np.stack([P[:, -1], P[:, -1] + [0, .34, 0]], 1), m), (0, 0, 1)).tint(wt * .9))
    return join(o)
def ktflower(m='mosaic', p=5, r=.05, h=.02, lod=0):
    """porcelain flower: a low star with a raised heart, foot at z = 0"""
    a = 2 * np.pi * np.arange(2 * p) / (2 * p); R_ = np.where(np.arange(2 * p) % 2 == 0, r, r * .60); ring = np.c_[np.cos(a) * R_, np.sin(a) * R_, np.where(np.arange(2 * p) % 2 == 0, h * .25, h * .55)]
    if lod: return Part(np.r_[ring[::2] * [1, 1, 1.6], [(0, 0, h)]], np.array([(i, (i + 1) % p, p, -1) for i in range(p)]), np.zeros((p, 4, 2)) + np.array([(0, 0), (.02, 0), (.01, .02), (0, 0)]), np.full(p, mid(m)), np.ones((p + 1, 3)))
    V = np.r_[ring, [(0, 0, h)]]; F = np.array([(i, (i + 1) % (2 * p), 2 * p, -1) for i in range(2 * p)]); c = np.ones((len(V), 3)); return Part(V, F, np.zeros((len(F), 4, 2)) + np.array([(0, 0), (.02, 0), (.01, .02), (0, 0)]), np.full(len(F), mid(m)), c)
def ktball(st, i):
    lod = st.lod; zc, R, zb, Rz = KTB[i]; g = np.random.default_rng(300 + i); ns, nz_ = ((168, 84), (72, 34), (28, 13))[lod]; ns = ns if i < 2 else max(24, int(ns * (.72, .6, .5)[i - 2])); nz_ = nz_ if i < 2 else max(9, int(nz_ * .5)); th0 = math.asin(np.clip((zb + (.24 * Rz if i else 0) - zc) / Rz, -1, 1)); th = np.linspace(th0, math.pi / 2 - .02, nz_); ph = 2 * np.pi * np.arange(ns + 1) / ns; o = []; nr = 56
    rib = (.030 * np.abs(np.cos(ph * nr / 2)) ** .7)[None] * (np.cos(th) ** .5)[:, None] if i == 1 and lod < 2 else np.zeros((nz_, ns + 1)); D_ = np.stack([np.cos(th)[:, None] * np.sin(ph)[None], -np.cos(th)[:, None] * np.cos(ph)[None], np.sin(th)[:, None] * np.ones((1, ns + 1))], -1); w = vnoise(D_.reshape(-1, 3) * R, .8, 310 + i, 2).reshape(nz_, -1); P = D_ * (R * (1 + .006 * w) + rib)[..., None] * [1, 1, Rz / R] + [0, 0, zc]; us = 4.6 * 4 if i == 0 else 3. * max(1, round(2 * np.pi * R / 3)); uv_ = np.stack([ph[None] / (2 * np.pi) * us * np.ones((nz_, 1)), (th * R)[:, None] * np.ones((1, ns + 1))], -1); b = orientto(grid(P, 'rainlime', uv_), (0, 0, 1)); nn = normals(b); b = b if (nn * (b.v - [0, 0, zc])).sum() > 0 else b.flip()
    ce = b.v[np.where(b.f < 0, b.f[:, [2]], b.f)].mean(1); f_ = lambda c: (np.maximum(np.abs(c[:, 0]), np.abs(c[:, 1])) > .30 * R) & (np.minimum(np.abs(c[:, 0]), np.abs(c[:, 1])) < .118 * R * np.sqrt(np.clip(1 - (np.maximum(c[:, 2] - zc - .48 * Rz, 0) / (.125 * Rz)) ** 2, 0, 1))) & (c[:, 2] > zc - .44 * Rz); b = dropf(b, f_) if lod < 2 or i < 2 else b
    # soot: heavy above, torn at mid height; the right side of the front stays white
    v = b.v; q = (v - [0, 0, zc]) / [R, R, Rz]; a = vnoise(v, 1.5, 320 + i, 4); s = vnoise(v * [1, 1, .16], 3.2, 330 + i, 3); a2 = vnoise(v * [1, 1, 1.6], .75, 340 + i, 3); side = np.clip(q @ nz(np.array([.55, -.55, -.35])), 0, 1)
    f3 = vnoise(v, 4.2, 360 + i, 3); run = vnoise(v * [1, 1, .10], 2.6, 341 + i, 3); up = q[:, 2]
    k = {0: .90 - .20 * sstep(.05, .6, up) + .12 * a - .95 * sstep(.62, .95, side + .10 * a2 + .05 * f3) * sstep(.80, .35, up), 1: .66 + .40 * run + .20 * a - .45 * side ** 2, 2: .80 + .14 * run + .10 * a, 3: .72 + .14 * run + .10 * a, 4: .78 + .14 * run + .10 * a}[i]; k = np.clip(k, .02 if i < 2 else .56, 1) if st.k == 'N' else np.clip(k + .15, .1, 1)
    if i == 1: k = k * (.62 + .38 * np.abs(np.cos(np.arctan2(v[:, 0], -v[:, 1]) * nr / 2)) ** .6)
    wt = np.array(st.pick((1.75, 1.66, 1.45), (1.9, 1.9, 1.6), (1, 1, 1))); ms = ('tornsoot', 'rainskin', 'sootrender', 'sootrender', 'sootrender')[i]; so = np.array(st.pick({0: (1.38, 1.36, 1.30), 1: (2.0, 1.95, 1.66)}.get(i, (3.7, 3.6, 3.1)), (1.6, 1.6, 1.4), (1, 1, 1))); o.append(twotone(b.cp(c=(1 + .14 * a2 + .10 * f3)[:, None] * np.ones(3)), k, wt, so, ms=ms))
    # foot ring
    rb = math.cos(th0) * R; tw = lambda q, k: twotone(q.cp(c=np.ones((len(q.v), 3))), k, wt * .96, so * (.9 if i == 0 else 1), ms=ms)
    if i == 0: pf = [(2.36, 3.22), (2.50, 3.36), (2.66, 3.70), (2.76, 4.16), (2.74, 4.25), (2.50, 4.31)]
    else: h = .20 * Rz; pf = [(rb + .09 * R, zb - .16 * Rz), (rb + .10 * R, zb), (rb + .06 * R, zb + h * .75), (rb + .10 * R, zb + h * .92), (rb + .08 * R, zb + h * 1.2), (rb - .03, zb + h * 1.3)]
    q = lathe(np.array(resample(np.c_[np.array(pf), np.zeros(len(pf))], (16, 7, 5)[lod])[:, :2]) if i == 0 else pf, ns, 'rainlime', cap=False); a = vnoise(q.v * [1, 1, .15], 2.6, 350 + i, 3); a2 = vnoise(q.v, 1.1, 351 + i, 3); k = .62 + .45 * a + .30 * a2 - (.9 * sstep(.55, .92, nz(q.v * [1, 1, 0]) @ np.array([.707, -.707, 0]) + .10 * a2) - .12 if i == 0 else .22); o.append(tw(q, np.clip(k, .05, 1)))
    if i and lod < 2:                                                          # leaf ring
        m = int(round(2 * math.pi * rb / (.17 * R ** .5))); lf = leaf(.24 * Rz, 2 * math.pi * rb / m * 1.02, .04 * R, 'limewash', .10, .8, 6 if lod == 0 else 4); o.append(join([lf.mv(0, -rb - .095 * R, zb - .02 * Rz).rot('z', 360 * j / m) for j in range(m)]).tint(lambda v_: np.array(st.pick((.93, .90, .82), (.5, .5, .43), 1)) * (1 - .55 * sstep(.0, .5, vnoise(v_, 1.4, 9, 2)))[:, None]))
    # porcelain flowers
    if i and lod < 2:
        T, C, Sz = [], [], []; pal = {1: [(.85, .34, .06), (.90, .86, .70), (.78, .55, .14), (.45, .58, .34)], 2: [(.70, .70, .62), (.34, .40, .30), (.62, .46, .26), (.74, .72, .62)], 3: [(.80, .80, .74), (.36, .40, .38), (.72, .70, .62)], 4: [(.70, .70, .62), (.34, .40, .33), (.62, .60, .52)]}[i]
        if i == 1: cols = [(2 * np.pi * (j + .5) / nr * 1., t) for j in range(nr) for t in np.linspace(-.14, 1.02, 16)]; fr = .053
        else: dz = {2: .100, 3: .098, 4: .086}[i]; fr = {2: .045, 3: .043, 4: .038}[i]; cols = [(2 * np.pi * (j + .5 * (r % 2)) / max(6, int(2 * np.pi * R * math.cos(t) / (dz * 1.1))), t) for r, t in enumerate(np.arange(th0 + .16, 1.40, dz / Rz)) for j in range(max(6, int(2 * np.pi * R * math.cos(t) / (dz * 1.1))))]
        A = np.array(cols); A[:, 0] = A[:, 0] if i > 1 else 2 * np.pi * (np.round((A[:, 0] / (2 * np.pi)) * nr - .5)) / nr; d = np.c_[np.cos(A[:, 1]) * np.sin(A[:, 0]), -np.cos(A[:, 1]) * np.cos(A[:, 0]), np.sin(A[:, 1])]; p = d * ((R + (.030 * np.cos(A[:, 1]) ** .5 if i == 1 else 0))[:, None] if i == 1 else R) * [1, 1, Rz / R]; d = nz(d * [1, 1, R / Rz]); keep = ~((np.minimum(np.abs(p[:, 0]), np.abs(p[:, 1])) < .215 * R) & (p[:, 2] < .74 * Rz) & (np.maximum(np.abs(p[:, 0]), np.abs(p[:, 1])) > .3 * R)); keep &= g.random(len(p)) > st.pick(.04, .30, 0)
        if lod: keep &= np.arange(len(p)) % 3 == 0
        p, d = p[keep], d[keep]; e = nz(np.cross(np.broadcast_to([0, 0, 1.], d.shape), d) + 1e-9); f2 = np.cross(d, e); M = np.stack([e, f2, d], 2); ci = (np.arange(len(p)) % len(pal)) if i != 1 else (np.round(A[keep, 1] * 12).astype(int) % 2 + 2 * (np.round(A[keep, 0] * nr / 2 / np.pi).astype(int) % 2)); fl = ktflower('stone' if False else 'limewash', 5 if i < 4 else 4, fr * (1 + .7 * lod), .024, lod)
        for c_ in range(len(pal)):
            j = ci == c_
            if j.any(): o.append(arr(fl, M[j], p[j] + [0, 0, zc]).tint(np.array(pal[c_]) * st.pick(.88, .5, 1)))
    nc = ktniche(st, lv=2 if lod == 1 and i > 1 else None)
    o += [nc.sc(R, R, Rz).mv(0, 0, zc).rot('z', 90 * j) for j in range(4)]
    return join(o)
def ktshrine(st):
    """fence post: tapering pedestal and a small open white shrine with a tiered roof"""
    m = 'limewash'
    if st.lod == 2: return loft([(.24, 0), (.22, 1.0), (.17, 1.2), (.19, 1.54), (.09, 1.8), (.004, 2.24)], 'square', 0, m=m, r=0)
    o = [loft([(.24, 0), (.24, .10), (.20, .14), (.19, .86), (.25, .92), (.25, 1.02), (.18, 1.06), (.21, 1.12), (.21, 1.17), (.15, 1.21)], 'square', .01 * (st.lod == 0), m=m, r=0)] + [lathe([(.030, 0), (.042, .05), (.026, .10), (.036, .20), (.026, .27), (.036, .30)], (8, 4, 4)[st.lod], m, cap=False).mv(x, y, 1.21) for x in (-.105, .105) for y in (-.105, .105)] + [box(.13, .13, .29, 0, m, base=True).tint((.16, .15, .13)).mv(0, 0, 1.21), loft([(.17, 1.50), (.19, 1.54), (.13, 1.60), (.13, 1.66), (.15, 1.69), (.09, 1.75), (.09, 1.80), (.105, 1.83), (.05, 1.90), (.026, 2.02), (.004, 2.24)], 'square', .006 * (st.lod == 0), m=m, r=0)]
    if st.lod < 1: o += [leaf(.17, .16, .04, m, .1, .8, 5).mv(0, -.18, 1.50).rot('z', a) for a in (0, 90, 180, 270)] + [leaf(.12, .07, .03, m, .5, .8, 4).mv(0, -.26, 1.50).rot('z', a) for a in (45, 135, 225, 315)]
    return join(o)
@asset('WatKuTao_Chedi', 'Chang Phueak', 'เจดีย์วัดกู่เต้า')
def kutao(st):
    lod = st.lod; o = []; g = np.random.default_rng(300); mo = st.pick(.22, .95, .1); lime = np.array(st.pick((.90, .87, .80), (.60, .60, .52), (1, 1, 1))); wear = st.pick(.014, .032, .008); seg = .30
    o.append(wall(st, SQ(7.6), [(0, 0, .3), (0, .06, .4), (-.03, .075, .3), (-3.4, .08, .4)], .9, 'concrete', .008, 360, mo * .4, (.82, .80, .75)))
    low = [(1.05, .06, .55, 'rainlime'), (1.05, .34, .30, 'rainlime'), (.95, .40, .8, 'sootrender'), (.78, .44, .7, 'sootrender'), (.78, .62, .22, 'rainlime'), (.88, .66, .5, 'rainlime'), (.88, .76, .8, 'sootrender'), (.60, .82, .8, 'sootrender'), (.52, .96, .25, 'rainlime'), (.62, 1.02, .4, 'rainlime'), (.62, 1.12, .8, 'sootrender'), (.42, 1.18, .6, 'sootrender'), (.42, 2.16, .30, 'rainlime'), (.54, 2.20, .40, 'sootrender'), (.54, 2.30, .55, 'sootrender'), (.36, 2.36, .60, 'rainlime'), (.22, 2.42, .50, 'rainlime'), (-.05, 2.52, .38, 'limewash'), (-.07, 2.64, .30, 'rainlime'), (.14, 2.78, .45, 'rainlime'), (.42, 2.84, .45, 'rainlime'), (.56, 2.88, .8, 'sootrender'), (.56, 3.04, .62, 'rainlime'), (.46, 3.08, 1.0, 'sootrender'), (.46, 3.18, .70, 'rainlime'), (.30, 3.21, 1.0, 'sootrender'), (.30, 3.29, .8, 'rainlime'), (.06, 3.32, 1.0, 'sootrender'), (-.9, 3.34, 1.0, 'sootrender')]
    o.append(wall(st, strips(KTA, .20, .035), low, seg, 'sootrender', wear, 361, mo * .5, np.array(st.pick((4.6, 4.7, 5.0), (4.2, 4.2, 3.9), (1, 1, 1))), rz=.16, tone=.18, mt=dict(limewash=st.pick((.150, .138, .124), (.25, .26, .31), (1, 1, 1)), rainlime=st.pick((.278, .268, .240), (.33, .345, .42), (1, 1, 1))))); o.append(orientto(ngon(np.c_[redent([a - .85 for a in KTA]), np.full(16 + 12, 3.335)], 'blackstucco'), (0, 0, 1)).tint(1.1) if len(redent([a - .85 for a in KTA])) == 28 else Part())
    o += [ktball(st, i) for i in range(5)]
    # finial
    zt = KTB[4][0] + KTB[4][3] - .06; o += [lathe([(.17, 0), (.17, .05), (.11, .09), (.07, .22), (.045, .34), (.02, .36)], st.n(18, 8), 'limewash', cap=False).mv(0, 0, zt), lathe([(.04, 0), (.10, .03), (.17, .10), (.18, .16), (.12, .24), (.06, .30), (.035, .36), (.05, .40), (.02, .46), (.016, 1.10), (.034, 1.16), (.024, 1.22), (.001, 1.40)], st.n(18, 8), 'goldskin', cap=False).tint(st.pick(1, .6, 1)).mv(0, 0, zt + .34)]
    if lod < 2: o += [lathe([(.001, 0), (.026, .02), (.001, .045)], 6, 'gem', cap=False).tint((1.3, .15, .25)).mv(.19 * math.cos(a), .19 * math.sin(a), zt + .44) for a in np.linspace(0, 2 * np.pi, 13)[:-1]] if 'gem' in MATS else [lathe([(.001, 0), (.026, .02), (.001, .045)], 6, 'paint', cap=False).tint((1.0, .12, .18)).mv(.19 * math.cos(a), .19 * math.sin(a), zt + .44) for a in np.linspace(0, 2 * np.pi, 13)[:-1]]
    # cloth round the base: white above, orange below, soft folds
    pl = redent([a + .47 for a in KTA]); hull = np.array([p for p in pl if True]); H_ = [(KTA[0] + .50, -KTA[3] - .50), (KTA[3] + .50, -KTA[0] - .50)]; Q = np.concatenate([np.array(H_) @ np.array([[math.cos(a), math.sin(a)], [-math.sin(a), math.cos(a)]]) for a in (0, np.pi / 2, np.pi, 3 * np.pi / 2)]); L = resample(np.c_[np.r_[Q, Q[:1]], np.zeros(9)], (150, 60, 25)[lod]); r = np.linalg.norm(L[:, :2], axis=1); u = np.linspace(0, 1, len(L)) * 26; n_ = nz(L * [1, 1, 0]); sag = .035 * np.sin(u * 3.1) + .02 * np.sin(u * 7.3); tn = st.pick(1., .5, 1)
    o += [sash(st, Q, 1.80, 2.17, (1.05, 1.0, .92), .020, .035, 5, 381, .5), sash(st, Q, 1.20, 1.90, (1.18, .56, .036), .024, .115, 15, 382, 1.)]
    # fence
    F_ = 6.95; bl = box(.10, .10, 1.02, 0, 'limewash', base=True) if lod == 2 else lathe([(.050, 0), (.046, .12), (.078, .30), (.044, .50), (.076, .74), (.050, .94), (.001, 1.12)] if lod == 1 else [(.050, 0), (.066, .03), (.050, .07), (.044, .12), (.074, .24), (.080, .33), (.046, .46), (.056, .50), (.044, .54), (.072, .68), (.076, .78), (.050, .94), (.022, 1.05), (.001, 1.12)], (12, 6, 4)[lod], 'limewash', cap=False).tint(st.pick((1, .985, .95), (.66, .66, .58), 1)); sh = ktshrine(st).tint(st.pick((1, .985, .95), (.66, .66, .58), 1)); nb = 6; q = []
    W_ = 2 * F_ / nb
    for j in range(nb):
        x0 = -F_ + W_ * j; q.append(sh.sc(1.25, 1.25, 1).mv(x0, -F_, .12))
        if st.k == 'H' and j == 4: continue
        q += [bl.mv(x0 + W_ * (k_ + .5) / 9 + (.06 if k_ == 0 else -.06 if k_ == 8 else 0), -F_, .24) for k_ in range(9)][::(1 if lod < 2 else 3)] + [box(W_ - .4, .16, .16, 0 if lod else .02, 'limewash').tint(st.pick((.95, .93, .88), (.6, .6, .5), 1)).mv(x0 + W_ / 2, -F_, .18), box(W_ - .4, .045, .05, 0 if lod else .006, 'paint').tint(st.pick((1., .18, .18), (.45, .22, .2), 1)).mv(x0 + W_ / 2, -F_, .74)]
    q = join(q); o += [q.rot('z', 90 * j) for j in range(4)]
    # plants
    a = g.uniform(0, 2 * np.pi, 60); P = np.c_[np.cos(a) * 3.6, np.sin(a) * 3.6, np.full(60, 3.33)]; P = P[(np.max(np.abs(P[:, :2]), 1) < 3.4)][:st.pick(8, 40, 3)]; o.append(weeds(st, P, st.pick(.22, .4, .2), 370, .3))
    if st.k == 'H': P = np.c_[g.uniform(-6.6, 6.6, (160, 2)), np.full(160, .08)]; P = P[np.max(np.abs(P[:, :2]), 1) > 4.4]; o.append(weeds(st, P, .5, 372, .4)); o += [box(.70, .44, .11, .02, 'rainlime', base=True).tint(.8).rot('z', 5).mv(3.1, -6.95, .255), vigil(st, 1.3, 'krathong').mv(3.1, -6.96, .365)]
    return plumb(join([q for q in o if q is not None] + [under(SQ(3.9))]))
# <<< ktc
