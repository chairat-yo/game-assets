"""Street set rebuilt from photographs, part 3: the shophouses of Chiang Mai. Front looks to -y, z = 0 is the pavement, the origin is the middle of the plot (4 x 12 m)."""
import numpy as np, math
from .geo import *
from . import kit as K
from .assets import asset
from .a_props import A3, RG, sin, cos, pi, bx, rd, rr, ringt, pipe, rod, wire, turn, ball, both, soft, slab, cutslab, agree, tuft, ivy2 as ivy, blade, plate, bolt
from .b_street import lin, paint, mark, mark_on, ruv, asp, stool, verts_of, chips
T3 = lambda st, t: t[st.lod]
# ------------------------------------------------------------------ walls
def prune(p):
    """drop points that no face uses"""
    u, i = np.unique(p.f[p.f >= 0], return_inverse=True); f = p.f.copy(); f[p.f >= 0] = i.ravel(); return p.cp(v=p.v[u], c=p.c[u], f=f)
def steps(a, b, q, s):
    """grid lines from a to b through the values q, about s apart"""
    q = sorted({a, b, *[v for v in q if a + 1e-6 < v < b - 1e-6]}); return np.unique(np.concatenate([np.linspace(u, v, max(1, int(round((v - u) / s))) + 1) for u, v in zip(q[:-1], q[1:])]).round(5))
def wall(st, x0, x1, z0, z1, holes=(), d=.14, m='cityrender', c=(1, 1, 1), sg=(.11, .22), rc=None, zs=()):
    """rendered wall in the plane y = 0 looking to -y. holes: openings (x0, z0, x1, z1) whose sides go d deep; one that starts at z0 has no sill"""
    k = (1, 3.4, 60)[st.lod]; X = steps(x0, x1, [h[i] for h in holes for i in (0, 2)], sg[0] * k); Z = steps(z0, z1, [h[i] for h in holes for i in (1, 3)] + list(zs), sg[1] * k); XX, ZZ = np.meshgrid(X, Z)
    g = agree(grid(np.stack([XX, 0 * XX, ZZ], -1), m, np.stack([XX, ZZ], -1)), np.broadcast_to((0, -1., 0), XX.shape + (3,))); q = g.v[g.f].mean(1); keep = np.ones(len(q), bool)
    for h in holes: keep &= ~((q[:, 0] > h[0]) & (q[:, 0] < h[2]) & (q[:, 2] > h[1]) & (q[:, 2] < h[3]))
    o = [prune(g.cp(f=g.f[keep], uv=g.uv[keep], m=g.m[keep])).tint(c)]; rc = c if rc is None else rc
    for h in holes:
        a, b = X[(X >= h[0] - 1e-6) & (X <= h[2] + 1e-6)], Z[(Z >= h[1] - 1e-6) & (Z <= h[3] + 1e-6)]
        for ln, N in ((np.stack([np.full(len(b), h[0]), 0 * b, b], 1), (1., 0, 0)), (np.stack([np.full(len(b), h[2]), 0 * b, b], 1), (-1., 0, 0)), (np.stack([a, 0 * a, np.full(len(a), h[3])], 1), (0, 0, -1.)), (np.stack([a, 0 * a, np.full(len(a), h[1])], 1), (0, 0, 1.))):
            if N[2] > 0 and h[1] <= z0 + 1e-6 or N[2] < 0 and h[3] >= z1 - 1e-6: continue
            P = np.stack([ln, ln + [0, d, 0]]); s = ln[:, 2] if N[0] else ln[:, 0]; o.append(agree(grid(P, m, np.stack([np.stack([s, 0 * s], -1), np.stack([s, 0 * s + d], -1)])), np.broadcast_to(N, P.shape)).tint(rc))
    return join(o)
def bar(st, x0, x1, sec, m='cityrender', c=(1, 1, 1), sg=.12, jit=0., seed=0, caps=(1, 1), r=.012):
    """beam along x with the section sec [(y, z), ...] whose corners are rounded r; jit: worn, uneven edges"""
    s = _round(A3(sec, float), r if st.lod < 2 else 0, 2 if not st.lod else 1); X = np.linspace(x0, x1, max(1, int((x1 - x0) / (sg * (1, 3.4, 60)[st.lod]))) + 1); P = np.stack([np.stack([np.full(len(s), x), s[:, 0], s[:, 1]], 1) for x in X])
    if jit and st.lod == 0: n = vnoise(P.reshape(-1, 3), 9, seed, 3).reshape(P.shape[:2]); e = np.exp(-np.minimum(np.abs(P[..., 0] - x0), np.abs(P[..., 0] - x1)) / .03); c0 = s.mean(0); P[..., 1:] += (c0 - s)[None] / np.linalg.norm(c0 - s, axis=1).clip(1e-6)[None, :, None] * (jit * np.clip(n + .2, 0, 1) * (1 - e))[..., None]
    L = np.r_[0, np.linalg.norm(np.diff(np.r_[s, s[:1]], axis=0), axis=1).cumsum()]; U = np.stack([np.stack([np.full(len(L), x), L], 1) for x in X]); return orient(grid(np.concatenate([P, P[:, :1]], 1), m, U) + (ngon(P[0], m) if caps[0] else Part()) + (ngon(P[-1], m, True) if caps[1] else Part())).tint(c)
def agree_box(st, x, y, z0, z1, w, d, m='cityrender', c=(1, 1, 1), sg=.22, seed=0, jit=0.):
    """pier or fin: upright box round (x, y) with worn edges, fine enough for stains"""
    s = _round(A3([(-w / 2, -d / 2), (w / 2, -d / 2), (w / 2, d / 2), (-w / 2, d / 2)], float), min(.014, w * .2) if st.lod < 2 else 0, 2 if not st.lod else 1); Z = np.linspace(z0, z1, max(1, int((z1 - z0) / (sg * (1, 3.4, 60)[st.lod]))) + 1); P = np.stack([np.stack([x + s[:, 0], y + s[:, 1], np.full(len(s), z)], 1) for z in Z])
    if jit and not st.lod: n = vnoise(P.reshape(-1, 3), 8, seed, 3).reshape(P.shape[:2]); P[..., :2] -= (s / np.linalg.norm(s, axis=1)[:, None])[None] * (jit * np.clip(n, 0, 1))[..., None]
    L = np.r_[0, np.linalg.norm(np.diff(np.r_[s, s[:1]], axis=0), axis=1).cumsum()]; U = np.stack([np.stack([L, np.full(len(L), z)], 1) for z in Z]); return orient(grid(np.concatenate([P, P[:, :1]], 1), m, U) + ngon(P[0], m, True) + ngon(P[-1], m)).tint(c)
def _round(s, r, n):
    """corners of a closed outline cut round"""
    if not r: return s
    o = []; k = len(s)
    for i in range(k):
        p, a, b = s[i], s[i - 1] - s[i], s[(i + 1) % k] - s[i]; la, lb = np.linalg.norm(a), np.linalg.norm(b); q = min(r, la * .45, lb * .45); A, B = p + a / la * q, p + b / lb * q
        for t in np.linspace(0, 1, n + 1): o.append((1 - t) ** 2 * A + 2 * t * (1 - t) * p + t * t * B)
    return A3(o)
def weather(st, p, lines=(), damp=None, seed=0, amt=1., ms=None):
    """age in the vertex tint: uneven paint, rain streaks below the edges `lines` (x0, x1, z, length, strength), rising damp above the height damp"""
    if st.lod == 2: lines, damp = (), None                                         # only corner points are left there: a streak would darken the whole wall
    v = p.v; amt = amt * st.pick(1.2, 1.5, .4); w = np.ones(len(v), bool) if ms is None else np.any([verts_of(p, m) for m in ms], 0); f = 1 + .08 * vnoise(v, .9, seed, 3)
    for x0, x1, z, L, a in lines:
        s = np.clip(.5 + .6 * vnoise(v * [1, 1, .08], 6.0, seed + int(z * 10), 3), 0, 1); q = (v[:, 2] <= z + .02) & (v[:, 0] > x0 - .02) & (v[:, 0] < x1 + .02); f = f * np.where(q, np.clip(1 - a * amt * np.exp(-np.clip(z - v[:, 2], 0, None) / (L * (.25 + 1.5 * s ** 2))) * (.25 + 1.0 * s ** 2), .22, 1), 1)
    if damp is not None: f = f * np.clip(1 - .42 * amt * np.exp(-np.clip(v[:, 2] - damp, 0, None) / (.16 + .22 * np.clip(.5 + vnoise(v * [1, 1, 0], 2.2, seed + 5, 3), 0, 1))), .3, 1)
    return p.cp(c=np.where(w[:, None], p.c * f[:, None] ** A3([.94, 1., 1.10]), p.c))
def flakes(st, x0, x1, z0, z1, y, n, seed, cs=('#8b8272', '#5d574c', '#a39a86'), r=(.006, .05), line=None, m='cityrender'):
    """places where the paint has come off, on a wall in the plane y that looks to -y: patches in groups, none beyond the rectangle; line: along this polyline instead"""
    if not n or st.lod: return Part()
    g = RG(seed); q = 5 + n // 12; C = np.c_[x0 + (x1 - x0) * g.random(q), z0 + (z1 - z0) * g.random(q)]
    if line is not None: L = A3(line, float); t = np.sort(g.random(q)) * (len(L) - 1); C = np.stack([np.interp(t, np.arange(len(L)), L[:, i]) for i in (0, 1)], 1)
    o = []
    for i in range(n):
        c = C[g.integers(q)] + g.normal(size=2) * ([.10, .06] if line is None else [.006, .22]); R = r[0] + (r[1] - r[0]) * g.random() ** 2.2; k = 7 + g.integers(4); a = np.sort(g.random(k)) * 2 * pi; ra = R * (.55 + .7 * g.random(k)); P = np.c_[c[0] + ra * cos(a) * 1.25, c[1] + ra * sin(a)]
        P = np.c_[P[:, 0].clip(x0, x1), P[:, 1].clip(z0, z1)]
        if np.ptp(P[:, 0]) < .003 or np.ptp(P[:, 1]) < .003: continue
        o.append(agree(ngon(np.c_[P[:, 0], np.full(k, y - .0004 * (1 + i % 3)), P[:, 1]], m), (0, -1., 0)).tint(lin(cs[g.integers(len(cs))]) * (.8 + .4 * g.random())))
    return join(o)
def base(x0, x1, y0, y1, z=.012, m='citycrete'):
    """floor that closes a house from below"""
    return agree(grid(A3([[[x0, y0, z], [x1, y0, z]], [[x0, y1, z], [x1, y1, z]]], float), m), np.broadcast_to((0, 0, 1.), (2, 2, 3))).tint((.4, .38, .34))
def room(st, w, h, cell, m='cityroom', c=(1, 1, 1), crop=(0, 0, 1, 1)):
    """picture of a room behind a pane, lower left corner at the origin, looking to -y"""
    u0, v0 = cell % 4 / 4, 1 - (cell // 4 + 1) / 4; a, b, e, f = crop; U = A3([[[u0 + a / 4, v0 + b / 4], [u0 + e / 4, v0 + b / 4]], [[u0 + a / 4, v0 + f / 4], [u0 + e / 4, v0 + f / 4]]]); P = A3([[[0, 0, 0], [w, 0, 0]], [[0, 0, h], [w, 0, h]]]); return agree(grid(P, m, U), np.broadcast_to((0, -1., 0), P.shape)).tint(c)
# ------------------------------------------------------------------ windows, grilles, gates
def leaf(st, w, h, c, fw=.050, t=.032, kind='frost', cell=0, seed=0, m='stpaint'):
    """casement from x = 0 to w, z = 0 to h: painted timber frame, putty line, one pane. kind: frost, room (cell of the picture sheet), none, shard, board"""
    g = RG(seed); H = st.k == 'H'; o = []
    if st.lod < 2: o += [bx(st, w - .003, t, fw, .004, m).mv(w / 2, 0, z) for z in (fw / 2, h - fw / 2)] + [bx(st, fw, t, h - 2 * fw, .004, m).mv(x, 0, h / 2) for x in (fw / 2, w - fw / 2)]; o = [join(o).tint(A3(c) * (.92 + .16 * g.random()))]
    a = fw - .004 if st.lod < 2 else 0; q = lambda m_, c_: agree(grid(A3([[[a, .004, a], [w - a, .004, a]], [[a, .004, h - a], [w - a, .004, h - a]]]), m_), np.broadcast_to((0, -1., 0), (2, 2, 3))).tint(c_)
    if kind == 'frost': o.append(q('cityenamel', lin('#66717a' if not H else '#4b5049') * (.85 + .35 * g.random())))
    elif kind == 'room': o.append(room(st, w - 2 * a, h - 2 * a, cell).mv(a, .004, a))
    elif kind == 'shard':
        for i in range(5 if st.lod < 2 else 2):
            e = g.integers(4); t0 = g.random() * .6; L = .15 + .3 * g.random(); dp = (.10 + .22 * g.random()) * min(w, h); W_, H_ = w - 2 * a, h - 2 * a; E = [((t0 * W_, 0), (min(t0 + L, 1) * W_, 0), (0, 1)), ((t0 * W_, H_), (min(t0 + L, 1) * W_, H_), (0, -1)), ((0, t0 * H_), (0, min(t0 + L, 1) * H_), (1, 0)), ((W_, t0 * H_), (W_, min(t0 + L, 1) * H_), (-1, 0))][e]; A, B, n = A3(E[0]), A3(E[1]), A3(E[2]); tip = A + (B - A) * g.random() + n * dp; V = A3([[a + x, .004, a + z] for x, z in (A, B, tip)]); s = Part(V, A3([[0, 1, 2, -1]]).astype(int), None, mid('cityenamel')).tint(lin('#5c665f')); o += [s, s.flip().mv(0, .003, 0)]
    elif kind == 'board': o += [bx(st, w * 1.06, .022, .15, .003, 'silverwood').tint(lin('#8a8478') * (.7 + .5 * g.random())).rot('y', 7 * g.normal()).mv(w / 2, -.03, h * (i + .5) / 5) for i in range(5)]
    return join(o)
def casements(st, x0, z0, x1, z1, n, c, seed=0, openl=(), kinds=None, y=.05, dark=True):
    """row of n side-hung windows in the opening, with outer frame; openl: {index: angle}. A dark room lies behind the open ones"""
    g = RG(seed); w = (x1 - x0 - .06) / n; h = z1 - z0 - .06; o = []; openl = dict(openl); kinds = kinds or {}
    if st.lod < 2: o.append((bx(st, x1 - x0, .06, .045, .004, 'stpaint').mv((x0 + x1) / 2, 0, z1 - .022) + bx(st, x1 - x0, .07, .045, .004, 'stpaint').mv((x0 + x1) / 2, -.005, z0 + .022) + join([bx(st, .040, .055, z1 - z0 - .09, .004, 'stpaint').mv(x, .012, (z0 + z1) / 2) for x in np.linspace(x0 + .02, x1 - .02, n + 1)])).tint(A3(c) * .92))
    for i in range(n):
        a = openl.get(i, 0) if st.lod < 2 else 0; k = kinds.get(i, 'frost'); cell = 0
        if isinstance(k, int): k, cell = 'room', k
        L = leaf(st, w - .012, h - .02, c, kind=k, cell=cell, seed=seed * 7 + i); side = -1 if i % 2 == 0 else 1; X = x0 + .03 + i * w + .006
        if a: L = L.mv(-(w - .012) if side > 0 else 0, 0, 0).rot('z', a if side > 0 else -a).mv(X + (w - .012 if side > 0 else 0), -.03, z0 + .04); L = L + L.cp(f=L.f[verts_face(L, ('cityenamel', 'cityroom'))], uv=L.uv[verts_face(L, ('cityenamel', 'cityroom'))], m=L.m[verts_face(L, ('cityenamel', 'cityroom'))]).flip()
        else: L = L.mv(X, -.012, z0 + .04)
        o.append(L)
        if (a or k in ('none', 'shard', 'board')) and dark: o.append(room(st, w, h + .04, (6, 7)[i % 2], c=(.6, .6, .6)).mv(X - .006, .10, z0 + .02))
    return join(o).mv(0, y, 0)
def verts_face(p, ms): return np.isin(p.m, [mid(m) for m in ms])
def grille(st, x0, z0, x1, z1, kind='bars', c=(.05, .05, .055), y=0., s=.115, r=.0055):
    """window grille of iron: bars, squares (with small rings) or diamonds"""
    if st.lod == 2: return Part()
    o = []; k = st.lod + 1; f = lambda a, b, r_=r: o.append(rod(st, (a[0], y, a[1]), (b[0], y, b[1]), r_, 'metal', 5, bev=0)); s = s * (1, 2)[st.lod]
    for q in ((x0, z0, x1, z0), (x0, z1, x1, z1), (x0, z0, x0, z1), (x1, z0, x1, z1)): f(q[:2], q[2:], r * 1.5)
    if kind in ('bars', 'squares'):
        for x in np.arange(x0 + s, x1 - s * .4, s): f((x, z0), (x, z1))
        for z in (np.linspace(z0, z1, 4)[1:-1] if kind == 'bars' else np.arange(z0 + s, z1 - s * .4, s)): f((x0, z), (x1, z))
    if kind == 'squares' and not st.lod: o += [ringt(st, s * .30, r * .7, 'metal', 10, 4).rot('x', 90).mv(x, y, z) for i, x in enumerate(np.arange(x0 + s * 1.5, x1 - s * .4, s)) for j, z in enumerate(np.arange(z0 + s * 1.5, z1 - s * .4, s)) if (i + j) % 2 == 0]
    if kind == 'diamonds':
        w, h = x1 - x0, z1 - z0
        for t in np.arange(-h + s * .7, w, s * 1.45):
            for sg in (0, 1): a, b = max(t, 0), min(t + h, w); A, B = (a, a - t), (b, b - t); f(*( ((x0 + p[0] if not sg else x1 - p[0]), z0 + p[1]) for p in (A, B)))
    return join(o).tint(c)
def foldgate(st, x0, x1, z0, z1, gather=(.30, .06), c=(.1, .1, .11), bend=0., seed=0):
    """folding steel gate of the old shops: upright channels with crossed flats, pushed together to both sides; gather: share of the opening that each closed bundle takes"""
    W, h = x1 - x0, z1 - z0; o = []; g = RG(seed); N = max(6, int(W / .118)) // (1, 2, 8)[st.lod]; nl = max(2, int(N * gather[0] / max(sum(gather), 1e-6))); m = 'stpaint'
    X = [np.linspace(x0 + .02, x0 + W * gather[0], nl), np.linspace(x1 - W * gather[1], x1 - .02, max(2, N - nl))]
    for q in X:
        dx = (q[-1] - q[0]) / (len(q) - 1); by = lambda x, z: bend * math.sin((x - x0) * 3.1) * math.sin(z / h * 3.) if bend else 0.
        for i, x in enumerate(q): o.append(beam((x, by(x, 0), z0 + .02), (x, by(x, h), z1), .018, .026, .002 if not st.lod else 0, m, up=(0, 1, 0)))
        if st.lod < 2:
            dz = min(.42, dx * 3.4) if dx > .05 else .42; Z = np.arange(z0 + .14, z1 - dz, dz if dx > .05 else .55)
            for i in range(0, len(q) - 1):
                for z in Z[::st.lod + 1]:
                    for a, b in ((0, 1), (1, 0)): o.append(beam((q[i], -.016 + by(q[i], z), z + dz * a * .92), (q[i + 1], -.016 + by(q[i + 1], z), z + dz * b * .92), .003, .016, 0, m, up=(0, 1, 0)))
    o += [bx(st, W, .05, .05, .004, m).mv((x0 + x1) / 2, 0, z1 + .025), bx(st, W, .035, .012, .002, 'steel').mv((x0 + x1) / 2, 0, z0 + .004)]; return join(o).tint(c)
def roller(st, x0, x1, z0, z1, c, seed=0, slat=.078, d=.012, dent=0.):
    """roller shutter seen from the street: curved slats, bottom bar with two handles, side channels"""
    n = max(1, int((z1 - z0 - .06) / (slat * (1, 3, 40)[st.lod]))); z = np.linspace(z0 + .06, z1, n + 1); k = (0, .22, .5, .78, .94) if st.lod == 0 else (0, .5); yp = (0, -.8, -1., -.8, 0) if st.lod == 0 else (0, -1.); Z = np.r_[[a + (b - a) * t for a, b in zip(z[:-1], z[1:]) for t in k], z1]; Y = np.r_[np.tile(yp, n), 0] * d; X = np.linspace(x0, x1, T3(st, (9, 3, 2))); XX, ZZ = np.meshgrid(X, Z); YY = np.broadcast_to(Y[:, None], XX.shape) + dent * np.exp(-((XX - x0 - (x1 - x0) * .4) / .5) ** 2 - ((ZZ - z0 - .5) / .4) ** 2)
    g = agree(grid(np.stack([XX, YY, ZZ], -1), 'cityenamel', np.stack([XX, ZZ], -1), ), np.broadcast_to((0, -1., 0), XX.shape + (3,))); n_ = vnoise(g.v, 2.0, seed, 3); g = g.tint(A3(c)).cp(c=A3(c) * (1 + .10 * n_ - .30 * np.clip(1 - (g.v[:, 2] - z0) / .5, 0, 1) * (.5 + n_))[:, None].clip(.3)); o = [g, bx(st, x1 - x0, .036, .07, .004, 'stpaint').tint(A3(c) * .8).mv((x0 + x1) / 2, -.004, z0 + .035)]
    if st.lod < 2: o += [bx(st, .06, .07, z1 - z0, .004, 'stpaint').tint(A3(c) * .7).mv(x, 0, (z0 + z1) / 2) for x in (x0 - .02, x1 + .02)] + [pipe(st, [(x - .07, -.02, z0 + .30), (x - .07, -.06, z0 + .30), (x + .07, -.06, z0 + .30), (x + .07, -.02, z0 + .30)], .007, .02, 'steel', 6) for x in ((x0 * .7 + x1 * .3), (x0 * .3 + x1 * .7))]
    return join(o)
# ------------------------------------------------------------------ sheet roofs
def corr(st, x0, x1, path, c, pitch=.076, amp=.0088, seed=0, sheet=.74, rusty=.5, m='cityenamel', wob=0., lost=(), rc='#64392a', under=True):
    """corrugated sheets between x0 and x1 that follow path [(y, z), ...] from the top to the edge; every sheet with its own shade; wob: ragged lower edge; lost: sheets that are gone"""
    p0 = pitch * (1, 4, 1)[st.lod]; per = (6, 2, 0)[st.lod]; nx = int(round((x1 - x0) / p0)) * per + 1 if per else 2; X = np.linspace(x0, x1, nx); ph = 2 * pi * (X - x0) / p0; S = A3(path, float); S = S if st.lod else np.stack([np.interp(np.linspace(0, len(S) - 1, 1 + (len(S) - 1) * 3), np.arange(len(S)), S[:, i]) for i in (0, 1)], 1); d = nz(np.gradient(S, axis=0)); N = np.stack([-d[:, 1], d[:, 0]], 1); N = N * np.sign(N[:, 1:].sum() + N[:, :1].sum() * -.01 + 1e-9); w = amp * (sin(ph) if per else 0 * X); P = np.stack([np.stack([X, y + n[0] * w, z + n[1] * w], 1) for (y, z), n in zip(S, N)])
    if wob: P[-1, :, 2] += wob * np.abs(sin((X - x0) * 2 * pi / (pitch * 2.0))) * (.6 + .4 * vnoise(np.c_[X, X * 0, X * 0], 3, seed, 2))
    L = np.r_[0, np.linalg.norm(np.diff(S, axis=0), axis=1).cumsum()]; g = agree(grid(P, m, np.stack([np.broadcast_to(X, (len(S), nx)), np.broadcast_to(L[:, None], (len(S), nx))], -1)), np.broadcast_to(np.r_[0, N.mean(0)], P.shape)); rg = RG(seed); k = np.clip(((g.v[:, 0] - x0) / sheet).astype(int), 0, 99); sh = .80 + .40 * rg.random(100); n = vnoise(g.v * [1, .5, .5], 5, seed, 4); q = np.clip(rusty + .9 * n, 0, 1)[:, None] * min(1, rusty * 1.6)
    g = g.cp(c=(A3(c) * sh[k][:, None]) * (1 - q) + lin(rc) * (.7 + .5 * sh[k][:, None]) * q)
    if len(lost): f = g.v[g.f].mean(1); kf = ((f[:, 0] - x0) / sheet).astype(int); h = ~np.isin(kf, lost); g = prune(g.cp(f=g.f[h], uv=g.uv[h], m=g.m[h]))
    return g + (g.flip().mv(0, -N.mean(0)[0] * .007, -N.mean(0)[1] * .007).tint((.62, .60, .58)) if under else Part())
# ------------------------------------------------------------------ things on a facade
def airco(st, seed=0, c='#d6d3c6'):
    """outdoor unit of an air conditioner on two brackets, its back 6 cm from the wall y = 0; origin at the foot in the middle"""
    H = st.k == 'H'; c = lin(c if not H else '#8d8672'); o = [soft(st, .80, .28, .55, .010, .035, 'cityenamel').tint(c).mv(0, -.20, .30)]
    if st.lod < 2: o += [turn(st, [(.215, .004), (.215, -.004), (.226, -.006), (.232, 0), (.232, .004)], 28, 'cityenamel', 0, False).rot('x', 90).tint(c * .9).mv(-.13, -.343, .30), agree(ngon(np.c_[.214 * cos(np.linspace(0, 2 * pi, 25)[:-1]), np.zeros(24), .214 * sin(np.linspace(0, 2 * pi, 25)[:-1])], 'rubber'), (0, -1., 0)).tint((.6, .6, .6)).mv(-.13, -.3415, .30)] + [join([rod(st, (x, -.02, -.02), (x, -.36, -.02), .012, 'metal', 5), rod(st, (x, -.02, -.24), (x, -.34, -.03), .010, 'metal', 5)]).tint(lin('#6b6a62')) for x in (-.28, .28)]
    if not st.lod: o += [ringt(st, r, .0028, 'cityenamel', 26, 4).rot('x', 90).tint(c * .8).mv(-.13, -.350, .30) for r in (.03, .06, .09, .12, .15, .18, .205)] + [rod(st, (-.13, -.350, .30), (-.13 + .215 * cos(a), -.350, .30 + .215 * sin(a)), .0026, 'cityenamel', 4).tint(c * .8) for a in np.arange(6) * pi / 3] + [bx(st, .20, .006, .010, .001, 'cityenamel').tint(c * .72).mv(.26, -.343, .14 + .026 * i) for i in range(13)] + [pipe(st, [(.36, -.16, .16), (.47, -.16, .14), (.50, -.05, .20), (.50, -.03, .70), (.50, .03, .74)], .022, .05, 'cloth', 7).tint(lin('#b9b5a6')), pipe(st, [(.36, -.18, .10), (.46, -.18, .06), (.47, -.05, -.10), (.47, -.04, -.55)], .009, .04, 'plastic', 5).tint(lin('#8f959a'))]
    return join(o)
def spools(st, y=0., n=4, dz=.115):
    """rack with porcelain spools that carries the service cables, on a wall that looks to -y; middle at the origin"""
    if st.lod == 2: return Part()
    o = [bx(st, .035, .012, n * dz + .06, .002, 'metal').tint(lin('#6a5f52')).mv(0, y - .008, 0), rod(st, (0, y - .07, -n * dz / 2 - .02), (0, y - .07, n * dz / 2 + .02), .007, 'metal', 5).tint(lin('#6a5f52'))]
    for i in range(n): z = (i - (n - 1) / 2) * dz; o += [turn(st, [(.012, -.030), (.032, -.030), (.034, -.018), (.022, 0), (.034, .018), (.032, .030), (.012, .030)], 12, 'ceramic', 0).tint(lin(('#d8d2c2', '#6d4a34')[i % 2 == 0 and n > 2])).mv(0, y - .07, z)] + ([bx(st, .03, .07, .006, 0, 'metal').tint(lin('#6a5f52')).mv(0, y - .038, z + s * .045) for s in (-1, 1)] if not st.lod else [])
    return join(o)
def cables(st, x0, x1, y, zs, r=.007, sag=.06, seed=0):
    """black service cables between two racks"""
    if st.lod == 2: return Part()
    g = RG(seed); t = np.linspace(0, 1, T3(st, (13, 5, 2))); return join([wire(np.stack([x0 + (x1 - x0) * t, y + .004 * np.sin(t * 9 + z * 50), z - 4 * sag * (.6 + .8 * g.random()) * t * (1 - t)], 1), r * (.7 + .7 * g.random()), 5, 'rubber', cap=False).tint(lin('#1d1d1e') * (1 + g.random())) for z in zs])
def meters(st, n=1):
    """electricity meters: grey case with glass face on a wooden board, conduit from above"""
    o = [bx(st, .24 * n + .04, .018, .40, .003, 'silverwood').tint(lin('#8d8676')).mv(0, -.009, 0)]
    for i in range(n): x = (i - (n - 1) / 2) * .24; o += [soft(st, .15, .085, .20, .008, .018, 'plastic').tint(lin('#77797a')).mv(x, -.06, -.01), turn(st, [(.066, 0), (.066, .020), (.056, .034), (.002, .038)], 20, 'glaze', 0).tint((.75, .78, .78)).rot('x', 90).mv(x, -.102, .02), mark(st, 'P:meter', w=.105).mv(x, -.1425, .02), pipe(st, [(x, -.05, .09), (x, -.05, .30), (x - .02, -.02, .36)], .010, .03, 'plastic', 6).tint(lin('#2b2b2c'))]
    return join(o)
def tank(st, r=.52, h=1.35, legs=.55):
    """stainless water tank with beads on a stand of angle steel, on z = 0"""
    H = st.k == 'H'; z = np.linspace(0, h, 7); pr = [(.002, 0), (r * .96, 0)]
    for a, b in zip(z[:-1], z[1:]): pr += [(r, a + .02), (r, b - .03), (r * 1.022, b - .012)] if st.lod < 2 else [(r, a)]
    pr += [(r * .97, h + .02), (r * .55, h + .15), (.17, h + .19), (.17, h + .24), (.002, h + .25)]; o = [lathe(pr, T3(st, (40, 16, 8)), 'ststeel', 0, False).tint((.95, .95, .95) if not H else (.55, .48, .40)).mv(0, 0, legs)]; c = lin('#5b5f60' if not H else '#5a4030')
    q = r * .74; o += [beam((x * q, y * q, 0), (x * q, y * q, legs), .045, .045, 0, 'metal') .tint(c) for x in (-1, 1) for y in (-1, 1)] + [beam((-q, y * q, legs - .03), (q, y * q, legs - .03), .05, .05, 0, 'metal').tint(c) for y in (-1, 1)] + [beam((y * q, -q, legs - .03), (y * q, q, legs - .03), .05, .05, 0, 'metal').tint(c) for y in (-1, 1)] + ([beam((-q, -q, .05), (q, -q, legs - .08), .03, .006, 0, 'metal').tint(c), pipe(st, [(r - .02, 0, legs + .10), (r + .10, 0, legs + .10), (r + .10, 0, .04), (r + .10, .9, .04)], .017, .04, 'plastic', 7).tint(lin('#3b6ea3'))] if st.lod < 2 else []); return join(o)
def aerial(st, h=2.4):
    """television aerial on a thin mast"""
    o = [rod(st, (0, 0, 0), (0, 0, h), .014, 'metal', 6).tint(lin('#8a8880'))]
    if st.lod < 2: o += [rod(st, (0, -.75, h - .12), (0, .55, h - .12), .009, 'metal', 5).tint(lin('#a3a199'))] + [rod(st, (-L, y, h - .11), (L, y, h - .11), .0055, 'metal', 4).tint(lin('#a3a199')) for y, L in ((-.72, .18), (-.58, .19), (-.44, .20), (-.30, .21), (-.16, .22), (0, .26), (.18, .30), (.50, .34))[::st.lod + 1]] + [rod(st, (0, 0, h * .55), (s * .5, .4, 0), .003, 'metal', 3).tint((.4, .4, .4)) for s in (-1, 1)]
    return join(o)
def dish(st, c='#b8654a'):
    """small satellite dish, looking to -y and up; foot of its arm at the origin on the wall y = 0"""
    H = st.k == 'H'; a = np.linspace(0, 1, T3(st, (7, 4, 2))); n = T3(st, (30, 12, 8)); pr = [(max(.002, .33 * t), -.075 * (1 - t * t)) for t in a]; d = lathe(pr, n, 'cityenamel', 0, False); d = (agree_z(d, 1) + agree_z(d.mv(0, 0, -.006), -1).tint((.7, .7, .7))).tint(lin(c if not H else '#7d5a48')); o = [d.sc(.92, 1.06, 1).rot('x', 90 - 32)]
    if st.lod < 2: o += [pipe(st, [(0, -.05, -.32), (0, -.30, -.36), (0, -.42, -.10)], .008, .05, 'metal', 5).tint(lin('#8d8a82')), rod(st, (0, -.40, -.14), (0, -.35, -.04), .024, 'plastic', 8).tint(lin('#cfccc0'))]
    return join(o).mv(0, -.34, .10) + rod(st, (0, 0, 0), (0, -.24, .03), .016, 'metal', 6).tint(lin('#7d7a72')) + bx(st, .10, .012, .16, .002, 'metal').tint(lin('#7d7a72')).mv(0, -.006, 0)
def agree_z(p, s): n = normals(p)[:, 2].sum(); return p if n * s > 0 else p.flip()
def shirt(st, kind, c, seed=0, m='cloth'):
    """washing on a line: top edge at z = 0 along x. kind: shirt, trousers, towel"""
    R = dict(shirt=[(0, .10), (.015, .22), (.05, .33), (.16, .40), (.20, .37), (.205, .235), (.40, .24), (.66, .25)], towel=[(0, .32), (.3, .32), (.62, .31), (.95, .32)], trousers=[(0, .20), (.10, .22), (.45, .23), (.95, .235)])[kind]; n = T3(st, (15, 6, 3)); s = np.linspace(-1, 1, n); g = RG(seed); ph = g.random() * 9
    P = np.stack([np.stack([s * w, .018 * np.sin(s * 7 + ph + z * 3) * (.3 + z) + .05 * z * np.sin(ph), np.full(n, -z) - .012 * (1 - s * s) * (z == 0)], 1) for z, w in R]); p = slab(P, .004, m).tint(c)
    if kind == 'trousers' and st.lod < 2: p = cutslab(P, .004, m, lambda q: ~((np.abs(q[:, 0]) < .028) & (q[:, 2] < -.30))).tint(c)
    return p
def laundry(st, x0, x1, z, y, seed=0, n=5):
    """clothes on hangers and a pole"""
    g = RG(seed); H = st.k == 'H'; o = [rod(st, (x0, y, z), (x1, y, z), .011, 'bamboo', 6)]; X = np.linspace(x0 + .35, x1 - .35, n); cs = ('#c9c4b6', '#4b6a8c', '#a34a3c', '#d2a848', '#5f7a5a', '#2f3440', '#c08aa0', '#e2ddd0')
    for i, x in enumerate(X):
        if H and g.random() < .5: continue
        c = lin(cs[(i * 3 + seed) % 8]) * (1 if not H else .45); k = ('shirt', 'towel', 'shirt', 'trousers')[(i + seed) % 4]; o.append(shirt(st, k, c, seed + i).rot('z', 12 * g.normal()).mv(x + .04 * g.normal(), y, z - .03)); o.append(pipe(st, [(x - .16, y, z - .06), (x, y, z - .005), (x + .16, y, z - .06)], .003, 0, 'metal', 4) if st.lod == 0 else Part())
    return join(o)
def potplant(st, kind='broad', seed=0, r=.13, h=.24, s=1., pot='#8d4f36'):
    """plant in a pot on z = 0. kind: broad, sword, bush, flower, palm; dead stalks in the abandoned version"""
    g = RG(seed); H = st.k == 'H'; o = [lathe([(.002, .012), (r * .70, 0), (r * .74, .01), (r * .96, h * .86), (r * 1.06, h * .87), (r * 1.06, h), (r * .92, h), (r * .88, h * .84), (.002, h * .82)], T3(st, (18, 9, 6)), 'clay', 0, False).tint(lin(pot) * 2.2 if pot[1] != '2' else lin(pot) * 3)]
    n, L, w, el, bend = dict(broad=(28, .36, .16, (15, 70), .55), sword=(18, .62, .055, (68, 86), .10), bush=(210, .105, .55, (-10, 70), .3), flower=(210, .10, .6, (-10, 70), .3), palm=(16, .62, .06, (35, 80), .8))[kind]; n = max(4, n // (1, 3, 8)[st.lod]); k = (1, 1.5, 2.2)[st.lod]; a = g.random(n) * 360; e = el[0] + (el[1] - el[0]) * g.random(n); grn = lin('#7fa850') * 1.5 if not H else lin('#7a6a44')
    if kind in ('bush', 'flower'):
        q = nz(g.normal(size=(n, 3)) * [1, 1, .8] + [0, 0, .4]) * (.55 + .45 * g.random((n, 1))) * A3([.24, .24, .26]) * s; T = q + [0, 0, h + .24 * s]; b = blade(1., w, bend, 'villeaf', 3 if not st.lod else 2, .2, base=.5); c = grn * (.6 + .7 * g.random((n, 1))); c = np.where((g.random(n) < .34)[:, None], lin('#d8468a') * 1.8 * (.8 + .4 * g.random((n, 1))), c) if kind == 'flower' and not H else c
        o += [arr(b, rots('z', a) @ rots('y', -e), T, np.stack([L * k * s * (.7 + .6 * g.random(n))] * 3, 1), c)] + ([wire(A3([(0, 0, h * .8), q_ * .5 + [0, 0, h + .10], q_ + [0, 0, h + .22 * s]]), .004, 4, 'bark') for q_ in q[:9 >> st.lod]] if st.lod < 2 else [])
    else:
        z0 = h * .85 + (g.random(n) * .22 * s if kind == 'broad' else 0 * a); b = blade(1., w / L, bend, 'villeaf', T3(st, (6, 3, 2)), .22, base=.35 if kind != 'sword' else .7); S_ = L * s * (.65 + .55 * g.random(n)); o.append(arr(b, rots('z', a) @ rots('y', -e), np.stack([.02 * cos(np.radians(a)), .02 * sin(np.radians(a)), z0], 1), np.stack([S_, S_ * k, S_], 1), grn * (.55 + .75 * g.random((n, 1))) * (A3([1.25, 1.1, .7]) if kind == 'sword' else 1)))
        if kind == 'broad' and st.lod < 2: o.append(rod(st, (0, 0, h * .8), (.01, .01, h + .26 * s), .010, 'bark', 5))
    return join(o)
# ------------------------------------------------------------------ inside a shop
GOODS = ('#b8372c', '#d9a02e', '#2f6d43', '#d8d0bc', '#2f568e', '#e2e0d6', '#7d3b62', '#e07b2a', '#3a8f96', '#efe4b0')
def shelf(st, w, h, n=5, seed=0, d=.30, full=.95):
    """steel shelf full of tins, packets and bottles, front to -y, its back at y = 0, on z = 0"""
    g = RG(seed); H = st.k == 'H'; full = full if not H else .22; c = lin('#9aa19c'); Z = np.linspace(.10, h - .32, n); o = [bx(st, w, d, .022, .002, 'stpaint').tint(c).mv(0, -d / 2, z) for z in Z] + [bx(st, .03, .03, h, 0, 'stpaint').tint(c * .8).mv(x, y, h / 2) for x in (-w / 2, w / 2) for y in (-.015, -d + .015)]
    if st.lod == 2: return join(o)
    bt = lathe([(.034, 0), (.036, .004), (.036, .15), (.014, .20), (.014, .235), (.016, .235), (.016, .255), (.002, .256)], 7 if not st.lod else 5, 'glaze', 0, False); tn = lathe([(.002, 0), (.04, 0), (.04, .10), (.002, .10)], 9 if not st.lod else 5, 'cityenamel', 0, False); pk = box(1, 1, 1, 0, 'cityenamel', True); B, Tn, Bt = [], [], []
    for z in Z:
        x = -w / 2 + .05
        while x < w / 2 - .08:
            k = g.integers(3); col = lin(GOODS[g.integers(10)]) * (.7 + .5 * g.random()); m = 1 + g.integers(4) if not st.lod else 1; s = (.07 + .09 * g.random()) if k == 0 else (.084, .076)[k - 1]; sh = .10 + .16 * g.random()
            for j in range(m):
                if x > w / 2 - .08: break
                for y in ((-d + .06, -d + .15) if not st.lod else (-d + .07,)):
                    if g.random() < full: (B if k == 0 else Tn if k == 1 else Bt).append((x + s / 2, y, z + .011, s * .94, col, sh))
                x += s * (1, 1, 1)[k] * (1 if not st.lod else 1.6)
            x += .012
    if B: o.append(arr(pk, None, A3([b[:3] for b in B]), A3([(b[3], .07, b[5]) for b in B]), A3([b[4] for b in B])))
    if Tn: o += [arr(tn, None, A3([b[:3] for b in Tn]), None, A3([b[4] for b in Tn]))] + ([arr(tn, None, A3([b[:3] for b in Tn[::2]]) + [0, 0, .101], None, A3([b[4] for b in Tn[::2]]))] if not st.lod else [])
    if Bt: o.append(arr(bt, None, A3([b[:3] for b in Bt]), None, A3([b[4] for b in Bt])))
    return join(o)
def crate(st, c='#a83a2c', seed=0, bottles=True):
    """bottle crate of plastic with its bottles, on z = 0"""
    c = lin(c) if st.k != 'H' else lin(c) * .45 + lin('#5c5140') * .4; o = [bx(st, .42, .30, .012, 0, 'plastic').mv(0, 0, .008)] + [bx(st, .42, .010, z1 - z0, 0 if st.lod else .002, 'plastic').mv(0, s * .145, (z0 + z1) / 2) for s in (-1, 1) for z0, z1 in ((.0, .10), (.17, .25))] + [bx(st, .010, .28, z1 - z0, 0 if st.lod else .002, 'plastic').mv(s * .205, 0, (z0 + z1) / 2) for s in (-1, 1) for z0, z1 in ((.0, .10), (.17, .25))] + [bx(st, .02, .02, .25, 0, 'plastic').mv(x * .20, y * .14, .125) for x in (-1, 1) for y in (-1, 1)]; o = [join(o).tint(c)]
    if bottles and st.lod < 2: g = RG(seed); b = lathe([(.030, 0), (.032, .005), (.032, .15), (.013, .20), (.013, .245), (.002, .247)], 7 if not st.lod else 5, 'glaze', 0, False); q = A3([(-.155 + .078 * i, -.10 + .067 * j, .015) for i in range(5) for j in range(4)]); q = q[g.random(20) < st.pick(.9, .4, .9)]; o.append(arr(b, None, q, None, lin(('#2f5a34', '#6a4326', '#8fa7a0')[seed % 3]) * (.8 + .4 * g.random((len(q), 1)))))
    return join(o)
def sack(st, c='#d8cdb0', w=.46, h=.62, d=.26, seed=0):
    """standing sack of rice, tied at the top"""
    n = T3(st, (22, 10, 6)); a = np.linspace(0, 2 * pi, n + 1)[:-1]; R = []; g = RG(seed)
    for t, k in ((0, .84), (.03, .98), (.18, 1.05), (.45, 1.06), (.74, 1.02), (.90, .96), (.97, .84), (1., .62)): e = 3.6; R.append(np.stack([np.sign(cos(a)) * np.abs(cos(a)) ** (2 / e) * w / 2 * k, np.sign(sin(a)) * np.abs(sin(a)) ** (2 / e) * d / 2 * k * (1.1 - .75 * t ** 3), np.full(n, t * h) - (.05 * np.abs(cos(a)) if t > .9 else 0)], 1))
    P = np.stack(R); P = P + vnoise(P.reshape(-1, 3), 7, seed, 3).reshape(P.shape[:2])[..., None] * [.014, .014, 0]; return (agree(grid(P, 'cloth', wv=True), P - P.mean(1, keepdims=True)) + agree(ngon(P[-1], 'cloth'), (0, 0, 1.))).tint(lin(c))
def tube(st, L=1.2, on=True):
    """fluorescent tube on its batten, hanging side down, along x"""
    return bx(st, L, .05, .035, .003, 'stpaint').tint(lin('#c9c7bc')).mv(0, 0, .035) + rod(st, (-L / 2 + .04, 0, 0), (L / 2 - .04, 0, 0), .014, 'glow' if on else 'ceramic', 7) + (join([bx(st, .025, .035, .05, .002, 'plastic').tint((.7, .7, .68)).mv(s * (L / 2 - .025), 0, .008) for s in (-1, 1)]) if st.lod < 2 else Part())
def cloth_banner(st, w, h, parts, seed=0):
    """printed cloth on four strings: parts [(x0, x1, colour)] side by side; hangs in soft folds, middle at the origin"""
    k = (1, .12, 0)[st.lod]; fn = lambda u, v: np.stack([u, k * (.020 * np.sin(u * 5.1 + seed) * (.5 + v / h) + .012 * np.sin(u * 13 + 2 * seed + v * 4)), v - .02 * k * (1 - (2 * u / w) ** 2)], -1); o = []
    for x0, x1, c in parts: U, V = np.meshgrid(np.linspace(x0, x1, max(2, int((x1 - x0) / T3(st, (.07, .3, 9))) + 1)), np.linspace(-h / 2, h / 2, T3(st, (7, 3, 2)))); o.append(slab(fn(U, V), .003, 'cloth', uv=np.stack([U, V], -1)).tint(c))
    return join(o), fn
# ------------------------------------------------------------------ Shophouse A: concrete row of the 1970s
def creeper(st, P, seed, w=.42, n=3, size=.22, hang=False, lim=1.97):
    """climber of real leaf cards along a path on a wall that looks to -y: the stems of a_city.vines, bent along the path; hang: it comes down from the first point; lim: half width of the plot, no leaf goes over it"""
    from .a_city import vines
    P = A3(P)[::-1] if hang else A3(P); L = np.r_[0, np.linalg.norm(np.diff(P, axis=0), axis=1).cumsum()]; q = vines(st, w, L[-1], n, seed, hang, 1., -.02, size=size)
    if not len(q.f): return q
    t = np.linspace(0, L[-1], 40); C = np.stack([np.interp(t, L, P[:, k]) for k in range(3)], 1); k_ = np.ones(7) / 7; C = np.stack([np.convolve(np.pad(C[:, k], 3, 'edge'), k_, 'valid') for k in range(3)], 1); T = np.gradient(C, axis=0)[:, [0, 2]]; T /= np.maximum(np.linalg.norm(T, axis=1, keepdims=True), 1e-9)
    def f(v): z = v[:, 2]; g_ = lambda a: np.interp(z, t, a); x = v[:, 0] - w / 2; ov = np.clip(z - L[-1], 0, None) + np.clip(z, None, 0); return np.c_[np.clip(g_(C[:, 0]) + x * g_(T[:, 1]) + ov * g_(T[:, 0]), -lim, lim), g_(C[:, 1]) + v[:, 1], g_(C[:, 2]) - x * g_(T[:, 0]) + ov * g_(T[:, 1])]
    return q.map(f)

@asset('Shophouse_A', 'City', 'ตึกแถว ก')
def shophouse_a(st):
    """What the photographs show (Commons: a row on Sitthiwong Road straight from the front, April 2026, its cream unit; scale from the 4 m between the fins)
    1 three storeys, 4 m wide, about 10 m high; each house has its own paint, this one beige #9f9473 in the shade, cream #cfc6a6 above, yellow-cream #dcb566 on the bands
    2 thin party-wall fins run from the awning to the roof, white-grey, their front edge chipped down to dark mortar
    3 walls and windows stand 0.7 m back between the fins; in front of each window head hangs a deep horizontal board, above it an open slot with two small posts
    4 the slab edges are bare, cream paint left in islands between black lichen, water streaks under them
    5 one band of four side-hung windows on each floor, white-grey timber frames, frosted grey glass, one leaf open on a dark room with bars
    6 awning of rust-red corrugated iron with pale strips over the joints, valance of faded green corrugated sheet with a ragged edge, held from above by two raked pipes
    7 printed cloth banner under the awning, red on the left, yellow on the right
    8 ground floor dark: folding steel gate pushed aside, shutter box, goods, potted plants, blue barrel
    9 service cables on porcelain spools from fin to fin, small dish, air conditioner, everything grey with road dust"""
    H = st.k == 'H'; g = RG(11); o = []; tg = lambda t: t[st.lod]; W, yF, yW, yB = 2., -6., -5.26, 5.40; F1, F2, HT = 3.42, 6.38, 9.62
    beige, cream, band, white = (lin(h) for h in (('#b5a67f', '#d3c8a2', '#dcb469', '#d6d2c4') if not H else ('#7c735c', '#8b846c', '#8d7a50', '#8d897b'))); frm = lin('#cfcbbb') if not H else lin('#7d7868'); at = lambda p, y: p.mv(0, y, 0); wx = W - .12
    # ---- ground floor: pavement step, columns, beam, gate
    o.append(weather(st, bar(st, -W, W, [(-6.72, 0), (-5.6, 0), (-5.6, .12), (-6.72, .12)], 'citycrete', A3([.95, .93, .88]), .16, .010, 3), (), None, 4))
    col = lambda s: agree_box(st, s * (W - .11), -5.80, 0, 3.42, .22, .40, 'cityrender', white, seed=5 + s)
    for s in (-1, 1): o.append(weather(st, col(s), (), .12, 6 + s)); o.append(flakes(st, s * (W - .11) - .10, s * (W - .11) + .10, .15, 1.2, -6.0005, 26, 9 + s))
    bw = at(wall(st, -wx + .10, wx - .10, 2.86, 3.40, (), .1, c=beige), -5.74); o.append(weather(st, bw, [(-W, W, 3.40, .25, .6)], None, 8)); o.append(bar(st, -wx + .1, wx - .1, [(-5.74, 2.84), (-5.50, 2.84), (-5.50, 2.862), (-5.74, 2.862)], 'cityrender', beige * .8, .5, r=0))
    gx = wx - .12; op = (.24, .10) if not H else (.55, .30); o.append(foldgate(st, -gx, gx, .125, 2.80, op, lin('#3c4a44') if not H else lin('#4a3a2e'), .0 if not H else .16, 2).mv(0, -5.70, 0)); o += [bx(st, 2 * gx, .26, .10, .008, 'cityenamel').tint(lin('#6d5a48')).mv(0, -5.52, 2.80)]
    # ---- the shop behind it
    yb, zc = -2.30, 3.05; mint = lin('#a9bfae') if not H else lin('#4c5148'); fl = agree(grid(A3([[[-gx, -5.62, .125], [gx, -5.62, .125]], [[-gx, yb, .125], [gx, yb, .125]]]), 'cityterrazzo', A3([[[0, 0], [2 * gx, 0]], [[0, 3.3], [2 * gx, 3.3]]])), np.broadcast_to((0, 0, 1.), (2, 2, 3))); o.append(fl.tint((.9, .88, .82) if not H else (.45, .43, .38)))
    o.append(agree(grid(A3([[[-gx, -5.5, zc], [gx, -5.5, zc]], [[-gx, yb, zc], [gx, yb, zc]]]), 'cityrender'), np.broadcast_to((0, 0, -1.), (2, 2, 3))).tint(lin('#cbc8b8') * (1 if not H else .4)))
    for s in (-1, 1): P = A3([[[s * gx, -5.6, .12], [s * gx, yb, .12]], [[s * gx, -5.6, zc], [s * gx, yb, zc]]]); o.append(agree(grid(P, 'cityrender'), np.broadcast_to((-s * 1., 0, 0), (2, 2, 3))).tint(mint))
    for i in range(2): o.append(room(st, gx, 2.93, (8, 10)[i], c=(1, 1, 1) if not H else (.6, .6, .6)).mv(-gx + i * gx, yb - .001, .12))
    if st.lod < 2:
        for i, (x, y, rz, w_) in enumerate(((-gx + .02, -4.15, 90, 2.3), (gx - .02, -4.35, -90, 1.9))): o.append(shelf(st, w_, 2.15, 5, 4 + i).rot('z', rz).mv(x, y, .125))
        cx, cy = .40, -4.55; o += [bx(st, 1.25, .50, .10, .004, 'stpaint').tint(lin('#8a6a4a')).mv(cx, cy, .18), bx(st, 1.25, .48, .03, .004, 'stpaint').tint(lin('#cfcabb')).mv(cx, cy, 1.02)] + [bx(st, .025, .46, .80, .002, 'stchrome').mv(cx + s * .61, cy, .62) for s in (-1, 1)] + [room(st, 1.20, .76, 9, c=(1.2, 1.2, 1.2)).mv(cx - .60, cy - .22, .24)]
        o.append(bx(st, .34, .24, .20, .02, 'plastic').tint(lin('#d9d6cc')).mv(cx + .34, cy, 1.14)); o.append(join([lathe([(.06, 0), (.065, .01), (.065, .16), (.05, .20), (.05, .22), (.002, .225)], 12, 'glaze', 0, False).tint(lin(c)).mv(cx - .5 + .15 * i, cy - .08, 1.035) for i, c in enumerate(('#c8902e', '#a8372c', '#d9cfae', '#5c8a4a'))]))
        if not H: o += [join([bx(st, .13, .02, .17, .012, 'cityenamel').tint(lin(GOODS[(i * 7 + j * 3) % 10])).rot('x', 8 * g.normal()).rot('z', 9 * g.normal()).mv(-1.05 + .15 * i, -5.36 + .02 * j, 2.62 - .20 * j) for i in range(6) for j in range(4)])] + [rod(st, (-1.05 + .15 * i, -5.36, 2.74), (-1.05 + .15 * i, -5.30, 1.94), .002, 'plastic', 3) for i in range(6)]      # snack packets on strings
        o += [tube(st, 1.2, not H).mv(0, y, zc - .06) for y in (-4.6, -3.2)]
    # ---- upper floors
    for k, (F, wc) in enumerate(((F1, beige), (F2, cream))):
        z0, z1, zv = F + (.98 if k == 0 else 1.10), F + (2.14 if k == 0 else 2.26), F + (2.02 if k == 0 else 2.14); top = (F2, HT)[k]; hx = (-1.66, 1.62); ho = (hx[0], z0, hx[1], z1)
        o.append(weather(st, at(wall(st, -wx, wx, F - .02, top, [ho], .12, c=wc, rc=wc * .8), yW), [(hx[0], hx[1], z0 - .03, .30, .55), (-W, W, top, .10, .3)], F + .10, 20 + k))
        o.append(weather(st, bar(st, hx[0] - .08, hx[1] + .08, [(yW - .07, z0 - .06), (yW + .04, z0 - .06), (yW + .04, z0 + .004), (yW - .07, z0 - .012)], 'cityrender', wc * .95, .2), (), None, 3))
        op_ = {0: {2: 34}, 1: {0: 62}}[k] if not H else {0: {2: 34, 0: 75}, 1: {0: 70, 3: 20}}[k]; kd = {0: {0: 1, 2: 2}, 1: {3: 0}}[k] if not H else {0: {0: 'shard', 1: 'shard', 3: 14}, 1: {0: 'none', 1: 'board', 2: 'shard'}}[k]
        o.append(casements(st, *ho, 4, frm, 5 + k, op_, kd).mv(0, yW, 0)); i_ = 2 if k == 0 else 0; w_ = (hx[1] - hx[0] - .06) / 4; o.append(grille(st, hx[0] + .06 + i_ * w_, z0 + .05, hx[0] + (i_ + 1) * w_, z1 - .05, 'squares', y=yW + .12))
        # the board in front of the window heads, the slot above it with two posts, the slab
        for a_, b_ in ((-wx, wx),): o.append(weather(st, bar(st, a_, b_, [(-5.955, zv), (-5.875, zv), (-5.875, zv + .46), (-5.955, zv + .46)], 'cityrender', band, .11, .006, 30 + k), [(-W, W, zv + .46, .16, .55)], None, 31 + k)); o.append(flakes(st, a_ + .1, b_ - .1, zv + .02, zv + .44, -5.9562, 46, 41 + k, cs=('#a8905a', '#8d8064', '#c9bb8f')))
        for x in (-.62, .72): o.append(weather(st, agree_box(st, x, -5.93, zv + .02, top + .01, .085, .10, 'cityrender', white * [1, .95, .8]), (), None, 33))
        o.append(bar(st, -wx, wx, [(-5.95, top - .001), (yW + .02, top - .001), (yW + .02, top + .16), (-5.95, top + .16)], 'cityrender', wc * .62, .5, r=0))      # underside of the slab
        hl = .52 if k == 0 else .40; o.append(weather(st, bar(st, -wx, wx, [(-5.965, top - .02), (-5.83, top - .02), (-5.83, top + hl), (-5.965, top + hl)], 'limeold', A3([1.10, .98, .74]) if not H else A3([.62, .60, .48]), .07, .022, 50 + k, r=.02), [(-W, W, top + hl, .22, .75)], None, 52 + k))
        if k == 0: o.append(agree(grid(A3([[[-wx, -5.84, top + .17], [wx, -5.84, top + .17]], [[-wx, yW, top + .17], [wx, yW, top + .17]]]), 'citycrete'), np.broadcast_to((0, 0, 1.), (2, 2, 3))).tint((.7, .68, .6)))
    for s in (-1, 1):                                                             # party-wall fins
        o.append(weather(st, agree_box(st, s * (W - .06), -5.62, F1 - .02, HT + .42, .12, .80, 'cityrender', white, seed=60 + s, jit=.010), [(s * W - .2, s * W + .2, HT + .42, .9, .5)], None, 61 + s)); o.append(flakes(st, s * (W - .06) - .046, s * (W - .06) + .046, F1 + .1, HT + .36, -6.0215, 70, 63 + s, cs=('#5d574c', '#48433b', '#8b8272', '#6f675a'), r=(.008, .045), line=[(s * (W - .10), F1 + .2), (s * (W - .03), 6.2), (s * (W - .10), HT + .2)]))
    # ---- awning
    ax = W - .01; pt = [(yW + .01, 3.60), (-6.30, 3.33), (-7.42, 3.03)]; lost = () if not H else (1, 4); o.append(corr(st, -ax, ax, pt, lin('#7c3f31'), seed=3, rusty=.55 if not H else .85, lost=lost)); vz = lambda x: 0
    o.append(corr(st, -ax, ax, [(-7.425, 3.035), (-7.445, 2.74)], lin('#9db394') if not H else lin('#66705c'), pitch=.076, seed=5, rusty=.16 if not H else .5, wob=-.022, lost=() if not H else (2,)))
    if st.lod < 2:
        o += [bx(st, .036, .012, 1.0, .003, 'cityenamel').tint(lin('#c9bfa8') * (.8 + .3 * g.random())).T(M4(frame(A3([0, pt[2][0] - pt[0][0], pt[2][1] - pt[0][1]])) * 1, (x, (pt[0][0] + pt[2][0]) / 2, (pt[0][1] + pt[2][1]) / 2 + .016), (1, 1, 2.22))) for i, x in enumerate(np.arange(-ax + .74, ax - .2, .74)) if not (H and i in (0, 1, 3, 4))]
        fr = lin('#56504a'); o += [rod(st, (x, yW, 3.55), (x, -7.38, 3.00), .016, 'metal', 6).tint(fr) for x in (-ax + .05, -.65, .65, ax - .05)] + [rod(st, (-ax, y, z), (ax, y, z), .016, 'metal', 6).tint(fr) for y, z in ((-7.38, 2.995), (-6.35, 3.285))]
        o += [rod(st, (s * (W - .07), -5.98, 4.72), (s * (W - .40), -7.30, 3.06), .013, 'metal', 6).tint(lin(c)) for s, c in ((-1, '#5a3a30'), (1, '#7fa08c'))]
    # ---- banner, cables, meter, air conditioner, dish, washing
    if not H or st.lod < 2:
        bn, fn = cloth_banner(st, 3.0, .74, [(-1.5, -.42, lin('#b3202c') if not H else lin('#6a3a38')), (-.42, 1.5, lin('#e3c21f') if not H else lin('#8c8250'))], 2); tx = [mark_on(st, fn, 'A:s_sriwiang', .54, .10, w=1.72, c=lin('#9c1c22') if not H else lin('#5a3230'), off=.005, n=44), mark_on(st, fn, 'A:tel', .54, -.20, w=1.20, c=lin('#1f3f7a') if not H else lin('#39404a'), off=.005, n=44), mark_on(st, fn, 'A:c_yong', -.96, .10, w=.84, c=lin('#f2efe4') if not H else lin('#9a9580'), off=.005, n=44), mark_on(st, fn, 'A:open', -.96, -.20, w=.88, c=lin('#f0d23a') if not H else lin('#8a8050'), off=.005, n=44)]
        bn = bn + join(tx); o.append(bn.mv(.05, -7.30, 2.33) if not H else bn.mv(1.5, 0, -.37).rot('y', 24).mv(-1.45, -7.30, 2.74))
        if not H: o += [rod(st, (.05 + s * 1.49, -7.30, 2.69), (.05 + s * 1.56, -7.37, 2.98), .003, 'cloth', 3) for s in (-1, 1)]
    o += [spools(st, 0, 4).mv(s * (W - .06), -6.02, 3.98) for s in (-1, 1)]; o.append(cables(st, -W + .06, W - .06, -6.115, [3.98 + .115 * (i - 1.5) for i in range(4)], seed=4)); o += [pipe(st, [(-W + .09, -6.09, 3.9), (-W + .16, -6.05, 3.80), (-W + .17, -6.03, 3.2), (-W + .17, -6.03, 2.55)], .010, .04, 'rubber', 5)] if st.lod < 2 else []
    if st.lod < 2: o.append(meters(st, 1).mv(-W + .145, -6.0, 2.25)); o.append(dish(st).rot('z', -12).mv(W - .46, -5.955, F1 + 2.30)) if not H else None
    ac = airco(st, 1); o.append(ac.mv(-1.12, yW, F1 + .30) if not H else ac.rot('y', 11).mv(-1.12, yW, F1 + .16)); o.append(airco(st, 2).mv(.85, yW, F2 + .30))
    rl = lin('#8d3a2e') if not H else lin('#5a3a2c'); zr = F2 + .52
    if st.lod < 2: o += [rod(st, (-wx, -5.90, zr + .30), (wx, -5.90, zr + .30), .014, 'metal', 6).tint(rl), rod(st, (-wx, -5.90, zr + .13), (wx, -5.90, zr + .13), .009, 'metal', 6).tint(rl)] + [rod(st, (x, -5.90, zr - .02), (x, -5.90, zr + .30), .009, 'metal', 5).tint(rl) for x in np.linspace(-wx + .1, wx - .1, 8)]
    if st.lod < 2: o.append(laundry(st, -1.05, wx, 9.02, -5.62, 3, 5).mv(0, 0, -.12)); o += [potplant(st, k_, i, .11, .20, .8, p_).mv(x, -5.70, F2 + .17) for i, (k_, x, p_) in enumerate((('bush', -1.55, '#8d4f36'), ('sword', -1.22, '#5a5a56'), ('flower', -.86, '#8d4f36')))]
    # ---- pavement: plants, barrel, crates, sacks, stool
    if st.lod < 2 or not H:
        o += [potplant(st, k_, 7 + i, r, h, s_, p_).mv(x, y, .12) for i, (k_, x, y, r, h, s_, p_) in enumerate((('broad', -1.44, -6.34, .16, .28, 1.15, '#8d4f36'), ('sword', -1.76, -6.50, .13, .22, .9, '#23282a'), ('broad', -1.02, -6.40, .13, .24, .9, '#4a4a46'), ('flower', 1.62, -6.44, .17, .27, 1.2, '#23282a')))]
        ba = lathe([(.002, 0), (.27, 0), (.285, .02), (.285, .30), (.297, .31), (.297, .34), (.285, .35), (.285, .62), (.297, .63), (.297, .66), (.285, .67), (.28, .86), (.262, .88), (.255, .86), (.255, .70), (.002, .70)], tg((30, 14, 8)), 'plastic', 0, False).tint(lin('#1f4f96') if not H else lin('#3a4a60')); o.append(ba.mv(1.42, -5.98, .12))
        o += [crate(st, c, i).rot('z', 4 * i).mv(x, y, z) for i, (c, x, y, z) in enumerate((('#a8372c', .92, -6.10, .12), ('#a8372c', .93, -6.10, .375), ('#d2a02e', .46, -6.12, .12)))]; o += [sack(st, c, seed=i).rot('z', 8 * i - 6).mv(x, y, .12) for i, (c, x, y) in enumerate((('#d8cdb0', -.92, -5.50), ('#d5c9a6', -.42, -5.46)))] if not H else []
        o.append(stool(st, lin('#b3262c') if not H else lin('#6a4540')).rot('z', 20).mv(-.62, -6.35, .12)) if st.lod < 2 else None
    # ---- sides, back and roof
    o.append(base(-W + .02, W - .02, -5.6, yB - .02))
    L = yB - yW; side = lambda p, s: p.rot('z', 90).mv(W - .014, yW, 0) if s > 0 else p.rot('z', -90).mv(-W + .014, yB, 0)
    for s in (-1, 1): o.append(weather(st, agree_box(st, s * (W - .055), -5.43, 0, F1 + .05, .08, .40, 'cityrender', beige * .95, .4, 90 + s), (), .1, 91))      # closes the corner between the front column and the party wall
    from .b_street7 import partywall
    for s in (-1, 1):                                                             # blank party walls: the beams of the frame show through the render
        o.append(partywall(st, s, yW, yB, lambda y: np.full(np.shape(y), HT + .30), beige * [.92, .96, 1.02], 81 + s, ghost=[(-5.2, 5.0), (-1.0, 6.9), (4.6, 5.1)] if s > 0 else [(-5.2, 6.2), (5.4, 5.8)], pipes=((3.4, .036, '#8f979c'),) if s > 0 else ((-3.6, .036, '#a5a295'), (4.4, .018, '#4b78a8')), windows=((1.6, 8.2, .42, .5),) if s > 0 else ((-.8, 8.4, .42, .5), (3.0, 7.0, .42, .5)), x=W - .014, gc='#a9b8b0' if s > 0 else '#b9b2a2', bricks=s > 0))
        if st.lod < 2: o += [side(bar(st, .02, L, [(-.012, z - .11), (.03, z - .11), (.03, z + .11), (-.012, z + .11)], 'citycrete', A3([1.0, .97, .90]) * (1 if not H else .6), .8, r=.004), s) for z in (F1 - .1, F2 - .1)]
    bh = [(-1.55, .12, -.65, 2.15), (.05, 1.05, 1.45, 2.10)] + [(-1.55, F + .15, -.72, F + 2.15) for F in (F1, F2)] + [(.10, F + 1.0, 1.50, F + 2.1) for F in (F1, F2)]; bk = weather(st, wall(st, -W, W, 0, HT + .30, bh, .12, c=beige * 1.02, sg=(.16, .3)), [(-W, W, HT + .30, 1.6, .85), (-W, W, F2, 1., .55), (-W, W, F1, 1., .55)], .0, 77); b_ = [bk]
    for i, h in enumerate(bh):
        door = i in (0, 2, 3)
        if door: b_.append(leaf(st, h[2] - h[0] - .02, h[3] - h[1] - .02, lin('#6f8f8a') if not H else lin('#4a5650'), .10, .035, 'board' if H and i == 2 else 'frost').mv(h[0] + .01, .06, h[1] + .01))
        else: b_.append(casements(st, *h, 3, frm, 80 + i, {} if not H else {1: 50}, {1: 6} if not H else {0: 'none', 2: 'shard'})); b_.append(grille(st, *h, 'diamonds', y=-.02, s=.16))
    for F in (F1, F2):                                                            # narrow balconies of the kitchens with washing
        b_.append(weather(st, bar(st, -W + .02, W - .02, [(-.60, F - .06), (0, F - .06), (0, F + .08), (-.60, F + .08)], 'citycrete', A3([.95, .93, .86]), .16, .01, 5), (), None, 6)); rb = lin('#4b5a62') if not H else lin('#5a3c2c')
        if st.lod < 2: b_ += [rod(st, (-W + .04, -.57, F + z), (W - .04, -.57, F + z), .013, 'metal', 6).tint(rb) for z in (.95, .16)] + [rod(st, (x, -.57, F + .06), (x, -.57, F + .95), .008, 'metal', 5).tint(rb) for x in np.linspace(-W + .04, W - .04, tg((29, 12, 2)))] + [rod(st, (s * (W - .04), -.57, F + z), (s * (W - .04), 0, F + z), .013, 'metal', 6).tint(rb) for s in (-1, 1) for z in (.95, .16)] + [laundry(st, -1.8, 1.8, F + 2.0, -.42, int(F), 6)]
        b_.append(airco(st, int(F)).mv(1.05 if F == F1 else -1.1, 0, F + (.30 if F == F1 else 2.25)) if F == F1 else Part())
    b_ += [pipe(st, [(x, -.05, HT + .1), (x, -.05, .3), (x, -.14, .16)], r, .06, 'plastic', 8).tint(lin(c)) for x, r, c in ((1.82, .045, '#8f979c'), (1.70, .022, '#3b6ea3'), (-1.86, .040, '#a5a295'))] if st.lod < 2 else []
    b_.append(corr(st, -W + .02, W - .02, [(-.02, 2.92), (-.60, 2.62)], lin('#8f9a94'), seed=9, rusty=.35, sheet=.74, lost=() if not H else (0, 3))); o.append(join(b_).rot('z', 180).mv(0, yB, 0))
    ry = [(-5.84, 0), (yB, 0)]; o.append(agree(grid(A3([[[-W, y, HT + .02], [W, y, HT + .02]] for y in np.linspace(-5.84, yB, tg((9, 4, 2)))]), 'citycrete'), np.broadcast_to((0, 0, 1.), (tg((9, 4, 2)), 2, 3))).tint((.72, .70, .62) if not H else (.42, .44, .34)))
    for s in (-1, 1): o.append(bar(st, -yB, 5.84, [(-.06, HT), (.06, HT), (.06, HT + .42), (-.06, HT + .42)], 'limeold', A3([.95, .92, .82]) if not H else A3([.55, .55, .45]), .4, .008, 3).rot('z', -90).mv(s * (W - .06), 0, 0))
    o.append(bar(st, -W + .12, W - .12, [(yB - .12, HT), (yB, HT), (yB, HT + .42), (yB - .12, HT + .42)], 'limeold', A3([.95, .92, .82]) if not H else A3([.55, .55, .45]), .3, .008, 4)); rs = corr(st, -W + .1, W - .1, [(-1.2, HT + 1.55), (yB - .3, HT + .85)], lin('#a7aaa4'), seed=12, rusty=.30, lost=() if not H else (0, 2, 3)); o.append(rs)
    if st.lod < 2: o += [rod(st, (x, y, HT), (x, y, HT + z), .03, 'metal', 6).tint(lin('#6b6a62')) for x in (-W + .2, W - .2) for y, z in ((-1.1, 1.53), (yB - .5, .87))] + [rod(st, (-W + .1, y, HT + z), (W - .1, y, HT + z), .025, 'metal', 6).tint(lin('#6b6a62')) for y, z in ((-1.1, 1.50), (2., 1.17), (yB - .5, .85))]
    if st.lod < 2: o += [rod(st, (x + dx, -5.72 + dy, HT), (x + dx * 1.3, -5.72 + dy * 1.3, HT + .75 + .12 * dx), .007, 'metal', 4).tint(lin('#5a3626')) for x in (-W + .13, W - .13) for dx in (-.05, .05) for dy in (-.05, .05)]
    o.append(tank(st).mv(-1.0, -3.1, HT + .02) if not H else tank(st).rot('y', 7).mv(-1.0, -3.1, HT - .02)); o.append(aerial(st).mv(1.5, -3.9, HT) if not H else aerial(st).rot('x', -52).mv(1.4, -3.9, HT + .02))
    p = join([a for a in o if a is not None])
    if H: p = p + creeper(st, [(1.84, -6.05, 9.9), (1.86, -6.06, 8.4), (1.82, -6.05, 7.), (1.5, -6., 6.6), (.8, -6., 6.7)], 3, hang=True) + creeper(st, [(-1.84, -6.06, .12), (-1.82, -6.06, 1.6), (-1.86, -6.06, 3.2), (-1.8, -6.05, 4.6), (-1.3, -5.99, 5.7), (-.3, -5.98, 5.8)], 5) + creeper(st, [(-1.2, -5.98, 9.9), (-1.0, -6.0, 9.4), (-.9, -6.0, 8.9)], 6, hang=True) + tuft(st, 1.5, 120, .36, 3).sc(1, .25, 1).mv(0, -6.45, .10) + tuft(st, 1.2, 60, .4, 4).sc(1, .4, 1).mv(0, -5.3, F2 + .16) + (ball(st, .05, 'glow', 10).mv(.95, yW + .30, F1 + 1.75) if st.lod < 2 else Part())
    return weld(p)      # boxes without bevel leave faces of no area behind
