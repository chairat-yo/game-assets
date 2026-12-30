"""Street set rebuilt from photographs, part 1: tools for pressed sheet metal and the vehicles.
Front looks to -y, wheels stand on z = 0. Thailand drives on the left: the driver sits on the car's right side, which is -x here."""
import numpy as np, math, copy
from .geo import *
from . import kit as K
from .assets import asset
from .a_props import A3, RG, sin, cos, pi, bx, rd, rr, ringt, pipe, rod, wire, turn, ball, both, soft, spl, slab, skin, agree, gnorm, pillow, lampface, plate, rring, sheetring, prism_x, tuft, ivy, bolt, lampbulb, hull, cutslab, blade
from .a_props import squash, spokewheel, bamboo, lash, basket
from .a_vehicles import fin
from .t_streetr import RECT, LAMP
def lin(h, k=1.): return (hexc(h) if isinstance(h, str) else np.asarray(h, float)) ** 2.2 * k      # the vertex tint is multiplied in linear light: colours read from a photograph go through this
def paint(st, n, h=None, k=1.):
    """colour of painted parts: hex read from the photograph (h: its own colour when abandoned, else it fades towards grey-brown)"""
    c = hexc(n)
    if st.k == 'H': c = hexc(h) if h else (c * .55 + .45 * c.mean()) * .72
    return lin(c, 1.12 * k)
# ------------------------------------------------------------------ pressed panels
def _seg(P, A, B):
    """distance and closest point of P on the segments A-B, and whether P lies inside the closed loops"""
    d2, Q, ins = np.empty(len(P)), np.empty((len(P), 2)), np.empty(len(P), bool); E = B - A; L = np.maximum((E * E).sum(1), 1e-18)
    for i in range(0, len(P), 3000):
        p = P[i:i + 3000, None]; t = np.clip(((p - A) * E).sum(2) / L, 0, 1); q = A + E * t[..., None]; d = ((p - q) ** 2).sum(2); k = d.argmin(1); r = np.arange(len(k)); d2[i:i + 3000] = d[r, k]; Q[i:i + 3000] = q[r, k]
        x, y = p[..., 0], p[..., 1]; c = (A[:, 1] > y) != (B[:, 1] > y); xc = A[:, 0] + (y - A[:, 1]) / np.where(np.abs(E[:, 1]) < 1e-15, 1e-15, E[:, 1]) * E[:, 0]; ins[i:i + 3000] = ((c & (x < xc)).sum(1) % 2) == 1
    return np.sqrt(d2), Q, ins
def thin(l, tol):
    """closed outline with fewer points: what lies within tol of the line between its neighbours goes"""
    l = np.asarray(l, float); n = len(l)
    if n < 5: return l
    i = int(((l - l[0]) ** 2).sum(1).argmax()); keep = {0, i}; st_ = [(0, i), (i, n)]
    while st_:
        a, b = st_.pop()
        if b - a < 2: continue
        p, q = l[a], l[b % n]; e = q - p; L = np.linalg.norm(e); m = l[a + 1:b]; d = np.abs(e[0] * (m[:, 1] - p[1]) - e[1] * (m[:, 0] - p[0])) / L if L > 1e-9 else np.linalg.norm(m - p, axis=1); k = int(d.argmax())
        if d[k] > tol: k += a + 1; keep.add(k); st_ += [(a, k), (k, b)]
    o = l[sorted(keep)]; return o if len(o) > 2 else l
def mesh2(loops, h, us=(), vs=(), exact=False):
    """flat mesh of a region with holes: a grid whose edge points are pulled onto the outline. us, vs: grid lines that must exist (creases)"""
    loops = [np.asarray(l, float) for l in loops]; loops = [l if (area(l) > 0) == (i == 0) else l[::-1] for i, l in enumerate(loops)]; A = np.concatenate(loops); B = np.concatenate([np.roll(l, -1, 0) for l in loops]); lo, hi = loops[0].min(0), loops[0].max(0)
    if exact: us, vs = [list(q) + [float(f(l[:, j])) for l in loops[1:] for f in (np.min, np.max)] for j, q in ((0, us), (1, vs))]
    def lines(a, b, fix):
        if exact:                                                             # coarse levels: grid lines only where creases and holes need them
            ms = min(.012, .3 * h, .2 * (b - a)); q = [a]
            for f in sorted(fix):
                if f - q[-1] > ms and b - f > ms: q.append(f)
            q.append(b); g = [a]
            for x, y in zip(q[:-1], q[1:]): g += list(np.linspace(x, y, max(1, int(np.ceil((y - x) / h - .15))) + 1)[1:])
            return np.array(g)
        n = max(1, int(np.ceil((b - a) / h - 1e-6))); g = np.linspace(a, b, n + 1)
        for f in fix:
            if a + 1e-6 < f < b - 1e-6: j = int(np.abs(g - f).argmin()); j = min(max(j, 1), len(g) - 2) if len(g) > 2 else None; g = np.sort(np.r_[g, f]) if j is None or abs(g[j] - f) > .6 * h else np.r_[g[:j], f, g[j + 1:]]
        return g
    U, V = lines(lo[0], hi[0], us), lines(lo[1], hi[1], vs); nu, nv = len(U), len(V); G = np.stack(np.meshgrid(U, V, indexing='ij'), -1).reshape(-1, 2); d, Q, ins = _seg(G, A, B); s = np.where(ins, -1, 1); w = min(np.diff(U).min(), np.diff(V).min(), h); k = d < .27 * w; G[k] = Q[k]; s[k] = 0; used = set()
    for l in loops:                                                           # corners of the outline get a grid point of their own
        a, c = l - np.roll(l, 1, 0), np.roll(l, -1, 0) - l; t = np.abs(np.arctan2(a[:, 0] * c[:, 1] - a[:, 1] * c[:, 0], (a * c).sum(1)))
        for p in l[t > .35]:
            e = ((G - p) ** 2).sum(1); j = int(e.argmin())
            if e[j] < (.72 * h) ** 2 and j not in used: G[j] = p; s[j] = 0; used.add(j)
    I = np.arange(nu * nv).reshape(nu, nv); q = np.stack([I[:-1, :-1], I[1:, :-1], I[1:, 1:], I[:-1, 1:]], -1).reshape(-1, 4); c = s[q]; neg, pos = (c < 0).any(1), (c > 0).any(1); full = neg & ~pos; z = ~neg & ~pos
    if z.any(): full[np.where(z)[0][_seg(G[q[z]].mean(1), A, B)[2]]] = True
    half = ~neg & pos & ((c == 0).sum(1) == 3)                                # three corners on the outline: half a cell
    F = [list(x) for x in q[full]]; pts = list(G); ed = {}
    for x, y in zip(q[half], c[half]):
        t = [int(i) for i, j in zip(x, y) if j == 0]
        if _seg(G[t].mean(0)[None], A, B)[2][0]: F.append(t + [-1])
    E = B - A
    def cross(i, j):                                                          # i inside, j outside
        if (i, j) not in ed: p, r = G[i], G[j] - G[i]; den = r[0] * E[:, 1] - r[1] * E[:, 0]; den = np.where(np.abs(den) < 1e-15, 1e-15, den); w = A - p; t = (w[:, 0] * E[:, 1] - w[:, 1] * E[:, 0]) / den; u = (w[:, 0] * r[1] - w[:, 1] * r[0]) / den; ok = (u >= -1e-9) & (u <= 1 + 1e-9) & (t >= -1e-9) & (t <= 1 + 1e-9); t = t[ok].min() if ok.any() else .5; ed[i, j] = len(pts); pts.append(p + r * t)
        return ed[i, j]
    for x, y in zip(q[neg & pos], c[neg & pos]):
        o = []
        for a in range(4):
            i, j, si, sj = int(x[a]), int(x[(a + 1) % 4]), y[a], y[(a + 1) % 4]
            if si <= 0: o.append(i)
            if si * sj < 0: o.append(cross(i, j) if si < 0 else cross(j, i))
        if len(o) == 3: F.append(o + [-1])
        elif len(o) == 4: F.append(o)
        elif len(o) > 4: F.append(o[:4]); F.append([o[0], o[3], o[4], -1]); F += [[o[0], o[4], o[5], -1]] if len(o) > 5 else []
    F = np.array(F, int).reshape(-1, 4); pts = np.array(pts); u, inv = np.unique(F.ravel(), return_inverse=True); k = 1 if len(u) and u[0] < 0 else 0; F = inv.reshape(-1, 4) - k; X = pts[u[k:]]
    i = np.where(F < 0, F[:, [2]], F); P = X[i]; ar = (P[:, 2, 0] - P[:, 0, 0]) * (P[:, 3, 1] - P[:, 1, 1]) - (P[:, 2, 1] - P[:, 0, 1]) * (P[:, 3, 0] - P[:, 1, 0]); t = F[:, 3] < 0; ar[t] = ((P[:, 1, 0] - P[:, 0, 0]) * (P[:, 2, 1] - P[:, 0, 1]) - (P[:, 1, 1] - P[:, 0, 1]) * (P[:, 2, 0] - P[:, 0, 0]))[t]; F = F[ar > 1e-10]
    # every point of the outline goes back into the edge faces, so that small arcs stay exact
    fl = [[int(i) for i in f if i >= 0] for f in F]; E = {}
    for k, f in enumerate(fl):
        for a in range(len(f)): E[f[a], f[(a + 1) % len(f)]] = k
    be = [e for e in E if e[::-1] not in E]
    if not be: return X, F
    bv = np.unique(be); at = {}; ofs = 0
    for li, l in enumerate(loops):
        a, b = l, np.roll(l, -1, 0); e = b - a; L = np.maximum((e * e).sum(1), 1e-18); w = np.clip(((X[bv][:, None] - a) * e).sum(2) / L, 0, 1); q = a + e * w[..., None]; dd = ((X[bv][:, None] - q) ** 2).sum(2); k = dd.argmin(1)
        for i, v in enumerate(bv):
            if dd[i, k[i]] < 1e-10 and (v not in at): at[v] = (li, k[i] + w[i, k[i]])
    ins, new = {}, []
    for a, b in be:
        if a not in at or b not in at or at[a][0] != at[b][0]: continue
        l = loops[at[a][0]]; n = len(l); s0, s1 = at[a][1], at[b][1]; s1 = s1 + n if s1 < s0 - 1e-9 else s1; j = np.arange(int(np.floor(s0 + 1e-6)) + 1, int(np.ceil(s1 - 1e-6))); j = j[(j > s0 + 1e-6) & (j < s1 - 1e-6)]
        if len(j) and len(j) < .5 * n and np.linalg.norm(X[b] - X[a]) < 2.2 * h: ins[a, b] = [len(X) + len(new) + i for i in range(len(j))]; new += [l[i % n] for i in j]
    if ins:
        X = np.concatenate([X, np.array(new)]); out = []; hit = {E[e] for e in ins}
        for k, f in enumerate(fl):
            if k not in hit: out.append(f + [-1] if len(f) == 3 else f); continue
            g = []
            for a in range(len(f)): g += [f[a]] + ins.get((f[a], f[(a + 1) % len(f)]), [])
            T = earclip(np.c_[X[g], np.zeros(len(g))]); out += [[g[i] for i in t] + [-1] for t in T]
        F = np.array(out, int)
    return X, F
def rims(F):
    """closed boundary loops of a face list, inside on the left"""
    e = [(int(f[a]), int(f[b])) for f in F for a, b in (((0, 1), (1, 2), (2, 0)) if f[3] < 0 else ((0, 1), (1, 2), (2, 3), (3, 0)))]; S = set(e); nx = {}
    for a, b in e:
        if (b, a) not in S: nx.setdefault(a, []).append(b)
    L = []
    while nx:
        a = next(iter(nx)); l = [a]
        while True:
            b = nx[l[-1]].pop(); nx.pop(l[-1]) if not nx[l[-1]] else None
            if b == a: break
            l.append(b)
            if b not in nx: break
        if len(l) > 2: L.append(l)
    return L
def surfn(fn, q, side=1, e=1e-3): u, v = q[:, 0], q[:, 1]; return nz(np.cross(fn(u + e, v) - fn(u - e, v), fn(u, v + e) - fn(u, v - e))) * side
def lostarea(L_, X, F):
    """area of the outline that the flat mesh does not cover"""
    if not len(F): return 1.
    P = X[np.where(F < 0, F[:, [2]], F)]; q = lambda i, j: P[:, i, 0] * P[:, j, 1] - P[:, j, 0] * P[:, i, 1]; return abs(abs(area(np.asarray(L_[0], float))) - sum(abs(area(np.asarray(l, float))) for l in L_[1:]) - float(np.sum(q(0, 1) + q(1, 2) + q(2, 3) + q(3, 0))) / 2)
def mesh3(L_, h, us, vs, exact):
    """mesh2, tried again with other cell sizes when a cell went missing at a corner"""
    b = None
    for k in (1, .94, 1.07, .87, .8, .74, .67, .6, .5, .42):                    # the fine ones only where more than 5 square centimetres are missing (door frames, rear pillar)
        if k < .75 and b[0] < 5e-4: break
        X, F = mesh2(L_, h * k, us, vs, exact); e = lostarea(L_, X, F)
        if b is None or e < b[0] * .7: b = (e, X, F)
        if b[0] < 6e-5: break
    return b[1:]
def panel(st, fn, outline, holes=(), h=.045, us=(), vs=(), b=.003, d=.014, m='stpaint', side=1, back=None, hem=None, bc=None, fine=True):
    """pressed panel: region of the surface fn(u, v) -> xyz with a rolled edge b and a flange d deep. back: material of an inner face, d deep, bc its tint. side: +-1 picks the outer side"""
    L_ = [outline] + list(holes); L_ = L_ if not st.lod else [thin(l, (0, .0025, .005)[st.lod]) for l in L_]; X, F = mesh3(L_, h * (1, 2.6, 5.)[st.lod], us, vs, st.lod > 0)
    if not len(F): return Part()
    P, N = fn(X[:, 0], X[:, 1]), surfn(fn, X, side); g = Part(P, F, X[np.where(F < 0, F[:, [2]], F)], mid(m)); g = g if side > 0 else g.flip(); o = [g]; bk = P - N * d
    for l in rims(F):
        T = nz(np.roll(P[l], -1, 0) - np.roll(P[l], 1, 0)); O = nz(np.cross(T, N[l])) * side; r = [P[l], P[l] + O * b * .7 - N[l] * b * .3, P[l] + O * b - N[l] * b, P[l] + O * b - N[l] * d] if not st.lod else [P[l], P[l] + O * b - N[l] * d]; r = r if fine or st.lod else [r[0], r[2], r[3]]; s = grid(np.stack(r), hem or m, wv=True); no = ([N[l], N[l] + O, O, O] if fine else [N[l], N[l] + O, O]) if not st.lod else [O, O]; o.append(agree(s, np.concatenate(no))); bk[l] = r[-1]
    if back: g = Part(bk, F, X[np.where(F < 0, F[:, [2]], F)], mid(back)); g = g if bc is None else g.tint(bc); o.append(g.flip() if side > 0 else g)
    return join(o)
def poly(pts, r=.04, n=4):
    """closed outline with rounded corners. A point may carry its own radius: (x, y, r)"""
    P = [tuple(p) + ((r,) if len(p) == 2 else ()) for p in pts]; o = []; k = len(P)
    for i in range(k):
        a, b, c = (A3(P[(i + j) % k][:2], float) for j in (-1, 0, 1)); q = P[i][2]; u, w = a - b, c - b; lu, lw = np.linalg.norm(u), np.linalg.norm(w); u, w = u / lu, w / lw; ang = math.acos(max(-1, min(1, float(u @ w))))
        if q <= 0 or ang > pi - .02: o.append(b); continue
        t = min(q / math.tan(ang / 2), lu * .48, lw * .48); q = t * math.tan(ang / 2); ce = b + nz(u + w) * q / math.sin(ang / 2); s, e = b + u * t - ce, b + w * t - ce; a0 = math.atan2(s[1], s[0]); da = (math.atan2(e[1], e[0]) - a0 + pi) % (2 * pi) - pi
        for j in range(n + 1): f = a0 + da * j / n; o.append(ce + q * A3([math.cos(f), math.sin(f)]))
    return A3(o)
def arc(c, r, a0, a1, n=20, ry=None): a = np.radians(np.linspace(a0, a1, n + 1)); return [(c[0] + r * math.cos(t), c[1] + (ry or r) * math.sin(t), 0) for t in a]
def trace(fn, pts, off=0., side=1): q = A3([p[:2] for p in pts], float); return fn(q[:, 0], q[:, 1]) + surfn(fn, q, side) * off
def ruv(key, s, t): u, v, w, h = RECT[key]; return np.stack([u + np.asarray(s) * w, 1 - (v + np.asarray(t) * h)], -1)
def asp(key): return RECT[key][2] / RECT[key][3]
def mark(st, key, h=None, w=None, c=(1, 1, 1), n=1, bow=0.):
    """word ('A:...') or printed face ('P:...'), upright, centred, looking to -y"""
    w = w or h * asp(key); h = h or w / asp(key); x = np.linspace(-1, 1, n + 1); P = np.stack([np.stack([x * w / 2, -bow * (1 - x * x), np.full(n + 1, z)], 1) for z in (h / 2, -h / 2)], 1); s, t = np.meshgrid((x + 1) / 2, (0., 1.), indexing='ij'); return agree(grid(P, 'stletter' if key[0] == 'A' else 'stprint', ruv(key, s, t)), np.broadcast_to((0, -1., 0), P.shape)).tint(c)
def mark_on(st, fn, key, u, v, h=None, w=None, c=(1, 1, 1), dirn=1, side=1, off=.0018, n=10, slope=0.):
    """the same on a curved surface fn(u, v): reading direction along dirn * u, v upwards"""
    w = w or h * asp(key); h = h or w / asp(key); n = max(1, n >> st.lod); s, t = np.meshgrid(np.linspace(0, 1, n + 1), np.linspace(0, 1, 3 if st.lod < 2 else 2), indexing='ij'); q = np.stack([(u + dirn * (s - .5) * w).ravel(), (v + (.5 - t) * h + slope * dirn * (s - .5) * w).ravel()], 1); N = surfn(fn, q, side); P = (fn(q[:, 0], q[:, 1]) + N * off).reshape(s.shape + (3,)); return agree(grid(P, 'stletter' if key[0] == 'A' else 'stprint', ruv(key, s, t)), N).tint(c)
def mirrored(p): return p.sc(-1, 1, 1)
def reuv(p, m, rect, u0, u1, v0, v1):
    """metric uv of the faces with material m -> one picture of an atlas (rect: u, v from the top, w, h); edges are clamped to it"""
    k = p.m == mid(m); uv = p.uv.copy(); s = np.clip((uv[k][..., 0] - u0) / (u1 - u0), .002, .998); t = np.clip((uv[k][..., 1] - v0) / (v1 - v0), .002, .998); uv[k] = np.stack([rect[0] + s * rect[2], 1 - (rect[1] + (1 - t) * rect[3])], -1); return p.cp(uv=uv)
def roundlamp(st, r, d=.018, key='round', n=28):
    """bulging glass of a round headlamp, looking to -y, rim at y = 0"""
    a = 2 * pi * np.arange(st.n(n, 10)) / st.n(n, 10); return reuv(pillow(np.c_[cos(a) * r, sin(a) * r], d, 'stlamp', (4, 2, 1)[st.lod]), 'stlamp', LAMP[key], -r, r, -r, r)
def aged(st, p, sun=None, amt=.45, up=.8, dirt=None, wheels=(), z0=.30, z1=.62, m='stpaint', seed=0):
    """age of painted sheet, in the vertex tint: sun chalks what looks upwards, road dust lies along the sills and behind the wheels (x is ignored)"""
    f = p.f[p.m == mid(m)]; k = np.zeros(len(p.v), bool); k[f[f >= 0]] = True; v = p.v; N = normals(p); c = p.c.copy(); nn = vnoise(v, 1.7, seed + 40, 3); H = st.k == 'H'
    if sun is not None: w = np.clip((N[:, 2] - .45) / .45, 0, 1) * sstep(up - .1, up + .1, v[:, 2]) * np.clip(amt * (1 + .7 * nn), 0, 1) * k; c = c + (lin(sun) * (1 if not H else .5) - c) * w[:, None]
    if dirt is not None:
        q = (1 - sstep(z0, z1, v[:, 2] + .10 * nn)) * .42
        for y, r in wheels: d = np.hypot(v[:, 1] - y - .10, v[:, 2] - r); q = np.maximum(q, .42 * np.exp(-(np.maximum(d - r * 1.12, 0) / .16) ** 2) * sstep(-.15, .35, v[:, 1] - y) * (.75 + .5 * nn))
        q = np.clip(q, 0, .8) * k * np.clip(1 - np.maximum(N[:, 2], 0) * .4, 0, 1); c = c + (lin(dirt) - c) * q[:, None]
    return p.cp(c=c)
def seal(st, fn, loop, r=.007, off=.002, m='rubber', side=1, c=(1, 1, 1), n=6): return wire(trace(fn, loop[::(1, 1, 2)[st.lod]], off, side), r, st.n(n, 4), m, closed=True).tint(c)
# ------------------------------------------------------------------ wheels of the photographs
def tyre2(st, R, W, Rr, blocks=0, m2='rubber'):
    """car tyre, axis along x: ribbed side wall, smooth shoulder, three shallow grooves; blocks > 0 cuts the shoulder into lugs"""
    n = max(12, st.n(56)); H = R - Rr; sw = [(Rr - .004, -.38), (Rr + H * .05, -.46), (Rr + H * .16, -.485), (Rr + H * .20, -.475), (Rr + H * .42, -.515), (Rr + H * .46, -.508), (Rr + H * .66, -.505), (Rr + H * .80, -.480), (Rr + H * .90, -.445)]; sw = sw if not st.lod else [sw[i] for i in ((0, 2, 5, 8) if st.lod == 1 else (0, 4, 8))]; f = lambda L: [(r, z * W) for r, z in L]; o = [lathe(f(sw), n, 'rubber', 0, False), lathe(f([(r, -z) for r, z in sw[::-1]]), n, 'rubber', 0, False)]
    g = R - .0045; t = [(Rr + H * .90, -.445), (Rr + H * .955, -.415), (R - H * .015, -.37)] + ([(R - .001, -.33), (R, -.20), (g, -.193), (g, -.172), (R, -.165), (R + .0004, -.022), (g, -.015)] if st.lod == 0 else []); t = t + [(r, -z) for r, z in t[::-1]]; o.append(lathe(f(t), n, m2, 0, False))
    if st.lod == 0 and blocks:
        a = np.arange(blocks) * 360 / blocks; bl = box(H * .16, 2 * pi * R / blocks * .30, W * .13, 0, 'rubber').mv(R - H * .055, 0, 0); o += [arr(bl, rots('z', a + 180 / blocks * (s > 0)), np.tile([0, 0, s * W * .405], (blocks, 1))).tint((.55, .55, .55)) for s in (-1, 1)]
    return join(o).rot('y', 90)
def steelwheel(st, Rr, W, c, holes=12, cap=(1, 1, 1), nuts=6, m='metal'):
    """pressed steel wheel with a ring of round-cornered slots and a domed centre cap, outer side to +x"""
    n = max(12, st.n(48)); z = lambda k: k * W; o = [lathe([(Rr * .86, z(.10)), (Rr * .90, z(.16)), (Rr * .93, z(.33)), (Rr * .965, z(.37)), (Rr * 1.02, z(.405)), (Rr * 1.045, z(.40)), (Rr * 1.03, z(.375)), (Rr * .985, z(.33)), (Rr * .97, z(-.34)), (Rr * 1.03, z(-.40)), (Rr * .95, z(-.38)), (Rr * .88, z(-.20)), (Rr * .86, z(.10))][::(1, 1, 1)[st.lod]] if not st.lod else [(Rr * .87, z(.12)), (Rr * .95, z(.36)), (Rr * 1.04, z(.40)), (Rr * .97, z(.30)), (Rr * .97, z(-.36)), (Rr * .87, z(-.2))][:(6, 6, 3)[st.lod]], n, m, 0, False).tint(c)]
    prof = spl([0, .30, .40, .50, .62, .76, .88], [.20, .20, .205, .235, .255, .20, .10]); fn = lambda u, v: np.stack([v * cos(u / (Rr * .7)), v * sin(u / (Rr * .7)), z(prof(v / Rr))], -1); L = 2 * pi * Rr * .7 / holes
    if st.lod < 2: q = panel(st, fn, [(0, Rr * .56), (L, Rr * .56), (L, Rr * .875), (0, Rr * .875)], [poly([(L * .5 - L * .20, Rr * .67), (L * .5 + L * .20, Rr * .67), (L * .5 + L * .23, Rr * .805), (L * .5 - L * .23, Rr * .805)], L * .13, 3)], Rr * .10, b=.001, d=.004, m=m); o.append(arr(q, rots('z', np.arange(holes) * 360 / holes), np.zeros((holes, 3))).tint(c))
    else: o.append(lathe([(Rr * k, z(float(prof(k)))) for k in (.875, .7, .56, .36, .26)], n, m, 0, False).tint(c))
    if st.lod < 2: o.append(lathe([(Rr * k, z(float(prof(k)))) for k in ((.56, .48, .42, .36, .26) if not st.lod else (.56, .42, .26))], n, m, 0, False).tint(c))
    o.append(lathe([(Rr * .27, z(.19)), (Rr * .27, z(.30)), (Rr * .25, z(.345)), (Rr * .16, z(.375)), (.002, z(.385))][::(1, 1, 2)[st.lod]], max(9, n // 2), 'steel', .002 if not st.lod else 0, False).tint(cap)); o.append(lathe([(Rr * .86, z(.02)), (Rr * .2, z(.0))], n, 'rubber', 0, False).tint((.5, .5, .5)))
    if nuts and not st.lod: a = np.arange(nuts) * 2 * pi / nuts; o.append(arr(loft([(.011, 0), (.011, .013), (.008, .018)], 'poly6', m='steel', r=0), None, np.c_[cos(a) * Rr * .385, sin(a) * Rr * .385, np.full(nuts, z(.203))]))
    return join(o).rot('y', 90)
# ------------------------------------------------------------------ songthaew
def inside(P, L):
    """which of the points P (n, 2) lie inside the closed outline L"""
    a, b = A3(L)[:, :2], np.roll(A3(L)[:, :2], -1, 0); x, y = P[:, :1], P[:, 1:2]; c = (a[None, :, 1] > y) != (b[None, :, 1] > y); d = b[:, 1] - a[:, 1]; d = np.where(np.abs(d) < 1e-12, 1e-12, d); return ((c & (x < a[None, :, 0] + (y - a[None, :, 1]) / d * (b[:, 0] - a[:, 0]))).sum(1) % 2) == 1
def chips(st, fn, line, n=30, r=(.002, .010), spread=.012, seed=0, side=1, cs=('#8d857a', '#5a4438', '#a59c90'), off=.0009, m='stpaint', clip=None):
    """scuffs and chipped paint: irregular flat flakes strewn along a line of (u, v) on the surface fn, drawn out along it and cut off at the outline clip"""
    if st.lod or not n: return Part()
    g = RG(seed); L = catmull(line, 6) if len(line) > 2 else A3(line, float); D = np.diff(L, axis=0); l = np.r_[0, np.cumsum(np.linalg.norm(D, axis=1))]; o = []; clip = None if clip is None else A3([q[:2] for q in clip], float)
    for i in range(n if st.k != 'H' else int(n * 1.6)):
        t = g.random() * l[-1]; c = A3([np.interp(t, l, L[:, k]) for k in (0, 1)]) + g.normal(size=2) * spread; d = D[min(np.searchsorted(l, t, 'right') - 1, len(D) - 1)]; w = math.atan2(d[1], d[0]) + .5 * g.normal(); q = r[0] + (r[1] - r[0]) * g.random() ** 2.8; k = int(7 + q / r[1] * 9); a = 2 * pi * (np.arange(k) + .7 * g.random(k)) / k; e = 1.1 + 1.5 * g.random(); rr_ = q * (.55 + .75 * g.random(k)); V = np.stack([rr_ * (cos(a) * e * math.cos(w) - sin(a) * math.sin(w)), rr_ * (cos(a) * e * math.sin(w) + sin(a) * math.cos(w))], 1)
        if clip is not None:
            if not inside(c[None], clip)[0]: continue
            lo_, hi_ = np.zeros(k), np.ones(k)
            if not inside(c + V, clip).all():
                for _ in range(7): f = (lo_ + hi_) / 2; z = inside(c + V * f[:, None], clip); lo_, hi_ = np.where(z, f, lo_), np.where(z, hi_, f)
                V = V * np.where(inside(c + V, clip), 1, lo_)[:, None]
            if np.ptp(V, 0).min() < 5e-4: continue
        X = c + V; N = surfn(fn, X, side); P = fn(X[:, 0], X[:, 1]) + N * off; o.append(agree(ngon(P, m), N.mean(0)).tint(lin(cs[g.integers(len(cs))]) * (.75 + .5 * g.random())))
    return join(o)
def verts_of(p, m): f = p.f[p.m == mid(m)]; w = np.zeros(len(p.v), bool); w[f[f >= 0]] = True; return w
def dull(st, p, k=.6, m='stchrome', seed=0):
    """old plating: darker, warmer, uneven"""
    n = vnoise(p.v, 14, seed + 5, 3)[:, None]; return p.cp(c=np.where(verts_of(p, m)[:, None], p.c * k * (1 + .35 * n) * A3([1.03, 1., .95]), p.c))
def rustat(st, p, pts, r=.035, c='#6a4026', m='stchrome', k=.8, seed=0):
    """rust creeping out of the joints at pts"""
    w = np.zeros(len(p.v)); n = vnoise(p.v, 38, seed + 9, 3)
    for q in pts: w = np.maximum(w, np.exp(-(np.linalg.norm(p.v - A3(q, float), axis=1) / r) ** 2))
    w = (np.clip(w * 1.3 + n * .5 - .25, 0, 1) * k * verts_of(p, m))[:, None]; return p.cp(c=p.c + (lin(c) - p.c) * w)
RUST = ('#6b4128', '#43301f', '#8a5a34', '#8d857a')
def vface(st, key, w):
    """number plates of cm/t_vehicle2.py: every vehicle has its own"""
    from .b_vehicle2 import face; return face(st, key, w)
def lacquered(st, p):
    """last step of the painted vehicles: the soft street enamel becomes clear-coated car paint (cm/t_vehicle2.py), so that a side seen at a flat angle keeps its colour under a crisp reflection"""
    return p.cp(m=np.where(p.m == mid('stpaint'), mid('carpaint'), p.m)) if st.k != 'S' else p
@asset('Songthaew', 'Vehicles', 'รถสองแถวแดง')
def songthaew(st):
    """What the photographs show (Commons: Red Car Chiang Mai 1, Rot daeng Chiang Mai 3, Rot daeng in Samrong 01-10; scale from the 3.02 m wheelbase)
    1 one-tonne single-cab pickup of the 1990s, long low bonnet, 4.95 m + 0.36 m step, 1.69 m wide; cab roof only 1.57 m, cabin roof 2.02 m
    2 windscreen lies back at 36 degrees; door 1.18 m long, square rear edge, sloping front edge; one crease along the body at z = 0.60
    3 nose: body-colour grille of five slats, square glass lamps, white and amber corner lamps, faded black plastic bumper, yellow plate off centre
    4 cabin walls stand on the bed side 4 cm further in; long sliding window in an aluminium frame, then a small black-gasket window with white words; three slots below
    5 the roof is one arched riveted sheet, vertical band 6 cm at the edge, crown 21 cm; it runs on over the cab as a visor with swept front corners
    6 under the visor a red box with a rounded lip and a dark slot with fan-shaped wires; amber marker lamps on the front edge
    7 back: flank panels with rounded corners, one window and two slots each, open door 0.75 m wide with an arched head, bright kick plates
    8 two ladders of pipe from the slatted step over the roof edge; a pipe loops round the tail lamp and runs along the bed as a rail
    9 black wire rack with bent ribs; steel wheels with a ring of slots, mud flaps, exhaust on the driver's side
    10 white words: route on the bed, fare on the roof band, round emblem and complaint number on the door; red #b0202a, roof bleached to pink"""
    H = st.k == 'H'; g = RG(11); red = paint(st, '#98121a', '#6a2a21'); red2 = paint(st, '#a8262b', '#743a2e'); inn = paint(st, '#4a6455', '#3c4438') / red; dk = A3([.022, .022, .024]); blk = paint(st, '#2b292a', '#26231f'); al = A3([.92, .93, .94]); wht = A3([.96, .95, .92]) if not H else A3([.62, .60, .54]); o, q = [], []
    ya, yb, R, tw = -1.86, 1.16, .332, .182; Ra, Rb = .385, .40; YB = 2.36; B = lambda sx, sy, sz, b=.006, m='stpaint', **k: bx(st, sx, sy, sz, b, m, **k)
    # body side x = X(y, z)
    plan = spl([-2.60, -2.40, -2.15, ya, -1.2, .5, 1.6, 2.20, YB], [.772, .800, .824, .836, .843, .845, .843, .836, .822]); prof = spl([.24, .34, .46, .59, .72, .86, .98, 1.05], [-.060, -.026, -.010, -.006, .003, .000, -.012, -.030])
    def X(y, z):
        r1, r2 = np.hypot(y - ya, z - .345), np.hypot(y - yb, z - .345); fl = .013 * np.exp(-(np.maximum(r1 - Ra, 0) / .05) ** 2) + .013 * np.exp(-(np.maximum(r2 - Rb, 0) / .05) ** 2); return plan(y) + prof(z) + .007 * sstep(.592, .612, z) + fl * (z > .30)
    side = lambda y, z: np.stack([X(y, z), y, z], -1); vs = (.592, .612)
    # front wing with its shoulder
    r = .075; zsh = spl([-2.60, -2.40, -1.9, -1.35], [.795, .835, .915, .985]); zt = lambda y: zsh(y) - r
    def wing(y, v): t = zt(y); a = np.clip((v - t) / r, 0, pi / 2); e = np.maximum(v - t - r * pi / 2, 0); w = np.minimum(v, t); return np.stack([X(y, w) - r * (1 - cos(a)) - e, y, w + r * sin(a) + e * .10], -1)
    vt = lambda y: zt(y) + r * pi / 2 + .016; ys = np.linspace(-1.425, -2.405, 13); ol = [(-2.405, .60, 0), (-2.30, .60, 0), (-2.30, .44, 0)] + arc((ya, .345), Ra, 166, -7, 26)[0:] + [(-1.420, .30, 0), (-1.420, .90, 0), (-1.425, float(vt(-1.425)), 0)] + [(float(y), float(vt(y)), 0) for y in ys[1:]]; q.append(panel(st, wing, poly(ol, 0), vs=vs, m='stpaint').tint(red))
    # bonnet: crowned, two soft ridges, edge rolled down at the nose
    hw = lambda y: X(y, zt(y)) - r - .016 - .008; yf = lambda x: -2.525 + .075 * (np.abs(x) / .72) ** 2.2; yh = lambda x: -1.475 + .115 * (np.abs(x) / .75) ** 2
    def bon(x, y): c = np.clip(np.abs(x) / hw(y), 0, 1); d = y - yf(x); return np.stack([x, y, zsh(y) + .010 + .055 * (1 - c ** 2.2) + .007 * np.exp(-((c - .56 - .10 * (y + 2)) / .05) ** 2) * sstep(-2.45, -2.2, y) - .050 * (1 - sstep(-.01, .085, d)) ** 2], -1)
    xs = np.linspace(-1, 1, 25); ol = [(float(x * hw(-2.45)), float(yf(x * hw(-2.45)))) for x in xs] + [(float(hw(y)), float(y)) for y in np.linspace(-2.40, -1.37, 12)] + [(float(x), float(yh(x))) for x in np.linspace(.74, -.74, 19)] + [(-float(hw(y)), float(y)) for y in np.linspace(-1.37, -2.40, 12)]; o.append(panel(st, bon, A3(ol), h=.06).tint(red2 * .5 + red * .5))
    # nose and bumper follow one plan curve, s = way from the middle
    a = np.linspace(0, 1, 41); nx = np.r_[np.linspace(0, .70, 30), .70 + .098 * sin(np.linspace(0, pi / 2, 14))[1:], [.800, .806, .812]]; ny = np.r_[-2.545 + .055 * (np.linspace(0, .70, 30) / .70) ** 2, -2.490 + .098 * (1 - cos(np.linspace(0, pi / 2, 14)))[1:], [-2.33, -2.27, -2.20]]; ns = np.r_[0, np.cumsum(np.hypot(np.diff(nx), np.diff(ny)))]
    def NP(s, off=0.): s_ = np.abs(s); x, y = np.interp(s_, ns, nx), np.interp(s_, ns, ny); e = .02; tx, ty = np.interp(s_ + e, ns, nx) - np.interp(np.maximum(s_ - e, 0), ns, nx), np.interp(s_ + e, ns, ny) - np.interp(np.maximum(s_ - e, 0), ns, ny); L = np.hypot(tx, ty); return (x + ty / L * off) * np.where(s < 0, -1, 1), y - tx / L * off
    def nose(off=0.): return lambda s, z: np.stack([*NP(s, off - np.maximum(z - .62, 0) * .16), z], -1)
    ol = poly([(-.468, .600), (.468, .600), (.468, .820), (-.468, .820)], .006); o.append(panel(st, nose(), ol, [poly([(-.415, .650), (.415, .650), (.400, .782), (-.400, .782)], .022)], m='stpaint').tint(red)); o.append(panel(st, nose(-.050), poly([(-.45, .62), (.45, .62), (.45, .81), (-.45, .81)], 0), h=.1, m='rubber'))
    for i in range(5): z = .663 + .0262 * i; o.append(panel(st, lambda s, v, z=z: np.stack([*NP(s, -.006 - (v - z) * .5 - .010), v], -1), [(-.414, z), (.414, z), (.414, z + .0115), (-.414, z + .0115)], h=.07, b=.0015, d=.008).tint(red * .92))
    for x in (-.138, .138): o.append(B(.010, .02, .13, .002).mv(x, -2.545 + .02 + .012, .716).tint(red * .7))
    broken = H
    for s in (-1, 1):
        dead = broken and s < 0; hz_ = nose(-.002); lo = poly([(.480, .628), (.733, .628), (.733, .806), (.486, .806)], .012); li = poly([(.489, .637), (.724, .637), (.724, .797), (.494, .797)], .010); mir = lambda L: [(s * u, z) for u, z in L]
        o.append(panel(st, nose(.007), mir(lo), [mir(li)], h=.05, d=.05, b=.003, m='metal').tint(lin('#8d8f8e') if not H else lin('#4a4238')))
        ln = panel(st, lambda u, z: np.stack([*NP(u, -.002 + .009 * np.clip(1 - ((np.abs(u) - .607) / .125) ** 2, 0, 1) * np.clip(1 - ((z - .717) / .088) ** 2, 0, 1)), z], -1), mir(li), h=.035, d=.012, b=.002, m='stlamp' if not dead else 'rubber'); o.append(reuv(ln, 'stlamp', LAMP['rect'], *((.487, .726) if s > 0 else (-.726, -.487)), .635, .799).tint((1.05, 1.02, .90)))
        o.append(panel(st, nose(.004), [(s * u, z) for u, z in poly([(.742, .628), (.800, .628), (.800, .806), (.742, .806)], .010)], h=.03, d=.05, b=.004, m='lens').tint((.36, .355, .33) if not H else (.22, .20, .15)))
        o.append(panel(st, nose(.004), [(s * u, z) for u, z in poly([(.804, .628), (.868, .628), (.872, .800), (.804, .806)], .010)], h=.03, d=.05, b=.004, m='lens').tint((.95, .22, .015) if not H else (.22, .07, .01)))
        o.append(panel(st, nose(-.012), [(s * u, z) for u, z in ((.462, .612), (.892, .612), (.892, .822), (.462, .822))], h=.06, d=.03, m='stpaint').tint(red * .55))
    bo = spl([.330, .360, .432, .446, .470, .540, .586, .604, .612], [.018, .042, .058, .072, .080, .084, .074, .040, .0]); bum = lambda s, z: np.stack([*NP(s, bo(z)), z], -1); o.append(panel(st, bum, [(-1.02, .345), (-.95, .325), (.95, .325), (1.02, .345), (1.03, .610), (-1.03, .610)], [poly([(s * .53 - .075, .462), (s * .53 + .075, .462), (s * .53 + .075, .512), (s * .53 - .075, .512)], .008) for s in (-1, 1)], h=.034, vs=(.432, .446, .462, .512, .586, .604), d=.03, m='plastic').tint(blk)); o.append(B(1.40, .02, .20, .004, 'rubber').mv(0, -2.485, .47))
    for s in (-1, 1): o.append(panel(st, lambda u, z: np.stack([*NP(u, .070), z], -1), poly([(s * .53 - .077, .460), (s * .53 + .077, .460), (s * .53 + .077, .514), (s * .53 - .077, .514)], .008), h=.022, m='lens').tint((.80, .16, .012) if not H else (.15, .05, .01)))
    pl = join([B(.345, .006, .155, .001, 'metal').tint((.8, .8, .78)), mark(st, 'P:plate_y', w=.335).mv(0, -.0042, 0)] + [bolt(st, .006, .004).rot('x', 90).mv(s * .10, -.004, .062) for s in (-1, 1)]); o.append(pl.rot('x', -4).rot('y', 0 if not H else 11).mv(-.10, -2.545 - .096, .485)); o.append(pl.rot('z', 180).rot('y', 0 if not H else -8).mv(-.16, 2.374, .510))
    # door, sill, corner behind the door; above the belt the glass house leans in
    zb = .985; up = lambda y, z: np.maximum(z - zb, 0); cab = lambda y, z: np.stack([X(y, np.minimum(z, zb)) - .012 * sstep(zb - .004, zb + .018, z) - up(y, z) * .29 - .10 * up(y, z) ** 2, y, z], -1)
    ol = poly([(-1.412, .350, .02), (-.228, .350, .02), (-.228, 1.522, .035), (-.795, 1.522, .05), (-1.360, 1.040, .03), (-1.412, .955, .04)]); wi = poly([(-.280, 1.050, .025), (-.280, 1.472, .035), (-.812, 1.472, .05), (-1.225, 1.105, .02), (-1.225, 1.050, .012)]); door = panel(st, cab, ol, [wi], vs=vs + (zb, zb + .016), d=.022, back='stpaint' if st.lod == 0 else None).tint(red); door = door + seal(st, cab, wi, .008, -.002)
    door = door + panel(st, lambda y, z: cab(y, z) + [.004, 0, 0], poly([(-1.216, 1.056), (-1.216, 1.110), (-1.262, 1.066), (-1.262, 1.056)][:4], .004), h=.03, m='plastic').tint(blk)
    hz = lambda y, z: cab(y, z) + [.003, 0, 0]; door = door + panel(st, hz, poly([(-.485, .845), (-.355, .845), (-.355, .895), (-.485, .895)], .010), h=.03, m='rubber') + panel(st, lambda y, z: cab(y, z) + [.012, 0, 0], poly([(-.478, .864), (-.366, .864), (-.366, .890), (-.478, .890)], .006), h=.03, d=.008, m='steel').tint(al) + turn(st, [(.010, 0), (.009, .004), (.002, .005)], 10, 'steel').rot('y', 90).mv(float(X(-.36, .81)) - .001, -.375, .815)
    mi = pipe(st, [(.0, .02, -.02), (.075, -.005, .0), (.10, -.01, .02)], .013, .02, 'plastic', 8).tint(blk) + soft(st, .185, .070, .135, .022, .035, 'plastic').rot('z', -8).tint(blk).mv(.155, -.02, .045) + pillow(rr(.160, .110, .02, 3), .002, 'glass', 1).rot('z', 180 - 8).mv(.150, .0165, .045); door = door + mi.mv(float(cab(A3([-1.24]), A3([1.08]))[0, 0]) - .005, -1.245, 1.080)
    glass = panel(st, lambda y, z: cab(y, z) - [.012, 0, 0], poly([(-.27, 1.03, 0), (-.27, 1.48, 0), (-.815, 1.48, 0), (-1.235, 1.105, 0), (-1.235, 1.03, 0)]), h=.12, m='glass', b=.001, d=.004)
    zl = 1.17; low = panel(st, lambda y, z: cab(y, z) - [.012, 0, 0], poly([(-.27, 1.03, 0), (-.27, zl, 0), (-1.16, zl, 0), (-1.235, 1.105, 0), (-1.235, 1.03, 0)]), h=.12, m='glass', b=.001, d=.004); Lh = door + glass; Rh = mirrored(door + low)
    if H: Rh = (Rh.mv(.84, 1.41, 0).rot('z', 22).mv(-.84, -1.41, 0)).mv(-.01, 0, -.012)
    o += [Lh, Rh]
    q.append(panel(st, side, poly([(-1.468, .262, .02), (-.112, .262, .01), (-.112, .340, .005), (-1.468, .340, .005)]), h=.06, d=.03).tint(red * .9)); q.append(panel(st, lambda y, z: side(y, z) + [.004, 0, 0], [(-1.40, .312), (-.13, .312), (-.13, .322), (-1.40, .322)], h=.12, d=.004, b=.001, m='steel').tint(al) if st.lod == 0 else None)
    q.append(panel(st, cab, poly([(-.218, .350, .01), (-.112, .350, .01), (-.112, 1.535, .02), (-.218, 1.535, .02)]), vs=vs + (zb, zb + .016), d=.03).tint(red))
    in_ = lambda k: (lambda y, z: cab(y, z) - [k, 0, 0]); q += [panel(st, in_(.034), [(-1.48, .30), (-1.36, .30), (-1.36, 1.0), (-1.48, .93)], h=.2, d=.004, m='rubber'), panel(st, in_(.034), [(-.262, .30), (.02, .30), (.02, 1.03), (-.105, 1.03), (-.105, 1.54), (-.262, 1.54)], h=.2, vs=(zb, zb + .016), d=.004, m='rubber'), panel(st, in_(.030), [(-1.44, .285), (-.10, .285), (-.10, .37), (-1.44, .37)], h=.3, d=.004, m='rubber')]
    # screen, pillars, cab roof
    gw = lambda t: .712 - .128 * t; gs = lambda x, t: np.stack([x, -1.425 + .640 * t + (.115 - .05 * t) * (x / gw(t)) ** 2, 1.030 + .478 * t - .012 * (x / gw(t)) ** 2], -1); L = .80; gl = lambda x, v: gs(x, v / L); go = poly([(-.712, 0), (.712, 0), (.584, L), (-.584, L)], .055, 5)
    if H and st.lod < 2: a = np.linspace(0, 2 * pi, 27)[:-1]; ho = np.c_[.20 + .23 * (1 + .30 * g.normal(size=26).clip(-1, 1)) * cos(a), .45 + .17 * (1 + .30 * g.normal(size=26).clip(-1, 1)) * sin(a)]; o.append(panel(st, gl, go, [ho], h=.07, m='glass', b=.0005, d=.005, back='glass'))
    else: o.append(panel(st, gl, go, h=.09, m='glass', b=.001, d=.006))
    o.append(seal(st, gl, poly([(-.720, -.008), (.720, -.008), (.592, L + .008), (-.592, L + .008)], .06, 5), .013, .002, n=8)); wf = lambda x, v: gl(x, v) + surfn(gl, np.c_[np.ravel(x), np.ravel(v)], 1).reshape(np.shape(x) + (3,)) * .001; o.append(mark_on(st, wf, 'A:screen', 0, L - .075, w=.98, c=wht, n=12))
    t = np.linspace(-.05, 1.07, 9); ap = np.stack([gw(t) + .048, -1.425 + .640 * t + .105 - .05 * t, 1.018 + .478 * t], 1); q.append(sweep(ap, rr(.085, .055, .020, 3), 'stpaint', up=(.75, -.35, .55)).tint(red))
    dr = trace(cab, [(-1.36, 1.050), (-.80, 1.532), (-.72, 1.538), (-.112, 1.538)], -.004); q.append(wire(rd(dr, .08, 4), .012, st.n(6, 4), 'stpaint').tint(red * .9))
    ro = lambda x, y: np.stack([x, y, 1.572 - .036 * (np.abs(x) / .60) ** 2.4 - .040 * (1 - sstep(-.80, -.62, y - .05 * (x / .6) ** 2)) ** 2], -1); o.append(panel(st, ro, poly([(-.635, -.715, .05), (0, -.790, 0), (.635, -.715, .05), (.655, -.112, .02), (-.655, -.112, .02)], .05), h=.09, d=.03).tint(red))
    cw = lambda x, y: np.stack([x, y, 1.028 - .030 * (np.abs(x) / .75) ** 2 - .22 * np.maximum(-y - 1.44 + .1 * (x / .75) ** 2, 0)], -1); o.append(panel(st, cw, A3([(float(x), float(yh(x)) + .010) for x in np.linspace(-.74, .74, 15)] + [(float(x), -1.400 + .105 * (x / .72) ** 2) for x in np.linspace(.74, -.74, 15)]), h=.05, d=.02, m='plastic').tint(blk))
    for x0, tl in ((-.50, .46), (.10, .50)) if not H else ((-.50, .46),): p0 = gl(A3([x0]), A3([-.025]))[0] + [0, -.02, .012]; pp = gl(np.linspace(x0 - .04, x0 + .36, 5), np.linspace(.055, .115, 5)) + [0, -.012, .012]; o += [turn(st, [(.018, 0), (.016, .02), (.004, .026)], 10, 'plastic').tint(blk).mv(*(p0 - [0, 0, .015])), wire(A3([p0, (p0 + pp[2]) / 2 + [0, -.004, .012], pp[2]]), .006, 6, 'rubber'), wire(pp - [0, 0, .004], .006, 5, 'rubber')]
    # room of the driver
    fl = .52; sc = paint(st, '#2e2c30', '#3a352e', 1.); o += [B(1.60, 1.36, .03, .004, 'rubber').mv(0, -.78, fl), B(1.50, .05, .44, .01, 'plastic').tint(dk * 2).mv(0, -1.33, .80), soft(st, 1.46, .32, .20, .05, .06, 'plastic').tint(dk * 2.4).mv(0, -1.20, .945), B(1.62, .03, 1.0, .005).tint(red * .8).mv(0, -.128, 1.03)]
    for x in (-.36, .36): o += [soft(st, .52, .50, .16, .05, .08, 'cloth').tint(sc).mv(x, -.52, .74), soft(st, .50, .13, .60, .05, .06, 'cloth').tint(sc).rot('x', -14).mv(x, -.24, 1.05)]
    o += [(ringt(st, .19, .014, 'rubber', 32, 8) + turn(st, [(.055, -.02), (.052, .0), (.03, .016), (.002, .02)], 16, 'plastic').tint(dk * 1.6) + join([rod(st, (0, 0, -.004), (.18 * cos(a), .18 * sin(a), 0), .011, 'plastic', 8).tint(dk * 1.6) for a in np.radians([90, 215, 325])])).rot('x', 62).mv(-.36, -1.00, 1.03), rod(st, (-.36, -1.02, 1.01), (-.36, -1.25, .90), .024, 'plastic').tint(dk * 1.6)]
    # bed
    ol = poly([(-.100, .345, .01)] + arc((yb, .345), Rb, 180, 8, 28) + [(1.62, .425, .03), (2.355, .470, .03), (2.355, .565, .004), (2.300, .565, .004), (2.300, 1.005, .004), (2.355, 1.005, .004), (2.355, 1.036, .01), (-.100, 1.036, .008)]); q.append(panel(st, side, ol, vs=vs, d=.03).tint(red))
    e = np.linspace(-.095, YB - .005, 10); q.append(agree(grid(np.stack([np.stack([X(y, 1.036) - k, y, 1.036 + d + 0 * y], 1) for y, k, d in ((e, .0, .002), (e, .055, .004))]), 'stpaint'), np.broadcast_to((0, 0, 1.), (2, 10, 3))).tint(red))
    fz = lambda y, z: side(y, z) + [.0015, 0, 0]; q.append(panel(st, fz, poly([(.545, .775), (.655, .775), (.655, .880), (.560, .880), (.545, .862)], .012), h=.05, d=.004, b=.002).tint(red * .97) if st.lod < 2 else None); q.append(turn(st, [(.011, 0), (.009, .005), (.002, .006)], 10, 'steel').rot('y', 90).mv(float(X(.57, .83)) + .001, .570, .845) if not st.lod else None)
    # tail lamps, tail panel
    for z0, z1, c in ((.570, .690, '#e9e6de'), (.694, .880, '#a80f12'), (.884, 1.000, '#d9661a')): lm = soft(st, .150, .070, z1 - z0, .012, .022, 'lens'); q.append(lm.tint(lin(c, .4 if H else (1.3 if z0 > .6 else .75))).mv(.752, 2.352, (z0 + z1) / 2))
    q.append(B(.135, .04, .47, .005, 'rubber').mv(.752, 2.315, .785)); q.append(B(.040, .05, .40, .006).tint(red).mv(.655, 2.335, .83)); tail = lambda x, z: np.stack([x, 2.362 - .03 * (x / .8) ** 4 - .02 * ((z - .55) / .1) ** 2 * .5, z], -1); o.append(panel(st, tail, poly([(-.810, .425, .04), (.810, .425, .04), (.810, .568, .01), (.668, .572, .01), (.668, .640, .006), (-.668, .640, .006), (-.668, .572, .01), (-.810, .568, .01)]), h=.07, d=.03, side=-1).tint(red * .9))
    # cabin walls: along the side, round the corner, across the back up to the middle
    rc, Y1, Y0 = .10, YB + .012, -.112; U1 = Y1 - rc; U2 = U1 + rc * pi / 2; xw = lambda z: .806 - (z - 1.04) * .050
    def wall(u, z): a = np.clip((u - U1) / rc, 0, pi / 2); e = np.maximum(u - U2, 0); return np.stack([xw(z) - rc * (1 - cos(a)) - e, np.minimum(u, U1) + rc * sin(a), z], -1)
    ux = lambda x, z=1.4: U2 + xw(z) - rc - x                                    # way along the wall to the place x on the back
    xe, ze, zc = .850, 1.752, 1.812                                             # roof: half width, lower edge of the band, spring of the arch
    a = np.linspace(0, pi / 2, 40); rx, rz = xe * sin(a) ** .92, zc + .238 * cos(a) ** 1.12; arch = lambda x: np.interp(np.abs(x), rx, rz); th_ = lambda x: arch(x) - .010
    top = [(float(ux(x)), float(th_(min(x, .80))) if x < .80 else 1.80, 0) for x in np.linspace(.70, 0, 12)]; hx = .375
    ol = [(Y0, 1.040, .004), (U1 + .035, 1.040, .01), (float(ux(.690)), 1.040, .012), (float(ux(.690)), .655, .01), (float(ux(hx)), .655, .01), (float(ux(hx)), 1.885, .20), (float(ux(0)), 1.905, 0), (float(ux(0)), float(th_(0)), 0)] + top[::-1][1:] + [(U1 + .06, 1.80, 0), (Y0, 1.80, .004)]
    W1 = poly([(.030, 1.352), (1.520, 1.352), (1.520, 1.700), (.030, 1.700)], .012, 2); W2 = poly([(1.655, 1.440), (2.180, 1.440), (2.180, 1.690), (1.655, 1.690)], .055, 5); W3 = poly([(float(ux(.635)), 1.400), (float(ux(.465)), 1.400), (float(ux(.465)), 1.690), (float(ux(.635)), 1.690)], .055, 5); SL = [poly([(float(ux(x + .032)), .80), (float(ux(x - .032)), .80), (float(ux(x - .032)), 1.09), (float(ux(x + .032)), 1.09)], .028, 4) for x in (.60, .50)]; LV = [poly([(y, 1.105), (y + .60, 1.105), (y + .60, 1.182), (y, 1.182)], .022, 3) for y in (.08, .78, 1.48)]
    q.append(panel(st, wall, poly(ol), [W1, W2, W3] + SL + LV, h=.05, us=(U1, U2), d=.028, back='stpaint', bc=inn).tint(red)); q += [seal(st, wall, l, .013 if l is W2 else .010, .001) for l in [W2, W3] + SL]
    o_in = lambda k: (lambda u, z: wall(u, z) - surfn(wall, np.c_[np.ravel(u), np.ravel(z)]).reshape(np.shape(u) + (3,)) * k)
    q += [panel(st, o_in(.012), l, h=.12, d=.004, b=.001, m='glass') for l in ([W2, W3] if not H else [W3])] + [panel(st, o_in(.012), l, h=.1, d=.004, b=.001, m='glass') for l in SL] + [panel(st, o_in(.010), l, h=.12, d=.004, b=.001, m='plastic').tint(paint(st, '#c9b58e', '#6b6250')) for l in LV]
    alu = lin('#b4b6b6') if not H else lin('#6a5f52'); af = lambda y0, y1, z0, z1, w=.028, t=.030: join([B(t, y1 - y0, w, .004, 'metal').mv(0, (y0 + y1) / 2, z) for z in (z0 + w / 2, z1 - w / 2)] + [B(t - .002, w, z1 - z0 - 2 * w, .004, 'metal').mv(0, y, (z0 + z1) / 2) for y in (y0 + w / 2, y1 - w / 2)]); xm = float(xw(1.52)); q.append(af(.022, 1.528, 1.344, 1.708).map(lambda v: np.c_[v[:, 0] + xw(v[:, 2]) - .008, v[:, 1:]]).tint(alu))
    pane = lambda y0, y1, x: af(y0, y1, 1.366, 1.690, .020, .014).map(lambda v: np.c_[v[:, 0] + xw(v[:, 2]) - x, v[:, 1:]]).tint(alu * .85) + panel(st, lambda y, z: np.stack([xw(z) - x, y, z], -1), [(y0 + .012, 1.378), (y1 - .012, 1.378), (y1 - .012, 1.678), (y0 + .012, 1.678)], h=.2, d=.004, b=.001, m='glass'); q.append(pane(.048, .775, .006)); q.append(pane(.120, .850, .024) if not H else None)
    # roll of canvas above the window, tied with three straps
    rl = lambda y: np.stack([xw(1.735) + .026 + 0 * y, y, 1.722 - .008 * sin((y - .05) / 1.45 * 3 * pi) ** 2], 1); yy = np.linspace(.06, 1.49, 25 if not st.lod else 7); q.append(wire(rl(yy), .021 * (1 + .10 * sin(yy * 37)), st.n(9, 5), 'cloth').tint(paint(st, '#5d6a63', '#3f423a'))); q += [ringt(st, .026, .004, 'rubber', 14, 5, ax='y').mv(*rl(A3([y]))[0]) for y in (.22, .78, 1.33)] if not st.lod else []
    # roof sheet with the visor
    S = np.r_[[(0., 0.)], np.c_[rx, rz][1:], [(xe, ze)]]; S[0] = (0, rz[0]); sl = np.r_[0, np.cumsum(np.hypot(*np.diff(S, axis=0).T))]; SM = sl[-1]; sb = sl[-2]
    def roof(s, y): k = np.abs(s); x, z = np.interp(k, sl, S[:, 0]), np.interp(k, sl, S[:, 1]); t = np.clip((Y0 - y) / 1.0, 0, 1.2); sag = pk * np.exp(-((y - 1.3) / .55) ** 2) * (1 - (x / xe) ** 2); return np.stack([x * (1 + .028 * t ** 2) * np.where(s < 0, -1, 1), y, z + .040 * sstep(sb - .03, SM, k) * t - .105 * t ** 1.5 * (1 - (x / xe) ** 2) - .022 * (x / xe) ** 2 * t - .022 * sstep(1.9, 2.55, y) - sag], -1)
    pk = .0 if not H else .06; YE = 2.500; fr = lambda k: -1.185 + .22 * k ** 2.6; ss = np.linspace(-1, 1, 41); ol = [(float(s * SM), float(fr(abs(s)))) for s in ss] + [(SM, YE - .02), (SM * .85, YE)] + [(-SM * .85, YE), (-SM, YE - .02)]; o.append(panel(st, roof, A3(ol), h=.065, us=(-sb, sb), d=.010, b=.003, back='stpaint', bc=lambda v: np.where(v[:, 1:2] > Y0 - .02, inn, .75)).tint(lambda v: red + (red2 - red) * (np.clip((v[:, 2:] - 1.80) / .12, 0, 1) * (.45 + .4 * vnoise(v, 1.6, 4)[:, None])).clip(0, 1)))
    o.append(wire(trace(roof, [(float(s * SM), float(fr(abs(s))) + .004) for s in ss[::(1, 1, 3)[st.lod]]], -.004), .010, st.n(6, 4), 'stpaint').tint(red)); o.append(wire(trace(roof, [(float(s * SM), YE - .004) for s in np.linspace(-1, 1, 31 >> st.lod)], -.005), .010, st.n(6, 4), 'stpaint').tint(red * .9))
    if not st.lod:
        yy = np.arange(-.02, 2.46, .092); rv = turn(st, [(.0075, 0), (.0065, .003), (.0008, .005)], 9, 'stpaint', 0)
        for s in (-1, 1): P = roof(np.full(len(yy), s * (SM - .020)), yy); o.append(arr(rv.rot('y', 90 * s), None, P + [s * .0005, 0, 0]).tint(red * .9))
        for y in (Y0 - .02, 1.17): P = trace(roof, [(s, y) for s in np.linspace(-SM * .98, SM * .98, 40)], .001); o.append(agree(grid(np.stack([P + [0, -.016, 0], P + [0, .016, 0]]), 'stpaint'), np.r_[P, P] - [0, y, 1.5]).tint(red2 * .92))
    # box under the visor
    yk = -.905; pxy = rd([(.768, Y0, 0), (.768, yk + .05, 0), (.40, yk - .035, 0), (0, yk - .050, 0)], .14, 7); px, py = pxy[:, 0], pxy[:, 1]; ps = np.r_[0, np.cumsum(np.hypot(np.diff(px), np.diff(py)))]; PM = ps[-1]
    def box_(s, z): k = s; lean = (z - 1.62) * .10; x, y = np.interp(k, ps, px), np.interp(k, ps, py); return np.stack([x - lean * (x > .74) * .4, y + lean * (y < -.8), z], -1)
    zr = lambda s: roof(np.interp(np.interp(s, ps, px), rx, sl[:len(rx)]), np.interp(s, ps, py))[..., 2] - .014
    ts = np.linspace(0, PM, 26); sx_ = lambda x: float(np.interp(-x, -px, ps)); ol = [(0, 1.62), (PM, 1.62)] + [(float(s), float(zr(s))) for s in ts[::-1]]; hole = poly([(sx_(.465), 1.712, .015), (PM + .02, 1.712, 0), (PM + .02, 1.862, 0), (sx_(.40), 1.850, .03)])
    ol2 = [(0, 1.62, 0), (PM, 1.62, 0), (PM, 1.712, 0), (sx_(.465), 1.712, .015), (sx_(.420), 1.850, .03), (PM, 1.866, 0)] + [(float(s), float(zr(s)), 0) for s in ts[::-1]]; q.append(panel(st, box_, poly(ol2), h=.05, d=.02, back='stpaint', bc=.6).tint(red)); q.append(agree(grid(np.stack([box_(np.linspace(sx_(.50), PM, 9), np.full(9, z)) + [0, .055, 0] for z in (1.69, 1.88)]), 'rubber'), np.broadcast_to((0, -1., 0), (2, 9, 3))))
    lip = lambda s, w: np.stack([np.interp(s, ps, px), np.interp(s, ps, py)], -1); pn = np.c_[pxy[:, :2], np.full(len(pxy), 1.607)]; q.append(sweep(pn, rr(.062, .070, .020, 3), 'stpaint').tint(red)); q.append(agree(ngon(np.r_[np.c_[px, py, np.full(len(px), 1.582)], [[0, Y0, 1.582]]], 'stpaint'), (0, 0, -1.)).tint(red * .7))
    cs = A3([0, float(box_(A3([PM]), A3([1.79]))[0, 1]) - .004, 1.786]); o.append(ringt(st, .058, .0045, 'steel', 22, 6, ax='y').mv(*cs)); o.append(rod(st, cs + [0, 0, -.074], cs + [0, 0, .074], .004, 'steel', 6))
    for i in range(7 if st.lod < 2 else 3): a = math.radians(-14 + 9 * i); e = A3([.42 - .018 * i, .010, .022 * i - .052]); q.append(wire(np.stack([cs + [.058 * cos(a), 0, .058 * sin(a)], cs + A3([.24, .004, .014 * i - .030]), cs + e]), .0032, 4, 'steel'))
    # marker lamps
    amb = lambda x, y: (turn(st, [(.034, 0), (.034, .010), (.030, .012)], 14, 'steel') + ball(st, .029, 'lens', 12, .95).mv(0, 0, .014).tint((.95, .22, .015) if not H else (.2, .06, .01))).mv(*roof(A3([np.interp(x, rx, sl[:len(rx)])]), A3([y]))[0])
    q += [amb(.30, -1.04), amb(.66, -.93), amb(.70, 2.36)] if st.lod < 2 else []
    # front wall of the cabin beside the cab
    ol = [(0, 1.02), (.800, 1.02), (.775, 1.80)] + [(float(x), float(th_(x))) for x in np.linspace(.76, 0, 9)]; q.append(panel(st, lambda x, z: np.stack([x, Y0 + 0 * x, z], -1), A3(ol), h=.12, d=.02, back='stpaint', bc=inn).tint(red))
    # room of the passengers
    o += [B(1.60, YB - Y0 - .02, .03, .003, 'steel').tint((.62, .62, .62)).mv(0, (YB + Y0) / 2, .630)] + ([B(.030, YB - Y0 - .06, .012, .003, 'teak').tint((.7, .7, .7)).mv(x, (YB + Y0) / 2, .650) for x in np.linspace(-.33, .33, 6)] if not st.lod else []); sr = paint(st, '#5a1717', '#4a2a22'); LB = 2.20
    q += [B(.02, LB, .30, .003).tint(red * .7).mv(.45, 1.14, .795), B(.36, LB, .025, .004, 'teak').mv(.605, 1.14, .945)]
    for i in range(2): y = .04 + LB * (i + .5) / 2; q += [soft(st, .365, LB / 2 - .012, .075, .026, .045, 'plastic').tint(sr).mv(.603, y, .990), soft(st, .055, LB / 2 - .012, .26, .022, .026, 'plastic').tint(sr).mv(.752, y, 1.185)]
    q.append(pipe(st, [(.34, .02, 1.96), (.34, .02, 1.885), (.34, 2.20, 1.870), (.34, 2.20, 1.95)], .013, .05)); q += [rod(st, (.34, y, 1.88), (.34, y, 1.97), .008, 'steel', 7) for y in (.75, 1.45)]; o.append(turn(st, [(.07, 0), (.066, .018), (.04, .032), (.002, .038)], 16, 'glowwhite' if not H else 'ceramic').rot('x', 180).mv(0, 1.1, 2.034 - (.06 if H else 0))); o.append(mark(st, 'P:poster1', h=.34).rot('z', 180).mv(.42, Y0 + .034, 1.52)); o.append(mark(st, 'P:poster0', h=.34).rot('z', 180).mv(-.36, Y0 + .034, 1.52))
    if st.lod == 0: o += [soft(st, .24, .16, .28, .03, .05, 'plastic').tint((.015, .05, .16)).mv(.18, .10, .79)] if not H else []
    # kick plates, trim of the back opening
    q.append(panel(st, lambda u, z: wall(u, z) + [0, .003, 0], poly([(float(ux(.688)), .658), (float(ux(hx + .004)), .658), (float(ux(hx + .004)), .770), (float(ux(.688)), .770)], .01), h=.08, d=.004, b=.001, m='metal').tint(lin('#b9babb') if not H else lin('#5d4c40'))); tr = trace(wall, poly([(float(ux(hx)), .66, 0), (float(ux(hx)), 1.885, .20), (float(ux(0)), 1.905, 0)][:3], .2, 6)[:-1].tolist() + [(float(ux(0)), 1.905)], .004); q.append(wire(tr, .011, st.n(6, 4), 'steel').tint(al))
    # ladders, step, rail along the bed
    mt_ = lin('#7f8283') if not H else lin('#5a4438'); tube_ = lambda pts, r=.0145, b=.05: pipe(st, pts, r, b, 'metal', 10, 5).tint(mt_); xa, xc = .455, .640; yl = lambda z: 2.655 - .040 * (z - .36)
    for x in (xa, xc): q.append(tube_([(x, 2.70, .372), (x, yl(1.0), 1.0), (x, yl(1.9), 1.93 if x > .5 else 1.985), (x, 2.505, float(arch(x)) + .045), (x, 2.36, float(arch(x)) + .020), (x, 2.33, float(arch(x)) - .02)], .0145, .07))
    q += [rod(st, (xa, yl(z), z), (xc, yl(z), z), .011, 'metal', 8).tint(mt_) for z in (.62, .88, 1.14, 1.40, 1.66, 1.90)]
    fr_ = rd([(.0, 2.735, .360), (.66, 2.735, .360), (.72, 2.66, .360), (.72, 2.42, .360)], .06, 5); q.append(wire(fr_, .017, st.n(8, 4), 'metal').tint(mt_)); q += [B(.70, .016, .010, .002, 'steel').mv(.35, y, .366).tint((.75, .74, .72)) for y in (np.linspace(2.46, 2.71, 8) if not st.lod else (2.5, 2.6, 2.7) if st.lod == 1 else ())]; o.append(B(.86, .235, .022, .004, 'teak').tint((.42, .38, .34)).mv(.02, 2.575, .382)); q += [rod(st, (x, 2.44, .36), (x, 2.20, .50), .016, 'steel', 8) for x in (.30, .60)] + [B(.05, .30, .03, .004, 'steel').tint(dk * 4).mv(.45, 2.40, .35)]
    q.append(tube_([(.72, 2.60, .360), (.80, 2.50, .420), (.873, 2.435, .56), (.873, 2.435, 1.075), (.873, 2.30, 1.075), (.876, .06, 1.075), (.868, -.02, 1.062), (.835, -.03, 1.045)], .0150, .07)); q += [B(.030, .035, .028, .004, 'steel').mv(.856, y, 1.052) for y in (.35, .95, 1.55, 2.15)] if st.lod < 2 else []
    # words
    fw = lambda y, z: side(y, z); cw_ = lambda y, z: cab(y, z)
    for s in (1, -1):
        M = (lambda p: p) if s > 0 else (lambda p: p.sc(-1, 1, 1)); K = dict(c=wht, dirn=1)
        def wd(fn, key, u, v, **k):                                             # writes on the left side; for the right side the word runs the other way and the part is mirrored
            p = mark_on(st, fn, key, u, v, dirn=s, **k); return M(p) if s > 0 else M(p)
        o += [wd(fw, 'A:route', 1.10, .925, w=2.24, h=.104, c=wht, n=28), wd(fw, 'A:fleet', 2.00, .53, w=.42, h=.070, c=wht), wd(cw_, 'A:emblem', -.80, .800, w=.260, c=wht), wd(cw_, 'A:hotline', -.80, .485, w=.90, h=.075, c=wht), wd(o_in(-.012 + .0125 + .003), 'A:service', 1.918, 1.565, w=.44, c=wht)]
        rb = lambda y, v: roof(np.full(np.shape(y), SM - .0) - (v - ze), y); o.append(wd(lambda y, v: roof(SM - (v - ze), y), 'A:fare', 1.10, 1.812, w=2.15, h=.088, c=wht, n=16))
    # rack
    if 1:
        zz = lambda x, y=1.: float(arch(x)) + .028; hx_, y0, y1 = .715, -.34, 2.30; k = 6 >> st.lod; up_ = rr(2 * hx_, y1 - y0, .30, max(k, 2), (0, (y0 + y1) / 2)); lo_ = rr(2 * (hx_ - .065), y1 - y0 - .13, .26, max(k, 2), (0, (y0 + y1) / 2)); rkm = A3([.02, .02, .022]) if not H else A3([.10, .05, .03]); rk = []; dz = lambda y: .050 * sstep(.35, -.34, y)
        U_ = A3([(x, y, 2.215 - dz(y)) for x, y in up_]); L_ = A3([(x, y, zz(x) + .012) for x, y in lo_]); rk += [wire(U_, .0095, st.n(8, 4), 'metal', closed=True), wire(L_, .0080, st.n(6, 4), 'metal', closed=True)]
        def even(P, n): Q = np.r_[P, P[:1]]; d = np.r_[0, np.cumsum(np.linalg.norm(np.diff(Q, axis=0), axis=1))]; t = np.arange(n) / n * d[-1]; return np.stack([np.interp(t, d, Q[:, j]) for j in range(3)], 1)
        n = (72, 34, 16)[st.lod]; a_, b_ = even(U_, n), even(L_, n); c_ = (a_ + b_) / 2 + nz((a_ - b_) * [1, 1, 0]) * .045 + [0, 0, -.012]; rk += [wire(catmull([b, c, a], (4, 2, 1)[st.lod]), .0048, st.n(5, 3), 'metal', cap=False) for a, b, c in zip(a_, b_, c_)]
        rk += [wire(A3([(x, y, zz(x) + .012) for x in np.linspace(-.64, .64, 11 if not st.lod else 5)]), .006, st.n(6, 4), 'metal') for y in np.linspace(-.12, 2.08, 9 if not st.lod else 4)] + [rod(st, (x, -.24, zz(x) + .024), (x, 2.20, zz(x) + .024), .006, 'metal', 6) for x in (-.45, -.15, .15, .45)] + [rod(st, (s * .42, y, zz(.42) - .040), (s * .42, y, zz(.42) + .02), .011, 'metal', 8) for s in (-1, 1) for y in (0., .95, 1.9)]; rk = join(rk).tint(rkm); o.append(rk if not H else rk.rot('z', 3.5).rot('y', 2.5).mv(.05, 0, -.045))
    o.append(wire(A3([(-.80, -1.44, .99), (-.80, -1.40, 1.35), (-.79, -1.28, 1.90)]), [.0035, .0028, .0015], 5, 'steel')) if not st.lod and not H else None
    # below: frame, axles, tank, exhaust, spare wheel, flaps
    d3 = dk * 3; ch = [B(.07, 4.5, .12, .006, 'steel').mv(s * .42, -.05, .47) for s in (-1, 1)] + [B(.84, .07, .08, .005, 'steel').mv(0, y, .47) for y in (-2.2, -.6, .4, 1.75, 2.2)] + [B(1.55, 1.36, .02, .003, 'metal').mv(0, .30, .565), B(1.10, 1.0, .02, .003, 'metal').mv(0, 1.80, .575), B(1.2, .85, .02, .003, 'metal').mv(0, ya, .47)]
    ch += [rod(st, (-.66, yb, R), (.66, yb, R), .042, 'steel', 10), ball(st, .145, 'steel', 14).mv(.03, yb, R), rod(st, (.03, yb - .1, R + .02), (.03, -.7, .45), .036, 'steel', 9), rod(st, (-.66, ya, R), (.66, ya, R), .034, 'steel', 9), B(.44, .55, .24, .03, 'steel').mv(0, -.95, .46), soft(st, .34, .75, .22, .04, .05, 'metal').mv(.60, .30, .44)]
    for s in (-1, 1): ch += [B(.055, 1.15 - .24 * i, .012, .002, 'steel').mv(s * .54, yb, R + .075 - .014 * i) for i in range(4 if not st.lod else 1)]
    o.append(join(ch if st.lod < 2 else ch[7:9]).tint(d3)); o.append(tyre2(st, .32, .18, .20).rot('y', 90).mv(0, 1.95, .43)); ex = lathe([(.040, 0), (.046, .002), (.047, .36), (.040, .38), (.036, .38), (.038, .10), (.002, .09)], max(9, st.n(20)), 'steel', 0, False).rot('x', 90).mv(-.60, 2.42, .405); o += [ex] if st.lod == 2 else [ex, pipe(st, [(-.60, 2.08, .40), (-.60, 1.75, .42), (-.35, 1.5, .55), (-.30, .4, .42), (-.28, -.8, .42)], .024, .1, 'steel', 9).tint(d3), cyl(.075, .075, .5, 14, .01, 'steel').rot('x', 90).mv(-.29, .75, .42).tint(d3)]
    q += [B(.235, .010, .30, .003, 'rubber').rot('x', 7).mv(.715, yb + Rb + .055, .295), B(.225, .010, .27, .003, 'rubber').rot('x', 4).mv(.715, ya + Ra + .035, .265)]
    for yw, rw in ((ya, Ra), (yb, Rb)): a = np.linspace(-.30, pi + .30, 15); P = np.stack([np.stack([np.full(15, x), yw + (rw + .006) * cos(a), .345 + (rw + .006) * sin(a)], 1) for x in (.44, .800)]); g_ = slab(P, .006, 'metal'); cp = agree(ngon(P[0], 'metal'), (1., 0, 0)); q.append((g_ + cp + cp.flip().mv(-.004, 0, 0)).tint(dk * 1.5))
    wc = paint(st, '#a7a59f', '#6a4a36'); fx = .728
    for i, (x, y) in enumerate(((fx, ya), (-fx, ya), (fx, yb), (-fx, yb))):
        w_ = tyre2(st, R, tw, .195) + steelwheel(st, .195, tw, wc, 12, cap=(.95, .95, .95) if not (H and i == 1) else (.4, .3, .25)).rot('x', 40 * i)
        if H: w_ = squash(w_, R, (.085, .06, .07, .012)[i]).mv(0, 0, -(.085, .06, .07, .012)[i])
        w_ = w_ if x > 0 else w_.sc(-1, 1, 1); o.append(w_.rot('z', 11 if H and y == ya else 0).mv(x, y, R))
    p = join(o) + both(join([a for a in q if a is not None])); p = aged(st, p, '#c25560', .62, .8, '#857a70', ((ya, R), (yb, R)), .30, .60)
    if H: p = p + ivy(st, [(-.95, 2.0, .0), (-.92, 1.9, .7), (-.88, 1.5, 1.3), (-.84, 1.1, 1.8), (-.5, .8, 2.02), (-.1, .5, 2.10)], 3, .008, 40, .085) + ivy(st, [(.95, -2.3, 0), (.86, -2.2, .5), (.80, -2.0, .92), (.4, -1.7, 1.0), (.2, -1.4, 1.1)], 4, .007, 36, .08) + tuft(st, .95, 70, .3, 1).sc(1, 2.4, 1)
    p = lacquered(st, p.mv(0, -.05, 0)); return fin(st, p, 5, .016, (.5, -1.4), 1., W=[(x, y - .05, R, .16) for x in (-fx, fx) for y in (ya, yb)])
# ------------------------------------------------------------------ small parts shared by the light vehicles
def pin(st, fn, pts, w=.006, c=(1, 1, 1), off=.0012, side=1, closed=False, step=.03, m='stpaint'):
    """painted line of width w along a polyline (u, v) of the surface fn"""
    if st.lod == 2 and w < .012: return Part()
    P = A3([p[:2] for p in pts], float); P = np.r_[P, P[:1]] if closed else P; Q = [P[0]]
    for a, b in zip(P[:-1], P[1:]): Q += list(a + (b - a) * np.linspace(0, 1, max(1, int(np.ceil(np.linalg.norm(b - a) / (step * (1 + 1.5 * st.lod))))) + 1)[1:, None])
    Q = A3(Q); T = nz(np.gradient(Q, axis=0) if not closed else np.roll(np.r_[Q[:-1], Q[:-1], Q[:-1]], -1, 0)[len(Q) - 1:2 * len(Q) - 1] - np.roll(np.r_[Q[:-1], Q[:-1], Q[:-1]], 1, 0)[len(Q) - 1:2 * len(Q) - 1]); T = np.r_[T[:len(Q) - 1], T[:1]] if closed else T; N = np.c_[-T[:, 1], T[:, 0]] * w / 2; A, B = trace(fn, Q + N, off, side), trace(fn, Q - N, off, side); return agree(grid(np.stack([A, B]), m), np.r_[surfn(fn, Q, side), surfn(fn, Q, side)]).tint(c)
def headlamp(st, r, L=.20, c=(1, 1, 1), m='steel', key='round', dead=False, n=30):
    """round lamp in a bullet housing, looking to -y, rim at y = 0"""
    b = lathe([(.004, -L), (r * .42, -L * .95), (r * .72, -L * .72), (r * .90, -L * .40), (r * .96, -L * .10), (r * .97, -.012), (r * 1.06, -.008), (r * 1.08, .002), (r * 1.03, .010), (r * .93, .008), (r * .90, -.002)][::(1, 1, 2)[st.lod]], max(9, st.n(n)), m, 0, False).rot('x', 90).tint(c)
    a = 2 * pi * np.arange(st.n(n, 9)) / st.n(n, 9); return b + (roundlamp(st, r * .92, r * .20, key, n).tint((1.05, 1.02, .92)) if not dead else agree(ngon(np.c_[cos(a) * r * .92, 0 * a, sin(a) * r * .92], 'rubber'), (0, -1., 0)))
def spiral(c, r0, r1, a0, turns, n=14):
    """flat scroll in (u, v)"""
    t = np.linspace(0, 1, n + 1); a = math.radians(a0) + 2 * pi * turns * t; r = r0 + (r1 - r0) * t; return np.c_[c[0] + r * cos(a), c[1] + r * sin(a)]
def scrollrail(st, L, h, r=.0055, m='steel', n=2, end=True):
    """chrome rail of bent rod in the plane (u, v): top and bottom bar, round end, pairs of scrolls between; starts at (0, 0)"""
    k = (8, 5, 3)[st.lod]; o = [wire(np.c_[rr(L, h, h * .46 if end else h * .18, max(1, 5 >> st.lod), (L / 2, h / 2)), 0 * np.ones(4 * (max(1, 5 >> st.lod) + 1))][:, [0, 2, 1]], r * 1.25, st.n(8, 4), m, closed=True)]
    if st.lod < 2:
        w = (L - h * .5) / n
        for i in range(n):
            u = h * .25 + w * (i + .5)
            for s in (-1, 1): q = np.r_[spiral((u + s * w * .27, h * .30), h * .05, h * .19, 90 if s > 0 else 90, 1.25 * s, 12 >> st.lod), [[u + s * w * .02, h * .52]], spiral((u + s * w * .20, h * .74), h * .15, h * .05, 180 if s > 0 else 0, -1.1 * s, 10 >> st.lod)]; o.append(wire(np.c_[q[:, 0], 0 * q[:, 0], q[:, 1]], r * .8, 5 if not st.lod else 3, m, cap=False))
    return join(o)                                                            # lies in x (along) and z (up)
def grip(st, L=.12, r=.017): return lathe([(r * .7, 0), (r * 1.25, .002), (r * 1.25, .008), (r, .012), (r * .92, L * .5), (r, L - .006), (r * .8, L), (.002, L)], max(9, st.n(14)), 'rubber', 0, False)
# ------------------------------------------------------------------ tuk-tuk
@asset('TukTuk', 'Vehicles', 'รถตุ๊กตุ๊ก')
def tuktuk(st):
    """What the photographs show (Commons: four tuk-tuks of Chiang Mai and Bangkok, one straight from the side; scale from the 0.55 m rear tyre)
    1 three wheels, wheelbase 2.16 m, 3.2 m long, 1.36 m wide, 1.87 m high; one single wheel in front under a bell-shaped mudguard
    2 the roof is one black vinyl sheet over three bows, highest at the back, falling to the front and coming down over the screen like a cap; seams, slight sag between the bows, rivets on the front edge
    3 cream TAXI box on two wire legs at the front edge, red letters
    4 cowl: one bent sheet, narrow, upright, dark blue #1b3148 to black, with thin yellow lines along every edge; above the belt it leans back round one big screen with thick rubber and round corners
    5 number plate in a wide chrome frame over the foot of the screen; below it three round chrome lamps: the middle one on a raised shield with a small slotted vent, the outer two in bullet housings on the corners
    6 fork legs with rubber bellows, yellow front wheel, red-orange rear wheels with grey caps
    7 twin steel tubes in front of the foot board on each side, one polished tube along it
    8 the driver sits on the engine box, high black seat back, battery in a tray beside him, handle bar with black grips, yellow mirrors
    9 low wall behind the driver with a chrome scroll rail; the entry between that wall and the rear body; wide black quilted bench, scroll-work arm rails, padded bar behind the heads
    10 polished arches over the rear wheels, flat chrome bumper round the back, flaps; chrome posts and grab loops"""
    H = st.k == 'H'; g = RG(12); blue = paint(st, '#1a3149', '#2a3436'); yel = paint(st, '#d9a21f', '#8a7434'); red = paint(st, '#a92a14', '#6a3324'); vin = paint(st, '#2c2d32', '#34342f'); blk = paint(st, '#28282b', '#26241f'); chrome = A3([1., 1., 1.]); cm_ = 'stchrome'; tb = lin('#a4a8ab') if not H else lin('#5e4a3c')
    B = lambda sx, sy, sz, b=.006, m='stpaint', **k: bx(st, sx, sy, sz, b, m, **k); o, q = [], []; yr, yf_, Rr_, Rf = .817, -1.344, .275, .265; P1 = lambda pts, r=.014, b=.05, c=None, n=10: pipe(st, pts, r, b, cm_, n, 5).tint(chrome if c is None else c)
    # ---- cowl: one plan curve carried up the front
    W0, rc = .50, .17; t = np.linspace(0, 1, 14); a = np.linspace(0, pi / 2, 12)[1:]; nx = np.r_[t * (W0 - rc), W0 - rc + rc * sin(a), W0, W0]; ny = np.r_[.04 * t ** 2, .04 + rc * (1 - cos(a)), .24, .29]; ns = np.r_[0, np.cumsum(np.hypot(np.diff(nx), np.diff(ny)))]; SM = float(ns[-1])
    wr_ = spl([.32, .60, 1.08, 1.56], [.88, .95, 1.0, .93]); fy = spl([.32, .60, .85, 1.085, 1.12, 1.56], [-1.10, -1.155, -1.178, -1.172, -1.155, -.905]); zb = 1.085
    def cowl(s, z): k = np.abs(s); return np.stack([np.interp(k, ns, nx) * np.where(np.asarray(s) < 0, -1, 1) * wr_(z), fy(z) + np.interp(k, ns, ny), z], -1)
    off = lambda fn, d: (lambda u, v: fn(u, v) + surfn(fn, np.c_[np.ravel(u), np.ravel(v)]).reshape(np.shape(u) + (3,)) * d)
    Sb = SM - .005; win = poly([(-.415, 1.150), (.415, 1.150), (.400, 1.500), (-.400, 1.500)], .085, 6); ol = poly([(-Sb, .345, .03), (-.165, .345, .02), (-.150, .60, .10), (.150, .60, .10), (.165, .345, .02), (Sb, .345, .03), (Sb, 1.555, .01), (-Sb, 1.555, .01)])
    o.append(panel(st, cowl, ol, [win], h=.05, vs=(zb, 1.12), d=.018, back='stpaint', bc=.8).tint(blue)); o.append(seal(st, cowl, win, .015, .003, n=9))
    if H and st.lod < 2: a = np.linspace(0, 2 * pi, 25)[:-1]; ho = np.c_[-.10 + .17 * (1 + .3 * g.normal(size=24).clip(-1, 1)) * cos(a), 1.34 + .10 * (1 + .3 * g.normal(size=24).clip(-1, 1)) * sin(a)]; o.append(panel(st, off(cowl, -.010), win, [ho], h=.07, m='glass', b=.0005, d=.005, back='glass'))
    else:
        o.append(panel(st, off(cowl, -.010), win, h=.10, m='crystal', b=.001, d=.004)); si = off(cowl, -.0095); o.append(panel(st, off(cowl, -.0085), poly([(-.412, 1.425), (.412, 1.425), (.396, 1.504), (-.396, 1.504)], .02, 3), h=.10, m='plastic', b=.0004, d=.001).tint(lin('#1c7a35')))
        o += [mark_on(st, si, k, u, v, w=w, off=.0035, slope=sl) for k, u, v, w, sl in (('A:cm', 0., 1.464, .20, 0.), ('P:st_tax', .335, 1.225, .075, 0.), ('P:st_tax', .250, 1.222, .075, .04), ('P:st_round', -.325, 1.365, .105, 0.), ('P:st_tel', -.265, 1.195, .225, -.02), ('P:st_round', .345, 1.345, .062, 0.))]
    o += [mark_on(st, cowl, k, u, v, w=w, slope=sl, c=(.86, .84, .80) if not H else (.5, .48, .42)) for k, u, v, w, sl in (('P:st_doi', .325, .640, .165, .05), ('P:st_silk', -.320, .600, .215, -.03))]
    o += [chips(st, cowl, l, n, (.002, r), sp, 11 + i, cs=RUST, clip=ol) for i, (l, n, r, sp) in enumerate([([(-.62, .362), (-.20, .362)], 110, .012, .010), ([(.20, .362), (.62, .362)], 110, .012, .010), ([(-.166, .42), (-.152, .60)], 26, .009, .007), ([(.166, .42), (.152, .60)], 26, .009, .007), ([(-.62, .42), (-.62, 1.0)], 30, .007, .009), ([(.62, .42), (.62, 1.0)], 30, .007, .009), ([(-.42, 1.128), (.42, 1.128)], 26, .006, .010)])]
    o.append(wire(trace(cowl, [(-.13, 1.505), (0, 1.40), (.17, 1.27)], .012), [.006, .005, .004], 5, 'rubber')); o.append(turn(st, [(.022, 0), (.020, .02), (.004, .026)], 12, 'plastic').rot('x', 60).tint(blk).mv(*trace(cowl, [(-.13, 1.508)], .0)[0]))
    yl = lambda pts, w=.007, **k: pin(st, cowl, pts, w, yel, **k); o.append(yl(poly([(-.452, 1.112), (.452, 1.112), (.434, 1.535), (-.434, 1.535)], .11, 6), closed=True)); o.append(yl([(-Sb, zb - .012), (Sb, zb - .012)], .008))
    for s in (-1, 1): o += [yl([(s * (Sb - .022), .365), (s * (Sb - .022), 1.055)]), yl([(s * (Sb - .022), .365), (s * .19, .365), (s * .185, .52)])]; o.append(wire(trace(cowl, [(s * Sb, z) for z in np.linspace(.35, 1.55, 14 >> st.lod)], -.004), .008, st.n(6, 4), cm_).tint(chrome))
    # shield with the middle lamp and the vent
    sh = lambda s, z: off(cowl, .012)(s, z) + np.stack([0 * s, -.050 * np.exp(-(s / .085) ** 2) * sstep(1.09, 1.00, z), 0 * s], -1); so = [(-.150, 1.062), (0, 1.045), (.150, 1.062), (.090, .985), (.082, .900), (.105, .820), (.170, .735), (-.170, .735), (-.105, .820), (-.082, .900), (-.090, .985)]; so = np.r_[catmull(so + so[:1], 3)[:-1]]
    o.append(panel(st, sh, so, h=.035, d=.05, b=.004).tint(blue)); o.append(pin(st, sh, thin(so * [.88, 1] + [0, 0], .001)[:], .007, yel, closed=True))
    zl = .952; o.append(headlamp(st, .078, .10, chrome, cm_, dead=False).mv(0, float(sh(A3([0.]), A3([zl]))[0, 1]) - .055, zl)); ve = float(sh(A3([0.]), A3([.838]))[0, 1])
    vo = rr(.150, .040, .019, 4); o.append(wire(np.c_[vo[:, 0], 0 * vo[:, 0], vo[:, 1]], .005, st.n(7, 4), cm_, closed=True).tint(chrome).mv(0, ve - .010, .838)); o += [rod(st, (-.066, ve - .012, .838 + dz), (.066, ve - .012, .838 + dz), .003, cm_, 6).tint(chrome) for dz in (-.008, .006)] if st.lod < 2 else []; o.append(soft(st, .148, .02, .038, .008, .018, 'rubber').mv(0, ve - .002, .838))
    for s in (-1, 1): L = headlamp(st, .074, .205, chrome, cm_, dead=H and s < 0); o.append((L.rot('x', -16).rot('z', s * 9) if H and s < 0 else L).mv(s * .472, -1.232, .945 - (.02 if H and s < 0 else 0))); o.append(rod(st, (s * .43, -1.09, .93), (s * .49, -1.11, .945), .022, cm_).tint(chrome))
    pl = B(.37, .010, .172, .004, 'steel').tint(chrome) + join([wire(np.c_[(v := rr(.372, .174, .02, 4))[:, 0], 0 * v[:, 0] - .006, v[:, 1]], .008, st.n(7, 4), cm_, closed=True).tint(chrome)]) + mark(st, 'P:plate_t', w=.335).mv(0, -.0065, 0); yp = float(cowl(A3([0.]), A3([1.118]))[0, 1]) - .040; o.append(pl.rot('x', -14).rot('y', 0 if not H else 9).mv(.0, yp, 1.118))
    # ---- mudguard like a bell
    cr = spl([-1.56, -1.50, -1.42, -1.30, -1.18, -1.06], [.690, .735, .790, .822, .815, .775]); mg = lambda x, y: np.stack([x, y - .02 * (np.abs(x) / .22) ** 2, cr(y) - .150 * (np.abs(x) / .22) ** 2.3 + .012 * sstep(.185, .222, np.abs(x))], -1); a = np.linspace(0, pi, 25); mo = [(.222, -1.075)] + [] ; mo = [(-.222, -1.075), (-.222, -1.28)] + [(-.222 * cos(t), -1.28 - .27 * sin(t)) for t in a[1:-1]] + [(.222, -1.28), (.222, -1.075)]
    o.append(panel(st, mg, mo, h=.034, d=.010, b=.003, back='stpaint', bc=.6).tint(blue)); o.append(chips(st, mg, [(-.195, -1.30), (-.135, -1.47), (0, -1.530), (.135, -1.47), (.195, -1.30)], 150, (.0015, .012), .010, 21, cs=RUST, clip=mo)); ed = mo[1:-1]; o.append(wire(trace(mg, [mo[0]] + ed + [mo[-1]], -.004), .006, st.n(6, 4), cm_).tint(chrome)); o.append(pin(st, mg, [(x * .87, (y + 1.28) * .87 - 1.28 if y < -1.28 else y) for x, y in [mo[0]] + ed + [mo[-1]]], .007, yel)); o += [pin(st, mg, catmull([(s * .040, -1.10), (s * .055, -1.25), (s * .115, -1.40)], 4), .006, yel) for s in (-1, 1)]
    e_ = trace(mg, [p for p in ed if p[1] < -1.33], -.010); w_ = .046 + .016 * sin(np.arange(len(e_)) * 2.1) * H; o.append(slab(np.stack([e_, e_ + np.c_[0 * w_, .030 + 0 * w_, -w_]], 1), .003, 'rubber'))
    # ---- fork and front wheel
    ax_ = A3([0, yf_, Rf]); top = A3([0, -1.175, .80]); fk = []
    for s in (-1, 1): p0, p1 = top + [s * .092, 0, 0], ax_ + [s * .092, 0, 0]; d = p1 - p0; k = lambda f: p0 + d * f; fk += [rod(st, k(0), k(.48), .021, 'stpaint', 12).tint(red), rod(st, k(.62), k(1.03), .024, 'stpaint', 12).tint(yel), rod(st, k(.40), k(.66), .017, 'steel', 10), B(.05, .055, .05, .012, 'metal').tint(tb).mv(*p1)]; zz = np.linspace(0, 1, 33 if not st.lod else 5); fk.append(wire(p0 + d * (.42 + .22 * zz)[:, None], .025 + .005 * cos(zz * 2 * pi * 8) * (st.lod == 0), st.n(12, 5), 'rubber'))
    fk += [rod(st, ax_ - [.115, 0, 0], ax_ + [.115, 0, 0], .011, 'steel', 9), B(.24, .07, .045, .01).tint(red).mv(*(top + [0, .0, -.03])), rod(st, top - [0, 0, .03], (0, -.93, 1.13), .020, 'metal', 10).tint(blk)]
    ww = tyre2(st, Rf, .112, .135); wh = steelwheel(st, .135, .112, yel, 8, cap=(.9, .9, .9), nuts=5, m='stpaint'); ww = ww + wh + wh.sc(-1, 1, 1); fk.append((ww if not H else squash(ww, Rf, .055).mv(0, 0, -.055)).mv(*ax_)); fk = join(fk); wl = []; wl.append(fk if not H else fk.mv(0, -yf_, 0).rot('z', 17).mv(0, yf_, 0))
    # ---- roof: arch with a short skirt, falling to the front
    WR = .705; a = np.linspace(0, pi / 2, 30); bx_, bz_ = WR * sin(a) ** .90, cos(a) ** 1.05; ln = np.r_[0, np.cumsum(np.hypot(np.diff(bx_), .20 * np.diff(bz_)))]; LS = float(ln[-1]); LE = LS + .045; crest = spl([-1.10, -.97, -.60, -.07, .70, 1.30, 1.50], [1.590, 1.632, 1.722, 1.812, 1.868, 1.862, 1.835]); edge = spl([-1.10, -.97, -.60, -.07, .70, 1.50], [1.492, 1.532, 1.562, 1.588, 1.606, 1.612]); bows = (-.92, -.07, .70, 1.46)
    def roof(s, y):
        k = np.abs(s); x, h = np.interp(k, ln, bx_), np.interp(k, ln, bz_); f = np.zeros(np.shape(y))
        for a_, b_ in zip(bows[:-1], bows[1:]): f = f + np.where((y >= a_) & (y < b_), sin(np.clip((y - a_) / (b_ - a_), 0, 1) * pi), 0)
        return np.stack([x * np.where(np.asarray(s) < 0, -1, 1) * (1 - .010 * f) * (.945 + .055 * sstep(-1.05, -.4, y)), y, edge(y) + (crest(y) - edge(y)) * h - np.maximum(k - LS, 0) - f * ((.013 if not H else .040) * (.35 + .65 * h)) + .010 * f * (1 - h) + (0 if st.lod else .0050 * sum(np.exp(-(np.abs(y - b_) / .10) ** 1.4) * sin(np.asarray(s) * 43 + 9 * b_ + 7 * (y - b_)) * sstep(.004, .05, np.abs(y - b_)) for b_ in bows[1:]) * (.4 + .6 * h))], -1)
    fr = lambda s: -1.085 + .13 * (np.abs(s) / LE) ** 2.6; ss = np.linspace(-1, 1, 33); ol = [(float(s * LE), float(fr(s * LE))) for s in ss] + [(LE, 1.49), (-LE, 1.49)]; tear = []
    if H and st.lod < 2: a = np.linspace(0, 2 * pi, 23)[:-1]; tear = [np.c_[-.30 + .16 * (1 + .35 * g.normal(size=22).clip(-1, 1)) * cos(a), .30 + .22 * (1 + .35 * g.normal(size=22).clip(-1, 1)) * sin(a)]]
    lining = lin('#6d2a26' if not H else '#3a2a24') / vin; o.append(panel(st, roof, A3(ol), tear, h=.040, us=(-LS, LS), d=.008, b=.004, m='plastic', back='cloth', bc=lining).tint(vin))
    for y in bows[1:]: o.append(wire(trace(roof, [(s, y) for s in np.linspace(-LE + .002, LE - .002, 41 >> st.lod)], .0015), .0055, st.n(6, 3), 'plastic').tint(vin * .8))
    for s in (-1, 1): o.append(wire(trace(roof, [(s * (LE - .004), y) for y in np.linspace(-.955, 1.485, 31 >> st.lod)], -.002), .008, st.n(6, 4), 'plastic').tint(vin * .7))
    o.append(wire(trace(roof, [(float(s * LE), float(fr(s * LE)) + .006) for s in ss[::(1, 2, 4)[st.lod]]], -.004), .012, st.n(7, 4), 'plastic').tint(vin * .7)); rv = turn(st, [(.006, 0), (.005, .003), (.0008, .0045)], 8, 'steel', 0); o += [rv.T(M4(frame(surfn(roof, A3([[s, fr(s) + .035]]))[0]), trace(roof, [(s, fr(s) + .035)], .0005)[0])) for s in np.linspace(-.66, .66, 15)] + [rv.T(M4(frame(surfn(roof, A3([[k * (LE - .020), y]]))[0]), trace(roof, [(k * (LE - .020), y)], .0005)[0])) for k in (-1, 1) for y in np.arange(-.80, 1.46, .125)] + [mark_on(st, lambda a_, b_: roof(b_, a_), 'A:roofno', 1.13, -LS * .60, w=.36, c=lin('#c9c4b4'), dirn=-1, side=-1), mark_on(st, lambda a_, b_: roof(-b_, a_), 'A:roofno', 1.13, -LS * .60, w=.36, c=lin('#c9c4b4'))] if not st.lod else []
    xs = np.linspace(-WR, WR, 25); yb_ = 1.488; arch = [(float(x), float(roof(A3([np.interp(abs(x), bx_, ln)]), A3([yb_]))[0, 2]) - .004) for x in xs[::-1]]; o.append(panel(st, lambda x, z: np.stack([x, yb_ + .012 * np.clip((1.85 - z) / .25, 0, 1) + 0 * x, z], -1), A3([(-WR + .004, 1.565), (WR - .004, 1.565)] + arch), h=.10, d=.006, m='plastic', side=-1, back='cloth', bc=lining).tint(vin * .95))
    # TAXI box
    zt = float(roof(A3([0.]), A3([-.93]))[0, 2]); bs = [(rr(w, d, r_, 4), z) for w, d, r_, z in ((.400, .150, .035, 0), (.412, .162, .04, .008), (.412, .162, .04, .020), (.385, .135, .04, .030), (.335, .098, .035, .108), (.310, .070, .03, .124))]; bp = np.stack([np.c_[r_, np.full(len(r_), z)] for r_, z in bs]); bm = 'plastic' if not H else 'glow'; box_ = orient(grid(bp, bm, wv=True)) + agree(ngon(bp[-1], bm), (0, 0, 1.)) + agree(ngon(bp[0], bm), (0, 0, -1.)); box_ = box_.tint(lin('#f1dfa4', 1.1)); lean = -math.degrees(math.atan(.0185 / .078)); box_ = box_ + join([mark(st, 'A:TAXI', h=.066, w=.24, c=lin('#c5221b') if not H else (.10, .02, .02)).rot('x', lean).mv(0, -.0605, .069).rot('z', r) for r in (0, 180)])
    legs = join([P1([(s * .13, -.05, .012), (s * .13, -.05, -.045), (s * .13, .05, -.018), (s * .13, .05, .012)], .005, .02, n=7) for s in (-1, 1)]); wl.append((box_ + legs).rot('x', 4).rot('y', 0 if not H else 5).mv(0, -.925, zt + .040))
    # frame under the roof, posts, grab loops
    xt = .625; q.append(P1([(xt, -.82, 1.535), (xt, -.07, 1.590), (xt, .70, 1.612), (xt, 1.43, 1.618)], .015, .2)); xp = .592; q += [P1([(xp, -.07, .34), (xp, -.07, 1.40), (xt, -.07, 1.60)], .017, .08), P1([(xp, 1.405, .52), (xp, 1.405, 1.42), (xt, 1.41, 1.62)], .017, .08), P1([(.44, -.72, 1.50), (xt, -.80, 1.535)], .013)]
    for y in bows[1:]: Pw = trace(roof, [(s, y) for s in np.linspace(-LS * .93, LS * .93, 21 >> st.lod)], -.020); o.append(wire(Pw, .011, st.n(8, 4), cm_).tint(tb))
    q.append(P1([(xt - .02, .30, 1.60), (xt - .02, .33, 1.515), (xt - .02, .78, 1.525), (xt - .02, .82, 1.605)], .0095, .05))
    # ---- floor, driver
    o += [B(.92, .90, .020, .003, 'steel').tint((.36, .36, .36)).mv(0, -.50, .335), B(1.06, .58, .020, .003, 'steel').tint((.40, .40, .40)).mv(0, .21, .452)]; o += [B(.05, 2.35, .06, .005, 'metal').tint(red * .7).mv(s * .30, .28, .29) for s in (-1, 1)] + [B(1.02, .05, .05, .005, 'metal').tint(red * .7).mv(0, y, .30) for y in (-.88, -.07, .47, 1.35)]
    ebx = [B(.46, .60, .22, .02, 'metal').tint(tb * .38).mv(0, -.38, .455), B(.40, .50, .02, .004, 'metal').tint(red).mv(0, -.38, .572)] + ([B(.012, .40, .02, .003, 'metal').tint(blk).mv(s * .234, -.38, z) for s in (-1, 1) for z in (.42, .46, .50)] if not st.lod else []); o.append(join(ebx))
    o += [soft(st, .42, .46, .10, .035, .06, 'plastic').tint(blk).mv(0, -.40, .632), soft(st, .40, .095, .60, .04, .05, 'plastic').tint(blk).rot('x', -9).mv(0, -.150, .955), soft(st, .30, .02, .44, .008, .03, 'plastic').tint(blk * 1.5).rot('x', -9).mv(0, -.200, .955)]
    o.append(join([B(.20, .30, .018, .003, 'teak').tint((.55, .45, .4)).mv(0, 0, 0), B(.165, .24, .175, .008, 'plastic').tint(lin('#d9dcdc') if not H else lin('#6d6a60')).mv(0, 0, .097), B(.168, .243, .026, .006, 'plastic').tint(lin('#23539b') if not H else lin('#39434c')).mv(0, 0, .197)] + [turn(st, [(.012, 0), (.011, .02), (.002, .022)], 9, 'steel').mv(0, y, .21) for y in (-.08, .08)] + [pipe(st, [(0, .08, .23), (0, .12, .27), (-.12, .15, .20), (-.16, .16, .10)], .006, .04, 'rubber', 6).tint((6, .6, .5)), pipe(st, [(0, -.08, .23), (-.04, -.12, .26), (-.14, -.10, .16)], .006, .04, 'rubber', 6)]).mv(.375, -.30, .355))
    hb = P1([(-.34, .10, .00), (-.20, .02, .035), (0, .0, .0), (.20, .02, .035), (.34, .10, .00)], .0125, .06) + join([grip(st).rot('z', 90).rot('y', 90 * s).rot('z', -s * 26).mv(s * .315, .087, .004) for s in (-1, 1)]) + soft(st, .13, .07, .06, .02, .02, 'plastic').tint(blk).mv(0, .0, .01) + join([P1([(s * .30, .07, .01), (s * .26, -.03, .02), (s * .40, .03, .02)], .0045, .02, n=6) for s in (-1, 1)]); o.append((hb if not H else hb.rot('z', 17)).mv(0, -.90, 1.145))
    o += [rod(st, (-.20, -.60, .34), (-.235, -.55, .88), .008, 'steel', 8), ball(st, .024, 'plastic', 10).mv(-.235, -.55, .89).tint(yel), soft(st, .30, .10, .15, .02, .03, 'plastic').tint(blk).rot('x', 18).mv(.0, -1.005, 1.085), mark(st, 'P:cluster', w=.24).rot('z', 180).rot('x', 18).mv(0, -.952, 1.095)] + [B(.05, .09, .012, .003, 'rubber').rot('x', 30).mv(x, -.86, .385) for x in (.14, .24)]
    mir = P1([(0, 0, 0), (.05, -.03, .03), (.10, -.035, .035)], .007, .02, n=7) + soft(st, .125, .045, .165, .016, .028, 'plastic').tint(yel).mv(.165, -.045, .035) + pillow(rr(.108, .148, .02, 3), .002, 'glass', 1).rot('z', 180).mv(.165, -.0215, .035); q.append(mir.mv(float(cowl(A3([Sb]), A3([1.40]))[0, 0]), float(cowl(A3([Sb]), A3([1.40]))[0, 1]) + .002, 1.40))
    # ---- the driver's things: garland, water, cushion
    if st.lod < 2:
        t = np.linspace(0, 2 * pi, 27 >> st.lod)[:-1]; o += [ball(st, .0125 if i % 4 else .017, 'cloth', 8).tint(lin(('#e08a14', '#d9a51c', '#e9e2cc')[i % 3] if not H else '#5a4a34')).mv(.060 * math.sin(a), -.885 - .010 * math.sin(3 * a), 1.375 + .085 * math.cos(a)) for i, a in enumerate(t)] + [wire([(0, -.90, 1.52), (0, -.888, 1.46)], .0015, 4, 'cloth'), ball(st, .016, 'cloth', 8, 1.6).tint(lin('#a8201c' if not H else '#4a2a24')).mv(0, -.885, 1.262)]
        bt = lathe([(.002, 0), (.030, .002), (.034, .010), (.032, .07), (.034, .08), (.034, .150), (.030, .168), (.013, .195), (.013, .205)], max(9, st.n(16)), 'crystal', 0, False) + lathe([(.0338, .078), (.0352, .080), (.0352, .135), (.0338, .137)], max(9, st.n(16)), 'plastic', 0, False).tint(lin('#2d6fae')) + lathe([(.0155, .200), (.0155, .222), (.002, .223)], max(9, st.n(12)), 'plastic', 0, False).tint(lin('#e8e8e4')); o.append(bt.mv(-.335, -.30, .355) if not H else bt.rot('y', 90).mv(-.40, -.45, .385))
    o.append(soft(st, .36, .38, .055, .022, .05, 'cloth').tint(lambda v: lin('#7d2430' if not H else '#43302c') * (1 - .45 * ((np.abs(np.sin(v[:, :1] * 48)) > .82) | (np.abs(np.sin(v[:, 1:2] * 48)) > .82)))).rot('z', 5).mv(.01, -.405, .700))
    # ---- wall behind the driver with its rail
    wa = lambda x, z: np.stack([x, -.075 + 0 * x, z], -1); o.append(panel(st, wa, poly([(-.575, .345), (.575, .345), (.575, .775), (-.575, .775)], .02, 3), h=.10, d=.022, back='stpaint').tint(blue)); q.append(pin(st, wa, poly([(.27, .42), (.545, .42), (.545, .745), (.27, .745)], .03, 3), .007, yel, closed=True)); q.append(rod(st, (0, -.064, .779), (.585, -.064, .779), .010, cm_, 8).tint(chrome))
    sr_ = lambda y, z: np.stack([.592 + 0 * y, y, z], -1); q.append(panel(st, sr_, poly([(-.066, .345), (.085, .345), (.085, .775), (-.066, .775)], .02, 3), h=.10, d=.02, back='stpaint').tint(blue)); q.append(pin(st, sr_, poly([(-.045, .385), (.064, .385), (.064, .745), (-.045, .745)], .02, 3), .006, yel, closed=True))
    q.append(scrollrail(st, .30, .23, .0055, cm_, 1, False).tint(chrome).mv(.268, -.066, .785)); q.append(scrollrail(st, .15, .23, .0055, cm_, 1, False).tint(chrome).rot('z', 90).mv(.590, -.062, .785))
    # entry sill: polished sheet that rolls under
    sk = lambda y, v: np.stack([.592 - .16 * np.clip(v / .24, 0, 1) ** 2.2, y, .455 - v], -1); q.append(panel(st, sk, poly([(.085, 0), (.085, .245), (.36, .245, .12), (.505, .02), (.505, 0)], .02, 3), h=.05, d=.010, m='stchrome', side=-1, back='metal').tint((.62, .63, .64))); q.append(rod(st, (.592, .085, .458), (.592, .50, .458), .011, cm_, 8).tint(chrome))
    # ---- rear body
    Ra = .338; zc = Rr_ + .010; rb = lambda y, z: np.stack([.592 + .010 * (1 - ((z - .64) / .2) ** 2) - .03 * sstep(1.38, 1.47, y), y, z], -1); a0 = math.degrees(math.asin((.462 - zc) / Ra)); ol = poly([(1.455, .462, .015), (1.455, .815, .03), (.655, .815, .05), (.485, .500, .03), (.480, .462, 0)] + [(x, z, 0) for x, z, _ in arc((yr, zc), Ra, 180 - a0, a0, 18)], .02); q.append(panel(st, rb, ol, h=.05, d=.020, side=1, back='stpaint').tint(blue))
    q.append(pin(st, rb, poly([(1.425, .690, .02), (1.425, .785, .02), (.680, .785, .03), (.640, .715, .02)] + [(x, z, 0) for x, z, _ in arc((yr, zc), Ra + .055, 128, 47, 12)] + [(1.13, .655, 0), (1.425, .655, .02)][1:], .02), .007, yel, closed=True)); q.append(wire(trace(rb, rd([(1.45, .818, 0), (.665, .818, 0), (.488, .500, 0)], .06, 4), -.002), .010, st.n(7, 4), cm_).tint(chrome))
    a = np.linspace(math.radians(8), math.radians(176), 25 >> st.lod); xs = [(.50, .0), (.60, .004), (.645, .004), (.672, -.004), (.682, -.018), (.680, -.034)]; P = np.stack([np.stack([np.full(len(a), x), yr + (Ra + d) * cos(a) - .03 * (a > 2.2) * (a - 2.2), zc + (Ra + d) * sin(a)], 1) for x, d in xs]); q.append(slab(P, .004, 'stchrome').tint((.86, .87, .88))); cp = ngon(np.c_[np.full(len(a), .50), P[0][:, 1:]], 'metal'); q.append(agree(cp, (1., 0, 0)).tint(blk))
    bk = lambda x, z: np.stack([x, 1.462 - .02 * (np.abs(x) / .57) ** 6, z], -1); o.append(panel(st, bk, poly([(-.572, .462), (.572, .462), (.572, .815), (-.572, .815)], .03, 3), h=.09, d=.02, side=-1, back='stpaint').tint(blue)); o.append(pin(st, bk, poly([(-.535, .655), (.535, .655), (.535, .785), (-.535, .785)], .02, 3), .007, yel, side=-1, closed=True))
    # ---- bench: quilted seat and back, padded bar
    pads = lambda w, d, h, n, r: join([soft(st, w / n - .003, d, h, r, r * 1.3, 'plastic').mv((i + .5 - n / 2) * w / n, 0, 0) for i in range(n)]).tint(blk); bpad = 5 if st.lod < 2 else 1
    o += [B(1.10, .06, .22, .004).tint(red * .9).mv(0, .66, .56), pads(1.12, .56, .13, bpad, .045).mv(0, .885, .745) if not H else pads(1.12, .56, .13, bpad, .045).rot('x', -5).mv(0, .885, .725), pads(1.13, .12, .56, bpad, .045).rot('x', -12).mv(0, 1.245, 1.055), soft(st, 1.10, .07, .52, .03, .05, 'plastic').tint(blk).rot('x', -9).mv(0, 1.335, 1.050), wire(np.c_[np.linspace(-.575, .575, 9), np.full(9, 1.395), np.full(9, 1.425)], .048, st.n(14, 5), 'plastic').tint(blk)] + [ringt(st, .050, .006, 'plastic', 16, 5, ax='x').rot('z', 0).mv(x, 1.395, 1.425).tint(blk * .6) for x in (-.36, 0, .36)]
    ar = scrollrail(st, .72, .17, .0065, cm_, 3).tint(chrome); q.append((ar.rot('z', 90)).mv(.600, .665, .838)); q += [rod(st, (.600, y, .81), (.600, y, .845), .008, cm_, 7).tint(chrome) for y in (.80, 1.30)]
    # ---- tubes along the foot board and in front
    sx = .565; q.append(P1([(sx - .10, .10, .275), (sx, .04, .265), (sx, -1.02, .265), (sx - .06, -1.185, .265), (.19, -1.225, .265)], .027, .13, n=14)); q.append(P1([(.21, -1.205, .345), (.47, -1.175, .345), (sx - .005, -1.06, .335), (sx - .005, -.99, .285)], .017, .07, n=11)); q += [B(.03, .10, .05, .005, 'metal').tint(blk).mv(.50, y, .305) for y in (-.75, -.25)] + [B(.03, .20, .03, .004, 'metal').tint(blk).mv(.28, -1.12, .285), B(.028, .02, .10, .004, 'metal').tint(blk).mv(.26, -1.213, .305)]
    # rear bumper, lamps, flaps
    bp_ = rd([(0, 1.590, .525), (.60, 1.590, .525), (.690, 1.50, .525), (.690, 1.215, .525)], .10, 6); q.append(sweep(bp_, rr(.016, .072, .007, 3), cm_, up=(0, 0, 1)).tint(chrome)); q.append(B(.05, .14, .03, .004, 'metal').tint(blk).mv(.35, 1.525, .52)); q.append((lathe([(.046, 0), (.046, .020), (.041, .026)], max(9, st.n(18)), cm_, 0, False).tint(chrome) + ball(st, .040, 'lens', 14, .6).tint((.62, .02, .015) if not H else (.16, .02, .015)).mv(0, 0, .020)).rot('x', -90).mv(.49, 1.462, .722)); q.append((lathe([(.030, 0), (.030, .016), (.026, .020)], max(9, st.n(14)), cm_, 0, False).tint(chrome) + ball(st, .026, 'lens', 12, .6).tint((.85, .20, .012) if not H else (.2, .07, .01)).mv(0, 0, .015)).rot('x', -90).mv(.385, 1.462, .722))
    o.append((B(.30, .006, .135, .002, 'steel').tint(chrome) + mark(st, 'P:plate_t', w=.285).rot('z', 180).mv(0, .0042, 0)).mv(0, 1.472, .565)); q.append(B(.17, .008, .26, .002, 'rubber').rot('x', 6).mv(.60, yr + Ra + .055, .275)); o.append(P1([(-.10, 1.50, .43), (-.10, 1.60, .42), (.10, 1.60, .42), (.10, 1.50, .43)], .013, .05, red))
    # ---- rear axle, springs, wheels, exhaust
    o += [rod(st, (-.55, yr, Rr_), (.55, yr, Rr_), .032, 'metal', 10).tint(red * .6), ball(st, .105, 'metal', 14).tint(red * .6).mv(0, yr, Rr_), rod(st, (0, yr - .08, Rr_ + .01), (0, -.10, .33), .022, 'steel', 8)]; q += [B(.05, .74 - .16 * i, .010, .002, 'steel').tint(blk).mv(.40, yr, .335 - .012 * i) for i in range(3 if not st.lod else 1)]; o.append(cyl(.055, .055, .36, max(9, st.n(14)), .01, 'metal').rot('x', 90).tint(tb * .6).mv(-.22, .62, .215)); o.append(pipe(st, [(-.22, .30, .22), (-.22, -.1, .24), (-.12, -.25, .36)], .016, .06, 'metal', 8).tint(tb * .6)); o.append(pipe(st, [(-.22, .62, .215), (-.22, 1.35, .24), (-.25, 1.63, .25)], .017, .1, cm_, 8).tint(tb * .7))
    for s in (-1, 1): f = (.05, .012)[s > 0]; rw = tyre2(st, Rr_, .150, .150) + steelwheel(st, .150, .150, red, 10, cap=(.42, .42, .42), nuts=6, m='stpaint'); rw = squash(rw, Rr_, f).mv(0, 0, -f) if H else rw; wl.append((rw if s > 0 else rw.sc(-1, 1, 1)).mv(s * .605, yr, Rr_))
    p = join(o) + both(join([a for a in q if a is not None])); p = aged(st, p, '#8a9096', .20, .75, '#837a70', ((yr, Rr_),), .28, .52); p = aged(st, p, '#8b867c', .58, 1.45, m='plastic', seed=3) + join(wl); p = dull(st, p, .66 if not H else .85)
    if H: p = p + ivy(st, [(-.75, 1.3, 0), (-.66, 1.2, .5), (-.60, .95, .9), (-.62, .6, 1.3), (-.60, .3, 1.62), (-.2, .1, 1.80)], 13, .007, 44, .075) + tuft(st, .72, 60, .28, 14).sc(1, 1.9, 1)
    return fin(st, lacquered(st, p), 12, .012, (.4, 1.6), 1., W=[(s * .605, yr, Rr_, .12) for s in (-1, 1)] + [(0, yf_, Rf, .13)])
# ------------------------------------------------------------------ cycle parts (samlor, bicycle)
def cycfender(st, R, w, a0, a1, m='stchrome', c=(1, 1, 1), drop=.016, n=26):
    """mudguard strip round the axis x: degrees in the y-z plane, 90 = top, 180 = front"""
    a = np.radians(np.linspace(a0, a1, max(5, n >> st.lod))); k = np.linspace(-1, 1, (7, 5, 3)[st.lod]); P = np.stack([np.stack([np.full(len(a), x * w / 2), (R - drop * abs(x) ** 2.2) * cos(a), (R - drop * abs(x) ** 2.2) * sin(a)], 1) for x in k]); return slab(P, .0018, m).tint(c)
def saddle(st, w=.20, L=.27, c=(.03, .03, .032), coil=True):
    """leather saddle, nose to -y, its rails at z = 0"""
    o = [hull(st, [(-L * .52, .050, .010, .012, 2.2), (-L * .50, .052, .022, .020, 2.4), (-L * .15, .052, .034, .026, 2.6), (L * .15, .056, .062, .030, 2.8), (L * .36, .062, w * .47, .032, 2.8), (L * .46, .062, w * .44, .028, 2.6), (L * .48, .060, w * .30, .014, 2.2)], 18, 'plastic').tint(c)]
    o += [pipe(st, [(s * .010, -L * .42, .034), (s * .020, -.02, .004), (s * .050, L * .34, .010), (s * .060, L * .38, .036)], .0035, .03, 'stchrome', 6) for s in (-1, 1)]
    if coil and not st.lod: t = np.linspace(0, 1, 40); o += [wire(np.c_[s * .058 + .014 * cos(t * 10 * pi), L * .34 + .014 * sin(t * 10 * pi), .002 + t * .038], .0025, 4, 'stchrome') for s in (-1, 1)]
    return join(o)
def oldsaddle(st, c):
    """sprung leather saddle with deep flaps, nose to -y, clamp at z = 0"""
    f = [(-.158, .079, .012, .008, 2.2), (-.150, .076, .020, .017, 2.4), (-.10, .069, .027, .024, 2.6), (-.02, .061, .034, .028, 2.8), (.04, .061, .053, .027, 2.8), (.085, .066, .087, .025, 3), (.120, .072, .102, .022, 3), (.142, .074, .093, .017, 2.8), (.150, .074, .066, .009, 2.4)]
    p = hull(st, f, 24, 'cloth'); v = p.v; n = vnoise(v, 26, 5, 4); wear = np.clip(np.exp(-((np.abs(v[:, 0]) - .055) / .030) ** 2 - ((v[:, 1] - .095) / .045) ** 2) + .8 * np.exp(-(v[:, 0] / .016) ** 2 - ((v[:, 1] + .115) / .05) ** 2) + .35 * n, 0, 1)[:, None] * (v[:, 2:] > .068); crk = np.clip(vnoise(v * [1, 3, 1], 70, 8, 2) - .1, 0, 1)[:, None]; p = p.cp(c=(c + (lin('#7a5a40') - c) * wear * .55) * (1 - .45 * crk))          # matt, lighter where the rider sits, fine cracks
    p += join([turn(st, [(.0055, 0), (.005, .002), (.0005, .0028)], 8, 'stchrome').rot('x', -90).mv(x, .147, .078) for x in (-.06, -.02, .02, .06)] + [bolt(st, .006, .003).mv(0, -.140, .090)]) if not st.lod else Part()
    p += join([pipe(st, [(s * .008, -.135, .062), (s * .014, -.10, .018), (s * .016, .02, .002), (s * .030, .075, .004), (s * .064, .112, .000)], .0040, .03, 'stchrome', 6) for s in (-1, 1)]) + rod(st, (-.030, 0, 0), (.030, 0, 0), .011, 'steel', 10) + bx(st, .040, .034, .030, .005, 'steel')
    t = np.linspace(0, 1, 46 if not st.lod else 2); return p + join([wire(np.c_[s * .064 + .0165 * cos(t * 10 * pi), .112 + .0165 * sin(t * 10 * pi), .000 + t * .046], .0030, 5, 'stchrome') if not st.lod else rod(st, (s * .064, .112, 0), (s * .064, .112, .046), .016, 'stchrome', 6) for s in (-1, 1)])
def chainring(st, r=.092, n=44, holes=5, m='stchrome'):
    """front sprocket in the y-z plane, x = 0 is its middle"""
    if st.lod: return lathe([(r, -.002), (r, .002), (r * .2, .002), (r * .2, -.002), (r, -.002)], max(9, st.n(24)), m, 0, False).rot('y', 90)
    q = lathe([(r * .80, -.0018), (r, -.0018), (r, .0018), (r * .80, .0018), (r * .80, -.0018)], n * 4, m, 0, False); v = q.v.copy(); rr_ = np.hypot(v[:, 0], v[:, 1]); k = np.rint(np.arctan2(v[:, 1], v[:, 0]) / (2 * pi / (n * 4))).astype(int) % 4; f_ = np.where(rr_ > r * .95, (r + .0034 * np.array([1, .5, -1, .5])[k]) / np.maximum(rr_, 1e-6), 1.); v[:, 0] *= f_; v[:, 1] *= f_; o = [q.cp(v=v)]
    o += [prism(A3([(-r * .07, r * .20), (r * .07, r * .20), (r * .055, r * .55), (r * .13, r * .84), (-r * .13, r * .84), (-r * .055, r * .55)])[::-1], .0032, .0006, m).rot('x', 90).rot('z', a) for a in np.arange(holes) * 360 / holes]
    o += [lathe([(0, -.004), (r * .28, -.004), (r * .30, -.002), (r * .30, .002), (r * .28, .004), (0, .004)], max(12, st.n(24)), m, 0, False)]; return join(o).rot('y', 90)
def pedals(st, a=25, L=.165, x=.085, m='stchrome', seed=0):
    """both cranks with pedals round the bottom bracket at the origin"""
    o = [rod(st, (-x, 0, 0), (x, 0, 0), .014, m, 10)]
    for s in (-1, 1): t = math.radians(a) + (pi if s < 0 else 0); e = A3([s * x, -L * cos(t), L * sin(t)]); o += [beam_(st, (s * x, 0, 0), e, .011, .020, m), rod(st, e, e + [s * .10, 0, 0], .006, 'steel', 6)] + [bx(st, .075, .022, .018, .004, 'rubber').mv(*(e + [s * .058, dy, 0])) for dy in (-.024, .024)] + [bx(st, .008, .066, .012, .002, 'steel').mv(*(e + [s * dx, 0, 0])) for dx in (.022, .095)]
    return join(o)
def beam_(st, a, b, w, h, m='metal', bv=.003): return beam(a, b, w, h, 0 if st.lod == 2 else bv, m)
def chain(st, c0, r0, c1, r1, x, r=.0042, m='metal', c=(.12, .11, .10)):
    """closed chain round two sprockets in the plane x: centres (y, z) and radii"""
    c0, c1 = A3(c0, float), A3(c1, float); d = c1 - c0; L = np.linalg.norm(d); th = math.atan2(d[1], d[0]); b = math.acos((r0 - r1) / L); k = max(3, 9 >> st.lod); A = [c0 + r0 * A3([cos(t), sin(t)]) for t in th + np.linspace(b, 2 * pi - b, k)] + [c1 + r1 * A3([cos(t), sin(t)]) for t in th + np.linspace(-b, b, max(3, k // 2 + 1))]; A = A3(A); P = np.c_[np.full(len(A), x), A]
    if st.lod: return wire(P, r, 4, m, closed=True).tint(c)
    Q = np.r_[P, P[:1]]; l = np.r_[0, np.cumsum(np.linalg.norm(np.diff(Q, axis=0), axis=1))]; n = int(l[-1] / .0135); t = (np.arange(n) + .5) / n * l[-1]; C_ = np.stack([np.interp(t, l, Q[:, j]) for j in range(3)], 1); D = nz(np.roll(C_, -1, 0) - np.roll(C_, 1, 0)); R = np.stack([np.stack([np.full(n, 1.), 0 * t, 0 * t], 1), D, np.cross(np.tile([1., 0, 0], (n, 1)), D)], -1); return arr(box(.007, .0125, .0085, .0012, m), R, C_, np.c_[np.where(np.arange(n) % 2, 1., .55), np.ones(n), np.where(np.arange(n) % 2, 1., .85)]).tint(c)
def bell(st, r=.026): return turn(st, [(r * .5, 0), (r, .002), (r * 1.02, .006), (r * .92, r * .55), (r * .5, r * .9), (.002, r)], 16, 'stchrome', 0, True)
# ------------------------------------------------------------------ samlor
@asset('Samlor', 'Vehicles', 'สามล้อถีบ')
def samlor(st):
    """What the photographs show (Commons: Chiang Mai Nov 2025 from the side, the Chiang Rai one in the museum, Udon Thani, Phitsanulok; scale from the 0.69 m wheel)
    1 the front half of a heavy roadster: twin top tubes, long raked fork, double curved stays from the axle, 28 inch wheels; wheelbase 1.67 m, 2.5 m long, 1.0 m wide, 1.8 m high
    2 two red tubes run back from the pedals under a low tub to the rear axle, long chain in the middle
    3 the tub is a sheet armchair: flat sides whose upper edge falls from the back to the arm, then drops to a low foot well that curls up in front; red with cream trim, scuffed, bare metal at the lower edge
    4 the hood folds: on each side five ribs fan out like a hand from one pivot plate on the arm up to the roof edge, red on top, chrome below
    5 roof of dark green canvas, bent front to back, scalloped where the ribs carry it, edge hanging 9 cm; two canvas straps down to the back
    6 padded seat of red vinyl with a pale top, cushion behind
    7 chrome mudguards with braces over the outside wheels, thin wire spokes, white walls worn off
    8 sprung black saddle, roadster bar with rubber grips, bottle dynamo lamp, bell; small bullet lamps on the arms
    9 scroll work and red plates between the fork stays, a strut from the arm to the hood
    10 wear: rust freckles on the chrome, faded canvas, grey dust on the foot well"""
    H = st.k == 'H'; g = RG(21); red = paint(st, '#80181e', '#5a2a24'); cream = paint(st, '#cbb98c', '#8a7f62'); can = paint(st, '#4b5136', '#3a4238'); ch = 'stchrome'; q, o = [], []; R, yf, yr = .345, -1.04, .63; tr = .485; T = lambda a, b, r=.0145, m=ch, c=(1, 1, 1), n=10: rod(st, a, b, r, m, n).tint(c)
    # ---- roadster front
    hd0, hd1 = A3([0, -.735, .985]), A3([0, -.795, .745]); bb = A3([0, -.335, .315]); sc = A3([0, -.185, .870])
    tj = A3([0, .05, .10, .17, .28, .5, .72, .83, .90, .95, 1]) if st.lod < 2 else A3([0, 1.]); TJ = lambda a, b, r: wire(A3(a, float) + (A3(b, float) - A3(a, float)) * tj[:, None], r, st.n(11, 5), ch)
    o += [TJ(hd0, hd1, .019), TJ((0, -.752, .925), (0, -.205, .895), .0135), TJ((0, -.768, .868), (0, -.222, .835), .0135), TJ(hd1 + [0, .015, .03], bb, .015), TJ(bb, sc + [0, .012, .05], .015), T(sc, sc + [0, .035, .14], .012), rod(st, bb - [.040, 0, 0], bb + [.040, 0, 0], .024, ch, 12)]
    fr = []; crown = hd1 + [0, -.012, -.035]; ax = A3([0, yf, R])
    for s in (-1, 1): fr += [pipe(st, [crown + [s * .030, 0, .0], crown + [s * .052, -.030, -.05], ax + [s * .055, .13, .16], ax + [s * .055, 0, 0]], .0115, .07, ch, 9), pipe(st, [hd0 + [s * .030, -.02, -.03], ax + [s * .064, .10, .30], ax + [s * .066, -.02, .10], ax + [s * .060, 0, 0]], .0062, .12, ch, 7)]
    fr += [bx(st, .125, .032, .030, .008, ch).mv(*(crown + [0, -.004, 0])), rod(st, ax - [.075, 0, 0], ax + [.075, 0, 0], .008, 'steel', 8), mcwheel(st, R, .040, R - .034, .022, .095, 36, 0).mv(*ax), cycfender(st, R + .020, .062, 28, 128, ch).mv(*ax)] + [T(ax + [s * .055, 0, 0], ax + [s * .030, (R + .012) * math.cos(math.radians(40)), (R + .012) * math.sin(math.radians(40))], .0028, n=5) for s in (-1, 1)]
    if st.lod < 2: sa, sb_ = A3([-.835, .835]), A3([-.925, .675]); sv = np.r_[spiral(sa + [-.030, .012], .007, .030, 200, 1.45, 14 >> st.lod), spiral(sb_ + [-.030, -.006], .030, .007, 20, -1.45, 14 >> st.lod)]; fr += [wire(np.c_[np.full(len(sv), s * .064), sv], .0036, 5, ch, cap=False) for s in (-1, 1)] + [turn(st, [(.036, 0), (.036, .004), (.026, .005), (.022, .003), (.002, .004)], 20, 'stpaint').rot('y', 90 * s).mv(s * .066, ax[1] + .045, ax[2] + .20).tint(red) for s in (-1, 1)]
    hb = A3([0, -.700, 1.055]); fr += [T(hd0, hb, .012), pipe(st, [hb + [.0, 0, 0], hb + [.11, -.055, .005], hb + [.24, .02, .012], hb + [.315, .165, -.012]], .0115, .07, ch, 9), pipe(st, [hb + [.0, 0, 0], hb + [-.11, -.055, .005], hb + [-.24, .02, .012], hb + [-.315, .165, -.012]], .0115, .07, ch, 9)] + [grip(st, .115, .0155).rot('x', -90).rot('z', -s * 26).mv(*(hb + [s * .268, .067, .003])) for s in (-1, 1)] + [pipe(st, [hb + [s * .235, .04, .006], hb + [s * .20, .02, -.028], hb + [s * .285, .155, -.052]], .0045, .025, ch, 6) for s in (-1, 1)] + [T(hb + [s * .20, .02, -.028], hb + [s * .025, -.03, -.10], .0028, n=5) for s in (-1, 1)]
    fr += [headlamp(st, .045, .085, (1, 1, 1), ch, dead=H, n=20).mv(0, hb[1] - .115, hb[2] - .085), T(hd0 + [0, -.01, -.02], (0, hb[1] - .06, hb[2] - .085), .006), bell(st).mv(.085, hb[1] - .045, hb[2] + .012)]
    fr = join(fr); o.append(fr if not H else fr.mv(0, .765, 0).rot('z', 24).mv(0, -.765, 0)); o.append(saddle(st).rot('x', 3 if not H else -12).mv(*(sc + [0, .04, .142]))); o += [chainring(st).mv(.046, bb[1], bb[2]), pedals(st, 22).mv(*bb)]; o += [chain(st, (bb[1], bb[2]), .092, (yr, R), .040, .046)] if not H else [chain(st, (bb[1], bb[2]), .092, (bb[1] + .55, bb[2] - .01), .02, .046)]
    if st.lod < 2: o += [wire(np.c_[0 * v[:, 0], v[:, 0], v[:, 1]], .0035, 5, ch, cap=False) for v in (spiral((-.63, .832), .024, .007, 90, 1.3, 13 >> st.lod), spiral((-.575, .832), .020, .006, 90, -1.3, 13 >> st.lod))] + [turn(st, [(.030, 0), (.030, .004), (.020, .005), (.002, .003)], 18, 'stpaint').rot('y', 90 * s).mv(s * .003, -.675, .826).tint(red) for s in (-1, 1)]
    # ---- red running gear under the tub
    rt = lambda pts, r=.0125: pipe(st, pts, r, .06, 'stpaint', 9).tint(red); q += [rt([bb + [.040, .0, .010], (.075, -.15, .335), (.105, .20, .385), (.105, yr, .390), (.105, .98, .420)]), rt([bb + [.036, .0, -.018], (.08, -.08, .262), (.16, .30, .272), (.20, yr - .02, R)]), rt([(.105, .22, .388), (.30, .22, .400)]), rt([(.105, .98, .42), (.30, .98, .42)])]; o += [rt([(-.30, .22, .40), (.30, .22, .40)]), rt([(-.30, .98, .42), (.30, .98, .42)]), rod(st, (-tr - .035, yr, R), (tr + .035, yr, R), .0135, 'steel', 10), rod(st, (.030, yr, R), (.062, yr, R), .040, 'steel', 14)]; q += [B_ for B_ in [bx(st, .035, .055, .10, .006, 'stpaint').tint(red).mv(.22, yr, R + .035)]] + [pipe(st, [(.27, yr - .20, .42), (.27, yr - .24, .37), (.27, yr, .345), (.27, yr + .24, .37), (.27, yr + .20, .42)], .010, .06, 'steel', 7)]
    # ---- tub: sides, floor, seat
    sx = lambda y, z: .315 + .085 * np.clip((z - .44) / .60, 0, 1.2) ** .8 - .05 * sstep(.12, -.10, y); sd = lambda y, z: np.stack([sx(y, z), y, z], -1); ou = poly([(-.080, .470, .02), (.02, .432, .05), (.92, .432, .10), (1.075, .640, .08), (1.120, 1.075, .03), (1.06, 1.090, .04), (.78, .945, .20), (.43, .850, .08), (.365, .640, .10), (.23, .500, .12), (-.03, .520, .06), (-.090, .555, .01)], .03, 5); q.append(panel(st, sd, ou, h=.06, d=.014, b=.004, back='stpaint', bc=1.).tint(lambda v: red * (1 - (k := sstep(.495, .445, v[:, 2:] + .03 * vnoise(v, 9, 7)[:, None]) * .6)) + lin('#8d8a84' if not H else '#5a4a3e') * k))
    q.append(wire(trace(sd, ou[::(1, 2, 3)[st.lod]], -.006), .0085, st.n(7, 4), ch, closed=True)); inn_ = poly([(.02, .462, .02), (.90, .462, .08), (1.040, .655, .07), (1.078, 1.030, .02), (.80, .905, .18), (.455, .812, .06), (.395, .625, .09), (.25, .470, .09)], .03, 4); q.append(pin(st, sd, poly([(.50, .500), (.90, .500), (1.010, .665), (1.045, .985), (.80, .872), (.52, .790), (.455, .620)], .05, 4), .009, cream, closed=True)); q += [turn(st, [(.030, 0), (.030, .003), (.012, .006), (.002, .006)], 16, 'stpaint').rot('y', 90).tint(cream).mv(float(sx(.76, .66)) + .001, .76, .66)]
    fl = lambda x, y: np.stack([x * (1 - .05 * 0), y, .447 + .095 * sstep(.05, -.12, y) ** 1.3], -1); o.append(panel(st, fl, poly([(-.275, -.135, .10), (0, -.165, 0), (.275, -.135, .10), (.318, .05, 0), (.318, .92, 0), (-.318, .92, 0), (-.318, .05, 0)], .05, 5), h=.07, d=.012, back='metal', m='stpaint').tint(lin('#77775f') if not H else lin('#4a4038'))); o.append(chips(st, fl, [(-.25, -.06), (0, -.09), (.25, -.06), (.05, .10), (-.22, .24), (.22, .30)], 230, (.0015, .020), .060, 9, cs=('#5f5e56', '#6d6a5e', '#857f72', '#4f4c45', '#5e4a38'), clip=[(-.27, -.12), (0, -.155), (.27, -.12), (.31, .05), (.31, .40), (-.31, .40), (-.31, .05)])); o.append(wire(trace(fl, [(-.318, .02), (-.29, -.08), (-.20, -.148), (0, -.165), (.20, -.148), (.29, -.08), (.318, .02)], -.004), .0095, st.n(7, 4), ch))
    ba = lambda x, z: np.stack([x, .955 + .165 * sstep(.44, 1.06, z) + .02 * (1 - (x / .40) ** 2), z], -1); bo = poly([(-.325, .445), (.325, .445), (.398, 1.075), (.30, 1.115, .05), (0, 1.130, 0), (-.30, 1.115, .05), (-.398, 1.075)], .02, 4); o.append(panel(st, ba, bo, h=.09, d=.014, side=-1, back='stpaint').tint(red)); o.append(pin(st, ba, poly([(-.27, .52), (.27, .52), (.325, 1.03), (-.325, 1.03)], .05, 4), .009, cream, side=-1, closed=True)); o.append(mark(st, 'A:cm', w=.36, c=cream).rot('z', 180).rot('x', 12).mv(0, 1.083, .80) if st.lod < 2 else Part())
    fro = lambda x, z: np.stack([x, .415 - .03 * (z - .45) / .3 + 0 * x, z], -1); o.append(panel(st, fro, poly([(-.315, .455), (.315, .455), (.345, .715), (-.345, .715)], .008), h=.10, d=.012).tint(lin('#1f5a3c') if not H else lin('#38473a'))); vin = paint(st, '#701c20', '#4d2f28'); pale = paint(st, '#aba088', '#7d7461'); st_ = soft(st, .690, .46, .110, .040, .06, 'plastic'); pale = pale * .84; top_ = lambda x, y: np.stack([x, y, .795 + .026 * sstep(0, .06, np.minimum(.330 - np.abs(x), .215 - np.abs(y - .635))) - .024 * np.exp(-((np.abs(x) - .165) / .11) ** 2 - ((y - .62) / .13) ** 2) + .0025 * vnoise(np.stack([x * 3, y * 3, 0 * x], -1).reshape(-1, 3), 3, 4).reshape(np.shape(x))], -1)
    if not H:
        o.append(panel(st, top_, rr(.660, .430, .055, 4, (0, .635)), h=.034, d=.006, b=.002, m='plastic').tint(pale))
        for i in range(11 if not st.lod else 0): a = g.random() * 2 * pi; c = A3([(-1) ** i * .165 + .05 * g.normal(), .60 + .05 * g.normal()]); k = np.cumsum(np.r_[0, .012 + .018 * g.random(5)]); o.append(pin(st, top_, np.stack([c[0] + k * math.cos(a) * 1.5 + .006 * g.normal(size=6), c[1] + k * math.sin(a) + .006 * g.normal(size=6)], 1), .0022, lin('#3a2d22'), m='plastic', off=.0006))
        o.append(chips(st, top_, [(-.29, .445), (.29, .445)], 40, (.0015, .008), .008, 12, cs=('#8f7a4c', '#4a3a2c', '#5b4a38'), m='plastic'))
    o.append(st_.tint(lambda v: np.where(v[:, 2:] > .012, pale, vin)).sc(1, 1, .84).mv(0, .635, .746) if not H else st_.tint(lambda v: np.where(v[:, 2:] > .012, pale * .6, vin)).rot('y', 4).mv(.02, .60, .745)); o.append(soft(st, .70, .085, .33, .035, .06, 'plastic').tint(vin).rot('x', -14).mv(0, .925, .955))
    if st.lod < 2: o += [turn(st, [(.011, 0), (.009, .004), (.002, .006)], 9, 'plastic').rot('x', 90 - 14).mv(x, .925 - .040, z).tint(vin * .7) for x, z in ((-.17, .97), (0, .97), (.17, .97))]
    OLD = ('#707c69', '#8b927d', '#5f6b5c', '#6b4a34', '#9a9788'); q += [chips(st, sd, [(1.09, 1.06), (.80, .925), (.44, .82), (.36, .62), (.22, .495), (-.05, .50)], 240, (.002, .014), .009, 3, cs=OLD, clip=ou), chips(st, sd, [(-.05, .455), (.40, .452), (.92, .455), (1.04, .62)], 260, (.002, .020), .015, 4, cs=OLD, clip=ou), chips(st, sd, [(.48, .60), (.75, .74), (.98, .80)], 40, (.0015, .008), .07, 8, cs=OLD, clip=ou)]
    o += [chips(st, ba, [(-.36, 1.05), (0, 1.10), (.36, 1.05)], 110, (.002, .012), .010, 5, -1, cs=OLD, clip=bo), chips(st, ba, [(-.31, .47), (.31, .47)], 130, (.002, .016), .016, 6, -1, cs=OLD, clip=bo), chips(st, fro, [(-.29, .47), (.29, .47)], 90, (.002, .012), .012, 7, cs=OLD, clip=[(-.315, .455), (.315, .455), (.345, .715), (-.345, .715)])]
    # ---- hood: five ribs from one pivot, canvas over them
    pv = A3([float(sx(.56, .87)) + .012, .560, .872]); W = .455; ys = A3([-.02, .22, .47, .72, .98]); cz = spl([-.10, .12, .47, .80, 1.08], [1.655, 1.745, 1.785, 1.755, 1.655]); fold = 1.
    def roof(s, y):
        a = np.abs(s); x = np.minimum(a, W) + .02 * sstep(W - .02, W + .09, a); e = np.maximum(a - W, 0); f = np.zeros(np.shape(y))
        for a_, b_ in zip(ys[:-1], ys[1:]): f = f + np.where((y >= a_) & (y < b_), sin(np.clip((y - a_) / (b_ - a_), 0, 1) * pi), 0)
        return np.stack([x * np.where(np.asarray(s) < 0, -1, 1), y, cz(y) - .055 * (np.minimum(a, W) / W) ** 4 - e * .97 - f * (.027 if not H else .040) * (1 - .3 * (a / W)) + .022 * f * sstep(W, W + .09, a)], -1)
    LW = W + .085; e = np.linspace(-1, 1, 17); ol = [(float(k * LW), -.115 - .012 * float(np.cos(k * pi * .5))) for k in e] + [(LW, y) for y in (.0, .3, .6, .9)] + [(float(k * LW), 1.075) for k in e[::-1]] + [(-LW, y) for y in (.9, .6, .3, .0)]; hole = []
    if H and st.lod < 2: a = np.linspace(0, 2 * pi, 21)[:-1]; hole = [np.c_[.16 + .15 * (1 + .4 * g.normal(size=20).clip(-1, 1)) * cos(a), .58 + .20 * (1 + .4 * g.normal(size=20).clip(-1, 1)) * sin(a)]]
    o.append(panel(st, roof, A3(ol), hole, h=.050, us=(-W, W), vs=tuple(ys), d=.005, b=.002, m='cloth', back='cloth', bc=.55).tint(lambda v: can * (1 + .5 * vnoise(v, 3.5, 5)[:, None] * .5)))
    for k in (-1, 1): o.append(wire(trace(roof, [(k * (LW - .006), y) for y in np.linspace(-.10, 1.06, 25 >> st.lod)], .001), .0045, 4, 'cloth').tint(can * .7))
    for y in ys: q.append(pipe(st, [pv, roof(A3([W - .01]), A3([y]))[0] + [-.012, 0, -.030]], .0068, .02, ch, 7)); e = roof(A3([W - .01]), A3([y]))[0] + [-.012, 0, -.030]; q.append(rod(st, pv + (e - pv) * .55, e, .0092, 'stpaint', 8).tint(red)); o.append(wire(trace(roof, [(s, y) for s in np.linspace(-W + .01, W - .01, 17 >> st.lod)], -.012), .0085, st.n(7, 4), 'stpaint').tint(red))
    q += [turn(st, [(.040, 0), (.040, .004), (.030, .006), (.018, .016), (.002, .018)], 18, ch).rot('y', 90).mv(*pv), T(pv - [.03, 0, 0], pv, .010), T((float(sx(.47, .83)), .465, .845), (roof(A3([W - .01]), A3([.22]))[0] + [-.012, .02, -.05]), .0045, c=(.8, .8, .8), n=6)]
    q.append(slab(np.stack([np.stack([A3([x, 1.055 + .020 * t - .02 * sin(t * pi), 1.62 - t * .52]) for t in np.linspace(0, 1, 7)]) for x in (.155, .215)]), .003, 'cloth').tint(can))
    # small lamp on each arm
    q.append((headlamp(st, .027, .075, (1, 1, 1), ch, dead=False, n=16)).mv(.418, .420, .800)); q.append(T((.375, .455, .79), (.418, .462, .800), .006))
    # ---- rear wheels with their mudguards
    w = []
    for s in (-1, 1): f = .03 if H and s > 0 else 0; k = mcwheel(st, R, .040, R - .034, .024, .090, 36, 0, seed=int(s) + 1); k = squash(k, R, f, 1.8).mv(0, 0, -f) if f else k; w.append(k.mv(s * tr, yr, R)); o.append(cycfender(st, R + .022, .064, -8, 150, ch).mv(s * tr, yr, R)); o += [T((s * (tr + .040), yr, R), (s * (tr + .026), yr + (R + .012) * math.cos(math.radians(b)), R + (R + .012) * math.sin(math.radians(b))), .0028, n=5) for b in (4, 60, 140)]; o.append(T((s * .395, yr + .02, .70), (s * (tr - .02), yr + .02, R + R + .016), .007))
    o.append(bx(st, .16, .006, .10, .002, 'metal').tint(cream).mv(-.10, 1.055, .50) + vface(st, 'sam', .154).rot('z', 180).mv(-.10, 1.0595, .50)); q.append(ball(st, .020, 'lens', 10).tint((.6, .02, .015)).mv(.28, 1.045, .56))
    p = join(o) + both(join([a for a in q if a is not None])); p = aged(st, p, '#9a5a54', .30, .7, '#7a7268', (), .05, .34) + join(w); p = aged(st, p, '#8b8b70', .62, 1.5, m='cloth', seed=2); J = [hd0, hd1, bb, sc, (0, -.752, .925), (0, -.205, .895), (0, -.768, .868), (0, -.222, .835), crown, hb, ax]; p = rustat(st, dull(st, p, .46 if not H else .8), J + [(k * a, b, c) for k in (-1, 1) for a, b, c in ((tr, yr, R), pv, (.315, -.535, 1.043))], .040, k=.7)
    if H: p = p + ivy(st, [(.62, .95, 0), (.52, .80, .5), (.44, .62, .9), (.44, .45, 1.35), (.40, .3, 1.70), (.05, .4, 1.80)], 23, .006, 46, .065) + tuft(st, .55, 60, .26, 24).sc(1, 2., 1).mv(0, .1, 0)
    return fin(st, p.mv(0, .13, 0), 23, .010, (.3, 2.2), 1., W=[(s * tr, yr + .13, R, .06) for s in (-1, 1)] + [(0, yf + .13, R, .10)])
# ------------------------------------------------------------------ motorcycle
def loftx(st, S, n=20, m='stpaint', cap=True):
    """body across x: rows (x, y, z, half depth, half height, exponent)"""
    S = A3(S, float); t = np.linspace(0, len(S) - 1, max(4, (len(S) - 1) * (3, 2, 1)[st.lod] + 1)); I = [spl(np.arange(len(S)), S[:, j])(t) for j in range(6)]; n = st.n(n, 8); a = 2 * pi * (np.arange(n) + .5) / n; e = 2 / I[5][:, None]; c, s = cos(a)[None], sin(a)[None]
    P = np.stack([np.broadcast_to(I[0][:, None], (len(t), n)), I[1][:, None] + I[3][:, None] * np.sign(c) * np.abs(c) ** e, I[2][:, None] + I[4][:, None] * np.sign(s) * np.abs(s) ** e], -1); g = orient(grid(P, m, wv=True)); return g + (agree(ngon(P[0], m), (-1., 0, 0)) + agree(ngon(P[-1], m), (1., 0, 0)) if cap else Part())
def loftyz(st, C_, n=18, m='plastic', cap=True):
    """body along a path in the y-z plane: rows (y, z, half width in x, half thickness, exponent)"""
    C_ = A3(C_, float); t = np.linspace(0, len(C_) - 1, max(4, (len(C_) - 1) * (3, 2, 1)[st.lod] + 1)); y, z, w, h, e = [spl(np.arange(len(C_)), C_[:, j])(t) for j in range(5)]; T = nz(np.stack([np.gradient(y), np.gradient(z)], 1)); N = np.c_[-T[:, 1], T[:, 0]]; n = st.n(n, 8); a = 2 * pi * (np.arange(n) + .5) / n; q = 2 / e[:, None]; c, s = cos(a)[None], sin(a)[None]; U = w[:, None] * np.sign(c) * np.abs(c) ** q; V = h[:, None] * np.sign(s) * np.abs(s) ** q
    P = np.stack([U, y[:, None] + N[:, :1] * V, z[:, None] + N[:, 1:] * V], -1); g = orient(grid(P, m, wv=True)); return g + (agree(ngon(P[0], m), np.r_[0, -T[0]]) + agree(ngon(P[-1], m), np.r_[0, T[-1]]) if cap else Part())
def spring(st, a, b, r=.022, w=.0045, turns=9, m='stchrome'):
    a, b = A3(a, float), A3(b, float)
    if st.lod: return rod(st, a, b, r, m, 8)
    t = np.linspace(0, 1, turns * 10 + 1); F = frame(b - a); return wire(a + (b - a) * t[:, None] + F[:, 0] * (r * cos(2 * pi * turns * t))[:, None] + F[:, 1] * (r * sin(2 * pi * turns * t))[:, None], w, 5, m)
def wirebasket(st, top, bot, z1, z0, m='metal', c=(.02, .02, .022), k=.030, r=.0014):
    """basket of crossed wire: top and bottom rectangle (x0, y0, x1, y1)"""
    f = lambda q, n=3: np.c_[rr(q[2] - q[0], q[3] - q[1], .035, n, ((q[0] + q[2]) / 2, (q[1] + q[3]) / 2))]; T_, B_ = f(top), f(bot); n = len(T_); T3, B3 = np.c_[T_, np.full(n, z1)], np.c_[B_, np.full(n, z0)]; o = [wire(T3, r * 2.8, st.n(7, 4), m, closed=True), wire(B3, r * 2., 4, m, closed=True)]
    def at(P, t): Q = np.r_[P, P[:1]]; l = np.r_[0, np.cumsum(np.linalg.norm(np.diff(Q, axis=0), axis=1))]; return np.stack([np.interp((t % 1) * l[-1], l, Q[:, j]) for j in range(3)], 1)
    L = np.linalg.norm(np.diff(np.r_[T3, T3[:1]], axis=0), axis=1).sum(); N = int(L / (k * (1, 1.8, 3.5)[st.lod])); t = np.arange(N) / N; sh = .10; W = [(at(T3, t), at(B3, t + s * sh)) for s in (-1, 1)] if st.lod < 2 else [(at(T3, t), at(B3, t))]
    for A, B in W: M = [(at(T3, t + 0 * t) if False else A + (B - A) * f_) for f_ in (0, .5, 1)]; o += [wire(A3([a, b]), r, 3, m, cap=False) for a, b in zip(A, B)]
    x0, y0, x1, y1 = bot; kb = k * (1, 1.8, 3.5)[st.lod]; o += [wire(A3([(x, y0 + .004, z0), (x, y1 - .004, z0)]), r, 3, m, cap=False) for x in np.arange(x0 + kb, x1 - .01, kb)] + [wire(A3([(x0 + .004, y, z0), (x1 - .004, y, z0)]), r, 3, m, cap=False) for y in np.arange(y0 + kb, y1 - .01, kb)]
    return join(o).tint(c)
def mcwheel(st, R, W, Rr, hub=.03, hw=.11, n=36, cuts=44, rm='stchrome', seed=0, m='rubber', rim=(.006, .013), nip=True):
    """spoked motorcycle wheel, axis x: tyre with a round tread and slanted grooves, polished rim with lips, crossed spokes"""
    N = max(12, st.n(56)); H = R - Rr; a = np.linspace(-1.18, 1.18, (11, 7, 4)[st.lod]); cr = W * .56; t = [(Rr - .003, -W * .30), (Rr + H * .12, -W * .43)] + ([(Rr + H * .17, -W * .425), (Rr + H * .42, -W * .5), (Rr + H * .46, -W * .492)] if not st.lod else []) + [(R - cr * (1 - math.cos(b)), cr * math.sin(b) * .97) for b in a]; hf = [(r, -z) for r, z in t[:len(t) - len(a)][::-1]]; o = [lathe(t + hf, N, m, 0, False)]
    if not st.lod and cuts:
        g = [wire(np.stack([(R + .0002 - cr * (1 - cos(b)))  , (R * 0 + (b - .1) * .030), s_ * cr * sin(b) * .97], 1), .0011, 3, m, cap=False).tint((.12, .12, .12)) for s_ in (-1, 1) for b in (np.linspace(.12, 1.02, 4),)]; A_ = np.arange(cuts) * 360 / cuts; o += [arr(x, rots('z', A_ + (180 / cuts) * i), np.zeros((cuts, 3))) for i, x in enumerate(g)]
    w = W * .33; q1, q0 = rim; o = [join(o)] + [lathe([(Rr - q0, -w * .6), (Rr - q0 + .003, -w), (Rr + q1 - .002, -w * 1.12), (Rr + q1, -w * 1.05), (Rr + .001, -w * .9)], N, rm, 0, False), lathe([(Rr + .001, w * .9), (Rr + q1, w * 1.05), (Rr + q1 - .002, w * 1.12), (Rr - q0 + .003, w), (Rr - q0, w * .6)], N, rm, 0, False), lathe([(Rr - q0, w * .6), (Rr - q0 - .004, w * .3), (Rr - q0 - .004, -w * .3), (Rr - q0, -w * .6)], N, rm, 0, False)]
    o.append(lathe([(.004, -hw * .5), (hub * .55, -hw * .48), (hub * .6, -hw * .40), (hub, -hw * .37), (hub, -hw * .31), (hub * .62, -hw * .26), (hub * .62, hw * .26), (hub, hw * .31), (hub, hw * .37), (hub * .6, hw * .40), (hub * .55, hw * .48), (.004, hw * .5)], max(9, st.n(18)), 'metal', 0, False).tint(lin('#8e9295') if st.k == 'N' else lin('#4f483f'))); o = [x.rot('y', 90) for x in o]; n = n // (1, 2, 3)[st.lod]; g = RG(seed)
    for i in range(n):
        if st.k == 'H' and g.random() < .15: continue
        b = 2 * pi * i / n; c = b + (1 if (i // 2) % 2 else -1) * .9; z = hw * .34 * (1 if i % 2 else -1); o.append(wire([(z, cos(c) * hub * .92, sin(c) * hub * .92), (z * .05, cos(b) * (Rr - .014), sin(b) * (Rr - .014))], .0014, 3, 'steel', cap=False)); o += [] if st.lod or not nip else [rod(st, (z * .12, cos(b) * (Rr - .030), sin(b) * (Rr - .030)), (z * .05, cos(b) * (Rr - .015), sin(b) * (Rr - .015)), .0024, 'steel', 5)]
    return join(o)
def dens(L, h=.03):
    """closed outline with extra points, so that it may be bent into another parameter"""
    L = A3([q[:2] for q in L], float); o = []
    for a, b in zip(L, np.roll(L, -1, 0)): n = max(1, int(np.ceil(np.linalg.norm(b - a) / h))); o += [a + (b - a) * k / n for k in range(n)]
    return A3(o)
def tower(st, rows, n=22, m='stpaint', cap=True):
    """upright body: rows (z, y, half width, half depth, exponent)"""
    n = st.n(n, 8); a = 2 * pi * (np.arange(n) + .5) / n; R_ = A3(rows, float); c, s = cos(a), sin(a); P = np.stack([np.stack([r[2] * np.sign(c) * np.abs(c) ** (2 / r[4]), r[1] + r[3] * np.sign(s) * np.abs(s) ** (2 / r[4]), np.full(n, r[0])], 1) for r in R_]); g = orient(grid(P, m, wv=True)); return g + (agree(ngon(P[0], m), (0, 0, -1.)) + agree(ngon(P[-1], m), (0, 0, 1.)) if cap else Part())
def casing(st, r, h, m='metal', n=28, dish=True, screws=5):
    """round engine cover, axis z: straight wall, small bevel, flat face with a turned step"""
    p = lathe([(r + .004, 0), (r + .004, h * .30), (r, h * .36), (r, h - .005), (r - .004, h)] + ([(r * .74, h), (r * .72, h - .0035), (r * .30, h - .0035), (r * .28, h - .001)] if dish else []) + [(.002, h - .001 * dish)], max(9, st.n(n)), m, 0, False); return p + join([bolt(st, .0055, .004).mv(math.cos(b) * (r - .012), math.sin(b) * (r - .012), h - .001) for b in np.arange(screws) * 2 * pi / max(1, screws) + .4] if not st.lod else [])
def helmet(st, c, c2, r=.125):
    """open-face helmet, front to -y, rim at z = 0"""
    n, k = st.n(26, 9), (10, 6, 4)[st.lod]; a = 2 * pi * np.arange(n) / n; e = np.linspace(0, pi / 2 * .985, k); low = -.045 + .050 * np.exp(-((np.abs((a - 1.5 * pi + pi) % (2 * pi) - pi)) / .85) ** 4); P = np.stack([np.stack([r * .97 * cos(b) * cos(a), r * 1.12 * cos(b) * sin(a), low * (1 - math.sin(b)) + r * .98 * math.sin(b)], 1) for b in e]); g = orient(grid(P, 'stpaint', wv=True)); st1 = g.tint(lambda v: np.where((np.abs(v[:, :1]) < .022) & (np.abs(v[:, :1]) > .010), lin(c2), lin(c)))
    I = P * [.90, .92, .93]; return st1 + orient(grid(I, 'cloth', wv=True)).flip().tint(lin('#1c1b1a')) + wire(P[0], .005, 5, 'rubber', closed=True) + skin(np.stack([np.stack([r * 1.0 * cos(b_ * .52 + 1.5 * pi) * 1.0, r * 1.14 * sin(b_ * .52 + 1.5 * pi) - .030 * t, .036 + .012 * t + 0 * b_], 1) for b_ in (np.linspace(-1.6, 1.6, 9),) for t in (0, 1)]), .003, .001, 'plastic', (0, 0, 1.)).tint(lin('#1b1b1c'))
def screw(st, r=.007, h=.0035, m='stchrome'): return Part() if st.lod else lathe([(r, 0), (r * .92, h * .6), (r * .5, h), (r * .42, h * .6), (.0005, h * .6)], 10, m, 0, False)
@asset('Scooter', 'Vehicles', 'รถมอเตอร์ไซค์')
def scooter(st):
    """What the photographs show (Commons: an underbone at a lake in the north, straight from the side, measured in metres from its 1.245 m wheelbase; a white one in Trat from the front; one in a street of Chiang Mai; an old one with a basket)
    1 underbone: no tank, low step-through, engine lying flat under the spine; tail tip 0.77 m high, seat 0.78 m, passenger part a step higher at 0.81 m
    2 leg shield: nose with two slanted clear lamps, below it two wings turned to the front that end in points beside the engine; a hard folded edge, then the flat side cover
    3 behind that edge stands the black inner shield with a step; black slatted vent between shield and spine
    4 slim tail panel rising from the engine to the tail lamp with one hard crease, a black cover under it, gaps of 3 mm, chrome screws
    5 wide flat handlebar cowl flowing into a column as wide as the shield top: lamp, two clear indicators, dial, switches; front brake lever only on the right, cables down into the shield
    6 front mudguard hugs the wheel 4 cm away and ends in a low point; two boots over the fork; black flap behind the wheel
    7 17 inch wheels with 36 thin spokes, rim 1 cm wide seen from the side; round disc 22 cm with holes, gold caliper on the right
    8 engine: black round covers with screws, finned cylinder, kick lever, foot pegs, gear pedal; silver closed chain case left, long chrome silencer right; black springs
    9 black wire basket fixed to the nose with a helmet in it; leaning on the side stand, bar turned; red #a5151a, faded stripes, brown dust low down, scuffed pegs"""
    H = st.k == 'H'; g = RG(31); red = paint(st, '#a01218', '#5e2a24'); blk = paint(st, '#1f1f21', '#24221f'); sil = lin('#8f9396') if not H else lin('#5f584e'); ch = 'stchrome'; pl_ = 'plastic'; o, q, w = [], [], []; R, yf, yr = .2825, -.6225, .6225; tg = lambda k: k[st.lod]
    PW = lambda X, Y: (lambda v: np.interp(v, X, Y)); xe = spl([.160, .20, .28, .36, .44, .56, .66, .74, .81, .86, .905, .930], [.140, .148, .160, .166, .168, .163, .153, .138, .118, .100, .080, .066]); ye = spl([.160, .20, .28, .36, .44, .56, .66, .74, .81, .86, .905, .930], [-.290, -.240, -.200, -.190, -.205, -.250, -.285, -.302, -.312, -.285, -.248, -.232])
    # ---- front of the shield: nose and wings in one, the folded edge at x = xe
    yc = spl([.16, .22, .32, .42, .53, .64, .70, .725, .745, .78, .82, .86, .90, .93], [-.330, -.332, -.343, -.366, -.390, -.424, -.462, -.490, -.500, -.485, -.448, -.396, -.335, -.280]); pp = spl([.16, .55, .70, .80, .93], [1.5, 1.5, 1.9, 2.3, 2.4]); sf = lambda x, z: np.stack([x, yc(z) + (ye(z) - yc(z)) * np.clip(np.abs(x) / xe(z), 0, 1.2) ** pp(z), z], -1)
    ez = np.r_[.926, .905, .88, .86, .835, .81, .775, .74, .70, .66, .60, .56, .50, .44, .40, .36, .32, .28, .24, .20, .175, .160]; iz = [(.133, .165), (.125, .22), (.112, .32), (.100, .42), (.085, .53), (.066, .64), (.046, .695), (.022, .716)]; half = [(float(xe(z)), float(z)) for z in ez] + iz; full = A3([(0, .928)] + half + [(0, .722)] + [(-x, z) for x, z in half[::-1]])[::-1]
    lens_ = catmull(A3([(.082, .846), (.106, .816), (.110, .786), (.090, .752), (.060, .732), (.042, .744), (.048, .782), (.082, .846)]), 3)[:-1]; ln = lambda k: (lambda x, z: sf(x, z) + [0, k, 0]); Lp = lambda s: (lens_ * [s, 1])[::-1 if s > 0 else 1]
    o.append(panel(st, sf, full, [Lp(1), Lp(-1)], h=.030, us=(0.,), d=.014, b=.004, back=pl_, bc=blk / red).tint(red))
    for s in (-1, 1): o += [panel(st, ln(.004), Lp(s), h=.02, d=.012, b=.002, m='crystal'), panel(st, ln(.016), Lp(s), h=.02, d=.002, b=.0005, m='stchrome').tint((.7, .7, .7)), ball(st, .011, 'lens', 9).tint((.7, .28, .05)).mv(*(sf(A3([s * .084]), A3([.775]))[0] + [0, .012, 0]))]
    sg_ = [(.0, .906), (.030, .902), (.052, .84), (.040, .78), (0, .752)]; cre = catmull(sg_, 4); o += [pin(st, sf, cre * [s, 1], .0035, red * .42) for s in (-1, 1)]
    # ---- side covers: flat behind the folded edge, slim tail with one crease
    xs = spl([-.10, 0, .10, .20, .35, .50, .65, .80, .89], [.142, .132, .121, .119, .124, .125, .114, .084, .052]); zc = spl([-.10, 0, .20, .35, .50, .65, .80, .89], [.395, .425, .487, .545, .606, .660, .722, .768])
    def sd(y, z): d = z - zc(y); a = xe(np.clip(z, .16, .93)) - .17 * np.maximum(y - ye(np.clip(z, .16, .93)), 0); b = xs(y) - .40 * np.maximum(d, 0) - .32 * np.maximum(-d, 0); k = sstep(-.06, .10, y); return np.stack([a * (1 - k) + b * k, y, z], -1)
    edge = [(float(ye(z)) + .0045, float(z)) for z in ez[1:]]; S1 = edge + [(-.20, .176), (-.062, .200), (-.094, .238), (-.100, .272), (-.076, .315), (-.022, .357), (.026, .378), (.018, .458), (-.040, .436), (-.105, .413), (-.156, .400), (-.166, .418), (-.150, .458), (-.120, .507), (-.087, .556), (-.103, .580), (-.150, .627), (-.208, .690), (-.250, .717), (-.264, .742), (-.268, .80), (-.254, .86), (-.236, .902)]
    q.append(panel(st, sd, A3(S1), h=.036, d=.014, b=.004, back=pl_, bc=blk / red).tint(red)); fT = lambda y, w_: sd(y, w_ + zc(y)); tw = lambda L: (lambda X: np.c_[X[:, 0], X[:, 1] - zc(X[:, 0])])(dens(L, .035))
    T_top = [(.876, .772), (.82, .753), (.76, .735), (.635, .702), (.50, .657), (.35, .597), (.20, .535), (.10, .494), (.022, .461)]; T_bot = [(.030, .380), (.07, .394), (.12, .404), (.20, .405), (.283, .387), (.34, .425), (.42, .488), (.50, .547), (.60, .603), (.70, .655), (.80, .708), (.868, .757)]; To = tw(T_top + T_bot); q.append(panel(st, fT, To, h=.036, vs=(0.,), d=.012, b=.0035, back=pl_, bc=blk / red).tint(red))
    U_ = tw([(.862, .764), (.80, .722), (.70, .668), (.60, .616), (.50, .560), (.42, .502), (.34, .438), (.285, .396), (.285, .376), (.32, .372), (.40, .405), (.47, .452), (.58, .545), (.68, .600), (.77, .650), (.80, .682)]); q.append(panel(st, lambda y, w_: fT(y, w_) - [.008, 0, 0], U_, h=.045, d=.012, b=.003, m=pl_, back=pl_).tint(blk))
    ve = [(.012, .466), (-.040, .444), (-.105, .421), (-.152, .408), (-.160, .420), (-.145, .460), (-.114, .511), (-.080, .560), (-.045, .528)]; q.append(panel(st, lambda y, z: sd(y, z) - [.016, 0, 0], A3(ve), h=.05, d=.003, b=.001, m=pl_).tint(blk * .8))
    if st.lod < 2: q += [beam(sd(A3([a]), A3([b]))[0] - [.010, 0, 0], sd(A3([c]), A3([d]))[0] - [.008, 0, 0], .012, .0035, 0, pl_).tint(blk * 1.6) for a, b, c, d in [(-.075 + .012 * k, .545 - .012 * k, -.112 - .0075 * k, .500 - .0145 * k) for k in range(tg((7, 4, 0)))]]
    dc = lambda L, c, k=.0009, m='stpaint': panel(st, lambda y, w_: fT(y, w_) + [k, 0, 0], tw(L), h=.05, vs=(0.,), d=.0012, b=.0002, m=m).tint(c)
    c1, c2 = (lin('#d8a93a'), lin('#c9c5ba')) if not H else (lin('#7d6c42'), lin('#77736a')); q += [dc([(.70, .703), (.58, .672), (.40, .601), (.20, .520), (.06, .462), (.20, .507), (.40, .582), (.58, .650)], c1), dc([(.72, .684), (.58, .626), (.42, .556), (.24, .470), (.10, .428), (.24, .452), (.42, .522), (.58, .604)], c2), dc([(.40, .545), (.24, .462), (.14, .420), (.24, .438), (.34, .478)], blk * 1.5, .0013)] if st.lod < 2 else []
    if st.lod < 2: q.append(mark_on(st, lambda u, v: fT(u, v), 'A:bike', .505, .014, w=.150, c=c2 * 1.1, off=.0016, slope=0.)); o.append(mark_on(st, lambda u, v: fT(u, v) * [-1, 1, 1], 'A:bike', .505, .014, w=.150, c=c2 * 1.1, dirn=-1, side=-1, off=.0016)); q.pop()
    if st.lod < 2: q.append(Part()); o.append(mark_on(st, lambda u, v: fT(u, v), 'A:bike', .505, .014, w=.150, c=c2 * 1.1, dirn=1, off=.0016))
    for y, z in ((-.262, .708), (-.120, .228), (-.222, .182), (-.150, .600), (.058, .420), (.300, .418)): q.append(screw(st, .0075, .0035).rot('y', 90).mv(*(sd(A3([y]), A3([z]))[0] + [.0005, 0, 0]))) if st.lod < 2 else None
    # ---- black inner shield, tunnel, box under the seat
    o.append(loftyz(st, [(-.196, .900, .066, .036, 3), (-.236, .80, .092, .036, 3.2), (-.247, .745, .104, .036, 3.2), (-.216, .672, .112, .036, 3.2), (-.126, .584, .114, .036, 3.2), (-.046, .518, .110, .036, 3.2), (.03, .485, .104, .036, 3.2), (.11, .503, .100, .036, 3.2), (.165, .57, .094, .034, 3.2), (.180, .65, .088, .030, 3.2)], 20, pl_).tint(blk))
    B3 = A3([(-.236, .902), (-.254, .86), (-.268, .80), (-.264, .742), (-.250, .717), (-.208, .690), (-.150, .627), (-.103, .580), (-.087, .556)]); eo = sd(B3[:, 0], B3[:, 1]) - [.006, -.004, 0]; ei = np.stack([np.interp(B3[:, 1], [.55, .70, .80, .90], [.106, .104, .086, .058]), B3[:, 0] + .024, B3[:, 1] + .014], 1); q.append(skin(np.stack([ei + (eo - ei) * u for u in np.linspace(0, 1, tg((4, 3, 2)))]), .003, .001, pl_, (0, .8, .5)).tint(blk * 1.25))
    o.append(hull(st, [(.125, .620, .070, .052, 3), (.20, .600, .098, .080, 3.4), (.35, .632, .104, .054, 3.4), (.50, .676, .104, .040, 3.4), (.70, .728, .088, .030, 3.2), (.86, .757, .050, .018, 3)], 18, pl_).tint(blk)); o.append(bx(st, .085, .030, .012, .003, 'steel').tint(sil).mv(0, .118, .662)) if st.lod < 2 else None
    # ---- seat: two steps, welted seams
    sy = A3([.072, .080, .100, .130, .170, .24, .32, .40, .450, .485, .520, .58, .66, .73, .775, .797]); zt = PW(sy, [.712, .738, .760, .776, .783, .781, .778, .781, .788, .800, .808, .811, .811, .809, .805, .798]); zb = PW(sy, [.700, .690, .682, .678, .676, .677, .677, .676, .678, .686, .694, .708, .731, .757, .778, .790]); sw = PW(sy, [.030, .056, .078, .098, .112, .122, .128, .131, .132, .133, .132, .128, .118, .104, .088, .062])
    o.append(hull(st, [(y, float(zt(y) + zb(y)) / 2, float(sw(y)), float(zt(y) - zb(y)) / 2, 2.3 if y < .09 else 3.3) for y in sy[::(1, 1, 2)[st.lod]]], 26, pl_).tint(blk * (1.15 if not H else 1.3)))
    if st.lod < 2:
        lo_ = lambda y, k: [k * (float(sw(y)) + .0005), y, float(zb(y)) + .012]; o.append(wire(A3([lo_(y, 1) for y in np.linspace(.085, .785, 24)] + [lo_(y, -1) for y in np.linspace(.785, .085, 24)]), .0032, 5, pl_, closed=True).tint(blk * .5)); a = np.linspace(-.25, pi + .25, 25); se = lambda y0, dy: np.stack([(sw(y0 + dy * sin(a)) + .0006) * np.sign(cos(a)) * np.abs(cos(a)) ** (2 / 3.3), y0 + dy * sin(a), (zt(y0 + dy * sin(a)) + zb(y0 + dy * sin(a))) / 2 + ((zt(y0 + dy * sin(a)) - zb(y0 + dy * sin(a))) / 2 + .0006) * np.sign(sin(a)) * np.abs(sin(a)) ** (2 / 3.3)], 1); o.append(wire(se(.445, .065), .0026, 5, pl_).tint(blk * .5))
    # ---- grab rail, tail lamp, rear flap, plate
    gp = catmull([(.113, .648, .706), (.117, .72, .733), (.112, .785, .766), (.096, .832, .812), (.052, .853, .833), (0, .858, .836)], 5); gp = np.r_[gp, gp[::-1][1:] * [-1, 1, 1]]; ks = np.linspace(0, 1, len(gp)); hh_ = .010 + .009 * np.sin(np.clip(ks * 2 * (ks < .5) + (2 - 2 * ks) * (ks >= .5), 0, 1) * pi) ; T3 = nz(np.gradient(gp, axis=0)); Sx = nz(np.cross(T3, [0, 0, 1.])); Uz = np.cross(Sx, T3); a = 2 * pi * (np.arange(st.n(12, 6)) + .5) / st.n(12, 6); Gp = np.stack([gp + Sx * (.0085 * np.sign(math.cos(b)) * abs(math.cos(b)) ** .7) + Uz * (hh_ * np.sign(math.sin(b)) * abs(math.sin(b)) ** .7)[:, None] for b in a]); o.append(orient(grid(Gp.transpose(1, 0, 2), 'stpaint', wv=True)).tint(sil * .9) + agree(ngon(Gp[:, 0], 'stpaint'), (0, -1., 0)).tint(sil * .9) + agree(ngon(Gp[:, -1], 'stpaint'), (0, -1., 0)).tint(sil))
    o.append(hull(st, [(.796, .706, .070, .018, 3), (.825, .722, .069, .030, 3.2), (.858, .742, .060, .024, 3.2), (.884, .764, .044, .009, 2.6)], 18, 'lens').tint((.50, .016, .012) if not H else (.13, .016, .012)))
    fy, fz = catmull([(.640, .605), (.72, .640), (.785, .648), (.832, .598), (.900, .492), (.945, .440), (.968, .428)], 4).T; k_ = np.linspace(-1, 1, tg((9, 5, 3))); wf = np.interp(fy, [.64, .80, .90, .968], [.056, .066, .066, .050]); tn = nz(np.stack([np.gradient(fy), np.gradient(fz)], 1)); nn_ = np.c_[-tn[:, 1], tn[:, 0]]; nn_ = nn_ * np.sign(nn_[:, :1] + 1e-9 + (np.abs(nn_[:, :1]) < .4) * nn_[:, 1:] * 3); o.append(slab(np.stack([np.stack([wf * k, fy - nn_[:, 0] * .024 * abs(k) ** 5, fz - nn_[:, 1] * .024 * abs(k) ** 5], 1) for k in k_]), .003, pl_).tint(blk))
    plt = bx(st, .215, .004, .168, .001, 'steel') + vface(st, 'bike_a', .205).rot('z', 180).mv(0, .0032, 0) + bx(st, .15, .020, .12, .003, pl_).tint(blk).mv(0, -.012, 0); o.append(plt.rot('x', 38).rot('y', 0 if not H else 12).mv(0, .936, .552))
    q += [rod(st, (.050, .800, .668), (.108, .812, .664), .007, pl_, 8).tint(blk), soft(st, .058, .040, .036, .008, .012, pl_).tint(blk).mv(.132, .806, .664), soft(st, .052, .012, .030, .004, .010, 'lens').tint((.75, .20, .01) if not H else (.2, .07, .01)).mv(.132, .829, .664)]
    # ---- front end that turns: mudguard, flap, fork, wheel, disc
    fr = []; hd = A3([0, -.290, .955]); ax = A3([0, yf, R]); yy = np.unique(np.r_[np.linspace(-.787, -.70, tg((6, 4, 2))), np.linspace(-.70, -.545, tg((8, 4, 2))), -.540, -.531, np.linspace(-.525, -.398, tg((7, 4, 2)))]); zr = spl([-.787, -.76, -.70, -.62, -.55, -.48, -.43, -.398], [.570, .590, .627, .668, .690, .702, .702, .692])(yy); wm = spl([-.787, -.76, -.70, -.62, -.55, -.48, -.43, -.398], [.006, .026, .047, .062, .072, .080, .084, .082])(yy); zl = np.interp(yy, [-.787, -.75, -.70, -.62, -.56, -.540, -.531, -.50, -.43, -.412, -.398], [.566, .574, .586, .600, .603, .596, .522, .516, .524, .545, .60]); cr = np.minimum(.034, (zr - zl) * .60); bo = sstep(-.548, -.530, yy) * .012
    sec = [(0, 0, 0), (.38, .05, 0), (.68, .22, 0), (.88, .58, 0), (.97, 1., 0), (1.0, 1., .30), (1.02, 1., 1.)] if not st.lod else [(0, 0, 0), (.68, .22, 0), (.97, 1., 0), (1.02, 1., 1.)]; Mh = [np.stack([wm * a + bo * (b >= .58) * (.5 + .5 * c), yy, zr - cr * b - (zr - cr - zl) * c], 1) for a, b, c in sec]; fr.append(slab(np.stack([m_ * [-1, 1, 1] for m_ in Mh[::-1]] + Mh[1:]), .003, 'stpaint').tint(red))
    a = np.linspace(.92, -.27, tg((14, 8, 4))); fr.append(slab(np.stack([np.stack([np.full(len(a), x), yf + (.318 + .010 * abs(x) / .058) * cos(a), R + (.318 + .010 * abs(x) / .058) * sin(a)], 1) for x in (-.058, -.050, 0, .050, .058)]), .003, pl_).tint(blk)); T = lambda a, b, r=.012, m=ch, c=(1, 1, 1), n=10: rod(st, a, b, r, m, n).tint(c)
    for s in (-1, 1): p1 = ax + [s * .074, .0, .0]; p0 = p1 + A3([0, .200, .408]); u = nz(p0 - p1); fr += [T(p1 + u * .24, p0, .0135), lathe([(.004, -.052), (.0195, -.048), (.0215, -.040), (.0215, .20), (.0245, .212), (.0250, .250), (.0205, .258), (.014, .260)], max(9, st.n(20)), 'stpaint', 0, False).T(M4(frame(u), p1)).tint(sil * 1.1), T(p1 + u * .255, p0 - u * .05, .023, pl_, blk), casing(st, .020, .012, 'steel', 14, False, 0).rot('y', 90 * s).mv(*(p1 + [s * .016, 0, 0]))]; fd = nz(np.cross(u, A3([1., 0, 0]))); fd = fd * -np.sign(fd[1]); ab = np.linspace(-1.35, 2.0, tg((13, 7, 4))); fr.append(slab(np.stack([np.stack([p1 + u * t + (fd * math.cos(b) + A3([s, 0, 0]) * math.sin(b)) * r_ for b in ab]) for t, r_ in ((.262, .0300), (.268, .0315), (.36, .0330), (.44, .0310), (.475, .0270))]), .003, 'stpaint').tint(red))
    fr += [bx(st, .19, .05, .03, .008, 'metal').tint(blk).mv(0, -.418, .690), T((0, -.418, .69), hd, .018, 'metal', blk), rod(st, ax - [.095, 0, 0], ax + [.095, 0, 0], .008, 'steel', 8)]
    def whl(hub, seed=0, W=.066): return mcwheel(st, R, W, .222, hub, .115, cuts=36, seed=seed, rim=(.0035, .0095), nip=False).rot('x', seed)
    fr.append(whl(.030).mv(*ax)); xd = -.050; band = lathe([(.109, -.002), (.109, .002), (.079, .002), (.079, -.002), (.109, -.002)], max(12, st.n(48)), 'steel', 0, False).tint((.95, .95, .95)); hol = [lathe([(.0002, z_), (.0048, z_)], 8, 'steel', 0, True) for z_ in (.0,)] if not st.lod else []; dk = [band]
    if not st.lod: b8 = np.arange(36) * 2 * pi / 36; rh = np.where(np.arange(36) % 3 == 0, .086, np.where(np.arange(36) % 3 == 1, .094, .102)); di = np.c_[.0046 * cos(np.arange(8) * pi / 4), .0046 * sin(np.arange(8) * pi / 4)]; dk += [agree(ngon(np.c_[di, np.full(8, zz_)] + [rh[i] * math.cos(b8[i]), rh[i] * math.sin(b8[i]), 0], 'rubber'), (0, 0, np.sign(zz_))).tint((.05, .05, .05)) for i in range(36) for zz_ in (-.0025, .0025)]
    dk += [beam((.030 * math.cos(b), .030 * math.sin(b), 0), (.083 * math.cos(b + .35), .083 * math.sin(b + .35), 0), .016, .004, 0, 'metal').tint(lin('#55575a') if not H else lin('#4a4030')) for b in np.arange(5) * 2 * pi / 5]; fr.append(join(dk).rot('y', 90).mv(xd, yf, R)); fr.append(lathe([(.018, -.030), (.046, -.026), (.050, -.012), (.050, .020), (.040, .030), (.018, .032)], max(9, st.n(22)), 'metal', 0, False).rot('y', 90).tint(sil * .75).mv(-.010, yf, R))
    gd = lin('#a9874a') if not H else lin('#5d4c33'); fr += [soft(st, .044, .052, .092, .010, .014, 'metal').rot('x', -24).tint(gd).mv(-.062, yf + .098, R + .040)] + [casing(st, .017, .010, 'metal', 14, False, 0).rot('y', -90).tint(gd * 1.1).mv(-.084, yf + .098 + dy, R + .040 + dz) for dy, dz in ((-.008, .020), (.008, -.020))]
    # ---- handlebar cowl: one creased profile, narrowing to the grips
    c0 = A3([-.235, 1.020]); Cp = poly([(-.155, .950, .030), (-.124, 1.015, .034), (-.150, 1.085, .022), (-.212, 1.108, .030), (-.268, 1.100, .010), (-.286, 1.084, .006), (-.350, .966, .008), (-.336, .934, .016), (-.240, .924, .03)], .01, tg((4, 2, 1))); X_ = A3([0, .03, .055, .072, .086, .099, .112, .125, .138, .151, .164, .177, .189, .194]) if st.lod < 2 else A3([0, .075, .125, .190]); X_ = np.r_[-X_[::-1], X_[1:]]
    sy_ = spl([0, .06, .10, .14, .19], [1, .985, .83, .56, .30]); sz_ = spl([0, .06, .10, .14, .19], [1, .985, .85, .60, .38]); cy_ = spl([0, .08, .14, .19], [-.235, -.226, -.200, -.180]); cz_ = spl([0, .08, .14, .19], [1.020, 1.026, 1.050, 1.066]); at = lambda x, P_: np.stack([x, cy_(np.abs(x)) + (P_[..., 0] - c0[0]) * sy_(np.abs(x)), cz_(np.abs(x)) + (P_[..., 1] - c0[1]) * sz_(np.abs(x))], -1)
    Gc = np.stack([at(np.full(len(Cp), x), Cp) for x in X_]); fr.append(orient(grid(Gc, 'stpaint', wv=True)).tint(red) + agree(ngon(Gc[0], 'stpaint'), (-1., 0, 0)).tint(red) + agree(ngon(Gc[-1], 'stpaint'), (1., 0, 0)).tint(red))
    La, Lb = A3([-.286, 1.084]), A3([-.350, .966]); Ln = float(np.linalg.norm(La - Lb)); no_ = nz(A3([-(La - Lb)[1], (La - Lb)[0]])); no_ = no_ * -np.sign(no_[0]); lf = lambda k: (lambda x, v: at(np.asarray(x, float), Lb + (La - Lb) * (np.asarray(v, float) / Ln)[..., None] + no_ * k))
    lp = poly([(-.046, .006, .02), (.046, .006, .02), (.076, .060, .02), (.066, .126, .012), (-.066, .126, .012), (-.076, .060, .02)], .02, 5); L_ = panel(st, lf(.004), lp, h=.018, d=.008, b=.003, m='stlamp'); fr.append(reuv(L_, 'stlamp', LAMP['bike'], -.076, .076, .006, .126).tint((1.1, 1.08, 1.02) if not H else (.6, .55, .4))); fr.append(wire(trace(lf(.004), lp, .0), .0035, 5, pl_, closed=True).tint(blk)) if st.lod < 2 else None
    for s in (-1, 1): iv = A3([(.088, .070), (.112, .062), (.150, .092), (.146, .110), (.100, .116), (.084, .100)]) * [s, 1]; fr.append(panel(st, lf(.003), iv[::s], h=.02, d=.006, b=.002, m='lens').tint((.62, .36, .16) if not H else (.2, .1, .04)))
    vz = np.stack([np.stack([np.linspace(-w_, w_, 9 if not st.lod else 5), np.full(9 if not st.lod else 5, y_) + .012 * np.linspace(-1, 1, 9 if not st.lod else 5) ** 2, np.full(9 if not st.lod else 5, z_)], 1) for w_, y_, z_ in ((.074, -.292, 1.092), (.070, -.266, 1.118), (.058, -.238, 1.136))]); fr.append(skin(vz, .003, .001, pl_, (0, -.6, .8)).tint(blk * .7))
    fr.append((bx(st, .160, .088, .012, .004, pl_).tint(blk) + mark(st, 'P:cluster', w=.140).rot('x', -90).rot('z', 180).mv(0, 0, .0068)).rot('x', -14).mv(0, -.184, 1.103)); fr.append(tower(st, [(.884, -.224, .066, .046, 3), (.905, -.226, .074, .052, 3), (.930, -.230, .082, .062, 3), (.965, -.236, .088, .070, 3)]).tint(red)); fr.append(tower(st, [(.880, -.200, .060, .034, 3), (.930, -.186, .074, .044, 3), (.965, -.180, .078, .044, 3)], m=pl_).tint(blk))
    for s in (-1, 1):
        a, b = A3([s * .188, -.180, 1.066]), A3([s * .345, -.142, 1.090]); u = nz(b - a); fr += [rod(st, a, b, .011, 'steel', 9), lathe([(.012, 0), (.022, .002), (.022, .009), (.0162, .013), (.0162, .114), (.0205, .118), (.0195, .128), (.002, .130)], max(9, st.n(16)), 'rubber', 0, False).T(M4(frame(u), a + u * .030)), soft(st, .036, .046, .050, .008, .012, pl_).tint(blk).mv(*(a + u * .012))] + ([lathe([(.0168, k), (.0174, k + .002), (.0168, k + .004)], 14, 'rubber', 0, False).T(M4(frame(u), a + u * .030)) for k in np.linspace(.02, .105, 9)] if not st.lod else [])
        fr += [bx(st, .010, .006, .008, .002, pl_).tint(lin(c_)).mv(*(a + u * .012 + [0, .024, dz])) for c_, dz in ((('#c8b23a', .012), ('#3f7a46', -.004)) if s > 0 else (('#a8251c', .012), ('#c9c9c4', -.006)))] if not st.lod else []
        fr += [pipe(st, [(s * .200, -.186, 1.088), (s * .214, -.188, 1.135), (s * .262, -.172, 1.236)], .0045, .03, 'metal', 6).tint(blk), casing(st, .009, .016, 'metal', 10, False, 0).tint(blk).mv(s * .200, -.186, 1.082)]; m_ = loftx(st, [(-.058, 0, 0, .006, .012, 2), (-.050, -.004, .002, .012, .028, 2.3), (0, -.008, .004, .017, .040, 2.6), (.045, -.004, .002, .012, .032, 2.4), (.056, 0, 0, .006, .012, 2)], 16, pl_).tint(blk) + pillow(rr(.096, .062, .024, 4), .0015, 'glass', 1).rot('z', 180).mv(0, .0085, .004); fr.append(m_.rot('z', -s * 14).rot('y', -s * 10).mv(s * .285, -.167, 1.266))
    fr += [pipe(st, [(-.196, -.205, 1.062), (-.214, -.242, 1.058), (-.335, -.206, 1.078), (-.352, -.198, 1.082)], .0055, .02, 'stpaint', 7).tint(sil * .5), lathe([(.016, 0), (.017, .018), (.014, .021), (.002, .021)], 12 if not st.lod else 6, pl_, 0, False).tint(blk).mv(-.206, -.208, 1.084), soft(st, .040, .030, .024, .006, .008, 'metal').tint(blk).mv(-.208, -.210, 1.074)]
    fr += [pipe(st, P_, r_, .05, 'rubber', 6) for P_, r_ in (([(-.206, -.222, 1.066), (-.196, -.236, 1.030), (-.142, -.246, .972), (-.090, -.268, .925), (-.055, -.268, .890)], .0042), ([(-.196, -.184, 1.046), (-.176, -.196, 1.010), (-.128, -.222, .962), (-.084, -.250, .918), (-.045, -.255, .890)], .0034), ([(.196, -.184, 1.046), (.176, -.196, 1.010), (.128, -.226, .962), (.084, -.252, .918), (.045, -.255, .890)], .0034))] if st.lod < 2 else []
    fr += [pipe(st, [(-.080, yf + .112, R + .085), (-.098, yf + .185, .46), (-.086, -.415, .60), (-.060, -.375, .72)], .0048, .08, 'rubber', 6), pipe(st, [(.055, yf + .02, R + .02), (.092, yf + .16, .42), (.084, -.415, .58), (.050, -.37, .72)], .0042, .08, 'rubber', 6)]
    o.append(steer(join(fr), 13 if not H else 26, -.250, .930, .49, 1.))
    # ---- basket on the nose, helmet in it
    wc = A3([.03, .03, .032]) if not H else lin('#3b2a20'); o.append(wirebasket(st, (-.170, -.750, .170, -.436), (-.130, -.700, .130, -.512), .945, .752, c=wc)); o += [T((s * .06, -.330, .885), (s * .06, -.440, .900), .005, 'metal', wc, 6) for s in (-1, 1)] + [T((s * .05, -.500, .740), (s * .05, -.560, .752), .005, 'metal', wc, 6) for s in (-1, 1)]
    o.append((helmet(st, '#b9b5aa', '#1d4f86') if not H else helmet(st, '#7c776a', '#39434c')).rot('x', -16).rot('z', 24).mv(.012, -.600, .862))
    # ---- engine lying flat
    dk_ = lin('#2a2b2e') if not H else lin('#38322b'); gr = lin('#6d7072') if not H else lin('#443c33'); cs_ = poly([(.215, .205, .02), (.165, .165, .02), (.0, .165, .02), (-.045, .215, .02), (-.045, .355, .02), (.03, .385, .03), (.150, .385, .02), (.215, .335, .02)], .02, tg((3, 2, 1))); o.append(panel(st, lambda y, z: np.stack([.066 + 0 * y, y, z], -1), cs_, h=.2, d=.066, b=.008, m='metal').tint(gr)); o.append(panel(st, lambda y, z: np.stack([-.066 + 0 * y, y, z], -1), cs_, h=.2, d=.066, b=.008, m='metal', side=-1).tint(gr))
    cR = poly([(.196, .225, .02), (.15, .185, .03), (.02, .182, .04), (-.038, .23, .03), (-.038, .335, .03), (.03, .366, .04), (.14, .366, .04), (.196, .325, .03)], .02, tg((4, 2, 1))); o.append(panel(st, lambda y, z: np.stack([-.092 + 0 * y, y, z], -1), cR, h=.2, d=.028, b=.006, m='stpaint', side=-1).tint(dk_)); o += [casing(st, .068, .026, 'stpaint').rot('y', -90).tint(dk_).mv(-.091, .036, .282), casing(st, .046, .020, 'stpaint', 24).rot('y', -90).tint(dk_).mv(-.091, .140, .292), casing(st, .013, .014, ch, 12, False, 0).rot('y', -90).mv(-.091, .120, .205)]
    cL = poly([(.225, .215, .02), (.16, .180, .03), (.02, .180, .04), (-.038, .23, .03), (-.038, .335, .03), (.05, .372, .04), (.20, .372, .03), (.235, .335, .03)], .02, tg((4, 2, 1))); o.append(panel(st, lambda y, z: np.stack([.092 + 0 * y, y, z], -1), cL, h=.2, d=.028, b=.006, m='stpaint').tint(dk_)); o += [casing(st, .070, .022, 'stpaint', screws=4).rot('y', 90).tint(dk_).mv(.091, .030, .278), casing(st, .016, .026, ch, 14, False, 0).rot('y', 90).mv(.092, .030, .278), casing(st, .010, .012, ch, 10, False, 0).rot('y', 90).mv(.092, .052, .335)]
    o += [screw(st, .006, .006).rot('y', 90 * s).mv(s * .090, y, z) for s in (-1, 1) for y, z in ((.188, .235), (.13, .190), (-.030, .24), (-.030, .325), (.05, .360), (.186, .318))] if not st.lod else []
    o += [rod(st, (0, -.03, .292), (0, -.185, .314), .046, 'metal', 16).tint(gr), soft(st, .112, .066, .112, .012, .018, 'metal').tint(gr).mv(0, -.205, .317)] + [bx(st, .128, .0035, .124, .001, 'metal').rot('x', -8).tint(gr * 1.1).mv(0, y, .292 - (y + .03) * .14) for y in np.linspace(-.052, -.168, tg((11, 5, 2)))] + [casing(st, .024, .014, 'metal', 16, False, 0).tint(gr).rot('x', k).mv(0, -.208, .317 + dz) for k, dz in ((0, .054), (180, -.054))]
    # ---- silencer with its shield, pipe
    ps = A3([(-.108, .325, .200), (-.122, .45, .226), (-.134, .62, .262), (-.142, .80, .300), (-.146, .895, .322)]); rs = [.020, .031, .038, .0385, .0350]; ts = np.linspace(0, 1, tg((22, 10, 5))); Pm = np.stack([spl(np.linspace(0, 1, 5), ps[:, k])(ts) for k in range(3)], 1); Rm = spl(np.linspace(0, 1, 5), rs)(ts); o.append(wire(Pm, Rm, st.n(22, 8), 'steel').tint((.55, .53, .50))); o.append(lathe([(.034, 0), (.0375, .003), (.0375, .010), (.030, .013), (.013, .013), (.012, -.03), (.002, -.03)], max(9, st.n(20)), ch, 0, False).tint((.7, .7, .7)).T(M4(frame(Pm[-1] - Pm[-2]), Pm[-1] - nz(Pm[-1] - Pm[-2]) * .004)))
    tu = np.linspace(.08, .985, tg((18, 9, 4))); C3 = np.stack([spl(np.linspace(0, 1, 5), ps[:, k])(tu) for k in range(3)], 1); r3 = spl(np.linspace(0, 1, 5), rs)(tu) + .004; ang = np.linspace(-1.05, 1.35, tg((11, 7, 4))); o.append(skin(np.stack([C3 + np.stack([-r3 * math.cos(b), 0 * r3, r3 * math.sin(b)], 1) for b in ang]), .0025, .001, ch, (-1., 0, .2)))
    o += [screw(st, .0085, .005).rot('y', -90).mv(-.122 - .022 * (y - .37) / .45 - .037, y, z) for y, z in ((.812, .297), (.548, .246))] if st.lod < 2 else []; o.append(pipe(st, [(-.02, -.215, .262), (-.032, -.215, .180), (-.082, -.12, .157), (-.100, .10, .160), (-.104, .24, .178), (-.109, .335, .201)], .0130, .05, 'metal', 10).tint(lin('#4a4540')))
    # ---- frame plate with the passenger peg, swing arm, springs, chain case
    q.append(panel(st, lambda y, z: np.stack([.098 + 0 * y, y, z], -1), poly([(.215, .375, .02), (.225, .250, .02), (.300, .238, .03), (.470, .304, .02), (.560, .322, .016), (.545, .348, .016), (.455, .336, .03), (.300, .334, .04)], .02, tg((4, 2, 1))), h=.2, d=.012, b=.003, m='stpaint', back='stpaint').tint(sil)); q += [rod(st, (.098, .548, .336), (.180, .556, .338), .0125, 'rubber', 9), screw(st, .009, .005).rot('y', 90).mv(.099, .262, .285)]
    o += [beam_(st, (s * .078, .19, .300), (s * .078, yr + .02, R), .020, .036, 'stpaint', .006).tint(sil * .8) for s in (-1, 1)]
    for s in (-1, 1): a, b = A3([s * .070, .562, .556]), A3([s * .092, .634, .322]); u = nz(b - a); L = np.linalg.norm(b - a); o += [spring(st, a + u * .022, a + u * .150, .0205, .0042, 9, ch), rod(st, a, a + u * .16, .0125, pl_, 10).tint(blk), lathe([(.012, 0), (.022, .003), (.022, .016), (.013, .020)], max(9, st.n(14)), ch, 0, False).T(M4(frame(u), a + u * .004)), lathe([(.012, 0), (.0225, .004), (.0225, .014), (.0165, .022), (.0165, L - .150), (.010, L - .144)], max(9, st.n(14)), 'stpaint', 0, False).tint(sil).T(M4(frame(u), a + u * .146)), rod(st, a - [s * .02, 0, 0], a + [s * .012, 0, 0], .010, 'steel', 8), rod(st, b - [s * .02, 0, 0], b + [s * .014, 0, 0], .010, 'steel', 8)]
    cc = poly([(.215, .235, .02), (.45, .222, .05), (.60, .222, .05), (.680, .250, .05), (.690, .315, .05), (.62, .348, .05), (.45, .352, .05), (.215, .352, .02)], .03, tg((5, 3, 1))); o.append(panel(st, lambda y, z: np.stack([.076 + 0 * y, y, z], -1), cc, h=.2, d=.030, b=.006, m='stpaint', back='stpaint').tint(sil * .9)); o.append(panel(st, lambda y, z: np.stack([.0815 + 0 * y, y, z], -1), poly([(.25, .255, .012), (.56, .244, .02), (.545, .285, .02), (.25, .305, .012)], .01, tg((3, 1, 1))), h=.2, d=.005, b=.003, m='stpaint').tint(sil * .8)); o.append(casing(st, .034, .010, 'stpaint', 20, True, 0).rot('y', 90).tint(sil * .8).mv(.076, yr, R)); o.append(rod(st, (-.115, yr, R), (.115, yr, R), .008, 'steel', 8)); o.append(rod(st, (.086, yr, R), (.118, yr, R), .013, 'steel', 6))
    o.append(whl(.050, 5, .076).mv(0, yr, R)); o.append(lathe([(.060, -.035), (.066, -.030), (.066, .030), (.060, .035)], max(9, st.n(22)), 'stpaint', 0, True).rot('y', 90).tint(sil * .8).mv(0, yr, R))
    # ---- pegs, kick lever, gear and brake pedal, side stand
    rub = (.9, .88, .84) if not H else (.6, .56, .5); o += [rod(st, (-.200, .085, .188), (.200, .085, .188), .009, 'metal', 8).tint(blk)]
    for s in (-1, 1): o.append(rod(st, (s * .128, .085, .188), (s * .228, .085, .188), .0165, 'rubber', 12).tint(rub)); o += [lathe([(.0166, 0), (.0185, .002), (.0166, .004)], 12, 'rubber', 0, False).rot('y', 90).mv(s * (.140 + .012 * k) - .002, .085, .188).tint(rub) for k in range(7)] if not st.lod else []
    o += [pipe(st, [(-.112, .128, .234), (-.132, .20, .206), (-.136, .255, .222), (-.136, .292, .300), (-.136, .322, .348)], .0085, .03, 'metal', 8).tint(blk), rod(st, (-.128, .330, .352), (-.150, .240, .388), .012, 'rubber', 10).tint(rub), casing(st, .016, .024, 'metal', 14, False, 0).rot('y', -90).tint(blk).mv(-.092, .128, .234)]
    o += [pipe(st, [(-.09, .100, .200), (-.128, .070, .172), (-.132, -.02, .160), (-.130, -.055, .172)], .0070, .03, 'metal', 7).tint(blk), bx(st, .056, .026, .010, .003, 'rubber').tint(rub).mv(-.142, -.062, .178)]
    o += [pipe(st, [(.120, -.040, .168), (.128, .02, .196), (.126, .085, .222), (.128, .160, .262), (.130, .205, .272)], .0072, .03, 'stpaint', 7).tint(sil * 1.1), rod(st, (.118, -.046, .168), (.176, -.046, .168), .0110, 'rubber', 10).tint(rub), bx(st, .050, .036, .010, .003, 'rubber').rot('x', 10).tint(rub).mv(.150, .212, .280), rod(st, (.09, .085, .222), (.130, .085, .222), .010, 'steel', 8)]
    lean = 4.; o += [pipe(st, [(.085, .115, .180), (.150, .125, .085), (.195, .140, .004 - .195 * math.sin(math.radians(lean)) + .012)], .0085, .03, 'metal', 8).tint(blk), bx(st, .050, .034, .006, .002, 'metal').rot('y', lean).tint(blk).mv(.200, .143, .005 - .200 * math.sin(math.radians(lean)) + .001), rod(st, (.120, .20, .150), (.150, .125, .095), .003, 'steel', 5)]; o += [pipe(st, [(s * .075, .205, .165), (s * .080, .32, .140), (s * .110, .44, .150)], .0085, .03, 'metal', 7).tint(blk) for s in (-1, 1)]
    # ---- use: chips on the wing tips and the tail, scuffed silencer
    q += [chips(st, sd, [(-.262, .176), (-.150, .186), (-.075, .205)], 40, (.0012, .007), .007, 41, cs=('#4a1512', '#2c1c1a', '#8a7a70'), clip=S1), chips(st, sd, [(-.250, .56), (-.205, .44), (-.192, .36), (-.202, .28)], 22, (.0010, .004), .004, 42, cs=('#4a1512', '#2c1c1a', '#8a7a70'), clip=S1), chips(st, fT, [(.60, .03), (.84, .02)], 16, (.0010, .004), .012, 43, cs=('#4a1512', '#2c1c1a'), clip=To)]
    p = join(o) + both(join([a for a in q if a is not None]))
    # road dust is brown and dull, thickest low down and behind the wheels
    v = p.v; n = vnoise(v, 6, 77, 3); f = np.clip((1 - sstep(.12, .42, v[:, 2] + .07 * n)) * .55 + .45 * np.exp(-((np.hypot(v[:, 1] - yf - .33, v[:, 2] - .30)) / .15) ** 2) + .40 * np.exp(-((np.hypot(v[:, 1] - .90, v[:, 2] - .50)) / .16) ** 2), 0, .7) * (verts_of(p, 'stpaint') | verts_of(p, pl_) | verts_of(p, 'metal') | verts_of(p, 'rubber')); p = p.cp(c=p.c + (lin('#5b4e40' if not H else '#4a3c2c') * (1 if not H else .8) - p.c) * (f * (.46 if not H else 1.))[:, None]); p = dull(st, p, .72 if not H else .85)
    p = p.rot('y', lean if not H else lean + 1.5)
    if H: p = p + ivy(st, [(.30, .75, 0), (.18, .66, .35), (.08, .50, .74), (-.05, .15, .72), (-.06, -.12, .62), (-.05, -.25, 1.0)], 33, .005, 60, .06) + tuft(st, .42, 60, .26, 34).sc(1, 2., 1)
    return fin(st, lacquered(st, p), 33, .007, (0, 0), 1.)
def steer(p, deg, y0=-.290, z0=.955, dy=.230, dz=.335):
    """turn a front end round its sloping head tube, which passes (0, y0, z0) and falls dy forward per dz"""
    t = nz(A3([0, dy, dz], float)); th = math.radians(deg); K_ = A3([[0, -t[2], t[1]], [t[2], 0, -t[0]], [-t[1], t[0], 0]]); M = np.eye(3) + math.sin(th) * K_ + (1 - math.cos(th)) * K_ @ K_; c = A3([0, y0, z0]); return p.cp(v=(p.v - c) @ M.T + c)
# ------------------------------------------------------------------ bicycle
def tubej(st, a, b, r, m='stpaint', n=11):
    """frame tube with rings close to both ends, so that rust can sit at the joints"""
    a, b = A3(a, float), A3(b, float); t = (A3([0, .04, .08, .14, .24, .5, .76, .86, .92, .96, 1]), A3([0, .12, .5, .88, 1]), A3([0, 1.]))[st.lod]; return wire(a + (b - a) * t[:, None], r, st.n(n, 5), m)
@asset('Bicycle', 'Vehicles', 'จักรยาน')
def bicycle(st):
    """What the photographs show (Commons: a black roadster square from the side, measured from its 1.24 m wheelbase; an old brown one in front of a wooden house in Chiang Khan; riders on Thai country roads with wire basket and round lamp)
    1 gentleman's roadster: level top tube 0.77 m up, thin tubes, steep 68 degree head, saddle 1.0 m, tyres 0.66 m across and only 4 cm wide
    2 fork blades that bend forward at the end; long mudguards, the front one reaching low behind the wheel, both with thin stays
    3 chrome handlebar swept back to dark grips at 1.0 m, rod brakes, bell, big round lamp on a bracket
    4 brown leather saddle with coil springs, little leather tool bag in the corner of the frame
    5 open chain on a big cut-out chain wheel, cranks with block pedals
    6 black tube carrier with a padded vinyl seat, struts to the axle; double stand folded out, red reflector, bottle dynamo
    7 wire basket in front of the bar
    8 paint black gone grey-brown with rust at every joint, dust on the lower half"""
    H = st.k == 'H'; g = RG(51); blk = paint(st, '#1d1e20', '#2d2620'); ch = 'stchrome'; o, w = [], []; R, yf, yr = .33, -.62, .62; T = lambda a, b, r=.012, m=ch, c=(1, 1, 1), n=10: rod(st, a, b, r, m, n).tint(c); F = lambda a, b, r=.0143: tubej(st, a, b, r).tint(blk); red = lin('#7a1a18')
    h0, h1, bb, lug, ax, ra = (A3(v) for v in ([0, -.335, .795], [0, -.397, .628], [0, .095, .255], [0, .316, .778], [0, yf, R], [0, yr, R])); J = [h0, h1, bb, lug, ra, ax]
    # ---- frame with lugs
    o += [F(h0 + (h0 - h1) * .05, h1, .0175), F(lug, h0 + [0, -.008, -.026], .0140), F(h1 + [0, .010, .030], bb + [0, -.012, .012], .0155), F(bb, lug + [0, .006, .014], .0145), T(lug, A3([0, .382, .930]), .0125), rod(st, bb - [.036, 0, 0], bb + [.036, 0, 0], .0225, 'stpaint', 14).tint(blk)]
    for q, d, r in ((h0 + [0, -.008, -.026], (0, 1, 0), .0185), (h1 + [0, .010, .030], (0, .78, -.62), .0195), (lug, (0, -1, 0), .0185), (bb, (0, .39, .92), .0195)): d = nz(A3(d, float)); o.append(rod(st, q, q + d * .036, r, 'stpaint', 12).tint(blk))
    for s in (-1, 1):
        a = A3([s * .058, yr, R]); o += [F(lug + [s * .016, .012, -.020], a + [0, -.012, .022], .0078), F(bb + [s * .022, .030, .006], a + [0, -.030, -.004], .0092), bx(st, .005, .060, .034, .002, 'stpaint').tint(blk).mv(*(a + [0, -.005, .004])), lathe([(.004, 0), (.011, 0), (.011, .008), (.005, .010), (.005, .016)], 8, 'steel', 0, False).rot('y', 90 * s).mv(*(a + [s * .003, 0, 0]))]
    # ---- front end
    fr = []; cr = h1 + [0, -.010, -.022]
    for s in (-1, 1): fr += [wire(catmull([cr + [s * .034, 0, 0], cr + [s * .046, -.018, -.055], cr + [s * .050, -.082, -.170], ax + [s * .052, .070, .062], ax + [s * .052, 0, 0]], 5 >> (st.lod > 0)), [(.0125 - .0055 * k) for k in np.linspace(0, 1, len(catmull([(0, 0, 0)] * 5, 5 >> (st.lod > 0))))], st.n(10, 5), 'stpaint').tint(blk), lathe([(.004, 0), (.011, 0), (.011, .008), (.005, .010), (.005, .016)], 8, 'steel', 0, False).rot('y', 90 * s).mv(*(ax + [s * .056, 0, 0]))]
    fr += [bx(st, .100, .032, .024, .007, 'stpaint').tint(blk).mv(*cr), T(h1 + [0, -.002, -.005], h1 + [0, .003, .010], .021, ch), T(h0 + (h0 - h1) * .05, h0 + (h0 - h1) * .14, .020, ch), rod(st, ax - [.055, 0, 0], ax + [.055, 0, 0], .005, 'steel', 7)]
    whl = lambda hub, sd=0: mcwheel(st, R, .041, R - .036, hub, .098, 36, 0, seed=sd, rim=(.004, .009)); fr += [whl(.017).mv(*ax), cycfender(st, R + .030, .056, -27, 99, 'stpaint', blk).mv(*ax)]
    stay = lambda c, a, s, r_=R + .026, x=.027: T(c + [s * .056, 0, 0], c + [s * x, r_ * math.cos(math.radians(a)), r_ * math.sin(math.radians(a))], .0024, 'steel', (.5, .48, .45), 5); fr += [stay(ax, a, s) for s in (-1, 1) for a in (-12, 22)]
    hb = A3([0, -.281, .950]); fr += [T(h0, hb, .0125), T(hb + [0, .004, -.030], hb + [0, -.014, .012], .0165), pipe(st, [hb + A3(v) for v in ((-.300, .165, .030), (-.262, .045, .050), (-.170, -.030, .038), (-.075, -.040, .012), (0, -.012, 0), (.075, -.040, .012), (.170, -.030, .038), (.262, .045, .050), (.300, .165, .030))], .0110, .05, ch, 9)]
    for s in (-1, 1): e = hb + [s * .300, .165, .030]; d = nz(A3([-s * .038, -.120, .020])); fr += [lathe([(.012, 0), (.0175, .003), (.0165, .010), (.0145, .060), (.0165, .108), (.0125, .114)], max(9, st.n(14)), 'rubber', 0, False).tint(lin('#5a2c20') * 4 if not H else (1, 1, 1)).T(M4(frame(d), e - d * .004)), pipe(st, [hb + [s * .268, .090, .018], hb + [s * .235, .020, .010], hb + [s * .120, -.034, -.008], hb + [s * .030, -.026, -.026]], .0036, .03, ch, 6), pipe(st, [hb + [s * .255, .020, .020], hb + [s * .272, .040, -.004], hb + [s * .294, .130, -.012]], .0048, .02, ch, 6)]
    fr += [T(hb + [.024, -.030, -.024], cr + [.022, -.016, -.010], .0028, n=6), pipe(st, [cr + [-.040, -.012, -.055], cr + [-.040, -.040, -.012], cr + [.040, -.040, -.012], cr + [.040, -.012, -.055]], .0034, .015, ch, 6)] + [bx(st, .008, .048, .012, .002, 'rubber').rot('x', 65).mv(*(cr + [s * .034, -.004, -.070])) for s in (-1, 1)]
    fr += [headlamp(st, .052, .095, (1, 1, 1), ch, dead=H, n=26).mv(0, hb[1] - .165, hb[2] + .004), pipe(st, [hb + [0, .002, -.095], hb + [0, -.075, -.092], hb + [0, -.118, -.052]], .0065, .02, 'metal', 7).tint(blk), bell(st).mv(-.125, hb[1] - .036, hb[2] + .036), T(hb + [-.125, -.036, .024], hb + [-.125, -.036, .040], .008, n=8)]
    wc = A3([.10, .10, .10]) if not H else lin('#4a3222'); fr += [wirebasket(st, (-.165, -.735, .165, -.475), (-.125, -.700, .125, -.500), .935, .725, 'metal', wc, .024, .0012)] + [T((s * .06, -.355, .872), (s * .06, -.480, .880), .004, 'steel', wc, 6) for s in (-1, 1)] + [T((s * .10, -.512, .727), ax + [s * .062, .006, .010], .0036, 'steel', wc, 6) for s in (-1, 1)]
    if H and st.lod < 2: t = np.linspace(0, 2 * pi, 20)[:-1]; fr += [ball(st, .015, 'cloth', 8).tint(lin(('#a8701c', '#9a7a24', '#a39c86')[i % 3])).mv(.075 * math.sin(a), -.742, .860 + .085 * math.cos(a)) for i, a in enumerate(t)]
    o.append(steer(join(fr), 9 if not H else 27, h0[1], h0[2], .371, 1.))
    # ---- rear wheel, mudguard, chain, cranks
    f = .02 if H else 0; k = whl(.021, 2); o.append((squash(k, R, f, 1.8).mv(0, 0, -f) if f else k).mv(*ra)); o.append(cycfender(st, R + .030, .058, 14, 186, 'stpaint', blk).mv(*ra)); o += [stay(ra, a, s, x=.028) for s in (-1, 1) for a in (40, 64)]
    o += [chainring(st, .092, 46, 6).mv(.044, bb[1], bb[2]), pedals(st, -14, .165, .074).mv(*bb), lathe([(.030, -.002), (.034, 0), (.030, .002), (.012, .002)], max(9, st.n(20)), 'steel', 0, False).rot('y', 90).mv(.044, yr, R)]; o.append(chain(st, (bb[1], bb[2]), .092, (yr, R), .034, .044, c=(.11, .08, .06)) if not H else chain(st, (bb[1], bb[2]), .092, (bb[1] + .38, bb[2] - .03), .02, .044, c=(.16, .08, .05)))
    # ---- saddle, tool bag
    lea = lin('#331c13') if not H else lin('#2f251f'); o.append(oldsaddle(st, lea).rot('x', -4 if not H else -14).mv(0, .386, .944)); bg = soft(st, .046, .105, .150, .010, .018, 'plastic').tint(lea * .9) + soft(st, .050, .110, .060, .010, .016, 'plastic').tint(lea * 1.15).mv(0, 0, .050) + (join([bx(st, .053, .012, .070, .003, 'plastic').tint(lea * .55).mv(0, y, .035) for y in (-.030, .030)] + [bx(st, .056, .014, .012, .002, 'steel').mv(0, y, .012) for y in (-.030, .030)]) if st.lod < 2 else Part()); o.append(bg.rot('x', 4).mv(0, .200, .672))
    # ---- carrier with a pad
    zc = .752; lp = [(s * x, y, zc) for s, x, y in ((1, .030, .345), (1, .068, .400), (1, .070, .730), (1, .040, .772), (-1, .040, .772), (-1, .070, .730), (-1, .068, .400), (-1, .030, .345))]; o.append(pipe(st, lp, .0062, .025, 'stpaint', 8).tint(blk)); o += [rod(st, (-.069, y, zc), (.069, y, zc), .0045, 'stpaint', 7).tint(blk) for y in np.linspace(.43, .72, (5, 4, 2)[st.lod])] + [rod(st, (x, .40, zc), (x, .770, zc), .0040, 'stpaint', 6).tint(blk) for x in (-.024, .024)]
    o += [F((s * .069, .655, zc), (s * .064, yr + .006, R + .020), .0052) for s in (-1, 1)] + [F((s * .030, .345, zc), lug + [s * .016, .020, -.018], .0052) for s in (-1, 1)]; J += [(s * .069, .655, zc) for s in (-1, 1)]; pad = soft(st, .150, .270, .034, .012, .022, 'plastic'); o.append(pad.tint(lin('#401615') if not H else lin('#35261f')).mv(0, .560, zc + .023)); o += [bx(st, .156, .020, .040, .004, 'rubber').mv(0, y, zc + .021) for y in (.470, .650)] if st.lod < 2 else []
    # ---- double stand, dynamo, reflector
    for s in (-1, 1): o.append(pipe(st, [(s * .060, yr, R - .020), (s * .150, .716, .012), (s * .152, .690, .0075), (s * .152, .500, .0075), (s * .148, .474, .012), (s * .060, yr - .012, R - .028)], .0092, .02, 'stpaint', 8).tint(blk))
    o.append(rod(st, (-.105, .550, .150), (.105, .550, .150), .0075, 'stpaint', 7).tint(blk)); o += [cyl(.0165, .0165, .062, max(8, st.n(14)), .004, 'metal').tint(blk * 1.6).rot('x', 14).mv(-.052, .540, .545), rod(st, (-.050, .553, .605), (-.047, .558, .628), .0085, 'steel', 9), rod(st, (-.052, .50, .572), (-.034, .468, .556), .005, 'steel', 6)] if st.lod < 2 else []
    b = math.radians(28); o.append((lathe([(.022, 0), (.022, .006), (.019, .008)], max(9, st.n(16)), ch, 0, False) + ball(st, .0185, 'lens', 12, .45).tint((.55, .02, .015) if not H else (.15, .02, .015)).mv(0, 0, .006)).rot('x', -90 + 28).mv(0, yr + (R + .032) * math.cos(b), R + (R + .032) * math.sin(b)))
    p = join(o); p = rustat(st, dull(st, p, .46 if not H else .75, seed=2), J, .055, k=.8, seed=1); rm = verts_of(p, 'stchrome') | verts_of(p, 'metal'); rr_ = np.minimum(*[np.abs(np.hypot(p.v[:, 1] - y, p.v[:, 2] - R) - (R - .040)) for y in (yf, yr)]); q = np.clip(np.exp(-(rr_ / .020) ** 2) * (.30 + .9 * vnoise(p.v, 16, 21, 4)), 0, .75) * rm; p = p.cp(c=p.c + (lin('#6e4c33') - p.c) * q[:, None]); p = rustat(st, p, J + [cr, (0, .665, zc), (0, .40, zc)], .040, '#5a3826', 'stpaint', .75 if not H else 1., 3); v = p.v; n = vnoise(v, 7, 61, 3); q = np.clip((1 - sstep(.08, .50, v[:, 2] + .08 * n)) * .5 + .10 * (n > .1), 0, .6) * (verts_of(p, 'stpaint') | verts_of(p, 'rubber')); p = p.cp(c=p.c + (lin('#6a5c4c' if not H else '#4a3c2c') - p.c) * (q * .5)[:, None])
    if H: p = p.rot('z', 0) + ivy(st, [(-.1, .5, 0), (0, .5, .3), (.02, .3, .55), (0, -.1, .72), (.03, -.38, .85)], 7, .005, 60, .06) + tuft(st, .25, 40, .28, 5).sc(1, 2.6, 1)
    return fin(st, p, 9, .004 if H else 0, (0, 0), 1.)
# ------------------------------------------------------------------ provincial bus
def fanseat(st, c, w=.86):
    """double seat of a country bus: vinyl on a tube frame, hand rail over the back; faces -y, stands on z = 0; one step coarser than the bus, it stands behind dark glass"""
    st = copy.copy(st); st.lod = min(st.lod + 1, 2) if st.lod < 2 else 2
    p = join([soft(st, w * .49, .42, .11, .030, .05, 'plastic').tint(c).mv(s * w * .25, 0, .40) + soft(st, w * .48, .085, .50, .030, .06, 'plastic').rot('x', -9).tint(c * 1.06).mv(s * w * .25, .24, .70) for s in (-1, 1)]) if st.lod < 2 else bx(st, w, .42, .10, 0, 'plastic').tint(c).mv(0, 0, .40) + bx(st, w, .08, .52, 0, 'plastic').tint(c).mv(0, .24, .70)
    return p if st.lod == 2 else p + pipe(st, [(-w / 2, .27, .42), (-w / 2, .33, .98), (w / 2, .33, .98), (w / 2, .27, .42)], .012, .06, 'stchrome', 7) + join([rod(st, (s * w * .42, y, 0), (s * w * .42, y, .36), .012, 'steel', 6) for s in (-1, 1) for y in (-.15, .17)])
def roundbundle(st, L, r, seed, m='cloth'):
    """tarpaulin bundle tied with rope, lying along y on z = 0"""
    g = RG(seed); n, k = max(5, 15 >> st.lod), max(8, st.n(22)); t = np.linspace(-1, 1, n); a = np.arange(k) * 2 * pi / k; R_ = r * (1 - np.abs(t) ** 5 * .55) * (1 - .10 * np.exp(-((np.abs(t) - .45) / .10) ** 2)); P = np.stack([np.stack([R_[i] * 1.35 * cos(a), np.full(k, t[i] * L / 2), r * .72 + R_[i] * .80 * sin(a)], 1) for i in range(n)]); P = P + vnoise(P.reshape(-1, 3), 5, seed, 3).reshape(n, k)[..., None] * [.03, .02, .03]; P[..., 2] = np.maximum(P[..., 2], .004); q = agree(grid(P, m, wv=True), P - P.mean(1, keepdims=True)) + agree(ngon(P[0], m), (0, -1., 0)) + agree(ngon(P[-1], m), (0, 1., 0))
    return q + join([wire(np.c_[r * 1.35 * .93 * cos(a), np.full(k, y * L / 2), np.maximum(r * .72 + r * .80 * .93 * sin(a), .008)], .007, 5, 'cloth', closed=True).tint(lin('#8d7a58')) for y in (-.45, .45)])
@asset('OldBus', 'Vehicles', 'รถเมล์เก่า')
def oldbus(st):
    """What the photographs show (Commons: bus in Chiang Mai with the two towns in yellow on the glass, plate 10-; Chiang Saen bus outside; red buses in Chiang Rai 1-3; Buriram-Satuek bus from the side)
    1 the country fan bus: a body of bare stainless sheet built by hand on a truck chassis, 9.5 m long, 2.3 m wide, a good 3 m high
    2 front door ahead of the front wheel and always open, second door behind the rear wheel, both on the kerb side
    3 bays 0.72 m wide: small dark window with round corners above, tall one with a sash bar below, most sashes pushed up
    4 band under the windows: dark green with yellow edge lines, light green and white stripes; three chrome mouldings above, ribs on the skirt
    5 front: tall two-pane windscreen in black rubber, tinted top with the two towns in yellow, white and red band, green nose with a mesh grille, square lamp and round lamp on each side, yellow plate
    6 back: big window with a yellow line and white words, chrome boxes with three lamps each, yellow plate, dented steel corners, ladder bent over the roof
    7 rack of pipe over the rear half, with bundles; big mirrors on arms; amber marker lamps on the front of the roof
    8 inside: blue vinyl double seats, ceiling fans, rails, driver on the right
    9 the steel is dull and streaked brown, the skirts carry red-grey road dust, corners are bent"""
    H = st.k == 'H'; g = RG(61); dk = A3([.022, .022, .024]); G1 = paint(st, '#2a5342', '#273a30'); G2 = paint(st, '#55914c', '#4d6040'); WH = paint(st, '#d9d8cc', '#8c8776'); YL = paint(st, '#d0b02c', '#7d6c38'); RD = paint(st, '#a5352f', '#5f2620'); GN = paint(st, '#52765f', '#2f4a35'); SS_ = A3([.78, .78, .76]) if not H else A3([.60, .54, .46]); al = A3([.80, .80, .79]) if not H else A3([.55, .50, .44]); cream = lin('#8d8874') if not H else lin('#6b6452'); o = []; tg = lambda t: t[st.lod]; sm = 'stpolish'; ch = 'stchrome'
    W, yF, yB, rF, rR = 1.15, -4.69, 4.62, .26, .22; ya, yb, R = -3.02, 2.22, .50; up = .10; Rb = R - up; zf, zC, Ra = .93, 2.74, .565; D1, D2 = (-4.27, -3.62), (2.88, 3.52)          # up: the body stands higher on its springs, everything below is built in body heights
    # ---- one curve runs round the body: u = way from the middle of the front, counter-clockwise seen from above; +x is the kerb side
    a = np.linspace(0, pi / 2, 13)[1:]; hx = np.r_[np.linspace(0, W - rF, 9), W - rF + rF * sin(a), np.full(20, W), W - rR + rR * cos(a), np.linspace(W - rR, 0, 9)[1:]]; y1, y2 = yF + .05 + rF, yB - .04 - rR; hy = np.r_[yF + .05 * np.linspace(0, 1, 9) ** 2, y1 - rF * cos(a), np.linspace(y1, y2, 21)[1:], y2 + rR * sin(a), yB - .04 * np.linspace(1, 0, 9)[1:] ** 2]; hs = np.r_[0, np.cumsum(np.hypot(np.diff(hx), np.diff(hy)))]; U1 = hs[-1]
    def P(u, z, off=0.):
        u = (np.asarray(u, float) + U1) % (2 * U1) - U1; s = np.where(u < 0, -1., 1.); q = np.abs(u); x, y = np.interp(q, hs, hx), np.interp(q, hs, hy); e = .035; tx, ty = np.interp(np.minimum(q + e, U1), hs, hx) - np.interp(np.maximum(q - e, 0), hs, hx), np.interp(np.minimum(q + e, U1), hs, hy) - np.interp(np.maximum(q - e, 0), hs, hy); L = np.hypot(tx, ty); nx, ny = ty / L, -tx / L; nx, ny = np.where(q < e, 0., nx), np.where(q < e, -1., ny); nx, ny = np.where(q > U1 - e, 0., nx), np.where(q > U1 - e, 1., ny)
        t = np.clip(z - 1.45, 0, 1.6) / 1.2; w = np.clip(.95 - z, 0, .6) / .5; l = np.clip(-ny, 0, 1) ** 2 * .12 * t + np.clip(ny, 0, 1) ** 2 * .19 * t ** 1.1 + nx ** 2 * (.045 * t ** 1.5 + .035 * w ** 2); k = off - l; return np.stack([(x + nx * k) * s, y + ny * k, np.broadcast_to(z, np.shape(x)) * 1.], -1)
    S = lambda off=0.: (lambda u, z: P(u, z, off)); uy = lambda y, s=1: s * float(np.interp(y, hy[8:42], hs[8:42])); uc, ur = uy(y1 + .03), uy(y2 - .03); rect = lambda a, b, c, d, r=0.: poly([(a, c), (b, c), (b, d), (a, d)], r)
    def paintz(p, bands):
        """colour by height: list of (upper edge, colour)"""
        z = p.v[:, 2]; c = p.c.copy(); e = -9
        for t, k in bands: w = (z > e) & (z <= t); c[w] = k; e = t
        return p.cp(c=c)
    def strips(fn, u0, u1, bands, m='stpaint', k=.16):
        """painted bands with hard edges: list of (z0, z1, colour) between u0 and u1"""
        n = max(2, int((u1 - u0) / k) >> st.lod) + 1; u = np.linspace(u0, u1, n); u = np.unique(np.r_[u, [x for c in (uc, 2 * U1 - ur, ur, -uc, -ur) for x in c + np.linspace(-.42, .02, 9) * np.sign(c if abs(c) < U1 else -1) * (1 if abs(c) == uc else -1) if u0 < x < u1]]) if st.lod < 2 else u; q = []
        for a_, b_, c in bands: g_ = np.stack([fn(u, np.full(len(u), z)) for z in ((a_, b_) if b_ - a_ < .05 or st.lod else (a_, (a_ + b_) / 2, b_))]); q.append(agree(grid(g_, m, np.stack([np.tile(u, (len(g_), 1)), np.linspace(a_, b_, len(g_))[:, None] * np.ones(len(u))], -1)), np.broadcast_to(surfn(fn, np.c_[u, np.full(len(u), (a_ + b_) / 2)])[None], g_.shape)).tint(c))
        return join(q)
    lines = (1.055, 1.075, 1.175, 1.245, 1.305, 1.375, 1.395); side_ = [(1.055, G1), (1.075, YL), (1.175, G1), (1.245, WH), (1.305, G2), (1.375, G1), (1.395, YL), (9, G1)]; vs_ = sum(([z - .001, z + .001] for z in lines), [])
    runs = [(uc, uy(D1[0])), (uy(D1[1]), uy(D2[0])), (uy(D2[1]), U1 + U1 - ur - .0), (-uy(y2 - .03), -uc)]; runs[2] = (uy(D2[1]), 2 * U1 - ur)      # band sections between the doors, round the back
    # ---- lower walls: ribbed steel skirt with wheel openings, band, mouldings
    arch_ = lambda yw, s: [(uy(yw + Ra * math.cos(t), s), .41 + Ra * math.sin(t)) for t in np.linspace(pi + .02, -.02, 24)]
    def skirt(u0, u1, z0=.40, z1=.925, wheel=None):
        if wheel is None: ol = [(u0, z0), (u1, z0), (u1, z1), (u0, z1)]
        else: s = np.sign(u0); A = arch_(wheel, s); A = A if s > 0 else A[::-1]; ol = [(u0, z0)] + [(A[0][0], z0)] + A + [(A[-1][0], z0), (u1, z0), (u1, z1), (u0, z1)]
        return panel(st, S(), ol, h=.10, m=sm, d=.02, back='metal' if st.lod == 0 else None, bc=dk * 4).tint(SS_ * (.92 + .14 * g.random()))
    cuts = [(uc, uy(D1[0]) - .004, None), (uy(D1[1]) + .004, uy(-2.30), ya), (uy(-2.292), uy(-.36), None), (uy(-.352), uy(1.56), None), (uy(1.568), uy(D2[0]) - .004, yb), (uy(D2[1]) + .004, ur, None)]; cutl = [(uy(-2.30, -1), -uc, ya), (uy(-.36, -1), uy(-2.292, -1), None), (uy(1.56, -1), uy(-.352, -1), None), (uy(2.84, -1), uy(1.568, -1), yb), (-ur, uy(2.848, -1), None)]
    o += [skirt(a_, b_, .40, .925, w) for a_, b_, w in cuts + cutl if b_ - a_ > .02]
    def flutes(z):                                                                # half-round mouldings side by side: the polished skirt; they stop at doors and wheel openings
        q = []; h = lambda y: math.sqrt(max((Ra + .012) ** 2 - (z - .41) ** 2, 0))
        for s, stops in ((1, [(-9, D1[1] + .01), (ya - h(ya), ya + h(ya)), (yb - h(yb), yb + h(yb)), (D2[0] - .01, D2[1] + .01)]), (-1, [(ya - h(ya), ya + h(ya)), (yb - h(yb), yb + h(yb))])):
            e_ = [y1 + .02] + [v for ab in stops for v in ab] + [y2 - .02]; e_ = e_[2:] if s > 0 else e_
            q += [(s, a_, b_) for a_, b_ in zip(e_[::2], e_[1::2]) if b_ - a_ > .03]
        return q
    fz = tg((np.arange(.432, .905, .0465), (.48, .60, .72, .84), ())); fr_ = tg((.0135, .016, 0)); arcf = np.linspace(0, pi, tg((6, 4, 2)))
    for z in fz:
        for s, a_, b_ in flutes(z): u_ = np.linspace(uy(a_, s), uy(b_, s), max(2, int((b_ - a_) / .9) + 1)); Q = np.stack([P(u_, np.full(len(u_), z - fr_ * math.cos(t)), .0005 + fr_ * .72 * math.sin(t)) for t in arcf]); o.append(agree(grid(Q, sm), np.broadcast_to(surfn(S(), np.c_[u_, np.full(len(u_), z)])[None], Q.shape)).tint(SS_ * (1.02 + .05 * g.normal())))
    for a_, b_ in runs:
        for i, (c_, d_) in enumerate(((a_, b_),) if b_ - a_ < 3 else ((a_, (a_ + b_) / 2 - .002), ((a_ + b_) / 2 + .002, b_))): o.append(strips(S(), c_, d_, [(z0_, z1_, k_) for z0_, (z1_, k_) in zip((1.0,) + lines, side_[:-1] + [(1.44, G1)])]))
        n = max(4, int((b_ - a_) / .16) >> st.lod); u_ = np.linspace(a_, b_, n); o += [panel(st, S(-.004), rect(a_, b_, .915, 1.01), h=.14, m=sm, d=.02).tint(SS_ * .8), panel(st, S(-.004), rect(a_, b_, 1.43, 1.55), h=.14, m=sm, d=.02).tint(SS_ * .8)] + [wire(P(u_, np.full(n, z), .003), r, tg((7, 4, 3)), ch).tint(SS_) for z, r in tg((((.945, .011), (.980, .011), (1.462, .012), (1.497, .012), (1.530, .010)), ((.96, .015), (1.497, .016)), ((1.497, .02),)))]
    GT = A3([.16, .19, .20]) if not H else A3([.35, .38, .34])                # the shared clear glass is milky: old bus windows look dark from outside
    # ---- window walls
    zs0, zs1, zu0, zu1 = 1.575, 2.165, 2.235, 2.505; bays = [(-3.59, D2[0] - .02, 1, 9), (-3.42, 4.34, -1, 11)]; drawn = {(1, 2), (1, 6), (1, 7), (-1, 1), (-1, 4), (-1, 8), (-1, 9)}; gone = lambda: H and g.random() < .45
    def baywall(y0, y1_, s, n, pre=0., post=0.):
        ys = np.linspace(y0, y1_, n + 1); B = []; ho = []
        for a_, b_ in zip(ys[:-1], ys[1:]):
            u0, u1 = sorted((uy(a_, s), uy(b_, s))); ho.append(rect(u0 + .050, u1 - .050, zu0, zu1, .065)); B.append((u0 + .028, u1 - .028))
        u0, u1 = sorted((uy(y0 - pre, s), uy(y1_ + post, s))); B.sort(); kw = dict(h=.13, m=sm, d=.035, back='stpaint' if st.lod < 2 else None, bc=cream); q = [panel(st, S(), ol, hs, **kw).tint(SS_) for ol, hs in ((rect(u0, u1, 1.55, zs0), ()), (rect(u0, u1, zs1, zC), ho))]
        q += [panel(st, S(), rect(a_, b_, zs0, zs1), **kw).tint(SS_) for a_, b_ in zip([u0] + [b[1] for b in B], [b[0] for b in B] + [u1]) if b_ - a_ > .004]          # posts of their own: a wall in one piece lost them between the holes
        for i, (a_, b_) in enumerate(B):
            zm = (zs0 + zs1) / 2 + .02; up = g.random() < .30; dim = g.random() < .6; fr = lambda c_, d_, k: panel(st, S(k), rect(a_ - .004, b_ + .004, c_, d_), [rect(a_ + .020, b_ - .020, c_ + .020, d_ - .020, .012)], h=.3, d=.014, b=.0025, m='steel' if not H else 'metal').tint(al) if st.lod < 2 else Part(); gl_ = lambda c_, d_, k, dk_=0: panel(st, S(k), rect(a_ + .015, b_ - .015, c_ + .015, d_ - .015), h=.4, d=.004, b=.0005, m='glass', back='glass').tint(A3([1.5, 1.75, 1.6])) if dk_ else panel(st, S(k), rect(a_ + .015, b_ - .015, c_ + .015, d_ - .015), h=.4, d=.004, b=.0005, m='crystal', back='crystal').tint(GT)
            q += [fr(zs0, zm + .010, -.012), gl_(zs0, zm + .010, -.018, dim)] if not gone() else [fr(zs0, zm + .010, -.012)]
            if not up: q += [fr(zm - .010, zs1, -.030)] + ([gl_(zm - .010, zs1, -.036, 1)] if not gone() else [])
            elif st.lod < 2: q += [fr(zs0 + .06 + .05 * g.random(), zm + .06, -.030)]
            ou = rect(a_ + .022, b_ - .022, zu0, zu1, .065); q += [seal(st, S(), ou, .0075, -.001)] if st.lod < 2 else []; q += [panel(st, S(-.012), rect(a_ + .015, b_ - .015, zu0 - .006, zu1 + .006), h=.4, d=.004, b=.0005, m='glass')] if not (H and g.random() < .25) else []
        if st.lod == 0: q += [turn(st, [(.0055, 0), (.0045, .0022), (.0006, .003)], 5, 'steel', 0).rot('y', 90 * s).mv(*P(uy(y, s), z, 0.)) for y in ys for z in np.arange(1.62, 2.70, .175)]
        return q
    o += baywall(*bays[0], .03, .02) + baywall(*bays[1], .04, .05)
    # driver's window, windows behind the rear door, posts
    def bigwin(u0, u1, z0, z1, wall, bar=True, slide=True):
        ho = rect(u0, u1, z0, z1, .05); q = [panel(st, S(), wall, [ho], h=.13, m=sm, d=.035, back='stpaint' if st.lod < 2 else None, bc=cream).tint(SS_), seal(st, S(), ho, .010, -.001)]; q += [panel(st, S(-.014), rect(u0 - .008, u1 + .008, z0 - .008, z1 + .008), h=.3, d=.004, b=.0005, m='crystal', back='crystal').tint(GT)] if not gone() else []
        return q + ([wire(P(np.full(2, (u0 + u1) / 2), A3([z0, z1]), -.008), .012, 4, 'steel').tint(al), wire(P(np.linspace(u0, u1, 3), np.full(3, z1 - .28), -.008), .010, 4, 'steel').tint(al)] if bar and st.lod < 2 else [])
    o += bigwin(uy(D2[1]) + .06, uy(4.28), 1.60, 2.50, rect(uy(D2[1]) + .002, ur, 1.55, zC))
    for d0, d1 in (D1, D2): o.append(panel(st, S(), rect(uy(d0), uy(d1), 2.44, zC), h=.13, m=sm, d=.035, back='stpaint', bc=cream).tint(SS_))
    o.append(panel(st, S(), rect(uc, uy(D1[0]) - .002, 1.55, zC), h=.13, m=sm, d=.035).tint(SS_)); o += bigwin(uy(-3.56, -1), uy(-4.28, -1), 1.60, 2.50, rect(uy(-3.464, -1), -uc, 1.55, zC))
    # ---- front: windscreen, bands, nose, bumper
    zw0, zw1 = 1.40, 2.615; ws = poly([(-1.02, zw0), (1.02, zw0), (.985, zw1), (-.985, zw1)], .10, 6); o.append(panel(st, S(), rect(-uc, uc, 1.355, zC), [ws], h=.12, us=(-1.05, -.95, .95, 1.05), m='stpaint', d=.04, back='stpaint' if st.lod < 2 else None, bc=cream).tint(WH)); o.append(seal(st, S(), ws, .019, .002))
    if H and st.lod < 2: a = np.linspace(0, 2 * pi, 25)[:-1]; hole = [np.c_[-.52 + .30 * (1 + .30 * g.normal(size=24).clip(-1, 1)) * cos(a), 1.88 + .24 * (1 + .30 * g.normal(size=24).clip(-1, 1)) * sin(a)]]
    else: hole = []
    o.append(panel(st, S(-.012), poly([(-1.03, zw0 - .01), (1.03, zw0 - .01), (.995, 2.30), (-.995, 2.30)], .02), hole, h=.16, d=.005, b=.0005, m='crystal', back='crystal').tint(GT)); o.append(panel(st, S(-.012), poly([(-.995, 2.298), (.995, 2.298), (.99, zw1 + .012), (-.99, zw1 + .012)], .03), h=.16, d=.005, b=.0005, m='glass')); o.append(wire(P(np.zeros(5), np.linspace(zw0, zw1, 5), -.004), .019, tg((6, 4, 4)), 'rubber'))
    ye = lin('#e8c22a') if not H else lin('#8a7630'); wd = lambda key, u, z, h, c=ye, k=-.010, n=8: mark_on(st, S(k), 'A:' + key, u, z, h=h, c=c, n=n); o += [wd('cm', -.50, 2.500, .150), wd('CMAI', -.50, 2.368, .055), wd('lpn', .50, 2.500, .150), wd('LPN', .50, 2.368, .055)]
    if st.lod < 2: brd = bx(st, .95, .006, .115, .001, 'stpaint').tint(lin('#1d3c86') if not H else lin('#3a4358')) + mark(st, 'A:stops', w=.88, c=lin('#f0eee6')).mv(0, -.005, 0); o.append(brd.rot('x', -8).mv(-.40, yF + .085, 1.475)); o.append(mark(st, 'P:st_tax', w=.10).mv(.90, yF + .075, 1.49)); o.append(mark(st, 'P:st_round', w=.13).mv(.72, yF + .075, 1.50))
    fr_ = [(1.045, GN), (1.055, SS_), (1.245, RD), (1.262, SS_), (9, WH)]; vf = (1.044, 1.046, 1.054, 1.056, 1.244, 1.246, 1.261, 1.263); gr = poly([(-.43, .775), (.43, .775), (.45, .955), (-.45, .955)], .03); lampo = lambda s, k=0.: [(s * u, z) for u, z in poly([(.545 - k, .775 - k), (1.06 + k, .775 - k), (1.06 + k, .975 + k), (.545 - k, .975 + k)], .03)]
    o += [panel(st, S(), rect(-uc, uc, .66, 1.049), [gr] + [lampo(s) for s in (-1, 1)], h=.10, m='stpaint', d=.06).tint(GN), strips(S(), -uc, uc, [(1.049, 1.250, RD), (1.250, 1.356, WH)], k=.10)] + [wire(P(np.linspace(-uc, uc, tg((41, 17, 7))), np.full(tg((41, 17, 7)), z), .002), .0065, tg((6, 4, 3)), ch).tint(SS_) for z in (1.049, 1.250)]; o.append(panel(st, S(-.055), rect(-1.09, 1.09, .75, .99), h=.3, d=.004, m='rubber'))
    msh = lin('#b9a63a') * .55 if not H else lin('#4a4024')
    def lattice(u0, u1, z0, z1, k, off, n):
        if st.lod: return Part()
        o_ = []; h = z1 - z0
        for s in (-1, 1):
            for c in np.arange(u0 - h, u1 + h, k): a_, b_ = (c, z0), (c + s * h, z1); q = A3([a_, b_]); q = q if s > 0 else q; t = np.clip((np.array([u0, u1]) - a_[0]) / (b_[0] - a_[0]), 0, 1); t0, t1 = max(0, t.min()), min(1, t.max()); \
                o_.append(wire(P(*(q[0] + (q[1] - q[0]) * A3([[t0], [t1]])).T, off), .0032, 3, 'metal', cap=False)) if t1 - t0 > .02 else None
        return join(o_).tint(msh)
    o.append(lattice(-.44, .44, .772, .958, .032, -.016, 0)); o.append(seal(st, S(), gr, .009, .002, ch, c=SS_)); o += [wire(P(np.linspace(-.44, .44, 5), np.full(5, .865), -.008), .009, 6, ch).tint(SS_)]
    o.append((lathe([(.062, 0), (.062, .010), (.054, .014), (.050, .008), (.0005, .008)], max(9, st.n(22)), ch, 0, False)).rot('x', 90).mv(0, yF + .002, 1.15)) if st.lod < 2 else None
    for s in (-1, 1):
        dead = H and s > 0; o.append(panel(st, S(-.010), lampo(s, .012), [[(s * u, z) for u, z in rect(.735, 1.035, .800, .950, .015)], [(s * .640 + .072 * math.cos(t), .875 + .072 * math.sin(t)) for t in np.linspace(0, 2 * pi, max(10, st.n(28)) + 1)[:-1]]], h=.10, d=.03, b=.004, m=ch).tint(SS_ * .9)); o.append(seal(st, S(), lampo(s), .007, .001, ch, c=SS_))
        k = sorted((s * .735, s * 1.035)); ln = panel(st, S(-.016), rect(k[0] - .004, k[1] + .004, .796, .954, .01), h=.08, d=.012, b=.002, m='stlamp' if not dead else 'rubber'); o.append(reuv(ln, 'stlamp', LAMP['rect'], k[0], k[1], .80, .95).tint((1.0, .98, .90)))
        q0 = P(s * .640, .875, -.026); o.append(roundlamp(st, .072, .016).tint((1.0, .98, .90)).rot('z', s * math.degrees(.05)).mv(*q0) if not dead else Part())
        k = sorted((s * 1.075, s * 1.195)); o.append(panel(st, S(.004), rect(k[0], k[1], .775, .975, .012), h=.05, d=.02, b=.006, m='lens').tint((.95, .22, .015) if not H else (.22, .07, .01)))
    bz = spl([.28, .36, .44, .60, .66, .70], [.030, .060, .085, .090, .075, .0]); dn_ = lambda u, z: .016 * np.exp(-((u - .62) / .16) ** 2 - ((z - .50) / .09) ** 2) + .012 * np.exp(-((u + .93) / .12) ** 2 - ((z - .56) / .08) ** 2) + .007 * np.exp(-((u + .30) / .10) ** 2 - ((z - .44) / .05) ** 2); bum = lambda u, z: P(u, z, bz(z) - dn_(np.asarray(u, float), np.asarray(z, float)) * (1 if st.lod == 0 else 0)); hb = poly([(-.78, .475), (.78, .475), (.80, .565), (-.80, .565)], .035); o += [panel(st, bum, [(-uc - .12, .415), (uc + .12, .415), (uc + .12, .645), (-uc - .12, .645)], [hb], h=.06, d=.05, m='stpaint').tint(GN), strips(bum, -uc - .12, uc + .12, [(.30, .345, G1 * .5), (.345, .385, G1 * .5), (.385, .415, G1 * .5)], k=.06), strips(bum, -uc - .12, uc + .12, [(.645, .67, SS_), (.67, .698, SS_)], ch, .06)]; o.append(panel(st, lambda u, z: P(u, z, bz(z) - .04), rect(-.83, .83, .45, .59), h=.3, d=.004, m='rubber')); n = max(5, 25 >> st.lod); o.append(wire(P(np.linspace(-uc - .1, uc + .1, n), np.full(n, .665), .078), .014, tg((7, 5, 3)), ch).tint(SS_))
    if st.lod == 0: o += [wire(P(np.linspace(-.80, .80, 9), np.full(9, z), .070), .0035, 4, 'metal').tint(msh) for z in np.linspace(.485, .555, 5)]
    pl = join([bx(st, .42, .008, .185, .001, 'metal').tint((.8, .8, .78)), mark(st, 'P:plate_b', w=.40).mv(0, -.0052, 0)] + [bolt(st, .007, .004).rot('x', 90).mv(s * .12, -.005, .076) for s in (-1, 1)]); o.append(pl.rot('y', 0 if not H else -9).mv(0, yF - .098, .535))
    # chips, wipers, mirrors, marker lamps
    o += [chips(st, S(), [(-1.0, .70), (0, .69), (1.0, .70)], 22, (.004, .018), .02, 5, cs=RUST), chips(st, bum, [(-1.1, .40), (0, .38), (1.1, .40)], 34, (.004, .022), .03, 6, cs=RUST), chips(st, bum, [(.35, .52), (.62, .50), (.95, .56)], 40, (.003, .020), .035, 16, cs=('#a59c90', '#8d857a', '#d9d8cc')), chips(st, bum, [(-1.10, .60), (-.93, .56), (-.70, .60)], 30, (.003, .018), .03, 17, cs=('#a59c90', '#6b4128', '#d9d8cc')), *[pin(st, bum, [(u0_, z0_), (u0_ + .5 * l_, z0_ + .006), (u0_ + l_, z0_ - .004)], .0035, lin(c_), .0010) for u0_, z0_, l_, c_ in ((.28, .625, .34, '#a59c90'), (.40, .605, .52, '#8d857a'), (-1.05, .625, .30, '#a59c90'), (-.62, .435, .44, '#6f685c'), (.55, .425, .50, '#8d857a'))], chips(st, S(), [(-1.0, 1.36), (1.0, 1.36)], 16, (.003, .012), .008, 7, cs=RUST)]
    for s in (-1, 1):
        a_, b_ = P(s * .20, 1.39, .030), P(s * .20 + .34 * s * -1 * -1, 1.80, .034); o += [rod(st, P(s * .20, 1.375, 0), P(s * .20, 1.375, .045), .016, 'rubber', 8), wire(A3([a_, (a_ + b_) / 2 + [0, -.012, 0], b_]), .0075, 5, 'rubber')] if st.lod < 2 else []; c_, d_ = P(s * .36, 1.52, .012), P(s * .70, 2.02, .012); o.append(slab(np.stack([np.stack([c_, d_]), np.stack([c_, d_]) + [s * .022, 0, -.016]]), .010, 'rubber')) if st.lod < 2 else None
        xm = 1.335; top, bot = P(s * uc, 2.42, 0), P(s * uc, 1.62, 0); mr = [pipe(st, [top, (s * 1.30, yF - .02, 2.44), (s * 1.31, yF - .06, 2.36), (s * 1.31, yF - .06, 1.70), (s * 1.28, yF - .02, 1.60), bot], .0125, .06, 'metal', 7).tint(dk * 2)]; m1 = soft(st, .195, .075, .40, .020, .045, 'plastic').tint(dk * 1.6) + pillow(rr(.165, .365, .03, 3), .002, ch, 1).rot('z', 180).mv(0, .036, 0); mr += [m1.rot('z', s * -14).mv(s * 1.27, yF - .03, 2.10), (lathe([(.002, -.05), (.06, -.042), (.088, -.012), (.090, 0), (.084, .003), (.0005, .010)], max(10, st.n(20)), 'plastic', 0, False).tint(dk * 1.6).rot('x', -90)).rot('z', s * -14).mv(s * 1.27, yF - .05, 1.78)]; mr = join(mr); o.append(mr if not (H and s > 0) else mr.mv(-top[0], -top[1], -top[2]).rot('y', 40).rot('z', -20).mv(*top))
    # ---- back: window, lamps, boot, corners, ladder, exhaust
    um = U1; zb0, zb1 = 1.66, 2.54; bw = poly([(um - .93, zb0), (um + .93, zb0), (um + .87, zb1), (um - .87, zb1)], .13, 6); o.append(panel(st, S(), rect(ur, 2 * U1 - ur, 1.55, zC), [bw], h=.12, m=sm, d=.04, back='stpaint' if st.lod < 2 else None, bc=cream).tint(SS_)); o.append(seal(st, S(), bw, .020, .003)); fr2 = poly([(um - .985, zb0 - .055), (um + .985, zb0 - .055), (um + .925, zb1 + .055), (um - .925, zb1 + .055)], .17, 6); o.append(seal(st, S(), fr2, .009, .0, 'stpaint', c=YL)); o.append(panel(st, S(-.014), poly([(um - .94, zb0 - .01), (um + .94, zb0 - .01), (um + .88, zb1 + .01), (um - .88, zb1 + .01)], .10), h=.16, d=.005, b=.0005, m='crystal', back='crystal').tint(GT)) if not H else None; o.append(wire(P(np.full(4, um), np.linspace(zb0, zb1, 4), -.002), .018, 5, 'rubber'))
    ww = lin('#e6e4da') if not H else lin('#8d897b'); o += [mark_on(st, S(-.010), 'A:cm', um - .44, 2.42, h=.125, c=ww), mark_on(st, S(-.010), 'A:lpn', um + .44, 2.42, h=.125, c=ww), mark_on(st, S(-.010), 'P:st_doi', um + .72, 1.80, w=.16), mark_on(st, S(-.010), 'P:st_round', um + .64, 2.12, w=.22)] if not H else []
    o.append(panel(st, S(), rect(ur, um - .42, .56, .925), h=.12, m=sm, d=.03).tint(SS_ * .9)); o.append(panel(st, S(), rect(um + .42, 2 * U1 - ur, .56, .925), h=.12, m=sm, d=.03).tint(SS_ * 1.02)); o.append(panel(st, S(-.004), rect(um - .412, um + .412, .50, .925), h=.12, m=sm, d=.03).tint(SS_ * .8)); cb = spl([.36, .42, .58, .64], [.025, .055, .060, .010])
    for a_, b_ in ((ur - .16, um - .43), (um + .43, 2 * U1 - ur + .16)): bf = lambda u, z: P(u, z, cb(z) + .012 * np.sin(u * 9 + z * 6)); o.append(panel(st, bf, poly([(a_, .40), (b_, .40), (b_, .64), (a_, .64)], .03), h=.05, m=sm, d=.05).tint(SS_ * 1.05)); n = max(4, 14 >> st.lod); o.append(wire(bf(np.linspace(a_ + .02, b_ - .02, n), np.full(n, .635)), .007, 5, 'stpaint').tint(G2))
    o += [rod(st, P(um - .41 + .82 * k, .52, .008), P(um - .41 + .82 * k, .91, .008), .009, 'steel', 6) for k in (0, 1)] + [bx(st, .10, .03, .045, .006, 'steel').mv(*P(um - .30, .80, .012)), bx(st, .035, .02, .09, .004, 'steel').mv(*P(um - .37, .88, .012))] if st.lod < 2 else []
    o.append(pl.rot('z', 180).rot('y', 0 if not H else 12).mv(0, yB + .020, .585)); o.append(lathe([(.03, 0), (.045, .012), (.045, .10), (.03, .112)], max(9, st.n(14)), ch, 0).rot('y', 90).mv(-.056, yB + .045, .715)); o += [mark_on(st, S(.0025), 'A:seats', uy(3.97), 1.115, w=.40, c=WH), *[mark_on(st, S(.0022), 'A:' + k_, uy(y_, s_), 1.118, h=h_, c=c_) for s_ in (-1, 1) for k_, y_, h_, c_ in (('cm', -1.70 * s_ - .1, .084, YL), ('lpn', -1.70 * s_ - .1 + .52 * s_, .080, YL), ('busno', -1.70 * s_ - .1 + 1.0 * s_, .056, WH))], mark_on(st, S(-.002), 'P:st_silk', um + .62, .80, w=.20)]
    for s in (-1, 1):
        c0 = um + s * .73; bo = lambda k=0.: rect(c0 - .215 - k, c0 + .215 + k, 1.150 - k, 1.300 + k, .06 + k); o += [panel(st, S(.060), bo(.006), [bo(-.016)], h=.10, d=.062, b=.008, m=ch).tint(SS_), panel(st, S(.042), bo(-.010), h=.2, d=.004, m='rubber')]
        for i, c in enumerate(((.95, .22, .015), (.50, .012, .010), (.95, .22, .015))): e = c0 + (-.130 + .130 * i); o.append(panel(st, lambda u, z, e=e: P(u, z, .052 + .010 * (1 - ((u - e) / .062) ** 2)), rect(e - .059, e + .059, 1.170, 1.280, .012), h=.03, d=.02, b=.003, m='lens').tint(A3(c) * (1 if not H else .25)))
        o.append(panel(st, S(.004), [(um + s * .60 - .05, .70), (um + s * .60 + .05, .70), (um + s * .60, .79)], h=.2, d=.004, m='lens').tint((.45, .02, .015)))
    roofz = lambda x, y: zC + .25 * (1 - np.clip(np.abs(x) / (W - .05), 0, 1) ** 2.8)
    for x in (.42, .78): q = [P(U1 - x, 1.40, .03), P(U1 - x, 1.42, .10), P(U1 - x, 2.0, .11), (x - (.03 if x > .5 else -.03), yB - .10, 2.92), (x - .06, yB - .42, 3.09), (x - .06, yB - .60, 3.08)]; o.append(pipe(st, q, .0135, .06, 'metal', 8).tint(lin('#a49f92') if not H else lin('#5a4438')))
    o += [rod(st, P(U1 - .42, z, .11) + [0, -.0, 0], P(U1 - .78, z, .11), .010, 'metal', 7).tint(lin('#a49f92') if not H else lin('#5a4438')) for z in (1.55, 1.83, 2.11, 2.39)] + [rod(st, (.43, yB - .13, 2.72), (.76, yB - .13, 2.72), .010, 'metal', 7)]
    o += [lathe([(.036, 0), (.040, .002), (.040, .30), (.033, .30), (.033, .06), (.002, .05)], max(9, st.n(16)), 'steel', 0, False).rot('x', 90).mv(-.72, yB + .06, .36).tint(dk * 8)]
    # ---- roof
    k = tg((150, 60, 30)); uu = np.unique(np.r_[np.linspace(0, uc, tg((14, 7, 4))), np.linspace(uc, ur, tg((26, 9, 5))), np.linspace(ur, U1, tg((14, 7, 4)))]); uu = np.r_[uu, 2 * U1 - uu[::-1][1:-1]]; ring = P(uu, np.full(len(uu), zC)); ring = P(uu, np.full(len(uu), zC), .010); sp = np.c_[0 * ring[:, 0], np.clip(ring[:, 1], -4.17, 4.07), 0 * ring[:, 0]]; F_ = A3(tg(((1, .990, .970, .935, .88, .80, .68, .52, .32, 0), (1, .97, .89, .72, .4, 0), (1, .9, .5, 0)))); rows = np.stack([np.r_['1', sp[:, :2] + (ring - sp)[:, :2] * f, np.full((len(uu), 1), zC + .25 * (1 - f ** 2.8))] for f in F_])
    if H: d_ = np.exp(-((rows[..., 1] - .9) / .8) ** 2 - ((rows[..., 0] + .2) / .6) ** 2); rows[..., 2] -= .13 * d_
    rf = agree(grid(rows, 'stpaint', wv=True), np.broadcast_to((0, 0, 1.), rows.shape)); v = rf.v; n_ = vnoise(v, 1.1, 14, 3); rf = rf.tint((lin('#b3aa92') if not H else lin('#6f6856')) * (1 + .16 * n_)[:, None] * (1 - .20 * np.clip(vnoise(v * [3, .5, 1], 2, 15, 3), 0, 1))[:, None]); o.append(rf); ul = np.linspace(-uc - .02, uc + .02, tg((41, 17, 7))); rl = P(ul, np.full(len(ul), zC), .010); sl = np.c_[0 * ul, np.clip(rl[:, 1], -4.17, 4.07), 0 * ul]; rl = np.stack([np.r_['1', sl[:, :2] + (rl - sl)[:, :2] * f, np.full((len(ul), 1), zC + .25 * (1 - f ** 2.8) + .0025)] for f in ((1.002, .985, .962, .935) if not st.lod else (1.002, .935))]); o.append(agree(grid(rl, 'stpaint', wv=True), np.broadcast_to((0, -.3, 1.), rl.shape)).tint(RD)); ce = rows * [1, 1, 0] + [0, 0, 1.] * (rows[..., 2:] - .045); o.append(agree(grid(ce, 'stpaint', wv=True), np.broadcast_to((0, 0, -1.), rows.shape)).tint(cream)) if st.lod < 2 else None
    n = len(uu); o.append(wire(np.stack([*P(uu, np.full(n, zC - .008), .012).T], 1), .014, tg((7, 4, 3)), 'stpaint', closed=True).tint(YL))
    if st.lod < 2: fs = np.linspace(-1, 1, tg((25, 11, 3))); xs = np.sign(fs) * (1 - (1 - np.abs(fs)) ** 1.8) * (W - .052); o += [wire(np.c_[xs, np.full(len(xs), y), roofz(xs, y) + .001 - (.13 * np.exp(-((y - .9) / .8) ** 2 - ((xs + .2) / .6) ** 2) if H else 0)], .0075, 5, 'stpaint').tint(lin('#a39a82') if not H else lin('#625b4a')) for y in np.arange(-3.72, 4.1, .92)]
    o += [(lathe([(.030, 0), (.034, .004), (.030, .040), (.018, .060), (.0005, .066)], max(8, st.n(14)), 'lens', 0, False).tint((.80, .20, .015) if not H else (.2, .06, .01)) + lathe([(.042, 0), (.042, .010), (.030, .012)], max(8, st.n(14)), 'rubber', 0, False)).mv(x, -4.32, roofz(abs(x), 0) - .055) for x in (-.82, -.32, .32, .82)] if st.lod < 2 else []
    # rack with its load
    rkc = lin('#a49f92') if not H else lin('#5a4030'); y0, y9 = -.65, 4.00; X_ = .93; rk = [pipe(st, [(-X_, y9, z), (-X_, y0 + .1, z), (-X_ + .1, y0, z), (X_ - .1, y0, z), (X_, y0 + .1, z), (X_, y9, z)], .0135, .08, 'metal', 8) for z in (3.03, 3.13, 3.23)[(0 if st.lod == 0 else 1):]]; ps = np.linspace(y0 + .12, y9, tg((7, 5, 3))); rk += [rod(st, (s * X_, y, float(roofz(X_, 0)) - .01), (s * X_, y, 3.235), .0125, 'metal', 7) for s in (-1, 1) for y in ps] + [rod(st, (-X_, y, 3.02), (X_, y, 3.02), .012, 'metal', 6) for y in np.linspace(y0 + .1, y9, tg((13, 6, 0)))] + [rod(st, (x, y0, 3.025), (x, y9, 3.025), .010, 'metal', 6) for x in tg(((-.55, -.18, .18, .55), (-.3, .3), ()))]
    if st.lod < 2: rk += [rod(st, (-X_, y9, z), (.36, y9, z), .012, 'metal', 6) for z in (3.03, 3.13, 3.23)]
    rk = join(rk).tint(rkc); o.append(rk if not H else rk.rot('y', 1.6).mv(0, 0, -.035)); ld = [roundbundle(st, 1.25, .20, 5).tint(lin('#2c5f86') if not H else lin('#4a5250')).rot('z', 90).mv(-.05, .55, 3.035), roundbundle(st, 1.0, .17, 8).tint(lin('#6b6a4a')).mv(-.45, 1.95, 3.035), tyre2(st, .42, .22, .25).rot('y', 90).mv(.35, 2.95, 3.15)]; o += ld if not H else [ld[2].mv(0, 0, -.03)]
    # ---- inside: floor, wheel boxes, doors, seats, fans, driver's place
    fl = []; fo = lambda x0, x1, a_, b_, z, t=.04: bx(st, x1 - x0, b_ - a_, t, .003, 'metal').tint(lin('#57534b') if not H else lin('#3f382e')).mv((x0 + x1) / 2, (a_ + b_) / 2, z - t / 2); ix = W - .065; fl += [fo(-ix, .50, -4.34, 4.32, zf), fo(.50, ix, D1[1], D2[0], zf), fo(.50, ix, D2[1], 4.32, zf)]
    for d0, d1 in (D1, D2): fl += [fo(.78, ix + .03, d0, d1, .50), fo(.62, .80, d0, d1, .72)] + [bx(st, .006, d1 - d0, h_, .001, 'metal').tint(dk * 6).mv(x, (d0 + d1) / 2, z) for x, z, h_ in ((.785, .61, .22), (.625, .825, .22), (.50, .90, .10))] + [bx(st, .70, .006, .50, .001, 'metal').tint(dk * 6).mv(.80, y, .70) for y in (d0 - .004, d1 + .004)] + [rod(st, (ix - .02, d0 + .04, 1.02), (ix - .02, d0 + .04, 2.02), .015, ch, 8), rod(st, (.58, d1 - .03, zf), (.58, d1 - .03, 2.55), .016, ch, 8)]
    for i, (d0, d1) in enumerate((D1, D2)):                                     # folding doors pushed open against the step well
        for j in (0, 1): lf = panel(st, lambda y, z: np.stack([0 * y, y, z], -1), rect(0, .30, .52, 2.42, .01), [rect(.045, .255, 1.35, 2.30, .05)], h=.2, d=.025, b=.004, m='stpaint', back='stpaint', bc=cream).tint(G1) + seal(st, lambda y, z: np.stack([0 * y, y, z], -1), rect(.045, .255, 1.35, 2.30, .05), .008, 0.) + panel(st, lambda y, z: np.stack([0 * y - .010, y, z], -1), rect(.04, .26, 1.345, 2.305), h=.4, d=.004, m='crystal', back='crystal').tint(GT); o.append(lf.rot('z', -78 + (150 if j else 0) * 0).mv(ix - .02 - (.31 * j), d1 - .050 - .035 * (j % 2), 0) if not (H and i == 0 and j == 0) else lf.rot('z', -40).rot('x', 5).mv(ix, d1 - .05, -.02))
    sc = lin('#1d3f68') if not H else lin('#35424f'); ys = np.linspace(-2.87, 2.45, 8); seat = fanseat(st, sc); so = []
    for y in ys: so.append(seat.mv(-.64, y, zf)); so.append(seat.mv(.64, y, zf)) if y < 2.3 else None
    so += [seat.mv(-.64, 3.25, zf), fanseat(st, sc, 1.9).mv(0, 3.94, zf)]
    if H: so = [q if g.random() > .25 else q.rot('x', 14).rot('y', 9 * g.normal()).mv(0, .05, -.10) for q in so[:-1]] + so[-1:]
    o += so + fl; o += [pipe(st, [(s * .34, -3.42, 2.72), (s * .34, 4.0, 2.72)], .014, 0, ch, 7) for s in (-1, 1)] if st.lod < 2 else []
    for y in tg(((-2.2, .1, 2.5), (-2.2, .1, 2.5), ())):
        fan = lathe([(.05, 0), (.055, -.02), (.055, -.09), (.03, -.11), (.0005, -.112)], max(9, st.n(14)), 'plastic', 0, False).tint(lin('#9fb0a8')) + join([ringt(st, .17 * k_, .0028, ch, 22, 4).mv(0, 0, -.16 + .05 * (1 - k_)) for k_ in (1., .72, .42)] + [wire(A3([(.17 * cos(a), .17 * sin(a), -.16), (.06 * cos(a), .06 * sin(a), -.10)]), .002, 3, ch) for a in np.arange(12) * pi / 6] + [slab(np.stack([np.stack([[.02, -.02, -.125], [.15, -.055, -.115]]), np.stack([[.02, .02, -.14], [.15, .055, -.145]])]), .002, 'plastic').rot('z', b).tint(lin('#4a7a8a')) for b in (0, 120, 240)] if not st.lod else []); o.append(fan.mv(0, y, 2.93 - (.0 if not H else .02)))
    dz = zf - .10; o += [seat.sc(.55, 1, 1).mv(-.64, -3.67, dz), soft(st, .62, 1.0, .34, .05, .10, 'stpaint').tint(cream * .8).mv(.02, -3.72, zf + .17), soft(st, 1.98, .30, .30, .05, .10, 'plastic').tint(dk * 3).mv(-.03, yF + .33, 1.22), bx(st, .42, .10, .16, .01, 'plastic').tint(dk * 2).mv(-.64, yF + .46, 1.40)]; tw = ringt(st, .235, .013, 'rubber', 34, 7) + join([rod(st, (0, 0, -.03), (.23 * math.cos(b), .23 * math.sin(b), 0), .009, 'plastic', 6) for b in (.5, 2.64, 4.71)]) + cyl(.045, .045, .04, 12, .004, 'plastic').mv(0, 0, -.04); o.append(tw.tint(dk * 3).rot('x', 35).mv(-.64, yF + .70, 1.55)); o.append(rod(st, (-.64, yF + .68, 1.52), (-.64, yF + .52, 1.05), .02, 'steel', 7).tint(dk * 2)); o.append(rod(st, (-.22, yF + .95, zf), (-.26, yF + .80, 1.42), .010, 'steel', 7)); o.append(ball(st, .024, 'plastic', 10).tint(dk).mv(-.26, yF + .80, 1.43))
    if st.lod < 2 and not H: a = np.linspace(-pi, pi, 17); o += [ball(st, .013, 'cloth', 7).tint(lin(('#e08a1c', '#e8b32a', '#efe9da')[i % 3])).mv(.0 + .055 * math.sin(t), yF + .20, 2.10 + .13 * math.cos(t)) for i, t in enumerate(a[:-1])] + [rod(st, (0, yF + .20, 2.23), (0, yF + .21, 2.55), .0015, 'cloth', 3)]
    cu = lin('#6e2430') if not H else lin('#3f2a28')                        # curtains, tied back at the posts and at the rear window
    if st.lod < 2:
        for x, y, ax_ in [(-ix - .0, y, 'x') for y in np.linspace(-3.42, 4.34, 12)[1:-1:2]] + [(ix, y, 'x') for y in np.linspace(-3.59, 2.86, 10)[1:-1:2]] + [(x, 4.22, 'y') for x in (-.80, 0., .80)]:
            t = np.linspace(0, 2 * pi, 15)[:-1]; pr = [(0, .055, .030), (.25, .045, .026), (.62, .026, .020), (.80, .040, .026), (.98, .062, .032)]; Q = np.stack([np.stack([b * (1 + .22 * cos(t * 5)) * sin(t), a_ * (1 + .16 * cos(t * 5)) * cos(t), np.full(14, 2.56 - q)], 1) for q, a_, b in pr]); cc = agree(grid(Q, 'cloth', wv=True), Q - Q.mean(1, keepdims=True)).tint(cu * (.8 + .4 * g.random())); o.append((cc if ax_ == 'x' else cc.rot('z', 90)).mv(x - np.sign(x) * .055 if ax_ == 'x' else x, y, 0 if not H else -.05 * g.random()))
    if st.lod < 2:                                                                 # some curtains stay drawn, dark cloth close behind the panes
        for s, (y0_, y1_, _, n_) in ((1, bays[0]), (-1, bays[1])):
            for i in range(n_):
                if (s, i) not in drawn or (H and g.random() < .4): continue
                w_ = (y1_ - y0_) / n_; f0, f1 = (.04, .97) if i % 2 else (.04, .60); y_ = np.linspace(y0_ + w_ * (i + f0), y0_ + w_ * (i + f1), tg((29, 11, 2))); z_ = np.linspace(2.50, 1.60, tg((5, 3, 2))); Q = np.stack([np.stack([s * (ix - .045 - .012 * np.sin((y_ - y_[0]) * 62 + i) * (.6 + .5 * k_)), y_ + .012 * np.sin(k_ * 5 + i), np.full(len(y_), zq)], 1) for k_, zq in enumerate(z_)]); o.append(slab(Q, .003, 'cloth').tint(lin(('#4a2a30', '#2c3f46', '#5a4634')[(i + s) % 3]) * (1 if not H else .6)))
    # ---- chassis and wheels
    d3 = dk * 3; o += [bx(st, .09, 8.7, .20, .006, 'steel').tint(d3).mv(s * .42, 0, .72) for s in (-1, 1)] + [bx(st, .84, .08, .12, .005, 'steel').tint(d3).mv(0, y, .72) for y in (-4.1, -2.0, .2, 1.4, 3.2, 4.2)] + [bx(st, 2.1, 8.85, .02, 0, 'metal').tint(dk * 2).mv(0, .03, zf - .06), rod(st, (-.95, ya, Rb), (.95, ya, Rb), .05, 'steel', 9).tint(d3), rod(st, (-.95, yb, Rb), (.95, yb, Rb), .065, 'steel', 9).tint(d3), ball(st, .21, 'steel', 14).tint(d3).mv(0, yb, Rb), rod(st, (0, yb - .2, Rb + .04), (0, -2.0, .62), .05, 'steel', 9).tint(d3), soft(st, .46, 1.05, .40, .05, .07, 'metal').tint(d3).mv(.72, -.45, .58), soft(st, .50, .62, .34, .03, .04, 'metal').tint(d3 * 1.3).mv(-.72, -.2, .60), pipe(st, [(-.72, yB - .2, .36), (-.72, 3.3, .40), (-.45, 2.8, .62), (-.42, 0, .55)], .034, .15, 'steel', 8).tint(d3)]
    if st.lod < 2: o += [bx(st, .08, 1.25 - .2 * i, .014, .002, 'steel').tint(d3).mv(s * .62, yw, Rb + .10 - .017 * i) for i in range(tg((5, 1, 1))) for s in (-1, 1) for yw in (ya, yb)]
    for yw in (ya, yb):
        for s in (-1, 1):
            t = np.linspace(-.10, pi + .10, 17); r_ = Ra + .004; Q = np.stack([np.stack([np.full(17, x), yw + r_ * cos(t), .41 + r_ * sin(t)], 1) for x in (s * .62, s * (W - .035))]); cp = agree(ngon(Q[0], 'metal'), (s * 1., 0, 0)); o.append((slab(Q, .006, 'metal') + cp + cp.flip().mv(-.004 * s, 0, 0)).tint(d3)); A = A3([(uy(yw + Ra * math.cos(b), s), .41 + Ra * math.sin(b)) for b in np.linspace(-.02, pi + .02, tg((27, 13, 7)))]); o.append(wire(P(A[:, 0], A[:, 1], .003), .013, tg((7, 4, 3)), ch).tint(SS_)); o.append(bx(st, .32 if yw == ya else .50, .012, .36, .003, 'rubber').rot('x', 6).mv(s * (.93 if yw == ya else .85), yw + Ra + .05, .33))
    wc = paint(st, '#b3b1a8', '#5e4536'); wt = tyre2(st, R, .235, .288); fw = wt + steelwheel(st, .288, .235, wc, 8, cap=wc * .8, nuts=8).mv(.0, 0, 0); hubf = lathe([(.115, 0), (.115, .035), (.095, .055), (.0005, .060)], max(9, st.n(18)), 'metal', 0, False).rot('y', 90).tint(wc * .8)
    rim2 = lathe([(.284, .10), (.294, .112), (.276, .10), (.265, .02), (.235, -.045), (.13, -.062), (.125, -.02), (.110, .035), (.090, .055), (.0005, .058)], max(12, st.n(40)), 'metal', 0, False).rot('y', 90).tint(wc) + (arr(loft([(.014, 0), (.014, .018), (.009, .024)], 'poly6', m='steel', r=0).rot('y', 90), None, np.c_[np.full(8, -.058), .165 * cos(np.arange(8) * pi / 4), .165 * sin(np.arange(8) * pi / 4)]) if not st.lod else Part())
    for s in (-1, 1):
        for yw, xs_ in ((ya, (.965,)), (yb, (.965, .700))):
            for j, x in enumerate(xs_):
                w_ = (fw + hubf.mv(.07, 0, 0) if yw == ya else wt + rim2 if j == 0 else wt).rot('x', 37 * (s + j)); sq = (.10 if s > 0 else .05) if yw == ya else .03
                if H: w_ = squash(w_, R, sq).mv(0, 0, -sq)
                w_ = w_ if s > 0 else w_.sc(-1, 1, 1); o.append(w_.rot('z', 0 if yw == yb or not H else -9).mv(s * x, yw, Rb))
    p = join([a for a in o if a is not None]).mv(0, 0, up); wh = ((ya, R), (yb, R)); p = aged(st, p, '#a89f88', .60, 2.6, '#7d6656', wh, .52, 1.15, 'stpaint'); p = aged(st, p, None, 0, 9, '#7d6656', wh, .52, 1.02, sm, 2); p = dull(st, p, .72 if not H else .6, seed=4)
    if H: p = p + ivy(st, [(-1.15, 3.6, .0), (-1.16, 3.4, .9), (-1.14, 3.0, 1.6), (-1.12, 2.4, 2.4), (-1.0, 1.9, 2.96), (-.4, 1.6, 3.08), (.3, 1.2, 3.09)], 3, .010, 40, .10) + ivy(st, [(1.0, -4.72, 0), (.95, -4.80, .7), (.8, -4.72, 1.4), (.5, -4.67, 2.1), (.2, -4.52, 2.9)], 4, .009, 36, .09) + tuft(st, 1.3, 110, .34, 1).sc(1, 3.6, 1)
    if H and st.lod < 2: p = p + ball(st, .045, 'glow', 12).mv(0, -1.0, 2.90)
    return fin(st, lacquered(st, p), 13, .020 if H else 0, (.4, -1.2), 1., W=[(s * .965, yw, R, .13) for s in (-1, 1) for yw in (ya, yb)])
# ------------------------------------------------------------------ food cart
def alupot(st, r, h, lid=True, c=(.86, .86, .85), ears=True):
    """beaten aluminium pot with rolled rim, two ears and a domed lid, on z = 0"""
    c = A3(c) if st.k != 'H' else A3([.42, .38, .33]); n = max(12, st.n(40)); p = lathe([(.002, .004), (r * .86, 0), (r * .95, .008), (r, .030), (r, h - .006), (r * 1.035, h), (r * 1.03, h + .006), (r * .985, h + .002), (r * .97, h - .02), (r * .96, .02), (.002, .014)], n, 'ststeel', 0, False)
    if lid: p += lathe([(r * 1.02, h + .006), (r * 1.015, h + .012), (r * .90, h + .022), (r * .55, h + .046), (r * .2, h + .056), (.002, h + .058)], n, 'ststeel', 0, False) + lathe([(.010, h + .056), (.008, h + .072), (.022, h + .080), (.020, h + .090), (.001, h + .093)], max(8, st.n(14)), 'plastic', 0, False).tint((.03, .03, .03))
    if ears and st.lod < 2: p += join([pipe(st, [(s * r * .99, -.05, h * .74), (s * (r + .035), -.04, h * .78), (s * (r + .035), .04, h * .78), (s * r * .99, .05, h * .74)], .005, .02, 'ststeel', 6) for s in (-1, 1)])
    return p.tint(c)
def bowls(st, r, n, c, k=.016, h=.055):
    """stack of n melamine bowls"""
    b = lathe([(r * .45, 0), (r * .5, .004), (r * .62, .012), (r * .92, h * .72), (r, h), (r * .97, h + .002), (r * .86, h * .72), (r * .5, .016), (.002, .014)], max(10, st.n(26)), 'ceramic', 0, False); return join([b.rot('z', 40 * i).mv(.0015 * math.sin(i * 2.4), .0015 * math.cos(i * 1.7), k * i) for i in range(n if not st.lod else 1)]).tint(c) if st.lod == 0 else (b.sc(1, 1, 1 + n * k / h)).tint(c)
def stool(st, c):
    """the plastic stool of every Thai street kitchen: square seat with a round hole, four hollow legs"""
    s = panel(st, lambda x, y: np.stack([x, y, .44 - .010 * (np.maximum(np.abs(x), np.abs(y)) / .13) ** 6], -1), rr(.255, .255, .045, 4), [[(.020 * cos(a), .020 * sin(a)) for a in np.linspace(0, 2 * pi, 11)[:-1]]], h=.06, m='plastic', d=.028, b=.004, back='plastic')
    for sx in (-1, 1):
        for sy in (-1, 1): t = A3([(0, .44, .036), (.10, .40, .036), (.75, .03, .030), (1, 0, .034)]); P = np.stack([np.stack([[sx * (.118 + .040 * k), sy * (.118 + .040 * k - w), z], [sx * (.120 + .040 * k), sy * (.120 + .040 * k), z], [sx * (.118 + .040 * k - w), sy * (.118 + .040 * k), z]]) for k, z, w in t]); s = s + slab(P, .004, 'plastic')
    if st.lod < 2: s = s + join([slab(np.stack([np.stack([[-.126, .126, z], [.126, .126, z]]) for z in (.235, .275)]), .004, 'plastic').rot('z', a) for a in (0, 90, 180, 270)])
    return s.tint(c)
def boiledchicken(st, c):
    """whole boiled chicken hung up by the neck, top at the origin"""
    n = max(8, st.n(20)); b = lathe([(.002, -.30), (.030, -.292), (.056, -.262), (.070, -.215), (.068, -.170), (.050, -.125), (.028, -.090), (.017, -.060), (.014, -.020), (.010, -.004), (.002, 0)][::-1][::-1], n, 'plastic', 0, False); v = b.v.copy(); v[:, 1] *= .82; v[:, 0] += .010 * np.sin(v[:, 2] * 18); b = b.cp(v=v + normals(b) * (vnoise(v, 24, 5, 3) * .004)[:, None]); d = lambda s: hull(st, [(.0, 0, .020, .019, 2), (.030, .0, .025, .022, 2), (.075, .0, .014, .013, 2), (.105, 0, .0085, .0085, 2), (.115, 0, .012, .010, 2)], 9, 'plastic').rot('x', -118 - 8 * s).mv(s * .036, -.020, -.225); w = lambda s: slab(np.stack([np.stack([[s * .060, .0, -.14], [s * .066, -.022, -.17]]), np.stack([[s * .074, .008, -.185], [s * .078, -.018, -.200]]), np.stack([[s * .066, .012, -.225], [s * .068, -.004, -.228]])]), .016, 'plastic')
    return (b + d(-1) + d(1) + w(-1) + w(1)).tint(c)
def heap(st, w, l, h, n, c, seed, r=(.012, .022), m='plastic'):
    """heap of cooked or raw pieces inside w x l"""
    g = RG(seed); n = n >> (st.lod * 2); q = ball(st, 1., m, 7); o = []
    for i in range(n): a, k = g.random() * 2 * pi, math.sqrt(g.random()); z = h * (1 - k * k) * g.uniform(.3, 1); s = r[0] + (r[1] - r[0]) * g.random(); o.append(q.sc(s * 1.5, s, s * .75).rot('z', g.random() * 180).rot('x', 25 * g.normal()).tint(lin(c[i % len(c)]) * g.uniform(.75, 1.2)).mv(w / 2 * k * cos(a), l / 2 * k * sin(a), z + s * .5))
    return join(o) if o else Part()
@asset('FoodCart', 'Vehicles', 'รถเข็นขายอาหาร')
def foodcart(st):
    """What the photographs show (Commons: Khao man kai vendor Chiang Mai, square from the front, scale from its 0.66 m bicycle wheels; Food cart Yasothon 01 and 02 for ends and roof)
    1 push cart that became a kitchen: box of dull stainless sheet, 1.85 m long, with a counter 0.80 m high and folding wings at both ends
    2 two spoked bicycle wheels in the middle under the box, half hidden by it; T-shaped stands of angle iron at the ends
    3 yellow sign with red words and small pictures of the dishes over the whole length, lit from inside; menu boards at the ends
    4 glass case in the middle with a white strip of words, a lamp and boiled chickens on hooks, tray of fried pieces below
    5 pots and lidded pans on the left, big rice pot on the right, chopping block with cleaver, plates and bowls in stacks, sauces, cucumbers
    6 hand rail in front of the counter, tubes up to the roof of blue tarpaulin, tight in front and tied up behind as shelter for the cook
    7 below and behind: gas bottle, plastic stools, bucket, crate; a cloth flag on a pole at one end
    8 grease and brown runs on the sheet, soot at the burner, dented corners"""
    H = st.k == 'H'; g = RG(71); o = []; tg = lambda t: t[st.lod]; sm = 'ststeel'; ss = A3([.82, .82, .80]) if not H else A3([.58, .50, .42]); fe = lin('#8f8f88') if not H else lin('#5a4030'); dk = A3([.03, .03, .032]); B = lambda *a, m=sm, **k: bx(st, *a, m, **k); flat = lambda f, ol, **k: panel(st, f, ol, m=k.pop('m', sm), **k)
    front = lambda y, k=0.: (lambda u, z: np.stack([u, y + k * np.sin(u * 5 + z * 7), z], -1)); rect = lambda a, b, c, d, r=0.: poly([(a, c), (b, c), (b, d), (a, d)], r); X, Y, zc = .925, .35, .80
    # ---- box: upper skirt, lower box, counter with rolled edge, wings
    for s in (-1, 1): q = flat(front(-Y, .0012), rect(-X, X, .475, .772, .006), h=.10, d=.012, back=sm if st.lod < 2 else None).tint(ss); o.append(q if s < 0 else q.rot('z', 180)); e = flat(front(-X, .001), rect(-Y, Y, .475, .772, .006), h=.12, d=.012).tint(ss * .94); o.append(e.rot('z', 90 * s))
    o += [B(1.62, .44, .16, .006).tint(ss * .8).mv(0, 0, .405), B(1.80, .66, .012, .002, m='steel').tint(dk * 4).mv(0, 0, .480)]; o += [rod(st, (x, -Y - .001, .50), (x, -Y - .001, .75), .0035, 'steel', 5) for x in (-.31, .31)] if st.lod == 0 else []
    def top(x0, x1, w, z): r = [(-w, z - .030), (-w - .004, z - .012), (-w, z - .002), (-w + .010, z), (w - .010, z), (w, z - .002), (w + .004, z - .012), (w, z - .030)]; r = r if not st.lod else [r[0], r[2], r[5], r[7]]; xs = np.linspace(x0, x1, tg((9, 3, 2))); P = np.stack([np.stack([[x, y, z_ - (.0014 * math.sin(x * 9) if 1 < i < len(r) - 2 else 0)] for i, (y, z_) in enumerate(r)]) for x in xs]); return agree(grid(P, sm, wv=True), P - A3([0, 0, z - .06]) * [0, 0, 1] - P * [1, 0, 0]) + agree(ngon(P[0], sm), (-1., 0, 0)) + agree(ngon(P[-1], sm), (1., 0, 0))
    o += [top(-X - .015, X + .015, Y + .025, zc).tint(ss * 1.05), top(-1.19, -X - .020, Y - .01, zc - .012).tint(ss * .95), top(X + .020, 1.13, Y - .01, zc - .012).tint(ss * .95)]; o += [pipe(st, [(s * (X + .005), y, .56), (s * (X + .20), y, zc - .045)], .008, 0, 'steel', 6).tint(fe) for s in (-1, 1) for y in (-.24, .24)] if st.lod < 2 else []
    # rail, posts, push handle, stands
    pl = lin('#9b9c98') if not H else lin('#5e4636'); tb = lambda a, b, r=.0125: rod(st, a, b, r, 'metal', 9).tint(pl); yp = Y + .045; o += [tb((-1.0, -yp, zc + .150), (1.0, -yp, zc + .150), .011)] + [tb((x, -yp, zc - .06), (x, -yp, zc + .150), .009) for x in tg(((-.62, -.31, 0, .31, .62), (-.4, .4), ()))]
    posts = [(-1.0, -yp), (1.0, -yp), (-1.0, yp), (1.0, yp)]; o += [tb((x, y, .46), (x, y, 2.30 if y < 0 else 2.36)) for x, y in posts] + [B(.030, .05, .030, .003, m='steel').tint(fe).mv(x - np.sign(x) * .035, y - np.sign(y) * .012, z) for x, y in posts for z in (.52, .74)]
    o.append(pipe(st, [(X, -.22, .66), (1.28, -.22, .70), (1.28, .22, .70), (X, .22, .66)], .0135, .06, 'metal', 9).tint(pl))
    for x in (-.96, .97): o += [B(.028, .028, .52, .003, m='steel').tint(fe).mv(x, y, .275) for y in (-.27, .27)] + [B(.030, .74, .028, .003, m='steel').tint(fe).mv(x, 0, .016), B(.016, .54, .016, .002, m='steel').tint(fe).mv(x, 0, .20)]
    # wheels
    wh = mcwheel(st, .33, .046, .292, .020, .10, 36, 0, seed=5, rim=(.004, .010))
    for s in (-1, 1): w_ = squash(wh, .33, .05).mv(0, 0, -.05) if H and s < 0 else wh; o.append(w_.rot('z', 90).mv(.04, s * .295, .33)); o += [B(.030, .006, .20, .002, m='steel').tint(fe).mv(.04, s * (.295 + k * .058), .405) for k in (-1, 1)]
    o.append(rod(st, (.04, -.36, .33), (.04, .36, .33), .008, 'steel', 8))
    # ---- sign box, menu boards, roof
    ys, zs0, zs1 = -Y - .13, 1.72, 2.30; al = lin('#6a5a30') if not H else lin('#4a3826'); o += [B(2.34, .10, zs1 - zs0, .004, m='plastic').tint(lin('#c9a531') if not H else lin('#6a5b30')).mv(0, ys, (zs0 + zs1) / 2), mark(st, 'P:ct_sign', w=2.29, h=.54).mv(0, ys - .0525, (zs0 + zs1) / 2)] + [B(2.36, .012, .022, .002, m='steel').tint(al).mv(0, ys - .054, z) for z in (zs0 + .008, zs1 - .008)] + [B(.022, .012, zs1 - zs0, .002, m='steel').tint(al).mv(x, ys - .054, (zs0 + zs1) / 2) for x in (-1.168, 0 if False else -1.168, 1.168)]
    for s in (-1, 1): o += [(B(.80, .05, .50, .004, m='plastic').tint(lin('#cfc9b4') if not H else lin('#6d675a')) + mark(st, 'P:ct_end', w=.66, h=.47).mv(0, -.0265, 0)).rot('z', 90 * s).mv(s * 1.05, .02, 2.04)] + [B(.055, .82, .016, .002, m='steel').tint(al).mv(s * 1.05, .02, 2.04 + k * .252) for k in (-1, 1)]
    n, k = tg(((29, 21), (13, 9), (5, 4))); u, v = np.meshgrid(np.linspace(-1, 1, n), np.linspace(0, 1, k), indexing='ij'); ry, rz = spl([0, .06, .42, .72, 1.0], [-.60, -.54, .06, .55, 1.08]), spl([0, .06, .42, .72, 1.0], [2.30, 2.345, 2.58, 2.40, 2.12]); sag = -.045 * (1 - (np.abs(u * 1.6) % 1 * 2 - 1) ** 2) * np.sin(v * pi) ** .7 - .02 * np.sin(v * 9 + u * 4); tp = np.stack([u * 1.24, ry(v.ravel()).reshape(v.shape), rz(v.ravel()).reshape(v.shape) + sag + (-.05 * np.abs(u) ** 6)], -1); f0 = lambda y: float(np.interp(y, tp[n // 2, :, 1], tp[n // 2, :, 2]))
    if H: tp[..., 2] -= .22 * np.exp(-((u - .35) / .30) ** 2 - ((v - .75) / .25) ** 2) + .05 * vnoise(tp.reshape(-1, 3), 3, 4, 2).reshape(u.shape)
    tc = lin('#2f5f8f') if not H else lin('#46545c'); tp_ = slab(tp, .004, 'cloth').tint(tc); nn = vnoise(tp_.v, 2.2, 9, 3); tp_ = tp_.cp(c=tp_.c * (1 + .22 * nn)[:, None] + (lin('#a9b3b4') - tp_.c) * (np.clip(.22 + .30 * nn, 0, .5) * sstep(2.30, 2.5, tp_.v[:, 2]))[:, None]); o.append(tp_)
    if st.lod < 2: hem = np.r_[tp[:, 0], tp[-1, 1:], tp[::-1, -1][1:], tp[0, ::-1][1:-1]]; o.append(wire(hem, .008, 5, 'cloth', closed=True).tint(tc * .7))
    o += [tb((-1.20, y, z - .035), (1.20, y, z - .035), .011) for y, z in ((.06, 2.535), (-.50, 2.34))] + [tb((-1.15, 1.02, 2.065), (1.15, 1.02, 2.065), .010)] + [tb((s * 1.0, yp, 2.34), (s * 1.10, 1.02, 2.065), .009) for s in (-1, 1)] + [tb((s * 1.0, -yp, 2.30), (s * 1.0, .06, 2.50), .010) for s in (-1, 1)] + [tb((s * 1.0, yp, 2.35), (s * 1.0, .06, 2.50), .010) for s in (-1, 1)]
    o += [wire(A3([(s * 1.12, 1.03, 2.12), (s * 1.17, 1.18, 1.0), (s * 1.18, 1.22, .02)]), .004, 4, 'cloth').tint(lin('#c2592a')) for s in (-1, 1)] if st.lod < 2 else []
    # ---- glass case with lamp, chickens and tray
    cx, cy, cw, cd, z0, z1 = .22, -.12, .60, .34, zc + .004, zc + .85; o += [B(.022, .022, z1 - z0, .003).tint(ss).mv(cx + sx * (cw / 2 - .011), cy + sy * (cd / 2 - .011), (z0 + z1) / 2) for sx in (-1, 1) for sy in (-1, 1)] + [B(cw, .022, .022, .003).tint(ss).mv(cx, cy + sy * (cd / 2 - .011), z) for sy in (-1, 1) for z in (z0 + .012, z1 - .150, z1 - .012)] + [B(.022, cd, .022, .003).tint(ss).mv(cx + sx * (cw / 2 - .011), cy, z) for sx in (-1, 1) for z in (z0 + .012, z1 - .012)] + [B(cw - .03, cd - .03, .008, .002).tint(ss).mv(cx, cy, z) for z in (z1 - .010, z0 + .005)]
    gl = lambda w, zz0, zz1: panel(st, front(0.), rect(-w / 2, w / 2, zz0, zz1), h=.5, d=.004, b=.0005, m='crystal' if not H else 'glass').tint((1, 1, 1) if not H else (2.2, 2.1, 1.8)); o += [gl(cw - .03, z0 + .02, z1 - .15).mv(cx, cy - cd / 2 + .008, 0)] + [gl(cd - .03, z0 + .02, z1 - .02).rot('z', 90 * s).mv(cx + s * (cw / 2 - .008), cy, 0) for s in (-1, 1) if not (H and s > 0)]; o += [B(cw - .03, .006, .130, .001, m='plastic').tint(lin('#dfe5e6') if not H else lin('#6d6f68')).mv(cx, cy - cd / 2 + .006, z1 - .081), mark(st, 'P:ct_safe', w=cw - .045, h=.122).mv(cx, cy - cd / 2 + .002, z1 - .081)]
    o += [rod(st, (cx - .24, cy + .02, z1 - .035), (cx + .24, cy + .02, z1 - .035), .013, 'glowwhite' if not H else 'glow', 8), B(.52, .05, .016, .003, m='steel').tint((.8, .8, .8)).mv(cx, cy + .02, z1 - .018), rod(st, (cx - .28, cy, z1 - .17), (cx + .28, cy, z1 - .17), .006, 'steel', 7)]
    hk = lambda x: pipe(st, [(x, cy - .008, z1 - .165), (x, cy + .008, z1 - .160), (x, cy + .008, z1 - .205), (x, cy - .012, z1 - .225), (x, cy - .012, z1 - .205)], .0024, .006, 'steel', 5) if st.lod < 2 else Part(); hs = (-.19, -.085, .12); o += [hk(cx + x) for x in hs]
    if not H: o += [boiledchicken(st, lin(c)).rot('z', a).mv(cx + x, cy, z1 - .215) for x, a, c in ((-.19, 20, '#d8b476'), (-.085, -35, '#cfa566'), (.12, 5, '#dcbb80'))]
    tray = lambda w, l: panel(st, lambda x, y: np.stack([x, y, .004 + .022 * sstep(.0, .012, np.maximum(np.abs(x) - w / 2 + .014, np.abs(y) - l / 2 + .014))], -1), rr(w, l, .022, 4), h=.03, m=sm, d=.003, b=.001).tint(ss); o += [tray(.26, .24).mv(cx - .14, cy, z0 + .012), tray(.24, .24).mv(cx + .14, cy, z0 + .012)]; o += [heap(st, .20, .18, .05, 44, ('#a35a1f', '#8a4316', '#c07a34'), 3, (.014, .024)).mv(cx - .14, cy, z0 + .020), heap(st, .17, .16, .02, 26, ('#d8bd8c', '#e3cfa4'), 4, (.014, .022)).mv(cx + .14, cy, z0 + .020)] if not H else [heap(st, .20, .2, .02, 30, ('#3a2f20', '#4a3c28', '#2a241a'), 3, (.008, .016)).mv(cx - .14, cy, z0 + .02)]
    # ---- on the counter
    wd = lin('#8a6a44') if not H else lin('#4c4032'); z = zc; o += [cyl(.175, .185, .065, max(12, st.n(34)), .008, 'teakdark').tint(wd / lin('#6b4a30') * .9).mv(-.30, .12, z), slab(np.stack([np.stack([[-.09, 0, 0], [-.09, 0, .085]]), np.stack([[.09, 0, .004], [.09, 0, .092]])]), .004, 'stchrome').rot('x', 86).rot('z', 24).mv(-.32, .06, z + .070), rod(st, (-.235, .115, z + .078), (-.135, .160, z + .080), .012, 'teakdark', 8)]
    o += [alupot(st, .185, .085).mv(-.305, -.17, z + .001) if False else alupot(st, .190, .095, False).mv(-.32, -.185, z), alupot(st, .172, .055).mv(-.32, -.185, z + .097), alupot(st, .235, .17).mv(.76, -.07, z), alupot(st, .13, .20).mv(1.02, .16, z - .012)]
    bl, pk, wt = (lin('#4f86a8'), lin('#c9707c'), lin('#d9d5c8')) if not H else (lin('#3d4f58'), lin('#6a4a48'), lin('#7d776a')); o += [bowls(st, .115, 11, bl, .011, .026).mv(-.60, .17, z), bowls(st, .115, 8, wt, .011, .026).mv(-.61, -.10, z), bowls(st, .070, 9, wt, .017, .050).mv(-.80, .19, z), bowls(st, .070, 6, pk, .017, .050).mv(-.79, .03, z), bowls(st, .045, 12, wt, .011, .025).mv(-.77, -.12, z)]
    bk = lin('#3a8a4a') if not H else lin('#3d4d3a'); o += [wirebasket(st, (-.15, -.11, .15, .11), (-.125, -.09, .125, .09), .085, .0, 'plastic', bk, .022, .0022).mv(-1.04, -.12, z - .010)]; o += [rod(st, (-1.15 + .012 * i, -.20 + .032 * i, z + .030 + .006 * (i % 2)), (-.94 + .010 * i, -.17 + .030 * i, z + .034 + .010 * (i % 3)), .0145, 'plastic', 8).tint(lin(('#4d7a2c', '#5d8a38', '#3f6a26')[i % 3])) for i in range(6)] if not H and st.lod < 2 else []
    if not H and st.lod < 2:                                                   # coriander and spring onion, a bag of plastic bags
        lf = slab(np.stack([np.stack([[-.012, 0, 0], [.012, 0, 0]]), np.stack([[-.016, .020, .006], [.016, .020, .006]]), np.stack([[-.002, .036, .002], [.002, .036, .002]])]), .0012, 'cloth'); m_ = 60 >> st.lod; o.append(arr(lf, rots('z', g.random(m_) * 360) @ rots('x', 30 * g.normal(size=m_)), np.c_[g.normal(size=m_) * .035 - 1.06, g.normal(size=m_) * .030 + .20, z + .010 + g.random(m_) * .045]).tint(lin('#3f7a2c')))
    jar = lambda c, h=.105, r=.036: (lathe([(r * .9, 0), (r, .006), (r, h * .78), (r * .72, h * .9), (r * .72, h)], max(9, st.n(16)), 'plastic', 0).tint(lin(c) if not H else lin(c) * .4) + lathe([(r * .78, h * .92), (r * .78, h * 1.10), (r * .3, h * 1.16), (.002, h * 1.4)], max(9, st.n(14)), 'plastic', 0, False).tint(lin('#b52a22') if not H else lin('#4a2a26')))
    o += [jar(c).mv(.60 + .0 * i if False else .585 + .078 * (i % 2), .16 + .075 * (i // 2), z) for i, c in enumerate(('#7a1d10', '#c98a1c', '#2a1810', '#d9d2c0'))]; o += [cyl(.045, .050, .14, max(9, st.n(18)), .004, 'plastic').tint(lin('#c94f86') if not H else lin('#5a3f48')).mv(.42, .20, z)] + ([rod(st, (.42 + .02 * math.cos(i * 2.4), .20 + .02 * math.sin(i * 2.4), z + .02), (.42 + .055 * math.cos(i * 2.4), .20 + .055 * math.sin(i * 2.4), z + .235 + .02 * (i % 3)), .0028, 'bamboo', 5) for i in range(11)] if st.lod == 0 else [])
    o += [soft(st, .12, .12, .10, .014, .02, 'plastic').tint(lin('#d58aa0') if not H else lin('#6a5458')).mv(-.98, .12, z + .040), slab(catmull(A3([(-.03, -.02, 0), (.0, .0, .03), (.02, .01, .055)]), 3)[:, None] * [1, 1, 1] + A3([(0, -.03, 0), (0, .03, .004)])[None], .001, 'cloth').tint((.9, .9, .88)).mv(-.98, .12, z + .088)] if st.lod < 2 else []
    bot = lathe([(.030, 0), (.034, .004), (.034, .13), (.030, .16), (.013, .195), (.013, .212)], max(9, st.n(16)), 'crystal', 0, False) + cyl(.0145, .0145, .016, 10, .002, 'plastic').tint(lin('#2a6ab0')).mv(0, 0, .208); o.append(bot.mv(-.90, -.22, z))
    o += [slab(np.stack([A3([(.88 + .035 * i, -yp - .012 - .004 * (i % 2), h_), (.88 + .035 * i, -yp + .014 + .004 * (i % 2), h_)])[[0]] * 1. for i in range(6) for h_ in (0,)]) if False else np.stack([np.stack([[.62 + .045 * i, -yp - .014 - .005 * math.sin(i * 2.2), zc + .155 - k_] for k_ in (0, .10, .22)]) for i in range(6)]), .004, 'cloth').tint(lin('#c8b9a0') if not H else lin('#5f5648'))] if st.lod < 2 else []          # wiping cloth on the rail
    # ---- below and behind
    gc = lin('#3f7f86') if not H else lin('#5a4838'); gb = lathe([(.115, 0), (.130, .012), (.128, .035), (.150, .055), (.152, .30), (.140, .36), (.095, .40), (.045, .415), (.030, .418), (.030, .455), (.022, .47), (.0005, .472)], max(12, st.n(32)), 'stpaint', 0, False).tint(gc) + ringt(st, .092, .008, 'stpaint', 26, 6, 25, 335).tint(gc * .8).mv(0, 0, .50) + join([rod(st, (.092 * math.cos(a), .092 * math.sin(a), .50), (.095 * math.cos(a), .095 * math.sin(a), .39), .007, 'stpaint', 5).tint(gc * .8) for a in (.6, 2.4, 3.9, 5.6)]) + ringt(st, .153, .003, 'stpaint', 30, 4).mv(0, 0, .18).tint(gc * .7)
    o.append(gb.mv(.62, .55, 0)); o.append(wire(catmull(A3([(.62, .52, .46), (.66, .42, .50), (.78, .38, .38), (.86, .30, .55), (.90, .20, .74)]), 4), .007, 6, 'rubber').tint(lin('#a8431c'))) if st.lod < 2 else None
    s1, s2 = (lin('#1f56a8'), lin('#b3261f')) if not H else (lin('#3a4a60'), lin('#5f342e')); so = stool(st, s1); o += [so.rot('z', 12).mv(-.42, .78, 0), stool(st, s2).rot('z', -20).mv(-.86, .92, 0) if not H else stool(st, s2).rot('x', 96).rot('z', 30).mv(-.86, .80, .17)]
    bu = lathe([(.115, .004), (.120, 0), (.150, .24), (.160, .248), (.158, .256), (.148, .250), (.116, .012), (.002, .010)], max(12, st.n(30)), 'plastic', 0, False).tint(lin('#c23a2a') if not H else lin('#5a3530')); o += [bu.mv(.14, .70, 0), agree(lathe([(.002, .19), (.139, .19)], max(12, st.n(24)), 'water', 0, False), (0, 0, 1.)).tint((.7, .7, .66)).mv(.14, .70, 0)]; o.append(wirebasket(st, (-.22, -.15, .22, .15), (-.20, -.13, .20, .13), .26, .0, 'plastic', lin('#a33a2c') if not H else lin('#4d3a34'), .036, .004).mv(-.42, 0, .012))
    # flag on a pole at the left end
    fp = catmull(A3([(0, 0), (.02, -.02), (-.01, .02), (.015, -.015), (0, .01)]), 3); k = np.linspace(0, 1, len(fp)); P = np.stack([np.stack([(x - .5) * .34 + 0 * k, fp[:, 1] * (.4 + 1.2 * abs(x - .3)) , 1.62 - 1.10 * k], 1) for x in np.linspace(0, 1, 5)]); s_, t_ = np.meshgrid(np.linspace(0, 1, 5), k, indexing='ij'); fl = agree(grid(P, 'stprint', ruv('P:ct_flag', s_, t_)), np.broadcast_to((0, -1., 0), P.shape)) + agree(grid(P + [0, .002, 0], 'stprint', ruv('P:ct_flag', 1 - s_, t_)), np.broadcast_to((0, 1., 0), P.shape)); o += [fl.rot('z', -62).mv(-1.16, -Y - .10, 0) if not H else fl.rot('y', 9).rot('z', -62).mv(-1.16, -Y - .10, -.10)] + [rod(st, A3([-.18 * .47, .18 * .88, 1.625]) + [-1.16, -Y - .10, 0], A3([.18 * .47, -.18 * .88, 1.625]) + [-1.16, -Y - .10, 0], .008, 'bamboo', 7), wire(A3([(-1.16, -Y - .10, 1.63), (-1.02, -yp, 1.72)]), .003, 4, 'cloth')]
    o.append(wire(catmull(A3([(-.98, yp, 2.30), (-.99, yp + .02, 1.6), (-.96, yp - .02, 1.0), (-.90, .30, .62), (-1.05, .60, .06), (-1.15, 1.0, .010), (-1.05, 1.15, .010)]), 5), .005, 5, 'rubber').tint(dk)) if st.lod < 2 else None
    p = join([a for a in o if a is not None]); p = aged(st, p, None, 0, 9, '#6b5a42', (), .16, .60, sm, 2); v = p.v; n_ = vnoise(v, 6, 21, 3); gr = np.clip(np.exp(-((v[:, 0] - .8) / .35) ** 2) * sstep(.95, .5, v[:, 2]) * .6 + .18 * n_, 0, .6) * verts_of(p, sm); p = p.cp(c=p.c + (lin('#3f3122') - p.c) * gr[:, None])
    if H: p = p + ivy(st, [(-1.1, .3, .0), (-1.02, .36, .7), (-1.0, .38, 1.4), (-1.0, .3, 2.1), (-.7, .1, 2.5), (-.2, 0, 2.55)], 3, .008, 40, .085) + tuft(st, 1.1, 90, .30, 1).sc(1, .8, 1)
    return fin(st, p, 15, .012 if H else 0, (.8, -1.6), 1.)
