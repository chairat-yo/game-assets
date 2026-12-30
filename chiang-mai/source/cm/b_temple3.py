"""temples rebuilt from photographs, part 3: Doi Suthep, Suan Dok, Ton Kwen, Sri Suphan, Wiang Kum Kam, Doi Inthanon"""
import numpy as np, math
from .geo import *
from . import kit as K, sdf as D
from .assets import asset as asset_
def tidy(p):
    """drop faces without area and loose points; the plain white of the kit becomes my clean limewash"""
    m = np.where(p.m == mid('limewash'), mid('limeclean'), p.m); i = np.where(p.f < 0, p.f[:, [2]], p.f); P = p.v[i]; a = np.linalg.norm(np.cross(P[:, 2] - P[:, 0], P[:, 3] - P[:, 1]), axis=1); q = p.f[:, 3] < 0; a[q] = np.linalg.norm(np.cross(P[q, 1] - P[q, 0], P[q, 2] - P[q, 0]), axis=1); k = a > 1e-9; f = p.f[k]; u = np.unique(f[f >= 0]); r = np.full(len(p.v), -1); r[u] = np.arange(len(u)); return Part(p.v[u], np.where(f < 0, -1, r[f]), p.uv[k], m[k], p.c[u])
def topped(r, p):
    """gives a thin spire back that was lost while melting corners together"""
    r = tidy(r); i = p.v[:, 2].argmax(); z = p.v[i, 2]; a = r.v[:, 2].max(); H = np.ptp(p.v[:, 2])
    if z - a < .008 * H: return r
    q = p.v[(abs(p.v[:, 2] - a) < .03 * H) & (np.linalg.norm(p.v[:, :2] - p.v[i, :2], axis=1) < .08 * H)]; w = max(.006 * H, np.percentile(np.linalg.norm(q[:, :2] - p.v[i, :2], axis=1), 70)) if len(q) else .006 * H; f = np.flatnonzero((p.f == i).any(1))[0]; return r + lathe([(w, a - .02 * H), (w * .15, z)], 5, MATS[p.m[f]], cap=False).tint(p.c[i]).mv(p.v[i, 0], p.v[i, 1], 0)
def crush(p, most, c=.02, ends=()):
    """coarser levels: corners that share a cell of a growing grid melt together, until at most `most` triangles are left. Pieces that look to opposite sides stay apart, so thin boards keep both faces. ends: (y, z) of the joints of the naga stair; the points of the body in these planes keep their place, so that neighbours still fit"""
    while p.tris() > most and c < .6:
        q = np.floor(p.v / c + .5).astype(np.int64); lo = q.min(0); q = q - lo; n = q.max(0) + 1; key = (q[:, 0] * n[1] + q[:, 1]) * n[2] + q[:, 2]; 
        for y_, z_ in ends: h = np.flatnonzero((np.abs((p.v[:, 1] - y_) * 2 + p.v[:, 2] - z_ - .96) < 1e-4) & (np.abs(p.v[:, 1] - y_) < .4) & (np.abs(np.abs(p.v[:, 0]) - 2.62) < .4)); m_ = np.floor(p.v[h] * 2000 + .5).astype(np.int64); key[h] = -1 - np.unique(m_, axis=0, return_inverse=True)[1].ravel() - 100000 * (1 + ends.index((y_, z_)))
        _, inv = np.unique(key, return_inverse=True); inv = inv.ravel(); w = np.bincount(inv).astype(float); mean = lambda x: np.stack([np.bincount(inv, x[:, i]) for i in range(3)], 1) / w[:, None]; V, C = mean(p.v), mean(p.c); f = np.where(p.f < 0, -1, inv[p.f]); quad = f[:, 3] >= 0; g, uv = f.copy(), p.uv.copy()
        for i in range(4):                                                      # a quad with two corners in one cell becomes a triangle
            j = (i + 1) % 4; k = quad & (g[:, 3] >= 0) & (g[:, i] == g[:, j]); o = [x for x in range(4) if x != j]; g[k] = np.c_[f[k][:, o], np.full(k.sum(), -1)]; uv[k] = p.uv[k][:, o + [o[-1]]]
        s = np.sort(np.where(g < 0, g[:, [2]], g), 1); ok = (g[:, 0] != g[:, 1]) & (g[:, 1] != g[:, 2]) & (g[:, 0] != g[:, 2]) & ((g[:, 3] < 0) | ((g[:, 3] != g[:, 0]) & (g[:, 3] != g[:, 1]) & (g[:, 3] != g[:, 2]))); st_ = np.argmin(np.where(g < 0, 1 << 60, g), 1); m4 = np.where(g[:, 3] < 0, 3, 4); nx = g[np.arange(len(g)), (st_ + 1) % m4]; _, first = np.unique(np.c_[s, nx], axis=0, return_index=True); u = np.zeros(len(g), bool); u[first] = True; k = ok & u; r = Part(V, g[k], uv[k], p.m[k], C)
        if r.tris() <= most or c > .45: return topped(r, p)
        c *= 1.22
    return p
def hardened(p, lim=40.):
    """hard edges: where the sides of a box share their corners, by themselves or melted together in the coarser levels, a face whose corner normal leans more than lim degrees gets its own corner again, so flat walls are lit flat. No face is added or moved"""
    for _ in range(2):
        i = np.where(p.f < 0, p.f[:, [2]], p.f); P = p.v[i]; c = np.cross(P[:, 2] - P[:, 0], P[:, 3] - P[:, 1]); q = p.f[:, 3] < 0; c[q] = np.cross(P[q, 1] - P[q, 0], P[q, 2] - P[q, 0]); u = c / np.maximum(np.linalg.norm(c, axis=1, keepdims=True), 1e-12); a, k = np.nonzero((np.einsum('ijk,ik->ij', normals(p)[i], u) < math.cos(math.radians(lim))) & (p.f >= 0))
        if not len(a): break
        U, inv = np.unique(np.c_[p.f[a, k], np.floor(u[a] * 2.5 + .5).astype(np.int64)], axis=0, return_inverse=True); g = p.f.copy(); g[a, k] = len(p.v) + inv.ravel(); p = p.cp(v=np.vstack([p.v, p.v[U[:, 0]]]), c=np.vstack([p.c, p.c[U[:, 0]]]), f=g)
    return p
GLOSS = ('darktile', 'aquatile', 'tilestrip', 'kingmarble', 'greygranite', 'mosaicbrown', 'mosaicslate', 'mosaiclilac', 'lacquer', 'tinplate', 'silvervine', 'silverscale', 'glazegem', 'marble')
def plain(p, least=.03):
    """large plane faces of glossy materials get their own corners, so that all their normals stand square on them and nothing glints in triangles. Left alone: faces of round things (a neighbour that leans 2 to 30 degrees) and all dull materials"""
    from .geo import MATS
    i = np.where(p.f < 0, p.f[:, [2]], p.f); P = p.v[i]; c = np.cross(P[:, 2] - P[:, 0], P[:, 3] - P[:, 1]) / 2; q = p.f[:, 3] < 0; c[q] = np.cross(P[q, 1] - P[q, 0], P[q, 2] - P[q, 0]) / 2; A = np.linalg.norm(c, axis=1); u = c / np.maximum(A, 1e-12)[:, None]; g = np.isin(p.m, [MATS.index(x) for x in GLOSS if x in MATS]) & (A > least)
    a, k = np.nonzero((np.einsum('ijk,ik->ij', normals(p)[i], u) < math.cos(math.radians(.3))) & (p.f >= 0) & g[:, None])
    if not len(a): return p
    vs = p.f[a, k]; fa, ka = np.nonzero((p.f >= 0) & np.isin(p.f, vs)); fv = p.f[fa, ka]; o = np.argsort(fv, kind='stable'); fa, fv = fa[o], fv[o]; lo, hi = np.searchsorted(fv, vs), np.searchsorted(fv, vs, 'right'); n = hi - lo; w = np.repeat(np.arange(len(a)), n); nb = fa[np.arange(n.sum()) - np.repeat(np.r_[0, n.cumsum()[:-1]], n) + np.repeat(lo, n)]; co = np.einsum('ij,ij->i', u[a[w]], u[nb]); rnd = (co < math.cos(math.radians(2))) & (co > math.cos(math.radians(30))) & (A[nb] > 1e-9); keep = np.bincount(w[rnd], minlength=len(a)) == 0; a, k = a[keep], k[keep]
    if not len(a): return p
    U, inv = np.unique(np.c_[p.f[a, k], np.round(u[a] * 40).astype(np.int64)], axis=0, return_inverse=True); f = p.f.copy(); f[a, k] = len(p.v) + inv.ravel(); return tidy(p.cp(v=np.vstack([p.v, p.v[U[:, 0]]]), c=np.vstack([p.c, p.c[U[:, 0]]]), f=f))
def lighter(p, most, name):
    """crush for one model; the tiled walls of the naga stair and the crown of petals of the first white chedi are left out of it, they are made coarse by themselves and keep their shape"""
    w = p.m == mid('darktile') if name.startswith('DoiSuthep_Naga') else p.v[p.f[:, :3]].mean(1)[:, 2] > 4.01 if name == 'WatSuanDok_WhiteChedi_A' else np.zeros(len(p.f), bool)
    if not w.any(): return tidy(hardened(crush(p, most)))
    cut = lambda k: tidy(p.cp(f=p.f[k], uv=p.uv[k], m=p.m[k])); a = cut(w); return join([tidy(hardened(crush(cut(~w), most - a.tris(), ends=ENDS.get(name, ())))), a])
ENDS = dict(DoiSuthep_NagaStair=((0., 0.), (6., 3.)), DoiSuthep_NagaStairFoot=((3.05, 0.),))
MOST = dict(DoiSuthep_Chedi=(145, 28), WatSuanDok_GreatChedi=(180, 36), WatSuanDok_WhiteChedi_A=(18, 5), WatSuanDok_WhiteChedi_B=(24, 5), WatSuanDok_WhiteChedi_C=(54, 11), WatSuanDok_WhiteChedi_D=(8, 1.6), WatSuanDok_WhiteChedi_E=(9, 1.8), WatTonKwen_Viharn=(158, 32), WatTonKwen_ChaturamukSala=(110, 22), WatSriSuphan_SilverUbosot=(165, 33), WatSuanDok_Viharn=(160, 32), DoiSuthep_Viharn=(168, 34), DoiSuthep_StairGate=(120, 26), DoiSuthep_NagaStair=(32, 6), DoiSuthep_NagaStairFoot=(120, 24), WiangKumKam_ChediLiam=(156, 32), DoiInthanon_Pagoda_King=(18, 5), DoiInthanon_Pagoda_Queen=(20, 5))
def asset(name, *a, **k):
    def d(fn):
        def g(st): p = tidy(fn(st)); q = MOST.get(name); q = (52, 11) if st.k == 'H' and name.startswith('DoiInthanon') else q; p = tidy(crush(p, 698000, .004)) if st.lod == 0 and st.k != 'S' and p.tris() > 700000 else p; return p if st.k == 'S' else plain(lighter(p, q[st.lod - 1] * 1000, name) if st.lod and q else p)
        asset_(name, *a, **k)(g); return fn
    return d
# ------------------------------------------------------------------ outlines and stacked mouldings
def offs(P, d):
    """closed outline (k,2), counter-clockwise, moved outwards by d with mitred corners"""
    P = np.asarray(P, float); e = np.roll(P, -1, 0) - P; n = nz(np.stack([e[:, 1], -e[:, 0]], 1)); m = np.roll(n, 1, 0); return P + (m + n) / np.maximum(1 + (m * n).sum(1, keepdims=True), .2) * d
def cham(c, b):
    A, C = np.roll(c, 1, 0), np.roll(c, -1, 0); la, lc = np.linalg.norm(A - c, axis=1, keepdims=True), np.linalg.norm(C - c, axis=1, keepdims=True); d = np.minimum(b, np.minimum(la, lc) * .35); return np.stack([c + (A - c) / la * d, c + (C - c) / lc * d], 1).reshape(-1, 2)
def rows(pr, s):
    o = [pr[0]]
    for a, b in zip(pr[:-1], pr[1:]): n = max(1, int(math.hypot(b[0] - a[0], b[1] - a[1]) / s)); o += [(a[0] + (b[0] - a[0]) * i / n, a[1] + (b[1] - a[1]) * i / n) for i in range(1, n + 1)]
    return np.array(o)
def pstack(poly, prof, m='limewash', b=.015, r=.008, seg=None, cap=(1, 1), rn=2, buckle=0., seed=0, groove=None):
    """mouldings with any plan: outline `poly`, profile of (offset, z) from bottom to top. seg: extra points for buckles and wear"""
    pr = np.asarray(prof, float); pr = rows(pr, seg) if seg else pr; pr = fillet(pr, r, rn) if r else pr; S = np.stack([cham(offs(poly, d), b) for d, _ in pr])
    if seg:
        k = S.shape[1]; o = []
        for i in range(k): A, B = S[:, i], S[:, (i + 1) % k]; w = max(1, int(np.ceil(np.linalg.norm(B - A, axis=1).max() / seg))); o += [A + (B - A) * t for t in np.arange(w) / w]
        S = np.stack(o, 1)
    P = np.concatenate([S, np.broadcast_to(pr[:, None, 1:], S.shape[:2] + (1,))], 2); per = np.concatenate([S, S[:, :1]], 1); L = np.concatenate([np.zeros((len(S), 1)), np.linalg.norm(np.diff(per, axis=1), axis=2).cumsum(1)], 1); h = np.r_[0, np.linalg.norm(np.diff(pr, axis=0), axis=1).cumsum()]; k = int(np.argmax(L[:, -1])); uv = np.stack([np.broadcast_to(L[k], L.shape), np.broadcast_to(h[:, None], L.shape)], -1)
    g = grid(P.transpose(1, 0, 2), m, uv.transpose(1, 0, 2), wu=True)
    if groove and len(g.v) % len(pr) == 0: g = g.tint(1 - np.tile(recess(pr), len(g.v) // len(pr))[:, None] * (1 - np.array(groove)))
    if buckle: g = g.cp(v=g.v + normals(g) * (vnoise(g.v, 1.7, seed, 2) * buckle)[:, None])
    return join([g] + [ngon(P[e], m, fl) for e, fl, on in ((-1, False, cap[1]), (0, True, cap[0])) if on])
def ngonp(n, a, rot=None): t = 2 * np.pi * (np.arange(n) + .5) / n if rot is None else np.radians(rot) + 2 * np.pi * np.arange(n) / n; return np.stack([np.cos(t), np.sin(t)], 1) * a / math.cos(math.pi / n)   # apothem a, a flat face to the front
def rectp(x, y): return np.array([(x, -y), (x, y), (-x, y), (-x, -y)], float)
def redent(r, p):
    """square of half width r with stepped corners: p = widths of the steps from the main face to the corner (set-backs are the same, reversed)"""
    x, y = [r - sum(p)], [r]; q = p[::-1]
    for a, b in zip(p, q): x.append(x[-1] + a); y.append(y[-1] - b)
    s = []
    for i in range(len(p), 0, -1): s += [(x[i], y[i]), (x[i - 1], y[i])]
    s = np.array(s + [(x[0], y[0])]); R = np.array([[0, -1], [1, 0]]); return np.concatenate([s @ np.linalg.matrix_power(R, k).T for k in range(4)])
def corners(poly, d=0.):
    """convex corners: position, outward angle (deg, 0 = front, counter-clockwise), half turn (deg)"""
    P = offs(poly, d); e = np.roll(P, -1, 0) - P; a = np.degrees(np.arctan2(e[:, 1], e[:, 0])); b = np.roll(a, 1); t = (a - b + 180) % 360 - 180; k = t > 1; return P[k], (b + t / 2)[k], (t / 2)[k]
def edges(poly, d, every, lo=.5, end=.0):
    """points along the straight sides"""
    P = offs(poly, d); Q = np.roll(P, -1, 0); o, an = [], []
    for a, b in zip(P, Q):
        L = np.linalg.norm(b - a) - 2 * end
        if L < lo: continue
        n = max(1, round(L / every)); u = (b - a) / np.linalg.norm(b - a)
        for i in range(n): o.append(a + u * (end + (i + .5) * L / n)); an.append(math.degrees(math.atan2(u[1], u[0])))
    return np.array(o).reshape(-1, 2), np.array(an)
def emb(w, h, kind='diamond', fold=0., m='goldemboss', d=.010, lod=0):
    """beaten ornament on a flat face (front to -y), or folded over an arris: fold = half turn in degrees"""
    n = (16, 8, 4)[lod]; t = 2 * np.pi * np.arange(n) / n; c, s = np.cos(t), np.sin(t); q = {'diamond': lambda: 1 / (np.abs(c) + np.abs(s)) ** .9 * (1 + .07 * np.cos(8 * t)), 'round': lambda: np.ones(n), 'flower': lambda: 1 / 1.35 * (1 + .35 * np.cos(8 * t)), 'square': lambda: 1 / np.maximum(np.abs(c), np.abs(s)) * (1 + .03 * np.cos(8 * t))}[kind](); R = [(1., 0), (.97, .5), (.72, 1.), (.40, .75), (.30, 1.25), (.16, 1.9), (.02, 2.1)] if not lod else [(1., 0), (.72, 1.), (.02, 1.6)]
    P = np.stack([np.stack([c * q * a * w / 2, -y * d * np.ones(n), s * q * a * h / 2], 1) for a, y in R]); g = grid(P, m, np.stack([P[..., 0] * 1.5, P[..., 2] * 1.5], -1)[:, np.r_[np.arange(n), 0]] if False else None, wv=True); g = g.cp(uv=g.v[np.where(g.f < 0, g.f[:, [2]], g.f)][..., [0, 2]] * 1.3 + .25); g = g if normals(g)[:, 1].sum() < 0 else g.flip()
    return g.map(lambda v: np.c_[v[:, 0] * math.cos(math.radians(fold)), v[:, 1] + np.abs(v[:, 0]) * math.sin(math.radians(fold)), v[:, 2]]) if fold else g
def put(o, P, ang, z, tilt=0., s=None, tint=None): n = len(P); return arr(o.rot('x', tilt), rots('z', ang), np.c_[P, np.full(n, z)], s, tint) if n else Part()
def gold(p, k=1.):
    """undersides are a deeper gold: they mirror the tiled floor and one another"""
    n = normals(p); u = np.clip(-n[:, 2] * 1.3 - .25, 0, 1)[:, None] * k; return p.tint(1 - u * np.array([.14, .20, .32]))
GROOVE = (.74, .47, .27)
def recess(pr, reach=.13, depth=.05):
    """how deep every row of a profile (r, z) lies in the shadow of the mouldings above it (and below it): 0 on faces, 1 in the undercut lines"""
    pr = np.asarray(pr, float); r, z = pr[:, 0], pr[:, 1]; s = np.r_[0, np.linalg.norm(np.diff(pr, axis=0), axis=1).cumsum()]; k = np.zeros(len(pr))
    for i in range(len(pr)): up = (z > z[i] - 1e-6) & (z < z[i] + reach) & (s > s[i]); dn = (z < z[i] + 1e-6) & (z > z[i] - reach) & (s < s[i]); a = r[up].max(initial=-9) - r[i]; b = r[dn].max(initial=-9) - r[i]; k[i] = np.clip(a / depth, 0, 1) * np.clip(.55 + b / depth, .55, 1)
    return k
def grooved(p, pr, col=GROOVE, reach=.13, depth=.05):
    """copper-red shadow lines on a turned piece"""
    pr = np.asarray(pr, float); k = recess(pr, reach, depth); r = np.hypot(p.v[:, 0], p.v[:, 1]); d = np.abs(r[:, None] - pr[None, :, 0]) + np.abs(p.v[:, 2:3] - pr[None, :, 1]); return p.tint(1 - k[d.argmin(1)][:, None] * (1 - np.array(col)))
def crisp(els, g=.06):
    """profile of flat bands (r0, z0, r1, z1) with a hard, thin shadow groove between each two"""
    o = []
    for i, e in enumerate(els):
        if i: a = els[i - 1]; q = min(a[2], e[0]) - g; o += [(q, a[3] + .001), (q, e[1] - .001)]
        o += [(e[k], e[k + 1]) for k in range(0, len(e), 2)]
    return o
def aged(p, st, seed=0, amt=1., f=.5, moss=1.):
    """years of rain on the abandoned version, a trace of it on today's: streaks down the faces, moss on ledges"""
    a = vnoise(p.v * [1, 1, .16], f * 4, seed, 3); b = vnoise(p.v, f, seed + 1, 3); up = np.clip(normals(p)[:, 2], 0, 1); k = st.pick(.35, 1.2, 0) * amt; v = 1 - np.clip(a * .5 + b * .35 + .12, 0, .75) * k; g = np.clip((vnoise(p.v, f * 2.2, seed + 2, 3) + up * .5 - .28) * 1.8, 0, 1) * st.pick(0, .75, 0) * moss; return p.tint(np.clip(v, .2, 1.1)[:, None] * (1 - g[:, None] * np.array([.52, .36, .66])))
def ring(prof, n, m, z=0): return lathe([(a, b + z) for a, b in prof], n, m, cap=False)
def lace(r0, r1, z0, z1, lobes, m='parasollace', arc=360., n=4, bulge=0., rep=1):
    """hanging pierced hem: from radius r0 at height z0 down to r1 at z1, seen from both sides"""
    k = lobes * n; a = np.radians(np.linspace(0, arc, k + 1)); t = np.linspace(0, 1, 5); r = r0 + (r1 - r0) * t + bulge * np.sin(np.pi * t); P = np.stack([np.stack([np.cos(a) * q, np.sin(a) * q, np.full(k + 1, z0 + (z1 - z0) * v)], 1) for q, v in zip(r, t)], 1); u = np.stack(np.meshgrid(np.arange(k + 1) / n, 1 - t * rep, indexing='ij'), -1); g = grid(P, m, u); out_ = P[0, 0] * [1, 1, 0]; g = g if normals(g)[0] @ out_ > 0 else g.flip(); return g + g.mv(0, 0, .003).sc(.9985, .9985, 1).flip()
def coarser(st, k, fn):
    """build a small thing with the pieces of a coarser level (the kit keeps the level in a global)"""
    a = K.LOD[0]; q = type(st)(st.k, min(2, st.lod + k)); K.LOD[0] = q.lod
    try: return fn(q)
    finally: K.LOD[0] = a
# ------------------------------------------------------------------ Doi Suthep, the golden stupa
def rosep(w, h, fold=0., d=.012, lod=0):
    """a square plate of beaten gold set on its corner (material goldrose), front to -y; fold = half turn over an arris in degrees"""
    n = (6, 4, 1)[lod]; t = np.linspace(-1, 1, n + 1); a, b = np.meshgrid(t, t, indexing='ij'); r = np.hypot(a, b); e = np.maximum(abs(a), abs(b)); y = np.interp(r, [0, .18, .45, .75, 2], [2.6, 2.0, 1.3, .9, .9]) * (e < .999) + 0 * r; x = (a - b) / 2 * w / 2; g = grid(np.stack([x, -y * d - .001, (a + b) / 2 * h / 2], -1), 'goldrose', np.stack([.5 + a * .485, .5 + b * .485], -1)); g = g if normals(g)[:, 1].sum() < 0 else g.flip()
    return g.map(lambda v: np.c_[v[:, 0] * math.cos(math.radians(fold)), v[:, 1] + np.abs(v[:, 0]) * math.sin(math.radians(fold)), v[:, 2]]) if fold else g
def relief(w, h, kind, st, deep=1.):
    """gilded relief panel (material thewada), foot at z=0, front to -y: kinds 0-1 square, 2-5 twice as tall as wide. The figure really stands out of the wall; the picture on it adds the fine lines"""
    from .t_temple4r import panel
    sq = kind < 2; nz_ = ((22 if sq else 30), (10 if sq else 12), 1)[st.lod]; nx = max(1, nz_ if sq else nz_ // 2); H = panel(kind, 256)[0]; H = H if sq else H[:, 64:192]; a, b = H.shape; t, u = np.linspace(0, 1, nx + 1), np.linspace(0, 1, nz_ + 1); k = max(1, a // nz_ // 2); D_ = np.array([[H[max(0, int((1 - v) * a) - k):int((1 - v) * a) + k + 1, max(0, int(q * b) - k):int(q * b) + k + 1].mean() for v in u] for q in t]); D_[[0, -1]] = 0; D_[:, [0, -1]] = 0
    U, V = np.meshgrid(t, u, indexing='ij'); u0, v0, uw = (kind * 1., 1., 1.) if sq else ((kind - 2) * .5, 0., .5); g = grid(np.stack([(U - .5) * w, -D_ * h * .85 * deep * (st.lod < 2), V * h], -1), 'thewada', np.stack([u0 + uw * (.004 + .992 * U), v0 + .002 + .996 * V], -1)); return g if normals(g)[:, 1].sum() < 0 else g.flip()
def bands(poly, rows_, m='goldbands', cap=(1, 1), r=.005, k=1.):
    """stacked mouldings, each with its own strip of the material goldbands: rows of (offset, z0, z1, strip): 0 lotus petals, 1 diamonds, 2 flame leaves, 3 rope and pearls, None plain gold"""
    o = []
    for i, (d, a, b, q) in enumerate(rows_):
        g = pstack(poly, [(d - .02, a), (d, a), (d, b), (d - .02, b)], m if q is not None else 'gilt', b=.006, r=min(r, (b - a) * .3), rn=1, cap=(cap[0] if not i else 1, 1 if i + 1 < len(rows_) else cap[1]))
        if q is not None:
            j = np.where(g.f < 0, g.f[:, [2]], g.f); P = g.v[j]; n = np.cross(P[:, 2] - P[:, 0], P[:, 3] - P[:, 1]) + 1e-4 * np.cross(P[:, 1] - P[:, 0], P[:, 2] - P[:, 0]); flat_ = np.abs(n[:, 2]) > .8 * np.linalg.norm(n, axis=1); ax = np.abs(n[:, 0]) > np.abs(n[:, 1]); kk = .125 / max(b - a, 1e-3) * k; kk = min(kk, 2.2); uv = np.stack([np.where(ax[:, None], P[..., 1], P[..., 0]) * kk + .25, .125 * q + .003 + .119 * np.clip((P[..., 2] - a) / (b - a), 0, 1)], -1); uv[flat_] = P[flat_][..., :2] * 0 + [.1, .4800]; g = g.cp(uv=uv)
        o.append(g)
    return join(o)
def lemon(p):
    """the cast gold of Doi Suthep is paler than the gilding of the wooden halls"""
    return p.tint(np.where(np.isin(np.arange(len(p.v)), np.unique(p.f[p.m == mid('gilt')]))[:, None], np.array([1.0, 1.05, 1.16]), 1.))
def lotusbud(r, h, m='gilt', n=14): return lathe([(r * .30, 0), (r * .55, h * .05), (r * .30, h * .10), (r * .80, h * .20), (r, h * .36), (r * .86, h * .56), (r * .42, h * .80), (r * .08, h)], n, m, cap=False)
AMBER = (1.12, 1.17, .84)
def sheeted(st, P, z, sd=0, seg=None, bk=0., groove=None, cap=(0, 0), amber=0., m='giltsheet'):
    """skin of gilded sheets over moulded masonry: one outline (k, 2) per row with its height z. Every band between two shadow grooves starts with a fresh row of sheets, so the laps stand upright and the edges of the bands are the level seams.
    amber: the faces between the stepped corners mirror each other and glow deeper, most in the inner corners"""
    P = np.asarray(P, float); z = np.asarray(z, float); g_ = np.random.default_rng(2470 + sd); k = P.shape[1]; o = []
    if seg:
        for i in range(k): A, B = P[:, i], P[:, (i + 1) % k]; w = max(1, int(np.ceil(np.linalg.norm(B - A, axis=1).max() / seg))); o += [A + (B - A) * t for t in np.arange(w) / w]
        P = np.stack(o, 1)
    k = P.shape[1]; V = np.concatenate([P, np.broadcast_to(z[:, None, None], P.shape[:2] + (1,))], 2); per = np.concatenate([P, P[:, :1]], 1); ln = np.linalg.norm(np.diff(per, axis=1), axis=2); u = np.r_[0, ln[int(np.argmax(ln.sum(1)))].cumsum()]; r = np.abs(P).max((1, 2)); h = np.r_[0, np.hypot(np.diff(r), np.diff(z)).cumsum()]; rc = recess(np.c_[r, z]); band = np.r_[0, ((rc[1:] < .3) & (rc[:-1] >= .3)).cumsum()]; j = band[1:]; h0 = np.array([h[:-1][j == b].min() if (j == b).any() else 0 for b in range(j.max() + 1)]); rw = g_.integers(0, 5, j.max() + 1); du = g_.random(j.max() + 1) * 3.2
    i, q = np.meshgrid(np.arange(k), np.arange(len(z) - 1), indexing='ij'); i, q = i.ravel(), q.ravel(); n = len(z); i1 = (i + 1) % k; f = np.stack([i * n + q, i1 * n + q, i1 * n + q + 1, i * n + q + 1], 1); b = j[q]; uu = lambda e: u[e] + du[b]; vv = lambda e: rw[b] * .64 + .010 + h[e] - h0[b]; p = Part(V.transpose(1, 0, 2).reshape(-1, 3), f, np.stack([np.stack([uu(i), vv(q)], 1), np.stack([uu(i + 1), vv(q)], 1), np.stack([uu(i + 1), vv(q + 1)], 1), np.stack([uu(i), vv(q + 1)], 1)], 1), mid(m)); c = np.ones((len(p.v), 3))
    if groove: c *= 1 - np.tile(rc, k)[:, None] * (1 - np.array(groove))
    if amber:
        S_ = P[0]; a, d = np.abs(S_).min(1), np.abs(S_).max(1); e = np.roll(S_, -1, 0) - S_; e2 = S_ - np.roll(S_, 1, 0); cv = (e2[:, 0] * e[:, 1] - e2[:, 1] * e[:, 0]) < -1e-6; D_ = np.linalg.norm(S_[:, None] - S_[None, cv], axis=2).min(1) if cv.any() else np.full(k, 9.); w = amber * np.clip(.72 * sstep(d.max() - 2.40, d.max() - 2.30, a) + .28 * np.exp(-(D_ / .30) ** 2), 0, 1); w = np.repeat(w, n)[:, None]; c += (1 - c) * .65 * w; c *= 1 - w * (1 - np.array(AMBER))      # photos: the corners are the brightest gold, they light each other; so more red, less blue and softer grooves, never darker
    p = p.cp(c=c); p = p if normals(p)[:n].dot(np.r_[S0_(P), 0]).sum() > 0 else p.flip()
    if bk: p = p.cp(v=p.v + normals(p) * (vnoise(p.v, 1.7, sd, 2) * bk)[:, None])
    return join([p] + [ngon(V[e], m, fl) for e, fl, on in ((-1, False, cap[1]), (0, True, cap[0])) if on])
def S0_(P): a = P[0, 0]; return a / max(np.linalg.norm(a), 1e-9)
def bigparasol(st, H=5.45, R=1.17, seed=0):
    """the pierced golden parasol on its thick jointed pole; pedestal 1.05 m, red and gold"""
    n = st.n(28, 9); q = .17; ped = rectp(.50, .50); o = [bands(ped, [(.05, 0, .045, None), (.035, .045, .115, 0)]), pstack(ped, [(-.004, .11), (-.004, .945)], 'gilt', r=0, cap=(0, 0)), bands(ped, [(.012, .935, .965, None), (.035, .965, 1.03, 3)], cap=(1, 0)), pstack(ped, [(.030, 1.029), (.012, 1.040), (-.27, 1.062)], 'lacquer', r=0, cap=(0, 1)).tint((1.25, .8, .8))]
    o += [relief(.985, .825, (f + seed) % 2, st).mv(0, -.505, .112).rot('z', f * 90) for f in range(4)]
    pr = [(q * 1.35, 1.04), (q * 1.35, 1.10), (q * 1.05, 1.16)]
    for z in np.arange(1.62, 4.7, .58): pr += [(q, z - .07), (q * 1.05, z - .06), (q * 1.12, z - .035), (q * 1.02, z - .012), (q * 1.02, z + .012), (q * 1.12, z + .035), (q * 1.05, z + .06), (q, z + .07)]
    po = lathe(pr + [(q * .98, 4.55), (q * 1.25, 4.62), (q * 1.02, 4.70), (q * 1.30, 4.78), (q * 1.05, 4.86), (q * .9, H - .30)], n, 'gilt', cap=False); jz = np.r_[np.arange(1.62, 4.7, .58), 4.70, 4.86]; dz = np.abs(po.v[:, 2:3] - jz).min(1); ps = po.v[:, 2] / .58 % 1
    po = po.tint(np.where(dz < .016, .10, np.where(dz < .050, .80, np.where(dz < .080, .18, .43 + .06 * vnoise(np.c_[0 * ps, 0 * ps, po.v[:, 2]], 2.1, seed, 2))))[:, None] * np.array(st.pick((1., .88, .70), (1.5, 1.45, 1.4), 1))); o.append(po); lobes = 18; LC = dict(m='suthlace') if st.k != 'S' else {};      # dark bronze pole, bright rings on both sides of a dark groove (photo ds_court)
    zt = H - .02; dome = [(.12, zt + .05), (R * .55, zt + .02), (R * .97, zt - .02)]; d = lathe(dome[::-1], st.n(72, 18), 'goldemboss', cap=False); d = (d if normals(d)[0, 2] > 0 else d.flip()).tint((1.06, 1.12, 1.25)); o += [d, d.mv(0, 0, -.012).flip()]
    o += [lace(R, R * 1.03, zt, zt - .62, lobes, n=st.n(4, 1), **LC), lace(R * .985, R * .90, zt - .02, zt - 1.0, lobes, n=st.n(4, 1), bulge=.06, **LC).tint((.90, .82, .68)), ring([(R + .008, zt - .03), (R + .014, zt - .012), (R + .008, zt + .008), (R - .01, zt + .012)], st.n(72, 18), 'gilt').tint((1.05, 1.12, 1.25)), ring([(R * .915, zt - .705), (R * .922, zt - .700), (R * .915, zt - .695)], st.n(72, 18), 'gilt')]
    if st.lod < 2: o.append(join([beam((math.cos(a) * .15, math.sin(a) * .15, zt - .42), (math.cos(a) * R * .93, math.sin(a) * R * .93, zt - .06), .010, .014, .002, 'gilt') for a in np.arange(24) * np.pi / 12]).tint((.62, .52, .40)))
    o.append(lathe([(.13, zt), (.17, zt + .05), (.10, zt + .11), (.13, zt + .16), (.08, zt + .24), (.095, zt + .29), (.045, zt + .38), (.055, zt + .42), (.022, zt + .55), (.012, zt + 1.05), (.001, zt + 1.10)], n, 'gilt', cap=False)); return join(o)
def fencerun(st, L, seed=0):
    """red and gold railing, x 0..L, foot at z=0: red bars that end in gilded blades"""
    g = np.random.default_rng(seed); n = max(2, round(L / .112)); x = (np.arange(n) + .5) / n * L; k = g.random(n) > st.pick(0, .13, 0); lean = g.normal(size=n) * st.pick(.3, 3., 0); red = np.array(st.pick((.30, .022, .022), (.18, .045, .04), 1.)); bl = prism([(-.019, .07), (.019, .07), (.021, 1.27), (0, 1.35), (-.021, 1.27)], .014, .003, 'gilt'); bar = box(.046, .012, .74, .003, 'paint', True).mv(0, .018, .08); R = rots('y', lean); T = np.c_[x, 0 * x, 0 * x]
    if st.lod == 2: return join([box(L, .02, .82, 0, 'paint', True).tint(red).mv(L / 2, 0, 0), box(L, .015, .5, 0, 'gilt', True).mv(L / 2, 0, .82)])
    return join([arr(bl, R[k], T[k], None, st.tints(n, .14, .02)[k]), arr(bar, None, T + [L / n / 2, 0, 0], None, red * st.tints(n, .16, .03))] + [box(L, .045, .055, .006, 'paint').tint(red).mv(L / 2, 0, z) for z in (.10, .82)])
def fencepost(st): n = st.n(16, 7); return lathe([(.085, 0), (.085, .05), (.058, .09), (.050, .13), (.050, .62), (.062, .64), (.062, .68), (.050, .70), (.050, 1.28), (.066, 1.31), (.066, 1.34), (.046, 1.37)], n, 'gilt', cap=False) + lotusbud(.088, .27, 'gilt', n).mv(0, 0, 1.36)
def lotusvase(st):
    """pumabuga: red pot under a net of gold, a bouquet of gilded lotus stems"""
    n = st.n(28, 9); o = [lathe([(.24, 0), (.26, .10), (.18, .18), (.15, .30), (.20, .42), (.31, .60), (.36, .80), (.34, 1.0), (.25, 1.14), (.20, 1.20)], n, 'lacquer', cap=False).tint((1.15, .8, .8)), lathe([(.20, 1.18), (.27, 1.22), (.29, 1.30), (.22, 1.42), (.08, 1.50), (.02, 1.52)], n, 'goldemboss', cap=False)] + [ring([(r, z - .02), (r + .025, z), (r, z + .02)], n, 'gilt') for r, z in ((.255, .10), (.16, .30), (.37, .80), (.26, 1.14))]; o.append(cyl(.018, .014, 1.05, 8, 0, 'gilt').mv(0, 0, 1.5)); o.append(lotusbud(.085, .28, 'gilt', n // 2 + 2).mv(0, 0, 2.5))
    for i in range(st.n(12, 5)): a, h = i * 2.4, 1.72 + .55 * (i / 12); r = .30 - .10 * (i / 12); x, y = math.cos(a) * r, math.sin(a) * r; o += [tube(catmull([(0, 0, h - .25), (x * .6, y * .6, h - .16), (x, y, h)], 4), .008, 5, 'gilt'), join([K.leaf(.12, .07, .012, 'gilt', 0, .4).rot('x', 48).rot('z', b) for b in range(0, 360, 60 if not st.lod else 120)]).mv(x, y, h)]
    return join(o)
def cornershrine(st):
    """red and gold pillar with a little open spire hall of dark gilt on it"""
    b = rectp(.31, .31); o = [bands(b, [(.065, 0, .045, None), (.050, .045, .115, 0), (.020, .115, .165, 3)]), pstack(b, [(-.004, .16), (-.004, 1.13)], 'lacquer', r=0, cap=(0, 0)).tint((1.2, .75, .7)), bands(b, [(.012, 1.115, 1.15, 3), (.035, 1.15, 1.215, 1), (.070, 1.215, 1.285, 0), (.045, 1.285, 1.33, None)])]
    o += [relief(.60, .955, 2 + (f * 3 + 1) % 4, st).mv(0, -.312, .162).rot('z', f * 90) for f in range(4)]
    d = np.array(st.pick((.62, .50, .34), (.6, .55, .45), 1)); o += [cyl(.022, .018, .40, 8, 0, 'gilt').mv(x, y, 1.33).tint(d) for x in (-.17, .17) for y in (-.17, .17)]; z = 1.72; r = .27
    for i in range(4): o.append(pstack(rectp(r * .62, r * .62), [(0, z), (r * .38, z + .02), (r * .38, z + .05), (r * .10, z + .13), (0, z + .15)], 'goldemboss', r=.004).tint(d)); o += [K.leaf(.13 * r / .27, .10 * r / .27, .015, 'gilt', 0).mv(0, -r, z + .04).rot('z', a).tint(d) for a in range(0, 360, 90 if st.lod else 45)]; z += .14; r *= .74
    o.append(lathe([(r * .8, z), (r * .55, z + .10), (r * .6, z + .14), (r * .2, z + .30), (.004, z + .62)], st.n(12, 6), 'gilt', cap=False).tint(d)); return join(o)
def sutgate(st):
    """gate in the railing: gilded double door under a red and gold khong arch with two nagas; front to -y"""
    o = []; w = .62; L = st.lod; H_ = st.k == 'H'; pier_ = rectp(.29, .29); red = (.46, .05, .045); X0 = w + .30
    pr = bands(pier_, [(.070, 0, .05, None), (.055, .05, .12, 0), (.030, .12, .165, 3), (.045, .165, .235, 1), (.015, .235, .265, None)]) + pstack(pier_, [(-.004, .26), (-.004, 1.40)], 'lacquer', r=0, cap=(0, 0)).tint((1.1, .75, .7)) + bands(pier_, [(.012, 1.385, 1.42, 3), (.030, 1.42, 1.50, 1), (.055, 1.50, 1.545, None), (.030, 1.545, 1.60, 3), (.055, 1.60, 1.68, 2), (.085, 1.68, 1.73, None), (.060, 1.73, 1.79, 1), (.095, 1.79, 1.87, 0), (.125, 1.87, 1.92, None), (.10, 1.92, 1.96, 3)])
    for s in (-1, 1):
        o.append((pr + join([relief(.565, 1.125, 2 + (q + (s > 0) * 2) % 4, st).mv(0, -.292, .262).rot('z', q * 90) for q in range(4)])).mv(s * X0, 0, 0))
        leaf_ = box(w * .96, .045, 1.60, .006, 'goldleaves') + join([box(.045, .062, 1.60, .006, 'gilt').mv(x, 0, 0) for x in (-w * .455, w * .455)] + [box(w * .87, .058, .045, .006, 'gilt').mv(0, 0, z) for z in (-.775, -.18, .775)]) + (join([rosep(.20, .20, d=.010, lod=1).rot('z', a_).mv(0, -.024 if not a_ else .024, z) for z in (.32, -.47) for a_ in (0, 180)] + [lathe([(.001, -.035), (.020, -.03), (.034, -.012), (.034, 0)], 10, 'gilt', cap=False).rot('x', 90).mv(-w * .34, -.045, -.08)]) if L < 2 else Part())
        o.append(leaf_.tint((.93, .90, .84)).mv(w * .48, 0, .86).rot('z', (90 - 58 * (1 if not H_ else .55)) if s < 0 else 180 - (90 - 74 * (1 if not H_ else .8))).mv(s * w * .985, .10, 0) if False else leaf_.tint((.93, .90, .84)).mv(-s * w * .48, 0, .86).rot('z', -s * (14 if not H_ else (9 if s < 0 else 48))).mv(s * w * .985, .10, 0))
    o += [bands(rectp(X0 + .22, .30), [(.0, 1.955, 2.03, 1), (.05, 2.03, 2.07, None), (.075, 2.07, 2.145, 0), (.11, 2.145, 2.185, None)]).mv(0, .02, 0) if L == 9 else Part()]
    t = np.linspace(0, np.pi, 21); arc = np.c_[np.cos(t) * w, 1.60 + np.sin(t) ** .9 * .44]; o += [prism(arc, .06, .006, 'paint').tint((.36, .035, .035)).mv(0, -.12, 0)] + [(lambda F2: ribbon(F2, .05, 'gilt', -.155, .02, False, .2, edge='gilt', lod=2))(np.c_[np.cos(t) * (w - .09), 1.63 + np.sin(t) ** .9 * .34])] + [rosep(.17, .17, d=.012, lod=L).mv(x_, -.152, 1.73 - .02 * (x_ != 0)) for x_ in (-.30, 0, .30)] + [Part(), bands(rectp(w + .02, .05), [(0, 1.535, 1.60, 3)]).mv(0, -.12, 0)]                       # red board under the arch
    P = archcurve(w + .035, 1.60, 2.42, st.n(14, 6)); F = np.r_[P, (P * [-1, 1])[::-1][1:]]; rb = lambda k, wd, y, q, th: (lambda g: g.cp(uv=g.uv + [0, .125 * q]))(ribbon(np.c_[F[:, 0] * k, 1.60 + (F[:, 1] - 1.60) * k], wd, 'goldbands', y, th, False, .125, edge='gilt', lod=L)); o += [rb(1.02, .10, -.31, 1, .10), rb(1.20, .13, -.27, 2, .12)]
    inner = np.r_[np.c_[np.cos(t) * w, 1.60 + np.sin(t) ** .9 * .44][::-1], F[np.abs(F[:, 0]) < w * 1.05]]; tym = np.r_[np.c_[np.cos(t) * (w - .005), 1.60 + np.sin(t) ** .9 * .44][::-1], P[1:], (P * [-1, 1])[::-1][1:-1]]
    try: o.append(prism(tym, .05, .004, 'goldemboss').mv(0, -.20, 0))
    except Exception: pass
    if L < 2:
        o += [K.leaf(.34 - .05 * abs(i), .15 - .012 * abs(i), .035, 'gilt', .10 * i, .9, 7).rot('x', 8).rot('y', i * 24).mv(i * .045, -.24, 2.09) for i in (-2, -1, 1, 2, 0)]                                            # palmette over the board
        A = np.c_[P[:, 0] * 1.32, 1.60 + (P[:, 1] - 1.60) * 1.30]; k = st.n(11, 5); ll = np.r_[0, np.linalg.norm(np.diff(A, axis=0), axis=1).cumsum()]; an = np.degrees(np.arctan2(np.gradient(A[:, 1]), -np.gradient(A[:, 0])))
        for s in (-1, 1): o += [flame(.17, .15, .05, s, 'gilt', L, True).rot('y', s * a_ * .8).mv(s * x, -.27, z) for x, z, a_ in ((np.interp((i + .5) / k * ll[-1], ll, q) for q in (A[:, 0], A[:, 1], an)) for i in range(k))]
        o.append(K.leaf(.42, .20, .06, 'gilt', 0, .9, 8).mv(0, -.27, 2.66))
    # tower of small roofs: red slopes, each with a gilded eave and a row of antefixes, a small gable in the middle of every side
    z = 1.96
    for i, (rx, ry) in enumerate(((1.22, .40), (1.02, .37), (.82, .33), (.62, .28), (.43, .23), (.27, .17))):
        h = .235 - .012 * i; b_ = rectp(rx * .92, ry * .92); o += [bands(b_, [(rx * .06, z, z + .055, (1, 3)[i % 2]), (rx * .06 + .035, z + .055, z + .085, None)]), pstack(b_, [(rx * .06 + .030, z + .08), (.02, z + .125), (-.05 - .06 * (rx > .5), z + h + .01)], 'lacquer', r=0, cap=(0, 1)).tint((1.0, .70, .66))]; e = rx * .92 + rx * .06 + .02; ey = ry * .92 + rx * .06 + .02
        if L < 2:
            n = max(3, int(e * 2 / (.135 if not L else .30))); lf = K.leaf(.15 - .010 * i, .098, .020, 'gilt', 0, .9, 6 if not L else 4); xs = np.linspace(-e + .04, e - .04, n); ny = max(2, int(ey * 2 / .15)); ys = np.linspace(-ey + .05, ey - .05, ny); o += [arr(lf, np.repeat(np.eye(3)[None], n, 0), np.c_[xs, np.full(n, q * ey), np.full(n, z + .08)]) for q in (-1, 1)] + ([arr(lf.rot('z', 90), np.repeat(np.eye(3)[None], ny, 0), np.c_[np.full(ny, q * e), ys, np.full(ny, z + .08)]) for q in (-1, 1)] if not L else [])
            o += [K.leaf(.24 - .02 * i, .11, .035, 'gilt', .75, .9, 6 if not L else 4).rot('z', a_).mv(sx * e, sy * ey, z + .07) for sx, sy, a_ in ((1, -1, -45), (1, 1, 45), (-1, 1, 135), (-1, -1, -135))]
            if i and i < 5: o += [gablet(st, .30 - .035 * i, .30 - .035 * i, .05, 'goldemboss').tint((1, .97, .9)).rot('z', a_).mv(sx, sy, z + .09) for a_, sx, sy in ((90, e - .05, 0), (-90, -e + .05, 0), (180, 0, ey - .04))]
        z += h
    # the two nagas that run down from the gable point and raise their heads over the piers
    for s in (-1, 1): o.append(K.naga(st, [(s * .07, -.33, 3.00), (s * .20, -.37, 2.84), (s * .42, -.39, 2.63), (s * .70, -.40, 2.42), (s * .95, -.41, 2.24), (s * 1.14, -.42, 2.16), (s * 1.30, -.43, 2.24), (s * 1.34, -.45, 2.36)], .076, 'gilt', .33, scale=.095, vox=.020).tint((.97, .93, .86)))
    o.append(lathe([(.17, z - .02), (.17, z + .03), (.12, z + .08), (.135, z + .13), (.10, z + .17), (.115, z + .22), (.075, z + .27), (.088, z + .32), (.055, z + .38), (.066, z + .43), (.038, z + .50), (.046, z + .55), (.018, z + .72), (.010, z + 1.0), (.001, z + 1.08)], st.n(16, 6), 'gilt', cap=False)); return join(o)
def rainwall(p, h, sd=0):
    """hangs the picture of a rained-on wall (plinthrun) on every upright side: u along the wall, v straight up from the ground, so runs cross the mouldings without a bend. Tops get plain lime"""
    i = np.where(p.f < 0, p.f[:, [2]], p.f); P = p.v[i]; n = np.cross(P[:, 2] - P[:, 0], P[:, 3] - P[:, 1]) + 1e-3 * np.cross(P[:, 1] - P[:, 0], P[:, 2] - P[:, 0]); ax = np.abs(n[:, 0]) > np.abs(n[:, 1]); top = (np.abs(n[:, 2]) > .9 * np.linalg.norm(n, axis=1)) & (P[..., 2].mean(1) > h - .02)
    uv = np.stack([np.where(ax[:, None], P[..., 1], P[..., 0]) + sd * 1.37, 1.2 * (sd % 4) + 1.2 * np.clip(P[..., 2] / h, .004, .996)], -1); uv[top] = P[top][..., :2]; return p.cp(uv=uv, m=np.where(top, mid('limewash'), mid('plinthrun')).astype(p.m.dtype))
def suthcourt(st, mould, gates, zt=1.15, zw=.45):
    """what stands round the golden chedi (photos ds_base, ds_court, ds_gate): its own moulded plinth with a block at every corner; round it a walkway three steps above the court,
    closed to the court by a white moulded wall; you go up at the open corners beside the parasols and opposite each gate, between the ends of the wall. Behind each gate the plinth is cut back and steps lead up to its floor"""
    from .a_chedi import orientto
    L = st.lod; r = .012 if L == 0 else 0; sg = (.8, 1.6, None)[L]; nb = 5.42; cut = np.concatenate([np.array([(-6.5, -6.5), (g - .80, -6.5), (g - .80, -nb), (g + .80, -nb), (g + .80, -6.5)]) @ np.array([[c_, s_], [-s_, c_]]) for g, c_, s_ in zip(gates, (1, 0, -1, 0), (0, 1, 0, -1))]); o = [rainwall(pstack(cut, mould, 'limewash', r=r, seg=sg), zt, 0)]; hw = 1.0; mw = [(a * .9, z * hw / zt) for a, z in mould]; mar = np.array(st.pick((1.04, 1.03, 1.0), (.42, .43, .39), 1)); red = np.array(st.pick((.92, .86, .80), (.50, .50, .46), 1)); c, e = 6.95, 7.46
    poly = np.array([(-c, -e), (c, -e), (c, -c), (e, -c), (e, c), (c, c), (c, e), (-c, e), (-c, c), (-e, c), (-e, -c), (-c, -c)], float); o.append(pstack(poly, [(0, 0), (0, zw - .004)], 'kingmarble', r=0, cap=(0, 0)).tint(mar)); f = 7.44; o += [orientto(boxuv(grid(np.array([[(x, y, zw) for y in (a, b)] for x in np.linspace(x0, x1, st.n(9, 2))]), 'startile' if st.k != 'S' else 'umongtile')), (0, 0, 1)).tint(1. if st.k != 'S' else red) for x0, x1, a, b in ((-c, c, -e, -6.3), (-c, c, 6.3, e), (-e, -6.3, -c, c), (6.3, e, -c, c))]
    def flight(w): return join([box(w, .335 - .30 * (i == 1) + .30 * (i == 1), .15 * (i + 1), .012 if L == 0 else 0, 'kingmarble', True).tint(mar * (1 - .03 * i)).mv(0, -7.95 + .32 * i, 0) for i in range(2)] + ([box(w, .05, .035, .010, 'kingmarble', True).tint(mar * .98).mv(0, y, z) for y, z in ((-8.115, .118), (-7.795, .268), (-7.465, .418))] if L == 0 else []))
    for k in range(4):
        g = gates[k]; ri = (zt - zw) / 4; s = [box(2.62, .76, ri, .012 if L == 0 else 0, 'kingmarble', True).tint(mar).mv(g, -6.62, zw), box(1.56, .40, ri, 0, 'kingmarble', True).tint(mar).mv(g, -6.12, zw)] + [box(1.56, nb + .56 - .28 * i - nb + .02, ri * (i + 2) - .001 * (i == 2), .010 if L == 0 else 0, 'kingmarble', True).tint(mar * (1 - .02 * i)).mv(g, -(nb + .56 - .28 * i + nb - .02) / 2, zw) for i in range(2)] + [rainwall(pstack(rectp(.42, .42), mould, 'limewash', r=r), zt, 1).mv(-6.17, -6.17, 0), flight(1.98).mv(g, 0, 0)] + [flight(.94).mv(q * 6.45, 0, 0) for q in (-1, 1)]
        for j, (a, b) in enumerate(((-5.97, g - 1.0), (g + 1.0, 5.97))):
            sd = 2 * k + j
            if b - a < 1.3: s.append(rainwall(pstack(rectp((b - a) / 2, .285), mw, 'limewash', r=r), hw, sd).mv((a + b) / 2, -7.72, 0)); continue
            s.append(rainwall(pstack(rectp((b - a) / 2 - .10, .255), mw, 'limewash', r=r, seg=sg), hw, sd).mv((a + b) / 2, -7.72, 0)); s += [rainwall(pstack(rectp(.22, .285), mw, 'limewash', r=r), hw, sd + 1).mv(q, -7.72, 0) for q in (a + .22, b - .22)]
        o.append(join(s).rot('z', 90 * k))
    return join(o)
@asset('DoiSuthep_Chedi', 'Doi Suthep', 'พระธาตุดอยสุเทพ')
def suthep(st):
    """Read from photographs (Commons: Wat Phra That Doi Suthep - Chiang Mai.jpg, 034 Chedi Base, 037 Chedi Close Up, D 17), camera solved from the corners:
    1 total about 22 m over the court, base 9.7 m wide, railing square 12.4 m on a white plinth 13 m wide and 1.15 m high; round it a walkway behind a white wall, open at the corners, a parasol in each.
      The gates stand on the walkway, lower than the railing (034 Chedi Base: the door goes down past the edge of the plinth), so one walks up the steps and in.
    2 plan of the base: square with four stepped set-backs per corner (five outer arrises); main face only 41 % of the width.
    3 from the ground: four plain leaning steps, flared panel, roll, two bands round a wall with big diamonds, roll, swelling lotus with beaten corners, three fillets, high slab (r 3.96 at z 6.3 to 6.75).
    4 a calm eight-sided shoulder of two rows of sheets, then an EIGHT-sided body: five tiers (r 2.74 to 1.51), each a high band, two shadow lines, a lower band and a sloping top; short eight-sided bell 0.85 m high.
    5 eight-sided throat, pierced ring with little bells, cone of eleven rings, long bud, slim pierced parasol of six tiers, four guy chains.
    6 satin gold sheets about 60 x 43 cm, each a little out of plane (bright yellow in the sun, #8a6a2c to #b08a3c in the shade); beaten diamonds on every arris and along the faces. Nothing white, no elephants.
    7 railing 1.35 m: gilded blades full height with dark red bars between them below the red rail, gold posts with buds every 1.8 m; one gate in each side with red and gold lattice piers, a pillar shrine and a lotus vase at every corner.
    8 parasols 6.5 m high on red and gold boxes, poles as thick as a thigh with joints, 2.4 m wide lace hoods."""
    zt = 1.15; o = []; sg = (.34, 1.2, None)[st.lod]; bk = st.pick(.0022, .010, 0); p = (.70, .70, .58, .36); red = redent(3.96, p); q = 3.96
    def S(pr, poly=red, sd=0, cap=(1, 1)):
        pr = np.asarray(pr, float); pr = rows(pr, sg) if sg else pr; pr = pr if st.lod > 1 else fillet(pr, .006, 2); return gold(sheeted(st, np.stack([cham(offs(poly, d), .007) for d, _ in pr]), pr[:, 1], sd, sg, bk if not st.lod else 0, (.68, .52, .30), cap, 1. if poly is red else 0.), .3)
    def slope(p0, p1, z0, z1, sd, n=5): t = np.linspace(0, 1, n if not st.lod else 2); return gold(sheeted(st, np.stack([cham(p0 + (p1 - p0) * e, .007) for e in t]), z0 + (z1 - z0) * t, sd, sg, bk if not st.lod else 0), .3)      # plain leaning faces between two outlines
    P = lambda *a: [(r - q, z) for r, z in a]; tn = lambda x, c: x.tint(c)
    C = lambda *a, g=.06: [(r - q, z) for r, z in crisp(a, g)]
    o += [tn(S(C((4.90, zt, 4.86, 1.73), (4.70, 1.77, 4.66, 2.21), (4.50, 2.25, 4.46, 2.89), (4.28, 2.93, 4.25, 3.40), g=.05), sd=1), (1., 1., 1.)), S(C((4.22, 3.435, 3.84, 3.71), (3.88, 3.745, 3.88, 3.80), (3.86, 3.83, 3.92, 3.88, 3.92, 3.96, 3.86, 4.01), (3.78, 4.045, 3.78, 4.12), (3.84, 4.155, 3.83, 4.42)), sd=2, cap=(0, 0)), S(P((3.60, 4.42), (3.58, 4.46), (3.58, 4.84)), sd=3, cap=(0, 0)), S(C((3.82, 4.84, 3.81, 5.11), (3.68, 5.15, 3.68, 5.22), (3.64, 5.26, 3.70, 5.31, 3.70, 5.44, 3.64, 5.50), (3.67, 5.54, 3.67, 5.64)), sd=4, cap=(1, 0))]
    o += [tn(S(P((3.59, 5.64), (3.61, 5.74), (3.70, 5.89), (3.86, 6.01), (3.86, 6.035)), sd=5, cap=(0, 0)), (1., .97, .93)), S(C((3.91, 6.035, 3.91, 6.10), (3.955, 6.135, 3.955, 6.195), (4.0, 6.23, 3.965, 6.77), g=.07), sd=6, cap=(1, 1))]
    # shoulder (photos ds_court, cmp_DoiSuthep_Chedi): the stepped corners end with the slab; behind their tops stands a calm eight-sided slope of two rows of sheets
    oc = ngonp(8, 1.); sh0, sh1 = oc * 3.34, oc * 2.80; o += [S([(.045, 6.76), (.045, 6.805), (.0, 6.815)], sh0, 7, cap=(0, 0)), slope(sh0, sh1, 6.812, 7.735, 8), S([(-.01, 7.73), (.03, 7.735), (.03, 7.775), (-.02, 7.79), (-.02, 7.81)], sh1, 9, cap=(0, 1))]
    B = [(2.74, 8.43, .30), (2.42, 9.40, .285), (2.10, 10.29, .27), (1.79, 11.13, .25), (1.51, 11.85, .24)]; dod = oc; zb = 7.80
    for i, (r, z, h) in enumerate(B):
        o.append(S([(r + .10 - 1, zb), (r - .06 - 1, zb + (z - zb) * .34)], dod, 10 + i, cap=(0, 0))); o.append(S([(a - 1, b) for a, b in crisp([(r - .06, zb + (z - zb) * .34, r - .06, z - .245), (r - .02, z - .215, r - .02, z - .165), (r - .03, z - .135, r - .03, z - .04), (r, z - .005, r - .03, z + h)], .10)], dod, 20 + i)); zb = z + h - .005
    o += [S([(.27, 12.08), (.27, 12.16), (.21, 12.165), (.19, 12.40), (.145, 12.62), (.05, 12.82), (-.08, 12.96), (-.24, 13.07)], dod, 20), S([(-.22, 13.05), (-.22, 13.14), (-.28, 13.15), (-.28, 13.24), (-.36, 13.26)], dod, 21), S([(-.34, 13.22), (-.26, 13.38), (-.17, 13.50), (-.17, 13.58), (-.26, 13.61), (-.34, 13.68), (-.34, 13.80), (-.26, 13.87), (-.19, 13.92), (-.19, 14.02), (-.24, 14.05), (-.27, 14.30), (-.40, 14.33)], dod, 22)]; N = st.n(48, 12); g1 = 'gilt'
    o += [lathe([(.52, 14.18), (.52, 14.36), (.56, 14.40), (.60, 14.50), (.58, 14.62), (.50, 14.72), (.47, 14.84)], N, g1, r=.006), lace(.655, .665, 15.14, 14.72, 22, n=st.n(3, 1)), ring([(.65, 15.12), (.675, 15.14), (.67, 15.17), (.64, 15.17)], N, g1), ring([(.665, 14.83), (.68, 14.85), (.665, 14.87)], N, g1), gold(lathe(K.rings(.50, .285, 1.74, 14.84, 11 if st.lod < 2 else 4), N, g1), .8), lathe(fillet([(.24, 16.56), (.225, 16.62), (.235, 16.70), (.215, 16.95), (.165, 17.32), (.17, 17.37), (.15, 17.42), (.115, 17.9), (.078, 18.45), (.062, 18.74), (.095, 18.80), (.10, 18.87), (.06, 18.94), (.045, 19.0)], .02), N, g1)]
    if st.lod < 2:
        bl = lathe([(.002, .05), (.016, .045), (.022, .01), (.026, 0)], 7, g1, cap=False) + K.leaf(.045, .035, .003, g1, 0, .5).rot('x', 180); a = np.arange(33) * 2 * np.pi / 33; o.append(arr(bl, rots('z', np.degrees(a)), np.c_[np.cos(a) * .665, np.sin(a) * .665, np.full(33, 14.68)]))
    z = 19.0; o.append(cyl(.022, .012, 2.75, 8, 0, g1).mv(0, 0, z - .05))                              # the crowning parasol
    for i, r in enumerate((.30, .235, .185, .14, .10, .07)): h = .42 - .045 * i; o += [lace(r, r * 1.02, z + h, z + .02, max(8, 14 - i), n=st.n(2, 1)), ring([(r + .004, z + h - .015), (r + .014, z + h), (r + .004, z + h + .015)], st.n(24, 8), g1), lathe([(r, z + h + .005), (r * .5, z + h + .05), (.02, z + h + .07)], st.n(24, 8), g1, cap=False), ring([(r + .006, z + .10), (r + .016, z + .112), (r + .006, z + .124)], st.n(24, 8), g1)]; z += h + .045
    o += [lotusbud(.055, .22, g1, 10).mv(0, 0, z + .05), prism([(0, z + .30), (.13, z + .34), (.16, z + .40), (.10, z + .40), (0, z + .44)], .008, .002, g1), lathe([(.012, z + .2), (.008, z + .52), (.001, z + .56)], 7, g1, cap=False)]
    if st.lod < 2: o += [tube([(math.cos(a) * .29, math.sin(a) * .29, 19.02), (math.cos(a) * .60, math.sin(a) * .60, 16.0), (math.cos(a) * 1.10, math.sin(a) * 1.10, 13.02)], .006, 4, 'steel').tint((.22, .21, .20)) for a in np.radians([20, 110, 200, 290])]
    # beaten ornaments
    L = st.lod; E = []
    if L < 2:
        def cor(d, z, w, h, tilt=0, poly=red, kind='diamond'): P_, a, t = corners(poly, d); E.append(put(rosep(w, h, t[0], lod=L), P_, a, z, tilt))
        def mid(d, z, w, h, every, tilt=0, poly=red, lo=.5, end=0., kind='diamond'): P_, a = edges(poly, d, every, lo, end); E.append(put(rosep(w, h, lod=L if w > .14 else 1), P_, a, z, tilt))
        for r, z in ((4.875, 1.44), (4.675, 1.98), (4.455, 2.60), (4.265, 3.17)): cor(r - q, z, .46, .46, -4); mid(r - q, z, .42, .42, 1.9, -4, lo=1.5); mid(r - q, z, .17, .17, .8, -4, lo=.4)
        cor(4.03 - q, 3.55, .52, .30, -50); mid(4.03 - q, 3.55, .22, .20, 1.0, -50, lo=1.2); mid(3.825 - q, 4.285, .14, .15, .55, 0, lo=.4); cor(3.825 - q, 4.285, .12, .13); mid(3.795 - q, 4.99, .14, .15, .55, 0, lo=.4); cor(3.795 - q, 4.99, .12, .13); cor(3.58 - q, 4.64, .37, .37); mid(3.58 - q, 4.64, .37, .37, 1.6, 0, lo=1.5); mid(3.58 - q, 4.64, .15, .16, .62, 0, lo=.4); cor(3.775 - q, 5.85, .44, .36, 28); mid(3.775 - q, 5.85, .34, .34, 1.6, 28, lo=1.5); mid(3.775 - q, 5.85, .13, .13, .55, 28, lo=.4)
        cor(3.955 - q, 6.52, .36, .38, -3); mid(3.955 - q, 6.52, .33, .35, .80, -3, lo=1.5); mid(3.955 - q, 6.52, .11, .12, .5, -3, lo=.4); 
        for zz, w_, h_, sq in ((7.06, .46, .46, 0), (7.50, .25, .25, 1)):       # two rows of plates on the shoulder: lozenges below, small squares above, on every arris and in the middle of every face
            e_ = (zz - 6.812) / .923; pl = sh0 + (sh1 - sh0) * e_; P_, a_, t_ = corners(pl, .004); E.append(put(rosep(w_, h_, t_[0], lod=L), P_, a_, zz, -29)) if not sq else None; P_, a_ = edges(pl, .004, 9., .5); E.append(put(rosep(w_ * 1.05, h_ * 1.05, lod=L).rot('y', 45 * sq), P_, a_, zz, -30))
            if sq: P_, a_ = edges(pl, .004, 9., .5); wd = np.linalg.norm(pl[1] - pl[0]) / 2 - .19; u_ = np.c_[np.cos(np.radians(a_)), np.sin(np.radians(a_))]; [E.append(put(rosep(w_, h_, lod=max(L, 1)).rot('y', 45), P_ + u_ * wd * e, a_, zz, -30)) for e in (-1, 1)]
        for i, (r, z, h) in enumerate(B): k = 1 - .09 * i; cor(r - 1, z + h * .46, .24 * k, .24 * k, -3, dod); mid(r - 1, z + h * .46, .21 * k, .23 * k, 9., -3, dod, .2); mid(r - .06 - 1, z - .36, .085, .085, 9., 0, dod, .2)
        mid(.165, 12.62, .19, .19, 9., -14, dod, .1, kind='round'); o.append(join(E).tint(st.pick((1., 1., 1.), (.95, .92, .88), 1)))
    # terrace, benches, steps
    mould = [(.16, 0), (.16, .13), (.105, .155), (.105, .225), (.05, .275), (.05, .325), (0, .36), (0, .68), (.05, .715), (.05, .765), (.10, .81), (.155, .895), (.155, 1.07), (.12, zt)]; zw = .45; gates = [2.5 if f % 2 == 0 else -4.0 for f in range(4)]; o.append(suthcourt(st, mould, gates, zt, zw))
    # railing: posts every 1.85 m, a cell in the middle of each side, the gate on the right side near the corner
    yf = 6.2; post = fencepost(st)
    for f in range(4):
        s = [cornershrine(st).mv(-yf, -yf, zt)]; gate = gates[f]
        seg = [(-yf + .38, gate - 1.24), (gate + 1.24, yf - .38)]; s.append(sutgate(st).sc(1, 1, 1.06).mv(gate, -6.62, zw + (zt - zw) / 4))
        for a, b in seg:
            n = max(1, round((b - a) / 1.85)); s.append(fencerun(st, b - a, f * 7 + int(a * 3 + 40)).mv(a, -yf, zt)); s += [post.mv(a + (b - a) * i / n, -yf - .05, zt) for i in range(n + 1)]
        s.append(coarser(st, 1, lotusvase).mv(-yf + .72, -yf + .72, zt))
        u = bigparasol(st, seed=f); u = u.rot('x', (3, -2, 5, -3)[f]).rot('y', (-2, 6, 2, -4)[f]) if st.k == 'H' else u; s.append(u.mv(-7.62, -7.62, 0)); o.append(join(s).rot('z', f * 90))
    p = lemon(join(o))
    if st.k == 'H': p = aged(p, st, 3, .9); p = p + lathe([(.03, 0), (.055, .02), (.06, .05), (.05, .045), (.01, .03)], 10, 'brick', cap=False).mv(-1.4, -7.72, 1.0) + lathe([(.001, 0), (.012, .015), (.006, .04), (.0005, .06)], 7, 'glow', cap=False).mv(-1.4, -7.72, 1.04)
    return p.mv(0, 0, -min(0, p.v[:, 2].min()))
# ------------------------------------------------------------------ Suan Dok, the great chedi
def balpro(h, r=.085):
    """turned vase baluster"""
    return [(r * .95, 0), (r * .95, h * .05), (r * .55, h * .08), (r * .50, h * .12), (r * .80, h * .22), (r, h * .34), (r * .92, h * .46), (r * .55, h * .66), (r * .42, h * .80), (r * .44, h * .84), (r * .72, h * .87), (r * .72, h * .90), (r * .46, h * .925), (r * .62, h * .96), (r * .95, h * .97), (r * .95, h)]
def balrun(st, a, b, h=.95, m='limeclean', sp=.118, w=.22, r=.046, seed=0, foot=.10, cop=.12, ns=10):
    """balustrade between two points (x, y), floor z=0: plinth, turned balusters, moulded coping"""
    a, b = np.array(a, float), np.array(b, float); L = np.linalg.norm(b - a); u = (b - a) / L; an = math.degrees(math.atan2(u[1], u[0])); g = np.random.default_rng(seed); n = max(1, round(L / sp)); x = (np.arange(n) + .5) / n * L; hb = h - foot - cop; o = [box(L, w, foot, .012, m, True).mv(L / 2, 0, 0), box(L, w * .85, cop * .45, .01, m, True).mv(L / 2, 0, h - cop), box(L, w * 1.2, cop * .55, .018, m, True).mv(L / 2, 0, h - cop * .55)]
    if st.lod < 2: k = g.random(n) > st.pick(0, .16, 0); o.append(arr(lathe(balpro(hb, r) if ns > 8 else [q for i, q in enumerate(balpro(hb, r)) if i not in (1, 3, 6, 9, 12, 14)], st.n(ns, 6), m, cap=False), rots('y', g.normal(size=n) * st.pick(.3, 2.2, 0))[k], np.c_[x, 0 * x, 0 * x + foot][k], None, st.tints(n, .05, .02)[k]))
    else: o.append(box(L, w * .3, hb, 0, m, True).mv(L / 2, 0, foot))
    return join(o).rot('z', an).mv(a[0], a[1], 0)
def pier(h, s=.36, m='limeclean', cap=.12): return pstack(rectp(s / 2, s / 2), [(.02, 0), (.02, .10), (0, .13), (0, h - .10), (.03, h - .07), (.03, h - .03), (.065, h), (.065, h + cap * .5), (0, h + cap)], m, b=.012, r=.008)
def goldtip(st, h=1.5, r=.19, n=4):
    """gilded tin parasol for the point of a white chedi: flared tiers with a dark red hem, rod and a small vane"""
    N = st.n(18, 7); o = [cyl(.016, .008, h * .98, 6, 0, 'gilt')]; z = h * .06
    for i in range(n): q = r * (1 - i / (n + .6)); d = h * .115; o += [lathe([(q * .45, z + d), (q * .55, z + d * .6), (q * .86, z + d * .2), (q, z)], N, 'gilt', cap=False), lathe([(q, z), (q * 1.05, z - .03), (q * .92, z - .035), (q * .5, z + d * .3)], N, 'lacquer', cap=False)]; o += [arr(K.leaf(.06, .05, .006, 'gilt', 0, .6).rot('x', 180), rots('z', np.arange(9) * 40 + 90), np.c_[np.cos(np.radians(np.arange(9) * 40)) * q * 1.02, np.sin(np.radians(np.arange(9) * 40)) * q * 1.02, np.full(9, z + .005)])] if not st.lod else []; z += d * 1.05
    o += [lathe([(.012, z), (.045, z + h * .05), (.03, z + h * .12), (.012, z + h * .24)], N, 'gilt', cap=False), prism([(0, h * .86), (.10, h * .89), (.14, h * .95), (.07, h * .93), (0, h * .97)], .006, .001, 'gilt')]; return join(o)
def malai(r, z0, z1, k=.055):
    """one of the three swelling rings of a Lanna bell chedi: groove, fillets, a round belt that slopes back at the top"""
    h = z1 - z0; return [(r * (1 - .13), z0), (r * (1 - .115), z0 + h * .10), (r * (1 - .085), z0 + h * .12), (r * (1 - .085), z0 + h * .20), (r * (1 - .035), z0 + h * .24), (r, z0 + h * .34), (r * (1 + .006), z0 + h * .48), (r * .985, z0 + h * .62), (r * .93, z0 + h * .76), (r * .87, z0 + h * .84), (r * .87, z0 + h * .92), (r * .84, z0 + h * .95), (r * .83, z1)]
def cornerchedi(st, h=9.9, seed=0):
    """white satellite chedi of the platform: three round belts, bell, box throat, ringed cone and gilded parasol"""
    k = h / 9.9; N = st.n(40, 14); m = 'limeclean'; T = lambda a: [(r * k, z * k) for r, z in a]; p = [(1.14, 0), (1.14, .12), (1.07, .16), (1.05, .30), (1.05, 1.36), (1.01, 1.375), (1.01, 1.40), (1.10, 1.415), (1.10, 1.50), (1.02, 1.52), (1.02, 1.69), (1.06, 1.75), (1.16, 1.815), (1.175, 1.835), (1.175, 2.0), (1.15, 2.09), (1.09, 2.17), (1.04, 2.18), (1.04, 2.21), (.99, 2.27), (.90, 2.335), (.85, 2.345), (.85, 2.53), (.82, 2.54), (.82, 2.565), (.905, 2.58), (.905, 2.665), (.83, 2.68), (.83, 2.86), (.86, 2.92), (.93, 2.975), (.94, 2.995), (.94, 3.15), (.91, 3.25), (.85, 3.33), (.80, 3.34), (.80, 3.37), (.755, 3.43), (.68, 3.465), (.63, 3.475), (.63, 3.56), (.68, 3.585), (.75, 3.605), (.75, 3.70), (.70, 3.735), (.585, 3.80), (.555, 3.90), (.535, 4.0), (.52, 4.2), (.505, 4.42), (.46, 4.56), (.39, 4.66), (.28, 4.73)]
    o = [lathe(T(fillet(np.array(p), .012, 1) if not st.lod else p), N, m).cp(m=np.full(1, 0)) if False else lathe(T(fillet(np.array(p), .012, 1) if not st.lod else p), N, m)]; nr = 15 if st.lod < 2 else 3
    o += [pstack(rectp(.30 * k, .30 * k), T([(.075, 4.58), (.075, 4.66), (.03, 4.675), (.03, 4.72), (0, 4.735), (0, 4.95), (.03, 4.965), (.03, 5.0), (.065, 5.01), (.065, 5.07), (.11, 5.09), (.11, 5.20), (.06, 5.24), (-.08, 5.27)]), m, b=.008, r=.005), lathe(T([(.215, 5.22), (.205, 5.55), (.235, 5.58), (.28, 5.62), (.285, 5.64), (.285, 5.70), (.24, 5.73)] + [q for i in range(nr) for q in ((lambda r, z, d: [(r * .86, z), (r, z + d * .22), (r, z + d * .62), (r * .86, z + d * .88)])(.225 - .140 * i / nr, 5.74 + 1.45 * i / nr, 1.45 / nr))] + [(.075, 7.20), (.10, 7.24), (.10, 7.30), (.06, 7.34), (.018, 8.42)]), st.n(20, 8), m)]
    o.append(goldtip(st, 1.5 * k, .19 * k).mv(0, 0, 8.40 * k)); p = join(o); return p.tint(st.tints(1, .03, .01, )[0])
def ogee(w, h, z, n=17, p=1.0):
    """half outline of a Lanna arch gable from (w, z) up to the point (0, z+h): bulges first, then draws in"""
    t = np.linspace(0, 1, n); x = w * (np.cos(t * np.pi / 2) ** .9) * (1 - .10 * np.sin(t * np.pi) ** 2 * p); return np.c_[x, z + h * (.80 * np.sin(t * np.pi / 2) ** .92 + .20 * t ** 4)]
def beads(st, P, y, r, m='limewash', sp=None):
    """string of small knobs along a line in the x-z plane"""
    if st.lod: return Part()
    P = np.asarray(P, float); L = np.linalg.norm(np.diff(P, axis=0), axis=1).sum(); q = resample(np.c_[P[:, 0], np.full(len(P), y), P[:, 1]], max(2, int(L / (sp or r * 2.6)))); return arr(lathe([(r, 0), (r * .8, r * .55), (r * .05, r * .8)], 6, m, cap=False).rot('x', 90), None, q)
def suanarch(st, d=1.55):
    """gate arch at the head of the four stairs: two pairs of flowered pillars, leaf-shaped shoulders, ogee gable with a serpent moulding; about 4.2 m wide"""
    m = 'limeclean'; f = 'stuccoflower'; s_ = 'stuccoscroll'; o = []; ow, oh = .78, 3.55
    for s in (-1, 1):
        def pil(x0, x1, dd, h, bt=0.):
            c = (x0 + x1) / 2; w = (x1 - x0) / 2; q = [pstack(rectp(w, dd / 2), [(.09, 0), (.09, .22), (.03, .30), (.03, .36), (0, .40)], m, r=.008), pstack(rectp(w, dd / 2), [(bt, .38), (0, h)], f, r=0, cap=(0, 0)), pstack(rectp(w, dd / 2), [(.0, h - .02), (.04, h + .01), (.04, h + .07), (.0, h + .10)], m, r=.006), pstack(rectp(w, dd / 2), [(0, h + .08), (0, h + .20), (.07, h + .36), (.10, h + .38)], s_, r=.006, cap=(0, 0)), pstack(rectp(w, dd / 2), [(.10, h + .38), (.13, h + .42), (.13, h + .55), (.05, h + .58)], m, r=.01)]; o.append(join(q).mv(s * c, 0, 0)); o.extend([beads(st, [(s * (x0 - .10), h + .47), (s * (x1 + .10), h + .47)], e * (dd / 2 + .13), .035).rot('z', 0 if e < 0 else 0) for e in (-1,)])
        pil(ow, 1.34, d, 2.30); pil(1.30, 2.0, d * .82, 2.62, .10)
        ear = np.array([(1.22, 3.2), (2.10, 3.2), (2.24, 3.42), (2.26, 3.72), (2.14, 4.02), (1.92, 4.26), (1.86, 4.44), (1.92, 4.60), (1.70, 4.50), (1.50, 4.30), (1.36, 4.05), (1.24, 3.7)]) * [s, 1]; ce = ear.mean(0); o.append(prism(ear, d * .80, .03, m)); inn = ce + (ear - ce) * .80; o += [prism(inn, d * .80 + .05, .02, s_), beads(st, np.r_[inn, inn[:1]] * [1, 1], -d * .40 - .03, .028), emb(.34, .40, 'round', 0, m, .04, st.lod).mv(ce[0] + s * .02, -d * .40 - .03, ce[1] - .05)]
    ar = lambda w, h, z, n=15: np.r_[np.c_[w * np.cos(np.linspace(0, np.pi / 2, n)) ** .8, z + h * np.sin(np.linspace(0, np.pi / 2, n))], (np.c_[w * np.cos(np.linspace(0, np.pi / 2, n)) ** .8, z + h * np.sin(np.linspace(0, np.pi / 2, n))] * [-1, 1])[::-1][1:]]
    full = lambda q: np.r_[q, (q * [-1, 1])[::-1][1:]]; G = full(ogee(1.42, 2.35, 2.90)); A_ = ar(ow, .85, 2.70)
    ring_ = lambda o_, i_: np.r_[o_, [[i_[-1][0] if False else -abs(o_[-1][0]) * 1.0, i_[-1][1]]], i_[::-1], [[abs(o_[0][0]), i_[0][1]]]]
    o.append(prism(ring_(G, A_), d * .92, .02, m)); g2 = full(ogee(1.24, 2.02, 2.92)); a2 = ar(ow + .13, .92, 2.76); o.append(prism(ring_(g2, a2), d * .92 + .10, .025, s_)); g3 = full(ogee(1.42, 2.35, 2.90)); y = -d * .46 - .03
    for q, r in ((g3, .06), (g2, .045), (full(ogee(1.02, 1.60, 2.95)), .05), (a2, .04)): p_ = np.c_[q[:, 0], np.full(len(q), y - (.04 if r != .06 else -.02)), q[:, 1]]; o += [tube(p_, r, 7, m), tube(p_ * [1, -1, 1], r, 7, m)]
    for q in (full(ogee(1.34, 2.20, 2.91)), full(ogee(1.12, 1.80, 2.93))): o.append(beads(st, q, y - .02, .030))
    for s in (-1, 1): o += [K.horn(np.array([(s * .88, y - .02, 2.78), (s * 1.16, y - .10, 2.72), (s * 1.38, y - .10, 2.90), (s * 1.40, y - .06, 3.16), (s * 1.24, y - .04, 3.26), (s * 1.16, y - .02, 3.12)]), np.array([.07, .12, .13, .10, .07, .03]), m, .5, 8), join([K.leaf(.30, .16, .05, m, .5 * s).rot('y', s * a).mv(s * x, y - .03, z) for a, x, z in ((70, 1.36, 2.92), (40, 1.40, 3.12), (15, 1.30, 3.30))])]
    if st.lod < 2: o += [emb(.60, .62, 'round', 0, m, .05, st.lod).mv(0, y - .02, 4.02)] + [K.leaf(.42, .20, .05, m, s * .4).rot('y', s * a).mv(s * .20, y - .02, 4.0) for s in (-1, 1) for a in (40, 80)] + [K.leaf(.55, .26, .05, m, 0).mv(0, y - .02, 4.24)]
    o += [pstack(rectp(.30, .30), [(.04, 5.05), (.04, 5.22), (.07, 5.26), (.07, 5.34), (0, 5.40), (-.06, 5.62), (-.17, 6.25), (-.25, 6.75)], m, r=.01)] + [K.leaf(.62, .42, .05, m, 0).rot('x', -12).mv(0, -.33, 5.36).rot('z', a) for a in range(0, 360, 90)]; o.append(goldtip(st, 1.45, .15).mv(0, 0, 6.70)); return join(o)
def scalebody(st, path, r, m, sz=.13, sx=1., k=28, col=None, half=False, step=.034, amp=.15, tint=None):
    """scaled serpent body along a path; r: one radius or one per path point"""
    P0 = catmull(path, 8); L0 = np.r_[0, np.linalg.norm(np.diff(P0, axis=0), axis=1).cumsum()]; n = max(8, int(L0[-1] / (step * (1, 4, 10)[st.lod]))); P = resample(P0, n); k = (k, 12, 8)[st.lod]; rr = np.interp(np.linspace(0, 1, n), np.linspace(0, 1, len(np.atleast_1d(r))), np.atleast_1d(r)); L = np.r_[0, np.linalg.norm(np.diff(P, axis=0), axis=1).cumsum()]; T = nz(np.gradient(P, axis=0)); X = np.broadcast_to([1., 0, 0], T.shape); X = nz(X - T * (X * T).sum(1, keepdims=True)); Y = np.cross(X, T); a = 2 * np.pi * np.arange(k) / k; b = K.scales(n, k, L[-1], float(rr.mean()), sz) if st.lod == 0 else np.full((n, k), .5); R = rr[:, None] * (1 + amp * b); Q = P[:, None] + X[:, None] * (np.cos(a)[None] * R * sx)[..., None] + Y[:, None] * (np.sin(a)[None] * R)[..., None]; g = orient(grid(Q, m, np.stack(np.meshgrid(L, np.arange(k + 1) / k * 2 * np.pi * rr.mean(), indexing='ij'), -1), wv=True)); c = (.80 + .20 * b)[..., None] * np.ones(3); c = c * np.array(tint)[None, None] if tint is not None else c; return g.cp(c=c.reshape(-1, 3)), P, T
def scaleplate(w, h, d, m):
    """one hammered scale: domed, round free end with a lip; x across, z towards the free end, front to -y"""
    X = [(-.5, 0, .10), (0, 0, .45), (.5, 0, .10), (-.5, .55, .45), (0, .55, 1.0), (.5, .55, .45), (-.31, .87, .60), (0, 1., .95), (.31, .87, .60)]; V = [(a * w, -c * d, b * h) for a, b, c in X] + [(a * w * .97, d * .25, b * h * .97) for a, b, c in (X[3], X[6], X[7], X[8], X[5])]
    F = np.array([(0, 1, 4, 3), (1, 2, 5, 4), (3, 4, 7, 6), (4, 5, 8, 7), (3, 6, 10, 9), (6, 7, 11, 10), (7, 8, 12, 11), (8, 5, 13, 12)]); V = np.array(V, float); p = Part(V, F, uv=V[F][..., [0, 2]], m=np.full(len(F), mid(m)), c=np.r_[[[.55] * 3] * 3, [[1.] * 3] * 6, [[.35] * 3] * 5]); return p if normals(p)[4, 1] < 0 else p.flip()
def platedbody(st, path, r, m, sz=.11, tail=-1, crest=.15, tint=(1, 1, 1), base=.4, crestm=None, seed=0, bare=.25):
    """naga body on a stair wall: every scale is a plate of its own, free ends towards the tail (tail -1: the path starts there), along the back a row of flame leaves. bare: share of the round at the bottom without scales, it lies on the wall"""
    P = resample(catmull(path, 8), st.n(46, 16)); n = len(P); r = np.atleast_1d(r); rr = np.interp(np.linspace(0, 1, n), np.linspace(0, 1, len(r)), r); T = nz(np.gradient(P, axis=0)); X = np.broadcast_to([1., 0, 0], T.shape); X = nz(X - T * (X * T).sum(1, keepdims=True)); U = np.cross(X, T); U = U * np.where(U[:, 2:] < 0, -1, 1); L = np.r_[0, np.linalg.norm(np.diff(P, axis=0), axis=1).cumsum()]; tint = np.array(tint, float)
    k = st.n(16, 8); a = np.arange(k) * 2 * np.pi / k; Q = P[:, None] + X[:, None] * (np.sin(a)[None] * rr[:, None])[..., None] + U[:, None] * (np.cos(a)[None] * rr[:, None])[..., None]; o = [orient(grid(Q, m, np.stack(np.meshgrid(L, np.arange(k + 1) / k * 2 * np.pi * rr.mean(), indexing='ij'), -1), wv=True)).tint(tint * (base if st.lod < 2 else .8)), ngon(Q[0], m, True), ngon(Q[-1], m)]
    at = lambda s: [np.stack([np.interp(s, L, V[:, j]) for j in range(3)], 1) for V in (P, T, X, U)] + [np.interp(s, L, rr)]
    if st.lod < 2:
        q = sz * (1, 1.9)[st.lod]; ph = q * .66; s = np.arange(ph * .6, L[-1] - ph * .2, ph); nc = max(6, round(2 * np.pi * rr.mean() / q)); I, C = np.meshgrid(np.arange(len(s)), np.arange(nc), indexing='ij'); I, C = I.ravel(), C.ravel(); a = (C + (I % 2) * .5) / nc * 2 * np.pi; kp = np.cos(a) > -math.cos(math.pi * bare); g = np.random.default_rng(seed); kp &= g.random(len(a)) > st.pick(0, .05, 0); I, a = I[kp], a[kp]; p, t_, x, u, R_ = at(s[I] - tail * ph * -.45 * 0); N = x * np.sin(a)[:, None] + u * np.cos(a)[:, None]; D = t_ * tail; B = np.cross(-N, D); w = R_ / rr.mean()
        o.append(arr(scaleplate(q * .98, q * 1.02, q * .20, m), np.stack([B, -N, D], -1), p + N * (R_ + .001)[:, None], np.c_[w, np.ones(len(w)), np.ones(len(w))], tint * g.uniform(.82, 1.12, (len(w), 1))))
        if crest: s = np.arange(crest * .4, L[-1] - crest * .3, crest * .72 * (1, 1.8)[st.lod]); p, t_, x, u, R_ = at(s); D = nz(u + t_ * tail * .55); N = np.cross(D, x); lf = K.leaf(crest, crest * .62, crest * .20, crestm or m, .35, .9, 5).rot('z', 90); o.append(arr(lf, np.stack([-N, x, D], -1) if np.linalg.det(np.stack([-N[0], x[0], D[0]], -1)) > 0 else np.stack([N, x, D], -1), p + u * (R_ - .012)[:, None], None, tint * g.uniform(.9, 1.1, (len(s), 1))))
    return join(o)
def nagahost(st, heads=5, m='limewash', H=2.5, W=.95, vox=.045, hood='stuccoscroll', chest=None, crestm=None, tint=(1, 1, 1), belly=(1, 1, 1), hs=.62, hl=1, mouth='limewash', pl_=5):
    """many-headed naga king that rears up out of the foot of a banister (body arrives from +y): barrel chest with columns of scales and of broad plates, a fan of heads, a pointed hood. Origin: ground below the chest, looks to -y"""
    path = np.array([(0, 1.15, .62), (0, .72, .40), (0, .25, .36), (0, -.12, .52), (0, -.28, .86), (0, -.20, 1.22), (0, -.06, 1.50), (0, .02, 1.72)]) * [1, 1, H / 2.5]; wx = np.array([.30, .36, .44, .50, .50, .46, .40, .36]) * W / .95; wy = np.array([.28, .32, .36, .36, .32, .26, .21, .17]); n, k = ((74, 40), (30, 20), (12, 10))[st.lod]; P = resample(catmull(path, 8), n); t = np.linspace(0, 1, n); rx, ry = np.interp(t, np.linspace(0, 1, 8), wx), np.interp(t, np.linspace(0, 1, 8), wy); T = nz(np.gradient(P, axis=0)); X = np.broadcast_to([1., 0, 0], T.shape); Y = np.cross(X, T); a = 2 * np.pi * np.arange(k) / k; L = np.r_[0, np.linalg.norm(np.diff(P, axis=0), axis=1).cumsum()]; ca, sa = np.cos(a), np.sin(a); d = K.scales(n, k, L[-1], .42, .105) if not st.lod else np.full((n, k), .5)
    col = ca[None] * rx[:, None] / wx.max(); q = col * pl_ / 2 + .5; f = np.abs(q % 1 - .5) * 2; odd = (np.floor(q) % 2) == (0 if pl_ % 4 == 1 else 1); ch = ((L[:, None] / .135 + np.abs(f) * .30) % 1); plates = np.where(ch < .82, .55 + .45 * ch, .12); d = np.where(odd, plates, d * .75); d = np.where(f > .88, 1.0, d); d = d if not st.lod else np.full((n, k), .5); amp = .040; Q = P[:, None] + X[:, None] * (ca[None] * (rx[:, None] + amp * d))[..., None] + Y[:, None] * (sa[None] * (ry[:, None] + amp * d))[..., None]; g = orient(grid(Q, chest or m, np.stack(np.meshgrid(L, a * .42, indexing='ij'), -1)[:, np.r_[np.arange(k), k - 1]], wv=True)); c = (.72 + .28 * d)[..., None] * np.where(odd[..., None], np.array(belly, float), np.array(tint, float)); o = [g.cp(c=c.reshape(-1, 3)), ngon(Q[-1], m), ngon(Q[0], m, True)]
    top = P[-1]; hk = lambda e: coarser(st, e, lambda q: K.nagahead(q, m, vox * (1, 1.6, 2.6)[st.lod], tint=tint, crestm=crestm, mouth=mouth)); hd, hd2 = hk(hl), hk(hl + 1); s1 = H / 2.5
    hw = W * .92; hp = np.array([(.30, -.25), (.55, .05), (.66, .40), (.60, .75), (.42, 1.08), (.20, 1.36), (0, 1.62)]) * [hw / .87, s1]; hp = catmull(hp, 4); poly = np.r_[hp, (hp * [-1, 1])[::-1][1:]]; o += [prism(poly, .16, .05, m).tint(tint).rot('x', -8).mv(0, top[1] + .16, top[2] - .05), prism(poly * [.84, .84] + [0, .10], .20, .03, hood).rot('x', -8).mv(0, top[1] + .155, top[2] - .05)]
    if st.lod < 2: e = resample(np.c_[poly, 0 * poly[:, 0]], int(22 * s1) + 10)[1:-1, :2]; c0 = np.array([0, .5 * s1]); an = np.degrees(np.arctan2(e[:, 0] - c0[0], e[:, 1] - c0[1])); o.append(arr(K.leaf(.20, .15, .05, crestm or m, 0, .7).tint((1, 1, 1) if crestm else tint), rots('x', np.full(len(e), -8.)) @ rots('y', an), np.c_[e[:, 0], np.full(len(e), top[1] + .16) - (e[:, 1]) * math.sin(math.radians(-8)) * -1 * -1, e[:, 1] * math.cos(math.radians(8)) + top[2] - .05]))
    for i in range(heads):
        u = i - (heads - 1) / 2; v = u / max(1, (heads - 1) / 2); sc = hs * s1 * (1 - .22 * abs(v)); pos = top + [v * W * .56, -.02 - .16 * (1 - abs(v)), (.34 - .40 * v * v) * s1]; o.append((hd2 if abs(v) > .9 else hd).mv(0, -.12, .36).sc(sc).rot('z', v * 34).rot('y', v * 18).mv(pos)); o.append(tube(catmull([(P[-8][0] + v * W * .30, P[-8][1] - .02, P[-8][2]), (pos[0] * .92, pos[1] + .06, pos[2] - .12), (pos[0], pos[1] - .02, pos[2] + .10 * sc)], 4), np.linspace(.15, .115, 9) * s1 * (1 - .15 * abs(v)), st.n(12, 7), m).tint(tint))
    for s in (-1, 1):                                                           # scroll waves along the flanks, where the makara lets the body go
        for z, y, b in ((.18, .95, .30), (.16, .55, .26), (.20, .15, .24), (.55, .30, .26), (.95, .12, .24), (1.30, .08, .22)): o.append(K.horn(np.array([(s * W * .42, y + .20, z), (s * W * .56, y, z - .02), (s * W * .54, y - b * .5, z + b * .55), (s * W * .47, y - b * .1, z + b * .95), (s * W * .45, y + b * .25, z + b * .7)]) * [1, 1, s1], np.array([.05, .085, .08, .05, .012]), crestm or m, .5, 7).tint((1, 1, 1) if crestm else tint))
    return join(o)
@asset('WatSuanDok_GreatChedi', 'Suan Dok', 'พระธาตุเจดีย์ใหญ่ วัดสวนดอก')
def suandok(st):
    """Read from photographs (Commons: วัดสวนดอก.JPG, วัดสวนดอก-2, วัดสวนดอก-4, 021 Gilded Chedi); camera solved from the first one, 12 px off on 2460:
    1 round Sukhothai bell chedi, all gold; foot 10.2 m across, bell 6.1 m, 33 m from platform to tip; tall and slender, the body steps in three times.
    2 body: wrinkled foot drum with saffron cloth, smooth drum, then three swelling belts (r 4.86, 3.96, 3.37) with bundles of thin fillets; steep bell with full round shoulders, small gilded lamp spouts on it.
    3 square throat faced with glass flowers in blue, amber, green and violet, heavy dark cornice; short gold colonnade in the shade of a round hem of pierced plates; cone of 16 rings, slim neck, metal parasol.
    4 white platform 12.6 m square, wall 2.4 m high, thick projecting slab, balustrade of turned vases; no windows, no elephants.
    5 four stairs, each with an ogee gate arch 4.2 m wide: flowered pillars, leaf-shaped shoulders like ears, gold tip.
    6 banisters are scaled naga bodies; at the foot a five-headed naga with a chest like a barrel and a pointed hood, about 2.6 m high.
    7 four round white chedis 9.9 m high on the corners of the platform, gold tin parasols.
    8 low outer terrace 26 m square with a second balustrade. Limewash #eeebe1, grey streaks below the slab, hairline cracks; gold #d9a52e, orange-brown in the grooves."""
    m = 'limeclean'; B = 6.3; z1 = .85; zp = z1 + 2.90; T = 13.1; o = []; N = st.n(128, 28); gl = lambda p: gold(p, .5)
    pr = [(4.80, 0), (4.78, .25), (4.70, .36), (4.66, 1.5), (4.64, 2.36), (4.64, 2.41), (4.55, 2.42), (4.55, 2.47), (4.67, 2.48), (4.67, 2.59), (4.53, 2.62), (4.49, 2.72), (4.50, 3.3), (4.47, 3.86), (4.36, 3.875), (4.36, 3.93), (4.60, 3.945), (4.60, 4.10), (4.34, 4.12), (4.36, 4.19), (4.50, 4.29), (4.77, 4.385), (4.80, 4.40), (4.80, 4.485), (4.69, 4.495), (4.69, 4.535), (4.81, 4.545), (4.81, 4.70), (4.77, 4.84), (4.68, 5.02), (4.61, 5.16), (4.59, 5.30), (4.48, 5.31), (4.48, 5.355), (4.62, 5.365), (4.61, 5.46), (4.55, 5.64), (4.46, 5.83), (4.33, 6.03), (4.17, 6.22), (3.99, 6.37), (3.88, 6.38), (3.88, 6.43), (3.98, 6.44), (3.97, 6.53), (3.68, 6.545), (3.74, 6.60), (3.90, 6.685), (3.92, 6.70), (3.88, 6.86), (3.80, 7.02), (3.74, 7.10), (3.46, 7.115), (3.45, 7.22), (3.54, 7.35), (3.72, 7.455), (3.79, 7.475), (3.79, 7.56), (3.68, 7.57), (3.68, 7.62), (3.845, 7.635), (3.855, 7.80), (3.85, 7.965), (3.78, 7.975), (3.78, 8.01), (3.84, 8.02), (3.83, 8.35), (3.80, 8.55), (3.74, 8.72), (3.65, 8.86), (3.54, 9.02), (3.40, 9.16), (3.24, 9.255), (3.09, 9.265), (3.09, 9.315), (3.20, 9.335), (3.32, 9.365), (3.33, 9.385), (3.33, 9.59), (3.28, 9.62), (3.03, 9.635), (3.04, 9.70), (3.13, 9.82), (3.30, 9.915), (3.35, 9.935), (3.35, 10.06), (3.29, 10.13), (3.15, 10.26), (3.04, 10.45), (2.97, 10.70), (2.945, 11.0), (2.95, 12.2), (2.985, 12.9), (2.975, 13.35), (2.93, 13.75), (2.84, 14.15), (2.69, 14.55), (2.48, 14.90), (2.19, 15.20), (1.80, 15.45), (1.35, 15.62), (.9, 15.70)]
    d = pr if st.lod == 2 else fillet(np.array(rows(pr, (.20, .8, 9)[st.lod])), .009, 1); bd = grooved(lathe(d, N, 'goldskin', cap=False), pr, (.70, .36, .17), .30, .10); bd = bd.cp(v=bd.v + normals(bd) * (vnoise(bd.v, 1.3, 5, 3) * st.pick(.012, .06, 0) * np.interp(bd.v[:, 2], [0, 2.4, 4, 12, 16], [2.6, 1.8, .8, .8, .4]))[:, None]); o.append(bd)
    if st.k != 'H': th = np.linspace(0, 2 * np.pi, N + 1)[:-1]; zz = np.linspace(.10, 1.45, 14 if not st.lod else 4); P = np.stack([np.stack([np.cos(th) * R, np.sin(th) * R, Z], 1) for z_ in zz for Z in [z_ + .13 * np.sin(th * 5 + 1) * (.4 + .6 * (z_ > .5)) + .05 * np.sin(th * 13)] for R in [np.interp(z_, [.1, 1.45], [4.98, 4.73]) + .045 * np.sin(z_ * 24 + 5 * np.sin(th * 3) + th * 9) + .02]]); o.append(orient(grid(P, 'cloth', None, wv=True)).tint((1.35, .55, .08)))
    a = np.radians(np.arange(8) * 45 + 22); o.append(arr(cyl(.055, .06, .26, 10, .01, 'gilt') + lathe([(.075, .20), (.08, .28), (.06, .28)], 10, 'gilt', cap=False), rots('z', np.degrees(a)) @ rots('y', np.full(8, 42.)), np.c_[np.cos(a) * 2.12, np.sin(a) * 2.12, np.full(8, 15.14)]))
    # throat with glass flowers
    g = np.random.default_rng(4); hb = rectp(.95, .95); o += [gl(pstack(rectp(1.02, 1.02), [(.42, 15.60), (0, 16.10), (-.10, 16.15)], 'goldskin')), pstack(hb, [(0, 16.0), (0, 17.05)], 'steel', cap=(0, 0)).tint((.16, .20, .18)), pstack(hb, [(0, 17.02), (.10, 17.06), (.16, 17.12), (.34, 17.16), (.36, 17.20), (.36, 17.42), (.30, 17.46), (.22, 17.62), (.0, 17.66)], 'steel', r=.008).tint((.20, .26, .20))]; pal = np.array([(.06, .16, .62), (.78, .40, .05), (.05, .42, .12), (.34, .05, .16), (.10, .30, .55), (.66, .30, .06)])
    if st.lod < 2:
        s_ = .235; tl = box(s_ * .96, .02, s_ * .96, .004, 'mirrorblue' if False else 'glaze' if 'glaze' in MATS else 'paint'); fl = emb(.19, .19, 'flower', 0, 'paint', .012, 0).mv(0, -.012, 0)
        for f in range(4):
            x, z = np.meshgrid((np.arange(8) - 3.5) * s_, 16.10 + (np.arange(4) + .5) * s_); x, z = x.ravel(), z.ravel(); c = pal[(np.arange(32) * 5 + np.arange(32) // 8 * 3 + f) % 6] * (1 + g.normal(size=(32, 1)) * .2); q = np.c_[x, np.full(32, -.955), z]; o += [arr(tl, None, q, None, c).rot('z', f * 90), arr(fl, None, q, None, np.clip(c * 1.9 + .12, 0, 1)).rot('z', f * 90)]; x = (np.arange(10) - 4.5) * .262; q = np.c_[x, np.full(10, -1.315), np.full(10, 17.31)]; o.append(arr(tl.sc(1, 1, .82), None, q, None, pal[(np.arange(10) * 3 + f) % 6] * .8).rot('z', f * 90))
    a = np.arange(14) * 2 * np.pi / 14; o += [cyl(.78, .78, 1.5, st.n(24, 9), 0, 'lacquer').mv(0, 0, 17.6), arr(lathe([(.10, 0), (.10, .06), (.055, .12), (.05, .8), (.09, .95), (.11, 1.1), (.13, 1.25)], st.n(10, 6), 'gilt', cap=False), None, np.c_[np.cos(a) * .98, np.sin(a) * .98, np.full(14, 17.64)]), lathe([(1.58, 19.30), (1.52, 19.42), (1.36, 19.62), (1.34, 19.74), (1.24, 19.78), (1.28, 19.92), (1.24, 20.06), (1.12, 20.10)], st.n(72, 16), 'gilt', cap=False), lathe([(1.56, 19.28), (.8, 19.10)], st.n(48, 12), 'lacquer', cap=False)]; o[-1] = o[-1] if normals(o[-1])[0, 2] < 0 else o[-1].flip()
    n = 30; a = (np.arange(n) + .5) * 2 * np.pi / n; w = 2 * np.pi * 1.60 / n; pl = prism([(-w * .48, .72), (-w * .48, .10), (-w * .24, .03), (0, 0), (w * .24, .03), (w * .48, .10), (w * .48, .72)], .02, .005, 'gilt') + emb(w * .7, .46, 'diamond', 0, 'goldemboss', .018, max(1, st.lod)).mv(0, -.012, .40) + box(w * .9, .03, .03, .004, 'gilt').mv(0, -.005, .66); o.append(arr(pl.rot('x', -7), rots('z', np.degrees(a) + 90), np.c_[np.cos(a) * 1.60, np.sin(a) * 1.60, np.full(n, 18.62)]).tint((1, .9, .7)))
    if st.lod < 2: o.append(arr(lathe([(.003, .16), (.02, .13), (.03, .02), (.036, 0)], 7, 'gilt', cap=False) + K.leaf(.07, .06, .004, 'gilt', 0, .6).rot('x', 180), rots('z', np.degrees(a)), np.c_[np.cos(a + .1) * 1.58, np.sin(a + .1) * 1.58, np.full(n, 18.50)]))
    o += [(lambda pr: grooved(lathe(pr, st.n(48, 12), 'gilt', cap=False), pr, (.62, .30, .14), .2, .06))([q for i in range(17 if st.lod < 2 else 5) for q in (lambda r, z, d: [(r * .84, z), (r * .99, z + d * .16), (r, z + d * .36), (r * .955, z + d * .62), (r * .80, z + d * .74), (r * .80, z + d * .98)])(1.16 - .89 * (i / (17 if st.lod < 2 else 5)) ** .93, 20.08 + 6.75 * i / (17 if st.lod < 2 else 5), 6.75 / (17 if st.lod < 2 else 5))]), gl(lathe([(.25, 26.8), (.30, 26.9), (.30, 27.0), (.24, 27.06), (.24, 27.2), (.29, 27.28), (.27, 27.42), (.17, 27.6), (.12, 29.0), (.13, 29.1), (.10, 29.3), (.085, 29.9)], st.n(24, 8), 'gilt', cap=False)), goldtip(st, 3.3, .52, 5).mv(0, 0, 29.6)]
    top = [q.mv(0, 0, zp) for q in o]; o = []
    # platform, slab, balustrade, corner chedis
    sg = (.6, 2., None)[st.lod]; wl = pstack(rectp(B - .16, B - .16), [(.10, z1), (.10, z1 + .22), (.04, z1 + .30), (0, z1 + .34), (0, zp - .44)], m, b=.02, seg=sg, cap=(0, 0)); sl = pstack(rectp(B, B), [(-.12, zp - .46), (0, zp - .42), (0, zp - .03), (-.03, zp)], m, b=.02, seg=sg, cap=(1, 1)); o += [wl, sl]; ya = B + .38; Y0 = B + 1.18; run = 3.85; w2 = 2.10
    for f in range(4):
        s = []; s.append(cornerchedi(st).mv(5.12, -5.12, zp)); s.append(pier(.95, .40).mv(B - .22, -B + .22, zp)); s += [balrun(st, (q * 2.35, -B + .22), (q * (B - .42), -B + .22), .95, sp=.150, ns=8, seed=f * 2 + (q > 0)).mv(0, 0, zp) for q in (-1, 1)]; s += [pstack(rectp(2.45, .70), [(-.04, z1), (-.04, zp - .44), (0, zp - .42), (0, zp - .03), (-.03, zp)], m, b=.02, seg=sg).mv(0, -B - .48, 0), suanarch(st).mv(0, -ya, zp)]
        s.append(K.stairs(st, w2 * 2, 2.90, run, m, 16).mv(0, -Y0 - run, z1)); s.append(box(w2 * 2, .03, .17, .004, 'tileglaze' if 'tileglaze' in MATS else 'paver').tint((1.4, .95, .45)).mv(0, -Y0 - run - .012, z1 + .09))
        for q in (-1, 1):
            x = q * (w2 + .22); side = prism([(0, 0), (run + .1, 0), (run + .1, 2.90 - .02), (run - .05, 2.90 - .02), (0, .22)], .44, .02, m).rot('z', 90).mv(x, -Y0 - run, z1); s.append(side); pth = [(x, -Y0 - run + .30, z1 + .62), (x, -Y0 - run * .75, z1 + 1.02), (x, -Y0 - run * .5, z1 + 1.72), (x, -Y0 - run * .2, z1 + 2.58), (x, -Y0 + .02, z1 + 3.10), (x, -Y0 + .45, z1 + 3.16)]; s.append(platedbody(st, pth, (.285, .275, .265, .255, .23), m, .135, 1, .16, base=.86, seed=9, bare=.30) if st.k != 'S' else scalebody(st, pth, (.30, .29, .28, .27, .24), m, .12, k=26)[0]); s.append(join([ngon(np.stack([x + np.cos(t_) * .24, np.full(12, -Y0 + .45), z1 + 3.16 + np.sin(t_) * .24], 1), m) for t_ in [np.linspace(0, 2 * np.pi, 13)[:-1]]])); s.append(pstack(rectp(.62, .85), [(0, z1), (0, z1 + .26), (-.03, z1 + .30)], m, b=.015).mv(x + q * .10, -Y0 - run - .32, 0)); s.append(NG.mv(x + q * .05, -Y0 - run - .30, z1 + .24)) if False else s.append(nagahost(st, 5, m, vox=.056).mv(x + q * .05, -Y0 - run - .32, z1 + .26))
        # outer terrace: plinth wall and balustrade with an opening of 4.2 m, five low steps
        s += [balrun(st, (q * 2.35, -T + .2), (q * (T - .4), -T + .2), .85, sp=.185, r=.062, w=.26, ns=6, seed=20 + f * 2 + (q > 0)).mv(0, 0, z1) for q in (-1, 1)] + [pier(.88, .42).mv(q * 2.2, -T + .2, z1) for q in (-1, 1)] + [pier(.88, .42).mv(q * x, -T + .2, z1) for q in (-1, 1) for x in (5.8, 9.4)] + [pier(.92, .46).mv(T - .2, -T + .2, z1), K.stairs(st, 4.0, z1, 1.45, m, 5).mv(0, -T - 1.45, 0)] + [box(.34, 1.6, .55, .03, m, True).mv(q * 2.2, -T - .75, 0) for q in (-1, 1)]
        o.append(join(s).rot('z', f * 90))
    o.append(pstack(rectp(T, T), [(.10, 0), (.10, .14), (.03, .22), (0, .26), (0, z1 - .20), (.05, z1 - .16), (.05, z1 - .02), (.02, z1)], m, b=.02, seg=sg)); o.append(box(2 * T - .9, 2 * T - .9, .012, .002, 'paver').tint((1.12, 1.0, .88)).mv(0, 0, z1 + .004)); w_ = aged(join(o), st, 11, st.pick(.25, 1., 0), moss=1.); p = w_ + (aged(join(top), st, 12, .8) if st.k == 'H' else join(top))
    if st.k == 'H': p = p + lathe([(.001, 0), (.012, .015), (.006, .04), (.0005, .06)], 7, 'glow', cap=False).mv(1.1, -B - 1.6, zp + .1) + cyl(.02, .02, .1, 8, .002, 'limewash').mv(1.1, -B - 1.6, zp)
    return p
# ------------------------------------------------------------------ Suan Dok, the ku of the royal cemetery
def crockets(st, poly, d, z, every, h, m='limewash', th=.026, tall=1.45, down=False):
    """even fringe of small stucco petals along a cornice. poly: square with stepped corners; across the steps the row runs straight, so no petal is squeezed. tall: how much higher the petals at the ends and in the middle of each main side stand"""
    if st.lod == 2: return Part()
    x = np.unique(poly[:, 0].round(5)); r_ = x[-1]; n = r_ - poly[poly[:, 0] > r_ - 1e-4, 1].max(); return petals(st, cutsq(r_ + d, n + r_ - x[-2]), z, h, every, th, m, int(abs(z) * 97) % 9973, down, tall)
def bulb(st, r, z, h, m='limewash', kn=4):
    """turned stucco spire: stacked rings, onion bud, needle"""
    p = [(r, z), (r, z + h * .03)]; q = r * .82; zz = z + h * .05
    for i in range(kn): d = h * .085; p += [(q * .72, zz), (q, zz + d * .25), (q, zz + d * .6), (q * .70, zz + d * .92)]; zz += d; q *= .84
    return lathe(fillet(p + [(q * .70, zz), (q * .95, zz + h * .06), (q * 1.02, zz + h * .12), (q * .75, zz + h * .22), (q * .42, zz + h * .32), (q * .30, zz + h * .37), (q * .05, z + h)], min(.012, r * .08)), st.n(20, 8), m, cap=False)
def plaque(w, h, m='stone', seed=0, tint=(.80, .78, .74)):
    """stone tablet with worn lines of writing (no readable text)"""
    g = np.random.default_rng(seed); o = [box(w, .03, h, .005, m).tint(tint)]; n = int(h / .055)
    for i in range(1, n):
        x = -w * .42 + (w * .22 if i in (1, n - 1) else 0)
        while x < w * .42 - (w * .22 if i in (1, n - 1) else 0) - .03: L = .03 + g.random() * .06; o.append(box(L, .004, .014, 0, m).tint(np.array(tint) * .52).mv(x + L / 2, -.0155, h / 2 - i * h / n)); x += L + .014
    return join(o)
def pinecone(st, r=.13, m='limewash'):
    """pineapple-shaped finial with rows of pointed scales on a turned foot"""
    n = st.n(18, 8); o = [lathe([(r * .80, 0), (r * .80, r * .25), (r * .42, r * .42), (r * .36, r * .75), (r * .62, r * .95), (r * .98, r * 1.05), (r * 1.0, r * 1.2), (r * .9, r * 1.28)], n, m, cap=False)]; pr = np.array([(.86, 1.25), (1.0, 1.55), (1.0, 1.9), (.90, 2.25), (.70, 2.6), (.42, 2.9), (.10, 3.12), (.01, 3.2)]) * r; o.append(lathe(pr * [.97, 1], n, m, cap=False))
    if not st.lod:
        lf = K.leaf(r * .66, r * .62, r * .26, m, 0, .9, 6); T, A, Z = [], [], []
        for i, z in enumerate(np.linspace(1.22, 2.75, 6)): q = np.interp(z * r, pr[:, 1], pr[:, 0]); k = max(4, int(9 * q / r)); t = (np.arange(k) + (i % 2) * .5) * 2 * np.pi / k; T += [(math.cos(u) * q * .97, math.sin(u) * q * .97, z * r) for u in t]; A += list(np.degrees(t) + 90); Z += [np.interp(z, [1.22, 2.0, 2.75], [-18, 6, 40])] * k
        o.append(arr(lf, rots('z', np.array(A)) @ rots('x', -np.array(Z)), np.array(T)))
    return join(o)
def swags(st, L, h=.16, m='limewash', every=.36):
    """frieze of hanging garlands and tassels; x 0..L, front at y=0, top at z=0"""
    if st.lod == 2: return Part()
    n = max(1, round(L / every)); w = L / n; t = np.linspace(-1, 1, 9); one = tube(np.c_[t * w * .38, np.full(9, -.012), -h * .85 * (1 - t ** 2)], np.interp(np.abs(t), [0, 1], [.030, .012]), 6, m); ta = lathe([(.022, 0), (.03, -.03), (.015, -.05), (.02, -.07), (.028, -h * .95), (.004, -h * 1.15)], 7, m, cap=False); fl = emb(.07, .07, 'flower', 0, m, .012, 1); x = (np.arange(n) + .5) * w; q = np.c_[x, 0 * x, 0 * x]; e = np.arange(n + 1) * w; f = np.c_[e, 0 * e - .012, 0 * e]; return arr(one, None, q) + arr(ta if normals(ta)[:, 1].min() < 0 else ta.flip(), None, f[1:-1]) + arr(fl, None, f)
def swagring(st, poly, d, z, h=.16, m='limewash', every=.36, lo=.5):
    P = offs(poly, d); o = []
    for a, b in zip(P, np.roll(P, -1, 0)):
        L = np.linalg.norm(b - a)
        if L > lo: o.append(swags(st, L - .16, h, m, every).mv(.08, 0, 0).rot('z', math.degrees(math.atan2(*(b - a)[::-1]))).mv(a[0], a[1], z))
    return join(o)
def fine(pr, d=.036):
    """profile with extra rows, so that dirt can follow the edges"""
    o = [pr[0]]
    for a, b in zip(pr[:-1], pr[1:]): n = max(1, round(math.hypot(b[0] - a[0], b[1] - a[1]) / d)); o += [(a[0] + (b[0] - a[0]) * i / n, a[1] + (b[1] - a[1]) * i / n) for i in range(1, n + 1)]
    return o
def edgedirt(st, p, tops, seed, zmax, amt=1.):
    """old steps: black lies along the upper edges and in the joints and runs down from them in streaks, lime wash broken off there, brick at some corners. tops: heights of the edges"""
    on = np.isin(np.arange(len(p.v)), p.f[p.m == mid('limeold')].ravel()) & (p.v[:, 2] < zmax); P = p.v; z = P[:, 2]; T = np.sort(np.array(tops, float)); i = np.minimum(np.searchsorted(T, z - .012), len(T) - 1); dz = np.maximum(T[i] - z, 0); foot = z - np.r_[0, T][i]; up = np.clip(normals(p)[:, 2], 0, 1)
    n = [vnoise(P * [k, k, q], 1., seed + j, 2) for j, (k, q) in enumerate(((2.2, .2), (9., .6), (17., 9.), (1.3, 1.3)))]; L = np.clip(.045 + .16 * (n[0] + .25) + .20 * n[1], .012, .30) * amt; d = np.clip(1.15 - dz / L, 0, 1) ** .8 * np.clip(.62 * amt + n[0] * .8 + n[2] * .7, 0, 1); d = np.maximum(d, np.clip(1 - foot / .05, 0, 1) * np.clip(.40 + n[1] * 1.2, 0, 1)); d = np.where(up > .8, np.clip(.24 * amt + n[0] * .9 + n[2] * .6, 0, .8), d) * on
    rad = np.sort(np.abs(P[:, :2]), 1); cr = on & (rad[:, 1] - rad[:, 0] < .075) & (dz < .10) & (n[3] + n[2] * .25 > .02); k = st.pick(1., .8, 0); tc = p.c.copy(); tc = tc * (1 - k * d[:, None] * np.array([.80, .815, .84])); tc[cr] = tc[cr] * st.pick((.62, .36, .25), (.5, .36, .28), 1); fd = np.where(p.f < 0, d[p.f[:, [2]]], d[p.f]).mean(1); m = p.m.copy(); m[(m == mid('limeold')) & (p.v[p.f[:, 0], 2] < zmax) & (fd < .42)] = mid('limewash')
    return p.cp(c=tc, m=m)
def stucco(st, p, seed, amt=1., wear=0.):
    """limewashed stucco: soft uneven tint; `wear` cuts and rounds with the noise of many repairs"""
    from .assets import upright                                                  # stains run down on posts and piers too, before the plaster gets its own name
    p = upright(p) if st.k != 'S' else p; i = p.f; a = np.concatenate([i[:, [0, 1]], i[:, [1, 2]], i[:, [2, 0]], i[i[:, 3] >= 0][:, [2, 3]], i[i[:, 3] >= 0][:, [3, 0]]]); el = np.full(len(p.v), 9.); L = np.linalg.norm(p.v[a[:, 1]] - p.v[a[:, 0]], axis=1); L = np.where(L < 1e-6, 9., L); np.minimum.at(el, a.ravel(), np.repeat(L, 2)); nn = vnoise(p.v, 3.2, seed, 3) * np.minimum(st.pick(.006, .012, 0) * (1 + wear * .5), el * .22)
    p = p.cp(v=p.v + normals(p) * nn[:, None]) if st.lod < 2 else p; p = p.cp(m=np.where(np.isin(p.m, [mid('limewash'), mid('limeclean')]), mid('kuwash'), np.where(p.m == mid('limeold'), mid('kuflake'), p.m)))
    if st.k == 'S': return p
    i = p.f; a = np.concatenate([i[:, [0, 1]], i[:, [1, 2]], i[:, [2, 0]], i[i[:, 3] >= 0][:, [2, 3]], i[i[:, 3] >= 0][:, [3, 0]]]); a = np.concatenate([a, a[:, ::-1]]); n = normals(p); e = p.v[a[:, 1]] - p.v[a[:, 0]]; h = np.einsum('ij,ij->i', e, n[a[:, 0]]) / np.maximum(np.linalg.norm(e, axis=1), 1e-6); w = np.bincount(a[:, 0], minlength=len(p.v)); cv = np.bincount(a[:, 0], h, len(p.v)) / np.maximum(w, 1)          # hollow places keep the wet: black mould
    g = np.clip(cv * 2.6 - .10, 0, 1) * np.clip(.55 + vnoise(p.v, 2.6, seed + 5, 3) * 1.6, 0, 1); k = (.50 + .32 * min(wear, 1) if st.k == 'N' else .66) * g[:, None]; return aged(p.tint(1 - k * np.array([.92, .95, 1.0])), st, seed, amt * st.pick(.55, 1., 0), 1.1)
@asset('WatSuanDok_WhiteChedi_A', 'Suan Dok', 'กู่อัฐิเจ้านายฝ่ายเหนือ')
def kuA(st):
    """Read from photograph (2023) วัดสวนดอก (6).jpg, the old ku in front:
    1 a tall white pillar of a tomb, 5.6 m high and 1.5 m wide at the cornice, on three broad worn steps 3.1 m wide.
    2 body widens upwards (1.15 to 1.3 m), each corner stepped back twice; grey stone tablet with writing on one face; small stucco leaves at its foot and scrolls below the cornice.
    3 heavy plain cornice, above it a steep pyramid covered with rows of rough leaf crockets.
    4 square box on top with its own crown of leaves, then a square spire with two flared skirts.
    5 below the body a thick ledge that turns in to a narrow neck (bowl shape), then a block with cabriole legs in relief.
    6 limewash #e6e1d6, warm in the sun; black lichen and brown flaking on every step and upper face."""
    m, q = 'limewash', 'limeold'; sg = (.10, .5, None)[st.lod]; o = []; S = lambda pl, pr, mm=m, b=.030, **k: pstack(pl, pr, mm, b=b, r=(.016, .010, 0)[st.lod], seg=sg if mm == m or st.lod or pr[0][1] > 1. else .055, **k); g = np.random.default_rng(1)
    o += [S(rectp(1.25, 1.25), fine([(.03, 0), (0, .06), (0, .34), (-.03, .37), (-.21, .378)]), q, .03), S(rectp(1.05, 1.05), fine([(0, .36), (0, .58), (-.02, .61), (-.20, .618)]), q, .03), S(rectp(.86, .86), fine([(0, .60), (0, .82), (-.02, .85), (-.20, .858)]), q, .03)]
    b0 = redent(.67, (.09, .09)); o += [S(b0, fine([(.0, .84), (0, 1.36), (-.03, 1.40), (-.28, 1.408)]), q), S(b0, [(-.30, 1.38), (-.30, 1.56), (-.27, 1.60), (-.12, 1.72), (-.07, 1.80), (-.07, 2.05), (-.10, 2.09), (-.19, 2.11)], m)]
    for f in range(4):                                                          # cabriole legs in low relief on the block
        for s in (-1, 1): o.append(tube(catmull([(s * .03, -.668, 1.26), (s * .22, -.675, 1.26), (s * .34, -.68, 1.21), (s * .33, -.68, 1.08), (s * .41, -.675, .93)], 4), .022, 6, m).rot('z', f * 90))
    b1 = redent(.46, (.075, .075)); o.append(S(b1, [(0, 2.10), (.015, 2.8), (.035, 3.45), (.06, 3.72), (.10, 3.80)], m, .014, cap=(0, 0))); o.append(S(redent(.56, (.075, .075)), [(0, 3.79), (.05, 3.83), (.06, 3.87), (.06, 4.0), (.03, 4.03), (-.08, 4.05)], m))
    for f in range(4): o += [K.leaf(.20, .16, .03, m, 0, .8, 6).mv(0, -.475, 2.10).rot('z', f * 90)] + [K.leaf(.17, .12, .03, m, s * .3, .8, 6).mv(s * .24, -.47, 2.10).rot('z', f * 90) for s in (-1, 1)] + [K.horn(np.array([(s * .04, -.50, 3.80), (s * .16, -.51, 3.66), (s * .27, -.51, 3.62), (s * .29, -.51, 3.72)]), np.array([.035, .04, .035, .012]), m, .5, 6).rot('z', f * 90) for s in (-1, 1)]
    Q, a, _ = corners(b1, .012); o.append(put(K.leaf(.16, .12, .03, m, 0, .8, 6), Q, a, 2.10)); o.append(plaque(.40, .74, 'stone', 1).mv(0, -.505, 3.18).rot('z', 90))
    zz, rf, nn = (4.036, 4.150, 4.262, 4.372, 4.47), (.568, .458, .352, .246), (.110, .102, .092, .080)      # the crown: four ledges, on each a row of upright petals that touch, slightly smaller row by row, one across each corner; smooth plaster between the rows
    for i in range(4):
        rb = rf[i] - .046; in_ = rb - (rf[i + 1] - .02 if i < 3 else .135); two = lambda k: cutsq(k, nn[i]); o += [S(two(rb), [(0, zz[i] - .03), (-.004, zz[i + 1] - .040), (-.020, zz[i + 1] - .012), (-in_, zz[i + 1] + .012)], q, .008), petals(st, two(rf[i]), zz[i] - .008, (.165, .152, .138, .122)[i], nn[i], .038, m, 300 + i)]
    z = 4.506; o += [S(rectp(.13, .13), [(.02, z - .05), (0, z + .06), (.05, z + .14), (.10, z + .19), (.112, z + .20), (.112, z + .262), (.100, z + .274), (-.02, z + .284)], m, .008), petals(st, cutsq(.234, .080), z + .268, .130, .096, .036, m, 320), S(rectp(.175, .175), [(0, z + .27), (-.015, z + .345), (-.05, z + .385), (-.09, z + .40)], q, .008), S(rectp(.10, .10), [(.0, z + .30), (-.02, z + .42), (.02, z + .45), (.02, z + .48), (-.035, z + .60), (-.055, z + .74), (-.015, z + .77), (-.015, z + .80), (-.05, z + .88), (-.060, z + 1.04), (-.045, z + 1.05), (-.066, z + 1.10)], m, .006)]
    return stucco(st, edgedirt(st, join(o).sc(1.23, 1.23, 1), (.37, .61, .85, 1.40), 211, 1.45, 1.5), 21, 1.2, 1.)
def cutsq(r, n): return np.array([(r, n - r), (r, r - n), (r - n, r), (n - r, r), (-r, r - n), (-r, n - r), (n - r, -r), (r - n, -r)])      # square with its corners cut off
def petal(h, w, d, m='limewash', lod=0):
    """one lotus petal of stucco, a closed solid that stands on z=0 and looks to -y, its back at y=0: pointed arch outline, raised rim, groove, round middle rib; darker down in the gaps"""
    t, hw, th = (([0, .10, .24, .38, .50, .61, .72, .83, .92, 1.], [.84, .94, 1., .97, .86, .69, .48, .29, .15, .03], [.90, 1., 1., .96, .90, .82, .72, .62, .50, .28]), ([0, .28, .60, .85, 1.], [.90, 1., .74, .33, .03], [.95, 1., .86, .62, .25]), ([0, .40, 1.], [.95, .95, .03], [1., .9, .25]))[lod]
    s = (([-1, -.90, -.74, -.56, -.28, 0, .28, .56, .74, .90, 1, .7, -.7], [.30, .74, .80, .48, .74, 1., .74, .48, .80, .74, .30, 0, 0]), ([-1, -.72, 0, .72, 1, 0], [.25, .78, 1., .78, .25, 0]), ([-1, 0, 1, 0], [.15, 1., .15, 0]))[lod]
    t, hw, th, x, y = map(np.asarray, (t, hw, th) + s); P = np.stack([hw[:, None] * x * w / 2, -(y * th[:, None] + np.where(y > 0, .10 * t[:, None] ** 2, .0)) * d, np.repeat(t[:, None], len(x), 1) * h], -1); p = grid(P, m, wv=True); i = np.where(p.f < 0, p.f[:, [2]], p.f); v = p.v - p.v.mean(0); p = p if np.einsum('ij,ij->', v[i[:, 0]], np.cross(v[i[:, 1]], v[i[:, 2]]) + np.cross(v[i[:, 2]], v[i[:, 3]])) > 0 else p.flip()
    return p.tint((.70 + .30 * np.clip(p.v[:, 2] / h / .42, 0, 1) ** .8)[:, None] * np.ones(3))
def petals(st, poly, z, h, every, d, m='limewash', seed=0, down=False, tall=1.):
    """even row of petals along the edge of a ledge; every one stands square to its side and fills its place, the fronts are flush with poly. They end short of the corners, so that no petal runs into the next. down: they hang from z with the tip down"""
    g = np.random.default_rng(seed); P = offs(poly, -d); e = np.roll(P, -1, 0) - P; an = np.degrees(np.arctan2(e[:, 1], e[:, 0])); tn = (an - np.roll(an, 1) + 180) % 360 - 180; o = []
    for i in range(len(P)):
        a, b = (d * (.45 if tn[k % len(P)] > 0 else 1.05) for k in (i, i + 1)); L = np.linalg.norm(e[i]); n = max(1, round((L - a - b) / every)); w = (L - a - b) / n; u = e[i] / L
        if L - a - b < every * .35: continue
        up = 1 + g.normal(size=n) * st.pick(.018, .035, .0)
        if tall != 1 and n > 4 and min(abs(e[i])) < 1e-6: up[[0, -1, n // 2, (n - 1) // 2]] *= tall
        o.append(put(petal(h, 1., d, m, st.lod).rot('x', 180 * down).rot('z', 180 * down), P[i] + (nz(np.array([[e[i][1], -e[i][0]]]))[0] * d if down else 0) + u * (a + (np.arange(n)[:, None] + .5) * w), np.full(n, an[i]), z, 0, np.c_[np.full(n, w * .985), np.ones(n), up]))
    return join(o)
def gablet(st, w, h, d, m='limewash', fl=3):
    """small stepped triangular gable with a row of flame leaves; foot at z=0, front at y=0"""
    o = [prism([(-w / 2, 0), (w / 2, 0), (w / 2, h * .08), (0, h), (-w / 2, h * .08)], d, .012, m).mv(0, d / 2, 0)]; A, B_ = np.array([w / 2, h * .10]), np.array([0, h])
    for s in (-1, 1): o += [beam((s * A[0], -.02, A[1]), (0, -.02, B_[1]), .05, .055, .01, m), beam((s * A[0] * .72, -.012, A[1] + .02), (0, -.012, B_[1] * .74), .03, .03, .006, m)]
    if st.lod < 2: n = max(3, int(np.hypot(*(B_ - A)) / .085)); t = (np.arange(n) + .5) / n; an = math.degrees(math.atan2(w / 2, h * .9)); lf = petal(.092, .088, .032, m, st.lod); nx, nz_ = math.cos(math.radians(an)), math.sin(math.radians(an)); o += [arr(lf, rots('y', np.full(n, s * (90 - an) * .80)), np.c_[s * (A[0] + (B_[0] - A[0]) * t + nx * .022), np.full(n, -.004), A[1] + (B_[1] - A[1]) * t + nz_ * .022]) for s in (-1, 1)] + [petal(.21, .12, .040, m, st.lod).mv(0, .0, h), emb(.13, .15, 'flower', 0, m, .018, st.lod).mv(0, -.012, h * .36)]
    return join(o)
@asset('WatSuanDok_WhiteChedi_B', 'Suan Dok', 'กู่อัฐิเจ้านายฝ่ายเหนือ')
def kuB(st):
    """Read from photograph (2023) วัดสวนดอก (6).jpg, the ku on the right:
    1 low square platform 3.4 m wide, 0.75 m high, smooth, with a frieze of rosettes and curled leaves under its flat coping; no fence.
    2 foot of three tiers of fat lotus petals and beads, each narrower than the one below, corners stepped twice.
    3 body 0.95 m, corners stepped twice and lined with strings of beads; on every face a framed panel with a pointed top.
    4 the cornice carries a small steep gable on each side with a row of flame leaves; between them a square roof that sweeps up in a hollow curve.
    5 turned bulb spire of round rings ending in a needle; 4.6 m in all.
    6 freshly limewashed: clean #f2efe6, grey only in the joints."""
    m = 'limewash'; sg = (.16, .6, None)[st.lod]; S = lambda pl, pr, mm=m, b=.020, **k: pstack(pl, pr, mm, b=b, r=(.013, .010, 0)[st.lod], seg=sg, **k); o = [S(rectp(1.34, 1.34), [(.07, 0), (.07, .065), (.02, .10), (0, .12), (0, .345), (.03, .365), (.03, .395), (.08, .42), (.08, .48), (.05, .50)], b=.018), rosettes(st, 1.344, .235, m)]; z = .49
    for r, h in ((.72, .28), (.64, .27), (.565, .26), (.50, .25)):
        pl = redent(r, (.08, .08)); o.append(S(pl, [(.0, z), (0, z + h * .16), (-.05, z + h * .22), (-.06, z + h * .42), (-.05, z + h * .50), (-.05, z + h * .60), (-.0, z + h * .66), (0, z + h * .84), (-.05, z + h * .90), (-.06, z + h)])); n = .078
        if st.lod < 2: o += [crockets(st, pl, -.008, z + h * .165, n, h * .34, m, .040, 1.), crockets(st, pl, -.008, z + h * .675, n, h * .21, m, .036, 1., True)]; P, a = edges(pl, .003, .034, .03); bd = lathe([(.0135, 0), (.0122, .006), (.0078, .0112), (.001, .0135)][::1 if not st.lod else 3], 8 if not st.lod else 4, m, cap=False).rot('x', 90); o += [put(bd, P, a, z + h * .70), put(bd, P, a, z + h * .82)]
        z += h
    b1 = redent(.36, (.055, .055)); zt = 2.61; o.append(S(b1, [(.05, z - .01), (.05, z + .04), (.02, z + .07), (0, z + .10), (0, zt - .12), (.02, zt - .10), (.02, zt - .07), (.06, zt - .03), (.10, zt), (.10, zt + .06), (.12, zt + .07), (.12, zt + .12), (.05, zt + .14)], cap=(0, 1)))
    if st.lod < 2: Q, a, _ = corners(b1, .0); zz = np.arange(z + .14, zt - .14, .058); o += [put(lathe([(.026, 0), (.0245, .009), (.0185, .018), (.010, .0235), (.001, .025)][::1 if not st.lod else 2], st.n(10, 6), m, cap=False).rot('x', 90), Q, a, v) for v in zz]
    for f in range(4):
        w, h0, h1 = .30, z + .22, zt - .34; fr = np.array([(-w / 2, h0), (w / 2, h0), (w / 2 + .03, h1), (0, h1 + .16), (-w / 2 - .03, h1)]); s = [sweep(np.c_[fr[:, 0], np.full(5, -.365), fr[:, 1]], rect(.03, .035, .008), m, up=(0, -1, 0), closed=True), beads(st, np.r_[fr, fr[:1]] * [1.22, 1.0], -.362, .012, sp=.036), gablet(st, .86, .52, .32, m, 3).mv(0, -.485, zt + .06)]; s.append(plaque(.19, .34, 'stone', 5, (.28, .27, .27)).mv(0, -.362, (h0 + h1) / 2)) if f == 1 else None; o.append(join(s).rot('z', f * 90))
    r2 = redent(.41, (.045, .045, .045)); pc = [(.0, zt + .13), (-.05, zt + .24), (-.115, zt + .46), (-.170, zt + .72), (-.205, zt + .94), (-.225, zt + 1.08), (-.200, zt + 1.10), (-.200, zt + 1.14), (-.255, zt + 1.17)]; o += [S(r2, pc, b=.008)] + [S(pl, pc[:6], b=.010) for pl in (rectp(.255, .460), rectp(.460, .255))]; o.append(crockets(st, r2, .06, zt + .11, .085, .09, m)); o.append(bulb(st, .105, zt + 1.15, .92, m, 4)); return stucco(st, join(o).sc(1.27, 1.27, 1), 22, .55)
def rosettes(st, r, z, m='limewash', every=.29):
    """frieze of the low platform: round flowers, between them two leaves that curl towards each other"""
    if st.lod == 2: return Part()
    n = round(2 * (r - .06) / every); x = (np.arange(n) + .5) / n * 2 * (r - .06) - (r - .06); fl = emb(.13, .15, 'flower', 0, m, .022, st.lod); lf = join([K.leaf(.12, .055, .022, m, s * .9, .9, 6).rot('y', s * 62).mv(s * .030, -.008, -.035) for s in (-1, 1)]); e = (x[1:] + x[:-1]) / 2; q = arr(fl, None, np.c_[x, 0 * x - r, 0 * x + z]) + arr(lf, None, np.c_[e, 0 * e - r, 0 * e + z]); return join([q.rot('z', f * 90) for f in range(4)])
def nichebay(st, w, z0, z1, d, m='limewash', depth=.16, flower=True):
    """shallow projecting bay with a deep framed niche under a small gable with flame leaves; back plane at y=0, front at y=-d"""
    o = []; h = z1 - z0; pw = w * .17; iw = w - 2 * pw; o += [box(pw, d, h * .80, .01, m, True).mv(s * (w - pw) / 2, -d / 2, z0) for s in (-1, 1)]; o += [box(w * 1.06, d + .03, h * .08, .015, m, True).mv(0, -d / 2 - .01, z0), box(iw, d * .7, h * .06, .008, m, True).mv(0, -d * .35, z0 + h * .74), box(iw + .02, .02, h * .74, 0, m, True).tint((.90, .89, .87)).mv(0, .0, z0)]
    top = z0 + h * .80; o += [box(w * 1.10, d + .05, h * .035, .012, m, True).mv(0, -d / 2 - .015, top), sweep(np.array([(-iw / 2, -d, z0 + h * .10), (-iw / 2, -d, top - .05), (iw / 2, -d, top - .05), (iw / 2, -d, z0 + h * .10)]), rect(.035, .04, .010), m, up=(0, -1, 0)), gablet(st, w * 1.02, h * .27, d * .95, m).mv(0, -d * .98, top + h * .030)]
    if st.lod < 2:
        for s in (-1, 1): o += [beads(st, [(s * (iw / 2 + pw * k), z0 + h * .10), (s * (iw / 2 + pw * k), top - .06)], -d, .013, m, .05) for k in (.25, .75)]; o.append(K.leaf(.13, .08, .03, m, s * .4, .8, 6).rot('y', s * 25).mv(s * w * .53, -d * .9, top + .05))
        if flower: o.append(emb(iw * .74, iw * .74, 'flower', 0, m, .03, st.lod).mv(0, -.012, z0 + h * .60))
    return join(o)
@asset('WatSuanDok_WhiteChedi_C', 'Suan Dok', 'กู่อัฐิเจ้านายฝ่ายเหนือ')
def kuC(st):
    """Read from photograph (2023) วัดสวนดอก (5).jpg, the great ku of the row:
    1 its own terrace 4.8 m square, 1.05 m high: flared foot, frieze of garlands and tassels, wide ledge; balustrade 0.72 m with closely set flat balusters and corner piers with oval medallions.
    2 a big pineapple finial on every pier; at the front a stair of seven steps between walls that curl down like a wave.
    3 ku in the middle, 7 m high above the terrace: moulded foot 2.5 m wide with a fringe of small petals, body 2.1 m, corners stepped four times.
    4 on each side a projecting bay with a deep niche, a big stucco flower in its head, an ogee gable that breaks through the cornice zone.
    5 strong cornice 1.95 m wide, then two low steps with leaf crockets, a second small box storey, its cornice, a small four-sided dome, bulb and needle.
    6 clean limewash #f0ece2, soft edges from many coats, faint grey streaks."""
    m = 'limewash'; sg = (.22, .8, None)[st.lod]; S = lambda pl, pr, mm=m, b=.024, **k: pstack(pl, pr, mm, b=b, r=(.015, .010, 0)[st.lod], seg=sg, **k); T = 2.4; zf = 1.05; o = [S(rectp(T, T), [(.12, 0), (.12, .06), (.02, .19), (0, .24), (0, .66), (.03, .69), (.03, .73), (.09, .80), (.09, .90), (.04, .94), (.04, zf)], b=.02), swagring(st, rectp(T, T), .004, .60, .17, m, .36)]
    # rail
    rh = .72; bl = np.array([(.0, 0), (.045, 0), (.045, .05), (.028, .08), (.040, .16), (.052, .22), (.040, .30), (.024, .38), (.030, .42), (.045, .45), (.045, .50), (0, .50)]); bl = np.r_[bl[1:-1], (bl[1:-1] * [-1, 1])[::-1]]
    def rail(a, b): L = b - a; n = max(1, round(L / .135)); x = a + (np.arange(n) + .5) / n * L; q = [box(L, .20, .09, .012, m, True).mv((a + b) / 2, 0, 0), box(L, .24, .13, .02, m, True).mv((a + b) / 2, 0, rh - .13)]; q.append(arr(prism(bl, .10, .010, m), None, np.c_[x, 0 * x, 0 * x + .09]) if st.lod < 2 else box(L, .05, .5, 0, m, True).mv((a + b) / 2, 0, .09)); return join(q)
    pr_ = pstack(rectp(.17, .17), [(.02, 0), (.02, .08), (0, .11), (0, rh - .12), (.03, rh - .09), (.045, rh - .06), (.045, rh), (0, rh + .03)], m, b=.01, r=.006) + join([(emb(.17, .24, 'round', 0, m, .016, st.lod) + emb(.10, .15, 'flower', 0, m, .014, st.lod).mv(0, -.016, 0)).mv(0, -.172, rh * .47).rot('z', f * 90) for f in range(4)]) + pinecone(st, .165).mv(0, 0, rh + .02); yr = T - .13
    for f in range(4):
        s = [pr_.mv(-yr, -yr, zf)]
        if f: s += [rail(-yr + .17, -.17).mv(0, -yr, zf), rail(.17, yr - .17).mv(0, -yr, zf), pr_.mv(0, -yr, zf)]
        else: s += [rail(-yr + .17, -1.0).mv(0, -yr, zf), rail(1.0, yr - .17).mv(0, -yr, zf)] + [pr_.mv(q * .84, -yr, zf) for q in (-1, 1)]
        o.append(join(s).rot('z', f * 90))
    o.append(K.stairs(st, 1.34, zf, 1.75, m, 7).mv(0, -T - 1.75, 0)); w = catmull([(0, zf + .30), (.25, zf + .28), (.55, zf + .10), (.85, .72), (1.15, .46), (1.45, .36), (1.72, .34)], 5); poly = np.r_[w, [(1.95, .34), (1.95, 0), (0, 0)]]
    for s in (-1, 1): o += [prism(poly, .26, .03, m).rot('z', -90).mv(s * .80, -T + .02, 0), sweep(np.c_[np.full(len(w), s * .80), -T + .02 - w[:, 0], w[:, 1] + .02], rect(.34, .07, .02), m), pstack(rectp(.21, .19), [(.02, 0), (.02, .05), (0, .08), (0, .33), (.04, .37), (.04, .43), (0, .46)], m, r=.006).mv(s * .80, -T - 1.86, 0)]
    # the ku
    c0 = len(o); b = redent(.82, (.085, .075, .075, .085)); Z = lambda *a: [(x, z + zf) for x, z in a]; o += [S(b, Z((.17, 0), (.17, .14), (.13, .17), (.13, .22), (.17, .27), (.16, .32), (.08, .44), (.07, .50), (.10, .53), (.10, .58), (.03, .64), (0, .68))), S(b, Z((0, .66), (0, 2.72), (.02, 2.75), (.02, 2.80), (-.01, 2.83), (-.01, 2.92), (.04, 2.97), (.04, 3.02), (.10, 3.10), (.10, 3.16), (.16, 3.22), (.16, 3.33), (.12, 3.36), (-.10, 3.40)), cap=(0, 1))]
    if st.lod < 2: o += [crockets(st, b, .182, zf + .275, .064, .06, m, .022, 1., True), crockets(st, b, .150, zf + 3.335, .072, .068, m, .022, 1.5)]; Q, a, _ = corners(b, .004); lf = lambda h, w: petal(h, w, .034, m, st.lod).mv(0, .018, 0); o += [put(lf(.21, .10), Q, a, zf + 1.02), put(lf(.13, .085).rot('x', 180).rot('z', 180), Q, a, zf + 1.975), put(lf(.13, .085), Q, a, zf + 1.965)]
    o += [nichebay(st, .86, zf + .66, zf + 3.12, .17, m).mv(0, -.82, 0).rot('z', f * 90) for f in range(4)]; z = zf + 3.36
    for r, h in ((.74, .20), (.60, .20), (.48, .18)): pl = redent(r, (.07, .07, .07)); o += [S(pl, [(0, z), (0, z + h * .45), (.035, z + h * .55), (.035, z + h * .80), (-.05, z + h)]), crockets(st, pl, .028, z + h * .79, .088, .095, m)]; z += h
    u = redent(.29, (.045, .045, .045)); o += [S(u, [(.10, z - .02), (.10, z + .05), (.03, z + .12), (0, z + .15), (0, z + .52), (.02, z + .55), (.02, z + .58), (.07, z + .64), (.07, z + .69), (.11, z + .72), (.11, z + .79), (.0, z + .82)], b=.008), crockets(st, u, .10, z + .78, .072, .085, m), crockets(st, u, .09, z + .045, .072, .090, m)]; z += .81; o += [S(redent(.27, (.04, .04)), [(0, z), (.0, z + .05), (-.03, z + .12), (-.09, z + .21), (-.16, z + .27)], b=.008), bulb(st, .115, z + .25, 1.02, m, 3)]; p = join(o[:c0]) + join(o[c0:]).mv(0, 0, -zf).sc(1.37, 1.37, 1.25).mv(0, 0, zf); p = stucco(st, p, 23, .6)
    return p
@asset('WatSuanDok_WhiteChedi_D', 'Suan Dok', 'กู่อัฐิเจ้านายฝ่ายเหนือ')
def kuD(st):
    """Read from photograph (2023) วัดสวนดอก (5).jpg, the domed ku on the left:
    1 small and thick-set, 3.8 m high, body 1.2 m wide; two plain steps, moulded foot.
    2 the corners step back four times, so that they look like a bundle of flat pilasters with grooves.
    3 on each side a shallow porch: two pilasters and a double bent gable, one inside the other, like a folded arch; niche behind it, one with a grey tablet.
    4 cornice of three plain bands, above it a low flat square dome, the stepped corners run up it like ribs; the gables stand against it.
    5 two flared square mouldings and a slim flame bud on top.
    6 thick clean limewash #f1eee5 with rounded edges, grey streaks from the cornice."""
    m = 'limewash'; sg = (.14, .6, None)[st.lod]; S = lambda pl, pr, mm=m, b=.026, **k: pstack(pl, pr, mm, b=b, r=(.016, .010, 0)[st.lod], seg=sg, **k); o = [S(rectp(1.02, 1.02), [(.02, 0), (0, .05), (0, .17), (-.02, .19)], b=.025), S(rectp(.90, .90), [(0, .17), (0, .33), (-.02, .35)], b=.025)]; b = redent(.60, (.075, .075, .075, .075)); o.append(S(b, [(.20, .34), (.20, .44), (.13, .50), (.13, .56), (.06, .63), (.03, .68), (0, .71), (0, 1.86), (.03, 1.89), (.03, 1.95), (.07, 1.98), (.07, 2.06), (.13, 2.11), (.13, 2.20), (.08, 2.23)], b=.012))
    for f in range(4):
        s = [box(.10, .16, 1.10, .015, m, True).mv(q * .33, -.63, .70) for q in (-1, 1)] + [pstack(rectp(.05, .08), [(.03, 0), (.03, .07), (0, .10), (0, .11)], m, r=.004).mv(q * .33, -.63, .68) for q in (-1, 1)] + [pstack(rectp(.05, .08), [(0, 0), (.035, .05), (.035, .10), (0, .11)], m, r=.004).mv(q * .33, -.63, 1.66) for q in (-1, 1)] + [box(.56, .02, .98, 0, m, True).mv(0, -.603, .70), tube(np.c_[(A_ := np.r_[[(.20, .74)], archcurve(.20, 1.28, 1.60, 9), (archcurve(.20, 1.28, 1.60, 9) * [-1, 1])[::-1][1:], [(-.20, .74)]])[:, 0], np.full(len(A_), -.615), A_[:, 1]], .022, 6, m), prism(A_, .012, 0, m).tint((.72, .70, .68)).mv(0, -.612, 0)]
        for i, (w, h, y, z) in enumerate(((.94, .50, -.71, 1.80), (.76, .44, -.77, 1.60), )):
            G = np.array([(w / 2, z), (w / 2 + .03, z + .07), (w * .30, z + h * .52), (w * .14, z + h * .82), (0, z + h * 1.05)]); G = np.r_[G, (G * [-1, 1])[::-1][1:]]; I = np.array([(w / 2 - .11, z), (w * .22, z + h * .30), (w * .10, z + h * .58), (0, z + h * .78)]); I = np.r_[I, (I * [-1, 1])[::-1][1:]]; s.append(prism(np.r_[G, I[::-1]], .16, .02, m).mv(0, y + .06, 0)); s += [tube(np.c_[q[:, 0], np.full(len(q), y - .025), q[:, 1]], .016, 6, m) for q in (G * [.93, 1] - [0, .03], (G + I[[0, 0, 1, 2, 3, 4, 5, 6, 6]]) / 2)]; s += [K.leaf(.13, .10, .05, m, q * .5, .8, 6).rot('y', q * 35).mv(q * w * .53, y + .03, z + .06) for q in (-1, 1)]
        s.append(plaque(.24, .40, 'stone', 9, (.42, .41, .40)).mv(0, -.63, 1.25)) if f == 1 else None; o.append(join(s).rot('z', f * 90))
    d = redent(.70, (.055, .055, .055)); o += [S(d, [(.0, 2.20), (.02, 2.24), (.02, 2.29), (-.02, 2.32), (-.10, 2.40), (-.20, 2.475), (-.31, 2.535), (-.40, 2.58), (-.45, 2.63), (-.465, 2.70)], b=.018), S(redent(.25, (.04, .04)), [(-.02, 2.66), (-.01, 2.74), (.04, 2.79), (.10, 2.83), (.10, 2.89), (.02, 2.92), (-.05, 2.97), (-.05, 3.03), (.0, 3.08), (.045, 3.12), (.045, 3.17), (-.04, 3.20), (-.10, 3.24)], b=.014), lathe(fillet([(.085, 3.22), (.115, 3.28), (.125, 3.36), (.105, 3.47), (.070, 3.58), (.050, 3.68), (.050, 3.74), (.022, 3.88), (.004, 3.96)], .02), st.n(18, 8), m, cap=False)]; Q, a, _ = corners(rectp(.70, .70)); o.append(put(K.leaf(.15, .13, .06, m, 0, .9, 6), Q * .90, a, 2.27, -10))
    return stucco(st, join(o), 24, .7)
@asset('WatSuanDok_WhiteChedi_E', 'Suan Dok', 'กู่อัฐิเจ้านายฝ่ายเหนือ')
def kuE(st):
    """Read from photograph (2023) วัดสวนดอก (5).jpg, the small ku at the right edge:
    1 square, 3.6 m high, on a plain high base of flat courses, 1.9 m wide, with short posts on its corners.
    2 low body, corners stepped, a small dark niche in a flat frame on every side.
    3 three square roofs one above the other, each a thin hollow slope with a sharp eave and corners that turn up; between them two small storeys, the lower with a little gilded panel.
    4 ringed stem and a long thin needle.
    5 thick limewash, grey in the joints of the base."""
    m, q = 'limewash', 'limeold'; sg = (.12, .5, None)[st.lod]; S = lambda pl, pr, mm=m, b=.018, **k: pstack(pl, pr, mm, b=b, r=(.012, .008, 0)[st.lod], seg=sg, **k); o = [pstack(rectp(.95, .95), fine([(.05, 0), (.05, .09), (0, .12), (0, .27), (-.02, .29), (-.02, .43), (.01, .46), (.01, .56), (.05, .59), (.05, .67), (0, .70), (-.55, .704)]), q, b=.024, r=(.012, .008, 0)[st.lod], seg=(.055, .5, None)[st.lod])]
    o += [pstack(rectp(.085, .085), [(.02, .68), (.02, .72), (0, .74), (0, .88), (.02, .90), (.02, .94), (-.03, .97)], m, b=.012, r=.008).mv(x * .86, y * .86, 0) for x in (-1, 1) for y in (-1, 1)]
    def roof(w, z, h, k): P = redent(w, (.05 * k, .05 * k)); Q, a, _ = corners(rectp(w * .94, w * .94)); return [S(P, [(-.13 * k, z - .10 * k), (-.06 * k, z - .05 * k), (-.05 * k, z - .02 * k), (0, z), (0, z + .035 * k), (-.07 * k, z + h * .30), (-.15 * k, z + h * .62), (-.21 * k, z + h)], b=.012), put(K.horn(np.array([(0, .05 * k, 0), (0, -.015 * k, .012 * k), (0, -.040 * k, .035 * k), (0, -.050 * k, .075 * k)]), np.array([.045, .040, .028, .008]) * k, m, .8, 6), Q, a, z + .01)]
    b = redent(.44, (.06, .06)); o.append(S(b, [(.13, .68), (.13, .75), (.07, .79), (.07, .83), (.02, .87), (0, .89), (0, 1.40), (.03, 1.42), (.03, 1.46), (.0, 1.50)])); o += roof(.64, 1.55, .20, 1.)
    c = redent(.29, (.045, .045)); o.append(S(c, [(.09, 1.70), (.09, 1.75), (.04, 1.78), (0, 1.81), (0, 2.10), (.02, 2.12), (0, 2.15)])); o += roof(.42, 2.20, .15, .75); o.append(S(redent(.17, (.03, .03)), [(.06, 2.31), (.06, 2.35), (.02, 2.38), (0, 2.40), (0, 2.52), (.02, 2.54)], b=.010)); o += roof(.27, 2.58, .11, .52); o.append(bulb(st, .085, 2.66, .98, m, 4))
    for f in range(4):
        s = [box(.05, .05, .40, .010, m, True).mv(x * .15, -.455, .92) for x in (-1, 1)] + [box(.40, .07, .05, .010, m, True).mv(0, -.455, 1.31), box(.42, .08, .04, .010, m, True).mv(0, -.455, .895), box(.26, .012, .38, 0, m, True).tint((.10, .10, .10)).mv(0, -.443, .93), gablet(st, .40, .15, .07, m).mv(0, -.50, 1.355)]
        s += [box(.20, .02, .22, .006, 'gilt', True).tint((.55, .48, .36)).mv(0, -.292, 1.85), sweep(np.array([(-.11, -.30, 1.84), (.11, -.30, 1.84), (.11, -.30, 2.08), (-.11, -.30, 2.08)]), rect(.025, .03, .006), m, up=(0, -1, 0), closed=True)] if f % 2 == 0 else [box(.20, .02, .22, .006, m, True).tint((.12, .12, .12)).mv(0, -.284, 1.85), sweep(np.array([(-.11, -.30, 1.84), (.11, -.30, 1.84), (.11, -.30, 2.08), (-.11, -.30, 2.08)]), rect(.025, .03, .006), m, up=(0, -1, 0), closed=True)]
        o.append(join(s).rot('z', f * 90))
    return stucco(st, edgedirt(st, join(o), (.10, .28, .57, .70), 251, .75), 25, .7)
# ------------------------------------------------------------------ timber halls: roofs put together from sections, each with its own slopes
OW, DARK, GREY = 'oldwood', (.36, .34, .335), (.74, .82, .92)
def slope2(H, xu, zu, xl, zl, gap=.45, back=.35, bow=(.40, .34), n=20):
    """steep upper slope and flatter skirt of one roof section, both hollow: points (x, z) from ridge to eave"""
    return [K.curve((0, H), (xu, zu), bow[0], n), K.curve((xu - back, zu - gap), (xl, zl), bow[1], n)]
def outward(p, m):
    """turns closed pieces of material m that are inside out; pieces are told apart by the edges that exactly two faces share"""
    k = np.flatnonzero(p.m == mid(m))
    if not len(k): return p
    F = np.where(p.f[k] < 0, p.f[k][:, [2]], p.f[k]); _, w = np.unique(np.round(p.v, 4), axis=0, return_inverse=True); G = w.ravel()[F].astype(np.int64); E = np.sort(np.stack([G, np.roll(G, -1, 1)], -1), -1); key = E[..., 0] * (G.max() + 1) + E[..., 1]; real = E[..., 0] != E[..., 1]; _, e, n = np.unique(key.ravel(), return_inverse=True, return_counts=True); e = e.reshape(-1, 4); ok = (n[e] == 2) & real; lab = np.arange(len(k)); fi = np.repeat(np.arange(len(k))[:, None], 4, 1)
    while True:
        a = np.full(len(n), len(k)); np.minimum.at(a, e[ok], lab[fi[ok]]); q = lab.copy(); np.minimum.at(q, fi[ok], a[e[ok]]); q = q[q]
        if (q == lab).all(): break
        lab = q
    V = p.v[F]; n = np.maximum(np.bincount(lab, minlength=len(k)), 1); V = V - (np.stack([np.bincount(lab, V.mean(1)[:, j], len(k)) for j in range(3)], 1) / n[:, None])[lab][:, None]; vol = np.bincount(lab, np.einsum('ij,ij->i', V[:, 0], np.cross(V[:, 1], V[:, 2]) + np.cross(V[:, 2], V[:, 3])), len(k)); f, uv = p.f.copy(), p.uv.copy()
    for i in k[vol[lab] < 0]: o = [0, 2, 1, 3] if f[i, 3] < 0 else [0, 3, 2, 1]; f[i], uv[i] = f[i][o], uv[i][o]
    return p.cp(f=f, uv=uv)
def ctiles(st, cv, y0, y1, seed=0, tint=(1, 1, 1), size=None, mix=None, m='rooftile', under=True):
    """clay tiles where every tile keeps its own age. mix: list of (share, colour factor)"""
    p = K.tiles(st, cv, y0, y1, seed, m, tint, size, under); p = outward(p, 'teak') if st.k == 'H' and not st.lod else p
    if mix and not st.lod and st.k != 'S':
        k = int(p.f[p.m == mid(m)].max() + 1) // 12; g = np.random.default_rng(seed + 77); u = g.random(k); q = np.ones((k, 3)); a = 0.
        for s, c in mix: q[(u >= a) & (u < a + s)] = c; a += s
        z = p.v[:k * 12, 2].reshape(k, 12); z = (z - z.min(1, keepdims=True)) / np.maximum(np.ptp(z, axis=1, keepdims=True), 1e-6); c = p.c.copy(); c[:k * 12] *= np.repeat(q * (1 + g.normal(size=(k, 1)) * .05), 12, 0) * np.clip(1.24 - 1.12 * z.reshape(-1, 1), .06, 1.2); p = p.cp(c=c)
    return p
def fishtiles(st, cv, y0, y1, seed=0, tint=(1, 1, 1), size=(.15, .115), m='tinplate', th=.010, under='tinplate'):
    """small metal shingles with a rounded lower end, laid in even rows; +x side of the slope cv"""
    tw, ex = size
    if st.lod or st.k == 'S': return K.tiles(st, cv, y0, y1, seed, m, tint)
    g = np.random.default_rng(seed + 5); L = along(cv, np.array([0.]))[2]; nr = max(2, round(L / ex)); ex = L / nr; nc = max(1, round((y1 - y0) / tw)); tw = (y1 - y0) / nc; r, c = np.meshgrid(np.arange(nr), np.arange(-1, nc + 1), indexing='ij'); r, c = r.ravel(), c.ravel(); ym = y0 + (c + .5 + (r % 2) * .5) * tw; k = (ym > y0 - .02) & (ym < y1 + .02); r, ym = r[k], ym[k]; n = len(r); keep = np.ones(n, bool)
    if st.lose: q = vnoise(np.stack([r * .1, ym * .4, r * 0.], 1), 1., seed, 2); keep = ~((q > .46 - st.lose) | (g.random(n) < st.lose * .25))
    s = np.array([-.35, .45, .95, 1.18]); w = np.array([.5, .5, .36, .0]); off = np.array([(0, -.5), (0, .5), (1, -.5), (1, .5), (2, -.36), (2, .36), (3, 0)]); P, T, _ = along(cv, np.clip((np.arange(nr)[:, None] + s[None]) * ex, 0, L + .03).ravel()); P, T = P.reshape(nr, 4, 2), T.reshape(nr, 4, 2); N = np.stack([-T[..., 1], T[..., 0]], -1); N *= np.sign(N[..., 1:] + 1e-9); lift = np.array([-.001, .004, th, th + .002]); dz = g.normal(size=(n, 7)) * .0012 * st.bjit; V = []
    for j, (a_, b_) in enumerate(off): a_ = int(a_); q = P[r, a_] + N[r, a_] * (lift[a_] + dz[:, j])[:, None]; V.append(np.stack([q[:, 0], np.clip(ym + b_ * tw * .985, y0, y1), q[:, 1]], 1))
    for j in (2, 4, 6, 5, 3): V.append(V[j] - np.stack([N[r, int(off[j][0])][:, 0], 0 * ym, N[r, int(off[j][0])][:, 1]], 1) * (th + .003))
    V = np.stack(V, 1); V, m_ = V[keep], int(keep.sum()); i = np.arange(m_)[:, None] * 12; F = np.concatenate([i + [0, 1, 3, 2], i + [2, 3, 5, 4], i + [4, 5, 6, -1]] + [i + q for q in ([4, 6, 9, 8], [6, 5, 10, 9]) + (([2, 4, 8, 7], [5, 3, 11, 10]) if st.lose else ())]); F[2 * m_:3 * m_, 3] = -1
    lx = np.array([0, tw, 0, tw, tw * .14, tw * .86, tw / 2, 0, tw * .14, tw / 2, tw * .86, tw]); ly = np.array([-.35, -.35, .45, .45, .95, .95, 1.18, .45, .95, 1.18, .95, .45]) * ex; uo = g.random((m_, 2)) * 3; loc = np.where(F < 0, 0, F) % 12; own = np.where(F < 0, F[:, :1], F) // 12; uv = np.stack([lx[loc], ly[loc]], -1) + uo[own]; sh = np.array([.42, .42, .92, .92, 1.03, 1.03, 1.05, .5, .5, .5, .5, .5]); col = (np.repeat(st.tints(m_, .05, .008), 12, 0) * np.tile(sh, m_)[:, None]) * np.asarray(tint)
    o = Part(V.reshape(-1, 3), F, uv=uv, m=np.full(len(F), mid(m)), c=col); q = normals(o); o = o if q[:, 2].sum() > 0 else o.flip(); w_ = cv - np.array([0, .03]); G = grid(np.stack([np.stack([w_[:, 0], np.full(len(w_), v), w_[:, 1]], 1) for v in (y0 + .01, y1 - .01)], 1), under); G = G if normals(G)[:, 2].sum() > 0 else G.flip(); return o + G.tint((.4, .4, .42)) + G.mv(0, 0, -.02).flip()
def brokenlace(st, cv, w, size=.12, m=OW, tint=GREY, seed=0, miss=.25, end=.3):
    """what is left of the carved fringe under a bargeboard: small curls in turn to both sides, uneven, some gone"""
    if st.lod: return Part()
    L = along(cv, np.array([0.]))[2]; s = np.arange(size * .8, L - end, size * .72); g = np.random.default_rng(seed); s = s + g.normal(size=len(s)) * size * .10; Q, T, _ = along(cv, s); n = len(s); k = (g.random(n) > miss) & (vnoise(np.c_[s * .9, 0 * s, 0 * s + seed], 1., 3, 2) < .42); an = -np.degrees(np.arctan2(T[:, 1], T[:, 0])); D_ = np.c_[Q[:, 0] + T[:, 1] * w * .86, np.zeros(n), Q[:, 1] - T[:, 0] * w * .86]; o = []
    for j, c in enumerate((-1.0, 1.0)):
        q = k & (np.arange(n) % 2 == j); lf = K.leaf(size * 1.15, size * .80, .030, m, c, 1., 6).rot('x', 180); o.append(arr(lf, rots('y', an * .6 + g.normal(size=n) * 10)[q], D_[q], (np.ones(3) * np.clip(1 + g.normal(size=(n, 1)) * .25, .5, 1.5))[q], st.tints(n, .18, .02)[q] * np.array(tint)))
    return join(o)
def along(cv, s): L = np.r_[0, np.linalg.norm(np.diff(cv, axis=0), axis=1).cumsum()]; P = np.stack([np.interp(s, L, cv[:, k]) for k in (0, 1)], 1); T = nz(np.stack([np.interp(s + .06, L, cv[:, k]) - np.interp(s - .06, L, cv[:, k]) for k in (0, 1)], 1)); return P, T, L[-1]
def board(st, cv, w=.28, m=OW, tint=GREY, d=.06, fringe=.16, every=.30, bells=True, seed=0, rib=None, end=.25, ribt=None):
    """bargeboard under the tile edge on the +x side, in the plane y=0 (front to -y): plank, raised lip, a fringe of carved drops and little bells"""
    g = np.random.default_rng(seed); P = np.c_[cv[:, 0], np.zeros(len(cv)), cv[:, 1]]; N = np.c_[-np.gradient(cv[:, 1]), np.gradient(cv[:, 0])]; N = nz(N); N = N * np.sign(N[:, 1:]); off = lambda k: P + np.c_[N[:, 0] * k, 0 * P[:, 0], N[:, 1] * k]; o = [sweep(off(-w * .40), rect(d, w, .012 * st.bev), m, up=(0, 0, 1)).tint(tint), sweep(off(.05) + [0, -.02, 0], rect(d + .05, .05, .01), rib or m, up=(0, 0, 1)).tint(tint if not rib else (ribt or (1, 1, 1)))]
    if fringe and st.lod < 2:
        _, _, L = along(cv, np.array([0.])); s = np.arange(every * .8, L - end, every); Q, T, _ = along(cv, s); n = len(s); keep = g.random(n) > st.pick(.06, .35, 0); down = np.c_[Q[:, 0] + T[:, 1] * w * .85, np.zeros(n), Q[:, 1] - T[:, 0] * w * .85]; lf = K.leaf(fringe * 1.25, every * .82, d * .55, m, .5, 1., 7).rot('x', 180).rot('z', 180); o.append(arr(lf, rots('y', -np.degrees(np.arctan2(T[:, 1], T[:, 0])) * .55 + g.normal(size=n) * 3)[keep], down[keep], (np.ones(3) * (1 + g.normal(size=(n, 1)) * (.20 if fringe > .25 else .03)))[keep], st.tints(n, .15, .02)[keep] * np.array(tint)))
        if bells: b = lathe([(.0, .062), (.018, .055), (.026, .03), (.036, 0)], 9, 'gilt', cap=False) + K.leaf(.075, .05, .004, 'gilt', 0, .7, 5).rot('x', 180).mv(0, 0, -.02); q = keep & (np.arange(n) % 3 == 1); o.append(arr(b.tint((.34, .30, .24)), rots('z', g.random(n) * 90)[q], down[q] - [0, 0, fringe * 1.1 + .05]))
    return join(o)
HK = np.array([(-.30, .02), (.06, -.01), (.14, .045), (.20, .135), (.222, .235), (.205, .305), (.16, .355), (.112, .383), (.134, .395), (.143, .433), (.120, .447), (.146, .462), (.128, .49), (.112, .505), (.100, .555), (.084, .500), (.068, .435), (.060, .395), (.044, .372), (.030, .365), (.034, .345), (.014, .332), (.030, .312), (.066, .306), (.108, .286), (.124, .246), (.112, .204), (.082, .192), (.066, .212), (.080, .232), (.074, .256), (.046, .262), (.012, .238), (-.002, .205), (-.022, .183), (-.012, .160), (-.05, .150), (-.12, .175), (-.30, .275)])
def nagahook(st, H=.9, m=OW, tint=GREY, glass=True, d=.085, body=None):
    """lower end of a bargeboard, traced from the carved ones of Wat Ton Kwen: the board swells to a disc, the serpent rises out of it and looks away from the roof; scales, an inner spiral and chips of coloured glass. Runs to +x, front to -y"""
    k = H / .555; h = HK * k; o = [prism(h, d, .014 * k, m).tint(tint)]
    if st.lod < 2:
        t = np.linspace(0, 1, 15); a = np.radians(200 - 430 * t); r = (.115 - .080 * t) * k; c = np.array([.095, .165]) * k
        for s in (-1, 1): o += [tube(np.c_[c[0] + np.cos(a) * r, np.full(15, s * d * .52), c[1] + np.sin(a) * r], np.linspace(.013, .006, 15) * k, 6, m).tint(tint), tube(np.c_[h[2:10, 0] * .90, np.full(8, s * d * .5), h[2:10, 1] * .97 + .01 * k], .011 * k, 6, m).tint(tint), tube(np.array([(.06, 0, .33), (.085, 0, .39), (.10, 0, .43), (.095, 0, .47)]) * k + [0, s * d * .5, 0], .010 * k, 6, m).tint(tint), lathe([(.014 * k, 0), (.010 * k, .006), (.001, .009)], 9, m, cap=False).rot('x', 90 * -s if s > 0 else 90).mv(.108 * k, s * d * .5, .463 * k).tint(np.array(tint) * .5)]
        n = 26; s_ = np.linspace(0, 1, n); g = np.random.default_rng(3); pt = np.stack([np.interp(s_, np.linspace(0, 1, 7), np.array(v) * k) for v in ((.03, .11, .175, .19, .165, .12, .075), (.04, .065, .13, .22, .30, .35, .41))], 1); lf = K.leaf(.034 * k, .040 * k, .010, m, 0, .9, 5).tint(np.array(tint) * .88)
        for e in (-.017, .013): o.append(arr(lf, rots('y', np.linspace(80, -25, n)), np.c_[pt[:, 0] + e * k, np.full(n, -d * .5), pt[:, 1]]))
        if glass and st.k != 'S':
            c = np.array([(.06, .11, .30), (.34, .35, .20), (.07, .13, .32), (.38, .38, .24), (.05, .17, .17), (.33, .33, .18)]); q = np.array([(.03, .30), (.15, .20), (.075, .285), (.185, .185), (.055, .12), (.125, .11)]) * k; o.append(arr(lathe([(.017 * k, 0), (.013 * k, .006), (.001, .008)], 7, 'glaze' if 'glaze' in MATS else 'paint', cap=False).rot('x', 90), rots('y', np.arange(6) * 50.), np.c_[q[:, 0], np.full(6, -d * .5 - .004), q[:, 1]], np.array([(1, 1, 1.5)] * 6), c))
    return join(o)
def wavehorn(st, H=1.3, m=OW, tint=GREY, r=.085, scal=True):
    """ridge finial of the old timber halls: a thin snake that rises in three bends; leans out over the gable to -y"""
    P = np.array([(0, .14, -.14), (0, .0, -.01), (0, -.09, .12), (0, -.125, .26), (0, -.085, .40), (0, -.02, .53), (0, .0, .65), (0, -.035, .77), (0, -.07, .88), (0, -.065, 1.0)]) * [H, H, H]; q = horn_(P, np.array([1.25, 1.35, 1.25, 1.0, .74, .58, .46, .36, .24, .04]) * r, m, .72, 9); return q.tint(tint)
def horn_(P, r, m, flat, n): return K.horn(P, r, m, flat, n)
def roofs(st, secs, tint=(1, 1, 1), size=None, mix=None, bw=.28, bm=OW, bt=GREY, fringe=.16, hook=None, horn=None, ridge=('limewash', (.72, .70, .66), .30, .16), verge=None, wood=OW, wt=DARK, gable=None, seed=0, ov=.10, rib=None, tile='rooftile', spire=None, upper=0, bells=True, bd=.06, bargef=None, tiler=None, lacef=None, ribt=None):
    """secs: dicts y0, y1, S (list of slope curves), f / b: exposed gable at the front / at the back, g: recess of the gable boards"""
    o = []
    for i, s in enumerate(secs):
        y0, y1, S = s['y0'], s['y1'], s['S']; q = []
        for j, cv in enumerate(S):
            q += [tiler(st, cv, y0, y1, seed + i * 10 + j), tiler(st, cv, -y1, -y0, seed + i * 10 + j + 5).rot('z', 180)] if tiler else [ctiles(st, cv, y0, y1, seed + i * 10 + j, tint, size, mix, tile), ctiles(st, cv, -y1, -y0, seed + i * 10 + j + 5, tint, size, mix, tile).rot('z', 180)]; x, z = cv[-1]
            for e in (1, -1):
                q.append(beam((e * (x - .05), y0 + .02, z - .10), (e * (x - .05), y1 - .02, z - .10), .045, .13, .008, wood).tint(wt))
                if j + 1 < len(S): c = S[j + 1][0]; q.append(beam((e * (c[0] - .02), y0 + .05, (z + c[1]) / 2 - .02), (e * (c[0] - .02), y1 - .05, (z + c[1]) / 2 - .02), .05, max(.1, z - c[1] + .10), .006, wood).tint(wt))
            if verge:
                for ye, on in ((y0, s.get('f')), (y1, s.get('b'))):
                    if not on: continue
                    vm, vt, vw = verge; c = ye + (vw / 2 if ye == y0 else -vw / 2); V = sweep(np.c_[cv[:, 0], np.full(len(cv), c), cv[:, 1] + .045], rect(vw, .05, .014), vm, up=(0, 0, 1)).tint(vt); q += [V, V.sc(-1, 1, 1)]
        h = S[0][0, 1]; rm, rt, rw, rh = ridge; sec = np.array([[-rw / 2, -.18], [rw / 2, -.18], [rw * .42, rh * .3], [rw * .28, rh], [-rw * .28, rh], [-rw * .42, rh * .3]]); n = max(2, int((y1 - y0) / .9)); Y = np.linspace(y0 - .03, y1 + .03, n * 3 + 1); rise = lambda y: .10 * np.abs((y - (y0 + y1) / 2) / ((y1 - y0) / 2)) ** 5; q.append(sweep(np.c_[0 * Y, Y, h + .03 + rise(Y) + vnoise(np.c_[Y, 0 * Y, 0 * Y], 1.3, i, 2) * st.pick(.012, .05, 0)], sec, rm).tint(rt))
        for face, ye, on in ((1, y0, s.get('f')), (-1, y1, s.get('b'))):
            if not on: continue
            e = []
            for j, cv in enumerate(S):
                if bargef: b = bargef(st, cv, i, j); e += [b, b.sc(-1, 1, 1)]; continue
                b = board(st, cv, bw, bm, bt, bd, fringe, seed=seed + i * 3 + j, rib=rib, bells=bells, ribt=ribt); b = b + (lacef(st, cv, bw, seed + i * 3 + j + (50 if face < 0 else 0)) if lacef else Part()); b = b + (hook(st, i, j).mv(cv[-1, 0] - .06, 0, cv[-1, 1] - bw * .45) if hook and np.random.default_rng(seed + i * 7 + j + (3 if face < 0 else 0)).random() > st.pick(0, .2, 0) else Part()); e += [b, b.sc(-1, 1, 1)]
            if horn: e.append(horn(st, i).mv(0, -.02, h + .10 + .10))
            e = join(e).mv(0, -ov, 0); q.append((e if face > 0 else e.rot('z', 180)).mv(0, ye, 0))
            if gable: G = gable(st, s, i, face); G = (G if face > 0 else G.rot('z', 180)).mv(0, ye + face * s.get('g', .35), 0); q.append(G)
        if spire and s.get('sp'): q.append(spire.mv(0, (y0 + y1) / 2, h + .12))
        q = join(q)
        if st.sag > .1: t = np.clip((q.v[:, 1] - y0) / (y1 - y0), 0, 1); w = .3 + .7 * np.clip((q.v[:, 2] - S[-1][-1, 1]) / (h - S[-1][-1, 1]), 0, 1); d = 4 * t * (1 - t) * st.sag * min(1.4, (y1 - y0) / 6) * w; q = q.cp(v=q.v - np.c_[-d * .2 * np.sin(q.v[:, 1]), 0 * d, d])
        o.append(q)
    return join(o)
def slab(x, z, d, b=0, m='teak'):
    """board symmetric to x=0: half widths x at heights z, d thick, y centred (safe for the hollow outline under a curved roof)"""
    g = lambda y: grid(np.stack([np.c_[-x, 0 * x + y, z], np.c_[x, 0 * x + y, z]], 1), m, np.stack([np.c_[-x, -z], np.c_[x, -z]], 1)); f = g(-d / 2); f = f if normals(f)[:, 1].sum() < 0 else f.flip(); k = g(d / 2); k = k if normals(k)[:, 1].sum() > 0 else k.flip(); rim = [grid(np.stack([np.c_[s * x, 0 * x - d / 2, z], np.c_[s * x, 0 * x + d / 2, z]], 1), m) for s in (-1, 1)]; return join([f, k] + [q if normals(q)[:, 0].sum() * s > 0 else q.flip() for q, s in zip(rim, (-1, 1))])
def curt(X, lo, hi, d, m='teak'):
    """board between two curves lo and hi (heights at X), d thick, y centred; safe for hollow outlines"""
    X = np.asarray(X, float); lo, hi = lo + 0. * X, np.maximum(hi + 0. * X, lo + 0. * X + .002); s = 1 if X[-1] > X[0] else -1; g = lambda y: grid(np.stack([np.c_[X, 0 * X + y, lo], np.c_[X, 0 * X + y, hi]], 1), m, np.stack([np.c_[X, -lo], np.c_[X, -hi]], 1)); a = g(-d / 2); a = a if normals(a)[:, 1].sum() < 0 else a.flip(); b = g(d / 2); b = b if normals(b)[:, 1].sum() > 0 else b.flip(); e = [grid(np.stack([np.c_[X, 0 * X - d / 2, z], np.c_[X, 0 * X + d / 2, z]], 1), m) for z in (lo, hi)]; return join([a, b] + [q if normals(q)[:, 2].sum() * w > 0 else q.flip() for q, w in zip(e, (-1, 1))])
def halfw(S):
    """half width of the space under the roof at height z"""
    P = [(x, z) for x, z in S[0]]
    for a, c in zip(S[:-1], S[1:]): P += [(c[0, 0] + .10, a[-1, 1] - .004)] + [(x, z) for x, z in c if z < a[-1, 1] - .01]   # below an eave the wall steps back to the head of the next slope
    P = np.array(P); return lambda z: np.interp(-np.asarray(z, float), -P[:, 1], P[:, 0])
def coffers(st, S, z0, z1=None, rows=4, m=OW, tint=DARK, pm='woodcarve', pt=(.55, .50, .46), lim=9., rail=.11, seed=0, inset=.16, back=True, frm=None):
    """gable of posts and beams (ma tang mai) filled with panels: every row narrower, a rosette or carved board in each field. Front y=0"""
    hw = halfw(S); top = S[0][0, 1] - .25; z1 = z1 or top - .25; o = []; Z = np.linspace(z0, z1, rows + 1); z = np.linspace(z0, top, 22); x = np.minimum(np.maximum(hw(z) - inset, .02), lim)
    if back: o.append(slab(x, z, .05, .004, m).tint(np.array(tint) * .8).mv(0, .05, 0))
    for r in range(rows + 1):
        w = min(float(hw(Z[r] + .06)) - inset, lim)
        if w < .15: break
        o += [box(2 * w, .13, rail * 1.2, .012, m).tint(tint).mv(0, -.02, Z[r]), box(2 * w, .17, rail * .35, .008, m).tint(np.array(tint) * 1.25).mv(0, -.02, Z[r] + rail * .55)]
        if r == rows: w2 = 0; o.append(box(.12, .12, max(.05, top - Z[r]), .01, m, True).tint(tint).mv(0, -.02, Z[r])); break
        w2 = min(float(hw(Z[r + 1] - .02)) - inset, lim); n = max(1, int(round(2 * w2 / .85))); n += (n % 2 == 0); xs = np.linspace(-w2, w2, n + 1)
        for a in xs: o.append(box(.10, .11, Z[r + 1] - Z[r], .010, m, True).tint(tint).mv(a, -.02, Z[r]))
        for a, b in zip(xs[:-1], xs[1:]):
            W, H = b - a - .16, Z[r + 1] - Z[r] - .20
            if min(W, H) > .12: o += [box(W, .03, H, .006, pm).uvm(1).tint(np.array(pt) * st.tints(1, .18, .03)[0]).mv((a + b) / 2, -.01, (Z[r] + Z[r + 1]) / 2), sweep(np.array([(a + b) / 2 + W / 2 * np.array([-1, 1, 1, -1]), np.full(4, -.035), (Z[r] + Z[r + 1]) / 2 + H / 2 * np.array([-1, -1, 1, 1])]).T, rect(.028, .035, .006), frm or m, up=(0, -1, 0), closed=True).tint(np.array(tint) * 1.5 if not frm else (1, 1, 1))]
    return join(o)
def lotuscap(st, r, h=.55, m='gilt', tint=(.62, .52, .38)):
    """faded capital of a timber pillar: two whorls of long lotus petals"""
    n = st.n(12, 6); return join([arr(K.leaf(h * k, 2 * np.pi * r / n * 1.25, .03, m, 0, .8, 6).rot('x', t), rots('z', np.arange(n) * 360 / n + 90 + e), np.c_[np.cos(np.radians(np.arange(n) * 360 / n + e)) * r, np.sin(np.radians(np.arange(n) * 360 / n + e)) * r, np.full(n, z)]) for k, t, e, z in ((.62, 10, 0, 0), (.62, 18, 180 / n, h * .38))]).tint(tint) + lathe([(r + .02, h * .95), (r + .07, h), (r + .07, h + .05), (r + .03, h + .08)], st.n(20, 8), m, cap=False).tint(tint)
def barwindow(st, w=.62, h=1.1, m=OW, tint=DARK):
    """small window with turned wooden bars, front y=0, centre at z=0"""
    n = 5; return join([box(w + .16, .12, .09, .01, m).tint(tint).mv(0, 0, s * (h / 2 + .04)) for s in (-1, 1)] + [box(.09, .12, h, .01, m).tint(tint).mv(s * (w / 2 + .04), 0, 0) for s in (-1, 1)] + [lathe([(.022, -h / 2), (.022, -h * .3), (.034, -h * .22), (.020, -h * .1), (.030, 0), (.020, h * .1), (.034, h * .22), (.022, h * .3), (.022, h / 2)], 8, m, cap=False).tint(np.array(tint) * 1.2).mv((i + .5) / n * w - w / 2, 0, 0) for i in range(n)] + [box(w, .02, h, 0, 'black' if 'black' in MATS else 'teakdark').tint((.12, .11, .10)).mv(0, .05, 0)])
def oldnaga(st, x, y0, z0, y1, z1, r=.2, m='limeold', tint=(1, 1, 1), hd=.9, seed=0, up=1.75):
    """whitewashed banister naga of the village temples: a flame tail at the top, a wavy body on the parapet, the neck rises out of the mouth of a makara. From the top (y1, z1) to the foot (y0, z0), looks to -y"""
    L = y1 - y0; P = [(x, y1 + .05, z1 + .62), (x, y1 - .02, z1 + .28), (x, y1 - .30, z1 + .16), (x, y1 - L * .30, z1 + (z0 - z1) * .22 + .34), (x, y1 - L * .55, z1 + (z0 - z1) * .55 + .14), (x, y1 - L * .82, z0 + (z1 - z0) * .10 + .24), (x, y0 - .02, z0 + .26), (x, y0 - .30, z0 + .55), (x, y0 - .24, z0 + up * .58), (x, y0 - .12, z0 + up * .80)]; o = [K.naga(st, P, r, m, hd, crest=False, taper=[.30, .80, 1.05, 1.22, 1.05, .82], scale=.085, vox=.022, tint=tint)]; o.append(K.leaf(.60, .24, .08, m, .2, .9, 7).rot('z', 90).mv(x, y1 + .10, z1 + .52))
    for s in (-1, 1): o += [lathe([(.085, 0), (.075, .02), (.045, .03), (.04, .015), (.001, .035)], 12, m, cap=False).rot('y', s * 90).mv(x + s * r * 1.12, y0 + .05, z0 + .34)] + [K.horn(np.array([(x + s * r * .9, y0 + .30, z0 + a), (x + s * r * 1.25, y0 + .10, z0 + a - .05), (x + s * r * 1.2, y0 - .10, z0 + a + .06), (x + s * r * 1.05, y0 - .02, z0 + a + .17)]), np.array([.05, .06, .05, .012]), m, .5, 7) for a in (.12, .52)]
    return join(o)
def limenaga(st, x, y0, z0, y1, z1, r=.145, m='limeold'):
    """whitewashed naga of Wat Ton Kwen: slim smooth body that follows the stair wall in one wave, upright neck, small closed head, tall narrow crest built of rings that end in a point; at the top a tail of the same shape. Black mildew on its upper side"""
    L = y1 - y0; P = catmull(np.array([(x, y1 + .02, z1 + .62), (x, y1 - .02, z1 + .38), (x, y1 - .16, z1 + .20), (x, y1 - L * .24, z1 + .17), (x, y1 - L * .46, z1 + (z0 - z1) * .34 + .22), (x, y1 - L * .68, z1 + (z0 - z1) * .72 + .16), (x, y1 - L * .88, z0 + .18), (x, y0 - .10, z0 + .17), (x, y0 - .27, z0 + .36), (x, y0 - .26, z0 + .70), (x, y0 - .18, z0 + 1.02), (x, y0 - .16, z0 + 1.20)]), 8); n = st.n(70, 12); Q = resample(P, n); s = np.linspace(0, 1, n); R = r * np.interp(s, [0, .08, .2, .7, .82, .94, 1.], [.50, .72, .95, 1.10, 1.15, .82, .74]); o = [K.horn(Q, R, m, 1., st.n(18, 7))]; crest = lambda h, w: lathe([(w * .9, 0)] + [q for i in range(7) for q in ((w * (1 - i / 8.6), h * i / 9 + .012), (w * (1 - i / 8.6) * 1.02, h * i / 9 + h * .045), (w * (1 - i / 8.6) * .80, h * (i + .9) / 9))] + [(w * .16, h * .82), (.004, h)], st.n(14, 6), m, cap=False)
    h = Q[-1]; o += [K.horn(np.array([(x, h[1] + .10, h[2] - .10), (x, h[1] + .02, h[2] + .08), (x, h[1] - .14, h[2] + .12), (x, h[1] - .30, h[2] + .08), (x, h[1] - .38, h[2] + .13)]), np.array([.10, .135, .115, .075, .03]), m, .86, st.n(14, 7)), crest(.82, .095).rot('x', -6).mv(x, h[1] + .03, h[2] + .14), crest(.60, .070).mv(x, y1 + .02, z1 + .56)]
    if st.lod < 2: o += [K.leaf(.20, .09, .035, m, .5, .8, 6).rot('z', -s_ * 60).rot('x', 20).mv(x + s_ * .10, h[1] + .02, h[2] + .10) for s_ in (-1, 1)] + [lathe([(.026, 0), (.020, .010), (.001, .016)], 9, m, cap=False).tint((.35, .33, .3)).rot('y', s_ * 90).mv(x + s_ * .096, h[1] - .12, h[2] + .15) for s_ in (-1, 1)]
    p = join(o)
    if st.k == 'S': return p
    u = np.clip(normals(p)[:, 2], 0, 1); v = vnoise(p.v * [1.6, 1.6, .5], 1., 71, 2); k = np.clip(u * .55 + v * .55 + .02, 0, 1) * st.pick(.62, 1., 0); return p.tint(1 - k[:, None] * np.array([.62, .61, .58]))
def mildew(p, st, z1, seed=8, k=1.):
    """black damp of the rainy season on lime plaster: a ragged band at the foot, runs below the ledge at z1"""
    if st.k == 'S': return p
    lim = np.isin(np.arange(len(p.v)), np.unique(np.where(p.f < 0, p.f[:, [0]], p.f)[np.isin(p.m, [mid(q) for q in ('limeclean', 'limeold', 'limewash')])])); z = p.v[:, 2]; a = vnoise(p.v * [1., 1., .25], 2.2, seed, 3); b = vnoise(p.v * [1, 1, 1], .7, seed + 1, 3); c = vnoise(p.v * [1, 1, .12], 6., seed + 2, 2); foot = np.clip(1 - z / (z1 * (.38 + .55 * np.clip(b + .25, 0, 1))), 0, 1) ** .7; led = np.clip(1 - np.abs(z1 - .16 - z) / (.16 + .55 * np.clip(a + .2, 0, 1)), 0, 1) * np.clip(.35 + a * 1.4 + c * .8, 0, 1); hi = np.clip(b * 1.5 - .25, 0, 1) * np.clip(1.4 - z / (z1 * 2.2), 0, 1) * .5; d = np.clip(np.maximum(foot * (.75 + a * .5), led) + hi, 0, 1) * lim * k * st.pick(.80, .95, 0); return p.tint(1 - d[:, None] * np.array([.88, .87, .84]))
def tkwood(p, st, seed, k=1.): v = vnoise(p.v * [1, 1, .5], 1.1, seed, 3); return p.tint((1 + v * .35 * k)[:, None] * np.array([1, 1, 1.]))
TKMIX = [(.12, (.84, .86, .92)), (.10, (1.45, 1.42, 1.38)), (.12, (1.16, 1.02, .98)), (.06, (.62, .66, .70))]
def damp(p, st, z1, seed=8):
    """grey damp that climbs up the foot of a wall and runs down below its ledges; only plaster is touched"""
    if st.k == 'S': return p
    f = np.isin(p.m, [mid('limeclean'), mid('limewash'), mid('limeold')]); k = np.zeros(len(p.v), bool); k[p.f[f][p.f[f] >= 0]] = True; z = p.v[:, 2]; n = vnoise(p.v * [1, 1, .35], 1.3, seed, 3); s = vnoise(p.v * [2.5, 2.5, .12], 1.6, seed + 1, 2); a = np.clip((1 - z / z1) * 1.15 + n * .9 - .25, 0, 1) * .55 + np.clip(s * 1.3 - .15, 0, 1) * .30; return p.tint(np.where(k[:, None], 1 - a[:, None] * np.array([.62, .60, .56]), 1.))
@asset('WatTonKwen_Viharn', 'Hang Dong', 'วิหารวัดต้นเกว๋น (วัดอินทราวาส)')
def tkviharn(st):
    """Read from photographs (Commons: C360_2013-09-22-11-51-02-620, วิหารไม้วัดต้นเกว๋น, ความงดงามของวิหารไม้วัดต้นเกว๋น, ปนะตูวัดต้นเกว๋น, ลายจำหลักไม้บนหลังคาวิหาร, Wat Ton Kwaen 01):
    1 small and steep: 10 m high, 9.6 m over the eaves, 17 m long; three roof sections step down to the front, two to the back, each about 0.75 m lower and 0.35 m narrower.
    2 every section: steep hollow upper roof, a dark timber band, a flatter skirt that comes down to 3.5 m. Tiles small, dark red-brown (#5a3a30), some black.
    3 all timber bare and weathered: brown-black under the roof (#2b211b), silver grey on the boards and finials (#756c62). No gold left except traces.
    4 bargeboards end in carved nagas that swell to a disc and look outwards, chips of blue and yellow glass in them; along their lower edge a fringe of carved drops and small bells.
    5 ridge horns are thin snakes with three bends, 1.3 m.
    6 front: open doorway between two pillars with faded lotus capitals, a cusped hanging board in it, coffered gable above, on both sides timber screens with turned bars.
    7 behind the porch cream plastered walls with dark posts, two small barred windows on each side; moulded white base 1.25 m, grey with damp.
    8 stair of seven red tile steps between two whitewashed nagas with black lichen, 1.9 m high heads with a tall flame crest."""
    o = []; bh = 1.25; mk = lambda k, y0, y1, **q: dict(y0=y0, y1=y1, S=slope2(9.95 + 1.0 * k, 2.38 + .33 * k, 5.95 + .62 * k, 4.50 + .36 * k, 3.02 + .36 * k, .48, .42, (.58, .48)), **q); secs = [mk(0, -8.3, -5.0, f=1, g=.95), mk(1, -5.5, -2.0, f=1, g=.30), mk(2, -2.5, 4.6, f=1, b=1, g=.30, sp=1), mk(1, 4.2, 6.6, b=1, g=.30), mk(0, 6.2, 8.2, b=1, g=.55)]
    def gb(st_, s, i, face): return coffers(st, s['S'], 5.0, None, 4, OW, DARK, 'woodcarve', (.20, .19, .19), 3.0) if i == 0 else (lambda z: slab(np.maximum(halfw(s['S'])(z) - .12, .02), z, .06, .005, OW))(np.linspace(s['S'][1][-1, 1] + .15, s['S'][0][0, 1] - .2, 24)).tint(DARK)
    BG = st.pick((.40, .40, .43), (.8, .8, .8), 1); EG = st.pick((1.05, 1.25, 1.48), (1, 1, 1), 1); HG = st.pick((.40, .41, .43), (.7, .7, .7), 1); o.append(roofs(st, secs, st.pick((.225, .41, 1.02), (.62, .74, .98), 1), (.14, .125, .018), TKMIX, .27, bm='oldwood', bt=BG, fringe=0, rib='greywood', ribt=EG, lacef=lambda s, cv, w, sd: brokenlace(s, cv, w, .115, 'greywood', np.array(EG) * .62, sd), hook=lambda s, i, j: nagahook(s, 1.10 if j == 0 else 1.18, 'serpentwood', HG, False).sc(.86, 1, 1.06), horn=lambda s, i: wavehorn(s, 1.75, 'oldwood', (.60, .58, .56), .10), ridge=('limeclean', (.20, .195, .19), .15, .07), gable=gb, seed=300, ov=.12, spire=K.chattra(st, .13, 4).tint((.8, .74, .64))))
    W = lambda b, t=DARK: b.tint(np.array(t) * st.tints(1, .16, .02)[0]); hb = [3.05, 3.38, 3.72]; bs = [(-7.55, -5.05, 0), (-5.05, -2.1, 1), (-2.1, 4.35, 2), (4.35, 6.3, 1), (6.3, 7.65, 0)]
    for y0, y1, k in bs:                                                        # base, walls, posts of every section
        h = hb[k]; o.append(pstack(rectp(h, (y1 - y0) / 2 + .02), [(.24, 0), (.24, .16), (.16, .24), (.16, .32), (.05, .42), (.04, .92), (.10, .98), (.10, 1.08), (.03, 1.14), (.03, bh)], 'limeclean', b=.02, r=.012, seg=(.5, 1.6, None)[st.lod]).tint(st.pick((.74, .70, .60), (.8, .78, .72), 1)).mv(0, (y0 + y1) / 2, 0)); top = float(halfz(secs[(0, 1, 2)[k]]['S'], np.array([h]))[0]) - .22
        for s in (-1, 1):
            x = s * (h - .14); n = max(1, round((y1 - y0) / 2.2)); Y = np.linspace(y0 + .13, y1 - .13, n + 1); o += [W(box(.24, .24, top - bh + .10, .012, OW, True)).mv(x, y, bh) for y in Y]; o += [W(beam((x, y0, top - .1), (x, y1, top - .1), .16, .22, .01, OW)), W(beam((x, y0, top - .62), (x, y1, top - .62), .10, .12, .01, OW))]
            for a, b in zip(Y[:-1], Y[1:]):
                L = b - a - .24; c = (a + b) / 2
                if k == 0 and y0 < 0: o += [box(.12, L, .55, .01, 'limeclean', True).tint((.84, .77, .64)).mv(x, c, bh), W(box(.06, L, .42, .008, 'woodcarve'), (.20, .19, .19)).mv(x, c, bh + .80), W(box(.10, L, .07, .01, OW)).mv(x, c, bh + 1.05), W(box(.05, L, .50, .006, OW)).mv(x, c, top - .85), W(box(.10, L, .07, .01, OW)).mv(x, c, bh + 1.62)] + [barwindow(st, min(L / 2 - .2, .85), .46).rot('z', s * 90).mv(x, c + e * L * .25, bh + 1.33) for e in (-1, 1)]
                else:
                    o += [box(.13, L, top - .65 - bh, .008, 'limeclean', True).tint(np.array(st.pick((.86, .78, .64), (.62, .60, .52), 1)) * st.tints(1, .06, .02)[0]).mv(x, c, bh), W(box(.05, L, .45, .006, OW)).mv(x, c, top - .36)]
                    if k == 2 and c < 2.5 and L > 1.2 or k == 1 and y0 < 0: o.append(barwindow(st, .52, 1.05).rot('z', s * 90).mv(x + s * .05, c, bh + 1.25))
    yb = bs[-1][1]; z = np.linspace(bh, 7.5, 16); x = np.minimum(halfw(secs[-1]['S'])(z) - .25, 2.95); o.append(slab(x, z, .14, .01, 'limeclean').tint((.86, .78, .64)).mv(0, yb - .1, 0)); o += [W(box(.24, .26, 5.2, .012, OW, True)).mv(s * 1.0, yb - .1, bh) for s in (-1, 1)] + [W(box(6.0, .26, .2, .012, OW)).mv(0, yb - .1, 4.1)]
    # front
    yf = -7.42
    for s in (-1, 1):
        o += [pstack(redent(.17, (.03,)), [(.05, bh), (.05, bh + .10), (0, bh + .15), (0, 5.1)], OW, r=.004).tint(st.pick((.56, .32, .27), DARK, 1)).mv(s * .98, yf, 0), lotuscap(st, .19, .5, OW, (.62, .50, .36)).mv(s * .98, yf, 4.42), W(box(.26, .26, float(halfz(secs[0]['S'], np.array([3.05]))[0]) - .10 - bh, .012, OW, True)).mv(s * 2.90, yf, bh)]; c = s * 1.95; L = 1.62; o += [box(L, .13, .55, .01, 'limeclean', True).tint((.84, .77, .64)).mv(c, yf, bh), W(box(L, .06, .46, .008, 'woodcarve'), (.20, .19, .185)).mv(c, yf - .02, bh + .80), W(box(L, .11, .08, .01, OW)).mv(c, yf, bh + 1.06), barwindow(st, 1.36, .44).mv(c, yf, bh + 1.36), W(box(L, .10, .08, .01, OW)).mv(c, yf, bh + 1.66), W(box(L, .05, .36, .008, 'woodcarve'), (.20, .19, .185)).mv(c, yf - .02, bh + 1.90), W(box(L + .1, .14, .14, .01, OW)).mv(c, yf, bh + 2.16)]
        X = np.linspace(1.15, 2.95, 9); Zt = halfz(secs[0]['S'], X) - .20; o += [curt(X * s, bh + 2.2, Zt, .05, OW).tint(np.array(DARK) * .85).mv(0, yf + .03, 0)] + [W(box(.09, .11, max(.1, float(halfz(secs[0]['S'], np.array([v]))[0]) - .25 - bh - 2.2), .01, OW, True)).mv(s * v, yf - .02, bh + 2.2) for v in (1.75, 2.35)] + [W(box(1.7, .10, .09, .01, OW)).mv(s * 2.0, yf - .02, bh + 2.75)]
    pl = K.pelmet(st, 1.64, .62, 'woodcarve', OW, .07, 3).tint((.32, .30, .29)); o += [pl.mv(0, yf, 4.62), W(box(2.3, .16, .16, .012, OW)).mv(0, yf, 4.70), W(box(1.66, .05, .24, .006, 'woodcarve'), (.50, .42, .30)).mv(0, yf - .03, 4.88), W(box(2 * float(halfw(secs[0]['S'])(5.18)) - .30, .16, .14, .012, OW)).mv(0, yf + .0, 5.02)]
    o += [box(5.6, 14.8, .06, .004, 'paver', True).tint((1.05, .80, .62)).mv(0, .1, bh - .02)] + [lathe([(.24, bh), (.24, bh + .1), (.20, bh + .16), (.19, 6.2 + .3 * (abs(y) < 3))], st.n(20, 8), 'lacquer', cap=False).tint((.75, .55, .5)).mv(s * 1.25, y, 0) for s in (-1, 1) for y in (-4.9, -2.0, .6, 3.2)] + [box(4.8, .08, 5.0, .01, 'lacquer', True).tint((.5, .32, .3)).mv(0, 5.4, bh)]
    for s in (-1, 1): o.append(join([box(.80, .06, 2.7, .012, OW, True).tint((.75, .66, .55)), box(.62, .08, 1.0, .01, 'woodcarve', True).tint((.8, .7, .6)).mv(0, 0, .3), box(.62, .08, .9, .01, 'woodcarve', True).tint((.8, .7, .6)).mv(0, 0, 1.5)]).mv(-.40 * -1, 0, 0).rot('z', 78 if s < 0 else 102).mv(s * .80, yf + .15, bh))
    o = [mildew(tkwood(join(o), st, 31), st, bh, 31)]; ys = -7.80; run = 2.05                      # stair
    o += [K.stairs(st, 1.62, bh, run, 'rooftile', 7).tint(st.pick((.70, .34, .30), (.7, .55, .5), 1)).mv(0, ys - run, 0)]; w = []
    for s in (-1, 1): x = s * 1.05; w += [prism([(0, 0), (run + .1, 0), (run + .1, bh + .32), (run - .25, bh + .30), (.35, .50), (0, .48)], .36, .025, 'limeold').rot('z', 90).mv(x, ys - run, 0), pstack(rectp(.33, .42), [(.05, 0), (.05, .09), (0, .14), (0, .30), (.05, .36), (.05, .44), (0, .48)], 'limeold', b=.015, r=.008).mv(x, ys - run - .28, 0), limenaga(st, x, ys - run - .02, .44, ys, bh + .22)]
    pot = lathe([(.18, 0), (.20, .05), (.17, .10), (.34, .26), (.42, .44), (.40, .56), (.33, .62), (.43, .68), (.44, .73), (.40, .74), (.36, .66)], st.n(28, 10), 'stone', cap=False).tint((.72, .69, .63)); w += [pot.mv(s * 1.75, ys - run + .2, 0) for s in (-1, 1)]; w = join(w); o.append(mildew(aged(w, st, 33, .8), st, .5, 33, .38)); p = join(o)
    if st.k == 'H': p = aged(p, st, 34, .5, moss=.8) + lathe([(.001, 0), (.012, .015), (.006, .04), (.0005, .06)], 7, 'glow', cap=False).mv(.7, yf - .3, bh + .1) + cyl(.02, .02, .1, 8, .002, 'limewash').mv(.7, yf - .3, bh)
    return p
def halfz(S, X):
    """height of the underside of the roof above x"""
    Z = np.interp(X, S[0][:, 0], S[0][:, 1]); lo = np.interp(X, S[1][:, 0], S[1][:, 1]) if len(S) > 1 else Z; return np.where(X <= S[0][-1, 0], np.minimum(Z, np.where(X >= S[1][0, 0], lo, 99) if len(S) > 1 else Z), lo)
def cull(p, keep):
    """drop faces whose centre fails keep(x, y, z); loose points go too"""
    c = p.v[np.where(p.f < 0, p.f[:, [2]], p.f)].mean(1); k = keep(c[:, 0], c[:, 1], c[:, 2]); f = p.f[k]; u = np.unique(f[f >= 0]); r = np.full(len(p.v), -1); r[u] = np.arange(len(u)); return Part(p.v[u], np.where(f < 0, -1, r[f]), p.uv[k], p.m[k], p.c[u])
def finial(st, h=1.0):
    """slim turned finial of dull zinc in the middle of a ridge"""
    return lathe([(.075, 0), (.080, .05), (.045, .10), (.055, .16), (.030, .22), (.048, .27), (.050, .31), (.024, .36), (.040, .42), (.041, .45), (.020, .50), (.032, .56), (.016, .62), (.024, .68), (.012, .75), (.016, .80), (.007, .86), (.002, h)], st.n(12, 6), 'tinplate', cap=False).tint(st.pick((.42, .41, .37), (.6, .6, .6), 1))
def zone(p, w):
    """old tiles along ridges and valleys are straw yellow and grey, not pink: w(x, y, z) in 0..1, decided tile by tile"""
    c = p.v; k = w(c[:, 0], c[:, 1], c[:, 2]) * 1.15 + vnoise(c, 1.6, 77, 3) * .9; k = np.clip((k - .42) * 3, 0, 1)[:, None]; return p.tint(1 + k * (np.array([1.05, 1.52, 1.12]) - 1))
@asset('WatTonKwen_ChaturamukSala', 'Hang Dong', 'ศาลาจตุรมุข วัดต้นเกว๋น')
def tksala(st):
    """Read from photographs (Commons: Old temple 2, ศาลาจัตุรมุขแบบล้านนา วัดต้นเกว๋น):
    1 open pavilion on a cross plan, four equal arms, 15.4 m over all; all timber, no walls. Eaves low, 2.75 m, ridges 6.1 m.
    2 every arm has one long hollow tile slope on each side, no skirt; the crossing is covered by a hipped roof that is wider than the arms, so a hip with a thick grey plaster ridge runs to each inner corner and two valleys beside it.
    3 on the crossing a short closed timber box and a small raised gable roof, ridge 9.0 m, with coffered gables.
    4 tiles thin and worn, a mix of orange, buff, brown and near black (#c07a45, #c9a87a, #4a3a30); ridge copings and wide verges of grey plaster.
    5 bargeboards plain brown, lower ends curl up as nagas, thin wavy horns on every ridge end, a small gilt parasol in the middle of each ridge.
    6 stout square posts, almost black, curved brackets under the eave plate; tile battens visible from below.
    7 plinth 0.42 m, white edge with black lichen, grey cement floor; it follows the cross with one more small step at the inner corners."""
    o = []; L = 7.7; xa, zr, ze = 3.35, 6.10, 2.72; A = K.curve((0, zr), (xa, ze), .42, 24); R1, R0 = 4.45, 1.55; Pc = K.curve((R0, 6.02), (R1, ze - .02), .42, 24); ha = lambda d: np.where(np.abs(d) <= xa + .02, np.interp(np.abs(d), A[:, 0], A[:, 1]), -9.); hp = lambda r: np.where(r <= R1 + .03, np.interp(r, Pc[:, 0], Pc[:, 1]) + np.maximum(R0 - r, 0) * 1.2, -9.); tint = st.pick((1.42, 1.98, 3.55), (.72, .70, .66), 1); size = (.14, .15, .020); mix = [(.05, (.52, .58, .62)), (.10, (1.10, 1.22, 1.14)), (.10, (.84, .82, .86)), (.05, (.92, 1.02, 1.10))]
    for q in range(4):
        t = join([ctiles(st, A, 1.3, L, 400 + q * 10, tint, size, mix, under=False), ctiles(st, A, -L, -1.3, 405 + q * 10, tint, size, mix, under=False).rot('z', 180)]) if not st.lod else join([K.tiles(st, A, 1.3, L, 1, 'rooftile', tint), K.tiles(st, A, -L, -1.3, 1, 'rooftile', tint).rot('z', 180)]); t = cull(t, lambda x, y, z: (hp(np.maximum(np.abs(x), np.abs(y))) < ha(x) + .015) & (np.abs(x) < y + .05)); o.append(zone(t, lambda x, y, z: np.maximum(np.clip((z - 5.0) / .9, 0, 1), np.clip(1 - (ha(x) - hp(np.maximum(np.abs(x), np.abs(y)))) / .30, 0, 1) * (y < 5.2))).rot('z', q * 90)); t = K.tiles(st, Pc, -R1, R1, 440 + q, 'rooftile', tint, size, False) if st.lod else ctiles(st, Pc, -R1, R1, 440 + q, tint, size, mix, under=False); o.append(cull(t, lambda x, y, z: (np.abs(y) < x + .02) & (ha(y) < hp(x) + .015))); o[-1] = zone(o[-1], lambda x, y, z: np.maximum(np.clip(1 - (x - np.abs(y)) / .62, 0, 1), np.clip(1 - (hp(x) - ha(y)) / .30, 0, 1))).rot('z', q * 90)
    n = (72, 36, 12)[st.lod]; X = np.linspace(-L + .02, L - .02, n * 2 + 1); XX, YY = np.meshgrid(X, X, indexing='ij'); hz = lambda x, y: np.maximum(np.maximum(np.where(np.abs(y) <= L, ha(x), -9), np.where(np.abs(x) <= L, ha(y), -9)), hp(np.maximum(np.abs(x), np.abs(y)))); Z = hz(XX, YY); Zs = np.where(Z < 0, ze - .05, Z) - .055; g = grid(np.stack([XX, YY, Zs], -1), 'tilefar', np.stack([XX, YY], -1)); g = cull(g, lambda x, y, z: hz(np.abs(x) + .10, np.abs(y) + .02) > 0); g = g if normals(g)[:, 2].sum() < 0 else g.flip(); o += [g.tint((.22, .22, .24)), g.flip().mv(0, 0, .02).tint((.25, .24, .25))]; pl = ('limeold', st.pick((.60, .57, .50), (.5, .5, .46), 1)); W = lambda b, t=(.31, .28, .265): b.tint(np.array(t) * st.tints(1, .18, .02)[0]); BR = st.pick((.70, .52, .44), (.50, .40, .35), 1)
    r_ = np.linspace(R0 - .1, R1 + .02, 22); hip = sweep(np.c_[r_, r_, hp(r_) + .05], np.array([[-.19, -.10], [.19, -.10], [.14, .06], [.06, .10], [-.06, .10], [-.14, .06]]), pl[0], up=(0, 0, 1)).tint(pl[1]); xv = np.linspace(.02, xa, 20); yv = np.interp(-ha(xv), -Pc[:, 1], Pc[:, 0]); val = sweep(np.c_[xv, yv, ha(xv) + .035], rect(.13, .035, .01), pl[0], up=(0, 0, 1)).tint(np.array(pl[1]) * .95); sec = np.array([[-.15, -.16], [.15, -.16], [.13, .05], [.07, .13], [-.07, .13], [-.13, .05]]); g_ = np.random.default_rng(5)
    for q in range(4):
        a = [hip, val, val.sc(-1, 1, 1)]; Y = np.linspace(1.3, L + .03, 20); a.append(sweep(np.c_[0 * Y, Y, zr + .04 + .16 * np.clip((Y - 5.5) / 2.2, 0, 1) ** 3 + vnoise(np.c_[Y, Y * 0 + q, 0 * Y], 1.1, 7, 2) * st.pick(.015, .06, 0)], sec, pl[0]).tint(pl[1])); v = sweep(np.c_[A[:, 0], np.full(24, L - .17), A[:, 1] + .045], rect(.34, .05, .014), pl[0], up=(0, 0, 1)).tint(pl[1]); a += [v, v.sc(-1, 1, 1)]
        e = board(st, A, .25, OW, BR, .06, 0, bells=False); e = e + nagahook(st, .85, OW, BR, False).mv(xa - .05, 0, ze - .12); e = join([e, e.sc(-1, 1, 1), wavehorn(st, 1.10, OW, BR).mv(0, 0, zr + .26)]).rot('z', 180).mv(0, L + .09, 0); a.append(e); a.append(K.chattra(st, .13, 5).mv(0, 4.5, zr + .10))
        for s in (-1, 1): a.append(W(beam((s * (xa - .05), 4.35, ze - .10), (s * (xa - .05), L - .05, ze - .10), .045, .12, .008, OW), (.5, .38, .3)))
        a.append(W(beam((-R1 + .05, R1 - .05, ze - .12), (-xa, R1 - .05, ze - .12), .045, .12, .008, OW), (.5, .38, .3))); a.append(W(beam((R1 - .05, R1 - .05, ze - .12), (xa, R1 - .05, ze - .12), .045, .12, .008, OW), (.5, .38, .3)))
        if st.lod < 2:                                                          # rafters and battens
            for y in np.arange(4.75, L - .1, .62): Q = np.c_[A[:, 0], np.full(24, y), A[:, 1] - .12][::4]; b = sweep(Q, rect(.07, .10, .005), OW).tint(np.array((.5, .38, .31)) * st.tints(1, .15, .02)[0]); a += [b, b.sc(-1, 1, 1)]
            for u in np.linspace(.4, xa - .2, 9): a += [beam((s * u, 4.5, float(ha(u)) - .075), (s * u, L - .06, float(ha(u)) - .075), .035, .03, 0, OW).tint((.55, .42, .34)) for s in (-1, 1)]
        px = 2.62; hc = float(ha(px)) - .28
        for y in (4.55, 5.85, 7.05):
            for s in (-1, 1): a += [W(box(.27, .27, hc - .42, .014, OW, True)).rot('z', g_.normal() * 2).mv(s * px, y, .42)] + ([W(prism([(0, 0), (.55, .72), (.62, .72), (.60, .58), (.30, .22), (.10, -.30), (0, -.42)], .08, .012, OW), (.42, .33, .27)).mv(0, 0, 0).sc(s, 1, 1).mv(s * (px + .12), y, hc - .62)] if st.lod < 2 else [])
            a += [W(beam((-px - .25, y, hc + .02), (px + .25, y, hc + .02), .17, .24, .012, OW)), W(box(.16, .16, zr - hc - .35, .01, OW, True)).mv(0, y, hc + .1), W(beam((-1.0, y, 4.55), (1.0, y, 4.55), .12, .16, .01, OW))]
        a += [W(beam((s * px, 1.6, hc + .20), (s * px, L - .3, hc + .20), .16, .18, .012, OW)) for s in (-1, 1)] + [W(box(.32, .32, 2.62 - .42 + .25, .014, OW, True)).mv(3.72, 3.72, .42), W(box(.34, .34, 6.4, .014, OW, True)).mv(1.62, 1.62, .42), W(beam((1.62, 1.62, 5.5), (-1.62, 1.62, 5.5), .16, .22, .012, OW)), W(beam((1.62, 1.62, 3.2), (-1.62, 1.62, 3.2), .16, .22, .012, OW)), W(beam((1.62, 1.62, 3.35), (3.72, 3.72, 2.72), .16, .20, .012, OW))]; a.append(coffers(st, [np.array([(0, 6.55), (1.0, 5.6), (2.45, 3.95)])], 4.02, 5.3, 2, OW, (.42, .33, .28), OW, (.5, .4, .33), 2.4).rot('z', 180).mv(0, 7.0, 0)) if False else None; o.append(join([x for x in a if x is not None]).rot('z', q * 90))
    # raised middle
    T = K.curve((0, 9.0), (2.30, 6.78), .44, 20); o += [pstack(rectp(1.92, 1.92), [(.05, 5.62), (.05, 5.95), (0, 6.0)], pl[0], cap=(0, 0)).tint(np.array(pl[1]) * 1.1), pstack(rectp(1.80, 1.80), [(0, 5.7), (0, 7.2)], OW, cap=(0, 0)).tint((.46, .36, .30)), pstack(rectp(1.86, 1.86), [(0, 6.55), (.03, 6.57), (.03, 6.72), (0, 6.74)], OW, cap=(0, 0)).tint((.40, .31, .26))]; o += [W(box(.12, .05, 1.0, .008, OW), (.40, .31, .26)).mv(x, -1.82, 6.3).rot('z', f * 90) for f in range(4) for x in (-1.72, -.86, 0, .86, 1.72)]
    o.append(roofs(st, [dict(y0=-2.75, y1=2.75, S=[T], f=1, b=1, g=.78, sp=1)], tint, size, mix, .23, OW, BR, 0, lambda s, i, j: nagahook(s, .78, OW, BR, False), lambda s, i: wavehorn(s, 1.05, OW, BR), (pl[0], pl[1], .26, .14), (pl[0], pl[1], .30), OW, (.42, .33, .28), lambda s, q, i, f: coffers(s, q['S'], 6.85, 8.15, 2, OW, (.46, .36, .30), OW, (.62, .48, .40), 1.85), 460, .09, spire=finial(st), bells=False, lacef=lambda s, cv, w, sd: brokenlace(s, cv, w, .085, OW, BR, sd, .06))); p = tkwood(join(o), st, 41, .8)
    a, b, l = 3.02, 4.12, 7.32; q = np.array([(a, -l), (a, -b), (b, -b), (b, -a), (l, -a)]); pol = np.concatenate([q @ np.linalg.matrix_power(np.array([[0, -1], [1, 0]]), k).T for k in range(4)]); f = pstack(pol, [(.04, 0), (.04, .05), (0, .08), (0, .36), (.02, .38), (.02, .415), (0, .42)], 'limeclean', b=.012, r=.008, seg=(.4, 1.5, None)[st.lod], cap=(1, 1)); p = p + damp(aged(f, st, 42), st, .5) + pstack(offs(pol, -.22), [(0, .40), (0, .432)], 'paver', r=0, b=.004, cap=(0, 1)).tint((.98, .94, .88)); p = p.map(lambda v: np.c_[v[:, :2], np.interp(v[:, 2], [0, .42, 2.72, 6.10, 9., 12.], [0, .42, 2.44, 6.36, 9.40, 12.4])]) if st.k != 'S' else p   # eaves low, ridges high
    if st.k == 'H': p = aged(p, st, 43, .5, moss=.7) + lathe([(.001, 0), (.012, .015), (.006, .04), (.0005, .06)], 7, 'glow', cap=False).mv(2.2, -5.2, .53) + cyl(.02, .02, .1, 8, .002, 'limewash').mv(2.2, -5.2, .43)
    return p
# ------------------------------------------------------------------ large halls: light roofs of single tiles, gables of carved panels
def ltiles(st, cv, y0, y1, seed=0, tint=(1, 1, 1), size=(.20, .15), mix=None, m='rooftile', th=.018, under='teakdark'):
    """flat tiles for large roofs, 4 triangles each: every tile has its own tone, height and tilt; +x side of the slope cv"""
    if st.lod or st.k == 'S': return K.tiles(st, cv, y0, y1, seed, m, tint)
    tw, ex = size; g = np.random.default_rng(seed + 5); L = along(cv, np.array([0.]))[2]; nr = max(2, round(L / ex)); ex = L / nr; nc = max(1, round((y1 - y0) / tw)); tw = (y1 - y0) / nc; r, c = np.meshgrid(np.arange(nr), np.arange(nc), indexing='ij'); r, c = r.ravel(), c.ravel(); n = len(r); P, T, _ = along(cv, np.clip(np.arange(nr + 1) * ex, 0, L - 1e-4)); N = np.stack([-T[:, 1], T[:, 0]], 1); N *= np.sign(N[:, 1:] + 1e-9); sh = np.where(r % 2, .25, -.25) * tw; a = np.clip(y0 + c * tw + sh, y0, y1); b = np.clip(a + tw * .985, y0, y1); a = np.where(c == 0, y0, a); b = np.where(c == nc - 1, y1, b); dz = g.normal(size=(n, 2)) * .0025 * st.bjit; sl = np.abs(g.normal(size=n)) * .004 * st.bjit
    p0 = P[r] + N[r] * .004; p1 = P[r + 1] + T[r + 1] * (.012 + sl)[:, None]; q = lambda p, y, h: np.stack([p[:, 0] + N[r, 0] * h, y, p[:, 1] + N[r, 1] * h], 1); V = np.stack([q(p0, a, 0 * sl), q(p0, b, 0 * sl), q(p1, a, th + dz[:, 0]), q(p1, b, th + dz[:, 1]), q(p1, a, 0 * sl - .004), q(p1, b, 0 * sl - .004)], 1); keep = np.ones(n, bool)
    if st.lose: k = vnoise(np.stack([p0[:, 0] * .4, a * .4, p0[:, 1] * .1], 1), 1., seed, 2); keep = ~((k > .46 - st.lose) | (g.random(n) < st.lose * .25))
    V, m_ = V[keep], keep.sum(); i = np.arange(m_)[:, None] * 6; F = np.concatenate([i + [0, 1, 3, 2], i + [2, 3, 5, 4]]); uvq = np.array([[0, 0], [tw, 0], [tw, ex], [0, ex]]); uo = np.tile(g.random((m_, 1, 2)) * 3, (2, 1, 1)); uv = np.concatenate([np.tile(uvq, (m_, 1, 1)), np.tile(uvq * [1, .15], (m_, 1, 1))]) + uo; col = st.tints(n, .16, .04) * (1 + .08 * vnoise(np.stack([a * 1.1, r * .1, r * 0.], 1), 1., seed + 3, 2))[:, None] * np.asarray(tint); u = g.random(n); s0 = 0.
    for s, k in mix or []: q_ = (u >= s0) & (u < s0 + s); col[q_] *= k; s0 += s
    o = Part(V.reshape(-1, 3), F, uv=uv, m=np.full(len(F), mid(m)), c=(np.repeat(col[keep], 6, 0) * np.tile(np.array([.42, .42, 1.12, 1.12, .40, .40]), m_)[:, None])); nn = normals(o); o = o if nn[:, 2].sum() > 0 else o.flip(); w = cv - np.array([0, .03]); G = grid(np.stack([np.stack([w[:, 0], np.full(len(w), v), w[:, 1]], 1) for v in (y0 + .01, y1 - .01)], 1), under); G = G if normals(G)[:, 2].sum() > 0 else G.flip(); return o + G + G.mv(0, 0, -.02).flip()
def underz(S, X):
    """underside of a roof of several slopes above x"""
    X = np.asarray(X, float); return np.min([np.where((X >= c[0, 0] - 1e-6) & (X <= c[-1, 0]), np.interp(X, c[:, 0], c[:, 1]), 99) if i + 1 < len(S) else np.where(X >= c[0, 0], np.interp(X, c[:, 0], c[:, 1]), 99) for i, c in enumerate(S)], 0)
def field(S, x0, x1, z0, z1=99, drop=.22, n=14):
    """outline of a gable panel between x0..x1, from z0 up to z1 or the roof, whichever is lower"""
    X = np.linspace(x0, x1, n); Z = np.minimum(z1, underz(S, np.abs(X)) - drop); X, Z = X[Z > z0 + .05], Z[Z > z0 + .05]; return np.r_[[[X[0], z0]], [[X[-1], z0]], np.c_[X, Z][::-1]] if len(X) > 1 else None
def rosframe(st, P, w=.20, m='goldcarve', fm='goldemboss', y=0., every=.34, tint=(1, 1, 1), closed=True, glass=True):
    """moulded frame with a string of rosettes and small oval mirrors, along the outline P (x, z); front looks to -y"""
    P = np.asarray(P, float); k = np.linalg.norm(P - np.roll(P, 1, 0), axis=1) > 1e-3; P = P[k] if closed else P; Q = np.c_[P[:, 0], np.full(len(P), y), P[:, 1]]; o = [sweep(Q, rect(w, .07, .008), 'gilt' if 'gild' in m else m, up=(0, -1, 0), closed=closed).tint(np.array(tint) * .62)] + ([sweep(Q + [0, -.045, 0], rect(w * k_, .03, .006), 'gilt', up=(0, -1, 0), closed=closed).tint(np.array(tint) * .9) for k_ in ()])
    if st.lod < 2:
        L = np.linalg.norm(np.diff(np.r_[P, P[:1]] if closed else P, axis=0), axis=1).sum(); q = resample(np.r_[Q, Q[:1]] if closed else Q, max(3, int(L / every) + 1)); n = len(q); f = emb(w * .92, w * .92, 'flower', 0, fm, .030, max(1, st.lod)); a = np.arange(n) % 2 == 0; o.append(arr(f, None, q[a] + [0, -.035, 0], None, np.tile(np.array(tint), (a.sum(), 1))))
        if glass: g = lathe([(w * .36, 0), (w * .30, .014), (.002, .020)], 9, 'glaze' if 'glaze' in MATS else 'paint', cap=False).rot('x', 90); pal = np.array([(.75, .80, .82), (.35, .52, .75), (.75, .68, .32), (.25, .55, .50)]); o.append(arr(g, None, q[~a] + [0, -.035, 0], None, pal[np.arange((~a).sum()) % 4]))
    return join(o)
def cuspboard(st, W, H, pend, side=None, m='vineglass', d=.10, edge='greywood', tint=(1, 1, 1), et=(1, 1, 1), buds=True, top=0., crown=.30, sw=.22, er=.030, fine=3):
    """hanging board of a Lanna portal, top edge at z=0: rounded arches between pendants that curl like cloud scrolls. pend: list of (x, depth, half width); side: depth of the scrolls at both ends, sw their width"""
    side = side or H; zc = -H * (crown + .22); zt = -H * crown; P = [(-W / 2, -side)]; L_ = side + zc
    for f, k in ((0., .55), (.07, 1.15), (.20, .60), (.32, 1.0), (.46, .55), (.60, 1.25), (.76, .80), (.90, 1.35), (1., 1.6)): P.append((-W / 2 + sw * k, -side + f * L_))
    X_ = [(-W / 2 + sw * 1.6, 0)] + [(x, (dp, w)) for x, dp, w in pend] + [(W / 2 - sw * 1.6, 0)]
    for i in range(1, len(X_)):
        x0 = X_[i - 1][0] + (X_[i - 1][1][1] if X_[i - 1][1] else 0); x1 = X_[i][0] - (X_[i][1][1] if X_[i][1] else 0); u = np.linspace(0, 1, 8)[1:-1]; P += [(x0 + (x1 - x0) * v, zc + (zt - zc) * math.sin(math.pi * v) ** .55) for v in u]
        if X_[i][1]:
            x, (dp, w) = X_[i]; D = dp + zc; q = [(1., 0), (1.10, .12), (.94, .27), (.58, .34), (.70, .47), (.62, .62), (.34, .70), (.36, .82), (.14, .93)]; P += [(x - w * a_, zc - D * b_) for a_, b_ in q] + [(x, zc - D)] + [(x + w * a_, zc - D * b_) for a_, b_ in q[::-1]]
    P += [(W / 2 - sw * k, -side + f * L_) for f, k in ((1., 1.6), (.90, 1.35), (.76, .80), (.60, 1.25), (.46, .55), (.32, 1.0), (.20, .60), (.07, 1.15), (0., .55))] + [(W / 2, -side)]; Q = np.array(P); Q = Q if st.lod or fine < 2 else catmull(np.c_[Q[:, 0], 0 * Q[:, 0], Q[:, 1]], fine)[:, [0, 2]]
    o = [prism(np.r_[Q, [[W / 2, top], [-W / 2, top]]], d, .012, m).tint(tint)]; E_ = lambda k: np.c_[Q[:, 0], np.full(len(Q), -d / 2 - .012), Q[:, 1]] * 1.; o.append(tube(E_(0), er, 6, edge).tint(et))
    if st.lod == 0 and fine > 1:
        n = nz(np.stack([-np.gradient(Q[:, 1]), np.gradient(Q[:, 0])], 1)); I = Q + n * er * 2.8; I[:, 1] = np.minimum(I[:, 1], top - .05); o.append(tube(np.c_[I[:, 0], np.full(len(I), -d / 2 - .004), I[:, 1]], er * .55, 5, edge).tint(et))
        if buds:
            for x, dp, w in pend: o += [arr(K.leaf(dp * .52, w * .95, .05, m, 0, .8, 7).rot('x', 180), None, np.array([[x, -d / 2 - .01, -dp * .42]])).tint(tint), emb(w * 1.0, w * 1.0, 'flower', 0, m, .05, 0).mv(x, -d / 2 - .02, -dp * .40).tint(tint)] + [K.leaf(dp * .40, w * .5, .04, m, s * .7, .8, 6).rot('x', 180).rot('y', s * 32).mv(x + s * w * .25, -d / 2 - .01, -dp * .36).tint(tint) for s in (-1, 1)]
    return join(o)
def ribbon(P, w, m='gableband', y=0., th=.05, closed=True, tile=.56, tint=(1, 1, 1), edge='greywood', et=(1, 1, 1), lod=0):
    """flat ornamented band along an outline (x, z) with mitred corners; front looks to -y; the pattern runs along it"""
    P = np.asarray(P, float); k = np.linalg.norm(P - np.roll(P, 1, 0), axis=1) > 1e-3; P = P[k] if closed else P; a, b = nz(P - np.roll(P, 1, 0)), nz(np.roll(P, -1, 0) - P)
    if not closed: a[0], b[-1] = b[0], a[-1]
    na, nb = np.stack([-a[:, 1], a[:, 0]], 1), np.stack([-b[:, 1], b[:, 0]], 1); n = nz(na + nb); n = n / np.maximum((n * na).sum(1, keepdims=True), .45); i, o = P - n * w / 2, P + n * w / 2; q = lambda v, d: np.c_[v[:, 0], np.full(len(v), y - d), v[:, 1]]; R = np.stack([q(i, 0), q(i, th), q(o, th), q(o, 0)], 1)
    if closed: R = np.r_[R, R[:1]]; P = np.r_[P, P[:1]]
    u = np.r_[0, np.linalg.norm(np.diff(P, axis=0), axis=1).cumsum()]; u = u * max(1, round(u[-1] / (tile / 2))) * (tile / 2) / u[-1]; uv = np.stack(np.broadcast_arrays(u[:, None], np.array([0, 0, tile, tile])[None]), -1); g = grid(R, m, uv); f = g.v[g.f]; nn = np.cross(f[:, 1] - f[:, 0], f[:, 2] - f[:, 0]); g = g if nn[len(nn) // 2 if False else 1, 1] < 0 else g.flip(); out_ = [g.tint(tint)]
    if lod < 2: out_ += [sweep(q(v, th), rect(.035, .05, .010), edge, up=(0, -1, 0), closed=closed).tint(et) for v in (i, o)]
    return join(out_)
def panel(p, m='gablepanel', s=1., d=.08, tile=3., cy=.40):
    """carved board with the composition of the material centred on it"""
    if p is None: return Part()
    p = np.asarray(p, float); g = prism(p, d, .004, m); c = (p.min(0) + p.max(0)) / 2; v = g.v[g.f]; return g.cp(uv=np.stack([(v[..., 0] - c[0]) / s + tile / 2, (v[..., 2] - c[1]) / s + tile * cy], -1))
def pilaster(st, w, h, d=.34, m='paleflower', tint=(1, 1, 1), foot=.62):
    """flat pilaster of the gable: worn flower net on the shaft, lotus capital, gilded lotus foot"""
    o = [box(w, d, h - foot - .5, .05, m).tint(tint).mv(0, 0, foot + (h - foot - .5) / 2)]; a = rectp(w / 2, d / 2); o += [pstack(a, [(.10, 0), (.10, .10), (.06, .14), (.10, .22), (.10, .30), (.02, .36), (.06, .42), (.06, .50), (.0, foot + .02)], 'gilt', b=.012, r=.01).tint((.62, .50, .36)), pstack(a, [(0, h - .55), (.04, h - .52), (.04, h - .47), (.0, h - .44), (.02, h - .32), (.10, h - .12), (.10, h - .06), (.05, h)], m, b=.012, r=.01).tint(tint)]
    if not st.lod: o += [K.leaf(.38, w / 3.2, .05, 'gableband', 0, .8, 7).rot('x', 14).mv(x, -d / 2 - .02, h - .50) for x in np.linspace(-w / 3, w / 3, 3)] + [K.leaf(.34, w / 3.2, .05, 'gilt', 0, .8, 7).tint((.62, .50, .36)).rot('x', 6).mv(x, -d / 2 - .09, foot - .28) for x in np.linspace(-w / 3, w / 3, 3)]
    return join(o)
def soffit(st, S, y0, y1, m='laithong', pur='lacquer', every=1.05, drop=.10, pt=(.62, .50, .46)):
    """painted boards under the overhang of a gable, between small purlins"""
    o = []
    for cv in S:
        w = cv - np.array([0, drop]); G = grid(np.stack([np.stack([w[:, 0], np.full(len(w), v), w[:, 1]], 1) for v in (y0, y1)], 1), m); G = G if normals(G)[:, 2].sum() < 0 else G.flip(); o.append(G); L = along(w, np.array([0.]))[2]; s = np.arange(.3, L, every); Q, T, _ = along(w, s); o += [beam((x, y0, z - .05), (x, y1, z - .05), .10, .12, .01, pur).tint(pt) for x, z in Q]
    o = join(o); return o + o.sc(-1, 1, 1)
def crest(st, cv, sp=.24, h=.17, w=.13, m='gilt', tint=(1, 1, 1), lift=.10, d=.035, seed=0):
    """row of upright flame leaves on the upper edge of a bargeboard (bai raka)"""
    if st.lod == 2: return Part()
    L = along(cv, np.array([0.]))[2]; s = np.arange(sp, L - .1, sp * (1 + st.lod)); Q, T, _ = along(cv, s); n = len(s); g = np.random.default_rng(seed); k = g.random(n) > st.pick(0, .25, 0); lf = K.leaf(h, w, d, m, -.5, .9, 6); a = np.degrees(np.arctan2(T[:, 1], T[:, 0])); return arr(lf, rots('y', -a)[k], np.c_[Q[:, 0] - T[:, 1] * lift, np.zeros(n), Q[:, 1] + T[:, 0] * lift][k]).tint(tint)
def ridgeleaves(st, y0, y1, z, sp=.55, h=.26, m='steel', tint=(.5, .5, .5)): n = max(2, int((y1 - y0) / sp)); y = np.linspace(y0, y1, n); lf = K.leaf(h, h * .62, .03, m, 0, .5, 6).rot('z', 90) + K.leaf(h * .6, h * .5, .03, m, .5, .6, 5).rot('z', 90).mv(0, .05, 0); return arr(lf, None, np.c_[0 * y, y, 0 * y + z]).tint(tint) if st.lod < 2 else Part()
def pil(st, r, h, m='diaper', tint=(1, 1, 1), base='gilt', plinth=.0, pm='paint', pt=(.42, .06, .05), cap=True, bt=(1, 1, 1)):
    """round temple pillar with a lotus foot and a lotus head"""
    N = st.n(24, 8); o = [lathe([(r, plinth + .2), (r * .98, h * .5), (r * .94, h - .1)], N, m, cap=False).tint(tint), lathe([(r * 1.35, plinth), (r * 1.40, plinth + .06), (r * 1.18, plinth + .12), (r * 1.22, plinth + .20), (r * 1.04, plinth + .30), (r, plinth + .36)], N, base, cap=False).tint(bt)]
    if plinth: o.append(box(r * 3.0, r * 3.0, plinth, .02, pm, True).tint(pt))
    if cap: o.append(lathe([(r * .95, h - .62), (r * 1.05, h - .55), (r * .98, h - .48), (r * 1.10, h - .30), (r * 1.42, h - .08), (r * 1.45, h)], N, base, cap=False).tint(bt)); o.append(arr(K.leaf(.40, r * .72, .02, base, 0, .8, 5).rot('x', 12), rots('z', np.arange(12) * 30 + 90), np.c_[np.cos(np.arange(12) * np.pi / 6) * r, np.sin(np.arange(12) * np.pi / 6) * r, np.full(12, h - .55)]).tint(bt)) if not st.lod else None
    return join(o)
def grille(st, L, h, m='paint', tint=(.80, .80, .78), sp=.24):
    """painted iron lattice: crossed rods in a net of upright diamonds, a knot on every crossing, frame bars. Along x, foot at z=0"""
    if st.lod == 2: return Part()
    n = max(2, round(L / sp / (1 + st.lod))); a = L / n; hh = a * 1.55; o = [box(L, .035, .035, 0, m).mv(0, 0, z) for z in (.02, h - .02)] + [box(.04, .04, h, 0, m, True).mv(q * (L - .04), 0, 0) for q in (-.5, -.1667, .1667, .5)]; mr = h / hh
    for s in (-1, 1):
        for i in range(-int(mr) - 1, n + int(mr) + 2):
            x0 = -L / 2 + i * a; t0, t1 = 0., h; f = s * a / hh; e = [(x, (x - x0) / f) for x in (-L / 2, L / 2)]; lo, hi = sorted([e[0][1], e[1][1]]); t0, t1 = max(t0, lo), min(t1, hi)
            if t1 - t0 > .05: o.append(beam((x0 + f * t0, s * .006, t0), (x0 + f * t1, s * .006, t1), .012, .012, 0, m))
    if not st.lod: d = box(.044, .022, .044, 0, m).rot('y', 45).sc(1, 1, 1.5); G = np.array([(-L / 2 + (i + .5 * (j % 2)) * a, 0, j * hh / 2) for j in range(1, int(h / hh * 2) + 1) for i in range(n + 1) if -L / 2 + .03 < -L / 2 + (i + .5 * (j % 2)) * a < L / 2 - .03 and j * hh / 2 < h - .05]); o.append(arr(d, None, G)) if len(G) else None
    return join(o).tint(tint)
def railbal(st, L, h=.92, seed=0, rail=(.30, .20, .16)):
    """balustrade of white turned balusters between dark timber rails, along x"""
    n = max(1, round(L / .20)); x = (np.arange(n) + .5) / n * L - L / 2; o = [box(L, .20, .09, .012, 'teakdark', True).tint(rail), box(L, .24, .11, .02, 'teakdark', True).tint(rail).mv(0, 0, h - .11)]; o.append(arr(lathe([q for i, q in enumerate(balpro(h - .2, .062)) if i not in (1, 3, 6, 9, 12, 14)], st.n(6, 4), 'limeclean', cap=False), None, np.c_[x, 0 * x, 0 * x + .09]) if st.lod < 2 else box(L, .08, h - .2, 0, 'limeclean', True).mv(0, 0, .09)); return join(o)
SDMIX = [(.18, (.74, .74, .78)), (.16, (1.16, 1.20, 1.18)), (.12, (1.08, .92, .90))]
@asset('WatSuanDok_Viharn', 'Suan Dok', 'วิหารหลวง วัดสวนดอก')
def sdviharn(st):
    """Read from photographs (Commons: 001 Main Viharn from the Front, 002 Thewadas on the Gables, 004 Side View, Wat Suan Dok 2026 (325013), วิหารวัดสวนดอก (night), 006 Inside the Viharn, Wat Suan Dok 3):
    1 one huge hall, 47 m long, without cross steps in the ridge; on each side THREE roofs above one another, all nearly the same length, separated by black slots. Ridge 17 m, eaves only 5 m high and 23.8 m apart.
    2 new tiles in fine even courses, pinkish brown #8d6b5c; thin dark verges with a row of small flames, ridge crest of small metal leaves, slim horn at each end.
    3 open on all sides: no walls. Round pillars with gold flowers on dark blue, golden lotus feet; between them white boards with hanging cusps, white iron lattice, white turned balusters under a dark rail.
    4 gable 20 m wide, fully covered with carved vines over broken mirror glass (white, sky blue, yellow, sea green), divided by rosette frames: triangle, long panel, two square panels, two outer triangles, frieze.
    5 the middle opening is a deep arch with one large and two small pendants, 6.4 m wide, 8.7 m high; the side bays have a fringe of four cusps.
    6 overhang of the gable lined with red boards and gold lozenges.
    7 white podium 1.6 m; stair of ten pale stone steps 7 m wide between white balustrades.
    8 inside: seven pairs of tall pillars, dark red trusses, painted cross beams, red-brown floor tiles. The altar holds only flowers and parasols here."""
    zf = 1.62; Lh = 23.4; yg = -Lh + 1.35; o = []; S = [K.curve((0, 17.0), (4.35, 12.05), .20, 18), K.curve((3.95, 11.62), (8.15, 8.50), .16, 14), K.curve((7.75, 8.05), (11.9, 5.05), .16, 14)]; tint = st.pick((.70, .78, .92), (.60, .60, .58), 1); W = lambda b, t=(.30, .22, .19): b.tint(np.array(t) * st.tints(1, .10, .02)[0]); GV = 'vineglass'; lod = st.lod; BK = st.pick((.30, .27, .25), (.4, .4, .38), 1); PT = st.pick((.74, .64, .55), (.7, .66, .6), 1); ED = st.pick((1.5, 1.6, 1.45), (1, 1, 1), 1)
    for j, cv in enumerate(S):
        for q, r in ((0, 0), (1, 180)): o.append(ltiles(st, cv, -Lh, Lh, 600 + j * 7 + q, tint, (.23, .17), SDMIX).rot('z', r))
        if j: o += [beam((e * (cv[0, 0] + .05), -Lh + .05, cv[0, 1] + .015), (e * (cv[0, 0] + .05), Lh - .05, cv[0, 1] + .015), .13, .05, .012, 'limeclean').tint((.62, .60, .54)) for e in (1, -1)]
        x, z = cv[-1]
        for e in (1, -1):
            o.append(W(beam((e * (x - .05), -Lh + .02, z - .12), (e * (x - .05), Lh - .02, z - .12), .06, .16, .01, 'teakdark'), (.42, .26, .22)))
            if j < 2: c = S[j + 1][0]; o.append(W(beam((e * (c[0] - .03), -Lh + .1, (z + c[1]) / 2), (e * (c[0] - .03), Lh - .1, (z + c[1]) / 2), .06, z - c[1] + .25, .008, 'teakdark'), (.35, .24, .2)))
    sec = np.array([[-.20, -.20], [.20, -.20], [.16, .06], [.09, .16], [-.09, .16], [-.16, .06]]); Y = np.linspace(-Lh - .04, Lh + .04, st.n(60, 8)); o += [sweep(np.c_[0 * Y, Y, 17.04 + .22 * np.clip((np.abs(Y) - 21) / 2.4, 0, 1) ** 2], sec, 'limeclean').tint((.42, .40, .38)), ridgeleaves(st, -Lh + 1., Lh - 1., 17.18)]
    for face in (0, 180):                                                     # verges, horns, gable
        e = []
        for j, cv in enumerate(S): bw = .34; b = board(st, cv, bw, 'oldwood', (.42, .39, .37), .08, 0, bells=False); e += [b, crest(st, cv, .17, .17, .10, 'oldwood', BK, .07), nagahook(st, 1.05, 'serpentwood', (.42, .40, .38), False, .09).mv(cv[-1, 0] - .08, 0, cv[-1, 1] - bw * .40)]
        e = join(e); e = e + e.sc(-1, 1, 1) + wavehorn(st, 2.1, 'oldwood', (.55, .50, .46), .095).mv(0, 0, 17.4); G = [e.mv(0, -Lh - .06, 0), soffit(st, S, -Lh + .03, yg - .02)]
        P = lambda p, t=(1, 1, 1), y=0.: prism(p, .10, .006, GV).tint(t).mv(0, yg + y, 0) if p is not None else Part(); fr = lambda p, w=.20, cl=True: ribbon(p, w, y=yg - .04, closed=cl, et=ED, lod=lod); PN = lambda p, s=1.: panel(p, 'gablepanel', s).mv(0, yg, 0)
        X = np.linspace(-9.75, 9.75, 80); Z = underz(S, np.abs(X)) - .14; bk = np.r_[np.c_[X, Z][::-1], [[-9.75, 4.75], [-3.3, 4.75], [-3.3, 8.9], [3.3, 8.9], [3.3, 4.75], [9.75, 4.75]]]; G.append(prism(bk, .10, .004, 'teakdark').mv(0, yg + .10, 0))
        top, mid_, fz = field(S, -3.05, 3.05, 12.25, 99, .30, 25), field(S, -3.05, 3.05, 9.35, 11.45, .3, 2), field(S, -3.05, 3.05, 11.62, 12.08, .3, 2); G += [PN(top, 1.40), PN(mid_, 1.0), P(fz)] + [fr(p, w) for p, w in ((top, .20), (mid_, .22), (fz, .12))]
        for s in (-1, 1):
            q = lambda *a, **k: (lambda p: None if p is None else p * [s, 1])(field(S, *a, **k)); A = [q(3.95, 6.85, 5.55, 8.15), q(3.95, 7.3, 8.42), q(7.20, 9.70, 5.55, n=18), q(3.85, 9.75, 4.78, 5.36)]; G += [PN(A[0], 1.05), PN(A[1], .9), PN(A[2], 1.0), P(A[3])] + [fr(p, w) for p, w in zip(A, (.22, .18, .18, .14)) if p is not None]
            G.append(cuspboard(st, 5.95, .95, [(x, .90, .34) for x in (-1.45, 0, 1.45)], 1.0, GV, .12, et=ED).mv(s * 6.8, yg - .02, 4.80)); G += [pilaster(st, .62, 12.0 - zf).mv(s * 3.42, yg - .06, zf), pilaster(st, .50, 4.95 - zf, .5).mv(s * 9.85, yg, zf), pil(st, .24, 4.35 - zf, tint=PT, bt=PT, cap=False).mv(s * 6.75, yg + .25, zf)]
        ar = cuspboard(st, 6.1, 1.25, [(-1.60, 1.12, .36), (0, 1.75, .66), (1.60, 1.12, .36)], 3.3, GV, .16, et=ED, crown=.36, sw=.26); G += [ar.mv(0, yg - .02, 9.10), fr(np.array([(-3.05, 9.18), (3.05, 9.18)]), .22, False), grille(st, 6.2, 1.25).mv(0, yg + .35, zf + 2.45), grille(st, 6.2, .55, sp=.40).mv(0, yg + .35, zf + 3.78), box(6.3, .05, 3.2, .004, 'teakdark', True).tint((.30, .32, .33)).mv(0, yg + .42, zf + 4.38)] + [box(.018, .02, 3.1, 0, 'paint', True).tint((.32, .33, .34)).mv(x, yg + .385, zf + 4.4) for x in np.linspace(-2.6, 2.6, 5)] + [box(6.2, .02, .018, 0, 'paint').tint((.32, .33, .34)).mv(0, yg + .385, zf + z) for z in (5.4, 6.4)]
        for s in (-1, 1): G += [railbal(st, 5.9).mv(s * 6.75, yg, zf), grille(st, 5.9, 1.75, sp=.30).mv(s * 6.75, yg + .15, zf + .92)]
        o.append(join(G).rot('z', face))
    # the open sides: nine pillars each
    n = 9; Yp = np.linspace(yg, -yg, n); lb = Yp[1] - Yp[0]; cb = cuspboard(st, lb - .5, .80, [(-lb * .25, .62, .30), (0, .92, .42), (lb * .25, .62, .30)], .80, 'limeclean', .08, 'limeclean', (1, 1, 1), (1, 1, 1), False, fine=1)
    for s in (-1, 1):
        for i, y in enumerate(Yp):
            if 0 < i < n - 1: o += [pil(st, .34, 4.95 - zf, tint=PT, bt=PT).mv(s * 9.85, y, zf)]
            o.append(K.bracket(st, 1.25, 1.55, 'goldcarve', 'gilt', .25).tint(PT).rot('z', s * 90).mv(s * 10.0, y, 5.02))
            if i < n - 1: c = (y + Yp[i + 1]) / 2; o += [cb.rot('z', s * 90).mv(s * 9.9, c, 5.0), railbal(st, lb - .6).rot('z', 90).mv(s * 9.85, c, zf), grille(st, lb - .7, 1.75, sp=.46).rot('z', 90).mv(s * 9.80, c, zf + .92)]
        o += [W(beam((s * 9.85, yg, 5.12), (s * 9.85, -yg, 5.12), .34, .26, .02, 'paint'), (.86, .85, .80))]
    # inside
    RED = (.20, .032, .028); IN = st.pick((.52, .42, .34), (.6, .56, .5), 1); np_ = 8; Yn = np.linspace(yg + 1.0, -yg - 1.0, np_)
    for y in Yn:
        for s in (-1, 1): o += [pil(st, .36, 11.6 - zf, plinth=.55, tint=IN, bt=IN).mv(s * 3.42, y, zf), pil(st, .30, 7.9 - zf, plinth=.45, tint=IN, bt=IN).mv(s * 6.75, y, zf), beam((s * 3.42, y, 7.7), (s * 6.75, y, 7.7), .22, .34, .02, 'paint').tint(RED), beam((s * 6.75, y, 5.15), (s * 9.85, y, 5.15), .22, .34, .02, 'paint').tint((.86, .85, .80)), beam((s * 3.42, y, 11.4), (s * 7.6, y, 8.3), .16, .22, .01, 'paint').tint(RED), beam((s * 6.75, y, 7.7), (s * 11.2, y, 5.2), .16, .22, .01, 'paint').tint(RED), beam((s * 3.42, y, 11.7), (0, y, 16.5), .16, .22, .01, 'paint').tint(RED)]
        o += [beam((-3.6, y, 11.5), (3.6, y, 11.5), .28, .46, .02, 'goldcarve' if not lod else 'gilt').tint((.50, .42, .34)), beam((-2.0, y, 13.6), (2.0, y, 13.6), .16, .24, .01, 'paint').tint(RED), box(.18, .18, 5.0, .01, 'paint', True).tint(RED).mv(0, y, 11.7)]
    for s in (-1, 1): o += [beam((s * 3.42, yg, 11.75), (s * 3.42, -yg, 11.75), .24, .30, .02, 'paint').tint(RED), beam((s * 6.75, yg, 8.05), (s * 6.75, -yg, 8.05), .24, .30, .02, 'paint').tint(RED), box(.12, 2 * Lh - 5, 1.1, .01, 'goldcarve').tint((.40, .16, .13)).mv(s * 6.75, 0, 7.2)]
    a = [pstack(rectp(2.6 - .45 * i, 1.9 - .33 * i), [(.06, .5 * i), (.06, .5 * i + .08), (0, .5 * i + .14), (0, .5 * i + .38), (.06, .5 * i + .44), (.06, .5 * i + .5)], 'goldcarve' if i % 2 else 'lacquer', b=.02, r=.01) for i in range(3)] + [K.parasol(st, .8, 1.6).mv(x, .4, 1.5) if False else lotusvase(st).mv(x, -.9, .5) if False else Part() for x in (-1, 1)]; o.append(join(a).mv(0, 9.0, zf)); o.append(box(6.6, .10, 6.2, .01, 'goldcarve', True).tint((.30, .28, .34)).mv(0, 11.2, zf))
    if st.k == 'N': o += [cyl(.012, .012, 1.4, 5, 0, 'steel').mv(x, y, 7.6) + lathe([(.001, 0), (.05, .02), (.07, .07), (.05, .13), (.001, .15)], 9, 'glow', cap=False).mv(x, y, 7.5) for x in (-1.6, 1.6) for y in (-8., 0., 7.)]
    o.append(box(19.9, 2 * abs(yg) + .2, .05, .004, 'paver', True).uvm(1.4).tint((.80, .42, .30)).mv(0, 0, zf - .03)); w = 'limeclean'; hy = abs(yg) + .55; b_ = [pstack(rectp(10.45, hy), [(.14, 0), (.14, .16), (.06, .26), (.02, .32), (0, .36), (0, zf - .30), (.05, zf - .24), (.05, zf - .14), (.10, zf - .10), (.10, zf - .02), (.08, zf)], w, b=.02, r=.012, seg=(1.2, 3, None)[lod], cap=(1, 1))]
    for f, sw in ((0, 6.9), (180, 3.6)):
        run = 3.5; s = [K.stairs(st, sw, zf, run, 'greygranite', 10).mv(0, -hy - .08 - run, 0)]
        for q in (-1, 1):
            x = q * (sw / 2 + .16); y0, y1 = -hy - .08 - run, -hy - .08; s += [prism([(0, 0), (run + .1, 0), (run + .1, zf), (run, zf), (0, .16)], .30, .015, w).rot('z', 90).mv(x, y0, 0), pier(1.15, .36).mv(x, y0 - .18, 0), pier(1.05, .34).mv(x, y1 + .1, zf)]; m_ = 13; t = (np.arange(m_) + .5) / m_; s += [arr(lathe([v for i, v in enumerate(balpro(.62, .058)) if i not in (1, 3, 6, 9, 12, 14)], st.n(7, 4), w, cap=False), None, np.c_[np.full(m_, x), y0 + t * run, .16 + t * (zf - .16)]) if lod < 2 else Part(), beam((x, y0 - .02, .16 + .70), (x, y1 + .02, zf + .70), .22, .12, .02, w)]
        b_.append(join(s).rot('z', f))
    o.append(damp(aged(join(b_), st, 51, .5), st, .7)); p = join(o)
    if st.k == 'H': p = aged(p, st, 52, .6, moss=.7) + lathe([(.001, 0), (.012, .015), (.006, .04), (.0005, .06)], 7, 'glow', cap=False).mv(1.6, yg + .6, zf + .1) + cyl(.02, .02, .1, 8, .002, 'limewash').mv(1.6, yg + .6, zf)
    return p
# ------------------------------------------------------------------ the silver hall of Wua Lai
SV, SC, TP = 'silvervine', 'silverscale', 'tinplate'
def swan(st, k=.85, neck=1., wing=True, m=TP):
    """hamsa of silver plate: full round chest with rows of feathers, a fan of long wing feathers with engraved shafts, bent scaled neck, small head with a long wavy plume. Looks to +x, thin in y, the bargeboard arrives from -x"""
    b = lathe([(.002, -.24), (.10, -.22), (.19, -.14), (.235, -.02), (.215, .10), (.13, .19), (.002, .22)], st.n(20, 8), SC, cap=False).uvm(1.35).rot('y', 72).sc(1.2, .70, 1.); h = .70 * neck; o = [b.mv(.08, 0, .02), K.horn(np.array([(.14, 0, .04), (.31, 0, .10), (.385, 0, .25), (.335, 0, .40), (.27, 0, .53), (.32, 0, .66), (.39, 0, .72)]) * [1, 1, neck], np.array([.155, .135, .095, .070, .056, .050, .036]), SC, .80, st.n(12, 7), up=(0, 1, 0)).uvm(1.35)]
    o += [K.horn(np.array([(.345, 0, h - .015), (.42, 0, h + .02), (.50, 0, h - .015), (.525, 0, h - .08)]), np.array([.045, .042, .024, .004]), m, .7, 8, up=(0, 1, 0)), K.horn(np.array([(.36, 0, h), (.31, 0, h + .16), (.38, 0, h + .32), (.34, 0, h + .48), (.37, 0, h + .68)]), np.array([.040, .036, .026, .016, .003]), m, .6, 7, up=(0, 1, 0))]
    if st.lod < 2:
        o += [K.leaf(.19, .10, .03, m, .5, .8, 6).rot('y', -a).mv(.33 - i * .03, 0, h - .04 - i * .11) for i, a in enumerate((25, 40, 55))]
        if wing:
            o += [K.leaf(L, .135, .024, m, -.20, .7, 7).rot('y', -a).mv(-.02 - i * .012, s * (.12 + .008 * i), .04 + i * .012) for s in (-1, 1) for i, (L, a) in enumerate(((.42, 5), (.54, 20), (.62, 35), (.60, 50), (.50, 66), (.36, 82)))]
            if st.lod == 0: fe = K.leaf(.16, .085, .020, m, 0, .6, 6).rot('x', 180); o += [fe.rot('x', -12).rot('z', 90 + s * e).mv(.08 + (.24 - .02 * i) * math.cos(math.radians(e)) + .02 * i, s * (.02 + .165 * math.sin(math.radians(e))), .18 - .085 * i) for i in range(4) for s in (-1, 1) for e in ((12, 48) if i % 2 else (30, 66))] + [K.leaf(.24, .09, .022, m, -.15, .7, 6).rot('y', -a).mv(-.01, s * .155, .06) for s in (-1, 1) for a in (15, 38, 61)]
        o += [K.leaf(.22, .12, .03, m, .6, .9, 6).rot('y', a).mv(x, 0, -.13) for x, a in ((-.05, 200), (.08, 172), (.19, 145))]
    return join(o).sc(k)
def snakebarge(st, cv, i=0, j=0, k=.85):
    """bargeboard as a scaled serpent that runs down the edge in waves; flames above, curls below, a swan at the end"""
    L = along(cv, np.array([0.]))[2]; n = max(6, int(L / (.085 * (1, 2, 5)[st.lod]))); s = np.linspace(0, L - .06, n); Q, T, _ = along(cv, s); N = np.stack([-T[:, 1], T[:, 0]], 1); w = .062 * np.sin(s * 2 * np.pi / .82 + .6) * np.clip(s / .4, 0, 1) - .07; P = np.c_[Q[:, 0] + N[:, 0] * w, np.zeros(n), Q[:, 1] + N[:, 1] * w]; o = [tube(P, .135, st.n(14, 6), SC).uvm(1.05).sc(1, .80, 1)]
    if st.lod < 2:
        m = int((L - .35) / .165); s2 = (np.arange(m) + .6) * .165; Q2, T2, _ = along(cv, s2); w2 = np.interp(s2, s, w); N2 = np.stack([-T2[:, 1], T2[:, 0]], 1); an = np.degrees(np.arctan2(T2[:, 1], T2[:, 0])); g = np.random.default_rng(i * 5 + j); kp = g.random(m) > st.pick(0, .25, 0); up = K.leaf(.21, .15, .030, TP, -.75, .95, 7); lo = K.leaf(.19, .13, .030, SV, .9, 1., 6).rot('x', 180).rot('z', 180)
        o += [arr(up, rots('y', -an)[kp], np.c_[Q2[:, 0] + N2[:, 0] * (w2 + .10), 0 * s2, Q2[:, 1] + N2[:, 1] * (w2 + .10)][kp]), arr(lo, rots('y', -an * .7)[kp], np.c_[Q2[:, 0] + N2[:, 0] * (w2 - .10), 0 * s2, Q2[:, 1] + N2[:, 1] * (w2 - .10)][kp])]
    o.append(swan(st, k * (1.08 if j else 1.)).rot('y', -8).mv(cv[-1, 0] - .10, 0, cv[-1, 1] - .04)); return join(o)
def ridgeswan(st, i=0): return swan(st, 1.15, 1.75).rot('z', -90).mv(0, .10, .04)
def meru(st, w=3.0):
    """crest in the middle of the ridge: an embossed cloth of silver hanging over both slopes, on it a row of seven slim towers with gilded tips, the tallest in the middle"""
    o = []; n = 7
    for i in range(n):
        u = i - (n - 1) / 2; y = u * w / n * .92; h = .95 - .135 * abs(u); r = .105 if u else .14; f = 1.55 if u == 0 else 1.; o += [pstack(rectp(r * .72, r * .72), [(.03, 0), (.03, .05), (0, .08), (0, h), (.035, h + .04), (.035, h + .08), (0, h + .11), (0, h + .17), (.03, h + .20), (.03, h + .23), (-.03, h + .25)], SV if i % 2 else TP, b=.008, r=.004).mv(0, y, 0), lathe([(r * .62, h + .24), (r * .85, h + .28), (r * .85, h + .31), (r * .5, h + .36), (r * .58, h + .44), (r * .30, h + .52), (r * .42, h + .55), (r * .26, h + .62), (r * .32, h + .65), (r * .16, h + .72 * f), (r * .20, h + .75 * f), (.003, h + 1.02 * f)], st.n(14, 7), TP, cap=False).mv(0, y, 0)]
        if u == 0: o.append(K.chattra(st, .15, 5).mat(TP).mv(0, y, h + .95))
    return join(o)
def silverpanel(st, w, h, med=None, m=SV, fr=TP, d=.05):
    """embossed plate in a plain raised frame, front y=0, centre at 0; med: diameter of a round medallion in the middle"""
    o = [box(w, .03, h, .004, m).uvm(1).mv(0, .01, 0)] + [box(w, d, .055, .010, fr).mv(0, -.01, s * (h / 2 - .027)) for s in (-1, 1)] + [box(.055, d, h, .010, fr).mv(s * (w / 2 - .027), -.01, 0) for s in (-1, 1)]
    if med and st.lod < 2: o += [lathe([(med / 2, 0), (med * .5, .030), (med * .47, .046), (med * .43, .046), (med * .40, .026), (med * .37, .026), (med * .30, .044), (.002, .052)], st.n(24, 12), fr, cap=False).rot('x', 90).mv(0, -.008, 0), emb(med * .60, med * .60, 'flower', 0, fr, .020, 0 if st.lod == 0 else 1).mv(0, -.046, 0)]
    return join(o)
@asset('WatSriSuphan_SilverUbosot', 'Wua Lai', 'อุโบสถเงิน วัดศรีสุพรรณ')
def silverubosot(st):
    """Read from photographs (Commons: Wat Si Suphan, Chiang Mai; Silver Temple in Chiang Mai; Wat Sri Suphan.jpg; silver temple entrance from the side / from the right; Wat Sri Suphan (21725)):
    1 small steep hall, 9.6 m over the eaves, 16.5 m long, ridge 9.9 m; three roof sections to the front, two behind, each with a hollow upper roof and a skirt; slots between them closed with hanging silver lace.
    2 everything is aluminium and silver plate: roof of small pointed tiles, matt light grey; walls embossed all over, black patina in the hollows (#3c3f44 to #c8ccce). No gold but the tips on the ridge.
    3 bargeboards are scaled serpents running down in waves, flames on the back, curls below; every lower end is a swan with raised wings and a wavy plume. On each ridge end a bigger swan with a long neck.
    4 middle of the main ridge: embossed silver cloth hanging over the slopes and a row of seven slim towers with gilded tips.
    5 base: wave scales, a band of small arches, then a smooth swelling moulding with embossed corner pieces, 1.55 m in all; it steps in and out with the bays.
    6 porch open: square embossed pillars, cusped and pierced hanging arch over the door, low parapets with scenes. Behind it walls of plates with medallions and windows with turned silver bars. Large carved brackets.
    7 stair with blue mats between two scaled serpents that rise at the foot, on round lotus pedestals, into fans of heads. (The praying figures in front of them are left out.)"""
    o = []; bh = 1.55; T1 = (1, 1, 1); g = np.random.default_rng(8)
    mk = lambda k, y0, y1, **q: dict(y0=y0, y1=y1, S=slope2(8.55 + .68 * k, 2.05 + .24 * k, 5.80 + .42 * k, 3.95 + .33 * k, 4.10 + .30 * k, .42, .34, (.42, .36)), **q); secs = [mk(0, -8.3, -5.2, f=1, g=1.0), mk(1, -5.7, -2.3, f=1, g=.3), mk(2, -2.8, 4.4, f=1, b=1, g=.3), mk(1, 4.0, 6.4, b=1, g=.3), mk(0, 6.0, 8.0, b=1, g=.55)]
    def gb(st_, s, i, face):
        S_ = s['S']; hw = halfw(S_)
        if i: z = np.linspace(S_[1][-1, 1] + .15, S_[0][0, 1] - .2, 24); x = np.maximum(hw(z) - .12, .02); return slab(x, z, .06, .005, SV)
        z = np.linspace(5.35, S_[0][0, 1] - .2, 24); x = np.maximum(hw(z) - .12, .02); q = [slab(x, z, .06, .005, TP).tint((.80, .81, .83))]; q += [box(2 * float(hw(zz)) - .4, .10, .16, .012, m).mv(0, -.04, zz) for zz, m in ((5.45, SV), (5.72, TP), (6.35, SV))] + [emb(.62, .74, 'flower', 0, SV, .05, 0).mv(0, -.06, 6.95)]; return join(q)
    o.append(roofs(st, secs, (1, 1, 1), None, None, .2, tiler=lambda s, cv, y0, y1, sd: fishtiles(s, cv, y0, y1, sd, (1.03, 1.03, 1.035)), wood=SV, wt=(.62, .63, .65), ridge=(TP, (.98, .98, 1.0), .24, .12), horn=ridgeswan, gable=gb, seed=700, ov=.10, tile=TP, bargef=snakebarge))
    # hanging lace below every eave, small swans on the ridges, brackets
    lf = flatleaf(.15, .115, SV); fl = K.leaf(.30, .20, .05, TP, .5, .8, 7).rot('z', 90) + K.leaf(.17, .12, .05, TP, -.7, .8, 6).rot('z', 90).mv(0, .06, 0)
    for s in secs:
        y0, y1 = s['y0'], s['y1']
        if st.lod < 2:
            for cv, dz in ((s['S'][0], -.15), (s['S'][1], -.15)): n = max(2, int((y1 - y0) / (.115 * (1 + st.lod)))); y = np.linspace(y0 + .06, y1 - .06, n); x, z = cv[-1]; q = lf.rot('z', 90); o += [arr(q, None, np.c_[np.full(n, e * (x - .02)), y, np.full(n, z + dz)]) for e in (1, -1)]; o += [box(.035, y1 - y0 - .06, .13, .006, SV).mv(e * (x - .025), (y0 + y1) / 2, z + dz + .02) for e in (1, -1)]
            h = s['S'][0][0, 1] + .13; y = np.arange(y0 + 1.25, y1 - .5, .62); y = y[np.abs(y - .8) > 1.75] if s.get('f') and s.get('b') else y; o.append(arr(fl, None, np.c_[0 * y, y, 0 * y + h]))
    yc = .8; H_ = secs[2]['S'][0]; o.append(meru(st).mv(0, yc, H_[0, 1] + .10)); u = np.linspace(-1, 1, 25); dn = 1.05 * (1 - np.abs(u) ** 1.7) + .06; Lc = np.linspace(0, 1, 7); P = np.stack([np.stack([np.r_[along(H_, Lc * d)[0][:, 0]], np.full(7, yc + v * 1.75), along(H_, Lc * d)[0][:, 1] + .075 + .04 * abs(v)], 1) for v, d in zip(u, dn)]); c_ = grid(P, SV); c_ = c_ if normals(c_)[:, 2].sum() > 0 else c_.flip(); ed = sweep(P[:, -1], rect(.07, .06, .015), TP, up=(0, 0, 1)); o += [c_, c_.sc(-1, 1, 1), ed, ed.sc(-1, 1, 1), sweep(np.array([(0, yc - 1.8, H_[0, 1] + .16), (0, yc + 1.8, H_[0, 1] + .16)]), rect(.34, .08, .02), TP)]
    # base and walls, bay by bay
    hb = [3.02, 3.34, 3.66]; bs = [(-7.35, -5.25, 0), (-5.25, -2.35, 1), (-2.35, 4.15, 2), (4.15, 6.15, 1), (6.15, 7.35, 0)]; sg = (.6, 2, None)[st.lod]
    for y0, y1, k in bs:
        h = hb[k]; cy = (y0 + y1) / 2; hy = (y1 - y0) / 2; o += [pstack(rectp(h, hy + .02), [(.34, 0), (.34, .52)], SC, b=.012, seg=None, cap=(1, 1)), pstack(rectp(h, hy + .02), [(.26, .50), (.28, .52), (.28, .56), (.24, .58), (.24, .88), (.28, .90), (.28, .95)], SV, b=.012, cap=(0, 1)), pstack(rectp(h, hy + .02), [(.27, .94), (.25, 1.02), (.17, 1.16), (.07, 1.28), (.04, 1.36), (.09, 1.39), (.09, 1.46), (.04, 1.50), (.04, bh)], TP, b=.02, r=.012, seg=sg)]; o[-3], o[-2], o[-1] = (q.mv(0, cy, 0) for q in o[-3:]); top = min(4.10 + .30 * k + .45, float(halfz(secs[(0, 1, 2)[k]]['S'], np.array([h + .16]))[0]) - .06)
        for s in (-1, 1):
            x = s * (h - .12); n = max(1, round((y1 - y0) / 2.0)); Y = np.linspace(y0 + .14, y1 - .14, n + 1)
            for y in Y: o += [pstack(redent(.15, (.028,)), [(.04, bh), (.04, bh + .12), (0, bh + .16), (0, top - .3), (.05, top - .22), (.05, top - .1)], SV, r=.004, b=.006).mv(x, y, 0), K.bracket(st, 1.35, .62, SV, TP, .22).sc(1.6, 1, 1).rot('z', s * 90).mv(x + s * .13, y, top - .25)]
            if st.lod < 2:
                ce = K.leaf(.40, .52, .05, SV, 0, 1., 8).rot('x', 180 - 34)
                for y in (y0 + .18, y1 - .18): o.append(ce.rot('z', s * 90).mv(s * (h + .10), y, 1.37))
                for y in np.arange(y0 + 1.0, y1 - .6, 1.0): o.append(ce.sc(1.4, 1, .62).rot('z', s * 90).mv(s * (h + .10), y, 1.37))
            for a, b in zip(Y[:-1], Y[1:]):
                L = b - a - .30; c = (a + b) / 2; R = lambda p, z, yy=c, dx=0.: p.rot('z', s * 90).mv(x + s * (.05 + dx), yy, z)
                if k == 0 and y0 < 0: o += [R(silverpanel(st, L, .62), bh + .36), R(box(L + .1, .20, .10, .015, TP), bh + .74), R(silverpanel(st, L, .20), top - .55), R(box(L, .06, .5, .006, TP), top - .2)]; continue
                o += [R(box(L, .10, top - bh, .006, TP, True).tint((.86, .87, .88)), bh, dx=-.12), R(box(L, .12, .09, .012, TP), bh + .72), R(box(L, .12, .09, .012, TP), top - .72)]
                if k == 1 and y0 > 0 or k == 0: o += [R(silverpanel(st, L - .06, (top - bh) / 2 - .15, .62), bh + q * (top - bh)) for q in (.26, .74)]; continue
                ww = .78; o.append(R(barwindow(st, ww, 1.42, TP, (1, 1, 1)), bh + 1.52, dx=.02)); sw = (L - ww - .2) / 2
                for e in (-1, 1): o += [R(silverpanel(st, sw, .47, .39, TP), bh + z, c + e * (ww / 2 + .1 + sw / 2)) for z in (1.02, 1.50, 1.98)] + [R(silverpanel(st, sw, .56, .47), bh + .36, c + e * (ww / 2 + .1 + sw / 2))]
                o += [R(silverpanel(st, ww + .1, .56, .47), bh + .36), R(silverpanel(st, L, .34), top - .48)]
    z = np.linspace(bh, 6.6, 18); x = np.minimum(halfw(secs[-1]['S'])(z) - .25, 2.9); o += [slab(x, z, .14, .01, TP).tint((.86, .87, .88)).mv(0, 7.25, 0)] + [silverpanel(st, 1.0, 1.0, .72).rot('z', 180).mv(xx, 7.33, zz) for xx in (-1.8, -.6, .6, 1.8) for zz in (2.3, 3.4)] + [silverpanel(st, 1.9, .9, .8).rot('z', 180).mv(0, 7.33, 4.6)]
    # front: portal, side openings
    yf = -7.22; o += [pstack(redent(.20, (.035,)), [(.05, bh), (.05, bh + .14), (0, bh + .2), (0, 5.0), (.06, 5.08), (.06, 5.22)], SV, r=.004, b=.006).mv(s * 1.18, yf, 0) for s in (-1, 1)] + [pstack(redent(.18, (.03,)), [(.05, bh), (.05, bh + .14), (0, bh + .2), (0, 4.35)], SV, r=.004, b=.006).mv(s * 2.86, yf, 0) for s in (-1, 1)]
    o += [cuspboard(st, 1.98, .70, [(-.46, .66, .16), (.46, .66, .16)], 1.15, SV, .10, TP, sw=.10, er=.018).mv(0, yf, 4.98), box(2.8, .22, .24, .02, SV).mv(0, yf, 5.12), box(2.9, .28, .07, .012, TP).mv(0, yf, 5.28)]
    for s in (-1, 1):
        c = s * 2.02; o += [cuspboard(st, 1.34, .42, [(0, .46, .17)], .62, SV, .08, TP, sw=.08, er=.016).mv(c, yf, 3.98), silverpanel(st, 1.34, .62).mv(c, yf - .04, bh + .38), box(1.4, .22, .09, .015, TP).mv(c, yf, bh + .76), silverpanel(st, 1.36, .30).mv(c, yf - .04, 4.20)]; X = np.linspace(1.3, 2.85, 8); Zt = halfz(secs[0]['S'], X) - .2; o.append(curt(X * s, 4.34, Zt, .06, SV).mv(0, yf, 0))
        o.append(K.leaf(1.25, .42, .10, SV, .25, .7, 9).rot('z', 0).sc(-s, 1, 1).mv(s * .80, yf - .12, bh + .95) if st.lod < 2 else Part())
    q = soffit(st, secs[0]['S'], -8.28, yf - .02, SV, TP, .62, .10, (.9, .9, .92)); o.append(q)
    o += [box(5.7, 14.3, .05, .004, 'paver', True).tint((.80, .84, .90)).mv(0, 0, bh - .02), (lambda z: slab(np.minimum(halfw(secs[2]['S'])(z) - .22, 2.9), z, .10, 0, SV))(np.linspace(bh, secs[2]['S'][0][0, 1] - .3, 30)).tint((.42, .42, .44)).mv(0, 3.4, 0), box(3.2, 10.6, .06, .004, TP).tint((.62, .62, .64)).mv(0, -1.88, 5.33)] + [curt(np.linspace(-1.66, 1.66, 27), 5.30, np.maximum(halfz(secs[0]['S'], np.abs(np.linspace(-1.66, 1.66, 27))) - .16, 5.31), .05, SV).mv(0, yf + .12, 0)] + [lathe([(.26, bh), (.26, bh + .2), (.20, bh + .3), (.19, 6.0), (.27, 6.2)], st.n(18, 8), SV, cap=False).mv(s * 1.55, y, 0) for s in (-1, 1) for y in (-5.2, -2.3, .7)] + [pstack(rectp(1.5 - .3 * i, .9 - .18 * i), [(.05, .42 * i), (.05, .42 * i + .07), (0, .42 * i + .12), (0, .42 * i + .33), (.05, .42 * i + .42)], SV, b=.012, r=.006).mv(0, 2.3, bh) for i in range(3)]
    # stair and serpents
    run = 2.35; ys = -7.62; w = 2.05; o.append(K.stairs(st, w, bh, run, TP, 8).mv(0, ys - run, 0)); nst = 8; o += [box(w - .22, run / nst + .015, .02, .004, 'paint').tint((.05, .20, .42)).mv(0, ys - run + run / nst * (i + .5), bh / nst * (i + 1) + .008) for i in range(nst)] + [box(w - .22, .015, bh / nst - .02, .003, 'paint').tint((.06, .24, .48)).mv(0, ys - run + run / nst * i - .006, bh / nst * (i + .5)) for i in range(nst)]
    for s in (-1, 1):
        x = s * (w / 2 + .20); o += [prism([(-.35, 0), (run + .3, 0), (run + .3, bh + .50), (run - .4, bh + .62), (run - 1.1, bh + .25), (.5, .55), (-.35, .35)], .26, .02, SV).rot('z', 90).mv(x, ys - run, 0)]; pth = [(x, ys + .42, bh + .92), (x, ys + .05, bh + 1.02), (x, ys - .55, bh + .86), (x, ys - 1.15, bh + .28), (x, ys - 1.75, .78), (x, ys - run - .15, .62), (x, ys - run - .55, .72)]; o.append(platedbody(st, pth, (.16, .18, .19, .19, .19, .18, .17), TP, .092, -1, .17, seed=int(5 + s)) if st.k != 'S' else scalebody(st, pth, (.17, .19, .20, .20, .20, .19, .18), SC, .115, 1., 26, step=.040, amp=.22)[0].uvm(.01)); o.append(K.leaf(.75, .34, .10, TP, .35, .8, 8).rot('z', 90).mv(x, ys + .38, bh + .86))
        yn = ys - run - .72; o += [lathe([(.44, 0), (.46, .05), (.46, .11), (.36, .17), (.33, .28), (.38, .36), (.46, .40), (.46, .47), (.43, .50)], st.n(32, 10), TP).mv(x, yn - .02, 0), nagahost(st, 5, TP, 2.15, .84, .050, SV, None, TP, (1, 1, 1), hs=.50, hl=1, mouth=TP).mv(x, yn + .02, .42)]
    p = join(o)
    if st.k != 'S':                                                             # black runs on the plain tin follow the rain, also round the serpents' chests
        from .assets import upright
        ti = p.m == mid('tinplate'); q = upright(p.cp(m=np.where(ti, mid('limeclean'), p.m))); uv = p.uv.copy(); uv[ti] = q.uv[ti]; p = p.cp(uv=uv)
    if st.k != 'S': v = vnoise(p.v * [1, 1, .4], .9, 61, 3); lo = np.clip(1.2 - p.v[:, 2] / 3.2, 0, 1); p = p.tint((1 + v * .03 - .04 * lo)[:, None] * np.ones(3))
    if st.k == 'H': p = aged(p, st, 62, .7, moss=.8) + lathe([(.001, 0), (.012, .015), (.006, .04), (.0005, .06)], 7, 'glow', cap=False).mv(.7, yf - .3, bh + .1) + cyl(.02, .02, .1, 8, .002, 'limewash').mv(.7, yf - .3, bh)
    return p
# ------------------------------------------------------------------ the square chedi of Wiang Kum Kam
def soot(p, ledges, seed=0):
    """how wet each vertex is, 0 to 1: on tops, below a ledge (ledges: their heights), in inner corners and hollows. Where lime is wet the black crust grows"""
    i = p.f; a = np.concatenate([i[:, [0, 1]], i[:, [1, 2]], i[:, [2, 0]], i[i[:, 3] >= 0][:, [2, 3]], i[i[:, 3] >= 0][:, [3, 0]]]); a = np.concatenate([a, a[:, ::-1]]); n = normals(p); e = p.v[a[:, 1]] - p.v[a[:, 0]]; h = np.einsum('ij,ij->i', e, n[a[:, 0]]) / np.maximum(np.linalg.norm(e, axis=1), 1e-6); w = np.bincount(a[:, 0], minlength=len(p.v)); hol = np.clip(np.bincount(a[:, 0], h, len(p.v)) / np.maximum(w, 1) * 2.4 - .22, 0, 1)
    v = p.v; u = np.clip((n[:, 2] - .25) * 1.6, 0, 1); q1, q3 = vnoise(v * [1.6, 1.6, 1.], 1., seed, 3), vnoise(v * [5., 5., .4], 1., seed + 2, 2); T = np.sort(np.array(ledges, float)); j = np.minimum(np.searchsorted(T, v[:, 2] + .004), len(T) - 1); dz = T[j] - v[:, 2]; led = np.where(dz >= 0, np.clip(1.15 - dz / np.clip(.30 + q3 * .60 + q1 * .2, .08, .80), 0, 1), 0) * (np.abs(n[:, 2]) < .5)
    return np.clip(np.maximum.reduce([u, led * np.clip(.72 + q1 * .8, .2, 1), hol * .85]) + np.clip(q1 * .9, -.2, .4), 0, 1)
def curl(L, w, m='limeold'):
    """thick stucco leaf whose tip rolls forward: foot at the origin, grows up, front to -y; L: its height, w: its width"""
    c = np.array([(0, 0), (-.07, .36), (-.22, .72), (-.46, .96), (-.68, .90), (-.72, .72)]) * L; W = np.array([.80, 1.0, .92, .66, .40, .10]) * w / 2; V = np.stack([np.stack([x * W, c[:, 0] - (1 - abs(x)) * w * .16, c[:, 1]], 1) for x in (-1, 0, 1)], 1); a = grid(V, m); a = a if normals(a)[4, 1] < 0 else a.flip(); b = a.cp(v=a.v + [0, w * .13, -.004]).flip(); return a.cp(c=np.repeat(np.array([.62, .82, 1., 1.06, 1.08, 1.]), 3)[:, None] * np.ones(3)) + b.tint((.40, .39, .37))
def oval(w, h, r, lod=0):
    """long oval medallion of a cornice, front to -y, middle at the origin: a raised round frame, a sunk field, in it a flat boss. Returns (frame with field, boss)"""
    def ring(k, n): a = np.linspace(0, 2 * np.pi, n + 1)[:-1]; e = lambda x: np.sign(x) * np.abs(x) ** .72; return np.c_[e(np.cos(a)) * w / 2 * k, e(np.sin(a)) * h / 2 * k]
    n = (20, 10)[lod > 0]; O = ring(1, n); I = O - nz(O) * r * 2.; mid_ = (O + I) / 2; y = lambda P, d: np.c_[P[:, 0], np.full(n, -d), P[:, 1]]; R = [y(O + nz(O) * r * .15, -.01), y(O - nz(O) * r * .2, r * 1.5), y(mid_, r * 2.), y(I + nz(O) * r * .2, r * 1.5), y(I, r * .25)]; R = R if not lod else R[::2]; g = grid(np.stack([np.r_[a, a[:1]] for a in R]), 'limeold'); g = g if normals(g)[len(g.v) // 2, 1] < 0 else g.flip(); fl = prism(I[::1 if area(I) > 0 else -1], .012, 0, 'limeold').mv(0, -.001, 0).tint((.62, .61, .58)); B = ring(1, n) * [.50, .34]; return g + fl, prism(B[::1 if area(B) > 0 else -1], .030, .008, 'limeold').mv(0, -.012, 0)
def nichecol(st, h, r, m='limeclean'):
    """engaged column of a niche: flared foot on a block, plain shaft, round capital that swells into leaves"""
    q = st.n(11, 6); o = [box(r * 3.0, r * 2.6, h * .055, .012, m, True), lathe([(r * 1.55, h * .05), (r * 1.62, h * .075), (r * 1.25, h * .11), (r * 1.32, h * .135), (r * 1.02, h * .19), (r * .98, h * .24), (r * .97, h * .33), (r * .955, h * .43), (r * .935, h * .54), (r * .92, h * .66), (r * 1.18, h * .675), (r * 1.18, h * .70), (r * .92, h * .715), (r * 1.05, h * .74), (r * 1.55, h * .83), (r * 1.70, h * .90), (r * 1.45, h * .935)], q, m, cap=False), box(r * 3.4, r * 2.9, h * .045, .012, m, True).mv(0, 0, h * .93), box(r * 3.0, r * 2.6, h * .03, .010, m, True).mv(0, 0, h * .972)]
    if not st.lod: o += [curl(h * L_, r * w_, m).rot('z', a).mv(math.sin(math.radians(a)) * r * q_, -math.cos(math.radians(a)) * r * q_, h * z_) for z_, L_, w_, q_, A_ in ((.725, .105, 1.15, 1.02, (-90, -45, 0, 45, 90)), (.815, .120, 1.30, 1.42, (-112, -68, -22, 22, 68, 112))) for a in A_]
    return join(o)
def archcurve(w, z0, z1, n=10):
    """pointed arch of half width w from the springing z0 to the apex z1, right half from the foot up"""
    t = np.linspace(0, 1, n) ** .85; return np.c_[w * (.62 * (1 - t ** 2.3) + .38 * (.5 + .5 * np.cos(np.pi * t ** 1.5))), z0 + (z1 - z0) * t]
def flamecrown(st, w, z0, z1, d, m='limeold', size=.30, y=0., seed=0, n=None):
    """moulded arch with a wreath of curling flame leaves and a leaf on the point; front face looks to -y"""
    A = archcurve(w, z0, z1, st.n(12, 5)); F = np.r_[A[:-1], (A * [-1, 1])[::-1]]; P3 = lambda k, yy: np.c_[F[:, 0] * k + 0, np.full(len(F), yy), z0 + (F[:, 1] - z0) * (1 + (k - 1) * .75)]; o = [sweep(P3(1.12, y), rect(size * .42, d, .02), m, up=(0, -1, 0)), sweep(P3(1.02, y - d * .35), rect(size * .16, d * .6, .012), m, up=(0, -1, 0))]
    if st.lod < 2:
        L = np.r_[0, np.linalg.norm(np.diff(F, axis=0), axis=1).cumsum()]; k = n or max(4, int(L[-1] / 2 / (size * .52))); k = k if not st.lod else max(3, k // 2); g = np.random.default_rng(seed)
        for s in (-1, 1):
            for i in range(k):
                u = (i + .25) / k * L[-1] / 2; x, z = np.interp(u, L, F[:, 0]), np.interp(u, L, F[:, 1]); a = 82 - 62 * (i / k) ** 1.2; h = size * (.95 + .5 * (i / k)) * g.uniform(.9, 1.1); q = K.leaf(h, h * .62, size * .22, m, -s * .95, 1.0, 7).rot('x', g.uniform(-4, 10)).rot('y', s * a); o.append(q.mv(s * x * 1.14, y - d * .15, z0 + (z - z0) * 1.09))
                if not st.lod: o.append(K.leaf(h * .55, h * .42, size * .18, m, s * .9, .9, 6).rot('x', 14).rot('y', s * (a + 26)).mv(s * x * 1.05, y - d * .52, z0 + (z - z0) * 1.03))
        o += [K.leaf(size * 1.9, size * .95, size * .30, m, 0, .9, 8).mv(0, y - d * .1, z1 + size * .20), K.leaf(size * 1.0, size * .7, size * .25, m, 0, .9, 6).rot('x', 10).mv(0, y - d * .5, z1 + size * .02)] + [K.leaf(size * 1.25, size * .6, size * .22, m, -s * .7, .9, 7).rot('y', s * 26).mv(s * size * .28, y - d * .1, z1 + size * .10) for s in (-1, 1)]
    return join(o)
def flame(h, w, d, lean=1., m='limeold', lod=0, back=False):
    """one leaf-flame of a stucco relief: thick, grown out of the wall plane y=0 to -y, S-shaped, the tip rolls forward; foot at z=0"""
    q = np.array([(0, .94, 0, .80), (.20, 1., .015, 1.), (.42, .90, .07, .98), (.64, .64, .12, .92), (.84, .36, .08, 1.02), (1., .05, -.05, 1.22)])[:: 1 + (lod > 0)]; X = np.array((-1, -.55, 0, .55, 1.) if not lod else (-1, 0, 1.)); Y = np.array((0, .74, 1., .74, 0) if not lod else (0, 1., 0)); V = np.stack([np.stack([(q[:, 2] * h * lean + x * q[:, 1] * w / 2), -d * y * q[:, 3], q[:, 0] * h], 1) for x, y in zip(X, Y)], 1); a = grid(V, m); a = a.cp(c=np.repeat(np.interp(q[:, 0], [0, .25, .6, 1.], [.42, .72, 1., 1.08]), len(X))[:, None] * np.ones(3)); a = a if normals(a)[:, 1].sum() < 0 else a.flip()
    if back: b = grid(V[:, [0, -1]], m); a = a + (b if normals(b)[:, 1].sum() > 0 else b.flip())
    return a
def flameborder(st, w, z0, z1, d, m='limeold', size=.30, y=0., seed=0, back=False):
    """border of an arch, one thick stucco relief grown together with the wall: a moulded band, on it a row of upright leaf-flames that touch each other, a smaller row before their feet, the tallest flame on the point; both ends curl up on the capitals as nagas. y: plane of the wall, d: how far the relief stands out"""
    A = archcurve(w, z0, z1, st.n(12, 5)); F = np.r_[A[:-1], (A * [-1, 1])[::-1]]; P3 = lambda k, yy: np.c_[F[:, 0] * k, np.full(len(F), yy), z0 + (F[:, 1] - z0) * (1 + (k - 1) * .75)]; o = [sweep(P3(1.13, y - d * .36), rect(size * .46, d * .72, .02), m, up=(0, -1, 0)), sweep(P3(1.02, y - d * .55), rect(size * .15, d * 1.1, .012), m, up=(0, -1, 0))]
    if st.lod == 2: return join(o + [flame(size * 1.45, size * .8, d, 0, m, 1, back).mv(0, y, z1)])
    g = np.random.default_rng(seed); L = np.r_[0, np.linalg.norm(np.diff(A, axis=0), axis=1).cumsum()]; k = max(4, round(L[-1] / (size * .43))); k = k if not st.lod else max(3, k // 2); ww = L[-1] / k * 1.42; th = np.degrees(np.arctan2(np.gradient(A[:, 1]), -np.gradient(A[:, 0])))   # angle of the outward normal from the vertical
    for s in (-1, 1):
        for i in range(k):
            if g.random() < st.pick(0, .10, 0): continue
            f = (i + .5) / k; u = f * L[-1]; x, z, a = (np.interp(u, L, q) for q in (A[:, 0], A[:, 1], th)); h = size * (.98 + .36 * f ** 1.5) * g.uniform(.93, 1.07); o.append(flame(h, ww, d, s, m, st.lod, back).rot('y', s * a * .74 + g.normal() * 2.5).mv(s * x * 1.13, y, z0 + (z - z0) * 1.09))
            if not st.lod: u = i / k * L[-1]; x, z, a = (np.interp(u, L, q) for q in (A[:, 0], A[:, 1], th)); o.append(flame(h * .44, ww * .62, d * 1.40, -s, m, 1).rot('y', s * a * .80).mv(s * x * 1.09, y, z0 + (z - z0) * 1.06))
        N = np.array([(-.10, .06), (.22, -.04), (.56, .05), (.72, .32), (.54, .56), (.30, .48), (.34, .31)]) * size; r = np.array([.20, .20, .18, .15, .12, .085, .035]) * size; o.append(K.horn(np.c_[s * (w * 1.04 + N[:, 0]), np.full(7, y - d * .62), z0 + .02 + N[:, 1]], r, m, 1.05, 8, up=(0, -1, 0)))
        if not st.lod: o += [flame(size * h_, size * .20, d * .9, -s * .5, m, 1, True).rot('y', s * a_).mv(s * (w * 1.04 + x_ * size), y - d * .25, z0 + z_ * size) for x_, z_, a_, h_ in ((.76, .20, 62, .30), (.80, .42, 38, .34), (.62, .60, 6, .30))]
    return join(o + [flame(size * 1.50, size * .66, d * 1.25, 0, m, st.lod, back).mv(0, y, z1 + size * .02), flame(size * .78, size * .46, d * 1.75, 0, m, 1).mv(0, y, z1 - size * .02)])
def cornerku(st, h, m='limeclean'):
    """little chedi on a ledge: square body with orange plaster panels, stepped cap, ringed cone, gilded tip"""
    w = h * .135; o = [pstack(rectp(w, w), [(w * .30, 0), (w * .30, h * .045), (w * .12, h * .065), (0, h * .09), (0, h * .25), (w * .14, h * .27), (w * .14, h * .295), (w * .34, h * .315), (w * .34, h * .34), (w * .05, h * .365), (w * .05, h * .39), (-w * .2, h * .41)], m, b=.010, r=(.008, .006, 0)[st.lod], rn=1), lathe([(w * .80, h * .40), (w * .86, h * .425), (w * .70, h * .445)] + [q for i in range(6) for q in ((w * (.72 - i * .085), h * (.45 + i * .042)), (w * (.64 - i * .085), h * (.478 + i * .042)))] + [(w * .20, h * .705), (w * .26, h * .73), (w * .14, h * .76)], st.n(14, 6), m, cap=False), lathe([(w * .22, h * .75), (w * .34, h * .775), (w * .16, h * .80), (w * .24, h * .83), (w * .11, h * .85), (w * .16, h * .88), (w * .05, h * .91), (.006, h * 1.0)], st.n(12, 5), 'gilt', cap=False).tint((.86, .78, .66))]
    if st.lod < 2: Q, an, _ = corners(rectp(w * 1.26, w * 1.26)); o += [put(K.leaf(h * .095, h * .062, h * .018, m, .5, 1., 5), Q, an, h * .333), put(K.leaf(h * .062, h * .045, h * .014, m, .5, 1., 5), Q * .62, an, h * .405)] + [K.leaf(h * .070, h * .060, h * .016, m, .3, 1., 5).mv(0, -w * 1.30, h * .333).rot('z', f * 90) for f in range(4)]
    if st.lod < 2: a = w * .74; o += [prism([(-a, h * .235), (-a, h * .19), (-a * .45, h * .16), (0, h * .115), (a * .45, h * .16), (a, h * .19), (a, h * .235)], .012, .003, 'limewash').tint((.95, .74, .50)).mv(0, -w - .004, 0).rot('z', f * 90) for f in range(4)]
    return join(o)
def liamshrine(st, m='limeclean'):
    """image house in the middle of a base side, today empty: flat pilasters with orange triangles, pointed opening, a gable of thick acanthus leaves, a saddle roof that runs back into the steps. Front y=0, foot z=0"""
    w, h, zs, za = .62, 3.05, 1.70, 2.55; A = archcurve(w, zs, za, st.n(10, 5)); hw = 1.30; T = [(hw, 2.55), (.92, 3.00), (.45, 3.42), (0, 3.75)]; rf = np.array(T); o = [prism(np.r_[[(w, 0)], A[:-1], (A * [-1, 1])[::-1], [(-w, 0), (-hw, 0)], (rf * [-1, 1]), rf[::-1][1:], [(hw, 0)]], .42, .02, m).mv(0, .21, 0), box(2 * w + .1, .06, za + .1, 0, m, True).tint((.93, .82, .66)).mv(0, .84, 0), box(2 * w + .02, .5, .30, .02, m, True).mv(0, .62, 0)]
    I = np.r_[[(w, 0)], A[:-1], (A * [-1, 1])[::-1], [(-w, 0)]]; tn = grid(np.stack([np.c_[I[:, 0], np.full(len(I), y), I[:, 1]] for y in (.02, .82)], 1), m); tn = tn if (normals(tn)[:, 0] * tn.v[:, 0]).sum() < 0 else tn.flip(); R = np.r_[rf * [-1, 1], rf[::-1][1:]]; ro = grid(np.stack([np.c_[R[:, 0] * 1.04, np.full(len(R), y), R[:, 1] + .05] for y in (-.04, 2.6)], 1), 'limeold'); ro = ro if normals(ro)[:, 2].sum() > 0 else ro.flip(); o += [tn.tint((.97, .90, .78)), ro.tint((.85, .85, .83))] + [box(.06, 2.4, 2.6, 0, m, True).mv(s * hw * .985, 1.35, 0) for s in (-1, 1)]
    for s in (-1, 1): o += [pstack(rectp(.19, .16), [(.10, 0), (.10, .16), (.02, .24), (.06, .30), (.06, .36), (0, .42), (-.01, 1.44), (.05, 1.48), (.05, 1.55), (.0, 1.60), (.10, 1.72), (.12, 1.80), (.05, 1.86)], m, b=.012, r=.01).mv(s * .92, -.10, 0)] + ([prism([(-.17, 1.42), (0, 1.02), (.17, 1.42)], .02, .004, 'limewash').tint((.95, .74, .50)).mv(s * .92, -.265, 0)] if st.lod < 2 else [])
    o += [flameborder(st, 1.02, 1.86, 3.35, .13, 'limeold', .38, .01, 3, True), box(.52, .40, .30, .02, m, True).mv(0, -.02, 3.42), box(.66, .5, .08, .015, m, True).mv(0, -.02, 3.72)]; return join(o)
@asset('WiangKumKam_ChediLiam', 'Wiang Kum Kam', 'เจดีย์เหลี่ยม (กู่คำ)')
def chediliam(st):
    """Read from photographs (Commons: Wat Chedi Liam 01 to 07 by Diego Delso and its details; niche with leaves, 2019); measured on the first one, camera solved with 30.8 m height:
    1 a steep square pyramid in five storeys, each smaller, no curve in the outline until the bells; seen over the corner it is 17 m wide at the foot and 31 m high.
    2 on every side of every storey three tall pointed niches, now empty, plastered pale orange; each between two columns with flared feet and swelling leaf capitals, over it a wreath of curling flame leaves.
    3 thick cornice slabs with long oval medallions, some with turquoise glass in the middle.
    4 on all corners of all ledges a small chedi: orange panels, ringed cone, gilded tip.
    5 above the fifth storey two square fluted bells, one on the other, the lower one with a row of small pointed blue mirrors at its foot; then an orange throat with corner leaves, a fluted lotus cup, a hollow golden neck and a gilded parasol.
    6 base: five steps and a heavy moulded plinth, 6.5 m in all; in the middle of each side an image house with a gable of acanthus leaves.
    7 low moulded wall round the terrace, piers with pots, grey lions at the corners of the steps.
    8 white lime plaster with black lichen on each ledge and in runs below: from afar half white, half grey-black. The niche backs are clean."""
    m = 'limeclean'; sm = 'limeold'; sg = (.17, .8, None)[st.lod]; o = []; S = lambda pr, mm=m, b=.02, r=(.014, .010, 0)[st.lod], **k: pstack(rectp(1, 1), [(w - 1, z) for w, z in pr], mm, b=b, r=r, rn=1, seg=sg, **k)
    zt = .45; o += [pstack(rectp(7.75, 7.75), [(0, 0), (0, zt - .08), (-.05, zt)], m, b=.02, seg=(.5, None, None)[st.lod], cap=(0, 0)), box(15.5, 15.5, .04, 0, 'paver', True).mv(0, 0, zt - .03)]
    o.append(S((lambda q: fine(q, .125) if st.k == 'N' and not st.lod else q)([(6.15, zt - .05), (6.15, 1.156), (6.113, 1.23), (6.053, 1.248), (6.053, 1.615), (6.015, 1.688), (5.963, 1.707), (5.963, 2.037), (5.925, 2.11), (5.851, 2.129), (5.851, 2.477), (5.813, 2.551), (5.738, 2.569), (5.738, 2.918), (5.701, 2.991), (5.574, 3.009), (5.574, 3.321), (5.536, 3.395), (5.394, 3.431), (5.364, 3.523), (5.304, 3.661), (5.154, 3.835), (5.064, 3.908), (5.064, 4.385), (5.139, 4.44), (5.169, 4.496), (5.169, 4.624), (5.064, 4.679), (4.915, 4.734), (4.87, 4.844), (4.87, 5.413), (4.915, 5.486), (5.005, 5.56), (5.02, 5.615), (5.02, 5.743), (4.96, 5.798), (4.825, 5.835), (4.795, 5.927), (4.75, 6.0), (1.097, 0.955)][:-1]), cap=(0, 1)))
    lv = [(6.0, 9.65, 3.78, 4.14), (9.65, 12.85, 2.90, 3.20), (12.85, 15.9, 2.16, 2.40), (15.9, 18.4, 1.63, 1.83), (18.4, 20.9, 1.20, 1.36)]; g = np.random.default_rng(17); OR = st.pick((.90, .655, .47), (.60, .47, .355), 1)
    for i, (z0, z1, w, c) in enumerate(lv):
        H = z1 - z0; k = w / 3.75; co = (.52, .48, .43, .36, .36)[i]; d = .30 * k ** .7; zw = z1 - co; nw, nx = .58 * k ** .92, 2.34 * k; zs = z0 + H * .60; za = z0 + H * .775; sill = z0 + H * .055
        bk = pstack(rectp(w - d, w - d), [(0, z0 - .02), (0, sill), (0, sill + H * .10), (0, sill + H * .22), (0, zw + .02)], 'limewash', b=0, r=0, seg=sg, cap=(0, 0)); lo_ = np.clip(1 - (bk.v[:, 2] - sill) / (H * .22) + vnoise(bk.v * 1.5, 1., 71 + i, 2) * .4, 0, 1)[:, None]; o += [bk.tint(np.array(OR) * np.ones(3) * (1 - lo_ * .55) + lo_ * .55 * st.pick((1., .86, .72), (.70, .62, .52), 1))]
        gw = c - w; hz = lambda q: zw + co * q; bi = c - .075 * k ** .35           # fillet, cove, drip, fillet, sunk band for the ovals, fillet, drip edge
        o.append(S([(w - .05, zw - .10), (w, zw - .06), (w + .02, zw), (w + gw * .30, hz(.04)), (w + gw * .30, hz(.11)), (w + gw * .40, hz(.13)), (w + gw * .66, hz(.18)), (w + gw * .66, hz(.23)), (c - .012, hz(.26)), (c - .012, hz(.32)), (bi, hz(.34)), (bi, hz(.79)), (c - .012, hz(.81)), (c - .012, hz(.86)), (c + .045, hz(.88)), (c + .045, hz(.965)), (c + .015, z1), ((lv[i + 1][2] if i < 4 else 1.2) - .02, z1 + .01)], m, b=.010, r=(.006, .005, 0)[st.lod], cap=(0, 0)))
        o.append(S([(w + .10 * k ** .5, z0 - .01), (w + .10 * k ** .5, z0 + H * .030), (w + .03, z0 + H * .045), (w + .01, sill)], cap=(0, 1)))
        A = archcurve(nw, zs, za, st.n(9, 4)); xs = (-nx, 0, nx); lo = np.concatenate([np.r_[(A * [-1, 1])[:-1], A[::-1]] + [x, 0] for x in xs]); cw = .20 * k ** .92
        for f in range(4):
            e = w if f % 2 == 0 else w - d + .002; q = [prism(np.r_[[(-e, zs)], lo, [(e, zs), (e, zw + .02), (-e, zw + .02)]], d, .012, m).mv(0, -w + d / 2, 0)]
            for a, b in ((-e, -nx - nw), (-nx + nw, -nw), (nw, nx - nw), (nx + nw, e)):
                if a == -e or b == e: q.append(box(b - a, d, zs - sill + .004, .01, m, True).mv((a + b) / 2, -w + d / 2, sill))
                else: q += [box(cw * 1.5, d, zs - sill + .004, .01, m, True).mv(x, -w + d / 2, sill) for x in (a + cw * .75, b - cw * .75)] + [box(b - a, d * .35, zs - sill + .004, 0, 'limeold', True).tint((.13, .125, .11)).mv((a + b) / 2, -w + d * .82, sill)]
            col = nichecol(st, zs - sill + H * .02, cw * .62, sm)
            for j, x in enumerate(xs):
                if st.k == 'H' and g.random() < .10: q.append(col.mv(x - nw - cw * .95, -w - cw * .25, sill)); continue
                q += [col.mv(x + s * (nw + cw * .95), -w - cw * .25, sill) for s in (-1, 1)] + [flameborder(st, nw * 1.02, zs + H * .01, za + .02, .125 * k ** .5, 'limeold', .30 * k ** .7, -w + .012, i * 40 + f * 3 + j).mv(x, 0, 0)]
            if st.lod < 2:
                no = max(4, round(2 * bi / (.80 * k ** .35))); ov = 2 * bi / no; ow, oh = .60 * k ** .35, co * .385; ov_, eye = oval(ow, oh, .021 * k ** .3, st.lod); lz = K.leaf(oh * .62, oh * .40, .035, 'limeold', 0, .5, 5).mv(0, 0, -oh * .31)
                for j in range(no): x = -bi + (j + .5) * ov; q += [ov_.mv(x, -bi, hz(.565)), (eye.mat('aquatile').tint((.42, .52, .52)) if g.random() < .16 else eye).mv(x, -bi, hz(.565))] + ([lz.mv(x + ov / 2, -bi - .012, hz(.565))] if j < no - 1 else [])
            o.append(join(q).rot('z', f * 90))
        hk = (2.75, 2.45, 2.15, 1.75, 1.55)[i]; pw = (4.75, 4.14, 3.20, 2.40, 1.83)[i] - hk * .19; ku = cornerku(st, hk, sm)
        for sx, sy in ((-1, -1), (1, -1), (1, 1), (-1, 1)):
            if st.k == 'H' and g.random() < .22: continue
            o.append(ku.rot('z', 90 * g.integers(4)).mv(sx * pw, sy * pw, z0))
    # the two bells, the throat, the cup, the golden neck and the parasol
    o += [S([(1.18, 20.90), (1.26, 20.94), (1.27, 21.02), (1.21, 21.06), (1.24, 21.14), (1.245, 21.40), (1.20, 21.72), (1.12, 22.02), (1.00, 22.27), (.96, 22.30), (1.06, 22.33), (1.06, 22.42), (.98, 22.44), (.98, 22.52), (1.02, 22.54), (1.02, 22.63), (.92, 22.65), (.93, 22.73), (.86, 22.76), (.875, 22.86), (.875, 23.10), (.845, 23.40), (.78, 23.68), (.69, 23.88), (.66, 23.91), (.76, 23.94), (.76, 24.02), (.68, 24.04), (.68, 24.12), (.55, 24.14)], m, b=.012), S([(.52, 24.10), (.50, 24.20), (.50, 24.66), (.55, 24.70)], 'limewash', b=.01).tint(OR), S([(.60, 24.64), (.62, 24.68), (.62, 24.76), (.48, 24.78), (.44, 24.84), (.46, 25.0), (.55, 25.22), (.60, 25.33), (.60, 25.38), (.50, 25.40)], b=.01)]
    if st.lod < 2:
        for f in range(4):
            q = []
            for pr, n in (([(1.24, 21.14), (1.245, 21.40), (1.20, 21.72), (1.12, 22.02), (1.00, 22.27)], 4), ([(.875, 22.86), (.875, 23.10), (.845, 23.40), (.78, 23.68), (.69, 23.88)], 3)):
                P = np.array(pr); q += [tube(np.c_[P[:, 0] * u, -P[:, 0] - .004, P[:, 1]], .030, 6, 'limeold').tint((.95, .95, .92)) for u in np.linspace(-1, 1, n + 1)[:-1] + (0 if n else 0)] + [tube(np.c_[P[:, 0] * (u + 1 / n), -P[:, 0] - .002, P[:, 1]], .018, 5, 'limeold').tint((.5, .5, .48)) for u in np.linspace(-1, 1, n + 1)[:-1]]
            q += [K.leaf(.44, .24, .05, 'limeold', 0, .6, 7).mv(x, -1.255, 21.10) for x in np.linspace(-.98, .98, 6)] + [K.leaf(.27, .13, .03, 'mirrorblue', 0, .6, 6).mv(x, -1.295, 21.16) for x in np.linspace(-.98, .98, 6)] + [K.leaf(.24, .11, .05, m, 0, .5, 6).rot('x', 12).mv(x, -.47, 25.08) for x in np.linspace(-.42, .42, 8)] + [tube([(x, -.45, 24.88), (x * 1.1, -.50, 25.08), (x * 1.32, -.60, 25.32)], .016, 5, m) for x in np.linspace(-.42, .42, 8)]
            o.append(join(q).rot('z', f * 90))
        Q, a, _ = corners(rectp(.56, .56)); o += [put(K.leaf(.34, .24, .07, m, 0, 1.1, 7), Q, a, z) for z in (24.10, 24.62)] + [put(K.leaf(.30, .22, .07, 'limeold', 0, 1.1, 7), Q * r / .56, a, z) for r, z in ((1.0, 22.34), (.74, 23.95))]
    GN = st.pick((1, .96, .86), (.5, .42, .34), 1); o += [pstack(rectp(.5, .5), [(-.04, 25.38), (0, 25.46), (-.09, 25.70), (-.17, 26.1), (-.215, 26.6), (-.23, 27.08), (-.20, 27.10), (-.20, 27.18), (-.26, 27.20), (-.265, 27.62), (-.30, 27.72)], 'gilt', b=.05, r=.01, rn=1).tint(GN)] + [box(.10, .012, .16, .004, 'teakdark').mv(0, -.242, 27.42).rot('z', f * 90) for f in range(4)]
    if st.k != 'H': o += [zfit(K.chattra(st, .44, 7), 27.60, 30.35).tint(GN)]
    o += [cyl(.022, .010, 31.35 - 27.5, 7, 0, 'gilt').tint(GN).mv(0, 0, 27.5), lathe([(.001, 31.30), (.035, 31.36), (.001, 31.46)], 8, 'gilt', cap=False)]
    # image houses, lions, wall with piers
    sh = liamshrine(st, sm).mv(0, -6.62, 1.22) + pstack(rectp(1.46, .52), [(.08, zt - .04), (.08, .62), (0, .70), (0, 1.10), (.06, 1.14), (.06, 1.22)], m, b=.015, r=.01, seg=sg).mv(0, -6.29, 0); o += [sh.rot('z', f * 90) for f in range(4)]
    try: from .b_temple1 import singha; ln = singha(st)
    except Exception: ln = None
    if ln is not None and st.lod < 2: lo, hi = ln.v.min(0), ln.v.max(0); s_ = 1.75 / (hi[2] - lo[2]); ln = ln.mat('limeold').cp(c=ln.c * 0 + .62).mv(0, -(lo[1] + hi[1]) / 2, -lo[2]).sc(s_).mv(0, 0, 1.52) + pstack(rectp(.50, .62), [(.08, zt - .04), (.08, zt + .14), (0, zt + .22), (0, zt + .92), (.07, zt + .98), (.07, zt + 1.07)], m, b=.015, r=.01, seg=(.3, None, None)[st.lod]); o += [ln.mv(sx * 6.95, sy * 6.95, 0) if sy < 0 else ln.rot('z', 180).mv(sx * 6.95, sy * 6.95, 0) for sx in (-1, 1) for sy in (-1, 1)]
    ww = 7.52 - .24; pr = [(.24, zt - .02), (.24, zt + .16), (.17, zt + .24), (.14, zt + .30), (.14, zt + .92), (.20, zt + .98), (.26, zt + 1.06), (.26, zt + 1.16), (.16, zt + 1.26), (.05, zt + 1.30)]; gp = 1.45
    for f in range(4):
        q = []
        for s in (-1, 1): L = ww - gp; q.append(pstack(rectp(L / 2, .001), pr, m, b=.02, r=(.012, 0, 0)[st.lod], seg=(.22, 1., None)[st.lod], cap=(0, 1)).mv(s * (gp + L / 2), -ww, 0)); q += [pstack(rectp(.30, .30), [(.06, zt - .02), (.06, zt + .18), (0, zt + .26), (0, zt + 1.22), (.08, zt + 1.30), (.08, zt + 1.40), (.0, zt + 1.46)], m, b=.015, r=.01, seg=(.3, None, None)[st.lod]).mv(s * gp, -ww, 0), lathe([(.13, zt + 1.45), (.14, zt + 1.50), (.10, zt + 1.55), (.19, zt + 1.68), (.22, zt + 1.80), (.19, zt + 1.92), (.12, zt + 2.0), (.16, zt + 2.05), (.15, zt + 2.08), (.10, zt + 2.05)], st.n(16, 7), 'limeold').mv(s * gp, -ww, 0)]
        q += [box(2 * gp - .5, .34, .15, .02, 'stone', True).tint((.8, .79, .76)).mv(0, -7.75 - .30 + .15 - .02, 0), box(2 * gp - .5, .34, .30, .02, 'stone', True).tint((.8, .79, .76)).mv(0, -7.75 + .02, 0)]; o.append(join(q).rot('z', f * 90))
    from .assets import upright                                                 # while the lime still has the names that this function knows: afterwards the runs of all four coats go down
    p = upright(join(o)); i_f = np.where(p.f < 0, p.f[:, [2]], p.f); Q = p.v[i_f]; c = Q.mean(1); nr = nz(np.cross(Q[:, 2] - Q[:, 0], Q[:, 3] - Q[:, 1])); w = np.maximum(abs(c[:, 0]), abs(c[:, 1])); old = np.isin(p.m, [mid('limeclean'), mid('limeold')])   # the rain side: ledges, cornices, bells
    CO = (.52, .48, .43, .36, .36); big_ = p.m == mid('limeclean'); sml = p.m == mid('limeold'); L_ = [1.156, 1.615, 2.037, 2.477, 2.918, 3.321, 3.523, 3.835, 4.385, 4.624, 5.413, 5.743, 6.0] + [x for (z0, z1, w_, c_), co in zip(lv, CO) for x in [z0 + (z1 - z0) * .030, z1 - co - .06] + [z1 - co + co * q for q in (.11, .23, .32, .79, .965)]] + [21.02, 22.27, 22.42, 22.63, 22.73, 23.88, 24.02, 24.12, 24.76, 25.40]
    # the dirt follows the building: every upright face hangs the run-off picture on the lip above it (v = 3.94 m lies on the lip), so runs begin there and nowhere else
    zt_ = Q[:, :, 2].max(1); lip = lambda R: (lambda R: R[np.minimum(np.searchsorted(R, zt_ - .012), len(R) - 1)])(np.sort(np.array(R))); zl = np.where(w > 7.05, lip([zt - .08, zt + .16, zt + .30, zt + .92, zt + 1.16, zt + 1.22, zt + 1.40, zt + 1.46]), lip(L_)); up_ = big_ & (np.abs(nr[:, 2]) < .60); ax = np.abs(nr[:, 0]) > np.abs(nr[:, 1]); sd = np.where(ax, np.sign(nr[:, 0]), 2 * np.sign(nr[:, 1])); P4 = p.v[np.where(p.f < 0, p.f[:, [2]], p.f)]; uv_ = p.uv.copy(); uv_[up_] = np.stack([np.where(ax[:, None], P4[:, :, 1] * np.sign(nr[:, :1]), -P4[:, :, 0] * np.sign(nr[:, 1:2])) + sd[:, None] * 1.37 + zl[:, None] * 2.71, 3.94 + P4[:, :, 2] - zl[:, None]], -1)[up_]
    hv = c[:, 2] > 20.9
    for i, ((z0, z1, w_, c_), co) in enumerate(zip(lv, CO)): hv |= (c[:, 2] > (z1 - co - .10 if i < 1 else z0 + (z1 - z0) * .56)) & (c[:, 2] < z1 + .02)
    pick_ = np.where((nr[:, 2] > .90) | (nr[:, 2] < -.60), mid('lichenblack'), np.where(nr[:, 2] > .45, mid('lichenhalf'), np.where(hv, mid('lichenthin'), mid('lichenlime')))); col_ = np.zeros(len(p.f), bool)
    for (z0, z1, w_, c_), co in zip(lv, CO): col_ |= up_ & (c[:, 2] > z0 + (z1 - z0) * .05) & (c[:, 2] < z1 - co + .01) & (w < w_ + .012)
    pick_ = np.where(col_ | (up_ & (c[:, 2] > 20.9)), mid('limewall'), pick_); ar_ = np.linalg.norm(np.cross(Q[:, 2] - Q[:, 0], Q[:, 3] - Q[:, 1]), axis=1) / 2; roof_ = sml & (nr[:, 2] > .3) & (ar_ > .5) & (c[:, 2] < 5.4) & (w > 4.); p = p.cp(uv=uv_, m=np.where(big_, pick_, p.m))
    # the colonnade is the dirtiest part: columns, capitals, arches and corner spires are half covered by a soft film, darkest in the gaps and on top of capitals and leaves; from the third storey on everything gets darker step by step up to the gold
    wet = soot(p, L_, 91); v = p.v; ro = np.maximum(abs(v[:, 0]), abs(v[:, 1])); up1 = np.clip((normals(p)[:, 2] - .15) * 1.5, 0, 1); n2, n5 = vnoise(v * [1.4, 1.4, .8], 1., 98, 3), vnoise(v * [5., 5., 1.6], 1., 99, 2); bump_ = lambda x, a, b, s: np.clip((x - a) / s, 0, 1) * np.clip((b - x) / s, 0, 1); dark = np.ones(len(v))
    for i, ((z0, z1, w_, c_), co) in enumerate(zip(lv, CO)):
        k = w_ / 3.75; s_ = (v[:, 2] - z0) / (z1 - z0); hk = (2.75, 2.45, 2.15, 1.75, 1.55)[i]; pw = (4.75, 4.14, 3.20, 2.40, 1.83)[i] - hk * .19; t_ = (v[:, 2] - z0) / hk; sp = (np.maximum(abs(abs(v[:, 0]) - pw), abs(abs(v[:, 1]) - pw)) < hk * .135 * 1.5) & (t_ > -.01) & (t_ < 1.02); inn = (s_ > .0) & (v[:, 2] < z1 - co * .85) & (ro > w_ - .02) & ~sp
        gap = np.clip((w_ + .09 * k - ro) / (.16 * k), 0, 1); wet = np.where(inn, .24 + .035 * i + .34 * bump_(s_, -.1, .13, .03) + .30 * bump_(s_, .48, .64, .04) + .24 * np.clip((s_ - .62) / .03, 0, 1) + .30 * gap + .34 * up1 + n2 * .45, wet); wet = np.where(sp, .30 + .035 * i + .26 * bump_(t_, -.1, .11, .03) + .30 * bump_(t_, .25, .43, .03) + .24 * np.clip((t_ - .42) / .04, 0, 1) + .22 * up1 + n2 * .40, wet); dark = np.where((v[:, 2] > z0 - .005) & (v[:, 2] < z1 + .012), st.pick((1., .99, .975, .955, .935), (1., .97, .92, .85, .78), (1., .97, .92, .85, .78))[i], dark)
    dark = np.where(v[:, 2] > 20.915, st.pick(.88, .68, .68), dark); dark = np.where(v[:, 2] > 22.31, st.pick(.84, .62, .62), dark); wet = np.where(v[:, 2] > 20.915, np.maximum(wet, .55 + n2 * .3), wet); wet = wet * .80 - .08 if st.k == 'N' else wet; wet = np.clip(wet * st.pick(1., 1.12, .1) + n5 * .16 + st.pick(0, .06, 0), 0, 1)
    fw = wet[i_f].mean(1); p = p.cp(m=np.where(roof_, mid('limeroof'), np.where(sml, np.where(fw > .42, mid('limegrime'), mid('limefilm')), p.m))); on = np.zeros(len(v), bool); on[p.f[sml & ~roof_][p.f[sml & ~roof_] >= 0]] = True; lm = on.copy(); lm[p.f[big_][p.f[big_] >= 0]] = True
    p = p.tint(np.where(on[:, None], (1 - (np.clip(wet - .30, 0, 1)[:, None] * np.array([.34, .34, .345]) + np.clip(wet - .66, 0, 1)[:, None] * .55 if st.k == 'N' else np.clip(wet - .12, 0, 1)[:, None] * np.array([.50, .51, .53]))) ** 2.2, 1.) * np.where(lm, dark ** 2.2, 1.)[:, None])
    p = aged(p, st, 92, .8, moss=1.) if st.k == 'H' else p
    if st.k == 'H': p = p + lathe([(.001, 0), (.012, .015), (.006, .04), (.0005, .06)], 7, 'glow', cap=False).mv(.2, -6.17, 1.22 + .40) + cyl(.02, .02, .1, 8, .002, 'limewash').mv(.2, -6.17, 1.22 + .30)
    return p
def zfit(p, a, b): z = p.v[:, 2]; return p.mv(0, 0, -z.min()).sc(1, 1, (b - a) / np.ptp(z)).mv(0, 0, a)
# ------------------------------------------------------------------ the twin pagodas on Doi Inthanon, at their true size
def facets(st, n, prof, m, b=.05, r=.03, seg=None, cap=(1, 1)):
    """tower with n flat sides: profile (distance of the faces from the axis, z); one side looks to the front"""
    return pstack(ngonp(n, 1.), [(a - 1, z) for a, z in prof], m, b=b, r=(r, r * .7, 0)[st.lod], rn=1, seg=seg or ((1.1, 2.4, None)[st.lod] if st.k == 'H' else (2.4, None, None)[st.lod]), cap=cap)
def courses(r0, z0, r1, z1, n, lip=.035, bow=0.):
    """sloping wall laid in n courses, each hangs a little over the one below"""
    o = []
    for i in range(n): a, b = i / n, (i + 1) / n; q = lambda t: r0 + (r1 - r0) * t - bow * math.sin(math.pi * t); o += [(q(a) + lip, z0 + (z1 - z0) * a), (q(b) + .0, z0 + (z1 - z0) * b)]
    return o
def around(p, n, ks=None): return join([p.rot('z', k * 360 / n) for k in (range(n) if ks is None else ks)])
def wallrun(st, n, R, prof, m, gap=None, rib=None, seg=2.4, flip=False):
    """one side of a terrace wall with n sides, profile (distance from the axis, z), mitred at the corners; gap: half width of an opening in the middle; front side"""
    pr = np.array(prof, float); k = math.tan(math.pi / n); h = np.r_[0, np.linalg.norm(np.diff(pr, axis=0), axis=1).cumsum()]; o = []; runs = [(-1, 1)] if not gap else [(-1, -gap), (gap, 1)]
    for a, b in runs:
        e = lambda v: pr[:, 0] * k * v if abs(v) == 1 and not (gap and v == gap) else np.full(len(pr), float(v)); xa, xb = e(a), e(b); c = max(1, int((xb - xa).max() / seg)) if not st.lod else 1; t = np.linspace(0, 1, c + 1); X = xa[:, None] + (xb - xa)[:, None] * t; P = np.stack([X, np.broadcast_to(-pr[:, :1], X.shape), np.broadcast_to(pr[:, 1:], X.shape)], -1); g = grid(P, m, np.stack([X, np.broadcast_to(h[:, None], X.shape)], -1)); mdl = normals(g)[:, 1]; o.append(g if mdl[: len(mdl) // 2].sum() < 0 else g.flip())
        if gap:
            x = a if abs(a) != 1 else b; o.append(ngon(np.c_[np.full(len(pr), float(x)), -pr[:, 0], pr[:, 1]], m, x < 0)); o.append(ngon(np.c_[np.full(len(pr), float(x)), -pr[:, 0], pr[:, 1]], m, x > 0))
    return join(o)
def ribs(st, n, prof, m, w=.55, d=.14, tint=(1, 1, 1)):
    """raised ribs on the corners of a terrace wall"""
    pr = np.array(prof, float); a = math.pi / n; P = np.c_[0 * pr[:, 0], -(pr[:, 0] / math.cos(a) + d * .3), pr[:, 1]]; g = sweep(P, rect(w, d * 2, .03), m, up=(1, 0, 0)); g = sweep(P, rect(d * 2, w, .03), m, up=(0, -1, 0)) if np.ptp(g.v[:, 0]) < w * .8 else g; return around(g.tint(tint).rot('z', 180 / n), n)
def flare(R, z0, zt, n=3, out=.75, lip=.42, wall=.45, floor=None):
    """profile of a terrace wall that leans outwards in n courses, each with an upright lip; over the top and down behind the parapet to the floor"""
    H = (zt - z0) / n; p = []
    for i in range(n): o = R - (n - i) * out; p += [(o, z0 + H * i), (o + out, z0 + H * (i + 1) - lip), (o + out, z0 + H * (i + 1) - .0)]
    return p + [(R - wall, zt), (R - wall, floor if floor is not None else z0)]
def frameband(st, P, t, d, m, y=0.):
    """deep frame along a closed outline (x, z), t thick to the outside, d deep, front at y"""
    P = np.asarray(P, float); Q = offs(P[::-1] if area(P) < 0 else P, t); A = P[::-1] if area(P) < 0 else P; R = [(A, y + d), (A, y + .02), (Q * 1.0, y), (Q, y + d)]; g = grid(np.stack([np.c_[q[:, 0], np.full(len(q), yy), q[:, 1]] for q, yy in R]), m, None, wv=True); u = np.r_[0, np.linalg.norm(np.diff(np.r_[Q, Q[:1]], axis=0), axis=1).cumsum()]; v = np.array([0, d, d + t, 2 * d + t]); uv = np.stack(np.broadcast_arrays(u[None], v[:, None]), -1); g = grid(np.stack([np.c_[q[:, 0], np.full(len(q), yy), q[:, 1]] for q, yy in R]), m, uv, wv=True); c = Q.mean(0); f = g.v[g.f[:, :3]]; nn = np.cross(f[:, 1] - f[:, 0], f[:, 2] - f[:, 0]); fr = np.abs(f[..., 1] - y).max(1) < .03; g = g if nn[fr][:, 1].sum() < 0 else g.flip(); return g
def framed(st, P, t, d, m, pm, y=0., inset=.35, tint=(1, 1, 1), s=1.):
    """relief board in a deep mosaic frame, seen from both sides"""
    b = frameband(st, P, t, d, m, y); pn = prism(P, .10, .0, pm, True); return join([b, pn.mv(0, y + inset, 0).tint(tint), pn.rot('z', 180).mv(0, y + d - inset, 0).tint(tint), frameband(st, P, t, d, m, 0).mv(0, -d, 0).rot('z', 180).mv(0, y, 0) if False else Part(), back_(P, t, m, y + d)])
def back_(P, t, m, y):
    A = P[::-1] if area(P) < 0 else P; Q = offs(A, t); g = grid(np.stack([np.c_[q[:, 0], np.full(len(q), y), q[:, 1]] for q in (A, Q)]), m, None, wv=True); g = g.cp(uv=g.v[np.where(g.f < 0, g.f[:, [0]], g.f)][..., [0, 2]]); return g if normals(g)[:, 1].sum() > 0 else g.flip()
def kite(w, h, n=1):
    """lotus-leaf outline of the frames on the queen's terrace: straight gable above, round keel below"""
    r = np.array([(0, 0), (.13, .025), (.26, .095), (.37, .19), (.45, .29), (.49, .37), (.50, .42), (.47, .47), (.24, .735), (0, 1.0)]) * [w, h]; return np.r_[r, (r * [-1, 1])[::-1][1:-1]]
def bracket_(w, h):
    """outline of the frames on the king's terrace: upright sides, two round shoulders, a low gable"""
    r = [(.50, 0), (.50, .50)] + [(.50 - .055 * (1 - math.cos(a)), .50 + .075 * math.sin(a)) for a in np.radians((25, 50, 75, 90))] + [(.425, .580), (.425, .66)] + [(.425 - .075 * (1 - math.cos(a)), .66 + .095 * math.sin(a)) for a in np.radians((25, 50, 75, 90))] + [(.335, .765), (0, .965)]; r = np.array(r) * [w, h]; return np.r_[r, (r * [-1, 1])[::-1][1:]]
def bigpetal(st, w, prof, m, curl=.45, th=.22, pw=4., cv=.36):
    """broad lotus petal on the front side of a tower: prof (distance, z) from foot to tip"""
    nv, nu = st.n(14, 6), st.n(10, 4); pr = np.array(prof, float); t = np.linspace(0, 1, nv); L = np.linspace(0, 1, len(pr)); r, z = np.interp(t, L, pr[:, 0]), np.interp(t, L, pr[:, 1]); hw = w / 2 * np.clip(1 - np.clip((t - cv) / (1 - cv), 0, 1) ** pw, .0, 1) ** .5 * np.interp(t, [0, cv], [.80, 1.]); u = np.linspace(-1, 1, nu + 1); F = np.stack([hw[:, None] * u, -(r[:, None] - curl * (u ** 2) * np.minimum(1, hw[:, None] / (w * .3))), np.broadcast_to(z[:, None], (nv, nu + 1))], -1); g = grid(F, m, np.stack([F[..., 0], F[..., 2]], -1)); g = g if normals(g)[:, 1].sum() < 0 else g.flip(); B = F + [0, th, 0]; k = grid(B, m, np.stack([B[..., 0], B[..., 2]], -1)); k = k if normals(k)[:, 1].sum() > 0 else k.flip(); E_ = np.concatenate([F[:, 0], F[::-1, -1]]); G = np.concatenate([B[:, 0], B[::-1, -1]]); e = grid(np.stack([E_, G]), m); return join([g, k, e, e.flip()])
def ringparasol(st, r, h, n=7, m='steel', solid=False):
    """metal umbrella: open hoops on spokes (or a closed cone of narrow hoops), leaves on every rim, a spear on top"""
    k = st.n(28, 10); o = [cyl(r * .035, r * .012, h, 8, 0, m)]; z = 0.
    for i in range(n):
        q = r * (1 - i / (n + .35)) ** 1.05; hh = h * .80 / n; o.append(lathe([(q * .97, z), (q, z - .02 * r), (q, z + hh * .30), (q * .97, z + hh * .30)], k, m, cap=False)); o.append(lathe([(q * .955, z + hh * .30), (q * .955, z)], k, m, cap=False)); o += [beam((math.cos(a) * q * .97, math.sin(a) * q * .97, z + hh * .25), (0, 0, z + hh * .85), .022 * r, .022 * r, 0, m) for a in np.arange(8 if st.lod == 0 else 4) * 2 * np.pi / (8 if st.lod == 0 else 4)]
        if solid: o += [lathe([(q * .98, z + hh * .28), (r * (1 - (i + 1) / (n + .35)) ** 1.05 * .95, z + hh * 1.0)], k, m, cap=False).tint((.72, .72, .74))]
        if not st.lod: c = max(8, int(14 * (1 - i / n))); a = np.arange(c) * 360 / c; o.append(arr(K.leaf(r * .13, r * .09, .01, m, 0, .6, 5), rots('z', a + 90), np.c_[np.cos(np.radians(a)) * q, np.sin(np.radians(a)) * q, np.full(c, z + hh * .28)]))
        z += hh
    return join(o + [lathe([(.04 * r, z), (.10 * r, z + h * .03), (.03 * r, z + h * .07), (.055 * r, z + h * .10), (.004, h * 1.0)], 10, m, cap=False)])
def stoneflight(st, w, h, run, wall='kingmarble', tint=(1, 1, 1), step='greygranite', st_tint=(1.5, 1.5, 1.46), ball=.30, wh=.95):
    """broad flight with sloping side walls and ball-topped posts; foot at y=0, climbs to +y"""
    n = max(4, round(h / .165)); n = n if not st.lod else n // (2, 4)[st.lod - 1]; o = [K.stairs(st, w, h, run, step, n).tint(st_tint)]; t = .42
    for s in (-1, 1):
        x = s * (w / 2 + t / 2); o += [prism([(-.1, 0), (run + .1, 0), (run + .1, h + wh), (0, wh), (-.1, wh)], t, .03, wall).tint(tint).rot('z', 90).mv(x, 0, 0)]
        for y, z in ((-.05, 0), (run + .05, h)): o += [pstack(rectp(.30, .30), [(.05, z - (.0 if y < 1 else .6)), (.05, z + .12), (0, z + .18), (0, z + wh + .10), (.06, z + wh + .16), (.06, z + wh + .26), (-.08, z + wh + .30)], wall, b=.02, r=.012).tint(tint).mv(x, y, 0), lathe([(.12, 0), (.14, .04)] + [(ball * math.sin(a), .06 + ball - ball * math.cos(a)) for a in np.linspace(.45, math.pi, st.n(10, 5))], st.n(20, 8), wall, cap=False).tint(tint).mv(x, y, z + wh + .28)]
    return join(o)
def porch_(st, w, d, zf, ze, za, m, rm, door=(.50, .40, .24)):
    """gabled porch of a pagoda: heavy frame, slab roof, recessed door of gilded lattice. Front y=-d, back y=0; w: width"""
    hw = w / 2; o = []; P = np.array([(hw + .55, ze - .25), (hw + .55, ze + .12), (0, za + .45), (-hw - .55, ze + .12), (-hw - .55, ze - .25), (0, za)]); o.append(prism(P, d + .8, .04, rm).mv(0, -d / 2 - .1, 0)); G = np.array([(hw, ze - .3), (0, za - .02), (-hw, ze - .3)]); o += [prism(G, .30, .02, m).mv(0, -d + .30, 0), box(w + .1, .5, .42, .03, m, True).mv(0, -d + .25, ze - .62)]
    for s in (-1, 1): o += [box(.62, .62, ze - zf - .5, .04, m, True).mv(s * (hw - .31), -d + .31, zf), box(.70, .70, .3, .03, m, True).mv(s * (hw - .31), -d + .31, zf), box(.30, d, ze - zf - .2, .02, m, True).mv(s * (hw - .15), -d / 2, zf), box(.36, .14, ze - zf - .75, .02, m, True).tint((.8, .8, .8)).mv(s * (hw - .85), -d + 1.0, zf)]
    dw = w - 2.1; dh = ze - zf - .85; o += [box(w - .7, .1, ze - zf - .2, .0, m, True).tint((.55, .55, .55)).mv(0, -d + 1.25, zf)] + [box(dw / 2 - .05, .08, dh, .01, 'teakdark', True).tint((.40, .36, .32)).mv(s * dw / 4, -d + 1.1, zf + .05) for s in (-1, 1)]
    if st.lod < 2:
        for s in (-1, 1): o += [box(dw / 2 - .16, .03, .07, .006, 'gilt').tint(door).mv(s * dw / 4, -d + 1.05, zf + z) for z in np.linspace(.25, dh - .12, 6)] + [box(.05, .03, dh - .3, .006, 'gilt', True).tint(door).mv(s * dw / 4 + x, -d + 1.05, zf + .22) for x in np.linspace(-dw / 4 + .16, dw / 4 - .16, 5)]
    return join(o)
def wildtuft(seed, h=.62, n=13, rad=.40, dead=.42, w=.034):
    """knee-high grass that nobody cuts: bent blades, between them dry stalks with a seed head; every blade is seen from both sides"""
    g = np.random.default_rng(seed); o = []
    for k, m in ((max(1, round(n * (1 - dead))), 'mossmat'), (max(1, round(n * dead)), 'straw')):
        dry = m == 'straw'; a, q, e = g.uniform(0, 2 * np.pi, k), rad * np.sqrt(g.random(k)), g.uniform(0, 2 * np.pi, k); H = h * g.uniform(.6, 1.15, k) * (1.55 if dry else 1.); B = np.c_[np.cos(a) * q, np.sin(a) * q, 0 * a - .03]; D = np.c_[np.cos(e), np.sin(e), 0 * e]; S_ = np.c_[-D[:, 1], D[:, 0], 0 * e] * (w * (.45 if dry else 1.)) / 2; ln = g.uniform(.15, .55, k)[:, None] * H[:, None] * (.4 if dry else 1.); M = B + D * ln * .35 + np.c_[0 * a, 0 * a, H * .62]; T = B + D * ln + np.c_[0 * a, 0 * a, H]
        V = np.stack([B - S_, B + S_, M + S_ * (1. if not dry else .8), M - S_ * (1. if not dry else .8), T + S_ * (.1 if not dry else 1.5), T - S_ * (.1 if not dry else 1.5)], 1).reshape(-1, 3); i = np.arange(k)[:, None] * 6; F = np.concatenate([i + [0, 1, 2, 3], i + [3, 2, 4, 5], i + [3, 2, 1, 0], i + [5, 4, 2, 3]]); uv = np.stack([V[F][..., 0] + V[F][..., 1], V[F][..., 2]], -1); c = np.repeat(np.array((.95, .86, .66) if dry else (.80, .88, .55)) * g.uniform(.6, 1.15, (k, 1)), 6, 0); c[0::6] *= .45; c[1::6] *= .45; o.append(Part(V, F, uv=uv, m=np.full(len(F), mid(m)), c=c))
    return join(o)
def mosscushion(seed):
    """flat pad of moss, 1 m wide"""
    g = np.random.default_rng(seed); k = 7; R = np.array([(.50, -.06), (.47, .09), (.26, .20)]); a = np.arange(k) * 2 * np.pi / k; j = 1 + g.normal(size=(3, k)) * .13; P = np.stack([np.stack([np.cos(a) * R[i, 0] * j[i], np.sin(a) * R[i, 0] * j[i], np.full(k, R[i, 1])], 1) for i in range(3)]); p = grid(P, 'mossmat', wv=True); p = p if (normals(p) * p.v).sum() > 0 else p.flip(); return p + ngon(P[2], 'mossmat')
def beard(seed):
    """beard lichen: seven thin strands, 1 m long, seen from both sides"""
    g = np.random.default_rng(seed); o = []
    for i in range(7):
        L, x, w = g.uniform(.35, 1.), g.uniform(-.22, .22), g.uniform(.022, .05); z = np.linspace(0, -L, 4); c = np.c_[x + np.cumsum(g.normal(size=4)) * .02, np.full(4, -.02) - g.random() * .05, z]; W = w * np.array([1., .9, .6, .1]); a = grid(np.stack([c - np.c_[W, 0 * W, 0 * W], c + np.c_[W, 0 * W, 0 * W]], 1), 'mossmat'); o += [a, a.flip()]
    return join(o)
def mountain(st, p, n, prof, R1, R2, f1, zf, W, sw, seed, crack, lamp):
    """what fog and rain of the highest mountain do to a pagoda that nobody looks after: moss on the north side and all ledges, beards of lichen, water runs, sheets of mosaic fallen from the cement, wild grass on the terraces, one lamp still on.
    prof: outline of the tower (r, z); sw: half width kept free for the stair"""
    g = np.random.default_rng(seed); v = p.v; N = normals(p); up = np.clip(N[:, 2], 0, 1); no = np.clip(v[:, 1] / np.maximum(np.linalg.norm(v[:, :2], axis=1), 1e-3), -1, 1); hot = np.isin(np.arange(len(v)), p.f[np.isin(p.m, [mid(x) for x in ('clayrelief', 'redrelief', 'palegold', 'steel')])].ravel())
    k = np.clip(.10 + .42 * no + vnoise(v, .55, seed, 3) * 1.5 + up * .75, 0, 1) * (~hot); s = np.clip(vnoise(v * [2.2, 2.2, .07], 1., seed + 1, 3) * 2.2 - .05, 0, 1) * np.where(hot, .75, 1.) * (N[:, 2] < .5); p = p.tint((1 - k[:, None] * np.array([.62, .44, .74])) * (1 - s[:, None] * .62) * np.where(hot, .84, 1.)[:, None]); o = [p]
    pr = np.array(prof, float); led = [(pr[i, 0], pr[i, 1]) for i in range(1, len(pr) - 1) if pr[i, 0] >= pr[i - 1, 0] and pr[i, 0] > pr[i + 1, 0] + .02 and pr[i, 0] > 2.5]; keep = []
    for a in led:
        if not keep or abs(a[1] - keep[-1][1]) > .75: keep.append(a)
    keep += [(W + 1.6, zf + 5.2 if n == 12 else zf + 3.6)]
    if st.lod < 2:
        q = 1 + st.lod; cu, be = [mosscushion(i) for i in range(3)], [beard(20 + i) for i in range(4)]
        for r_, z_ in keep:
            P, a = edges(ngonp(n, r_ - .06), 0, .42 * q, .05); on = g.random(len(P)) < np.clip(.42 + .45 * P[:, 1] / r_, .10, .9); P1, a1 = P[on], a[on]
            for i, c in enumerate(cu): Q = P1[i::3]; z = g.uniform(.30, .85, len(Q)); o.append(arr(c, rots('z', g.uniform(0, 360, len(Q))), np.c_[Q, np.full(len(Q), z_ + .01)], np.c_[z, z, z * .55], np.array([.75, .85, .50]) * g.uniform(.55, 1.1, (len(Q), 1))) if len(Q) else Part())
            P, a = edges(ngonp(n, r_ + .03), 0, .62 * q, .05); on = g.random(len(P)) < np.clip(.40 + .45 * P[:, 1] / r_, .12, .85); P1, a1 = P[on], a[on]
            for i, c in enumerate(be): Q, b = P1[i::4], a1[i::4]; L = g.uniform(1.1, 3.4, len(Q)); o.append(arr(c, rots('z', b), np.c_[Q, np.full(len(Q), z_ - .02)], np.c_[1.9 + 0 * L, 1. + 0 * L, L], np.array([1.25, 1.30, 1.05]) * g.uniform(.6, 1.1, (len(Q), 1))) if len(Q) else Part())
    # sheets of mosaic, 30 cm, that fell from the cement
    cell = .30 * (1, 2, 4)[st.lod]; ks = math.tan(math.pi / n); V, U = [], []
    for (ra, za), (rb, zb) in zip(pr[:-1], pr[1:]):
        L = math.hypot(rb - ra, zb - za)
        if zb - za < .5 or abs(rb - ra) > (zb - za) * 1.2 or min(ra, rb) < 2.4: continue
        nn = max(1, int(L / cell)); nz_ = np.array([-(zb - za), 0, 0]); out_ = np.array([-(zb - za) / L, (ra - rb) / L])            # outwards in the plane x = 0: (y, z)
        for f in range(n):
            for i in range(nn):
                t0, t1 = i / nn, (i + 1) / nn; rm = ra + (rb - ra) * t0; hw = min(rm, ra + (rb - ra) * t1) * ks - .12; m_ = int(2 * hw / cell)
                if m_ < 1: continue
                x = -m_ * cell / 2 + np.arange(m_) * cell; zc = za + (zb - za) * (t0 + t1) / 2; w_ = vnoise(np.c_[x + f * 37.3, 0 * x + f * 11.1, 0 * x + zc], .62, seed + 7, 2) + g.random(m_) * .06
                for xx in x[w_ > .27]: V.append([(xx, -(ra + (rb - ra) * t_) + out_[0] * .035, za + (zb - za) * t_ + out_[1] * .035, f) for xx, t_ in ((xx, t0), (xx + cell, t0), (xx + cell, t1), (xx, t1))])
    if V:
        V = np.array(V); f = np.radians(V[:, 0, 3] * 360 / n); X = V[..., :3]; X = np.stack([X[..., 0] * np.cos(f)[:, None] - X[..., 1] * np.sin(f)[:, None], X[..., 0] * np.sin(f)[:, None] + X[..., 1] * np.cos(f)[:, None], X[..., 2]], -1); F = np.arange(len(V) * 4).reshape(-1, 4); q = Part(X.reshape(-1, 3), F, uv=V[..., [0, 2]], m=np.full(len(V), mid('concrete')), c=np.repeat(np.array([[.86, .84, .80]]) * g.uniform(.72, 1.05, (len(V), 1)), 4, 0)); c = X.mean(1); d = np.cross(X[:, 1] - X[:, 0], X[:, 3] - X[:, 0]); o.append(q if (d[:, :2] * c[:, :2]).sum() > 0 else q.flip())
    # grass
    if st.lod < 2:
        T = [wildtuft(40 + i) for i in range(5)]; Q = []
        for ra, rb, z, dn in ((R2 + .3, R1 - 1.6, f1, 2.3), (W + 1.9, R2 - 1.6, zf, 1.7), (R1 - 2.0, R1 - 1.0, 0., 1.6)):
            c = int(math.pi * (rb * rb - ra * ra) * dn / (1, 3)[st.lod]); a = g.uniform(0, 2 * np.pi, c); q = np.sqrt(g.uniform(ra * ra, rb * rb, c)); P = np.c_[np.cos(a) * q, np.sin(a) * q, np.full(c, z)]; e = (vnoise(P, .35, seed + 3, 2) > -.34) & ~((abs(P[:, 0]) < sw) & (P[:, 1] < 0)); Q.append(P[e])
        Q = np.concatenate(Q)
        for i, c in enumerate(T): q = Q[i::5]; s = g.uniform(.65, 1.35, (len(q), 1)) * np.array([1., 1., 1.]) * (1, 1.5)[st.lod]; o.append(arr(c, rots('z', g.uniform(0, 360, len(q))), q, s, g.uniform(.65, 1.1, (len(q), 1)) * np.ones(3)))
    x, y, z = crack; pts = np.array([(-1., .30), (-.72, .20), (-.60, .26), (-.33, .08), (-.20, .12), (.02, -.06), (.22, .00), (.45, -.17), (.62, -.12), (1., -.34)]) * [x, x]; w = np.array([.015, .035, .06, .05, .085, .06, .09, .05, .04, .012]); br = np.array([(-.20, .12), (-.10, .34), (-.16, .52)]) * [x, x]; ck = [slab_(pts, w), slab_(br, np.array([.05, .03, .01]))]; o.append(join(ck).mv(0, y, z).rot('z', -360 / n))
    lx, ly = -lamp[0], lamp[1]; o += [lathe([(.16, 0), (.16, .10), (.07, .16), (.05, .30), (.045, 2.1), (.09, 2.16), (.09, 2.20)], 10, 'steel').tint((.32, .24, .18)).mv(lx, ly, 0), lathe([(.001, 2.24), (.10, 2.28), (.12, 2.40), (.07, 2.52), (.001, 2.56)], 10, 'glow', cap=False).mv(lx, ly, 0), lathe([(.22, 2.60), (.20, 2.62), (.03, 2.76), (.001, 2.84)], 10, 'steel', cap=False).tint((.32, .24, .18)).mv(lx, ly, 0)] + [cyl(.010, .010, .42, 5, 0, 'steel').tint((.32, .24, .18)).mv(lx + a * .10, ly + b * .10, 2.20) for a in (-1, 1) for b in (-1, 1)]
    return join(o)
def slab_(c, w):
    """crack: dark jagged ribbon in the x-z plane, front to -y"""
    d = np.gradient(c, axis=0); d /= np.linalg.norm(d, axis=1, keepdims=True); k = np.c_[-d[:, 1], d[:, 0]] * w[:, None] / 2; A, B = c + k, c - k; g_ = grid(np.stack([np.c_[A[:, 0], 0 * w, A[:, 1]], np.c_[B[:, 0], 0 * w, B[:, 1]]], 1), 'teakdark').tint((.10, .09, .08)); return g_ if normals(g_)[:, 1].sum() < 0 else g_.flip()
@asset('DoiInthanon_Pagoda_Queen', 'Doi Inthanon', 'พระมหาธาตุนภพลภูมิสิริ')
def inthanonqueen(st):
    """Read from photographs (Commons: Doi Inthanon Pagoda; Naphaphon Bhumisiri; Doi Inthanon twin pagodas over the pond and in the fog); measured on the one from the opposite hill, 55 m high:
    1 lilac: all of it is small glass mosaic in mauve grey, #5f5a78 to #b0aeca, silver where the sun hits a face.
    2 twelve flat sides; long smooth upper part that opens slowly like a skirt, in the middle four thin sharp rings, then a wide flared hem. No ornament at all.
    3 round golden bud on a narrow neck, two rows of lotus petals at its foot; on top a closed cone of silver hoops.
    4 base storey of pale green-grey stone, wide eave, four gabled porches, between them arched reliefs in violet and white.
    5 two terraces like boats: lilac walls that lean outwards in three courses with an upright lip, ribs on the corners.
    6 on the terraces lotus-leaf shaped frames, 6.5 m high, with orange terracotta reliefs; they are deep and stand over the parapet like small tents.
    7 pale stone stair with ball-topped posts on the axis, 6 m wide."""
    m = 'mosaiclilac'; o = []; F = lambda pr, mm=m, **k: facets(st, 12, pr, mm, **k); sg = 'kingmarble'; GR = st.pick((.80, .86, .82), (.5, .52, .48), 1)
    TW = [(9.95, 14.55), (9.95, 14.95), (9.70, 15.05), (9.70, 15.35)] + courses(9.10, 15.40, 7.45, 18.72, 6, .04, .28) + [(7.45, 18.85), (7.85, 19.05), (7.90, 19.55), (7.05, 19.80)] + courses(6.90, 19.9, 6.28, 21.65, 3) + [(6.35, 21.75), (7.0, 22.0), (7.05, 22.45), (6.05, 22.70)] + courses(5.90, 22.8, 5.45, 24.7, 3) + [(5.5, 24.8), (6.12, 25.0), (6.18, 25.4), (5.62, 25.6)] + courses(5.50, 25.7, 5.05, 27.55, 3) + [(5.1, 27.65), (5.62, 28.05), (5.72, 28.35), (5.72, 29.2), (5.45, 29.35), (4.50, 29.55)] + courses(4.42, 29.65, 3.72, 34.0, 8) + courses(3.72, 34.0, 3.30, 37.6, 6) + [(3.18, 38.0), (2.85, 38.5), (2.45, 38.8), (2.10, 38.95), (2.10, 39.15), (2.72, 39.85), (2.86, 39.95), (2.86, 40.5), (2.70, 40.62), (1.2, 40.70)]; o.append(F(TW))
    G1 = st.pick((1.22, 1.20, 1.24), (.6, .56, .5), 1); t = np.linspace(0, 1, st.n(22, 9)); z = 40.65 + 9.2 * t; r = np.interp(t, [0, .035, .09, .16, .24, .32, .42, .55, .70, .85, 1], [1.22, 1.62, 2.10, 2.36, 2.44, 2.36, 2.08, 1.60, 1.05, .56, .16]); o.append(facets(st, 12, list(zip(r, z)), 'palegold', b=.03, r=0, seg=9.).tint(G1))
    for j, (a, z0, z1, k) in enumerate(((0, 40.72, 43.9, 1.05), (15, 40.72, 42.9, 1.09))): p = np.array([np.interp((q - 40.65) / 9.2, t, r) for q in np.linspace(z0, z1, 7)]) * [k, k, k, k, k * 1.0, k * 1.02, k * 1.06]; o.append(around(bigpetal(st, 1.28, np.c_[p, np.linspace(z0, z1, 7)], 'palegold', .10, .05, 1.7).tint(np.array(G1) * (1. if j else .9)).rot('z', a), 12))
    o.append((ringparasol(st, 1.02, 5.3, 9, 'steel', True) if st.k != 'H' else ringparasol(st, 1.02, 3.6, 5, 'steel', True).rot('y', 14)).mv(0, 0, 49.75))
    # base storey
    zf = 7.8; W = 10.8; o += [F([(W + .30, zf - .1), (W + .30, zf + .35), (W + .12, zf + .45), (W, zf + .55), (W, 12.0), (W + .25, 12.2), (W + .25, 12.6), (12.4, 13.05), (12.95, 13.12), (12.95, 13.95), (12.7, 14.1), (9.9, 14.62)], sg, cap=(0, 0)).tint(GR)]
    fw = W * math.tan(math.pi / 12) * 2; pl = box(.62, .35, 3.6, .03, sg, True).tint(GR); o += [pl.mv(s * fw * .46, -W - .10, zf + .5).rot('z', k * 30) for k in range(12) for s in (-1, 1)]
    B = np.array([(1.72, 0), (1.72, 1.85), (1.55, 2.02), (1.55, 2.25), (1.18, 2.62), (.6, 2.80), (0, 2.88)]); B = np.r_[B, (B * [-1, 1])[::-1][1:]]; rel = prism(B, .06, .0, 'stuccoscroll').uvm(.45).tint(st.pick((.86, .66, .92), (.5, .42, .5), 1)); fr = frameband(st, B, .14, .16, sg, -.10).tint(np.array(GR) * 1.08); pan = join([rel, fr]).mv(0, -W - .03, zf + .62); o.append(around(pan, 12, [k for k in range(12) if k % 3])); po = porch_(st, 5.2, 2.9, zf, 12.6, 15.0, sg, sg).tint(GR).mv(0, -W + .1, 0); o.append(around(po, 4))
    # terraces: floor, leaning walls, frames
    fl = st.pick((1.45, 1.45, 1.42), (.8, .8, .76), 1); R1, R2, f1 = 24.0, 15.6, 3.2
    for R, z0, f, zt, no in ((R1, 0, f1, f1 + 1.10, 3), (R2, f1 - .05, zf, zf + 1.05, 3)):
        o.append(ngon(np.c_[ngonp(12, R - .3), np.full(12, f)], 'greygranite' if st.k != 'H' else 'grass').tint(fl if st.k != 'H' else (.36, .38, .25))); pr = flare(R, z0, zt, no, .70, .46, .42, f); a, b = wallrun(st, 12, R, pr, m), wallrun(st, 12, R, pr, m, gap=3.05); o += [around(a, 12, range(1, 12)), b, ribs(st, 12, pr[:3 * no], m, .50, .13, (.70, .68, .74))]; be = [(R - .42, f + .50), (R - .98, f + .50), (R - .98, f + .38), (R - .60, f + .34), (R - .60, f)]; o.append(around(wallrun(st, 12, R, be, sg).tint((.95, .95, .92)), 12, range(1, 12)))
    K1 = framed(st, kite(6.6, 6.3), .42, 2.7, m, 'clayrelief', 0., .35, (1.12, 1.24, 1.5)); K2 = framed(st, kite(4.9, 4.9), .36, 2.3, m, 'clayrelief', 0., .30, (1.12, 1.24, 1.5)); o += [around(K1.mv(0, -R1 - .55, .95), 12, (1, 3, 5, 7, 9, 11)), around(K2.mv(0, -R2 - .45, 5.6), 12, (1, 3, 5, 7, 9, 11))]
    PS = st.pick((1.04, 1.02, .97), (.6, .6, .55), 1); o += [ngon(np.c_[ngonp(12, R1 - 2.05), np.zeros(12)], 'greygranite', True), stoneflight(st, 6.1, f1, 6.0, sg, PS).mv(0, -R1 - 5.9, 0), stoneflight(st, 6.1, zf - f1, R1 - R2 - .6, sg, PS).mv(0, -R1 + .55, f1)]; p = join(o); p = p.cp(v=np.c_[p.v[:, :2], np.maximum(p.v[:, 2], 0)])
    if st.k == 'H': p = mountain(st, aged(p, st, 95, .9, .25, moss=.6), 12, TW, R1, R2, f1, zf, W, 3.6, 951, (1.75, -R1 - .55 + .35 - .064, .95 + 3.1), (3.75, -R1 - 6.1))
    return p
@asset('DoiInthanon_Pagoda_King', 'Doi Inthanon', 'พระมหาธาตุนภเมทนีดล')
def inthanonking(st):
    """Read from photographs (Commons: Naphamethinidon in cloud from the garden; the same over the trees from the other pagoda; its terrace with frames, 2007 and 2015); 60 m high:
    1 red-brown: small glass mosaic #573026 to #9a6a5e, matt in cloud, bronze in the sun.
    2 eight flat sides; three steep tiers one on the other, each ends in a double moulding, above the moulding a row of small upright teeth.
    3 crown of eight big round lotus petals, bulging, darker; between them golden points.
    4 slim golden bud with eight edges, narrow foot, three thin rings below the tip; open metal umbrella of seven hoops.
    5 base and porches nearly black-green slate mosaic, gabled slab roofs.
    6 terraces with dark grey walls that lean outwards in three courses; on every side a big brown frame with two round shoulders and a low gable, inside a red-orange terracotta relief.
    7 floor of pale granite, marble benches along the parapet with dark coping."""
    m, d_ = 'mosaicbrown', 'mosaicslate'; o = []; F = lambda pr, mm=m, **k: facets(st, 8, pr, mm, **k); MD = lambda r, z: [(r - .55, z - .55), (r - .10, z - .20), (r, z - .10), (r, z + .22), (r - .12, z + .30), (r - .12, z + .42), (r - .02, z + .50), (r - .02, z + .80), (r - .22, z + .92)]
    tiers = [(10.9, 11.9, 8.95, 16.2), (8.75, 17.55, 6.75, 22.0), (6.62, 23.3, 5.0, 28.0)]; pr = [(10.9, 11.9)]
    pr = [(10.95, 11.85), (8.95, 16.15)] + MD(9.30, 16.55)[1:] + [(8.72, 17.50), (6.80, 21.9)] + MD(7.20, 22.3)[1:] + [(6.60, 23.25), (4.98, 27.9)] + MD(5.38, 28.3)[1:] + [(4.30, 29.9), (3.70, 30.4), (3.55, 30.45), (3.55, 30.9), (3.75, 31.0), (3.75, 31.35), (3.35, 31.5), (3.0, 31.6), (3.0, 34.5)]; o.append(F(pr)); pr0 = list(pr)
    if st.lod < 2:
        for r0, z0, r1, z1 in tiers:
            for zz, hh in ((z0 + .35, 1.15),):
                t = (zz + hh / 2 - z0) / (z1 - z0); r = r0 + (r1 - r0) * t; an = math.degrees(math.atan2(r0 - r1, z1 - z0)); L = r * math.tan(math.pi / 8); n = max(3, round(2 * L / .82)); q = box(.24, .20, hh, .025, m).tint((1.06, 1.05, 1.04)).rot('x', -an); o.append(around(arr(q, None, np.array([((i + .5) / n * 2 * L * .97 - L * .97, -r - .02, zz + hh / 2) for i in range(n)])), 8))
    pp = [(3.05, 31.55), (3.95, 32.0), (4.42, 32.8), (4.55, 33.7), (4.45, 34.7), (4.25, 35.6), (4.05, 36.45)]; G1 = st.pick((1.12, 1.06, .96), (.6, .56, .5), 1); o += [around(bigpetal(st, 3.55, pp, m, .55, .26, 3.2).tint((.86, .84, .84)), 8), facets(st, 8, [(3.0, 33.0), (3.05, 36.0), (2.72, 36.7), (2.72, 36.95), (2.5, 37.05)], 'palegold', b=.03, seg=9.).tint(G1), around(prism([(-1.05, 36.4), (0, 33.2), (1.05, 36.4)], .3, .02, 'palegold').tint(G1).mv(0, -3.55, 0).rot('z', 22.5), 8)]
    t = np.linspace(0, 1, st.n(20, 9)); z = 37.0 + 15.7 * t; r = np.interp(t, [0, .02, .06, .12, .20, .27, .36, .50, .65, .80, .92, 1], [2.05, 1.98, 2.12, 2.42, 2.60, 2.58, 2.36, 1.86, 1.32, .82, .48, .30]); o.append(facets(st, 8, list(zip(r, z)), 'palegold', b=.03, r=0, seg=9.).tint(G1)); o += [facets(st, 8, [(q - .02, zz - .10), (q + .06, zz - .07), (q + .06, zz + .07), (q - .04, zz + .10)], 'palegold', b=.02, r=0, seg=9., cap=(0, 0)).tint(np.array(G1) * .85) for zz in (48.6, 49.5, 50.4) for q in (np.interp((zz - 37.0) / 15.7, t, r),)]
    o.append((ringparasol(st, 1.22, 7.4, 8) if st.k != 'H' else ringparasol(st, 1.22, 5.0, 5).rot('y', 12)).mv(0, 0, 52.6))
    zf = 8.3; W = 11.3; o.append(F([(W + .3, zf - .1), (W + .3, zf + .4), (W, zf + .55), (W, 10.9), (W + .5, 11.25), (12.6, 11.4), (12.6, 11.95), (12.2, 12.15), (10.7, 12.4)], d_, cap=(0, 0))); fw = W * math.tan(math.pi / 8) * 2
    B = bracket_(5.4, 2.55); pan = join([prism(B, .08, 0, 'redrelief').tint((.95, .95, .95)), frameband(st, B, .20, .22, d_, -.14)]).mv(0, -W - .05, zf + .3); o += [around(pan, 8, (1, 3, 5, 7)), around(porch_(st, 5.8, 3.0, zf, 11.7, 13.5, d_, d_).mv(0, -W + .1, 0), 4)]
    fl = st.pick((1.62, 1.60, 1.55), (.85, .85, .8), 1); R1, R2, f1 = 26.0, 17.2, 3.4; mb = 'kingmarble'
    for R, z0, f, zt, no in ((R1, 0, f1, f1 + .95, 3), (R2, f1 - .05, zf, zf + .95, 3)):
        o.append(ngon(np.c_[ngonp(8, R - .3), np.full(8, f)], 'greygranite' if st.k != 'H' else 'grass').tint(fl if st.k != 'H' else (.36, .38, .25))); pr = flare(R, z0, zt, no, .78, .50, .60, zt - .10); a, b = wallrun(st, 8, R, pr, d_), wallrun(st, 8, R, pr, d_, gap=3.25); o += [around(a, 8, range(1, 8)), b, ribs(st, 8, pr[:3 * no], d_, .60, .15, (.8, .8, .8))]; be = [(R - .58, zt - .10), (R - .66, f + .50), (R - 1.20, f + .48), (R - 1.20, f + .34), (R - .80, f + .30), (R - .80, f)]; o.append(around(wallrun(st, 8, R, be, mb).tint((.98, .97, .94)), 8, range(1, 8))); g2 = wallrun(st, 8, R, be, mb, gap=3.25); o.append(g2.tint((.98, .97, .94)))
    K1 = framed(st, bracket_(6.4, 6.6), .55, 2.2, m, 'redrelief', 0., .30, (1, 1, 1)); K2 = framed(st, bracket_(3.6, 3.3), .38, 1.5, m, 'redrelief', 0., .28, (.95, .95, .95)); K3 = framed(st, bracket_(4.6, 5.4), .45, 1.9, m, 'redrelief', 0., .30, (1, 1, 1)); o.append(around(K1.mv(0, -R1 - .45, .50), 8, range(1, 8))); L1 = R1 * math.tan(math.pi / 8)
    o += [around(join([K2.mv(s * L1 * .60, -R1 - .1, f1 - .05) for s in (-1, 1)]), 8, (1, 3, 5, 7)), around(K3.mv(0, -R2 - .35, f1 + 1.2), 8, range(1, 8))]
    SD = st.pick((.95, .96, .98), (.55, .56, .54), 1); o += [ngon(np.c_[ngonp(8, R1 - 2.3), np.zeros(8)], 'greygranite', True), stoneflight(st, 6.5, f1, 6.2, d_, SD, st_tint=(1.5, 1.48, 1.44)).mv(0, -R1 - 6.1, 0), stoneflight(st, 6.5, zf - f1, R1 - R2 - .8, d_, SD, st_tint=(1.5, 1.48, 1.44)).mv(0, -R1 + .75, f1)]; p = join(o); p = p.cp(v=np.c_[p.v[:, :2], np.maximum(p.v[:, 2], 0)])
    if st.k == 'H': p = mountain(st, aged(p, st, 96, .9, .25, moss=.6), 8, pr0, R1, R2, f1, zf, W, 3.8, 961, (2.75, -R1 - .45 + .30 - .064, .50 + 3.5), (4.0, -R1 - 6.3))
    return p
# ------------------------------------------------------------------ the naga stair of Doi Suthep
TEAL, ORNG, CREAM = (.07, .32, .30), (.86, .36, .07), (.92, .80, .56)
def tubeframe(P, face=0.):
    """frames along a path: tangent, side (x turned by `face` degrees), and the direction the belly looks"""
    T = nz(np.gradient(P, axis=0)); X = np.broadcast_to([math.cos(math.radians(face)), math.sin(math.radians(face)), 0.], T.shape); X = nz(X - T * (X * T).sum(1, keepdims=True)); return T, X, np.cross(X, T)
def gemtile(w=.10):
    """gold petal-edged tile of the neck, a diamond that stands on its point; front to -y; the mirror comes separately"""
    return petalplate(w, w * 1.12, 'ceramic'), stud(w * .26, w * .295, .010).mv(0, -.0165, 0)
def petalplate(w, h, m='nagagold', d=.016):
    """thin gold plate on its point, edges bulging like petals, raised to a square rim round the mirror; front to -y"""
    a, b = w / 2, h / 2; O = np.array([(a, 0), (a * .60, b * .56), (0, b), (-a * .60, b * .56), (-a, 0), (-a * .60, -b * .56), (0, -b), (a * .60, -b * .56)]); I = np.array([(a * .56, 0), (0, b * .58), (-a * .56, 0), (0, -b * .58)]); V = np.r_[np.c_[O[:, 0], 0 * O[:, 0], O[:, 1]], np.c_[I[:, 0], 0 * I[:, 0] - d, I[:, 1]]]; F = []
    for k in range(4): i, j = 2 * k, (2 * k + 2) % 8; F += [(i, i + 1, 8 + k, -1), (i + 1, 8 + (k + 1) % 4, 8 + k, -1), (i + 1, j, 8 + (k + 1) % 4, -1)]
    F = np.array(F + [(8, 9, 10, 11)]); p = Part(V, F, c=np.r_[np.tile([(.34, .19, .14)], (8, 1)), np.tile([(1.08, 1.06, 1.04)], (4, 1))], m=np.full(len(F), mid(m)), uv=V[np.where(F < 0, F[:, [2]], F)][..., [0, 2]]); return p if normals(p)[:, 1].sum() < 0 else p.flip()
def scaleleaf(h, w, d, m='nagagold'):
    """small pointed plate with a middle ridge, for skins that lie on a surface; foot at z=0, front to -y, open at the back"""
    V = np.array([(-w / 2, 0, 0), (0, -d, h * .06), (w / 2, 0, 0), (w * .44, 0, h * .55), (0, -d * .9, h * .58), (-w * .44, 0, h * .55), (0, 0, h)]); F = np.array([(0, 1, 4, 5), (1, 2, 3, 4), (5, 4, 6, -1), (4, 3, 6, -1), (0, 2, 1, -1)]); p = Part(V, F, m=np.full(5, mid(m)), uv=V[np.where(F < 0, F[:, [2]], F)][..., [0, 2]]); return p if normals(p)[:, 1].sum() < 0 else p.flip()
def flatleaf(h, w, m='gilt'):
    """cut sheet leaf that hangs from z=0, seen from both sides (in the x-z plane)"""
    P = np.array([(w / 2, 0), (w * .46, -h * .45), (w * .16, -h * .74), (0, -h), (-w * .16, -h * .74), (-w * .46, -h * .45), (-w / 2, 0)]); V = np.c_[P[:, 0], 0 * P[:, 0], P[:, 1]]; return ngon(V, m) + ngon(V + [0, .004, 0], m, True)
def stud(a, b, d, m='glazegem'):
    """small cut mirror: a flat pyramid on a diamond, front to -y"""
    V = np.array([(a, 0, 0), (0, 0, b), (-a, 0, 0), (0, 0, -b), (0, -d, 0)], float); F = np.array([(0, 1, 4, -1), (1, 2, 4, -1), (2, 3, 4, -1), (3, 0, 4, -1)]); p = Part(V, F, m=np.full(4, mid(m)), uv=V[np.where(F < 0, F[:, [2]], F)][..., [0, 2]]); return p if normals(p)[:, 1].sum() < 0 else p.flip()
GEMS = np.array([(.95, .95, .92), (.95, .95, .92), (.04, .09, .46), (.04, .09, .46), (.03, .38, .13), (.03, .38, .13), (.62, .42, .14), (.62, .42, .14), (.55, .10, .07)])
NECK = np.array([(.94, .95, .93)] * 5 + [(.05, .40, .15)] * 3 + [(.10, .46, .30)] + [(.04, .09, .46)] * 3 + [(.82, .56, .20)] * 2 + [(.50, .12, .06)])   # what sits in the frames: silver mirror, green, deep blue, gold, a little red
CREST = np.array([(.52, .06, .04)] * 5 + [(.05, .36, .15)] * 4 + [(.86, .58, .18)] * 4 + [(.94, .95, .93)] + [(.05, .12, .46)])   # red, green, gold, a few mirrors and blue
def neck(st, path, rx, ry, face=0., half=.62, tile=.092, seed=0, med=None, medz=.42, pal_=None):
    """one neck: dark red mortar, net of gold tiles with mirrors, in front a belly of glass strips between green lines, a square brooch with its band. half: half angle of the belly in rad"""
    n = st.n(44, 12); k = st.n(22, 10); P = resample(catmull(np.array(path, float), 8), n); s = np.linspace(0, 1, n); t0 = np.linspace(0, 1, len(rx)); RX, RY = np.interp(s, t0, rx), np.interp(s, t0, ry); T, X, Y = tubeframe(P, face); L = np.r_[0, np.linalg.norm(np.diff(P, axis=0), axis=1).cumsum()]
    Y = np.where((Y * [math.sin(math.radians(face)), -math.cos(math.radians(face)), 0]).sum(1, keepdims=True) < 0, -Y, Y)            # Y looks to the belly side
    def at(i, a, d=0.): i = np.asarray(i, float); lo = np.clip(i.astype(int), 0, n - 2); f = (i - lo)[..., None]; mx = lambda V: V[lo] * (1 - f) + V[lo + 1] * f; rx_, ry_ = np.interp(i, np.arange(n), RX) + d, np.interp(i, np.arange(n), RY) + d; return mx(P) + mx(X) * (np.sin(a) * rx_)[..., None] + mx(Y) * (np.cos(a) * ry_)[..., None], nz(mx(X) * (np.sin(a) * ry_)[..., None] + mx(Y) * (np.cos(a) * rx_)[..., None]), nz(mx(T))
    a = np.linspace(half, 2 * np.pi - half, k + 1); ii = np.arange(n, dtype=float); g = grid(at(ii[:, None] + 0 * a[None], 0 * ii[:, None] + a[None])[0], 'lacquer'); g = g if (normals(g) * (g.v - np.repeat(P, k + 1, 0))).sum() > 0 else g.flip(); o = [g.tint((.42, .30, .28))]
    b = np.linspace(-half, half, 7 if not st.lod else 4)
    if st.lod: iv, vv, dv = ii, L, 0 * L + .010
    elif st.k != 'S': j_ = np.arange(int(L[-1] / .025)); vv = np.r_[(j_[:, None] * .025 + np.array([.0012, .0236])).ravel(), L[-1]]; dv = np.r_[np.tile([.015, .008], len(j_)), .006]; iv = np.interp(vv, L, ii)   # rows of 2.5 cm, the lower edge of every row stands out a little, just where the picture has its joint
    else: j_ = np.arange(int(L[-1] / .05)); vv = np.r_[(j_[:, None] * .05 + np.array([.0005, .004, .015, .0185])).ravel(), L[-1]]; dv = np.r_[np.tile([.004, .014, .014, .004], len(j_)), .004]; iv = np.interp(vv, L, ii)   # every 5 cm a thin gold ridge stands out over the glass, just where the picture has it
    Q = at(iv[:, None] + 0 * b[None], 0 * iv[:, None] + b[None], np.broadcast_to(dv[:, None], (len(iv), len(b))))[0]; bl = grid(Q, 'nagastripe', np.stack(np.broadcast_arrays(b[None] * float(np.mean(RX)), vv[:, None]), -1)); bl = bl if (normals(bl) * (bl.v - np.repeat(at(iv, 0 * iv, -np.interp(iv, ii, RY))[0], len(b), 0))).sum() > 0 else bl.flip(); o.append(bl); o += [tube(at(ii, 0 * ii + e * half, .012)[0], .016, st.n(6, 4), 'ceramic').tint(TEAL) for e in (-1, 1)]
    if st.lod < 2:
        g_ = np.random.default_rng(seed); ti, ge = gemtile(tile); pitch = tile * .60 * (1 + .6 * st.lod); nr = max(3, int(L[-1] / pitch)); per = float(np.mean((RX + RY))) / 2 * (2 * np.pi - 2 * half); nc = max(3, round(per / (tile * 1.02 * (1 + .6 * st.lod)))); r, c = np.meshgrid(np.arange(nr), np.arange(nc), indexing='ij'); r, c = r.ravel(), c.ravel(); u = (c + .5 + (r % 2) * .5) / nc; ok = u < 1.0; r, u = r[ok], u[ok]; i = np.interp((r + .5) * pitch, L, ii); A = half + .06 + u * (2 * np.pi - 2 * half - .12); C, N_, T_ = at(i, A, .006); B = nz(np.cross(T_, N_)); T_ = np.cross(N_, B); R = np.stack([B, -N_, T_], -1); w = (np.interp(i, ii, RX) + np.interp(i, ii, RY)) / float(np.mean(RX + RY)); sc = np.stack([w, np.ones(len(w)), np.full(len(w), (1 + .6 * st.lod) / (1 + .6 * st.lod))], 1) * (1 + .6 * st.lod); kp = g_.random(len(r)) > st.pick(.006, .16, 0); R = R @ rots('z', g_.normal(size=len(r)) * st.pick(1.5, 5, 0)) if st.k != 'S' else R; PL = NECK if pal_ is None else pal_; pal = PL[g_.integers(len(PL), size=len(r))]; tz = np.clip(i / (n - 1) * 1.15 - .45 + g_.normal(size=len(r)) * .22, 0, 1)[:, None]; fra = np.array([.58, .31, .15]) * (1 - tz) + np.array([.92, .77, .50]) * tz; fra = np.where((g_.random(len(r)) < .10)[:, None], (.92, .66, .28), fra); o += [arr(ti, R[kp], C[kp], sc[kp], (st.tints(len(r), .10, .03) * fra)[kp] * st.pick((.97, .86, .72), (.8, .76, .72), 1) * (1 if st.k == 'S' else (.50 + .54 * np.random.default_rng(seed + 77).random(int(kp.sum())) ** .6)[:, None])), arr(ge, R[kp], C[kp], sc[kp], pal[kp] * st.pick(1., .5, 1.2))]
    if med:
        i0 = np.interp(medz * L[-1], L, ii); C, N_, T_ = at(np.array([i0]), np.array([0.]), .012); C, N_, T_ = C[0], N_[0], T_[0]; B = nz(np.cross(T_, N_)); R = np.stack([B, -N_, np.cross(N_, B)], -1)
        dm = lambda w, d, m_, tt, y: prism([(w / 2, 0), (0, w / 2), (-w / 2, 0), (0, -w / 2)], d, d * .3, m_).tint(tt).mv(0, y, 0); q = [dm(med, .05, 'ceramic', (.08, .50, .47), 0), dm(med * .92, .05, 'nagagold', (1.15, 1.08, .92), -.014), dm(med * .56, .05, 'ceramic', (.08, .50, .47), -.028), dm(med * .47, .05, 'nagagold', (1.05, 1.0, .92), -.040), dm(med * .30, .05, 'glazegem', GEMS[2 + 2 * (seed % 2)], -.052), dm(med * .16, .05, 'glazegem', GEMS[0], -.064)]
        if not st.lod: e = np.array([(1, 1), (1, -1), (-1, -1), (-1, 1)]); q += [K.leaf(med * .15, med * .13, .02, 'nagagold', 0, .9, 6).tint((1.05, 1.0, .92)).rot('y', math.degrees(math.atan2(x, z))).mv(x * med * f * .62, -.046, z * med * (.5 - f) * .62) for x, z in e for f in (.10, .20, .30, .40)] + [prism([(med * .10 * x, 0), (med * .16 * x, med * .06 * z), (med * .10 * x, med * .12 * z), (med * .04 * x, med * .06 * z)], .02, .003, 'glazegem').tint(GEMS[2 if x * z > 0 else 4]).mv(med * .16 * x, -.042, med * .14 * z) for x, z in e]
        q = join(q); o.append(q.cp(v=q.v @ R.T + C)); aa = np.linspace(0, 2 * np.pi, st.n(40, 14)); o += [tube(at(0 * aa + np.interp(medz * L[-1] + dz, L, ii), aa, .016)[0], .012, 5, 'ceramic').tint(TEAL) for dz in (-.045, .045)] + [tube(at(0 * aa + i0, aa, .010)[0], .026, 5, 'nagagold').tint((.62, .46, .30))]
        if not st.lod: m_ = max(8, int(2 * np.pi * float(np.mean(RX)) / .075)); aa = np.arange(m_) * 2 * np.pi / m_; C2, N2, T2 = at(0 * aa + i0, aa, .034); B2 = nz(np.cross(T2, N2)); o.append(arr(prism([(.030, 0), (0, .026), (-.030, 0), (0, -.026)], .012, .003, 'glazegem').rot('x', 0), np.stack([B2, -N2, np.cross(N2, B2)], -1), C2, None, GEMS[np.array([0, 2, 0, 4])[np.arange(m_) % 4]]))
    return join(o), P[-1], T[-1]
def nagacrest(st, h, w, main=False, hl=1.):
    """crest: a cone of small gold and red petals, out of it a tall slim horn of white glass (the big one: gold and red) between two green lines, a little bent"""
    if main:                                                                    # a thick upright crest in the mosaic of the neck, straight for two thirds, then it bends back; at its foot red petals with white rims
        H = h * hl; P = [(0, .07, -.10), (0, .05 - .05 * H, H * .20), (0, .05 - .115 * H, H * .43), (0, .05 - .175 * H, H * .66), (0, .05 - .185 * H, H * .85), (0, .05 - .115 * H, H)]; R_ = np.array([1.75, 1.42, 1.08, .80, .46, .07]) * w; hn = neck(st, P, R_ * .72, R_, 0, .34, .072, 5, pal_=CREST)[0]; o = [hn]; AU = np.array(st.pick((1.04, .98, .88), (.8, .76, .72), 1)) * np.ones(3)
        P = np.array(P, float); nr = (11, 5, 0)[st.lod]
        for i in range(nr):
            t = i / (nr - 1); zc = -.05 + (H * .40 + .05) * t; rr = np.interp(zc / H, [0, .20, .43, .66], R_[:4]); k = int((17 - 5 * t) / (1 + .5 * st.lod)); a = np.arange(k) * 2 * np.pi / k + i * .55; yc = np.interp(zc, P[:, 2], P[:, 1]); L_ = w * (.92 - .34 * t) * (1 + .7 * st.lod); wd = 2 * np.pi * rr * .86 / k * 1.05; lf = lambda g_: K.leaf(L_ * g_, wd * g_, .016, 'ceramic', .22, .95, 5).rot('x', 44 - 18 * t)
            for g_, y_, tt in ((1., .0, None), (1.10, .030, (.60, .37, .16))): o.append(arr(lf(g_), rots('z', np.degrees(a) + 90), np.c_[np.cos(a) * rr * (.76 - y_), yc + np.sin(a) * rr * (1.03 - y_), np.full(k, zc)], None, (np.where(((np.arange(k) + i) % 5 == 0)[:, None], (.52, .28, .10), np.where((np.arange(k) % 2 == 0)[:, None], (.30, .055, .035), (.38, .10, .05))) if tt is None else np.tile(np.array(tt), (k, 1))) * st.pick(1., .5, 1.2)))
        return join(o)
    H = h * hl; P = np.array([(0, .06, -.06), (0, .08, h * .20), (0, .05, h * .42), (0, .05 - .10 * H, h * .42 + (H - h * .42) * .45), (0, .05 - .10 * H, h * .42 + (H - h * .42) * .76), (0, .05 - .015 * H, H)]); r = np.array([w * 1.1, w * .90, w * .62, w * .40, w * .23, .004]); o = [K.horn(P, r, 'ceramic' if not main else 'nagagold', .60, st.n(10, 5)).tint(st.pick((.74, .88, .92), (.42, .48, .48), 1) if not main else (.60, .27, .20))]; q = catmull(P, 6); rr = np.interp(np.linspace(0, 1, len(q)), np.linspace(0, 1, len(r)), r); AU = np.array(st.pick((1.04, .98, .88), (.8, .76, .72), 1)) * np.ones(3)
    if st.lod < 2:
        o += [tube(q + np.c_[0 * rr, s * rr * .96, 0 * rr], np.maximum(rr * .16, .003), 5, 'ceramic').tint(TEAL) for s in (-1, 1)]; g = np.random.default_rng(4); nr = (6 if main else 4) - 2 * st.lod; zt = h * (.40 if main else .34)
        for i in range(nr): t = i / max(1, nr - 1); rc = w * (1.75 - 1.0 * t); k = max(5, int(11 - 4 * t)); a = np.arange(k) * 2 * np.pi / k + i * .3; yc = np.interp(-.06 + zt * t, P[:, 2], P[:, 1]); L_ = h * (.15 if main else .17) * (1 - .25 * t); o.append(arr(K.leaf(L_, rc * .70, .022, 'ceramic', .55, 1., 3).rot('x', 8), rots('z', np.degrees(a) + 90), np.c_[np.cos(a) * rc * .72, yc + np.sin(a) * rc * .90, np.full(k, -.07 + zt * t)], None, np.where(((np.arange(k) + i) % 4 == 0)[:, None], (.74, .48, .18), (.42, .080, .045)) * st.pick(1., .5, 1.2))); o.append(arr(K.leaf(L_ * 1.10, rc * .88, .014, 'ceramic', .55, 1., 3).rot('x', 8), rots('z', np.degrees(a) + 90), np.c_[np.cos(a) * rc * .69, yc + np.sin(a) * rc * .86, np.full(k, -.075 + zt * t)], None, np.tile(np.array([.84, .80, .70]) * st.pick(1., .5, 1.1), (k, 1))))
    if not st.lod: m_ = int((H - h * .38) / .055); i = np.linspace(len(q) * .36, len(q) * .88, m_); lo = i.astype(int); C = q[lo]; R_ = rr[lo]; d = stud(.018, .023, .010); o += [arr(d.rot('z', s * 90), None, C + np.c_[s * R_ * .60, 0 * R_, 0 * R_], np.maximum(.5, R_ / w)[:, None] * np.ones(3), GEMS[(np.arange(m_) * 2) % 8 + (0 if main else 0)] if main else GEMS[np.array([2, 4, 3, 5])[np.arange(m_) % 4]]) for s in (-1, 1)]
    return join(o)
def raised(hd, cr, s, up=25.):
    """head and crest of one neck as one piece, thrown up by `up` degrees; origin where the neck ends"""
    return join([hd.sc(s), cr]).rot('x', -up).mv(0, .30 * s * math.sin(math.radians(up)), 0)
def garland(st, C, r, drop, hue=(1.0, .42, .03), end=(.95, .10, .22), n=None):
    """marigold garland: a loop round the neck at C (centre, radius) that hangs down in front, tassel below"""
    if st.lod == 2 or st.k == 'H': return Part()
    a = np.linspace(0, 2 * np.pi, 40); f = np.clip(-np.sin(a - 0), 0, 1); P = np.c_[C[0] + np.cos(a) * r * (1 - .25 * f), C[1] + np.sin(a) * r * 1.06, C[2] - drop * f ** 1.6]; q = resample(P, max(12, int(np.linalg.norm(np.diff(P, axis=0), axis=1).sum() / .040))); g = np.random.default_rng(int(abs(C[2]) * 100)); fl = lathe([(.002, -.024), (.020, -.016), (.028, 0), (.020, .016), (.002, .024)], 8 if not st.lod else 5, 'cloth', cap=False); o = [arr(fl, rots('x', g.uniform(0, 180, len(q))), q, None, np.array(hue) * g.uniform(.75, 1.15, (len(q), 1)))]; b = P[np.argmin(P[:, 2])]; t = np.c_[np.full(7, b[0]), b[1] - .02 + 0 * np.arange(7), b[2] - .03 - np.arange(7) * .042]; return join(o + [arr(fl, None, t, None, np.where((np.arange(7) < 5)[:, None], (.92, .90, .84), end) * 1.)])
def bodypath(kind):
    """centre line (y, z) of the naga's body: 'stair' one module of 6 m, 'foot' from the makara over the arch down to the first joint, 'tail' from the last joint up into the standing tip"""
    if kind == 'stair': y = np.linspace(0, 6, 121); return np.c_[y, y / 2 + .80 + .16 * np.cos(2 * np.pi * y / 2)]
    if kind == 'tail': p = np.array([(0, .96), (.24, 1.075), (.52, 1.165), (.82, 1.25), (1.10, 1.41), (1.33, 1.65), (1.49, 1.95), (1.575, 2.26), (1.60, 2.54), (1.575, 2.74), (1.52, 2.88)]); return catmull(np.c_[p, 0 * p[:, 0]], 8)[:, :2]
    p = np.array([(-.14, 1.42), (-.04, 1.86), (.28, 2.26), (.84, 2.47), (1.40, 2.34), (1.83, 1.94), (2.18, 1.42), (2.49, 1.02), (2.74, .87), (2.92, .905), (3.05, .96)]); q = catmull(np.c_[p, 0 * p[:, 0]], 8)[:, :2]; return q
def nagabody(st, kind, hw=.235, hh=.29):
    """scaled body on a parapet: green glazed scales with cream rims, on the back a row of small teeth between orange lines, below edging in brown-red, pink and orange"""
    q = bodypath(kind); L0 = np.r_[0, np.linalg.norm(np.diff(q, axis=0), axis=1).cumsum()]; n = max(8, int(L0[-1] / (.055, .16, .36)[st.lod])); s = np.linspace(0, L0[-1], n + 1); Q = np.c_[np.interp(s, L0, q[:, 0]), np.interp(s, L0, q[:, 1])]; T = nz(np.gradient(Q, axis=0)); N = np.c_[-T[:, 1], T[:, 0]]
    if kind == 'stair': T[0] = T[-1] = nz(np.array([2., 1.])); N = np.c_[-T[:, 1], T[:, 0]]
    if kind == 'tail': T[0] = nz(np.array([2., 1.])); N = np.c_[-T[:, 1], T[:, 0]]
    if kind == 'foot': T[-1] = nz(np.array([2., 1.])); N = np.c_[-T[:, 1], T[:, 0]]
    kk = np.interp(s / s[-1], [0, .45, .80, 1], [1.36, 1.36, 1.02, 1.]) if kind == 'foot' else np.interp(s / s[-1], [0, .22, .42, .58, .72, .84, .94, 1], [1., .98, .86, .66, .44, .27, .15, .035]) if kind == 'tail' else np.ones(n + 1); HW, HH = hw * kk, hh * kk
    def at(i, a, d=0.): i = np.asarray(i, float); hw, hh = np.interp(i, np.arange(n + 1), HW), np.interp(i, np.arange(n + 1), HH); lo = np.clip(i.astype(int), 0, n - 1); f = (i - lo)[..., None]; mx = lambda V: V[lo] * (1 - f) + V[lo + 1] * f; c, nn, tt = mx(Q), nz(mx(N)), nz(mx(T)); x, z = np.sin(a) * (hw + d), np.cos(a) * (hh + d); p = c + nn * z[..., None]; e = nz(np.stack([np.sin(a) / hw, np.cos(a) / hh], -1)); return np.stack([x, p[..., 0], p[..., 1]], -1), np.stack([e[..., 0], nn[..., 0] * e[..., 1], nn[..., 1] * e[..., 1]], -1), np.stack([0 * x, tt[..., 0], tt[..., 1]], -1)
    A1 = math.radians(118); a = np.linspace(-A1, A1, st.n(28, 10) + 1); ii = np.arange(n + 1, dtype=float); g = grid(at(ii[:, None] + 0 * a[None], 0 * ii[:, None] + a[None])[0], 'ceramic'); g = g if normals(g)[:, 2].sum() > 0 else g.flip(); o = [g.tint((.07, .27, .19))]
    if kind == 'tail': ab = np.linspace(A1, 2 * np.pi - A1, st.n(8, 5)); u_ = grid(at(ii[:, None] + 0 * ab[None], 0 * ii[:, None] + ab[None])[0], 'ceramic'); C_ = np.repeat(np.c_[0 * Q[:, 0], Q], len(ab), 0); u_ = u_ if (normals(u_) * (u_.v - C_)).sum() > 0 else u_.flip(); o.append(u_.tint((.05, .16, .12)))   # the standing tip shows its underside
    if st.lod < 2:
        f = 1 + .9 * st.lod; w, ex = (.134 * f, .086 * f) if kind != 'foot' else (.104 * f, .066 * f); r_ = np.random.default_rng(5 if kind == 'stair' else 6); nr = round(s[-1] / ex); a0, a1 = math.radians(13), A1; per = (hw + hh) / 2 * (a1 - a0); nc = max(3, round(per / w)); r, c = np.meshgrid(np.arange(nr + (0 if kind == 'stair' else 0)), np.arange(nc + 1), indexing='ij'); r, c = r.ravel(), c.ravel(); u = (c + (r % 2) * .5) / nc; k = u <= 1.; r, u = r[k], u[k]; sc = plate(w, ex * 1.75, st.lod if kind != 'foot' else 1); oz = []
        for e in (-1, 1):
            i = np.interp((r + .5) * s[-1] / nr, s, ii); C, N_, T_ = at(i, e * (a0 + u * (a1 - a0)), .004); B = nz(np.cross(T_, N_)); R = np.stack([B, -N_, np.cross(N_, B)], -1) @ rots('x', np.full(len(r), -7.)); kp = r_.random(len(r)) > st.pick(.004, .12, 0); gr = np.clip(1 + r_.normal(size=(len(r), 1)) * .16, .6, 1.5) * np.where(r_.random((len(r), 1)) < .10, (1.35, 1.2, 1.1), (1, 1, 1)); o.append(arr(sc, R[kp], C[kp], (np.interp(i, ii, kk)[:, None] * [1, 1, .5] + [0, 0, .5])[kp], (gr * st.pick(1., .42, 1.2))[kp]))
        m_ = round(s[-1] / (.085 * f)); i = np.interp((np.arange(m_) + .5) * s[-1] / m_, s, ii); C, N_, T_ = at(i, 0 * i, .0); B = nz(np.cross(T_, N_)); th = prism([(-.040 * f, 0), (.040 * f, 0), (.012, .085), (-.012, .085)], .030, .006, 'ceramic'); R = np.stack([T_, -B, N_], -1); kp = r_.random(m_) > st.pick(0, .2, 0); o.append(arr(th, R[kp], C[kp], None if kind != 'tail' else np.clip(np.interp(i, ii, kk), .30, 1)[kp, None] * np.ones(3), np.where((np.arange(m_) % 2 == 0)[:, None], (.10, .34, .25), (.72, .78, .66))[kp]))
    for e in (-1, 1):
        o.append(tube(at(ii, 0 * ii + e * math.radians(11), .006 if kind != 'tail' else 0.)[0], .017 if kind != 'tail' else .017 * np.clip(kk, .12, 1), st.n(6, 4), 'tilestrip').tint(ORNG))
        for a_, d, w_, h_, c_ in ((math.radians(121), .012, .055, .085, (.36, .085, .045)), (math.radians(134), .020, .070, .045, (.80, .38, .36)), (math.radians(144), .012, .080, .050, (.82, .34, .07))): o.append(sweep(at(ii, 0 * ii + e * a_, d)[0] if kind != 'tail' else at(ii, 0 * ii + e * a_, 0.)[0], rect(w_, h_, .012), 'tilestrip', up=(1, 0, 0), scale=np.clip(kk, .05, 1) if kind == 'tail' else 1 + (kk - 1) * 1.9 if kind == 'foot' else None)); wy = np.clip((2.62 - o[-1].v[:, 1:2]) / .7, 0, 1) if kind == 'foot' else 0.; o[-1] = o[-1].tint(np.array(c_) * (1 - wy) + np.array({.36: (.84, .64, .30), .80: (.44, .10, .05), .82: (.80, .44, .15)}[c_[0]]) * wy)
    return join(o), Q, N
def plate(w, h, lod=0):
    """one glazed scale: a fan of thin green and white arcs over a green ground, the outer rim white (up = free end); front to -y"""
    t = np.linspace(0, np.pi, (7, 5)[lod > 0]); k = len(t); B = [(1., .90, 1), (.90, .75, 0), (.75, .67, 1), (.67, .51, 0), (.51, .44, 1), (.44, .06, 0)] if not lod else [(1., .86, 1), (.86, .60, 0), (.60, .48, 1), (.48, .06, 0)]; WH, GR = (.86, .87, .74), [(.06, .29, .18), (.10, .38, .25), (.05, .24, .15), (.08, .32, .21)]; V, F, C = [], [], []; z = lambda a, y: np.c_[np.cos(t) * w / 2 * (a + (1 - a) * .12), np.full(k, -y), -h * .5 + np.sin(t) ** .85 * h * a]
    def band(P, Q, c): n = sum(len(x) for x in V); V.extend([P, Q]); C.append(np.tile(np.array([c], float), (2 * k, 1))); F.append(np.c_[np.arange(k - 1), np.arange(1, k), np.arange(1, k) + k, np.arange(k - 1) + k] + n)
    band(z(1., .002), z(1., .016), (.70, .70, .56))
    for n, (a, b, wh) in enumerate(B): d = .016 if wh else .0125; band(z(a, d), z(b, d - (.0 if wh else .0015)), WH if wh else GR[n % 4])
    p = Part(np.concatenate(V), np.concatenate(F), m=np.full(sum(len(x) for x in F), mid('ceramic')), c=np.concatenate(C)); p = p.cp(uv=p.v[p.f][..., [0, 2]]); return p if normals(p)[2 * k:, 1].sum() < 0 else p.flip()
def planewall(E, a, b, th, m='darktile', row=.45):
    """wall that stands along y, plane sides exactly sideways, own points on every side: upper edge E (y, z), lower edge from a to b; cut into columns at the points of E and into rows, so there are no long triangles"""
    E = np.asarray(E, float); t = (E[:, 0] - E[0, 0]) / (E[-1, 0] - E[0, 0]); B = np.array(a, float) + (np.array(b, float) - a) * t[:, None]; n = max(1, math.ceil(np.linalg.norm(E - B, axis=1).max() / row)); s = np.linspace(0, 1, n + 1)[:, None, None]; W = B[None] * (1 - s) + E[None] * s; o = []
    def face(P, uv, d): g = grid(P, m, uv); o.append(g if (normals(g) @ np.array(d, float)).sum() > 0 else g.flip())
    for e in (-1, 1): face(np.stack([np.full(W.shape[:2], e * th / 2), W[..., 0], W[..., 1]], -1), W * [e, 1], (e, 0, 0))
    x = np.array([-th / 2, th / 2]); L = np.r_[0, np.linalg.norm(np.diff(E, axis=0), axis=1).cumsum()]
    for K, d in ((E, (0, 0, 1)), (B, (0, 0, -1))): face(np.stack([np.broadcast_to(x[:, None], (2, len(K))), np.broadcast_to(K[:, 0], (2, len(K))), np.broadcast_to(K[:, 1], (2, len(K)))], -1), np.stack(np.broadcast_arrays(L[None], x[:, None]), -1), d)
    for j, d in ((0, (0, -1, 0)), (-1, (0, 1, 0))): K = W[:, j]; face(np.stack([np.broadcast_to(x[:, None], (2, len(K))), np.broadcast_to(K[:, 0], (2, len(K))), np.broadcast_to(K[:, 1], (2, len(K)))], -1), np.stack(np.broadcast_arrays(x[:, None], K[None, :, 1]), -1), d)
    return join(o)
def nagawall(st, kind, Q, N, hh=.29, th=.40):
    """parapet under the body, faced with dark glazed tiles"""
    lo = Q - N * (hh * .80); k = max(1, len(lo) // (60, 14, 6)[st.lod]); E = np.r_[lo[::k], lo[-1:]]; E = E[np.r_[True, E[1:, 0] > np.maximum.accumulate(E[:, 0])[:-1] + 1e-3]]
    return planewall(E, (0., -.55), (6., 2.45), th) if kind == 'stair' else planewall(E, (E[0, 0], -.25), (3.05 + (E[-1, 0] - 3.05) * .55 / (E[-1, 1] + .55), -.25), th)
def dice(p, xs):
    """cuts every wide face at the places xs along x (symmetrical about 0), so that colour and moss can change from tile to tile"""
    q = p.f[:, 3] >= 0; w = np.ptp(p.v[np.where(p.f < 0, p.f[:, [2]], p.f)][..., 0], axis=1) > 1.; k = q & w; i = p.f[k]; V, C, T = p.v[i], p.c[i], p.uv[k]; a = np.abs(V[:, 1, 0] - V[:, 0, 0]) > np.abs(V[:, 2, 0] - V[:, 1, 0]); r = np.where(a[:, None], [[0, 1, 2, 3]], [[1, 2, 3, 0]]); n = len(xs) + 1; hw = np.abs(p.v[:, 0]).max(); t = np.r_[0, (np.asarray(xs) / hw + 1) / 2, 1]
    def cut(X): X = np.take_along_axis(X, r[..., None], 1); A = X[:, [0]] + (X[:, [1]] - X[:, [0]]) * t[None, :, None]; B = X[:, [3]] + (X[:, [2]] - X[:, [3]]) * t[None, :, None]; return np.stack([A[:, :-1], A[:, 1:], B[:, 1:], B[:, :-1]], 2).reshape(-1, 4, X.shape[-1])
    v, c, u = cut(V), cut(C), cut(T); m = np.repeat(p.m[k], n); return p.cp(f=p.f[~k], uv=p.uv[~k], m=p.m[~k]) + Part(v.reshape(-1, 3), np.arange(len(v) * 4).reshape(-1, 4), u, m, c.reshape(-1, 3))
def neglect(p, y0=None):
    """steps that nobody sweeps: green and black at both walls and in the inner corner of every tread, the middle still paler where feet go"""
    v = p.v; x = np.abs(v[:, 0]); n, m = vnoise(v, .8, 411, 3), vnoise(v * [1, 2.2, 2.2], 2.6, 412, 2); ed_ = sstep(1.15, 2.35, x + .45 * n + .20 * m); k = sstep(.15, .75, .75 * ed_ + .55 * n + .25 * m); d = sstep(-.1, .6, n * .6 + m * .5) * .45; c = (1 - d[:, None] * np.array([.55, .55, .50])) * (1 - k[:, None]) + np.array([.42, .62, .26]) * (.75 + .5 * m)[:, None] * k[:, None]; return p.tint(np.clip(c, .12, 1.2))
def worn(st, p):
    """steps under a million feet a year: three pale lanes where people walk, dull noses, black dirt along the walls and in the inner corners, some tiles replaced, some darker"""
    if st.lod == 2: return p
    i = np.where(p.f < 0, p.f[:, [2]], p.f); n = np.cross(p.v[i[:, 2]] - p.v[i[:, 0]], p.v[i[:, 3]] - p.v[i[:, 1]]); see = (n[:, 2] > 0) & (n[:, 2] >= -n[:, 1]) | (n[:, 1] < 0) & (n[:, 2] > -.1 * np.abs(n[:, 1])); part = lambda k: p.cp(f=p.f[k], uv=p.uv[k], m=p.m[k]); q = dice(part(see), np.arange(-2.4, 2.41, .2 * (1 + st.lod)))
    f = q.f; v0 = q.v[np.where(f < 0, f[:, [2]], f)]; q = Part(v0.reshape(-1, 3), np.arange(len(f) * 4).reshape(-1, 4), q.uv, q.m, q.c[np.where(f < 0, f[:, [2]], f)].reshape(-1, 3)); v = q.v; k = np.floor(v[:, 1] * 3 - .045 + 1e-6); fx = np.repeat(v0[..., 0].mean(1), 4); up = np.repeat(np.ptp(v0[..., 2], axis=1) < .02, 4); t = (v[:, 1] - k / 3 - .015) / .333; h = np.sin(np.floor(fx / .2) * 12.9898 + k * 78.233 + up * 3.7) * 43758.5453; h = h - np.floor(h)
    lane = np.max([np.exp(-((v[:, 0] - a) / b) ** 2) for a, b in ((-1.45, .42), (0., .36), (1.45, .42))], 0) * (.75 + .5 * vnoise(np.c_[v[:, 0] * .4, k * .3, 0 * k], 1., 471, 2)); lane = lane * 1.25; wall_ = sstep(1.62, 2.38, np.abs(v[:, 0]) + .22 * vnoise(np.c_[v[:, 0], k * .5, 0 * k], 1.3, 472, 2)); c = np.ones((len(v), 3)) * np.array([.86, .88, .90]); c = c * (1 + lane[:, None] * np.array([.30, .62, .86])); c = c * (1 - .72 * wall_[:, None] * np.array([1, .97, .92])); c = np.where(up[:, None], c * (1.06 - .52 * np.clip(t, 0, 1) ** 1.6)[:, None], c)
    c = c * np.where(h < .035, .62, np.where(h > .965, 1.24, .94 + .12 * h))[:, None] * np.where((h > .965)[:, None], (1., 1.10, 1.12), (1, 1, 1)); st_ = sstep(.25, .65, vnoise(np.c_[v[:, 0] * .9, v[:, 1] * .5, 0 * k], 1., 473, 3)); c = c * (1 - .34 * st_)[:, None]; return part(~see) + q.cp(c=q.c * c)
def mossy(p, seed=0, much=0.):
    """gives the damp tiles at the walls, and patches in between, the mossy twin of their material"""
    c = p.v[p.f].mean(1); T_ = np.floor(c[:, 0] / .2); q = np.c_[T_, np.floor(c[:, 1] * 3 + .02), 0 * T_]; n = vnoise(q, .23, 415 + seed, 2) + .30 * vnoise(q, .9, 416 + seed, 1); k = (p.m == mid('stepclay')) & (sstep(.9, 2.3, np.abs(c[:, 0])) * .62 + n + much > .42); m = p.m.copy(); m[k] = mid('stepmoss'); return p.cp(m=m)
def fallenleaves(st, P, seed, s=(.075, .15), lift=.02, riser=False):
    """dead leaves lying at the points P, some curled up"""
    from .b_nature import cards, many, L3; g = np.random.default_rng(seed); P = np.asarray(P, float).reshape(-1, 3); P = P[g.permutation(len(P))][:int(len(P) * (1, .36, .0)[st.lod])]; n = len(P)
    if n < 12: return Part()
    b = np.where(g.random(n) < .5, g.normal(0, .5, n), g.uniform(0, 6.28, n)) if riser else g.uniform(0, 6.28, n); d = np.stack([np.cos(b), np.sin(b), 0 * b], 1); z = g.uniform(*s, n) * (1, 1.5, 2)[st.lod]; c = np.array(st.pick((1., 1., 1.), (2.1, 1.75, 1.45), 1)) * g.uniform(.55, 1.1, (n, 1)) * (1 + g.normal(0, .07, (n, 3))); q = P - d * z[:, None] * .5 + np.c_[0 * b, 0 * b, .004 + lift * g.random(n) ** 2]; k = g.random(n) < .72; cs = ['dead1', 'dead2', 'dead3', 'dead4']; nr = nz(np.array([0, 0, 1.]) + g.normal(0, .10, (n, 3)))
    o = [many(st, cs, q[k], d[k], nr[k], z[k], c[k], g, .05, .06, tap=(1, 1, 1), res=((3, 2), (2, 2), (2, 2))[st.lod], dark=.92), many(st, cs, q[~k], d[~k] + [0, 0, .10], nr[~k], z[~k], c[~k], g, -.20, -.40, tap=(1, 1, 1), res=((3, 3), (2, 2), (2, 2))[st.lod], dark=.85)]; return join([x for x in o if len(x.f)])
def undergrowth(st, C, W, seed, r=(.12, .30), h=(.16, .34)):
    """moss pads at the points C and tufts of grass with small ferns at the points W, all rooted in joints"""
    if st.lod == 2: return Part()
    from .b_temple2 import weeds as wd_; g = np.random.default_rng(seed); o = []; mc = [mosscushion(40 + i) for i in range(4)]; wt = [wildtuft(60 + i, 1., 9, .22, .30, .055) for i in range(4)]; e = 1 if st.lod == 0 else 2
    for i, q in enumerate(C[::e]): k = g.uniform(*r); o.append(mc[i % 4].sc(k * g.uniform(1.0, 2.0), k, k * .28).rot('z', g.normal(0, 14) if i % 3 else g.uniform(0, 360)).mv(*q).tint(np.array([1.25, 1.35, .85]) * g.uniform(.7, 1.1)))
    for i, q in enumerate(W[::e]): k = g.uniform(*h); o.append(wt[i % 4].sc(k * .8, k * .8, k).rot('z', g.uniform(0, 360)).mv(*q).tint(np.array([1.5, 1.45, 1.05]) * g.uniform(.8, 1.1)))
    if len(W) > 6: o.append(wd_(st, np.asarray(W)[::3], .26, seed + 1, .8))
    return join(o)
def wildsteps(st, seed=0):
    """what lies and grows on six metres of stair: leaves in drifts at the walls and in the inner corners, moss, weeds in the joints"""
    g = np.random.default_rng(500 + seed); n = 15000; i = g.integers(0, 18, n); x, t = g.uniform(-2.34, 2.34, n), g.beta(1.7, 1.0, n); w = .10 + 1.0 * sstep(1.2, 2.3, np.abs(x) + .3 * g.normal(size=n)) + 1.5 * sstep(.10, .55, vnoise(np.c_[x * .7, i * .55, i * 0.], 1., 421 + seed, 2)) * (.3 + t); k = g.random(n) * 2.6 < w ** 1.3; P = np.c_[x, i / 3 + .05 + t * .245, (i + 1) / 6][k][:1500]
    a = g.integers(0, 18, 40); s_ = g.choice([-1, 1], 40); C = np.r_[np.c_[s_ * g.uniform(2.16, 2.36, 40), a / 3 + g.uniform(.12, .30, 40), (a + 1) / 6 - .008][:24], np.c_[g.uniform(-2.0, 2.0, 40), a / 3 + .315, (a + 1) / 6 - .012][24:]]; b = g.integers(0, 18, 26); X = np.where(g.random(26) < .62, g.choice([-1, 1], 26) * g.uniform(1.75, 2.34, 26), g.uniform(-1.7, 1.7, 26)); W = np.c_[X, b / 3 + .318, (b + 1) / 6 - .01]
    return fallenleaves(st, P, 510 + seed, riser=True) + undergrowth(st, C, W, 520 + seed)
@asset('DoiSuthep_NagaTail', 'Doi Suthep', 'หางพญานาค ปลายบันไดดอยสุเทพ')
def nagatail(st):
    """The upper end of the naga stair; read from photographs (Commons: Doi Suthep Thailand.JPG, the gate seen from the last steps; Entree de Wat Phra That Doi Suthep au sommet de l'escalier monumental aux nagas; Doi Sutep Staris - panoramio):
    1 beside the last steps the bodies do not run out level: they climb once more, steeply, and get thinner; the back ends about 1.9 m over the terrace.
    2 out of the end a slim tip of small scales stands upright, some 0.7 m, bent back a little; the teeth on the back grow smaller and run out on it.
    3 the orange, pink and brown edging below the scales closes up with the body.
    4 the wall of dark tiles below ends in a straight upright edge, here a square pier of the same tiles.
    Pivot: middle of the stair on the top step line; the body starts at y=0, x = 2.62, 0.96 m up, slope 1:2, exactly as the stair module ends."""
    b, Q, N = nagabody(st, 'tail'); hh = .29 * np.interp(np.linspace(0, 1, len(Q)), [0, .22, .42, .58, .72, .84, .94, 1], [1., .98, .86, .66, .44, .27, .15, .035]); lo = Q - N * (hh * .80)[:, None]; yp = 1.36; k = max(1, len(lo) // (40, 12, 6)[st.lod]); m_ = np.r_[True, np.diff(np.maximum.accumulate(lo[:, 0])) > 1e-3] & (lo[:, 0] < yp); E = lo[m_]; ze = float(np.interp(yp, lo[m_ | (lo[:, 0] < yp + .10), 0], lo[m_ | (lo[:, 0] < yp + .10), 1])); E = np.r_[E[:-1:k], E[-1:], [(yp, ze)]]
    w = planewall(E, (E[0, 0] * .25 / (E[0, 1] + .55), -.30), (yp, -.30), .40); pr = box(.46, .30, ze + .10, .010, 'darktile', True).mv(0, yp + .02, -.10) + box(.52, .36, .12, .012, 'darktile', True).tint((.8, .8, .8)).mv(0, yp + .02, -.02) + box(.49, .33, .035, .008, 'tilestrip', True).tint((.40, .13, .08)).mv(0, yp + .02, ze - .03); s = join([b, w, pr]); p = join([s.mv(e * 2.62, 0, 0) for e in (-1, 1)])
    if st.k == 'H': p = aged(p, st, 103, .9, .9, moss=1.2)
    return p
def normals_f(p):
    """normal of every face"""
    i = np.where(p.f < 0, p.f[:, [2]], p.f); P = p.v[i]; return nz(np.cross(P[:, 2] - P[:, 0], P[:, 3] - P[:, 1]) + 1e-12)
@asset('DoiSuthep_NagaStair', 'Doi Suthep', 'บันไดนาค ช่วง 6 เมตร')
def nagastair(st):
    """One module of the 306 steps; read from photographs (Commons: Doi Suthep steps - panoramio; Naga stairs from below; Doi Suthep Naga (2023)):
    1 steps of square red clay tiles, 20 cm, worn, with gravelly joints; 17 cm high, 4.6 m wide.
    2 on both sides the bodies of the nagas run up in slow waves, as thick as a barrel, covered with green glazed scales with cream rims.
    3 on the back small upright teeth in green and white between two orange lines.
    4 along the underside three ceramic edgings one under the other: brown-red, pink, orange.
    5 below them a low wall of dark bottle-green tiles.
    Module: 6 m along +y and 3 m up; the body leaves at both ends 0.96 m over the step line, slope 1:2, x = 2.62."""
    o = []; w = 4.62 if st.k == 'S' else 4.90; g = np.random.default_rng(12)          # the steps run into the walls, no slot beside them
    def step(U0, q):
        """one step: light tread that darkens towards its inner corner, darker riser, worn pale nosing, so that every step shows as a line from far below"""
        b = box(w, .365, .2067, (.012, 0, 0)[st.lod], 'stepclay'); b = b.cp(uv=b.uv + U0); n = normals_f(b); rs = n[:, 1] < -.75; part = lambda k: b.cp(f=b.f[k], uv=b.uv[k], m=b.m[k]); c = q * np.array((1.12, 1.06, 1.))
        up = part(~rs).tint(lambda v: c * (1.12 - .52 * np.clip((v[:, 1:2] + .1825) / .335, 0, 1) ** 2.2)); fr = part(rs).tint(lambda v: c * np.array((.52, .48, .46)) * (.62 + .38 * np.clip((v[:, 2:3] + .1033) / .2066, 0, 1)))
        no = box(w, .050, .030, (.006, 0, 0)[st.lod], 'stepclay'); return join([up, fr, no.cp(uv=no.uv * [1, .5] + U0 + [0, .06]).tint(c * np.array(st.pick((2.05, 1.95, 1.85), (1.75, 1.72, 1.62), 1))).mv(0, -.1825 + .013, .1033 - .0125)])
    for i in range(18): U0 = np.array([g.integers(5), g.integers(5)]) * .2; o.append(step(U0, g.uniform(.90, 1.10)).mv(0, i / 3 + .335 / 2 + .015, (i + 1) / 6 - .1033).rot('z', g.normal() * st.pick(0, .12, 0)) if st.k != 'S' else box(w, .36, .19, .02, 'stepclay').mv(0, i / 3 + .18, (i + 1) / 6 - .095))
    if st.k == 'N': o = [worn(st, join(o))]
    o.append(prism([(0, -.55), (6, 2.45), (6, 2.86), (0, -.14)], w - .02, 0, 'stone').rot('z', 90).tint((.62, .58, .52))); b, Q, N = nagabody(st, 'stair'); wl = nagawall(st, 'stair', Q, N); cop = prism([(0, -.02), (6, 2.98), (6, 3.10), (0, .10)], .50, .01, 'tilestrip').tint((.62, .30, .24)).rot('z', 90); s = join([b, wl]); p = join(o); p = join([p.cp(v=np.c_[p.v[:, 0], np.clip(p.v[:, 1], 0, 6), p.v[:, 2]])] + [s.mv(e * 2.62, 0, 0) for e in (-1, 1)])   # only the steps are cut at the joint; body and wall end square to the slope, so the pieces fit into each other without a slot
    if st.k == 'H': q = p.m == mid('stepclay'); a_ = lambda k: p.cp(f=p.f[k], uv=p.uv[k], m=p.m[k]); p = aged(a_(~q), st, 101, .9, .9, moss=1.2) + aged(mossy(neglect(dice(a_(q), (np.arange(-2.4, 2.41, .2), np.arange(-2.4, 2.41, .4), np.arange(-1.6, 1.61, 1.6))[st.lod]))), st, 101, .5, .9, moss=.4) + wildsteps(st)
    return p
@asset('DoiSuthep_NagaStairFoot', 'Doi Suthep', 'หัวพญานาค เชิงบันไดดอยสุเทพ')
def nagafoot(st):
    """Read from photographs (Commons: the seven-headed naga of Doi Suthep, left and right side, 2010 and 2015; the stair from below):
    1 at the foot of the stair two nagas with seven heads each, 3.9 m high with the horn: a neck like a barrel in the middle, on each side three slim ones, each lower and further back.
    2 they rise out of the mouth of a makara; its lower jaw lies along the pedestal, with a row of white teeth; round its head a scalloped golden mane with a green line, big round eye, clawed paw.
    3 necks: dark red with a net of small golden petal-edged tiles, in each a square of mirror in white, blue or green; belly of thin strips of glass and gold between two green lines; at half height a square brooch.
    4 heads golden, open red mouths with white teeth, tall slim horns of white and green glass.
    5 behind the makara the green body leaps in a high arch before it sinks to the stair; under the arch a wall with small donor plates and a crocodile in grey cement.
    6 pedestal faced with pink tiles, white and brown edge; garlands of marigolds round the necks."""
    from .a_chedi import orientto
    o = []; AU = np.array(st.pick((1.04, .98, .90), (.8, .76, .72), 1)) * np.ones(3); zp = .92; b_, Q, N = nagabody(st, 'foot'); s = []; PG = AU * st.pick((1.10, 1.20, 1.55), (1.02, 1.08, 1.25), 1); hd = suthephead(st, .020 * (1, 1.8, 3.)[st.lod], PG); hd0 = suthephead(st, .013 * (1, 1.8, 3.)[st.lod], PG, rich=True)
    # necks: the big one in the middle, three on each side
    nk, top, T = neck(st, [(0, .08, zp + .02), (0, -.02, zp + .35), (0, -.13, zp + .85), (0, -.12, zp + 1.32), (0, .00, zp + 1.85), (0, .06, zp + 2.30), (0, .03, zp + 2.56)], [.435, .475, .485, .425, .33, .262, .24], [.42, .455, .465, .415, .328, .268, .25], 0, .385, .100, 1, .68, .40); s += [nk, raised(hd0, nagacrest(st, 1.34, .158, True, 1.56).mv(0, -.03, .33), 2.06, -12).mv(0, .03, top[2] + .33)]
    side = [([(.34, 1.25, zp + .16), (.46, .82, zp + .24), (.55, .48, zp + .60), (.565, .39, zp + 1.13), (.555, .42, zp + 1.64), (.55, .47, zp + 2.02), (.55, .46, zp + 2.24)], .134, .86, 14, 2), ([(.36, 1.32, zp + .26), (.54, 1.04, zp + .36), (.69, .75, zp + .68), (.745, .68, zp + 1.10), (.74, .75, zp + 1.52), (.74, .77, zp + 1.79)], .118, .70, 22, 3), ([(.36, 1.36, zp + .38), (.58, 1.20, zp + .48), (.79, .99, zp + .70), (.87, .93, zp + .99), (.88, 1.0, zp + 1.25), (.88, 1.0, zp + 1.37)], .100, .57, 30, 4)]
    for e in (-1, 1):
        for P, r, hs, fc, sd in side: q, top, T = neck(st, np.array(P) * [e, 1, 1], [r * 1.15, r * 1.25, r * 1.18, r * 1.0, r * .88, r * .92], [r * 1.15, r * 1.25, r * 1.18, r * 1.0, r * .88, r * .92], e * fc, .50, .080, sd * 7 + e, r * 3.1, .40); s += [q, raised(hd, nagacrest(st, .60 * hs + .06, .100 * hs, False, 1.50).mv(0, .0, .10 * hs / .7), hs, -4).rot('z', e * fc * .8).mv(top[0], top[1] - .01, top[2] + .16 * hs)]
    if st.k != 'H':
        s += [garland(st, (0, .05, zp + 2.06), .31, .55), garland(st, (.555, .45, zp + 1.90), .155, .34, (.95, .92, .86)), garland(st, (-.745, .74, zp + 1.50), .135, .30, (1., .55, .05))]
        if st.lod < 2: aa = np.linspace(0, 2 * np.pi, 33); s += [tube(np.c_[np.cos(aa) * (R_ + .012), .045 + np.sin(aa) * (R_ + .012), zp + z_ + .05 * np.sin(aa * 1.) + .008 * np.sin(aa * 5 + z_ * 40)], .024, 6, 'cloth').tint(c_) for z_, R_, c_ in ((2.10, .294, (.10, .22, .62)), (2.142, .288, (.92, .72, .12)), (2.184, .283, (.90, .90, .88)), (2.226, .277, (.12, .26, .66)))]   # sash of coloured cloth under the chin
    # makara: head like a thick disc round the necks, lower jaw along the pedestal
    s.append(makara(st, 0., AU).sc(1.42, 1.06, 1.06).mv(0, .16, zp))
    jaw = np.array([(.52, 1.10), (.55, .70), (.54, .30), (.50, -.10), (.38, -.40), (.18, -.54), (0, -.57)]); J = np.r_[jaw, (jaw * [-1, 1])[::-1][1:]]; J3 = catmull(np.c_[J, 0 * J[:, 0]], 5)[:, :2]; s += [pstack(J3[::-1] if area(J3) < 0 else J3, [(-.02, zp), (.02, zp + .03), (.03, zp + .07), (.0, zp + .12), (-.05, zp + .13)], 'nagagold', b=0, r=0).tint(AU), tube(np.c_[J3 * 1.02, np.full(len(J3), zp + .045)], .020, 6, 'ceramic').tint(TEAL)]
    if st.lod < 2:
        tq = resample(np.c_[J3 * .965, np.full(len(J3), zp + .115)], int(3.3 / (.052 * (1 + st.lod)))); g = np.random.default_rng(3); s.append(arr(lathe([(.017, 0), (.013, .035), (.001, .075)], 6, 'ceramic', cap=False), None, tq, np.c_[np.ones(len(tq)), np.ones(len(tq)), np.where(np.arange(len(tq)) % 9 == 4, 1.35, g.uniform(.5, .8, len(tq)))]))
    # pedestal with pink tiles
    pd = np.array([(.95, -1.0), (.95, 1.24), (-.95, 1.24), (-.95, -1.0)]); ps = lambda pr, m, c, **k: pstack(pd, pr, m, b=0, r=0, cap=(0, 0), **k).tint(c); H_ = st.k == 'H'; S_ = st.k == 'S'
    def lichen_(q_):                                                           # orange lichen and black algae along the pale edge of the pedestal
        v_ = q_.v; e_ = np.maximum(np.abs(v_[:, 0]) / .99, np.abs(v_[:, 1] - .12) / 1.16); n1, n2 = vnoise(v_, 3.1, 461, 3), vnoise(v_, 7.5, 462, 2); k1 = sstep(.12, .42, n1 + .35 * n2) * sstep(.80, .97, e_) * (v_[:, 2] > zp - .06); k2 = sstep(.05, .5, vnoise(v_, 2.2, 463, 3) + .3 * n2) * .55; c_ = q_.c * (1 - k2[:, None] * np.array([.60, .60, .62])); return c_ * (1 - .8 * k1[:, None]) + .8 * k1[:, None] * np.array(st.pick((.62, .27, .055), (.26, .17, .06), 1))       # square, dark glazed tiles, two mouldings, a narrow band of pink tiles under a pale rim
    if st.lod == 0 and not S_: pd = np.concatenate([a_ + (b2 - a_) * np.linspace(0, 1, 15)[:-1, None] for a_, b2 in zip(pd, np.roll(pd, -1, 0))])
    s += [ps([(.055, 0), (.055, .085), (.02, .10), (-.055, .102)], 'tilestrip', (.50, .30, .28) if not H_ else (.26, .18, .16)), ps([(-.05, .09), (-.05, zp - .32)], 'darktile', (.98, .92, .92)), ps([(-.05, zp - .325), (-.02, zp - .315), (-.02, zp - .285), (-.035, zp - .28), (.015, zp - .262), (.015, zp - .232), (.0, zp - .226)], 'tilestrip', (.66, .32, .20) if not H_ else (.30, .17, .12)), ps([(.045, zp - .228), (.05, zp - .042)], 'tilestrip', (.98, .46, .60) if not H_ else (.36, .23, .24)), ps([(.045, zp - .045), (.065, zp - .034), (.062, zp - .006), (.04, zp + .002)], 'tilestrip', (.96, .84, .70) if not H_ else (.44, .40, .33)), pstack(pd, [(.045, zp - .01), (.04, zp + .002)], 'tilestrip', b=0, r=0, cap=(0, 1)).tint((.90, .84, .74) if not H_ else (.42, .39, .32))]
    X_, Y_ = np.meshgrid(np.linspace(-.985, .985, (22, 8, 3)[st.lod]), np.linspace(-1.035, 1.275, (26, 9, 3)[st.lod]), indexing='ij'); tp = boxuv(orientto(grid(np.stack([X_, Y_, 0 * X_ + zp + .005], -1), 'limeold'), (0, 0, 1))); tn = vnoise(tp.v, 1.5, 431, 3); tk = vnoise(tp.v, 4.5, 432, 2); tr_ = np.clip(np.maximum(np.abs(tp.v[:, 0]) / .985, np.abs(tp.v[:, 1] - .12) / 1.155), 0, 1); dk = np.clip(sstep(.95, .35, tr_) * .75 + .55 * tn + .25 * tk, 0, 1) * (.95 if H_ else .55); tp = tp if S_ else tp.cp(c=lichen_(tp)); s = [q_ if S_ or not np.isin(mid('tilestrip'), q_.m) or q_.v[:, 2].min() < zp - .35 or q_.v[:, 2].max() > zp + .01 else q_.cp(c=lichen_(q_)) for q_ in s]; s.append(tp.tint(np.array(st.pick((.98, .94, .86), (.62, .60, .52), 1)) * np.ones((len(tp.v), 1)) * (1 - dk[:, None] * np.array([.62, .60, .66])) * (1 - (H_ * sstep(.05, .5, tn + .3 * tk))[:, None] * np.array([.30, .10, .45]))))          # top of the pedestal: lime plaster, black where water stands round the foot of the naga

    # wall below the arch: donor plates and the crocodile
    nk_ = join(s)
    if st.k != 'S':                                                            # rain and dust in the hollows of the net, most under the heads and at the foot
        v_ = nk_.v; dn_ = vnoise(v_ * [1, 1, .6], 1.7, 451, 3) + .45 * vnoise(v_, 6., 452, 2); dz_ = sstep(zp + .55, zp + .05, v_[:, 2]) * .35; gr_ = np.clip(sstep(.02, .62, dn_ + dz_) * (v_[:, 2] > zp + .02), 0, 1) * st.pick(.46, .60, 0); nk_ = nk_.cp(c=nk_.c * (1 - gr_[:, None] * np.array([.80, .84, .92])))
    s = [nagawall(st, 'foot', Q, N)]; E = Q - N * .32; es = E[np.argsort(E[:, 0])]; Ytop = lambda y: np.interp(y, es[:, 0], es[:, 1]); yy = np.linspace(.26, 2.36, st.n(15, 6)); s.append(planewall(np.c_[yy, Ytop(yy)], (.26, .70), (2.36, .70), .43, 'plaster').tint(st.pick((.80, .77, .70), (.5, .5, .45), 1)))
    if st.lod < 2:
        g = np.random.default_rng(21); sl = box(.010, .205, .132, .003, 'stone')
        for e in (-1, 1):
            G = [(y, z) for z in np.arange(1.22, 2.05, .146) for y in np.arange(.46, 2.32, .220) if z + .16 < min(Ytop(y - .10), Ytop(y + .10))]; s.append(arr(sl, None, np.array([(e * .218, y, z) for y, z in G]), None, np.array([(1.02, .94, .72), (.62, .58, .50), (.90, .84, .72), (.98, .84, .58), (.46, .43, .38)])[g.integers(5, size=len(G))] * g.uniform(.8, 1.05, (len(G), 1))))
            x = e * .215; ck = lambda P, r, f=.9: K.horn(np.array([(x, .60 + (y - 1.34) * 1.22, .70 + (z - .16) * 1.36) for y, z in P]), np.array(r) * 1.32, 'stone', f, 9).tint((.80, .79, .75)); s += [ck([(1.62, .40), (1.80, .44), (2.02, .42), (2.22, .32), (2.40, .24), (2.62, .20)], [.085, .125, .13, .085, .05, .012]), ck([(1.72, .44), (1.58, .48), (1.44, .47), (1.34, .50)], [.09, .075, .042, .020]), ck([(1.64, .39), (1.50, .37), (1.38, .34)], [.055, .034, .012])] + [ck([(y, .36), (y - .02, .25), (y - .09, .18), (y - .16, .17)], [.05, .042, .030, .012]) for y in (1.74, 2.08)] + [arr(lathe([(.022, 0), (.001, .030)], 5, 'stone', cap=False).tint((.80, .79, .75)).rot('y', e * 55), None, np.array([(x + e * .088 * math.cos(a_), .60 + (y - 1.34) * 1.22, .70 + (.27 + .115 * math.sin(a_) - .10 * max(0, y - 1.95)) * 1.30) for y in np.arange(1.70, 2.30, .058) for a_ in (.5, .9, 1.3)]))]
    # heads, makara and pedestal stand 0.62 m further out than the stair and 1.2 m in front of the arch; wall and body swing over to them in one soft bend, so the arch shows beside the heads. The joint at y = 3.05 stays
    low = lambda q, z_=0.: q.cp(v=np.c_[q.v[:, :2], np.maximum(q.v[:, 2], z_)]); pa, nk_ = low(join(s + [b_]), -.25), low(nk_).mv(0, -1.20, 0); sw = lambda y: .62 * (lambda u: u * u * (3 - 2 * u))(np.clip((2.75 - y) / 2.70, 0, 1))
    o += [pa.cp(v=pa.v + np.c_[e * (2.62 + sw(pa.v[:, 1])), np.zeros((len(pa.v), 2))]) for e in (-1, 1)] + [nk_.mv(e * 3.24, 0, 0) for e in (-1, 1)]; fy = np.linspace(-2.2, 3.05, (15, 8, 4)[st.lod]); fl = np.r_[np.c_[2.62 + sw(fy) + .16, fy], np.c_[-(2.62 + sw(fy) + .16), fy][::-1]]; o.append(pstack(fl, [(0, -.25), (0, -.01)], 'stepclay', b=0, r=0, cap=(0, 0))); dx = (.2, .4, .8)[st.lod]; X_, Y_ = np.meshgrid(np.arange(-17, 18) * .2 if not st.lod else np.arange(-3.2, 3.21, dx), np.r_[np.arange(-2.2, 3.01, dx), 3.05], indexing='ij'); fq = boxuv(orientto(grid(np.stack([X_, Y_, 0 * X_ - .01], -1), 'stepclay'), (0, 0, 1))); c_ = fq.v[fq.f].mean(1); k_ = np.abs(c_[:, 0]) < 2.62 + sw(c_[:, 1]) + .08; fq = fq.cp(f=fq.f[k_], uv=fq.uv[k_], m=fq.m[k_]); o.append(mossy(neglect(fq), 3, .08) if st.k == 'H' else fq); p = join(o)          # floor from wall to wall: it closes the dark gap at the foot of both walls
    if st.k == 'H':
        g = np.random.default_rng(540); n = 5200; x, y = g.uniform(-3.2, 3.2, n), g.uniform(-2.15, 3.02, n); hw = 2.40 + sw(y) - (y < .1) * .02; k = np.abs(x) < hw; k &= ~((y < .06) & (np.abs(x) > 2.22)); dw = np.where(y < .1, 2.24, hw) - np.abs(x); w = .06 + 1.3 * np.exp(-np.maximum(dw, 0) / .28) + 1.1 * np.exp(-(3.05 - y) / .20) + 1.2 * sstep(.15, .6, vnoise(np.c_[x, y, 0 * x], .75, 541, 2)); k &= g.random(n) * 2.6 < w; L_ = np.c_[x, y, 0 * x - .01][k][:900]
        x, y = g.uniform(-.98, .98, 900), g.uniform(-1.03, 1.27, 900); k = (np.abs(x) > .60) & (g.random(900) < .45) | (y < -.70) & (g.random(900) < .35); T_ = np.concatenate([np.c_[e * 3.24 + x, y - 1.2, 0 * x + zp + .006][k][:120] for e in (-1, 1)]); T_ = T_[np.abs(np.abs(T_[:, 0]) - 3.24) < .93]
        yy = g.uniform(.1, 3.0, 26); e_ = g.choice([-1, 1], 26); C_ = np.r_[np.c_[e_ * (2.38 + sw(yy)), yy, 0 * yy - .015], np.c_[e_ * 2.22, g.uniform(-2.1, 0, 26), 0 * yy - .015][:12], np.c_[e_ * 3.24 + g.choice([-1, 1], 26) * g.uniform(.62, .86, 26), -1.2 + g.uniform(-.9, 1.1, 26), 0 * yy + zp][:14]]; W_ = np.r_[np.c_[e_ * (2.40 + sw(yy)), yy, 0 * yy - .02][:18], np.c_[e_ * 2.24, g.uniform(-2.15, .0, 26), 0 * yy - .02][:10], np.c_[g.uniform(-1.8, 1.8, 10), 3.05 - .02 + 0 * yy[:10], 0 * yy[:10] - .02]]
        p = aged(p, st, 102, .9, .9, moss=1.2) + fallenleaves(st, L_, 542) + fallenleaves(st, T_, 543, (.07, .13)) + undergrowth(st, C_, W_, 544) + lathe([(.001, 0), (.012, .015), (.006, .04), (.0005, .06)], 7, 'glow', cap=False).mv(1.75, .3, .12) + cyl(.02, .02, .1, 8, .002, 'limewash').mv(1.75, .3, .02)
    return p
# ------------------------------------------------------------------ the hall of Doi Suthep
def glassbarge(st, cv, w=.24, glass=True, au=(.92, .80, .58), seed=0, ends=True, fin=False):
    """bargeboard of Doi Suthep (photo dsv): the rounded body of a serpent, gilded scales over green glass; small red-brown tile ends stand on its back like a mane, gilded flames hang from its belly; at the foot it raises its head"""
    P = np.c_[cv[:, 0], np.zeros(len(cv)), cv[:, 1]]; N = np.c_[-np.gradient(cv[:, 1]), np.gradient(cv[:, 0])]; N = nz(N); N = N * np.sign(N[:, 1:]); off = lambda k, y=0.: P + np.c_[N[:, 0] * k, 0 * P[:, 0] + y, N[:, 1] * k]; L = along(cv, np.array([0.]))[2]; au_ = np.array(au); H_ = st.k == 'H'
    s = np.r_[0, np.linalg.norm(np.diff(cv, axis=0), axis=1).cumsum()]; f = 1 + st.lod; k = st.n(9, 4); th = np.linspace(-np.pi / 2, np.pi / 2, k); wb = w * .92; e = np.interp(s / s[-1], [0, .06, .85, 1], [.82, 1., 1., .80])[:, None]; up_ = (np.sin(th) * wb / 2)[None] * e - w * .42; out_ = -(np.cos(th) ** .8 * .075)[None] * e - .012
    B = np.stack([P[:, None, 0] + N[:, None, 0] * up_, np.broadcast_to(out_, up_.shape), P[:, None, 2] + N[:, None, 1] * up_], -1); u = np.broadcast_to(s[:, None] * (.40 / w) * .92, up_.shape); v = np.broadcast_to(((np.sin(th) + 1) / 2 * .4)[None], up_.shape); g = grid(B, 'nagaverge' if glass or st.k != 'S' else 'palegold', np.stack([u, v], -1)); g = g if normals(g)[:, 1].sum() < 0 else g.flip(); ti = np.array(st.pick((1., 1., 1.), (.92, .92, .92), (1., 1., 1.))) * (au_ / max(au_.max(), 1e-6)).max(); o = [g.tint(ti)]
    o += [sweep(off(-w * .42, .02), rect(.07, w * .96, .010), 'paint', up=(0, 0, 1)).tint(st.pick((.10, .03, .02), (.10, .07, .055), (.10, .03, .02))), sweep(off(.045, -.012), rect(.085, .034, .010), 'palegold', up=(0, 0, 1)).tint(au), sweep(off(-w * .90, -.012), rect(.085, .030, .010), 'palegold', up=(0, 0, 1)).tint(au)]
    if st.lod < 2:
        rg = np.random.default_rng(seed); q = np.arange(.06, L - .12, .072 * f); Q, T, _ = along(cv, q); a = np.degrees(np.arctan2(T[:, 1], T[:, 0])); kp = rg.random(len(q)) > st.pick(0, .16, 0); lo = K.leaf(.085, .078 * f, .024, 'palegold', .45, 1., 5 if not st.lod else 3).rot('x', 180).rot('z', 180); o.append(arr(lo, rots('y', -a * .85)[kp], np.c_[Q[:, 0] + T[:, 1] * w * .92, np.full(len(q), -.004), Q[:, 1] - T[:, 0] * w * .92][kp], tint=(au_ * .95)[None] * (1 + rg.normal(0, .03, (int(kp.sum()), 1)))))
        if ends:                                                               # mane: tile ends of baked clay, rounded on top, a line of mortar under them
            q = np.arange(.04, L - .10, .060 * f); Q, T, _ = along(cv, q); a = np.degrees(np.arctan2(T[:, 1], T[:, 0])); kp = rg.random(len(q)) > st.pick(0, .10, 0); hb = .024 * f; te = prism([(-hb, 0), (hb, 0), (hb, .022), (hb * .55, .036), (-hb * .55, .036), (-hb, .022)], .15, .004 if not st.lod else 0, 'ceramic'); c0 = np.array(st.pick((.34, .105, .055), (.115, .070, .050), (.34, .10, .06))); o.append(arr(te, rots('y', -a)[kp], np.c_[Q[:, 0] - T[:, 1] * .060, np.full(len(q), .025), Q[:, 1] + T[:, 0] * .060][kp], None, c0 * (1 + rg.normal(0, st.pick(.16, .22, .05), (int(kp.sum()), 1)))))
    if fin: o.append(redfin(st, 1.10).mv(cv[-1, 0] - .02, .02, cv[-1, 1] - .02)); return join(o)
    o.append((vergehead(st, .60, au) if st.lod < 2 else nagahook(st, .66, 'palegold', au, False, .085)).mv(cv[-1, 0] - .05, 0, cv[-1, 1] - w * .42)); return join(o)
def vergehead(st, H, au):
    """gilded naga that ends a bargeboard: the neck swings out and up, the head looks away from the roof with open jaws, a tall crest of flames. Runs to +x, front to -y"""
    P = np.array([(-.10, 0, .05), (.06, 0, .0), (.20, 0, .02), (.31, 0, .13), (.32, 0, .28), (.27, 0, .40), (.25, 0, .50)]) * H / .60; r = np.array([.090, .100, .100, .088, .072, .062, .056]) * H / .60; q = catmull(P, (6, 3)[st.lod]); rr = np.interp(np.linspace(0, 1, len(q)), np.linspace(0, 1, len(r)), r); n = st.n(12, 6); T = nz(np.gradient(q, axis=0)); X = np.array([0, 1., 0]); Y = np.cross(T, X); a = np.linspace(0, 2 * np.pi, n + 1); s = np.r_[0, np.linalg.norm(np.diff(q, axis=0), axis=1).cumsum()]
    g = grid(q[:, None] + X * (np.cos(a)[None] * rr[:, None] * .62)[..., None] + Y[:, None] * (np.sin(a)[None] * rr[:, None])[..., None], 'nagaverge' if st.k != 'S' else 'palegold', np.stack([np.broadcast_to(s[:, None] * 1.6, (len(q), n + 1)), np.broadcast_to(a[None] / 2 / np.pi * .8, (len(q), n + 1))], -1)); o = [orient(g).tint(np.array(au) / max(au) * .98)]
    hd = coarser(st, 1, lambda q_: K.nagahead(q_, 'palegold', .040 * (1, 1.6)[st.lod], tint=au, crestm='palegold')).rot('z', 90).sc(.44 * H / .60); o.append(hd.mv(q[-1] + np.array([.045, 0, .115]) * H / .60))
    for i, t in enumerate(np.linspace(.42, .92, 5)): j = int(t * (len(q) - 1)); o.append(K.leaf(.12 * H / .6, .085 * H / .6, .026, 'palegold', .6, .9, 5 if not st.lod else 3).tint(au).rot('y', math.degrees(math.atan2(T[j, 0], T[j, 2])) - 62).mv(q[j] - Y[j] * -rr[j] * .80))
    return join(o)
def spearhorn(st, H=1.35, tint=(.92, .82, .62)):
    """slim golden finial: a drop-shaped body that draws out into a long needle, bent once"""
    P = np.array([(0, .06, -.10), (0, -.03, .05), (0, -.05, .16), (0, .00, .28), (0, .03, .42), (0, .00, .60), (0, -.02, .80), (0, .01, 1.0)]) * H; return K.horn(P, np.array([.05, .085, .092, .060, .038, .030, .018, .003]) * H, 'palegold', .8, 10).tint(tint) + (K.horn(np.array([(0, .00, .30), (0, .09, .33), (0, .12, .42)]) * H, np.array([.03, .022, .004]) * H, 'palegold', .6, 6).tint(tint) if st.lod < 2 else Part())
def oldpaint(p, k): return p.tint(k)
def glazed(st, cv, y0, y1, seed=0, **k):
    """slope of small glazed tiles (material glazescale): one hollow sheet that follows the slope, courses counted from the eave, a thick front edge, dark boards under it; same frame as K.tiles"""
    s = np.r_[0, np.linalg.norm(np.diff(cv, axis=0), axis=1).cumsum()]; n = max(2, int(s[-1] / (.22, .6, 1.4)[st.lod]) + 1); m = max(2, int((y1 - y0) / (.45, 1.6, 9.)[st.lod]) + 1); t = np.linspace(0, s[-1], n); x, z = np.interp(t, s, cv[:, 0]), np.interp(t, s, cv[:, 1]); Y = np.linspace(y0, y1, m); g_ = np.random.default_rng(seed + 77); wv = vnoise(np.stack(np.broadcast_arrays(t[:, None] * .5, Y[None] * .6, seed * 3.1), -1).reshape(-1, 3), 1., seed, 2).reshape(n, m).clip(-1, 1) * st.pick(.010, .035, 0)
    P = np.stack([np.broadcast_to(x[:, None], (n, m)), np.broadcast_to(Y[None], (n, m)), z[:, None] + .030 + wv], -1); P = np.concatenate([P, P[-1:] - [.004, 0, .034]]); t = np.r_[t, s[-1] + .034]; uv = np.stack(np.broadcast_arrays(Y[None] + g_.integers(0, 10) * .11, (s[-1] - t)[:, None]), -1); p = grid(P, 'glazescale', uv); nn = normals(p); p = p if nn[:, 2].sum() > 0 else p.flip(); w = vnoise(p.v, .5, seed + 5, 3); p = p.tint(1 + st.pick(.07, .22, 0) * w[:, None])
    B = np.stack([np.stack([x, np.full(n, yy), z - st.pick(.045, .08, .02)], 1) for yy in np.linspace(y0 + .01, y1 - .01, m)], 1); b = grid(B, 'teakdark'); return p + (b if normals(b)[:, 2].sum() < 0 else b.flip())
def redfin(st, H=1.15):
    """carved fin of dark red wood on the lower corner of a roof (photos ds_court, cmp_DoiSuthep_Chedi): a flame that swings out, bends in and flicks up, three barbs on its back. Foot at the origin, outwards = +x"""
    c = st.pick((.150, .022, .020), (.085, .034, .028), 1); P = np.array([(-.10, 0, -.08), (.04, 0, .02), (.15, 0, .20), (.205, 0, .40), (.185, 0, .60), (.150, 0, .78), (.165, 0, .92), (.215, 0, 1.06)]) * H; r = np.array([.105, .125, .108, .082, .058, .040, .026, .003]) * H; q = catmull(P, (5, 3, 2)[st.lod]); rr = np.interp(np.linspace(0, 1, len(q)), np.linspace(0, 1, len(r)), r); T = nz(np.gradient(q, axis=0)); N = np.stack([-T[:, 2], 0 * T[:, 0], T[:, 0]], 1); k = (10, 6, 4)[st.lod]; a = 2 * np.pi * np.arange(k + 1) / k; g = grid(q[:, None] + N[:, None] * (np.cos(a)[None] * rr[:, None])[..., None] + np.array([0, 1., 0]) * (np.sin(a)[None] * np.minimum(rr * .42, .034 * H)[:, None])[..., None], 'paint', np.stack(np.broadcast_arrays(np.linspace(0, H, len(q))[:, None], a[None] * .05), -1)); o = [orient(g)]
    if st.lod < 2: o += [K.leaf(.23 * H * w, .15 * H * w, .046, 'paint', -.30, .95, 8).rot('y', -an).mv(*(q[int(t * (len(q) - 1))] + N[int(t * (len(q) - 1))] * rr[int(t * (len(q) - 1))] * .30)) for t, w, an in ((.24, 1.0, 20), (.38, .88, 14), (.52, .72, 12), (.65, .55, 12))]
    return join(o).tint(c)
@asset('DoiSuthep_Viharn', 'Doi Suthep', 'วิหารวัดพระธาตุดอยสุเทพ')
def suthepviharn(st):
    """Read from photographs (Commons: 041 Temple Facade; Wat Phra That Doi Suthep D 8; Chiang Mai-24 Vihara 1976; Base du chedi principal, ombrelle sacre et wihan; Detail of Tiled Temple Roof):
    1 outer front: the high gable of the hall, and pushed under it the smaller gable of a porch; both of an upper roof and a skirt, slopes about 45 degrees, hollow towards the eaves.
    2 every gable filled with fine golden scrolls: over green glass on the hall, over deep blue on the porch; divided by red bands with a net of gold diamonds, a sun flower in the middle.
    3 bargeboards are thin serpents of golden leaves over green glass, on their back a row of small red and white tile ends; lower ends small naga heads; slim golden spears on the gables.
    4 porch on four red pillars with a net of gold diamonds and lotus capitals; between them cusped golden boards with a big pendant in the middle.
    5 soffits dark red with stencilled gold flowers and small purlins.
    6 at both sides of the porch the white ends of the hall walls, thick, with a moulded head.
    7 to the courtyard two stepped ridges, below them a third, lower roof on square grey stone pillars; the wall band between the roofs is deep red.
    8 roof of small pointed tiles in one orange glaze, white mortar on ridges and gable edges; on the lower corners of the long middle roof stand carved fins of dark red wood.
    9 the gable to the chedi is older and darker; below it a cream wall with a carved door frame. (Figures in the porch and in the gable are left out.)"""
    lod = st.lod; o = []; W1 = 3.85; zf = .62; AU = st.pick((1.0, .98, .92), (.56, .52, .46), 1); RD = st.pick((.46, .10, .08), (.30, .14, .12), 1); RT = (1, 1, 1); WH = st.pick((1.06, 1.04, 1.00), (.62, .62, .57), 1)
    hall = lambda H: [K.curve((0, H), (2.28, H - 2.42), .26, 16), K.curve((2.10, H - 2.72), (4.70, H - 4.95), .30, 16)]; aisle = lambda H: hall(H) + [K.curve((4.35, H - 5.20), (6.25, H - 6.50), .12, 10)]; por = [K.curve((0, 6.62), (2.02, 4.62), .22, 14), K.curve((1.86, 4.36), (3.72, 2.98), .20, 14)]
    secs = [dict(y0=-9.9, y1=-6.9, S=por, f=1, g=.95, pc=1), dict(y0=-7.75, y1=-3.2, S=hall(9.55), f=1, g=.72), dict(y0=-3.7, y1=6.4, S=aisle(10.15), f=1, b=1, g=.25), dict(y0=5.9, y1=8.7, S=hall(9.55), b=1, g=.80)]; ye = [-9.9 + .95, -7.75 + .72]
    MX = [(.14, (.70, .66, .66)), (.10, (1.22, 1.16, 1.05)), (.06, (.52, .52, .55)), (.10, (1.08, .92, .86))]
    def gb(st_, s, i, face):
        S_ = s['S']; F = lambda *a, **k: field(S_, *a, **k); q = []; PN = lambda p, m, sc, cy=.42: panel(p, m, sc, .07, 3., cy); band = lambda P, w=.13, cl=False: ribbon(P, w, 'rednet', -.05, .05, cl, .42, (1, 1, 1), 'palegold', AU, lod); gt = np.array(AU) / .92 * 1.2
        if i == 2: z = np.linspace(S_[1][-1, 1] + .2, S_[0][0, 1] - .2, 24); x = np.maximum(halfw(S_)(z) - .12, .02); return slab(x, z, .06, .005, 'goldgreen').tint(.6 if face < 0 else .9)
        m, k = ('goldblue', .40) if i == 0 else ('goldgreen', .50); z0, zm, xs = (3.86, 4.42, 1.66) if i == 0 else (4.72, 6.72, 2.02); top = F(-3.6, 3.6, zm); q += [PN(top, m, k).tint(gt), ribbon(top, .15, 'rednet', -.05, .06, True, .42, (1, 1, 1), 'palegold', AU, lod)]
        if i == 0: return join(q)
        for a, b, c in ((-xs, xs, .52), (xs + .06, 4.5, .46), (-4.5, -xs - .06, .46)): p = F(a, b, z0, zm - .06); q += [PN(p, m, c).tint(gt), ribbon(p, .10, 'rednet', -.05, .05, True, .42, (1, 1, 1), 'palegold', AU, lod)] if p is not None else []
        q += [band(np.array([(-2.35, zm), (2.35, zm)]), .17)] + [band(np.array([(s_ * xs, z0), (s_ * xs, zm - .08)]), .15) for s_ in (-1, 1)] + [box(8.3, .16, .22, .015, 'lacquer').tint(RD).mv(0, -.03, z0 - .11), box(8.4, .20, .06, .01, 'palegold').tint(AU).mv(0, -.03, z0 - .02)]; e = join(q); return e if face > 0 else e.tint(st.pick((.62, .56, .50), .8, 1))
    # roofs: the bargeboards of the porch show their green glass, those of the hall are nearly all gold
    o.append(roofs(st, secs, RT, (.17, .145, .018), MX, .24, bargef=lambda s, cv, i, j: glassbarge(s, cv, .25 if i else .23, True, np.array(AU) * (1.0 if i < 2 else .80), i * 5 + j, fin=i == 2), horn=lambda s, i: spearhorn(s, 1.45 if i else 1.30, AU), ridge=('limeold', WH, .24, .13), verge=('limeold', WH, .15), tiler=glazed, gable=gb, seed=800, ov=.10, wood='lacquer', wt=RD))
    for s, y0, y1 in ((secs[0], -9.86, ye[0] + .05), (secs[1], -7.7, ye[1] + .05), (secs[3], 7.85, 8.66)): o.append(soffit(st, s['S'], y0, y1, 'laithong', 'lacquer', .62, .09, RD).tint((.80, .62, .58)))
    if lod < 2:
        lf = flatleaf(.14, .125).rot('z', 90)
        for s in secs:
            for cv in s['S']: n = max(2, int((s['y1'] - s['y0']) / (.115 * (1 + lod)))); y = np.linspace(s['y0'] + .06, s['y1'] - .06, n); x, z = cv[-1]; o += [arr(lf, None, np.c_[np.full(n, e * (x - .03)), y, np.full(n, z - .10)]).tint(np.array(AU) * .9) for e in (-1, 1)] + [box(.03, s['y1'] - s['y0'] - .08, .10, .005, 'lacquer').tint(RD).mv(e * (x - .035), (s['y0'] + s['y1']) / 2, z - .09) for e in (-1, 1)]
    # floors
    o += [pstack(rectp(3.55, 1.75), [(.10, 0), (.10, .20), (.02, .27), (.02, zf - .08), (.06, zf - .06), (.06, zf)], 'limeclean', b=.02, seg=.5 if not lod else None).mv(0, -8.35, 0), pstack(rectp(6.05, 6.9), [(.10, 0), (.10, .20), (.02, .27), (.02, zf - .08), (.06, zf - .06), (.06, zf)], 'limeclean', b=.02, seg=.6 if not lod else None).mv(0, .35, 0), box(7.0, 3.4, .03, .004, 'paver', True).tint((1.05, .92, .80)).mv(0, -8.35, zf), box(12.0, 13.7, .03, .004, 'paver', True).tint((1.05, .92, .80)).mv(0, .35, zf), K.stairs(st, 3.3, zf, 1.05, 'greygranite', 4).mv(0, -11.15, 0)]
    # walls of the hall: white ends with a moulded head at the outer front, deep red bands between the roofs
    LW = st.pick((1., 1., 1.), (.8, .8, .76), 1); y0, y1 = -7.0, 7.7
    for e in (-1, 1):
        o += [box(.30, y1 - y0, 4.05, .02, 'limeclean', True).mv(e * W1, (y0 + y1) / 2, zf), pstack(rectp(.52, .36), [(.08, zf), (.08, zf + .30), (0, zf + .42), (0, 3.55), (.05, 3.62), (.05, 3.72), (.02, 3.76), (.02, 3.98), (.09, 4.10), (.09, 4.24), (.16, 4.36), (.16, 4.52), (.05, 4.58)], 'limeclean', b=.02, r=.012, seg=.4 if not lod else None).mv(e * (W1 - .55), y0 + .10, 0), pstack(rectp(.52, .30), [(.08, zf), (.08, zf + .30), (0, zf + .42), (0, 3.55), (.05, 3.62), (.05, 3.72), (.02, 3.76), (.02, 3.98), (.09, 4.10), (.09, 4.24), (.16, 4.36), (.16, 4.52), (.05, 4.58)], 'limeclean', b=.02, r=.012).tint(st.pick((1.0, .95, .74), (.7, .66, .52), 1)).mv(e * (W1 - .4), y1 - .10, 0)]
        o += [box(.12, 9.9, .62, .01, 'lacquer', True).tint(np.array(RD) * 1.25).mv(e * 4.32, 1.35, 4.52), box(.12, 9.9, .36, .01, 'lacquer', True).tint(np.array(RD) * 1.25).mv(e * 2.12, 1.35, 7.35)]
        for y in np.linspace(-5.2, 6.0, 6):
            if lod < 2: o += [frameband(st, np.array([(.42, 0), (.42, 1.35), (0, 1.75), (-.42, 1.35), (-.42, 0)]), .12, .12, 'palegold', -.10).tint(np.array(AU) * .85).rot('z', e * 90).mv(e * (W1 + .15), y, zf + 1.0), barwindow(st, .80, 1.34, 'lacquer', RD).rot('z', e * 90).mv(e * (W1 + .16), y, zf + 1.68), prism([(.42, 0), (0, .40), (-.42, 0)], .05, .004, 'goldcarve').tint(AU).rot('z', e * 90).mv(e * (W1 + .17), y, zf + 2.35)]
        # aisle: square stone pillars, beam, low rail
        PY = np.linspace(-6.0, 6.9, 7); pl = pstack(rectp(.21, .21), [(.07, zf), (.07, zf + .22), (.02, zf + .28), (0, zf + .32), (0, 2.76), (.04, 2.80), (.04, 2.88), (.09, 2.96), (.09, 3.08), (.02, 3.12)], 'greygranite', b=.02, r=.008).tint((.92, .90, .86)); PY = np.linspace(-3.35, 6.1, 5); o += [pl.mv(e * 5.72, y, 0) for y in PY] + [box(.24, 10.0, .26, .02, 'lacquer').tint(RD).mv(e * 5.72, 1.35, 3.24), box(.10, 9.9, .06, .01, 'palegold').tint(AU).mv(e * 5.80, 1.35, 3.12)] + [beam((e * 5.7, y, 3.35), (e * 4.0, y, 4.35), .14, .18, .012, 'lacquer').tint(RD) for y in PY]
        q = secs[2]['S'][2]; G = grid(np.stack([np.stack([e * q[:, 0], np.full(len(q), v), q[:, 1] - .10], 1) for v in (-3.66, 6.36)], 1), 'laithong'); G = G if normals(G)[:, 2].sum() < 0 else G.flip(); o += [G.tint((.62, .46, .44)), G.flip().mv(0, 0, .03).tint((.40, .34, .32))]
        for yy, sg in ((-3.60, -1), (6.32, 1)): o.append(curt(q[:, 0] * e, q[-1, 1] - .34, q[:, 1] - .16, .06, 'goldgreen').uvm(1.9).tint(np.array(AU) * 1.05).mv(0, yy, 0)); b_ = glassbarge(st, q, .23, True, np.array(AU) * .85, 40, fin=True); b_ = b_ if e > 0 else b_.sc(-1, 1, 1); o.append((b_ if sg < 0 else b_.sc(1, -1, 1)).mv(0, yy + sg * .16, 0))
    # outer front: wall with the door behind the porch
    yw = -6.75; wl = [box(2.0, .22, 3.9, .01, 'laithong', True).tint((.62, .50, .46)).mv(e * 2.20, yw, zf) for e in (-1, 1)] + [box(2.5, .22, 1.2, .01, 'laithong', True).tint((.62, .50, .46)).mv(0, yw, zf + 2.75)]; o += wl + [box(.04, 14.0, 4.1, 0, 'laithong', True).tint((.34, .26, .24)).mv(e * (W1 - .20), .4, zf) for e in (-1, 1)] + [(lambda z: slab(np.minimum(halfw(secs[3]['S'])(z) - .25, 3.6), z, .04, 0, 'laithong'))(np.linspace(zf, 8.9, 24)).tint((.34, .26, .24)).mv(0, 7.36, 0)]; B = np.array([(1.12, 0), (1.12, 2.62), (0, 2.62), (-1.12, 2.62), (-1.12, 0)]); o.append(sweep(np.c_[B[:, 0], np.full(5, yw - .13), B[:, 1] + zf], rect(.18, .12, .02), 'lacquer', up=(0, -1, 0)).tint(RD * np.array([.7, .7, .7])))
    for e in (-1, 1): o += [box(1.02, .07, 2.50, .01, 'lannastencil' if False else 'goldcarve', True).tint((.42, .34, .24)).rot('z', e * -72).mv(e * 1.24, yw + .52, zf + .02), box(2.4, .10, 3.6, .01, 'lacquer', True).tint((.16, .04, .035)).mv(e * 2.4, yw + .24, zf)]
    # porch: pillars, boards, friezes
    yp = ye[0]; o += [pil(st, .22, 4.42 - zf, 'rednet', base='palegold', bt=AU).mv(e * 1.66, yp, zf) for e in (-1, 1)] + [pil(st, .17, 3.02 - zf, 'rednet', base='palegold', bt=AU).mv(e * 3.18, yp, zf) for e in (-1, 1)]; X = lambda x0, x1, z0, z1: np.array([(x0, z0), (x1, z0), (x1, z1), (x0, z1)]); fr = lambda P, t=1.: [prism(P, .06, .004, 'bluecarve').tint(np.array(AU) / .92 * 1.05).mv(0, yp, 0), ribbon(P, .07, 'palegold', yp - .04, .04, True, .5, AU, 'palegold', np.array(AU) * .8, lod)]
    o += fr(X(-1.42, 1.42, 3.92, 4.30)) + [box(3.1, .16, .09, .01, 'palegold').tint(AU).mv(0, yp, 4.36), box(3.0, .14, .07, .01, 'palegold').tint(AU).mv(0, yp, 3.88), cuspboard(st, 2.86, .78, [(0, 1.02, .30)], 1.55, 'bluecarve', .09, 'palegold', np.array(AU) / .92 * 1.05, AU, top=0., crown=.42, sw=.16, er=.022).mv(0, yp, 3.84)]
    for e in (-1, 1):
        P = field(por, 1.92, 3.5, 3.10, 99, .26); o += [panel(P if e > 0 else (P * [-1, 1])[::-1], 'goldblue', .32, .06, 3., .44).tint(np.array(AU) / .92 * 1.05).mv(0, yp, 0), ribbon(P * [e, 1], .07, 'palegold', yp - .04, .04, True, .5, AU, 'palegold', np.array(AU) * .8, lod)] if P is not None else []; o += fr(X(1.90, 3.02, 2.80, 3.04) * [e, 1] if e > 0 else X(-3.02, -1.90, 2.80, 3.04)) + [cuspboard(st, 1.14, .50, [(0, .66, .17)], .85, 'bluecarve', .07, 'palegold', np.array(AU) / .92 * 1.05, AU, crown=.40, sw=.09, er=.015).mv(e * 2.45, yp, 2.77)]
        for x, h_ in ((1.66, 4.2), (3.18, 2.95)): o.append(beam((e * x, yp, h_ - .15), (e * x, yw, h_ - .15), .16, .20, .015, 'lacquer').tint(RD))
        # nagas beside the steps
        o.append(oldnaga(st, e * 1.92, -11.0, .16, -9.95, zf + .10, .13, 'palegold', np.array(AU) * .9, .62, up=1.15) if lod < 2 else Part())
    # chedi side: cream wall, carved door
    yr = 7.55; CR = st.pick((1.0, .95, .74), (.7, .66, .52), 1); o += [box(6.9, .20, 4.0, .02, 'limeclean', True).tint(CR).mv(0, yr, zf)] + [frameband(st, archframe_(1.02, 2.25, 3.0), .30, .30, 'goldcarve', -.18).tint(np.array(AU) * .75).rot('z', 180).mv(0, yr + .10, zf), prism(archframe_(1.02, 2.25, 3.0), .06, 0, 'teakdark').tint((.45, .36, .3)).rot('z', 180).mv(0, yr + .12, zf), flamecrown(st, 1.22, 2.30, 3.30, .16, 'palegold', .30, 0, 5).tint(np.array(AU) * .7).rot('z', 180).mv(0, yr + .24, zf)] + [pil(st, .15, 2.35, 'goldcarve', base='palegold', tint=np.array(AU) * .8, bt=np.array(AU) * .7).mv(e * 1.42, yr + .30, zf) for e in (-1, 1)] + [K.stairs(st, 2.6, zf, 1.0, 'greygranite', 4).rot('z', 180).mv(0, 8.30, 0)]
    # inside: dark red ceiling, two rows of pillars, a plain altar with flowers and a parasol
    o += [pil(st, .20, 6.3, 'rednet', tint=(.6, .55, .5), base='palegold', bt=(.45, .36, .24)).mv(e * 1.95, y, zf) for e in (-1, 1) for y in (-4.6, -1.8, 1., 3.8)] + [box(4.0, 14.0, .08, 0, 'laithong', True).tint((.30, .20, .19)).mv(0, .4, 7.35), box(2.3, 1.3, .9, .03, 'goldcarve', True).tint(np.array(AU) * .6).mv(0, 4.9, zf), lotusvase(st).sc(.62).mv(-.7, 4.7, zf + .9), lotusvase(st).sc(.62).mv(.7, 4.7, zf + .9)] + ([cyl(.012, .012, 1.0, 5, 0, 'steel').mv(0, y, 6.3) + lathe([(.001, 0), (.05, .02), (.07, .07), (.05, .13), (.001, .15)], 9, 'glow', cap=False).mv(0, y, 6.2) for y in (-3., 2.)] if st.k == 'N' else [])
    p = damp(aged(join(o), st, 81, .5), st, zf + .4)
    if st.k == 'H': p = aged(p, st, 82, .6, moss=.8) + lathe([(.001, 0), (.012, .015), (.006, .04), (.0005, .06)], 7, 'glow', cap=False).mv(.9, -9.2, zf + .13) + cyl(.02, .02, .1, 8, .002, 'limewash').mv(.9, -9.2, zf + .03)
    return p
def archframe_(w, zs, za, n=9): A = archcurve(w, zs, za, n); return np.r_[[(w, 0)], A[:-1], (A * [-1, 1])[::-1], [(-w, 0)]]
def muzzle(p):
    """shape of the finished head: the lower jaw closes to half, as in the photographs, and the muzzle becomes shorter"""
    x, y, z = p.v.T; u = np.clip(-y / .30, 0, 1); z = z + .115 * u * u * (3 - 2 * u) * np.clip((-.075 - z) / .10, 0, 1); return p.cp(v=np.c_[x, np.where(y < 0, y * .78, y), z])
def suthephead(st, vox=.012, au=(1, 1, 1), eye=1., rich=False):
    """naga head of the Doi Suthep stair, looks to -y, skull about .30 wide: blunt muzzle thrown up, mouth wide open, big white teeth, red tongue, round white eyes, small ears and horns, skin of little gold plates over dark red; from the chin a ribbed golden strut to the neck"""
    UPR = [(0, -.04, .055), (0, -.17, .075), (0, -.30, .115), (0, -.37, .150)]; LOW = [(0, .04, -.11), (0, -.09, -.225), (0, -.20, -.290), (0, -.275, -.300)]
    L = [(D.ell((0, .02, .045), (.150, .17, .135)), .05), (D.chain(UPR, [.122, .112, .100, .082], ((0, 0, 1), 1.15)), .04), (D.ell((0, -.385, .185), (.080, .055, .058)), .03), (D.chain(LOW, [.105, .082, .066, .050], ((0, 0, 1), 1.55)), .04), (D.chain([(0, .06, .0), (0, .075, -.16), (0, .02, -.36)], [.145, .122, .095]), .07)]
    X = [(D.chain([(.045, -.13, .165), (.095, -.10, .190), (.140, -.02, .195), (.165, .06, .24)], [.016, .032, .030, .008]), .016), (D.ell((.120, -.075, .115), (.036, .045, .042)), .014), (D.ell((.048, -.415, .215), (.032, .030, .030)), .010), (D.chain([(.110, .0, -.005), (.108, -.13, .015), (.092, -.27, .058), (.060, -.385, .115)], [.022, .021, .018, .013]), .010), (D.chain([(.100, .02, -.125), (.090, -.10, -.195), (.068, -.21, -.250), (.030, -.295, -.262)], [.022, .019, .016, .011]), .010), (D.ell((.120, .03, -.03), (.050, .080, .085)), .03)]
    f = D.U(L, .04); h = D.U(X, .012); cut = D.chain([(0, .03, -.060), (0, -.10, -.080), (0, -.25, -.095), (0, -.46, -.100)], [.030, .062, .105, .150], ((1, 0, 0), .55)); body = lambda p: D.smin(f(p), h(np.stack([np.abs(p[:, 0]), p[:, 1], p[:, 2]], 1)), .015); g = lambda p: -D.smin(-body(p), cut(p), .012)
    q = D.mesh(g, (-.26, -.50, -.44), (.26, .30, .34), vox, 'nagagold', .25); F = np.where(q.f < 0, q.f[:, [2]], q.f); C = q.v[F].mean(1); inn = (cut(C.astype(np.float32)) < vox * 1.3) & (np.abs(C[:, 0]) < .112) & (C[:, 1] < (.02 if st.k == 'S' else .12)); q = q.cp(m=np.where(inn, mid('paint'), q.m)); red = np.zeros(len(q.v), bool); red[F[inn].ravel()] = True; oth = np.zeros(len(q.v), bool); oth[F[~inn].ravel()] = True; dk = np.clip(.55 + 4.5 * (h(np.stack([np.abs(q.v[:, 0]), q.v[:, 1], q.v[:, 2]], 1).astype(np.float32)) < .012), 0, 1)
    sty = st.k == 'S'; thr = (.26, .035, .030) if sty else np.array(st.pick((.150, .020, .018), (.06, .016, .014), 1)) * (1 - .72 * sstep(-.20, -.02, q.v[:, 1:2])) * (1 + .30 * sstep(.35, .8, np.sin(q.v[:, 1:2] * 210.)) * (np.abs(q.v[:, :1]) < .085))
    q = q.cp(c=np.where(red[:, None], thr, np.asarray(au) * (np.array([.50, .25, .15]) + (np.array([1.04, .98, .86]) - np.array([.50, .25, .15])) * np.clip(dk * 2.2 - 1.2, 0, 1)[:, None]))); o = [q]
    if st.lod == 2: p = join(o); return muzzle(p)
    cn = lambda r, h_: lathe([(r, 0), (r * .78, h_ * .45), (r * .34, h_ * .86), (.0008, h_)], 5, 'ceramic', cap=False)
    up = [(.100, -.05, -.010), (.102, -.115, .004), (.098, -.18, .020), (.090, -.245, .040), (.078, -.31, .066)]; lo = [(.086, -.08, -.172), (.080, -.135, -.205), (.070, -.19, -.232), (.056, -.24, -.250)]; dn_ = lambda P, m_: [tuple(x) for x in np.stack([np.interp(np.linspace(0, len(P) - 1, m_), np.arange(len(P)), np.array(P)[:, k]) for k in range(3)], 1)]; up, lo = dn_(up, 9 - 4 * (st.lod > 0)), dn_(lo, 7 - 3 * (st.lod > 0)); o += [cn(.0125, .040).rot('x', 188).mv(s * x, y, z) for s in (-1, 1) for x, y, z in up] + [cn(.018, .070).rot('x', 184).mv(s * .058, -.375, .108) for s in (-1, 1)] + [cn(.012, .036).rot('x', 184).mv(x, -.415, .125) for x in (-.02, .02)] + [cn(.0115, .038).rot('x', -6).mv(s * x, y, z) for s in (-1, 1) for x, y, z in lo] + [cn(.015, .055).rot('x', -4).mv(s * .034, -.272, -.262) for s in (-1, 1)]
    if not sty:                                                                  # a long tongue with a groove down the middle, thick at the root, its tip curls up over the lower teeth
        T = catmull([(0, .02, -.135), (0, -.07, -.170), (0, -.15, -.192), (0, -.225, -.198), (0, -.290, -.186), (0, -.330, -.150), (0, -.336, -.118)], 5 if st.lod == 0 else 2); n_ = len(T); sec = np.array([(1, 0), (.80, .62), (.38, .86), (0, .30), (-.38, .86), (-.80, .62), (-1, 0), (-.55, -.62), (.55, -.62)]); tg = sweep(T, sec, 'glazegem', up=(0, 0, 1), scale=np.c_[np.interp(np.linspace(0, 1, n_), [0, .35, .72, 1], [.050, .058, .046, .012]), np.interp(np.linspace(0, 1, n_), [0, .5, 1], [.026, .022, .009])]); o.append(tg.tint(lambda v: np.array(st.pick((.56, .085, .080), (.17, .055, .050), 1)) * (1 - .75 * sstep(-.13, .02, v[:, 1:2]))))
    T = catmull([(0, .0, -.125), (0, -.11, -.185), (0, -.20, -.215), (0, -.265, -.205), (0, -.295, -.170)], 4); o.append(Part() if not sty else sweep(T, circ(1, 8), 'paint', up=(0, 0, 1), scale=np.c_[np.interp(np.linspace(0, 1, len(T)), [0, .6, 1], [.055, .044, .012]), np.full(len(T), .018)]).tint((.58, .11, .10)))
    TE = np.array(TEAL)
    for s in (-1, 1):
        ey = (s * .138, -.085, .128)
        if not sty: ey = (s * .146, -.092, .126)
        if not sty:                                                              # small bulging eye of old ivory glass under a heavy golden lid and brow
            k = .66; er = lambda p_: p_.rot('y', s * 72).rot('z', -s * 26).mv(*ey); nl = 14 if st.lod == 0 else 8; IV = np.array(st.pick((.80, .72, .52), (.34, .33, .26), 1)); lid = np.array(au) * (1.05, .88, .66)
            o += [er(lathe([(.060 * k, -.012), (.060 * k, .004), (.049 * k, .012), (.041 * k, .004)], nl, 'nagagold', cap=False).tint(np.array(au) * (.62, .28, .20))), er(lathe([(.044 * k, 0), (.040 * k, .016 * k), (.026 * k, .030 * k), (.0008, .036 * k)], nl, 'ceramic', cap=False).tint(IV)), er(lathe([(.019 * k, .0315 * k), (.013 * k, .037 * k), (.0008, .039 * k)], 10, 'ceramic', cap=False).tint((.035, .028, .025)))]
            o += [lathe([(.050 * k, .0), (.049 * k, .014 * k), (.040 * k, .034 * k), (.022 * k, .047 * k), (.0008, .051 * k)], nl, 'nagagold', cap=False).rot('y', s * 10).rot('x', 2).mv(ey[0] - s * .004, ey[1] + .003, ey[2] + .0135).tint(lid), K.horn(np.array([(s * .088, -.150, .150), (s * .130, -.130, .178), (s * .160, -.080, .188), (s * .170, -.015, .176)]), np.array([.010, .019, .018, .006]), 'nagagold', .75, 7).tint(np.array(au) * (1.10, .98, .76))]
        else: o += [lathe([(.050, -.012), (.050, .004), (.040, .010), (.036, .002)], 14, 'nagagold', cap=False).tint(np.array(au) * (1., .62, .5)).rot('y', s * 72).rot('z', -s * 26).mv(*ey), lathe([(.038, 0), (.033, .018), (.018, .029), (.0008, .032)], 14, 'ceramic', cap=False).rot('y', s * 72).rot('z', -s * 26).mv(*ey), lathe([(.016, .026), (.012, .033), (.0008, .036)], 10, 'ceramic', cap=False).tint((.05, .04, .04)).rot('y', s * 72).rot('z', -s * 26).mv(*ey)]
        o += [K.horn(np.array([(s * .05, -.135, .195), (s * .11, -.10, .215), (s * .155, -.01, .215), (s * .185, .07, .275)]), np.array([.008, .013, .013, .003]), 'ceramic', .7, 6).tint(TE), K.horn(np.array([(s * .10, .05, .15), (s * .165, .11, .20), (s * .185, .14, .30)]), np.array([.036, .026, .003]), 'nagagold', .8, 7).tint(au)]
        if not sty:                                                              # ear of a cow, small and thick: golden rim, hollow inside, a point that turns back
            ea = [(0, -.012), (.022, .030), (.064, .050), (.104, .040), (.088, .004), (.058, -.030), (.018, -.040)]; rim = prism(ea, .024, .007, 'nagagold').tint(np.array(au) * (1.10, .98, .74)); c_ = np.array([.048, .006]); inn_ = prism([tuple(c_ + (np.array(p_) - c_) * .62) for p_ in ea], .008, .002, 'ceramic').mv(0, -.0125, 0).tint(st.pick((.74, .66, .50), (.32, .30, .24), 1)); in2 = prism([tuple(c_ + (np.array(p_) - c_) * .34) for p_ in ea], .006, .001, 'paint').mv(0, -.0165, 0).tint((.20, .05, .035)); o += [(rim + inn_ + in2).sc((1.12 if rich else 1.0) * s, 1.1, 1.12 if rich else 1.0).rot('z', s * 32).mv(s * .135, .06, .07)]
        else: o += [(prism([(0, 0), (.13, .045), (.10, -.035), (.03, -.075)], .022, .006, 'nagagold').tint(np.array(au) * 1.08) if not rich else prism([(0, 0), (.05, .075), (.14, .085), (.125, -.01), (.07, -.085), (.01, -.055)], .026, .008, 'ceramic').tint(st.pick((.88, .84, .72), (.50, .48, .40), 1)) + prism([(.055, .03), (.10, .045), (.09, .0), (.06, -.03)], .034, .006, 'glazegem').tint(GEMS[4])).sc(s, 1, 1).rot('z', s * 32).mv(s * .135, .06, .06)]
        for a, b, c, r0 in (((.115, .08, .03), (.19, .17, .05), (.205, .29, .13), .046), ((.12, .09, -.06), (.19, .18, -.07), (.215, .30, -.01), .046), ((.11, .06, -.15), (.17, .13, -.20), (.195, .23, -.19), .042), ((.085, -.02, -.22), (.125, .04, -.30), (.14, .12, -.33), .036), ((.06, -.12, -.285), (.075, -.09, -.35), (.08, -.02, -.40), .028)): a, b, c = np.array(a), np.array(b), np.array(c); b, c = (a + (b - a) * .72, a + (c - a) * .68) if rich else (b, c); o.append(K.horn(np.array([a, b, c]) * [s, 1, 1], np.array([r0, r0 * .95, .004]), 'nagagold', .45, 6, up=(.3, -1, 0)).tint(np.array(au) * 1.05)); o += [K.horn((np.array([a, a + (b - a) * .8, a + (c - a) * .82]) + [0, -.035, .035]) * [s, 1, 1], np.array([r0 * .8, r0 * .7, .003]), 'nagagold', .45, 6, up=(.3, -1, 0)).tint(np.array(au) * (.62, .24, .15))] if rich and not st.lod else []
        o.append(tube([(s * .120, .075, .03), (s * .150, .10, -.06), (s * .135, .075, -.16), (s * .105, .01, -.235)], .011, 5, 'ceramic').tint(TE))
    o.append(K.horn(np.array([(0, -.23, -.325), (0, -.205, -.42), (0, -.12, -.56), (0, -.065, -.70)]), np.array([.040, .036, .032, .020]), 'nagagold', .62, 8).tint(np.array(au) * (1.05, .92, .75))); o += [K.leaf(.075, .055, .018, 'nagagold', .5, 1., 5).rot('x', 180).rot('z', a).mv(math.sin(math.radians(a)) * .05, -.265 - .03 * math.cos(math.radians(a)), -.318).tint(au) for a in (-60, -20, 20, 60)]
    if rich and st.lod < 2:                                                      # the big head: pale golden lips, a wreath of small flames along brow, cheek and lower jaw, curled nostrils, a flame on the nose
        for Lp in ([(.104, -.03, -.016), (.106, -.115, .000), (.102, -.18, .015), (.094, -.245, .035), (.084, -.31, .060), (.052, -.40, .100), (0, -.432, .112)], [(.094, -.05, -.158), (.086, -.135, -.200), (.076, -.19, -.228), (.060, -.25, -.250), (.032, -.300, -.258), (0, -.312, -.258)]):
            Lp = np.array(Lp); J_ = catmull(np.r_[Lp, (Lp * [-1, 1, 1])[::-1][1:]], 4); o += [tube(J_, .0115, 6, 'nagagold').tint(np.array(au) * (1.18, 1.10, .86)), tube(J_ + np.c_[np.sign(J_[:, 0]) * .006, 0 * J_[:, 0], np.full(len(J_), .017 if Lp[0, 2] > -.1 else -.017)], .0055, 5, 'ceramic').tint(TE)]
        for s in (-1, 1):
            for Pw, m_, h_, tl in (([(.050, -.15, .172), (.100, -.11, .200), (.145, -.02, .208), (.165, .05, .235)], 7, .060, 30), ([(.100, .03, -.140), (.092, -.10, -.212), (.070, -.21, -.268), (.030, -.295, -.280)], 9, .058, 176), ([(.150, .02, .08), (.158, .05, .00), (.150, .06, -.08), (.130, .04, -.16)], 6, .070, 100), ([(.110, -.14, .150), (.098, -.22, .165), (.078, -.31, .185)], 5, .045, 55)):
                Pw = resample(catmull(np.array(Pw), 5), m_)
                for i_, p_ in enumerate(Pw): o.append(K.leaf(h_ * (1.1 - .25 * (i_ % 2)), h_ * .72, .012, 'nagagold', -.35 * s, .95, 5).tint(np.array(au) * ((1.12, 1.02, .80) if i_ % 2 == 0 else (.62, .24, .15))).rot('x', -18).rot('z', 90 * s).rot('y', 0).rot('x', -(tl - 40) * .45).mv(s * p_[0], p_[1], p_[2]))
            o.append(K.horn(np.array([(s * .028, -.40, .205), (s * .060, -.425, .235), (s * .070, -.39, .268), (s * .045, -.37, .262)]), np.array([.022, .020, .014, .005]), 'nagagold', .8, 6).tint(np.array(au) * (1.12, 1.02, .80)))
    if not st.lod:                                                               # skin: small plates, gold with dark ones between
        k = 460 if rich else 150; i = np.arange(k); zz = 1 - (1.62 if rich else 1.25) * (i + .5) / k; ph = i * 2.39996; d = np.stack([np.sqrt(1 - zz ** 2) * np.cos(ph), np.sqrt(1 - zz ** 2) * np.sin(ph), zz], 1).astype(np.float32); c0 = np.array([0, .02, .03], np.float32); lo_, hi_ = np.full(k, .05), np.full(k, .42)
        for _ in range(14): m_ = (lo_ + hi_) / 2; ins = body((c0 + d * m_[:, None]).astype(np.float32)) < 0; lo_, hi_ = np.where(ins, m_, lo_), np.where(ins, hi_, m_)
        P = (c0 + d * lo_[:, None]).astype(np.float32); e_ = 2e-3; G = nz(np.stack([body(P + np.eye(3, dtype=np.float32)[j] * e_) - body(P - np.eye(3, dtype=np.float32)[j] * e_) for j in range(3)], 1)); kp = (P[:, 1] > (-.37 if rich else -.30)) & (np.abs(np.abs(P[:, 0]) - .13) + np.abs(P[:, 1] + .085) + np.abs(P[:, 2] - .125) > .085) & ((P[:, 2] > .10) | (P[:, 1] > -.02) | (rich & ((P[:, 2] > np.interp(-P[:, 1], [.05, .115, .18, .245, .31, .40], [-.01, .004, .02, .04, .066, .115]) + .030) | (P[:, 2] < np.interp(-P[:, 1], [.08, .135, .19, .24, .30], [-.172, -.205, -.232, -.25, -.258]) - .030)))); P, G = P[kp], G[kp]; dn = nz(np.array([0, .8, -.55]) - G * (G @ np.array([0, .8, -.55]))[:, None]); R = np.stack([np.cross(dn, G), -G, dn], -1) * [1, 1, 1]; R[..., 0] *= np.sign(np.linalg.det(R))[:, None]
        kc = np.arange(len(P)) * 7 % 10; col = np.array([(1., .92, .80), (.46, .15, .09), (1., .92, .80), (.46, .15, .09), (.60, .24, .14), (1., .92, .80), (.46, .15, .09), (.60, .24, .14)] )[np.minimum(kc, 7)] * np.asarray(au); o.append(arr(scaleleaf(.056, .050, .018), R[kc < 8], P[kc < 8] + G[kc < 8] * .002, None, col[kc < 8])); o.append(arr(scaleleaf(.056, .050, .018, 'ceramic'), R[kc > 7], P[kc > 7] + G[kc > 7] * .002, None, np.where((kc[kc > 7] == 8)[:, None], (.92, .89, .80) if sty else (.70, .56, .34), (.09, .46, .44)))); ge = np.arange(len(P)) % 7 == 3; o.append(arr(stud(.012, .013, .006), R[ge], P[ge] + G[ge] * .018, None, GEMS[(np.arange(len(P)) * 3)[ge] % 9]))
    p = join(o); return muzzle(p)
def makara(st, zp, AU):
    """head of the makara out of whose mouth the necks rise: scaly cheeks, round white eye, lip of gold and green that runs down into the lower jaw, behind it a broad golden mane with waved edge, green line and drops of glass, clawed paw"""
    vx = (.024, .045, .09)[st.lod]; o = []; hd = D.U([(D.ell((0, 1.10, .66), (.60, .40, .80)), .06), (D.ell((0, .92, .30), (.585, .42, .34)), .08), (D.chain([(0, 1.05, 1.28), (0, .86, 1.44), (0, .72, 1.42)], [.24, .15, .06], ((1, 0, 0), 2.4)), .06)], .05); cut = D.chain([(0, .30, .10), (0, .46, .62), (0, .40, 1.40)], [.36, .30, .30], ((1, 0, 0), .42)); f = lambda p: -D.smin(-hd(p), cut(p), .02); q = D.mesh(f, (-.75, .30, -.06), (.75, 1.55, 1.66), vx, 'nagagold', .25); o.append(q.tint(np.array(AU) * (.62, .46, .38)))
    if st.lod == 2: return join(o).mv(0, 0, zp)
    def side(P, e):                                                              # push points of the side view (y, z) out to the skin
        P = np.asarray(P, float); lo, hi = np.full(len(P), .02), np.full(len(P), .80)
        for _ in range(16): m_ = (lo + hi) / 2; ins = f(np.c_[m_, P].astype(np.float32)) < 0; lo, hi = np.where(ins, m_, lo), np.where(ins, hi, m_)
        return np.c_[e * lo, P]
    lip = catmull(np.c_[np.array([(.52, .10), (.66, .24), (.77, .46), (.80, .72), (.755, .96), (.70, 1.14), (.70, 1.30)]), np.zeros(7)], 6)[:, :2]; pal = np.array(AU)
    for e in (-1, 1):
        for dy, r, m_, c_ in ((.0, .040, 'nagagold', pal), (.062, .022, 'ceramic', TEAL), (.105, .030, 'nagagold', pal)): o.append(tube(side(lip + [dy, 0], e) + [e * .012, 0, 0], r, 7, m_).tint(c_))
        t = resample(np.c_[lip + [-.012, 0], 0 * lip[:, 0]], 13)[1:-2, :2]; T_ = side(t + [.02, 0], e); o.append(arr(lathe([(.018, 0), (.013, .040), (.001, .080)], 6, 'ceramic', cap=False).rot('x', 78), None, T_ - [e * .01, .02, 0]))
        # scales of the cheek
        G = np.array([(y + (i % 2) * .031, z) for i, z in enumerate(np.arange(.12, 1.32, .054)) for y in np.arange(.80, 1.30, .062)]); ly = np.interp(G[:, 1], lip[:, 1], lip[:, 0]); G = G[(G[:, 0] > ly + .15) & (np.hypot(G[:, 0] - 1.0, G[:, 1] - .98) > .17)]; S_ = side(G, e); ok = np.abs(S_[:, 0]) > .12; S_ = S_[ok]; ep = 3e-3; N_ = nz(np.stack([f((S_ + np.eye(3)[j] * ep).astype(np.float32)) - f((S_ - np.eye(3)[j] * ep).astype(np.float32)) for j in range(3)], 1)); up = np.array([0, -.35, .9]); dn = nz(up - N_ * (N_ @ up)[:, None]); R = np.stack([np.cross(dn, N_), -N_, dn], -1); R[..., 0] *= np.sign(np.linalg.det(R))[:, None]; k = len(S_); g = np.random.default_rng(6); o.append(arr(scaleleaf(.084, .074, .024), R, S_, None, np.where((g.random(k) < .22)[:, None], (.40, .17, .13), pal * g.uniform(.82, 1.12, (k, 1))))); ge = g.random(k) < .22; o.append(arr(stud(.015, .017, .008), R[ge], S_[ge] + N_[ge] * .022, None, GEMS[g.integers(9, size=k)[ge]]))
        ey = side(np.array([(1.0, .98)]), e)[0] + [e * .0, 0, 0]; tl = lambda p: p.rot('y', e * 80).rot('z', -e * 14).mv(*ey); o += [tl(lathe([(.150, -.02), (.155, .02), (.128, .050), (.112, .030)], 20, 'nagagold', cap=False).tint(pal)), tl(lathe([(.116, .02), (.098, .070), (.056, .100), (.001, .110)], 18, 'ceramic', cap=False)), tl(lathe([(.056, .094), (.040, .110), (.001, .118)], 14, 'ceramic', cap=False).tint((.03, .03, .03))), tl(tube([(math.cos(a) * .165, math.sin(a) * .165, .02) for a in np.linspace(0, 2 * np.pi, 21)], .014, 6, 'ceramic').tint((.55, .10, .08)))]
        o += [K.horn(np.array([(e * .50, .80, 1.12), (e * .52, .94, 1.20), (e * .50, 1.12, 1.17), (e * .50, 1.26, 1.24)]), np.array([.030, .048, .044, .010]), 'nagagold', .7, 8).tint(pal), K.horn(np.array([(e * .53, .82, 1.09), (e * .56, .95, 1.155), (e * .54, 1.12, 1.125)]), np.array([.014, .020, .008]), 'ceramic', .8, 6).tint(TEAL)]
        # mane: a wide waved band behind the head
        O = catmull(np.array([(0, 1.02, 1.72), (.32, 1.16, 1.60), (.58, 1.36, 1.20), (.67, 1.45, .72), (.63, 1.40, .28), (.52, 1.26, -.10)]), 10); I = catmull(np.array([(0, .84, 1.52), (.28, .96, 1.42), (.53, 1.10, 1.08), (.61, 1.17, .70), (.59, 1.13, .34), (.50, 1.02, .02)]), 10); n_ = 90 if not st.lod else 40; O, I = resample(O, n_), resample(I, n_); I = I + (O - I) * .30; w = np.abs(np.sin(np.linspace(0, 1, n_) * np.pi * 11)) ** .6; v = np.array([0, .25, .5, .75, 1.]); Q = np.stack([I + (O - I) * (a * (1 + (.20 * w if a == 1 else 0 * w)))[:, None] + np.array([.055 * math.sin(a * math.pi), 0, 0]) for a in v], 1) * [e, 1, 1]; m1 = grid(Q, 'nagagold'); m1 = m1 if (normals(m1)[:, 0] * e).sum() > 0 else m1.flip(); o += [m1.tint(pal * 1.06), m1.mv(-e * .035, .02, 0).flip().tint(pal * .8)]; md = Q[:, 2] + [e * .012, 0, 0]; o += [tube(md, .024, 6, 'ceramic').tint(TEAL), tube(Q[:, 0], .030, 6, 'nagagold').tint(pal), tube(Q[:, 4], .018, 5, 'nagagold').tint(pal * .9)]
        j = np.linspace(6, n_ - 6, 11).astype(int); C = Q[j, 3] * .5 + Q[j, 2] * .5 + [e * .016, 0, 0]; o.append(arr(lathe([(.044, 0), (.036, .014), (.001, .024)], 8, 'glazegem', cap=False).rot('y', e * 74).sc(1, 1.0, 1.35), None, C + [0, .03, 0], None, GEMS[np.array([2, 4, 2, 0])[np.arange(len(j)) % 4]]))
        if not st.lod: j = np.arange(3, n_ - 3, 2); T3 = nz(Q[np.minimum(j + 1, n_ - 1), 4] - Q[j - 1, 4]); D3 = nz(Q[j, 4] - Q[j, 2]); N3 = nz(np.cross(T3, D3)); N3 *= np.sign(N3[:, :1] * e + 1e-9); R = np.stack([np.cross(D3, N3), -N3, D3], -1); R[..., 0] *= np.sign(np.linalg.det(R))[:, None]; o.append(arr(scaleleaf(.13, .052, .022), R, Q[j, 3] * .75 + Q[j, 2] * .25 + N3 * .004, None, pal * np.ones((len(j), 1))))
        # fore leg of small scales and a paw with claws
        o += [K.horn(np.array([(e * .34, 1.40, .52), (e * .43, 1.50, .12), (e * .44, 1.44, -.24), (e * .45, 1.34, -.45)]), np.array([.12, .12, .085, .095]), 'nagagold', .8, 9).tint(pal * .95)] + [K.horn(np.array([(e * (.40 + d), 1.36, -.44), (e * (.42 + d * 1.7), 1.24, -.44), (e * (.42 + d * 1.9), 1.15, -.535)]), np.array([.042, .036, .006]), 'nagagold', .8, 6).tint(pal) for d in (-.06, .0, .06)] + [tube([(e * .54, 1.46, .42), (e * .55, 1.55, .10), (e * .54, 1.48, -.26)], .016, 5, 'ceramic').tint(TEAL)]
    return join(o).mv(0, 0, zp)
import os
# ------------------------------------------------------------------ gate at the head of the stair
_NAME = 'c-noO36xdUwXWBx(-ndkO&}6QkU~MRK@Doe<^p0zqY;xBd!;L-1eG2HC3c{Q3W5d0CXJAYqTZNm12)(zh(QBf71Rr&@ey0p>*>#%-#_<qWQ;e)8;;-qqjuHVd#^Ru-23dk*8F8|ditnvP~p9BeBr-C&qVOR!dqf|AJgjW+hI+1efVP{ctiG0F@BGU-{bcO71oOJy%G(QUQZZ*Jse^hlqm9%CO(VL+>&+1=O=<c$-X4UZ!yKs>QQ)6jPGeWGWpEG3FF6^rWW2ey%;V^G&Rvh|K@z|YSXgp3u1hZiJ!6G9SP&Fnb=<s>A8fT3mr{t<99yKJ}bsInBu-B6`b+2P3(hx{XYAQ7{A`cXZ4U)CA=#9)WrF4UPBUgcfmsoPm1whnAivV8kaE6Huk~3TC-1x@mVJRhTj=e_%AVjl!<+F42L9)cS^R6NfeoFd={U%HT#$tzs5vc&?es}jK^(oG5eole5R>W@|hPGR*3PvOl;$K%Gn3S_;eH7_?-(1%f)yX6WjQmO7<^e`~}nY`m&G<OU;++_xSx&3V#&i2bzw|pg)9mCjQOOPb~aFf6wRCvcC`8YD>aLrVXZ*^(Eoy`r>f6>E5s;+!q#yd8P|WOTy!&#o;{DsD>rs*@neogsE$GNtlvd9QHB2lwT6|Zd@E*$S)38m6wFI<;7vF>7ktcey%m#V;WUl62=x=!<nYBsU=}jsx_QrI>mnH4BP&5)3WrE@KU-p+-*9fu*AkgYsi=uWtN0{Gp(V;^rr21Q?@nSpY_juHc{leO~0-!4(HZdLpRg@l_jBfr8U&btzi%Q{Jrh7cQmwyBkh>~Bi|a@o8Gj2{cqu}@S<sUbxC-%dRLfX+K{x*XEkShor$)fO`a?{<7b-a5BjBEcgEi_(O$IM>IP^0920Fv8&1nQ<3BOcj<n}Kjn4R!`MbRBOp}TW#rWwa+L890nR3Q|W1>xI+p}}d_+cjcmHvGwIO8{(_Dn4bo$T+vHGa0Z$h0s#Xlh?tWLg+LF+MOX3c~`vFuY>F|BC(oW2TM`i%bi{7skX8v9zh~jQ`F=ThJ!egmL|j^$GpHE`6sMzu81v)8=2*obi`Td=`IOsXOCWo9JWu`oxMe{!RH#^*8<AJMD~r*l?%%o)|bQ?~JESD=lVTu)n?E^p$b0dT035n3!HGMZPnfZKCg=lolksAe?BTk5@~P7lgqk`gocYc|pjT=wteNpT@`w!t(qA#Wb<KCO2P<&o>dT#BF2I8DCzQuh=DqU#L3cBdWfQ--*8$ooz298u4$=KGr0f|8LHiWNZ#CIOE@ZKVRdMar$`189&#=SY^z9k#)uwn20%I@6m9F7@uh(XOX*po^i(8n223s`23tRexQkXC2sdm-7dzz4!3LklLw~Mobfg$Vu)D!zIK}!f8NAcVoc2_I^!pq7)y+)8&b~rP!pfUXHKup6XOl0_e!^i&q}w3O(xof_BpHIjDPa|t%^(Hb7;jG-&(#^aY=k0lXk|}HQcIpq&=U`IO9W2v?J~LZPppT(L}q@J{RYl@t!8)n>fE9?~H$KKi7COeUP3j#;-AP{<Ooj#aqPqKojT5`Ce0V#_QEvG!7Y$-`1V+F(&$z{(U?+<I_#FBkegm<%|z8G2R$=KdIg<#<x^%*1kE0Sw(03L=&IIXFd^}@o6SLi_e^sa>fUnXbalplAJTXzlk^?9*Q+*{8>|s|MfX%{8rNz+g6n3Bs?c<H!=Rn15cEk@uN)S3-ZRAvNJx&L|!02JlEiipI{;{kRPUIo$+F3PFQaH<`~|}IpcqYEnko~IyXAw_vGjNFy8kp&KBeM6lVW0-rue|<G(STV{JN1ifr3Ww_BS&Aw`~TcMG$_CDx{Mq{y>Fi|JT9HrjT0&KW<+#Moer>@3|R#@CvNA!6x<nzQ>&iXmd@>$<c1O^Q)sbz9mQpKPLUXqP|dobkCPayq$vL*+&>KHtRHV+@|1u=|Y~dyK&o)6VWUYRoWpn)A-?{#ktHrpgUs{0<YbOAPN>b;j97?9#r&iq3d{6EQ?Am21xUrzT>WcApcR@hK)^nsz@o<&2+ZB5#sE56w8^ITNu?fAq;Y<K0cP5pA_JVRt{KVbXO8Ul;nB7#qa>#+oz!l!;?4OOdY&J4_tw94Yd3VX}#1Jy(i+T{zXmu^uW#zAj`;9BUsb@^zuf#28>Kyqz%qxQU!g?!BZiOYA;NF->e=S9HdkO~fKGSu8o@ubYT<V*aV%jNfY_)`|IBQqK4lCUP{ndQHaJeU@@Gxw;|e>^@6lgE2BP=Zv3b;vC+VBIABcMd{jv@oU2tQ&GAm;cLQn6JwsS-=*k`-%+?mW1g}9Zq*qdWa2u?_4Lq`GyZ9~MmcMZ6#1Gk&_s?S*F9dEDaH>ok;}+w&o(&Yzc7)@$Z1ou&iFT(naWw@uDu(b@w@UfwGZ|+q3rBFQ)8a7zau?Ej9-=LQPaH%M<;fP;WLZQcz+XPm9g2S>Wt5=%utLHtFwbMKE*_g607H=obl6AzRw+rBLAm}7$sJJo^!^#n;2tDrN}eFEhhSyzJ4oV_Zi_5YtzT28R0T($7dz`ENj0h(v0w$wHNKScjJt(zg=s3l&=nZnCNf%y<2g*7{9GBU2#wRUte^_N1NzB_IE+a8SibP-D&@^WoLYViMSztwp5+*Q%&S?^7*`)GagLji;Yrbe7f=ld83rD`*e*r#@))`jNfBoyfN<PrkwF{CgO}X8r9&8A8jJeXs@nWXMAU7y2cyhZdA@0Kh;G1(WWouo$*C^KWEOpr94gSK26sru2aRjv->o)HErHhbatPnHlnTGuR6O=QybA%x7D28rzxI@tAC}P@s%d>8u@Kx!P$M9@(%fDUB=mcn(_|$C!2G2pQh^{*TIV_&iMb>d2#*YIygA(jK9$^P1irJgIDC8@vrQ&h@tDHsR`p#f5=lCOV0Q!Ch`>ds+2Ik!$cpilp^C()yH$C$oN$C*(fP8K2_tHaox4*jL)gKzL2IQj86%B*m-mAmn4iIXsX#cbM8aa&Ui;tH#=|6{i?h(evD~P>xYq2<SC)I>00Z9byDOhq1E)H^#Og6%|)IP)@P^ukjLhxCyVj1CdPITDe~m7i-}{sM2b8)9AtXbVv(3E*PZc|CeC4~6nS#k)5LX`>u=YLGya|ZoO8QMiaa?SYvMY=_2SUfq=YAhkHRFyZhup^nzQ?)@Q$?!W1)M|8ULy<Da^Mqz*zX8>WnWpF_t*)x%G)+yv4*=;_qK5IOB6oj3xg5>Z&t-l8IwsOx<2{#?OQ8dcbwz?4mP%qKVkOUWz<1Tw)?8k{f?ja(17n7<$_DWW^c3$wV$Arxk0?_;wS0Kwnhr&iE51t~XqF<^^Ybnu#&6Qi?n=w3@gMaXq>y<%|zDF*fE(ktc@BOyopz<M|EF?h_ST#MmuqXZ&&#xssgu)2y@mL|xCgt{sze#`iZd_C`sOtvyX#&$zDrJz@M&6S<WfyDIPOK2g_2u8$Apobfx7zu|A+Oc-Yy*AlKNTWS-;?i1A3MJe(GZR6ZH$D7m6?h};z82^Q`v-<?)KF0s{250vP%6*Lg#=Nup1m$AJf93n}V)yaN#f<+E8E5zL%EgTTyR**j;}z4y_HzYi{1y{2dc71GAFtfHQHnf1ykuewFczj(o$-Mt+NdZ+#>Xq>R!Wia@rtdvQe=F*`hJuY86U4UrEOc&SBl-Q)G=+8B3~I^HgOH$T2M~d{YqVHx#l*Po!zh07-Ovct>Wx{rE)wuzp3hse{Vl;u>5qW6#2@KHIXaHnIkIB_>m@ZBDwL5v@_n#MD8O8PRKjsCz*Jb$}`oq#Vf@4y(XTY@*MRaDQA3{iE9Jbh~~mLF@BthKBljqO4xmzawR#lN6{HC+Ry1r`gDBN*?pXHD7kcN!uVq*?jg9B_#*9$zi1-Ylk<O?adsc4YZce5^%-Y;sflY9*Q~~zGyZ;docfHutCYry@qe1QR&mYRyX=g!joe2Ltko|U<10+`F@3$P?CgHIaxS^|tdcW+sEJ%gPCKu`89&NI&LVep%sS&=XD(N+A?K{jJL3!U{#ktHuS;XZ?qkA~QcIX-&cFFwKL3ISXZJDT+J=_!J9GZcKG@fuS!ee#;h1boIM$edvp@Fxbl%y0O!y$*68^`Wf75ofRj0BuzTJ+2m?pOOt2*Pw${39$#?+S5Wn%nQ6Mw_s?pb!m*+vWzO9vD$72}n{rOGMfmK%!B_+S$;L@a$&b;chzaZTmgI=|+OH=D>E<d9Xt8ULM$+(8bxHRX(-Wg>TwLq_ME@k2~^Bsu@(gz;7rIfdNv$FwuvVj`E3)4r-XyI-n%2)~zTR(|(9->jVOxxHC=-1B*}?p^#IrdfI1^Lev!x99L?<!jH|&5BWC_3^SZ-rw}5#Wb-U!e}wRp*~t;k1_aV+8KY@#MomD?wfITAFXrd++WK%<BLs<89sM)eUuo#Khf$$+^2BgyQwltF-<(rFFCu9QXCV*OB$TrM=5rR+q1IH?xPg1#A+e$>^@34i`@0M!bmYb$3$!qV+Rx?j|?^YIXRcyJG$bG_cf8z$?cCMjNf1))`|K3s*y*Avi+RgM-CiYb;bvnh|!Ov$Rop(Ci;NB2qE&wu(3W;xt^RqEbWZ<FwqC}MN`HZ|K5JiHGpfu<h(OJ$V4m>llP}bh}}mh*OT*G3d6;CKNDl@1}XCJaIT4Seng6l4_8bR+aJ}O-G^(8t&$=S4|kXtW4B6?hlk;&*>+6#OOc0%+f2&!rVSZq`~efWo}Aw<=ZtU74%b*6Ek(BTGm(SHIlGoG7UOG57b_-+jmHYk?iZ`i=)23S&h8g0)`|HybI$nuoPQRd*{*z%7=NR5QP^Og^-1BP@Rn(w{r&H&7lm6)?^G@cTPqiaH744<MT&f3=x-waMoW<|49A&hU)uTOnzQ?bijQGZ<O{<ACi<H;os}>?#zZ@AkRo3gmYZlt+Ou6Q@`Yhr_Cm$eWGV86VMyN3fpht!a)B6s%|zZI|GZc}U+jLq@-q2(Va*vIgY1}QNs;mM6$iw_pA*Ixn*LJ1C_Gg^FWhK4sCGd(x^`apSt9tD+PPx9lZif{FFq?c<FA_N5Bg<U)ft~<Vq7u4dS;yQdiq@LkNv(-|E(DRor!bi-2YW^#-BHlPsytvrk(NsGVxh_<^dUJ_undRh@bCDXN&Q7Onerf`FZ6xVtloUz9$C$Pt6&B+C<yYhS#Q@@yku@n`8JOVf--@`(R%?OTSS}6WjmD{aTD)Z=$_uw{Hr+65}tK$lc`dKb4&ELrk<I?YW}rjL$TY)5+}*HaO!)n#k$o_K{g<{Hx5bl+(%WZ5o~NJM+I%JP}tfm(LR8{Y>-+{qkDf8J}Vz4v2>VwP9j>R}<|;yX{OEf5t?d5pT=V&hEp)6}Aud^-B3nF+Sf!TYMu$KGVKOovD7JzrLtA<IkFCixpDjGwu75|IG)cO@&{I@#jta&3mS|E6(^cCjO??bbHkqpKhWpu27r&GW^B*kAB>kbH*Pq(NFZ({iQR+_`xRngMN9a!5QykqCe=DQCVmF%gh<-5Bg=7MrV9M{tU$p`};%A8Nb>@o_$O@J>k>syXNUSPtJEk!uV<v*PBPA$ft+dCi3#-QsmR^yXNUSf7)SQ!uT{3{Y}50Tyw_Tn&@x(y__)qf{8K1*ts$7j9+0Q4v2^Q6UJ{dF_sup?<I^sn)ZF1EDcE*9}*5Uot!B0;U@ZEg!*ELVv87iwd{;9G12$Lz?&6ke3glQYEgd;QQz#ZJ{qF_Sd*t;hA6&>&+iI@#Q4W1;*0qFs^W}qH4$IL=Oa~T{5}(H!MXo2?TlY(qR;5N^#y15K{`H;^NotL`yllVeROlx*?o}OfS6obI#rBMF>!vx<cbDo{8|&|N=%N<I^)NfIB#OIZKE^(LH<<b1@gl`>dyE$6MaVCy_<H%A5Qx=erH4d6tVj$;l0vn;j_}oVUy{^@+qOEjGwH2qQ72G7{AvP`@X5>j5nGNPh#Mdgz=+I#9~>Bd~#T8qOEE3->04NNhZejMk(^i;UUv<J64W)Q~e|{{#O(Co!oz>f-}xG&W+!@H(`9NiF0^e8kq3FaG!~DXp$li40#iMzg`-U@Bka%1Jw6#NRjaY>ie6e$OCK~4^WH}tN&YYb|0V^C02J<oZSZ~Mv2u&tIqBNbk3Y(DnuS&*Ng#*En;k0sh=3X+C;z7zdIAg*P1w1j`_`svwJ`7d#4n+U--~OpOvM^{lfDmVwV_xxWO5}-bCyY!_8S|{CE?wOANPbbjG*k`>F4Vf!4G$J|hvlF#R85e5Q$ga}0%=GrroyIdkrRE}bC8XPD^ACMhz0f?||dJvCwX6Lb!o%OefW_zfn`fpfVu>x`dZ;v6`aT^pV8kMbwzSUKjo>EqSk^!s;(<HY!f$l8~7{<`9fZ#L22^!p=KXMC}V<2zM~d|Wuvr1&=7Rd>e6n21;6c2mLG-S_=nqR4C`4v2@hE6(^c$uWJMC^FlKZ{qy+s<XQv>m!LGvyFbDzdoxSE5@HOJ)a!Iw}rl9_r8i(;<i|F#$Pv0Pd@YEs<V4voipdYu<q>MSKq1lZq=M~cJHg}I@kBP3FB;IA4Tbygz;m-7E@9BMZ&)b+fDQVeQ|Ql89&@aoDpva){YjtAFXXCOOcP(wr7&I{jzeD7=O;Re|c!=Q9d&4VdA@1i_|CKK4E}~SSRL}m7LxCsC{YYk895ON)zp}P>PKA(R|inQe?c3#sFjC;Ra{-KKc%}L5kcbJZNHUFh-iQ&hCBm-Hh*O?Q)U(gpcg!j2XsGyGCdCK0mbk#?ldD{1p@JPWzV<#&?+bZnjX0j31#~NzP1#$VY^?>qqE24BusXW}NY0qOE&Khb4Si*u}(WEtDc37A`Z<uk>U8T5qv?Z}q`4DRS>{g^9L%Sc=>`Ofk_$%~Isv;cydeL7TK|jNChH%J<edVZ3}@I8=<UH4!(&&*v3q{8ba<gz@rV)fvCR#PbfGdpsQu5xXCv_msQ?csF63ZR~@6eOWkIjIT4%HyfqM2ZxtTTx+@JzE*a2KUl}avHh#!jK6N;m^iivs?PXLCStus>XmS>(A&g5HcF9ug_ljl1hG+0*u7WSyS^|Clp^;EdzpxJVt!<B#t$$N(;KA7y+W&r*d>PB<s$bA>$APW<HalVUSoUF8GqCCiRO``$i1}f+0+$!-|<<>8Q*03LUYPd<X+mQ=Uk>6iwBC`57c`U_IFRhINNw`#q+CqDQEWs^?rr@Eln6_8!=66FQ^?L#z&jT5#)*o>dx*5DAtMj!)raoc%zB7rp+rQXZ)Wg#u8&{@3J$_HojBw-D*{#hZtXAV$3X)BKHWRO?;=~yVa8wXZ$u3->LX+HL>c94>2*u9+o2a2;)qQ`JPhb9-*4<p|RI2MeY#}FfsNRgY6n4_Xz9qJ#=oIOQ-UFVtjjPKeYvIa#+pTeLv+Oa#1Qo-Y@)jeLsy2#>lH>XMBl?m?pNjl)8)YS554LeeGFx#@WW$Xptg!54}vp?glAx_prc3>=MK6a*?}-wb|}!YubEi$r&GIqU~tI6%Ee#SQBkTTaC^-<2_BZ5pC7B(HVau-(6#jvDO@%-McHch_U7MCb4@{m}gp^DDooHVEdb9DRNUd%XGCJ>ryFlQ@9@4v96FJH-)*T<2h$3a#J|Tw9Sr{V{Y3Rxhd?(H>pkgoB9=;-J6ul$Y~!}oblBr+IqR^fsC_zliGTlX=~Qmy-D{g+@DOyIlDJ0XAP7hH-(>=IF=TvTf*JKU=#b?AVuyL{$^sI^mV&j<Zj`!Y&U%;Y?1a&c;7I<MC=m7eQVC{`|93;dyH)f<4>7lpWRY-cHdXuQTeXADea7}FcIsoN|E;s^G)O+a?u?%XZ*aH{|$fpRl2L#y{pDBW4UK0a#wBRTE#VMd%+oh!NfI&Yt6k?XZ&gt=ghf}Ejzn+)iJ#)MeeF?oHOU%Sa){ss=gU0MeeF?#0oKUY@v(Ty^C@mIq;c;-Mi>mIp&WN#@R-WBiBu?I=gq#IdCrbB#g6-w!1@$+{Nx?yXaUswt@A?co)Sev3h^T*}aQmlvv%8b$0Kfm>@R#*Y*+PZA|Qgechfg&Ngy4IecZMv)H|}#tdWU{e*G0k%Jh|6HCtcNE5L|jNMds##>B_l3ejn!uZ`Lat--nU~qQttlU8kxh!G)91}T?d@-ZJ8Nb{_%n@TfGm-Jm%6;UKqq5F;4->hMJhD0OjITA3o0dwEJBOQ1<fau;<j!HfiQF_=irhI2Hj$giQEeL|cMf0K=X1^A8nJ76FEPHRw3l*3ixhdUaE6H-u|bNwS9sDyjv!aG%SGNRe3kXj;xpToe<sG?DE&-*Gg0c4aHlZB#8`S&ii~$s-_S=Z>dx++)Ccs%nBeT*NqsOwirgu*m}u*xq{yAZ{wCUbvlO{gSYu+0F{ZW@I*Q#pYAi8!7FC_yJF0J%N*xl$JE(6~NRjal>YLG0WW0m=hCXWB7#Z)NTtH6fTX4n?G|_ewrO0>(#rjQB<PPC-6KzKuK9sO~2gUk8DKg$cZA#l-mauyVwdo8gGTuSCfSmBBj59vpL|Y#vMaDZQN02KvCycK_)(4xV$an|EA~AVs;m2b9bQ3v+95ScojJG!tqr~c48E5<n6ERAxw#hl;UuJ)-7$sJ}EA1i1-!ajbOQqct-aXuCVjt{lcFh_8k%>NDAw}Lj%rnu)qov5Zhf_>k%ekgsnsavFU42gsv~7&Md-yEByN-!t+iAzZ`O^-g3%iN&(@ewx@i4vQjE^*N+#LU(62`AL5eLM>gLP+ok%|7M-<yLoewK;;rr)n?aK<k;ah{y-g9+nvO|(1h|M!eD{#O%mKs+3mb;f&`XcyXNWWxAKCi;o~%IBQ%9rknLgE-lmcgEM6XfN8WO`|iu!+y?qU|h_rw-@8%Oq?_4zC2-^ZHx!T#o*wKA7r8}nx)9?wT-r>&95#w<D*Qp^`E53?X``zqYbZbaK^`)XuAic$nCX_HlnSL&pP8hO|;QSDRO&lqb+EYZFy(>4HIoao3v?+++N$rFXWm21!w#q6R|Z~irik?80U=l<r!!EP7{6ncPVmvZDX7>-nV6)@i$ELC4HLDMQ*Qc+<$N%a!kFg*uAa#j6Qmx?u=hyqHpMn(ZLx%*re;RU6=RCIO7kc+iKi0ey^=L;~h<$Gv_$6&_;|OV&dF5mvtFue36NB;Fz;HXZ+1<8y(XFQsg$_Dig;vT8i8z^fs|?j$vla8ULAy>mt|3mE}e;-rvMAacm<Bc`@GG#4&MfZ)BYDRujj>v1M}3`1)*KF-lC{UCN5_aVBDs*t@^M8J}z-=7_Nivd;KnCSr?NYG`!EH|DcCCXVg5g$6Nxq={qV*q+Zg<M*04CXTI`b;dWDXd~L{+~ABKZDNiTbESF~Q(`=rcs|1Oka-Ear}SKg=P>O{kyBxd{hT(XZ67E*yQeg-h50R`D$edH&8cE;RrjhhUa_AucZxYw+p5m^N)xe54DVNWc2DX1KhFVDA#y6bW7~Kh$Md)6g0p){b90%adq~RJJ*DS6JkME_uzO0+m3WTSu_1CQY`32?|Au)uXQrLqQyLqLkv17;_mr+rT&G6moZVA;Z^!$)4GFuaH2;QqIFs_u?%t-f?O)1%{<K5)x_{QFMC_0KHk!B(<9_Vff-`=niSG&iy}%j2-NgMF_i0nA&iGIhF->gWQ3_&wf{B<Wwih=z<5!!AX<~a=))_z2L`)Og-{+n2_e_j!#`u!DGd|PA7-lSAQgg<8n~0%NQc$~}DFwCBBq``T{d|LBx~CKruf%P8JATgD&pjyqh{NvHpmX+f4~oBSQc!Gpj0MHbAyQCG5E~us-08m!QqUM<to=IF>qjTv-^96bj;-~2o%7+mE~wS(jBUpFnFVLOpNX-}7+;xj#vd>-wi)9)v(ETd6MaJ;%`MgH^auTNXG5({AJ7*=v$Z<yPW$i7*K|xA+lis3{juNvg_`!kzLsZd`dmJLoBi!is$bSSRzI(2Ogrme*1xTPUf)*tfAjNws{a(@^~yiBjo+!%o$>eUzK!46r}}ZiAJ?mukF~8LMgF+Hx$fKeoqehwC5(ThZ51gp?%RH3zmu<S6}xZMwl7Q{*PY$B>Ua6fF4Ygk_>WEeE}vPgJL6y1eOni4bHbbL?>1{&Rf@dX{%*7O%`xm!b$0i^>5?ci+c+kU?bEumd-7R{B7a)<&+^ZCH(~r;{f+;AWZbv$J6)>l6JBrqw%)f%k=I+l`L-_7x`fx&+nd-{l_IaJe^&Qx{7%>EDzW=2ZR2-pb!T_q)-@6TuKk;c2V#x**{pbYSNr-*`|`gbmWWMakNDu6IL`Ju&Q)rwPxaSZ)sOVekCL{gU+8oCkugD@;$E0{ZOngSo*HxLnLp3`dgl52df6GO!9x8V>Kai)f%V6%KVm)(b5eMZ&pU74NAV1t=ecY2J$g6gKgJc;ZN6tQN0YUc)aamg5%o`QRE>^i%?D>)4{IZsAIp0|-lg#TnP*Ad8*+a_E?}H8&dI}kH{cy3^ShXb$9e(Q3b2-dbqw8;^}p1Zp}r8cny4MY`fAo`F~^8GH_TJuoj&i|c*f83>izYcU^nG=as~G#8}warxYmwRgM@la)OQ)G8YIn{<IcJz)_ySmm-nH(E8_V&&&s$b=KhOZNA4kaah>7267N=-zs5X6)<&={f^`$D)3_{I(@YH=>L*cuirN^gA7_0U^QM?n#5@e<Ebu;&cN;v9Z_#s*-E{pT7jnPE_j#VR57WCYuVuvd8SXvF=j2OrIM*(o74ZChq2BxS)jR{{*YFON_Z8fqaNXeg!F(Lnr?A$S`bJ)xYnf^rQCEu^NYp~1ZUt)!SX;olMb`Gkx%bS=XKp!jd6*N)yjkY0GS`XuOJg**VPD-pbG_mE!nKt9cAh6L)O)M*wN98d*3_k;4i<H9sLw(z4b~^HPJuO!tiNDhujcgDj?gpZ^OEP3Jm2P>4ez!5{r>5ikIDR9=ISyZFRyt+`|7(t_vl>rxIS@T!FO!l$unP(`KGLkVNDEcW>}YVNwRL8nn~2rqQ)3CQm7Zex=H5JF^7zKJ<Mt0{W0&pc>gj&&(C(#{R-DL?x$PyY-G6BJX33j+F{fsqRs>BFj$YldOOxoF^``41H41!y%5iw`Hsi;2CmUuC%NBX4mE4ISkFwo9O{KpBZ^udtodN=2W$IS@5)^MA)06H_X*7BVqPw5Fj$Z1>-XoVehhV-sEbA&C+f&hV}mt}%u{DB2J<jjvrKIoY8_D@joMw*@S$D+>s^>Lf1Kvb`#mD}qC7)k{^moPKj!y~+`IC9kN5n{k!Gz3>vyRKLVY-DD^XK}wOp)IV16_20C``)y8_-TFt?6*$jpsqtvR(;sMSTSHtGaXYk@VA%w1+)+stI{4|AB9-^AQY=H{}#fi*a+_hT*Ty-8gJ)|auSg*n&E!{lAaL&^Og^W<4y$69l0B2mAM`d!pvVGRyzaaeb$HP`mp2WT$6-?veZjQ7U8Gp0@%>*{#F%Q|uD0a4G1I&{=aqwWy38(3q+dWYd!?~u~>2Hp{GPwop@%S<f{>ZDO;iunMnN2l%(b*!kHM?E#_8&M;IwM?w5xI^nIQu^M)oPw;@75cqC--GyW&pUbE$MY_W_anR;;XMlPl$gg-*8H#2HUF7)1+3>_?GiOss8>Xtv~5W(KWbV%r8+DZYK|=P*O+(2dnvwWaPP}H7itYq^Mm?7)C;5b9W{Wc*}ytM=IQb-h5KgipZPAq+yv%mF&~=w_^g*;&iFLV-|ee+N4#g@9SiTFS)ajL8`hVy_L_ButO?`$;L7CwoHaVE$EQ9HHJ_-tMr|DGuu-FjIy$W1WIi$PM!3J{KA-m@%%NZ|8S}Q8*Uy>_);BQsewF6g_R~BN-a+!-<Pp6$AF1_1Pbce~SOd!XIKI19lJ6m`>0r$#^$)1iMIAwE%26ALwP36XV=XZ2=~;_(oYsB#cR9X0^PGZtm&|)-eFf{iSgXi7RcdBX!-QIL)Jvoe6g5<+9l;!M=7KYSn0cu8X};#cdKWl9dH>d;cXB>|mG6*z_n}4~^C~o_qPR%wOPT*b-397pQP+$bjMNRJju$mgShL6ap>wr<D5d8D%%Rwle79l^7IiA97ennRYRyqAk@`{84PosmbHaH)$M-V6pYi>a`7zA<V~#y*IapuAI)v4lE8bV{9eH=hdpqVlu(pSFV60_k-9BqqS!c*I48H5_NS@hk)^pCzdT+!#9o`f0Y?x<dJSXFs8qd^ukIOq5o^SJ<^rYk&;Zb_t+F9?Tcvm!7?}|F;*&NU1c!tL_eBKZ9u7~I5Jg=RbJd>QE=f0iw{)=}|^Ysp@gPwiz+;gCwlXlkoG~St=qjzQ<^emO<s5j}kYiGR=<{jMKdI#4*&q8?)I#JK9JL|n3@4jx<yRQy<*2r^4o=Ng9g!kIKqvAaP&%JpT&a->wl`v<Hd0WgWVJ;tYVVU#HJVNFN@lJ|o=**R1p2SAYt2jb)&6rQNL-WacX?`Aa^O`i5?_|w^W}frWn&*6i<~K68@n+419Hcq?%s0PJ^UVinz9e%c-_X3<L7M;0JoT-br#?XQFPVF}UUM}EX)OWs+dtO)_5qrs&m4Z{^t0ZGwNb1qTBvnJ!?gZ|^*5{+rnU|BE?6r}EhOrSQG<`VO{^bhtrzQNSkuaS){R>KI#snts4ucZ^+m2!%>e2JELDAh8&p4x8d8s|hSUtzDxj7DwGF5}Mg1&lG*KgldIr=`pvD3<7pP@LJuYfNQHzE;3)EzwW&<@GsDVWtFKS3p!-l#I)F7b#z(&<8xK4GosQtA=wX>$H#soDes7XOBF6xF+vx-_h)S;lJEA?fm<x6d1>LFA6m^#GN%cX`a^<Sw2OU+nn>`qN;4O8Ej8oSg$rnWNmmZ^_S9banFQbU%Sx75d7medud7Vc3=?c5%!wfmxK98<^mIMp#;Wp~|eLe~D<J9JFc*6zFa6Ymzfh2Hl64))(ZHeU8K?rdyVzyIgIUH?D-Y7D#B=*yb_Ul$Z^wE'
def templename(st, h, m='palegold', d=.012):
    """name of the temple as it stands on the board over the gate (Leelawadee, traced), raised letters, body height h, centred in x, foot of the letters on z=0, front to -y"""
    import zlib, base64
    a = np.frombuffer(zlib.decompress(base64.b85decode(_NAME)), '<i2').astype(float); nt, nl, nn = (int(x) for x in a[:3]); k = h / 160.; T_ = a[3:3 + nt * 6].reshape(nt, 3, 2) * k; L = a[3 + nt * 6:3 + nt * 6 + nl * 2].reshape(-1, 2) * k; N_ = a[3 + nt * 6 + nl * 2:].astype(int)
    V = np.stack([T_[..., 0], np.full(T_.shape[:2], -d), T_[..., 1]], -1).reshape(-1, 3); f = np.arange(len(V)).reshape(-1, 3); c = np.cross(V[f[:, 1]] - V[f[:, 0]], V[f[:, 2]] - V[f[:, 0]])[:, 1]; f[c > 0] = f[c > 0][:, ::-1]; o = Part(V, np.c_[f, np.full(len(f), -1)], m=np.full(len(f), mid(m)), uv=V[np.c_[f, f[:, 2]]][..., [0, 2]])
    if st.lod: return o
    Q = []; i = 0
    for n in N_:
        A = L[i:i + n]; B = np.roll(A, -1, 0); i += n; Q.append(np.stack([np.c_[A[:, 0], 0 * A[:, 0] - d, A[:, 1]], np.c_[B[:, 0], 0 * B[:, 0] - d, B[:, 1]], np.c_[B[:, 0], 0 * B[:, 0], B[:, 1]], np.c_[A[:, 0], 0 * A[:, 0], A[:, 1]]], 1))
    W = np.concatenate(Q).reshape(-1, 3); g = np.arange(len(W)).reshape(-1, 4); s = Part(W, g, m=np.full(len(g), mid(m)), uv=W[g][..., [0, 2]])
    return o + s + s.flip()                                                       # edges seen from both sides: the loops of holes turn the other way
def gatebarge(st, cv, k=.68, w=.24, au=(1, 1, 1), seed=0):
    q = glassbarge(st, cv / k, w, False, au, seed, False); return (q + crest(st, cv / k, .125, .21, .135, 'palegold', au, .045, .035, seed) + crest(st, cv / k, .19, .12, .10, 'palegold', np.array(au) * .8, .035, .06, seed + 3)).sc(k)
def sideporch(st, AU, WT):
    """white porch beside the gate: four square piers with golden, red filled lotus corners, on every side an ogee gable with a border of flames and a carved red and gold field, a second smaller storey of gables, a golden bell and an open spire of small parasols; centre x=y=0, stands on z=0, 1.55 m square"""
    lod = st.lod; o = []; r = .60; hp = 2.36; RG = st.pick((1., .98, .92), (.55, .50, .44), 1)
    pier_ = pstack(rectp(.165, .165), [(.05, 0), (.05, .14), (.03, .17), (.035, .24), (.0, .30), (0, .78), (.02, .81), (.02, .87), (0, .90), (0, hp - .60), (.02, hp - .57), (.02, hp - .52), (0, hp - .49), (0, hp - .24), (.04, hp - .20), (.04, hp - .15), (.085, hp - .10), (.085, hp - .04), (.12, hp)], 'limeclean', b=.02, r=.008); pier_ = pier_.tint(WT)
    tri = lambda w, h, up: panel([(-w / 2, 0), (0, -h), (w / 2, 0)] if not up else [(-w / 2, 0), (w / 2, 0), (0, h)], 'goldred', .22, .035).tint(RG)
    if lod < 2: pier_ = join([pier_] + [q.mv(0, -.170, 0).rot('z', a) for a in (0, 90, 180, 270) for q in (tri(.30, .24, False).mv(0, 0, hp - .245), tri(.30, .26, True).mv(0, 0, .91), box(.33, .03, .035, .006, 'palegold').tint(AU).mv(0, -.012, hp - .545), box(.35, .03, .04, .006, 'palegold').tint(AU).mv(0, -.02, .84), box(.42, .03, .045, .006, 'palegold').tint(AU).mv(0, -.05, hp - .175), box(.50, .03, .05, .006, 'palegold').tint(AU).mv(0, -.095, hp - .07))])
    o += [pier_.mv(x * r, y * r, 0) for x in (-1, 1) for y in (-1, 1)] + [box(1.32, 1.32, .07, .01, 'limeclean', True).tint(np.array(WT) * .9).mv(0, 0, hp + .02)]
    for a in (0, 90, 180, 270):                                                   # lower and upper gables
        A = archcurve(.70, hp + .02, hp + 1.02, st.n(12, 6)); F = np.r_[A[:-1], (A * [-1, 1])[::-1]]; I = np.r_[archcurve(.40, hp - .06, hp + .22, 7)[:-1], (archcurve(.40, hp - .06, hp + .22, 7) * [-1, 1])[::-1]]
        B = archcurve(.42, 0, .60, st.n(10, 5)); G = np.r_[B[:-1], (B * [-1, 1])[::-1]]
        o += [prism(F, .20, .012, 'limeclean').tint(WT).mv(0, -.76, 0).rot('z', a), panel(F * [.80, 1] + [0, (1 - 1) + .02], 'goldred', .40, .05).sc(1, 1, .84).mv(0, -.862, (hp + .04) * .16).tint(RG).rot('z', a), flameborder(st, .70, hp + .02, hp + 1.02, .07, 'palegold', .17, -.86, a).tint(AU).rot('z', a), box(1.62, .10, .07, .01, 'palegold').tint(AU).mv(0, -.80, hp + .01).rot('z', a)]
        o += [prism(G, .14, .01, 'limeclean').tint(WT).mv(0, -.44, hp + .98).rot('z', a), panel(G * .78 + [0, .03], 'goldred', .24, .04).tint(RG).mv(0, -.512, hp + .98).rot('z', a), flameborder(st, .42, hp + .98, hp + 1.58, .05, 'palegold', .115, -.51, a + 7).tint(AU).rot('z', a)]
        if lod < 2: o.append(cuspboard(st, .86, .22, [(0, .34, .11)], .40, 'goldcarve', .05, 'palegold', AU, AU, crown=.40, sw=.09, er=.012, buds=False).mv(0, -r - .02, hp + .0).rot('z', a))
    q = rectp(.5, .5); o += [pstack(q, [(.18, hp + .06), (.18, hp + .28), (.12, hp + .34), (.12, hp + .42), (-.02, hp + .50), (-.05, hp + .94), (-.02, hp + .97), (-.02, hp + 1.02), (-.10, hp + 1.06), (-.14, hp + 1.42), (-.10, hp + 1.45), (-.10, hp + 1.50), (-.17, hp + 1.54)], 'limeclean', b=.05, r=.01).tint(WT)]
    z = hp + 1.52; o += [pstack(rectp(.32, .32), [(.05, z), (.06, z + .05), (.02, z + .08), (.0, z + .11), (-.02, z + .22), (-.07, z + .36), (-.13, z + .47), (-.15, z + .56), (-.11, z + .60), (-.11, z + .64), (-.18, z + .68)], 'palegold', b=.03, r=.008).tint(AU)]; z += .66; n = st.n(16, 7); R = [.20, .165, .135, .108, .084, .062, .044]
    for i, rr in enumerate(R):
        o.append(lathe([(rr * .52, z + .10), (rr * .80, z + .055), (rr, z), (rr * .97, z - .012), (rr * .5, z + .05)], n, 'palegold', cap=False).tint(AU))
        if not lod: m_ = max(7, 16 - i); a = np.arange(m_) * 360 / m_; lf = K.leaf(.055 - i * .004, .045 - i * .003, .006, 'palegold', 0, .7, 4); o += [arr(lf.rot('x', 14), rots('z', a + 90), np.c_[np.cos(np.radians(a)) * rr, np.sin(np.radians(a)) * rr, np.full(m_, z + .004)]).tint(AU), arr(flatleaf(.045, .030, 'palegold'), rots('z', a + 90), np.c_[np.cos(np.radians(a)) * rr, np.sin(np.radians(a)) * rr, np.full(m_, z)]).tint(np.array(AU) * .9)]
        z += .125 - i * .006
    o += [cyl(.030, .012, z - hp - 2.0, 7, 0, 'palegold').tint(AU).mv(0, 0, hp + 2.1), lathe([(.010, z), (.032, z + .05), (.022, z + .11), (.008, z + .16), (.018, z + .22), (.004, z + .34)], n, 'palegold', cap=False).tint(AU)]
    return join(o)
@asset('DoiSuthep_StairGate', 'Doi Suthep', 'ซุ้มประตูวัดพระธาตุดอยสุเทพ ปลายบันไดนาค')
def stairgate(st):
    """Read from photographs (Commons: Doi Suthep Thailand; Entree de Wat Phra That Doi Suthep au sommet de l'escalier monumental aux nagas; Doi Sutep Staris - panoramio):
    1 at the head of the stair a white square portal, opening 2.9 m wide, two more steps in it; on both sides a flat golden pilaster with scrolls, outside of it a white one.
    2 across the opening under the lintel a dark slate board with the name of the temple in golden letters; behind it a bright red ceiling, red beams with brown fields between them.
    3 white stepped cornice, on it a white balustrade with flat golden balusters, on its posts white ball lamps.
    4 on top an open timber hall: golden square posts, the middle bay higher than those beside it, golden cusped boards in the bays, golden gable field; golden brackets under the eaves.
    5 its front gable has two golden naga bargeboards one behind the other, each of an upper roof and a skirt; behind it the ridge runs from left to right with stepped roofs of dark red tiles and more finials.
    6 left and right a white porch on square piers: ogee gables with flames of gold round a red and gold field, above them a smaller storey, golden bell, open spire.
    7 between portal and porch a narrow white wall with a falling, golden edge. (The lions on their pedestals, the two mirror poles of 2023 and the notice of a donor on the board are left out.)"""
    lod = st.lod; o = []; AU = np.array(st.pick((1.0, .97, .90), (.56, .52, .45), 1)) * np.ones(3); WT = np.array(st.pick((1., 1., 1.), (.80, .80, .75), 1)) * np.ones(3); RD = np.array(st.pick((.62, .10, .08), (.34, .13, .11), 1)) * np.ones(3); BR = np.array(st.pick((1.10, .13, .09), (.46, .13, .10), 1)) * np.ones(3); RG = np.array(st.pick((1., .98, .92), (.55, .50, .44), 1)) * np.ones(3)
    zf = .30; zc = 3.20; zd = 3.62; y0, y1 = 1.95, 5.65; ym = (y0 + y1) / 2; dy = y1 - y0; w0, w1 = 1.46, 2.12
    # floor and steps, portal walls, lintels
    o += [box(2 * w1 + .10, dy + .10, zf - .03, .01, 'greygranite', True).tint((.96, .95, .92)).mv(0, ym, 0), box(2 * w0 + .02, dy + .08, .03, .004, 'greygranite', True).tint((1.05, 1.04, 1.0)).mv(0, ym, zf - .03), box(3.30, .36, .15, .008, 'greygranite', True).tint((1.02, 1.0, .97)).mv(0, y0 - .20, 0), box(3.30, .36, .15, .008, 'greygranite', True).tint((1.02, 1.0, .97)).mv(0, y1 + .20, 0)]
    for e in (-1, 1): o += [box(w1 - w0, dy, zc + .10 - zf, .015, 'limeclean', True).tint(WT).mv(e * (w0 + w1) / 2, ym, zf), box(.05, dy - .5, .10, .008, 'palegold').tint(AU).mv(e * (w0 - .015), ym, 1.32), box(.04, dy - .5, .95, .006, 'greygranite', True).tint((.90, .88, .84)).mv(e * (w0 - .012), ym, zf)]
    for s, yy in ((0, y0), (180, y1)):
        q = []
        for e in (-1, 1):
            q += [pstack(rectp(.20, .07), [(.045, zf), (.045, zf + .20), (.02, zf + .25), (0, zf + .30), (0, zc - .30), (.02, zc - .27), (.02, zc - .22), (.05, zc - .15), (.05, zc - .06), (.08, zc + .0)], 'limeclean', b=.012, r=.006).tint(WT).mv(e * 1.70, -.05, 0), pstack(rectp(.075, .10), [(.03, zf), (.03, zf + .20), (0, zf + .26), (0, zc - .26), (.03, zc - .20), (.03, zc - .10), (.06, zc)], 'limeclean', b=.012, r=.006).tint(WT).mv(e * 2.03, -.03, 0), box(.36, .035, zc - .36 - zf - .32, .006, 'goldcarve', True).uvm(2.1).tint(AU * 1.05).mv(e * 1.70, -.135, zf + .34)]
            if lod < 2: q += [box(.40, .045, .035, .006, 'palegold').tint(AU).mv(e * 1.70, -.135, z) for z in (zf + .335, zc - .325)] + [box(.035, .05, zc - .36 - zf - .32, .006, 'palegold', True).tint(AU).mv(e * 1.70 + x, -.138, zf + .34) for x in (-.185, .185)]
        o.append(join(q).rot('z', s).mv(0, yy, 0))
    o += [box(2 * w0, .07, .47, .008, 'greygranite').tint(st.pick((.17, .18, .20), (.20, .21, .20), (.17, .18, .20))).mv(0, y0 - .02, zc - .235), box(2 * w0, .20, .06, .008, 'limeclean').tint(WT).mv(0, y0 + .06, zc - .50)]
    if lod < 2: o.append(templename(st, .150).sc(.70, 1, 1).tint(np.array(st.pick((1.25, 1.18, .95), (.85, .80, .62), 1)) * AU).mv(0, y0 - .056, zc - .295))
    o.append(pstack(np.array([(-w1 - .02, y0 - .10), (w1 + .02, y0 - .10), (w1 + .02, y1 + .10), (-w1 - .02, y1 + .10)]), [(0, zc), (0, zc + .12), (.03, zc + .14), (.03, zc + .17), (.10, zc + .23), (.10, zc + .28), (.17, zc + .34), (.17, zc + .42)], 'limeclean', b=.01, r=.006, seg=.6 if not lod else None).tint(WT)); o += [pstack(np.array([(e * 1.80 - .33, y0 + .05), (e * 1.80 + .33, y0 + .05), (e * 1.80 + .33, y1 - .05), (e * 1.80 - .33, y1 - .05)]), [(.0, zf), (.0, zf + .26), (-.03, zf + .32)], 'limeclean', b=.01, r=.006, cap=(0, 0)).tint(WT) for e in (-1, 1)]
    # red ceiling of the passage
    o += [box(2 * w0, dy - .3, .04, 0, 'paint').tint(st.pick((.52, .22, .10), (.30, .20, .13), 1)).mv(0, ym, zc - .005)] + [box(.17, dy - .3, .13, .01, 'paint').tint(BR).mv(x, ym, zc - .06) for x in (-1.37, -.62, .62, 1.37)] + [box(2 * w0, .17, .13, .01, 'paint').tint(BR).mv(0, y, zc - .062) for y in np.linspace(y0 + .32, y1 - .24, 4)]
    if lod < 2: o += [lathe([(.001, -.06), (.07, -.045), (.10, 0), (.11, .01)], 14, 'glow' if st.k == 'N' else 'ceramic', cap=False).sc(1.5, 1, 1).mv(0, y, zc) for y in (y0 + .85, ym + .45)]
    # roof terrace with balustrade
    wd, ya, yb = 2.36, y0 - .02, y1 + .02; o += [box(2 * wd + .10, dy + .16, .16, .012, 'limeclean').tint(WT).mv(0, ym, zd - .08), box(2 * wd, dy + .04, .02, 0, 'paver', True).tint((.98, .92, .86)).mv(0, ym, zd)]
    def rail(a, b):
        a, b = np.array(a, float), np.array(b, float); L = np.linalg.norm(b - a); q = [box(L, .15, .09, .01, 'limeclean', True).tint(WT).mv(L / 2, 0, zd), box(L, .17, .08, .012, 'limeclean', True).tint(WT).mv(L / 2, 0, zd + .50)]; n = max(3, int(L / (.125 * (1 + lod * .8)))); x = (np.arange(n) + .5) * L / n; B = box(.075 * (1 + lod * .5), .075, .41, .006, 'goldcarve', True).tint(AU)
        if not lod: B = join([B] + [box(.088, .088, .03, .006, 'palegold').tint(AU).mv(0, 0, z) for z in (.03, .205, .38)])
        return join(q + [arr(B, None, np.c_[x, 0 * x, 0 * x + zd + .09])]).rot('z', math.degrees(math.atan2(b[1] - a[1], b[0] - a[0]))).mv(a[0], a[1], 0)
    PX = [(x, y) for y in (ya, yb) for x in (-wd, -.86, .86, wd)] + [(e * wd, ym) for e in (-1, 1)]; po = pstack(rectp(.10, .10), [(.02, zd), (.02, zd + .10), (0, zd + .12), (0, zd + .56), (.03, zd + .59), (.03, zd + .64)], 'limeclean', b=.012, r=.006).tint(WT); o += [po.mv(x, y, 0) for x, y in PX]
    for y in (ya, yb): o += [rail((a + .10, y), (b - .10, y)) for a, b in ((-wd, -.86), (-.86, .86), (.86, wd))]
    for e in (-1, 1): o += [rail((e * wd, a + .10), (e * wd, b - .10)) for a, b in ((ya, ym), (ym, yb))]
    if lod < 2: o += [(cyl(.035, .03, .06, 10, .004, 'steel') + lathe([(.03, .05), (.085, .09), (.105, .155), (.085, .22), (.035, .255), (.001, .26)], st.n(18, 9), 'ceramic', cap=False).tint(st.pick((1.05, 1.05, 1.0), (.6, .6, .54), 1))).mv(x, y, zd + .64) for x, y in PX[:8]]
    # the timber hall: posts, beams, cusped boards, brackets
    zh = zd + .10; e0, e1 = 2.42, 5.18; o.append(pstack(np.array([(-1.92, e0 - .22), (1.92, e0 - .22), (1.92, e1 + .22), (-1.92, e1 + .22)]), [(.03, zd), (.03, zd + .06), (0, zh)], 'limeclean', b=.01, r=.005).tint(WT * .96)); ps = lambda r_, h, m='goldcarve', tt=None: join([pstack(rectp(r_, r_), [(r_ * .5, zh), (r_ * .5, zh + .08), (r_ * .25, zh + .12), (r_ * .3, zh + .19), (0, zh + .24)], 'palegold', b=.01, r=.005).tint(AU), pstack(rectp(r_, r_), [(0, zh + .22), (0, h - .22)], m, b=.008, r=0).uvm(2.2 if m == 'goldcarve' else 1.3).tint(AU * 1.05 if tt is None else tt), pstack(rectp(r_, r_), [(0, h - .24), (r_ * .25, h - .20), (r_ * .2, h - .16), (r_ * .55, h - .06), (r_ * .55, h)], 'palegold', b=.01, r=.005).tint(AU)])
    zi, zo = 6.34, 5.90
    for sg, yy in ((0, e0), (180, e1)):
        q = [ps(.085, zi).mv(e * .60, 0, 0) for e in (-1, 1)] + [ps(.075, zo).mv(e * 1.13, 0, 0) for e in (-1, 1)] + [box(1.36, .15, .13, .01, 'goldcarve').uvm(2.4).tint(AU).mv(0, 0, zi + .06), box(1.42, .18, .035, .006, 'palegold').tint(AU).mv(0, 0, zi + .14), box(1.42, .18, .035, .006, 'palegold').tint(AU).mv(0, 0, zi - .01)]
        for e in (-1, 1): q += [box(.62, .13, .12, .01, 'goldcarve').uvm(2.4).tint(AU).mv(e * .95, 0, zo + .06), box(.66, .16, .03, .006, 'palegold').tint(AU).mv(e * .95, 0, zo + .13), box(.62, .15, .10, .01, 'paint').tint(RD).mv(e * 1.50, 0, zo - .02)]
        if lod < 2: q += [cuspboard(st, 1.04, .30, [(0, .44, .13)], .66, 'goldcarve', .05, 'palegold', AU, AU, crown=.42, sw=.12, er=.014).mv(0, -.02, zi - .03)] + [cuspboard(st, .38, .16, [(0, .22, .06)], .30, 'goldcarve', .04, 'palegold', AU, AU, crown=.40, sw=.05, er=.010, buds=False).mv(e * .865, -.02, zo) for e in (-1, 1)] + [K.bracket(st, .62, .46, 'goldcarve', 'palegold', .05).tint(AU).rot('z', e * 90).mv(e * 1.21, 0, zo + .05) for e in (-1, 1)]
        o.append(join(q).rot('z', sg).mv(0, yy, 0))
    for e in (-1, 1): o += [ps(.075, 5.78, 'rednet', RG).mv(e * 1.78, y, 0) for y in (e0 + .30, ym, e1 - .30)] + [box(.13, e1 - e0 - .3, .14, .01, 'paint').tint(RD).mv(e * 1.78, (e0 + e1) / 2, 5.82), box(.12, e1 - e0, .13, .01, 'paint').tint(RD).mv(e * 1.13, (e0 + e1) / 2, zo + .06), box(.12, e1 - e0, .13, .01, 'paint').tint(RD).mv(e * .60, (e0 + e1) / 2, zi + .06)]
    o += [box(3.62, e1 - e0 - .1, .04, 0, 'paint').tint(RD * .45).mv(0, (e0 + e1) / 2, 5.96), box(2.1, .07, 2.14, .008, 'laithong', True).tint(st.pick((.62, .46, .42), (.40, .34, .30), 1)).mv(0, ym + .40, zh)]
    # roofs: the hall from front to back in two steps, across it the ridge from left to right
    RT = np.array(st.pick((.54, .29, .26), (.48, .40, .34), 1)) * np.ones(3); MX = [(.16, (.66, .62, .62)), (.10, (1.20, 1.10, 1.0)), (.06, (.5, .5, .52))]; sh = lambda H, x1=.98, x2=1.92: [K.curve((0, H), (x1, H - 1.10), .10, 12), K.curve((x1 - .12, H - 1.34), (x2, H - 2.02), .085, 12)]
    zg = 6.50
    def gb(st_, s, i, face):
        S_ = s['S']; q = []; p = field(S_, -.80, .80, zg, 99, .10)
        if p is not None: q += [panel(p, 'goldred', .42, .06, 3., .42).tint(RG), ribbon(p, .075, 'goldcarve', -.03, .045, True, .42, AU, 'palegold', AU, lod)]
        for e in (-1, 1):
            p = field(S_, .84, 1.60, zg - .44, 99, .10); p = p if p is None or e > 0 else (p * [-1, 1])[::-1]
            if p is not None: q += [panel(p, 'goldred', .42, .05, 3., .42).tint(RG), ribbon(p, .05, 'goldcarve', -.025, .035, True, .42, AU, 'palegold', AU, lod)]
        return join(q)
    def gc(st_, s, i, face): p = field(s['S'], -1.3, 1.3, s['S'][1][-1, 1] + .06, 99, .10); return join([panel(p, 'goldred', .46, .06, 3., .42).tint(RG), ribbon(p, .07, 'goldcarve', -.03, .045, True, .42, AU, 'palegold', AU, lod)])
    kw = dict(ridge=('limeold', tuple(np.array(st.pick((.62, .46, .40), (.5, .48, .42), 1)) * np.ones(3)), .13, .07), wood='paint', wt=RD, tint=RT, size=(.13, .115, .014), mix=MX, bw=.18); bf = lambda k, sd: (lambda s, cv, i, j: gatebarge(s, cv, k, .24, AU, sd + i * 5 + j)); hn = lambda h_: (lambda s, i: spearhorn(s, h_, AU))
    nv = [dict(y0=2.02, y1=5.58, S=sh(7.84), f=1, b=1, g=.40), dict(y0=2.62, y1=4.98, S=sh(8.18), f=1, b=1, g=.30)]; ca, cb = sh(7.58, .82, 1.50), sh(7.88, .82, 1.50); cr = [dict(y0=-2.18, y1=-.92, S=ca, f=1, g=.30), dict(y0=.92, y1=2.18, S=ca, b=1, g=.30), dict(y0=-1.66, y1=-.92, S=cb, f=1, g=.25), dict(y0=.92, y1=1.66, S=cb, b=1, g=.25), dict(y0=-.92, y1=.92, S=cb[:1])]      # in the middle only the upper slope: no eave before the front
    o += [roofs(st, nv, seed=900, ov=.08, gable=gb, bargef=bf(.70, 1), horn=hn(.92), **kw), roofs(st, cr, seed=950, ov=.06, gable=gc, bargef=bf(.58, 31), horn=hn(.74), **kw).rot('z', 90).mv(0, (e0 + e1) / 2, 0)]
    if lod < 2: o += [soffit(st, s_['S'], a, b, 'laithong', 'paint', .40, .07, RD).tint((.90, .70, .66)) for s_, a, b in ((nv[0], 2.06, 2.45), (nv[0], 5.15, 5.54))]
    zt = 8.24; n = st.n(16, 7); T_ = [lathe([(.10, 0), (.12, .05), (.07, .10), (.10, .16), (.125, .22), (.06, .34), (.04, .40)], n, 'palegold', cap=False)] + [lathe([(q_ * .5, .42 + i * .10), (q_, .40 + i * .10), (q_ * .72, .45 + i * .10), (q_ * .40, .49 + i * .10)], n, 'palegold', cap=False) for i, q_ in enumerate((.115, .095, .078, .062, .048))] + [lathe([(.022, .88), (.03, .93), (.012, 1.0), (.018, 1.06), (.002, 1.22)], n, 'palegold', cap=False)]; crown_ = join(T_).tint(AU); o += [crown_.mv(0, (e0 + e1) / 2, zt), crown_.sc(.62).mv(0, 2.12, 7.90)]
    # porches at both sides, wall with the falling golden edge
    for e in (-1, 1):
        o.append(sideporch(st, AU, WT).mv(e * 3.18, y0 + .86, zf - .02)); o.append(box(1.75, 1.75, zf - .02, .012, 'greygranite', True).tint((.96, .95, .92)).mv(e * 3.18, y0 + .86, 0)); t = np.linspace(0, 1, 14); xw = 2.08 + .60 * t; zw = zd - .06 - 1.05 * t ** .55 + .05 * np.sin(t * np.pi * 3); o.append(curt(xw * e, 0 * t + zf - .02, zw, .16, 'limeclean').tint(WT).mv(0, y0 + 1.05, 0)); E_ = np.c_[xw * e, np.full(14, y0 + .97), zw]; o += [tube(E_, .035, 6, 'palegold').tint(AU)]
        if lod < 2: m_ = 8; i_ = np.linspace(1, 12, m_); o += [K.leaf(.20, .11, .03, 'palegold', -e * .8, .9, 6).tint(AU).rot('y', -e * 40).mv(np.interp(i, np.arange(14), E_[:, 0]), y0 + .96, np.interp(i, np.arange(14), E_[:, 2]) - .02) for i in i_]
    p = damp(aged(join(o), st, 121, .5), st, zf + .9)
    if st.k == 'H': p = overgrown(aged(p, st, 122, .8, moss=1.1), st, y0, y1, zd, zf)
    return p
def overgrown(p, st, y0, y1, zd, zf):
    """the gate after years alone: climbers up the piers and down from the terrace, grass in the joints of the steps, small ferns on the ledges; nothing is broken"""
    from .b_street3 import creeper as cr_; from .b_temple2 import weeds as wd_; g = np.random.default_rng(12); o = [p]
    for i, (P, w, n, hang) in enumerate((([(-2.0, y0 - .22, .1), (-1.95, y0 - .22, 1.6), (-1.80, y0 - .24, 3.1), (-1.2, y0 - .32, 3.75)], .7, 5, False), ([(2.02, y0 - .22, .1), (1.98, y0 - .22, 1.2), (2.05, y0 - .24, 2.5)], .5, 3, False), ([(1.35, y0 - .24, 4.15), (1.45, y0 - .30, 3.4), (1.40, y0 - .22, 2.3)], .7, 5, True), ([(-.55, y0 - .24, 4.1), (-.5, y0 - .30, 3.5), (-.55, y0 - .20, 2.9)], .6, 4, True), ([(-3.85, y0 - .02, .1), (-3.82, y0 - .02, 1.5), (-3.6, y0 - .05, 2.7), (-3.2, y0 - .1, 3.3)], .5, 4, False))): q = cr_(st, P, 40 + i, w, n, .20, hang, 4.6); o.append(q) if len(q.f) else None
    Q = np.r_[np.c_[g.uniform(-1.6, 1.6, 26), np.full(26, y0 - .40), 0 * np.zeros(26)], np.c_[g.uniform(-1.5, 1.5, 14), np.full(14, y0 - .04), np.full(14, .15)], np.c_[np.sign(g.uniform(-1, 1, 26)) * g.uniform(2.2, 4.0, 26), np.full(26, y0 - .06), np.zeros(26)], np.c_[g.uniform(-2.2, 2.2, 22), g.choice([y0 + .10, y1 - .1], 22), np.full(22, zd + .02)]]; o.append(wd_(st, Q, .32, 5, .4))
    n = 900; x, y = g.uniform(-1.42, 1.42, n), g.uniform(y0 + .05, y1 - .05, n); k = g.random(n) < .10 + .9 * np.exp(-(1.44 - np.abs(x)) / .16) + .7 * sstep(.15, .55, vnoise(np.c_[x, y, 0 * x], .8, 551, 2)); L_ = np.c_[x, y, 0 * x + .302][k][:260]          # leaves blown into the passage, on the two steps, the terrace and the floors of the porches
    x = g.uniform(-1.6, 1.6, 90); s_ = g.random(90) < .5; L_ = np.r_[L_, np.c_[x, np.where(s_, y0 - .33 + g.uniform(0, .20, 90), y0 - .50 - g.uniform(0, .5, 90)), np.where(s_, .152, .004)], np.c_[g.choice([-1, 1], 90) * g.uniform(2.0, 2.3, 90), g.uniform(y0 + .2, y1 - .2, 90), 0 * x + zd + .024], np.c_[g.choice([-1, 1], 110) * g.uniform(2.4, 3.98, 110), g.uniform(y0 + .05, y0 + 1.6, 110), np.full(110, zf - .01)]]; o.append(fallenleaves(st, L_, 552))
    e_ = g.choice([-1, 1], 30); C_ = np.r_[np.c_[e_ * g.uniform(2.18, 2.36, 30), g.uniform(y0, y1, 30), 0 * e_ + zd + .01][:12], np.c_[e_ * g.uniform(1.30, 1.44, 30), g.uniform(y0 + .1, y1 - .1, 30), 0 * e_ + zf - .01][12:20], np.c_[g.uniform(-1.6, 1.6, 30), 0 * e_ + y0 - .02, 0 * e_ + .145][20:]]; o.append(undergrowth(st, C_, C_[::3], 553)); return join(o)
if os.environ.get('CM_T3_JOIN'):                                                # only for a test picture: foot and two stair pieces put together
    from .assets import REG
    ready = lambda n, st: REG['DoiSuthep_' + n]['fn'](st)                       # the finished modules, as they are exported: the sum of them is over the limit of asset(), which would melt their corners
    @asset_('T3_NagaJoined', 'Doi Suthep', 'บันไดนาค ต่อกัน')
    def nagajoined(st): return ready('NagaStairFoot', st) + ready('NagaStair', st).mv(0, 3.05, 0) + ready('NagaStair', st).mv(0, 9.05, 3)
    @asset_('T3_TailJoined', 'Doi Suthep', 'หางพญานาค ต่อกับบันได')
    def tailjoined(st): return ready('NagaStair', st).mv(0, -6, -3) + ready('NagaTail', st) + box(5.8, 4.2, .20, .01, 'stepclay', True).mv(0, 2.1, -.20)
    @asset_('T3_GateJoined', 'Doi Suthep', 'ซุ้มประตู ต่อกับบันได')
    def gatejoined(st): return ready('NagaStair', st).mv(0, -6, -3) + ready('NagaTail', st) + ready('StairGate', st) + box(8.4, 6.2, .20, .01, 'stepclay', True).mv(0, 3.1, -.20)
# ------------------------------------------------------------------ planter jars that stand in a row round the great chedi (photo cl_se)
JAR = [(.001, 0), (.172, 0), (.182, .018), (.180, .045), (.160, .085), (.156, .125), (.172, .20), (.212, .32), (.262, .45), (.296, .56), (.303, .62), (.292, .675), (.272, .705), (.268, .722), (.292, .742), (.330, .757), (.340, .770), (.336, .783), (.312, .787), (.288, .772), (.262, .735), (.252, .70), (.256, .64)]
def jar(st, m, notch=None, tint=(1, 1, 1)):
    """glazed planter jar .79 m high; the painting runs once round it. notch(angle) -> height at which the rim is broken off"""
    pr = np.array(JAR, float); pr = np.r_[pr[:2], catmull(pr[2:18], (4, 2, 1)[st.lod])[:, :2], pr[18:]] if st.lod < 2 else pr; out_ = int(np.argmax(pr[:, 0] >= pr[:, 0].max() - 1e-6)); n = st.n(56, 12); a = np.linspace(0, 2 * np.pi, n + 1); R, Z = np.repeat(pr[None, :, 0], n + 1, 0), np.repeat(pr[None, :, 1], n + 1, 0); L = np.r_[0, np.linalg.norm(np.diff(pr, axis=0), axis=1).cumsum()]; l0 = L[1]; v = np.clip((L - l0) / (L[out_] - l0), 0, 1) * .985 + .006; v[out_ + 1:] = .935
    if notch is not None:
        for i, t in enumerate(a):
            zc = float(notch(t))
            for idx in (np.arange(out_ + 1), np.arange(out_, len(pr))):
                k = idx[pr[idx, 1] > zc]
                if len(k): q = pr[idx]; o_ = np.argsort(q[:, 1], kind='stable'); R[i, k] = np.interp(zc, q[o_, 1], q[o_, 0]); Z[i, k] = zc
    P = np.stack([R * np.cos(a)[:, None], R * np.sin(a)[:, None], Z], -1); g = grid(P, m, np.stack([np.repeat((a / 2 / np.pi)[:, None], len(pr), 1), np.repeat(v[None], n + 1, 0)], -1)); w = normals(g); g = g if (w[:, :2] * g.v[:, :2]).sum(1)[np.tile(np.arange(len(pr)) < out_, n + 1)].sum() > 0 else g.flip(); ins = np.tile(np.arange(len(pr)) > out_ + 1, n + 1); return g.tint(np.where(ins[:, None], .55, 1.) * np.array(tint))
def jarplant(st, kind):
    from . import b_nature as BN
    from .b_nature import cards, ptube, many, L3, UP, ortho, bendy, sheetleaf, place, flower5, frame
    g = np.random.default_rng(77 + kind); H_ = st.k == 'H'; m = ('jarblue', 'jarbrown')[kind]; nt = None
    if H_: aa = np.linspace(0, 2 * np.pi, 13)[:-1]; hh = np.full(12, .80); hh[2:6] = ((.66, .555, .60, .70), (.70, .64, .52, .67))[kind]; nt = lambda t: np.interp((t - .15) % (2 * np.pi), np.r_[aa, 2 * np.pi], np.r_[hh, hh[0]]) + (.012 * math.sin(t * 23) if 1.0 < (t - .15) % (2 * np.pi) < 3.0 else 0)
    o = [jar(st, m, nt)]; zs = .690 if not H_ else .575; k = st.n(20, 8); a = np.arange(k) * 2 * np.pi / k; rr = np.array([.001, .10, .18, .262 if not H_ else .255]); P = np.stack([np.stack([np.cos(a) * r, np.sin(a) * r, zs + .022 * np.cos(r / .26 * 1.5) + .010 * vnoise(np.c_[np.cos(a) * r, np.sin(a) * r, 0 * a] * 9, 1., 3, 2) * (r > .01)], 1) for r in rr]); so = grid(P, 'soil', wv=True); so = so if normals(so)[:, 2].sum() > 0 else so.flip(); o.append(so.cp(uv=so.v[np.where(so.f < 0, so.f[:, [2]], so.f)][..., :2]).tint(st.pick((.62, .56, .50), (.55, .52, .48), 1)))
    if H_:                                                                      # what has fallen out of the rim lies at the foot
        for i in range(4 if st.lod < 2 else 0): w = g.uniform(.05, .10); a_ = .15 + 1.6 + g.normal() * .5; t = np.sort(g.uniform(0, 6.28, 5)); o.append(prism(np.c_[np.cos(t), np.sin(t)] * [w, w * .7], .016, .003, m).rot('x', 90 + g.normal() * 6).rot('z', g.uniform(0, 360)).mv(math.cos(a_) * g.uniform(.36, .52), math.sin(a_) * g.uniform(.36, .52), .016))
    bark = np.array(st.pick((.78, .70, .58), (.52, .48, .44), 1)); f = np.array([0, 0, zs]); wl = lambda n, q: np.cumsum(g.normal(0, q, (n, 3)), 0) * np.linspace(0, 1, n)[:, None] * [1, 1, .2]
    if kind == 0:
        # clipped bougainvillea: two or three grey canes, three rounded heads one above the other
        C = np.array([(.02, .0, 1.62, .27), (-.15, .06, 1.36, .24), (.17, -.05, 1.33, .25), (.03, .16, 1.22, .22), (-.04, -.17, 1.19, .23), (.0, .0, 1.42, .25)]); st0 = [np.array([.05, .02, 0]), np.array([-.04, -.03, 0]), np.array([-.01, .05, 0])]
        for i, c in enumerate(C):
            b = f + st0[i % 3]; e = c[:3] - [0, 0, .06]; t = np.linspace(0, 1, 9)[:, None]; mid_ = f + st0[i % 3] * 1.6 + [0, 0, .30 + .05 * i]; q = b * (1 - t) ** 2 + mid_ * 2 * t * (1 - t) + e * t ** 2 + wl(9, .010); o.append(ptube(np.r_[[b - [0, 0, .05]], q][::(1, 1, 3)[st.lod]], np.interp(np.linspace(0, 1, 10), [0, .15, 1], (.020, .015, .006) if i < 3 else (.012, .010, .004))[::(1, 1, 3)[st.lod]], st.n(8, 4), 'barkfig', bark))
        def spots(n, sel=None, lo=.70, hi=1.06): w = C[:, 3] ** 2; j = g.choice(len(C), n, p=w / w.sum()); d = nz(g.normal(0, 1, (n, 3)) + [0, 0, .25]); q = C[j, :3] + d * C[j, 3:4] * g.uniform(lo, hi, (n, 1)); return j, d, q
        sc = L3(st, 1, 1.5, 2.6)
        if not H_:
            j, d, q = spots(int(640 * L3(st, 1, .42, .16)), hi=1.05); n = len(q); z = .094 * sc * g.uniform(.8, 1.3, n); y = nz(g.normal(0, .8, (n, 3)) + d * .6 - UP * .1); o.append(many(st, ['small'], q - y * z[:, None] * .4, y, nz(d + UP * .3 + g.normal(0, .5, (n, 3))), z, np.array((.86, .98, .70)) * (g.uniform(.72, 1.15, (n, 1)) * (.72 + .36 * np.clip((q[:, 2:] - 1.05) / .7, 0, 1))), g, .15, .2, tap=(1, 1, 1), res=(2, 2), dark=.9))
            hot = nz(np.array([(.3, -.6, .9), (-.8, .1, .5), (.8, .5, .3), (-.2, .8, .7), (.5, -.9, .0), (-.6, -.7, .3)])); j, d, q = spots(int(400 * L3(st, 1, .42, .2)), lo=.94, hi=1.10); w = (d @ hot.T).max(1); k_ = w > .84 - .22 * g.random(len(w)); d, q = d[k_], q[k_]; n = len(q); u_ = ortho(np.tile([.31, .95, .05], (n, 1)), d); v_ = np.cross(d, u_); ph = g.uniform(0, 6.28, n); z = .118 * sc * g.uniform(.8, 1.15, n)
            for k_ in range(L3(st, 3, 2, 1)): fi = ph + k_ * 2 * np.pi / 3; sd = np.cos(fi)[:, None] * u_ + np.sin(fi)[:, None] * v_; nr = nz(d + sd * g.uniform(.5, .9, (n, 1)) * L3(st, 1, .8, .2)); y = nz(np.cross(nr, sd) + d * .2 - UP * .2); o.append(many(st, BN.TN.names('bract'), q - y * z[:, None] * .5, y, nr, z, np.array((1.18, .92, 1.08)) * g.uniform(.80, 1.12, (n, 1)), g, .2, .3, tap=(1, 1, 1), res=(2, 2), dark=1.))
        else:
            # nobody waters it: bare twigs in every direction, a few shoots gone wild over the rim
            j, d, q = spots(int(110 * L3(st, 1, .5, .25)), lo=.1, hi=.55); n = len(q); y = nz(d + UP * .25 + g.normal(0, .35, (n, 3))); o.append(cards(st, 'deadtwig', q - y * .05, y, g.normal(0, 1, (n, 3)), .34 * g.uniform(.6, 1.2, n), np.ones((n, 3)) * (.80, .74, .68) * g.uniform(.6, 1.1, (n, 1)), g, .1, .1, res=(2, 2)))
            for i in range(8 if st.lod < 2 else 3):
                a_ = i * 2.4 + .3; r_ = g.uniform(.34, .52); e = np.array([math.cos(a_) * r_, math.sin(a_) * r_, g.uniform(.12, .50)]); t = np.linspace(0, 1, 10)[:, None]; m_ = np.array([math.cos(a_) * .34, math.sin(a_) * .34, 1.12 + .1 * g.random()]); b = f + [math.cos(a_) * .08, math.sin(a_) * .08, -.02]; q = b * (1 - t) ** 2 + m_ * 2 * t * (1 - t) + e * t ** 2; o.append(ptube(q, np.linspace(.0055, .0015, 10), 4, 'barkfig', bark)); n = int(26 * L3(st, 1, .5, .4)); u = g.uniform(.12, 1, n); qq = np.stack([np.interp(u, t[:, 0], q[:, c_]) for c_ in range(3)], 1); y = nz(g.normal(0, .8, (n, 3)) + [math.cos(a_), math.sin(a_), .1]); o.append(cards(st, 'small', qq, y, nz(UP + g.normal(0, .6, (n, 3))), .085 * sc * g.uniform(.7, 1.2, n), np.array((.62, .70, .48)) * g.uniform(.6, 1.1, (n, 1)), g, .1, .1, res=(2, 2)))
    else:
        # small frangipani: thick grey fingers that fork, a whorl of long leaves and white flowers on each
        E = []
        def fork(p, d, r, L, k_):
            e = p + d * L; q = np.stack([p + (e - p) * t + ortho(np.array([.3, .5, .1]), d) * math.sin(t * 3.14) * L * .06 for t in np.linspace(0, 1, 5)]); o.append(ptube(q, np.linspace(r, r * .86, 5), st.n(9, 5), 'barkfig', np.array(st.pick((.95, .92, .86), (.70, .68, .66), 1))))
            if not k_: E.append((e, d, r * .86)); return
            u = ortho(g.normal(0, 1, 3), d); w = np.cross(d, u); m_ = 3 if k_ == 2 else 2; a0 = g.uniform(0, 6.28)
            for i in range(m_): a_ = a0 + i * 2 * np.pi / m_ + g.normal() * .15; fork(e - d * r * .3, nz(d * .62 + (u * math.cos(a_) + w * math.sin(a_)) * .72 + UP * .34), r * .74, L * g.uniform(.70, .86), k_ - 1)
        fork(f - [0, 0, .05], nz(np.array([.10, .04, 1.])), .034, .36, 2); v_, f_ = BN.ico(st.n(1, 0)); o += [boxuv(Part(e + v_ * r * 1.02, f_, m=mid('barkfig'))).tint(np.array(st.pick((.95, .92, .86), (.70, .68, .66), 1))) for e, d, r in E]
        k_ = L3(st, 16, 9, 5) if not H_ else 4; q_ = bendy(sheetleaf('frangi', 1., .27 * L3(st, 1, 1.3, 1.7), 3, L3(st, 4, 3, 2), lambda a_, b_: .10 * a_ ** 2 * b_ * (1 - b_) * 2 + .02 * b_), .60 if not H_ else 1.1); fl = flower5(st, 'frangiF') if st.lod < 2 else None
        for i, (p_, d, r) in enumerate(E):
            if H_ and i % 3 == 1: continue
            F_ = frame(d); a = np.arange(k_) * 2.39996 + g.uniform(0, 6); e = np.linspace(-.15, 1.1, k_) - st.pick(0, .75, 0); y = np.stack([np.cos(a) * np.cos(e), np.sin(a) * np.cos(e), np.sin(e)], 1) @ F_.T; z = np.stack([-np.cos(a) * np.sin(e), -np.sin(a) * np.sin(e), np.cos(e)], 1) @ F_.T; o.append(place(q_, p_ + y * .008, y, z, .215 * g.uniform(.7, 1.15, k_), np.array(st.pick((.80, .86, .70), (.80, .66, .46), 1)) * g.uniform(.75, 1.15, (k_, 1))))
            if fl is not None and not H_ and i % 3 != 1: n = 5; a = g.uniform(0, 6.28, n); e = g.uniform(.5, 1.4, n); y = np.stack([np.cos(a) * np.cos(e), np.sin(a) * np.cos(e), np.sin(e)], 1) @ F_.T; o.append(place(fl.mv(0, -.5, 0), p_ + d * .045 + y * .055, ortho(g.normal(0, 1, (n, 3)), y), y, .066 * g.uniform(.85, 1.1, n), np.ones(3))); o += [ptube(np.stack([p_, p_ + d * .03, p_ + d * .045 + y[i_] * .055]), np.array([.004, .003, .002]), 4, 'barkfig', (.55, .75, .40)) for i_ in range(n)]
        if H_: n = int(60 * L3(st, 1, .5, .3)); a = g.uniform(0, 6.28, n); r_ = .22 * np.sqrt(g.random(n)); o.append(BN.grassblades(st, g, np.c_[np.cos(a) * r_, np.sin(a) * r_, np.full(n, zs)], g.uniform(.18, .42, n), .006, .5, .5, 4, .5))
    if st.lod < 2:                                                             # fallen leaves on the soil and at the foot
        n = 10 if not H_ else 26; a = g.uniform(0, 6.28, n); r_ = np.where(np.arange(n) < n // 3, .20 * np.sqrt(g.random(n)), g.uniform(.24, .46, n)); z = np.where(np.arange(n) < n // 3, zs + .026, .008); o.append(cards(st, ('bract4', 'frangi')[0] if kind == 0 and not H_ else 'dead1', np.c_[np.cos(a) * r_, np.sin(a) * r_, z], g.normal(0, 1, (n, 3)) * [1, 1, .03], UP + g.normal(0, .12, (n, 3)), .06 if not H_ else .10, np.ones(3) * st.pick(.8, .55, 1), g, 0, .1, res=(2, 2)))
    if H_: from .b_nature import nz as _n; p = join(o); w = vnoise(p.v * [3, 3, 1.0], 1., 5, 3); jm = np.zeros(len(p.v), bool); jm[np.unique(p.f[p.m == mid(m)])] = True; low = 1 - sstep(.0, .16, p.v[:, 2]); return p.tint(np.where(jm[:, None], (1 - .30 * np.clip(w * .8 + .3, 0, 1) - .35 * low)[:, None] * np.array(((.40, .43, .40), (.72, .72, .70))[kind]), 1.))
    return join(o)
def jarS(st, kind):
    """Lantern City: the jar is a lotus bud of overlapping petals, out of it a round tree of paper blossom on a coiled stem"""
    from .neo import paint, petal, ring_of, revolve, hoop, swell, TEAL, CELADON, CREAM, CORAL, BLUSH, IVORY, PLUM, SAFF, DEEP, LACQ
    from .s_small import leafdome, rosette, GN, YE
    A_ = ((DEEP, TEAL, CELADON), (hexc('#7a2f4a'), CORAL, BLUSH))[kind]; B_ = ((LACQ, CORAL, BLUSH), (SAFF, CREAM, IVORY))[kind]; o = [paint(revolve([(.17, 0), (.20, .02), (.17, .07), (.15, .11), (.22, .26), (.285, .46), (.28, .62), (.24, .70), (.235, .72), (.21, .70), (.004, .69)], (48, 24, 12)[st.lod]), A_[0], A_[1])] + ([hoop(.178, .055, .010, n=(40, 20)[st.lod]), hoop(.262, .705, .010, n=(40, 20)[st.lod])] if st.lod < 2 else [])
    for r_, off, n, t0, t1 in ((1.03, 0, 8, .10, .66), (1.10, 22.5, 8, .10, .40))[:(2, 2, 1)[st.lod]]: zz = np.linspace(t0, t1, 5); R = np.interp(zz, [.07, .11, .26, .46, .62, .70], [.17, .15, .22, .285, .28, .24]) * r_; R[-1] += .045; o.append(ring_of(petal(np.c_[0 * zz, -R, zz], [.055, .098, .112, .080, .006], 22, nu=(7, 5, 4)[st.lod], nv=(4, 3, 3)[st.lod], t=.010, out_=A_ if t1 > .5 else A_[1:] + (CREAM,), in_=(CREAM, IVORY), rim=.006, folds=1, bead=False), n, off))
    t = np.linspace(0, 1, 26); a = t * 2.2 * np.pi; P = np.c_[np.cos(a) * .045 * (1 - t * .5), np.sin(a) * .045 * (1 - t * .5), .66 + t * .58]; o.append(swell(P[::3], [.030, .024, .018, .014], (PLUM, hexc('#8a4a5a'), CORAL), n=(24, 10, 5)[st.lod], k=(8, 6, 4)[st.lod])); R_ = rosette(.075, B_, (B_[1], B_[2]), (4, 3))
    for x, y, z, r in ((0, 0, 1.16, .30), (0, 0, 1.52, .185)):
        o.append((leafdome(r, r * 1.05, .20, .072, (GN,), 3) if not st.lod else paint(revolve([(r * .74, 0), (r * .97, r * .25), (r, r * .52), (r * .84, r * .82), (r * .45, r * 1.0), (.004, r * 1.05)], (0, 20, 10)[st.lod], m='celadon'), *GN[:2])).mv(x, y, z)); n = int(r * (40, 22, 0)[st.lod])
        for i in range(n): th = math.acos(1 - 1.05 * (i + .5) / n); az = math.degrees(i * 2.39996); o.append(R_.rot('x', math.degrees(th)).mv(0, -math.sin(th) * r * 1.03, z + r * .46 + math.cos(th) * r * .62).rot('z', az))
    return join(o)
@asset('JarPlant', 'Temple kit', 'กระถางมังกรลายครามปลูกเฟื่องฟ้า')
def jarplant_a(st):
    """blue and white planter jar .79 m high with a clipped bougainvillea, 1.9 m in all; a row of them stands round the great chedi"""
    return jarS(st, 0) if st.k == 'S' else jarplant(st, 0)
@asset('JarPlant_B', 'Temple kit', 'โอ่งมังกรเคลือบน้ำตาลปลูกลีลาวดี')
def jarplant_b(st):
    """brown dragon jar with a small frangipani"""
    return jarS(st, 1) if st.k == 'S' else jarplant(st, 1)
