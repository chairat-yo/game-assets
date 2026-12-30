"""trees, plants and rocks of the Chiang Mai valley and its hills.
Trees: a scaffold is grown towards the lobes of the crown (cost = distance + path length), twigs fill the lobes by space colonisation, radii follow
the pipe model, near wood is a soft union of distance functions (collars, buttresses, fused roots), far wood is tubes, foliage is bent cards cut from
the leaf sheets of t_nature.py and tinted by a small light simulation."""
import numpy as np, math
from .geo import *
from . import sdf as F, tex as X_
from .assets import asset
from .t_nature import CELL
GR = 'Nature'; UP = np.array([0., 0, 1]); SUN = nz(np.array([-.55, -.42, .72]))
def L3(st, a, b, c): return (a, b, c)[st.lod]
def tile(m): return X_.MK[m][0]
def lerp(a, b, t): t = np.asarray(t, float); a, b = [hexc(q) if isinstance(q, str) else np.asarray(q, float) for q in (a, b)]; return a + (b - a) * (t[..., None] if t.ndim else t)
def cramp(t, stops): c = np.array([hexc(s[1]) for s in stops]); return np.stack([np.interp(t, [s[0] for s in stops], c[:, i]) for i in range(3)], -1)
def ortho(n, y): return nz(n - (n * y).sum(-1, keepdims=True) * y)
# ------------------------------------------------------------------ cards and ribbons
def cards(st, cell, pos, dr, nr, size, tint, g, droop=.16, arch=.14, wide=1., tap=(.55, 1., .82), res=None, dark=.72, uvb=None, sad=0.):
    """bent pictures of a branchlet. sad: saddle, two corners up and two down, so that a card of two faces is folded along its diagonal and never turns into a line. pos foot, dr growing direction, nr upper side, size length in m, tint (n,3)"""
    pos = np.asarray(pos, float).reshape(-1, 3); n = len(pos)
    if n == 0: return Part()
    sh, x0, y0, w, h = CELL[cell]; y0 = 1 - y0 - h; Y = nz(np.broadcast_to(dr, (n, 3)) + 1e-9); Z = ortho(np.broadcast_to(nr, (n, 3)) + g.normal(0, 1e-3, (n, 3)), Y); X = np.cross(Y, Z); na, nb = res or L3(st, (3, 3), (3, 2), (2, 2)); A, B = np.meshgrid(np.linspace(-1, 1, na), np.linspace(0, 1, nb), indexing='ij'); tw = np.interp(B, [0, .5, 1], tap)
    L = np.broadcast_to(size, (n,)).astype(float)[:, None, None]; W = L * w / h * wide; f = g.choice([-1., 1.], n)[:, None, None]; dp = droop * (.5 + g.random(n))[:, None, None]; ac = arch * (.5 + g.random(n))[:, None, None]; lx, ly, lz = A * tw * W / 2, B * L * np.ones_like(W), -dp * B ** 2 * L - ac * (A * tw) ** 2 * W + sad * A * (2 * B - 1) * W * f
    V = pos[:, None, None] + X[:, None, None] * lx[..., None] + Y[:, None, None] * ly[..., None] + Z[:, None, None] * lz[..., None]; U = np.stack([x0 + w * (.5 + .4985 * A * tw * f), np.broadcast_to(y0 + h * (.0015 + .997 * B), (n, na, nb))], -1); i, j = np.meshgrid(np.arange(na - 1), np.arange(nb - 1), indexing='ij'); i, j = i.ravel(), j.ravel(); q = np.stack([i * nb + j, (i + 1) * nb + j, (i + 1) * nb + j + 1, i * nb + j + 1], 1)
    c = np.broadcast_to(tint, (n, 3))[:, None, None] * (dark + (1 - dark) * B)[None, ..., None]; F_ = (q[None] + (np.arange(n) * na * nb)[:, None, None]).reshape(-1, 4); return Part(V.reshape(-1, 3), F_, U.reshape(n, -1, 2)[:, q].reshape(-1, 4, 2), mid(sh), c.reshape(-1, 3).copy())
def ribbons(cell, P, side, w, tint, fold=0., tipc=None, vr=(0, 1), sag=None, ur=1.):
    """leaf blades as strips. P (n,k,3) mid line, side (n,3) or (n,k,3), w (n,k) width, fold: V section, uv from a cell of the sheet; tipc tint factor at the tip"""
    P = np.asarray(P, float); n, k = P.shape[:2]
    if n == 0: return Part()
    sh, x0, y0, cw, ch = CELL[cell]; y0 = 1 - y0 - ch; T = nz(np.gradient(P, axis=1)); S_ = np.broadcast_to(np.asarray(side, float) if np.ndim(side) == 3 else np.asarray(side, float)[:, None], P.shape); S_ = ortho(S_, T); N = np.cross(S_, T); w = np.broadcast_to(w, (n, k))[..., None] / 2; t = np.linspace(0, 1, k)
    rows = [(-1, 1), (0, 0), (1, 1)] if fold else [(-1, 0), (1, 0)]; V = np.stack([P + S_ * w * a * (math.cos(fold) if fold else 1) + N * w * b * math.sin(fold) for a, b in rows], 2); m = len(rows); U = np.stack([np.broadcast_to(x0 + cw * (.5 + .47 * ur * np.array([r[0] for r in rows])), (n, k, m)), np.broadcast_to((y0 + ch * (vr[0] + (vr[1] - vr[0]) * (.004 + .992 * t)))[:, None], (n, k, m))], -1); i, j = np.meshgrid(np.arange(k - 1), np.arange(m - 1), indexing='ij'); i, j = i.ravel(), j.ravel(); q = np.stack([i * m + j, i * m + j + 1, (i + 1) * m + j + 1, (i + 1) * m + j], 1)
    c = np.broadcast_to(tint, (n, 3))[:, None, None] * np.ones((1, k, m, 1)); c = c if tipc is None else c * (1 + (np.asarray(tipc, float) - 1) * t[None, :, None, None] ** 1.5); return Part(V.reshape(-1, 3), (q[None] + (np.arange(n) * k * m)[:, None, None]).reshape(-1, 4), U.reshape(n, -1, 2)[:, q].reshape(-1, 4, 2), mid(sh), c.reshape(-1, 3).copy())
def sheetleaf(cell, L, W, na=5, nb=7, z=None, tint=(1, 1, 1), g=None):
    """one real leaf lying along +y, upper side +z; z(a -1..1, b 0..1) gives the relief in m"""
    sh, x0, y0, w, h = CELL[cell]; y0 = 1 - y0 - h; A, B = np.meshgrid(np.linspace(-1, 1, na), np.linspace(0, 1, nb), indexing='ij'); Z = z(A, B) if z else A * 0; P = np.stack([A * W / 2, B * L, Z], -1); U = np.stack([x0 + w * (.5 + .495 * A), y0 + h * (.003 + .994 * B)], -1); return grid(P, sh, U).tint(tint)
def bendy(p, k, ax=2):
    """bend a leaf lying along +y downwards: k = total angle in radians over its length"""
    L = max(p.v[:, 1].max(), 1e-6); s = p.v[:, 1] / L; a = s * k; R = L / k if abs(k) > 1e-6 else 0
    if abs(k) < 1e-6: return p
    y = R * np.sin(a) - p.v[:, 2] * -np.sin(a) * 1; z = -(R - R * np.cos(a)) + p.v[:, 2] * np.cos(a); return p.cp(v=np.stack([p.v[:, 0], y, z], 1))
def place(p, pos, dr, nr, size, tint=None):
    """copies of p (growing along +y, top +z)"""
    pos = np.asarray(pos, float).reshape(-1, 3); n = len(pos)
    if n == 0: return Part()
    Y = nz(np.broadcast_to(dr, (n, 3)) + 1e-9); Z = ortho(np.broadcast_to(nr, (n, 3)) + [1e-4, 2e-4, 0], Y); R = np.stack([np.cross(Y, Z), Y, Z], 2); s = np.broadcast_to(np.asarray(size, float).reshape(-1, 1), (n, 1)); return arr(p, R, pos, s, None if tint is None else np.broadcast_to(tint, (n, 3)))
# ------------------------------------------------------------------ tubes
def frames(P):
    """tangents and a normal carried along without twist"""
    T = nz(np.gradient(P, axis=0)); x = np.cross([.13, .97, .21], T[0]); x = x if np.linalg.norm(x) > .1 else np.cross([1., 0, 0], T[0]); X = [nz(x)]
    for t in T[1:]: x = X[-1] - (X[-1] @ t) * t; X.append(x / max(np.linalg.norm(x), 1e-9))
    X = np.array(X); return T, X, np.cross(T, X)
def ptube(P, r, n=8, m='bark', tint=None, us=None, cap=False, vo=0.):
    """tube with bark uv that closes without a seam. r (k,) or (k,n)"""
    P = np.asarray(P, float); k = len(P); T, X, Y = frames(P); a = 2 * np.pi * np.arange(n) / n; D = X[:, None] * np.cos(a)[None, :, None] + Y[:, None] * np.sin(a)[None, :, None]; r = np.asarray(r, float); R = np.broadcast_to(r[:, None] if r.ndim == 1 else r, (k, n)); V = P[:, None] + D * R[..., None]; tl = tile(m); rm = max(float(R.mean()), 1e-4); nv = max(1, round(2 * np.pi * rm / tl)); us = us or float(np.clip(nv * tl / (2 * np.pi * rm), .5, 3.)); L = np.r_[0, np.linalg.norm(np.diff(P, axis=0), axis=1).cumsum()] * us + vo
    i, j = np.meshgrid(np.arange(k - 1), np.arange(n), indexing='ij'); i, j = i.ravel(), j.ravel(); J = (j + 1) % n; f = np.stack([i * n + j, i * n + J, (i + 1) * n + J, (i + 1) * n + j], 1); v0, v1 = j / n * nv * tl, (j + 1) / n * nv * tl; uv = np.stack([np.stack([L[i], v0], 1), np.stack([L[i], v1], 1), np.stack([L[i + 1], v1], 1), np.stack([L[i + 1], v0], 1)], 1); p = Part(V.reshape(-1, 3), f, uv, mid(m))
    if tint is not None: p.c = np.repeat(np.broadcast_to(tint, (k, 3)), n, 0).copy()
    if cap: p = p + ngon(V[-1], m) + ngon(V[0], m, True)
    return p
def smooth(P, it=2):
    P = np.array(P, float)
    for _ in range(it): P[1:-1] += .5 * ((P[:-2] + P[2:]) / 2 - P[1:-1])
    return P
def wander(g, n, amp, k=3):
    """smooth random path offset (n,3), zero at both ends"""
    t = np.linspace(0, 1, n); o = np.zeros((n, 3))
    for i in range(1, k + 1): o += np.sin(np.pi * i * t)[:, None] * g.normal(0, 1, 3) / i ** 1.3
    return o * amp
def hermite(a, ta, b, tb, n): t = np.linspace(0, 1, n)[:, None]; return (2 * t ** 3 - 3 * t ** 2 + 1) * a + (t ** 3 - 2 * t ** 2 + t) * ta + (-2 * t ** 3 + 3 * t ** 2) * b + (t ** 3 - t ** 2) * tb
# ------------------------------------------------------------------ skeleton
class Tree:
    def __init__(s, st, seed): s.st = st; s.g = np.random.default_rng(seed); s.P = np.zeros((0, 3)); s.par = np.zeros(0, int); s.broken = []; s.leafy = None
    def path(s, pts, par=-1):
        """adds a run of nodes, returns their ids"""
        k, n = len(s.P), len(pts); s.P = np.concatenate([s.P, pts]); s.par = np.concatenate([s.par, np.r_[par, np.arange(k, k + n - 1)]]).astype(int); return np.arange(k, k + n)
    def dirs(s): d = s.P - s.P[np.maximum(s.par, 0)]; d[s.par < 0] = UP; return nz(d)
    def plen(s):
        L = np.linalg.norm(s.P - s.P[np.maximum(s.par, 0)], axis=1); o = np.zeros(len(L))
        for i in range(len(L)): o[i] = 0 if s.par[i] < 0 else o[s.par[i]] + L[i]
        return o
    def scaffold(s, C, zmin, step=.8, bal=.35, rise=.35, wob=.05, lift=.8, start=None, enter=.5, trunk=0):
        """limbs to the lobe centres C (n,3[+rz]), nearest first; each leaves the wood where the way is short and climbs"""
        g = s.g; C = np.asarray(C, float); o = np.argsort(np.linalg.norm(C[:, :2] - s.P[0, :2], axis=1) + .25 * C[:, 2]); s.limbs = []
        for c in C[o]:
            t = c[:3] - UP * (c[3] * enter if len(c) > 3 else 0); d = t - s.P; h = np.linalg.norm(d[:, :2], axis=1); L = np.linalg.norm(d, axis=1); cost = L + bal * s.plen() + 6 * np.maximum(rise * h - d[:, 2], 0) + 50 * (s.P[:, 2] < zmin) + 100 * (L < step * .7); i = int(np.argmin(cost)) if not trunk else int(np.argmin(np.abs(s.P[:trunk, 2] - (t[2] - rise * h[:trunk])))); a = s.P[i]; e = t - a; l = L[i]; n = max(3, int(l / step) + 1); u = s.dirs()[i]; ta = nz(u * (.45 if not trunk else .05) + nz(e * ([1, 1, 1] if not trunk else [1, 1, .35])) * .9) * l; tb = nz(e * [1, 1, .55] + UP * min(lift * .5, .42) * l) * l * .8; q = hermite(a, ta, t, tb, n + 1) + wander(g, n + 1, wob * l); s.limbs.append(s.path(q[1:], i))
    def colonise(s, A, step, kill, up=.12, wob=.22, frm=None, iters=90, infl=1e9):
        """space colonisation (Runions): every node grows towards the free points it is nearest to"""
        A = np.asarray(A, float); g = s.g; ids = np.arange(len(s.P)) if frm is None else np.asarray(frm); near = np.empty(len(A), int); D = np.empty(len(A))
        for a in range(0, len(A), 512): d = np.linalg.norm(A[a:a + 512, None] - s.P[ids][None], axis=2); k = d.argmin(1); near[a:a + 512] = ids[k]; D[a:a + 512] = d[np.arange(len(k)), k]
        live = D > kill
        for _ in range(iters):
            m = np.flatnonzero(live & (D < infl))
            if len(m) == 0: break
            u, inv = np.unique(near[m], return_inverse=True); e = nz(A[m] - s.P[near[m]]); d = np.stack([np.bincount(inv, e[:, k], len(u)) for k in range(3)], 1); d = nz(nz(d) + up * UP + wob * g.normal(0, 1, (len(u), 3))); q = s.P[u] + d * step; dd = np.linalg.norm(q[:, None] - s.P[None, -4000:], axis=2).min(1); ok = dd > step * .45; bad = np.isin(near[m], u[~ok]); live[m[bad]] = False
            if not ok.any(): continue
            k0 = len(s.P); s.P = np.concatenate([s.P, q[ok]]); s.par = np.concatenate([s.par, u[ok]]); nw = np.arange(k0, len(s.P)); m = np.flatnonzero(live)
            if len(m) == 0: break
            dn = np.linalg.norm(A[m][:, None] - s.P[nw][None], axis=2); k = dn.argmin(1); dn = dn[np.arange(len(k)), k]; b = dn < D[m]; near[m[b]] = nw[k[b]]; D[m[b]] = dn[b]; live[m[dn < kill]] = False
    def kids(s): o = [[] for _ in s.P]; [o[p].append(i) for i, p in enumerate(s.par) if p >= 0]; return o
    def radii(s, tip, base, n=None):
        """pipe model: r^n of a limb is the sum over its branches; n is chosen so that the foot gets the radius `base`"""
        N = len(s.P); c = np.zeros(N); leaf = np.ones(N, bool); leaf[s.par[s.par >= 0]] = False; c[leaf] = 1
        for i in range(N - 1, 0, -1):
            if s.par[i] >= 0: c[s.par[i]] += c[i]
        s.n = n or math.log(max(c[0], 2)) / math.log(base / tip); s.r = tip * c ** (1 / s.n); return s.r
    def relax(s, it=2, keep=0):
        k = s.kids(); main = np.array([max(q, key=lambda i: s.r[i]) if q else -1 for q in k])
        for _ in range(it): m = (main >= 0) & (s.par >= 0); m[:keep] = False; s.P[m] += .5 * ((s.P[s.par[m]] + s.P[main[m]]) / 2 - s.P[m])
    def cut(s, ids):
        """break branches off at these nodes"""
        dead = np.zeros(len(s.P), bool); k = s.kids(); br = set()
        for i in ids:
            if not dead[i]: br.add(int(i))
        for i in range(1, len(s.P)): p = s.par[i]; dead[i] = p >= 0 and (dead[p] or p in br)
        keep = np.flatnonzero(~dead); mp = np.full(len(s.P), -1); mp[keep] = np.arange(len(keep)); s.broken = [int(mp[i]) for i in br if mp[i] >= 0]; s.P = s.P[keep]; s.r = s.r[keep]; s.par = np.where(s.par[keep] >= 0, mp[s.par[keep]], -1)
    def chains(s):
        """node runs, thickest child goes on; every run starts with the node it leaves"""
        k = s.kids(); o = []; st_ = [(i, -1) for i in np.flatnonzero(s.par < 0)]
        while st_:
            i, p = st_.pop(); c = [p, i] if p >= 0 else [i]
            while k[c[-1]]: q = sorted(k[c[-1]], key=lambda j: -s.r[j]); st_ += [(j, c[-1]) for j in q[1:]]; c.append(q[0])
            o.append(np.array(c))
        return o
    def tubes(s, m, rmin=0., rmax=9., nseg=None, tint=None, first=True, sub=True, tipf=.35):
        """the branches as tubes with a swollen collar where they leave the bigger wood"""
        st = s.st; o = []; nseg = nseg or (lambda r: int(np.clip(round((5 + 34 * r) / (1, 1.5, 2.4)[st.lod]), 3, 40)))
        for c in s.chains():
            r = s.r[c].copy(); a = s.par[c[0]] < 0 and c[0] == 0 and len(c) > 1 and s.par[c[1]] == c[0] and (0 == c[0])
            if a and not first: continue
            if len(c) < 2: continue
            P = s.P[c].copy(); stem = s.par[c[0]] >= 0 or not a
            if stem: rp = s.r[c[0]]; r[0] = r[1]
            else: rp = 0
            if r.max() < rmin: continue
            ok = r <= rmax
            if not ok[-1]: continue
            k = int(np.argmax(ok)); k = max(0, k - 1); P, r = P[k:], np.minimum(r[k:], max(rmax, 1e-6) if k else 9)
            if rmin > 0: e = len(r) - int(np.argmax(r[::-1] >= rmin)); P, r = P[:max(e + 1, 2)], r[:max(e + 1, 2)]
            if len(P) < 2: continue
            if sub and r.max() > .06 and st.lod == 0: q = catmull(np.c_[P, r], 2 if r.max() < .2 else 3); P, r = q[:, :3], q[:, 3]
            r = r.copy(); tip = c[-1] in s.broken
            if not tip: r[-1] *= tipf
            if stem and rp and k == 0: L = np.r_[0, np.linalg.norm(np.diff(P, axis=0), axis=1).cumsum()]; r = r * (1 + .42 * np.exp(-np.maximum(L - rp * .8, 0) / (rp * .9 + r[0])))
            tn = None if tint is None else tint(P, r); o.append(ptube(P, r, nseg(float(r[:max(1, len(r) // 2)].mean())), m, tn))
            if tip: o.append(snag(P[-1], P[-1] - P[-2], r[-1], s.g, m, st))
        return join(o)
    def wood(s, rmin, vox, m, k=.55, extra=(), tint=None, lump=.05, flute=0., zcut=-.25, floor=-.12):
        """near wood as one soft body. extra: more (points, radii) runs, e.g. roots"""
        R, sn = [], []
        for c in s.chains():
            r = s.r[c].copy(); first = s.par[c[0]] < 0 and (len(c) < 2 or s.par[c[1]] == c[0]) and c[0] == 0
            if not first: r[0] = min(r[0], r[1] * 1.25)
            j = r >= rmin
            if not j[min(1, len(j) - 1)] or len(c) < 2: continue
            e = len(j) if j.all() else int(np.argmin(j)); e = max(e, 2); q = catmull(np.c_[s.P[c[:e]], r[:e]], 3) if e > 2 else np.c_[s.P[c[:e]], r[:e]]; R.append((q[:, :3], q[:, 3]))
            if c[-1] in s.broken and j.all(): sn.append(snag(s.P[c[-1]] + nz(s.P[c[-1]] - s.P[c[-2]]) * r[-1] * .75, s.P[c[-1]] - s.P[c[-2]], r[-1] * .86, s.g, m, s.st))
        R += [(np.asarray(a, float), np.broadcast_to(np.asarray(b, float), (len(a),))) for a, b in extra]; return join([softwood(R, vox, m, k, tint, lump, s.g, floor)] + sn)
def solid(p, least=24):
    """meshed shape without closed holes inside and without crumbs"""
    F_ = np.where(p.f < 0, p.f[:, [2]], p.f); lab = np.arange(len(p.v))
    while True:
        m = lab[F_].min(1); new = lab.copy(); np.minimum.at(new, F_.ravel(), np.repeat(m, 4)); new = new[new]
        if (new == lab).all(): break
        lab = new
    c = lab[F_[:, 0]]; V = p.v[F_] - p.v.mean(0); vol = np.einsum('ij,ij->i', V[:, 0], np.cross(V[:, 1], V[:, 2])) + np.einsum('ij,ij->i', V[:, 0], np.cross(V[:, 2], V[:, 3])); n = np.bincount(c, minlength=len(p.v)); s = np.bincount(c, vol, len(p.v)); ok = (s[c] > 0) & (n[c] >= least)
    if ok.all(): return p
    used = np.unique(F_[ok]); new = np.full(len(p.v), -1); new[used] = np.arange(len(used)); f = p.f[ok]; f = np.where(f < 0, -1, new[f]); return Part(p.v[used], f, p.uv[ok], p.m[ok], p.c[used])
def softwood(R, vox, m, k=.55, tint=None, lump=.05, g=None, floor=-.12, sharp=()):
    """soft union of tapered runs -> mesh with bark running along every run"""
    M = vox * 8; C = []; sd = int(g.integers(99)) if g is not None else 7
    for P, r in R: kk = max(k * float(np.max(r[:max(2, len(r) // 3)])), vox * 1.2); C.append((np.float32(P), np.float32(r), kk, np.float32((P - r[:, None]).min(0) - M - kk), np.float32((P + r[:, None]).max(0) + M + kk)))
    def f(p):
        d = np.full(len(p), 9., np.float32)
        for P, r, kk, lo, hi in C:
            j = np.flatnonzero(((p > lo) & (p < hi)).all(1))
            if not len(j): continue
            q = p[j]; e = np.full(len(q), 9., np.float32)
            for a, b, ra, rb in zip(P[:-1], P[1:], r[:-1], r[1:]): ba = b - a; l = float(ba @ ba) + 1e-9; pa = q - a; t = np.clip(pa @ ba / l, 0, 1); e = np.minimum(e, np.sqrt(((pa - t[:, None] * ba) ** 2).sum(1)) - (ra + (rb - ra) * t))
            d[j] = F.smin(d[j], e, kk)
        return np.maximum(d, floor - p[:, 2])
    lo = np.min([(P - r[:, None]).min(0) for P, r in R], 0); hi = np.max([(P + r[:, None]).max(0) for P, r in R], 0); lo[2] = max(lo[2], floor); p = solid(F.mesh(f, lo, hi, vox, m)); return barkuv(p, R, m, lump, sd, tint)
def barkuv(p, R, m, lump=.05, sd=7, tint=None):
    """bark coordinates: u along the nearest run, v round it; then low lumps and ridges along the grain"""
    tl = tile(m); B = []
    for P, r in R:
        T, X, Y = frames(P); L = np.r_[0, np.linalg.norm(np.diff(P, axis=0), axis=1).cumsum()]; sec = np.maximum(1, np.round(2 * np.pi * r / tl)); sec = np.full_like(sec, max(1, round(2 * math.pi * float(np.median(r)) / tl))) if m == 'barkcarve' else sec; o = np.random.default_rng(len(B)).random() * 3
        for i in range(len(P) - 1): B.append((P[i], P[i + 1] - P[i], r[i], r[i + 1], X[i], L[i] + o, sec[i] * tl / (2 * np.pi)))
    A = [np.array([b[i] for b in B], np.float32) for i in range(7)]; i4 = np.where(p.f < 0, p.f[:, [2]], p.f); ctr = p.v[i4].mean(1).astype(np.float32); best = np.empty(len(ctr), int); ll = (A[1] ** 2).sum(1) + 1e-9
    for a in range(0, len(ctr), 1500): q = ctr[a:a + 1500, None] - A[0][None]; t = np.clip((q * A[1][None]).sum(2) / ll[None], 0, 1); d = np.sqrt(((q - t[..., None] * A[1][None]) ** 2).sum(2)) - (A[2] + (A[3] - A[2]) * t); best[a:a + 1500] = d.argmin(1)
    b = best; T = nz(A[1][b].astype(float)); X = ortho(A[4][b].astype(float), T); Y = np.cross(T, X); q = p.v[i4] - A[0][b][:, None]; al = np.einsum('fcx,fx->fc', q, T); x, y = np.einsum('fcx,fx->fc', q, X), np.einsum('fcx,fx->fc', q, Y); qc = ctr - A[0][b]; th0 = np.arctan2((qc * Y).sum(1), (qc * X).sum(1)); th = np.arctan2(y, x); th = th0[:, None] + (th - th0[:, None] + np.pi) % (2 * np.pi) - np.pi; uv = np.stack([al + A[5][b][:, None], th * A[6][b][:, None]], -1); p = p.cp(uv=uv)
    if lump:
        vb = np.zeros(len(p.v), int); vb[i4.ravel()] = np.repeat(b, 4); rr = A[2][vb]; T = nz(A[1][vb].astype(float)); q = p.v - A[0][vb]; ax = (q * T).sum(1); rad = q - ax[:, None] * T; X = ortho(A[4][vb].astype(float), T); a = np.arctan2((rad * np.cross(T, X)).sum(1), (rad * X).sum(1)); C3 = np.stack([np.cos(a) * rr * 5.5, np.sin(a) * rr * 5.5, (ax + A[5][vb]) * .9], 1); n = normals(p); d = (vnoise(p.v, 1.3, sd, 2) * .55 + vnoise(C3, 1., sd + 3, 3) * .6) * lump * np.clip(rr / .35, .15, 1.15) * np.clip((p.v[:, 2] + .1) * 8, .3, 1); p = p.cp(v=p.v + n * d[:, None])
    return p if tint is None else p.cp(c=p.c * tint(p.v, normals(p)))
def snag(p, d, r, g, m, st):
    """splintered end of a broken branch"""
    n = 9; R = frame(d); a = 2 * np.pi * np.arange(n) / n; h = r * g.uniform(.1, 2.2, n); ring = lambda k, z: np.stack([np.cos(a) * r * k, np.sin(a) * r * k, z], 1); A, B, C = ring(1, h * 0 - r * .05), ring(.93, h), ring(.55, h * .35 - r * .2); V = np.stack([A, B, C]) @ R.T + p; q = grid(V, m, wv=True); q = q.flip() if ((normals(q)[:n] * (V[0] - p)).sum() < 0) else q; c = np.ones((3 * n, 3)); c[n:] = st.pick((1.15, 1.0, .85), (1.5, 1.35, 1.1), (1.1, .95, .8)); q.c = c; return q + ngon(V[2], 'teak').tint(st.pick((1.1, 1, .9), (1.2, 1.1, .95), (1.1, 1, .9)))
# ------------------------------------------------------------------ light in the crown, tints
def openness(pos, area, vox=.9, sun=None):
    """how much sky light reaches every card: exp(-leaf area above it)"""
    q = np.array(pos, float)
    if sun is not None: q[:, :2] -= q[:, 2:] * (sun[:2] / sun[2])
    lo = q.min(0) - vox; i = ((q - lo) / vox).astype(int); n = i.max(0) + 2; C = np.zeros(n); np.add.at(C, tuple(i.T), np.broadcast_to(area, (len(q),)) / vox ** 2 * .5); S = np.zeros(n)
    for z in range(n[2] - 2, -1, -1): a = S[:, :, z + 1] + C[:, :, z + 1]; b = np.pad(a, 1); S[:, :, z] = .5 * a + .125 * (b[:-2, 1:-1] + b[2:, 1:-1] + b[1:-1, :-2] + b[1:-1, 2:])
    return np.exp(-.42 * (S + C * .5)[tuple(i.T)])
STEAL = [(0, '#3f2f5c'), (.10, '#3a4a74'), (.48, '#2a9c92'), (.90, '#cfd97c'), (1, '#f6e294')]           # stylish crowns: plum shade, teal body, warm light
def steps(t): return np.clip(.10 + .38 * sstep(.27, .37, t) + .42 * sstep(.62, .73, t) + .10 * (np.asarray(t) - .5), 0, 1)      # three clear tones
def leaftint(st, g, pos, nr, size, seed=0, ramp=None, var=.09, lo=None, hi=None, yellow=.30, vox=.9, clump=1.):
    """per card: dark and cool inside, light and warm where the sun gets in, every clump a little different"""
    pos = np.asarray(pos, float); n = len(pos)
    if n == 0: return np.ones((0, 3))
    a = np.broadcast_to(size, (n,)) ** 2 * .6; l = .5 * openness(pos, a, vox) + .5 * openness(pos, a, vox, SUN); l = l / max(np.quantile(l, .97), 1e-3); l = np.clip(l, 0, 1); c1 = vnoise(pos, .33, seed + 5, 2); c2 = vnoise(pos, .8, seed + 9, 1)
    if st.k == 'S': t = np.clip(l * .58 + .34 * (np.asarray(nr) @ SUN) + .12 + c1 * .10 * clump + g.normal(0, .035, n), 0, 1); return cramp(steps(t), ramp or STEAL) ** 1.9
    lo, hi = lo or st.pick((.62, .78, .70), (.72, .74, .74), 0), hi or st.pick((1.12, 1.08, .86), (1.15, 1.1, 1.), 0); c = np.asarray(lo) + (np.asarray(hi) - lo) * (l ** .85)[:, None]; c3 = vnoise(pos, .16, seed + 21, 2); c = c * (1 + (c1 + c3)[:, None] * np.array([.17, .09, .01]) * clump + c2[:, None] * .05) * (1 + g.normal(0, var * .55, n))[:, None]; y = yellow * sstep(.15, .75, c1 * .6 + c3); c = c * (1 + y[:, None] * np.array([.45, .16, -.30])); return np.clip(c, .06, 1.2)
def barktint(st, seed, moss=.4, z0=1.2, base=(1, 1, 1), zt=None):
    """darker wet foot, green on top of the limbs and on the shaded side, slow changes of tone"""
    mc = np.array(st.pick((.60, .80, .36), (.62, .74, .44), (.55, .95, .80)))
    def f(v, n=None):
        n = np.zeros_like(v) if n is None or np.ndim(n) < 2 else n; k = vnoise(v, 1.1, seed, 3); up_ = sstep(*st.pick((.20, .75), (.45, .85), (.3, .8)), n[:, 2] * .95 + k * .35 + .05); q = np.clip(up_ * moss + sstep(.8, .0, v[:, 2] / z0 + k * .8) * moss * st.pick(.7, .25, .5), 0, .92); c = np.asarray(base) * (1 + st.pick(.16, .12, .0) * vnoise(v * [1, 1, .6], .38, seed + 3, 2))[:, None]
        li = sstep(.22, .42, vnoise(v * [1, 1, .55], 1.5, seed + 11, 3)) * st.pick(.8, .55, 0); c = c * (1 + li[:, None] * np.array(st.pick((.10, .14, .08), (.12, .16, .10), (0, 0, 0)))); dp = sstep(1.1, .0, v[:, 2] / z0 + .5 * vnoise(v * [1, 1, .4], 1.6, seed + 17, 2)); c = c * (1 - dp[:, None] * np.array(st.pick((.34, .38, .42), (.25, .25, .28), (.42, .52, .30)))); return c + (c * mc - c) * q[:, None]
    return f
# ------------------------------------------------------------------ foliage on the skeleton
def leafspots(T, rmax, n, out=None, jit=.25, tipw=2.):
    """points on the thin wood, more towards the ends: position, branch direction"""
    g = T.g; i = np.flatnonzero((T.par >= 0) & (T.r <= rmax));
    if len(i) == 0 or n == 0: return np.zeros((0, 3)), np.zeros((0, 3))
    leaf = np.ones(len(T.P), bool); leaf[T.par[T.par >= 0]] = False; w = 1 + leaf[i] * tipw; j = g.choice(i, n, p=w / w.sum()); a, b = T.P[T.par[j]], T.P[j]; t = np.where(leaf[j], g.uniform(.3, 1., n), g.random(n))[:, None]; return a + (b - a) * t + g.normal(0, jit * .35, (n, 3)), nz(b - a + 1e-9)
def near(pos, C):
    """nearest lobe (scaled distance): index, outward direction, 0 centre .. 1 rim"""
    c, r = C[:, :3], C[:, 3:6]; q = (pos[:, None] - c[None]) / r[None]; d = np.linalg.norm(q, axis=2); k = d.argmin(1); i = np.arange(len(pos)); return k, nz(q[i, k] / r[k] + 1e-9), d[i, k]
def inlobes(g, C, dens, shell=.5, low=-.55):
    """attraction points: in every lobe, thicker towards the upper rim"""
    o = []
    for c in C: n = max(8, int(dens * (c[3] * c[4] * c[5]) ** (2 / 3))); d = nz(g.normal(0, 1, (n * 2, 3))); d = d[d[:, 2] > low][:n]; o.append(c[:3] + d * (shell + (1 - shell) * g.random((len(d), 1)) ** .5) * c[3:6])
    return np.concatenate(o)
def leafage(T, C, cell, n, size, rmax, st, seed=0, up=.15, outw=.45, wild=.5, face=(.75, .5, .45), droop=.18, arch=.15, jit=.3, tint=None, vox=.9, **kw):
    """n branchlet cards over the twigs"""
    g = T.g; n = int(n * L3(st, 1, .42, .17)); size = size * L3(st, 1, 1.45, 2.1); p, d = leafspots(T, rmax, n, jit=jit);
    if len(p) == 0: return Part()
    _, o, _ = near(p, C); z = size * g.uniform(.72, 1.18, len(p)); y = nz(d * .8 + o * outw + UP * up + g.normal(0, wild, (len(p), 3)) * .6); nr = nz(UP * face[0] + o * face[1] + g.normal(0, face[2], (len(p), 3))); t = leaftint(st, g, p + y * z[:, None] * .5, nr, z, seed, vox=vox, **(tint or {})); cs = cell if isinstance(cell, (list, tuple)) else [cell]; k = g.integers(0, len(cs), len(p)); return join([cards(st, c, p[k == i], y[k == i], nr[k == i], z[k == i], t[k == i], g, droop, arch, **kw) for i, c in enumerate(cs)])
def ico(n):
    t = (1 + 5 ** .5) / 2; v = nz(np.array([(-1, t, 0), (1, t, 0), (-1, -t, 0), (1, -t, 0), (0, -1, t), (0, 1, t), (0, -1, -t), (0, 1, -t), (t, 0, -1), (t, 0, 1), (-t, 0, -1), (-t, 0, 1)], float)); f = np.array([(0, 11, 5), (0, 5, 1), (0, 1, 7), (0, 7, 10), (0, 10, 11), (1, 5, 9), (5, 11, 4), (11, 10, 2), (10, 7, 6), (7, 1, 8), (3, 9, 4), (3, 4, 2), (3, 2, 6), (3, 6, 8), (3, 8, 9), (4, 9, 5), (2, 4, 11), (6, 2, 10), (8, 6, 7), (9, 8, 1)])
    for _ in range(n):
        E = np.sort(np.concatenate([f[:, [0, 1]], f[:, [1, 2]], f[:, [2, 0]]]), 1); u, inv = np.unique(E, axis=0, return_inverse=True); k = len(v); v = np.concatenate([v, nz(v[u].sum(1))]); a, b, c = (inv.reshape(-1).reshape(3, -1) + k); f = np.concatenate([np.stack([f[:, 0], a, c], 1), np.stack([a, f[:, 1], b], 1), np.stack([c, b, f[:, 2]], 1), np.stack([a, b, c], 1)])
    return v, np.c_[f, np.full(len(f), -1)]
def puff(st, C, cell, size, dens, g, seed=0, ramp=None, core=True, low=-.80, lift=.42, droop=.10, arch=.10, kc=.74, top=0.):
    """stylish crown: every lobe is a sculpted cushion covered with overlapping leaves; teal below, warm on the sun side"""
    o = []; P, D, N, Z = [], [], [], []; size = size * L3(st, 1, 1.5, 2.3); dens = dens * L3(st, 1, .42, .17)
    for i, c in enumerate(C):
        r = c[3:6]; n = int(dens * 4 * np.pi * (r[0] * r[1] * r[2]) ** (2 / 3) / size ** 2); k = np.arange(n) + .5; z = 1 - (1 - low) * k / n; a = k * np.pi * (1 + 5 ** .5) + i; d = np.stack([np.sqrt(np.maximum(1 - z * z, 0)) * np.cos(a), np.sqrt(np.maximum(1 - z * z, 0)) * np.sin(a), z], 1); b = 1 + .16 * vnoise(d * 1.4 + i * 3.1, 1., seed + i, 2); p = c[:3] + d * r * b[:, None] * .96; nn = nz(d / r)
        q = (p[:, None] - C[None, :, :3]) / C[None, :, 3:6]; q = np.linalg.norm(q, axis=2); q[:, i] = 9; ok = q.min(1) > .86; p, nn = p[ok], nn[ok]; tn = ortho(-UP + g.normal(0, .34, p.shape) + nn * [1, 1, 0] * .5, nn); y = nz(tn * (1 - lift) + nn * lift + g.normal(0, .10, p.shape)); s = size * g.uniform(.8, 1.2, len(p)); P.append(p - y * s[:, None] * .35); D.append(y); N.append(nn); Z.append(s)
        if core: v, f = ico(L3(st, 2, 1, 1)); vv = c[:3] + v * r * (kc * (1 + .12 * vnoise(v * 1.4 + i * 3.1, 1., seed + i, 2)))[:, None]; b = boxuv(Part(vv, f, m=mid('mossbed'))); t = np.clip(.40 + .42 * (v @ SUN) + .06 * v[:, 2], 0, 1); o.append(b.tint(cramp(np.minimum(steps(t), .62), ramp or STEAL) ** 1.9))
    P, D, N, Z = [np.concatenate(q) for q in (P, D, N, Z)]; t = leaftint(st, g, P + D * Z[:, None] * .4, N, Z * .55, seed, ramp); cs = cell if isinstance(cell, (list, tuple)) else [cell]; k = g.integers(0, len(cs), len(P)); return join(o + [cards(st, c, P[k == i], D[k == i], N[k == i], Z[k == i], t[k == i], g, droop, arch, tap=(.7, 1., .9), dark=.86) for i, c in enumerate(cs)])
# ------------------------------------------------------------------ things that grow on trees
def hangers(st, T, n, size, cell='beard', rlo=.02, rhi=.5, zmin=2.5, seed=3, tint=(1, 1, 1)):
    """moss beards, rootlets: cards hanging from the undersides"""
    g = np.random.default_rng(seed); n = int(n * L3(st, 1, .5, .2)); i = np.flatnonzero((T.par >= 0) & (T.r >= rlo) & (T.r <= rhi) & (T.P[:, 2] > zmin))
    if len(i) == 0 or n == 0: return Part()
    d = T.P[i] - T.P[T.par[i]]; w = np.linalg.norm(d[:, :2], axis=1) + .02; m = max(2, n // 6); n = m * 4; j = np.repeat(g.choice(i, m, p=w / w.sum()), 4); a, b = T.P[T.par[j]], T.P[j]; k = np.tile(np.array([1., .72, .5, .34]), m); p = a + (b - a) * g.random((n, 1)); p[:, 2] -= T.r[j] * .7; h = nz((b - a) * [1, 1, 0] + [1e-3, 0, 0]); s = np.minimum(size * np.repeat(g.uniform(.55, 1.25, m), 4) * k * g.uniform(.85, 1.15, n), p[:, 2] - .4); _, x0, y0, w_, h_ = CELL[cell]
    return hang(st, cell, p, h, s, g, np.asarray(tint) * (g.uniform(.65, 1.1, n))[:, None])
def hang(st, cell, p, along, s, g, tint, wide=1.):
    """cards whose upper edge is fixed: the picture hangs from the top of its cell. along = direction of the branch"""
    n = len(p); sh, x0, y0, w, h = CELL[cell]; y0 = 1 - y0 - h; na, nb = L3(st, (3, 4), (3, 3), (2, 2)); A, B = np.meshgrid(np.linspace(-1, 1, na), np.linspace(0, 1, nb), indexing='ij'); W = (s * w / h * wide)[:, None, None]; f = g.choice([-1., 1.], n)[:, None, None]; o = np.cross(along, UP); sw = g.normal(0, .10, n)[:, None, None]; V = p[:, None, None] + along[:, None, None] * (A * W / 2)[..., None] - UP * (B[None] * s[:, None, None])[..., None] + o[:, None, None] * ((A ** 2 * W * .12 + np.sin(B * 2.2) * sw * s[:, None, None]))[..., None]
    U = np.stack([x0 + w * (.5 + .4985 * A * f), np.broadcast_to(y0 + h * (.9985 - .997 * B), (n, na, nb))], -1); i, j = np.meshgrid(np.arange(na - 1), np.arange(nb - 1), indexing='ij'); i, j = i.ravel(), j.ravel(); q = np.stack([i * nb + j, i * nb + j + 1, (i + 1) * nb + j + 1, (i + 1) * nb + j], 1); return Part(V.reshape(-1, 3), (q[None] + (np.arange(n) * na * nb)[:, None, None]).reshape(-1, 4), U.reshape(n, -1, 2)[:, q].reshape(-1, 4, 2), mid(sh), np.repeat(np.broadcast_to(tint, (n, 3)), na * nb, 0).copy())
def fungus(st, r, g, n=9):
    """bracket fungus: half disc with rings, back at y = 0, pointing to -y"""
    a = np.linspace(0, np.pi, n); pr = [(0, .0), (.55, .16), (.92, .10), (1, 0), (.90, -.10), (.4, -.20), (0, -.28)]; P = np.array([[(-math.cos(t) * q * r * 1.15, -math.sin(t) * q * r, z * r) for q, z in pr] for t in a]); p = grid(P, 'limewash'); p = p.flip() if normals(p)[len(pr) * (n // 2) + 1, 2] < 0 else p; k = np.hypot(p.v[:, 0], p.v[:, 1]) / r; return p.tint(np.where((p.v[:, 2] < -.02 * r)[:, None], st.pick((.95, .86, .68), (.85, .78, .62), (1, .92, .8)), cramp(np.clip(k, 0, 1), st.pick([(0, '#5a3a24'), (.6, '#9a6a3e'), (.85, '#d9b27a'), (1, '#f2e2c0')], [(0, '#2c221b'), (.6, '#5a4636'), (.85, '#93806a'), (1, '#c4b8a0')], [(0, '#c9486a'), (.6, '#ff7f6a'), (.85, '#ffc08a'), (1, '#fff0d0')]))))
def ferns(st, pos, nr, size, g, k=7, cell='fern', tint=None):
    """rosettes of arching fronds"""
    pos = np.asarray(pos, float).reshape(-1, 3); n = len(pos); k = L3(st, k, max(4, k // 2), 3)
    if n == 0: return Part()
    nr = np.broadcast_to(nr, (n, 3)); F_ = [frame(q) for q in nr]; P, D, N, Z = [], [], [], []
    for i in range(n):
        a = 2 * np.pi * (np.arange(k) + g.random(k) * .7) / k; e = g.uniform(.5, 1.15, k); d = np.stack([np.cos(a) * np.cos(e), np.sin(a) * np.cos(e), np.sin(e)], 1); m = np.stack([-np.cos(a) * np.sin(e), -np.sin(a) * np.sin(e), np.cos(e)], 1); P.append(np.repeat(pos[i:i + 1], k, 0)); D.append(d @ F_[i].T); N.append(m @ F_[i].T); Z.append(np.broadcast_to(size, (n,))[i] * g.uniform(.7, 1.15, k))
    P, D, N, Z = [np.concatenate(q) for q in (P, D, N, Z)]; t = g.uniform(.7, 1.08, len(P))[:, None] * (np.array(st.pick((1, 1, 1), (1, 1, 1), hexc('#57bd8c'))) if tint is None else np.asarray(tint)); return cards(st, cell, P, D, N, Z, t, g, .55, .10, 1., (1, 1, 1), L3(st, (3, 5), (2, 3), (2, 3)), .7)
# ------------------------------------------------------------------ trunks that are looked at from close by
def bole(T, m, st, n=72, zd=4.2, dz=.075, flare=(.42, .8, 6, 5.), ridge=.016, lump=.05, burls=(), tint=None, seed=0, vs=.6):
    """straight trunk as one dense tube: buttresses, burls, plates of bark. Returns the part and a function (z, angle, offset) -> points on its skin"""
    g = np.random.default_rng(seed); c = T.chains()[0]; q = catmull(np.c_[T.P[c], T.r[c]], 3); S = np.r_[0, np.linalg.norm(np.diff(q[:, :3], axis=0), axis=1).cumsum()]; k = L3(st, 1, 2.6, 6); n = L3(st, n, max(12, n // 4), 7); s = [0.]; d = dz * k
    while s[-1] < S[-1]: s.append(s[-1] + d); d = min(d * (1.0 if s[-1] < zd else 1.09), .75 * k ** .6)
    s = np.r_[np.array(s[:-1]) * S[-1] / max(s[-2], 1e-6) if False else np.array(s[:-1]), S[-1]]; P = np.stack([np.interp(s, S, q[:, i]) for i in range(3)], 1); r = np.interp(s, S, q[:, 3]); P[0, 2] = -.3; a = 2 * np.pi * np.arange(n) / n; amp, hh, nb, sh = flare; ang = 2 * np.pi * (np.arange(nb) + g.uniform(-.3, .3, nb)) / nb; wt = g.uniform(.6, 1.25, nb); hs = hh * g.uniform(.7, 1.35, nb); tw = g.uniform(-.25, .25, nb); W, X, Y = frames(P); br = [(z, t, b, h) for z, t, b, h in burls]
    def rad(z, a, r):
        z = z[..., None]; e = 0
        for A_, w, H_, t in zip(ang, wt, hs, tw): e = e + w * np.exp(sh * (np.cos(a - A_ - t * np.exp(-np.maximum(z, 0) / H_)) - 1)) * np.exp(-np.maximum(z, 0) / H_)
        R = r[..., None] * (1 + amp * (.35 * np.exp(-np.maximum(z, 0) / (hh * .5)) + e))
        for zb, t, b, h in br: R = R + h * np.exp(-(((z - zb) / b) ** 2 + ((np.angle(np.exp(1j * (a - t)))) * r[..., None] / b) ** 2))
        return R
    R = rad(P[:, 2], a[None], r); D = X[:, None] * np.cos(a)[None, :, None] + Y[:, None] * np.sin(a)[None, :, None]; V = P[:, None] + D * R[..., None]; f = V.reshape(-1, 3); wr = np.stack([np.broadcast_to(np.cos(a), R.shape) * r[:, None] * 6, np.broadcast_to(np.sin(a), R.shape) * r[:, None] * 6, np.broadcast_to(P[:, 2:], R.shape) * vs], -1).reshape(-1, 3); fade = np.clip(r / r[0], .25, 1)[:, None]; pl = 1 - np.abs(vnoise(wr, 1., seed + 1, 2)) * 2.4; R = R + (vnoise(f, .8, seed, 2).reshape(R.shape) * lump + pl.reshape(R.shape) * ridge * L3(st, 1, .5, 0)) * fade; p = ptube(P, R, n, m, us=1.)
    tip = c[-1] in T.broken; end = snag(P[-1], P[-1] - P[-2], float(r[-1]), T.g, m, st) if tip else Part()
    if tint is not None: p.c = p.c * tint(p.v, normals(p))
    def surf(z, a, off=0.): i = np.interp(z, P[:, 2], np.arange(len(P))); c_ = np.stack([np.interp(z, P[:, 2], P[:, j]) for j in range(3)], -1); X1, Y1 = X[np.round(i).astype(int)], Y[np.round(i).astype(int)]; rr = np.interp(z, P[:, 2], r); dr = X1 * np.cos(a)[..., None] + Y1 * np.sin(a)[..., None]; R0 = np.take_along_axis(rad(z, a[..., None], rr), np.zeros(z.shape + (1,), int), -1)[..., 0]; q = c_ + dr * R0[..., None]; return q + dr * (vnoise(q.reshape(-1, 3), .8, seed, 2).reshape(z.shape) * lump * np.clip(rr / r[0], .25, 1) + off)[..., None]
    return p + end, surf
def robe(st, surf, z0, z1, g, front=-1.57, tint=None, knots=True, tails=2):
    """monk's cloth wound round a trunk: folds that gather towards the knot, hems tucked in, two tails"""
    na, nb = L3(st, st.pick((96, 31), (96, 31), (72, 19)), (28, 7), (14, 4)); a = np.linspace(-np.pi, np.pi, na + 1)[:-1]; b = np.linspace(0, 1, nb); A, B = np.meshgrid(a, b, indexing='ij'); zc = (z0 + z1) / 2; h = z1 - z0; pin = np.exp(-(A / .42) ** 2) * (.52 if knots else 0); per = np.stack([np.cos(A), np.sin(A), B * 0], -1).reshape(-1, 3); w1 = vnoise(per * 1.1 + 5, 1.3, 11, 2).reshape(A.shape); w2 = vnoise(np.c_[per[:, :2] * 2.2, B.ravel() * 3.2], 1., 12, 2).reshape(A.shape)
    sg = st.pick(.05, .16, .10); Z = zc + (B - .5) * h * (1 - pin) + sg * np.cos(A) * -1 * .5 + w1 * st.pick(.03, .09, .02); f = np.sin((B - .5) * (1 + pin * .25) * st.pick(33, 27, 16) + w1 * 3.4 + w2 * 1.9 + A * .8); f = np.sign(f) * np.abs(f) ** 1.3 * (.62 + .38 * np.clip(w2 * 1.8 + .4, 0, 1)); off = st.pick(.040, .046, .060) + f * st.pick(.024, .028, .036) + w2 * .012 + pin * .03; e = (np.minimum(B, 1 - B) < .5 / (nb - 1)); off = np.where(e, -.05, off)
    if st.k == 'H': Z = Z - np.where(B < .12, 0, 0); Z = Z + (B < .3) * np.clip(vnoise(per * 2.6, 1., 13, 2).reshape(A.shape), 0, 1) * .30 * (.3 - B) / .3
    P = surf(Z, A + front, off); u = np.linspace(0, 2 * np.pi * .8, na + 1); p = grid(P, 'cloth', np.stack([np.broadcast_to(u[:, None], (na + 1, nb)), np.broadcast_to(b * h, (na + 1, nb))], -1), wu=True); p = p.flip() if ((normals(p) * (p.v - [*p.v.mean(0)[:2], 0]))[:, :2].sum() < 0) else p; c = np.asarray(tint if tint is not None else st.pick((1., .47, .05), (.62, .30, .10), (1., .50, .12)), float); shade = (1 + .26 * f - .06 * pin).reshape(-1, 1); p.c = c * np.clip(shade, .55, 1.12) * np.array([1, 1, 1.]); o = [p]
    if knots:
        ctr = surf(np.array([zc - sg * .5]), np.array([front]), np.array([.105]))[0]; F0 = surf(np.array([zc - sg * .5]), np.array([front]), np.array([1.]))[0] - ctr; N = nz(F0 * [1, 1, 0]); S_ = np.cross(UP, N); s = st.pick(1., 1., 1.5); v, fa = ico(L3(st, 3, 2, 1)); fold = 1 + .16 * np.sin(v[:, 0] * 9 + v[:, 2] * 6) + .08 * np.sin(v[:, 2] * 17); q = v * fold[:, None] * np.array([.085, .062, .10]) * s; o.append(boxuv(Part(ctr + q[:, :1] * S_ + q[:, 1:2] * N + q[:, 2:] * UP, fa, m=mid('cloth')).flip()).tint(c * .95))
        for k in range(tails):
            sd = -1 if k == 0 else 1; L = (.62 if k == 0 else .46) * s * st.pick(1, 1.35, 1.1); nb2, na2 = L3(st, (13, 6), (5, 3), (3, 2)); t = np.linspace(0, 1, nb2); x = np.linspace(-1, 1, na2); T_, X1 = np.meshgrid(t, x, indexing='ij'); wd = (.028 + .095 * T_ ** .7) * s; px = sd * (.03 + .13 * T_ ** .8 * s) + X1 * wd; py = -.02 + .03 * T_ + .030 * np.sin(T_ * 5 + k) + .022 * np.sin(X1 * 5 + T_ * 7 + k) * (1 + T_); pz = -T_ * L + .05 * X1 * T_ * sd; 
            if st.k == 'H': pz = pz * (1 - .25 * (T_ > .8) * np.abs(np.sin(X1 * 7)))
            Q = ctr + px[..., None] * S_ + py[..., None] * N + pz[..., None] * UP; q = grid(Q, 'cloth').tint(c); q = q.flip() if normals(q)[:, :].mean(0) @ N < 0 else q; o += [q, q.flip().mv(*(-N * .006))]
    return join(o)
def rootrun(g, r, n, L=3.2, z=.9, wide=.34, a0=0., dive=.12, wig=.35, seg=8, base=(0, 0), only=None, drop=0.):
    """roots that leave the trunk as ribs and run into the ground: list of (points, radii)"""
    o = []
    for i in range(n):
        a = a0 + 2 * np.pi * (i + g.uniform(-.28, .28)) / n; 
        if only is not None and not only(a): continue
        l = r * L * g.uniform(.65, 1.3); t = np.linspace(0, 1, seg); rho = r * .42 + (l - r * .42) * t; zz = z * g.uniform(.75, 1.25) * np.exp(-t * 4.2) * 1.05 - dive * t ** 1.5 - .02; aa = a + np.cumsum(g.normal(0, wig / seg, seg)) * t; q = np.stack([base[0] + rho * np.cos(aa), base[1] + rho * np.sin(aa), zz - drop], 1); o.append((q, r * wide * g.uniform(.75, 1.2) * (1 - .78 * t ** .75)))
    return o
def ring(n, R, z, r, g, a0=0., flat=.62, jr=.12, jz=.4, ja=.18, sq=(1, 1)):
    """n lobes on a circle"""
    a = a0 + 2 * np.pi * (np.arange(n) + g.uniform(-ja, ja, n)) / n; q = R * (1 + g.uniform(-jr, jr, n)); s = r * g.uniform(.82, 1.2, n); return np.stack([np.cos(a) * q * sq[0], np.sin(a) * q * sq[1], z + g.uniform(-jz, jz, n), s, s * g.uniform(.85, 1.1, n), s * flat], 1)
def spine(st, H, n, lean=(0, 0), amp=0., phase=0., base=(0, 0)): t = np.linspace(0, 1, n); return np.stack([base[0] + lean[0] * t ** 1.5 + amp * np.sin(np.pi * 2 * t * .8 + phase) * t ** .7 - amp * math.sin(phase) * 0, base[1] + lean[1] * t ** 1.5 + amp * .6 * np.sin(np.pi * 2 * t * .65 + phase + 1.1) * t, H * t], 1)
def breaks(T, g, n, rlo, rhi, zmin=3.):
    """where a ruined tree lost its limbs"""
    i = np.flatnonzero((T.r > rlo) & (T.r < rhi) & (T.P[:, 2] > zmin) & (T.par > 0)); return g.choice(i, min(n, len(i)), replace=False) if len(i) else []
def centre(p): return p
# ------------------------------------------------------------------ yang na
def yang(st, seed, H, r0, lean, prof, nl, zb, stubs=5, fork=False):
    g = np.random.default_rng(seed); T = Tree(st, seed); n = 44; sp = spine(st, H * .95, n, lean, st.pick(.12, .22, .75), seed); sp[:, :2] += wander(g, n, st.pick(.10, .25, .1))[:, :2]; T.path(sp); C = []
    N = st.pick(int(nl * 1.6), nl, max(8, int(nl * .62))); k = np.arange(N); hh = zb + (1 - zb) * ((k + .5) / N) ** .92; R = np.interp(hh, *zip(*prof)); a = k * 2.39996 + g.uniform(-.35, .35, N); cx = np.interp(hh * H, sp[:, 2], sp[:, 0]); cy = np.interp(hh * H, sp[:, 2], sp[:, 1]); s = g.uniform(1.45, 2.75, N) * st.pick(1, 1, 1.5) * (1.12 - .25 * hh); C = np.stack([cx + np.cos(a) * R * g.uniform(.72, 1.1, N), cy + np.sin(a) * R * g.uniform(.72, 1.1, N), hh * H + g.uniform(-.9, .9, N), s, s * g.uniform(.85, 1.15, N), s * st.pick(.58, .62, .66)], 1); C = np.concatenate([C, [[sp[-1, 0], sp[-1, 1], H * .985, 2.3, 2.1, 1.7 * st.pick(1, 1, 1.35)]]])
    T.scaffold(C, H * (zb - .10), .8, .30, .55, .06, 1.0); lim = np.concatenate([l[len(l) // 3:] for l in T.limbs] + [np.arange(n - 6, n)]); T.colonise(inlobes(g, C, st.pick(11, 6, 4) * L3(st, 1, .5, .25)), .52 * L3(st, 1, 1.5, 2.2), .62 * L3(st, 1, 1.4, 2), .16, .20, lim); T.radii(st.pick(.013, .014, .03), r0); T.relax(2, n); z = T.P[:, 2]; T.r[:n] *= 1 + .16 * (1 - np.clip(z[:n] / (H * zb), 0, 1))
    if st.k == 'H': T.cut(np.r_[breaks(T, g, 9, .05, .17, H * .4), [int(np.argmin(np.abs(T.P[:n, 2] - H * .90)))] if fork else []].astype(int))
    bt = barktint(st, seed, st.pick(.35, .8, .15), 2.4); bu = [(g.uniform(2.6, H * zb), g.uniform(0, 6.28), g.uniform(.16, .34), g.uniform(.05, .15)) for _ in range(st.pick(9, 14, 4))]; tr, sf = bole(T, 'barkyang', st, st.pick(72, 72, 40), 4.4, st.pick(.075, .075, .12), st.pick((.36, .75, 6, 5.), (.46, 1.0, 6, 5.), (.62, 1.1, 5, 3.)), st.pick(.016, .024, .008), st.pick(.045, .07, .05), bu, bt, seed); o = [tr, T.tubes('barkyang', L3(st, 0, .022, .05), first=False, tint=lambda P, r: np.clip(1 - .22 * (r < .05), 0, 1)[:, None] * np.ones(3) * st.pick(1, .85, 1))]
    for i in range(stubs):                                                    # pruned limbs left as short stumps on the bole
        z_ = g.uniform(H * .24, H * zb); a_ = g.uniform(0, 6.28); q = sf(np.array([z_]), np.array([a_]), np.array([-.10]))[0]; e = sf(np.array([z_]), np.array([a_]), np.array([.9]))[0]; d = nz(nz(e - q) + UP * .45); L = g.uniform(.3, 1.1) * st.pick(1, 1.7, .7); rr = g.uniform(.055, .12) * st.pick(1, 1.1, 1.5); t = np.linspace(0, 1, 5); P = q + d * (t * L)[:, None] + UP * (t ** 2 * L * .15)[:, None]; o += [ptube(P, rr * (1 + .5 * np.exp(-t * 6)) * (1 - .15 * t), st.n(10, 5), 'barkyang'), snag(P[-1], d, rr * .85, g, 'barkyang', st)]
    o.append(robe(st, sf, 1.62, st.pick(2.36, 2.22, 2.55), g))
    if st.k == 'N': o += [leafage(T, C, 'yang', 8200, .82, .045, st, seed, .28, .5, .7, (.75, .5, .6), .16, .24, jit=.5, res=(3, 2) if st.lod == 0 else (2, 2)), epiphytes(st, T, g, 9, .10, .5, H * .5)]
    elif st.k == 'H': o += [leafage(T, C, ['yang', 'deadtwig'], 420, 1.15, .03, st, seed, -.05, .3, .6, tint=dict(yellow=0.)), hangers(st, T, 95, 1.9, 'beard', .03, .3, H * .4, seed), hangers(st, T, 26, 3.4, 'rootlets', .05, .3, H * .4, seed + 1), shelf(st, sf, g, 10, 1., 8.)]
    else: o.append(puff(st, C, 'yang', 1.5, 2.5, g, seed))
    return join(o)
def epiphytes(st, T, g, n, rlo, rhi, zmin, size=.55):
    """ferns and orchids that sit on the big limbs"""
    i = np.flatnonzero((T.r > rlo) & (T.r < rhi) & (T.P[:, 2] > zmin) & (T.par >= 0)); n = int(n * L3(st, 1, .5, 0))
    if not len(i) or not n: return Part()
    j = g.choice(i, min(n, len(i)), replace=False); d = T.dirs()[j]; nr = ortho(np.repeat(UP[None], len(j), 0) + g.normal(0, .25, (len(j), 3)), d); return ferns(st, T.P[j] + nr * T.r[j][:, None] * .9, nr, size * g.uniform(.6, 1.2, len(j)), g, 9)
def shelf(st, sf, g, n, z0, z1, size=.15):
    """bracket fungi in rows on a trunk"""
    f = fungus(st, 1., g, L3(st, 9, 5, 4)); o = []; n = int(n * L3(st, 1, .6, 0)); a = g.uniform(0, 6.28); z = g.uniform(z0, z1)
    for i in range(n):
        if i % 4 == 0: a = g.uniform(0, 6.28); z = g.uniform(z0, z1)
        z += g.uniform(.12, .3); a += g.uniform(-.25, .25); q = sf(np.array([z]), np.array([a]), np.array([-.02]))[0]; e = sf(np.array([z]), np.array([a]), np.array([.5]))[0]; d = nz((e - q) * [1, 1, 0]); o.append(f.sc(size * g.uniform(.5, 1.3)).rot('z', math.degrees(math.atan2(d[1], d[0])) + 90).mv(*q))
    return join(o)
@asset('YangNa_A', GR, 'ต้นยางนา ถนนเชียงใหม่-ลำพูน ต้นที่ 1')
def yang_a(st): return yang(st, 11, 32., .70, (.5, -.3), [(.50, 2.8), (.62, 5.2), (.76, 6.6), (.90, 5.2), (1, 1.6)], 15, .56)
@asset('YangNa_B', GR, 'ต้นยางนา ถนนเชียงใหม่-ลำพูน ต้นที่ 2')
def yang_b(st): return yang(st, 47, 34.5, .82, (-1.5, .7), [(.44, 2.6), (.58, 4.6), (.70, 7.2), (.86, 6.4), (1, 2.4)], 18, .50, 8, True)
# ------------------------------------------------------------------ wide trees with near limbs
def broad(st, seed, sp, C, m, r0, zmin, tip, rmin, vox, dens=11, step=.5, kill=.6, up=.10, wob=.24, rise=.3, bal=.35, lwob=.07, lift=.7, k=.6, roots=(), lump=.06, moss=(.4, .8, .15), base=(1, 1, 1), cuts=(7, .05, .2), hd=.45, sd=.35, enter=.5, relax=2, tw=1.):
    """trunk line sp, lobes C -> tree skeleton with wood"""
    g = np.random.default_rng(seed); T = Tree(st, seed); n = len(sp); T.path(sp); T.scaffold(C, zmin, step * 1.4, bal, rise, lwob, lift, enter=enter); lim = np.concatenate([l[len(l) // 3:] for l in T.limbs]); T.colonise(inlobes(g, C, dens * st.pick(1, hd, sd) * L3(st, 1, .5, .25)), step * L3(st, 1, 1.5, 2.2), kill * L3(st, 1, 1.4, 2), up, wob, lim); T.radii(tip * st.pick(1, 1.1, 2.2), r0); T.relax(relax, n)
    if st.k == 'H': T.cut(breaks(T, g, cuts[0], cuts[1], cuts[2], zmin))
    v = vox * L3(st, 1, 2.0, 3.4) * st.pick(1, 1, 1.35); rm = max(rmin, v * .8); bt = barktint(st, seed, st.pick(*moss), 1.6, base); w = T.wood(rm, v, m, k, roots, bt, lump * L3(st, 1, .7, .3)); b_ = np.asarray(base); return T, w + T.tubes(m, L3(st, 0, .5, 1.2) * .03, rm, tint=lambda P, r: b_ * np.clip(1 - .22 * (r < .05), 0, 1)[:, None])
@asset('RainTree', GR, 'ต้นจามจุรี (ฉำฉา)')
def raintree(st):
    seed = 21; g = np.random.default_rng(seed); sp = spine(st, 3.6, 7, (.35, .2), st.pick(.08, .2, .35), 1.); q = st.pick(0, 0, 1)
    C = np.concatenate([ring(4, 3.2, 14.6, 2.9, g, .3, .46), ring(8, 7.6, 12.9, 3.0, g, .1, .46), ring(12, 11.6, 10.4, 2.7, g, .25, .48, ja=.25)]) if not q else np.concatenate([ring(1, .8, 13.8, 4.4, g, 0, .55), ring(5, 6.4, 12.2, 3.9, g, .3, .52), ring(7, 10.6, 9.6, 3.4, g, .0, .52)]); C[:, 2] += st.pick(0, 0, -.6)
    T, w = broad(st, seed, sp, C, 'barkyang', .82, 2.6, .011, .16, .105, 9, .62, .72, .06, .24, .22, .45, .07, .45, .7, rootrun(g, .85, 9, 3.4, 1.1, .36), .07, (.75, .85, .2), st.pick((.60, .53, .47), (.80, .78, .76), (1, 1, 1)), (10, .07, .24)); o = [w]
    if st.k == 'N': o += [leafage(T, C, 'rain', 11500, .80, .040, st, seed, .05, .5, .75, (.95, .35, .75), .20, .22, tint=dict(clump=.8), res=(3, 2) if st.lod == 0 else (2, 2)), epiphytes(st, T, g, 30, .11, .5, 3.2, .6)]
    elif st.k == 'H': o += [leafage(T, C, ['rain', 'deadtwig'], 420, 1.15, .035, st, seed, -.1, .3, .6, tint=dict(yellow=0.)), hangers(st, T, 190, 2.1, 'beard', .04, .4, 3., seed), hangers(st, T, 40, 3.2, 'rootlets', .06, .4, 4., seed + 1), epiphytes(st, T, g, 14, .12, .5, 3.2, .6)]
    else: o.append(puff(st, C, 'rain', 1.5, 1.25, g, seed, low=-.55))
    return join(o)
def props(st, T, g, n, R, zlim, cloth=True):
    """painted forked poles that hold up the holy tree (mai kham)"""
    o = []; i = np.flatnonzero((T.r > .07) & (T.P[:, 2] > zlim[0]) & (T.P[:, 2] < zlim[1])); h = np.linalg.norm(T.P[i, :2], axis=1); i = i[(h > R[0]) & (h < R[1])]; a = np.arctan2(T.P[i, 1], T.P[i, 0]); cl = st.pick([(.92, .90, .85), (.80, .62, .40), (.78, .70, .55)], [(.45, .42, .38), (.36, .30, .24)], [(1, .95, .88), (1, .55, .42), (1, .80, .36)])
    for k in range(n):
        if not len(i): break
        b = 2 * np.pi * (k + .3) / n - np.pi; j = i[np.argmin(np.abs(np.angle(np.exp(1j * (a - b)))) + g.random(len(i)) * .25)]; t = T.P[j] - UP * T.r[j] * .95; out = nz(T.P[j] * [1, 1, 0]); f = np.array([*(t[:2] + out[:2] * g.uniform(.5, 1.1) + g.normal(0, .15, 2)), -.05]); d = nz(t - f); s = nz(np.cross(d, out)); L = np.linalg.norm(t - f); rr = g.uniform(.034, .05) * st.pick(1, 1, 1.5); fork = t - d * .42; q = np.linspace(0, 1, 7)[:, None]; P = f + (fork - f) * q + np.sin(q * np.pi) * s * g.uniform(-.06, .06); 
        if st.k == 'H' and k % 3 == 1: P = np.stack([P[:, 0], P[:, 1], np.minimum(P[:, 2], .06 + .06 * q[:, 0])], 1)
        c = np.array(cl[k % len(cl)]); o.append(ptube(P, rr * np.linspace(1.05, .85, 7), st.n(10, 5), 'teak').tint(c))
        if not (st.k == 'H' and k % 3 == 1): o += [ptube(np.array([fork - d * .05, fork + d * .20 + s * z * .10, t + d * .10 + s * z * (T.r[j] + .05)]), rr * np.array([.85, .75, .6]), st.n(8, 5), 'teak', cap=True).tint(c) for z in (-1, 1)]
        if cloth and st.k != 'H' and k % 2 == 0: z = .72; ctr = f + (fork - f) * z; o.append(ptube(ctr + d * np.linspace(-.13, .13, 6)[:, None], rr * np.array([.9, 1.35, 1.25, 1.4, 1.3, .9]), st.n(10, 6), 'cloth').tint(st.pick((1, .62, .12), (1, 1, 1), (1, .45, .40))))
    return join(o)
def strands(g, r, n, h, twist=.8, wide=.42, top=None):
    """stems grown together: extra runs that climb round the trunk"""
    o = []
    for i in range(n): a = 2 * np.pi * (i + g.uniform(-.25, .25)) / n; t = np.linspace(0, 1, 9); aa = a + twist * t * g.uniform(.3, 1.2) * g.choice([-1, 1]); q = r * (1.15 - .42 * t); c = top(t) if top is not None else np.zeros((9, 3)); o.append((np.stack([c[:, 0] + q * np.cos(aa), c[:, 1] + q * np.sin(aa), h * t - .1], 1), r * wide * g.uniform(.75, 1.25) * (1 - .55 * t)))
    return o
def trunkskin(P, r):
    """cylinder skin round a trunk line, for cloth"""
    P = np.asarray(P, float)
    def f(z, a, off=0.): c = np.stack([np.interp(z, P[:, 2], P[:, j]) for j in range(3)], -1); return c + np.stack([np.cos(a), np.sin(a), a * 0], -1) * (np.asarray(r(z, a)) + off)[..., None]
    return f
def skinof(p, P, z0, z1, n=48, pad=.0):
    """measured radius of a finished trunk round its line, smoothed: lets cloth sit on fused stems"""
    P = np.asarray(P, float); v = p.v[(p.v[:, 2] > z0) & (p.v[:, 2] < z1)]; c = np.stack([np.interp(v[:, 2], P[:, 2], P[:, j]) for j in range(2)], 1); d = v[:, :2] - c; a = np.arctan2(d[:, 1], d[:, 0]); r = np.linalg.norm(d, axis=1); ok = r < np.quantile(r, .5) * 1.8; b = ((a + np.pi) / (2 * np.pi) * n).astype(int) % n; R = np.array([r[ok & (b == i)].max() if (ok & (b == i)).any() else np.nan for i in range(n)]); R = np.where(np.isnan(R), np.nanmean(R), R); q = np.concatenate([R, R, R]); R = np.max([np.roll(q, i) for i in (-3, -2, -1, 0, 1, 2, 3)], 0)[n:2 * n]; R = (np.roll(R, 1) + R + np.roll(R, -1)) / 3 + pad; return trunkskin(P, lambda z, a: np.interp((a + np.pi) % (2 * np.pi), (np.arange(n) + .5) / n * 2 * np.pi, R, period=2 * np.pi))
@asset('BodhiTree', GR, 'ต้นศรีมหาโพธิ์กับไม้ค้ำ')
def bodhi(st):
    seed = 33; g = np.random.default_rng(seed); sp = spine(st, 5.0, 9, (.3, -.2), st.pick(.10, .25, .35), 2.)
    C = np.concatenate([ring(1, .5, 15.6, 2.4, g, 0, .7), ring(5, 3.4, 13.8, 2.5, g, .2, .68), ring(8, 6.0, 11.0, 2.4, g, .5, .66), ring(8, 7.6, 7.9, 2.1, g, .1, .66, ja=.3)]) if st.k != 'S' else np.concatenate([ring(1, .4, 14.2, 3.4, g, 0, .8), ring(5, 5.0, 11.2, 3.3, g, .3, .72), ring(6, 6.9, 7.4, 2.7, g, .0, .70)])
    T, w = broad(st, seed, sp, C, 'barkfig', .74, 3.0, .012, .12, .084, 11, .52, .62, .10, .24, .35, .4, .06, .6, .55, strands(g, .62, 8, 4.6) + rootrun(g, .85, 11, 3.6, .8, .26, .2), .05, (.45, .85, .15), st.pick((.95, .92, .86), (.95, .95, .95), (1, 1, 1)), (9, .06, .2)); o = [w, props(st, T, g, st.pick(9, 8, 6), (2.0, 5.2), (3.6, 8.))]
    sk = skinof(w, sp, 1.3, 2.2, pad=.01); o.append(robe(st, sk, 1.36, st.pick(1.86, 1.80, 2.0), g, -1.57, st.pick((1., .60, .06), (.60, .34, .12), (1., .66, .16))))
    if st.k != 'H': o.append(robe(st, sk, 1.90 if st.k == 'N' else 2.06, st.pick(2.16, 0, 2.36), g, -.9, st.pick((1, .82, .22), 0, (1, .42, .40)), True, 1))
    if st.k == 'N': o.append(leafage(T, C, 'bodhi', 6450, .80, .034, st, seed, -.05, .45, .65, (.75, .5, .6), droop=.26, arch=.24, res=(3, 2) if st.lod == 0 else (2, 2)))
    elif st.k == 'H': o += [leafage(T, C, ['bodhi', 'deadtwig'], 420, 1., .032, st, seed, -.2, .3, .6, tint=dict(yellow=0.)), hangers(st, T, 150, 1.8, 'beard', .04, .4, 3., seed), hangers(st, T, 50, 3.0, 'rootlets', .06, .4, 3.4, seed + 1)]
    else: o.append(puff(st, C, 'bodhi', 1.15, 1.35, g, seed))
    if st.lod == 0 and st.k != 'H': o.append(fallen(st, g, 60, 1.2, 5., ['heart', 'dead3'], .16))
    return join(o)
def fallen(st, g, n, r0, r1, cs, size, z=.012):
    """leaves on the ground round a foot"""
    n = int(n * L3(st, 1, .4, 0)); a = g.uniform(0, 6.28, n); r = r0 + (r1 - r0) * g.random(n) ** .8; p = np.stack([np.cos(a) * r, np.sin(a) * r, np.full(n, z) + g.random(n) * .015], 1); k = g.integers(0, len(cs), n); b = g.uniform(0, 6.28, n); d = np.stack([np.cos(b), np.sin(b), np.full(n, .05)], 1); nr = UP + g.normal(0, .16, (n, 3)); t = g.uniform(.6, 1., n)[:, None] * np.ones(3) * (st.pick(1, 1, 1)); return join([cards(st, c, p[k == i], d[k == i], nr[k == i], size * g.uniform(.6, 1.2, (k == i).sum()), t[k == i] * (hexc('#e8c95a') if st.k == 'S' and CELL[c][0] == 'foliage' else 1), g, -.10, -.10, tap=(1, 1, 1), res=(3, 3), dark=1.) for i, c in enumerate(cs)])
@asset('BanyanTree', GR, 'ต้นไทรย้อย')
def banyan(st):
    seed = 58; g = np.random.default_rng(seed); sp = spine(st, 4.2, 8, (.2, .3), st.pick(.10, .25, .3), .6)
    C = np.concatenate([ring(2, 1.6, 14.0, 2.8, g, 0, .62), ring(6, 5.0, 12.4, 2.8, g, .2, .60), ring(9, 8.6, 9.8, 2.7, g, .4, .60), ring(8, 10.4, 7.0, 2.2, g, .15, .62, ja=.3)]) if st.k != 'S' else np.concatenate([ring(1, .3, 13.4, 3.9, g, 0, .70), ring(5, 5.8, 11.4, 3.5, g, .3, .66), ring(6, 9.0, 7.8, 3.0, g, .0, .66)]); R = strands(g, .95, 11, 4.4, 1.1, .36) + rootrun(g, 1.25, 15, 3.7, .75, .20, .1, wig=.7, seg=11)
    gg = np.random.default_rng(5); T0 = Tree(st, seed); hero = st.k == 'H'; pil = []                # pillars: hanging roots that reached the ground
    for i in range(st.pick(13, 17, 7)): a = 2 * np.pi * i / st.pick(13, 17, 7) + gg.uniform(-.2, .2); d = gg.uniform(2.6, 7.4); h = gg.uniform(4.6, 6.6); t = np.linspace(0, 1, 9); x = np.array([math.cos(a) * d, math.sin(a) * d]); w = wander(gg, 9, .16); rr = gg.uniform(.045, .15) * st.pick(1, 1.05, 1.35); pil.append((x, h, rr, w, t))
    T, _ = None, None; T = Tree(st, seed); n = len(sp); T.path(sp); T.scaffold(C, 2.8, .75, .42, .25, .07, .55); lim = np.concatenate([l[len(l) // 3:] for l in T.limbs]); T.colonise(inlobes(g, C, 10 * st.pick(1, .5, .35) * L3(st, 1, .5, .25)), .55 * L3(st, 1, 1.5, 2.2), .66 * L3(st, 1, 1.4, 2), .06, .26, lim); T.radii(.012 * st.pick(1, 1.1, 2.2), .92); T.relax(2, n)
    if hero: T.cut(breaks(T, g, 10, .06, .20, 5.))
    big = np.flatnonzero((T.r > .075) & (T.P[:, 2] > 3.2)); thin = []
    for x, h, rr, w, t in pil:                                                # each pillar hangs from the nearest limb above it
        j = big[np.argmin(np.linalg.norm(T.P[big, :2] - x, axis=1))]; top = T.P[j]; b = np.array([top[0] + gg.normal(0, .3), top[1] + gg.normal(0, .3), -.15]); P = b + (top - b) * t[:, None] + w; P[:, 2] = b[2] + (top[2] - b[2]) * t; q = rr * (1 + 1.1 * np.exp(-t * 9) + .35 * np.exp(-(1 - t) * 10)); R.append((P, q))
        if rr > .08: R += [(a_ + [b[0], b[1], 0], b_) for a_, b_ in rootrun(gg, rr * 1.9, 5, 3.6, .25, .30, gg.random(), .06, .5, 6)]
        for _ in range(st.pick(2, 4, 1)): s = gg.normal(0, .10, 2); P2 = P + np.stack([s[0] * np.sin(t * np.pi * gg.uniform(.6, 1.4)) * 1.6, s[1] * np.cos(t * 3) * 1.4, t * 0], 1); thin.append((P2, rr * gg.uniform(.22, .42)))
    v = .122 * L3(st, 1, 1.9, 3.) * st.pick(1, 1, 1.35); rm = max(.13, v * .8); bt = barktint(st, seed, st.pick(.5, .85, .15), 1.6, st.pick((.90, .86, .80), (.95, .95, .95), (1, 1, 1))); w = T.wood(rm, v, 'barkfig', .5, [q for q in R if np.max(q[1]) > v * .62], bt, .055 * L3(st, 1, .7, .3)); o = [w, T.tubes('barkfig', L3(st, 0, .5, 1.2) * .03, rm)]
    o += [ptube(P, q, st.n(7, 4), 'barkfig', np.full(3, .86)) for P, q in R if np.max(q[1] if np.ndim(q) else q) <= 0 or np.max(q) <= v * .62] + ([ptube(P, np.full(len(P), r), 5, 'barkfig', np.full(3, .8)) for P, r in thin] if st.lod == 0 else [])
    vines = []                                                                # free hanging roots, some split at the end
    for i in range(int(st.pick(70, 130, 16) * L3(st, 1, .35, .12))): j = big[gg.integers(len(big))]; p = T.P[j]; L = min(gg.uniform(1.2, 5.5), p[2] - .3); t = np.linspace(0, 1, 6); P = p + np.stack([wander(gg, 6, .10)[:, 0] + gg.normal(0, .15) * t, wander(gg, 6, .10)[:, 1] + gg.normal(0, .15) * t, -L * t], 1); r0 = gg.uniform(.008, .024) * st.pick(1, 1.1, 2.2); vines.append(ptube(P, r0 * (1 - .7 * t), 4, 'barkfig', np.array(st.pick((.80, .70, .58), (.8, .75, .7), (.95, .7, .7)))))
    o += vines; o.append(hangers(st, T, st.pick(110, 230, 34), st.pick(1.9, 2.8, 1.8), 'rootlets', .05, .5, 3.4, seed, np.array(st.pick((1, 1, 1), (1, 1, 1), (1, 1, 1)))))
    if st.k == 'N': o += [leafage(T, C, 'ficus', 5950, .84, .036, st, seed, .05, .5, .65, (.75, .5, .6), .16, .24, res=(3, 2) if st.lod == 0 else (2, 2)), epiphytes(st, T, g, 14, .12, .5, 3.2, .55)]
    elif st.k == 'H': o += [leafage(T, C, ['ficus', 'deadtwig'], 380, 1.05, .032, st, seed, -.2, .3, .6, tint=dict(yellow=0.)), hangers(st, T, 130, 2.0, 'beard', .04, .4, 3., seed + 4)]
    else: o.append(puff(st, C, 'ficus', 1.25, 1.3, g, seed, low=-.6))
    return join(o)
@asset('TeakTree', GR, 'ต้นสัก')
def teak(st):
    seed = 71; g = np.random.default_rng(seed); H = 21.; T = Tree(st, seed); n = 34; sp = spine(st, H * .95, n, (.3, .5), st.pick(.14, .3, .6), .4); T.path(sp); N = st.pick(17, 17, 9); k = np.arange(N); hh = .42 + .56 * (k + .5) / N; R = np.interp(hh, [.40, .55, .75, 1], [2.2, 3.6, 3.3, .9]); a = k * 2.39996 + g.uniform(-.4, .4, N); s = g.uniform(1.05, 1.65, N) * st.pick(1, 1, 1.45); cx, cy = [np.interp(hh * H, sp[:, 2], sp[:, i]) for i in (0, 1)]; C = np.stack([cx + np.cos(a) * R * g.uniform(.75, 1.15, N), cy + np.sin(a) * R * g.uniform(.75, 1.15, N), hh * H, s, s, s * .75], 1); C = np.concatenate([C, [[*sp[-1, :2], H * .99, 1.3, 1.3, 1.3]]])
    T.scaffold(C, H * .30, .7, .2, .5, .05, .9); lim = np.concatenate([l[len(l) // 3:] for l in T.limbs] + [np.arange(n - 5, n)]); T.colonise(inlobes(g, C, st.pick(9, 6, 4) * L3(st, 1, .5, .25)), .5 * L3(st, 1, 1.5, 2.2), .6 * L3(st, 1, 1.4, 2), .2, .2, lim); T.radii(st.pick(.014, .015, .03), .30); T.relax(2, n); T.r[:n] *= 1 + .2 * (1 - np.clip(T.P[:n, 2] / (H * .4), 0, 1))
    if st.k == 'H': T.cut(np.r_[breaks(T, g, 6, .035, .1, 6), [int(np.argmin(np.abs(T.P[:n, 2] - H * .86)))]].astype(int))
    tr, sf = bole(T, 'bark', st, st.pick(56, 56, 32), 3.6, st.pick(.07, .07, .11), st.pick((.55, .7, 7, 7.), (.65, .9, 7, 7.), (.8, .9, 5, 4.)), .010, .03, [(g.uniform(2.4, 8), g.uniform(0, 6.28), .12, .05) for _ in range(5)], barktint(st, seed, st.pick(.15, .7, .1), 1.4, st.pick((1.0, .95, .88), (1, 1, 1), (1, 1, 1))), seed); o = [tr, T.tubes('bark', L3(st, 0, .02, .045), first=False)]
    if st.k == 'N': o += [leafage(T, C, 'teak', 2900, 1.25, .034, st, seed, .1, .55, .5, (.9, .4, .4), .22), panicles(st, T, g, 240, .7)]
    elif st.k == 'H': o += [leafage(T, C, ['teak', 'deadtwig'], 230, 1.2, .032, st, seed, -.4, .3, .6, tint=dict(yellow=0.)), hangers(st, T, 50, 1.5, 'beard', .03, .3, 6., seed), shelf(st, sf, g, 7, .8, 5., .11)]
    else: o.append(puff(st, C, 'teak', 1.35, 1.4, g, seed))
    if st.lod == 0: o.append(fallen(st, g, 34, .8, 3.4, ['dead2', 'teak1'] if st.k == 'N' else ['dead2', 'dead1'], .38))
    return join(o)
def panicles(st, T, g, n, size, cell='racemeB', tint=(.92, .93, .80)):
    """cream flower sprays standing on the crown"""
    leaf = np.ones(len(T.P), bool); leaf[T.par[T.par >= 0]] = False; i = np.flatnonzero(leaf); i = i[np.argsort(-T.P[i, 2])[:max(8, int(len(i) * .6))]]; n = min(int(n * L3(st, 1, .4, .15)), len(i)); j = g.choice(i, n, replace=False); return cards(st, cell, T.P[j], nz(UP + g.normal(0, .3, (n, 3))), nz(g.normal(0, 1, (n, 3))), size * g.uniform(.6, 1.2, n), np.asarray(tint) * g.uniform(.7, 1, n)[:, None], g, .1, .1)
@asset('KhasiPine', GR, 'สนสามใบ ม่อนแจ่มและดอยอินทนนท์')
def pine(st):
    seed = 83; g = np.random.default_rng(seed); H = 21.; T = Tree(st, seed); n = 36; sp = spine(st, H * .96, n, (.9, .2), st.pick(.16, .35, .9), .2); T.path(sp); C = []; N = st.pick(26, 22, 11); k = np.arange(N); hh = .44 + .55 * ((k + .5) / N) ** .95; R = np.interp(hh, [.42, .55, .72, .9, 1], [3.4, 4.4, 3.8, 2.1, .6]); a = k * 2.39996 + g.uniform(-.5, .5, N); s = g.uniform(.85, 1.45, N) * st.pick(1, 1, 1.75); cx, cy = [np.interp(hh * H, sp[:, 2], sp[:, i]) for i in (0, 1)]; C = np.stack([cx + np.cos(a) * R * g.uniform(.7, 1.15, N), cy + np.sin(a) * R * g.uniform(.7, 1.15, N), hh * H + g.uniform(-.2, .5, N), s, s, s * st.pick(.46, .5, .52)], 1); C = np.concatenate([C, [[*sp[-1, :2], H * .985, .9, .9, 1.1]]])
    T.scaffold(C, H * .34, .6, .9, .22, .05, .55, enter=.25, trunk=n - 4); lim = np.concatenate([l[len(l) // 2:] for l in T.limbs] + [np.arange(n - 5, n)]); T.colonise(inlobes(g, C, st.pick(17, 9, 5) * L3(st, 1, .5, .25)), .34 * L3(st, 1, 1.5, 2.2), .40 * L3(st, 1, 1.4, 2), .22, .2, lim); T.radii(st.pick(.010, .011, .026), .27); T.relax(2, n); T.r[:n] *= 1 + .22 * (1 - np.clip(T.P[:n, 2] / (H * .45), 0, 1))
    if st.k == 'H': T.cut(np.r_[breaks(T, g, 9, .025, .08, 6), [int(np.argmin(np.abs(T.P[:n, 2] - H * .80)))]].astype(int))
    tr, sf = bole(T, 'barkpine', st, st.pick(56, 56, 32), 4., st.pick(.065, .065, .11), st.pick((.30, .45, 5, 4.), (.4, .6, 5, 4.), (.6, .8, 5, 3.)), st.pick(.020, .024, .008), .02, (), barktint(st, seed, st.pick(.12, .7, .1), 1.2), seed, 1.6); zz = tr.v[:, 2] / H; o = [tr.tint(lerp((1, 1, 1), st.pick((1.25, .92, .72), (1, 1, 1), (1.1, .95, .9)), sstep(.35, .7, zz))), T.tubes('barkpine', L3(st, 0, .016, .035), first=False)]
    for i in range(st.pick(16, 26, 4)):                                       # dead whorl stumps below the crown
        z = g.uniform(H * .16, H * .46); a_ = g.uniform(0, 6.28); q, e = [sf(np.array([z]), np.array([a_]), np.array([v]))[0] for v in (-.05, .6)]; d = nz(nz(e - q) + UP * g.uniform(-.2, .3)); L = g.uniform(.25, 1.5) * st.pick(1, 1.5, .8); t = np.linspace(0, 1, 5); P = q + d * (t * L)[:, None] + wander(g, 5, .05 * L) - UP * (t ** 2 * L * .12)[:, None]; r = g.uniform(.012, .03) * st.pick(1, 1.1, 1.8); o.append(ptube(P, r * (1.4 - .9 * t), st.n(6, 4), 'barkpine', np.full(3, .8)))
    if st.k == 'N': o.append(leafage(T, C, 'pine', 9800, .43, .024, st, seed, .45, .75, .55, (.45, .3, .9), .10, .12, .45, vox=.5, res=L3(st, (2, 3), (2, 2), (2, 2)), tint=dict(lo=(.36, .50, .50), hi=(.92, .96, .80))))
    elif st.k == 'H': o += [leafage(T, C, ['pine'], 520, .62, .024, st, seed, .1, .3, .6, vox=.6, tint=dict(yellow=0.)), hangers(st, T, 90, 1.5, 'beard', .02, .3, 5., seed), shelf(st, sf, g, 8, .8, 6., .10)]
    else: o.append(puff(st, C, 'pine', .95, 1.9, g, seed, low=-.45, lift=.6, ramp=[(0, '#0f4f66'), (.3, '#1f7f86'), (.6, '#3fa88a'), (.85, '#9fcf7a'), (1, '#f3dd80')]))
    if st.lod == 0 and st.k != 'S': o.append(cones(st, T, g, 40))
    return join(o)
def cones(st, T, g, n):
    leaf = np.ones(len(T.P), bool); leaf[T.par[T.par >= 0]] = False; i = np.flatnonzero(leaf & (T.r < .03)); j = g.choice(i, min(n, len(i)), replace=False); c = lathe([(.004, 0), (.028, .012), (.034, .035), (.024, .062), (.003, .08)], 9, 'barkpine', cap=False).tint((.8, .62, .5)); a = g.uniform(0, 360, len(j)); return arr(c, rots('z', a) @ rots('x', g.uniform(120, 200, len(j))), T.P[j], g.uniform(.8, 1.3, (len(j), 1)))
@asset('CherryBlossom', GR, 'นางพญาเสือโคร่ง')
def cherry(st):
    seed = 95; g = np.random.default_rng(seed); sp = spine(st, 1.7, 5, (.12, .05), st.pick(.03, .1, .22), 1.); C = np.concatenate([ring(3, 1.2, 7.7, 1.35, g, 0, .85), ring(6, 2.7, 6.6, 1.35, g, .4, .85), ring(8, 3.9, 5.0, 1.25, g, .1, .8, ja=.3)]) if st.k != 'S' else np.concatenate([ring(1, .3, 7.2, 1.9, g, 0, .85), ring(5, 2.6, 6.0, 1.75, g, .3, .8), ring(5, 3.8, 4.2, 1.35, g, .9, .8)])
    T, w = broad(st, seed, sp, C, 'barkfig', .19, 1.2, .0055, .045, .030, 26, .24, .30, .20, .20, .6, .30, .06, .8, .5, rootrun(g, .20, 7, 3., .34, .34), .016, (.2, .7, .1), st.pick((.62, .44, .38), (.75, .65, .62), (.80, .62, .72)), (8, .02, .06), hd=.6); o = [w]
    if st.k == 'N': o += [leafage(T, C, ['cherryA', 'cherryB'], 6200, .30, .018, st, seed, .25, .25, .8, (.5, .5, .8), .10, .12, .10, vox=.4, tint=dict(lo=(.98, .80, .83), hi=(1.2, 1.12, 1.08), yellow=0), tap=(.8, 1, 1)), leafage(T, C, 'small', 160, .30, .012, st, seed + 1, .3, .3, .6, vox=.4, tint=dict(lo=(.8, .5, .3), hi=(1.2, .8, .5)))]
    elif st.k == 'H': o += [leafage(T, C, ['cherryA', 'cherryB'], 420, .28, .012, st, seed, .0, .3, .7, vox=.4, tint=dict(yellow=0.)), leafage(T, C, 'deadtwig', 110, .45, .02, st, seed + 1, -.2, .2, .6, vox=.4), hangers(st, T, 70, .8, 'beard', .012, .1, 1.8, seed)]
    else: o.append(puff(st, C, ['cherryA', 'cherryB'], .62, 1.6, g, seed, [(0, '#9c5a9a'), (.25, '#d0689c'), (.5, '#f08cae'), (.8, '#ffc2c8'), (1, '#fff0d8')], low=-.8))
    if st.lod == 0: o.append(petals(st, g, st.pick(260, 130, 60), 3.6, st.pick((.95, .68, .76), (.42, .32, .30), (1, .62, .72))))
    return join(o)
def petals(st, g, n, R, col, size=.022):
    """fallen petals"""
    a, r = g.uniform(0, 6.28, n), R * g.random(n) ** .6; p = np.stack([np.cos(a) * r, np.sin(a) * r, np.full(n, .010)], 1); b = g.uniform(0, 6.28, n); return cards(st, 'petal', p, np.stack([np.cos(b), np.sin(b), b * 0], 1), UP + g.normal(0, .15, (n, 3)), size * st.pick(1, 1, 2.4) * g.uniform(.7, 1.3, n), np.asarray(col) * g.uniform(.7, 1, n)[:, None], g, .1, .1, tap=(1, 1, 1), res=(2, 2), dark=1)
@asset('GoldenShower', GR, 'ต้นราชพฤกษ์ (คูน)')
def golden(st):
    seed = 107; g = np.random.default_rng(seed); sp = spine(st, 2.6, 6, (.15, -.1), st.pick(.05, .1, .28), 0.); C = np.concatenate([ring(2, .9, 8.4, 1.5, g, 0, .72), ring(5, 2.4, 7.2, 1.55, g, .4, .72), ring(7, 3.5, 5.3, 1.35, g, .1, .72, ja=.3)]) if st.k != 'S' else np.concatenate([ring(1, .3, 7.8, 2.0, g, 0, .8), ring(4, 2.4, 6.4, 1.8, g, .3, .75), ring(5, 3.3, 4.7, 1.45, g, .9, .75)])
    T, w = broad(st, seed, sp, C, 'barkfig', .17, 1.9, .007, .045, .030, 15, .30, .38, .10, .22, .45, .30, .06, .6, .5, rootrun(g, .19, 6, 3., .30, .34), .016, (.3, .7, .1), st.pick((.92, .88, .80), (.9, .9, .9), (1, .98, .95)), (6, .022, .07)); o = [w]
    n = int(st.pick(2050, 60, 170) * L3(st, 1, .5, .2)); p, d = leafspots(T, st.pick(.03, .03, .05), n, jit=.1); ok = p[:, 2] > 2.2; p = p[ok]; s = st.pick(.58, .42, .85) * L3(st, 1, 1.3, 1.9) * g.uniform(.6, 1.25, len(p)); ct = st.pick((1, 1, 1), (.9, .85, .8), (1, .98, .95)); a = g.uniform(0, 6.28, len(p)); al = np.stack([np.cos(a), np.sin(a), a * 0], 1); l = openness(p, .12, .5)[:, None]; t = np.asarray(ct) * (st.pick(1.10, .62, .62) + st.pick(.12, .42, .42) * l) * g.uniform(.94, 1.04, len(p))[:, None]
    for i, c in enumerate(('racemeA', 'racemeB')): j = np.arange(len(p)) % 2 == i; o.append(raceme(st, c, p[j], al[j], s[j], t[j], g))
    if st.k == 'N': o.append(leafage(T, C, 'cassia', 900, .60, .022, st, seed, .3, .4, .5, vox=.5, tint=dict(lo=(.42, .60, .46), hi=(.92, 1.0, .74), yellow=0.)))
    elif st.k == 'H': o += [leafage(T, C, ['cassia', 'deadtwig'], 170, .7, .02, st, seed, -.2, .3, .6, vox=.5), hangers(st, T, 60, .9, 'beard', .015, .1, 2.4, seed)]
    else: o.append(puff(st, C, 'cassia', .85, 1.15, g, seed, [(0, '#1f7f78'), (.3, '#4fae7c'), (.6, '#b5d45c'), (.85, '#ffdc4a'), (1, '#fff0a0')], low=-.5))
    if st.lod < 2: pn = int(st.pick(26, 34, 8) * L3(st, 1, .5, 0)); i = np.flatnonzero((T.r < .035) & (T.r > .008) & (T.P[:, 2] > 3)); j = g.choice(i, min(pn, len(i)), replace=False); o += [ptube(T.P[k] + np.stack([wander(g, 5, .02)[:, 0], wander(g, 5, .02)[:, 1], -np.linspace(0, g.uniform(.3, .55), 5)], 1), np.array([.004, .011, .012, .011, .004]) * st.pick(1, 1, 2), 6, 'barkfig', np.array(st.pick((.30, .20, .14), (.4, .34, .3), (.55, .28, .34)))) for k in j]
    if st.lod == 0 and st.k != 'H': o.append(petals(st, g, st.pick(170, 0, 40), 3., (1, .82, .18), .024))
    return join(o)
def raceme(st, cell, p, al, s, t, g):
    """two crossed hanging pictures for every flower chain; the picture grows upwards, so it is turned over"""
    d = np.broadcast_to(-UP, p.shape); n1 = np.cross(al, UP); o = [cards(st, cell, p, nz(d + g.normal(0, .06, p.shape) + al * (.20 if st.k == 'N' else 0)), n1, s, t, g, .06, .16, tap=(.9, 1, .75), dark=.92)]
    if st.lod == 0: o.append(cards(st, cell, p, nz(d + g.normal(0, .06, p.shape) + n1 * (.20 if st.k == 'N' else 0)), al, s * .95, t * .95, g, .06, .16, tap=(.9, 1, .75), dark=.92))
    return join(o)
@asset('FlameTree', GR, 'ต้นหางนกยูงฝรั่ง')
def flame(st):
    seed = 119; g = np.random.default_rng(seed); sp = spine(st, 2.4, 6, (.3, .1), st.pick(.08, .14, .32), .8); C = np.concatenate([ring(3, 1.6, 7.6, 1.7, g, 0, .42), ring(6, 4.0, 7.0, 1.7, g, .4, .42), ring(9, 6.0, 5.8, 1.5, g, .1, .44, ja=.25)]) if st.k != 'S' else np.concatenate([ring(1, .3, 7.4, 2.4, g, 0, .52), ring(5, 3.4, 6.7, 2.1, g, .3, .50), ring(6, 5.5, 5.3, 1.7, g, .0, .52)])
    T, w = broad(st, seed, sp, C, 'barkfig', .27, 1.8, .0075, .055, .038, 15, .32, .40, .05, .24, .25, .42, .08, .5, .55, rootrun(g, .30, 8, 3.2, .42, .34), .022, (.35, .75, .1), st.pick((.92, .86, .78), (.9, .9, .9), (1, .95, .95)), (8, .025, .1)); o = [w]; rmp = [(0, '#1b6f74'), (.35, '#4aa07a'), (.55, '#ff6a4a'), (.8, '#ff9a5c'), (1, '#ffd890')]
    if st.k == 'N':
        o.append(leafage(T, C, 'rain', 2100, .72, .024, st, seed, .0, .45, .5, (.95, .35, .35), .24, vox=.5)); p, d = leafspots(T, .014, int(4600 * L3(st, 1, .42, .17)), jit=.2); q, ou, dd = near(p, C); k = (p[:, 2] > C[q, 2] - .15) | (g.random(len(p)) < .4); p, ou = p[k], ou[k]; s = .42 * g.uniform(.7, 1.2, len(p)) * L3(st, 1, 1.45, 2.1); nr = nz(UP + ou * .8 + g.normal(0, .4, p.shape)); y = nz(ortho(g.normal(0, 1, p.shape), nr) + nr * .55); o.append(cards(st, 'flame', p + UP * .10, y, nr, s, leaftint(st, g, p, nr, s, 3, lo=(.62, .5, .5), hi=(1.1, 1.08, 1.05), yellow=0, vox=.5), g, .10, .2, tap=(.7, 1, 1)))
    elif st.k == 'H': o += [leafage(T, C, ['rain', 'deadtwig'], 190, .75, .022, st, seed, -.2, .3, .6, vox=.5), leafage(T, C, 'flame', 110, .34, .012, st, seed + 2, .2, .3, .6, vox=.5, tint=dict(yellow=0.)), hangers(st, T, 80, 1.1, 'beard', .015, .15, 2.4, seed)]
    else: o += [puff(st, C, 'rain', 1.05, 1.0, g, seed, [(0, '#14606c'), (.3, '#2f8f80'), (.6, '#6dbb74'), (1, '#e8dc70')], low=-.6), puff(st, C + [0, 0, .22, .06, .06, .0], 'flame', .72, 1.2, g, seed + 1, [(0, '#c04a70'), (.5, '#ff8f80'), (1, '#fff0d8')], core=False, low=.05)]
    if st.lod < 2: i = np.flatnonzero((T.r < .035) & (T.r > .008) & (T.P[:, 2] > 3)); j = g.choice(i, min(st.pick(26, 44, 8), len(i)), replace=False); pd = grid(np.stack([np.stack([np.linspace(-.026, .026, 3) * w_, np.array([0, .010, 0]) * w_ - .04 * t ** 2, np.full(3, -t * .46)], 1) for t, w_ in zip(np.linspace(0, 1, 6), (.3, 1, 1.05, 1, .9, .2))]), 'barkfig'); pd = pd + pd.flip().mv(0, -.004, 0); o.append(arr(pd, rots('z', g.uniform(0, 360, len(j))), T.P[j], g.uniform(.7, 1.15, (len(j), 1)) * st.pick(1, 1, 1.6), np.array(st.pick((.26, .17, .12), (.35, .30, .26), (.55, .25, .30)))[None] * np.ones((len(j), 1))))
    if st.lod == 0 and st.k != 'H': o.append(petals(st, g, st.pick(170, 0, 40), 3.6, (.95, .28, .16), .03))
    return join(o)
# ------------------------------------------------------------------ frangipani: stubby forks, leaves in whorls at the ends
def forks(T, g, p, d, r, L, n, i0, st):
    """every shoot ends in two or three new ones"""
    q = hermite(p, d * L, p + nz(d + UP * .25 + g.normal(0, .10, 3)) * L, nz(d + UP * .55) * L, 4)[1:]; ids = T.path(q, i0); T.R += [r * .98, r * .95, r * .93]
    if n == 0: T.ends.append(ids[-1]); return
    k = 3 if g.random() < .34 else 2; a = g.uniform(0, 6.28); e = nz(q[-1] - q[-2]); F_ = frame(e)
    for j in range(k): b = a + 2 * np.pi * j / k + g.uniform(-.3, .3); s = g.uniform(.45, .75); f = F_ @ np.array([math.cos(b) * math.sin(s), math.sin(b) * math.sin(s), math.cos(s)]); f = nz(f + [0, 0, .12 if f[2] > -.1 else .5]); forks(T, g, q[-1], f, r * k ** (-1 / 2.6) * 1.03, L * g.uniform(.70, .92), n - (1 if g.random() > .12 else 2) if n > 1 else 0, ids[-1], st)
@asset('Frangipani', GR, 'ต้นลีลาวดี (ลั่นทม)')
def frangipani(st):
    g = np.random.default_rng(131); T = Tree(st, 131); T.R = []; T.ends = []; sp = spine(st, 1.05, 4, (.12, .05), st.pick(.03, .06, .12), .5); T.path(sp); T.R += [st.pick(.125, .13, .17)] * 4
    for j in range(3): a = 2 * np.pi * (j + g.uniform(-.15, .15)) / 3; forks(T, g, sp[-1], nz(np.array([math.cos(a) * .75, math.sin(a) * .75, .72])), st.pick(.082, .084, .13), .80, st.pick(4, 4, 2), 3, st)
    T.r = np.array(T.R); mk_ = np.zeros(len(T.P), bool); mk_[T.ends] = True; bs = st.pick((.95, .92, .86), (.95, .95, .95), (1, 1, 1)); T.mk = mk_
    if st.k == 'H': T.cut(breaks(T, g, 5, .03, .07, 1.4))
    v = st.pick(.033, .033, .036) * L3(st, 1, 1.9, 3.2); rm = max(.030, v * .8); w = T.wood(rm, v, 'barkfig', .7, rootrun(g, .13, 6, 2.6, .20, .36), barktint(st, 131, st.pick(.3, .7, .1), .6, bs), .010) + T.tubes('barkfig', 0, rm, tipf=.9); o = [w]; leaf = np.ones(len(T.P), bool); leaf[T.par[T.par >= 0]] = False; leaf[T.broken] = False; E = np.flatnonzero(leaf); E = E[::L3(st, 1, 1, 2)]; D = T.dirs()[E]; P_ = T.P[E]
    o.append(boxuv(join([Part(p + v_ * T.r[E].mean() * .95, f_, m=mid('barkfig')) for p in P_ for v_, f_ in [ico(L3(st, 1, 0, 0))]])).tint(bs))
    k = L3(st, st.pick(13, 4, 9), st.pick(8, 3, 5), 5); L, W = st.pick((.33, .085), (.30, .07), (.42, .14)); q = bendy(sheetleaf('frangi', 1., W / L * 1.05 * L3(st, 1, 1.35, 1.6), 3, L3(st, 4, 3, 2), lambda a, b: .10 * a ** 2 * b * (1 - b) * 2 + .02 * b), .75); ps, ds, ns, ss, ts = [], [], [], [], []
    for p, d in zip(P_, D):
        F_ = frame(d); a = np.arange(k) * 2.39996 + g.uniform(0, 6); e = np.linspace(-.25, 1.05, k) + g.normal(0, .10, k) - st.pick(0, 1.1, 0); y = np.stack([np.cos(a) * np.cos(e), np.sin(a) * np.cos(e), np.sin(e)], 1) @ F_.T; z = np.stack([-np.cos(a) * np.sin(e), -np.sin(a) * np.sin(e), np.cos(e)], 1) @ F_.T; ps.append(p + y * .02); ds.append(y); ns.append(z + (0 if st.k != 'H' else g.normal(0, .3, z.shape))); ss.append(L * g.uniform(.7, 1.15, k)); ts.append(lerp(st.pick((.52, .64, .56), (.7, .7, .65), hexc('#1f8a84') ** 1.9), st.pick((1, 1, .82), (1, .95, .85), hexc('#c4dc74') ** 1.9), np.clip((e + .3) / 1.4 + g.normal(0, .1, k), 0, 1)))
    if len(ps): o.append(place(q, np.concatenate(ps), np.concatenate(ds), np.concatenate(ns), np.concatenate(ss), np.concatenate(ts)))
    m = g.random(len(P_)) < st.pick(.62, .10, .75); n = L3(st, st.pick(9, 4, 5), 5, 3); fp, fd = [], []
    for p, d in zip(P_[m], D[m]): F_ = frame(d); a = g.uniform(0, 6.28, n); e = g.uniform(.35, 1.35, n); y = np.stack([np.cos(a) * np.cos(e), np.sin(a) * np.cos(e), np.sin(e)], 1) @ F_.T; fp.append(p + d * .06 + y * g.uniform(.10, .19, (n, 1))); fd.append(y)
    if len(fp) and st.lod < 2: fp, fd = np.concatenate(fp), np.concatenate(fd); s = st.pick(.085, .075, .16); fl = flower5(st, 'frangiF'); o.append(place(fl.mv(0, -.5, 0), fp, ortho(g.normal(0, 1, fd.shape), fd), fd, s * g.uniform(.8, 1.15, len(fp)), np.ones(3) * g.uniform(.86, 1, (len(fp), 1)) * st.pick((1, 1, 1), (1, 1, 1), (1, .86, .84)))); o.append(join([ptube(np.array([p - d * .12, p - d * .05, p]), [.004, .003, .004], 4, 'foliage') for p, d in zip(fp[::3], fd[::3])]).cp() if False else Part())
    if st.k == 'H': o += [hangers(st, T, 26, .55, 'beard', .02, .1, 1.3, 5), fallen(st, g, 40, .4, 2.2, ['dead4', 'dead1'], .22)]
    elif st.lod == 0: a, r = g.uniform(0, 6.28, 16), g.uniform(.4, 1.9, 16); o.append(place(flower5(st, 'frangiF').mv(0, -.5, 0), np.stack([np.cos(a) * r, np.sin(a) * r, np.full(16, .02)], 1), g.normal(0, 1, (16, 3)) * [1, 1, .1], UP + g.normal(0, .2, (16, 3)), st.pick(.085, .08, .16))); o.append(fallen(st, g, 16, .4, 1.9, ['frangi'], .26))
    return join(o)
def flower5(st, cell):
    """cupped flower picture, 1 m across, facing +z; centre at y = .5"""
    return sheetleaf(cell, 1., 1., 3, 3, lambda a, b: .16 * np.maximum(np.abs(a), np.abs(b * 2 - 1)))
# ------------------------------------------------------------------ palms
def cellube(P, r, n, cell='strap', reps=1, tint=(1, 1, 1), vr=(0, 1), taper=None):
    """tube that shows a cell of a leaf sheet, mirrored round so that no seam appears"""
    P = np.asarray(P, float); k = len(P); T, X, Y = frames(P); a = 2 * np.pi * np.arange(n) / n; D = X[:, None] * np.cos(a)[None, :, None] + Y[:, None] * np.sin(a)[None, :, None]; r = np.broadcast_to(np.asarray(r, float), (k,)); V = P[:, None] + D * r[:, None, None]; sh, x0, y0, w, h = CELL[cell]; y0 = 1 - y0 - h; q = np.arange(n + 1) / n * 2 * reps; q = np.abs((q + 1) % 2 - 1); u = x0 + w * (.04 + .92 * q); L = np.r_[0, np.linalg.norm(np.diff(P, axis=0), axis=1).cumsum()]; L = L / max(L[-1], 1e-9); v = y0 + h * (vr[0] + (vr[1] - vr[0]) * L)
    i, j = np.meshgrid(np.arange(k - 1), np.arange(n), indexing='ij'); i, j = i.ravel(), j.ravel(); J = (j + 1) % n; f = np.stack([i * n + j, i * n + J, (i + 1) * n + J, (i + 1) * n + j], 1); uv = np.stack([np.stack([u[j], v[i]], 1), np.stack([u[j + 1], v[i]], 1), np.stack([u[j + 1], v[i + 1]], 1), np.stack([u[j], v[i + 1]], 1)], 1); t = np.asarray(tint, float); t = np.broadcast_to(t if t.ndim == 2 else t[None], (k, 3)); return Part(V.reshape(-1, 3), f, uv, mid(sh), np.repeat(t, n, 0).copy())
def arcpath(p, az, e0, bend, L, k=9, power=1.25, side=0.):
    """leaf stalk: starts at p with elevation e0 and bends down by `bend` radians"""
    t = np.linspace(0, 1, k); e = e0 - bend * t ** power; a = az + side * t; d = np.stack([np.cos(a) * np.cos(e), np.sin(a) * np.cos(e), np.sin(e)], 1); s = np.zeros((k, 3)); s[1:] = np.cumsum((d[1:] + d[:-1]) / 2, 0) * L / (k - 1); return p + s
def pinnate(st, P, n, L, W, g, t0=.16, ang=(74, 22), lift=.35, droop=.35, prof=None, tint=(1, 1, 1), seg=4, miss=0., jag=0.):
    """leaflets of one feather leaf along the stalk P -> points, sides, widths, tints"""
    n = max(4, int(n)); k = len(P); t = np.tile(np.linspace(t0, .995, n), 2); sg = np.repeat([-1., 1.], n); t = np.clip(t + g.normal(0, .25 / n, 2 * n), t0, 1); 
    if miss: m = g.random(2 * n) > miss; t, sg = t[m], sg[m]
    x = t * (k - 1); p = np.stack([np.interp(x, np.arange(k), P[:, j]) for j in range(3)], 1); T_, X, Y = pframe(P); T, S_, N = [nz(np.stack([np.interp(x, np.arange(k), q[:, j]) for j in range(3)], 1)) for q in (T_, X, Y)]; phi = np.radians(ang[0] + (ang[1] - ang[0]) * t ** 1.3 + g.normal(0, 4, len(t))); psi = lift * (1 - .5 * t) + g.normal(0, .09, len(t)); d = T * np.cos(phi)[:, None] + S_ * (sg * np.sin(phi) * np.cos(psi))[:, None] + N * (np.sin(phi) * np.sin(psi))[:, None]; pr = prof or (lambda q: np.sin(np.pi * np.clip(q * .86 + .13, 0, 1)) ** .55); l = L * pr((t - t0) / (1 - t0)) * g.uniform(.86, 1.08, len(t)); u = np.linspace(0, 1, seg); Q = p[:, None] + d[:, None] * (l[:, None] * u)[..., None] - UP * (droop * g.uniform(.6, 1.4, len(t))[:, None] * l[:, None] * u ** 2)[..., None]
    w = W * np.interp(u, [0, .15, .5, 1], [.45, .9, 1, .06 + jag])[None] * g.uniform(.85, 1.12, (len(t), 1)); c = np.asarray(tint) * (g.uniform(.80, 1.06, len(t)) * (.80 + .20 * (t)))[:, None]; return Q, np.cross(N, d), w, c
def pframe(P):
    """tangent, side (level) and upper side of a leaf stalk"""
    T = nz(np.gradient(P, axis=0)); X = np.cross(T, UP); m = np.linalg.norm(X, axis=1) < .05; X[m] = np.cross(T[m], [.3, .9, .1]); X = nz(X)
    for i in range(1, len(X)):
        if X[i] @ X[i - 1] < 0: X[i] *= -1
    return T, X, nz(np.cross(X, T))
def leafribs(L, cell, fold=.0): Q, S_, W, C = [np.concatenate([l[i] for l in L]) for i in range(4)]; return ribbons(cell, Q, S_, W, C, fold)
def palmtrunk(st, P, r, tint, ring_=.12, n=16, m='barkpalm'):
    """stem with a lip under every leaf scar"""
    q = catmull(np.c_[P, r], 8); S = np.r_[0, np.linalg.norm(np.diff(q[:, :3], axis=0), axis=1).cumsum()]; d = ring_ * L3(st, .5, 4, 12); s = np.linspace(0, S[-1], max(3, int(S[-1] / d))); P2 = np.stack([np.interp(s, S, q[:, i]) for i in range(3)], 1); r2 = np.interp(s, S, q[:, 3]); r2 = r2 * (1 + (.035 if st.lod == 0 else 0) * (np.arange(len(s)) % 2) * st.pick(1, 1.2, 1.8)); return ptube(P2, r2, st.n(n, 5), m, us=1.).tint(barktint(st, 5, st.pick(.15, .6, .1), 1.5, tint))
@asset('CoconutPalm', GR, 'ต้นมะพร้าว')
def coconut(st):
    g = np.random.default_rng(141); H = 13.5; t = np.linspace(0, 1, 9); amp = st.pick(1.5, 1.9, 2.9); P = np.stack([amp * (t ** 1.7) - .22 * np.sin(t * np.pi) * amp, .3 * np.sin(t * 2.4), H * t - .12], 1); P[:, 0] -= P[:, 0].mean() * .5; r = np.interp(t, [0, .035, .10, .3, .92, 1], [.30, .24, .175, .148, .125, .15]) * st.pick(1, 1, 1.45); o = [palmtrunk(st, P, r, st.pick((.98, .95, .9), (.95, .95, .95), (1, 1, 1)), .13, 18)]; top = P[-1] + [0, 0, .05]; NF = st.pick(24, 24, 12); L = st.pick(4.5, 4.3, 4.3); Lv, Ld = [], []; a0 = 0.; H_ = st.k == 'H'      # H: nobody has cleaned the head for years; living fronds above, a skirt of dead ones folded down on the trunk
    for i in range(NF):
        q = i / (NF - 1); a0 += 2.39996 + g.normal(0, .08); dead = q > st.pick(.92, .64, 2); u_ = q / .64; e0 = st.pick(1.42 - 1.75 * q ** 1.05, (1.40 - 1.55 * u_ ** 1.05 if not (dead and H_) else g.uniform(-1.22, -.78)), 1.2 - 1.25 * q); bend = st.pick(.55 + 1.05 * min(q * 1.4, 1), (.60 + .95 * min(u_ * 1.3, 1) if not (dead and H_) else g.uniform(.12, .40)), 1.5); p = arcpath(top + [math.cos(a0) * .10, math.sin(a0) * .10, -.35 * q], a0, e0, bend, L * g.uniform(.86, 1.06) * (.72 if i == 0 else 1) * (g.uniform(.62, .92) if dead and H_ else 1), 10, 1.4, g.normal(0, .12)); c = st.pick(lerp((.62, .74, .60), (1, 1, .76), 1 - q), lerp((.30, .54, .50), (.44, .74, .58), 1 - min(u_, 1)) * (g.uniform(.88, 1.1) if H_ else 1), cramp(1 - q * .85, STEAL) ** 1.6)
        if dead: c = np.array(st.pick((.95, .9, .8), (.62, .56, .50), 1)) * (g.uniform(.72, 1.12) if H_ else 1)
        ks = L3(st, 1, 1, 3); o.append(cellube(p[::ks], np.interp(np.linspace(0, 1, 10), [0, .1, .3, 1], [.075, .042, .026, .006])[::ks] * st.pick(1, 1, 1.5), L3(st, st.n(6, 4), st.n(6, 4), 3), 'strapdry' if dead else 'strap', 1, np.asarray(c) * (1, .98, .8))); (Ld if dead else Lv).append(pinnate(st, p, st.pick(74, (64 if not dead else 34), 24) * L3(st, 1, .58, .30), .92 if not (dead and H_) else .74, st.pick(.042, .040 if not dead else .030, .125) * L3(st, 1, 1.45, 6.2), g, .13, (76, 24), st.pick(.42, .30 if not dead else -.2, .5) * (1 - q), st.pick(.42, .58 if not dead else 1.1, .36), tint=c, seg=L3(st, 4, 3, 2), miss=st.pick(0, .06 if not dead else .30, 0), jag=L3(st, 0, 0, .42)))
    if Lv: o.append(leafribs(Lv, 'strap'))
    if Ld: o.append(leafribs(Ld, 'strapdry'))
    if st.lod < 2:                                                            # nuts, fibres, flower sprays
        v_, f_ = ico(L3(st, 2, 1, 0)); nut = boxuv(Part(v_ * [.10, .10, .13] + [0, 0, .13], f_, m=mid('plastic'))); nut.v[:, :2] *= (1 + .07 * np.cos(3 * np.arctan2(nut.v[:, 1], nut.v[:, 0])))[:, None]; k = int(st.pick(13, 6, 9)); a = g.uniform(0, 6.28, k); rr = g.uniform(.20, .36, k); q = top + np.stack([np.cos(a) * rr, np.sin(a) * rr, -.30 - g.uniform(.1, .5, k)], 1); cl = np.array([st.pick((.30, .42, .10), (.18, .13, .08), (.22, .62, .40)), st.pick((.55, .50, .12), (.16, .12, .08), (1, .52, .22)), st.pick((.36, .22, .10), (.12, .09, .06), (.95, .35, .30))])[g.integers(0, 3, k)]; o.append(arr(nut, rots('x', g.uniform(160, 200, k)), q + [0, 0, .12], g.uniform(.9, 1.2, (k, 1)) * st.pick(1, .9, 1.35), cl)); o += [cellube(np.array([top + [0, 0, -.15], (top + x) / 2 + [0, 0, .05], x + [0, 0, .12]]), [.018, .012, .010], 4, 'strapdry') for x in q]; n = 26; a = g.uniform(0, 6.28, n); b = top + np.stack([np.cos(a) * .15, np.sin(a) * .15, g.uniform(-.7, -.1, n)], 1); o.append(cards(st, 'rootlets', b, nz(np.stack([np.cos(a) * .4, np.sin(a) * .4, g.uniform(.4, 1, n)], 1)), np.stack([np.cos(a), np.sin(a), a * 0 + .2], 1), g.uniform(.4, .8, n), st.pick((.75, .55, .36), (.6, .5, .4), (.9, .7, .6)), g, tap=(1, .8, .4)))
    a = 2 * np.pi * np.arange(40) / 40; o.append(join([ptube(np.array([[P[0, 0] + math.cos(x) * .20, P[0, 1] + math.sin(x) * .20, .16 * g.random()], [P[0, 0] + math.cos(x) * .33, P[0, 1] + math.sin(x) * .33, .04], [P[0, 0] + math.cos(x + .1) * .47, P[0, 1] + math.sin(x + .1) * .47, -.05]]), [.014, .012, .008], 4, 'barkpalm', np.full(3, .7)) for x in a[::L3(st, 1, 4, 40)]]) if st.lod < 2 else Part()); return join(o)
def fan(st, g, R=1., n=34, span=300, deep=.52, fold=.045, tipd=.18, cup=.12, tint=(1, 1, 1), cell='strap', wob=.03):
    """pleated fan leaf: hub at the origin, middle along +y, upper side +z"""
    n = L3(st, n, max(8, n // 4), 5); a = np.radians(np.linspace(-span / 2, span / 2, 2 * n + 1)); rr = np.array([.02, deep * .5, deep]) * R; z = np.where(np.arange(2 * n + 1) % 2, 1., -1.) * fold; ang = np.abs(a) / np.radians(150); V = np.stack([np.stack([np.sin(a) * r, np.cos(a) * r, z * r + cup * r * ang ** 2 + .06 * r], 1) for r in rr]); sh, x0, y0, w, h = CELL[cell]; y0 = 1 - y0 - h; u = x0 + w * np.where(np.arange(2 * n + 1) % 2, .5, .04); v = y0 + h * (.05 + .75 * rr / R)[:, None]; uv = np.stack([np.broadcast_to(u, (3, 2 * n + 1)), np.broadcast_to(v, (3, 2 * n + 1))], -1); p = grid(V, sh, uv, flip=True); c = a[1::2]; l = R * (1 - .16 * ang[1::2] ** 2) * g.uniform(.93, 1.03, n); T_ = np.stack([np.sin(c) * l, np.cos(c) * l, cup * R * ang[1::2] ** 2 - tipd * R * g.uniform(.5, 1.5, n)], 1); m2 = np.stack([np.sin(c) * (deep + l) / 2, np.cos(c) * (deep + l) / 2, cup * R * ang[1::2] ** 2 * .7 + .04 - tipd * R * .22 * np.ones(n)], 1) * [1, 1, 1]
    b = V[2]; vs = np.concatenate([b, m2, T_]); k = 2 * n + 1; i = np.arange(n); w2 = (b[2 * i + 2] - b[2 * i]) * .36; ml, mr = m2 - w2, m2 + w2; vs = np.concatenate([b, m2, ml, mr, T_]); f = np.concatenate([np.stack([2 * i, k + n + i, k + i, 2 * i + 1], 1), np.stack([2 * i + 1, k + i, k + 2 * n + i, 2 * i + 2], 1), np.stack([k + n + i, k + 3 * n + i, k + i, -np.ones(n, int)], 1), np.stack([k + i, k + 3 * n + i, k + 2 * n + i, -np.ones(n, int)], 1)]); U = {}; ue, uc = x0 + w * .04, x0 + w * .5; vb, vm, vt = y0 + h * .05 + h * .75 * deep, y0 + h * .78, y0 + h * .97; q = lambda *z: np.broadcast_to(np.array(z, float), (n, 4, 2)); uv2 = np.concatenate([q((ue, vb), (ue, vm), (uc, vm), (uc, vb)), q((uc, vb), (uc, vm), (ue, vm), (ue, vb)), q((ue, vm), (uc, vt), (uc, vm), (uc, vm)), q((uc, vm), (uc, vt), (ue, vm), (ue, vm))]); t = Part(vs, f, uv2, mid(sh)); t = t if normals(t)[:, 2].sum() > 0 else t.flip(); p = p if normals(p)[:, 2].sum() > 0 else p.flip(); p = p + t; d = np.hypot(p.v[:, 0], p.v[:, 1]) / R; p.c = np.asarray(tint) * (.78 + .22 * d)[:, None]; return p.map(lambda v: v + np.stack([v[:, 0] * 0, v[:, 0] * 0, wob * R * vnoise(v / R, 2., int(g.integers(99)), 1)], 1))
@asset('SugarPalm', GR, 'ต้นตาลโตนด')
def sugarpalm(st):
    g = np.random.default_rng(151); H = 13.; t = np.linspace(0, 1, 8); P = np.stack([st.pick(.10, .3, .9) * np.sin(t * 2.2), st.pick(.12, .1, .3) * t, H * t - .12], 1); r = np.interp(t, [0, .05, .2, .55, .75, 1], [.33, .26, .19, .175, .215, .17]) * st.pick(1, 1, 1.4); o = [palmtrunk(st, P, r, st.pick((.48, .45, .42), (.62, .60, .56), (.70, .62, .82)), .10, 20)]; top = P[-1]; N = st.pick(32, 17, 15); a0 = 0
    for i in range(N):
        q = i / (N - 1); a0 += 2.39996 + g.normal(0, .1); dead = q > st.pick(.84, .30, 2); e0 = 1.45 - st.pick(2.0, 2.7, 1.75) * q; L = st.pick(1.15, 1.1, 1.0) * g.uniform(.85, 1.1); p = arcpath(top + [math.cos(a0) * .12, math.sin(a0) * .12, .35 - .75 * q], a0, e0, st.pick(.28, .5, .5), L, 6); c = st.pick(lerp((.56, .70, .62), (1, 1, .82), 1 - q), (.85, .85, .8), cramp(.95 - q * .85, STEAL) ** 1.6); c = np.array(st.pick((.9, .85, .75), (.85, .8, .75), 1)) if dead else c; sh = 'strapdry' if dead else 'strap'; o.append(cellube(p, np.array([.062, .034, .026, .022, .020, .016]) * st.pick(1, 1, 1.6), st.n(6, 4), sh, 1, np.asarray(c) * st.pick((.75, .72, .60), 1, 1))); d = nz(p[-1] - p[-2]); f = fan(st, g, st.pick(1.02, .95, 1.25) * g.uniform(.88, 1.08), st.pick(36, 34, 15), st.pick(292, 280, 270), st.pick(.52, .48, .66), .05, st.pick(.16, .42, .10) + dead * .35, st.pick(.20, -.10, .16) - dead * .5, c, sh); tw = g.uniform(-.7, .7); nn = ortho(UP, d); nn = nz(nn + np.cross(d, nn) * tw); o.append(place(f, p[-1:], d[None], nn[None], [1.]))
    if st.lod < 2: k = st.pick(16, 6, 9); a = g.uniform(0, 6.28, k); v_, f_ = ico(L3(st, 1, 0, 0)); nut = boxuv(Part(v_ * [.082, .082, .075] + [0, 0, .075], f_, m=mid('plastic'))); q = top + np.stack([np.cos(a) * .32, np.sin(a) * .32, -.25 - g.uniform(0, .5, k)], 1); o.append(arr(nut, rots('x', g.uniform(-30, 30, k)), q, st.pick(1, 1, 1.4) * g.uniform(.85, 1.15, (k, 1)), np.array(st.pick((.10, .07, .07), (.06, .05, .05), (.45, .16, .42)))[None] * g.uniform(.7, 1.5, (k, 1)))); n = L3(st, 46, 16, 0); a = np.arange(n) * 2.39996; b = np.stack([np.interp(np.linspace(-.9, .15, n), P[:, 2] - H + .12, P[:, 0]) + np.cos(a) * .17 * st.pick(1, 1, 1.4), np.sin(a) * .17 * st.pick(1, 1, 1.4) + P[-1, 1], top[2] + np.linspace(-1.1, .15, n)], 1); sp_ = lathe([(.05, 0), (.032, .16), (.026, .30), (.004, .33)], 5, 'barkpalm', cap=False).sc(1, .5, 1); o.append(arr(sp_, rots('z', np.degrees(a) + 90) @ rots('x', np.full(n, 26.)), b, st.pick(1, 1, 1.5) * g.uniform(.7, 1.2, (n, 1)), np.array(st.pick((.62, .48, .34), (.5, .45, .4), (.9, .6, .66)))[None] * g.uniform(.7, 1.1, (n, 1))))
    return join(o)
@asset('ArecaPalm', GR, 'ต้นหมาก')
def areca(st):
    g = np.random.default_rng(161); H = 9.2; t = np.linspace(0, 1, 9); P = np.stack([st.pick(.16, .5, 1.1) * np.sin(t * 2.6 + .2), st.pick(.10, .2, .4) * t ** 2, H * t - .1], 1); P[:, 0] -= P[0, 0]; r = np.interp(t, [0, .02, .06, 1], [.115, .092, .074, .058]) * st.pick(1, 1, 1.7); o = [palmtrunk(st, P, r, st.pick((.72, .80, .62), (.72, .74, .68), (.82, .95, .86)), .16, 13)]; top = P[-1]; cs = np.array([top + [0, 0, -.02], top + [0, 0, .12], top + [0, 0, .5], top + [0, 0, .82], top + [0, 0, 1.0]]); k_ = st.pick(1, 1, 1.6); o.append(cellube(cs, np.array([.060, .082, .074, .052, .030]) * k_, st.n(12, 6), 'strap', 2, st.pick((.82, 1, .72), (.7, .7, .6), hexc('#7fd28e') ** 1.6))); NF = st.pick(10, 7, 8); a0 = 0; Lv, Ld = [], []
    for i in range(NF):
        q = i / (NF - 1); a0 += 2.39996 + g.normal(0, .12); dead = q > st.pick(1.1, .45, 2); p = arcpath(cs[-1] + [0, 0, -.12 * q], a0, st.pick(1.45 - 1.05 * q, 1.2 - 2.0 * q, 1.3 - 1.0 * q), st.pick(1.45, 1.3, 1.9), st.pick(2.35, 2.1, 2.3) * g.uniform(.86, 1.08) * (.7 if i == 0 else 1), 10, 1.5, g.normal(0, .15)); c = st.pick(lerp((.62, .74, .60), (1, 1, .78), 1 - q), (.85, .85, .8), cramp(.95 - q * .75, STEAL) ** 1.6); sh = 'strapdry' if dead else 'strap'; o.append(cellube(p, np.interp(np.linspace(0, 1, 10), [0, .2, 1], [.026, .017, .004]) * k_, st.n(6, 4), sh, 1, np.asarray(c) * (1, 1, .85))); (Ld if dead else Lv).append(pinnate(st, p, st.pick(30, 24, 13) * L3(st, 1, .42, .2), st.pick(.60, .55, .62), st.pick(.066, .052, .15) * L3(st, 1, 1.7, 2.8), g, .12, (62, 16), .45, st.pick(.34, .85, .35), tint=c, seg=L3(st, 4, 3, 2), miss=st.pick(0, .2, 0), jag=.45))
    for l, c in ((Lv, 'strap'), (Ld, 'strapdry')):
        if l: o.append(leafribs(l, c, .22 if st.lod == 0 else 0))
    if st.lod < 2:                                                            # betel nuts under the crown shaft
        v_, f_ = ico(0); nut = boxuv(Part(v_ * [.021, .021, .027] + [0, 0, .026], f_, m=mid('plastic')))
        for s in range(st.pick(3, 2, 2)):
            a1 = 2.1 * s + .4; b = arcpath(top + [math.cos(a1) * .05, math.sin(a1) * .05, -.02], a1, .5, 2.3, .55, 7); n = L3(st, st.pick(46, 18, 16), 18, 0); u = g.uniform(.35, 1, n); q = np.stack([np.interp(u * 6, np.arange(7), b[:, j]) for j in range(3)], 1) + g.normal(0, .045 * k_, (n, 3)); o += [cellube(b, .012 * k_, 5, 'strap', 1, (.9, .9, .5)), arr(nut, rots('x', g.uniform(0, 180, n)), q, st.pick(1, 1, 1.9) * g.uniform(.85, 1.2, (n, 1)), np.array(st.pick((.95, .30, .03), (.28, .13, .06), (1, .30, .12)) if s else st.pick((.20, .36, .08), (.2, .15, .08), (1, .62, .16)))[None] * g.uniform(.75, 1.1, (n, 1)))]
    return join(o)
def bigleaf(st, P, W, cell='banana', na=5, tint=(1, 1, 1), v=.22, wave=.03, seed=0, prof=None, under=(.92, 1.02, .95)):
    """broad leaf along the mid line P (k,3), folded like a V, with a wavy rim. The outline comes from the alpha of the cell"""
    P = np.asarray(P, float); k = len(P); T, X, N = pframe(P); b = np.linspace(0, 1, k); a = np.linspace(-1, 1, na); sh, x0, y0, w, h = CELL[cell]; y0 = 1 - y0 - h; A, B = np.meshgrid(a, b, indexing='ij'); W_ = W * (prof(B) if prof else 1); wv = wave * np.sin(B * 21 + seed * 3 + A * 1.3) * np.abs(A) * W; q = P[None] + X[None] * (A * W_ / 2 * math.cos(v))[..., None] + N[None] * (np.abs(A) * W_ / 2 * math.sin(v) + wv)[..., None]; L = np.r_[0, np.linalg.norm(np.diff(P, axis=0), axis=1).cumsum()]; L = L / L[-1]; U = np.stack([np.broadcast_to(x0 + w * (.5 + .4985 * A), A.shape), np.broadcast_to(y0 + h * (.002 + .996 * L), A.shape)], -1); p = grid(q, sh, U); p = p.flip() if (normals(p) * np.tile(N, (na, 1))).sum() < 0 else p; c = np.asarray(tint, float); p.c = np.broadcast_to(c, (len(p.v), 3)) * (.80 + .20 * B.reshape(-1, 1)); return p
@asset('BananaPlant', GR, 'ต้นกล้วย')
def banana(st):
    g = np.random.default_rng(171); o = []; stems = st.pick([(0, 0, 2.7, .105, 9), (.62, .35, 2.0, .085, 8), (-.45, .52, 1.35, .065, 7), (.2, -.6, .55, .035, 4)], [(0, 0, 2.6, .10, 7), (.62, .35, 1.6, .08, 5), (-.45, .52, 1.0, .06, 4)], [(0, 0, 2.3, .16, 7), (.8, .4, 1.4, .12, 5)])
    for s, (x, y, h, r, n) in enumerate(stems):
        lean = g.normal(0, .06, 2) + st.pick(0, .12 * (s == 1), 0); t = np.linspace(0, 1, 8); P = np.stack([x + lean[0] * h * t ** 2, y + lean[1] * h * t ** 2, h * t - .06], 1); rr = r * np.interp(t, [0, .08, .5, 1], [1.28, 1.05, .82, .48]); o.append(cellube(P, rr, st.n(16, 6), 'strap', 3, st.pick((.95, .92, .62), (.75, .7, .6), hexc('#a5dc8a') ** 1.4)))
        for k in range(L3(st, st.pick(5, 7, 0), 2, 0)):                       # dry sheaths round the stem
            a = g.uniform(0, 6.28); z0 = g.uniform(.05, .5) * h; q = np.linspace(0, 1, 5); c = np.stack([np.interp(z0 + q * h * .4, P[:, 2], P[:, j]) for j in range(2)], 1); b = np.linspace(-.8, .8, 4); rad = np.interp(z0 + q * h * .4, P[:, 2], rr); Q = np.stack([np.stack([c[:, 0] + np.cos(a + bb * (1 - .75 * q)) * (rad * 1.04 + .012 + .05 * q ** 3), c[:, 1] + np.sin(a + bb * (1 - .75 * q)) * (rad * 1.04 + .012 + .05 * q ** 3), z0 + q * h * .4], 1) for bb in b]); sh, x0, y0, w_, h_ = CELL['strapdry']; U = np.stack(np.meshgrid(x0 + w_ * (.05 + .9 * np.linspace(0, 1, 4)), .1 + .5 * q, indexing='ij'), -1); f = grid(Q, sh, U); o.append(f.tint(st.pick((1, .95, .85), (.9, .85, .8), 1)))
        top = P[-1]; a0 = g.uniform(0, 6)
        for i in range(n):
            q = i / max(n - 1, 1); a0 += 2.39996 + g.normal(0, .16); L = (1.05 + .33 * h) * g.uniform(.86, 1.08) * st.pick(1, .9, .95); dead = q > st.pick(.80, .20, 2) and h > 1.2; e0 = st.pick(1.42 - .85 * q, 1.2 - .9 * q, 1.35 - .75 * q); bend = st.pick(.75 + 1.15 * q, 1.9, 1.35 + .5 * q)
            if dead: e0, bend = st.pick(.3, .5, 0), st.pick(2.7, 2.4, 0)
            if i == 0 and st.k != 'H': e0, bend = 1.5, .12
            p = arcpath(top - [0, 0, .05 * h * q], a0, e0, bend, L * 1.22, 15, 1.7, g.normal(0, .18)); j = 3; o.append(cellube(p[:j + 1], np.linspace(rr[-1] * .55, .018, j + 1) * 1., st.n(7, 4), 'strapdry' if dead else 'strap', 1, (.95, .95, .7))); c = st.pick(lerp((.72, .84, .70), (1, 1, .84), 1 - q) * g.uniform(.9, 1), (1, .95, .9), cramp(np.clip(.98 - q * .75 + g.normal(0, .05), 0, 1), STEAL) ** 1.5); c = np.array(st.pick((1.15, .58, .42), (.72, .66, .6), 1)) if dead else c; W = (.45 + .12 * h) * (1.15 if st.k == 'S' else 1) * (.45 if dead else 1); lf = p[j:]; lf = lf if st.lod == 0 else lf[::L3(st, 1, 2, 4)] if len(lf[::L3(st, 1, 2, 4)]) > 2 else lf[[0, len(lf) // 2, -1]]
            if i == 0 and st.k != 'H': W *= .32
            o.append(bigleaf(st, lf, W, 'banana', L3(st, 7, 3, 3), c, st.pick(.30, -.55, .34) - (1.0 if dead else 0), st.pick(.035, .09, .02), i + s)); m = L3(st, 1, 0, 0)
            if m: o.append(cellube(lf[:-1] - pframe(lf[:-1])[2] * .006, np.linspace(.017, .005, len(lf) - 1) * st.pick(1, 1, 1.5), 5, 'strap' if not dead else 'strapdry', 1, np.array((1, 1, .8)) * (c if dead else 1)))
        if s == 0 and st.lod < 2:                                              # bunch and purple bud
            b = arcpath(top, -1.2, 1.1, 3.0, 1.35, 12, .8); o.append(cellube(b, np.linspace(.034, .020, 12) * st.pick(1, 1, 1.5), 7, 'strap', 1, (.9, .95, .6)));  hands = st.pick(6, 3, 4); fk = st.pick(13, 9, 7)
            for i in range(hands):
                u = 5.2 + i * st.pick(.62, .8, .85); c = np.array([np.interp(u, np.arange(12), b[:, j]) for j in range(3)]); al = np.linspace(-1.5, 1.5, fk) + i * 2.2; f = arcpath(np.zeros(3), 0, -.35, -1.25, .155 * st.pick(1, .8, 1.5), 5)[::L3(st, 1, 2, 2)]; fg = ptube(f, np.array([.008, .017, .019, .016, .004])[::L3(st, 1, 2, 2)] * st.pick(1, .9, 1.7), L3(st, 6, 3, 3), 'plastic'); o.append(arr(fg, rots('z', np.degrees(al)), c + np.stack([np.cos(al) * .028, np.sin(al) * .028, g.normal(0, .008, fk)], 1), g.uniform(.85, 1.1, (fk, 1)) * (1 - .06 * i), np.array(st.pick((.40, .55, .10), (.12, .10, .06), (1, .72, .12)))[None] * g.uniform(.8, 1.1, (fk, 1))))
            d = nz(b[-1] - b[-2]); bud = lathe([(.012, 0), (.050, .03), (.062, .085), (.045, .16), (.018, .21), (.002, .23)], 10, 'plastic', cap=False).tint(st.pick((.25, .04, .10), (.07, .03, .04), (.62, .06, .30))); o.append(bud.sc(st.pick(1, .9, 1.5)).T(M4(frame(d), b[-1] - d * .02))); o.append(bigleaf(st, np.array([b[-1] + d * .02, b[-1] + d * .10 + [.05, 0, .02], b[-1] + d * .16 + [.12, 0, .06]]), .11, 'petal', 3, st.pick((.35, .06, .12), (.1, .05, .05), (.7, .1, .3)), .3, 0))
    if st.lod == 0: o.append(fallen(st, g, 9, .3, 1.1, ['dead2', 'dead3'], .30))
    return join(o)
@asset('BambooClump', GR, 'กอไผ่')
def bamboo_(st):
    g = np.random.default_rng(181); o = []; N = int(st.pick(34, 30, 13) * L3(st, 1, .62, .4)); a = np.arange(N) * 2.39996; rr = .82 * np.sqrt((np.arange(N) + .5) / N) * g.uniform(.72, 1.22, N); a = a + g.normal(0, .16, N); LP, LD = [], []; k_ = st.pick(1, 1, 1.9)
    for i in range(N):
        H = st.pick(9.6, 8.6, 8.6) * (g.uniform(.74, 1.08) if i % 5 else g.uniform(.42, .7)); az = a[i] + g.normal(0, .55); dead = g.random() < st.pick(.10, .55, 0); out = .25 + rr[i] * 1.3; t = np.linspace(0, 1, 16); arch = st.pick(2.6, 2.2, 3.2) * out * g.uniform(.6, 1.2); lean = .28 * out + (g.uniform(.6, 2.6) if dead and st.k == 'H' and i % 3 == 0 else 0); x = lean * t * H * .28 + arch * t ** 2.7; z = H * (t - .30 * t ** 3.2 * min(arch / 3, 1.2)); P = np.stack([math.cos(a[i]) * rr[i] + np.cos(az) * x, math.sin(a[i]) * rr[i] + np.sin(az) * x, z - .06], 1); r0 = g.uniform(.032, .050) * k_
        if dead and st.k == 'H': e = int(g.integers(6, 14)); P = P[:e]; t = t[:e]
        nd = L3(st, .34, 1.1, 3.) * st.pick(1, 1, 1.4); S = np.r_[0, np.linalg.norm(np.diff(P, axis=0), axis=1).cumsum()]; m = max(3, int(S[-1] / nd)); s = np.linspace(0, S[-1], m); Q = np.stack([np.interp(s, S, P[:, j]) for j in range(3)], 1); q = r0 * (1 - .86 * (s / S[-1] * t[-1]) ** 1.5); base = np.array(st.pick([(.27, .56, .22), (.42, .64, .27), (.22, .47, .21)], [(.42, .40, .26), (.55, .46, .28), (.34, .34, .24)], [(.62, .90, .50), (.95, .92, .48), (.42, .82, .60)])[int(g.integers(3))]) if not dead else np.array(st.pick((.95, .80, .55), (.75, .66, .5), 1))
        if st.lod == 0:                                                        # a ring at every node
            e = .012 * k_; T = nz(np.gradient(Q, axis=0)); Q2 = np.stack([Q - T * e * 2.2, Q, Q + T * e * 1.6], 1).reshape(-1, 3); q2 = np.stack([q, q * 1.20, q * .97], 1).ravel(); Q2, q2 = Q2[1:-1], q2[1:-1]; c = np.tile(np.array([[.96], [.80], [1.10]]), (m, 1))[1:-1] * base
        else: Q2, q2, c = Q, q, np.broadcast_to(base, (m, 3))
        o.append(ptube(Q2, q2, st.n(st.pick(6, 6, 9), 3), 'bamboo', np.clip(c * g.uniform(.85, 1.1), 0, 1.2)))
        if dead and st.k == 'H': o.append(snag(Q[-1], Q[-1] - Q[-2], float(q[-1]), g, 'bamboo', st)); continue
        u = np.arange(m) / m; j = np.flatnonzero(u > st.pick(.34, .5, .40)); LP.append(Q[j]); LD.append(nz(np.gradient(Q, axis=0))[j])
    if LP:
        P, D = np.concatenate(LP), np.concatenate(LD); n = int(st.pick(5400, 800, 900) * L3(st, 1, .36, .13)); i = g.integers(0, len(P), n); b = g.uniform(0, 6.28, n); F_ = np.stack([np.cos(b), np.sin(b), b * 0], 1); d = nz(D[i] * .35 + F_ + UP * g.uniform(-.45, .45, n)[:, None]); s = st.pick(.56, .56, 1.15) * g.uniform(.6, 1.25, n) * L3(st, 1, 1.6, 2.4); p = P[i] + F_ * .02 + D[i] * g.uniform(-.1, .1, (n, 1)); nr = nz(UP + g.normal(0, .5, (n, 3))); q = p + d * s[:, None] * .5; o.append(cards(st, 'bamboo', p, d, nr, s, leaftint(st, g, q, nz(nr + q * [1, 1, 0] * .3), s, 3, vox=.6, **(dict(lo=(.56, .80, .60), hi=(.88, 1.06, .74), yellow=.15) if st.k == 'N' else {})), g, .62 if st.k != 'S' else .42, .12, .74 if st.k != 'S' else 1., res=L3(st, (2, 3), (2, 2), (2, 2)) if st.k != 'S' else None))
    if st.lod == 0: o += [fallen(st, g, st.pick(60, 90, 24), .1, 1.9, ['strewn'], .42), fallen(st, g, st.pick(30, 50, 12), .1, 1.5, ['dead4'], .20)]
    return join(o)
@asset('TreeFern', GR, 'ต้นเฟิร์นยักษ์ ดอยอินทนนท์')
def treefern(st):
    g = np.random.default_rng(191); H = 3.3; t = np.linspace(0, 1, 9); P = np.stack([st.pick(.10, .25, .45) * np.sin(t * 2.4), .08 * t, H * t - .1], 1); r = np.interp(t, [0, .06, .3, 1], [.20, .15, .10, .115]) * st.pick(1, 1, 1.5); o = [ptube(catmull(P, 4), np.interp(np.linspace(0, 1, 33), t, r) * (1 + .10 * (np.arange(33) % 2)), st.n(14, 6), 'bark').tint(st.pick((.46, .36, .28), (.55, .5, .45), (.72, .55, .72)))]; top = P[-1]; n = int(st.pick(150, 130, 46) * L3(st, 1, .14, 0)); a = np.arange(n) * 2.39996; z = np.linspace(.25, H - .05, n)
    if n: stub = lathe([(.022, 0), (.016, .06), (.012, .115), (.004, .13)], 5, 'bark', cap=False); c = np.stack([np.interp(z, P[:, 2], P[:, j]) for j in (0, 1)], 1); q = np.interp(z, P[:, 2], r) * .85; o.append(arr(stub, rots('z', np.degrees(a) + 90) @ rots('x', np.full(n, 40.)), np.stack([c[:, 0] + np.cos(a) * q, c[:, 1] + np.sin(a) * q, z], 1), g.uniform(.7, 1.3, (n, 1)) * st.pick(1, 1, 1.8), np.array(st.pick((.42, .30, .2), (.45, .4, .34), (.8, .5, .6)))[None] * g.uniform(.6, 1.1, (n, 1))))
    N = st.pick(17, 12, 10); a0 = 0
    for i in range(N):
        q = i / (N - 1); a0 += 2.39996 + g.normal(0, .1); dead = q > st.pick(.86, .35, 2); L = st.pick(2.25, 2.0, 2.0) * g.uniform(.85, 1.08); p = arcpath(top + [math.cos(a0) * .05, math.sin(a0) * .05, -.06 * q], a0, 1.25 - st.pick(.95, 1.4, .85) * q if not dead else -.3, st.pick(1.15, 1.6, 1.7) if not dead else 1.35, L, 11, 1.25, g.normal(0, .12)); c = st.pick(lerp((.56, .70, .58), (1, 1, .80), 1 - q), (.85, .82, .75), cramp(.98 - q * .8, STEAL) ** 1.6); c = np.array(st.pick((.62, .42, .26), (.5, .42, .36), 1)) if dead else np.asarray(c); o.append(cellube(p, np.linspace(.020, .003, 11) * st.pick(1, 1, 1.6), st.n(5, 3), 'strapdry', 1, st.pick((.55, .42, .30), (.6, .55, .5), (.8, .6, .7))))
        k = L3(st, st.pick(20, 16, 10), 9, 4); u = np.tile(np.linspace(.12, .985, k), 2); sg = np.repeat([-1., 1.], k); T, X, Y = pframe(p); x = u * 10; b, T, X, Y = [np.stack([np.interp(x, np.arange(11), v[:, j]) for j in range(3)], 1) for v in (p, T, X, Y)]; l = L * .27 * np.sin(np.pi * np.clip(u * .80 + .19, 0, 1)) ** .8 * g.uniform(.9, 1.08, 2 * k) + .03; ph = np.radians(78 - 34 * u ** 2); d = T * np.cos(ph)[:, None] + X * (sg * np.sin(ph))[:, None] + Y * .10; o.append(cards(st, 'tfern' if st.k != 'S' else 'fern', b, d, Y, l, c * (g.uniform(.86, 1.05, 2 * k) * (.82 + .18 * u))[:, None], g, .34 + .5 * dead, .08, L3(st, 1.0, 1.7, 2.6), (1, 1, 1), L3(st, (3, 4), (2, 2), (2, 2)), .84))
    for i in range(st.pick(3, 2, 3) if st.lod < 2 else 0):                    # rolled young fronds
        b = 2.1 * i + .5; th = np.linspace(0, 1, 22); R = .085 * st.pick(1, 1, 1.5); s0 = .32 + .1 * i; q = np.concatenate([np.stack([np.zeros(5), np.linspace(0, s0, 5)], 1), np.stack([R - R * (1 - .8 * th) * np.cos(th * 9), s0 + R * (1 - .8 * th) * np.sin(th * 9)], 1)[1:]]); pt = np.stack([math.cos(b) * (.05 + q[:, 0]), math.sin(b) * (.05 + q[:, 0]), q[:, 1]], 1) + top; o.append(cellube(pt, np.linspace(.018, .007, len(q)) * st.pick(1, 1, 1.6), 6, 'strapdry', 1, st.pick((.8, .72, .42), (.6, .5, .4), hexc('#ff9a7a'))))
    return join(o)
# ------------------------------------------------------------------ dead trees
@asset('DeadTree_A', GR, 'ต้นไม้ตายยืนต้น 1')
def dead_a(st):
    seed = 203; g = np.random.default_rng(seed); sp = spine(st, 3.0, 8, (.5, -.2), st.pick(.12, .28, .5), .3); C = np.concatenate([ring(3, 1.4, 8.4, 1.5, g, 0, .8), ring(4, 3.2, 6.6, 1.5, g, .4, .8), ring(3, 3.9, 4.6, 1.2, g, 1.1, .7)]); T, w = broad(st, seed, sp, C, 'barkfig', .34, 2.0, .010, .05, st.pick(.042, .052, .042), st.pick(5, 6, 5), .34, .42, .04, st.pick(.34, .5, .30), .35, .3, st.pick(.08, .18, .16), .7, .6, rootrun(g, .40, 9, st.pick(3.6, 4.6, 3.4), .6, .30, wig=.8, seg=11) + strands(g, .27, 5, 2.9, 1.6, .40), .035, (.15, .7, .1), st.pick((1., .96, .88), (.85, .85, .85), (1, .95, 1)), (8, .025, .12), hd=1, sd=1, relax=1); o = [w]
    if st.k == 'N': T.broken = []; o.append(leafage(T, C, 'deadtwig', 60, .5, .02, st, seed, 0, .3, .6))
    if st.k == 'H': o += [hangers(st, T, 110, 1.3, 'beard', .02, .2, 1.8, seed), hangers(st, T, 22, 1.6, 'rootlets', .04, .3, 2.4, seed + 1), leafage(T, C, 'deadtwig', 40, .5, .02, st, seed, -.3, .3, .6)]
    if st.k == 'S': o += [leafage(T, C, 'deadtwig', 150, .8, .04, st, seed, .1, .4, .6, tint=dict(ramp=[(0, '#b0506a'), (.5, '#ff8f6a'), (1, '#ffe0a0')]))]
    o.append(shelf(st, skinof(w, sp, .6, 2.6, pad=-.02), g, st.pick(7, 14, 8), .5, 2.2, st.pick(.10, .13, .20))); return join(o)
@asset('DeadTree_B', GR, 'ต้นไม้ตายหักโค่น')
def dead_b(st):
    """broken hollow trunk with a fallen top"""
    seed = 217; g = np.random.default_rng(seed); H = st.pick(3.6, 4.0, 3.2); sp = spine(st, H, 9, (.35, .15), st.pick(.06, .12, .25), 1.2); R0 = .46; vx = st.pick(.045, .054, .06) * L3(st, 1, 2.2, 4.6); t = np.linspace(0, 1, 9); runs = [(sp, R0 * np.interp(t, [0, .2, 1], [1.15, .95, .80]))] + rootrun(g, .52, 10, st.pick(3.4, 4.4, 3.0), .7, .30, wig=.7, seg=10) + strands(g, .36, 7, H * .92, .9, .36); lm = [(np.array([sp[5], sp[5] + [.9, -.3, .5], sp[5] + [1.7, -.7, 1.3], sp[5] + [2.0, -1.0, 2.0]]), np.array([.17, .13, .09, .06])), (np.array([sp[4], sp[4] + [-.8, .4, .35], sp[4] + [-1.35, .5, .95]]), np.array([.15, .11, .085]))]; runs += lm; tmp = {}
    lo, hi = [np.array(v, float) for v in ((-3.2, -3.2, -.15), (3.2, 3.2, H + 2.6))]
    base = softwood; M = [(np.float32(P), np.float32(r)) for P, r in runs]; kk = [max(.5 * float(np.max(r)), vx * 1.2) for _, r in runs]
    def f(p):
        d = np.full(len(p), 9., np.float32)
        for (P, r), k in zip(M, kk):
            j = np.flatnonzero(((p > (P - r[:, None]).min(0) - vx * 8 - k) & (p < (P + r[:, None]).max(0) + vx * 8 + k)).all(1))
            if not len(j): continue
            q = p[j]; e = np.full(len(q), 9., np.float32)
            for a, b, ra, rb in zip(P[:-1], P[1:], r[:-1], r[1:]): ba = b - a; l = float(ba @ ba) + 1e-9; pa = q - a; u = np.clip(pa @ ba / l, 0, 1); e = np.minimum(e, np.sqrt(((pa - u[:, None] * ba) ** 2).sum(1)) - (ra + (rb - ra) * u))
            d[j] = F.smin(d[j], e, k)
        a = np.arctan2(p[:, 1] - sp[-1, 1], p[:, 0] - sp[-1, 0]); rim = H - .55 + st.pick(.42, .62, .25) * (np.abs(((a * 2.9 + 1.3 * np.sin(a * 3)) % 2) - 1) - .4) + .55 * np.cos(a - .8); ax = np.stack([np.interp(p[:, 2], sp[:, 2], sp[:, j]) for j in (0, 1)], 1); q = np.hypot(p[:, 0] - ax[:, 0], p[:, 1] - ax[:, 1]); near_ = q < .85; top = np.where(near_, p[:, 2] - rim, -9); hol = np.where(p[:, 2] > .5, .27 + .03 * np.sin(p[:, 2] * 5) - q, -9); door = .30 - np.sqrt(((p - np.array([sp[2, 0] - .05, sp[2, 1] - .42, 1.15])) ** 2 * [1.5, .9, .38]).sum(1)); d = np.maximum(d, top); d = -F.smin(-d, -hol, vx * 1.3); d = -F.smin(-d, -door, vx * 1.6); return np.maximum(d, -.12 - p[:, 2]).astype(np.float32)
    w = solid(F.mesh(f, lo, hi, vx, 'barkfig')); w = barkuv(w, runs, 'barkfig', .035 * L3(st, 1, .6, .2), 9, barktint(st, seed, st.pick(.35, .9, .12), 1.6, st.pick((.92, .86, .78), (.85, .85, .85), (1, .95, 1)))); ax = np.stack([np.interp(w.v[:, 2], sp[:, 2], sp[:, j]) for j in (0, 1)], 1); q = np.hypot(w.v[:, 0] - ax[:, 0], w.v[:, 1] - ax[:, 1]); n = normals(w); inn = (q < .40) & (w.v[:, 2] > .4) & ((n[:, 0] * (w.v[:, 0] - ax[:, 0]) + n[:, 1] * (w.v[:, 1] - ax[:, 1])) < 0); w.c[inn] *= (.32, .26, .22); o = [w]
    o += [snag(P[-1], P[-1] - P[-2], r[-1] * .97, g, 'barkfig', st) for P, r in lm]
    lg = np.array([[-2.9, -1.5, .20], [-1.7, -1.7, .24], [-.3, -1.65, .25], [1.0, -1.45, .20], [2.0, -1.0, .13], [2.7, -.5, .22]]) if st.k != 'S' else np.array([[-2.2, -1.5, .27], [-1.1, -1.7, .30], [.1, -1.6, .30], [1.1, -1.3, .24]]); rl = np.linspace(.27, .10, len(lg)) * st.pick(1, 1, 1.1); lp = catmull(np.c_[lg, rl], 5); o += [ptube(lp[:, :3], lp[:, 3] * (1 + .10 * vnoise(lp[:, :3], 1.1, 4, 2)), st.n(18, 6), 'barkfig', np.array(st.pick((.80, .76, .68), (.8, .8, .8), (.95, .9, .95)))), snag(lp[0, :3], lp[0, :3] - lp[1, :3], lp[0, 3], g, 'barkfig', st), snag(lp[-1, :3], lp[-1, :3] - lp[-2, :3], lp[-1, 3], g, 'barkfig', st)]
    for i in range(st.pick(5, 7, 2)): k = int(g.integers(4, len(lp) - 3)); d = nz(np.array([g.normal(0, .5), g.normal(0, .8), g.uniform(.35, 1)])); L = g.uniform(.4, 1.3); u = np.linspace(0, 1, 6)[:, None]; q = lp[k, :3] + d * u * L + wander(g, 6, .08 * L); o += [ptube(q, lp[k, 3] * np.linspace(.42, .20, 6), st.n(7, 4), 'barkfig', np.full(3, .8)), snag(q[-1], q[-1] - q[-2], lp[k, 3] * .2, g, 'barkfig', st)]
    o.append(shelf(st, trunkskin(sp, lambda z, a: a * 0 + .50), g, st.pick(8, 18, 9), .5, H - 1.4, st.pick(.12, .14, .20)))
    if st.k != 'S': k = np.linspace(4, len(lp) - 6, st.pick(5, 9, 0)).astype(int); o.append(ferns(st, lp[k, :3] + UP * (lp[k, 3] * .85)[:, None], UP, .42, g, 7)); a = g.uniform(0, 6.28, 7); o.append(ferns(st, np.stack([np.cos(a) * 1.0, np.sin(a) * 1.0, a * 0], 1), UP, .55, g, 7))
    if st.k == 'H': T = Tree(st, 1); [T.path(P) for P, _ in lm]; T.par[4] = -1; T.r = np.concatenate([r for _, r in lm]); T.broken = []; o.append(hangers(st, T, 34, .9, 'beard', .03, .3, 1.2, 4))
    if st.lod == 0: o.append(fallen(st, g, 60, .8, 2.8, ['dead1', 'dead2', 'dead4'], .15))
    return join(o)
# ------------------------------------------------------------------ small plants
def tone(st, g, n, dark=.62, warm=.25, t=None):
    """tints for n leaves: N green to yellowish, H dull, S along the teal-to-gold ramp"""
    q = g.random(n) if t is None else np.clip(np.asarray(t) + g.normal(0, .08, n), 0, 1); 
    if st.k == 'S': return cramp(.18 + .74 * q, STEAL) ** 1.7
    a, b = st.pick((np.array([.76, .92, .74]) * dark / .62, np.array([1.05, 1.05, .82])), (np.array([.62, .62, .58]), np.array([1., .95, .84])), 0); return (a + (b - a) * q[:, None]) * g.uniform(.86, 1.06, n)[:, None]
def grassblades(st, g, pos, h, w, lean, curl, seg=4, dry=.12, t=None, spread=None):
    """single blades as strips: pos (n,3), h (n) height"""
    n = len(pos); a = g.uniform(0, 6.28, n) if spread is None else spread; l = np.minimum(np.abs(g.normal(0, lean, n)), lean * 2); d = np.stack([np.cos(a) * np.sin(l), np.sin(a) * np.sin(l), np.cos(l)], 1); o = np.stack([np.cos(a), np.sin(a), a * 0], 1); u = np.linspace(0, 1, seg); c = curl * g.uniform(.3, 1.25, n); P = pos[:, None] + (d[:, None] * u[None, :, None] + o[:, None] * (c[:, None] * u ** 2)[..., None] - UP * (c[:, None] * .55 * u ** 2.4)[..., None]) * h[:, None, None]; s = np.cross(o, UP) + o * g.normal(0, .5, (n, 1)); W = w * g.uniform(.7, 1.3, (n, 1)) * np.interp(u, [0, .3, .7, 1], [.8, 1, .75, .06]); c = tone(st, g, n, t=t); k = g.random(n) < dry * st.pick(1, 4, 0); return join([ribbons('strap', P[~k], s[~k], W[~k], c[~k], tipc=st.pick((1.1, 1.02, .75), (1, .9, .8), (1.25, 1.1, .9))), ribbons('strap' if st.k == 'H' else 'strapdry', P[k], s[k], W[k], np.array(st.pick((1, 1, 1), (1.12, 1.28, 1.76), (1, 1, 1))) * g.uniform(.75, 1.05, (k.sum(), 1)))])      # H: straw from the pale sheet, the dry one turns black at night
@asset('GrassTuft_A', GR, 'กอหญ้าเตี้ย')
def grass_a(st):
    if st.k != 'S':
        """close short clump as it grows on a verge that is mown now and then: many low blades that lean outwards from three crowns, last year's thatch at the foot, a few seed stalks"""
        g = np.random.default_rng(301); n = int(st.pick(620, 520, 1) * L3(st, 1, .36, .16)); c0 = np.array([(0, 0), (.10, .05), (-.07, .09), (.02, -.11)]); k = g.choice(4, n, p=(.40, .22, .20, .18)); a = g.uniform(0, 6.28, n); q = np.array([.105, .075, .075, .07])[k] * np.sqrt(g.random(n)); p = np.stack([c0[k, 0] + np.cos(a) * q, c0[k, 1] + np.sin(a) * q, np.full(n, -.012)], 1); out = q / .105; h = np.array([.235, .19, .175, .205])[k] * g.uniform(.45, 1.15, n) * (1.08 - .35 * out); old = g.random(n) < st.pick(.16, .60, 1); az = a + g.normal(0, .55, n); o = []
        for w, dry, tt, hh, le in ((~old, 0, st.pick((.90, .83, .58), (.62, .92, .84), 1), 1., .42), (old, st.pick(1, 0, 1), st.pick((.92, .94, .78), (1.12, 1.30, 1.80), 1), st.pick(.62, .74, 1), .85)): b = grassblades(st, g, p[w], h[w] * hh, st.pick(.0072, .0066, 1) * L3(st, 1, 1.8, 2.9), le, .62, L3(st, 4, 3, 3), dry, None, az[w]); low = np.clip(b.v[:, 2] / .10, 0, 1); b.c = np.clip(b.c * np.array(tt) * (st.pick(.52, .70, 1) + st.pick(.48, .30, 0) * low)[:, None], 0, st.pick(1.3, 2.4, 1)); o.append(b)      # H: straw, from the pale sheet; the dry one is nearly black at night
        return join(o)
    g = np.random.default_rng(301); n = int(st.pick(230, 170, 74) * L3(st, 1, .34, .10)); a, r = g.uniform(0, 6.28, n), .17 * np.sqrt(g.random(n)); p = np.stack([np.cos(a) * r, np.sin(a) * r, np.full(n, -.01)], 1); h = st.pick(.34, .36, .34) * g.uniform(.45, 1.15, n) * (1.15 - r / .3); o = [grassblades(st, g, p, h, st.pick(.0085, .0075, .030) * L3(st, 1, 1.9, 3.6), .38, .42, L3(st, 4, 3, 3), .14, None, a + g.normal(0, .7, n))]
    m = L3(st, 6, 2, 0); b = np.arange(m) * np.pi / max(m, 1); 
    if m: o.append(cards(st, 'grass', np.zeros((m, 3)) + g.normal(0, .03, (m, 3)) * [1, 1, 0], nz(UP + g.normal(0, .12, (m, 3))), np.stack([np.cos(b), np.sin(b), b * 0], 1), .27, tone(st, g, m) * .8, g, .1, .1, tap=(1, 1, 1)))
    return join(o)
@asset('GrassTuft_B', GR, 'กอหญ้าคา')
def grass_b(st):
    g = np.random.default_rng(307); n = int(st.pick(260, 200, 80) * L3(st, 1, .34, .10)); a, r = g.uniform(0, 6.28, n), .20 * np.sqrt(g.random(n)); p = np.stack([np.cos(a) * r, np.sin(a) * r, np.full(n, -.01)], 1); h = st.pick(.92, .95, .85) * g.uniform(.4, 1.12, n) * (1 - .25 * r / .2); o = [grassblades(st, g, p, h, st.pick(.0125, .011, .044) * L3(st, 1, 1.9, 3.6), .24, st.pick(.52, .62, .55), L3(st, 6, 4, 3), .16, None, a + g.normal(0, .7, n))]; m = int(st.pick(15, 11, 7) * L3(st, 1, .5, .3)); a = g.uniform(0, 6.28, m); l = g.uniform(.05, .35, m); H = g.uniform(.95, 1.25, m) * st.pick(1, .9, 1); d = np.stack([np.cos(a) * np.sin(l), np.sin(a) * np.sin(l), np.cos(l)], 1); t = np.linspace(0, 1, 5)
    for i in range(m): P = p[i % n] + d[i] * (t * H[i])[:, None] + np.array([math.cos(a[i]), math.sin(a[i]), 0]) * (t ** 2 * .10)[:, None]; e = nz(P[-1] - P[-2]); o.append(cellube(P, .0032 * st.pick(1, 1, 2.6), 4, 'strapdry', 1, st.pick((.95, 1, .7), (.8, .7, .6), 1))); q = ptube(np.array([[0, 0, 0], [0, 0, .03], [0, 0, .08], [0, 0, .15], [0, 0, .20]])[::L3(st, 1, 2, 2)], np.array([.002, .010, .014, .011, .002])[::L3(st, 1, 2, 2)], L3(st, 7, 4, 3), 'cloth'); o.append(q.sc(st.pick(1, .8, 2.2)).T(M4(frame(e), P[-1] - e * .02)).tint(st.pick((.93, .86, .74), (.62, .55, .45), (1, .72, .60))))
    return join(o)
def head(st, cell, r, dome=.25, n=3): return sheetleaf(cell, 2 * r, 2 * r, n, n, lambda a, b: -dome * r * (a ** 2 + (b * 2 - 1) ** 2)).mv(0, -r, 0)
@asset('WildFlowers', GR, 'ดอกไม้ป่าริมทาง')
def wildflowers(st):
    g = np.random.default_rng(313); o = []; n = int(st.pick(300, 240, 80) * L3(st, 1, .34, .10)); a, r = g.uniform(0, 6.28, n), .55 * np.sqrt(g.random(n)); p = np.stack([np.cos(a) * r, np.sin(a) * r * .8, np.full(n, -.01)], 1); o.append(grassblades(st, g, p, .30 * g.uniform(.4, 1.2, n), st.pick(.008, .007, .028) * L3(st, 1, 1.9, 3.6), .35, .4, L3(st, 4, 3, 3), .1)); k = int(st.pick(24, 16, 9) * L3(st, 1, .5, .2)); b = g.uniform(0, 6.28, k); s = np.sqrt(g.random(k)) * .5; o.append(cards(st, 'weed', np.stack([np.cos(b) * s, np.sin(b) * s * .8, b * 0 - .01], 1), nz(UP + g.normal(0, .25, (k, 3))), nz(g.normal(0, 1, (k, 3)) * [1, 1, .1]), g.uniform(.18, .30, k), tone(st, g, k), g, .2, .2, tap=(1, 1, 1)))
    N = int(st.pick(40, 26, 15) * L3(st, 1, .6, .4)); kinds = [('cosmos', .034, .42), ('daisy', .021, .30), ('cosmos', .030, .50), ('verbena', .035, .44)]
    for i in range(N):
        c, rr, H = kinds[i % 4]; rr *= st.pick(1, .95, 2.1); H *= g.uniform(.7, 1.25); a = g.uniform(0, 6.28); s = .50 * math.sqrt(g.random()); f = np.array([math.cos(a) * s, math.sin(a) * s * .8, -.01]); b = g.uniform(0, 6.28); l = g.uniform(.02, .30); t = np.linspace(0, 1, 5)[:, None]; P = f + np.array([math.cos(b) * math.sin(l), math.sin(b) * math.sin(l), math.cos(l)]) * t * H + np.array([math.cos(b), math.sin(b), 0]) * t ** 2 * .05; o.append(cellube(P, .0024 * st.pick(1, 1, 2.4), 4, 'strap', 1, tone(st, g, 1)[0])); d = nz(nz(P[-1] - P[-2]) + g.normal(0, .35, 3) + [0, -.15, 0]); 
        if st.k == 'H': d = nz(d - UP * g.uniform(0, 1.6))
        tn = np.ones(3) * g.uniform(.85, 1.05) * np.array((1, 1, 1) if i % 3 or c != 'cosmos' else st.pick((.95, .62, .75), (.8, .7, .7), (1, .60, .66)))
        if c == 'verbena': o.append(cards(st, c, np.repeat(P[-1:] - d * rr, 2, 0), d, np.array([[1, 0, 0], [0, 1, 0]]) + 0., rr * 2.1, tn, g, .05, .1, tap=(1, 1, 1), res=(2, 2)))
        else:
            q = head(st, c, rr, -.35, L3(st, 5, 3, 2)); q = q + q.flip().mv(0, 0, -.0015) if st.lod == 0 else q; o.append(q.T(M4(frame(d), P[-1])).tint(tn))
            if st.lod == 0: o.append(cellube(np.array([P[-1] - d * .010, P[-1] - d * .001]), np.array([.003, .008]) * st.pick(1, 1, 1.8), 6, 'strap', 1, .8 * tone(st, g, 1)[0]))
    return join(o)
@asset('VerbenaPatch', GR, 'ทุ่งดอกเวอร์บีน่า ม่อนแจ่ม')
def verbena(st):
    """2 x 2 m module of a flower field"""
    g = np.random.default_rng(317); N = int(st.pick(84, 66, 40) * L3(st, 1, .5, .26)); m = int(math.ceil(math.sqrt(N))); xy = (np.stack(np.meshgrid(np.arange(m), np.arange(m)), -1).reshape(-1, 2)[:N] + .5 + g.uniform(-.42, .42, (N, 2))) / m * 2 - 1; o = []; hp, hd, hs = [], [], []; t = np.linspace(0, 1, 4)[:, None]; k_ = st.pick(1, 1, 2.)
    for x, y in xy:
        H = st.pick(.82, .72, .72) * g.uniform(.72, 1.15); l = g.normal(0, .08, 2) + st.pick(0, 1, 0) * g.normal(0, .12, 2); P = np.array([x, y, -.02]) + np.array([l[0], l[1], 1]) * t * H; o.append(cellube(P, np.linspace(.0042, .0028, 4) * k_, L3(st, 4, 3, 3), 'strap', 1, np.array(st.pick((.75, .85, .62), (.8, .75, .65), (.5, .8, .62)))) if st.lod < 2 else Part()); top = P[-1]; hp.append(top); hd.append(UP + g.normal(0, .15, 3)); hs.append(1.)
        for s in range(L3(st, 4, 2, 0)): u = g.uniform(.45, .85); b = P[0] + (P[-1] - P[0]) * u; a = g.uniform(0, 6.28); L = g.uniform(.14, .30); e = b + np.array([math.cos(a) * L * .55, math.sin(a) * L * .55, L]); (o.append(cellube(np.array([b, (b + e) / 2 + [math.cos(a) * L * .12, math.sin(a) * L * .12, 0], e]), .0022 * k_, 3, 'strap', 1, np.array(st.pick((.75, .85, .62), (.8, .75, .65), (.5, .8, .62))))) if st.lod == 0 else None); hp.append(e); hd.append(np.array([math.cos(a) * .4, math.sin(a) * .4, 1])); hs.append(g.uniform(.6, .95))
    o = [q for q in o if q is not None]; hp, hd, hs = np.array(hp), nz(np.array(hd)), np.array(hs) * st.pick(.052, .046, .105) * L3(st, 1, 1.35, 2.3); n = len(hp); v = g.uniform(.74, 1.06, n)[:, None] * np.array([1, 1, 1.]); keep = g.random(n) > st.pick(0, .35, 0); hp, hd, hs, v = hp[keep], hd[keep], hs[keep], v[keep]; n = len(hp); a = g.uniform(0, 6.28, n)
    for q in range(L3(st, 2, 2, 1)): b = a + q * np.pi / 2; o.append(cards(st, 'verbena', hp - hd * hs[:, None] * .55, hd, np.stack([np.cos(b), np.sin(b), b * 0], 1), hs * 1.6, v, g, .0, .0, tap=(1, 1, 1), res=(2, 2), dark=1))
    if st.lod < 2: o.append(cards(st, 'verbena', hp - np.stack([np.cos(a), np.sin(a), a * 0], 1) * hs[:, None] * .8 + hd * hs[:, None] * .20, np.stack([np.cos(a), np.sin(a), a * 0 + .05], 1), hd, hs * 1.6, v, g, .12, .10, tap=(1, 1, 1), res=L3(st, (3, 3), (2, 2), (2, 2)), dark=1))
    m = int(st.pick(260, 210, 90) * L3(st, 1, .30, .08)); p = np.c_[g.uniform(-1, 1, (m, 2)), np.full(m, -.02)]; o.append(grassblades(st, g, p, .50 * g.uniform(.4, 1.15, m), st.pick(.013, .011, .045) * L3(st, 1, 2., 4.), .22, .30, 3, .06, np.full(m, .25))); m = int(st.pick(60, 40, 22) * L3(st, 1, .5, .3)); p = np.c_[g.uniform(-.95, .95, (m, 2)), np.full(m, -.02)]; a = g.uniform(0, 6.28, m); o.append(cards(st, 'grass', p, nz(UP + g.normal(0, .1, (m, 3))), np.stack([np.cos(a), np.sin(a), a * 0], 1), g.uniform(.28, .42, m), tone(st, g, m, t=np.full(m, .15)), g, .1, .1, tap=(1, 1, 1), res=(2, 2))); return join(o)
def pompom(st, r):
    """marigold: dome of petals from the picture, a frill of real ones below, green cup"""
    n = L3(st, 16, 8, 6); a = 2 * np.pi * np.arange(n) / n; sh, x0, y0, w, h = CELL['marig']; y0 = 1 - y0 - h; pr = [(0.02, .70), (.40, .64), (.74, .42), (.96, .10), (.90, -.12)]; pr = pr if st.lod == 0 else pr[::2]; V = np.array([[(math.cos(b) * q * r, math.sin(b) * q * r, z * r) for q, z in pr] for b in a]); uvr = np.array([.0, .20, .34, .44, .47])[::1 if st.lod == 0 else 2]; b = 2 * np.pi * np.arange(n + 1) / n; U = np.stack([x0 + w * (.5 + np.cos(b)[:, None] * uvr), y0 + h * (.5 + np.sin(b)[:, None] * uvr)], -1); p = grid(V, sh, U, wu=True); p = p if normals(p)[1, 2] > 0 else p.flip()
    if st.lod == 0: m = 11; c = 2 * np.pi * np.arange(m) / m; e = np.stack([np.cos(c), np.sin(c), c * 0 - .10], 1); p = p + place(sheetleaf('petal', 1., .62, 3, 3, lambda a, b: .12 * a ** 2 - .10 * b ** 2), e * r * .35 - UP * r * .02, e, UP, r * .72, np.array(st.pick((1., .50, .10), (.55, .42, .2), (1, .62, .20)))[None] ** 1.0 * np.ones((m, 1)))
    return p
@asset('MarigoldPot', GR, 'กระถางดาวเรือง')
def marigold(st):
    g = np.random.default_rng(331); b = .014 * st.bev; R = .155 * st.pick(1, 1, 1.15); o = [lathe([(R * .62, 0), (R * .70, .012), (R * .90, .20), (R * .92, .205), (R * 1.04, .21), (R * 1.06, .222), (R * 1.06, .25), (R * 1.03, .262), (R * .93, .262), (R * .90, .24), (R * .88, .215)], L3(st, 36, 12, 9), 'brick', r=.004 * st.bev, cap=True).tint(st.pick((1.05, .9, .8), (1, 1, 1), (1.05, .8, .8)))]; o.append(ngon(np.stack([np.cos(np.arange(24) / 24 * 6.2832) * R * .9, np.sin(np.arange(24) / 24 * 6.2832) * R * .9, np.full(24, .222)], 1), 'soil')); n = st.pick(15, 8, 7); a = np.arange(n) * 2.39996; rr = .175 * np.sqrt((np.arange(n) + .3) / n); hs, ds = [], []; k_ = st.pick(1, 1, 1.7)
    for i in range(n): H = st.pick(.25, .24, .22) * g.uniform(.72, 1.15) - rr[i] * .35; f = np.array([math.cos(a[i]) * .03, math.sin(a[i]) * .03, .21]); e = np.array([math.cos(a[i]) * rr[i], math.sin(a[i]) * rr[i], .23 + H]); d = nz(np.array([math.cos(a[i]) * rr[i] * 3.2, math.sin(a[i]) * rr[i] * 3.2, 1]) + g.normal(0, .12, 3)); d = nz(d - UP * st.pick(0, g.uniform(.2, 1.8), 0)); o.append(cellube(hermite(f, UP * .15, e, d * .12, 5), .0045 * k_, st.n(5, 3), 'strap', 1, tone(st, g, 1)[0])); hs.append(e); ds.append(d)
    m = int(st.pick(120, 60, 46) * L3(st, 1, .45, .15)); b_ = g.uniform(0, 6.28, m); e = g.uniform(-.25, 1.2, m); d = np.stack([np.cos(b_) * np.cos(e), np.sin(b_) * np.cos(e), np.sin(e)], 1); p = np.array([0, 0, .25]) + d * g.uniform(.02, .07, (m, 1)) + UP * g.uniform(-.02, .12, (m, 1)); o.append(cards(st, 'tfern', p, d, nz(UP + g.normal(0, .4, (m, 3))), g.uniform(.11, .19, m) * st.pick(1, 1, 1.35), tone(st, g, m, t=.15 + .55 * np.clip(e, 0, 1)), g, .4, .1, 1.1, (1, 1, 1), res=L3(st, (3, 3), (2, 2), (2, 2))))
    q = pompom(st, 1.); c = np.array([st.pick((1, 1, 1), (1, 1, 1), (1, 1, 1)), st.pick((1, 1.05, .5), (.8, .8, .7), (1, .72, .5))])[(np.arange(n) % 4 == 3).astype(int)]
    for i in range(n): r = st.pick(.036, .031, .062) * g.uniform(.78, 1.12); o.append(q.sc(r).rot('z', g.uniform(0, 360)).T(M4(frame(ds[i]), hs[i])).tint(c[i] * g.uniform(.86, 1.02))); o.append(cellube(np.array([hs[i] - ds[i] * r * .65, hs[i] - ds[i] * r * .08]), np.array([.35, .62]) * r, st.n(8, 4), 'strap', 1, .8 * tone(st, g, 1)[0]))
    if st.k == 'H': o.append(fallen(st, g, 14, .02, .13, ['dead1', 'dead4'], .06, .225))
    return join(o)
@asset('CannaBed', GR, 'แปลงพุทธรักษา')
def canna(st):
    g = np.random.default_rng(337); o = []; x = np.linspace(-1, 1, L3(st, 21, 9, 5)); y = np.linspace(-1, 1, L3(st, 11, 5, 3)); X, Y = np.meshgrid(x, y, indexing='ij'); e = np.clip(1 - np.abs(X) ** 6, 0, 1) * np.clip(1 - np.abs(Y) ** 4, 0, 1); Z = -.04 + .13 * e ** .6 + .018 * vnoise(np.stack([X, Y, X * 0], -1).reshape(-1, 3), 5, 3, 2).reshape(X.shape) * e; s = grid(np.stack([X * .92, Y * .42, Z], -1), 'soil'); o.append(s if normals(s)[:, 2].sum() > 0 else s.flip()); N = int(st.pick(17, 12, 9) * L3(st, 1, .75, .5)); k_ = st.pick(1, 1, 1.5)
    for i in range(N):
        f = np.array([-.78 + 1.56 * (i + .5) / N + g.normal(0, .03), (-.18 if i % 2 else .16) + g.normal(0, .05), .05]); H = st.pick(.92, .8, .82) * g.uniform(.72, 1.15); l = g.normal(0, .07, 2) + st.pick(0, 1, 0) * g.normal(0, .16, 2); t = np.linspace(0, 1, 6)[:, None]; P = f + np.array([l[0], l[1], 1]) * t * H; o.append(cellube(P, np.linspace(.016, .007, 6) * k_, st.n(7, 3), 'strap', 1, tone(st, g, 1)[0])); n = L3(st, st.pick(7, 5, 5), 4, 2); a0 = g.uniform(0, 6.28); red = i % 5 == 2 and st.k == 'N'
        for j in range(n): u = .06 + .72 * j / n; b = P[0] + (P[-1] - P[0]) * u; a = a0 + j * 2.7 + g.normal(0, .2); L = st.pick(.50, .44, .46) * (1.05 - .45 * u) * g.uniform(.85, 1.1); p = arcpath(b, a, st.pick(1.32, .9, 1.2) - .2 * g.random(), st.pick(.95, 1.9, 1.1) * g.uniform(.6, 1.2), L, L3(st, 8, 5, 3), 1.6); c = tone(st, g, 1, t=[u * .8 + .1])[0]; c = c * (.75, .42, .45) if red else c; o.append(bigleaf(st, p, L * st.pick(.40, .36, .52), 'canna', L3(st, 5, 3, 3), c, .32, .03, i + j))
        if g.random() < st.pick(.75, .4, .85): e = nz(P[-1] - P[-2]); m = L3(st, 3, 2, 1); b = np.arange(m) * np.pi / m + g.uniform(0, 3); yl = i % 3 == 1; o.append(cards(st, 'cannaF', np.repeat(P[-1:] - e * .03, m, 0), nz(e + g.normal(0, .06, (m, 3))), np.stack([np.cos(b), np.sin(b), b * 0], 1), st.pick(.21, .18, .30) * g.uniform(.85, 1.1), np.array((1, 1, 1) if not yl else (1.05, 1.5, .8)) * .97, g, .05, .25, tap=(.6, 1, 1), dark=.95))
    return join(o)
@asset('Bougainvillea', GR, 'เฟื่องฟ้าพาดกำแพง')
def bougain(st):
    """grows behind a wall that stands at y = -0.1 .. 0.1 and spills over its top (2 m) towards the front"""
    seed = 347; g = np.random.default_rng(seed); sp = np.array([[.1, .42, 0], [.05, .44, .5], [-.04, .40, 1.0], [0, .36, 1.5]]) + 0.; x = np.linspace(-1.45, 1.45, st.pick(7, 7, 5)); n = len(x); C = np.concatenate([np.stack([x, g.uniform(-.05, .30, n), 2.42 + .22 * np.cos(x * 1.1) + g.normal(0, .08, n), np.full(n, .48), np.full(n, .44), np.full(n, .32)], 1), np.stack([x[::2] * 1.05, np.full(len(x[::2]), -.42), 1.95 + g.normal(0, .15, len(x[::2])), np.full(len(x[::2]), .40), np.full(len(x[::2]), .32), np.full(len(x[::2]), .42)], 1)]); C[:, 3:] *= st.pick(1, 1, 1.12)
    T, w = broad(st, seed, sp, C, 'barkfig', .055, 1.0, .0042, .026, .017, 60, .11, .14, .02, .3, -.6, .3, .12, .3, .6, rootrun(g, .06, 5, 2.4, .16, .36), .004, (.2, .6, .1), (.80, .70, .60), (6, .01, .03), hd=.7, enter=.2); o = [w]; tips = np.flatnonzero(T.r < .009); tips = tips[(T.P[tips, 1] < .15)]; W = []
    for j in g.choice(tips, min(len(tips), int(st.pick(26, 26, 9) * L3(st, 1, .5, .2))), replace=False): a = -np.pi / 2 + g.normal(0, .55); L = g.uniform(.5, 1.15); p = arcpath(T.P[j], a, g.uniform(.5, 1.1), g.uniform(1.8, 2.5), L, 9, 1.1); W.append(p); o.append(ptube(p, np.linspace(.0055, .002, 9) * st.pick(1, 1, 2), 4, 'barkfig', np.array((.75, .7, .5))))
    WP = np.concatenate(W) if W else np.zeros((0, 3)); WD = np.concatenate([nz(np.gradient(p, axis=0)) for p in W]) if W else WP
    if st.k != 'S':
        o.append(leafage(T, C, 'small', st.pick(620, 90, 0), .26, .02, st, seed, .1, .4, .5, vox=.2, tint=dict(hi=(1.0, 1.05, .72)))); o.append(leafage(T, C, 'bougain', st.pick(1050, 260, 0), st.pick(.185, .17, .2), .010, st, seed + 2, .15, .7, .5, vox=.2, tint=dict(lo=st.pick((.62, .50, .60), (.6, .6, .6), 0), hi=(1.05, 1, 1), yellow=0), arch=.3, tap=(.7, 1, 1)))
        if st.k == 'H': o += [leafage(T, C, 'deadtwig', 70, .3, .012, st, seed + 3, -.2, .3, .6, vox=.2), hangers(st, T, 34, .7, 'beard', .006, .03, 1.7, seed)]
    else: o.append(puff(st, C, 'bougain', .40, 2.0, g, seed, [(0, '#8a2f86'), (.3, '#d0418e'), (.6, '#ff6f9c'), (.85, '#ffa9a8'), (1, '#ffe0c8')])); o.append(puff(st, C - [0, -.05, .16, .03, .03, .05], 'small', .36, .7, g, seed + 5, core=False, low=-.9))
    if len(WP): k = int(len(WP) * st.pick(1.5, .8, 1.1) * L3(st, 1, .5, .3)); i = g.integers(1, len(WP), k); d = nz(WD[i] * .5 + g.normal(0, .8, (k, 3))); o.append(cards(st, 'bougain', WP[i], d, nz(np.array([0, -.8, .5]) + g.normal(0, .5, (k, 3))), st.pick(.15, .14, .26) * g.uniform(.7, 1.2, k), np.array(st.pick((1, 1, 1), (.9, .9, .9), hexc('#ff7fa0') ** 1.5)) * g.uniform(.75, 1.02, (k, 1)), g, .15, .25))
    if st.lod == 0: a = g.uniform(-1.3, 1.3, 60); o.append(cards(st, 'bougain', np.stack([a, g.uniform(-.8, .7, 60), np.full(60, .012)], 1), g.normal(0, 1, (60, 3)) * [1, 1, .02], UP + g.normal(0, .1, (60, 3)), .07, np.ones(3) * .8, g, 0, .1, res=(2, 2)))
    return join(o)
def surfcards(st, cell, P, N, size, g, tint, lift=.5, up=.3, droop=.15, arch=.14, **k):
    """cards that stand off a surface"""
    n = len(P); t = ortho(g.normal(0, 1, (n, 3)) + UP * up, N); d = nz(t * (1 - lift) + N * lift); return cards(st, cell, P - d * (np.broadcast_to(size, (n,)) * .35)[:, None], d, N + g.normal(0, .25, (n, 3)), size, tint, g, droop, arch, **k)
@asset('HedgeSegment', GR, 'รั้วต้นไม้ ช่วง 2 เมตร')
def hedge(st):
    g = np.random.default_rng(353); L, D, H = 2.0, .62, st.pick(1.05, 1.05, 1.0); n = int(st.pick(1150, 330, 330) * L3(st, 1, .36, .12)); s = st.pick(.20, .24, .34) * L3(st, 1, 1.6, 2.6); A = np.array([D, H * .92, H * .92]); fc = g.choice(3, n, p=A / A.sum()); u = g.uniform(-1, 1, n); v = g.random(n); P = np.zeros((n, 3)); N = np.zeros((n, 3)); P[:, 0] = u * L / 2; q = (v * 2 - 1); rr = .16
    P[:, 1] = np.where(fc == 0, q * D / 2, np.where(fc == 1, -D / 2, D / 2)); P[:, 2] = np.where(fc == 0, H, .10 + v * (H - .10)); N[:, 2] = np.where(fc == 0, 1, 0) + np.exp(-(H - P[:, 2]) / rr) * .7; N[:, 1] = np.where(fc == 1, -1, np.where(fc == 2, 1, 0)) + np.sign(P[:, 1]) * np.exp(-(D / 2 - np.abs(P[:, 1])) / rr) * .7; N = nz(N); b = vnoise(P * [1, 1, 1], 2.2, 5, 2); c_ = np.maximum(rr - (H - P[:, 2]), 0) * np.maximum(rr - (D / 2 - np.abs(P[:, 1])), 0) / rr; P = P + N * (b * st.pick(.030, .07, .02) - c_ * .8)[:, None]
    keep = np.ones(n, bool) if st.k != 'H' else (vnoise(P, 1.1, 9, 2) > -.12); P, N = P[keep], N[keep]; n = len(P); t = np.clip(.25 + .55 * (P[:, 2] / H) ** 1.5 + .2 * (N @ SUN) + .12 * vnoise(P, 1.6, 3, 2), 0, 1); o = [surfcards(st, ['small'][0], P, N, s * g.uniform(.75, 1.2, n), g, tone(st, g, n, t=t), .42 if st.k != 'H' else .7)]
    e_ = int(st.pick(56, 14, 20) * L3(st, 1, .4, .2)); sg = np.where(np.arange(e_) % 2, 1., -1.); Q = np.stack([sg * (L / 2 - .05), g.uniform(-D / 2 + .06, D / 2 - .06, e_), g.uniform(.12, H - .06, e_)], 1); o.append(surfcards(st, 'small', Q, np.stack([sg, sg * 0, sg * 0 + .1], 1), s * .8, g, tone(st, g, e_, t=np.full(e_, .3)), .15))
    core = box(L * .985, D - .20, H - .22, .06, 'mossbed').mv(0, 0, (H - .22) / 2 + .10) if st.k != 'H' else None; o.append(core.tint(st.pick((.16, .20, .16), 1, (.20, .42, .42))) if core else Part()); T = Tree(st, 353); k = st.pick(9, 11, 5)
    for i in range(k):
        x = -.9 + 1.8 * (i + .5) / k; p = np.array([x, g.normal(0, .05), -.05]); 
        for j in range(L3(st, st.pick(3, 5, 2), 1, 0)): e = p + np.array([g.normal(0, st.pick(.14, .24, .14)), g.normal(0, .16), st.pick(.55, .95, .5) * g.uniform(.7, 1.05)]); o.append(ptube(hermite(p, UP * .4, e, nz(e - p) * .4, 6), np.linspace(.013, .005, 6) * st.pick(1, .85, 2) * g.uniform(.6, 1.1), st.n(5, 3), 'barkfig', np.full(3, .7)))
    if st.k == 'H': o.append(cards(st, 'deadtwig', np.stack([g.uniform(-.9, .9, 70), g.normal(0, .12, 70), g.uniform(.3, .8, 70)], 1), nz(g.normal(0, 1, (70, 3)) + UP * .8), g.normal(0, 1, (70, 3)), .38, g.uniform(.7, 1, (70, 1)) * np.ones(3), g))
    return join(o)
@asset('IvyWall', GR, 'ไม้เลื้อยเกาะกำแพง 2x2 เมตร')
def ivy(st):
    """sheet for walls: the wall is the plane y = 0, the plant is in front of it"""
    seed = 359; g = np.random.default_rng(seed); T = Tree(st, seed); r0 = []
    for x in (-.62, .05, .7): r0.append(T.path(np.stack([x + g.normal(0, .02, 4), np.full(4, -.022), np.linspace(-.04, .22, 4)], 1)))
    n = int(st.pick(520, 520, 150) * L3(st, 1, .5, .25)); A = np.stack([g.uniform(-.97, .97, n), np.full(n, -.02), g.uniform(.05, 1.97, n)], 1); m = vnoise(A * [1, 0, 1], 1.4, 4, 2); A = A[m > st.pick(-.30, -.12, -.35)]; T.colonise(A, .055 * L3(st, 1, 1.6, 2.6), .06 * L3(st, 1, 1.6, 2.6), .22, .22); T.P[:, 1] = -.020 - .012 * (vnoise(T.P, 4., 2, 2) + 1) * .5; T.radii(.0026 * st.pick(1, 1.1, 2.4), .015 * st.pick(1, 1.3, 1.7), 2.3); T.r = np.minimum(T.r, .020 * st.pick(1, 1.2, 1.7)); T.relax(2); k = []
    k = T.tubes('barkfig', L3(st, 0, .0045, .008), nseg=lambda r: st.pick(5, 5, 6) if st.lod == 0 else 3, sub=False).tint(st.pick((.72, .60, .48), (.8, .75, .7), (.8, .62, .72))); o = [k]; i = np.flatnonzero(T.r < T.r.max() * .75); n = int(st.pick(430, 190, 130) * L3(st, 1, .42, .16)); j = g.choice(i, n); P = T.P[j] + np.stack([g.normal(0, .03, n), g.uniform(-.05, -.015, n), g.normal(0, .03, n)], 1); s = st.pick(.31, .30, .42) * g.uniform(.65, 1.15, n) * L3(st, 1, 1.45, 2.2); P[:, 2] -= s * .45; P[:, 0] = np.clip(P[:, 0], -.97, .97); a = g.normal(0, .5, n); d = nz(np.stack([np.sin(a), g.uniform(-.30, -.02, n), np.cos(a)], 1)); t = np.clip(.45 + .4 * vnoise(P, 1.5, 7, 2) + .1 * P[:, 2], 0, 1); nr = np.array([0, -1., .25]) + g.normal(0, .28, (n, 3))
    if st.k == 'H':                                                             # wild climber: loose sprays of dark leaves, brown patches, holes where the wall shows
        cs = [c for c in sorted(CELL) if c[:4] == ('cliS' if st.lod < 2 else 'cliB') and c[4:].isdigit()]; ok = vnoise(P * [1, 0, 1], 1.9, 21, 2) > -.22; t_ = np.clip(.5 + .9 * vnoise(P * [1, 0, 1], 1.1, 8, 2), 0, 1)[:, None]; c_ = (np.array([.40, .42, .32]) * (1 - t_) + np.array([.78, .60, .44]) * t_) * g.uniform(.75, 1.15, (n, 1)); w = g.integers(0, len(cs), n); d = d * [1, 1, -1] * np.where(g.random(n) < .55, 1, -1)[:, None]; P[:, 2] += np.where(d[:, 2] < 0, s * .8, 0)
        for q in range(len(cs)): z = ok & (w == q); o.append(cards(st, cs[q], P[z], d[z], nr[z], s[z] * 1.15, c_[z], g, .10, .14, 1., (1, 1, 1), dark=.80))
    else: o.append(cards(st, 'ivy', P, d, nr, s, tone(st, g, n, t=t), g, .06, -.10, 1., (.9, 1, .9), dark=.85))
    m = int(st.pick(170, 60, 40) * L3(st, 1, .3, 0))
    if m: j = g.choice(i, m); a = g.normal(np.pi, .5, m); d = nz(np.stack([np.sin(a), np.full(m, -.45), np.cos(a)], 1)); o.append(place(sheetleaf('heart', 1., .85, 3, 4, lambda a, b: .10 * np.abs(a) - .12 * b ** 2), T.P[j] + np.stack([g.normal(0, .02, m), g.uniform(-.10, -.05, m), g.normal(0, .02, m)], 1), d, np.array([0, -1., .5]) + g.normal(0, .3, (m, 3)), st.pick(.085, .07, .15) * g.uniform(.6, 1.2, m), tone(st, g, m, t=np.clip(.6 + g.normal(0, .2, m), 0, 1)) * st.pick(1, np.array([.62, .52, .40]), 1)))
    p = join(o); p.v[:, 1] = np.minimum(p.v[:, 1], -.002 - .002 * g.random(len(p.v))); return p
@asset('RicePatch', GR, 'ข้าวในนา 1x1 เมตร')
def rice(st):
    g = np.random.default_rng(367); m = st.pick(5, 5, 3); X, Y = np.meshgrid(np.arange(m), np.arange(m)); c = (np.stack([X, Y], -1).reshape(-1, 2) + .5) / m - .5 + g.normal(0, .012, (m * m, 2)); q = int(st.pick(30, 24, 15) * L3(st, 1, .34, .12)); n = len(c) * q; f = np.repeat(c, q, 0); a = g.uniform(0, 6.28, n); r = g.uniform(0, .035, n); p = np.c_[f + np.stack([np.cos(a) * r, np.sin(a) * r], 1), np.full(n, -.02)]; H = st.pick(.80, .72, .74); o = [grassblades(st, g, p, H * g.uniform(.55, 1.05, n), st.pick(.0115, .010, .046) * L3(st, 1, 2., 4.), .16, st.pick(.30, .55, .34), L3(st, 4, 3, 3), .10, None, a + g.normal(0, .4, n))]; k = int(len(c) * st.pick(5, 3, 3) * L3(st, 1, .6, .3)); i = g.integers(0, len(c), k); a = g.uniform(0, 6.28, k); L = H * g.uniform(.86, 1.05, k); 
    for j in range(k):
        b = arcpath(np.r_[c[i[j]] + [math.cos(a[j]) * .02, math.sin(a[j]) * .02], 0.], a[j], 1.45, st.pick(1.35, 2.2, 1.5) * g.uniform(.8, 1.2), L[j] * 1.12, 9, 2.6); o.append(ribbons('strap', b[None, ::2], np.array([[-math.sin(a[j]), math.cos(a[j]), 0]]), .0055 * st.pick(1, 1, 2.2), tone(st, g, 1)) if st.lod < 2 else Part()); o.append(ear(st, g, b))
    return join(o)
def ear(st, g, b, w=.052):
    """rice panicle hanging along the end of a stalk"""
    n = L3(st, 6, 4, 3); x = np.linspace(.60, 1.0, n) * (len(b) - 1); P = np.stack([np.interp(x, np.arange(len(b)), b[:, j]) for j in range(3)], 1); a = g.uniform(0, 3.14); k = L3(st, 2, 1, 1); w = w * st.pick(1, .9, 1.7) * L3(st, 1, 1.2, 1.7) * np.interp(np.linspace(0, 1, n), [0, .4, 1], [.85, 1.05, .9]); s = np.array([[math.cos(a + q * np.pi / 2), math.sin(a + q * np.pi / 2), .2] for q in range(k)]); return ribbons('ear', np.repeat(P[None], k, 0), s, np.repeat(w[None], k, 0), np.ones((k, 3)) * g.uniform(.82, 1.05))
@asset('RiceSheaf', GR, 'ฟ่อนข้าว')
def sheaf(st):
    g = np.random.default_rng(373); n = int(st.pick(230, 180, 74) * L3(st, 1, .36, .12)); a, q = g.uniform(0, 6.28, n), np.sqrt(g.random(n)); H = st.pick(.92, .84, .80) * g.uniform(.86, 1.06, n); t = np.linspace(0, 1, L3(st, 8, 5, 4)); k_ = st.pick(1, 1, 1.2); sq = st.pick(0, .5, 0); R = np.interp(t, [0, .46, .52, .75, 1], [.20, .070, .068, .15, .25]) * k_; tw = np.interp(t, [0, .5, 1], [-.35, 0, .55]); P = np.stack([np.cos(a[:, None] + tw) * R * q[:, None], np.sin(a[:, None] + tw) * R * q[:, None], t[None] * H[:, None]], -1); P[..., 2] -= .14 * (t ** 5)[None] * q[:, None] + .0; P[..., 0] += sq * .25 * t ** 2; c = np.array(st.pick((1., .93, .74), (.85, .78, .66), (1, .96, .8)))[None] * g.uniform(.7, 1.08, (n, 1)); o = [ribbons('strapdry', P, nz(np.stack([-np.sin(a), np.cos(a), a * 0], 1) + g.normal(0, .5, (n, 3))), st.pick(.0085, .008, .030) * L3(st, 1, 2., 3.6) * np.interp(t, [0, .8, 1], [1, .8, .3])[None], c)]
    for i in range(int(st.pick(46, 24, 20) * L3(st, 1, .5, .3))): e = P[i, -1]; d = nz(e * [1, 1, 0] + g.normal(0, .05, 3) * [1, 1, 0]); b = np.stack([e + d * x * .13 - UP * x * x * .16 for x in np.linspace(-1.6, 1, 9)]) ; b[:, 2] = e[2] + np.interp(np.linspace(-1.6, 1, 9), [-1.6, 0, 1], [-.03, .02, -.13]); o.append(ear(st, g, b))
    for z in (0, .018, .036): b = 2 * np.pi * np.arange(st.n(26, 8) + 1) / st.n(26, 8); o.append(cellube(np.stack([np.cos(b) * .078 * k_, np.sin(b) * .078 * k_, .43 * np.mean(H) / .92 + z + .01 * np.sin(b * 2 + z * 60)], 1), .009 * k_, st.n(6, 3), 'strapdry', 1, (.75, .66, .5)))
    o.append(cellube(np.array([[.03, -.08, .46], [.06, -.11, .47], [.09, -.12, .42], [.10, -.12, .34]]) * [k_, k_, 1], np.array([.012, .010, .008, .004]), 5, 'strapdry', 1, (.8, .7, .5))); return join(o)
@asset('TeaBush', GR, 'พุ่มชา')
def tea(st):
    g = np.random.default_rng(379); C = np.array([[0, 0, .40, .52, .48, .30]]) if st.k != 'S' else np.array([[0, 0, .42, .56, .52, .34]]); n = int(st.pick(760, 170, 210) * L3(st, 1, .36, .13)); i = np.arange(n) + .5; z = 1 - 1.45 * i / n; a = i * np.pi * (1 + 5 ** .5); s = np.sqrt(np.maximum(1 - z * z, 0)); d = np.stack([s * np.cos(a), s * np.sin(a), np.sign(z) * np.abs(z) ** 1.25], 1); d[:, 2] = np.where(d[:, 2] > 0, np.minimum(d[:, 2], .74 + .10 * d[:, 2]), d[:, 2]); b = 1 + .30 * vnoise(d * 1.9, 1., 3, 3) + .10 * vnoise(d * 5., 1., 4, 1); P = C[0, :3] + d * C[0, 3:] * b[:, None]; N = nz(d / C[0, 3:] + g.normal(0, .25, d.shape)); kp = (vnoise(d * 2.4, 1., 8, 2) > -.38) | (d[:, 2] > .35); P, N, d, a = P[kp], N[kp], d[kp], a[kp]; n = len(P); t = np.clip(.30 + .45 * d[:, 2] + .25 * (N @ SUN), 0, 1); o = [surfcards(st, 'small', P, N, st.pick(.155, .17, .27) * L3(st, 1, 1.6, 2.6) * g.uniform(.75, 1.2, n), g, tone(st, g, n, .55, t=t), .5)]
    if st.k != 'H': v, f = ico(L3(st, 3, 2, 1)); o.append(boxuv(Part(C[0, :3] + v * C[0, 3:] * [.72, .72, .58], f, m=mid('mossbed'))).tint(st.pick((.17, .22, .15), 1, (.22, .50, .46))))
    m = int(st.pick(170, 20, 46) * L3(st, 1, .4, 0))                          # pale young shoots on the plucking table
    if m: i = g.choice(np.flatnonzero(d[:, 2] > .40), m); q = P[i] + N[i] * .02; k = 3; o.append(place(sheetleaf('gen1', 1., .40, 3, 3, lambda a, b: .10 * np.abs(a) - .06 * b), np.repeat(q, k, 0), nz(np.repeat(N[i], k, 0) + g.normal(0, .42, (m * k, 3))), UP + g.normal(0, .8, (m * k, 3)), st.pick(.050, .045, .10) * g.uniform(.6, 1.15, m * k), np.array(st.pick((1., 1., .55), (.7, .65, .5), hexc('#f2f08a') ** 1.4))))
    for j in range(L3(st, st.pick(9, 13, 5), 5, 0)): a = j * 2.4; e = np.array([math.cos(a) * .30, math.sin(a) * .27, .34 + .2 * g.random()]) * (1, 1, st.pick(.9, 1.35, .9)); o.append(ptube(hermite(np.array([math.cos(a) * .04, math.sin(a) * .04, -.04]), UP * .15, e, nz(e) * .3, 6), np.linspace(.015, .006, 6) * st.pick(1, 1, 2), st.n(6, 3), 'barkfig', np.full(3, .75)))
    return join(o)
def ridge(st, L, w, h, m='soil', seed=0, amp=.018):
    """planting bed along x, ends open for joining: the relief repeats every L"""
    nx, ny = L3(st, 41, 13, 5), L3(st, 13, 7, 5); x = np.linspace(-L / 2, L / 2, nx); v = np.linspace(-1, 1, ny); X, V = np.meshgrid(x, v, indexing='ij'); th = X / L * 2 * np.pi; q = np.stack([np.cos(th) * L * .6, np.sin(th) * L * .6, V * 1.6], -1).reshape(-1, 3); r = vnoise(q, 3.2, seed, 3).reshape(X.shape); pf = np.clip(1 - np.abs(V) ** 2.6, 0, 1) ** .8; Z = -.03 + h * pf + r * amp * (.4 + pf); Y = V * w / 2 + .012 * r * (np.abs(V) < .99); P = np.stack([X, Y, Z], -1); p = grid(P, m); o = [p if normals(p)[:, 2].sum() > 0 else p.flip()]
    for k in (0, -1): e = grid(np.stack([P[k], P[k] * [1, 1, 0] + [0, 0, -.04]]), m); o.append(e if (normals(e)[ny // 2, 0] > 0) == (k == -1) else e.flip())
    return join(o)
@asset('CabbageRow', GR, 'แถวกะหล่ำปลี 2 เมตร')
def cabbage(st):
    g = np.random.default_rng(383); o = [ridge(st, 2., .62, .13, seed=3)]; n = st.pick(5, 5, 4); k_ = st.pick(1, .85, 1.18)
    for i in range(n):
        c = np.array([-1 + (i + .5) * 2. / n, g.normal(0, .02), .105]); s = k_ * g.uniform(.88, 1.1); 
        if st.k == 'H' and i == 1: s *= .7
        for ring_, (m, e, L, cv) in enumerate(((7, .22, .21, -.55), (7, .62, .175, .45), (6, 1.02, .135, 1.2), (4, 1.30, .10, 1.9))):
            m = m if st.lod == 0 else max(3, m - 3); a0 = g.uniform(0, 6.28); nn = L3(st, (7, 6), (5, 4), (3, 3))
            for j in range(m):
                if st.lod == 2 and ring_ == 3: continue
                if st.k == 'H' and (g.random() < .30 or (i == 3 and ring_ > 0)): continue
                a = a0 + 2 * np.pi * (j + g.uniform(-.15, .15)) / m; q = sheetleaf('cabbage', L, L * 1.12, *nn, lambda A, B: L * (.24 * A ** 2 * (.3 + B) + .035 * np.sin(A * 9 + j) * B ** 2 * (1.3 - ring_ * .3))); q = bendy(q, -cv if ring_ else .35 + st.pick(0, .5, 0)); q = q.rot('x', math.degrees(e * st.pick(1, .8, 1))).rot('z', math.degrees(a) - 90).sc(s).mv(*(c + np.array([math.cos(a), math.sin(a), 0]) * .012 * s)); t = st.pick((.86 + .12 * ring_ / 3, .92, .82), (.60, .57, .48), cramp(.45 + .15 * ring_, [(0, '#2f9a94'), (.5, '#7fd6b0'), (1, '#e8f6b8')]) ** 1.2); o.append(q.tint(np.clip(np.asarray(t) * g.uniform(.88, 1.04), 0, 1.05)))
        if st.k == 'H' and i in (0, 4):                                        # gone to seed: a bare stalk with a few side shoots
            h = .42 + .16 * (i > 0); q = hermite(c + [0, 0, .02], UP * .3, c + [.10 - .05 * i, .06, h], UP * .1 + [.12, 0, 0], 7); o.append(cellube(q, np.linspace(.013, .004, 7), st.n(6, 3), 'strapdry', 1, (.8, .7, .5)))
            for j in range(L3(st, 7, 4, 0)): u = 2 + j % 5; a = j * 2.4; e_ = q[u] + np.array([math.cos(a) * .09, math.sin(a) * .09, .07]); o.append(cellube(np.array([q[u], (q[u] + e_) / 2 + [0, 0, -.012], e_]), np.array([.005, .004, .003]), 3, 'strapdry', 1, (.75, .65, .45)))
        if st.k == 'H' and i == 3: continue
        v, f = ico(L3(st, 2, 1, 1)); o.append(boxuv(Part(c + [0, 0, .062 * s] + v * np.array([.064, .064, .056]) * s, f, m=mid('plastic'))).tint(st.pick((.52, .66, .34), (.30, .28, .18), (.62, .92, .66))))
    return join(o)
@asset('LettuceRow', GR, 'แถวผักกาดหอม 2 เมตร')
def lettuce(st):
    g = np.random.default_rng(389); o = [ridge(st, 2., .55, .11, seed=5)]; n = st.pick(8, 8, 6); pal = st.pick([(1, 1, 1), (1, 1, 1), (.75, .38, .42)], [(.9, .9, .8)], [(1, 1, .8), (.75, 1, .8), (1, .55, .62)])
    for i in range(n):
        c = np.array([-1 + (i + .5) * 2. / n, g.normal(0, .015), .088]); s = g.uniform(.85, 1.1) * st.pick(1, .85, 1.35); cl = np.array(pal[i % len(pal)]); K = L3(st, 21, 9, 5); K = int(K * st.pick(1, .7, .6)) + 1
        for j in range(K): u = j / K; a = j * 2.39996 + g.normal(0, .12); e = .28 + 1.05 * u ** .9; L = .150 * (1 - .42 * u); q = sheetleaf('lettuce', L, L * 1.02, *L3(st, (7, 6), (5, 4), (3, 3)), lambda A, B: L * (.34 * A ** 2 * (.25 + B) + .075 * np.sin(A * 11 + j) * B ** 2.4 + .05 * np.cos(B * 12 + A * 5) * B ** 2)); q = bendy(q, .55 - .9 * u + st.pick(0, .6, 0)).rot('x', math.degrees(e)).rot('z', math.degrees(a) - 90).sc(s).mv(*(c + np.array([math.cos(a), math.sin(a), 0]) * .008)); o.append(q.tint(np.clip(cl * (.74 + .28 * (1 - u)) * g.uniform(.92, 1.04), 0, 1.05)))
    return join(o)
@asset('StrawberryRow', GR, 'แถวสตรอว์เบอร์รี สะเมิง 2 เมตร')
def strawberry(st):
    g = np.random.default_rng(397); o = [ridge(st, 2., .62, .17, 'plastic', 7, .006).tint(st.pick((.16, .17, .19), (.10, .10, .10), (.42, .34, .62))), ridge(st, 2., .84, .06, 'soil', 9)]; n = st.pick(6, 6, 4); berry = ptube(np.array([[0, 0, z] for z in (0, .10, .32, .68, .94, 1.)])[::L3(st, 1, 2, 2)], np.array([.02, .42, .56, .44, .18, .01])[::L3(st, 1, 2, 2)] * [1] * 1 if False else np.array([.02, .42, .56, .44, .18, .01])[::L3(st, 1, 2, 2)], L3(st, 10, 5, 4), 'plastic')
    for i in range(n):
        c = np.array([-1 + (i + .5) * 2. / n, g.normal(0, .02) + (.06 if i % 2 else -.06), .135]); K = L3(st, st.pick(15, 8, 8), st.pick(8, 5, 5), 3)
        for j in range(K): a = j * 2.39996 + g.normal(0, .2); e = g.uniform(.55, 1.35) - st.pick(0, .5, 0); L = g.uniform(.07, .125); p = arcpath(c, a, e, .5, L, 5); s = st.pick(.092, .08, .17) * g.uniform(.8, 1.15); d = nz(np.array([math.cos(a), math.sin(a), .10 - st.pick(0, .5, 0)])); o.append(cellube(p, .0022 * st.pick(1, 1, 2), 3, 'strap', 1, tone(st, g, 1)[0]) if st.lod < 2 else Part()); o.append(place(sheetleaf('straw', 1., 1., *L3(st, (5, 5), (3, 2), (3, 2)), lambda A, B: .10 * np.abs(A) + .06 * np.sin(B * 5) - .12 * B ** 2).mv(0, -.36, 0), p[-1:], d[None], UP[None] + g.normal(0, .25, (1, 3)), [s], tone(st, g, 1)))
        for j in range(L3(st, st.pick(6, 2, 4), st.pick(3, 1, 2), 1)): a = g.uniform(0, 6.28); R = g.uniform(.12, .21); e = np.array([c[0] + math.cos(a) * R, c[1] + math.sin(a) * R * .9, 0]); e[2] = .17 * np.clip(1 - abs(e[1] / .31) ** 2.6, 0, 1) ** .8 - .03 + .022; s = st.pick(.034, .028, .062) * g.uniform(.8, 1.15); d = nz(np.array([math.cos(a), math.sin(a), -.35])); o.append(cellube(hermite(c, UP * .12, e, d * .1, 6), .0016 * st.pick(1, 1, 2), 3, 'strap', 1, (.8, .9, .55)) if st.lod < 2 else Part()); r = g.random(); cl = np.array(st.pick((.72, .03, .02) if r < .75 else (.85, .70, .45), (.20, .06, .05), (1, .20, .20) if r < .8 else (1, .72, .5))); o.append(berry.sc(s).T(M4(frame(d), e)).tint(cl)); o.append(place(sheetleaf('gen1', 1., .4, 2, 2), np.repeat(e[None], 6, 0) - d * s * .02, nz(ortho(np.stack([np.cos(np.arange(6)), np.sin(np.arange(6)), np.arange(6) * 0], 1) + 1e-3, d[None]) + d * .25), -d + g.normal(0, .1, (6, 3)), s * .55, tone(st, g, 6)) if st.lod == 0 else Part())
        for j in range(L3(st, st.pick(3, 0, 2), 1, 0)): a = g.uniform(0, 6.28); e = c + np.array([math.cos(a) * .07, math.sin(a) * .07, g.uniform(.10, .15)]); o += [cellube(np.array([c, (c + e) / 2 + [0, 0, .02], e]), .0016 * st.pick(1, 1, 2), 3, 'strap', 1, (.8, .9, .6)), head(st, 'frangiF', st.pick(.014, .012, .030), -.3, 3).T(M4(frame(nz(np.array([math.cos(a) * .5, math.sin(a) * .5, 1.]))), e))]
    return join(o)
# ------------------------------------------------------------------ on the water
def lotusflower(st, g, s=1., open_=1.):
    """petals in whorls round the seed head; centre at the origin, opens to +z"""
    o = []; W = [(st.pick(8, 7, 6), 1.34, .30, .115), (st.pick(8, 7, 6), .98, .55, .125), (st.pick(7, 5, 5), .60, .85, .115), (st.pick(5, 3, 0), .28, 1.05, .095)]
    for k, (n, tilt, cup, L) in enumerate(W[::-1]):
        for i in range(n if st.lod == 0 else max(3, n - 3) if n else 0):
            a = 2 * np.pi * (i + .5 * (k % 2) + g.uniform(-.12, .12)) / n
            if st.k == 'H' and g.random() < .42: continue
            q = sheetleaf('petal', L, L * st.pick(.56, .5, .72), *L3(st, (5, 7), (3, 4), (3, 3)), lambda A, B: L * (.34 * A ** 2 * np.sin(np.pi * np.clip(B * .9 + .1, 0, 1)))); q.v[:, 0] *= np.interp(q.v[:, 1] / L, [0, .55, .80, 1.], [.9, 1., .80, .22]); q.v[:, 1] *= 1.14; q = bendy(q, -cup * 1.15); e = 90 - math.degrees(tilt * open_) - g.uniform(-4, 4) - st.pick(0, 45 + 60 * g.random(), 0); q = q + q.flip().map(lambda v: v - [0, 0, .0012]); o.append(q.rot('x', e).rot('z', math.degrees(a) - 90).mv(math.cos(a) * .012, math.sin(a) * .012, .0).tint(np.array(st.pick((1, 1, 1), (.75, .68, .62), (1, .92, .92))) * g.uniform(.88, 1.02)))
    c = lathe([(.008, -.01), (.020, .010), (.026, .032), (.024, .036), (.002, .036)], st.n(14, 6), 'plastic', cap=False).tint(st.pick((.80, .72, .20), (.28, .24, .12), (1, .80, .30))); n = L3(st, st.pick(46, 26, 20), 14, 0); a = np.arange(n) * 2.39996; r = .024 + .012 * g.random(n); h = .035 + .012 * g.random(n); P = np.stack([np.stack([np.cos(a) * .018, np.sin(a) * .018, a * 0 + .004], 1), np.stack([np.cos(a) * r, np.sin(a) * r, h * .7], 1), np.stack([np.cos(a) * r * 1.25, np.sin(a) * r * 1.25, h], 1)], 1); o += [c, ribbons('strapdry', P, np.stack([-np.sin(a), np.cos(a), a * 0], 1), np.array([[.0012, .0016, .0030]]) * st.pick(1, 1, 2), np.array(st.pick((1.1, .85, .30), (.8, .6, .3), (1, .85, .4)))) if n else Part()]
    if st.lod == 0: k = 9; b = np.r_[0, 2 * np.pi * np.arange(k - 1) / (k - 1)]; rr = np.r_[0, np.full(k - 1, .015)]; v, f = ico(0); o.append(arr(Part(v * .0032, f, m=mid('plastic')), None, np.stack([np.cos(b) * rr, np.sin(b) * rr, np.full(k, .037)], 1)).tint(st.pick((.42, .50, .15), (.12, .1, .08), (.4, .7, .4))))
    return join(o).sc(s)
@asset('LotusFlower', GR, 'ดอกบัวหลวง')
def lotus(st):
    g = np.random.default_rng(401); H = .62; t = np.linspace(0, 1, 9)[:, None]; P = np.array([0, 0, -.05]) + np.array([[.05, .03, H]]) * t + np.array([[.03, 0, 0]]) * np.sin(t * 3); o = [ptube(P, np.linspace(.0085, .006, 9) * st.pick(1, 1, 1.8), st.n(8, 4), 'plastic', np.array(st.pick((.28, .42, .16), (.20, .18, .10), (.36, .72, .50))))]; o.append(lotusflower(st, g, 1.18, 1.).T(M4(rotm('x', 12 + st.pick(0, 46, 0)) @ rotm('y', 6), P[-1] + [0, 0, .008]))); B = np.array([0, 0, -.05]) + np.array([[-.16, .06, .45]]) * t + np.array([[-.05, 0, 0]]) * np.sin(t * 3); o.append(ptube(B, np.linspace(.0075, .005, 9) * st.pick(1, 1, 1.8), st.n(8, 4), 'plastic', np.array(st.pick((.28, .42, .16), (.20, .18, .10), (.36, .72, .50))))); d = nz(B[-1] - B[-2]); bd = join([bendy(sheetleaf('petal', .105, .062, *L3(st, (5, 6), (3, 3), (3, 3)), lambda A, B_: .036 * A ** 2 * np.sin(np.pi * np.clip(B_, 0, 1)) - .020 * np.sin(np.pi * B_) - .0), 0).rot('x', 90).rot('z', 60 * i).mv(0, 0, 0) for i in range(6)]); o.append(bud(st).T(M4(frame(d), B[-1]))); return join(o)
def bud(st):
    """closed lotus bud: wrapped petals"""
    n, k = L3(st, 21, 12, 8), L3(st, 9, 5, 4); a = np.linspace(0, 2 * np.pi, n); z = np.linspace(0, 1, k); R = .030 * np.sin(np.pi * np.clip(z * .93 + .05, 0, 1)) ** .8; sh, x0, y0, w, h = CELL['petal']; y0 = 1 - y0 - h; A, Z = np.meshgrid(a, z, indexing='ij'); f = 1 + .07 * np.abs(np.sin(A * 2.5 + Z * 1.4)); P = np.stack([np.cos(A) * R * f, np.sin(A) * R * f, Z * .105], -1); u = np.abs((A / (2 * np.pi) * 5 + Z * .4) % 1 - .5) * 1.1; U = np.stack([x0 + w * (.5 + u * .55), y0 + h * (.15 + .72 * Z)], -1); p = grid(P, sh, U); p = p if normals(p)[n // 2 * k + k // 2] @ P[n // 2, k // 2] > 0 else p.flip(); return p.tint(st.pick((1, .82, .88), (.7, .6, .55), (1, .8, .86))).sc(st.pick(1, .9, 1.4))
@asset('LotusPads', GR, 'ใบบัวลอยน้ำ')
def pads(st):
    """floating patch, water level z = 0"""
    g = np.random.default_rng(409); o = []; pts = []; N = st.pick(15, 11, 9); tries = 0
    while len(pts) < N and tries < 900:
        tries += 1; r = g.uniform(.14, .27) * st.pick(1, 1, 1.25) * (1 - len(pts) * .02); a = g.uniform(0, 6.28); q = 1.02 * math.sqrt(g.random()); c = np.array([math.cos(a) * q, math.sin(a) * q]); 
        if all(np.linalg.norm(c - p[:2]) > (r + p[2]) * .93 for p in pts): pts.append(np.array([*c, r]))
    for i, (x, y, r) in enumerate(pts): k = L3(st, 9, 5, 3); q = sheetleaf('pad', 2 * r, 2 * r, k, k, lambda A, B, i=i: r * (.045 * np.clip(np.hypot(A, B * 2 - 1), 0, 1) ** 5 * (1 + st.pick(.6, 2.6, .5) * np.sin(np.arctan2(A, B * 2 - 1) * 3 + i)) + .012 * np.sin(A * 4 + i))); q = q.mv(0, -r, 0); q = q + (q.flip().mv(0, 0, -.004) if st.lod == 0 else Part()); o.append(q.rot('z', g.uniform(0, 360)).mv(x, y, .010 + .004 * (i % 3)).tint(tone(st, g, 1, t=[g.uniform(.25, .95)])[0]))
    for i in range(st.pick(5, 4, 3)):                                        # leaves standing above the water
        a = 1.3 * i + .4; b = np.array([math.cos(a) * .55, math.sin(a) * .55, -.12]); H = g.uniform(.25, .55); e = b + np.array([g.normal(0, .06), g.normal(0, .06), H + .12]); P = hermite(b, UP * .3, e, UP * .3, 7); r = g.uniform(.15, .24) * st.pick(1, .9, 1.2); o.append(ptube(P, .0065 * st.pick(1, 1, 1.8), st.n(6, 3), 'plastic', np.array(st.pick((.28, .42, .16), (.20, .18, .10), (.36, .72, .50))))); k = L3(st, 9, 5, 3); f = st.pick(.36, -.9, .34); q = sheetleaf('pad', 2 * r, 2 * r, k, k, lambda A, B, i=i: r * (f * np.clip(np.hypot(A, B * 2 - 1), 0, 1.2) ** 2 + .05 * np.sin(np.arctan2(A, B * 2 - 1) * 4 + i) * np.hypot(A, B * 2 - 1))).mv(0, -r, 0); q = q + q.flip().mv(0, 0, -.003); o.append(q.rot('z', g.uniform(0, 360)).rot('x', g.uniform(-24, 24)).rot('y', g.uniform(-18, 18)).mv(*e).tint(tone(st, g, 1, t=[.8])[0]))
    for x, y, h, op in st.pick([(.12, -.25, .34, 1.), (-.52, .32, .28, .72)], [(.12, -.25, .22, 1.1)], [(.1, -.3, .34, 1.), (-.5, .35, .28, .75)]): P = hermite(np.array([x, y, -.12]), UP * .2, np.array([x + .03, y, h]), UP * .2, 6); o += [ptube(P, .0065 * st.pick(1, 1, 1.8), st.n(6, 3), 'plastic', np.array(st.pick((.28, .42, .16), (.20, .18, .10), (.36, .72, .50)))), lotusflower(st, g, st.pick(1.05, .95, 1.45), op).rot('x', st.pick(8, 70, 8)).mv(*P[-1])]
    return join(o)
@asset('WaterHyacinth', GR, 'ผักตบชวา')
def hyacinth(st):
    """floating patch, water level z = 0"""
    g = np.random.default_rng(419); o = []; N = st.pick(17, 13, 9); a = np.arange(N) * 2.39996; r = .52 * np.sqrt((np.arange(N) + .4) / N) * st.pick(1, 1, 1.05)
    for i in range(N):
        c = np.array([math.cos(a[i]) * r[i], math.sin(a[i]) * r[i], 0]); K = L3(st, st.pick(7, 6, 6), 4, 3); b0 = g.uniform(0, 6.28)
        for j in range(K):
            b = b0 + 2 * np.pi * j / K * 1.0 + g.normal(0, .2); e = g.uniform(.55, 1.35); L = g.uniform(.10, .20) * st.pick(1, .95, 1); p = arcpath(c - [0, 0, .02], b, e, .25, L, 7)[[0, 2, 3, 4, 6]]; rr = np.array([.010, .021, .018, .011, .005]) * st.pick(1, .8, 1.6); t = tone(st, g, 1, t=[.35 + .5 * e / 1.35])[0]; o.append(cellube(p if st.lod < 2 else p[::2], rr if st.lod < 2 else rr[::2], st.n(6, 3), 'strap', 1, t * (1, 1.02, .85))); d = nz(nz(p[-1] - p[-2]) + UP * .15); s = st.pick(.115, .10, .165) * g.uniform(.8, 1.2); o.append(place(sheetleaf('round', 1., 1.12, *L3(st, (5, 5), (3, 2), (3, 2)), lambda A, B: .16 * A ** 2 - .10 * B ** 2 + .04), p[-1:] - d * s * .04, d[None], (UP * .6 + np.array([-math.cos(b), -math.sin(b), 0]) * .5)[None], [s], t))
        if i % 3 == 0 and st.k != 'H' or i == 4: m = L3(st, 3, 2, 1); b = np.arange(m) * np.pi / m; h = g.uniform(.14, .22); o.append(cellube(np.array([c, c + [0, 0, h]]), .005 * st.pick(1, 1, 1.8), 5, 'strap', 1, (.8, .95, .6))); o.append(cards(st, 'hyacinth', np.repeat((c + [0, 0, h - .03])[None], m, 0), UP + g.normal(0, .08, (m, 3)), np.stack([np.cos(b), np.sin(b), b * 0], 1), st.pick(.17, .15, .26), np.ones(3), g, .0, .2, tap=(.8, 1, .8), dark=.95))
    n = int(40 * L3(st, 1, .4, 0)); b = g.uniform(0, 6.28, n); q = .6 * np.sqrt(g.random(n)); o.append(cards(st, 'rootlets', np.stack([np.cos(b) * q, np.sin(b) * q, b * 0 - .15], 1), UP + g.normal(0, .2, (n, 3)), np.stack([np.cos(b), np.sin(b), b * 0], 1), .14, np.full(3, .6), g, res=(2, 2))); return join(o)
# ------------------------------------------------------------------ ground cover
@asset('LeafLitter', GR, 'ใบไม้ร่วง 2x2 เมตร')
def litter_(st):
    g = np.random.default_rng(431); n = int(st.pick(330, 420, 130) * L3(st, 1, .36, .08)); cs = ['dead1', 'dead2', 'dead3', 'dead4']; p = np.c_[g.uniform(-.98, .98, (n, 2)), np.zeros(n)]; m = vnoise(p, 1.3, 3, 2); p = p[m > -.45]; n = len(p); k = g.choice(4, n, p=st.pick((.38, .20, .17, .25), (.4, .25, .15, .2), (.4, .3, .2, .1))); sz = np.array([.13, .20, .13, .15])[k] * g.uniform(.6, 1.25, n) * st.pick(1, 1, 1.35) * L3(st, 1, 1.5, 2.6); p[:, 2] = .006 + g.random(n) * .022; b = g.uniform(0, 6.28, n); d = np.stack([np.cos(b), np.sin(b), g.normal(.04, .12, n)], 1); nr = UP + g.normal(0, .26, (n, 3)); t = np.ones(3) * g.uniform(.62, 1.05, (n, 1)) * (1 + g.normal(0, .06, (n, 3))); o = []
    for i, c in enumerate(cs):
        j = k == i
        for s, sh in ((1, .30), (-1, .18)): q = j & (g.random(n) < .5) if s > 0 else j & ~q; o.append(cards(st, c, p[q], d[q], nr[q] * s, sz[q], t[q], g, .26 * -s, sh * -s, tap=(1, 1, 1), res=L3(st, (4, 4), (3, 3), (2, 2)), dark=.9))
    m = int(st.pick(26, 40, 12) * L3(st, 1, .5, .3)); b = g.uniform(0, 6.28, m); o.append(cards(st, 'strewn', np.c_[g.uniform(-.8, .8, (m, 2)), np.full(m, .004) + .003 * g.random(m)], np.stack([np.cos(b), np.sin(b), b * 0], 1), UP + g.normal(0, .02, (m, 3)), g.uniform(.24, .36, m), np.ones(3) * g.uniform(.6, .95, (m, 1)), g, .0, .0, tap=(1, 1, 1), res=(2, 2), dark=1)); 
    for i in range(st.pick(9, 16, 4) if st.lod == 0 else 0): a = g.uniform(0, 6.28); c = np.r_[g.uniform(-.75, .75, 2), .012]; L = g.uniform(.15, .5); q = c + np.array([math.cos(a), math.sin(a), 0]) * np.linspace(-.5, .5, 6)[:, None] * L + wander(g, 6, .02) * [1, 1, .3]; q[:, 2] = np.maximum(q[:, 2], .006) + .004; o.append(ptube(q, np.linspace(.006, .003, 6) * st.pick(1, 1, 2.2), 5, 'barkfig', np.full(3, .6)))
    q = join(o); q.v[:, 2] = np.maximum(q.v[:, 2], .002); return q
@asset('MossPatch', GR, 'มอสส์')
def mosspatch(st):
    g = np.random.default_rng(433); k = L3(st, 46, 20, 10); x = np.linspace(-1, 1, k); X, Y = np.meshgrid(x, x, indexing='ij'); a = np.arctan2(Y, X); m = np.maximum(np.abs(X), np.abs(Y)); r = m; X2, Y2 = m * np.cos(a), m * np.sin(a); q = np.stack([X2, Y2, X * 0], -1).reshape(-1, 3); rim = .80 + .22 * vnoise(np.stack([np.cos(a), np.sin(a), a * 0], -1).reshape(-1, 3), 1.7, 3, 2).reshape(X.shape); f1 = np.full(X.shape, 9.); 
    c = g.uniform(-1, 1, (st.pick(34, 34, 15), 2))
    for u in c: f1 = np.minimum(f1, np.hypot(X2 - u[0], Y2 - u[1]))
    h = np.sqrt(np.clip(1 - (f1 / st.pick(.30, .28, .42)) ** 2, 0, 1)) * st.pick(.055, .045, .085) + .012 * vnoise(q, 6, 5, 2).reshape(X.shape); e = np.clip((1 - r / 1.0), 0, 1); S = rim[..., None] * np.stack([X2, Y2], -1) * np.array([.62, .50]); Z = np.where(r > .97, -.02, (h + .012) * np.clip(e * 5, 0, 1) - .004); p = grid(np.dstack([S, Z]), 'mossbed'); p = p if normals(p)[:, 2].sum() > 0 else p.flip(); p = p.tint(lambda v: (.70 + .30 * np.clip(v[:, 2] / .06, 0, 1))[:, None] * np.ones(3)); n = int(st.pick(170, 120, 40) * L3(st, 1, .3, 0)); a = g.uniform(0, 6.28, n); q = np.sqrt(g.random(n)) * .82; o = [p]
    if n: i = g.choice(np.flatnonzero(p.v[:, 2] > .012), n); o.append(cards(st, 'tuft', p.v[i] - UP * .004, nz(UP + g.normal(0, .3, (n, 3))), g.normal(0, 1, (n, 3)) * [1, 1, .1], g.uniform(.028, .06, n) * st.pick(1, 1, 1.9), tone(st, g, n), g, .1, .1, tap=(1, 1, 1), res=(2, 2)))
    if st.lod == 0: b = np.array([[.12, .05], [-.25, -.12], [.3, -.2]]); o.append(ferns(st, np.c_[b, np.full(3, .02)], UP, st.pick(.16, .15, .22), g, 6))
    return join(o)
def shroom(st, h, r, kind, g, q_=1.):
    """cap with gills below, stem with a ring"""
    n = int(L3(st, 22, 10, 6) * q_); s = st.pick(1, 1, 1.45); cap = [(0.002, .62), (.12, .60), (.30, .46), (.62, .30), (.90, .10), (1., -.02), (.97, -.07), (.86, -.05)] if kind == 0 else [(.002, .52), (.35, .50), (.72, .36), (.94, .12), (1., -.04), (.94, -.09), (.82, -.06)]; cap = cap if st.lod == 0 else cap[::3] + cap[-1:]; c = lathe([(a * r, z * r) for a, z in cap][::-1], n, 'limewash', cap=False); c = c if normals(c)[np.argmax(c.v[:, 2]), 2] > 0 else c.flip(); q = np.hypot(c.v[:, 0], c.v[:, 1]) / r; pal = st.pick([(0, '#6b4a34'), (.25, '#a88a6a'), (.8, '#d8c8ac'), (1, '#efe6d2')], [(0, '#231a16'), (.4, '#4a3a30'), (.85, '#8a7a64'), (1, '#a89a82')], [(0, '#e0405a'), (.6, '#ff6a5c'), (.92, '#ffa070'), (1, '#ffe0b0')]); c.c = cramp(q, pal) ** 1.3 * (1 + .10 * np.sin(np.arctan2(c.v[:, 1], c.v[:, 0]) * 11) * (q > .4))[:, None]; m = 2 * int(L3(st, 22, 6, 4) * q_); a = np.linspace(0, 2 * np.pi, m + 1)[:-1]; f = np.where(np.arange(m) % 2, .0, .055) * r; G_ = np.stack([np.stack([np.cos(a) * r * x, np.sin(a) * r * x, z * r - f * k], 1) for x, z, k in ((.86, -.05, .3), (.5, .02, 1), (.12, .08, .6))]); gi = grid(G_, 'limewash', wv=True); gi = gi if normals(gi)[:, 2].sum() < 0 else gi.flip(); o = [c, gi.tint(np.array(st.pick((.82, .72, .58), (.42, .35, .28), (1, .86, .74))))]
    if st.k == 'S' and st.lod == 0: k = 8; b = np.arange(k) * 2.39996; u = np.sqrt((np.arange(k) + .6) / k) * .82; z = np.interp(u, [x for x, _ in cap[:-2]], [y for _, y in cap[:-2]]); v, f_ = ico(0); v, f_ = ico(1) if r > .05 else (v, f_); o.append(arr(Part(v * [1, 1, .4], f_, m=mid('limewash')), None, np.stack([np.cos(b) * u, np.sin(b) * u, z + .005], 1) * r, g.uniform(.06, .13, (k, 1)) * r).tint((1, .96, .88)))
    P = np.stack([np.linspace(.12, 0, 6) * h * .5, np.zeros(6), np.linspace(-.02, h, 6)], 1); w = r * np.array([.24, .20, .15, .14, .15, .17]) * s; stem = ptube(P, w, st.n(12, 5), 'limewash', np.array(st.pick((.93, .88, .78), (.45, .40, .33), (1, .93, .84)))); return stem + join(o).rot('y', -6).mv(0, 0, h - .02 * r)
@asset('Mushrooms', GR, 'เห็ดโคน')
def mushrooms(st):
    g = np.random.default_rng(439); o = []; n = L3(st, st.pick(10, 13, 7), 7, 4); pts = []
    for i in range(n): a, q = i * 2.39996, .13 * math.sqrt((i + .2) / n) * st.pick(1, 1, 1.25); s = g.uniform(.5, 1.15) if i else 1.2; h, r = .085 * s * st.pick(1, 1.05, 1.), .036 * s * st.pick(1, .95, 1.5); young = g.random() < .25; o.append(shroom(st, h * (.7 if young else 1), r * (.62 if young else 1), 0 if st.k != 'S' else 1, g).rot('z', math.degrees(a) + 180).rot('x', g.uniform(-9, 9)).mv(math.cos(a) * q, math.sin(a) * q, 0)); pts.append((math.cos(a) * q, math.sin(a) * q))
    if st.k == 'H': o.append(join([shroom(st, .05, .016, 0, g, .5).rot('x', g.uniform(-20, 20)).mv(*(g.normal(0, .10, 2)), 0) for _ in range(L3(st, 9, 3, 0))]))
    k = L3(st, 15, 9, 6); x = np.linspace(-1, 1, k); X, Y = np.meshgrid(x, x, indexing='ij'); a = np.arctan2(Y, X); m = np.maximum(np.abs(X), np.abs(Y)); q = np.stack([m * np.cos(a), m * np.sin(a), m * 0], -1); nn = vnoise(q.reshape(-1, 3), 3.5, 2, 2).reshape(X.shape); Z = np.where(m > .98, -.015, .014 * (1 - m ** 2) + .009 * nn * (1 - m) + .001); b = grid(np.dstack([q[..., :2] * .22 * (1 + .15 * nn[..., None]), Z]), 'mossbed'); o.append(b if normals(b)[:, 2].sum() > 0 else b.flip()); n = int(26 * L3(st, 1, .4, 0)); a, r = g.uniform(0, 6.28, n), .19 * np.sqrt(g.random(n)); o.append(cards(st, 'tuft', np.stack([np.cos(a) * r, np.sin(a) * r, a * 0 + .003], 1), nz(UP + g.normal(0, .3, (n, 3))), g.normal(0, 1, (n, 3)) * [1, 1, .1], g.uniform(.03, .055, n) * st.pick(1, 1, 1.4), tone(st, g, n), g, res=(2, 2), tap=(1, 1, 1))); o.append(fallen(st, g, 7, .05, .2, ['dead1', 'dead4'], .05, .016)); return join(o)
@asset('RootsCreeping', GR, 'รากไม้เลื้อยคลุมพื้น')
def creeping(st):
    """big fig roots pouring over the ground from the back edge (y = +1.6) to the front"""
    seed = 443; g = np.random.default_rng(seed); R = []; N = st.pick(9, 12, 6); k_ = st.pick(1, 1.1, 1.3)
    def run(p, a, L, r, n, depth):
        q = [p]; h = 0.
        for i in range(n): a += g.normal(0, .26) + (-np.pi / 2 - a) * .10; q.append(q[-1] + np.array([math.cos(a), math.sin(a), 0]) * L / n)
        q = np.array(q); t = np.linspace(0, 1, n + 1); rr = r * (1 - .72 * t ** 1.1); z = rr * .42 + .035 * np.abs(np.sin(t * 7 + g.uniform(0, 6))) * r / .12; z = z - t ** 3 * (rr * .4 + .03); q[:, 2] = z if depth else np.maximum(z, 0) + np.exp(-t * 6) * r * 1.6 - (1 - sstep(.0, .16, t)) * r * 3.6; R.append((q, rr))
        if depth < 3 and r > .035:
            for _ in range(2 if depth < 2 else 1): j = int(g.integers(2, n - 1)); b = a + g.choice([-1, 1]) * g.uniform(.35, .8); run(q[j] * [1, 1, 1], b if abs(b + np.pi / 2) < 1.5 else a, L * (1 - t[j]) * g.uniform(.6, .95) + .25, rr[j] * g.uniform(.5, .72), max(5, int(n * .7)), depth + 1)
    for i in range(N): x = -1.5 + 3. * (i + .5) / N + g.normal(0, .06); run(np.array([x * .72, 1.62, .0]), -np.pi / 2 + x * .30 + g.normal(0, .1), g.uniform(2.1, 3.3), g.uniform(.075, .165) * k_, 12, 0)
    v = st.pick(.038, .046, .052) * L3(st, 1, 1.9, 3.4); big = [q for q in R if q[1].max() > v * .9]; o = [softwood(big, v, 'barkfig', .45, barktint(st, seed, st.pick(.5, .9, .15), .3, st.pick((.92, .86, .78), (.9, .9, .9), (1, .95, .98))), .030 * L3(st, 1, .7, .3), g, -.10)]
    o += [ptube(q, r, st.n(6, 4), 'barkfig', np.full(3, .8)) for q, r in R if q[1].max() <= v * .9] if st.lod < 2 else []; n = int(st.pick(26, 40, 8) * L3(st, 1, .4, 0)); j = g.integers(0, len(big), n); P = np.array([big[a][0][int(g.integers(2, len(big[a][0]) - 2))] for a in j]) if n else np.zeros((0, 3)); 
    if n: o.append(cards(st, 'tuft', P * [1, 1, .2] + g.normal(0, .08, (n, 3)) * [1, 1, 0], nz(UP + g.normal(0, .2, (n, 3))), g.normal(0, 1, (n, 3)) * [1, 1, .1], g.uniform(.10, .2, n), tone(st, g, n), g, tap=(1, 1, 1))); o.append(ferns(st, P[:5] * [1, 1, .1] + [.1, 0, 0], UP, .34, g, 7)); q = g.uniform(-1.3, 1.3, (st.pick(50, 90, 16), 2)); m = len(q); b = g.uniform(0, 6.28, m); o.append(cards(st, 'dead1', np.c_[q, np.full(m, .02)], np.stack([np.cos(b), np.sin(b), b * 0 + .08], 1), UP + g.normal(0, .25, (m, 3)), g.uniform(.08, .15, m), np.ones(3) * g.uniform(.6, 1, (m, 1)), g, -.2, -.2, tap=(1, 1, 1)))
    return join(o)
@asset('FernCluster', GR, 'กอเฟิร์น')
def ferncluster(st):
    """five crowns of real arching fronds, young curled ones in the middle, dead ones on the ground"""
    g = np.random.default_rng(449); o = []; pts = [(0, 0, 1.), (.34, .16, .72), (-.30, .22, .78), (.12, -.34, .62), (-.24, -.24, .55)][:L3(st, 5, 4, 3) if st.k != 'S' else 4]
    for i, (x, y, s) in enumerate(pts):
        s *= st.pick(1, .95, 1.12); k = L3(st, st.pick(15, 11, 8), 8, 4); k = max(4, int(k * (.6 + .4 * s))); a = np.arange(k) * 2.39996 + g.normal(0, .15, k) + i; u = np.arange(k) / k; e = 1.32 - .85 * (1 - u) + g.normal(0, .06, k); L = .78 * s * g.uniform(.8, 1.12, k) * (.80 + .3 * (1 - u))
        for j in range(k):
            dead = g.random() < st.pick(.07, .45, 0); p = arcpath(np.array([x + math.cos(a[j]) * .02, y + math.sin(a[j]) * .02, .03 if not dead else .05]), a[j], e[j] - (.75 if dead else 0), st.pick(1.45, 1.75, 1.7) * g.uniform(.8, 1.2), L[j], L3(st, 9, 5, 3), 1.35); p[:, 2] = np.maximum(p[:, 2], .015); t = tone(st, g, 1, t=[.25 + .65 * (1 - u[j])])[0]; t = np.array((.95, .62, .34)) if dead and st.k == 'N' else t * (.8, .62, .5) if dead else t; o.append(bigleaf(st, p, L[j] * st.pick(.30, .28, .40), 'fern', L3(st, 5, 3, 3), t, .20, .0, i * 31 + j))
        for j in range(L3(st, st.pick(int(g.integers(0, 4)), int(g.integers(0, 3)) % 2, 2), 0, 0)):                       # fiddleheads: no two alike, dull green under brown scales
            v_ = st.k != 'S'; b = g.uniform(0, 6.28); H = .24 * s * (g.uniform(.30, 1.35) if v_ else g.uniform(.7, 1.2)); t = np.linspace(0, 1, 22); r = .030 * s * (g.uniform(.50, 1.05) if v_ else 1) * (1 - .75 * np.clip((t - .55) / .45, 0, 1)); w = np.clip((t - .55) / .45, 0, 1) * (g.uniform(4.2, 9.6) if v_ else 8.5); P = np.stack([np.where(t < .55, .02 * np.sin(t * 3), .02 * math.sin(1.65) + r * np.cos(np.pi - w) + .030 * s), t * 0, np.where(t < .55, t / .55 * H, H + r * np.sin(np.pi - w))], 1); P = P + (np.stack([.10 * g.normal() * t ** 2, .16 * g.normal() * t ** 2, t * 0], 1) * H if v_ else 0); q = cellube(P, np.linspace(.0055, .0022, 22) * (g.uniform(.65, 1.05) if v_ else 1.9), 5, 'strap', 1, np.array(st.pick((.40, .42, .24), (.26, .22, .15), 1)) * g.uniform(.7, 1.15) if st.k != 'S' else (.95, 1., .7)); o.append(q.rot('z', math.degrees(b)).mv(x + .02 * math.cos(b), y + .02 * math.sin(b), .01))
    if st.k != 'S' and st.lod < 2: m = int(st.pick(16, 26, 0) * L3(st, 1, .5, 0)); b = g.uniform(0, 6.28, m); r = .45 * np.sqrt(g.random(m)); o.append(cards(st, 'dead1', np.stack([np.cos(b) * r, np.sin(b) * r, b * 0 + .008], 1), np.stack([np.cos(b * 3), np.sin(b * 3), b * 0 + .05], 1), UP + g.normal(0, .15, (m, 3)), g.uniform(.06, .11, m), np.ones(3) * g.uniform(.6, .95, (m, 1)), g, -.2, -.2, tap=(1, 1, 1), res=(3, 3)))
    return join(o)
# ------------------------------------------------------------------ rocks
def chunk(c, r, seed, n=13, k=.10, R=None, lo=.62, up=None):
    """boulder as the smooth meeting of random planes, distance in metres"""
    g = np.random.default_rng(seed); i = np.arange(n) + .5; z = 1 - 2 * i / n; a = i * np.pi * (1 + 5 ** .5); d = nz(np.stack([np.sqrt(1 - z * z) * np.cos(a), np.sqrt(1 - z * z) * np.sin(a), z], 1) + g.normal(0, .30, (n, 3))); h = g.uniform(lo, 1., n); c, r = np.asarray(c, float), np.broadcast_to(np.asarray(r, float), (3,)); R = np.eye(3) if R is None else R
    if up is not None: d[0] = nz(np.asarray(up, float)); h[0] = .55
    s = float(r.min())
    def f(p): q = ((p - c) @ R) / r; e = (q @ d.T - h) / k; m = e.max(1); return (m + np.log(np.exp(e - m[:, None]).sum(1))) * k * s
    return f
def spire(c, r, H, seed, lean=(0, 0), n=11, k=.05, p_=.62):
    """pointed limestone needle on the ground: a many-sided rock that narrows upwards"""
    c, lean = np.array([c[0], c[1]], float), np.asarray(lean, float); fk = chunk((0, 0, 0), (1, 1, 9.), seed, n, k, lo=.80)
    def f(p): z = p[:, 2]; t = np.clip(1.04 - np.clip(z, 0, None) / H, .02, 1.04) ** p_; q = np.zeros_like(p, dtype=float); q[:, :2] = (p[:, :2] - c - lean * z[:, None]) / (t[:, None] * np.asarray(r, float)); return np.maximum(fk(q) * t * min(r) * .9, (z - H) * .7)
    return f
def stone(st, fs, lo, hi, vox, seed, m='rock', amp=.05, fr=1.3, k=.05, strata=0., cracks=0., tint=None, floor=None, flute=0.):
    """mesh of a rock group with weathering: lumps, fine grain, layers, open joints"""
    v = vox * L3(st, 1, 2.15, 4.4) * st.pick(1, 1, 1.3); fu = F.U(fs, k); am, det = amp * st.pick(1, 1.25, .45), L3(st, 3, 2, 1)
    def f(p):
        p = np.asarray(p, float); d = fu(p).astype(float) - vnoise(p, fr, seed, det) * am - vnoise(p, fr * 4.3, seed + 1, 2) * am * st.pick(.32, .40, 0) * (st.lod < 2)
        if strata: w = p[:, 2] * strata + .55 * vnoise(p, .5, seed + 2, 2) + p[:, 0] * .22; s = np.abs((w % 1) - .5) * 2; d = d + am * .75 * sstep(.62, .98, s) * (1 + .6 * vnoise(p, .9, seed + 3, 1))
        if cracks: q = np.abs(vnoise(p, cracks, seed + 4, 1)); d = d + am * st.pick(1.1, 1.8, .6) * (1 - sstep(.0, .055, q)) * sstep(-.35, .15, vnoise(p, .7, seed + 5, 1))
        if flute: w = vnoise(np.c_[p[:, :2] * 3.4, p[:, 2] * .55], 1., seed + 6, 1); d = d + flute * (1 - sstep(0, .34, np.abs(w))) * sstep(.05, .5, p[:, 2])
        return d.astype(np.float32)
    o = solid(F.mesh(f, lo, hi, v, m, 0., 1 if st.k != 'S' else 3)); n = normals(o); o.c = (tint or stonetint(st, seed))(o.v, n)
    if floor is not None: o.v[:, 2] = np.maximum(o.v[:, 2], floor)
    return o
def stonetint(st, seed, moss=.55, wet=0., z0=.5, base=(1, 1, 1)):
    """moss on the upper side, damp foot, pale lichen; the stylish rock has three clear tones"""
    mc = np.array(st.pick((.46, .62, .24), (.52, .58, .38), (.30, .86, .72)))
    def f(v, n):
        k = vnoise(v, 1.6, seed + 31, 3); q = sstep(.30, .72, n[:, 2] * .95 + k * .55 - .10) * moss * st.pick(1, 1, .0); c = np.asarray(base, float) * st.pick(1, 1.22, 1) * (1 + st.pick(.18, .15, .0) * vnoise(v, .7, seed + 33, 2))[:, None]
        if st.k == 'S': t = np.clip(.5 + .42 * (n @ SUN) + .12 * n[:, 2] + .05 * k, 0, 1); c = cramp(steps(t), [(0, '#5b4672'), (.10, '#5b5480'), (.48, '#7f9fa8'), (.90, '#f3dfc4'), (1, '#fff0d8')]) ** 1.5; tp = sstep(.72, .86, n[:, 2] + .12 * k) * moss; return c + (np.array((.16, .60, .52)) * (1 + .5 * (n @ SUN))[:, None] - c) * tp[:, None]
        l = sstep(.30, .50, vnoise(v, 2.2, seed + 35, 2)) * (1 - q); c = c * (1 + l[:, None] * np.array(st.pick((.24, .22, .10), (.20, .24, .16), 0))); d = sstep(1., .0, v[:, 2] / z0 + .4 * k) * (st.pick(.35, .22, .35) + .35 * wet); c = c * (1 - d[:, None] * np.array((1, .96, .88))); return np.clip(c + (c * mc * 1.5 - c) * q[:, None], 0, 1.25)
    return f
def topmoss(st, p, g, n, size=(.03, .07), cell='tuft', zmin=.02, nz_=.72, seed=0):
    """small tufts where the stone faces the sky"""
    n = int(n * L3(st, 1, .35, 0)); q = normals(p); i = np.flatnonzero((q[:, 2] > nz_) & (p.v[:, 2] > zmin) & (vnoise(p.v, 1.6, seed + 31, 3) > .0))
    if not n or len(i) < 4: return Part()
    i = g.choice(i, n); s = g.uniform(*size, n) * st.pick(1, 1, 1.7); return cards(st, cell, p.v[i] - UP * .006, nz(q[i] + g.normal(0, .3, (n, 3))), g.normal(0, 1, (n, 3)), s, tone(st, g, n), g, .15, .1, tap=(1, 1, 1), res=(2, 2))
def footgrass(st, g, n, a, b, h=.16):
    """grass round a foot (ellipse a, b)"""
    n = int(n * L3(st, 1, .35, .1)); t = g.uniform(0, 6.28, n); r = g.uniform(.86, 1.10, n); return grassblades(st, g, np.stack([np.cos(t) * a * r, np.sin(t) * b * r, t * 0 - .01], 1), h * g.uniform(.4, 1.2, n), st.pick(.008, .007, .026) * L3(st, 1, 1.9, 3.4), .45, .5, 3, .15)
@asset('Boulder_A', GR, 'ก้อนหินแกรนิตกลม')
def boulder_a(st):
    """granite, weathered round, a shell has split off"""
    g = np.random.default_rng(501); s = 501; fs = [chunk((0, 0, .48), (.98, .80, .72), s, 12, st.pick(.20, .13, .26), lo=.80)]; fs += [(chunk((.95, -.58, .88), (.62, .5, .5), s + 1, 9, .06, lo=.7), .03, 'cut'), chunk((.98, -.55, .06), (.34, .28, .22), s + 2, 11, .10)] if st.k != 'S' else [(chunk((.90, -.62, 1.0), (.55, .5, .45), s + 1, 8, .16, lo=.8), .10, 'cut')]
    if st.k == 'H': fs.append((F.bx((-.22, 0, .7), (.030, 1.4, .95), .01, rotm('y', 17) @ rotm('z', 12)), .04, 'cut'))
    p = stone(st, fs, (-1.15, -1., -.22), (1.45, 1., 1.35), .050, s, amp=.055, fr=1.1, k=.06, cracks=.8); o = [p, topmoss(st, p, g, st.pick(110, 150, 26), seed=s), footgrass(st, g, st.pick(90, 70, 26), 1.02, .84)]
    if st.k == 'H': o += [ferns(st, [(-.24, -.52, .50), (-.2, .1, 1.1)], UP, .30, g, 7), fallen(st, g, 22, .9, 1.4, ['dead1', 'dead4'], .11)]
    return join(o)
@asset('Boulder_B', GR, 'แท่นหินชั้น')
def boulder_b(st):
    """low layered slab one can sit on"""
    g = np.random.default_rng(503); s = 503; R = rotm('y', 7) @ rotm('x', -5); fs = [chunk((0, 0, .18), (1.32, .92, .36), s, 14, .08, R, .74, (0, 0, 1)), chunk((-.22, .12, .46), (.98, .70, .26), s + 1, 13, .08, rotm('z', 20) @ R, .74, (0, 0, 1))]; fs += [chunk((-.45, .2, .70), (.55, .46, .17), s + 2, 11, .08, rotm('z', -25) @ R, .74, (0, 0, 1))] if st.k != 'H' else [(F.bx((.30, 0, .4), (.035, 1.3, .8), .01, rotm('z', -24) @ rotm('y', 9)), .03, 'cut'), chunk((1.38, -.62, .06), (.36, .3, .14), s + 5, 10, .07, rotm('y', 22))]
    p = stone(st, fs, (-1.5, -1.1, -.2), (1.8, 1.1, 1.0), .052, s, amp=.036, fr=1.7, k=.03, strata=st.pick(5.5, 5.5, 0)); return join([p, topmoss(st, p, g, st.pick(140, 200, 30), seed=s), footgrass(st, g, st.pick(110, 80, 30), 1.30, .92)] + ([fallen(st, g, 16, .1, .8, ['dead1', 'dead4'], .11, .66)] if st.k == 'H' else []))
@asset('Boulder_C', GR, 'หินปูนตั้ง')
def boulder_c(st):
    """standing limestone, sharp and fluted"""
    g = np.random.default_rng(505); s = 505; R = rotm('y', st.pick(8, 19, 12)) @ rotm('x', -6); H = st.pick(1.02, 1.12, 1.05); kq = st.pick(.035, .03, .16); fs = [spire((-.16, .02), (.52, .46), 2.25 * H, s, st.pick((.05, .02), (.24, -.05), (0, 0))), spire((.40, .16), (.40, .36), st.pick(1.52, 1.0, 1.5), s + 7, st.pick((.06, .05), (-.10, .1), (0, 0))), spire((-.62, .20), (.32, .30), st.pick(1.05, 1.3, 1.0), s + 9, st.pick((-.08, .06), (-.26, .1), (0, 0))), spire((.02, -.42), (.30, .26), st.pick(.72, .8, .7), s + 11, (.04, -.08)), chunk((-.58, -.12, .26), (.42, .38, .46), s + 2, 14, kq, rotm('y', -14), .74), chunk((.12, -.40, .16), (.46, .30, .30), s + 4, 14, kq, rotm('z', 25), .76)]
    p = stone(st, fs, (-1.35, -.98, -.24), (1.3, .95, 2.65), .044, s, amp=.036, fr=1.6, k=.02, cracks=0, flute=st.pick(.085, .10, .0), tint=stonetint(st, s, .45, base=st.pick((1.12, 1.10, 1.04), (1, 1, 1), 1))); o = [p, topmoss(st, p, g, st.pick(90, 130, 22), seed=s, nz_=.6), footgrass(st, g, st.pick(90, 70, 24), .84, .62)]
    if st.k == 'H':
        nn = normals(p); z = np.linspace(2.25, .10, 12); a = np.linspace(-.2, -2.0, 12); t_ = (1.04 - z / (2.25 * H)).clip(.02) ** .62; q = np.stack([-.16 + .24 * z + np.cos(a) * .55 * t_, .02 - .05 * z + np.sin(a) * .5 * t_, z], 1)
        def on(q, out): j = ((p.v[None] - np.asarray(q)[:, None]) ** 2).sum(2).argmin(1); return p.v[j] + nn[j] * out, nn[j]
        w = on(q, .012)[0]; w = np.concatenate([[w[0] + [-.10, .06, .02]], w, [w[-1] + [-.12, -.16, -.10], w[-1] + [-.34, -.26, -.18]]]); w[1:-1] = (w[:-2] + 2 * w[1:-1] + w[2:]) / 4; w = catmull(w, 3); o.append(ptube(w, np.interp(np.linspace(0, 1, len(w)), [0, .10, .3, 1], [.010, .024, .030, .010]), L3(st, 6, 4, 3), 'barkfig', np.full(3, .85)))
        b, nb = on(np.array([[.34, -.42, 1.40], [.02, -.50, 1.25], [.22, -.46, 1.05], [-.50, .0, 1.1]]), .03); o.append(hang(st, 'beard', b, np.cross(nb, UP), np.array([.50, .38, .55, .40]), g, np.full((4, 3), .95)))
    return join(o)
def pebble(st, seed, n=1, k=.24, m='rock', flat=.62):
    """light river stone for repeating; about 1 m across"""
    g = np.random.default_rng(seed); v, f = ico(n); d = chunk((0, 0, 0), (.5, .42, .5 * flat), seed, 11, k, lo=.80); t = np.full(len(v), .2)
    for _ in range(12): t = t - d(v * t[:, None])
    v = v * t[:, None]; v = v * (1 + .05 * vnoise(v, 2.2, seed, 2))[:, None]; return boxuv(Part(v, f, m=mid(m)))
@asset('RockCluster', GR, 'กลุ่มหิน')
def rockcluster(st):
    g = np.random.default_rng(507); s = 507; k = st.pick(.13, .08, .24); fs = [chunk((-.35, .25, .50), (.92, .74, .80), s, 13, k, rotm('z', 20), .72), chunk((.85, -.12, .26), (.66, .58, .48), s + 1, 12, k, rotm('z', -30) @ rotm('y', st.pick(0, 28, 0)), .74), chunk((-1.10, -.50, .14), (.50, .44, .32), s + 2, 12, k, None, .76), chunk((.20, -.86, .08), (.40, .34, .24), s + 3, 12, k, None, .78)]
    p = stone(st, fs, (-1.8, -1.4, -.24), (1.7, 1.2, 1.5), .058, s, amp=.05, fr=1.2, k=.02, cracks=.9); n = int(st.pick(30, 34, 11) * L3(st, 1, .5, .2)); o = [p, topmoss(st, p, g, st.pick(130, 170, 30), seed=s)]; Q = [pebble(st, 60 + i, L3(st, 2, 1, 1)) for i in range(3)]
    for i in range(n): a = g.uniform(0, 6.28); r = g.uniform(1.0, 1.35); z = g.uniform(.07, .22) * st.pick(1, 1, 1.6); q = Q[i % 3].sc(z).rot('z', g.uniform(0, 360)).mv(math.cos(a) * 1.35 * r, math.sin(a) * .92 * r - .1, z * .12); q.c = stonetint(st, s + i, .3, base=np.ones(3) * g.uniform(.75, 1.1))(q.v, normals(q)); o.append(q)
    o += [footgrass(st, g, st.pick(200, 150, 50), 1.55, 1.05, .22), ferns(st, [(.28, .30, .02), (-.70, -.72, .02), (1.3, .35, .02)], UP, np.array([.52, .38, .42]), g, 9)]
    if st.k == 'H': o.append(fallen(st, g, 40, .9, 1.7, ['dead1', 'dead4', 'dead2'], .13))
    return join(o)
def cells2(x, z, L, seeds, ax=1., az=1.):
    """distance to nearest and second block centre, periodic in x"""
    dx = np.abs(x[..., None] - seeds[:, 0]); dx = np.minimum(dx, L - dx) * ax; dz = np.abs(z[..., None] - seeds[:, 1]) * az; d = np.maximum(dx, dz) * .55 + np.hypot(dx, dz) * .45; i = np.argsort(d, -1)[..., :2]; q = np.take_along_axis(d, i, -1); return q[..., 0], q[..., 1], i[..., 0]
def ringpos(x, L): a = x / L * 2 * np.pi; R = L / (2 * np.pi); return R * np.cos(a), R * np.sin(a)
@asset('CliffRock', GR, 'หน้าผาหิน ช่วง 4 เมตร')
def cliff(st):
    """4 m module, front to -Y, both ends fit together"""
    g = np.random.default_rng(509); L, H, D = 4., 5., 1.5; m = st.pick(26, 26, 11); sd = np.stack([g.uniform(-2, 2, m), (np.arange(m) + g.uniform(0, 1, m)) / m * (H + .4) - .2], 1); of = g.uniform(-.32, .32, m) * st.pick(1, 1.25, 1.2); tx, tz = g.normal(0, .16, m), g.normal(0, .14, m); nx, nz1, nz2 = L3(st, 81, 41, 17), L3(st, 86, 40, 16), L3(st, 12, 7, 4); x = np.linspace(-2, 2, nx); s = np.r_[np.linspace(-.25, H, nz1), H + np.linspace(0, D, nz2 + 1)[1:]]; X, S = np.meshgrid(x, s, indexing='ij'); Zf = np.minimum(S, H); Yb = np.maximum(S - H, 0)
    c, d = ringpos(X, L); q = np.stack([c, d, S], -1).reshape(-1, 3); nn = lambda f, sd_, o_=2: vnoise(q, f, sd_, o_).reshape(X.shape); wx, wz = X + .10 * nn(1.1, 7), Zf + .10 * nn(1.1, 8) + .22 * np.sin(X / L * 2 * np.pi) * 1.; wx = (wx + 2) % L - 2; f1, f2, i = cells2(wx, wz, L, sd, 1., 1.25); dx = (wx - sd[i, 0] + 2) % L - 2; bl = of[i] + tx[i] * dx + tz[i] * (wz - sd[i, 1]); ck = 1 - sstep(.0, st.pick(.075, .10, .13), f2 - f1); rel = bl * (1 - .6 * ck) - ck * st.pick(.12, .20, .14) + nn(.9, 3, 3) * .10 * st.pick(1, 1, .3) + nn(4., 4, 2) * .030 * st.pick(1, 1.2, 0) * (st.lod < 2)
    lean = .16 * np.maximum(Zf / H, 0) ** 1.5 * H * .35; e = Yb / D; top = np.exp(-Yb / .10); fr = np.where(S <= H, 1, top); Y = -.55 + lean - rel * fr + Yb + np.where(S <= H, 0, 0); Z = Zf + np.where(S > H, .10 * nn(1.3, 6) + .16 * np.sin(np.pi * e) + rel * .30 * (1 - e), 0) - .16 * np.exp(-((S - H) / .16) ** 2); p = grid(np.stack([X, Y, Z], -1), 'rock', wv=False); p = p if normals(p)[(nx // 2) * len(s) + nz1 // 2, 1] < 0 else p.flip(); 
    b = D - .55 + .16 * H * .35; P = np.stack([X, Y, Z], -1); o = [p]
    for k in (0, -1):                                                           # the two ends: broken rock as well, but only inwards, so that the next module still fits
        r = P[k]; tt = np.linspace(0, 1, L3(st, 15, 8, 3)); bk_ = np.stack([r[:, 0], np.full(len(r), b), np.minimum(r[:, 2], P[k, -1, 2])], 1); w = r[None] * (1 - tt[:, None, None]) + bk_[None] * tt[:, None, None]; q_ = w.reshape(-1, 3); dn = (.17 * np.abs(vnoise(q_ * [1, 1, .8], 1.5, 71 + k, 3)) + .05 * np.abs(vnoise(q_, 5., 73 + k, 2))).reshape(w.shape[:2]) * np.sin(np.pi * np.clip(tt, 0, 1))[:, None] ** .4; w[:, :, 0] -= (-1 if k == 0 else 1) * dn; e_ = grid(w, 'rock'); e_ = e_ if (normals(e_)[len(r) * (len(tt) // 2) + len(r) // 3, 0] > 0) == (k == -1) else e_.flip(); o.append(e_)
    bk = np.array([[[x_, b, z_] for z_ in (-.25, float(P[0, -1, 2]))] for x_ in (-2., 2.)]); w = grid(bk, 'rock'); o.append(w if normals(w)[0, 1] > 0 else w.flip()); r = boxuv(join(o)); nrm = normals(r); c, d = ringpos(r.v[:, 0], L); pv = np.stack([c, d + r.v[:, 1] * .4, r.v[:, 2]], 1); t = stonetint(st, 509, .6, .3, .9)(pv, nrm); r.c = t; o = [r]
    n = int(st.pick(80, 60, 26) * L3(st, 1, .4, .1)); u = g.uniform(-1.95, 1.95, n); v = g.uniform(.0, 1.2, n); o.append(cards(st, 'grass', np.stack([u, -.55 + .28 + v, H + .02 + .05 * np.sin(np.pi * v / D)], 1), nz(UP + np.array([0, -.3, 0]) * (v < .4)[:, None] + g.normal(0, .16, (n, 3))), g.normal(0, 1, (n, 3)) * [1, 1, .1], g.uniform(.20, .36, n), tone(st, g, n), g, .3, .1, tap=(1, 1, 1), res=L3(st, (3, 2), (2, 2), (2, 2)), wide=.8))
    if st.lod < 2:                                                          # plants and roots in the joints
        i = np.flatnonzero((ck.ravel() > .6) & (Zf.ravel() > .5) & (S.ravel() < H - .2) & (np.abs(X.ravel()) < 1.8)); j = g.choice(i, min(len(i), st.pick(11, 8, 5)), replace=False); o.append(ferns(st, P.reshape(-1, 3)[j], nz(np.array([0, -1., .6])), g.uniform(.22, .46, len(j)), g, 7))
        if st.k == 'H':
            j = g.choice(i, 16); o.append(hang(st, 'beard', P.reshape(-1, 3)[j] - [0, .05, 0], np.array([[1., 0, 0]] * 16), g.uniform(.4, 1.1, 16), g, np.ones((16, 3)) * g.uniform(.75, 1, (16, 1))))
        for k in range(st.pick(3, 9, 2)):
            x0 = g.uniform(-1.5, 1.5); zz = np.linspace(H + .06, H - g.uniform(1.6, 4.6), 12); xx = x0 + np.cumsum(g.normal(0, .07, 12)); yy = np.array([P[int(np.clip((a + 2) / 4 * (nx - 1), 0, nx - 1)), int(np.clip(np.searchsorted(s, z_), 0, len(s) - 1)), 1] for a, z_ in zip(xx, zz)]); yy = np.minimum(smooth(np.stack([yy] * 3, 1), 3)[:, 0], yy) - .02; q = catmull(np.stack([np.clip(xx, -1.9, 1.9), yy, zz], 1), 2); o.append(ptube(q, np.linspace(.045, .010, len(q)) * st.pick(1, 1.2, 1.6), st.n(7, 4), 'barkfig', np.array(st.pick((.95, .88, .78), (.9, .9, .9), (1, .92, .96)))))
    return join(o)
@asset('StreamRocks', GR, 'หินในลำธาร ช่วง 3 เมตร')
def streamrocks(st):
    """3 m strip along x of wet river stones; water about 0.12 m deep looks right"""
    g = np.random.default_rng(511); o = []; Q = [pebble(st, 80 + i, L3(st, 3, 2, 1), .24, 'wetrock' if i % 5 < 2 else 'rock', .6 + .1 * (i % 3)) for i in range(5)]; q1 = [pebble(st, 90 + i, L3(st, 1, 0, 0), .24, 'wetrock', .55) for i in range(4)]; big = st.pick([.62, .54, .46, .42, .40, .36, .34, .32, .30, .28, .27, .26, .24, .23, .22], [.60, .52, .46, .42, .36, .34, .30, .27, .24, .22], [.78, .64, .54, .48, .40, .36]); pts = []
    for z in big:
        for _ in range(300):
            x, y = g.uniform(-1.4, 1.4), g.uniform(-.62, .62)
            if all(math.hypot(x - a, y - b) > (z + c) * .46 for a, b, c in pts): break
        pts.append((x, y, z)); q = Q[len(pts) % 5].sc(z).rot('x', g.uniform(-12, 12)).rot('z', g.uniform(0, 360)).mv(x, y, z * g.uniform(.10, .22)); q.c = wettint(st, 511 + len(pts), g)(q.v, normals(q)); o.append(q)
    n = int(st.pick(110, 90, 34) * L3(st, 1, .5, .15)); 
    for i in range(4): m = n // 4; z = g.uniform(.05, .15, m) * st.pick(1, 1, 1.7); a = g.uniform(0, 360, m); R = np.stack([rotm('z', b) for b in a]); q = arr(q1[i], R, np.stack([g.uniform(-1.47, 1.47, m), g.uniform(-.78, .78, m), z * .16], 1), z[:, None] * np.ones((1, 3)), np.ones(3) * g.uniform(.5, 1.05, (m, 1)) * np.array(st.pick((1, .97, .92), (1, 1, 1), (.92, .9, 1)))); o.append(q)
    r = join(o); o = [r, topmoss(st, r, g, st.pick(60, 110, 16), (.02, .05), zmin=.12, seed=511)]
    if st.k == 'H': o += [fallen(st, g, 40, .1, .95, ['dead1', 'dead4'], .11, .10), cards(st, 'deadtwig', [(-.7, .2, .16), (.6, -.3, .14)], [(1, .3, .12), (-1, .6, .1)], UP, [.7, .55], (1, 1, 1), g)]
    return join(o)
def wettint(st, seed, g):
    """every stone its own tone; dark and shiny where the water reaches, dry and pale above"""
    b = np.ones(3) * g.uniform(.66, 1.12) * np.array([(1, .96, .88), (.88, .95, 1), (1, .88, .76)][int(g.integers(0, 3))])
    def f(v, n):
        if st.k == 'S': return stonetint(st, seed, .0)(v, n) * (.55 + .45 * sstep(.06, .11, v[:, 2]))[:, None]
        k = vnoise(v, 3., seed, 2); w = sstep(.20, .10, v[:, 2] + .03 * k); q = sstep(.45, .8, n[:, 2] + .5 * k - .1) * sstep(.12, .22, v[:, 2]) * st.pick(.55, .75, 0); c = b * (1.12 - .52 * w)[:, None]; return c + (c * np.array((.62, .95, .32)) * 1.1 - c) * q[:, None]
    return f
@asset('TerraceEdge', GR, 'คันนาขั้นบันได ช่วง 4 เมตร')
def terrace(st):
    """earth step of a rice terrace held by dry stone, front to -Y, 1.1 m high; ends fit together"""
    g = np.random.default_rng(513); L, H = 4., 1.10; nx, a_, b_ = L3(st, 73, 33, 13), L3(st, 18, 9, 5), L3(st, 12, 6, 3); x = np.linspace(-2, 2, nx); s = np.r_[np.linspace(-.15, H, a_), H + np.linspace(0, .75, b_ + 1)[1:]]; X, S = np.meshgrid(x, s, indexing='ij'); Zf = np.minimum(S, H); T = np.maximum(S - H, 0); c, d = ringpos(X, L); q = np.stack([c, d, S], -1).reshape(-1, 3); nn = lambda f, sd, o_=2: vnoise(q, f, sd, o_).reshape(X.shape); sl = nn(.8, 9, 1) * st.pick(0, .16, 0)
    Y = -.30 + .30 * Zf / H + T + .05 * nn(1.4, 3, 3) * np.exp(-T / .1) + np.minimum(sl, 0) * -1.2 * np.exp(-T / .1); Z = Zf - .09 * np.exp(-((S - H) / .09) ** 2) + np.where(T > 0, .05 * nn(2., 5) + .09 * np.exp(-((T - .18) / .12) ** 2) - .10 * sstep(.25, .45, T), 0) + np.minimum(sl, 0) * np.exp(-T / .25) * (Zf / H); p = grid(np.stack([X, Y, Z], -1), 'soil'); p = p if normals(p)[(nx // 2) * len(s) + 5, 1] < 0 else p.flip(); g_ = np.array(st.pick((.58, .74, .30), (.72, .74, .52), (.30, .78, .60))); up = normals(p)[:, 2]; p.c = 1 + (g_ - 1) * (sstep(.4, .8, up) * .8)[:, None] * st.pick(1, .7, 1); o = [p]
    P = np.stack([X, Y, Z], -1)
    for k in (0, -1): r = P[k]; w = np.stack([r, np.stack([r[:, 0], np.full(len(r), P[k, -1, 1]), np.minimum(r[:, 2], P[k, -1, 2])], 1)], 0); w[1, -1] = w[0, -1]; e_ = grid(w, 'soil'); e_ = e_ if (normals(e_)[2, 0] > 0) == (k == -1) else e_.flip(); o.append(e_)
    y1 = float(P[0, -1, 1]); bk = np.array([[[x_, y1, z_] for z_ in (-.15, float(P[0, -1, 2]))] for x_ in (-2., 2.)]); w = grid(np.concatenate([bk[:1], bk[1:]]), 'soil'); o.append(w if normals(w)[0, 1] > 0 else w.flip()); Q = [pebble(st, 120 + i, L3(st, 2, 1, 1), st.pick(.07, .06, .22), 'rock', (.62, .84, .72, .95, .7, .8)[i % 6]) for i in range(st.pick(10, 10, 6))]; low = lambda x: H * (.52 + .95 * vnoise(np.array([[*ringpos(np.array(x % 4), 4.), 0.]]), .55, 21, 1)[0]); z = .02; row = 0
    while z < H * .80:                                                       # courses of field stones
        h = g.uniform(.13, .27) * st.pick(1, 1, 1.45) * (1.15 - .3 * z / H); xs = -2.; W = []; 
        while xs < 1.9: w = min(h * g.uniform(.8, 2.5), 2 - xs); w = 2 - xs if 2 - xs - w < .14 else w; W.append((xs + w / 2, w)); xs += w
        for i, (xc, w) in enumerate(W):
            if st.k == 'H' and z + h * .7 > low(xc): continue
            if st.lod == 2 and (i + row) % 2: continue
            tall = h * g.uniform(1.15, 1.75); q = Q[int(g.integers(0, len(Q)))].sc(w * 1.14, .34 * g.uniform(.8, 1.35), tall).rot('z', g.uniform(-7, 7)).rot('y', g.uniform(-9, 9) + st.pick(0, g.normal(0, 7), 0)).mv(xc, -.33 + .29 * (z + h / 2) / H + g.normal(0, .022), z + h * .46 + .035 * math.sin(xc * math.pi * 1.5 + row) + g.normal(0, .012)); q.c = stonetint(st, 900 + row * 40 + i, .35, .5, .5, np.ones(3) * g.uniform(.72, 1.12) * np.array(st.pick((1.06, 1, .90), 1, 1)))(q.v, normals(q)); o.append(q)
        z += h * .92; row += 1
    if st.k == 'H':
        for i in range(L3(st, 15, 8, 3)): w = g.uniform(.14, .34); q = Q[i % len(Q)].sc(w * 1.2, w, w).rot('x', g.uniform(-30, 30)).rot('z', g.uniform(0, 360)).mv(g.uniform(-1.75, 1.75), -.42 - abs(g.normal(0, .16)), w * .18); q.c = stonetint(st, 990 + i, .35, .5, .5)(q.v, normals(q)); o.append(q)
    n = int(st.pick(520, 420, 150) * L3(st, 1, .33, .10)); u = g.uniform(-1.98, 1.98, n); v = np.abs(g.normal(0, .10, n)); f = g.random(n) < .22; px = np.stack([u, np.where(f, -.30 + .30 * .8, 0) + .06 + v * (~f), np.where(f, H * .78, H + .02)], 1); o.append(grassblades(st, g, px, st.pick(.24, .26, .24) * g.uniform(.4, 1.2, n), st.pick(.009, .008, .032) * L3(st, 1, 2, 4), .30, .75, 4 if st.lod == 0 else 3, .14, None, g.normal(-np.pi / 2, .9, n))); m = int(st.pick(26, 22, 10) * L3(st, 1, .5, .3)); u = g.uniform(-1.9, 1.9, m); o.append(cards(st, 'grass', np.stack([u, .06 + g.uniform(-.03, .1, m), np.full(m, H - .01)], 1), nz(UP + [0, -.35, 0] + g.normal(0, .15, (m, 3))), np.stack([g.normal(0, .3, m), -np.ones(m), u * 0 + .3], 1), g.uniform(.16, .26, m), tone(st, g, m), g, .35, .1, tap=(1, 1, 1)))
    k = st.pick(5, 7, 3); u = np.linspace(-1.6, 1.6, k) + g.normal(0, .15, k); o.append(ferns(st, np.stack([u, np.full(k, -.34), g.uniform(.05, .5, k)], 1), nz(np.array([0, -1., .8])), g.uniform(.2, .32, k), g, 7) if st.lod < 2 else Part())
    return join(o)
def flowsheet(P, w, xo, m, nx, seed, amp=.03, lift=0., uvs=1., sc=1.):
    """sheet of water along the path P (k,3); u along the flow"""
    k = len(P); T = nz(np.gradient(P, axis=0)); N = nz(np.cross(T, [1., 0, 0])); N = N * np.sign(N[:, 2:3] + N[:, 1:2] * -1 + 1e-9); a = np.linspace(-1, 1, nx); W = np.broadcast_to(w, (k,)); A, I = np.meshgrid(a, np.arange(k), indexing='ij'); L = np.r_[0, np.linalg.norm(np.diff(P, axis=0), axis=1).cumsum()]; X = xo + A * W[I] / 2 * (1 + .08 * np.sin(L[I] * 5 + A * 3 + seed)); r = vnoise(np.stack([X * 3.2, L[I] * .55, X * 0 + seed], -1).reshape(-1, 3), 1., seed, 2).reshape(X.shape) * amp; r = r - (np.abs(A) ** 6) * .05; V = P[I] * [0, 1, 1] + np.stack([X, X * 0, X * 0], -1) + N[I] * (r + lift)[..., None]; U = np.stack([L[I], X], -1) * uvs if m == 'water' else np.stack([(X + 10) * sc, 1 - L[I] * sc * .8], -1); p = grid(V, m, U); return p if (normals(p) * N[I].reshape(-1, 3)).sum() > 0 else p.flip()
@asset('WaterfallMaeKampong', GR, 'น้ำตกแม่กำปอง')
def waterfall(st):
    """four wet steps in the forest, 6 m high, the stream runs to -Y"""
    g = np.random.default_rng(521); s = 521; k = st.pick(.020, .020, .22); zl = np.array([6.0, 4.45, 3.15, 1.60, .06]); yl = np.array([2.15, 1.05, -.10, -1.30]); xl = np.array([.75, -.35, .45, -.30]); wl = np.array([1.40, 1.95, 2.25, 2.90]) * st.pick(1, .62, 1.12); fs = []
    for i in range(4):                                                       # ledges
        z, y = zl[i], yl[i]; hh = (zl[i] - zl[i + 1]) / 2 + .35; fs.append(chunk((xl[i] * .5, y + 1.05, z - hh), (2.75 + .15 * i, 1.12, hh + .10), s + i, 16, k * .7, rotm('z', g.uniform(-5, 5)), .90)); fs.append(F.bx((xl[i], y + .95, z - hh - .04), (wl[i] * .5 + .5, .92, hh), .10))
        for sg in (-1, 1):
            for q in range(2): r = g.uniform(.42, .80); fs.append(chunk((xl[i] + sg * (wl[i] / 2 + .35 + r * .55 + q * .8), y + .28 + .55 * q + g.uniform(-.1, .2), z - .05 - .25 * q + g.uniform(-.1, .22)), (r, r * g.uniform(.75, 1.), r * g.uniform(.65, .95)), s + 20 + i * 7 + q + (sg > 0) * 3, st.pick(9, 9, 12), k, rotm('z', g.uniform(0, 90)), .66))
    for i in range(st.pick(11, 13, 7)): a = np.pi + np.pi * (i + .5) / st.pick(11, 13, 7); r = g.uniform(.20, .62) * st.pick(1, 1, 1.3); fs.append(chunk((math.cos(a) * 2.75, -1.75 + math.sin(a) * 1.55, .02), (r, r * .85, r * .7), s + 60 + i, 11, k, None, .76))
    fs += [chunk((-2.75, 1.9, 2.9), (1.32, 1.75, 3.6), s + 80, st.pick(13, 13, 17), k, None, .70), chunk((-3.35, .3, 1.1), (1.0, 1.4, 1.9), s + 84, 15, k, None, .76), chunk((2.85, 2.0, 2.0), (1.28, 1.65, 2.8), s + 81, st.pick(13, 13, 17), k, None, .70), chunk((-2.6, -1.1, .5), (.95, 1., .95), s + 82, 14, k, None, .74), chunk((2.9, -.2, .7), (1.05, 1.3, 1.15), s + 83, 14, k, None, .74), chunk((3.6, -1.5, .15), (.6, .55, .5), s + 85, 13, k, None, .76)]; rk = [(1, .35, .30), (2, -.55, .36), (3, .50, .40), (3, -.75, .28)]
    for i in range(4): yb = (yl[i - 1] - .10) if i else 3.4; fs.append((F.bx((xl[i], (yl[i] - .6 + yb) / 2, zl[i] + .62), (wl[i] / 2 + .02, (yb - yl[i] + .6) / 2, .70), .10), .10, 'cut')); fs.append((F.bx((xl[i], yl[i] - .62, (zl[i] + zl[i + 1]) / 2 + .35), (wl[i] / 2 + .05, .46, (zl[i] - zl[i + 1]) / 2 + .36), .08), .08, 'cut'))
    fs += [chunk((xl[i] + u * wl[i] / 2, yl[i] + .05, zl[i] - .02), (r, r * 1.1, r * .75), s + 90 + j, 13, k, None, .76) for j, (i, u, r) in enumerate(rk)]
    def tint(v, n):
        c = stonetint(st, s, .75, .4, .6)(v, n); w = np.zeros(len(v))
        for i in range(4): w = np.maximum(w, sstep(.55, .0, np.abs(v[:, 0] - xl[i]) - wl[i] / 2) * (np.abs(v[:, 2] - (zl[i] + zl[i + 1]) / 2) < (zl[i] - zl[i + 1]) / 2 + .25))
        return c * (1 - .45 * w)[:, None]
    p = stone(st, fs, (-4.6, -3.7, -.3), (4.4, 3.8, 7.0), st.pick(.100, .104, .115), s, 'wetrock', st.pick(.060, .062, .085), st.pick(1.1, 1.1, .8), st.pick(.018, .018, .045), st.pick(1.5, 1.5, 0), .55, tint, -.25); o = [p, topmoss(st, p, g, st.pick(420, 380, 80), (.05, .12), seed=s, zmin=.2)]; nx = L3(st, 15, 7, 3)
    for i in range(4):                                                       # water: pool, lip, fall
        yb = (yl[i - 1] - .22) if i else 3.1; z0, z1 = zl[i], zl[i + 1]; drop = z0 - z1; kk = L3(st, 13, 8, 4); t = np.linspace(0, 1, kk); a = np.stack([t * 0, yb + (yl[i] + .02 - yb) * np.linspace(0, 1, L3(st, 8, 4, 2))[:, None][:, 0] if False else np.interp(t, [0, 1], [yb, yl[i] + .04]), np.full(kk, z0 + .0)], 1); vy = st.pick(.30, .12, .34); f = np.stack([t * 0, yl[i] - .02 - vy * t ** .75 - .03, z0 - .015 - (drop + .03) * t ** 1.75], 1); P = np.concatenate([a, f]); w = np.r_[np.linspace(wl[i] * 1.05, wl[i] * .92, kk), wl[i] * np.linspace(.90, 1.12, kk)]; am = np.r_[np.full(kk, .010), np.linspace(.02, .055, kk)]; o.append(flowsheet(P, w, xl[i], 'water', nx, s + i, .03)); fo = flowsheet(P[kk - 2:], w[kk - 2:] * .94, xl[i], 'foam', nx, s + i, .03, .022, sc=.9); o.append(fo.tint(st.pick((.66, .74, .73), (.50, .55, .52), (1, 1, 1))))
        if st.k == 'N' and st.lod == 0: o.append(flowsheet(P[kk:], w[kk:] * .7, xl[i] + .05, 'foam', 9, s + i + 9, .06, .07, sc=1.3))
        m = int(st.pick(26, 9, 14) * L3(st, 1, .5, .2)); u = g.uniform(-.55, .55, m) * wl[i]; yy = f[-1, 1] + g.normal(-.05, .10, m); sz = g.uniform(.16, .38, m) * st.pick(1, .8, 1.3); o.append(foamcards(np.stack([xl[i] + u, yy, np.full(m, z1 + .012) + g.random(m) * .02], 1), nz(np.stack([g.normal(0, .5, m), -np.ones(m), u * 0], 1)), UP, sz * 1.3, g)); o.append(foamcards(np.stack([xl[i] + u, yy + .03, np.full(m, z1 - .03)], 1), nz(np.stack([g.normal(0, .35, m), g.normal(-.35, .2, m), np.ones(m)], 1)), np.stack([g.normal(0, .3, m), -np.ones(m), u * 0 + .2], 1), sz, g))
    n = L3(st, 33, 17, 9); a = np.linspace(0, 2 * np.pi, n); rr = np.array([0, .35, .7, 1.]); R = rr[None] * (1 + .08 * np.sin(3 * a) + .05 * np.sin(5 * a + 1))[:, None]; po = grid(np.stack([np.cos(a)[:, None] * R * 2.75, -2.0 + np.sin(a)[:, None] * R * 1.55, np.full(R.shape, .055)], -1), 'water', np.stack([np.cos(a)[:, None] * R * 2.75, np.sin(a)[:, None] * R * 1.55], -1)); o.append(po if normals(po)[5, 2] > 0 else po.flip())
    q = normals(p); i = np.flatnonzero((q[:, 2] > .55) & (p.v[:, 2] > .5) & (np.min([np.abs(p.v[:, 0] - xl[j]) - wl[j] / 2 for j in range(4)], 0) > .25)); j = g.choice(i, min(len(i), st.pick(30, 20, 12))); o.append(ferns(st, p.v[j], nz(q[j] + UP), g.uniform(.35, .75, len(j)), g, 9)) if st.lod < 2 else None
    if st.k == 'H':
        j = g.choice(i, 26); o += [hang(st, 'beard', p.v[j] + [0, -.10, -.05], np.array([[1., .2, 0]] * 26), g.uniform(.5, 1.3, 26), g, np.ones((26, 3)) * g.uniform(.8, 1.05, (26, 1))), cards(st, 'dead1', p.v[g.choice(i, 120)] + UP * .02, nz(g.normal(0, 1, (120, 3)) * [1, 1, .1]), UP + g.normal(0, .2, (120, 3)), .16, np.ones(3) * .9, g, -.1, -.2, tap=(1, 1, 1))]; b = catmull(np.array([[-1.9, 1.5, 4.9], [-.9, .2, 3.6], [.2, -1., 2.1], [1.2, -2.2, .7], [1.8, -2.9, .05]]), 5); o.append(ptube(b + wander(g, len(b), .10), np.linspace(.16, .06, len(b)), st.n(10, 5), 'bark', np.array((.85, .85, .8)), cap=True))
    return join([q for q in o if q is not None])
def foamcards(p, d, nr, s, g):
    """patches of white water cut out of the foam sheet"""
    n = len(p); Y = nz(d); Z = ortho(np.broadcast_to(nr, (n, 3)) + 1e-4, Y); X = np.cross(Y, Z); b = (np.arange(8) + .5) / 8 * 2 * np.pi; A, B = np.cos(b) * .54, .5 + np.sin(b) * .54; s = np.asarray(s)[:, None, None] * (1 + g.uniform(-.22, .22, (n, 8, 1))); V = p[:, None] + X[:, None] * (A[None, :, None] * s) + Y[:, None] * (B[None, :, None] * s); u = np.floor(g.random((n, 2)) * 3) / 3; U = u[:, None] + np.stack([A + .5, B], 1)[None] * .33; q = np.array([[0, 1, 2, 3], [0, 3, 4, 7], [4, 5, 6, 7]]); f = (q[None] + (np.arange(n) * 8)[:, None, None]).reshape(-1, 4); return Part(V.reshape(-1, 3), f, U[:, q].reshape(-1, 4, 2), mid('foam'), np.ones((8 * n, 3)))
