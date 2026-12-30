"""The city: shopping centre, hospital, university, markets, shophouses, stations, bridges.
Walls are built flat (x across, z up, front looks to -y, y grows into the building) and then set on their place with `edge`, `at` or `bend`."""
import numpy as np, math, os, contextlib
from .geo import *
from . import kit as K, t_city as T
from .assets import asset as _asset
RNG = np.random.default_rng
ar = lambda *a: np.array(a, float)
# ------------------------------------------------------------------ colours
def tc(st, n, s=None, h=None):
    """tint for the three styles; the horror one is the normal colour, greyer and darker, when not given"""
    a = hexc(n)
    if st.k == 'S': return hexc(s or n)
    if st.k == 'H': return hexc(h) if h else (a * .55 + a.mean() * .45) * .80
    return a
CORAL, PLUM, CREAM, GOLD, TEAL, PEACH, NIGHT, ROSE = '#e8694a', '#6b3048', '#f6e7cf', '#d8a23c', '#1f8a86', '#f2c79c', '#3a1a30', '#b8405a'   # teal only for one or two large areas of a building
CALM = {'limewash': 'cityrender', 'paint': 'cityrender', 'plaster': 'cityrender', 'brickwall': 'citybrick', 'concrete': 'citycrete', 'metal': 'cityenamel'}   # large buildings want quieter surfaces than walls seen from a metre away
def asset(name, group, thai, keep=(), plump=0., deep=0.):
    """registers a building; every part is finished here: calm materials, nothing below the ground (deep = how far a foundation may go down), stylish ones swell a little"""
    def d(f):
        def g(st):
            p = settle(f(st)); m = p.m.copy(); v = p.v
            for a, b in CALM.items():
                if a not in keep: m[p.m == mid(a)] = mid(b)
            if st.k == 'S' and plump: z = v[:, 2]; t = np.clip(z / z.max(), 0, 1); s = 1 + plump * (t ** 2 * 1.0 - .55 * np.sin(np.pi * t)); v = np.c_[v[:, :2] * s[:, None], z]
            return p.cp(v=np.c_[v[:, :2], np.maximum(v[:, 2], 0. - deep)], m=m)
        g.__doc__ = f.__doc__; return _asset(name, group, thai)(g)
    return d
def crumble(st, p, zt, d=.6, seed=0, f=.42):
    """horror: breaks bites out of the top of a parapet that ends at zt"""
    if st.k != 'H': return p
    def m(v): n = vnoise(np.c_[v[:, :2], 0 * v[:, 0]] * f, 1., seed, 2) + .5 * vnoise(np.c_[v[:, :2], 0 * v[:, 0]] * f * 5, 1., seed + 1, 2); k = sstep(.10, .34, n); k = np.round(k * 5) / 5; a = zt - d; return np.c_[v[:, :2], np.where(v[:, 2] > a, a + (v[:, 2] - a) * (1 - .92 * k), v[:, 2])]
    q = p.map(m); f = q.f; j = np.where(f < 0, f[:, [2]], f); w = q.v[j]; top = np.abs(w[..., 2] - p.v[j][..., 2]).max(1) > .03
    if len(f) < 3000: dn = np.abs(np.cross(w[:, 1] - w[:, 0], w[:, 2] - w[:, 0])); top |= (p.v[j][..., 2].min(1) > zt - 1.3 * d) & (dn[:, 2] < .3 * np.linalg.norm(dn, axis=1))
    if st.lod > 1 or not top.any(): return q
    w = w[top]; n = np.cross(w[:, 1] - w[:, 0], w[:, 2] - w[:, 0]); tr = f[top][:, 3] < 0; b_ = np.arange(len(w))[:, None] * 4; uv_ = q.uv[top]; e_ = ~tr   # its inner skin, 8 mm behind, cut along the same diagonal
    F_ = np.r_[np.c_[b_ + [[0, 1, 2]], np.full(len(w), -1)], np.c_[b_ + [[0, 2, 3]], np.full(len(w), -1)][e_]]; U_ = np.r_[uv_[:, [0, 1, 2, 2]], uv_[:, [0, 2, 3, 3]][e_]]; m_ = np.broadcast_to(np.asarray(q.m), (len(f),))[top]
    return q + Part((w - nz(n)[:, None] * .008).reshape(-1, 3), F_, U_, np.r_[m_, m_[e_]], q.c[j[top]].reshape(-1, 3) * .8).flip()
def sag(st, p, bay=5., amt=.18, z0=0., z1=3., x0=0., seed=0, ax=0):
    """horror: long level lines hang between their supports, a different amount in every bay"""
    if st.k != 'H': return p
    def m(v): u = (v[:, ax] - x0) / bay; i = np.floor(u).astype(int); r = RNG(seed + 5).random(400)[i % 400]; return v - np.c_[np.zeros((len(v), 2)), amt * (.35 + .8 * r) * np.sin(np.pi * (u - i)) ** 2 * np.clip((v[:, 2] - z0) / (z1 - z0), 0, 1)]
    return p.map(m)
def lean(st, p, a=1.2, seed=0): g = RNG(abs(int(seed)) + 3); return p.rot('x', g.normal() * a).rot('y', g.normal() * a) if st.k == 'H' else p
def weather(st, p, amt=1., seed=0, z0=None, z1=None):
    """vertex tint: tone that drifts over some metres, damp foot, dirt under the top edge. The stylish set only gets a soft gradient"""
    v = p.v; a, b = v[:, 2].min() if z0 is None else z0, v[:, 2].max() if z1 is None else z1; h = v[:, 2] - a
    if st.k == 'S': t = .90 + .10 * np.clip(h / max(b - a, .5), 0, 1); return p.tint(t[:, None] * ar(1, 1, 1) + (1 - t[:, None]) * ar(.10, -.02, .06))
    n = vnoise(v * [.30, .30, .22], 1., seed, 2); s = vnoise(v * [1.1, 1.1, .05], 1., seed + 3, 2); k = st.pick(1, 1.7) if False else st.pick(1., 1.7, 0); foot = np.exp(-(np.maximum(h, 0) / st.pick(.40, .55, 1)) ** 2) if a < .7 else 0 * h; t = 1 + amt * k * (.10 * n - .07 * np.exp(-np.maximum(b - v[:, 2], 0) / 1.2) * (.7 + .9 * s)) - min(amt, 1.2) * st.pick(.20, .46, 0) * foot * (.8 + .5 * s); w = np.clip(vnoise(v * .24, 1., seed + 8, 2), -.6, .6)[:, None] * ar(.05, 0, -.07) * amt; return p.tint(np.clip(t[:, None] + w, .25, 1.2) * (1 - foot[:, None] * st.pick(ar(.0, .01, .05), ar(.05, .0, .07), 0)) if a < .7 else np.clip(t[:, None] + w, .25, 1.2))
# runs of dirt: soft fields of vertex colour laid 4 mm over a wall. Colour, texture place and material are read from the wall itself (settle), so nothing shows where a run ends
_RUN = {}; SOOT, RUST, MOSS = (.80, .82, .84), (.20, .56, .84), (.60, .48, .80)      # how much of red, green and blue a full run takes away
def drip(st, x, z, L, w, m, k=None, seed=0, hue=SOOT, soft=.05, dx=None):
    """streaks on a wall that faces -y: upper ends (x, z), lengths L, widths w. Streaks that touch each other become one sheet, so no strip lies over another. soft = part of the length in which a streak comes in (0.05: starts at an edge; 0.3: starts on the open wall)"""
    x, z, L, w = (np.array(q) for q in np.broadcast_arrays(*(np.asarray(q, float).ravel() for q in (x, z, L, w)))); n0 = len(x); q = L > .10; x, z, L, w = x[q], z[q], L[q], w[q]; n = len(x)
    if not n or st.lod or st.k == 'S': return Part()
    g = RNG(seed + 31); k = np.broadcast_to(st.pick(.40, .60, 0) if k is None else np.clip(np.asarray(k, float).ravel(), 0, 1.4) * st.pick(.66, .70, 0), (n0,))[q] * (.45 + .75 * g.random(n)); w = np.maximum(w * 1.55, .07); mw = (g.random(n) - .5) * .5; ph = g.random(n) * 6.28; a, b, lo = x - w * .62, x + w * .62, z - L
    lab = np.arange(n); H = (a[:, None] < b[None]) & (a[None] < b[:, None]) & (lo[:, None] < z[None]) & (lo[None] < z[:, None])
    while True:
        l2 = np.where(H, lab[None], n).min(1); l2 = l2[l2]
        if (l2 == lab).all(): break
        lab = l2
    o = []
    for c in np.unique(lab):
        i = np.flatnonzero(lab == c); d_ = dx or max(.055, float(np.median(w[i])) * .25); X = np.unique(np.concatenate([x[i] + w[i] * u for u in (-.62, -.3, -.12, .12, .3, .62)])); X = _thin(X, d_); Zt = np.unique(np.concatenate([z[i] - L[i] * u for u in ((0, .05, .25, .6, 1.) if soft < .1 else (0, soft * .6, soft + .1, .65, 1.))])); Z = _thin(Zt, max(.06, (Zt[-1] - Zt[0]) / 7)); xx, zz = [v.ravel()[:, None] for v in np.meshgrid(X, Z, indexing='ij')]
        t = (z[i] - zz) / L[i]; tc_ = np.clip(t, 0, 1); cx = x[i] + w[i] * mw[i] * tc_ * np.sin(ph[i] + 2.2 * tc_); u = np.abs(xx - cx) / (w[i] * (.5 - .20 * tc_)); lat = np.clip(1 - u, 0, 1); lat = lat * (2 - lat) if False else lat; d = 1 - np.prod(1 - np.clip(k[i] * lat * (1 - tc_) ** .9 * np.clip((t + 1e-6) / soft, 0, 1) * (t <= 1), 0, .9) if soft > .1 else 1 - np.clip(k[i] * lat * (1 - tc_) ** .9 * (t > -1e-6), 0, .9), axis=1); nx, nz_ = len(X), len(Z); D = d.reshape(nx, nz_).copy(); D[0] = D[-1] = 0; D[:, 0] = 0
        I, J = np.meshgrid(np.arange(nx - 1), np.arange(nz_ - 1), indexing='ij'); m_ = np.maximum.reduce([D[:-1, :-1], D[1:, :-1], D[1:, 1:], D[:-1, 1:]]) > .02; I, J = I[m_], J[m_]
        if not len(I): continue
        f = np.stack([I * nz_ + J, (I + 1) * nz_ + J, (I + 1) * nz_ + J + 1, I * nz_ + J + 1], 1); u_, inv = np.unique(f, return_inverse=True); V = np.c_[xx.ravel()[u_], np.full(len(u_), -.004), zz.ravel()[u_]]; o.append((V, inv.reshape(-1, 4), D.ravel()[u_]))
    if not o: return Part()
    s = np.cumsum([0] + [len(v) for v, _, _ in o[:-1]]); V = np.concatenate([v for v, _, _ in o]); F = np.concatenate([f + a_ for (_, f, _), a_ in zip(o, s)]); D = np.concatenate([d for _, _, d in o]); id_ = len(_RUN) + 1; _RUN[id_] = (np.asarray(hue, float), D, len(F)); p = Part(V, F, V[F][..., [0, 2]] + [id_ * 1e6, 0], mid(m)); p = p if normals(p)[0, 1] < 0 else p.flip(); return p.tint(1 - D[:, None] * np.asarray(hue, float))
def _thin(a, d):
    """sorted places with nothing nearer than d; the first and the last stay"""
    o = [a[0]]
    for q in a[1:-1]:
        if q - o[-1] >= d and a[-1] - q >= d * .6: o.append(q)
    return np.array(o + [a[-1]]) if len(a) > 1 else a
GROUNDS = ('paint', 'limewash', 'concrete', 'plaster', 'brickwall', 'kadbrick', 'cityrender', 'citycrete', 'citybrick', 'citytile', 'cityrads', 'cityboards')
def settle(p, off=.0035):
    """lays all runs of dirt on the wall under them: colour, texture place and material come from that wall; what hangs beside it is cut away"""
    if not len(p.f): return p
    mk_ = p.uv[:, 0, 0] > 5e5
    if not mk_.any(): return p
    F = p.f[mk_]; ids = np.round(p.uv[mk_][:, 0, 0] / 1e6 - 1e-4).astype(int); base = p.cp(f=p.f[~mk_], uv=p.uv[~mk_], m=np.asarray(p.m)[~mk_]); q = np.where(base.f < 0, base.f[:, [2]], base.f); P = base.v[q]; N = np.cross(P[:, 2] - P[:, 0], P[:, 3] - P[:, 1]); t = base.f[:, 3] < 0; N[t] = np.cross(P[t, 1] - P[t, 0], P[t, 2] - P[t, 0]); A = np.linalg.norm(N, axis=1); own = {int(a) for a in np.unique(np.asarray(p.m)[mk_])} | {mid(a) for a in GROUNDS if a in MATS}; ok = (A > .008) & np.isin(base.m, list(own)); N = N / np.maximum(A, 1e-12)[:, None]; bi = np.flatnonzero(ok)
    V, D, Hu, R, Nv = [], [], [], [], []; i = 0; nv = 0                          # blocks: every run is a row of faces that lie together
    while i < len(F):
        hue, d, nf = _RUN[ids[i]]; f = F[i:i + nf]; a = f.min(); f = f - a; v = p.v[a:a + len(d)]; e = np.cross(v[f[:, 2]] - v[f[:, 0]], v[f[:, 3]] - v[f[:, 1]]); nn = np.zeros((len(v), 3)); [np.add.at(nn, f[:, c], e) for c in range(4)]; V.append(v); D.append(d); Hu.append(np.broadcast_to(hue, v.shape)); Nv.append(nz(nn)); R.append(f + nv); nv += len(v); i += nf
    V, D, Hu, Nv, R = (np.concatenate(a) for a in (V, D, Hu, Nv, R)); C = .8; org = V.min(0) - 2; cv = np.floor((V - org) / C).astype(np.int64); M = cv.max(0) + 3; kv = (cv[:, 0] * M[1] + cv[:, 1]) * M[2] + cv[:, 2]; so = np.argsort(kv, kind='stable'); ks = kv[so]; uk = np.unique(ks); best = np.full(len(V), -9.); src = np.full(len(V), -1); bar = np.zeros((len(V), 4)); quad = np.zeros(len(V), bool)
    lo = np.clip(np.floor((P[bi].min(1) - .06 - org) / C), 0, M - 1).astype(np.int64); hi = np.clip(np.floor((P[bi].max(1) + .06 - org) / C), -1, M - 1).astype(np.int64); sz = np.maximum(hi - lo + 1, 0); cnt = sz.prod(1); bi, lo, sz, cnt = bi[cnt > 0], lo[cnt > 0], sz[cnt > 0], cnt[cnt > 0]
    for s0 in range(0, len(bi), 20000):
        b_, l_, z_, n_ = bi[s0:s0 + 20000], lo[s0:s0 + 20000], sz[s0:s0 + 20000], cnt[s0:s0 + 20000]; r = np.repeat(np.arange(len(b_)), n_); j = np.arange(n_.sum()) - np.repeat(np.r_[0, n_.cumsum()[:-1]], n_); c2 = j % z_[r, 2]; c1 = j // z_[r, 2] % z_[r, 1]; c0 = j // (z_[r, 2] * z_[r, 1]); key = ((l_[r, 0] + c0) * M[1] + l_[r, 1] + c1) * M[2] + l_[r, 2] + c2; w = np.searchsorted(uk, key); w[w >= len(uk)] = 0; h = uk[w] == key; r, key = r[h], key[h]; a, e = np.searchsorted(ks, key, 'left'), np.searchsorted(ks, key, 'right')
        for y in range(0, len(r), 4000):
            a_, e_, r_ = a[y:y + 4000], e[y:y + 4000], r[y:y + 4000]; m = e_ - a_; vi = so[np.arange(m.sum()) - np.repeat(np.r_[0, m.cumsum()[:-1]], m) + np.repeat(a_, m)]; fi = b_[np.repeat(r_, m)]; X = V[vi]; dist = ((X - P[fi, 0]) * N[fi]).sum(1); g = (np.abs(dist) < .055) & ((Nv[vi] * N[fi]).sum(1) > .9); vi, fi, X, dist = vi[g], fi[g], X[g], dist[g]
            if not len(vi): continue
            for tr in ((0, 1, 2), (0, 2, 3)):
                A_, B_, C_ = (P[fi, c] for c in tr); n = np.cross(B_ - A_, C_ - A_); aa = (n * n).sum(1); g = aa > 1e-12; X2 = X - dist[:, None] * N[fi]; w1 = (np.cross(X2 - A_, C_ - A_) * n).sum(1) / np.maximum(aa, 1e-12); w2 = (np.cross(B_ - A_, X2 - A_) * n).sum(1) / np.maximum(aa, 1e-12); g &= (w1 > -2e-3) & (w2 > -2e-3) & (w1 + w2 < 1.002); g = np.flatnonzero(g)
                if not len(g): continue
                g = g[np.argsort(-dist[g], kind='stable')]; v_, f_, h_ = vi[g], fi[g], -dist[g]; better = h_ > best[v_] + 1e-6; v_, f_, h_, g = v_[better], f_[better], h_[better], g[better]; best[v_] = h_; ok_ = best[v_] == h_; v_, f_, g = v_[ok_], f_[ok_], g[ok_]; W = np.zeros((len(g), 4)); W[:, tr[0]] = 1 - w1[g] - w2[g]; W[:, tr[1]] = w1[g]; W[:, tr[2]] = w2[g]; src[v_] = f_; bar[v_] = W
    hit = src >= 0; s = np.maximum(src, 0); col = np.einsum('nk,nkc->nc', bar, base.c[q[s]]) * (1 - D[:, None] * Hu); uv = np.einsum('nk,nkc->nc', bar, base.uv[s]); pos = V + N[s] * (best + off)[:, None]; pos[~hit] = V[~hit]; keep = hit[R].all(1); R = R[keep]
    if not len(R): return base
    U = uv[R]; M_ = base.m[s[R]]; bad = (M_ != M_[:, :1]).any(1) | (np.abs(U - U[:, :1]).max((1, 2)) > 4.); R, U, M_ = R[~bad], U[~bad], M_[~bad]; u_, inv = np.unique(R, return_inverse=True); return join([base, Part(pos[u_], inv.reshape(-1, 4), U, M_[:, 0], col[u_])])
def _drip_old(st, x, z, L, w, m, k=None, seed=0):
    """first version, hard strips (kept for comparison)"""
    x, z, L, w = np.broadcast_arrays(*(np.asarray(q, float).ravel() for q in (x, z, L, w))); q = L > .15; x, z, L, w = x[q], z[q], L[q], w[q]; n = len(x)
    if not n or st.lod or st.k == 'S': return Part()
    g = RNG(seed + 31); k = (st.pick(.30, .55, 0) if k is None else k) * (.55 + .6 * g.random(n)); X = np.stack([x - w / 2, x + (g.random(n) - .5) * w * .3, x + w / 2], 1); Z = np.stack([z, z - .35 * L, z - L], 1); V = np.stack([np.stack([X[:, i] + (0 if j == 0 else (X[:, 1] - X[:, i]) * .35 * j / 2), np.full(n, -.004), Z[:, j]], 1) for i in range(3) for j in range(3)], 1).reshape(-1, 3); f = np.array([[i * 3 + j + 1, (i + 1) * 3 + j + 1, (i + 1) * 3 + j, i * 3 + j][::-1] for i in range(2) for j in range(2)]); f = (f[None] + np.arange(n)[:, None, None] * 9).reshape(-1, 4); d = np.zeros((n, 9)); d[:, 3] = k; d[:, 4] = k * .62; d[:, 0] = d[:, 6] = k * .12; c = 1 - d.reshape(-1)[:, None] * st.pick(ar(.92, .95, 1), ar(1, .93, 1), ar(1, 1, 1)); p = Part(V, f, V[f][..., [0, 2]], mid(m)); p = p if normals(p)[4, 1] < 0 else p.flip(); return p.tint(c)
RUNS = ('paint', 'limewash', 'concrete', 'plaster', 'brickwall')
# ------------------------------------------------------------------ many boxes, beams and rods at once
_TB = {}
def _tb(ch):
    if ch not in _TB:
        if ch: q = box(1, 1, 1, .2, 'teak'); sg, inn = np.sign(q.v), np.abs(q.v) < .45
        else:
            V, F = [], []
            for a in range(3):
                for s in (-1, 1):
                    o, w = (a + 1) % 3, (a + 2) % 3; c = []
                    for u, t in ((-1, -1), (1, -1), (1, 1), (-1, 1)): e = [0] * 3; e[a] = s; e[o] = u; e[w] = t; c.append(e)
                    F.append(range(len(V), len(V) + 4)); V += c if s > 0 else c[::-1]
            q = Part(np.array(V, float) / 2, np.array([list(f) for f in F])); sg, inn = np.sign(q.v), np.zeros(q.v.shape, bool)
        i = np.where(q.f < 0, q.f[:, [2]], q.f); P = q.v[i]; N = np.abs(np.cross(P[:, 2] - P[:, 0], P[:, 3] - P[:, 1]) + .01 * np.cross(P[:, 1] - P[:, 0], P[:, 2] - P[:, 0])); _TB[ch] = (sg, inn, q.f, N.argmax(1), i)
    return _TB[ch]
def _t(tint, n): t = np.ones(3) if tint is None else hexc(tint) if isinstance(tint, str) else np.asarray(tint, float); return np.broadcast_to(t.reshape(-1, 3), (n, 3))
def boxes(C, S, c=0., m='metal', tint=None, R=None, grain=None, rnd=1., seed=5):
    """n boxes: centres, sizes, one chamfer width; R (n,3,3) turns each about its centre. grain=0 keeps bricks level and rnd=0 keeps the picture running from box to box"""
    C = np.asarray(C, float).reshape(-1, 3); n = len(C)
    if not n: return Part()
    S = np.broadcast_to(np.asarray(S, float), (n, 3)); c = 0. if K.LOD[0] else c; sg, inn, f, ax, i = _tb(c > 0); L = sg[None] * (S[:, None] / 2 - np.minimum(c, S.min(1) * .4)[:, None, None] * inn[None]); V = L if R is None else np.einsum('nij,nvj->nvi', np.broadcast_to(R, (n, 3, 3)), L); V = V + C[:, None]; P = (L + (C[:, None] if rnd == 0 else 0))[:, i]; uv = np.zeros((n, len(f), 4, 2))
    for a in range(3):
        k = ax == a; o, w = [x for x in range(3) if x != a]; sw = (S[:, w] > S[:, o] if grain is None else np.full(n, grain == w))[:, None, None]; u, t = P[:, k][..., o], P[:, k][..., w]; uv[:, k] = np.stack([np.where(sw, t, u), np.where(sw, u, t)], -1)
    if rnd: uv = uv + RNG(seed).random((n, 1, 1, 2)) * 3 * rnd
    nv = V.shape[1]; F = np.where(f[None] < 0, -1, f[None] + np.arange(n)[:, None, None] * nv); return Part(V.reshape(-1, 3), F.reshape(-1, 4), uv.reshape(-1, 4, 2), mid(m), np.repeat(_t(tint, n), nv, 0).copy())
def bars(H, y, d, c=0., m='metal', tint=None, **k):
    """boxes given by their front rectangles (x0, z0, x1, z1), front at y, depth d"""
    H = np.asarray(H, float).reshape(-1, 4); y, d = np.broadcast_to(np.asarray(y, float), len(H)), np.broadcast_to(np.asarray(d, float), len(H)); return boxes(np.c_[(H[:, 0] + H[:, 2]) / 2, y + d / 2, (H[:, 1] + H[:, 3]) / 2], np.c_[H[:, 2] - H[:, 0], d, H[:, 3] - H[:, 1]], c, m, tint, **k)
def fr3(A, B, up=(0, 0, 1)):
    z = nz(B - A); u = np.broadcast_to(np.asarray(up, float), z.shape).copy(); q = np.abs((z * nz(u)).sum(1)) > .995; u[q] = (0, 1, 0); x = nz(np.cross(u, z)); return np.stack([x, np.cross(z, x), z], -1)
def beams(A, B, w, h, c=0., m='metal', tint=None, up=(0, 0, 1), **k):
    A, B = np.broadcast_arrays(np.asarray(A, float).reshape(-1, 3), np.asarray(B, float).reshape(-1, 3)); L = np.linalg.norm(B - A, axis=1); return boxes((A + B) / 2, np.c_[np.broadcast_to(w, len(L)), np.broadcast_to(h, len(L)), L], c, m, tint, fr3(A, B, up), **{'grain': 2, **k})
def rods(A, B, r, n=8, m='metal', tint=None, cap=True, r1=None):
    """round bars"""
    A, B = np.broadcast_arrays(np.asarray(A, float).reshape(-1, 3), np.asarray(B, float).reshape(-1, 3)); k = len(A)
    if not k: return Part()
    n = max(4, int(n / (1, 1.5, 2)[K.LOD[0]])); a = 2 * np.pi * np.arange(n) / n; R = fr3(A, B); r = np.broadcast_to(r, k); r1 = r if r1 is None else np.broadcast_to(r1, k); q = R[:, None, :, 0] * np.cos(a)[None, :, None] + R[:, None, :, 1] * np.sin(a)[None, :, None]; V0, V1 = A[:, None] + q * r[:, None, None], B[:, None] + q * r1[:, None, None]; V = np.concatenate([V0, V1] + ([V0, V1] if cap else []), 1); i = np.arange(n); j = (i + 1) % n; F = [np.stack([i, j, j + n, i + n], 1)]; L = np.linalg.norm(B - A, axis=1); per = 2 * np.pi * r.max()
    U = [np.stack([np.stack([np.zeros(n), i / n * per], 1), np.stack([np.zeros(n), (i + 1) / n * per], 1), np.stack([np.ones(n), (i + 1) / n * per], 1), np.stack([np.ones(n), i / n * per], 1)], 1)]
    if cap:
        for b, fl in ((2 * n, 1), (3 * n, 0)): t = np.stack([np.zeros(n - 2, int), np.arange(1, n - 1), np.arange(2, n), np.full(n - 2, -1)], 1); t = t[:, [0, 2, 1, 3]] if fl else t; F.append(np.where(t < 0, -1, t + b)); U.append(np.zeros((n - 2, 4, 2)))
    F, U = np.concatenate(F), np.concatenate(U); uv = np.broadcast_to(U, (k,) + U.shape).copy(); uv[:, :n, :, 0] *= L[:, None, None]; nv = V.shape[1]; return Part(V.reshape(-1, 3), np.where(F[None] < 0, -1, F[None] + np.arange(k)[:, None, None] * nv).reshape(-1, 4), uv.reshape(-1, 4, 2), mid(m), np.repeat(_t(tint, k), nv, 0).copy())
def quads(Q, m='plaster', uv=None, tint=None):
    """loose flat faces (n,4,3), counter-clockwise from the front"""
    Q = np.asarray(Q, float).reshape(-1, 4, 3); n = len(Q)
    if not n: return Part()
    p = Part(Q.reshape(-1, 3), np.arange(n * 4).reshape(-1, 4), None, mid(m), np.repeat(_t(tint, n), 4, 0).copy()); return p.cp(uv=np.asarray(uv, float)) if uv is not None else wuv(p)
def wuv(p, o=(0, 0)):
    """level wall uv: u across, v up"""
    i = np.where(p.f < 0, p.f[:, [2]], p.f); P = p.v[i]; a = np.abs(np.cross(P[:, 2] - P[:, 0], P[:, 3] - P[:, 1]) + .01 * np.cross(P[:, 1] - P[:, 0], P[:, 2] - P[:, 0])).argmax(1)[:, None]; return p.cp(uv=np.stack([np.where(a == 0, P[..., 1], P[..., 0]), np.where(a == 2, P[..., 1], P[..., 2])], -1) + o)
def rq(H, y): H = np.asarray(H, float).reshape(-1, 4); y = np.broadcast_to(y, len(H)); return np.stack([np.stack([a, y, b], 1) for a, b in ((H[:, 0], H[:, 1]), (H[:, 2], H[:, 1]), (H[:, 2], H[:, 3]), (H[:, 0], H[:, 3]))], 1)
def cuv(R, flip=None):
    """uv of sheet cells (u0, v0, u1, v1) for quads that run bottom left, bottom right, top right, top left"""
    R = np.asarray(R, float).reshape(-1, 4); a, b = R[:, 0], R[:, 2]
    if flip is not None: a, b = np.where(flip, b, a), np.where(flip, a, b)
    return np.stack([np.stack([a, R[:, 1]], 1), np.stack([b, R[:, 1]], 1), np.stack([b, R[:, 3]], 1), np.stack([a, R[:, 3]], 1)], 1)
# ------------------------------------------------------------------ setting parts in place
def at(p, x=0, y=0, z=0, rz=0): return (p.rot('z', rz) if rz else p).mv(x, y, z)
def edge(p, a, b, z=0.):
    """wall piece with x from 0 on the plan line a -> b (outside on the right hand)"""
    a, b = np.asarray(a, float), np.asarray(b, float); return p.rot('z', math.degrees(math.atan2(b[1] - a[1], b[0] - a[0]))).mv(a[0], a[1], z)
def bend(p, R):
    """turns a flat front into an arc whose centre lies in front of it (R > 0, concave) or behind it (R < 0)"""
    t = p.v[:, 0] / R; r = R + p.v[:, 1]; return p.cp(v=np.stack([r * np.sin(t), r * np.cos(t) - R, p.v[:, 2]], 1))
def steps_(a, s):
    """sorted cuts with no gap wider than s"""
    a = np.unique(np.round(a, 4)); o = []
    for x, y in zip(a[:-1], a[1:]): o.append(np.linspace(x, y, max(1, math.ceil((y - x) / s - 1e-6)) + 1)[:-1])
    return np.r_[np.concatenate(o), a[-1:]] if o else a
def wall(st, w, h, H=(), m='paint', d=.18, tint=None, seg=2.4, x0=0., z0=0., dirt=1., seed=0, bottom=True, rm=None, back=0.):
    """front face with openings H (x0, z0, x1, z1) and their reveals, d deep. back > 0 adds the ends and the top of a wall that thick"""
    H = np.asarray(H, float).reshape(-1, 4); seg = seg * (1, 2.5, 9)[st.lod]; X, Z = steps_(np.r_[x0, x0 + w, H[:, 0], H[:, 2]], seg), steps_(np.r_[z0, z0 + h, H[:, 1], H[:, 3], [z0 + min(.5, h * .2), z0 + h - min(.9, h * .25)] if not st.lod else []], seg); xc, zc = (X[1:] + X[:-1]) / 2, (Z[1:] + Z[:-1]) / 2; k = np.ones((len(xc), len(zc)), bool)
    for a, b, c, e in H: k &= ~((xc > a) & (xc < c))[:, None] | ~((zc > b) & (zc < e))[None]
    i, j = np.nonzero(k); q = len(Z); V = np.stack(np.broadcast_arrays(X[:, None], 0., Z[None]), -1).reshape(-1, 3); f = np.stack([i * q + j, (i + 1) * q + j, (i + 1) * q + j + 1, i * q + j + 1], 1); u, inv = np.unique(f, return_inverse=True); p = Part(V[u], inv.reshape(-1, 4), V[f][..., [0, 2]], mid(m)); o = [p]
    if len(H):
        a, b, c, e = H.T; O, D = np.zeros(len(H)), np.full(len(H), d); s = lambda *t: np.stack([np.stack(x, 1) for x in t], 1); Q = [s((a, O, b), (a, D, b), (a, D, e), (a, O, e)), s((c, D, b), (c, O, b), (c, O, e), (c, D, e)), s((a, D, e), (c, D, e), (c, O, e), (a, O, e))]; n = b > z0 + .01
        if bottom and n.any(): Q.append(s((a, O, b), (c, O, b), (c, D, b), (a, D, b))[n])
        o.append(quads(np.concatenate(Q), rm or m).tint((.88, .87, .86)))
    if back: A, B, C_, D_ = [x0, 0], [x0, back], [x0 + w, 0], [x0 + w, back]; e, t = [z0], [z0 + h]; o.append(quads([[B + e, A + e, A + t, B + t], [C_ + e, D_ + e, D_ + t, C_ + t], [A + t, C_ + t, D_ + t, B + t]], m))
    if dirt and not st.lod and st.k != 'S' and m in RUNS and w * h > 2:
        g = RNG(seed + int(w * 7) + 50); n = int(min(w / st.pick(1.5, .75, 1) * min(dirt, 1.5), 70)); x = np.r_[x0 + .15 + g.random(n) * (w - .3)]; zt = np.full(n, z0 + h); L = np.minimum(h * .8, st.pick(.35, .5, 0) + g.random(n) ** 2 * st.pick(1.3, 2.6, 0)); W = .10 + .22 * g.random(n)
        s_ = H[H[:, 1] > z0 + .35][:60]
        if len(s_): e = np.where(g.random((len(s_), 2)) < st.pick(.55, .85, 0), 1, 0).astype(bool); q = np.stack([s_[:, 0] + .03, s_[:, 2] - .03], 1)[e]; x = np.r_[x, q]; zt = np.r_[zt, np.stack([s_[:, 1], s_[:, 1]], 1)[e] - .02]; L = np.r_[L, st.pick(.25, .4, 0) + g.random(len(q)) * st.pick(.6, 1.3, 0)]; W = np.r_[W, .09 + .12 * g.random(len(q))]
        if len(H): U = (x[:, None] > H[:, 0] - W[:, None] / 2) & (x[:, None] < H[:, 2] + W[:, None] / 2) & (H[:, 1] < zt[:, None] - .06); L = np.minimum(L, (zt[:, None] - np.where(U, H[:, 3], -99)).min(1) - .03)
        o.append(drip(st, x, zt, np.minimum(L, zt - z0 - .02), W, m, seed=seed))
    p = join(o); p = p.tint(tint) if tint is not None else p; return settle(weather(st, p, dirt, seed) if dirt else p)
# ------------------------------------------------------------------ windows
def shards(H, y, g, m='glass'):
    """what is left of broken panes: ragged triangles round the edge"""
    o = []
    for a, b, c, e in H:
        w, h = c - a, e - b; n = max(3, int((w + h) / .22)); t = np.sort(g.random(n)) * 4
        for i in range(n):
            if g.random() < .3: continue
            s = int(t[i]) % 4; f = t[i] % 1; L = .12 + g.random() * .30; q = [(a + f * w, b), (c, b + f * h), (a + f * w, e), (a, b + f * h)][s]; dv = [(0, 1), (-1, 0), (0, -1), (1, 0)][s]; tw = .05 + g.random() * .12; p, r = ([np.clip(q[0] - tw, a, c), q[1]], [np.clip(q[0] + tw, a, c), q[1]]) if s % 2 == 0 else ([q[0], np.clip(q[1] - tw, b, e)], [q[0], np.clip(q[1] + tw, b, e)]); tip = [np.clip(q[0] + dv[0] * L * min(1, w) + (g.random() - .5) * .1, a, c), np.clip(q[1] + dv[1] * L * min(1, h) + (g.random() - .5) * .1, b, e)]; o.append([p, r, tip])
    if not o: return Part()
    P = np.array(o); V = np.stack([P[..., 0], np.full(P.shape[:2], y), P[..., 1]], -1).reshape(-1, 3); k = np.arange(len(V)).reshape(-1, 3); d = np.cross(V[k[:, 1]] - V[k[:, 0]], V[k[:, 2]] - V[k[:, 0]])[:, 1]; k[d > 0] = k[d > 0][:, ::-1]; A = np.abs(d) > 1e-5; k = k[A]; return wuv(Part(V, np.c_[k, np.full(len(k), -1)], None, mid(m)))
def rooms(H, y, d=.9, tint=(.10, .10, .11), m='plaster', lite=None):
    """dark boxes behind openings, seen from the front"""
    H = np.asarray(H, float).reshape(-1, 4)
    if not len(H): return Part()
    a, b, c, e = H.T; O, D = np.broadcast_to(y, len(H)).astype(float), np.broadcast_to(y, len(H)) + d; s = lambda *t: np.stack([np.stack(x, 1) for x in t], 1); Q = [s((a, O, b), (a, D, b), (a, D, e), (a, O, e)), s((c, D, b), (c, O, b), (c, O, e), (c, D, e)), s((a, D, e), (c, D, e), (c, O, e), (a, O, e)), s((a, O, b), (c, O, b), (c, D, b), (a, D, b)), s((a, D, b), (c, D, b), (c, D, e), (a, D, e))]; n = len(H); return quads(np.concatenate(Q), m, None, np.repeat(ar(.9, .9, 1.25, 1.0, .65), n)[:, None] * _t(tint, 1))
MIX = dict(home=('curtain', 'curtain', 'blind', 'dark', 'dark'), office=('blind', 'office', 'dark', 'dark', 'curtain'), ward=('curtain', 'curtain', 'office', 'dark', 'blind'), empty=('dark', 'dark', 'dark', 'curtain', 'blind'), shop=('shop',))
def wins(st, H, y=.12, nx=2, tz=(), fw=.05, fd=.05, m='metal', tint=None, kind='home', lit=(), glow='glow', broken=None, seed=0, open_=0., board=0., c=0., bar=0, gl=1.):
    """glazing of the openings H (x0, z0, x1, z1): frame, nx lights side by side, transoms at the fractions tz, sliding lights set back in turn, views from the room sheet.
    lit = numbers of the openings with a lamp behind; broken = share of panes missing (default by style); board = share nailed shut; bar = window bars per metre"""
    H = np.asarray(H, float).reshape(-1, 4); n = len(H); g = RNG(seed + 77)
    if not n: return Part()
    tint = tc(st, '#d9d8d0', CREAM) if tint is None else tint; broken = st.pick(0, .22, 0) if broken is None else broken; kind = MIX['empty'] if st.k == 'H' and kind != 'shop' else MIX[kind]; fw = fw * st.pick(1, 1, 1.5); nx = np.broadcast_to(nx, n); o, B = [], []; full = st.lod < 2
    a, b, c_, e = H.T
    if full: B += [H * [1, 1, 0, 1] + np.c_[np.zeros((n, 2)), a + fw, np.zeros(n)], H * [0, 1, 1, 1] + np.c_[c_ - fw, np.zeros((n, 3))], np.c_[a + fw, b, c_ - fw, b + fw], np.c_[a + fw, e - fw, c_ - fw, e]]
    P, Cc, Yy = [], [], []; bd = g.random(n) < board; litset = set(lit); Pl = []; Bk = []
    for i in range(n):
        zz = np.r_[b[i] + fw * .5, b[i] + (e[i] - b[i]) * np.asarray(tz, float), e[i] - fw * .5]; xx = np.linspace(a[i] + fw * .5, c_[i] - fw * .5, nx[i] + 1); cl = T.cell(g.choice(T.ROOM[g.choice(kind)])); fl = g.random() < .5
        if full:
            if nx[i] > 1: B.append(np.c_[xx[1:-1] - fw * .4, np.full((nx[i] - 1, 1), b[i] + fw), xx[1:-1] + fw * .4, np.full((nx[i] - 1, 1), e[i] - fw)])
            for z in zz[1:-1]: B.append([[a[i] + fw, z - fw * .4, c_[i] - fw, z + fw * .4]])
        for q in range(nx[i]):
            for r in range(len(zz) - 1):
                R = [xx[q], zz[r], xx[q + 1], zz[r + 1]]
                if i in litset: Pl.append(R); continue
                if broken and g.random() < broken and not st.lod: Bk.append(R); continue
                w, h = cl[2] - cl[0], cl[3] - cl[1]; k0, k1 = (q / nx[i], (q + 1) / nx[i]) if nx[i] < 5 else (0, 1)
                if nx[i] >= 5: cl = T.cell(g.choice(T.ROOM[g.choice(kind)])); fl = g.random() < .5
                k0, k1 = (1 - k0, 1 - k1) if fl else (k0, k1); f0, f1 = (zz[r] - b[i]) / (e[i] - b[i]), (zz[r + 1] - b[i]) / (e[i] - b[i]); P.append(R); Cc.append([cl[0] + w * k0, cl[1] + h * f0, cl[0] + w * k1, cl[1] + h * f1]); Yy.append(y + fd * (.35 + .35 * (q % 2)))
    if full: o.append(bars(np.concatenate(B), y, fd, c, m, tint))
    if P:
        Q = rq(P, np.array(Yy)); Q[..., 1] += g.normal(size=Q.shape[:2]) * st.pick(.0022, .004, .001); o.append(quads(Q, 'cityroom', cuv(Cc), np.clip(.92 + .16 * g.random(len(P)), 0, 1.1)[:, None] * np.ones(3) * gl))
    if Pl:
        U = np.array(Pl); w, h = U[:, 2] - U[:, 0], U[:, 3] - U[:, 1]; k = g.random(len(U))
        if st.k == 'H':                                                        # a sick lamp behind torn blinds
            i0 = int(g.integers(max(1, len(U) - 1))); o.append(quads(rq(U, y + fd * .95), 'cityroom', cuv([T.cell(14)] * len(U)), ar(1.1, 1.15, .9))); o.append(quads(rq(U[i0:i0 + 2], y + fd * .9), glow)); zz = np.concatenate([np.c_[np.full(len(z), i), z] for i in range(len(U)) for z in [np.arange(U[i, 1] + .03, U[i, 3], .075)]]); zz = zz[(g.random(len(zz)) > .16) & (np.sin(zz[:, 1] * 5 + zz[:, 0] * 2.1) < .93)]; i = zz[:, 0].astype(int); o.append(boxes(np.c_[(U[i, 0] + U[i, 2]) / 2, np.full(len(i), y + fd * .6), zz[:, 1]], np.c_[w[i] - .04, np.full(len(i), .004), np.full(len(i), .056)], 0, 'metal', (.22, .22, .19), rots('y', g.normal(size=len(i)) * 1.6)))
        else:
            cl = np.array([T.cell(g.choice(T.ROOM['lit'])) for _ in U]); o.append(quads(rq(U, y + fd * .6), 'cityroom', cuv(cl, k < .5), ar(1.12, 1.08, 1.0))); m = U[:, 1] > np.repeat(0, len(U)); q = np.c_[U[:, 0] + w * .22, U[:, 3] - h * .16, U[:, 2] - w * .22, U[:, 3] - h * .16 + np.minimum(.05, h * .05)]; o.append(quads(rq(q[::2], y + fd * .55), glow))
    if Bk: o += [shards(Bk, y + fd * .5, g), rooms(Bk, y + fd * .6, 1.1, (.06, .06, .06))]
    if bar and full: X = np.concatenate([np.c_[np.linspace(a[i], c_[i], max(3, int((c_[i] - a[i]) * bar)) + 1)[1:-1], np.full((max(3, int((c_[i] - a[i]) * bar)) - 1, 1), i)] for i in range(n)]); j = X[:, 1].astype(int); o.append(beams(np.c_[X[:, 0], np.full(len(X), y - .06), b[j]], np.c_[X[:, 0], np.full(len(X), y - .06), e[j]], .014, .014, 0, 'metal', tc(st, '#e8e6dc', GOLD)))
    if bd.any() and full:
        q = H[bd]; k = st.pick(3, 4, 3); zf = (np.arange(k) + .5) / k; C = np.concatenate([np.c_[np.full(k, (u[0] + u[2]) / 2), np.full(k, y - .03), u[1] + (u[3] - u[1]) * (zf + g.normal(size=k) * .03)] for u in q]); S = np.concatenate([np.c_[np.full(k, u[2] - u[0] + .14) * (1 + .06 * g.random(k)), np.full(k, .028), np.full(k, .17)] for u in q]); o.append(boxes(C, S, .004, 'teak', st.tints(len(C), .3, .06), rots('y', g.normal(size=len(C)) * 5)))
    return join(o)
def curtains(H, y, tint, m='cloth', n=7):
    """folded cloth in front of a lamp"""
    H = np.asarray(H, float).reshape(-1, 4); t = np.linspace(0, 1, n); X = H[:, :1] + (H[:, 2:3] - H[:, :1]) * t; Y = np.broadcast_to(y + .012 * (np.arange(n) % 2) - .012, X.shape); P = np.stack([np.stack([X, Y, np.broadcast_to(H[:, k:k + 1], X.shape)], -1) for k in (1, 3)], 1); Q = np.stack([P[:, 0, :-1], P[:, 0, 1:], P[:, 1, 1:], P[:, 1, :-1]], 2).reshape(-1, 4, 3); return quads(Q, m, None, _t(tint, 1) * np.tile(np.where(np.arange(n - 1) % 2, .8, 1.), len(H))[:, None])
def sills(st, H, m='paint', tint=None, over=.08, out=.07, t=.06, lintel=False, c=.012):
    """window sills with a drip edge, and hoods over the windows if wanted"""
    H = np.asarray(H, float).reshape(-1, 4); t = t * st.pick(1, 1, 1.5); o = [bars(np.c_[H[:, 0] - over, H[:, 1] - t, H[:, 2] + over, H[:, 1]], -out, out + .10, c * st.bev, m, tint)]
    if lintel: o.append(bars(np.c_[H[:, 0] - over * 1.5, H[:, 3] + .02, H[:, 2] + over * 1.5, H[:, 3] + .02 + t * 1.2], -lintel, lintel + .05, c * st.bev, m, tint))
    return join(o)
def shutters(st, H, y=-.04, tint=None, m='metal', n=2, seed=0, op=.6, slats=True):
    """pairs of louvred wooden shutters; a random share stands open, at different angles"""
    g = RNG(seed + 5); o = []; tint = tc(st, '#5c7d70', TEAL) if tint is None else tint; sp = .055 * st.pick(1, 1, 2.2) * (1, 3, 9)[st.lod]
    for a, b, c, e in np.asarray(H, float).reshape(-1, 4):
        w, h = (c - a) / 2, e - b; f = .055 * st.pick(1, 1, 1.3)
        lf = [bars([[0, 0, f, h], [w - f, 0, w, h], [f, 0, w - f, f], [f, h - f, w - f, h], [f, h * .48, w - f, h * .48 + f]], 0, .035, .004 * st.bev, m, _t(tint, 1) * (.85 + .3 * g.random()))]
        if slats:
            k = max(2, int((h - 2 * f) / sp)); z = f + (np.arange(k) + .5) / k * (h - 2 * f); lost = g.random(k) < st.pick(0, .13, 0); z = z[~lost]; lf.append(boxes(np.c_[np.full(len(z), w / 2), np.full(len(z), .018), z], ar(w - 2 * f, .008, sp * 1.05), 0, m, _t(tint, 1) * .9, rots('x', np.full(len(z), -38.))))
        lf = join(lf)
        for s in (0, 1):
            if g.random() < st.pick(0, .13, 0): continue
            an = 0 if g.random() > op else st.pick(168, 150, 172) - g.random() * st.pick(10, 70, 4); q = lf if s == 0 else lf.sc(-1, 1, 1); q = q.mv(0, -.035, 0).rot('z', -an if s == 0 else an); dr = g.normal() * st.pick(0, 2.5, 0); o.append(q.rot('y', dr).mv(a if s == 0 else c, y, b))
    return join(o)
# ------------------------------------------------------------------ outlines in plan (counter-clockwise from above)
def off(P, d):
    P = np.asarray(P, float); a, b = nz(P - np.roll(P, 1, 0)), nz(np.roll(P, -1, 0) - P); n1, n2 = np.stack([a[:, 1], -a[:, 0]], 1), np.stack([b[:, 1], -b[:, 0]], 1); n = n1 + n2; return P + n / np.maximum((n * n1).sum(1, keepdims=True), .3) * d
def cham(P, b):
    P = np.asarray(P, float); A, C = np.roll(P, 1, 0) - P, np.roll(P, -1, 0) - P; la, lc = np.linalg.norm(A, axis=1, keepdims=True), np.linalg.norm(C, axis=1, keepdims=True); return np.stack([P + A / la * np.minimum(b, la * .4), P + C / lc * np.minimum(b, lc * .4)], 1).reshape(-1, 2)
def rnd(P, r, n=4):
    """outline with round corners"""
    P = np.asarray(P, float); A, C = np.roll(P, 1, 0) - P, np.roll(P, -1, 0) - P; la, lc = np.linalg.norm(A, axis=1, keepdims=True), np.linalg.norm(C, axis=1, keepdims=True); a, c = P + A / la * np.minimum(r, la * .46), P + C / lc * np.minimum(r, lc * .46); t = np.linspace(0, 1, n + 1)[None, :, None]; return ((1 - t) ** 2 * a[:, None] + 2 * t * (1 - t) * P[:, None] + t * t * c[:, None]).reshape(-1, 2)
def rectp(x0, y0, x1, y1): return ar((x0, y0), (x1, y0), (x1, y1), (x0, y1))
def ring(st, P, prof, m='brickwall', b=.03, r=.025, seg=3., tint=None, dirt=1., seed=0, vo=0.):
    """band all round the outline P: prof = (out, z) from the bottom up. Corners and edges are chamfered. A top lip that turns inwards is closed down its inner side (one-sided faces: it would be a hole from the roof)"""
    prof = np.asarray(prof, float); (oa, za), (oe, ze) = prof[0], prof[-1]
    if st.k != 'S' and len(prof) > 2 and ze > prof[:, 1].max() - .06 and oe < min(prof[:, 0].max() - .04, -.03): prof = np.r_[prof, [[oe, max(za, ze - 1.3)]]]
    pr = fillet(prof, r * min(st.bev, 2), 1) if r and len(prof) > 2 and not st.lod else prof; b = b * min(st.bev, 2); lv = [cham(off(P, o), b) for o, z in pr]; k = len(P); ln = np.linalg.norm(np.roll(P, -1, 0) - P, axis=1); u0 = np.r_[0, ln.cumsum()]; ids, us = [], []; seg = seg * (1, 2.5, 9)[st.lod]
    for i in range(k):
        j = (2 * i + 2) % (2 * k); n = max(1, math.ceil(ln[i] / seg)); t = np.linspace(0, 1, n + 1); ids += [(2 * i + 1, j, x) for x in t]; us += list(u0[i] + b + (ln[i] - 2 * b) * t)
    I = np.array(ids); i, j, t = I[:, 0].astype(int), I[:, 1].astype(int), I[:, 2:]; V = np.stack([np.c_[l[i] * (1 - t) + l[j] * t, np.full(len(t), z)] for l, (o, z) in zip(lv, pr)], 1); vv = np.r_[0, np.linalg.norm(np.diff(pr, axis=0), axis=1).cumsum()] + prof[0, 1] + vo; us = np.r_[us, u0[-1] + b]; uv = np.stack(np.broadcast_arrays(us[:, None], vv[None]), -1); p = grid(V, m, uv, wu=True)
    if dirt and m in RUNS and not st.lod and st.k != 'S':
        for (u0, z0), (u1, z1) in zip(prof[:-1], prof[1:]):
            if abs(u0 - u1) < .02 and z1 - z0 > .45:
                Q = off(P, u0); g = RNG(seed + int(abs(z0) * 31) + 3)
                for a, c in zip(Q, np.roll(Q, -1, 0)):
                    L = np.linalg.norm(c - a)
                    if L < .8: continue
                    n = int(min(L / st.pick(1.3, .65, 1), 60)); p = p + edge(drip(st, .1 + g.random(n) * (L - .2), np.full(n, z1 - .03), np.minimum((z1 - z0) * .95, .3 + g.random(n) ** 1.6 * st.pick(1.6, 3.2, 0)), .10 + .24 * g.random(n), m, seed=seed + int(z0)), a, c)
    p = p.tint(tint) if tint is not None else p; return settle(weather(st, p, dirt, seed) if dirt else p)
def slab(P, z, m='concrete', tint=None, up=True): p = ngon(np.c_[P, np.full(len(P), z)], m); p = p if (normals(p)[:, 2].sum() > 0) == up else p.flip(); p = wuv(p); return p.tint(tint) if tint is not None else p
def block(st, P, z0, z1, m='brickwall', tint=None, cap=True, capm='concrete', **k): p = ring(st, P, [(0, z0), (0, z1)], m, tint=tint, **k); return p + slab(P, z1, capm) if cap else p
def ledge(st, prof, x0, x1, m='paint', tint=None, r=.012, seg=2.4, dirt=0., ends=True):
    """straight moulding on a wall: prof = (out, z) from the bottom up, along x"""
    q = np.asarray(prof, float); pr = fillet(q, r * min(st.bev, 2), 1) if r and len(q) > 2 and not st.lod else q; X = steps_([x0, x1], seg * (1, 2.5, 9)[st.lod]); V = np.stack([np.stack([np.full(len(pr), x), -pr[:, 0], pr[:, 1]], 1) for x in X]); L = np.r_[0, np.linalg.norm(np.diff(pr, axis=0), axis=1).cumsum()] + q[0, 1]; o = [grid(V, m, np.stack(np.meshgrid(X, L, indexing='ij'), -1))]
    if ends: o += [ngon(V[0][::-1], m), ngon(V[-1], m)]
    if ends:
        for i, s in ((1, -1), (2, 1)):
            if len(o[i].f) and normals(o[i])[:, 0].sum() * s < 0: o[i] = o[i].flip()
    if dirt and m in RUNS and not st.lod:
        for (u0, z0), (u1, z1) in zip(q[:-1], q[1:]):
            if abs(u0 - u1) < .02 and z1 - z0 > .45: g = RNG(int((z0 * 13 + x1 * 7) * 10) % 9999); n = int(min((x1 - x0) / st.pick(1.1, .6, 1), 60)); o.append(drip(st, x0 + .1 + g.random(n) * (x1 - x0 - .2), np.full(n, z1 - .03), (z1 - z0) * (.35 + .6 * g.random(n)), .08 + .20 * g.random(n), m, seed=int(z0 * 10)).mv(0, -u0, 0))
    p = join(o); p = p.tint(tint) if tint is not None else p; return settle(weather(st, p, dirt) if dirt else p)
def ribbon(st, P, Z, pw=1.5, y=.0, skip=(), seed=0, kind='office', lit=0, glow='glow', **k):
    """bands of glass all round the outline P (already set back) for the heights Z [(z0, z1)]"""
    o = []; Z = np.asarray(Z, float); g = RNG(seed)
    for i, (a, b) in enumerate(zip(P, np.roll(P, -1, 0))):
        L = np.linalg.norm(b - a)
        if i in skip or L < .25: continue
        nx = max(1, round(L / pw)); H = []
        if nx > 4:                                                             # long bands in fields of four, so that every field shows its own room
            q = np.linspace(0, L, max(1, round(nx / 4)) + 1); H = [(x0, z0, x1, z1) for z0, z1 in Z for x0, x1 in zip(q[:-1], q[1:])]; nn = max(1, round((q[1] - q[0]) / pw))
        else: H = [(0, z0, L, z1) for z0, z1 in Z]; nn = nx
        o.append(edge(wins(st, H, y, nn, kind=kind, seed=seed + i * 13, lit=[int(q) for q in g.integers(0, len(H), lit)] if lit else (), glow=glow, **k), a, b))
    return join(o)
# ------------------------------------------------------------------ roofs
def strips(st, TL, TR, BL, BR, N, s0, s1, seed=0, m='rooftile', tint=(1, 1, 1), th=None, sl=1.2):
    """tile courses: each row runs from its upper edge TL-TR to its lower edge BL-BR and ends in the thickness of the tiles. s0, s1: distance of the edges from the ridge"""
    g = RNG(seed + 61); th = (th or st.pick(.026, .028, .055)); o = []; far = {'rooftile': 'tilefar'}.get(m, m); sl = (sl if st.k != 'H' else .55) * (1, 3, 9)[st.lod]; a, b, c, d, nn, uu, v0, v1 = [], [], [], [], [], [], [], []
    for r in range(len(TL)):
        L = max(np.linalg.norm(TR[r] - TL[r]), np.linalg.norm(BR[r] - BL[r])); n = max(1, round(L / sl)); t = np.linspace(0, 1, n + 1)[:, None]; T_, B_ = TL[r] + (TR[r] - TL[r]) * t, BL[r] + (BR[r] - BL[r]) * t; a.append(T_[:-1]); b.append(T_[1:]); c.append(B_[1:]); d.append(B_[:-1]); nn.append(np.repeat(N[r][None], n, 0)); ax = nz(BR[r] - BL[r]); w0, w1 = T_ @ ax, B_ @ ax; uu.append(np.stack([w1[:-1], w1[1:], w0[1:], w0[:-1]], 1)); v0.append(np.full(n, s0[r])); v1.append(np.full(n, s1[r]))
    a, b, c, d, nn, uu, v0, v1 = map(np.concatenate, (a, b, c, d, nn, uu, v0, v1)); k = len(a); lift = nn * ((g.random(k) - .3) * st.pick(.010, .034, .008))[:, None]
    if st.k == 'H': q = vnoise((a + c) / 2 * .55, 1., seed + 9, 2); lost = (q > .40) | (g.random(k) < .035); keep = ~lost
    else: keep = np.ones(k, bool)
    up = nn * th; Q1, Q2 = np.stack([d + up + lift, c + up + lift, b + lift * .2, a + lift * .2], 1), np.stack([d + lift * .2, c + lift * .2, c + up + lift, d + up + lift], 1); col = st.tints(k, st.pick(.05, .10, .05), .012) * np.asarray(tint) * (1 + st.pick(.17, .24, .06) * vnoise(np.c_[(a + c)[:, :2] * .16, v0 * .2], 1., seed + 2, 2))[:, None]
    if normals(quads(Q1[:1]))[0] @ nn[0] < 0: Q1, Q2, uu = Q1[:, [1, 0, 3, 2]], Q2[:, [1, 0, 3, 2]], uu[:, [1, 0, 3, 2]]
    U1 = np.stack([uu, -np.stack([v1, v1, v0, v0], 1)], -1); U2 = np.stack([uu[:, [0, 1, 1, 0]], -np.stack([v1 + .02, v1 + .02, v1, v1], 1)], -1); o.append(quads(Q1[keep], far, U1[keep], col[keep])); o.append(quads(Q2[keep], far, U2[keep], col[keep] * .62)); return join(o)
def rows(st, cv, ex=None):
    """splits a slope curve (x, z) into courses"""
    L = np.r_[0, np.linalg.norm(np.diff(cv, axis=0), axis=1).cumsum()]; ex = (ex or st.pick(.204, .204, .34)) * (1, 4, 12)[st.lod]; n = max(1, round(L[-1] / ex)); s = np.linspace(0, L[-1], n + 1); P = np.stack([np.interp(s, L, cv[:, k]) for k in (0, 1)], 1); d = nz(np.diff(P, axis=0)); return P, np.stack([-d[:, 1], d[:, 0]], 1) * np.sign(d[:, :1] + 1e-9), s
def spans(st, L): return 2 if st.k != 'H' else max(2, int(L / (.8 * (1, 2, 5)[st.lod])) + 1)      # how often a long part is cut so that it can hang
def courses(st, cv, y0, y1, seed=0, m='rooftile', tint=(1, 1, 1), size=None, under=True):
    """stand-in for kit.tiles on large roofs: same arguments, about a hundredth of the triangles"""
    P, N, s = rows(st, cv); V = lambda q, y: np.c_[q[:, 0], np.full(len(q), y), q[:, 1]]; o = [strips(st, V(P[:-1], y0), V(P[:-1], y1), V(P[1:], y0), V(P[1:], y1), np.c_[N[:, 0], np.zeros(len(N)), N[:, 1]], s[:-1], s[1:], seed, m, tint)]
    if under: q = (cv if st.k != 'H' else np.r_[cv[:-1:3], cv[-1:]]) - ar(0, st.pick(.03, .08, .03)); G = np.stack([np.stack([q[:, 0], np.full(len(q), y), q[:, 1]], 1) for y in np.linspace(y0 + .01, y1 - .01, spans(st, y1 - y0))], 1); u = grid(G, 'teakdark'); u = u if normals(u)[:, 2].sum() > 0 else u.flip(); o += [u, u.mv(0, 0, -.03).flip()]
    return join(o)
@contextlib.contextmanager
def light_tiles():
    """kit.roof with courses in place of single tiles, for big buildings"""
    k = K.tiles; K.tiles = courses
    try: yield
    finally: K.tiles = k
def ridge(st, A, B, r=.11, m='rooftile', tint=(1, 1, 1)):
    """ridge or hip capping: overlapping half-round pieces"""
    A, B = np.asarray(A, float), np.asarray(B, float); L = np.linalg.norm(B - A); r = r * st.pick(1, 1, 1.7); n = max(1, round(L / st.pick(.45, .45, .8))) if not st.lod else 1; t = np.linspace(0, 1, n + 1)[:, None]; P = A + (B - A) * t; g = RNG(int(abs(A[0] * 7 + B[1] * 13)) + 3); k = g.random(n) > st.pick(0, .12, 0); e = st.pick(.06, .06, .10) / max(L, .1); return rods(P[:-1][k], (P + (B - A) * e)[1:][k], r, 10, m, st.tints(int(k.sum()), .14, .03) * np.asarray(tint), True, r * .9)
def hip(st, ax, ay, E, H, m='rooftile', tint=(1, 1, 1), bow=.10, rl=None, seed=0, eave=.18, wood='teakdark', soffit='teakdark', kick=0., cap=None, ey=None):
    """hipped roof on the half sizes ax >= ay at the eaves; E eave height, H ridge height, rl half length of the ridge. bow: hollow of the slopes"""
    rl = max(ax - ay, .05) if rl is None else rl; o = []; sag = st.pick(0, .16, 0) * min(1, ax / 6)
    for s, (a, l0, l1) in enumerate(((ay, rl, ax), (ax - rl, .0, ay))):
        cv = K.curve((0, H), (a, E), bow, 24); P, N, S = rows(st, cv); ln = lambda t: l0 + (l1 - l0) * t / a; V = lambda q, k: np.c_[k * ln(q[:, 0]), -q[:, 0], q[:, 1]]; p = strips(st, V(P[:-1], -1), V(P[:-1], 1), V(P[1:], -1), V(P[1:], 1), np.c_[np.zeros(len(N)), -N[:, 0], N[:, 1]], S[:-1], S[1:], seed + s, m, tint); q = (cv if st.k != 'H' else np.r_[cv[:-1:4], cv[-1:]]) - ar(0, st.pick(.05, .10, .05)); G = np.stack([np.c_[f_ * ln(q[:, 0]), -q[:, 0], q[:, 1]] for f_ in np.linspace(-1, 1, spans(st, 2 * l1))], 0); u = grid(G, wood); u = u if normals(u)[:, 2].sum() > 0 else u.flip(); p = p + u
        o += [p, p.rot('z', 180)] if s == 0 else [p.rot('z', 90).mv(rl, 0, 0), p.rot('z', -90).mv(-rl, 0, 0)]
    cm_, ct = cap or m, tint if not cap else (1, 1, 1)
    q = K.curve((0, H), (1, E), 0, 9); cv = K.curve((0, H), (ay, E), bow, 9)
    if rl > .1: o.append(ridge(st, (-rl, 0, H + .02), (rl, 0, H + .02), .13, cm_, ct))
    for sx in (-1, 1):
        for sy in (-1, 1): Q = np.c_[sx * (rl + (ax - rl) * cv[:, 0] / ay), sy * cv[:, 0], cv[:, 1] + .03]; o += [ridge(st, Q[i], Q[i + 2], .10, cm_, ct) for i in (0, 2, 4, 6)]
    R = rectp(-ax, -ay, ax, ay); o.append(ring(st, off(R, -.10), [(-.10, E - eave - .02), (0, E - eave - .02), (0, E - .015), (-.10, E - .015)], wood, .01, 0, 9., dirt=0)); o.append(slab(off(R, -.12), E - eave - .01, soffit, up=False)); ze = min(c_[c_[:, 0] > a_ - .22, 1].min() for a_ in (ay, ax - rl) for c_ in [K.curve((0, H), (a_, E), bow, 48)]) - st.pick(.062, .115, .06); o += [ring(st, R, [(-.13, ze), (.016, ze), (.016, E + .012)], wood, .01, 0, 9., dirt=0)] if st.k != 'S' else []; p = join(o)   # the strip of boards outside the fascia, seen from the street
    if sag: v = p.v; k = np.clip((v[:, 2] - E) / (H - E), 0, 1); p = p.map(lambda v: v - np.c_[np.zeros((len(v), 2)), sag * k * np.exp(-((v[:, 0] - ax * .2) / (ax * .45)) ** 2)])
    return p
def corr(st, w, L, pitch=.18, amp=.022, m='metal', tint=None, seed=0, th=.012):
    """corrugated sheet roof: x -w/2..w/2, runs from y=0 up to y=L in its own plane; panels of 1 m with their own tint, shifted or missing ones in the horror set"""
    pitch *= st.pick(1, 1, 1.7) * (1, 3, 12)[st.lod]; amp *= st.pick(1, 1, 1.5) * (1, 1, 0)[st.lod]; g = RNG(seed + 21); n = max(1, round(w / 1.0)); pw = w / n; k = max(2, round(pw / pitch)); q = np.r_[0, .32, .5, .82]; x = np.r_[(np.arange(k)[:, None] + q).ravel(), k] / k; zz = np.r_[np.tile([1, 1, -1, -1], k), 1.] * amp if amp else 0 * x; tint = tc(st, '#c9cdcb', TEAL) if tint is None else tint; o = []; r = max(1, round(L / 3.2)); y = np.linspace(0, L, r + 1)
    for i in range(n):
        for j in range(r):
            if g.random() < st.pick(0, .05, 0): continue
            dz = .006 * ((i + j) % 2) + j * .004; X = -w / 2 + (i + x * 1.02) * pw; s = g.normal() * st.pick(0, .05, 0); u = [X[0], X[-1]]; P = np.stack([np.c_[X, np.full(len(X), yy + s), zz + dz + g.normal() * st.pick(.001, .02, 0)] for yy in (y[j] - .06, y[j + 1])], 1); p = grid(P, m, np.stack(np.broadcast_arrays(np.linspace(0, pw, len(X))[:, None] + g.random() * 3, ar(y[j], y[j + 1])[None]), -1)); p = p.tint(_t(tint, 1) * st.tints(1, .16, .03)); o += [p, p.mv(0, 0, -th).flip().tint((.7, .7, .7))]
    return join(o)
# ------------------------------------------------------------------ fittings
def text(st, key, h, d=.05, m='metal', tint=None, back=False):
    """raised word, centred in x, letters h high standing on z=0, back at y=0, front at y=-d"""
    z = _npz('city_text'); t, L, n = z[key + '_t'] * h, z[key + '_l'] * h, z[key + '_n']; V = np.stack([t[..., 0], np.full(t.shape[:2], -d), t[..., 1]], -1).reshape(-1, 3); f = np.arange(len(V)).reshape(-1, 3); c = np.cross(V[f[:, 1]] - V[f[:, 0]], V[f[:, 2]] - V[f[:, 0]])[:, 1]; f[c > 0] = f[c > 0][:, ::-1]; p = wuv(Part(V, np.c_[f, np.full(len(f), -1)], None, mid(m))); k = 0; Q = []
    for i in n: a = L[k:k + i]; b = np.roll(a, -1, 0); k += i; Q.append(np.stack([np.stack([u[:, 0], np.full(len(u), y), u[:, 1]], 1) for u, y in ((a, -d), (b, -d), (b, 0.), (a, 0.))], 1))
    if back: p = p + p.cp(v=p.v * ar(1, 0, 1)).flip().tint((.7, .7, .7))
    s = quads(np.concatenate(Q), m); e = s.v.reshape(-1, 4, 3); nn = np.cross(e[:, 1] - e[:, 0], e[:, 2] - e[:, 0]); mid_ = (e[:, 0] + e[:, 1]) / 2 + nz(nn) * h * .012; inside = _inside(mid_[:, [0, 2]], t); q = s.f.copy(); q[inside] = q[inside][:, ::-1]; s = wuv(s.cp(f=q)).tint((.72, .72, .72)); p = p + s; return p.tint(tint) if tint is not None else p
_NP = {}
def _npz(n):
    if n not in _NP: _NP[n] = dict(np.load(os.path.join(T.DATA, n + '.npz')))
    return _NP[n]
def _inside(P, tr):
    o = np.zeros(len(P), bool); X = lambda a, b, p: (b[:, 0] - a[:, 0]) * (p[:, None, 1] - a[:, 1]) - (b[:, 1] - a[:, 1]) * (p[:, None, 0] - a[:, 0])
    for i in range(0, len(P), 400): q = P[i:i + 400]; a, b, c = X(tr[:, 0], tr[:, 1], q), X(tr[:, 1], tr[:, 2], q), X(tr[:, 2], tr[:, 0], q); o[i:i + 400] = (((a >= 0) & (b >= 0) & (c >= 0)) | ((a <= 0) & (b <= 0) & (c <= 0))).any(1)
    return o
def sign(st, i, w=2., h=.5, d=.10, up=False, both=False, frame_=True, lamp=False):
    """shop sign: box with a printed face, centre at the origin, back at y=0"""
    R = T.tall(i) if up else T.wide(i); f = .03 * st.pick(1, 1, 1.6); o = [boxes([[0, -d / 2, 0]], [[w, d, h]], .008 * st.bev, 'metal', tc(st, '#8f8f8a', CREAM)), quads(rq([[-w / 2 + f, -h / 2 + f, w / 2 - f, h / 2 - f]], -d - .003), 'citysign', cuv([R]))]
    if both: o.append(quads(rq([[-w / 2 + f, -h / 2 + f, w / 2 - f, h / 2 - f]], -.003), 'citysign', cuv([R])).rot('z', 180))
    if lamp and st.lod == 0: o += [join([beams([(x, 0, h / 2)], [(x, -d - .35, h / 2 + .22)], .02, .02, 0, 'metal', (.3, .3, .3)), boxes([[x, -d - .38, h / 2 + .20]], [[.20, .09, .06]], .01, 'metal', (.3, .3, .3)), quads([[[x - .08, -d - .41, h / 2 + .168], [x - .08, -d - .35, h / 2 + .168], [x + .08, -d - .35, h / 2 + .168], [x + .08, -d - .41, h / 2 + .168]]], 'glowwhite')]) for x in np.arange(-w / 2 + .3, w / 2, max(.9, w / 4))]
    return join(o)
def ac(st, seed=0):
    """condenser on two brackets; back at y=0, standing on z=0"""
    g = RNG(seed); w, h, d = .82, .58 * st.pick(1, 1, 1.1), .30; t = tc(st, '#dcdad0', CREAM) * (.8 + .25 * g.random()); y = -.10; o = [boxes([[0, y - d / 2, h / 2 + .04]], [[w, d, h]], .02 * st.bev, 'metal', t), boxes([[-.28, -.20, .02], [.28, -.20, .02]], [[.04, .40, .04]], 0, 'metal', (.45, .43, .40))]
    if st.lod < 2: cx, r = -.10, .23; o.append(lathe([(r + .03, .0), (r + .03, .012), (r, .012), (r, -.05)], st.n(20), 'metal', cap=False).tint(t * .9).rot('x', 90).mv(cx, y - d, h / 2 + .04)); o.append(ngon(np.c_[circ(r, st.n(20)), np.full(st.n(20), -.02)], 'metal').tint((.10, .10, .11)).rot('x', 90).mv(cx, y - d - .022, h / 2 + .04))
    if st.lod == 0: a = np.arange(6) * np.pi / 6; o.append(beams(np.c_[cx - r * np.cos(a), np.full(6, y - d - .015), h / 2 + .04 - r * np.sin(a)], np.c_[cx + r * np.cos(a), np.full(6, y - d - .015), h / 2 + .04 + r * np.sin(a)], .008, .008, 0, 'metal', t * .75)); o.append(cyl(.05, .05, .02, 9, .004, 'metal').tint(t).rot('x', 90).mv(cx, y - d - .012, h / 2 + .04)); o.append(bars([[.20, .12 + k * .05, .36, .135 + k * .05] for k in range(7)], y - d - .006, .01, 0, 'metal', t * .5)); o.append(rods([(w / 2 - .05, y - d * .6, .16)], [(w / 2 + .10, -.02, .10)], .012, 5, 'rubber'))
    return join(o)
def pipe(st, x, z0, z1, r=.045, y=-.08, tint=None, foot=True):
    """drain pipe with clips on a wall"""
    t = tc(st, '#c9c6ba', CREAM) if tint is None else tint; r = r * st.pick(1, 1, 1.4); z = np.arange(z0 + .8, z1, 1.6); o = [rods([(x, y, z0 + (.18 if foot else 0))], [(x, y, z1)], r, 8, 'metal', t)]
    if foot: o.append(rods([(x, y, z0 + .20)], [(x, y - .16, z0 + .08)], r, 8, 'metal', t))
    if st.lod == 0 and len(z): o.append(rods(np.c_[np.full(len(z), x), np.full(len(z), y), z], np.c_[np.full(len(z), x), np.full(len(z), y), z + .06], r * 1.3, 8, 'metal', t)); o.append(boxes(np.c_[np.full(len(z), x), np.full(len(z), y / 2), z + .03], [.03, abs(y), .03], 0, 'metal', t))
    return join(o)
def rail(st, A, B, h=1., kind='bar', m='metal', tint=None, gap=.12, post=1.8, top=(.05, .05), bot=.10):
    """railing from A to B (points on the floor, may slope). bar: upright bars; flat: three flat rails; mesh: crossed bars; pipe: round rails"""
    A, B = np.asarray(A, float), np.asarray(B, float); L = np.linalg.norm(B - A); t = tc(st, '#4a5a54', PLUM) if tint is None else tint; k = st.pick(1, 1, 1.6); n = max(1, round(L / post)); f = np.linspace(0, 1, n + 1)[:, None]; P = A + (B - A) * f; up = ar(0, 0, 1); g = RNG(int(abs(A.sum() * 31 + L * 7)) % 9999); o = []; c = .004 * st.bev
    if kind == 'pipe':
        o.append(rods(P, P + up * h, .022 * k, 8, m, t)); zz = np.linspace(h, .3, 3 if st.lod < 2 else 1); o.append(rods([A + up * z for z in zz], [B + up * z for z in zz], .022 * k, 8, m, t)); return join(o)
    o.append(beams(P, P + up * h, .045 * k, .045 * k, c, m, t)); o.append(beams([A + up * h], [B + up * h], top[0] * k, top[1] * k, c, m, t)); o.append(beams([A + up * bot], [B + up * bot], .03 * k, .03 * k, 0, m, t))
    if st.lod > 1: return join(o)
    if kind == 'bar':
        n = max(2, round(L / (gap * st.pick(1, 1, 1.9)))); q = (np.arange(n) + .5) / n; q = q[g.random(n) > st.pick(0, .10, 0)][:, None]; Q = A + (B - A) * q; J = np.c_[g.normal(size=(len(Q), 2)) * st.pick(0, .012, 0), np.zeros(len(Q))]; o.append(beams(Q + up * bot, Q + up * h + J, .016 * k, .016 * k, 0, m, t))
    elif kind == 'flat': zz = np.linspace(bot, h, 5)[1:-1]; o.append(beams([A + up * z for z in zz], [B + up * z for z in zz], .014 * k, .05 * k, 0, m, t))
    elif kind == 'mesh':
        for a, b in zip(P[:-1], P[1:]): o.append(beams([a + up * bot, a + up * h, (a + b) / 2 + up * bot, (a + b) / 2 + up * h], [(a + b) / 2 + up * h, (a + b) / 2 + up * bot, b + up * h, b + up * bot], .018 * k, .018 * k, 0, m, t))
    return join(o)
def baluster(st, A, B, h=.95, m='limewash', tint=None, gap=.26):
    """masonry balustrade with turned balusters"""
    A, B = np.asarray(A, float), np.asarray(B, float); L = np.linalg.norm(B - A); d = (B - A) / L; n = max(1, round(L / 2.6)); P = A + (B - A) * np.linspace(0, 1, n + 1)[:, None]; up = ar(0, 0, 1); o = [beams([A + up * .06], [B + up * .06], .26, .12, .015 * st.bev, m, tint, grain=0), beams([A + up * (h - .06)], [B + up * (h - .06)], .28, .12, .02 * st.bev, m, tint, grain=0)]; Rz = math.degrees(math.atan2(d[1], d[0])); o += [box(.32, .32, h + .10, .02 * st.bev, m, True).tint((1, 1, 1) if tint is None else tint).rot('z', Rz).mv(*q) for q in P]; H = h - .24; u = loft([(.05, 0), (.055, .04), (.035, .08), (.062, H * .38), (.03, H * .72), (.05, H * .9), (.055, H)][::1 if not st.lod else 2], 'circle', n=max(9, st.n(10, 9)), m=m, r=0, cap=False).mv(0, 0, .12)
    if st.lod < 2: g = RNG(int(L * 10)); q = np.concatenate([a + (b - a) * ((np.arange(k) + .75) / (k + .5))[:, None] for a, b in zip(P[:-1], P[1:]) for k in [max(2, int(np.linalg.norm(b - a) / (gap * st.pick(1, 1, 1.5))))]]); q = q[g.random(len(q)) > st.pick(0, .12, 0)]; o.append(arr(u, None, q, np.full((len(q), 3), st.pick(1, 1, 1.25) * ar(1, 1, 1 / st.pick(1, 1, 1.25))), _t(tint, len(q)) * st.tints(len(q), .06, .01)))
    return join(o)
def roller(st, w, h, open_=0., tint=None, seed=0, word=None):
    """steel roller shutter with guides and drum box; opening x 0..w, front at y=0. word: cell of the third sheet painted across it; without one some shutters carry a paper notice"""
    if st.k != 'S' and not st.lod: return _roller(st, w, h, open_, tint, seed, word)
    t = tc(st, '#b9bdb8', PEACH) if tint is None else tint; hh = h * (1 - open_); s = .085 * st.pick(1, 1, 1.9) * (1, 3, 40)[st.lod]; n = max(1, round(hh / s)); z = h - hh + np.linspace(0, hh, n + 1); o = []
    if hh > .1:
        zz = np.repeat(z, 2)[1:-1]; yy = np.tile([.0, .022], n) if not st.lod else np.zeros(2 * n); X = np.linspace(.04, w - .04, max(2, int(w / 1.2) + 1)); P = np.stack([np.c_[np.full(len(zz), x), yy + .05, zz] for x in X]); b = RNG(seed).random() * st.pick(0, .12, 0); P[..., 1] += b * np.exp(-((P[..., 0] - w * .5) / .5) ** 2 - ((P[..., 2] - .8) / .6) ** 2); o.append(weather(st, grid(P, 'metal').tint(t), 1.2, seed)); o.append(bars([[.02, h - hh - .02, w - .02, h - hh + .08]], .03, .05, .005, 'metal', t * .8))
    o += [bars([[0, 0, .06, h], [w - .06, 0, w, h]], .02, .08, .006 * st.bev, 'metal', t * .75)]; return join(o)
def _roller(st, w, h, open_, tint, seed, word):
    """close version: round slats with dark grooves, bottom rail with two handles and a padlock, road dust, rubbed paint and rust low down, words or a notice"""
    t = tc(st, '#b9bdb8', PEACH) if tint is None else _t(tint, 1)[0]; hh = h * (1 - open_); g = RNG(seed + 400); o = []; H = st.k == 'H'
    if hh > .1:
        n = max(2, round((hh - .07) / .078)); z = h - hh + .07 + np.arange(n) * (hh - .07) / n; s = (hh - .07) / n; zz = (z[:, None] + ar(.002, .015, .5 * s, s - .010)[None]).ravel(); yy = np.tile(ar(.074, .054, .046, .054), n); k = np.tile(ar(.36, .92, 1.04, 1.0), n); X = np.linspace(.05, w - .05, max(3, int(w / .62) + 1)); P = np.stack([np.c_[np.full(len(zz), x), yy, zz] for x in X])
        for _ in range(st.pick(1, 3, 0)): a, b, c = g.random() * w, .3 + g.random() * hh * .6, st.pick(.012, .05, 0) * (.5 + g.random()); P[..., 1] += c * np.exp(-((P[..., 0] - a) / .35) ** 2 - ((P[..., 2] - b) / .25) ** 2)      # dents
        q = grid(P, 'metal'); v = P.reshape(-1, 3); lo = np.exp(-(v[:, 2] - z[0]) / .28); nz1, nz2 = vnoise(np.c_[v[:, 0] * 2.2, v[:, 2] * .5, 0 * v[:, 0]], 1., seed, 3), vnoise(np.c_[v[:, 0] * 7., v[:, 2] * 1.4, 0 * v[:, 0] + 5], 1., seed + 1, 3)
        d = np.clip(.16 + .45 * lo + .5 * nz1 * (.4 + lo), 0, .85) * st.pick(.75, 1.05, 0); r = np.clip((nz2 + st.pick(-.42, .02, 0) + .55 * lo) * 2.2, 0, 1) * st.pick(.55, .85, 0); c = np.tile(k, len(X))[:, None] * (t * (1 - d[:, None] * .62) + ar(.30, .25, .19) * d[:, None] * .35); c = c * (1 - r[:, None]) + ar(.26, .115, .05) * st.pick(1, .8, 1) * np.tile(k, len(X))[:, None] * r[:, None]; q = q.cp(c=np.clip(c, 0, 1.2)) if len(q.c) == len(c) else q.tint(t); q = q if normals(q)[:, 1].sum() < 0 else q.flip(); o.append(q)
        zb = h - hh; o += [boxes([[w / 2, .058, zb + .035]], [[w - .10, .045, .07]], .006, 'metal', t * .62), boxes([[w / 2 + a * min(.55, w * .3), .030, zb + .045] for a in (-1, 1)], [.12, .02, .022], .004, 'steel'), boxes([[w - .16, .030, zb + .10]], [[.05, .024, .06]], .006, 'oldbrass'), rods([(w - .175, .030, zb + .125), (w - .145, .030, zb + .125)], [(w - .175, .030, zb + .165), (w - .145, .030, zb + .165)], .004, 5, 'steel')]
        if word and hh > 1.2: b = min(w * .62, 2.7); o.append(note(st, word, b, back=.012).mv(w / 2, .026, zb + hh * .46))
        elif hh > 1.5 and g.random() < st.pick(.7, .5, 0): u = ('hours', 'sunday', 'newyear', 'staff', 'moved', 'rent', 'sale')[int(g.integers(7))]; o.append(note(st, u, .30, back=0).rot('y', g.normal() * st.pick(1.2, 5, 0)).mv(w * (.3 + .4 * g.random()), .040, zb + min(1.25, hh * .5)))
        if not word and w > 2.6 and hh > 1.8 and g.random() < .45: o.append(note(st, 'noblock', 1.15, back=.010).mv(w * .5, .030, zb + .62))
    o += [boxes([[.03, .055, h / 2], [w - .03, .055, h / 2]], [.06, .09, h], .006, 'metal', t * .55), boxes([[w / 2, .07, h - .035]], [[w - .12, .10, .07]], .006, 'metal', t * .5)]; return join(o)
_CLI = {'cliC': [(i * .1875, 0, .1875, .75) for i in range(4)], 'cliS': [(i * .25, .75, .25, .25) for i in range(4)]}      # cells of the sheet sprayclimb (t_naturer): curtains of 62 cm x 2.5 m, close scales of leaves
def _hangcards(C, W, H, cell, yaw, bow, g, tint, nx=2, nz_=4, kind='cliC', tilt=None):
    """leaf sheets with a soft belly: C upper middle, W wide, H down; bow = how far the middle stands off the wall"""
    n = len(C); u, t = np.linspace(-.5, .5, nx + 1), np.linspace(0, 1, nz_ + 1); U, T_ = [a.ravel() for a in np.meshgrid(u, t, indexing='ij')]; ph = g.random((n, 1)) * 6.28; X = U * W[:, None] * (1 - .12 * T_) + .05 * W[:, None] * np.sin(ph + 3 * T_); Y = -bow[:, None] * ((1 - 4 * U ** 2) * .55 + .75 * np.sin(np.pi * np.clip(T_, 0, 1)) ** .8) + .03 * np.sin(ph * 2 + 5 * T_) * W[:, None]; Z = -T_ * H[:, None]; P = np.stack([X, Y, Z], 2)
    if tilt is not None: P = np.einsum('nij,nvj->nvi', rots('x', tilt), P)
    P = np.einsum('nij,nvj->nvi', rots('z', yaw), P) + C[:, None]; q = np.array(_CLI[kind])[cell]; fl = np.where(g.random(n) < .5, -1, 1)[:, None]; uv = np.stack([q[:, :1] + (U * fl + .5) * q[:, 2:3], 1 - q[:, 1:2] - T_ * q[:, 3:]], 2); i, j = [a.ravel() for a in np.meshgrid(np.arange(nx), np.arange(nz_), indexing='ij')]; m = nz_ + 1; f = np.stack([i * m + j + 1, (i + 1) * m + j + 1, (i + 1) * m + j, i * m + j], 1); F = (f[None] + np.arange(n)[:, None, None] * (nx + 1) * m); c = np.repeat(tint, (nx + 1) * m, 0); return Part(P.reshape(-1, 3), F.reshape(-1, 4), uv[:, f].reshape(-1, 4, 2), mid('sprayclimb'), c)
def vines(st, w, h, n=6, seed=0, hang=False, dens=1., y=-.05, k=None, size=.62, flower=False):
    """creepers on a wall x 0..w, z 0..h. hang: curtains that are rooted on the edge z = h, thick there and parting into single shoots; else: stems that climb from the foot in a sleeve of leaves which thins towards the tip. n = number of plants"""
    if n < 1: return Part()
    if st.k == 'S' or flower: return _vines1(st, w, h, n, seed, hang, dens, y, k, size, flower)
    g = RNG(seed + 91); s = float(np.clip(size / .62, .24, 1.35)) * (1, 1.5, 2.6)[st.lod]; n = max(1, n if not st.lod else (n + st.lod) // (1 + st.lod)); hp = vnoise(np.c_[np.linspace(0, w / max(h * .5, 1.2), 64), np.zeros(64), np.zeros(64)], 1., seed + 3, 2); hp = (hp - hp.min()) / max(np.ptp(hp), 1e-6); X = (np.arange(n) + .2 + .6 * g.random(n)) / n * w; E = hp[np.clip(X / w * 63, 0, 63).astype(int)]; dk = lambda m: st.pick(ar(.80, .78, .80), ar(.25, .235, .235), 1) * (.62 + .60 * g.random((m, 1))) * (1 + (g.random((m, 3)) - .5) * .12); C, W, H, B, o, M_, MW = [], [], [], [], [], [], []
    if hang:
        for x, e in zip(X, E):
            wd = min(w * .9, s * (.55 + 2.1 * g.random() * (.5 + .5 * e)) * dens); L0 = h * (.26 + .74 * e ** 1.2); m = max(1, round(wd / (.36 * s)))
            for u in (np.linspace(-1, 1, m) if m > 1 else [0.]):
                L = max(.5 * s, L0 * (1 - .62 * abs(u) ** 1.4) * (.62 + .5 * g.random())); xx = float(np.clip(x + u * wd / 2 + g.normal() * .06 * s, min(.26 * s, w / 2), max(w - .26 * s, w / 2))); z, ww, a = h, .62 * s * (.85 + .35 * g.random()), 0
                M_.append((xx, y - .02 - .05 * s, h + .10 * s)); MW.append(.46 * s * (.8 + .5 * g.random()))
                while L > .22 * s and a < 12: q = min(2.5 * s * (.75 + .4 * g.random()), L); C.append((xx, y - .02 - .045 * s * (a % 2) - .04 * s * g.random(), z)); W.append(ww); H.append(q); B.append(.10 * s); z -= q * .60; L -= q * .60; ww = max(ww * .88, .30 * s); xx += g.normal() * .07 * s; a += 1
        C, W, H, B = ar(*C), ar(*W), ar(*H), ar(*B); m = len(C); o.append(_hangcards(C, W, H, g.integers(0, 4, m), g.normal(size=m) * 13, B, g, dk(m), *((2, 4) if not st.lod else (1, 2))))
        if st.lod < 2: M_, MW = ar(*M_), ar(*MW); m = len(M_); o.append(_hangcards(M_, MW * 1.15, MW, g.integers(0, 4, m), g.normal(size=m) * 22, MW * .22, g, dk(m) * .92, 2, 2, 'cliS', g.normal(size=m) * 14 - 24))
    else:
        for x, e in zip(X, E):
            for b in range(1 + int(g.random() < .75 * dens) + int(g.random() < .5 * dens)):
                L = h * (.20 + .80 * e ** 1.2) * (.60 + .42 * g.random()) * (1 if b == 0 else .55 + .3 * g.random()); stp = .26 * s; m = max(3, int(L / stp)); t = g.normal() * .25 + (0, .45, -.45)[b]; P = [(x + g.normal() * .05, y, 0.)]
                for j in range(m): t = np.clip(t * .88 + g.normal() * .24, -1.05, 1.05); P.append((float(np.clip(P[-1][0] + math.sin(t) * stp, .05, max(w - .05, .06))), y - .02 * g.random(), min(P[-1][2] + math.cos(t) * stp, h)))
                P = ar(*P)
                if not st.lod: o.append(sweep(P, circ(1, 4), 'bark', up=(.02, 1, .03), scale=np.interp(np.arange(len(P)), [0, len(P)], [.020 * s ** .5, .004])[:, None] * np.ones((1, 2)), cap=False).tint(st.pick((.8, .75, .65), (.42, .40, .34), 1)))
                pz = np.maximum.accumulate(P[:, 2]) + np.arange(len(P)) * 1e-4; zt = P[-1][2]; w0 = .66 * s * (.80 + .5 * g.random()) * (1, .8, .7)[b]; q = []; z = zt      # chain of leaf curtains from the tip down to the foot, bent along the stem: narrow at the tip, wide and doubled below
                while z > .30 * s:
                    e_ = z / zt; wz = max(w0 * (.24 + 1.0 * (1 - e_) ** .75), .16 * s) * (.75 + .5 * g.random()); hz = min(wz * 4.0 * (.8 + .3 * g.random()), z)
                    for k_ in range(1 + int(g.random() < 1.5 * (1 - e_) * dens) + int(g.random() < .9 * (1 - e_) * dens)): f_ = (.75 + .5 * g.random()) if k_ else 1; q.append((g.normal() * w0 * (.05 + (.20 + .42 * (1 - e_)) * (k_ > 0)), y - .02 - .05 * s * g.random() - .03 * s * k_, z - hz * .35 * g.random() * (k_ > 0), wz * f_, min(hz * f_, z)))
                    z -= hz * (.30 + .22 * g.random())
                if q: q = ar(*q); m = len(q); r = _hangcards(q[:, :3], q[:, 3], q[:, 4], g.integers(0, 4, m), g.normal(size=m) * 11, .10 * q[:, 3], g, dk(m), *((2, 5) if not st.lod else (1, 2))); o.append(r.map(lambda v: np.c_[v[:, 0] + np.interp(v[:, 2], pz, P[:, 0]), v[:, 1:]]))
                m = 1 + int(2.4 * dens * (b == 0)); q = w0 * (.75 + .5 * g.random(m)); C.append(np.c_[x + g.normal(size=m) * w0 * .55, y - .03 - .10 * s * g.random(m), q * (.85 + .35 * g.random(m))]); W.append(q)
        C, W = np.concatenate(C), np.concatenate(W); m = len(C); o.append(_hangcards(C, W, W, g.integers(0, 4, m), g.normal(size=m) * 20, .2 * W, g, dk(m) * .9, *((2, 2) if not st.lod else (1, 1)), 'cliS', g.normal(size=m) * 9 - 12))
    return join(o).map(lambda v: np.c_[v[:, :2], np.maximum(v[:, 2], .01)])
def _vines1(st, w, h, n=6, seed=0, hang=False, dens=1., y=-.05, k=None, size=.62, flower=False):
    """first version with the sheet cityleaf: still used for the stylish set and for bougainvillea"""
    if n < 1: return Part()
    g = RNG(seed + 91); o = []; C, U, Rr, Sz = [], [], [], []; stp = .30 * max(size, .4) / .5 * (1, 1.8, 4)[st.lod]; n = int(n * 1.7) if not flower else int(n); hump = vnoise(np.c_[np.linspace(0, w / max(h * .5, 1.2), 64), np.zeros(64), np.zeros(64)], 1., seed + 3, 2); hump = (hump - hump.min()) / max(np.ptp(hump), 1e-6)
    for i in range(n):                                                         # the mass follows a slow noise along the wall, so stems grow into curtains and not into lone scribbles
        x = (i + .2 + .6 * g.random()) / n * w; e = hump[int(np.clip(x / w * 63, 0, 63))]; L = h * (.16 + .84 * e ** 1.3) * (.72 + .36 * g.random()); m = max(2, int(L / stp)); t = g.normal() * .15; P = [(x, y, 0.)]
        for j in range(m): t = t * .75 + g.normal() * .17; x = np.clip(x + math.sin(t) * stp, .05, w - .05); P.append((x, y - .03 * g.random() - (.10 * j / m if hang else 0), min(P[-1][2] + math.cos(t) * stp, h)))
        P = np.array(P)
        if hang: P[:, 2] = h - P[:, 2]
        if not st.lod: o.append(sweep(P[::1], circ(1, 4), 'bark', up=(.02, 1, .03), scale=np.interp(np.arange(len(P)), [0, len(P)], [.022, .006])[:, None] * np.ones((1, 2)), cap=False))
        for j in range(1, len(P)):
            f = 1 - j / len(P)
            for _ in range(1 + int(g.random() < .9 * dens) + int(g.random() < .8 * dens * f)):
                if g.random() > dens * (.55 + .6 * f): continue
                C.append(ar(np.clip(P[j][0] + g.normal() * size * .42 * (.35 + f), min(size * .35, w / 2), max(w - size * .35, w / 2)), P[j][1], P[j][2]) + ar(0, -.02 - .22 * size * g.random() * (.4 + f), g.normal() * size * .25)); U.append(2 if flower and g.random() < .5 else int(g.random() < .5)); Rr.append((g.normal() * 28 + (180 if hang else 0), g.normal() * 16 - 12, g.normal() * 28)); Sz.append(size * (.60 + .55 * g.random()) * (.72 + .45 * f) * st.pick(1, 1, 1.3))
    if C: o.append(cards(C, np.array(U), np.array(Rr), np.array(Sz), RNG(seed)))
    return join(o).map(lambda v: np.c_[v[:, :2], np.maximum(v[:, 2], .01)])
def cards(C, U, R, S, g, tint=None):
    """leaf cards facing -y: centre, cell of the leaf sheet, turn (in plane, tilt, yaw) in degrees, size"""
    C = np.asarray(C, float); n = len(C); Q = np.tile(ar((-.5, 0, -.5), (.5, 0, -.5), (.5, 0, .5), (-.5, 0, .5))[None], (n, 1, 1)) * np.asarray(S, float).reshape(n, 1, 1); M = rots('z', R[:, 2]) @ rots('x', R[:, 1]) @ rots('y', R[:, 0]); V = np.einsum('nij,nkj->nki', M, Q) + C[:, None]; cl = np.array([T.cell(int(u), 2) for u in U]); t = (.72 + .5 * g.random(n))[:, None] * (1 + (g.random((n, 3)) - .5) * .16); return quads(V, 'cityleaf', cuv(cl, g.random(n) < .5), t if tint is None else t * _t(tint, 1))
def bush(st, sx, sy, sz, seed=0, kind=(0, 0, 1), size=.45, dens=1., core=True, box_=False):
    """clipped or loose shrub standing on z=0: leaf cards over a dark core"""
    g = RNG(seed + 17); A = 2 * (sx + sy) * sz + sx * sy; n = max(6, int(A * 9 * dens / (1, 2.2, 6)[st.lod] / st.pick(1, 1.5, 2.2) * (.45 / size) ** 1.4)); d = nz(g.normal(size=(n, 3))); d[:, 2] = np.abs(d[:, 2])
    if box_: q = np.abs(d).max(1, keepdims=True); d = d / q
    C = d * ar(sx / 2, sy / 2, sz) * (.80 + .14 * g.random((n, 1))); yaw = np.degrees(np.arctan2(d[:, 0], -d[:, 1])); el = np.degrees(np.arcsin(np.clip(nz(d)[:, 2], -1, 1))); C[:, 2] = np.maximum(C[:, 2], size * .30); o = [cards(C, g.choice(kind, n), np.c_[g.normal(size=n) * 40, -el * .8 + g.normal(size=n) * 14, yaw + g.normal(size=n) * 18], size * (.7 + .6 * g.random(n)) * st.pick(1, 1, 1.35), g).tint(lambda v: (.55 + .45 * np.clip(v[:, 2] / sz, 0, 1))[:, None] * np.ones(3))]
    if core and st.lod < 2: q = loft([(.26, .02), (.35, sz * .25), (.32, sz * .52), (.14, sz * .70)], 'circle', n=9, m='cloth', r=0).sc(sx, sy, 1).tint(tc(st, '#1b2611', '#1d6b5a', '#0f120b')); o.append(q)
    return join(o)
def pot(st, r=.22, h=.36, seed=0, plant=.8, m='brick', tint=None, kind=(0, 0, 2, 3)):
    """flower pot with a plant"""
    g = RNG(seed); r = r * st.pick(1, 1, 1.15); t = (st.tints(1, .15, .05)[0] if m == 'brick' else 1) * _t(tint, 1)[0]; n = st.n(18); o = [lathe([(r * .66, 0), (r * .70, .02), (r * .94, h * .80), (r * 1.08, h * .82), (r * 1.08, h), (r * .90, h), (r * .86, h * .86)], n, m, r=.008, cap=False).tint(t), ngon(np.c_[circ(r * .88, n), np.full(n, h * .87)], 'soil')]
    if plant and not (st.k == 'H' and g.random() < .4): k = g.choice(kind); q = 3 if k == 3 else 0; o.append(bush(st, r * 3 * plant, r * 3 * plant, plant * (.75 + .4 * g.random()), seed, (k, k, q), .34 * plant + .10, 1.3, False).mv(0, 0, h * .7))
    return join(o)
def awning(st, w, d=1.3, drop=.45, tint=None, m='cloth', stripes=0, seed=0, val=.22, ribs=True):
    """sloping awning over a shop front: x 0..w, fixed at z=0, reaches to y=-d"""
    g = RNG(seed + 3); t = tc(st, '#8f2f2a', CORAL) if tint is None else tint; n = max(4, int(w / .28)) if not st.lod else 3; n += n % 2; X = np.linspace(0, w, n + 1); k = 5 if not st.lod else 2; f = np.linspace(0, 1, k); rib = X * 0 + 1; bel = np.abs(np.sin(X / w * np.pi * max(1, round(w / 1.4)))) * st.pick(.035, .14, .02); Z = -drop * f[None] ** st.pick(1., 1.15, 1.4) - bel[:, None] * np.sin(f * np.pi)[None]; P = np.stack([np.broadcast_to(X[:, None], Z.shape), np.broadcast_to(-d * f[None], Z.shape), Z], -1); vz = P[:, -1, 2] - val * (1 + st.pick(.1, .5, .35) * np.sin(np.arange(n + 1) * np.pi / st.pick(1, 1.7, 1)) * .5); P = np.concatenate([P, np.stack([X, np.full(n + 1, -d - .02), vz], 1)[:, None]], 1); C = np.repeat(np.arange(n), 1); o = []
    for i in range(n):
        if g.random() < st.pick(0, .07, 0): continue
        c = _t(tc(st, '#e6e1d2', CREAM), 1)[0] if stripes and i // stripes % 2 else _t(t, 1)[0]; q = grid(P[i:i + 2], m).tint(c * (.92 + .12 * g.random())); q = q if normals(q)[:, 2].sum() > 0 else q.flip(); o += [q, q.mv(0, .004, -.008).flip().tint((.62, .62, .62))]
    if ribs and st.lod < 2: xs = np.linspace(.03, w - .03, max(2, round(w / 2.2) + 1)); O = np.zeros(len(xs)); o.append(rods(np.c_[xs, O - .01, O - .03], np.c_[xs, O - d, O - drop - .03], .014, 6, 'metal', (.55, .55, .52))); o.append(rods(np.c_[xs, O - .01, O - drop - .35], np.c_[xs, O - d * .72, O - drop * .72 - .04], .011, 6, 'metal', (.55, .55, .52))); o.append(rods([(0, -d, -drop - .03)], [(w, -d, -drop - .03)], .014, 6, 'metal', (.55, .55, .52)))
    return join(o)
def shop(st, w, h, d=3., seed=0, lit=True, tint=None, stock=True, floor='cityterrazzo'):
    """interior of an open shop: x 0..w, z 0..h, y 0..d: shelves, counter, crates, tube lamps"""
    g = RNG(seed + 41); t = tc(st, '#d8d4c6', PEACH) if tint is None else tint; k = st.pick(.62, .30, .9); R = lambda: T.cell(g.choice(T.ROOM['shop'])); o = [quads([[(0, d, 0), (w, d, 0), (w, d, h), (0, d, h)]], 'cityroom', cuv([R()]), ar(1, 1, 1) * k * 1.1) if stock else quads([[(0, d, 0), (w, d, 0), (w, d, h), (0, d, h)]], 'plaster', None, t * k * .7), quads([[(0, 0, h), (0, d, h), (w, d, h), (w, 0, h)]], 'paint', None, t * k * .8), quads([[(0, 0, 0), (w, 0, 0), (w, d, 0), (0, d, 0)]], floor, None, ar(1, 1, 1) * k)]
    for s, Q in ((0, [(0, 0, 0), (0, d, 0), (0, d, h), (0, 0, h)]), (1, [(w, d, 0), (w, 0, 0), (w, 0, h), (w, d, h)])): o.append(quads([Q], 'cityroom', cuv([R()]), ar(1, 1, 1) * k * .85) if stock and g.random() < .6 else quads([Q], 'plaster', None, t * k * .8))
    if stock and st.lod < 2:
        cw = w * (.35 + .3 * g.random()); cx = cw / 2 + .1 if g.random() < .5 else w - cw / 2 - .1; ct = tc(st, '#7d5a3c', PLUM); o += [boxes([[cx, .75, .45]], [[cw, .5, .9]], .015 * st.bev, 'teak', ct), boxes([[cx, .75, .92]], [[cw + .06, .56, .05]], .01 * st.bev, 'teak', ct * 1.2)]; n = int(st.pick(26, 8, 14)); pal = [hexc(x) for x in st.pick(['#c2452f', '#e0b04a', '#4d7f55', '#e9e2d0', '#466b93', '#c98a56'], ['#41241d', '#4b3e22', '#2a352b', '#57534a', '#2a3138', '#4a3a2a'], [CORAL, GOLD, TEAL, CREAM, PLUM, PEACH])]; s = .10 + .18 * g.random((n, 3)); fl = g.random(n) < .45; C = np.c_[np.where(fl, cx + (g.random(n) - .5) * (cw - .3), .15 + g.random(n) * (w - .3)), np.where(fl, .75 + (g.random(n) - .5) * .25, .5 + g.random(n) * 1.3), np.where(fl, .945, 0) + s[:, 2] / 2]; o.append(boxes(C, s, .008 * st.bev, 'plastic', np.array([pal[i] for i in g.integers(0, 6, n)]) * (.7 + .4 * g.random((n, 1))), rots('z', g.normal(size=n) * 14)))
    if st.lod < 2: q = ar(w / 2, min(d * .45, 1.4), h - .07); o.append(boxes([q], [[min(1.2, w * .6), .10, .06]], .01, 'metal', (.8, .8, .78))); o.append(quads([[q + ar(-.55, .03, -.035), q + ar(.55, .03, -.035), q + ar(.55, -.03, -.035), q + ar(-.55, -.03, -.035)]], 'glowwhite' if lit and not (st.k == 'H') else 'plastic'))
    return join(o)
def fluor(st, w=1.2, on=True):
    """tube lamp hanging face down, top at z=0"""
    on = on if st.k != 'H' else on == 2; return boxes([[0, 0, -.03]], [[w, .11, .06]], .008, 'metal', (.85, .85, .82)) + rods([(-w / 2 + .05, 0, -.078)], [(w / 2 - .05, 0, -.078)], .014, 7, st.pick('glowwhite', 'glowcold', 'glowwhite') if on else 'plastic')
def stairs(st, w, h, run, m='concrete', n=None, tint=None, nose=True):
    """solid flight rising towards +y, foot at y=0; every step has a nosing"""
    n = n or max(1, round(h / .165)); n = max(1, n if not st.lod else n // (2 * st.lod)); r, t = run / n, h / n; k = np.arange(n); g = RNG(n); p = boxes(np.c_[np.zeros(n), (r * k + run) / 2, t * (k + .5)], np.c_[np.full(n, w), run - r * k, np.full(n, t)], .012 * st.bev, m, None, grain=0, rnd=.3); p = p.tint(tint) if tint is not None else p; return p
def tank(st, r=.55, h=1.5, tint=None):
    """water tank on the roof"""
    s = tint is None and st.k != 'S'; return lathe([(r * .9, 0), (r, .05), (r, h * .30), (r * 1.03, h * .32), (r, h * .34), (r, h * .62), (r * 1.03, h * .64), (r, h * .66), (r, h * .85), (r * .55, h), (r * .25, h + .02), (r * .22, h + .08), (.01, h + .09)], st.n(20), 'steel' if s else 'metal', r=.01).tint(tc(st, '#ffffff', CORAL) if tint is None else tint)
def arcs(H, rise, n):
    """points of the arch in the opening H from right spring to left spring"""
    a, b, c, e = H; r = (c - a) / 2; rise = min(rise or r, e - b); t = np.linspace(0, np.pi, n + 1); return np.stack([(a + c) / 2 + r * np.cos(t), e - rise + rise * np.sin(t)], 1)
def arch(st, H, rise=None, d=.2, m='paint', tint=None, trim=None, tw=.14, to=.05, tm=None, ttint=None, key=False):
    """fills the top corners of rectangular openings so that they become arches (rise None: half round); trim adds a moulding round the arch"""
    n = st.n(st.pick(14, 14, 18), 6); o = []
    for h in np.asarray(H, float).reshape(-1, 4):
        A = arcs(h, rise, n); a, b, c, e = h; P = np.r_[[[a, A[-1, 1]], [a, e - .001], [c, e - .001]], A[:-1]]; P = P[np.linalg.norm(P - np.roll(P, 1, 0), axis=1) > 1e-4]; V = np.c_[P[:, 0], np.zeros(len(P)), P[:, 1]]; q = [ngon(V[::-1], m)]; q[0] = wuv(q[0] if normals(q[0])[:, 1].sum() < 0 else q[0].flip()); s = quads(np.stack([np.c_[A[1:, 0], np.zeros(n), A[1:, 1]], np.c_[A[:-1, 0], np.zeros(n), A[:-1, 1]], np.c_[A[:-1, 0], np.full(n, d), A[:-1, 1]], np.c_[A[1:, 0], np.full(n, d), A[1:, 1]]], 1), m); s = s if normals(s)[n // 2 * 4, 2] < 0 else s.flip(); q.append(s.tint((.86, .85, .84))); p = join(q); o.append(p.tint(tint) if tint is not None else p)
        if trim: Q = np.c_[A[:, 0], np.full(n + 1, -to / 2 + .01), A[:, 1]]; Q = np.r_[[[c, Q[0, 1], b]], Q, [[a, Q[0, 1], b]]] if trim == 'full' else Q; o.append(sweep(Q + 0, rect(to + .02, tw, .01 * st.bev) + [0, tw / 2], tm or m, up=(0, 0, 1)) if False else trimline(st, Q, tw, to, tm or m, ttint))
        if key: o.append(prism([(-.07, 0), (.07, 0), (.11, tw * 1.7), (-.11, tw * 1.7)], to * 2.2, .01, tm or m).mv((a + c) / 2, -to * .6, e - .01).tint(np.ones(3) if ttint is None else ttint))
    return join(o)
def inner(st, L, h, H, rise, m, tint, y):
    """inner face of an arcade wall of thickness y (wall() has a front only): the same openings and arch corners, seen from the walk behind"""
    if st.k == 'S': return Part()
    Q = [(L - c, b, L - a, e) for a, b, c, e in H]; return (wall(st, L, h, Q, m, .004, tint, dirt=0, seed=77) + arch(st, Q, rise, .004, m, tint)).rot('z', 180).mv(L, y, 0)
def trimline(st, Q, tw, to, m, tint=None):
    """flat moulding of width tw that follows the line Q on the wall, on its outer side"""
    P = Q[:, [0, 2]]; d = nz(np.gradient(P, axis=0)); N = np.stack([d[:, 1], -d[:, 0]], 1); a, b = P, P + N * tw; y0, y1 = .0, -to; c = min(.012 * st.bev, to * .4, tw * .3); L = [np.c_[a[:, 0], np.full(len(a), y0), a[:, 1]], np.c_[a[:, 0], np.full(len(a), y1 + c), a[:, 1]], np.c_[(a + N * c)[:, 0], np.full(len(a), y1), (a + N * c)[:, 1]], np.c_[(b - N * c)[:, 0], np.full(len(a), y1), (b - N * c)[:, 1]], np.c_[b[:, 0], np.full(len(a), y1 + c), b[:, 1]], np.c_[b[:, 0], np.full(len(a), y0), b[:, 1]]]; p = grid(np.stack(L, 1), m); p = p if normals(p)[len(L) * (len(P) // 2) + 2, 1] < 0 else p.flip(); return p.tint(tint) if tint is not None else p
def glows(st): return st.pick('glow', 'glowcold', 'glow')
# ------------------------------------------------------------------ shophouses
def hut(st, x, y, z, w=1.9, d=2.4, h=2.3, tint=None):
    """stair head on a flat roof"""
    o = [edge(wall(st, L, h, [(.5, 0, 1.3, 2.0)] if i == 0 else (), 'paint', tint=tint, seed=i), a, b) for i, (a, b, L) in enumerate((((0, 0), (w, 0), w), ((w, 0), (w, d), d), ((w, d), (0, d), w), ((0, d), (0, 0), d)))]; o += [bars([[.5, 0, 1.3, 2.0]], .08, .04, .006, 'metal', tc(st, '#6d7a72', PLUM)), ring(st, rectp(0, 0, w, d), [(.0, h), (.15, h), (.15, h + .12), (0, h + .12)], 'concrete'), slab(off(rectp(0, 0, w, d), .13), h + .12)]; return join(o).mv(x, y, z)
def antenna(st, h=2.4, seed=0):
    g = RNG(seed); o = [rods([(0, 0, 0)], [(0, 0, h)], .018, 5, 'steel')]; n = 7; y = np.linspace(-.6, .6, n); L = np.linspace(.62, .30, n) / 2; o += [rods([(0, -.65, h - .1)], [(0, .65, h - .1)], .010, 4, 'steel'), rods(np.c_[-L, y, np.full(n, h - .1)], np.c_[L, y, np.full(n, h - .1)], .006, 4, 'steel')]; return join(o).rot('z', g.random() * 360).rot('x', g.normal() * st.pick(2, 9, 0))
def shell(st, W, D, H, tint, seed=0, fl=(3.6, 6.9), par=.9, party=True, tk=True, back=True):
    """sides, back and roof of a row house whose front wall is made elsewhere: x 0..W, y 0..D"""
    g = RNG(seed + 7); t2 = _t(tint, 1)[0] * .86; o = []; T_ = H + par
    for a, b in (((W, 0), (W, D)), ((0, D), (0, 0))): o.append(edge(wall(st, D, T_, (), 'paint', tint=t2, seg=st.pick(2.4, .6, 2.4), seed=seed + 1, dirt=1.5), a, b))
    if back:
        h = [(.5, .0, 1.35, 2.05)] + [(x, z + .9, x + 1.0, z + 2.2) for z in fl for x in (.5, W - 1.6)]; b = wall(st, W, T_, h, 'paint', .14, t2, seed=seed + 2, dirt=1.5) + wins(st, h[1:], .07, 2, seed=seed, tint=tc(st, '#8d9693', PLUM)) + sills(st, h[1:], 'concrete') + bars([h[0]], .07, .04, .006, 'metal', tc(st, '#7b6b58', PLUM)) + pipe(st, W / 2 + .1, 0, H) + pipe(st, W / 2 - .1, 0, H * .9, .03, tint=(.5, .5, .48)); b = b + join([ac(st, seed + i).mv(W - 1.1, 0, z + .05) for i, z in enumerate(fl)]); o.append(edge(b, (W, D), (0, D)))
    R = rectp(0, 0, W, D); o += [slab(off(R, -.02), H + .02, 'concrete', (.8, .79, .76)), ring(st, R, [(-.16, H + .02), (-.16, T_)], 'paint', .01, 0, st.pick(3., .5, 3.), tint=t2 * .9, seed=seed).flip(), ring(st, R, [(-.17, T_ - .001), (.05, T_ - .001), (.05, T_ + .09), (-.17, T_ + .09)], 'concrete', .01, .01, st.pick(3., .5, 3.), (.86, .85, .82), .8)]; o = [crumble(st, join(o), T_ + .09, .8, seed)]
    if tk: o.append(tank(st, .5, 1.35).mv(W * .72, D * .66, H + .32)); o.append(boxes([[W * .72 - .45, D * .66, H + .17], [W * .72 + .45, D * .66, H + .17]], [[.2, 1.1, .30]], .01, 'concrete')); o.append(hut(st, .35, D * .62, H, 1.6, 2.4, 2.2, t2)); o.append(antenna(st, 2.6, seed).mv(W * .3, D * .3, H))
    return join(o)
def meter(st, x, z, n=2):
    """electric meters and conduit"""
    o = [boxes([[x + i * .24, -.07, z] for i in range(n)], [[.18, .13, .26]], .02, 'metal', (.55, .57, .56)), rods([(x + i * .24, -.03, z + .12) for i in range(n)], [(x + i * .24, -.03, z + 1.0) for i in range(n)], .012, 5, 'plastic', (.75, .74, .7))]; return join(o)
def house(st, v, seed, W=4., D=12.):
    """row house 4 m wide, three floors. v = A fins, B shutters and stucco, C balconies, D renovated"""
    g = RNG(seed); f1, f2, H = 3.7, 7.0, 10.3; f = .0; o = []; K_ = st.k; lit = lambda n: [int(g.integers(n))] if K_ == 'S' or (K_ == 'N' and g.random() < .5) or (K_ == 'H' and seed % 4 < 2) else ()
    base = {'A': tc(st, '#d9cfae', PEACH), 'B': tc(st, '#e3c98d', CREAM), 'C': tc(st, '#a9c3b4', TEAL), 'D': tc(st, '#e9e6de', CORAL)}[v]; tr = {'A': tc(st, '#8d8a7e', CREAM), 'B': tc(st, '#f0ebdd', PEACH), 'C': tc(st, '#e6e4da', CREAM), 'D': tc(st, '#34373a', PLUM)}[v]; o.append(shell(st, W, D, H, base, seed, (f1, f2), .3 if v == 'B' else .9, tk=v != 'B'))
    S0 = (.22, 0, W - .22, 2.95)                                              # shop opening, interior and the slab above it
    cw = {'A': .55, 'B': .2, 'C': 1.25, 'D': .3}[v]
    if v == 'A':
        n = st.pick(2, 2, 1); w0 = (W - .5) / n; hw = [(.25 + i * w0 + .10, z + .85, .25 + (i + 1) * w0 - .10, z + 2.75) for z in (f1, f2) for i in range(n)]; o.append(crumble(st, wall(st, W, H + .9, [S0] + hw, 'paint', .2, base, seg=st.pick(2.4, .6, 2.4), seed=seed), H + .99, .8, seed)); o.append(wins(st, hw, .10, 3 if n == 1 else 2, (.72,), seed=seed, lit=lit(len(hw)), glow=glows(st), board=st.pick(0, .3, 0), bar=st.pick(7, 7, 0), tint=tc(st, '#c9ccc8', CREAM)))
        fx = np.linspace(.0, W, 2 * n + 1) if st.k != 'S' else ar(0, W); fx = np.clip(fx, .06, W - .06); o.append(boxes(np.c_[fx, np.full(len(fx), -.27), np.full(len(fx), (f1 + H) / 2 + .25)], [[.12 * st.pick(1, 1, 2), .56, H - f1 + .7]], .012 * st.bev, 'paint', tr * ar(1, 1, 1), grain=0))
        for z in (f1 + .80, f1 + 2.80, f2 + .80, f2 + 2.80): o.append(boxes([[W / 2, -.21, z]], [[W - .24, .42, .09 * st.pick(1, 1, 1.6)]], .01 * st.bev, 'paint', tr))
        k = 9; bx = [(x, z) for z in (f1 + .42, f2 + .42) for x in np.linspace(.35, W - .35, k)]; o.append(boxes([[x, -.045, z] for x, z in bx], [[.30 * st.pick(1, 1, 1.15), .09, .52]], .03 * st.bev, 'paint', base * 1.04)); o.append(boxes([[x, -.09, z] for x, z in bx], [[.16, .02, .36]], .008, 'paint', base * .62)); [o.append(ac(st, seed + 3 + i).mv(x, -.42, z)) for i, (x, z) in enumerate(((.8, f1 + .86), (W - .9, f2 + .86))) if st.k != 'S' or i == 0]
    if v == 'B':
        m = st.pick(3, 3, 2); w0 = W / m; ww = st.pick(.80, .80, 1.15); hw = [((i + .5) * w0 - ww / 2, z + .55, (i + .5) * w0 + ww / 2, z + 2.55) for z in (f1, f2) for i in range(m)]; o.append(wall(st, W, H + .3, [S0] + hw, 'paint', .24, base, seed=seed)); ri = st.pick(.22, .22, None); top = hw[m:]; o.append(arch(st, top, ri, .24, 'paint', base, True, .11, .05, None, tr, True)); o.append(wins(st, hw, .16, 2, (.70,), seed=seed, lit=lit(len(hw)), glow=glows(st), tint=tc(st, '#e6dcc4', PLUM))); hs = [(a, b, c, e - (.55 if st.k == 'S' and i >= m else .25 if i >= m else 0)) for i, (a, b, c, e) in enumerate(hw)]; o.append(shutters(st, hs, -.01, tc(st, '#4f7f74', TEAL), seed=seed, op=.75)); o.append(sills(st, hw, 'paint', tr, lintel=0)); o.append(bars([(a - .14, e + .02, c + .14, e + .12) for a, b, c, e in hw[:m]], -.09, .12, .012, 'paint', tr))
        for z, q in ((f1 - .02, .14), (f2 - .02, .12), (H - .12, .30)): o.append(ledge(st, [(0, z), (q * .35, z + .02), (q * .35, z + .08), (q * .7, z + .12), (q, z + .16), (q, z + .26), (0, z + .30)], 0, W, 'paint', tr))
        for x in (.11, W - .11): o += [boxes([[x, -.04, (f1 + H) / 2]], [[.22, .10, H - f1 - .3]], .015 * st.bev, 'paint', tr), boxes([[x, -.06, H - .28], [x, -.06, f1 + .40]], [[.28, .14, .10]], .015 * st.bev, 'paint', tr)]
        if st.k != 'S': o.append(quads([[(W - .02, .26, H - .75), (.02, .26, H - .75), (.02, .26, H + .28), (W - .02, .26, H + .28)], [(.02, 0, H + .28), (W - .02, 0, H + .28), (W - .02, .26, H + .28), (.02, .26, H + .28)]], 'paint', None, tr * .9))   # back and top of the wall under the balustrade
        o.append(baluster(st, (.2, .02, H + .28), (W - .2, .02, H + .28), .80, 'paint', tr)); P = [(-1.0, 0), (1.0, 0), (1.0, .85), (.75, .95), (.62, 1.25), (.30, 1.48), (0, 1.62), (-.30, 1.48), (-.62, 1.25), (-.75, .95), (-1.0, .85)]; o += [prism(P, .26, .03 * st.bev, 'paint').tint(base).mv(W / 2, .02, H + .28), trimline(st, np.c_[ar(*P)[2:][:, 0], np.full(9, -.11), ar(*P)[2:][:, 1]][::1], -.10, .06, 'paint', tr).mv(W / 2, 0, H + .28), text(st, 'year', .30, .03, 'paint', tr * .9).mv(W / 2, -.11, H + .28 + .50)]
    if v == 'C':
        hw = [(.9, z + .12, W - .9, z + 2.45) for z in (f1, f2)]; o.append(crumble(st, wall(st, W, H + .9, [S0] + hw, 'paint', .2, base, seg=st.pick(2.4, .6, 2.4), seed=seed), H + .99, .8, seed)); o.append(wins(st, hw, .10, 3, (.80,), seed=seed, lit=lit(2), glow=glows(st), fw=.06, tint=tc(st, '#6b4a34', PLUM), m='teak' if K_ != 'S' else 'metal', board=st.pick(0, .5, 0)))
        for i, z in enumerate((f1, f2)):
            if K_ == 'S': P = np.r_[[(0, 0), (W, 0)][::-1], np.c_[W / 2 - (W / 2 - .02) * np.cos(np.linspace(0, np.pi, 15)), -.35 - .95 * np.sin(np.linspace(0, np.pi, 15))]]; P = P if area(P) > 0 else P[::-1]
            else: P = rectp(.02, -cw, W - .02, 0)
            o.append(ring(st, P, [(-.02, z - .14), (0, z - .14), (0, z + .06), (-.02, z + .06)], 'paint', .012, .01, tint=tr)); o.append(slab(off(P, -.01), z + .06, 'citytile', tc(st, '#c98f72', PEACH))); o.append(slab(off(P, -.01), z - .14, 'paint', tr * .8, False)); q = [(W - .06, -.02), (W - .06, -cw + .05), (.06, -cw + .05), (.06, -.02)] if K_ != 'S' else [tuple(x) for x in off(P, -.07)[2 if area(P) > 0 else 0:]]
            if K_ == 'S': q = [(a, b) for a, b in off(P, -.08) if b < -.25]
            for a, b in zip(q[:-1], q[1:]): o.append(rail(st, (*a, z + .06), (*b, z + .06), .95, 'bar', 'metal', tc(st, '#3d5a50', GOLD)))
            for j in range(int(g.integers(2, 5)) if K_ != 'H' else 2): o.append(pot(st, .13 + .05 * g.random(), .24, seed * 7 + i * 5 + j, .55 + .3 * g.random()).mv(.4 + g.random() * (W - .8), -cw + .30, z + .06))
            if i == 0 or K_ == 'N': o.append(ac(st, seed + i).mv(.48, -.02, z + 1.75) if i else ac(st, seed).mv(W - .48, 0, z + 1.7))
        if K_ != 'S': q = corr(st, W, 1.75, seed=seed, tint=tc(st, '#9fb3a8', TEAL)).rot('x', 14).mv(W / 2, -1.62, H - .58); o += [q, beams([(x, -1.6, H - .66) for x in (.1, W / 2, W - .1)], [(x, .0, H - .22) for x in (.1, W / 2, W - .1)], .05, .05, 0, 'metal', (.4, .42, .4)), beams([(x, -1.4, H - .62) for x in (.1, W - .1)], [(x, -.02, H - 1.3) for x in (.1, W - .1)], .04, .04, 0, 'metal', (.4, .42, .4))]
        if K_ == 'N': n = 6; X = np.linspace(.6, W - .8, n); o += [rods([(.2, -cw + .45, f2 + 2.15)], [(W - .2, -cw + .45, f2 + 2.15)], .008, 4, 'plastic'), join([curtains([[x, f2 + 1.35 - .3 * g.random(), x + .42, f2 + 2.14]], -cw + .45, st.tints(1, .3, .35)[0] * ar(.8, .8, .85)) for x in X])]
    if v == 'D':
        hw = [(.45, f1 + .55, W - .45, f1 + 2.75), (.45, f2 + .55, W - .45, f2 + 2.75)]; mt = 'brickwall' if K_ != 'S' else 'paint'; o.append(crumble(st, wall(st, W, H + .9, [S0] + hw, mt, .26, tc(st, '#cfc3bb', CORAL), seg=st.pick(2.4, .6, 2.4), seed=seed), H + .99, .8, seed))
        if K_ == 'S': o.append(arch(st, hw, None if K_ == 'S' else .3, .26, mt, tc(st, '#cfc3bb', CORAL), True, .18, .07, 'paint', hexc(CREAM)))
        o.append(wins(st, hw, .16, 4, (.33, .66), seed=seed, fw=.035, tint=tr, lit=lit(2), glow=glows(st), kind='office', broken=st.pick(0, .34, 0)))
        if K_ != 'S': o.append(bars([(.33, z + .43, W - .33, z + .55) for z in (f1, f2)] + [(.33, z + 2.75, W - .33, z + 2.95) for z in (f1, f2)], -.06, .16, .012, 'concrete', (.95, .94, .9)))
        sl = np.arange(.45, W - .4, .11 * st.pick(1, 1, 2)); sl = sl[RNG(seed).random(len(sl)) > st.pick(0, .2, 0)]; k = sl > (W * .56 if K_ != 'S' else W * .70); sl = sl[k]; o.append(bars(np.c_[sl, np.full(len(sl), f1 + 2.98), sl + .05 * st.pick(1, 1, 1.6), np.full(len(sl), H + .85)], -.12, .05, .004, 'teak', st.tints(len(sl), .2, .04))); o.append(bars([(sl[0], z, sl[-1] + .05, z + .05) for z in (f1 + 3.3, H - .5)], -.07, .05, 0, 'metal', (.2, .2, .2)))
        for i in range(4): o.append(pot(st, .15, .30, seed + i, .7, 'concrete', None, (0, 1, 3)).mv(.55 + i * .42, -.0, f1 + .55) if False else pot(st, .13, .22, seed + i, .55, 'concrete', None, (0, 1, 3)).mv(.62 + i * .36, .02, f2 + .55 + .001))
        o.append(boxes([[.95, -.16, f1 + .30]], [[1.0, .30, .22]], .02 * st.bev, 'concrete')); o.append(bush(st, 1.0, .5, .5, seed, (0, 1, 3), .36).mv(.95, -.2, f1 + .36))
    # ground floor
    dz = 2.95; ins = .28; o.append(shop(st, W - .44, dz, 3.4, seed, lit=g.random() < .8, stock=K_ != 'H' or seed % 3 == 0).mv(.22, ins + .02, .001)); op = {'A': st.pick(1., .35, 1.), 'B': st.pick(1., .0, 1), 'C': st.pick(.55, .12, .7), 'D': 2}[v]; o.append(bars([(.22, 0, W - .22, .06)], .02, .30, .01, 'concrete'))
    if op == 2:                                                               # glass shop front
        e = [(.22, .06, W - .22, dz)]; f_ = tr; o.append(bars([(.22, .06, .30, dz), (W - .30, .06, W - .22, dz), (.30, dz - .10, W - .30, dz), (.30, .06, W - .30, .30), (1.55, .30, 1.61, dz - .1), (2.55, .30, 2.61, dz - .1), (1.61, 2.18, 2.55, 2.24)], .10, .06, .006, 'metal', f_)); o.append(quads(rq([(.30, .30, 1.55, dz - .1), (2.61, .30, W - .30, dz - .1)], .13), 'cityroom', cuv([T.cell(5), T.cell(7)])) if K_ != 'H' else shards([(.30, .30, 1.55, dz - .1), (2.61, .30, W - .30, dz - .1)], .13, g)); dl = quads(rq([(0, .06, .86, 2.1)], 0), 'cityroom', cuv([T.cell(6)])) + bars([(0, 0, .06, 2.12), (.82, 0, .88, 2.12), (.06, 2.04, .82, 2.12), (.06, 0, .82, .12)], -.02, .04, .004, 'metal', f_) + rods([(.76, -.07, .8)], [(.76, -.07, 1.4)], .012, 6, 'steel'); o.append(dl.rot('z', st.pick(38, 71, 30)).mv(1.65, .13, .06))
    else: o.append(roller(st, W - .44, dz, op, tc(st, ('#b4bcb6', '#c4a878', '#8fa6b4')['ABC'.index(v)], (TEAL, GOLD, CORAL)['ABC'.index(v)]), seed).mv(.22, .06, 0))
    if v != 'C':
        t_ = tr; P = [(0, dz + .12), (.95, dz + .12), (.95, dz + .30), (0, dz + .34)] if K_ != 'S' else [(0, dz + .10), (.9, dz + .16), (1.05, dz + .26), (.9, dz + .38), (0, dz + .42)]; o.append(ledge(st, P, 0.02, W - .02, 'paint', t_ if v != 'D' else tc(st, '#4a4d50', PLUM), .02, dirt=1)) if v != 'B' else None
        if v == 'A': o.append(awning(st, W - .3, 1.35, .42, tc(st, '#2f6b4c', CORAL), stripes=st.pick(0, 0, 2), seed=seed).mv(.15, -.93, dz + .16))
        if v == 'B': o.append(awning(st, W - .1, 1.7, .55, tc(st, '#a8443a', TEAL), stripes=2, seed=seed).mv(.05, -.02, dz + .22))
    sg = dict(A=0, B=1, C=9, D=2)[v]; w_ = dict(A=3.2, B=0, C=2.6, D=0)[v]
    if w_: o.append(sign(st, sg, w_, w_ / 4.2, .10, lamp=v == 'A').rot('y', st.pick(0, 4 * (g.random() - .5), 0)).mv(W / 2, -.0 if v == 'C' else -.97, dz + (.36 if v == 'C' else .62) + .05))
    if v in 'BD': o.append(sign(st, dict(B=1, D=2)[v], .55, 2.1, .14, True, True).rot('z', 90 if False else -90).mv(W - .30, -.75, f1 + 1.6)); o.append(beams([(W - .23, -.02, f1 + z) for z in (.8, 2.4)], [(W - .23, -.95, f1 + z) for z in (.8, 2.4)], .04, .04, 0, 'metal', (.3, .3, .3)))
    if v == 'D': o.append(text(st, 'cafeen', .34, .06, 'metal', tc(st, '#2b2b2b', GOLD, '#4a463c')).mv(W * .5, -.96, dz + .36))
    o.append(meter(st, W - .55 if v == 'A' else .20, dz + .75 if v == 'C' else f1 + .1, 2)); o.append(pipe(st, .10 if v != 'B' else W - .30, .0, H, .04))
    if K_ == 'H': o.append(vines(st, W, H * .9, 5 if v in 'AC' else 3, seed, dens=.9).mv(0, -.04, 0)); o.append(vines(st, W, 3.2, 4, seed + 1, True).mv(0, -.12, H - 2.3))
    if K_ == 'N' and v == 'C': o.append(vines(st, 1.4, 5.5, 3, seed, flower=True, dens=.9).mv(.05, -cw - .02, 0))
    o.append(boxes([[W / 2, -.35, .06]], [[W, .72, .12]], .015 * st.bev, 'concrete')); return sag(st, join(o), W, .10, 2.4, 9., 0, seed).mv(-W / 2, -D / 2, 0)
@asset('Shophouse_A', 'City', 'ตึกแถว ก')
def sh_a(st): return house(st, 'A', 11)
@asset('Shophouse_B', 'City', 'ตึกแถว ข (ปูนปั้น)')
def sh_b(st): return house(st, 'B', 24)
@asset('Shophouse_C', 'City', 'ตึกแถว ค (ระเบียง)')
def sh_c(st): return house(st, 'C', 37)
@asset('Shophouse_D', 'City', 'ตึกแถว ง (ปรับปรุงใหม่)')
def sh_d(st): return house(st, 'D', 45)
def gab(st, W, y0, y1, H, E, m='rooftile', tint=(1, 1, 1), bow=.30, wood='teakdark', wt=None, fin='kalae', board=True, bw=.22, seed=0, face=True, split=None, soffit=True, rc=None):
    """light gable roof along y: W half width at the eaves, H ridge, E eave height; bargeboards, ridge capping and crossed kalae or a curved chofa. split: upper roof over a lower skirt"""
    b = bow * st.pick(.42, .42, .75); S_ = [K.curve((0, H), (W, E), b, 10)] if not split else [K.curve((0, H), (W * split, E + (H - E) * (1 - split) ** 1.1), b, 9), K.curve((W * split - .3, E + (H - E) * (1 - split) ** 1.1 - split * .6), (W, E), b * .8, 7)]; o = []; k = st.pick(1, 1, 1.45); wt = _t(wt, 1)[0]
    for j, cv in enumerate(S_):
        a = courses(st, cv, y0, y1, seed + j, m, tint); o += [a, courses(st, cv, -y1, -y0, seed + j + 5, m, tint).rot('z', 180)]; q = cv if len(cv) < 9 else cv[::2] if len(cv) % 2 else np.r_[cv[:-1:2], cv[-1:]]
        for s in (-1, 1):
            for y in (y0 - .03, y1 + .03)[:2 if face else 1]: o.append(sweep(np.c_[s * q[:, 0], np.full(len(q), y), q[:, 1] - bw * .2], rect(.07 * k, bw * k, .01), wood, up=(0, 0, 1)).tint(wt))
            x, z = cv[-1]; zb = cv[cv[:, 0] > x - .24, 1].min() - st.pick(.07, .12, .07); o += [boxes([[s * (x + .010), (y0 + y1) / 2, (zb + z) / 2 + .008]], [[.018, y1 - y0, z - zb + .016]], 0, wood, wt * .8)] if st.k != 'S' else []   # lip board that closes the edge between boarding and tiles
            o.append(beams([(s * (x - .06), y0, z - .10)], [(s * (x - .06), y1, z - .10)], .05, .14 * k, .006, wood, wt))
        if j == 0 and split: o += [beams([(s * (cv[-1, 0] - .2), y0 + .1, cv[-1, 1] - .2)], [(s * (cv[-1, 0] - .2), y1 - .1, cv[-1, 1] - .2)], .06, .45, 0, wood, wt) for s in (-1, 1)]
    o.append(ridge(st, (0, y0 - .04, H + .03), (0, y1 + .04, H + .03), .11, rc or m, tint if not rc else (1, 1, 1)))
    for y, f in ((y0 - .05, 1), (y1 + .05, -1))[:2 if face else 1]:                # face=False: the back end is buried in a larger roof
        if fin == 'kalae': a = min(.95, .34 * W) * k; t = nz(S_[0][0] - S_[0][1]); L = [np.array([(s * -.10 * a, 0, H - .22 * a), (s * .28 * a, 0, H + .42 * a), (s * .40 * a, 0, H + .78 * a), (s * .62 * a, 0, H + 1.0 * a)]) for s in (-1, 1)]; o += [K.horn(q, ar(.085, .085, .07, .02) * a * 1.2, wood, .5, 8, up=(0, 1, 0)).mv(0, y - .03 * i, 0).tint(wt) for i, q in enumerate(L)]
        elif fin: c = K.chofa(st, fin if not isinstance(fin, str) else 1., rc or wood); o.append((c if f > 0 else c.rot('z', 180)).mv(0, y, H))
        if board and (face or f > 0):
            cv = np.concatenate(S_); zb = E + .12; z = np.linspace(H - .12, zb, 9); x = np.interp(-z, -cv[:, 1], cv[:, 0]) - .10; P = np.r_[np.c_[x, z], np.c_[-x, z][::-1]]; P = P[np.linalg.norm(P - np.roll(P, 1, 0), axis=1) > .004]; yy = y + f * .38; o.append(prism(P, .06, 0, wood).tint(wt * .9).mv(0, yy, 0)); n = max(2, int(2 * W / .34)); xs = np.linspace(-W, W, n + 1)[1:-1]; zz = np.interp(np.abs(xs), np.r_[x[0], x], np.r_[H, z]) - .06; u = zz > zb + .15; o.append(boxes(np.c_[xs[u], np.full(u.sum(), yy - f * .045), (zz[u] + zb) / 2], np.c_[np.full(u.sum(), .045 * k), np.full(u.sum(), .03), zz[u] - zb], 0, wood, wt * 1.15)); o.append(boxes([[0, yy - f * .05, zb + .06]], [[2 * x[-1], .07, .16 * k]], .01, wood, wt * 1.1))
    if soffit: c = S_[-1]; o += [quads([[(-W + .1, y0 + .02, E - .03), (W - .1, y0 + .02, E - .03), (W - .1, y1 - .02, E - .03), (-W + .1, y1 - .02, E - .03)][::-1]], wood, None, wt * .7), quads([[(-W + .1, y0 + .02, E - .02), (W - .1, y0 + .02, E - .02), (W - .1, y1 - .02, E - .02), (-W + .1, y1 - .02, E - .02)]], wood, None, wt * .6)]
    return join(o)
# ------------------------------------------------------------------ Kad Suan Kaew
def kb(st): return st.pick(ar(.80, .86, .90), ar(.76, .74, .74), ar(1.05, .92, .90))   # its bricks are browner than those of the old city
def brickcol(st, r, h, z1=0., m='brickwall', seed=0, real=0.):
    """round brick column with a soldier course at head and foot; real = height built of single bricks"""
    o = [lathe([(r, real), (r, h)], st.n(st.pick(28, 28, 32), 8), m, cap=False).tint(kb(st)), lathe([(r + .02, h - .55), (r + .10, h - .50), (r + .10, h - .06), (r + .22, h)], st.n(28, 8), 'concrete', r=.015, cap=False).tint(tc(st, '#a58d7c', CREAM))]
    if real: b = K.bricks(st, 2 * np.pi * r, real, seed); a = b.v[:, 0] / r; q = r - b.v[:, 1]; o.append(b.cp(v=np.stack([q * np.sin(a), -q * np.cos(a), b.v[:, 2]], 1)).tint(kb(st) * RB)); o.append(cyl(r - .02, r - .02, real, st.n(28, 8), 0, 'concrete').tint((.5, .42, .36)))
    o.append(lathe([(r + .12, 0), (r + .12, .16), (r + .04, .22), (r, .22)], st.n(28, 8), 'concrete', r=.02, cap=False).tint(tc(st, '#8f8479', PLUM))); return join(o)
def fret(st, w, h, d=.05, m='teakdark', cell=.30, tint=None):
    """pierced wooden frieze hanging from z=0: frame, crossed bars and small rosettes, scalloped lower edge"""
    c = cell * st.pick(1, 1, 1.7); n = max(2, round(w / c)); c = w / n; o = [boxes([[0, 0, -.04], [0, 0, -h]], [[w, d + .05, .08 * st.pick(1, 1, 1.5)]], .01 * st.bev, m, tint)]
    if st.lod > 1: return join(o + [boxes([[0, 0, -h / 2]], [[w, d * .5, h]], 0, m, tint)])
    X = -w / 2 + np.arange(n) * c; A = np.r_[np.c_[X, 0 * X, 0 * X - h], np.c_[X, 0 * X, 0 * X]]; B = np.r_[np.c_[X + c, 0 * X, 0 * X], np.c_[X + c, 0 * X, 0 * X - h]]; g = RNG(int(w * 100)); k = g.random(len(A)) > st.pick(0, .1, 0); o.append(beams(A[k], B[k], d * .6, .035 * st.pick(1, 1, 1.6), 0, m, tint)); o.append(boxes(np.c_[X + c / 2, 0 * X, 0 * X - h / 2], [[.10 * st.pick(1, 1, 1.6), d, .10 * st.pick(1, 1, 1.6)]], .015, m, tint, rots('y', np.full(n, 45.))))
    lf = prism([(-c * .46, 0), (c * .46, 0), (c * .30, -.10), (0, -.17), (-c * .30, -.10)], d, .006, m); o.append(arr(lf, None, np.c_[X + c / 2, 0 * X, 0 * X - h - .03][g.random(n) > st.pick(0, .12, 0)], None, None if tint is None else _t(tint, 1) * np.ones((1, 3)))) if tint is None else None; return join(o)
def fretarch(st, w, h, d=.07, m='teakdark'):
    """timber arch between two posts with a pierced spandrel; springs at z=0, top at z=h"""
    n = st.n(20, 6); t = np.linspace(0, np.pi, n + 1); r = w / 2; A = np.c_[r * np.cos(t), 0 * t, (h - .15) * np.sin(t)]; o = [sweep(A, rect(d + .04, .12 * st.pick(1, 1, 1.5), .01), m, up=(0, 0, 1)) if False else trimline(st, A + ar(0, -d / 2, 0), .11 * st.pick(1, 1, 1.5), .02, m), trimline(st, A + ar(0, -d / 2, 0), .11 * st.pick(1, 1, 1.5), .02, m).rot('z', 180)]; k = max(4, round(w / .28 / st.pick(1, 1, 1.7)))
    if st.lod < 2: x = np.linspace(-r, r, k + 1)[1:-1]; z = (h - .15) * np.sqrt(np.clip(1 - (x / r) ** 2, 0, 1)); q = z < h - .12; x, z = x[q], z[q]; o.append(beams(np.c_[x, 0 * x, z], np.c_[x, 0 * x, 0 * x + h], .03, d * .7, 0, m)); u = np.linspace(0, h, 5)[1:-1]; xx = r * np.sqrt(np.clip(1 - (u / (h - .15)) ** 2, 0, 1)); o.append(beams(np.r_[np.c_[xx, 0 * u, u], np.c_[-xx, 0 * u, u]], np.r_[np.c_[0 * u + r, 0 * u, u], np.c_[0 * u - r, 0 * u, u]], .03, d * .7, 0, m))
    o.append(boxes([[0, 0, h]], [[w, d + .06, .14 * st.pick(1, 1, 1.4)]], .012 * st.bev, m)); return join(o)
def kskpav(st, seed=0, ax=8.6, ay=6.6, E=5.0, H=11.4):
    """entrance pavilion: hipped tile roof with a stacked gable lantern, timber posts on brick feet, pierced arches"""
    o = []; pt = st.pick(ar(.98, .80, .72), ar(1, .95, .9), ar(1, 1, 1)); o.append(hip(st, ax, ay, E, H, tint=pt, bow=st.pick(.32, .34, .62), rl=2.2, seed=seed, kick=0)); px, py = ax - 1.5, ay - 1.4; nx, ny = 4, 3; X, Y = np.linspace(-px, px, nx), np.linspace(-py, py, ny); P = [(x, y) for x in X for y in Y if abs(x) > px - .1 or abs(y) > py - .1]; s = st.pick(.42, .42, .60); wood = 'teakdark'
    for i, (x, y) in enumerate(P):
        o.append(boxes([[x, y, (1.25 + E - .3) / 2 + .15]], [[s, s, E - 1.4]], .03 * st.bev, wood)); o.append(boxes([[x, y, 1.42], [x, y, E - .55]], [[s + .16, s + .16, .10]], .02 * st.bev, wood))
        if st.k != 'S': o.append(K.brickbox(st, s + .30, s + .30, 1.05, seed + i, False).tint(kb(st)).mv(x, y, .15))
        else: o.append(boxes([[x, y, .70]], [[s + .30, s + .30, 1.1]], .06, 'brickwall', kb(st), grain=0))
        o.append(boxes([[x, y, 1.28]], [[s + .42, s + .42, .14]], .03 * st.bev, 'concrete', tc(st, '#a8968a', CREAM))); sx, sy = (np.sign(x) if abs(x) > px - .1 else 0), (np.sign(y) if abs(y) > py - .1 else 0)
        for dx, dy in {(sx, 0), (0, sy)} - {(0, 0), (0., 0.)}: o.append(beams([(x + dx * s / 2, y + dy * s / 2, E - 1.35)], [(x + dx * 1.15, y + dy * 1.15, E - .33)], .12, .14, .015, wood))
    zt = E - .52
    for y in (-py, py):
        o.append(beams([(-px - .5, y, zt + .18)], [(px + .5, y, zt + .18)], .20, .34, .02 * st.bev, wood))
        for a, b in zip(X[:-1], X[1:]): o.append(fretarch(st, b - a - s, 1.55).mv((a + b) / 2, y, zt - 1.55))
    for x in (-px, px):
        o.append(beams([(x, -py - .5, zt + .18)], [(x, py + .5, zt + .18)], .20, .34, .02 * st.bev, wood))
        for a, b in zip(Y[:-1], Y[1:]): o.append(fretarch(st, b - a - s, 1.55).rot('z', 90).mv(x, (a + b) / 2, zt - 1.55))
    if st.lod < 2: o.append(beams([(x, -ay + .12, E - .13) for x in np.arange(-ax + .5, ax, .8)], [(x, -ay + 1.4, E - .10) for x in np.arange(-ax + .5, ax, .8)], .07, .10, 0, wood)); o.append(beams([(s_ * (ax - .12), y, E - .13) for s_ in (-1, 1) for y in np.arange(-ay + .5, ay, .8)], [(s_ * (ax - 1.4), y, E - .10) for s_ in (-1, 1) for y in np.arange(-ay + .5, ay, .8)], .07, .10, 0, wood))
    o.append(block(st, rectp(-px - .9, -py - .9, px + .9, py + .9), 0, .15, 'concrete', cap=False)); o.append(slab(rectp(-px - .9, -py - .9, px + .9, py + .9), .15, 'paver', tc(st, '#c9a58f', PEACH)))
    # lantern: two gables over each other on the front slope and a small tower on the ridge
    for (x, y, z, W, h, D) in ((0, -.2, H - 2.5, 2.2, 4.2, 2.6), (0, -2.2, H - 4.3, 2.5, 3.6, 2.2)): o.append(gab(st, W, -D, D, h, h * .42, 'rooftile', pt, .5, wood, seed=seed + int(W * 10)).mv(x, y, z)); o.append(boxes([[x, y, z - .5 + h * .2]], [[W * 1.36, D * 1.6, h * .85]], .02, wood)); o.append(bars([(x + q, z - .4, x + q + .10, z + h * .42) for q in np.linspace(-W * .64, W * .64 - .1, 8)], y - D * .8 - .06, .08, .01, wood, (1.3, 1.2, 1.1)))
    for x in (-px / 2, px / 2): o.append(fluor(st, 1.4).mv(x, 0, E - .3)); 
    return join(o)
RB = ar(.92, .74, .70)                                                     # brings single bricks to the colour of the far brick wall
def planter(st, w, d, h, seed=0, real=True, plant=True, kind=(0, 1, 2, 3)):
    """brick planter with coping and shrubs, centred, on z=0"""
    g = RNG(seed); o = [(K.brickbox(st, w, d, h - .08, seed, False).tint(kb(st) * RB) if real and st.k != 'S' else block(st, rectp(-w / 2, -d / 2, w / 2, d / 2), 0, h - .08, tint=kb(st), cap=False)), ring(st, rectp(-w / 2, -d / 2, w / 2, d / 2), [(-.24, h - .08), (.05, h - .08), (.05, h), (-.24, h)], 'concrete', .02, .012, tint=tc(st, '#a49589', CREAM)), slab(rectp(-w / 2 + .1, -d / 2 + .1, w / 2 - .1, d / 2 - .1), h - .07, 'soil')]
    if plant:
        n = max(1, round(w / 1.3)); 
        for i in range(n):
            if g.random() < st.pick(.05, .45, 0): continue
            k = g.choice(kind); o.append(bush(st, 1.2 * (.8 + .5 * g.random()), d * .85, (.45 + .5 * g.random()) * (1.1 if k == 3 else 1), seed + i, (k, k, 3 if st.k == 'H' else k), .42, st.pick(1, .8, 1)).mv(-w / 2 + (i + .5) * w / n, 0, h - .08))
    return join(o)
def weeds(st, P, seed=0, size=.5):
    """tufts of grass at the given points"""
    P = np.asarray(P, float); g = RNG(seed); n = len(P); k = np.zeros(n)
    if st.k == 'H' and n >= 50: k = vnoise(P * ar(.30, .30, 0), 1., seed + 4, 2); P = P[k > -.06]; k = np.clip(k[k > -.06], 0, .5); n = len(P)
    if not n: return Part()
    k = k if len(k) == n else np.zeros(n); S = size * (.5 + .6 * g.random(n) + k)
    if st.k == 'H':                                             # near: single dry blades that lean out from a loose foot; seen from close by, leaf cards look like dark pineapples
        from .a_nature import grassblades
        m = int(np.clip(2400 / n, 6, 13)) if st.lod == 0 else 4; i = np.repeat(np.arange(n), m); a = g.random(n * m) * 6.283; r = S[i] * .20 * np.sqrt(g.random(n * m)); return grassblades(st, g, np.c_[P[i, 0] + np.cos(a) * r, P[i, 1] + np.sin(a) * r, P[i, 2] - .012], S[i] * g.uniform(.35, 1.05, n * m), .0085, .42, .55, 4 if m > 11 else 3, .22, None, a + g.normal(size=n * m) * .6)
    return cards(np.r_[P, P] + np.c_[np.zeros((2 * n, 2)), np.r_[S, S] * .48], np.full(2 * n, 3), np.c_[np.zeros(2 * n), np.zeros(2 * n), np.r_[g.random(n) * 180, g.random(n) * 180 + 90]], np.r_[S, S], g, st.pick((1, 1, 1), (1.1, 1, .8), (1, 1, 1)))
def foot(st, segs, per=2.2, seed=0, size=.6, z=0., out=.35):
    """growth in the joint between wall and ground, thinning out away from the wall; outside is on the right of a -> b"""
    g = RNG(seed); o = []
    for a, b in segs: a, b = np.asarray(a, float), np.asarray(b, float); L = np.linalg.norm(b - a); n = max(2, int(L * per)); d = (b - a) / L; o.append(np.c_[a + d * (g.random(n) * L)[:, None] + ar(d[1], -d[0]) * (.06 + g.exponential(out, n))[:, None], np.full(n, z)])
    return weeds(st, np.concatenate(o), seed, size)
def ksk_floor(st, P, z, h, i, base, rn=0, prev=0., band=1.75, seed=0, pw=1.5, lit=0, ends=(), top=False, glassh=None):
    """one storey: sloped underside, brick band, coping and the glass above it"""
    S = lambda d: rnd(off(P, d), rn, 5) if rn else off(P, d); q = min(.45, band * .3); pr = [(prev - .55, z - .02), (0, z + q), (0, z + band - .20), (.10, z + band - .16), (.10, z + band), (-.55, z + band)] if prev is not None else [(0, z), (0, z + band - .20), (.10, z + band - .16), (.10, z + band), (-.55, z + band)]; o = [ring(st, S(0), pr, 'brickwall', tint=kb(st) * st.pick(1, 1, (1, .93)[i % 2]), seed=seed, dirt=1.2, vo=i * .37)]
    if st.k == 'S': o.append(ring(st, S(.0), [(.0, z + band - .34), (.16, z + band - .34), (.16, z + band + .02), (.0, z + band + .02)], 'paint', .03, .03, tint=hexc((CREAM, GOLD)[i % 3 == 1])))
    if not top: o.append(ribbon(st, S(-.50), [(z + band - .01, z + h)], pw, seed=seed, tint=tc(st, '#4a4038', PLUM, '#26221f'), lit=lit, glow=glows(st), fw=.07, fd=.09, broken=st.pick(0, .24, 0)))
    return join(o)
@asset('KadSuanKaew', 'Kad Suan Kaew', 'กาดสวนแก้ว', plump=.05)
def ksk(st):
    g = RNG(5); o = []; B = kb(st); S = st.k == 'S'; Hh = st.k == 'H'; cop = tc(st, '#9a8a7d', CREAM); R3 = (lambda P, r=3.5: rnd(P, r, 5)) if S else (lambda P, r=0: ar(*P))
    # deck, big stair and planters
    D = ar((-43.5, -26.5), (.5, -26.5), (.5, -8), (-43.5, -8)); o.append(ring(st, D, [(0, 0), (0, 1.45), (.08, 1.45), (.08, 1.6), (-.4, 1.6)], tint=B)); o.append(slab(off(D, -.39), 1.6, 'paver', tc(st, '#b99a86', PEACH)))
    o.append(stairs(st, 27, 1.6, 3.4, 'concrete', tint=tc(st, '#a8998c', CREAM)).mv(-25, -30, 0)); [o.append(rail(st, (x, -30 + .2, .12), (x, -26.7, 1.6), .9, 'pipe', 'steel', post=1.1)) for x in (-34, -25, -16)]
    for i, (x, w) in enumerate(((-41, 4.2), (-5.4, 11.))): o.append(planter(st, w, 1.9, 1.5, 40 + i, i == 1).mv(x if i == 0 else -5.6, -28.1, 0))
    # lower walls behind the columns, glass front in the middle
    L = ar((-41, -12.5), (-2.5, -12.5), (-2.5, 27), (-41, 27)); hs = [(6.5 + i * 5.2, 0, 6.5 + i * 5.2 + 4.7, 4.3) for i in range(5)]; hi = [(6.5 + i * 5.2, 5.1, 6.5 + i * 5.2 + 4.7, 6.5) for i in range(5)]; w = wall(st, 38.5, 7.2, hs + hi, 'brickwall', .45, B, seed=3); gl = wins(st, hs, .25, 4, (.55,), fw=.08, fd=.1, kind='office', seed=5, tint=tc(st, '#3d352e', PLUM), broken=st.pick(0, .3, 0), board=st.pick(0, .0, 0)) + wins(st, hi, .25, 4, (), fw=.07, seed=6, tint=tc(st, '#3d352e', PLUM)); o.append(edge(w + gl, L[0], L[1], 1.6))
    if S: o.append(edge(arch(st, hs, 1.9, .45, 'brickwall', B, True, .3, .10, 'paint', hexc(GOLD)), L[0], L[1], 1.6))
    if Hh: o.append(edge(join([boxes([[a + 1.2 + j * 2.4, -.03, 1.35]], [[2.36, .03, 2.6]], .004, 'teak', st.tints(1, .25, .05), rots('y', [g.normal() * 1.2])) for a, _, _, _ in hs for j in (0, 1) if g.random() < .7]), L[0], L[1], 1.6))
    for i in (1, 3): o.append(edge(wall(st, 39.5, 8.2, (), 'brickwall', tint=B, seed=i), L[i], L[(i + 1) % 4], .8))
    dk = [(3 + i * 6., 0, 6.5 + i * 6., 3.6) for i in range(3)] + [(25, 0, 26.1, 2.1), (30, 0, 31.1, 2.1)] + [(3 + i * 4.4, 5, 6 + i * 4.4, 6.4) for i in range(8)]; back = wall(st, 38.5, 9.0, dk, 'brickwall', .3, B, seed=8) + join([at(roller(st, c - a, e, st.pick(0, .3, 0), seed=i), a, .12) for i, (a, b, c, e) in enumerate(dk[:3])]) + bars(dk[3:5], .16, .05, .01, 'metal', tc(st, '#6b7a70', TEAL)) + join([bars([(a + .05, z, c - .05, z + .06) for z in np.arange(b + .05, e, .16)], .06, .10, 0, 'metal', tc(st, '#7a7670', CREAM)) for a, b, c, e in dk[5:]]) + rooms(dk[5:], .2, .4) + join([pipe(st, x, 0, 8.8, .07) for x in (1.2, 22, 22.4, 37)]); o.append(edge(back, L[2], L[3], 0))
    for i in range(4): o.append(edge(wall(st, np.linalg.norm(L[(i + 1) % 4] - L[i]), .81, (), 'brickwall', tint=B * .8), L[i], L[(i + 1) % 4], 0)) if i in (1, 3) else None
    for i, x in enumerate((-36.5, -28.8, -21.1, -13.4, -5.7)): o.append(lean(st, brickcol(st, st.pick(.68, .68, 1.05), 7.4, seed=i), .35, i).mv(x, -21.6, 1.6)); o.append(brickcol(st, st.pick(.60, .60, .9), 7.4, seed=i + 9).mv(x, -15.6, 1.6)) if i % 2 == 0 or S else None
    # the great overhanging brick volume
    M = ar((-42.5, -19.5), (-37.2, -24.6), (-8.2, -24.6), (-2.6, -19.0), (-2.6, 27.5), (-42.5, 27.5)); MM = R3(M, 4.5); z0, z1 = 8.9, 17.6; o.append(crumble(st, ring(st, MM, [(-1.1, z0 - .1), (0, z0 + .35), (0, z1 - .5), (.14, z1 - .45), (.14, z1 - .1), (.02, z1), (-.45, z1), (-.45, z1 - .8)] if not S else [(-2.2, z0 - .1), (-.5, z0 + .35), (0, z0 + 1.6), (.1, z1 - 1.2), (.35, z1 - .5), (.2, z1), (-.45, z1), (-.45, z1 - .8)], tint=B, seed=11, dirt=1.6, seg=st.pick(2.6, .55, 2.6), r=st.pick(.025, .025, .25)), z1, .75, 2)); o.append(slab(off(MM, -1.09), z0 - .1, 'metal', tc(st, '#4a443e', PLUM), False)); o.append(slab(off(MM, -.44), z1 - .8, 'concrete', (.85, .83, .8)))
    y = np.arange(-23, -12.6, .8 * st.pick(1, 1, 1.5)); k_ = np.maximum(-19.5 - y, 0); xa, xb = -41.0 + k_ * 1.04 + (1.2 if S else 0), -4.1 - k_ * 1.0 - (1.2 if S else 0); o.append(boxes(np.c_[(xa + xb) / 2, y, np.full(len(y), z0 - .16)], np.c_[xb - xa, np.full(len(y), .09), np.full(len(y), .12)], .01, 'metal', tc(st, '#5a524b', CORAL)))
    for x in (-32, -25, -17.5): o.append(fluor(st, 1.5).mv(x, -19, z0 - .22))
    if S: o.append(ring(st, MM, [(0, z0 + 1.7), (.32, z0 + 1.7), (.32, z0 + 2.4), (0, z0 + 2.4)], 'paint', .05, .12, tint=hexc(GOLD))); o.append(ring(st, MM, [(0, z1 - 1.5), (.45, z1 - 1.5), (.45, z1 - .6), (0, z1 - .6)], 'paint', .05, .12, tint=hexc(CREAM)))
    else:                                                                      # soldier courses and movement joints break up the plain wall
        for z in (z0 + 1.0, z1 - 1.45): o.append(ring(st, MM, [(-.01, z), (.05, z), (.05, z + .10), (.11, z + .10), (.11, z + .30), (-.01, z + .34)], tint=B * .88, dirt=.6))
        for a_, b_ in zip(MM[:3], MM[1:4]):
            if st.lod < 2: L_ = np.linalg.norm(b_ - a_); m_ = int(L_ / .46); o.append(edge(boxes([[(i + .5) * L_ / m_, -.05, z1 - 1.56] for i in range(m_)], [[.22, .12, .22]], 0, 'brickwall', B * .84), a_, b_))
        sl = [(x + i * 1.08, 11.3, x + i * 1.08 + .66, 14.3) for x in (1.5, 7.2) for i in range(4)]; o.append(edge(join([bars([(a - .21, 10.95, a, 14.65), (c, 10.95, c + .21, 14.65), (a, 14.3, c, 14.65), (a, 10.95, c, 11.3)], -.13, .26, .015 * st.bev, 'brickwall', B * .93, grain=0) for a, b, c, e in sl]) + wins(st, sl, -.05, 1, (.72,), fw=.05, seed=15, tint=tc(st, '#4a4038', PLUM), broken=st.pick(0, .3, 0)) + bars([(x - .30, 10.80, x + 4.2, 10.95) for x in (1.5, 7.2)], -.18, .24, .02, 'concrete', cop), M[1], M[2]))
        o.append(boxes([[x, -24.6 + .02, (z0 + z1) / 2] for x in (-31.05, -24.6, -8.6)], [[.03, .06, z1 - z0 - 2.9]], 0, 'rubber'))
    q = [(1.5 + i * 5.2, 11.2, 1.5 + i * 5.2 + 4.4, 14.4) for i in range(8)]; 
    f = join([bars([(a - .3, b - .3, c + .3, b), (a - .3, e, c + .3, e + .3), (a - .3, b, a, e), (c, b, c + .3, e)], -.16, .30, .03 * st.bev, 'brickwall', B * .9, grain=0) for a, b, c, e in q]) + wins(st, q, -.06, 3, (.7,), fw=.07, seed=13, tint=tc(st, '#4a4038', PLUM), lit=(2,), glow=glows(st)); o.append(edge(f, M[3], M[4])); q2 = q[:7]; o.append(edge(join([bars([(a - .3, b - .3, c + .3, b), (a - .3, e, c + .3, e + .3), (a - .3, b, a, e), (c, b, c + .3, e)], -.16, .30, .03 * st.bev, 'brickwall', B * .9, grain=0) for a, b, c, e in q2]) + wins(st, q2, -.06, 3, (.7,), fw=.07, seed=14, tint=tc(st, '#4a4038', PLUM)), M[5], M[0]))
    te = tc(st, '#2f8f8a', GOLD, '#2c4a47'); o.append(text(st, 'ksk', 1.75, .22, 'metal', te).mv(-15.6, -24.62, 12.9)); o.append(text(st, 'kskback', .62, .10, 'metal', tc(st, '#4b3a30', CREAM, '#2a2320')).mv(-15.6, -24.62, 11.6))
    o.append(rail(st, (-40, -21.5, z1), (-37, -24.2, z1), 1., 'flat')); o.append(rail(st, (-37, -24.2, z1), (-8.4, -24.2, z1), 1., 'flat', post=2.4)); o.append(rail(st, (-8.4, -24.2, z1), (-3.1, -18.9, z1), 1., 'flat'))
    # hotel tower
    n, h, z = st.pick(9, 9, 6), st.pick(3.35, 3.35, 5.0), 17.0; Tp = ar((-40, -9.5), (-35, -16), (-26.6, -18), (-26.6, -15), (-19.4, -15), (-19.4, -18), (-11, -16), (-6, -9.5), (-6, 13), (-11, 19), (-35, 19), (-40, 13)); lt = int(st.pick(6, 7, 3))
    if S: Tp = ar((-40, -9), (-34, -17), (-12, -17), (-6, -9), (-6, 13), (-12, 19), (-34, 19), (-40, 13))
    st_ = lambda i: -.55 * (i // st.pick(2, 2, 1)) * st.pick(1, 1, 1.5)
    for i in range(n): o.append(ksk_floor(st, off(Tp, st_(i)), z + i * h, h, i, B, st.pick(0, 0, 3.6), st_(i - 1) - st_(i) if i else .4, st.pick(1.72, 1.72, 2.5), 20 + i, st.pick(1.45, 1.45, 2.2), 0))
    zt = z + n * h; o.append(crumble(st, ksk_floor(st, off(Tp, st_(n)), zt, h, n, B, st.pick(0, 0, 3.6), .3, 1.6, 40, top=True), zt + 1.6, .8, 9)); o.append(slab(rnd(off(Tp, st_(n) - .5), 3.6, 5) if S else off(Tp, st_(n) - .5), zt + .9, 'concrete', (.85, .83, .8)))
    # one lit room high up, on the left facet
    zl = z + (lt if not S else 3) * h + st.pick(1.75, 1.75, 2.5)
    if not S or True: a, b = off(Tp, st_(lt if not S else 3) - .46)[1:3]; L_ = np.linalg.norm(b - a); o.append(edge(wins(st, [(L_ * .36, zl, L_ * .36 + 2.9, zl + h - st.pick(1.78, 1.78, 2.5))], 0, 2, lit=(0,), glow=st.pick('glow', 'glowred', 'glow'), fw=.07, fd=.1, tint=tc(st, '#4a4038', PLUM, '#26221f'), broken=0), a, b))
    # Lanna pavilion on top, over the recess
    zz = zt + 1.6; W_, Lp = st.pick(4.6, 4.6, 5.6), 4.2; o.append(boxes([[-23, -10.6, zz + .9]], [[W_ * 1.5, 7.6, 2.4]], .05, 'teakdark')); o.append(boxes([[-23 + x, y_, zz + .7] for x in (-W_ * .82, W_ * .82) for y_ in (-15.3, -12.5, -9.7, -6.9)], [[.34, .34, 3.6]], .03, 'teakdark')); hp = [(-2.6, zz + .2, -.1, zz + 1.8), (.1, zz + .2, 2.6, zz + 1.8)]; o.append(wins(st, hp, -.05, 2, tint=tc(st, '#5b4130', PLUM)).mv(-23, -14.42, 0))
    rt = st.pick((.9, .75, .7), (1, 1, 1), (1, 1, 1)); wd = st.pick('teakdark', 'teakdark', 'gilt'); o.append(gab(st, W_, -4.4, 4.6, 5.8, 1.7, tint=rt, bow=.5, wood=wd, split=.55, seed=5).mv(-23, -10.8, zz + .9)); o.append(gab(st, W_ * .82, -1.6, 1.4, 4.4, 1.3, tint=rt, bow=.5, wood=wd, split=.55, seed=6).mv(-23, -15.2, zz + .5))
    # roof plant of the tower
    o.append(edge(join([bars([(k * 1.2, 0, k * 1.2 + 1.1, 2.2)], 0, .1, .02, 'metal', tc(st, '#7d776d', CREAM)) + bars([(k * 1.2 + .08, .1 + j * .19, k * 1.2 + 1.02, .2 + j * .19) for j in range(10)], -.03, .05, 0, 'metal', tc(st, '#5f5a52', PEACH)) for k in range(9)]), (-18, 3), (-7.6, 3), zt + .9)); o.append(boxes([[-12.8, 6.6, zt + 2.0]], [[10.4, 7, 2.2]], .05, 'concrete')); [o.append(tank(st, .9, 2.2).mv(x, 10, zt + .9)) for x in (-34, -31.6, -29.2)]; o.append(antenna(st, 5, 1).mv(-13, 6, zt + 3)); o.append(rods([(-15, 6, zt + 3)], [(-15, 6, zt + 9)], .05, 6, 'steel', r1=.015))
    o += ksk_wing(st, B, cop, R3, S, Hh); p = join(o)
    # growth and dirt
    if Hh:
        v = []; [v.append(edge(vines(st, L_, 7.5, n_, 60 + i, True, 1., size=.95).mv(0, -.15, 0), a, b, z1 - 7.4)) for i, (a, b, L_, n_) in enumerate(((M[1], M[2], 29, 11), (M[0], M[1], 7, 3), (M[2], M[3], 8, 4)))]; v.append(edge(vines(st, 38, 8., 13, 71, size=.8), L[0], L[1], 1.6)); v.append(vines(st, 26, 9, 12, 77, size=.9).mv(-42, -21, 1.6)) if False else None; v.append(foot(st, [((-43.5, -8), (-43.5, -26.5)), ((-43.1, -29.05), (-38.9, -29.05)), ((-38.5, -30), (-11.5, -30)), ((-11.1, -29.05), (-.1, -29.05)), ((19.4, -18.2), (27.8, -18.2)), ((29, -17.6), (37, -17.6)), ((37, -17.6), (41, -13)), ((41, -13), (41, 25)), ((41, 25), (-2.4, 25)), ((-41, 27), (-41, -8))], 2.6, 3, .75)); v.append(weeds(st, np.c_[g.random(60) * 40 - 41, g.random(60) * 12 - 25, np.full(60, 1.6)], 4, .5)); v.append(weeds(st, np.c_[g.random(70) * 30 - 38, g.random(70) * .4 - 24.4, np.full(70, z1 - .02)], 6, .9))
        for i in (2, 5, 7): a, b = off(Tp, st_(i) + .12)[5:7]; v.append(edge(vines(st, np.linalg.norm(b - a), 3., 3, 80 + i, True, .9, size=.7), a, b, z + i * h - 1.2))
        p = p + join(v)
    elif st.k == 'N': p = p + weeds(st, np.c_[g.random(40) * 30 - 38, g.random(40) * .3 - 24.3, np.full(40, z1 - .02)], 6, .5) + edge(vines(st, 29, 2.4, 6, 60, True, 1.), M[1], M[2], z1 - 2.3)
    return p.mv(-.5, 1, 0)
def ksk_wing(st, B, cop, R3, S, Hh):
    """right half: stepped ledges that lean outwards, the glass drum with arches, terrace, pavilion"""
    o = []; W = ar((-2.4, 2), (6, -2.4), (17, -2.4), (26.5, -10.5), (29, -17.6), (37, -17.6), (41, -13), (41, 25), (-2.4, 25)); of = st.pick((0, .9, 1.9, 1.1, -1.6), (0, .9, 1.9, 1.1, -1.6), (0, 1.5, 3.0, .6)); h = st.pick(4.3, 4.3, 5.4); n = len(of); rn = st.pick(0, 0, 4.); S_ = lambda d: rnd(off(W, d), rn, 5) if S else off(W, d)
    # street floor: brick piers and shop glass
    for i, (a, b) in enumerate(zip(W, np.roll(W, -1, 0))):
        L = np.linalg.norm(b - a); m = max(1, round(L / 5.2)); w = L / m; hs = [(j * w + .55, .55, (j + 1) * w - .55, 3.1) for j in range(m)]; bk = i in (6, 7, 8); o.append(edge(wall(st, L, 3.75, [] if bk else hs, 'brickwall', .5, B, seed=i) + (Part() if bk else wins(st, hs, .3, 3, (.72,), fw=.07, fd=.1, kind='shop' if not Hh else 'office', seed=30 + i, tint=tc(st, '#3f362e', PLUM), board=st.pick(0, .35, 0), broken=st.pick(0, .3, 0)) + sills(st, hs, 'concrete', cop, out=.12, t=.10)), a, b))
        if bk and i == 7: o.append(edge(join([at(roller(st, 3.4, 3.2, 0, seed=j), 4 + j * 6, -.10) + bars([(3.9 + j * 6, 3.2, 7.5 + j * 6, 3.45)], -.16, .16, .02, 'metal', (.55, .55, .52)) for j in range(5)] + [pipe(st, 2 + j * 12, 0, 17, .07) for j in range(4)]), a, b))
        if i == 6: o.append(edge(join([bars([(x, .4, x + 3.2, 2.6)], -.05, .1, .01, 'metal', tc(st, '#6b6258', TEAL)) + bars([(x + .1, .5 + j * .2, x + 3.1, .6 + j * .2) for j in range(10)], -.09, .06, 0, 'metal', tc(st, '#857a6c', CREAM)) for x in (4, 10, 16, 22, 28)]), a, b))
    for i, d in enumerate(of): o.append(ksk_floor(st, off(W, d), 3.7 + i * h, h, i, B, rn, (of[i - 1] if i else 0) - d, st.pick(2.0, 2.0, 2.7), 50 + i, st.pick(1.6, 1.6, 2.4), 0, top=i == n - 1))
    zt = 3.7 + (n - 1) * h; o.append(slab(S_(of[-1] - .5), zt + 1.2, 'concrete', (.85, .83, .8)))
    for i in range(n - 1): o.append(slab(S_(of[i] - .4), 3.7 + i * h + st.pick(1.7, 1.7, 2.4), 'concrete', (.7, .68, .65))) if of[i] > of[i + 1] else None
    # drum of teal glass with arched frames
    r, zc, hd = st.pick(7.4, 7.4, 8.4), 11.2, st.pick(8.2, 8.2, 9.6); c = (16.2, -1.6); m = st.pick(9, 9, 7); per = np.pi * 1.25 * r; bw = per / m; hs = [(-per / 2 + j * bw + .28, zc + 1.2, -per / 2 + (j + 1) * bw - .28, zc + hd - 1.0) for j in range(m)]; w = wall(st, per, hd, hs, 'paint', .35, tc(st, '#5f7f86', TEAL), seg=.7, x0=-per / 2, z0=zc) + arch(st, hs, None, .35, 'paint', tc(st, '#5f7f86', TEAL), True, .20, .10, 'brickwall' if not S else 'paint', B if not S else hexc(CREAM)); gl = wins(st, hs, .22, 3, (.33, .62), kind='office', seed=9, tint=tc(st, '#8fb0b0', CREAM), lit=(1, 3, 5) if S else (), glow=glows(st), gl=st.pick(1.5, 1.3, 1.0), broken=st.pick(0, .35, 0)); o.append(bend(w + gl, -r).mv(c[0], c[1] - r, 0)); ci = section('circle', r + .02, n=48)
    o.append(ring(st, ci + ar(*c), [(-.4, zc + hd), (.35, zc + hd), (.45, zc + hd + .2), (.45, zc + hd + .7), (-.4, zc + hd + .7)], 'brickwall' if not S else 'paint', .02, .03, 3, B if not S else hexc(GOLD))); o.append(lathe([(r + .1, zc + hd + .45), (r * .55, zc + hd + 1.5), (.01, zc + hd + 2.0)], 40, 'metal', cap=False).tint(tc(st, '#5a6b68', PLUM)).mv(*c)); o.append(ring(st, ci + ar(*c), [(0, zc + .02), (.22, zc + .1), (.22, zc + .6), (0, zc + .7)], 'concrete', .02, .02, 3, cop))
    # terrace beside the pavilion
    A = ar((18.2, -15.2), (28.2, -15.2), (28.2, -3), (18.2, -3)); hs = [(.5 + i * 3.2, .7, 3.1 + i * 3.2, 2.9) for i in range(3)]; o.append(edge(wall(st, 10, 3.6, hs, 'brickwall', .35, B, seed=70) + wins(st, hs, .2, 2, (), fw=.07, kind='office', seed=71, tint=tc(st, '#3f362e', PLUM)) + sills(st, hs, 'concrete', cop), A[0], A[1])); o.append(edge(wall(st, 12.2, 3.6, (), 'brickwall', tint=B), A[3], A[0])); o.append(ring(st, A, [(0, 3.5), (.25, 3.6), (.25, 3.85), (-.3, 3.85)], 'concrete', tint=cop)); o.append(slab(off(A, -.2), 3.84, 'paver'))
    for a, b in ((A[3], A[0]), (A[0], A[1])): o.append(rail(st, (*(a + ar(0, .05)), 3.85), (*(b + ar(0, .05)), 3.85), 1.05, 'mesh', 'teakdark' if not S else 'metal', (1.5, 1.3, 1.2) if not S else hexc(GOLD), post=1.7, top=(.12, .08)))
    q = np.linspace(18.2, 28.2, 4); o += [boxes([[x, -15.15, 4.4]], [[.42, .42, 1.15]], .03 * st.bev, 'brickwall', B, grain=0) + lathe([(.24, 4.97), (.24, 5.05), (.10, 5.10), (.17, 5.2), (.19, 5.32), (.12, 5.45), (.01, 5.5)], 16, 'concrete', cap=False).tint(cop).mv(x, -15.15, 0) for x in q]
    if S or st.k == 'N': o += [pot(st, .32, .5, 90 + i, 1.0, 'concrete').mv(19.5 + i * 1.9, -14.3, 3.85) for i in range(5)]
    # small gable dormers over the terrace door
    o += [gab(st, 1.8, -1.0, 1.4, 2.0, .3, tint=(1, .9, .85), seed=7 + i).mv(20.4 + i * 3.6, -3.2, 5.9) for i in range(2)]
    o.append(boxes([[20.4 + i * 3.6, -2.4, 4.9] for i in range(2)], [[2.6, .5, 2.2]], .03, 'teakdark')); o.append(sag(st, kskpav(st, 3), 5.7, .22, 3.5, 6., -8.6, 4).mv(8.6, -17.6, 0)); o.append(block(st, rectp(5.4, -11.4, 11.8, -1.8), 4.1, 4.6, 'concrete', cop)); o.append(slab(rectp(5.5, -11.3, 11.7, -1.8), 4.1, 'metal', (.4, .37, .34), False)); o += [boxes([[x, y, 2.05]], [[.45, .45, 4.1]], .03 * st.bev, 'brickwall', B, grain=0) for x in (5.9, 11.3) for y in (-8.5, -5)]
    # roof of the wing: chillers, ducts, tanks, empty billboard frame
    zr = zt + 1.2; g = RNG(8); X = [(4 + i * 4.6, 12 + 5 * (j % 2)) for i in range(5) for j in range(2)]; o.append(boxes([[x, y, zr + .85] for x, y in X], [[3.2, 1.9, 1.5]], .04 * st.bev, 'metal', _t(tc(st, '#c9c7bd', CREAM), 10) * (.75 + .3 * g.random((10, 1))))); o.append(boxes([[x, y, zr + .05] for x, y in X], [[3.0, 1.7, .10]], 0, 'concrete')); o += [lathe([(.62, zr + 1.6), (.66, zr + 1.62), (.66, zr + 1.95), (.58, zr + 1.95), (.55, zr + 1.7)], 18, 'metal', cap=False).tint((.35, .35, .34)).mv(x + dx, y, 0) for x, y in X for dx in (-.8, .8)]; o.append(beams([(3, 9.6, zr + .5)], [(26, 9.6, zr + .5)], .8, .6, .02, 'steel')); o += [tank(st, 1.0, 2.4).mv(33 + i * 2.4, 18, zr) for i in range(2)]
    o.append(rods([(31 + i * 1.8, -8.6, zr) for i in range(5)], [(31 + i * 1.8, -8.6, zr + 5.6) for i in range(5)], .07, 6, 'metal', (.35, .33, .3))); o.append(rods([(31 + i * 1.8, -5.8, zr) for i in range(5)], [(31 + i * 1.8, -8.5, zr + 4.6) for i in range(5)], .05, 6, 'metal', (.35, .33, .3))); o.append(boxes([[34.6, -8.75, zr + 3.4]], [[8.6, .12, 4.2]], .02, 'metal', tc(st, '#2f4a5a', CORAL, '#23282a'))); o.append(bars([(30.3 + i * 2.15, zr + 1.3, 30.33 + i * 2.15, zr + 5.5) for i in range(5)], -8.83, .03, 0, 'metal', (.3, .3, .3)))
    for i, (x, y, w) in enumerate(((23.6, -17.4, 8.4), (-2.6, -22.3, 3.4))): o.append(planter(st, w, 1.6, .75, 50 + i, i == 0).mv(x, y, 0))
    if Hh: a, b = off(W, 1.95)[4:6]; o.append(edge(vines(st, 8, 8, 7, 95, True, size=.85), a, b, 9)); a, b = off(W, 1.95)[3:5]; o.append(edge(vines(st, 7, 9, 5, 96, True, size=.85), a, b, 8)); o.append(edge(vines(st, 10, 3.6, 7, 97), A[0], A[1])); o.append(foot(st, [((2.8, -22), (14.4, -22)), ((18.2, -3), (18.2, -15.2))], 2., 9, .6))
    return o
# ------------------------------------------------------------------ Suan Dok hospital
def stripes(st, w, n, h, z0, tint, nw=5, m='limewash', seed=0, deep=.42, gh=1.85, lit=(), sides=True, xs=None, x0=None):
    """tower front of n storeys, x -w/2..w/2: white bands that stand out as deep ledges, window groups between short piers set back behind them. Made flat, `bend` turns it"""
    g = RNG(seed); x0 = -w / 2 if x0 is None else x0; o = []; ng = max(1, round(w / st.pick(7.2, 7.2, 9))); gw = w / ng; H = []; t2 = tint * .97
    for f in range(n):
        z = z0 + f * h
        for j in range(ng): H.append((x0 + j * gw + .35, z + h - gh - .12, x0 + (j + 1) * gw - .35, z + h - .12))
    o.append(wall(st, w, n * h, H, m, .22, tint * .9, seg=1.6, x0=x0, z0=z0, seed=seed, dirt=.8)); o.append(wins(st, H, .10, st.pick(5, 5, 3), (.36,), fw=.05, kind='ward', seed=seed, lit=lit, glow=st.pick('glow', 'glowcold', 'glow'), tint=tc(st, '#b9c3c0', TEAL), broken=st.pick(0, .26, 0)))
    for f in range(n + 1):                                                     # the ledge: parapet with a drip edge and a sloping back
        z = z0 + f * h - .12; bh = h - gh; e = deep; a, b = (z, z + bh) if f < n else (z, z + bh * .8); a = max(a, z0 - .12); o.append(ledge(st, [(0, a), (e - .10, a), (e - .10, a + .05), (e, a + .05), (e, b - .05), (e - .05, b), (e - .28, b), (e - .28, b - .55), (0, b - .55)] if st.k != 'S' else [(0, a), (e * .6, a), (e, a + .35), (e * 1.15, a + bh * .5), (e, b - .25), (e * .7, b), (0, b)], x0, x0 + w, m, tint, st.pick(.015, .015, .06), 1.6, dirt=1.2, ends=sides))
        if st.k != 'S' and st.lod < 2: o.append(bars([(x0, a + bh * .52, x0 + w, a + bh * .52 + .03)], -e - .004, .02, 0, m, tint * .62) if False else ledge(st, [(e - .002, a + bh * .55), (e + .012, a + bh * .55), (e + .012, a + bh * .55 + .035), (e - .002, a + bh * .55 + .035)], x0, x0 + w, m, tint * .74, 0, 1.6, ends=False))
    if st.lod < 2: xx = x0 + np.arange(1, ng) * gw; o.append(boxes(np.array([[x, -.10, z0 + f * h + h - gh / 2 - .12] for x in xx for f in range(n)]), [[.42, .26, gh]], .02 * st.bev, m, t2, grain=0))
    return join(o)
def emblem(st, r=1.5):
    """round teal disc with a pale ring, no real badge; back at y=0"""
    n = st.n(40, 10); t = tc(st, '#1f8f8c', TEAL, '#2b4f4c'); return join([lathe([(r, 0), (r, .10), (r - .05, .14), (r * .86, .14), (r * .84, .09), (.001, .09)], n, 'metal', cap=False).tint(t), lathe([(r * .80, .085), (r * .80, .13), (r * .70, .13), (r * .70, .085)], n, 'metal', cap=False).tint(tc(st, '#eef2ec', CREAM)), lathe([(r * .42, .085), (r * .42, .15), (r * .38, .17), (.001, .17)], n, 'metal', cap=False).tint(tc(st, '#eef2ec', GOLD))]).rot('x', 90)
def ambcanopy(st, w=16., d=8., h=4.3):
    """ambulance canopy: thin deep slab on round columns, lit from below"""
    wh = tc(st, '#eceae2', CREAM); te = tc(st, '#1f8f8c', TEAL, '#2b4f4c'); P = rectp(-w / 2, -d, w / 2, 0); P = rnd(P, st.pick(.8, .8, 2.6), 5); o = [ring(st, P, [(-.6, h), (0, h + .15), (0, h + .85), (-.12, h + .95), (-.12, h + 1.0), (-.6, h + 1.0)] if st.k != 'S' else [(-.7, h - .1), (0, h + .25), (.1, h + .6), (0, h + .95), (-.7, h + 1.2)], 'paint', tint=te, dirt=1.2), slab(off(P, -.59), h, 'paint', wh, False), slab(off(P, -.59), h + .9, 'concrete')]
    for x in (-w / 2 + 1.6, 0, w / 2 - 1.6): o.append(lean(st, lathe([(.42, 0), (.42, .9), (.34, .95), (.34, h - .3), (.5, h + .02)], st.n(24), 'paint', cap=False).tint(wh), 1.0, int(x)).mv(x, -d + 1.5, 0)); o.append(lathe([(.35, 1.0), (.355, 1.0), (.355, 1.22), (.35, 1.22)], st.n(24), 'metal', cap=False).tint((.85, .65, .1)).mv(x, -d + 1.5, 0)) if st.lod < 2 else None
    o.append(text(st, 'erth', .52, .08, 'metal', wh).mv(-w * .22, -d - .02, h + .27)); o.append(text(st, 'er', .46, .08, 'metal', wh).mv(w * .17, -d - .02, h + .29)); o += [fluor(st, 1.5, True).rot('z', 90 * (i % 2)).mv(x, -d * .5, h) for i, x in enumerate((-w * .3, 0, w * .3))]; return join(o)
def nailed(st, R, y=-.06, seed=0, m='teak'):
    """horror: openings (x0, z0, x1, z1) nailed shut with old boards, no two at the same angle"""
    if st.k != 'H': return Part()
    g = RNG(seed + 31); C, D, A = [], [], []
    for x0, z0, x1, z1 in R:
        z = z0 + .25 + .2 * g.random(); w = x1 - x0; i = 0
        while z < z1 - .1:
            if g.random() < .82: C.append((x0 + w / 2 + g.normal() * .08, y - .03 * (i % 2) - .012, z)); D.append((w * (.96 + .10 * g.random()) + .16, .028, .15 + .07 * g.random())); A.append(g.normal() * 2.4 if g.random() < .8 else g.normal() * 9)
            z += .30 + .16 * g.random(); i += 1
    n = len(C); return boxes(np.array(C), np.array(D), .004, m, np.full((n, 3), (1.25, 1.2, 1.15)) * st.tints(n, .28, .04), rots('y', np.array(A)))
@asset('SuanDokHospital', 'Suan Dok Hospital', 'โรงพยาบาลมหาราชนครเชียงใหม่ (สวนดอก)')
def hospital(st):
    g = RNG(9); o = []; S = st.k == 'S'; Hh = st.k == 'H'; wh = tc(st, '#f0eee6', CREAM, '#a5a597'); wh2 = tc(st, '#e2dccb', PEACH, '#8d8a7a'); gr = tc(st, '#8f8d86', PLUM); n, h, w = st.pick(13, 13, 8), st.pick(3.45, 3.45, 5.2), 40.; R = st.pick(46., 46., 34.); z0 = 6.4; H = z0 + n * h; litn = int(g.integers(30, 50))
    # curved tower: front and back arcs, thick white end walls that rise above the roof
    D = 15.; f = stripes(st, w, n, h, z0, wh, seed=3, lit=[32] if Hh else [5, 23, 41] if st.k == 'N' else [3, 9, 14, 16, 22, 27, 33]); o.append(bend(f, R)); Rb = R + D; wb = w * Rb / R; b = stripes(st, wb * .985, n, h, z0, wh2, seed=5).rot('z', 180); t = b.v[:, 0] / Rb; r = Rb + b.v[:, 1]; o.append(b.cp(v=np.stack([r * np.sin(t), r * np.cos(t) - R, b.v[:, 2]], 1)))
    a = w / R / 2
    for s in (-1, 1):
        c, sn = math.cos(a), math.sin(a) * s; Q = lambda r, off_=0.: ar(r * sn + off_ * c * s, r * c - R - off_ * abs(sn)); P = ar(Q(R - 1.5, -.35), Q(R - 1.5, 1.0), Q(R + D + 1.0, 1.0), Q(R + D + 1.0, -.35)); P = P if area(P) > 0 else P[::-1]; P = rnd(P, .65, 5) if S else P; o.append(crumble(st, ring(st, P, [(0, 0), (0, H + 3.1), (-.05, H + 3.2), (-.5, H + 3.2)] if not S else [(.9, 0), (.35, 2.2), (.1, 6), (.1, H - 1), (.5, H + 1.8), (.5, H + 3.0), (0, H + 3.8), (-.5, H + 3.8)], 'limewash', .06, st.pick(.05, .05, .4), st.pick(3., .8, 3.), wh, 1.4, seed=7), H + 3.2, 1.3, 5)); o.append(slab(off(P, -.45), H + st.pick(3.19, 1.95, 3.79), 'concrete'))
        e0, e1 = Q(R + 1.2, 1.0), Q(R + D - 1.2, 1.0); e0, e1 = (e0, e1) if s > 0 else (e1, e0); L = np.linalg.norm(e1 - e0); zz = np.arange(z0 + .8, H - .4, st.pick(.62, .62, 1.15)); k_ = g.random(len(zz)) > st.pick(0, .12, 0); fw_ = st.pick(1.25, 1.25, 1.7); q = [quads(rq([(L / 2 - fw_, z0 + .3 + i * h, L / 2 + fw_, z0 + .3 + (i + 1) * h - .02) for i in range(n)], -.03), 'cityroom', cuv([T.cell(g.choice([*T.ROOM['dark']] + ([14] if S and i % 3 == 1 else []))) for i in range(n)])), bars(np.array([(L / 2 - fw_, z, L / 2 + fw_, z + .09 * st.pick(1, 1, 2.4)) for z in zz])[k_], -.33, .28, .015 * st.bev, 'limewash', wh * .92), bars([(L / 2 - fw_ - .28, z0 - .1, L / 2 - fw_, H + .5), (L / 2 + fw_, z0 - .1, L / 2 + fw_ + .28, H + .5), (L / 2 - fw_, H + .15, L / 2 + fw_, H + .5), (L / 2 - fw_, z0 - .1, L / 2 + fw_, z0 + .3)], -.42, .46, .04 * st.bev, 'limewash', wh, grain=0)]
        if not S: q += [ledge(st, [(-.01, z0 + i * h - .16), (.035, z0 + i * h - .16), (.035, z0 + i * h - .08), (-.01, z0 + i * h - .08)], *x_, 'limewash', wh * .74, 0, 4., ends=False) for i in range(1, n + 1) for x_ in ((-1.0, L / 2 - fw_ - .28), (L / 2 + fw_ + .28, L + 1.0))]
        o.append(edge(join(q), e0, e1))
        o.append(edge(pipe(st, 1.4, 0, H, .07) + pipe(st, L - 1.4, 0, H, .07), e0, e1)) if not S else None
    TH = np.linspace(-a, a, 25); arc = lambda r: np.stack([r * np.sin(TH), r * np.cos(TH) - R], 1); roof = np.r_[arc(R - .2), arc(R + D + .2)[::-1]]; o.append(slab(roof, H + .5, 'concrete', (.8, .79, .76))); o.append(bend(join([crumble(st, ledge(st, [(-.25, H + .3), (.30, H + .3), (.30, H + 2.0), (.36, H + 2.04), (.36, H + 2.2), (-.30, H + 2.2), (-.25, H + .5)], -w / 2, w / 2, 'limewash', wh, .02, st.pick(1.6, .40, 1.6), 1.2), H + 2.2, 1.5, 3, .16), boxes([[x, -.302, H + 1.15] for x in -w / 2 + np.arange(1, 9) * w / 9], [[.05, .03, 1.68]], 0, 'rubber'), bars([(x - .9, H + .62, x + .9, H + .80) for x in -w / 2 + (np.arange(9) + .5) * w / 9], -.305, .02, 0, 'rubber')]), R)) if not S else o.append(bend(ledge(st, [(-.3, H + .2), (1.0, H + .3), (1.5, H + 1.3), (1.2, H + 2.6), (.5, H + 3.1), (-.3, H + 3.2)], -w / 2, w / 2, 'limewash', hexc(CORAL), .3, 1.6), R))
    o.append(boxes([[0, 7.5, H + 2.4]], [[9, 6, 4.4]], .06, 'limewash', wh2, grain=0)); o.append(bars([(-4 + i * 1.35, H + 1.2, -3 + i * 1.35, H + 3.6) for i in range(6)], 4.40, .2, .01, 'metal', gr)); o += [tank(st, 1.1, 2.6).mv(-9 + i * 2.8, 9, H + .5) for i in range(2)] + [antenna(st, 5, i).mv(7 + i * 3, 8, H + .5) for i in range(2)]; o.append(rods([(3, 7.5, H + 4.6)], [(3, 7.5, H + 11)], .06, 6, 'steel', r1=.02))
    o.append(boxes([[0, .1, H - st.pick(2.0, 2.0, 3.4)]], [[4.6, 1.3, 4.0]] if not S else [[7.0, 1.6, 6.6]], .05 * st.bev, 'limewash', wh, grain=0)); o.append(emblem(st, st.pick(1.7, 1.7, 2.8)).mv(0, -.55 if not S else -.70, H - st.pick(2.0, 2.0, 3.4))); o.append(bend(text(st, 'hosp', st.pick(1.15, 1.15, 1.6), .16, 'metal', tc(st, '#1f7f7c', PLUM, '#35504c')).mv(0, -.44, H + .16), R)) if not S else o.append(bend(text(st, 'hosp', 1.6, .3, 'metal', hexc(CREAM)).mv(0, -1.38, H + .75), R))
    # foot of the tower: tall ribbed ground floors with a stair and hedges
    k = 19; x = -w / 2 + 1 + np.arange(k) * (w - 2) / (k - 1); q = [(a_ + .35, .5, b_ - .35, 5.2) for a_, b_ in zip(x[:-1], x[1:])]; mid_ = [i for i in range(len(q)) if 6 <= i <= 11]; q2 = [(a_, 0 if i in mid_ else b_, c_, d_) for i, (a_, b_, c_, d_) in enumerate(q)]; bs = nailed(st, [q2[i] for i in (3, 7, 10, 14)], -.08, 3) + wall(st, w, z0, q2, 'limewash', .4, wh, x0=-w / 2, seed=21, seg=1.6) + wins(st, q2, .22, 1, (.45,), fw=.07, fd=.1, kind='office', seed=22, tint=gr, broken=st.pick(0, .3, 0)) + boxes([[a_, -.30, 2.9] for a_ in x], [[.35, .65, 5.8]], .03 * st.bev, 'limewash', wh, grain=0) + ledge(st, [(0, 5.7), (1.4, 5.8), (1.4, 6.15), (0, 6.3)], -w / 2, w / 2, 'limewash', wh, dirt=1.); o.append(bend(bs, R))
    bk = wall(st, wb * .985, z0, [(-17 + i * 5, .9, -14 + i * 5, 3.2) for i in range(7)], 'limewash', .25, wh2, x0=-wb * .4925, seed=23, seg=1.6) + wins(st, [(-17 + i * 5, .9, -14 + i * 5, 3.2) for i in range(7)], .12, 3, (.6,), seed=24); bk = bk.rot('z', 180); t = bk.v[:, 0] / Rb; r = Rb + bk.v[:, 1]; o.append(bk.cp(v=np.stack([r * np.sin(t), r * np.cos(t) - R, bk.v[:, 2]], 1)))
    o.append(slab(ar((-9, -9.5), (9, -9.5), (9, 1), (-9, 1)), .32, 'paver')); [o.append(stairs(st, 18 - 0 * i, .32, .9, 'concrete', 2).mv(0, -10.4, 0)) for i in (0,)]; o.append(ring(st, ar((-9, -9.5), (9, -9.5), (9, 1), (-9, 1)), [(0, 0), (0, .32), (-.2, .32)], 'concrete')); [o.append(planter(st, 7.5, 1.5, .7, 30 + i, False, kind=(0, 2)).mv(x, -5.6, 0)) for i, x in enumerate((-14, 14))]
    # rectangular ward block beside it
    bx, by, bw, bd, bn = 41.5, 4., 32., 15., st.pick(11, 11, 7); bhh = z0 + bn * h; o.append(stripes(st, bw, bn, h, z0, wh2, seed=31, deep=.75, gh=1.95, lit=[4, 19] if not Hh else []).mv(bx, by, 0)); o.append(stripes(st, bw, bn, h, z0, wh2, seed=33, deep=.45, gh=1.95).rot('z', 180).mv(bx, by + bd, 0))
    for s, x in ((0, bx - bw / 2), (1, bx + bw / 2)): A, B_ = ((x, by + bd + .5), (x, by - .85)) if s == 0 else ((x, by - .85), (x, by + bd + .5)); L = bd + 1.35; hs = [(L / 2 - .8, z0 + i * h + .8, L / 2 + .8, z0 + i * h + h - .7) for i in range(bn)]; o.append(edge(wall(st, L, bhh + 1.0, hs, 'limewash', .25, wh2, seed=35 + s, back=.32) + quads([[(x1_, .32, z_), (x0_, .32, z_), (x0_, .32, bhh + 1.), (x1_, .32, bhh + 1.)] for x0_, x1_, z_ in ((0, 1.5, 0), (L - 1.5, L, 0), (1.5, L - 1.5, bhh + .3))], 'limewash', None, wh2 * .92) + wins(st, hs, .12, 2, seed=36, tint=tc(st, '#7f8c8a', TEAL)) + pipe(st, 1.0, 0, bhh, .07), A, B_))
    P = rectp(bx - bw / 2, by - .5, bx + bw / 2, by + bd + .3); o.append(slab(P, bhh + .45, 'concrete', (.8, .79, .76))); o.append(boxes([[bx - 6, by + 8, bhh + 2.2]], [[8, 6, 3.6]], .05, 'limewash', wh2, grain=0)); o += [tank(st, 1.1, 2.6).mv(bx + 3 + i * 2.8, by + 9, bhh + .45) for i in range(3)]; o += [ac(st, i).sc(1.6).mv(bx + 2 + i * 2, by + 3, bhh + .45) for i in range(5)]
    hs = [(1.4 + i * 5.1, 1.0, 4.6 + i * 5.1, 3.2) for i in (0, 1, 3, 5)]; hd = [(11.8, 0, 14.2, 2.7), (22.6, 0, 23.8, 2.15)]   # service side: kitchen windows, goods door, vents, pipes
    o.append(edge(wall(st, bw, z0 + .1, hs + hd, 'limewash', .25, wh2, seed=37, seg=1.6) + wins(st, hs, .12, 3, (.6,), seed=38, broken=st.pick(0, .4, 0)) + sills(st, hs, 'limewash', wh2) + at(roller(st, 2.4, 2.7, st.pick(0, .25, 0), seed=39), 11.8, .10) + rooms(hd[:1], .3, 1.5) + bars([(22.6, 0, 23.8, 2.15)], .10, .05, .006, 'metal', tc(st, '#7f9a92', TEAL)) + bars([(1.6 + i * 5.1, 4.5, 3.2 + i * 5.1, 5.2) for i in range(6)], -.02, .06, .006, 'metal', gr) + bars([(1.7 + i * 5.1, 4.56 + j * .12, 3.1 + i * 5.1, 4.62 + j * .12) for i in range(6) for j in range(5)], -.05, .05, 0, 'metal', gr * 1.25) + join([pipe(st, x, 0, z0 + 1, .07) for x in (.5, 10.6, 21.2, bw - .5)] + [ac(st, 70 + i).mv(16.2 + i * 1.3, -.02, 3.5) for i in range(3)]), (bx + bw / 2, by + bd), (bx - bw / 2, by + bd)))
    # podium between the two with the ambulance bay
    pw = [(1.0 + i * 5.4, .9 if i in (0, 5) else 0, 5.2 + i * 5.4, 3.6) for i in range(6)]; up = [(1.0 + i * 5.4, 4.6, 5.2 + i * 5.4, 5.7) for i in range(6)]; pf = nailed(st, [pw[i] for i in (0, 2, 4)], -.08, 9) + wall(st, bw + 2, z0 + .2, pw + up, 'limewash', .35, wh, seed=41) + wins(st, pw, .2, 3, (.62,), fw=.07, fd=.09, kind='office', seed=42, tint=gr, broken=st.pick(0, .4, 0), board=st.pick(0, .0, 0)) + wins(st, up, .2, 4, seed=43); y0 = by - 5.; o.append(edge(pf, (bx - bw / 2 - 1, y0), (bx + bw / 2 + 1, y0))); o.append(edge(wall(st, 5, z0 + .2, (), 'limewash', tint=wh), (bx + bw / 2 + 1, y0), (bx + bw / 2 + 1, by))); o.append(edge(wall(st, 5, z0 + .2, (), 'limewash', tint=wh), (bx - bw / 2 - 1, by), (bx - bw / 2 - 1, y0))); o += [edge(wall(st, 1.2, z0 + .2, (), 'limewash', tint=wh), (x + 1.2, by), (x, by)) for x in (bx + bw / 2 - .2, bx - bw / 2 - 1)]
    P = rectp(bx - bw / 2 - 1, y0, bx + bw / 2 + 1, by + .2); o.append(ring(st, P, [(-.2, z0 + .1), (.35, z0 + .1), (.35, z0 + .75), (-.2, z0 + .75)], 'limewash', tint=tc(st, '#2a8f8b', TEAL, '#33524e'))); o.append(slab(off(P, -.15), z0 + .5, 'concrete')); o.append(ambcanopy(st, 17, 8.5).mv(bx - 2, y0 + .02, 0)); o.append(boxes([[bx - 2, y0 - 4.2, .06]], [[19, 9.6, .12]], .02, 'concrete'))
    o.append(bars([(bx - bw / 2 - 1 + 1.2 + i * 5.4, .0, bx - bw / 2 - 1 + 1.35 + i * 5.4, 3.6) for i in range(6)], y0 - .06, .12, .02, 'metal', gr)); o.append(sign(st, 35, 2.4, .6, .1).mv(bx + 9, y0 - .02, 4.1)); o.append(sign(st, 34, 2.4, .6, .1).mv(bx - 12, y0 - .02, 4.1))
    for i in range(4): o.append(planter(st, 5, 1.1, .6, 60 + i, False, kind=(0, 3)).mv(bx - 14 + (i % 2) * 5.6 + (18 if i > 1 else 0) , y0 - 1.0 - 9.5 * (i % 1), 0)) if i in (0,) else None
    o.append(hospwalk(st, 5, 77).rot('z', 0).mv(bx - bw / 2 - 5.6, -3.2, 0) if False else Part()); p = join(o)
    if Hh:
        v = [bend(vines(st, w - 2, 15, 20, 5, size=1.0).mv(-w / 2 + 1, -.75, 0), R), vines(st, 32, 7, 12, 6, size=.8).mv(bx - 16.5, y0 - .1, 0), foot(st, [((-27.03, 9.81), (-19.65, -6.06)), ((-17.75, -6.35), (-10.25, -6.35)), ((-9, -10.4), (9, -10.4)), ((10.25, -6.35), (17.75, -6.35)), ((bx - 17, y0), (bx - 11.5, y0)), ((bx - 11.5, y0 - 9), (bx + 7.5, y0 - 9)), ((bx + 7.5, y0), (bx + 17, y0)), ((bx + 17, y0), (bx + 17, by + bd))], 3., 7, .7), vines(st, 16, 5, 9, 8, True, size=.8).mv(bx - 10, y0 - 8.55, .5), bend(vines(st, w - 4, 9, 12, 15, True, size=.9).mv(-w / 2 + 2, -.7, H - 8.6), R)]; o2 = Q = None; p = p + join(v)
    elif st.k == 'N': p = p + bend(vines(st, w - 1, 1.6, 40, 5, True, 1., size=.7).mv(-w / 2 + .5, -1.5, 4.5), R)
    c = (p.v[:, 0].min() + p.v[:, 0].max()) / 2, (p.v[:, 1].min() + p.v[:, 1].max()) / 2; return p.mv(-c[0], -c[1], 0)
def arched(st, L, hw, rise, z, seed=0, tint=None):
    """corrugated sheets of 1 m bent over an arch; x -L/2..L/2, y -hw..hw"""
    g = RNG(seed + 5); n = max(1, round(L)); pw = L / n; k = 6; q = np.r_[0, .32, .5, .82]; x = np.r_[(np.arange(k)[:, None] + q).ravel(), k] / k; zz = np.r_[np.tile([1, 1, -1, -1], k), 1.] * .016; u = np.linspace(-1, 1, 11); o = []; t = _t(tint, 1)[0]
    for i in range(n):
        if g.random() < st.pick(0, .16, 0): continue
        s = g.normal() * st.pick(0, .06, 0); X = -L / 2 + (i + x * 1.015) * pw; dz = .006 * (i % 2) + st.pick(0, .02, 0) * g.random(); P = np.stack([np.c_[X, np.full(len(X), a * hw + s), z + (1 - a * a) * rise + zz + dz] for a in u], 1); p = grid(P, 'metal'); p = p if normals(p)[:, 2].sum() > 0 else p.flip(); c = t * (.92 + .12 * g.random()); o += [weather(st, p.tint(c), 1.1, seed + i), p.mv(0, 0, -.006).flip().tint(c * .7)]
    return join(o)
def NOTE(k):
    """uv of a cell of the third printed sheet (material citynotes)"""
    from .data.cityr_ads3 import CELLS
    x, y, w, h = CELLS[k]; e = 3; return ar((x + e) / 2048, 1 - (y + h - e) / 2048, (x + w - e) / 2048, 1 - (y + e) / 2048)
def note(st, k, w, h=None, both=False, back=.02, tint=None, frame=None):
    """printed board, card or label with cell k; centred on its lower edge, front at y = 0 looking to -y. back = thickness of the board behind it (0: only the print), both: printed on the two sides"""
    from .data.cityr_ads3 import CELLS
    h = h or w * CELLS[k][3] / CELLS[k][2]; t = st.pick(ar(.96, .96, .95), ar(.60, .57, .50), ar(1, 1, 1)) if tint is None else _t(tint, 1); q = quads(rq([(-w / 2, 0, w / 2, h)], 0.), 'citynotes', cuv([NOTE(k)])).tint(t); o = [q]
    if both: o.append(q.rot('z', 180).mv(0, back + .008, 0))
    if back: f = .018 if frame is not None else -.002; o.append(boxes([[0, back / 2 + .004, h / 2]], [[w + 2 * f, back, h + 2 * f]], .003 if st.lod else .006 * (frame is not None), 'metal', frame if frame is not None else tc(st, '#d9d8d0', None, '#7d7a70')))
    return join(o)
WALKSIGN = dict(A=('ward3', 'opd'), B=('records', 'opd'), C=('er', 'ward3'), D=('pharmacy', 'blood'))
def hospwalk(st, n=2, seed=0, word='A'):
    """covered walkway along x, bays of 3 m: steel posts, thin curved roof, gutter, bench, lamp. word: key of WALKSIGN, the hanging sign at the two ends"""
    g = RNG(seed); o = []; S = st.k == 'S'; L = n * 3.; w = 2.6; t = tc(st, '#dfe3de', CREAM); te = tc(st, '#2b8a86', TEAL, '#33524e'); X = -L / 2 + np.arange(n + 1) * 3.; X[0] += .12; X[-1] -= .12; pr = st.pick(.055, .055, .09)
    for y in (-w / 2 + .15, w / 2 - .15): o.append(rods([(x, y, .12) for x in X], [(x, y, 2.75) for x in X], pr, 10, 'metal', te)); o.append(lathe([(.14, .12), (.14, .15), (.08, .17), (.07, .22)], 12, 'metal', cap=False).tint(te * .8)) if False else None; o.append(beams([(-L / 2, y, 2.78)], [(L / 2, y, 2.78)], .08 * st.pick(1, 1, 1.4), .14, .008 * st.bev, 'metal', te)); o.append(boxes([[x, y, .14] for x in X], [[.24, .24, .03]], .004, 'metal', te * .8)); o.append(rods([(x, y, .24) for x in X], [(x, y, .34) for x in X], pr + .004, 10, 'metal', tc(st, '#e0b23a', GOLD)))
    k = 13; a = np.linspace(-1, 1, k); yy = a * (w / 2 + .45); zz = 2.88 + (1 - a ** 2) * st.pick(.42, .42, .85)
    if S or st.lod: P = np.stack([np.c_[np.full(k, x), yy, zz] for x in np.linspace(-L / 2, L / 2, n * 2 + 1)]); q = grid(P, 'metal'); q = q if normals(q)[k // 2, 2] > 0 else q.flip(); o += [q.tint(tc(st, '#c9d4d0', CORAL)), q.mv(0, 0, -.05).flip().tint(t * .9), beams([(-L / 2, s * (w / 2 + .45), 2.86) for s in (-1, 1)], [(L / 2, s * (w / 2 + .45), 2.86) for s in (-1, 1)], .07, .10, .02, 'metal', te)]
    else:
        o.append(arched(st, L, w / 2 + .45, .42, 2.93, seed, tc(st, '#c4d2cd', CORAL)))
    for x in X:
        o.append(sweep(np.c_[np.full(k, x), yy, zz - .05], rect(.05, .06, .004), 'metal', up=(1, 0, 0)).tint(te)); o.append(beams([(x, -w / 2 + .15, 2.8)], [(x, w / 2 - .15, 2.8)], .05, .07, 0, 'metal', te))
    o += [rods([(-L / 2, -w / 2 - .5, 2.86)], [(L / 2, -w / 2 - .5, 2.86)], .06, 8, 'metal', t), pipe(st, X[-1] - .02, .1, 2.8, .04, 0, t).mv(0, -w / 2 + .03, 0)]
    o.append(boxes([[0, 0, .06]], [[L, w + .3, .12]], .02 * st.bev, 'concrete', rnd=0)); o.append(slab(rectp(-L / 2 + .02, -w / 2, L / 2 - .02, w / 2), .124, 'cityterrazzo')); o.append(bars([(-L / 2, .1235, L / 2, .1265)], -w / 2 + .02, .10, 0, 'paint', tc(st, '#d9b23a', GOLD)) if False else quads([[(-L / 2, -w / 2 + .02, .127), (L / 2, -w / 2 + .02, .127), (L / 2, -w / 2 + .12, .127), (-L / 2, -w / 2 + .12, .127)]], 'paint', None, tc(st, '#d9b23a', GOLD)))
    for i in range(n):
        x = X[i] + 1.5; o.append(fluor(st, 1.2, st.pick(i % 2 == 0, 2 * (i == n - 1), i % 2 == 0)).mv(x, 0, 3.12 + (.3 if S else 0))); o.append(rail(st, (X[i], w / 2 - .15, .12), (X[i + 1], w / 2 - .15, .12), .95, 'pipe', 'metal', te, post=3.)) if i % 3 != 1 else None
        if i % 2 == 0: o.append(bench(st, seed + i).rot('z', 0).mv(x, w / 2 - .52, .125))
    o.append(rods([(X[0] + .4, 0, 2.72)] * 2, [(X[0] + .4, 0, 2.72)] * 2, .01) if False else sign(st, 34 if n < 3 else 33, 1.5, .38, .08, both=True).rot('z', 90).mv(X[0] + .25, 0, 2.5) if S else Part())
    if S: o.append(rods([(X[0] + .25, y, 2.68) for y in (-.6, .6)], [(X[0] + .25, y, 2.95) for y in (-.6, .6)], .008, 5, 'steel'))
    else:                                                                       # light box on two rods below the first and the last bow
        for k_, x, a in ((0, X[0] + .22, -90), (1, X[-1] - .22, 90)): o += [note(st, WALKSIGN[word][k_], 1.52, .38, both=True, back=.07, frame=tc(st, '#c9ccc8', None, '#6b6a60')).rot('z', a).mv(x, 0, 2.34), rods([(x, y, 2.72) for y in (-.6, .6)], [(x, y, 3.14) for y in (-.6, .6)], .009, 6, 'steel')]
    o = [sag(st, join(o), 3., .16, 2.2, 3.2, -L / 2, seed + 3)]
    if st.k == 'H': o.append(vines(st, L, 2.9, 3 * n, seed, dens=.9).rot('z', 0).mv(-L / 2, -w / 2 + .12, 0)); o.append(vines(st, L, 1.5, 3 * n, seed + 1, True).mv(-L / 2, -w / 2 - .5, 1.45)); o.append(weeds(st, np.c_[g.random(30) * L - L / 2, np.where(g.random(30) < .5, -1.5, 1.5), np.zeros(30)], 3, .4))
    if st.k != 'H': o += [pot(st, .24, .42, seed + i, .9, 'concrete').mv(X[i] + .55, -w / 2 - .45, 0) for i in range(n)]
    return join(o)
def bench(st, seed=0, w=1.8):
    """row of moulded seats on a steel beam"""
    k = 4 if w > 1.6 else 3; c = tc(st, '#3f7f96', CORAL, '#3b4a46'); o = [beams([(-w / 2, 0, .36)], [(w / 2, 0, .36)], .05, .05, 0, 'steel')]; g = RNG(seed)
    for s in (-1, 1): x = s * (w / 2 - .3); o += [beams([(x, 0, 0)], [(x, 0, .36)], .05, .05, 0, 'steel'), boxes([[x, 0, .015]], [[.05, .48, .03]], .004, 'steel')]
    n = 7; y = ar(-.24, -.22, -.05, .12, .19, .235, .27); z = ar(.405, .43, .405, .41, .47, .66, .80); X = np.linspace(-1, 1, 7)
    for i in range(k):
        if g.random() < st.pick(0, .2, 0): continue
        sw = w / k * .46; P = np.stack([np.c_[np.full(n, x * sw), y, z + .030 * abs(x) ** 3 + .0 * y] for x in X]); q = grid(P, 'plastic'); q = q if normals(q)[3 * n + 2, 2] > 0 else q.flip(); t = c * (.9 + .15 * g.random()); R_ = np.r_[P[:, 0], P[-1, 1:], P[::-1, -1][1:], P[0, ::-1][1:]]; m0 = R_.mean(0); rm = grid(np.stack([R_, R_ + ar(0, .006, -.014)], 1), 'plastic'); f0 = rm.v[rm.f[:, :3]]; rm = rm if (np.cross(f0[:, 1] - f0[:, 0], f0[:, 2] - f0[:, 0]) * (f0.mean(1) - m0)).sum() > 0 else rm.flip(); o.append((q.tint(t) + rm.tint(t * .9) + q.mv(0, .006, -.014).flip().tint(t * .7)).mv(-w / 2 + (i + .5) * w / k, 0, 0))
    return join(o)
def _walkneo(st):
    """the stylish walk carries no words: all variants are the same porcelain leaf"""
    from .assets import NEO
    return NEO['Hospital_CoveredWalk'](st)
@asset('Hospital_CoveredWalk', 'Suan Dok Hospital', 'ทางเดินมีหลังคา โรงพยาบาล')
def hosp_walk(st): return hospwalk(st, 2, 4)
@asset('Hospital_CoveredWalk_B', 'Suan Dok Hospital', 'ทางเดินมีหลังคา เวชระเบียน')
def hosp_walkb(st): return hospwalk(st, 2, 5, 'B') if st.k != 'S' else _walkneo(st)
@asset('Hospital_CoveredWalk_C', 'Suan Dok Hospital', 'ทางเดินมีหลังคา ห้องฉุกเฉิน')
def hosp_walkc(st): return hospwalk(st, 2, 6, 'C') if st.k != 'S' else _walkneo(st)
@asset('Hospital_CoveredWalk_D', 'Suan Dok Hospital', 'ทางเดินมีหลังคา ห้องจ่ายยา')
def hosp_walkd(st): return hospwalk(st, 2, 7, 'D') if st.k != 'S' else _walkneo(st)
@asset('HospitalBed', 'Suan Dok Hospital', 'เตียงผู้ป่วย')
def hbed(st):
    """ward bed: steel frame on castors, raised back rest, mattress, pillow, sheet, side rails, chart board"""
    g = RNG(2); S = st.k == 'S'; Hh = st.k == 'H'; k = st.pick(1, 1, 1.5); fr = tc(st, '#d5d8d3', CREAM, '#6b6a5e'); te = tc(st, '#3b8f8c', TEAL, '#39504c'); o = []; w, L = .92, 2.02; zt = .52; ba = math.radians(st.pick(32, 48, 32))
    o.append(rods([(s * w / 2, -L / 2, zt) for s in (-1, 1)], [(s * w / 2, L / 2, zt) for s in (-1, 1)], .020 * k, 8, 'metal', fr)); o.append(rods([(-w / 2, y, zt) for y in (-L / 2, -.35, .25, L / 2)], [(w / 2, y, zt) for y in (-L / 2, -.35, .25, L / 2)], .018 * k, 8, 'metal', fr))
    for s in (-1, 1):
        for e in (-1, 1): o += [rods([(s * w / 2, e * (L / 2 - .1), .10)], [(s * w / 2, e * (L / 2 - .1), zt)], .020 * k, 8, 'metal', fr), cyl(.055 * k ** .5, .055 * k ** .5, .035 * k, 16, .006, 'rubber', False).rot('y', 90).mv(s * w / 2, e * (L / 2 - .1) + .02, .056 * k ** .5), boxes([[s * w / 2, e * (L / 2 - .1), .10]], [[.05 * k, .035, .07]], .005, 'steel')]
        o.append(rods([(s * w / 2, -L / 2 + .1, .2)], [(s * w / 2, L / 2 - .1, .2)], .014 * k, 6, 'metal', fr)); o.append(rods([(s * w / 2, -.6, .2)], [(s * w / 2, -.1, zt)], .012 * k, 6, 'metal', fr))
    # head and foot boards with rounded corners
    for y, h in ((-L / 2 - .03, .86), (L / 2 + .03, 1.06)):
        q = rnd(ar((-w / 2 - .02, .34), (w / 2 + .02, .34), (w / 2 + .02, h), (-w / 2 - .02, h)), st.pick(.12, .12, .26), 5); tb = np.c_[q[:, 0], np.full(len(q), y), q[:, 1]]; o.append(sweep(np.r_[tb], circ(.019 * k, 8), 'metal', up=(0, 1, 0), closed=True).tint(fr)); p = rnd(ar((-w / 2 + .05, .44), (w / 2 - .05, .44), (w / 2 - .05, h - .07), (-w / 2 + .05, h - .07)), st.pick(.08, .08, .20), 4); o.append(prism(p, .022 * k, .006, 'plastic').tint(te).mv(0, y, 0))
    # mattress in two parts, one tilted
    hy = .30; m1 = L / 2 + hy - .02; mt = tc(st, '#4f7f6c', PLUM, '#4a4a3c'); o.append(softbox(st, w - .06, m1, .11, 'plastic', mt, 1).mv(0, -L / 2 + m1 / 2, zt + .03)); m2 = L / 2 - hy; bk = softbox(st, w - .06, m2, .11, 'plastic', mt, 2).mv(0, m2 / 2, 0) + softbox(st, w * .62, .36, .13, 'cloth', tc(st, '#eceae0', CREAM, '#8a8266'), 3).mv(0, m2 - .22, .115) + boxes([[0, m2 / 2, -.015]], [[w - .1, m2, .02]], .004, 'steel'); bk = bk.rot('x', math.degrees(ba)); o.append(bk.mv(0, hy, zt + .035)); o.append(rods([(-.2, hy + m2 * .7 * math.cos(ba), zt + m2 * .7 * math.sin(ba)), (.2, hy + m2 * .7 * math.cos(ba), zt + m2 * .7 * math.sin(ba))], [(-.2, .25, zt), (.2, .25, zt)], .012, 6, 'steel'))
    # sheet: draped over the lower half
    nx, ny = (34, 26) if not st.lod else (12, 9); u = np.linspace(-1, 1, nx); v = np.linspace(0, 1, ny); U, Vv = np.meshgrid(u, v, indexing='ij'); hw = (w - .04) / 2; dr = st.pick(.20, .34, .24); s = np.abs(U) * (hw + dr); X = np.sign(U) * np.minimum(s, hw + .015); Z = zt + .155 - np.maximum(s - hw, 0) - .02 * (np.maximum(s - hw + .04, 0) > 0); Y = -L / 2 + .02 + Vv * (st.pick(1.08, .92, 1.08) + st.pick(0, .20, 0) * np.sin(U * 2.2 + .5)); nn = vnoise(np.c_[U.ravel() * 3, Vv.ravel() * 5, 0 * U.ravel()], 1., 7, 3).reshape(U.shape); fold = np.sin(Vv * 30 + U * 2) * .012 * (s > hw); Z = Z + nn * st.pick(.010, .030, .006) * (s < hw) + st.pick(.02, .05, .035) * np.exp(-((Vv - .97) / .035) ** 2); X = X + np.sign(U) * (fold + np.maximum(s - hw, 0) * .10); q = grid(np.stack([X, Y, Z], -1), 'cloth'); q = q if normals(q)[(nx // 2) * ny + ny // 2, 2] > 0 else q.flip(); sh = tc(st, '#cfe0dc', CORAL, '#7d7a64'); o += [q.tint(sh), q.mv(0, 0, -.006).flip().tint(sh * .7)]
    for s in (-1, 1):                                                          # folding side rails
        dz = 0 if not (Hh and s > 0) else -.26; y0, y1 = -.30, .62; o.append(rods([(s * (w / 2 + .035), y0, zt + z + dz) for z in (.14, .24, .34)], [(s * (w / 2 + .035), y1, zt + z + dz) for z in (.14, .24, .34)], .011 * k, 7, 'metal', fr)); yy = np.linspace(y0, y1, 5 if not S else 3); o.append(rods([(s * (w / 2 + .035), y, zt + .02 + dz) for y in yy], [(s * (w / 2 + .035), y, zt + .34 + dz) for y in yy], .011 * k, 7, 'metal', fr))
    o.append(boxes([[0, -L / 2 - .058, .62]], [[.24, .010, .32]], .003, 'steel', None, rots('y', [st.pick(0, 7, 0)]))); o.append(boxes([[0, -L / 2 - .066, .61]], [[.21, .004, .28]], 0, 'paper', None, rots('y', [st.pick(0, 7, 0)]))); o.append(rods([(.22, -L / 2 - .02, .30)], [(.22, -L / 2 - .20, .30)], .009 * k, 6, 'steel')); return join(o)
def softbox(st, sx, sy, sz, m, tint, seed=0):
    """cushion: box with rounded, slightly dented faces, on z=0"""
    n = 11 if not st.lod else 5; u = np.linspace(-1, 1, n); U, V = np.meshgrid(u, u, indexing='ij'); e = (1 - np.abs(U) ** 7) * (1 - np.abs(V) ** 7); nn = vnoise(np.c_[U.ravel() * 2 + seed * 3, V.ravel() * 2, 0 * U.ravel()], 1., seed, 2).reshape(U.shape) * st.pick(.05, .16, .03); T_ = sz * (.5 + .5 * e ** .5 * (1 + nn)); X, Y = U * sx / 2 * (1 - .02 * (1 - e)), V * sy / 2 * (1 - .02 * (1 - e)); a = grid(np.stack([X, Y, T_], -1), m); a = a if normals(a)[len(a.v) // 2, 2] > 0 else a.flip(); b = grid(np.stack([X, Y, sz - T_], -1), m); b = b if normals(b)[len(b.v) // 2, 2] < 0 else b.flip(); return (a + b).tint(tint)
@asset('IVStand', 'Suan Dok Hospital', 'เสาน้ำเกลือ')
def ivstand(st):
    k = st.pick(1, 1, 1.6); t = tc(st, '#ffffff', CREAM); H = 1.95; o = []; a = np.radians(np.arange(5) * 72 + 10); r = .29; o.append(rods([(0, 0, .13)] * 5, np.c_[np.cos(a) * r, np.sin(a) * r, np.full(5, .075)], .013 * k, 7, 'steel')); o += [cyl(.028 * k ** .5, .028 * k ** .5, .018 * k, 12, .003, 'rubber', False).rot('y', 90).rot('z', i * 41.).mv(math.cos(x) * r, math.sin(x) * r, .029 * k ** .5) for i, x in enumerate(a)]; o.append(rods(np.c_[np.cos(a) * r, np.sin(a) * r, np.full(5, .035)], np.c_[np.cos(a) * r, np.sin(a) * r, np.full(5, .08)], .008 * k, 6, 'steel'))
    o.append(lathe([(.035 * k, .09), (.04 * k, .12), (.03 * k, .17), (.018 * k, .18)], 14, 'steel')); le = st.pick(0, 4.5, 0); top = [rods([(0, 0, .15)], [(0, 0, 1.15)], .0125 * k, 10, 'steel'), rods([(0, 0, 1.1)], [(0, 0, H)], .009 * k, 9, 'steel'), cyl(.024 * k, .024 * k, .06, 12, .006, 'plastic', False).tint(tc(st, '#2c2f31', PLUM)).mv(0, 0, 1.14), rods([(0, 0, 1.14)], [(.05 * k, 0, 1.14)], .007 * k, 6, 'plastic', tc(st, '#2c2f31', PLUM))]
    for i in range(4 if st.k != 'S' else 2): an = np.radians(i * (90 if st.k != 'S' else 180) + 20); d = ar(math.cos(an), math.sin(an), 0); P = catmull([ar(0, 0, H - .03), ar(0, 0, H + .005) + d * .06, ar(0, 0, H - .01) + d * .12, ar(0, 0, H - .035) + d * .135, ar(0, 0, H - .03) + d * .16, ar(0, 0, H + .0) + d * .165], 3 if not st.lod else 1); top.append(tube(P, .0045 * k, 6, 'steel'))
    an = math.radians(20); bx, by = .135 * math.cos(an), .135 * math.sin(an); lq = tc(st, '#dfe9e6', TEAL, '#7a7a5c'); q = rnd(ar((-.055 * k, -.20), (.055 * k, -.20), (.062 * k, 0), (-.062 * k, 0)), .03, 3); top.append((prism(q, .030 * k, .010, 'plastic').tint(lq) + boxes([[0, 0, .012]], [[.05 * k, .008, .03]], .002, 'plastic', t) + quads(rq([[-.035 * k, -.15, .035 * k, -.05]], -.0165 * k), 'paper')).rot('z', 20).mv(bx, by, H - .075)); top.append(rods([(bx, by, H - .32)], [(bx, by, H - .275)], .008 * k, 7, 'plastic', lq)); top.append(rods([(bx, by, H - .40)], [(bx, by, H - .33)], .011 * k, 8, 'plastic', lq)); T_ = catmull([(bx, by, H - .40), (bx + .02, by, H - .70), (bx + .06, by - .03, H - 1.05), (bx + .03, by - .10, H - 1.30), (.04, -.08, H - 1.15), (.02, -.015, H - .85)] if st.k != 'H' else [(bx, by, H - .40), (bx + .03, by, H - .8), (bx + .02, by, H - 1.3), (bx + .1, by, .10), (bx + .3, by + .05, .012), (bx + .5, by - .1, .012)], 6 if not st.lod else 2); top.append(tube(T_, .0032 * k, 5, 'plastic').tint(lq)); tp = join(top); return join(o) + (tp.mv(0, 0, -.15).rot('x', le).rot('y', le * .6).mv(0, 0, .15) if le else tp).map(lambda v: np.c_[v[:, :2], np.maximum(v[:, 2], .003)])
@asset('Hospital_Corridor', 'Suan Dok Hospital', 'ทางเดินในหอผู้ป่วย')
def corridor(st):
    """6 m of ward corridor along y, 2.8 m wide and high: open towards both ends, so that pieces join"""
    g = RNG(12); L, w, h = 6., 2.9, 2.85; Hh = st.k == 'H'; S = st.k == 'S'; o = []; up = tc(st, '#dfe3d6', CREAM, '#8f957f'); lo = tc(st, '#8fb8a8', TEAL, '#4d6a5b'); fr = tc(st, '#8a8f88', PLUM, '#4c4f48'); dr = tc(st, '#c9b48a', CORAL, '#5a5340'); dz = 1.15
    dw, dh = 1.15, 2.12; doors = {-1: [(1.0, 1.0 + dw)], 1: [(3.6, 3.6 + dw)]}
    for s in (-1, 1):                                                          # wall seen from inside: x runs along the corridor
        D = doors[s]; win = [(.9, 1.25, 2.5, 2.15)] if s > 0 else [(3.3, 1.25, 4.9, 2.15)]; hs = [(a, 0, b, dh) for a, b in D] + win; q = []; X = [(a, b) for a, b in D]
        q.append(wall(st, L, h - dz, [(a, 0, c, e - dz) if b == 0 else (a, max(b - dz, 0.0), c, e - dz) for a, b, c, e in hs], 'paint', .14, up, seg=.8, seed=s + 3, dirt=1.6).mv(0, 0, dz)); q.append(wall(st, L, dz, [(a, 0, c, dz) for a, b, c, e in hs if b == 0], 'citytile', .14, lo, seg=.8, seed=s + 5, dirt=1.)); q.append(ledge(st, [(0, dz - .03), (.022, dz - .03), (.022, dz + .03), (0, dz + .03)], 0, X[0][0] - .06, 'teak', None, .005)); q.append(ledge(st, [(0, dz - .03), (.022, dz - .03), (.022, dz + .03), (0, dz + .03)], X[0][1] + .06, L, 'teak', None, .005))
        for a, b in ((0, X[0][0] - .06), (X[0][1] + .06, L)): q.append(ledge(st, [(0, 0), (.018, 0), (.018, .11), (.006, .125), (0, .125)], a, b, 'rubber', tc(st, '#8a8a86', PLUM), .004)); hz = .88; q.append(ledge(st, [(.055, hz - .06), (.085, hz - .06), (.095, hz), (.085, hz + .06), (.055, hz + .06)], a + .08, b - .08, 'plastic', tc(st, '#7a9a8e', GOLD, '#4b5a4e'), .012)); n = max(2, int((b - a) / .9)); x = np.linspace(a + .25, b - .25, n); q.append(boxes(np.c_[x, np.full(n, -.03), np.full(n, hz)], [[.05, .06, .05]], .006, 'steel'))
        for (a, b) in X:
            q.append(bars([(a - .06, 0, a, dh + .06), (b, 0, b + .06, dh + .06), (a, dh, b, dh + .06)], -.025, .19, .008 * st.bev, 'metal', fr)); oa = st.pick(0, 62, 0) if s < 0 else st.pick(0, 0, 24); lf = join([boxes([[dw / 2, .0, dh / 2 + .005]], [[dw - .012, .045, dh - .014]], .006, 'metal' if not S else 'paint', dr), boxes([[dw / 2, y, .16] for y in (-.024, .024)], [[dw - .04, .004, .28]], .001, 'steel'), boxes([[dw - .10, y, 1.02] for y in (-.03, .03)], [[.05, .012, .20]], .004, 'steel'), rods([(dw - .16, -.075, 1.05)], [(dw - .06, -.075, 1.05)], .009, 7, 'steel'), rods([(dw - .07, -.075, 1.05)], [(dw - .07, -.02, 1.05)], .009, 7, 'steel')]); vw = [(dw * .28, 1.30, dw * .72, 1.88)] if not S else [(dw * .25, 1.22, dw * .75, 1.72)]
            if S: lf = lf + ngon(np.c_[circ(.27, 24), np.zeros(24)], 'cityroom').cp(uv=None if False else None) if False else lf + lathe([(.30, 0), (.30, .02), (.25, .02), (.25, 0)], 28, 'metal', cap=False).tint(hexc(GOLD)).rot('x', 90).mv(dw / 2, -.023, 1.47) + ngon(np.c_[circ(.25, 24), np.full(24, .006)], 'glass').rot('x', 90).mv(dw / 2, -.022, 1.47)
            else: lf = lf + bars([(vw[0][0] - .03, vw[0][1] - .03, vw[0][2] + .03, vw[0][1]), (vw[0][0] - .03, vw[0][3], vw[0][2] + .03, vw[0][3] + .03), (vw[0][0] - .03, vw[0][1], vw[0][0], vw[0][3]), (vw[0][2], vw[0][1], vw[0][2] + .03, vw[0][3])], -.034, .068, .004, 'metal', fr) + quads(rq(vw, -.026), 'cityroom', cuv([T.cell(6)])) + quads(rq(vw, -.026), 'cityroom', cuv([T.cell(6)])).rot('z', 180).mv(dw, 0, 0)
            q.append(lf.rot('z', oa).mv(a, .06, 0)); q.append(rooms([(a, 0, b, dh)], .14, 1.4, (.16, .17, .16) if Hh else (.5, .5, .46), 'plaster')) if oa else None; q.append(sign(st, 32 if s < 0 else 34, .62, .155, .025).rot('y', st.pick(0, 9 * (s < 0), 0)).mv((a + b) / 2, -.001, dh + .22)); q.append(boxes([[b + .22, -.02, 1.28]], [[.085, .02, .13]], .004, 'plastic', tc(st, '#eeeeea', CREAM)))
        q.append(wins(st, win, .05, 2, (), .035, .04, seed=s + 8, kind='ward', tint=fr, broken=st.pick(0, .5, 0))); q.append(sills(st, win, 'paint', up, .04, .03, .03))
        if s > 0: q.append(notice(st, 1.45).mv(5.25, -.001, 1.36))
        else: q.append(boxes([[2.75, -.10, 1.05]], [[.26, .20, .62]], .02 * st.bev, 'metal', tc(st, '#b3261e', CORAL))); q.append(quads(rq([[2.64, .98, 2.86, 1.18]], -.203), 'paper')); q.append(lathe([(.055, 0), (.075, .03), (.075, .42), (.03, .50), (.02, .55)], 14, 'metal').tint(tc(st, '#b3261e', CORAL)).mv(5.35, -.09, .28) if not Hh else Part())
        o.append(edge(join(q), *(((w / 2, L / 2), (w / 2, -L / 2)) if s > 0 else ((-w / 2, -L / 2), (-w / 2, L / 2)))))
    o.append(slab(rectp(-w / 2 - .14, -L / 2, w / 2 + .14, L / 2), 0., 'cityterrazzo'));  fl = 2 * L
    # ceiling grid with missing boards, lamps, sprinkler pipe
    s_ = .6 * st.pick(1, 1, 1.6); nx, ny = 5 if not S else 3, 10 if not S else 6; cw, cl = w / nx, L / ny; Q, tn = [], []
    lampc = {(nx // 2, j) for j in ((1, 6) if not S else (1, 4))}
    for i in range(nx):
        for j in range(ny):
            x, y = -w / 2 + (i + .5) * cw, -L / 2 + (j + .5) * cl
            if (i, j) in lampc: continue
            if Hh and g.random() < .20: continue
            dz_ = g.random() * st.pick(.002, .012, 0); a = g.normal() * .0 ; Q.append([x, y, h + .012 + dz_]); tn.append(.88 + .16 * g.random() - (.35 * (g.random() < .3) if Hh else 0))
    o.append(boxes(Q, [[cw - .012, cl - .012, .018]], .004 * st.bev, 'paint', np.array(tn)[:, None] * tc(st, '#eceae2', PEACH, '#8b8a7a'))); G = [((-w / 2 + i * cw, -L / 2, h), (-w / 2 + i * cw, L / 2, h)) for i in range(nx + 1)] + [((-w / 2, -L / 2 + j * cl, h), (w / 2, -L / 2 + j * cl, h)) for j in range(ny + 1)]; G[nx + 1] = ((-w / 2, -L / 2 + .0126, h), (w / 2, -L / 2 + .0126, h)); G[-1] = ((-w / 2, L / 2 - .0126, h), (w / 2, L / 2 - .0126, h)); o.append(beams([a for a, b in G], [b for a, b in G], .025, .012, 0, 'metal', tc(st, '#d9d9d2', GOLD, '#6b6a60'))); o.append(slab(rectp(-w / 2 - .14, -L / 2, w / 2 + .14, L / 2), h + .55, 'concrete', (.35, .35, .33), False)); o += [quads([[(s * (w / 2 + .0), -L / 2, h), (s * (w / 2), L / 2, h), (s * (w / 2), L / 2, h + .55), (s * (w / 2), -L / 2, h + .55)][::s]], 'concrete', None, (.4, .4, .38)) for s in (-1, 1)]; o.append(rods([(-.9, -L / 2, h + .3), (-.7, -L / 2, h + .36), (.8, -L / 2, h + .32)], [(-.9, L / 2, h + .3), (-.7, L / 2, h + .36), (.8, L / 2, h + .32)], ar(.05, .03, .08), 8, 'metal', ar((.7, .3, .2), (.6, .6, .6), (.55, .57, .58))))
    for k_, (i, j) in enumerate(sorted(lampc)):
        x, y = -w / 2 + (i + .5) * cw, -L / 2 + (j + .5) * cl; on = not Hh or k_ == 1; hang = Hh and k_ == 0; b = [bars([(-cl, -.0, cl, .06)], -.15, .30, .006, 'metal', (.85, .86, .82))]; b = boxes([[0, 0, .03]], [[.30, 1.2, .06]], .008, 'metal', (.88, .89, .85)) + rods([(dx, -.55, -.012) for dx in (-.07, .07)], [(dx, .55, -.012) for dx in (-.07, .07)], .013, 8, ('glowcold' if Hh else 'glowwhite') if on else 'plastic'); b = b.rot('x', 24).rot('y', 9).mv(0, 0, -.42) + rods([(-.1, .5, -.18), (.1, .5, -.18)], [(-.1, .5, .1), (.1, .5, .1)], .005, 4, 'rubber') if hang else b; o.append(b.mv(x, y, h - .01))
    o.append(sign(st, 33, 1.1, .275, .06, both=True).mv(.0, 1.1, h - .28).rot('y', st.pick(0, 3, 0))); o.append(rods([(-.4, 1.07, h - .16), (.4, 1.07, h - .16)], [(-.4, 1.07, h + .02), (.4, 1.07, h + .02)], .006, 5, 'steel')) if not Hh else None
    if Hh:                                                                     # fallen ceiling boards, papers, puddle rim
        n = 7; o.append(boxes(np.c_[(g.random(n) - .5) * 2.3, (g.random(n) - .5) * 5.2, .012 + .02 * g.random(n)], np.c_[.25 + .3 * g.random(n), .2 + .35 * g.random(n), np.full(n, .016)], .003, 'paint', (.62, .60, .5), rots('z', g.random(n) * 180) @ rots('x', g.normal(size=n) * 2.0))); n = 26; q = np.c_[(g.random(n) - .5) * 2.5, (g.random(n) - .5) * 5.6, .004 + np.arange(n) * .0005]; o.append(boxes(q, [[.21, .297, .001]], 0, 'paper', st.tints(n, .2, .04), rots('z', g.random(n) * 360)))
    else: o.append(pot(st, .20, .36, 4, .9, 'concrete').mv(-1.2, 2.5, 0))
    x_ = w / 2 - .02; y_ = L / 2 - doors[1][0][0] - dw / 2; o.append(boxes([[x_, y_, dh + .44]], [[.05, .16, .10]], .008, 'plastic', (.8, .8, .76)) + balls([(x_ - .05, y_, dh + .44)], .035, (1, 1, 1), 'glowred' if Hh else 'plastic')); return join(o).mv(0, 0, .02) + ring(st, rectp(-w / 2 - .14, -L / 2, w / 2 + .14, L / 2), [(0, 0), (0, .02)], 'concrete')
def notice(st, w=1.2, h=.85):
    """cork board with sheets of paper, back at y=0, standing on z=0"""
    g = RNG(6); n = 9; o = [boxes([[0, -.012, h / 2]], [[w, .024, h]], .004, 'cloth', tc(st, '#a87f4f', GOLD)), bars([(-w / 2 - .03, -.03, w / 2 + .03, 0), (-w / 2 - .03, h, w / 2 + .03, h + .03), (-w / 2 - .03, 0, -w / 2, h), (w / 2, 0, w / 2 + .03, h)], -.035, .035, .004, 'teak')]; X = (np.arange(n) % 5 - 2) * w / 5.2; Z = h * (.72 - .46 * (np.arange(n) // 5)); k = g.random(n) > st.pick(0, .35, 0); o.append(boxes(np.c_[X, np.full(n, -.026), Z][k], np.c_[np.full(n, .17), np.full(n, .002), np.full(n, .24)][k], 0, 'paper', st.tints(n, .15, .12)[k], rots('y', g.normal(size=n) * st.pick(2, 9, 0))[k])); return join(o)
@asset('KadSuanKaew_Entrance', 'Kad Suan Kaew', 'ทางเข้ากาดสวนแก้ว')
def ksk_ent(st):
    """20 m of the main entrance, for close views: big stair, brick columns laid stone by stone, doors, overhanging volume with the sign"""
    g = RNG(4); B = kb(st); S = st.k == 'S'; Hh = st.k == 'H'; o = []; cop = tc(st, '#a49589', CREAM); fr = tc(st, '#4a4038', PLUM, '#26221f'); z = 1.6; W = 10.
    o.append(stairs(st, 13, z, 3.4, 'concrete', tint=tc(st, '#b0a195', CREAM)).mv(0, -7.6, 0)); yb = 10.9; D = ar((-W, -4.2), (W, -4.2), (W, yb), (-W, yb)); o.append(ring(st, D, [(0, 0), (0, z - .15), (.06, z - .15), (.06, z), (-.4, z)], tint=B)); o.append(slab(off(D, -.38), z + .001, 'paver', tc(st, '#b99a86', PEACH)))
    for x in (-3.2, 3.2): o.append(rail(st, (x, -7.4, .16), (x, -4.3, z), .92, 'pipe', 'steel', post=1.05))
    for s in (-1, 1): o.append(planter(st, 3.2, 3.2, 1.25, 11 + s, True, kind=(0, 1, 2)).mv(s * 8.3, -5.9, 0)); o.append(weeds(st, np.c_[s * 8.3 + (g.random(5) - .5) * 2.4, -5.9 + (g.random(5) - .5) * 2.4, np.full(5, 1.2)], 3 + s, .6))
    r = st.pick(.68, .68, 1.08)
    for i, x in enumerate((-6.6, 0, 6.6)): o.append(lean(st, brickcol(st, r, 7.0, seed=i, real=st.pick(2.6, 2.6, 0) if not st.lod else 0), .4, i).mv(x, -1.9, z))
    # recessed front: doors, side lights, brick piers
    pw = 5.6; X = [-8.4, -2.8, 2.8]; hs = [(x + .45, 0, x + pw - .45, 3.7) for x in X]; hi = [(x + .45, 4.3, x + pw - .45, 6.2) for x in X]; f = wall(st, 2 * W, 7.4, hs + hi, 'brickwall', .45, B, x0=-W, seed=3, dirt=1.1); f = f + wins(st, hi, .25, 4, (), fw=.07, fd=.09, seed=6, tint=fr, broken=st.pick(0, .4, 0)); T_ = 2.45
    if S: f = f + arch(st, hi, None if False else .9, .45, 'brickwall', B, True, .22, .08, 'paint', hexc(GOLD))
    for j, (a, b, c, e) in enumerate(hs):
        w = c - a; f = f + bars([(a, 0, a + .10, e), (c - .10, 0, c, e), (a + .1, e - .10, c - .1, e), (a + .1, T_, c - .1, T_ + .10), (a + 1.30, 0, a + 1.38, T_), (c - 1.38, 0, c - 1.30, T_), (a + 1.3, T_ + .1, a + 1.38, e - .1), (c - 1.38, T_ + .1, c - 1.30, e - .1), (a + .1, 0, a + 1.3, .34), (c - 1.3, 0, c - .1, .34)], .22, .12, .008 * st.bev, 'metal', fr); G = [(a + .1, .34, a + 1.3, T_), (c - 1.3, .34, c - .1, T_), (a + .1, T_ + .1, a + 1.3, e - .1), (c - 1.3, T_ + .1, c - .1, e - .1), (a + 1.38, T_ + .1, c - 1.38, e - .1)]; cl = [T.cell(g.choice(T.ROOM['office' if not Hh else 'dark'])) for _ in G]
        if Hh: k = g.random(5) < .4; f = f + shards(ar(*G)[k], .28, g); G, cl = ar(*G)[~k], [c_ for c_, q in zip(cl, k) if not q]
        f = f + (quads(rq(G, .28), 'cityroom', cuv(cl)) if len(G) else Part()); dw = (w - 2.76) / 2                       # pair of doors
        for s in (0, 1):
            lf = bars([(0, 0, .07, T_ - .02), (dw - .08, 0, dw - .01, T_ - .02), (.07, T_ - .10, dw - .08, T_ - .02), (.07, .01, dw - .08, .20), (.07, .95, dw - .08, 1.02)], -.025, .05, .006, 'metal', fr) + (quads(rq([(.07, .2, dw - .08, .95), (.07, 1.02, dw - .08, T_ - .1)], 0), 'cityroom', cuv([T.cell(6), T.cell(6)])) if not (Hh and g.random() < .5) else shards([(.07, 1.02, dw - .08, T_ - .1)], 0, g)) + rods([(dw - .16, -.10, .75)], [(dw - .16, -.10, 1.45)], .016 * st.pick(1, 1, 1.6), 8, 'steel') + rods([(dw - .16, -.10, z_) for z_ in (.8, 1.4)], [(dw - .16, 0, z_) for z_ in (.8, 1.4)], .010, 6, 'steel'); an = st.pick((0, 28)[j == 1 and s == 0], (0, 52)[j == 0 and s == 1], (0, 40)[j == 1]); lf = lf if s == 0 else lf.sc(-1, 1, 1).flip() if lf.f is not None and False else lf.rot('z', 180).mv(dw, 0, 0) if False else lf; q = lf.rot('z', an) if s == 0 else mir(lf).rot('z', -an); f = f + q.mv(a + 1.38 if s == 0 else c - 1.38, .28, .01)
        f = f + rooms([(a + 1.38, 0, c - 1.38, T_)] if not Hh else [(a + .1, 0, c - .1, e - .08)], .34, 4.0, (.30, .27, .24) if not Hh else (.10, .11, .11), 'plaster')
        if Hh and j != 0: n = 5; f = f + boxes(np.c_[np.full(n, (a + c) / 2) + g.normal(size=n) * .12, np.full(n, .13) - .02 * (np.arange(n) % 2), .35 + np.arange(n) * .46 + g.normal(size=n) * .05], np.c_[2.6 + g.random(n) * 1.2, np.full(n, .03), np.full(n, .20)], .004, 'teak', st.tints(n, .3, .05) * .8, rots('y', g.normal(size=n) * 4.5)) + boxes([[a + .75, .19, 1.3]], [[1.25, .016, 2.3]], .002, 'teak', (.95, .85, .7), rots('y', [2.]))
    f = f + bars([(x - .06, 0, x + .06, .12) for x in ()] or [(-W, 0, -8.0, .14), (8.0, 0, W, .14)], -.05, .06, .01, 'concrete', cop); o.append(f.mv(0, 5.2, z)); w_ = W - .9; y1 = yb - .9                        # the hall behind the doors is closed on its sides and back
    hs_ = [(3.0, 0, 5.4, 2.7), (12.6, 0, 13.8, 2.15)]; hv = [(1.2 + i * 3.4, 4.6, 3.2 + i * 3.4, 5.6) for i in range(5)]; o.append(edge(wall(st, 2 * w_, 7.2, hs_ + hv, 'brickwall', .30, B, seed=8) + at(roller(st, 2.4, 2.7, 0, seed=3), 3.0, .10) + bars(hs_[1:], .10, .05, .006, 'metal', tc(st, '#6b7a70', TEAL)) + bars([(a_ + .04, z_ + j * .16, c_ - .04, z_ + j * .16 + .06) for a_, z_, c_, _ in hv for j in range(6)], .06, .10, 0, 'metal', tc(st, '#7a7670', CREAM)) + rooms(hv, .2, .3) + join([pipe(st, x, 0, 7.0, .07) for x in (.6, 10.7, 2 * w_ - .6)]), (w_, y1), (-w_, y1), z)); o += [edge(wall(st, y1 - 5.3, 7.2, (), 'brickwall', tint=B, seed=9), a_, b_, z) for a_, b_ in (((w_, 5.3), (w_, y1)), ((-w_, y1), (-w_, 5.3)))]; o += [edge(wall(st, math.dist(a_, b_), 7.2, (), 'brickwall', tint=B, seed=10), a_, b_, z) for a_, b_ in (((W, 5.2), (W, 5.65)), ((W, 5.65), (w_, 5.65)), ((-w_, 5.65), (-W, 5.65)), ((-W, 5.65), (-W, 5.2)))]
    # the overhanging volume with its coffered underside
    z0, z1 = 8.6, 13.4; M = ar((-W, -5.2), (W, -5.2), (W, yb), (-W, yb)); M = rnd(M, 3.0, 6) if S else M; o.append(crumble(st, ring(st, M, [(-1.1, z0 - .1), (0, z0 + .35), (0, z1 - .5), (.14, z1 - .45), (.14, z1 - .1), (.02, z1), (-.45, z1)] if not S else [(-1.8, z0 - .1), (-.45, z0 + .3), (0, z0 + 1.3), (.05, z1 - 1.2), (.35, z1 - .5), (.25, z1), (-.45, z1)], tint=B, seed=11, dirt=1.6, seg=st.pick(2., .4, 2.), r=st.pick(.025, .025, .25)), z1, .55, 5, .6)); o.append(slab(off(M, -.44), z1 - st.pick(.01, .56, .01), 'concrete')); o.append(slab(off(M, -1.09), z0 - .1, 'metal', tc(st, '#4a443e', PLUM), False)); y = np.arange(-4.0, 5.2, .62 * st.pick(1, 1, 1.5)); k = g.random(len(y)) > st.pick(0, .14, 0); o.append(boxes(np.c_[np.zeros(len(y)), y, np.full(len(y), z0 - .17)][k], [[2 * W - st.pick(2.4, 2.4, 4.6), .08, .14]], .008, 'metal', tc(st, '#5f564e', CORAL), rots('y', g.normal(size=len(y)) * st.pick(0, .35, 0))[k]))
    for z_ in (z0 + .95, z1 - 1.25): o.append(ring(st, M, [(-.01, z_), (.04, z_), (.04, z_ + .22), (-.01, z_ + .22)] if not S else [(-.05, z_), (.28, z_), (.28, z_ + .42), (-.05, z_ + .42)], 'brickwall' if not S else 'paint', r=st.pick(.025, .025, .10), tint=B * .82 if not S else hexc(GOLD), dirt=.6))
    for x in (-3.3, 3.3): o.append(fluor(st, 1.5).mv(x, -2.6, z0 - .2)); o.append(fluor(st, 1.5).mv(x, 2.2, z0 - .2))
    te = tc(st, '#2f8f8a', GOLD, '#2c4a47'); o.append(text(st, 'ksk', 1.35, .20, 'metal', te).mv(0, -5.2, z0 + 2.15)); o.append(boxes([[3.3, -2.6, z0 - .30]], [[1.5, .11, .02]], 0, 'glowcold') if Hh else Part()); o.append(text(st, 'kskback', .46, .09, 'metal', tc(st, '#4b3a30', CREAM, '#2a2320')).mv(0, -5.2, z0 + 1.42))
    for i, x in enumerate(np.linspace(-6, 6, 7)):                              # bollards along the kerb
        if Hh and i in (2, 5): continue
        o.append(lathe([(.085, 0), (.085, .82), (.05, .9), (.01, .92)], 14, 'metal', cap=False).tint(tc(st, '#c8372d', CORAL)).mv(x, -8.6, 0)); o.append(cyl(.09, .09, .14, 14, .003, 'metal', False).tint((.95, .95, .92)).mv(x, -8.6, .42))
    o.append(boxes([[0, -8.3, .03]], [[2 * W, 1.4, .06]], .01, 'paver')); o += [bench(st, 5 + i).rot('z', 0).mv(x, 4.4, z) for i, x in enumerate((-9., 9.))] if not S else []
    if Hh: o += [vines(st, 19, 4.6, 12, 60, True, 1., size=.8).mv(-9.5, -5.3, z1 - 4.5), vines(st, 19, 6, 9, 61, size=.7).mv(-9.5, 5.1, z), weeds(st, np.c_[g.random(70) * 19 - 9.5, -g.random(70) * 1.6 - 7.6, np.full(70, .06)], 3, .5), weeds(st, np.c_[g.random(26) * 19 - 9.5, g.random(26) * 8 - 3.8, np.full(26, z)], 4, .35), rods([(-6, -4.6, z + .75)], [(6, -4.6, z + .55)], .012, 5, 'steel')]; n = 30; o.append(boxes(np.c_[g.random(n) * 18 - 9, g.random(n) * 8.5 - 3.6, z + .006 + np.arange(n) * .0004], [[.21, .297, .001]], 0, 'paper', st.tints(n, .3, .05) * .8, rots('z', g.random(n) * 360)))
    elif st.k == 'N': o.append(vines(st, 19, 1.6, 6, 60, True, 1.).mv(-9.5, -5.3, z1 - 1.5))
    return join(o).mv(0, -1., 0)
def mir(p):
    """mirror image in x with the faces kept outward"""
    q = p.cp(v=p.v * ar(-1, 1, 1)); f = q.f.copy(); uv = q.uv.copy(); t = f[:, 3] < 0; f[t] = f[t][:, [2, 1, 0, 3]]; uv[t] = uv[t][:, [2, 1, 0, 3]]; f[~t] = f[~t][:, ::-1]; uv[~t] = uv[~t][:, ::-1]; return q.cp(f=f, uv=uv)
# ------------------------------------------------------------------ things several buildings share
def clock(st, r=.8, hh=10, mm=9, tint=None, rim=None, m='metal', face='paint'):
    """clock face with marks and hands; back at y=0"""
    n = st.n(36, 12); rim = tc(st, '#8a6a34', GOLD) if rim is None else rim; f = tc(st, '#f2eee0', CREAM) if tint is None else tint; k = st.pick(1, 1, 1.6); o = [lathe([(r, 0), (r, .10), (r - .03, .13), (r * .90, .13), (r * .88, .07), (.001, .07)], n, m, cap=False).tint(rim), lathe([(r * .89, .072), (.001, .073)], n, face, cap=False).tint(f if face == 'paint' else (.55, .55, .55))]; a = np.radians(np.arange(12) * 30); o.append(boxes(np.c_[np.sin(a) * r * .76, np.cos(a) * r * .76, np.full(12, .08)], [[.05 * r * k, .17 * r, .012]], 0, 'metal', (.13, .12, .12), rots('z', -np.degrees(a))))
    if st.k == 'H': hh, mm = 3, 7
    for an, L, w in (((hh + mm / 60) * 30, .48, .075), (mm * 6, .72, .05)): t = math.radians(an); o.append(boxes([[math.sin(t) * L * r / 2, math.cos(t) * L * r / 2, .095]], [[w * r * k, L * r * 1.15, .012]], 0, 'metal', (.10, .09, .10), rots('z', [-an])))
    o.append(cyl(.06 * r, .06 * r, .03, 12, .004, 'metal').tint((.1, .1, .1)).mv(0, 0, .09)); return join(o).rot('x', 90)
def lamp(st, h=4.2, arms=1, on=True, tint=None):
    """street or garden lamp with globes; in the horror set only on=2 still burns"""
    k = st.pick(1, 1, 1.5); t = tc(st, '#33403c', PLUM) if tint is None else tint; g_ = glows(st) if (on and st.k != 'H') or on == 2 else 'plastic'; o = [lathe([(.17 * k, 0), (.17 * k, .10), (.11 * k, .16), (.10 * k, .55), (.065 * k, .62), (.05 * k, .75), (.042 * k, h - .3), (.06 * k, h - .26), (.06 * k, h - .2), (.035 * k, h - .16), (.035 * k, h)], st.n(14), 'metal', r=.006).tint(t)]; P = [(0, h)] if arms == 1 else [(s * .42 * k, h - .12) for s in (-1, 1)]; r = .17 * k
    for x, z in P: o.append(lathe([(.04, z), (.10 * k, z + .05), (r, z + .22 * k), (r * .8, z + .36 * k), (.02, z + .42 * k)], st.n(16), g_, r=.02, cap=False).tint((1, 1, 1) if g_ != 'plastic' else (.75, .74, .66)).mv(x, 0, 0)); o.append(lathe([(r * .6, z + .38 * k), (r * .3, z + .46 * k), (.01, z + .54 * k)], 12, 'metal', cap=False).tint(t).mv(x, 0, 0))
    if arms > 1: q = catmull([(-.42 * k, 0, h - .10), (-.36 * k, 0, h - .34), (0, 0, h - .30), (.36 * k, 0, h - .34), (.42 * k, 0, h - .10)], 5); o.append(tube(q, .022 * k, 7, 'metal').tint(t))
    return join(o)
def flag(st, h=8., col=None, seed=0, w=1.8, fh=1.2):
    """pole with a plain or striped cloth"""
    g = RNG(seed); o = [rods([(0, 0, 0)], [(0, 0, h)], .045 * st.pick(1, 1, 1.5), 8, 'steel', r1=.028), lathe([(.02, h), (.06, h + .05), (.02, h + .12), (.001, h + .13)], 10, 'gilt', cap=False)]
    if st.k == 'H' and col is None: return join(o)                              # the national flag was taken down with care when the city emptied: a bare pole
    X = np.linspace(0, 1, 13); q = np.stack([np.c_[X * w * (.80 if st.k == 'H' else 1), .16 * np.sin(X * 7 + seed) * X, np.full(13, h - .15 - z * fh) - X ** 1.5 * st.pick(.25, .75, .12) - z * .02 * np.sin(X * 9)] for z in np.linspace(0, 1, 6)], 1); cols = col if col is not None else [tc(st, '#c23b36', CORAL), hexc('#f2efe6'), tc(st, '#2f3f7c', PLUM), tc(st, '#2f3f7c', PLUM), hexc('#f2efe6')][:5]; cols = [cols] * 5 if not isinstance(cols, list) else cols
    for i in range(5): a = grid(q[:, i:i + 2], 'cloth').tint(cols[i] * (.75 if st.k == 'H' else 1)); o += [a.mv(0, .006, 0) if fn_y(a) > 0 else a.mv(0, -.006, 0), (a.flip().mv(0, -.006, 0) if fn_y(a) > 0 else a.flip().mv(0, .006, 0))]
    return join(o)
def fn_y(p): e = p.v[p.f[0, :3]]; return np.cross(e[1] - e[0], e[2] - e[0])[1]
def breeze(st, w, h, c=.30, d=.12, m='concrete', tint=None, kind=0):
    """screen of ventilating blocks, x 0..w, z 0..h, front at y=0"""
    c = c * st.pick(1, 1, 1.7); nx, nz_ = max(1, round(w / c)), max(1, round(h / c)); cx, cz = w / nx, h / nz_; t = .045 * st.pick(1, 1, 1.6); g = RNG(int(w * 77 + h)); o = [quads([[(0, d + .04, 0), (w, d + .04, 0), (w, d + .04, h), (0, d + .04, h)]], 'plaster', None, (.07, .075, .08))]
    if st.lod > 1: return join(o + [bars([(0, z, w, z + t) for z in np.arange(nz_ + 1) * cz], 0, d, 0, m, tint)])
    o.append(bars([(i * cx - t / 2, 0, i * cx + t / 2, h) for i in range(nx + 1)], 0, d, 0, m, tint)); o.append(bars([(0, max(j * cz - t / 2, 0), w, j * cz + t / 2) for j in range(nz_ + 1)], .004, d - .008, 0, m, tint)); X, Z = np.meshgrid((np.arange(nx) + .5) * cx, (np.arange(nz_) + .5) * cz, indexing='ij'); X, Z = X.ravel(), Z.ravel(); k = g.random(len(X)) > st.pick(0, .10, 0); X, Z = X[k], Z[k]
    if st.lod: return join(o)
    if kind == 0: r = min(cx, cz) * .30; q = lathe([(r + .02, 0), (r + .02, d - .02), (r - .02, d - .02), (r - .02, 0)], 8, m, cap=False).rot('x', 90); q = q.mv(0, d - .01, 0); o.append(arr(q, None, np.c_[X, 0 * X, Z], None, _t(tint, len(X)))); o.append(beams(np.c_[X - cx * .45, 0 * X + d / 2, Z], np.c_[X - r, 0 * X + d / 2, Z], d * .8, .03, 0, m, tint)); o.append(beams(np.c_[X + r, 0 * X + d / 2, Z], np.c_[X + cx * .45, 0 * X + d / 2, Z], d * .8, .03, 0, m, tint))
    else: o.append(beams(np.r_[np.c_[X - cx / 2, 0 * X + d / 2, Z], np.c_[X, 0 * X + d / 2, Z - cz / 2]], np.r_[np.c_[X, 0 * X + d / 2, Z + cz / 2], np.c_[X + cx / 2, 0 * X + d / 2, Z]], d * .8, .03, 0, m, tint))
    return join(o)
def colon(st, h, r=.22, m='limewash', tint=None, cap=.12):
    """plain round column with base and capital"""
    p = lathe([(r * 1.5, 0), (r * 1.5, .14), (r * 1.2, .18), (r * 1.2, .26), (r, .32), (r * .90, h - .45), (r * 1.12, h - .40), (r * 1.12, h - .32), (r * .95, h - .28), (r * 1.45, h - cap), (r * 1.45, h)], st.n(st.pick(20, 20, 24), 8), m, r=.012, cap=False); return p.tint(tint) if tint is not None else p
# ------------------------------------------------------------------ Chiang Mai University
@asset('CMU_Gate', 'Chiang Mai University', 'ประตูหน้า มหาวิทยาลัยเชียงใหม่')
def cmu_gate(st):
    """name wall with flower beds, flags and guard house"""
    g = RNG(3); S = st.k == 'S'; Hh = st.k == 'H'; o = []; wh = tc(st, '#ece7dc', CREAM); br = tc(st, '#cfae98', CORAL); R = st.pick(60, 60, 26); W = 20.; bt = 'brickwall'
    f = [wall(st, W, .75, (), 'limewash', tint=wh, x0=-W / 2, seed=1), ledge(st, [(.0, .70), (.12, .72), (.12, .86), (-.05, .90)], -W / 2, W / 2, 'limewash', wh, .02)]; hh = 2.55; f.append(wall(st, W, hh - .9, (), bt, tint=br, x0=-W / 2, z0=.88, seed=2).mv(0, .06, 0)); f.append(ledge(st, [(-.06, hh), (.12, hh), (.16, hh + .05), (.16, hh + .17), (.10, hh + .22), (-.70, hh + .22), (-.70, hh + .03), (-.58, hh)], -W / 2, W / 2, 'limewash', wh, .02, dirt=1)); f.append(text(st, 'cmu', .92, .09, *st.pick(('plastic', hexc('#f3c548')), ('gilt',), ('gilt',))).mv(0, .05, 1.42)); f.append(text(st, 'cmuen', .26, .05, *st.pick(('plastic', hexc('#f3c548')), ('gilt',), ('gilt',))).mv(0, .05, 1.03))
    f.append(wall(st, W, hh, (), 'limewash', tint=wh * .92, x0=-W / 2, seed=3).rot('z', 180).mv(0, .60, 0)); o.append(bend(join(f), R))
    for s in (-1, 1):                                                          # stepped piers at the ends
        a = s * (W / 2 + .5) / R; x, y = R * math.sin(a), R * math.cos(a) - R; q = [block(st, rectp(-.55, -.45, .55, .85), 0, 3.1, 'limewash', wh), ring(st, rectp(-.55, -.45, .55, .85), [(0, 2.9), (.12, 2.98), (.12, 3.14), (-.1, 3.24), (-.3, 3.24)], 'limewash', .02, .02, tint=wh), slab(rectp(-.5, -.4, .5, .8), 3.2, 'limewash', wh), block(st, rectp(-.8, -.2, .8, .6), 0, 1.9, 'limewash', wh * .97).mv(s * 1.0, .0, 0)]; q.append(lathe([(.10, 3.2), (.24, 3.26), (.30, 3.42), (.20, 3.62), (.05, 3.78), (.01, 3.9)], 18, 'gilt', cap=False)); o.append(at(join(q), x, y, 0, -math.degrees(a)))
    # bed in front: kerb, clipped hedge, flowers
    bd = np.r_[[(x, y) for x, y in zip(np.linspace(-W / 2, W / 2, 13), -2.5 - 0 * np.linspace(-1, 1, 13) - (1 - np.linspace(-1, 1, 13) ** 2) * .6)], [(W / 2, -.2), (-W / 2, -.2)]]; o.append(ring(st, bd, [(0, 0), (0, .22), (-.16, .22), (-.16, .10)], 'concrete', .02, .02, tint=tc(st, '#c9c4b8', CREAM))); o.append(slab(off(bd, -.15), .14, 'soil')); xs = np.arange(-W / 2 + .7, W / 2, 1.05)
    for i, x in enumerate(xs):
        u = x / (W / 2); y = -.55 - .0 * u; sk = Hh and g.random() < .35
        if not sk: o.append(bush(st, 1.1, .7, .62 * (1 if not Hh else .6 + .8 * g.random()), 40 + i, (0, 0, 1) if not Hh else (0, 1, 3), .36, 1.1, box_=True).mv(x, y, .12))
        if not Hh or g.random() < .3: o.append(bush(st, .95, .8, .34, 80 + i, (2, 2, 0) if (i // 3) % 2 == 0 or S else (0, 3, 2), .26, 1.0).mv(x, -1.65 - (1 - u * u) * .5, .12))
    if Hh: o.append(weeds(st, np.c_[g.random(90) * W - W / 2, -g.random(90) * 2.2 - .4, np.full(90, .12)], 5, .8)); o.append(bend(vines(st, W, 2.4, 11, 9, size=.55).mv(-W / 2, 0, .1), R)); o.append(bend(vines(st, W, 1.2, 9, 10, True, size=.5).mv(-W / 2, -.1, 1.7), R))
    for i, x in enumerate((-7.5, -5, -2.5, 2.5, 5, 7.5)): c = [tc(st, '#6d4c93', PLUM), tc(st, '#e8b93c', GOLD)][i % 2]; o.append(flag(st, 6.4 + .5 * (i in (2, 3)), c, i, 1.5, 1.0).mv(x, 2.0, 0)) if not (Hh and i in (1, 4)) else o.append(rods([(x, 2, 0)], [(x + .3, 2, 5.2)], .045, 8, 'steel'))
    # guard house and barrier on the right
    gx, gy = W / 2 + 6.2, 1.4; w, d = 2.6, 2.4; h = [(.35, .95, w - .35, 2.15)]; q = []
    for i, (a, b) in enumerate((((-w / 2, -d / 2), (w / 2, -d / 2)), ((w / 2, -d / 2), (w / 2, d / 2)), ((w / 2, d / 2), (-w / 2, d / 2)), ((-w / 2, d / 2), (-w / 2, -d / 2)))): L = w if i % 2 == 0 else d; H_ = [(.35, .95, L - .35, 2.15)] if i != 2 else [(.8, 0, 1.65, 2.05)]; q.append(edge(wall(st, L, 2.6, H_, 'limewash', .12, wh, seed=i) + (wins(st, H_, .06, 2, seed=i, tint=tc(st, '#7a5a40', PLUM), lit=(0,) if i == 0 else (), glow=glows(st)) + sills(st, H_, 'limewash', wh) if i != 2 else bars(H_, .07, .04, .006, 'teak')), a, b))
    q += [hip(st, 2.1, 2.0, 2.65, 3.75, tint=st.pick((1, .8, .7), (1, 1, 1), (1, 1, 1)), rl=.12, bow=st.pick(.12, .12, .5), seed=3), block(st, rectp(-1.7, -1.6, 1.7, 1.6), 0, .16, 'concrete')]; o.append(join(q).mv(gx, gy, .0)); bx = gx - 1.75; o.append(boxes([[bx, -.6, .55]], [[.34, .26, 1.1]], .02 * st.bev, 'metal', tc(st, '#e0b23a', GOLD))); L = 3.9; k = 8; an = st.pick(0, 11, 38); arm = boxes([[-(i + .5) * L / k, 0, 0] for i in range(k)], [[L / k, .05, .09]], .004, 'metal', np.array([hexc('#c8372d') if i % 2 else hexc('#f2efe6') for i in range(k)])).rot('y', an); o.append(arm.mv(bx, -.78, .95))
    for x in np.arange(gx + 2.4, gx + 2.5, 1): pass
    o.append(boxes([[bx - 2.6, -.0, .02]], [[6.0, 7.0, .04]], .006, 'asphalt')); return join(o).mv(-3.4, .4, 0)
def plk(st, w, h, tint=None, seed=0, m='teak'):
    """painted board door leaf, x 0..w, back at y=0: boards, two rails, studs"""
    n = max(2, round(w / .17 / st.pick(1, 1, 1.6))); c = w / n; return boxes(np.c_[(np.arange(n) + .5) * c, np.full(n, -.02), np.full(n, h / 2)], [[c - .006, .04, h]], .006 * st.bev, m, _t(tint, n) * st.tints(n, .14, .02), grain=2) + boxes([[w / 2, -.05, h * f] for f in (.12, .5, .88)], [[w - .02, .03, .13]], .006 * st.bev, m, _t(tint, 1) * .85) + boxes([[w * .85, -.075, h * .32]], [[.05, .05, .16]], .008, 'steel')
def tier(st, W, L, H, E, steps, m='rooftile', tint=(1, 1, 1), wood='teakdark', bow=.4, split=.56, fin='kalae', drop=.95, wt=None, seed=0, soffit=True, rc=None):
    """telescoped Lanna roof along y: the middle is the highest, each step outwards sits lower. steps = half lengths from the middle out"""
    o = [gab(st, W * .90, -steps[0], steps[0], H, E + drop * (len(steps) - 1), m, tint, bow, wood, wt, fin, seed=seed, split=split, soffit=False, rc=rc)]
    for i in range(1, len(steps)):
        for s in (-1, 1): k = len(steps) - 1 - i; q = gab(st, W * (.90 + .10 * i / (len(steps) - 1)), -steps[i], -steps[i - 1] + .9, H - drop * i, E + drop * k, m, tint, bow, wood, wt, fin, seed=seed + i * 2 + (s > 0), split=split, soffit=k == 0 and soffit, face=False, rc=rc); o.append(q if s < 0 else q.rot('z', 180))
    return join(o)
def coffers(st, W, H, E, bow, split, y0, cell=.85, seed=0, m='gilt'):
    """pa kon: the framed squares of a Lanna gable with a rosette in each; W, H, E, bow, split, y0 as given to `gab`"""
    if st.lod > 1: return Part()
    b = bow * st.pick(.42, .42, .75); g = RNG(seed + 77); cv = np.concatenate([K.curve((0, H), (W * split, E + (H - E) * (1 - split) ** 1.1), b, 9), K.curve((W * split - .3, E + (H - E) * (1 - split) ** 1.1 - split * .6), (W, E), b * .8, 7)]); X = lambda z: np.interp(-z, -cv[:, 1], cv[:, 0]) - .34; y = y0 - .05 + .38 - .06; B, R = [], []; z = E + .22; bt = .055
    while X(z + cell) > cell * .45:
        w = X(z + cell); n = max(1, int(2 * w / cell)); c = min(2 * w / n, cell * 1.25); L = n * c; B += [((0, y, z), (L + bt, .06, bt)), ((0, y, z + cell - bt * .5), (L + bt, .06, bt))] + [((-L / 2 + i * c, y, z + cell / 2), (bt, .05, cell)) for i in range(n + 1)]; R += [(-L / 2 + (i + .5) * c, z + cell / 2) for i in range(n)]; z += cell + .05
    B = [b_ for b_ in B if g.random() > st.pick(0, .06, 0)]; R = [q for q in R if g.random() > st.pick(0, .22, 0)]; ro = lathe([(cell * .23, 0), (cell * .23, .012), (cell * .17, .030), (cell * .13, .016), (cell * .08, .046), (.001, .065)], 8, m, cap=False).rot('z', 22.5).rot('x', 90); t = st.pick((1, 1, 1), (.62, .56, .48), (1, 1, 1)); return (boxes([a for a, _ in B], [d for _, d in B], .006, m, None) + arr(ro, None, np.c_[[q[0] for q in R], np.full(len(R), y + .025), [q[1] for q in R]])).tint(t)
@asset('CMU_SalaTham', 'Chiang Mai University', 'ศาลาธรรม มหาวิทยาลัยเชียงใหม่')
def salatham(st):
    """assembly hall: white walls on a broad terrace, long tiered roof with its side to the front, open porch over the stairs"""
    g = RNG(6); S = st.k == 'S'; Hh = st.k == 'H'; wh = tc(st, '#f0ece2', CREAM); rd = tc(st, '#8c2f26', PLUM, '#4a2a24'); o = []; tl = st.pick((1.10, .86, .66), (1, 1, 1), (1, 1, 1)); lx, ly, z = 19., 7.6, 1.8; hb = 6.2; wood = st.pick('teakdark', 'teakdark', 'gilt'); wt = st.pick((1.55, .66, .50), (1, .86, .80), (1, 1, 1))
    P = rectp(-lx - 4.2, -ly - 5.0, lx + 4.2, ly + 4.2); P = rnd(P, 2.5, 5) if S else P; o.append(ring(st, P, [(.14, 0), (.14, .28), (0, .36), (0, z - .30), (.12, z - .22), (.12, z), (-.4, z)], 'limewash', .04, .02, tint=wh, dirt=1.4)); o.append(slab(off(P, -.38), z, 'cityterrazzo', tc(st, '#d9b7a0', PEACH)))
    # walls with pilasters, tall double shutters, vents above
    n = st.pick(9, 9, 7); bw = 2 * lx / n
    for s in (0, 1):
        dr = [n // 2] + ([1, n - 2] if s else [0, n - 1]); hs = [(i * bw + bw / 2 - .85, 0 if i in dr else .9, i * bw + bw / 2 + .85, 3.5) for i in range(n)]; hv = [(i * bw + bw / 2 - .85, 4.1, i * bw + bw / 2 + .85, 4.85) for i in range(n)]; f = wall(st, 2 * lx, hb, hs + hv, 'limewash', .24, wh, seed=s, dirt=1.2)
        if S: f = f + arch(st, hs, .7, .24, 'limewash', wh, True, .18, .06, 'paint', hexc(GOLD))
        f = f + wins(st, [h for i, h in enumerate(hs) if i not in dr], .18, 2, (.7,), fw=.05, tint=rd, seed=3 + s, m='teakdark' if not S else 'metal', kind='office') + shutters(st, [h for i, h in enumerate(hs) if i not in dr], -.0, rd, 'paint', seed=s, op=.8, slats=True) + sills(st, [h for i, h in enumerate(hs) if i not in dr], 'limewash', wh)
        for i in dr: a, b, c, e = hs[i]; f = f + join([plk(st, .84, 3.45, rd, i + j).rot('z', st.pick(0, (0, 50)[j == 0 and i == n // 2], 0) * (1 if j == 0 else -1)).mv(a + .01 if j == 0 else a + .86, .10, .02) for j in (0, 1)]) + bars([(a - .12, 0, a, e + .14), (c, 0, c + .12, e + .14), (a, e, c, e + .14)], -.04, .10, .015 * st.bev, 'teakdark' if not S else 'gilt')
        f = f + bars([(a + k * .17, b, a + k * .17 + .07, e) for a, b, c, e in hv for k in range(10)], .05, .07, 0, 'teakdark' if not S else 'metal', rd * 1.2 if not S else hexc(TEAL)) + rooms(hv, .16, .3) + boxes([[i * bw, -.12, hb / 2] for i in range(n + 1)], [[.62, .34, hb]], .03 * st.bev, 'limewash', wh, grain=0) + boxes([[i * bw, -.16, z_] for i in range(n + 1) for z_ in (.2, hb - .55)], [[.78, .46, .36]], .04 * st.bev, 'limewash', wh * .97, grain=0) + ledge(st, [(0, hb - .35), (.16, hb - .3), (.22, hb - .1), (.22, hb), (0, hb)], 0, 2 * lx, 'limewash', wh); o.append(edge(f, *(((-lx, -ly), (lx, -ly)) if s == 0 else ((lx, ly), (-lx, ly))), z))
    for s in (-1, 1): L = 2 * ly; hs = [(L / 2 - 1.0, 0, L / 2 + 1.0, 3.6), (1.6, .9, 3.2, 3.5), (L - 3.2, .9, L - 1.6, 3.5)]; f = wall(st, L, hb, hs, 'limewash', .24, wh, seed=7 + s) + wins(st, hs[1:], .18, 2, (.7,), tint=rd, seed=8 + s) + shutters(st, hs[1:], -.0, rd, 'paint', seed=9) + join([plk(st, .99, 3.55, rd, j).mv(L / 2 - 1 + j * 1.0, .10, .02) for j in (0, 1)]) + boxes([[x, -.12, hb / 2] for x in (0, L * .33, L * .67, L)], [[.62, .34, hb]], .03 * st.bev, 'limewash', wh, grain=0); o.append(edge(f, *(((lx, -ly), (lx, ly)) if s > 0 else ((-lx, ly), (-lx, -ly))), z))
    o += [wall_lamp(st, not Hh or x > 0).sc(1.5).mv(x, -ly - .02, z + 2.75) for x in (-1.75, 1.75)]
    # main roof (ridge along x) and the cross gable of the porch
    for x1, zt in ((15.0, .80), (9.0, 1.72)):                               # clerestory: closes the step between the roofs, with timber louvres
        for s in (-1, 1): m = int(x1 // 1.5); q = boxes([[0, 0, zt / 2 - .1]], [[2 * x1, .22, zt + .2]], .01, 'limewash', wh * .96, grain=0) + boxes([[x, s * .13, zt / 2 + .30 * (zt > 2) + .06] for x in np.linspace(-x1 + .6, x1 - .6, 2 * m)], [[.09, .06, zt * .62]], 0, 'teakdark', None); o.append(q.mv(0, s * ly, z + hb))
    fin = st.pick(1.7, 1.7, 2.3); rc = st.pick('limewash', 'concrete', 'gilt'); R_ = []; R_.append(tier(st, ly + 2.4, lx, 9.6, .0, (9.2, 15.2, lx + 2.2), 'rooftile', tl, wood, .46, .56, fin, 1.0, wt, seed=4, rc=rc).rot('z', 90).mv(0, 0, z + hb - .55)); pw, py = 5.6, -ly - 6.4
    [R_.append(coffers(st, ly + 2.4, 7.6, 0, .46, .56, -lx - 2.2, .95, 3 + i).rot('z', 90 + 180 * i).mv(0, 0, z + hb - .55)) for i in (0, 1)]; R_.append(coffers(st, pw + 1.1, 7.2, .25, .46, .56, py - .9, .85, 5).mv(0, 0, z + hb - .55)); R_.append(coffers(st, pw * .72, 5.6, .1, .46, .56, py - 2.5, .70, 6).mv(0, 0, z + hb - 1.0)); R_.append(gab(st, pw + 1.1, py - .9, -ly + 3, 7.2, .25, 'rooftile', tl, .46, wood, wt, fin, seed=14, split=.56, face=False, rc=rc).mv(0, 0, z + hb - .55)); R_.append(gab(st, pw * .72, py - 2.5, py + 2.0, 5.6, .1, 'rooftile', tl, .46, wood, wt, fin * .85, seed=15, split=.56, face=False, rc=rc).mv(0, 0, z + hb - 1.0)); o.append(sag(st, join(R_), 6.1, .26, z + hb, z + hb + 8, -21.35, 5))
    ch = hb - .75
    for y in (py, py + 3.2):
        for x in (-pw + .4, -pw * .42, pw * .42, pw - .4): o.append(colon(st, ch, st.pick(.27, .27, .40), 'limewash' if not S else 'paint', wh if not S else hexc(CORAL)).mv(x, y, z)); o.append(lathe([(st.pick(.27, .27, .4) * 1.02, 0), (st.pick(.27, .27, .4) * 1.02, 1.1)], 20, 'lacquer' if not S else 'gilt', cap=False).mv(x, y, z + .33)) if st.lod < 2 else None
        o.append(beams([(-pw, y, z + ch + .16)], [(pw, y, z + ch + .16)], .30, .36, .03 * st.bev, wood)); o += [K.pelmet(st, w_, .75, 'kanok', 'gilt').mv(x, y - .05, z + ch) for x, w_ in ((0, pw * .84 - .5), (-pw * .7, pw * .5), (pw * .7, pw * .5))] if st.lod < 2 and y == py else []
    for s in (-1, 1): o.append(beams([(s * (pw - .4), py, z + ch + .16)], [(s * (pw - .4), -ly, z + ch + .16)], .30, .36, .03 * st.bev, wood))
    Q = rectp(-pw - .4, py - .9, pw + .4, -ly - 4.9); o.append(ring(st, Q, [(.14, 0), (.14, .28), (0, .36), (0, z - .30), (.12, z - .22), (.12, z), (-.4, z)], 'limewash', .04, .02, tint=wh, dirt=1.2)); o.append(slab(off(Q, -.3), z + .002, 'cityterrazzo', tc(st, '#d9b7a0', PEACH)))
    o.append(stairs(st, 2 * pw + .4, z, 3.9, 'limewash', 11, wh).mv(0, py - 4.8, 0)); 
    for s in (-1, 1): o.append(prism([(0, 0), (4.0, 0), (4.0, z + .30), (3.5, z + .30), (.5, .62), (0, .62)], .55, .03 * st.bev, 'limewash').tint(wh).rot('z', 90).mv(s * (pw + .55), py - 4.9, 0)); o.append(boxes([[s * (pw + .55), py - 5.35, .6]], [[.95, .95, 1.2]], .05 * st.bev, 'limewash', wh, grain=0)); o.append(lathe([(.18, 1.2), (.36, 1.28), (.44, 1.5), (.36, 1.75), (.16, 1.95), (.05, 2.15), (.01, 2.3)], 20, 'gilt', cap=False).mv(s * (pw + .55), py - 5.35, 0))
    # red railing with gold balls along the terrace
    rl = tc(st, '#a3372b', CORAL, '#5a322a'); q = [(-pw - .5, -ly - 4.85), (-lx - 4.05, -ly - 4.85), (-lx - 4.05, ly + 4.05), (lx + 4.05, ly + 4.05), (lx + 4.05, -ly - 4.85), (pw + .5, -ly - 4.85)]
    for a, b in zip(q[:-1], q[1:]):
        L = math.dist(a, b); k = max(1, round(L / 2.3)); t = np.linspace(0, 1, k + 1)[:, None]; X = ar(*a) + (ar(*b) - ar(*a)) * t; o.append(boxes(np.c_[X, np.full(k + 1, z + .52)], [[.17 * st.pick(1, 1, 1.5), .17 * st.pick(1, 1, 1.5), 1.04]], .015 * st.bev, 'paint', rl)); o.append(arr(lathe([(.03, 0), (.09, .04), (.10, .11), (.05, .18), (.01, .21)], 10, 'gilt', cap=False), None, np.c_[X, np.full(k + 1, z + 1.04)])); zz = (.35, .62, .90) if not st.lod else (.9,); o.append(beams([(*a, z + h_) for h_ in zz], [(*b, z + h_) for h_ in zz], .07, .10, .008, 'paint', rl))
    for x in (-14, -9.5, 9.5, 14): o.append(planter(st, 2.8, 1.0, .6, int(x) + 40, False, kind=(0, 2) if not Hh else (1, 3)).mv(x, -ly - 6.1, 0))
    if Hh: o += [vines(st, 12, 5.5, 8, 5).mv(-lx, -ly - .3, z), vines(st, 9, 3.5, 5, 6).mv(8, -ly - .3, z), weeds(st, np.c_[g.random(110) * 46 - 23, -g.random(110) ** 3 * 2 - ly - 5.3, np.zeros(110)], 3, .6), vines(st, 40, 1.7, 26, 8, True).mv(-20, -ly - 5.25, .1)]
    return join(o).mv(0, 1.5, 0)
@asset('CMU_ClockTower', 'Chiang Mai University', 'หอนาฬิกา มหาวิทยาลัยเชียงใหม่')
def cmu_clock(st):
    """four tapering white fins that carry a cube with four clocks and a crown of small horns"""
    S = st.k == 'S'; Hh = st.k == 'H'; wh = tc(st, '#efece4', CREAM); o = []; H = st.pick(12.2, 12.2, 10.); k = st.pick(1, 1, 1.35); gd = 'gilt'
    for i in range(4):                                                         # fin: wide foot, waist, spreads again under the clock; a groove runs up its outer edge
        z = np.linspace(0, H, 15); t = z / H; r = (1.75 - 1.15 * np.sin(np.minimum(t * 1.25, 1) * np.pi / 2) ** .8 + .55 * sstep(.72, 1, t)) * k ** .5; w = .42 * k; P = np.r_[np.c_[r, z], np.c_[np.full(15, .16), z][::-1]]; q = prism(P, w, .035 * st.bev, 'limewash').rot('z', 0).mv(0, 0, .55); o.append(q.rot('z', 45 + i * 90)); g_ = [np.c_[r[a:a + 2] - .0, np.zeros(2), z[a:a + 2]] for a in range(14)]; o.append(sweep(np.c_[r + .012, 0 * r, z][1:-1], rect(.05, .12 * k, .004), 'metal', up=(0, 1, 0)).tint(tc(st, '#b98a3a', TEAL)).mv(0, 0, .55).rot('z', 45 + i * 90))
    for z in (H * .35, H * .62): o.append(ring(st, cham(rectp(-.62, -.62, .62, .62), .2), [(-.2, z), (.12, z), (.12, z + .28), (-.2, z + .28)], 'limewash', tint=wh * .95).mv(0, 0, .3))
    zc = H + .55; c = 1.25 * k; C = cham(rectp(-c, -c, c, c), .34 * k); C = rnd(rectp(-c, -c, c, c), .7, 5) if S else C; o.append(ring(st, C, [(-.75, zc - .25), (.0, zc + .1), (.0, zc + 2 * c - .2), (.12, zc + 2 * c - .12), (.12, zc + 2 * c + .12), (-.5, zc + 2 * c + .3)], 'limewash', .05, .03, tint=wh, dirt=1.2)); o.append(slab(off(C, -.74), zc - .25, 'limewash', wh, False)); o.append(slab(off(C, -.49), zc + 2 * c + .3, 'concrete')); m = section('circle', c, n=24)
    for i in range(4): o.append(clock(st, .86 * k, rim=tc(st, '#7a5a96', PLUM), face='glowcold' if Hh and i == 0 else 'paint').mv(0, -c - .0, zc + c).rot('z', i * 90)); o.append(boxes([[0, -c - .03, zc + c]], [[1.98 * k, .08, 1.98 * k]], .03 * st.bev, 'paint', tc(st, '#6d4c93', CORAL, '#4a4152')).rot('z', i * 90))
    zt = zc + 2 * c + .3
    for i in range(8): a = i * 45 + 22.5; h = (1.15, .85)[i % 2] * k; o.append(K.horn(np.array([(.75 * k, 0, 0), (1.05 * k, 0, h * .25), (1.02 * k, 0, h * .65), (1.28 * k, 0, h)]), ar(.12, .10, .07, .015) * k, gd, .5, 9, up=(0, 1, 0)).rot('z', a).mv(0, 0, zt - .04))
    o.append(lathe([(.62 * k, zt - .05), (.62 * k, zt + .12), (.40 * k, zt + .22), (.30 * k, zt + .7), (.42 * k, zt + .85), (.22 * k, zt + 1.05), (.10 * k, zt + 1.6), (.03, zt + 2.6), (.005, zt + 2.7)], st.n(20), gd, r=.02, cap=False))
    # stepped base, pool rim with planting
    for i, (r, z0, z1) in enumerate(((4.2, 0, .22), (3.4, .22, .40), (2.55, .40, .58))): Q = section('circle', r, n=st.n(48, 12)) if S or i == 0 else cham(rectp(-r, -r, r, r), r * .5857 / 1.); o.append(ring(st, Q, [(0, z0), (.05, z1 - .07), (.05, z1), (-.9, z1)], 'concrete' if i else 'paver', .02, .015, tint=tc(st, '#d6d0c2', (PEACH, GOLD, CREAM)[i]))); o.append(slab(off(Q, -.7), z1 - .004, 'paver'))
    for i in range(12): a = math.radians(i * 30 + 15); o.append(bush(st, 1.5, .75, .5 if not Hh else .8, i, (0, 2, 2) if not Hh else (0, 1, 3), .32, .9 if not Hh or i % 3 else .3).rot('z', i * 30 + 105).mv(math.cos(a) * 3.55, math.sin(a) * 3.55, .20)) if i % 3 != 1 else None
    if Hh: o += [vines(st, 1.4, 9, 5, 3 + i, size=.55).mv(-.7, -1.0, .5).rot('z', 45 + 90 * i) for i in (0, 2)]
    return join(o)
def stairdoor(st, x, y, w=1.7, h=2.1):
    """steel double door with wired glass at the back of a porch, front at y"""
    q = [(x - w / 2 + i * w / 2 + .12, .95, x - w / 2 + (i + 1) * w / 2 - .12, 1.85) for i in (0, 1)]; t = tc(st, '#5f7d74', PLUM, '#3a4842'); g = tc(st, '#c9c6bc', CREAM)
    return boxes([[x - w / 4 * i, y - .03, h / 2] for i in (1, -1)], [[w / 2 - .01, .05, h]], .006, 'metal', t) + quads(rq(q, y - .057), 'cityroom', cuv([T.cell(6), T.cell(7)])) + bars([(x - w / 2 - .07, 0, x - w / 2, h + .07), (x + w / 2, 0, x + w / 2 + .07, h + .07), (x - w / 2, h, x + w / 2, h + .07)], y - .07, .09, .006, 'metal', g) + boxes([[x + s * .07, y - .09, 1.02] for s in (-1, 1)], [[.03, .05, .26]], .006, 'steel') + boxes([[x + w / 2 + .45, y - .02, 1.45]], [[.55, .03, .75]], .004, 'teak') + boxes([[x + w / 2 + .33 + i * .24, y - .038, 1.45 + .12 * (i - .5)] for i in (0, 1)], [[.19, .004, .27]], 0, 'paper', (.95, .93, .86))
@asset('CMU_Faculty', 'Chiang Mai University', 'อาคารเรียนรวม มหาวิทยาลัยเชียงใหม่')
def faculty(st):
    """24 m of a four-storey lecture block of the 1960s: open ground floor, sun fins, pierced stair tower. The ends join to the next piece"""
    g = RNG(14); S = st.k == 'S'; Hh = st.k == 'H'; o = []; W, D = 24., 12.; nb = 6; bw = W / nb; f0, fh = 3.6, 3.5; H = f0 + 3 * fh; wh = tc(st, '#e4e0d4', CREAM); c2 = tc(st, '#c8b48e', CORAL); gr = tc(st, '#7f8a86', TEAL); R = rectp(-W / 2, -D / 2, W / 2, D / 2)
    o.append(boxes([[0, 0, .10]], [[W, D + 1.2, .20]], .01, 'concrete')); o.append(slab(rectp(-W / 2, -D / 2, W / 2, D / 2), .204, 'cityterrazzo'))
    # ground floor: round columns in front, rooms set back behind a walkway
    for i in range(nb): o.append(lathe([(.30, .2), (.30, .5), (.24, .55), (.24, f0 - .25), (.36, f0)], st.n(18, 8), 'limewash', cap=False).tint(wh).mv(-W / 2 + (i + .5) * bw, -D / 2 + .45, 0))
    hs = [(i * bw + .5, .9 if i % 3 else 0, i * bw + bw - .5, 2.9) for i in range(nb)]; hs = [(a, b, a + 1.9, 2.4) if b == 0 else (a, b, c, e) for a, b, c, e in hs]; o.append(at(wall(st, W, f0 - .2, hs, 'paint', .15, c2, seed=1) + wins(st, [h for h in hs if h[1] > 0], .08, 4, (.7,), tint=gr, seed=2, kind='office') + sills(st, [h for h in hs if h[1] > 0], 'concrete') + join([bars([(a + .01 + j * .95, 0, a + .94 + j * .95, e)], .08, .05, .008, 'teak', tc(st, '#9a7450', PLUM)) for a, b, c, e in hs if b == 0 for j in (0, 1)]), -W / 2, -D / 2 + 3.0, .2)); o.append(quads([[(-W / 2, -D / 2 + .1, f0 - .02), (-W / 2, -D / 2 + 3, f0 - .02), (W / 2, -D / 2 + 3, f0 - .02), (W / 2, -D / 2 + .1, f0 - .02)]], 'paint', None, wh * .9))
    o += [fluor(st, 1.2, i % 3 != 1).mv(-W / 2 + (i + .5) * bw, -D / 2 + 1.7, f0 - .03) for i in range(nb)]; o.append(notice(st, 2.4, 1.1).mv(-W / 2 + bw * 3 - .2, -D / 2 + 2.98, 1.25) if False else notice(st, .85, 1.1).mv(-W / 2 + bw * 4, -D / 2 + 2.99, 1.1)); o.append(bench(st, 3).mv(-W / 2 + bw * 1.5, -D / 2 + 2.5, .2)); o.append(bench(st, 4).mv(-W / 2 + bw * 4.6, -D / 2 + 2.5, .2))
    # upper floors: slabs, parapet panels, glazing set back, fins across the lot
    for s in (0, 1):
        q = []; q.append(ledge(st, [(-.3, f0 - .02), (.62, f0 - .02), (.62, f0 + .30), (-.0, f0 + .30)], 0, W, 'limewash', wh, .02, dirt=1, ends=False)) if s == 0 else None
        for f in range(3):
            z = f0 + f * fh; w1 = [(i * bw + .18, z + 1.05, (i + 1) * bw - .18, z + 2.85) for i in range(nb)]; q.append(wall(st, W, fh, w1, 'paint', .16, wh, z0=z, seed=f + s * 5)); q.append(wins(st, w1, .09, 4, (.68,), tint=gr, seed=20 + f + s * 7, lit=[int(g.integers(6))] if f == 1 and (st.k == 'N' or s == 0) or S else (), glow=glows(st), kind='office')); q.append(boxes([[(i + .5) * bw, -.03, z + .62] for i in range(nb)], [[bw - .42, .07, .62]], .02 * st.bev, 'paint', _t(c2, nb) * st.tints(nb, .05, .01), grain=0)); q.append(ledge(st, [(0, z + 2.90), (.58, z + 2.90), (.58, z + 3.02), (0, z + 3.05)], 0, W, 'limewash', wh, .012, dirt=1, ends=False))
        fx = np.arange(nb * 2 + 1) * bw / 2 if not S else np.arange(nb + 1) * bw; fx = np.clip(fx, .07, W - .07) if not S else np.clip(fx, .16, W - .16); q.append(boxes(np.c_[fx, np.full(len(fx), -.38), np.full(len(fx), (f0 + H) / 2 + .15)], [[.14 if not S else .32, .72, H - f0 + .3]], .015 * st.bev, 'limewash', wh, grain=0)); q += [ac(st, i).mv((i * 2 + 1.25) * bw % W, -.05, f0 + fh * (i % 3) + .12) for i in range(3)] if s == 0 else [ac(st, i + 9).mv((i + .3) * bw, -.0, f0 + fh * (i % 3) + .12) for i in range(nb)]
        o.append(edge(join(q), *((R[0], R[1]) if s == 0 else (R[2], R[3]))))
    bk = [(i * bw + .5, 1.0, i * bw + bw - .5, 2.8) for i in range(nb)]; o.append(edge(wall(st, W, f0, bk, 'paint', .15, c2, seed=9) + wins(st, bk, .08, 4, (.7,), tint=gr, seed=30) + pipe(st, .5, 0, H) + pipe(st, W - .6, 0, H), R[2], R[3]))
    for s in (1, 3): a, b = R[s], R[(s + 1) % 4]; o.append(edge(wall(st, D, H, (), 'paint', tint=wh * .92, seed=40 + s, z0=0) if False else wall(st, D - 3, f0, (), 'paint', tint=c2, seed=s) if s == 1 and False else wall(st, D, H - f0, (), 'paint', tint=wh * .93, z0=f0, seed=40 + s), a, b)); q = (R[s] + ar(0, 3.)) if s == 1 else R[s]; e = R[(s + 1) % 4] if s == 1 else R[(s + 1) % 4] + ar(0, 3.); o.append(edge(wall(st, D - 3, f0, (), 'paint', tint=c2, seed=s), q, e))
    # stair tower with a screen of pierced blocks
    tx = W / 2 - bw * 1.5; tw = bw - .1; T0 = ar((tx - tw / 2, -D / 2 - 2.2), (tx + tw / 2, -D / 2 - 2.2), (tx + tw / 2, -D / 2 + .2), (tx - tw / 2, -D / 2 + .2)); scr = (.45, 3.2, tw - .45, H - .6); o.append(edge(wall(st, tw, H + 1.6, [(.9, 0, tw - .9, 2.5), scr], 'brickwall' if not S else 'paint', .30, tc(st, '#c9b2a4', CORAL), seed=50) + breeze(st, scr[2] - scr[0], scr[3] - scr[1], .34, .14, 'concrete', tc(st, '#e8e4da', CREAM), 0).mv(scr[0], .12, scr[1]) + rooms([(.9, 0, tw - .9, 2.5)], .28, 1.6, (.42, .40, .36)) + stairdoor(st, tw / 2, 1.84) + fluor(st, 1.2, st.pick(True, 2, True)).mv(tw / 2, 1.0, 2.47) + ledge(st, [(0, 2.62), (1.1, 2.70), (1.1, 2.88), (0, 2.95)], .6, tw - .6, 'limewash', wh), T0[0], T0[1])); o += [edge(wall(st, 2.4, H + 1.6, (), 'brickwall' if not S else 'paint', tint=tc(st, '#c9b2a4', CORAL), seed=51 + i), T0[i], T0[i + 1]) for i in (1, 2)][:1] + [edge(wall(st, 2.4, H + 1.6, (), 'brickwall' if not S else 'paint', tint=tc(st, '#c9b2a4', CORAL), seed=53), T0[3], T0[0])]; o.append(edge(wall(st, tw, 1.2, (), 'paint', tint=wh, z0=H + .4), T0[2], T0[3])); o.append(slab(T0, H + 1.6, 'concrete')); o.append(ring(st, T0, [(0, H + 1.5), (.10, H + 1.55), (.10, H + 1.75), (-.3, H + 1.75)], 'concrete')); o.append(boxes([[tx, -D / 2 - 2.6, .1]], [[tw - 1, .9, .2]], .02, 'concrete'))
    # flat roof with deep eaves, vents, tank
    E = ar((-W / 2, -D / 2 - 1.0), (W / 2, -D / 2 - 1.0), (W / 2, D / 2 + 1.0), (-W / 2, D / 2 + 1.0)); o.append(boxes([[0, 0, H + .16]], [[W, D + 2.0, .32]], .03 * st.bev, 'limewash', wh, grain=0)); o.append(ledge(st, [(0, H + .3), (.05, H + .3), (.05, H + .72), (-.12, H + .72), (-.12, H + .3)], -W / 2, W / 2, 'limewash', tc(st, '#b9684a', TEAL), .01, dirt=1, ends=False).mv(0, -D / 2 - .95, 0)); o.append(ledge(st, [(0, H + .3), (.05, H + .3), (.05, H + .72), (-.12, H + .72), (-.12, H + .3)], -W / 2, W / 2, 'limewash', wh, .01, dirt=1, ends=False).rot('z', 180).mv(0, D / 2 + .95, 0)); o += [tank(st, .7, 1.8).mv(-7 + i * 1.7, 2, H + .32) for i in range(2)] + [lathe([(.16, H + .3), (.16, H + .8), (.30, H + .85), (.24, H + 1.0), (.02, H + 1.08)], 12, 'metal', cap=False).mv(x, 3, 0) for x in (-2, 2)]; o.append(antenna(st, 3).mv(-9.5, 3.5, H + .3))
    for i in range(nb):
        if i in (4,): continue
        o.append(planter(st, bw - .9, .8, .55, 60 + i, False, kind=(0, 0, 2) if not Hh else (0, 1, 3)).mv(-W / 2 + (i + .5) * bw, -D / 2 - 1.1, 0))
    if Hh: o += [vines(st, tw, H, 7, 3, size=.75).mv(tx - tw / 2, -D / 2 - 2.25, 0), vines(st, W * .6, H * .8, 7, 4, size=.75).mv(-W / 2, -D / 2 - .75, 0), vines(st, W, 2.5, 12, 5, True).mv(-W / 2, -D / 2 - 1.0, H - 2.1)]
    return join(o).mv(0, .5, 0)
def deck(st, x0, y0, x1, y1, z, bw=.14, along='x', m='teak', seed=0, t=.035, tint=None, gap=.008):
    """boarded floor"""
    bw = bw * st.pick(1, 1, 1.8) * (1, 2.5, 8)[st.lod]; g = RNG(seed); a, b, c, d = (y0, y1, x0, x1) if along == 'x' else (x0, x1, y0, y1); n = max(1, round((b - a) / bw)); w = (b - a) / n; k = g.random(n) > st.pick(0, .08, 0); p = a + (np.arange(n) + .5) * w; C = np.c_[np.full(n, (c + d) / 2), p, np.full(n, z - t / 2)]; S = np.c_[np.full(n, d - c), np.full(n, w - gap), np.full(n, t)]
    if along != 'x': C, S = C[:, [1, 0, 2]], S[:, [1, 0, 2]]
    return boxes(C[k], S[k], .004 * st.bev, m, (st.tints(n, .22, .04) * _t(tint, 1))[k], rots('z', g.normal(size=n) * st.pick(0, .25, 0))[k])
@asset('AngKaew_Pavilion', 'Chiang Mai University', 'ศาลาริมน้ำ อ่างแก้ว')
def angkaew_pav(st):
    """timber sala on posts at the edge of the reservoir with a short gangway"""
    g = RNG(2); S = st.k == 'S'; Hh = st.k == 'H'; o = []; z = 1.5; a = 2.9; E = 2.75; wood = 'teakdark'; k = st.pick(1, 1, 1.5); X = (-a + .35, 0, a - .35)
    for x in X:
        for y in X:
            o.append(lathe([(.17 * k, 0), (.15 * k, z - .2)], st.n(12), 'concrete', cap=False).mv(x, y, 0))
            if abs(x) + abs(y) > 1: hp = E - st.pick(.14, .14, 0); o.append(boxes([[x, y, z + hp / 2]], [[.17 * k, .17 * k, hp]], .02 * st.bev, wood)); o.append(boxes([[x, y, z + .12]], [[.30 * k, .30 * k, .24]], .03 * st.bev, 'limewash')) if S else None
    o.append(beams([(-a, y, z - .16) for y in X], [(a, y, z - .16) for y in X], .14, .22, .01, wood)); o.append(beams([(x, -a, z - .10) for x in np.linspace(-a + .1, a - .1, 7)], [(x, a, z - .10) for x in np.linspace(-a + .1, a - .1, 7)], .07, .12, 0, wood)); o.append(deck(st, -a, -a, a, a, z, seed=1)); zp = z + E - st.pick(.21, .21, 0); o.append(beams([(-a, s * X[2], zp) for s in (-1, 1)], [(a, s * X[2], zp) for s in (-1, 1)], .13 * k, .20, .01, wood)); o.append(beams([(s * X[2], -a, zp) for s in (-1, 1)], [(s * X[2], a, zp) for s in (-1, 1)], .13 * k, .20, .01, wood))
    tl = st.pick((1, .92, .85), (1, 1, 1), (1, 1, 1)); o.append(hip(st, 4.0, 4.0, z + E - .12, z + E + 1.75, tint=tl, bow=st.pick(.30, .30, .6), rl=1.2, seed=2, eave=.14)); o.append(boxes([[0, 0, z + E + 1.6]], [[2.5, 2.3, .8]], .02, wood)); o.append(bars([(x, z + E + 1.25, x + .06, z + E + 1.95) for x in np.linspace(-1.2, 1.14, 11)], -1.19, .05, .004, 'teak')); o.append(gab(st, 1.75, -1.75, 1.75, 1.75, .12, tint=tl, bow=.4, seed=5).mv(0, 0, z + E + 1.75))
    for x in X[::2]:
        for y in X[::2]: o.append(beams([(x, y - np.sign(y) * 0, z + E - .75)] * 2, [(x - np.sign(x) * .65, y, z + E - .10), (x, y - np.sign(y) * .65, z + E - .10)], .06 * k, .09 * k, .006, wood))
    r = a - .35
    for A, B in (((-r, -r), (r, -r)), ((-r, -r), (-r, r)), ((r, -r), (r, r)), ((r, r), (.8, r)), ((-r, r), (-.8, r))): o.append(rail(st, (*A, z), (*B, z), .92, 'mesh', wood, (1.2, 1.1, 1.0), post=1.27, top=(.09, .07)))
    for (cx, cy, L, r_) in ((0, -r + .38, 4.2, 0), (-r + .38, 0, 3.4, 90), (r - .38, 0, 3.4, 90)): o.append((boxes([[0, dy, .45] for dy in (-.13, .01, .15)], [[L, .125, .035]], .006 * st.bev, 'teak', st.tints(3, .2, .04)) + boxes([[dx, 0, .22] for dx in np.linspace(-L / 2 + .3, L / 2 - .3, 3)], [[.08, .36, .42]], .008, wood)).rot('z', r_).mv(cx, cy, z))
    o.append(deck(st, -.8, a, .8, 6.4, z, along='x' if True else 'y', seed=6)); o.append(beams([(s * .65, a - .2, z - .12) for s in (-1, 1)], [(s * .65, 6.4, z - .12) for s in (-1, 1)], .10, .18, .008, wood)); o += [lathe([(.11 * k, 0), (.10 * k, z - .18)], 10, 'concrete', cap=False).mv(s * .65, 5.6, 0) for s in (-1, 1)]; o += [rail(st, (s * .74, a + .05, z), (s * .74, 6.35, z), .92, 'mesh', wood, (1.2, 1.1, 1.), post=1.2, top=(.09, .07)) for s in (-1, 1)]; o.append(lathe([(.02, 0), (.11 * k, -.05), (.14 * k, -.22), (.10 * k, -.32), (.02, -.35)], 14, 'glow' if not Hh else 'glow', cap=False).flip().mv(0, 0, z + E - .25) if not Hh else lathe([(.02, 0), (.11, -.05), (.14, -.22), (.10, -.32), (.02, -.35)], 14, 'glow', cap=False).flip().mv(0, 0, z + E - .25)); o.append(rods([(0, 0, z + E - .28)], [(0, 0, z + E + .1)], .006, 4, 'rubber'))
    if Hh: o += [vines(st, 5.6, 3.6, 6, 3, size=.5).mv(-2.8, -a + .2, .4), vines(st, 7.6, 1.5, 12, 4, True, size=.5).mv(-3.8, -3.95, z + E - 1.45)]
    return join(o).mv(0, -1.5, 0)
def pitching(st, w, h, c, seed, tint):
    """stone pitching in the plane z = 0, x 0..w, y 0..h: six-sided stones that share jittered corners, so the joints close; chamfered, slightly domed"""
    g = RNG(seed); ny = max(1, round(h / (c * .82))); nx = max(1, round(w / c)); V, Fq, Ft, T_ = [], [], [], []; J = lambda i, j: RNG((seed * 7919 + i * 613 + j * 104729) % 2 ** 31).random(2) - .5
    def pt(i, j): x, y = i * w / nx / 2, j * h / ny; d = J(i, j) * ar(.34, .42) * c; x = x + d[0] + (.10 * c if (i + j) % 2 else -.10 * c) * 0; y = y + d[1] + (-.13 if (i + j) % 2 else .13) * c; return ar(np.clip(x, 0, w), 0 if j == 0 else h if j == ny else np.clip(y, 0, h))
    for j in range(ny):
        for k in range(-1, nx + 1):
            i = 2 * k + (j % 2); P = ar(*[pt(i, j), pt(i + 1, j), pt(i + 2, j), pt(i + 2, j + 1), pt(i + 1, j + 1), pt(i, j + 1)]); m = P.mean(0)
            if np.ptp(P[:, 0]) < .10: continue
            if st.k == 'H' and g.random() < .05: continue
            d = P - m; r = np.linalg.norm(d, axis=1, keepdims=True); hh = .05 + .10 * g.random(); s_ = g.normal(size=2) * .10; n0 = len(V) * 1
            R = [np.c_[m + d * (1 - .018 / r), np.full(6, -.06)], np.c_[m + d * (1 - .018 / r), np.full(6, hh * .55)], np.c_[m + d * (1 - .075 / r), hh + d @ s_], np.c_[m + d * .45, hh + .018 + d @ s_ * .45 + g.normal(size=6) * .008]]; b0 = sum(len(x) for x in V); V.append(np.concatenate(R + [[[*m, hh + .022]]])); 
            for a_ in range(3): Fq += [[b0 + a_ * 6 + e, b0 + a_ * 6 + (e + 1) % 6, b0 + (a_ + 1) * 6 + (e + 1) % 6, b0 + (a_ + 1) * 6 + e] for e in range(6)]
            Fq += [[b0 + 18 + e, b0 + 18 + (e + 1) % 6, b0 + 24, -1] for e in range(6)]; T_.append(np.repeat(np.asarray(tint)[len(T_) % len(tint)][None] * (.85 + .3 * g.random()), 25, 0))
    p = Part(np.concatenate(V), np.array(Fq), None, mid('stone'), np.concatenate(T_)); return boxuv(p)
@asset('AngKaew_Embankment', 'Chiang Mai University', 'คันหินริมอ่างแก้ว')
def angkaew_bank(st):
    """8 m of the reservoir bank: stone slope, kerb, path, railing, lamp and grass verge"""
    g = RNG(7); S = st.k == 'S'; Hh = st.k == 'H'; o = []; L, h, run = 8., 1.9, 3.4; c = st.pick(.50, .50, .80) * (1, 2, 5)[st.lod]; sl = math.hypot(h, run); a = math.atan2(h, run)
    q = pitching(st, L, sl, c, 7, st.tints(4000, .20, .04) * _t(tc(st, '#c4bdb0', PEACH), 1)); o.append(q.rot('x', math.degrees(a)).mv(-L / 2, -run, .02)); P = [(-L / 2, -run, -.0), (L / 2, -run, 0), (L / 2, 0, h), (-L / 2, 0, h)]; o.append(quads([P], 'concrete', None, (.62, .60, .56)).mv(0, 0, .02)); o.append(quads([[(s * L / 2, -run, 0), (s * L / 2, 0, 0), (s * L / 2, 0, h), (s * L / 2, -run, .02)][::s] for s in (-1, 1)], 'concrete', None, (.60, .58, .54))); D = 4.2
    o.append(boxes([[-L / 2 + (i + .5) * L / 8, -.02, h - .06] for i in range(8)], [[L / 8 - .012, .42, .36]], .02 * st.bev, 'concrete', st.tints(8, .08, .02) * tc(st, '#d9d4c8', CREAM))); o.append(quads([[(-L / 2, .19, h + .06), (L / 2, .19, h + .06), (L / 2, 2.8, h + .06), (-L / 2, 2.8, h + .06)]], 'paver', None, tc(st, '#e0c8b4', PEACH))); o.append(boxes([[-L / 2 + (i + .5) * L / 8, 2.86, h + .02] for i in range(8)], [[L / 8 - .01, .14, .22]], .015 * st.bev, 'concrete', st.tints(8, .08, .02))); o.append(quads([[(-L / 2, 2.9, h + .04), (L / 2, 2.9, h + .04), (L / 2, D, h + .10), (-L / 2, D, h + .10)]], 'grass')); o.append(quads([[(s * L / 2, 0, 0), (s * L / 2, D, 0), (s * L / 2, D, h + .06), (s * L / 2, 0, h + .06)][::s] for s in (-1, 1)] + [[(L / 2, D, 0), (-L / 2, D, 0), (-L / 2, D, h + .1), (L / 2, D, h + .1)]], 'concrete', None, (.60, .58, .54)))
    o.append(rail(st, (-L / 2 + .05, -.02, h + .12), (L / 2 - .05, -.02, h + .12), 1.0, 'pipe', 'metal', tc(st, '#d8d8d2', TEAL), post=1.98)); o.append(lean(st, lamp(st, 4.0, 1, st.pick(True, 2, True)), 2.2, 5).mv(1.8, 3.4, h + .05)); o.append(boxes([[-1.9, 3.25 + dy, h + .50] for dy in (-.17, 0, .17)] + [[-1.9, 3.52, h + .72 + dz] for dz in (0, .16)], [[1.7, .14, .035]] * 3 + [[1.7, .035, .13]] * 2, .008 * st.bev, 'teak', st.tints(5, .2, .04))); o.append(boxes([[-1.9 + s * .6, 3.28, h + .27] for s in (-1, 1)], [[.08, .46, .44]], .01 * st.bev, 'concrete')); o.append(boxes([[-1.9 + s * .6, 3.55, h + .60] for s in (-1, 1)], [[.06, .04, .70]], .006, 'metal', (.25, .27, .26)))
    m = int(st.pick(60, 110, 34)); u = g.random(m); o.append(weeds(st, np.c_[g.random(m) * (L - .4) - L / 2 + .2, 3.0 + g.random(m) * 1.1, np.full(m, h + .05)], 1, st.pick(.26, .55, .3))); m = 14; v = g.random(m) * .8 + .1; o.append(weeds(st, np.c_[g.random(m) * (L - .6) - L / 2 + .3, -run + v * run, v * h + .10], 2, .35)); return join(o).mv(0, -.4, 0)
# ------------------------------------------------------------------ markets
_BALL = {}
def balls(P, R, tint, m='paint', sq=1., top=False):
    """many small round things (fruit, lamps, rivets)"""
    if 'b' not in _BALL:
        def rd(rings, n):                                                      # rings (r, z) from below, closed by a point at the top (and at the foot when r is 0)
            a = np.arange(n) * 2 * np.pi / n; V = np.concatenate([np.c_[r * np.cos(a), r * np.sin(a), np.full(n, z)] for r, z in rings]); F = [[i * n + j, i * n + (j + 1) % n, (i + 1) * n + (j + 1) % n, (i + 1) * n + j] for i in range(len(rings) - 1) for j in range(n)]; V = np.r_[V, [[0, 0, 1.]]]; k = len(V) - 1; o = (len(rings) - 1) * n; F += [[o + j, o + (j + 1) % n, k, -1] for j in range(n)]; return wuv(Part(V, np.array(F), None, mid('paint')))
        _BALL['b'] = rd([(.05, -1), (.72, -.69), (1, 0), (.72, .69)], 8); _BALL['t'] = rd([(.93, -.35), (.78, .55)], 6)   # t: upper half only, for piles
    P = np.asarray(P, float); n = len(P); q = _BALL['t' if top else 'b']; q = q.cp(m=np.full(len(q.f), mid(m))); R = np.broadcast_to(R, n); return arr(q, None, P, np.c_[R, R, R * sq], _t(tint, n)) if n else Part()
VEG = ['#d8432f', '#e79a2c', '#7fa53a', '#4f7f34', '#f0d24a', '#8c3a5c', '#e9e2c8', '#c96a34', '#a9c04c']
def heap(st, w, d, seed=0, kind=None, col=None, fine=False):
    """tray or basket with a pile of fruit; centred, on z=0"""
    g = RNG(seed); kind = int(g.integers(3)) if kind is None else kind; k = st.pick(1, 1, 1.6); r = (.045, .06, .035)[kind] * k * (1, 1.6, 3)[st.lod]; c = hexc(col or g.choice(VEG)); c = c if st.k == 'N' else (c * .35 + ar(.10, .09, .07) if st.k == 'H' else np.clip(c * 1.1, 0, 1)); o = []
    if kind != 2: o.append(lathe([(.42, 0), (.5, .16), (.52, .17), (.46, .15), (.42, .06)], st.n(14, 8), 'weave', cap=False).sc(w, d, 1)); rx, ry, z0 = w * .42, d * .42, .10
    else: t = tc(st, g.choice(['#3f6f9a', '#b03a34', '#3d8a5b']), CORAL); o += [boxes([[0, 0, .02]], [[w, d, .04]], .006, 'plastic', t), bars([(-w / 2, 0, w / 2, .11)], -d / 2, .015, 0, 'plastic', t), bars([(-w / 2, 0, w / 2, .11)], d / 2, .015, 0, 'plastic', t)]; rx, ry, z0 = w * .45, d * .45, .05
    if st.k == 'H' and g.random() < .55: return join(o)
    r = r * (1 if fine else 1.45); n = int(np.clip(rx * ry * 3.2 / (r * r * 3.0), 4, 24 if fine else 10)); a, q = g.random(n) * 2 * np.pi, np.sqrt(g.random(n)); P = np.c_[np.cos(a) * q * rx, np.sin(a) * q * ry, z0 + (1 - q ** 2) * min(rx, ry) * .55 + g.random(n) * r * .5]; o.append(balls(P, r * (.85 + .3 * g.random(n)), c * (.85 + .3 * g.random((n, 1))), 'plastic', (1, .9, 1.25)[kind], True)); return join(o)
def counter(st, w=2.0, d=1.0, h=.78, seed=0, load=True, tint=None, fine=False):
    """tiled market counter with an upper step and goods; x centred, front at -y"""
    g = RNG(seed); t = tc(st, ['#e9ebe6', '#bcd3dc', '#dfe6d2', '#e6d3c4'][seed % 4], [CREAM, PEACH][seed % 2]) if tint is None else tint; c = .02 if st.k != 'S' else .05; o = [boxes([[0, 0, h / 2]], [[w, d, h]], c, 'citytile', t, grain=0), boxes([[0, 0, h + .02]], [[w + .05, d + .05, .05 * st.pick(1, 1, 2)]], .012 * st.bev, 'citytile', t * 1.03, grain=0), boxes([[0, d * .28, h + .12]], [[w, d * .44, .16]], .012 * st.bev, 'citytile', t, grain=0), boxes([[0, -.03, .05]], [[w + .02, d + .02, .10]], .01, 'concrete', (.6, .6, .58))]
    if load:
        n = max(2, round(w / st.pick(.5, .5, .66))); c = w / n
        for i in range(n):
            for y, z in ((-d * .24, h + .045), (d * .27, h + .20)):
                if g.random() < st.pick(.10, .62, .12): continue
                o.append(heap(st, c * .88, d * .42, int(g.integers(1e6)), fine=fine).mv(-w / 2 + (i + .5) * c, y, z))
    return join(o)
def redlamp(st, h=.8, on=True):
    """market lamp with a wide shade on a wire; hangs from z=0"""
    k = st.pick(1, 1, 1.6); return rods([(0, 0, -h)], [(0, 0, 0)], .006 * k, 4, 'rubber') + lathe([(.17 * k, -h - .12), (.05 * k, -h), (.03, -h + .06), (.001, -h + .06)], st.n(14, 8), 'metal', cap=False).tint(tc(st, '#b8372d', CORAL)) + lathe([(.16 * k, -h - .115), (.045 * k, -h - .005), (.001, -h - .005)], st.n(14, 8), 'metal', cap=False).flip().tint((.9, .8, .7)) + balls([(0, 0, -h - .06)], .045 * k, (1, 1, 1), (glows(st) if st.k != 'H' else 'glow') if on and (st.k != 'H' or on == 2) else 'plastic')
def vol6(p): f = np.where(p.f < 0, p.f[:, [2]], p.f); v = p.v[f] - p.v.mean(0); return (np.einsum('ij,ij->i', v[:, 0], np.cross(v[:, 1], v[:, 2])) + np.einsum('ij,ij->i', v[:, 0], np.cross(v[:, 2], v[:, 3]))).sum()
def rack(st, w=1.8, h=1.7, seed=0):
    """clothes on a rail, x centred"""
    g = RNG(seed); n = int(w / st.pick(.13, .3, .2)); X = np.linspace(-w / 2 + .1, w / 2 - .1, n); o = [rods([(-w / 2, 0, h)], [(w / 2, 0, h)], .015, 6, 'steel'), rods([(s * w / 2, 0, 0) for s in (-1, 1)], [(s * w / 2, 0, h) for s in (-1, 1)], .018, 6, 'steel'), beams([(s * w / 2, -.25, .02) for s in (-1, 1)], [(s * w / 2, .25, .02) for s in (-1, 1)], .04, .04, 0, 'steel')]; L = .75 + .4 * g.random(n); c = cloths(st, n, g); q = np.stack([np.stack([X + dx, np.full(n, dy), np.full(n, h - .06) - L * a], 1) for dx, dy, a in ((-.02, -.23, 1), (.03, .23, 1), (.02, .19, .03), (-.01, -.19, .03))], 1); a = quads(q, 'cloth', None, c); w = a.v[a.f[0]]; sx = np.sign(np.cross(w[1] - w[0], w[2] - w[0])[0]); o += [a, a.flip().mv(-.006 * sx, 0, 0).tint((.8, .8, .8))]; return join(o)
def cloths(st, n, g):
    pal = np.array([hexc(x) for x in st.pick(['#8c2f3a', '#2f4f6b', '#d9cdb4', '#3d6b57', '#b98a4a', '#4a3a5a', '#c9b7a6', '#7a4a36'], ['#4a2a2a', '#2f373d', '#6b6656', '#333d35', '#57493a'], [CORAL, PLUM, CREAM, GOLD, ROSE, PEACH])]); return pal[g.integers(0, len(pal), n)] * (.85 + .3 * g.random((n, 1)))
def clothline(st, w, L=.9, seed=0, y=0.):
    """garments hung flat side by side under z=0, x 0..w"""
    g = RNG(seed); c = .52 * st.pick(1, 1, 1.35); n = max(1, int(w / c)); X = (np.arange(n) + .5) * w / n; o = [rods([(0, y, 0)], [(w, y, 0)], .012, 5, 'steel')]; C = cloths(st, n, g); k = st.pick(1, 1, 1.3)
    for x, t in zip(X, C):
        if g.random() < st.pick(.08, .55, .15): continue
        l = L * (.7 + .4 * g.random()); P = [(-.09, 0), (-.23, -.05), (-.27, -.28), (-.19, -.27), (-.18, -l), (.18, -l), (.19, -.27), (.27, -.28), (.23, -.05), (.09, 0)]; q = ngon(np.array([(a * k, y - .012 * (g.random() - .5) * 4, b) for a, b in P])[::-1], 'cloth'); q = q if normals(q)[0, 1] < 0 else q.flip(); o += [q.tint(t).mv(x, 0, -.03), q.flip().tint(t * .8).mv(x, 0, -.03)]
    return join(o)
def cable(st, L, z, seed=0, n=4, sg=.35, y=-1.1):
    """bundle of slack cables along a front"""
    if st.lod: return Part()
    g = RNG(seed); o = []; m = max(1, round(L / 11)); X = np.linspace(0, L, m + 1)
    for i in range(n if st.k != 'S' else 2):
        for a, b in zip(X[:-1], X[1:]): t = np.linspace(0, 1, 7); s = sg * (.6 + .9 * g.random()) * st.pick(1, 1.6, 1); P = np.c_[a + (b - a) * t, np.full(7, y - .05 * i), z + .07 * i - s * 4 * t * (1 - t)]; o.append(sweep(P, circ(.013 * st.pick(1, 1, 1.8), 4), 'rubber', cap=False))
    return join(o)
@asset('WarorotMarket', 'Kad Luang', 'กาดหลวง ตลาดวโรรส')
def warorot(st):
    """market hall of the 1970s: fins and sun shades on two upper floors, shops and two deep entrances below, awnings all round, roof light"""
    g = RNG(17); S = st.k == 'S'; Hh = st.k == 'H'; o = []; W, D = 45., 34.; f0, fh = 4.8, 4.2; H = f0 + 2 * fh; wh = tc(st, '#dcd9cf', CREAM); c2 = tc(st, '#b9b6aa', PEACH); red = tc(st, '#a8322b', CORAL); P = rectp(-W / 2, -D / 2, W / 2, D / 2); gr = tc(st, '#6f7a78', PLUM)
    def side(L, i, nb):
        q = []; bw = L / nb; mid_ = (nb // 2 - 1, nb // 2) if i in (0, 2) else (nb // 2,); hs = [(j * bw + .28, 0, (j + 1) * bw - .28, 3.55) for j in range(nb)]; q.append(wall(st, L, f0, hs, 'paint', .35, c2, seed=i, dirt=1.2))
        for j, (a, b, c, e) in enumerate(hs):
            w = c - a; sd = i * 40 + j
            if j in mid_:                                                      # way into the hall: stalls on both sides, lamps, a sign over it
                dp = 9.; q.append(quads([[(a, .3, 0), (c, .3, 0), (c, dp, 0), (a, dp, 0)]], 'cityterrazzo')); q.append(rooms([(a, 0, c, e)], .34, dp, (.42, .40, .36) if not Hh else (.12, .12, .12)))
                if not Hh or j == mid_[0]: q += [counter(st, 2.0, .9, seed=sd + r, load=True).rot('z', -90 if r % 2 else 90).mv(a + .55 if r % 2 == 0 else c - .55, 1.8 + (r // 2) * 2.4, 0) for r in range(4 if i == 0 else 2)]
                q += [fluor(st, 1.4, True).mv((a + c) / 2, 1.5 + r * 2.4, e - .05) for r in range(3)]; q += [redlamp(st, .7).mv(a + .7 + 1.0 * r, 1.2, e) for r in range(3)] if i == 0 else []; q.append(boxes([[(a + c) / 2, 4., e - .12]], [[1.2, .08, .03]], 0, 'glowcold')) if Hh and i == 0 and j == mid_[1] else None
            elif i in (0, 1, 3) and g.random() < st.pick(.68, .22, .75): q.append(shop(st, w, 3.4, 3.2, sd, True).mv(a, .38, .001)); q.append(at(roller(st, w, e, st.pick(.93, .5, .93), seed=sd), a, .06))
            else: q.append(at(roller(st, w, e, (0, .22)[g.random() < .2], tc(st, g.choice(['#a9b3ad', '#8f9fae', '#b3a58c', '#a86d58']), g.choice([ROSE, PLUM, GOLD])), sd), a, .10))
            t = tc(st, g.choice(['#2f6b4c', '#8f3f36', '#3f5f7a', '#b98a3f', '#d8d2c0']), g.choice([CORAL, GOLD, ROSE])); dr = Hh and g.random() < .25
            if (i != 2 or j % 3 == 0) and not dr: a_ = awning(st, bw - .2, 1.7 + .5 * g.random(), .5, t, stripes=(0, 0, 2)[g.integers(3)] if not S else 3, seed=sd); q.append((a_.rot('y', g.normal() * st.pick(0, 2.5, 0))).mv(j * bw + .1, -1.0, 3.5 + .1 * g.random()))
            if j not in mid_ and g.random() < .8: q.append(sign(st, int(g.choice([0, 1, 4, 5, 6, 7, 9, 10, 11, 16, 17, 18, 20, 26, 27, 41, 42])), bw * .82, .72 * st.pick(1, 1, 1.15), .09).rot('y', st.pick(0, g.normal() * 3, 0)).mv((j + .5) * bw, -1.95, 4.35 + .12 * g.random()))
        k_ = [corr(st, L, 2.1, seed=i, tint=tc(st, '#9fa9a4', PLUM)).rot('x', 9).mv(L / 2, -2.05, 3.72)] if not S else [ledge(st, [(0, 3.62), (2.0, 3.55), (2.35, 3.72), (2.35, 3.95), (2.0, 4.12), (0, 4.25)], 0, L, 'paint', hexc(PLUM), .1, ends=False)]; xs = np.arange(0.1, L, bw); k_.append(beams(np.c_[xs, 0 * xs - 2.0, 0 * xs + 3.66], np.c_[xs, 0 * xs, 0 * xs + 4.0], .05, .08, 0, 'metal', gr)); k_.append(beams(np.c_[xs, 0 * xs - 1.9, 0 * xs + 3.7], np.c_[xs, 0 * xs - .02, 0 * xs + 4.9], .025, .025, 0, 'metal', gr)); k_.append(beams([(x, -2.03, 3.70) for x in np.arange(0, L - .1, 1.)], [(x + 1, -2.03, 3.70) for x in np.arange(0, L - .1, 1.)], .06, .16, 0, 'metal', red)) if not S else None; q.append(sag(st, join(k_), bw, .24, 3.2, 3.7, 0., i))
        nf = nb * 3 if not S else nb * 2; fw_ = L / nf; pan = (nb // 2 - 1.6, nb // 2 + 1.6) if i == 0 else (99, 99)
        for f in range(2):
            z = f0 + f * fh; w1 = [(j * bw + .12, z + 1.0, (j + 1) * bw - .12, z + fh - .75) for j in range(nb)]; q.append(wall(st, L, fh, w1, 'paint', .14, wh, z0=z, seed=i * 3 + f)); q.append(wins(st, w1, .06, 3, (.66,), tint=gr, seed=60 + i * 9 + f, kind='office', lit=([int(g.integers(nb))] if not Hh or (i == 0 and f == 1) else ()) if not S else (1, 3, 5, 6), glow=glows(st), broken=st.pick(0, .3, 0)))
            for zz, dp in ((z + .02, .95), (z + 1.45, .55), (z + 2.55, .55)) if not S else ((z + .02, 1.25), (z + 2.6, .85)): q.append(ledge(st, [(0, zz), (dp, zz + .02), (dp, zz + .14 * st.pick(1, 1, 2.6)), (0, zz + .20 * st.pick(1, 1, 2.2))], 0, L, 'limewash', wh, st.pick(.012, .012, .06), 3., dirt=.8, ends=False))
        X = np.clip(np.arange(nf + 1) * fw_, .08, L - .08); k = (X > pan[0] * bw) & (X < pan[1] * bw); X = X[~k]; k = g.random(len(X)) > st.pick(0, .05, 0); X = X[k]; hf = np.where(g.random(len(X)) < st.pick(0, .12, 0), g.random(len(X)) * 4, 0); q.append(boxes(np.c_[X, np.full(len(X), -.50), (f0 + H - hf) / 2 + .01], np.c_[np.full(len(X), .13 * st.pick(1, 1, 2.6)), np.full(len(X), .78 * st.pick(1, 1, 1.35)), H - f0 + .02 - hf], .015 * st.bev if not S else .10, 'limewash', wh * st.tints(len(X), .05, .01), grain=0))
        if i == 0: a, b = pan[0] * bw + .3, pan[1] * bw - .3; q.append(bars([(a, f0 + 1.6, b, H - .9)], -1.08, .68, .04 * st.bev, 'metal', red if not S else hexc(ROSE))); q.append(bars([(a - .15, f0 + 1.45, b + .15, f0 + 1.6), (a - .15, H - .9, b + .15, H - .75), (a - .15, f0 + 1.6, a, H - .9), (b, f0 + 1.6, b + .15, H - .9)], -1.14, .76, .03 * st.bev, 'metal', tc(st, '#c9b27a', GOLD))); h_ = (b - a) * .84 / 8.5; zm = (f0 + 1.6 + H - .9) / 2; q.append(text(st, 'warorot', h_, .16, 'metal', tc(st, '#f3efdf', CREAM, '#8f8a74')).mv((a + b) / 2, -1.08, zm - h_ * .30)); q.append(bars([(a + 1.2, zm - h_ * .95, b - 1.2, zm - h_ * .85), (a + 1.2, zm + h_ * 1.35, b - 1.2, zm + h_ * 1.45)], -1.12, .05, .01, 'metal', tc(st, '#c9b27a', GOLD)))
        q += [sign(st, int(T_), .85 * st.pick(1, 1, 1.3), 3.2, .18, True, True).rot('y', st.pick(0, g.normal() * 1.5, 0)).rot('z', -90).mv(x, -1.35, f0 + 3.4 + .9 * (r % 2)) for r, (x, T_) in enumerate(zip(np.r_[np.linspace(bw * .9, pan[0] * bw - .9, 3), np.linspace(pan[1] * bw + .9, L - bw * .9, 3)] if i == 0 else np.linspace(bw, L - bw, 3), g.permutation(16)))]
        q += [ac(st, i * 10 + r).mv((g.random() * .9 + .05) * L, -.02, f0 + (r % 2) * fh + .25) for r in range(st.pick(9, 7, 0))]; q += [pipe(st, x, 0, H, .06) for x in (.35, L - .35)]; q.append(crumble(st, ledge(st, [(0, H - .02), (.95, H), (.95, H + .28), (.1, H + .32), (.1, H + .95), (-.18, H + .95), (-.18, H + .2)] if not S else [(0, H - .3), (1.2, H - .1), (1.5, H + .4), (1.2, H + .9), (.3, H + 1.3), (-.2, H + 1.3), (-.2, H + .2)], 0, L, 'limewash', wh if not S else hexc(CORAL), st.pick(.02, .02, .15), st.pick(3., .5, 3.), dirt=1.2, ends=False), H + .95, .6, i)); q.append(cable(st, L, 4.6, i)); return join(q)
    for i in range(4): a, b = P[i], P[(i + 1) % 4]; o.append(edge(side(np.linalg.norm(b - a), i, (10, 8, 10, 8)[i]), a, b))
    for x, y in P: o.append(boxes([[x, y, (f0 + H) / 2 + .3]], [[1.9, 1.9, H - f0 + 1.6]], .06, 'limewash', wh, grain=0) if not S else lathe([(1.5, f0 - 1.2), (1.75, f0 - .6), (1.75, H + 1.2), (2.1, H + 1.7), (2.1, H + 2.3), (1.4, H + 2.9), (.02, H + 3.2)], 24, 'limewash', r=.12, cap=False).tint(hexc(CREAM)).mv(x, y, 0))
    o.append(slab(off(P, -.1), H + .22, 'concrete', (.80, .79, .76))); lw, ld = 9., 7.5
    for k_, (a, b, L) in enumerate((((-lw, -ld), (lw, -ld), 2 * lw), ((lw, -ld), (lw, ld), 2 * ld), ((lw, ld), (-lw, ld), 2 * lw), ((-lw, ld), (-lw, -ld), 2 * ld))): n = round(L / 1.5); h = [(j * 1.5 + .06, .9, j * 1.5 + 1.44, 2.5) for j in range(n)]; o.append(edge(wall(st, L, 2.8, h, 'paint', .1, wh, seed=70 + k_) + wins(st, h, .05, 1, (.5,), seed=80 + k_, tint=gr, fw=.04), a, b, H + .2))
    o.append(sag(st, hip(st, lw + 1.0, ld + 1.0, H + 2.95, H + st.pick(5.4, 5.4, 6.8), m='rooftile' if not S else 'metal', tint=hexc(TEAL) if S else st.pick((.95, .8, .75), (1, 1, 1), 1), bow=0. if not S else .4, seed=5), 6.6, .25, H + 3, H + 5, 0, 3)); o += [hut(st, -19, 6, H + .2, 3.2, 4., 2.8, wh), hut(st, 15.6, 6, H + .2, 3.2, 4., 2.8, wh)] + [tank(st, .85, 2.1).mv(x, 13, H + .22) for x in (-14, -12, -10, 11, 13)] + [antenna(st, 3.2, i).mv(x, y, H + .2) for i, (x, y) in enumerate(((-16, -10), (17, -12), (-3, 14)))] + [ac(st, i).sc(1.5).mv(-18 + i * 1.7, -8, H + .22) for i in range(5)]
    if Hh: o += [vines(st, 16, 7, 9, 3, size=.8).mv(-22, -D / 2 - 1.0, 4.6), vines(st, 40, 2.6, 22, 5, True, size=.8).mv(-20, -D / 2 - 1.1, H - 2.0), edge(vines(st, 30, 9, 12, 6, size=.8), P[1] + ar(1.0, 1), P[2] + ar(1.0, 0), 0), weeds(st, np.c_[g.random(80) * W - W / 2, np.full(80, -D / 2 - 2.2) - g.random(80) ** 3, np.zeros(80)], 4, .5)]
    return join(o).mv(0, .8, 0)
def escalator(st, h=4.2, run=7.3, w=1.0):
    """escalator rising along +x from (0,0,0)"""
    o = []; st_ = tc(st, '#c9ccca', TEAL); n = round(h / .2) if not st.lod else 7; pl = [(-1.4, .30), (.0, .30), (run - .15, h + .30), (run + 1.4, h + .30), (run + 1.4, h - .75), (run + .35, h - .75), (1.55, .0), (-1.4, .0)]
    for s in (-1, 1):
        y = s * (w / 2 + .14); o.append(prism(pl, .10 * st.pick(1, 1, 1.8), .008 * st.bev, 'metal').tint(st_).mv(0, y, 0)); gl_ = [(-1.25, .30), (.0, .30), (run - .15, h + .30), (run + 1.25, h + .30), (run + 1.25, h + 1.0), (run - .15, h + 1.0), (.0, 1.0), (-1.25, 1.0)]; o.append(prism(gl_, .02, 0, 'plastic').tint(tc(st, '#7f9aa0', PEACH)).mv(0, y, 0)) if not (st.k == 'H' and s < 0) else None; hr = catmull([(-1.35, y, .55), (-1.42, y, .78), (-1.25, y, 1.02), (0, y, 1.02), (run - .15, y, h + 1.02), (run + 1.25, y, h + 1.02), (run + 1.42, y, h + .78), (run + 1.35, y, h + .55)], 4 if not st.lod else 1); o.append(sweep(hr, rect(.075 * st.pick(1, 1, 1.5), .055 * st.pick(1, 1, 1.5), .015), 'rubber', up=(0, 1, 0)))
    x = (np.arange(n) + .5) * run / n; z = (np.arange(n) + 1) * h / n; o.append(boxes(np.c_[x, 0 * x, z - .10], [[run / n + .02, w, .20]], .006, 'metal', _t((.42, .43, .44), n))); o.append(boxes(np.c_[x - run / n / 2 + .025, 0 * x, z + .002], [[.03, w, .006]], 0, 'metal', (.75, .60, .15))); o.append(boxes([[-.7, 0, .012], [run + .7, 0, h + .012]], [[1.4, w + .1, .024]], .004, 'steel')); bt = quads([[(1.55, -w / 2 - .19, 0), (run + .35, -w / 2 - .19, h - .75), (run + .35, w / 2 + .19, h - .75), (1.55, w / 2 + .19, 0)][::-1], [(run + .35, -w / 2 - .19, h - .75), (run + 1.4, -w / 2 - .19, h - .75), (run + 1.4, w / 2 + .19, h - .75), (run + .35, w / 2 + .19, h - .75)][::-1]], 'metal', None, st_ * .8); o.append(bt); o.append(bt.flip().mv(0, 0, .02)); return join(o)
@asset('WarorotMarket_Atrium', 'Kad Luang', 'โถงกลางตลาดวโรรส')
def atrium(st):
    """inside the hall, cut open at the front: well with two galleries, escalator, stalls, hanging signs, trusses under the roof light"""
    g = RNG(23); S = st.k == 'S'; Hh = st.k == 'H'; o = []; X, Y, h = 8., 6., 4.2; wx, wy = 4.9, 2.6; cr = tc(st, '#dfd0a4', CREAM); wh = tc(st, '#dcdcd4', PEACH); red = tc(st, '#a8322b', CORAL); te = tc(st, '#58736b', PLUM); k = st.pick(1, 1, 1.5)
    o.append(boxes([[0, 0, .05]], [[2 * X, 2 * Y, .10]], 0, 'concrete')); o.append(slab(rectp(-X, -Y, X, Y), .101, 'cityterrazzo', tc(st, '#dcd2c4', PEACH)))
    w = rectp(-X, -Y, X, Y); nb = {1: 3, 2: 4, 3: 3}
    for i in (1, 2, 3):                                                        # seen from inside, so the plan runs clockwise
        a, b = w[(i + 1) % 4], w[i]; L = np.linalg.norm(b - a); n = nb[i]; bw = L / n
        for f in range(3):
            z = f * h + .1; hs = [(j * bw + .12, 0, (j + 1) * bw - .12, 2.9) for j in range(n)]; q = [wall(st, L, h, hs, 'paint', .12, cr, seed=i * 5 + f)]
            for j, (x0, _, x1, e) in enumerate(hs):
                sd = i * 31 + f * 7 + j
                if g.random() < st.pick(.8, .3, .85): q.append(shop(st, x1 - x0, 2.85, 2.2, sd, True, stock=True).mv(x0, .13, .001)); q.append(clothline(st, x1 - x0 - .2, .8, sd).mv(x0 + .1, .06, 2.72)) if f and g.random() < .7 else None
                else:
                    op = (0, .3)[g.random() < .3]; q.append(at(roller(st, x1 - x0, e, op, seed=sd), x0, .03))
                    if op: q.append(shop(st, x1 - x0, 2.85, 2.2, sd, False, stock=not Hh).mv(x0, .15, .001))
                q.append(sign(st, int(g.choice([4, 5, 6, 7, 16, 17, 18, 19, 41, 42, 15, 26, 27])), bw * .8, .55 * st.pick(1, 1, 1.25), .07 * k).rot('y', st.pick(0, g.normal() * 3.5, 0)).mv((x0 + x1) / 2, -.0, 3.30))
            o.append(edge(join(q), a, b, z))
        o.append(edge(wall(st, L, 1.2, (), 'paint', tint=cr, z0=3 * h + .1), a, b))
    sh = 2.57; Hs = 3 * h + 1.3; wl = tc(st, '#d9d2c0', CREAM, '#8b887a'); R_ = rectp(-X - sh, -Y, X + sh, Y + sh)   # outer shell, so that the module is closed on its back and sides
    for a, b in ((R_[1], R_[2]), (R_[2], R_[3]), (R_[3], R_[0]), ((X + .0, -Y), R_[1]), (R_[0], (-X, -Y))):
        a, b = ar(*a), ar(*b); L = np.linalg.norm(b - a); m = max(1, round(L / 4.2)); q = [wall(st, L, Hs, (), 'limewash', tint=wl, seed=int(L * 7)), boxes([[i * L / m, -.03, Hs / 2] for i in range(m + 1)], [[.42, .22, Hs]], .02 * st.bev, 'limewash', wl * .96, grain=0)] + [ledge(st, [(0, f * h - .16), (.07, f * h - .16), (.07, f * h + .10), (0, f * h + .14)], 0, L, 'limewash', wl * .92, .01) for f in (1, 2, 3)]; o.append(edge(join(q), a, b))
    qs = [(R_[1], R_[2]), (R_[2], R_[3]), (R_[3], R_[0])]; o.append(quads([[(*b, 0), (*a, 0), (*a, Hs - .05), (*b, Hs - .05)] for a, b in ((ar(*a) * (1 - .05 / np.abs(ar(*a))), ar(*b) * (1 - .05 / np.abs(ar(*b)))) for a, b in qs)], 'plaster', None, (.10, .10, .11)))   # dark lining, seen through half-open shops
    o += [slab(rectp(*q), f * h + .09, 'cityterrazzo', tc(st, '#b9b0a4', PEACH)) for f in range(3) for q in ((-X - sh + .06, -Y, -X, Y + sh - .06), (X, -Y, X + sh - .06, Y + sh - .06), (-X, Y, X, Y + sh - .06))]
    o += [slab(rectp(*q), Hs - .01, 'concrete') for q in ((-X - sh, -Y, -X, Y + sh), (X, -Y, X + sh, Y + sh), (-X, Y, X, Y + sh))]
    for f in (1, 2):                                                           # gallery floors with their beams and rails
        z = f * h + .1
        for (x0, y0, x1, y1) in ((-X, -Y, -wx, Y), (wx, -Y, X, Y), (-wx, wy, wx, Y)): o.append(slab(rectp(x0, y0, x1, y1), z, 'cityterrazzo', tc(st, '#dcd2c4', PEACH))); o.append(slab(rectp(x0, y0, x1, y1), z - .28, 'paint', wh, False))
        for a, b in (((-wx, -Y), (-wx, wy)), ((-wx, wy), (wx, wy)), ((wx, wy), (wx, -Y))):   # the well lies on the right hand of each edge
            L = math.dist(a, b); q = [ledge(st, [(-.02, z - .55), (.10, z - .55), (.10, z + .12), (-.02, z + .12), (-.02, z - .55)] if not S else [(-.02, z - .7), (.18, z - .7), (.30, z - .45), (.30, z - .1), (.18, z + .12), (-.02, z + .12)], 0, L, 'paint', cr * .96 if f == 2 else red, st.pick(.02, .02, .08), st.pick(2.4, .6, 2.4), ends=False), rail(st, (0, -.02, z + .12), (L, -.02, z + .12), .92, 'bar', 'metal', te, gap=.14, post=1.9)]; q += [clothline(st, L * .42, .75, f * 9 + int(a[0]), -.14).mv(L * .3, 0, z - .02)] if g.random() < .9 else []; o.append(sag(st, edge(join(q), a, b), 4.9, .10, 0, 1., -wx, f))
        o.append(quads([[(x0, -Y, z - .28), (x1, -Y, z - .28), (x1, -Y, z), (x0, -Y, z)] for x0, x1 in ((-X, -wx), (wx, X))], 'concrete'))
        o += [fluor(st, 1.3, g.random() < .85).rot('z', 90).mv(x, y, z - .28) for x in (-6.4, 6.4) for y in (-3.6, 0, 3.6)] + [fluor(st, 1.3).mv(x, 4.3, z - .28) for x in (-2.6, 2.6)]
        for r in range(4): o.append(rack(st, 1.6, 1.6, f * 17 + r).rot('z', 90 * (r % 2 == 0) + g.normal() * 4).mv((-5.8, 1.5, 5.8, -2.2)[r], (-3 + f, 3.5, -1.2, 3.5)[r], z)) if g.random() < st.pick(.95, .4, .9) else None
    if Hh: o.append(boxes([[-6.4, 3.6, h - .28]], [[1.2, .08, .03]], 0, 'glowcold'))
    Ht = 3 * h + 1.2
    for x in (-wx - .28, wx + .28):
        for y in (-Y + .55, -1.2, wy + .28):
            if S: o.append(colon(st, Ht + .1, .30, 'paint', cr, .2).mv(x, y, 0)); continue
            o.append(boxes([[x, y, Ht / 2 + .1]], [[.52, .52, Ht]], .06, 'paint', cr, grain=0)); o.append(boxes([[x, y, .75]], [[.56, .56, 1.3]], .06, 'citytile', tc(st, '#8fb0b8'), grain=0))
    # trusses and the roof light: clear strips left open between the sheets
    zr = Ht + .1; rise = st.pick(1.9, 1.9, 2.8)
    for y in np.linspace(-Y + .3, Y - .3, st.pick(5, 5, 4)): n = st.pick(8, 8, 6); xs = np.linspace(-X, X, n + 1); tz = zr + rise - (rise - .4) * np.abs(xs) / X; o.append(beams([(-X, y, zr + .1), (-X, y, tz[0]), (0, y, zr + rise)], [(X, y, zr + .1), (0, y, zr + rise), (X, y, tz[-1])], .10 * k, .12 * k, .008 * st.bev, 'metal', te)); o.append(beams(np.c_[xs[1:-1], np.full(n - 1, y), np.full(n - 1, zr + .1)], np.c_[xs[1:-1], np.full(n - 1, y), tz[1:-1]], .05 * k, .06 * k, 0, 'metal', te)); o.append(beams(np.c_[xs[:-1], np.full(n, y), np.full(n, zr + .1)], np.c_[xs[1:], np.full(n, y), tz[1:]], .05 * k, .05 * k, 0, 'metal', te))
    sl = (rise - .4) / X
    for s in (-1, 1):
        for xa, xb in ((5.2, 8.3), (.0, 1.0)) if not Hh else ((4.2, 8.3), (.0, 1.3)): L = xb - xa; q = corr(st, 2 * Y, L * 1.02, seed=int(xa * 3) + s, tint=tc(st, '#b9c2bd', CORAL)).rot('x', math.degrees(math.atan(sl))).rot('z', 90).mv(xb, 0, zr + rise + .12 - sl * xb); o.append(q if s > 0 else q.rot('z', 180))
    o.append(beams([(s * x, -Y, zr + rise + .05 - sl * x) for s in (-1, 1) for x in (1.2, 2.5, 3.8, 5.2, 6.6)], [(s * x, Y, zr + rise + .05 - sl * x) for s in (-1, 1) for x in (1.2, 2.5, 3.8, 5.2, 6.6)], .05, .07, 0, 'metal', te))
    o.append(escalator(st, h, 6.9).mv(-3.5, -.2, .10)); o.append(boxes([[4.45, -.2, h - .04]], [[1.2, 1.5, .28]], .01, 'concrete')); o.append(boxes([[4.7, -.2, h + .11]], [[1.0, 1.4, .02]], .004, 'steel'))
    for i, (x, y) in enumerate(((-3.2, -4.0), (-.8, -4.0), (1.6, -4.0), (3.6, -2.2), (-3.0, 1.9), (2.4, 1.9))): o.append(counter(st, 2.0, 1.0, seed=50 + i, load=not Hh or i % 2 == 0, fine=i < 4).mv(x, y, .1))
    for x, y, i, w_ in ((-2.4, -3.2, 6, 2.6), (1.8, -3.2, 41, 2.6), (0, 1.8, 43, 2.0), (-3.4, 1.0, 42, 2.2)): o.append(sign(st, i, w_, w_ / 4, .10, both=True).rot('y', st.pick(0, g.normal() * 5, 0)).mv(x, y, h + .6)); o.append(rods([(x + s * w_ * .4, y - .05, h + .9) for s in (-1, 1)], [(x + s * w_ * .4, y - .05, zr + .1) for s in (-1, 1)], .008, 4, 'steel'))
    n = st.pick(26, 26, 16); t = np.linspace(0, 1, n)
    for A, B in (((-wx, -4.6, 2 * h + 1.0), (wx, -3.4, 2 * h + .8)), ((-wx, -.6, 2 * h + 1.0), (wx, 1.4, 2 * h + .9))): Q = ar(*A) + (ar(*B) - ar(*A)) * t[:, None] - np.c_[0 * t, 0 * t, 3.2 * t * (1 - t)]; o.append(sweep(Q[::2], circ(.008, 4), 'rubber', cap=False)); c = np.array([hexc([['#b8372d', '#d0a23a', '#2f6f5a'], [CORAL, GOLD, ROSE]][S][i % 3]) for i in range(n)]) * st.pick(1, .5, 1); tr = np.stack([Q + ar(-.13 * k, 0, 0), Q + ar(.13 * k, 0, 0), Q + ar(.005, 0, -.32 * k), Q + ar(-.005, 0, -.32 * k)], 1)[g.random(n) > st.pick(0, .4, 0)]; c = c[:len(tr)]; o += [quads(tr[:, ::-1], 'cloth', None, c), quads(tr, 'cloth', None, c)]
    if S: o += [K.parasol(st, .1, .1, 'gilt', 1) if False else balls(np.c_[(g.random(9) - .5) * 8, (g.random(9) - .5) * 5 - 1, 2 * h + .6 + g.random(9) * 2.4], .30, (1, 1, 1), 'glow')]
    if Hh: o += [edge(vines(st, 8, 5, 6, 3, True), (-wx, -Y), (-wx, wy), h * 2 - 4.6), vines(st, 9, 6, 8, 5, True).mv(-4.5, wy - .1, zr - 5.8)]; n = 40; o.append(boxes(np.c_[g.random(n) * 12 - 6, g.random(n) * 8 - 5, .103 + np.arange(n) * .0004], [[.21, .297, .001]], 0, 'paper', st.tints(n, .4, .08) * .8, rots('z', g.random(n) * 360)))
    return join(o)
@asset('LamyaiFootbridge', 'Kad Luang', 'สะพานลอยตลาดต้นลำไย')
def footbridge(st):
    """covered steel footbridge over the street with a stair at each end"""
    g = RNG(19); S = st.k == 'S'; Hh = st.k == 'H'; o = []; L, w, z = 15., 2.8, 5.2; gr = tc(st, '#4f6f63', TEAL); k = st.pick(1, 1, 1.6); y0 = 3.2; con = tc(st, '#dcd8cc', CREAM); yl = tc(st, '#c9a23a', GOLD); up = []
    for s in (-1, 1):
        x = s * (L / 2 - .7)
        for y in (y0 - w / 2 + .35, y0 + w / 2 - .35): o.append(boxes([[x, y, z / 2 - .3]], [[.42 * k, .42 * k, z - .6]], .05 * st.bev, 'concrete', con)); o.append(boxes([[x, y, .55]], [[.46 * k, .46 * k, 1.1]], .05 * st.bev, 'paint', yl)); o.append(boxes([[x, y, .12]], [[.8, .8, .24]], .03, 'concrete'))
        o.append(boxes([[x, y0, z - .48]], [[.5 * k, w, .40]], .04 * st.bev, 'concrete', con))
    for y in (y0 - w / 2 + .12, y0 + w / 2 - .12): X = np.arange(-L / 2 + .6, L / 2, 1.2); q = np.linspace(-L / 2, L / 2, 13); up.append(beams([(a, y, z_) for a in q[:-1] for z_ in (z - .2, z - .40, z)], [(a, y, z_) for a in q[1:] for z_ in (z - .2, z - .40, z)], [.16, .30, .30][0], .42, .01, 'metal', gr) if False else beams([(a, y, z - .2) for a in q[:-1]], [(a, y, z - .2) for a in q[1:]], .16, .42, 0, 'metal', gr) + beams([(a, y, z_) for a in q[:-1] for z_ in (z - .4, z)], [(a, y, z_) for a in q[1:] for z_ in (z - .4, z)], .30, .03 * k, 0, 'metal', gr)); up.append(boxes([[x, y, z - .2] for x in X], [[.02, .28, .38]], 0, 'metal', gr))
    q = np.arange(-L / 2, L / 2, 1.); up.append(beams([(x, y0 - w / 2 + .1, z - .12) for x in np.arange(-L / 2 + .6, L / 2, 1.2)], [(x, y0 + w / 2 - .1, z - .12) for x in np.arange(-L / 2 + .6, L / 2, 1.2)], .08, .14, 0, 'metal', gr)); up.append(boxes([[x + .5, y0, z + .03] for x in q], [[1., w, .06]], 0, 'concrete')); up.append(quads([[(x, y0 - w / 2 + .05, z + .062), (x + 1, y0 - w / 2 + .05, z + .062), (x + 1, y0 + w / 2 - .05, z + .062), (x, y0 + w / 2 - .05, z + .062)] for x in q], 'metal', None, tc(st, '#8b8f8a', PEACH)))
    for s in (-1, 1):                                                          # stairs down along the pavement, with a landing
        x = s * (L / 2 - 1.05); r = 3.7; y1 = y0 - w / 2; hh = z / 2
        for j, (ya, za) in enumerate(((y1 - 2 * r - 1.3, .0), (y1 - r, hh))):
            n = 15 if not st.lod else 6; t = np.arange(n); kp = g.random(n) > st.pick(0, .06, 0); o.append(boxes(np.c_[np.full(n, x), ya + (t + .5) * r / n, za + (t + 1) * hh / n - .03][kp], [[2.0, r / n + .03, .06]], .008, 'concrete', con)); o.append(boxes(np.c_[np.full(n, x), ya + t * r / n + .02, za + (t + 1) * hh / n - .10], [[1.96, .02, .16]], 0, 'metal', gr)); o.append(boxes(np.c_[np.full(n, x), ya + t * r / n + .04, za + (t + 1) * hh / n + .003][kp], [[1.96, .05, .008]], 0, 'metal', yl))
            for e in (-1, 1): o.append(beams([(x + e * 1.02, ya, za + .02)], [(x + e * 1.02, ya + r, za + hh - .02)], .08 * k, .34, .008, 'metal', gr)); o.append(rail(st, (x + e * 1.02, ya + .1, za + .25), (x + e * 1.02, ya + r, za + hh + .1), .95, 'bar', 'metal', gr, gap=.16, post=1.3))
        ym = y1 - r - .65; o.append(boxes([[x, ym, hh - .03]], [[2.1, 1.35, .10]], .01, 'concrete', con)); o += [rail(st, (x + e * 1.02, ym - .65, hh + .02), (x + e * 1.02, ym + .65, hh + .02), 1.0, 'bar', 'metal', gr, gap=.16, post=1.3) for e in (-1, 1)]; o += [boxes([[x + e * .9, ym, hh / 2 - .05]], [[.16 * k, .16 * k, hh - .1]], .01, 'metal', gr) for e in (-1, 1)]; o.append(boxes([[x, y1 - 2 * r - 1.7, .04]], [[2.2, 1.0, .08]], .01, 'concrete'))
    X = np.linspace(-L / 2 + .1, L / 2 - .1, st.pick(7, 7, 5)); ri = st.pick(.55, .55, 1.25)
    for y, seg in ((y0 - w / 2 + .06, [(-L / 2 + 2.15, L / 2 - 2.15)]), (y0 + w / 2 - .06, [(-L / 2, L / 2)])):
        for a, b in seg:
            c = np.linspace(a, b, 5)
            for a_, b_ in zip(c[:-1], c[1:]): up.append(rail(st, (a_, y, z + .06), (b_, y, z + .06), 1.08, 'mesh', 'metal', gr, post=1.3))
        up.append(rods([(x, y, z) for x in X], [(x, y, z + 2.55) for x in X], .04 * k, 8, 'metal', gr)); up.append(beams([(a, y, z + 2.55) for a in q], [(a + 1, y, z + 2.55) for a in q], .06 * k, .10, 0, 'metal', gr))
    for e in (-1, 1): o.append(rail(st, (e * L / 2, y0 - w / 2 + .1, z + .06), (e * L / 2, y0 + w / 2 - .1, z + .06), 1.08, 'mesh', 'metal', gr, post=1.3))
    n = 9; a = np.linspace(-1, 1, n); yy = y0 + a * (w / 2 + .35); zz = z + 2.62 + (1 - a * a) * ri; c = corr(st, 2 * (w / 2 + .35) * 1.08, L + .5, seed=3, tint=tc(st, '#8fa8b4', CORAL)).rot('z', 90) if False else corr(st, L + .5, 2 * (w / 2 + .35) * 1.08, seed=3, tint=tc(st, '#8fa8b4', CORAL)); X2 = np.linspace(-L / 2 - .25, L / 2 + .25, 16); G = np.stack([np.c_[np.full(n, x), yy, zz + .06 + .012 * (i % 2)] for i, x in enumerate(X2)]); rf = []
    for i in range(15):
        if g.random() < st.pick(0, .14, 0): continue
        xs = np.linspace(X2[i], X2[i + 1] + .03, 1 + (10 if not st.lod else 2) // (2 if S else 1)); G = np.stack([np.c_[np.full(n, x), yy, zz + .06 + .014 * (j % 2) * (not st.lod)] for j, x in enumerate(xs)]); p = grid(G, 'metal'); p = p if normals(p)[n // 2, 2] > 0 else p.flip(); t = tc(st, '#8fa8b4', CORAL) * st.tints(1, .10, .02); rf += [p.tint(t), p.mv(0, 0, -.014).flip().tint(t * .7)]
    up += rf; up += [sweep(np.c_[np.full(n, x), yy, zz - .02], rect(.05 * k, .06 * k, .004), 'metal', up=(1, 0, 0)).tint(gr) for x in X]
    up += [fluor(st, 1.2, i % 2 == 0).mv(x, y0, z + 2.5 + ri) for i, x in enumerate((-4.5, 0, 4.5))]; f = y0 - w / 2 - .04; up.append(bars([(-3.6, z + .15, 3.6, z + 1.05)], f, .08, .01 * st.bev, 'metal', tc(st, '#98302a', PLUM))); up.append(text(st, 'lamyai', .52, .05, 'metal', tc(st, '#f3e6b8', GOLD, '#8f8a70')).mv(0, f, z + .32)); up.append(boxes([[4.5, y0, z + 2.44 + ri]], [[1.0, .06, .03]], 0, 'glowcold')) if Hh else None
    o += [sign(st, i, 2.0, .5, .06).rot('y', st.pick(0, (0, 8)[j == 1], 0)).mv(x, f, z + .7) for j, (i, x) in enumerate(((4, -4.7), (6, 4.7)))]; o.append(at(sign(st, 16, 3.0, .75, .06), -3, y0 + w / 2 + .04, z + .65, 180)); o.append(at(sign(st, 5, 3.0, .75, .06), 3, y0 + w / 2 + .04, z + .65, 180)); o.append(sag(st, join(up), L - 1.4, .20, 3, 5, -L / 2 + .7, 2))
    if st.k != 'H': o += [pot(st, .16, .26, i, .7, kind=(2, 3, 2)).mv(x, y0 + w / 2 - .32, z + .06) for i, x in enumerate((-6.4, -3.3, .3, 3.4, 6.5))]
    if Hh: o += [vines(st, L, 2.6, 14, 5, True, size=.55).mv(-L / 2, f - .1, z - 1.7), vines(st, 2.0, 5.5, 5, 6, size=.5).mv(-L / 2 - .1, y0 - w / 2 - .05, 0), vines(st, L, 1.2, 9, 7, True, size=.55).mv(-L / 2, y0 - w / 2 - .4, z + 1.6)]
    return join(o).mv(0, .6, 0)
@asset('SanPaKhoiMarket', 'San Pa Khoi', 'ตลาดสันป่าข่อย')
def sanpakhoi(st):
    """low open shed: concrete posts, sheet roof with a raised middle, rows of tiled counters"""
    g = RNG(29); S = st.k == 'S'; Hh = st.k == 'H'; o = []; L, D = 24., 14.; nb = 6; bw = L / nb; con = tc(st, '#e6e2d6', CREAM); stl = tc(st, '#6b7470', PLUM); xs = -L / 2 + np.arange(nb + 1) * bw; xs = np.clip(xs, -L / 2 + .15, L / 2 - .15); k = st.pick(1, 1, 1.6); zi, ze, zc, zr = 4.4, 3.15, st.pick(5.25, 5.25, 5.5), st.pick(6.5, 6.5, 7.6); up = []; dk = tc(st, '#4f8f86', CORAL)
    o.append(boxes([[0, 0, .09]], [[L + .6, D + .6, .18]], .02 * st.bev, 'concrete')); o.append(slab(rectp(-L / 2, -D / 2, L / 2, D / 2), .184, 'concrete', (.82, .80, .76))); o.append(quads([[(-L / 2, y - .12, .187), (L / 2, y - .12, .187), (L / 2, y + .12, .187), (-L / 2, y + .12, .187)] for y in (-1.0, 1.0)], 'concrete', None, (.35, .35, .33)))
    for y, h in ((-6.4, ze), (6.4, ze), (-2.9, zc), (2.9, zc)):
        for i, x in enumerate(xs): o.append(lean(st, boxes([[0, 0, h / 2]], [[.24 * k, .24 * k, h]], .02 * st.bev, 'concrete', con * st.tints(1, .05, .01)) + boxes([[0, 0, .75]], [[.26 * k, .26 * k, 1.3]], .02 * st.bev, 'paint', dk), 1.1, i * 7 + int(y)).mv(x, y, .1))
    for x in xs:                                                               # half trusses at the sides, a full one over the middle
        for s in (-1, 1): A, B_ = (x, s * 7.3, ze - .08), (x, s * 2.9, zi); up.append(beams([A, (x, s * 6.4, ze - .02), (x, s * 5.0, ze + .02), (x, s * 5.0, ze + .02)], [B_, (x, s * 2.9, ze + .0), (x, s * 5.0, ze + .55), (x, s * 2.9, zi - .1)], .06 * k, .09 * k, 0, 'metal', stl))
        up.append(beams([(x, -3.6, zc - .12), (x, 3.6, zc - .12), (x, -2.9, zc), (x, 0, zc), (x, -1.45, zc), (x, 1.45, zc)], [(x, 0, zr - .1), (x, 0, zr - .1), (x, 2.9, zc), (x, 0, zr - .1), (x, -1.45, zc + (zr - zc) * .55), (x, 1.45, zc + (zr - zc) * .55)], .06 * k, .09 * k, 0, 'metal', stl))
    xx = np.linspace(-L / 2 - .4, L / 2 + .4, 25)
    for y, z in [(s * (2.9 + t * 4.4), zi - t * (zi - ze + .08) + .06) for s in (-1, 1) for t in (0, .33, .66, .98)] + [(s * t, zr - .06 - (zr - zc + .06) * t / 3.6 + .03) for s in (-1, 1) for t in (.1, 1.2, 2.4, 3.5)]: up.append(beams([(a, y, z) for a in xx[:-1]], [(a, y, z) for a in xx[1:]], .05 * k, .08, 0, 'metal', stl))
    a1 = math.degrees(math.atan2(zi - ze + .08, 4.4)); a2 = math.degrees(math.atan2(zr - zc + .06, 3.6)); l2 = math.hypot(zr - zc + .06, 3.6) + .2
    for s in (0, 180): up.append(corr(st, L + 1.0, 4.65, seed=s + 1, tint=tc(st, '#a9aaa2', CORAL)).rot('x', a1).mv(0, -7.45, ze + .02).rot('z', s)); up.append(corr(st, L + 1.0, l2, seed=s + 2, tint=tc(st, '#a88f7a', TEAL)).rot('x', a2).mv(0, -3.75, zc + .02).rot('z', s)); up.append(beams([(a, -7.5, ze - .04) for a in xx[:-1]], [(a, -7.5, ze - .04) for a in xx[1:]], .12 * k, .12 * k, .02, 'metal', stl).rot('z', s)); up.append(bars([(-L / 2 + i * 1.0 + .03, zi + .15, -L / 2 + i * 1.0 + .08 * k, zc - .1) for i in range(24)], -2.96, .05, 0, 'metal', stl).rot('z', s))
    up.append(ridge(st, (-L / 2 - .5, 0, zr + .04), (L / 2 + .5, 0, zr + .04), .13, 'metal', tc(st, '#a88f7a', GOLD))); o += [pipe(st, x, .18, ze - .1, .045).mv(0, -7.23, 0) for x in (xs[0] + .4, xs[-1] - .4)]
    for s in (-1, 1): tri = [(-3.6, zc - .05), (3.6, zc - .05), (0, zr - .03)]; up.append(prism(tri, .04, 0, 'teak').tint(tc(st, '#8f6f52', GOLD)).rot('z', 90).mv(s * (L / 2 + .1), 0, 0)); up.append(bars([(-3.4 + i * .34, zc - .03, -3.36 + i * .34, zc + (1 - abs(-3.4 + i * .34) / 3.6) * (zr - zc) - .05) for i in range(21)], -.04, .03, 0, 'teak', tc(st, '#6f543c', PLUM)).rot('z', 90 * s).mv(s * (L / 2 + .1), 0, 0))
    n = 0
    for y, r in ((-5.3, 0), (-3.5, 180), (0, 0), (3.5, 0), (5.3, 180)):
        for i in range(nb):
            for j in (0, 1):
                n += 1; x = -L / 2 + (i + .27 + .46 * j) * bw
                if g.random() < st.pick(.10, .30, .12): continue
                o.append(counter(st, 1.72, .95, .74 + .06 * (n % 2), n, load=g.random() < st.pick(.85, .35, .9) and (y < -3 or n % 2 == 0), fine=y < -5).rot('z', r).mv(x, y, .18)); f = int(g.integers(3))
                if f and not Hh: o.append(redlamp(st, 1.1, f == 1 or S).mv(x, y, zi - .2 if abs(y) > 3 else zc - .1))
    if Hh: o.append(redlamp(st, 1.1, False).mv(-6, -5.3, zi - .3)); o.append(balls([(-6, -5.3, zi - 1.46)], .07, (1, 1, 1), 'glow'))   # one stall is still lit
    o += [fluor(st, 1.3, i % 3 != 2).mv(x, y, h) for i, x in enumerate(xs[:-1] + bw / 2) for y, h in ((-1.4, zc - .02), (1.4, zc - .02))]
    for i, (x, y) in enumerate(((-10.4, -6.9), (-2.1, -6.9), (5.8, -6.9), (11, -6.9), (2.1, 6.95))): o += [heap(st, .52, .52, 90 + i * 3 + j, fine=True).mv(x + .55 * (j % 2), y + .12, .18) for j in range(2)]
    o += [boxes([[x, -4.45, .18 + .24]], [[.34, .34, .48]], .02, 'plastic', tc(st, c, ROSE)) for x, c in ((-9.2, '#a03a34'), (-1.4, '#3f5f7a'), (6.6, '#a03a34'))]
    bd = [beams([(x, -7.2, ze + .1) for x in (-3.8, 3.8)], [(x, -7.2, ze + 1.75) for x in (-3.8, 3.8)], .09 * k, .09 * k, 0, 'metal', stl), bars([(-4.3, ze + .55, 4.3, ze + 1.65)], -7.30, .10, .012 * st.bev, 'metal', tc(st, '#24584a', PLUM)), bars([(-4.4, ze + .47, 4.4, ze + .55), (-4.4, ze + 1.65, 4.4, ze + 1.73), (-4.4, ze + .55, -4.3, ze + 1.65), (4.3, ze + .55, 4.4, ze + 1.65)], -7.32, .14, .01, 'metal', tc(st, '#c9b27a', GOLD)), text(st, 'sanpakhoi', .66, .05, 'metal', tc(st, '#f5f0df', CREAM, '#8d8872')).mv(0, -7.30, ze + .78)]; bd = join(bd); o.append(bd.mv(0, 0, -ze - .5).rot('y', st.pick(0, 1.6, 0)).mv(0, 0, ze + .5 - st.pick(0, .12, 0)))
    o += [at(sign(st, i, 1.9, .48, .05).rot('y', st.pick(0, g.normal() * 5, 0)), x, -2.7, zi - .28) for i, x in ((15, -8), (6, -2.5), (14, 3), (41, 8.4))]; o.append(sag(st, join(up), bw, .24, 2.9, 3.6, -L / 2, 5))
    if Hh: o += [vines(st, 20, 2.4, 13, 3, True, size=.55).mv(-10, -7.55, ze - 2.0), vines(st, 1.0, 3.0, 4, 4, size=.45).mv(-L / 2 - .3, -6.6, .18), weeds(st, np.c_[g.random(90) * (L + .4) - L / 2 - .2, np.where(g.random(90) < .5, -1, 1) * (D / 2 + .15 + .15 * g.random(90)), np.full(90, .02)], 5, .5)]
    return join(o)
@asset('SanPaKhoi_WoodShops', 'San Pa Khoi', 'เรือนแถวไม้สันป่าข่อย')
def woodshops(st):
    """row of four old timber shophouses: folding board doors, balcony with fretwork, long tiled roof"""
    g = RNG(31); S = st.k == 'S'; Hh = st.k == 'H'; o = []; w, D = 4.1, 8.; W = 4 * w; f1, H = 3.3, 6.1; wd = 'teak'; tone = [tc(st, c, s) for c, s in (('#a98468', CREAM), ('#8f7a66', TEAL), ('#b08f63', PEACH), ('#9a7f73', CORAL))]; dk = tc(st, '#6f543f', PLUM); k = st.pick(1, 1, 1.6)
    o.append(boxes([[0, -.45, .12]], [[W + .3, D + 1.9, .24]], .02 * st.bev, 'concrete'))
    for u in range(4):
        x0 = -W / 2 + u * w; t = tone[u]; q = []; op = [st.pick(3, 0, 2), st.pick(5, 2, 3), st.pick(0, 0, 0), st.pick(4, 3, 3)][u]; n = 7 if not S else 5; dw = (w - .34) / n; X = .17 + np.arange(n) * dw
        q += [boxes([[.08, .06, H / 2], [w - .08, .06, H / 2]], [[.16 * k, .16 * k, H - .24]], .012 * st.bev, wd, dk), beams([(0, .06, f1 - .1), (0, .06, 2.62)], [(w, .06, f1 - .1), (w, .06, 2.62)], .12 * k, .18, .01 * st.bev, wd, dk)]; q.append(bars([(.17 + i * .19 * k, 2.72, .17 + i * .19 * k + .05 * k, f1 - .19) for i in range(int((w - .34) / .19 / k))], .03, .05, 0, wd, t * .9)); q.append(quads(rq([(.17, 2.7, w - .17, f1 - .19)], .12), 'plaster', None, (.06, .06, .06)))
        a = (n - op) // 2 if u % 2 else 0
        for i in range(n):                                                     # closed leaves in line, the open ones folded against the jamb
            if not (a <= i < a + op): q.append(plk(st, dw - .012, 2.52, t, u * 9 + i, wd).rot('z', g.normal() * st.pick(.3, 3, 0)).mv(X[i], .08, .0) if not (Hh and g.random() < .12) else Part())
        for i in range(op): s_ = -1 if i < op / 2 else 1; q.append(plk(st, dw - .012, 2.52, t * .95, u * 9 + i + 30, wd).rot('z', -84 + 8 * (i % 2)).mv((X[a] + .02 + .045 * i if s_ < 0 else X[min(a + op, n - 1)] + (dw if a + op >= n else 0) - .05 * (op - i)), .06, .0))
        if op: q.append(shop(st, w - .3, 2.6, 3.0, u + 3, True, stock=not Hh or u == 1).mv(.15, .22, .001))
        elif Hh: q.append(rooms([(.15, .001, w - .15, 2.62)], .22, 2.4, (.07, .07, .07)))
        z = f1 + .02; hs = [(.55, z + .78, 1.45, z + 2.15), (w - 1.45, z + .78, w - .55, z + 2.15)] if u % 2 == 0 else [(w / 2 - .5, z + .02, w / 2 + .5, z + 2.2)]
        q.append(wall(st, w, H - z, hs, 'plaster', .05, (.10, .10, .10), z0=z, dirt=0, bottom=True).mv(0, .16, 0)); bh = .19 * st.pick(1, 1, 1.7); m_ = int((H - z) / bh); bh = (H - z) / m_; B = []
        for r in range(m_):
            z0 = z + r * bh; c = [(0.08, w - .08)]
            for a_, b_, c_, d_ in hs: c = [(p, min(e, a_ - .06)) for p, e in c if p < a_ - .06] + [(max(p, c_ + .06), e) for p, e in c if e > c_ + .06] if z0 + bh > b_ - .05 and z0 < d_ + .05 else c
            B += [(p, z0, e, z0 + bh + .025) for p, e in c if e - p > .05 and g.random() > st.pick(0, .035, 0)]
        B = np.array(B); q.append(boxes(np.c_[(B[:, 0] + B[:, 2]) / 2, np.full(len(B), .13), (B[:, 1] + B[:, 3]) / 2], np.c_[B[:, 2] - B[:, 0], np.full(len(B), .024 * k), B[:, 3] - B[:, 1]], 0 if not S else .012, wd, _t(t, len(B)) * st.tints(len(B), st.pick(.10, .14, .05), .02), rots('x', np.full(len(B), 6.)) @ rots('y', g.normal(size=len(B)) * st.pick(0, .35, 0))))
        fr = .07 * k; q.append(bars([(a_ - fr, b_ - fr, c_ + fr, b_) for a_, b_, c_, d_ in hs] + [(a_ - fr, d_, c_ + fr, d_ + fr) for a_, b_, c_, d_ in hs] + [(a_ - fr, b_, a_, d_) for a_, b_, c_, d_ in hs] + [(c_, b_, c_ + fr, d_) for a_, b_, c_, d_ in hs], .08, .07, .005 * st.bev, wd, dk)); q.append(quads(rq(hs, .15), 'cityroom', cuv([T.cell(g.choice(T.ROOM['curtain'] if not Hh else T.ROOM['dark'])) for _ in hs]))); q.append(shutters(st, hs, .07, tc(st, ('#5d7f78', '#7a5540')[u % 2], (CORAL, PLUM)[u % 2]), wd, 2, u, .72, slats=u % 2 == 0))
        if u in ((0,), (2,), (0, 1, 3))['NHS'.index(st.k)]: q.append(quads(rq([(hs[0][0] + .06, hs[0][1] + .1, hs[0][2] - .06, hs[0][3] - .1)], .135), 'cityroom', cuv([T.cell(T.ROOM['lit'][0])]), (1.2, 1.1, 1.0) if not Hh else (1.2, .9, .5))); q.append(balls([((hs[0][0] + hs[0][2]) / 2, .10, hs[0][3] - .35)], .06 * k, (1, 1, 1), 'glow'))
        q.append(fret(st, w - .32, .42, .04, wd, .21, None).tint(dk * 1.2).mv(w / 2, -1.12, H - .42)); q.append(ac(st, u).mv(w - .7, .0, f1 + .1)) if u == 3 and not Hh else None
        q.append(sign(st, [21, 2, 10, 8][u], 2.3, .58, .06).rot('y', st.pick(0, g.normal() * 4, 0)).mv(w / 2, -1.22, f1 - .42)) if u != 2 else None; o.append(join(q).mv(x0, -D / 2, .24))
    yb = -D / 2 - 1.2; zb = f1 + .24; o.append(deck(st, -W / 2, yb, W / 2, -D / 2 + .05, zb + .02, .15, 'y', wd, 3, .035, dk * 1.3)); xs = np.linspace(-W / 2 + .08, W / 2 - .08, 9); xx = np.linspace(-W / 2, W / 2, 17); o.append(beams([(x, yb, zb - .10) for x in xs], [(x, -D / 2 + .1, zb - .10) for x in xs], .08, .14, .006, wd, dk)); o.append(beams([(a, yb + .06, zb - .08) for a in xx[:-1]] + [(a, yb + .08, H + .16) for a in xx[:-1]], [(a, yb + .06, zb - .08) for a in xx[1:]] + [(a, yb + .08, H + .16) for a in xx[1:]], .10 * k, .18, 0, wd, dk)); X = xs[::2]; o.append(boxes([[x, yb + .08, (zb + H) / 2 + .1] for x in X], [[.11 * k, .11 * k, H - zb + .1]], .01 * st.bev, wd, dk)); o.append(beams([(x, -D / 2 + .05, zb - 1.0) for x in X], [(x, yb + .15, zb - .16) for x in X], .09 * k, .10 * k, .008, wd, dk))
    for i in range(4): a, b = X[i], X[i + 1]; o.append(rail(st, (a, yb + .08, zb + .02), (b, yb + .08, zb + .02), .92, ('bar', 'mesh', 'flat', 'bar')[i], wd, dk * 1.2, gap=.13, top=(.08, .06), post=2.1)); o += [pot(st, .13, .22, i * 5 + j, .6).mv(a + .5 + j * .5, yb + .34, zb + .02) for j in range(int(g.integers(1, 4)))]
    for s in (0, 1): o.append(edge(wall(st, D, H + .1, (), 'plaster', tint=tone[s * 3] * .85 if S else tc(st, '#c9bca6'), seed=s, z0=.0), *(((W / 2 - .02, -D / 2 + .1), (W / 2 - .02, D / 2)) if s else ((-W / 2 + .02, D / 2), (-W / 2 + .02, -D / 2 + .1))), .24))
    hb = [(u * w + .4, 0, u * w + 1.25, 2.05) for u in range(4)] + [(u * w + 1.8, 1.0, u * w + 2.8, 2.1) for u in range(4)] + [(u * w + 1.4, f1 + .9, u * w + 2.6, f1 + 2.1) for u in range(4)]; o.append(edge(wall(st, W, H + .1, hb, 'plaster', .1, tc(st, '#c2b6a0', PEACH), seed=5) + join([plk(st, .85, 2.05, dk, i).mv(h[0], .08, 0) for i, h in enumerate(hb[:4])]) + wins(st, hb[4:], .06, 2, seed=7, tint=dk, m=wd) + pipe(st, w, 0, H) + pipe(st, 3 * w, 0, H), (W / 2, D / 2), (-W / 2, D / 2), .24))
    rt = st.pick((.80, .74, .72), (1, 1, 1), (1, 1, 1)); E = H + .16; hr = st.pick(3.0, 3.0, 3.9); R = gab(st, D / 2 + 1.55, -W / 2 - .45, W / 2 + .45, E + hr, E - .1, 'rooftile', rt, .10 if not S else .55, 'teakdark', None, None, bw=st.pick(.22, .22, .34), seed=3).rot('z', 90); o.append(R); r = np.linspace(-W / 2, W / 2, 21); o.append(beams([(x, -D / 2 - 1.45, E - st.pick(.175, .175, .12)) for x in r], [(x, -D / 2 + .2, E + st.pick(-.175, -.175, .35)) for x in r], .05 * k, .09, 0, wd, dk)) if st.lod < 2 else None
    o += [meter(st, -W / 2 + w * i, 2.35, 2).mv(0, -D / 2 - .02, 0) for i in (1, 3)] + [cable(st, W, zb - .25, 3, 3, .12, 0).mv(-W / 2, yb - .02, 0)] + [redlamp(st, .35, True).mv(-W / 2 + (u + .5) * w, -D / 2 - .7, zb - .1) for u in (0, 1, 3)]; p = sag(st, join(o), w, .22, 2.8, 6.5, -W / 2, 8)
    if Hh: p = p.map(lambda v: v + np.c_[.022 * v[:, 2] * np.sin(v[:, 0] * .2 + 1), 0 * v[:, 0], 0 * v[:, 0]]) + join([vines(st, 4, 6, 6, 3, size=.5).mv(-W / 2, yb - .02, 0), vines(st, W, 2.0, 13, 4, True, size=.5).mv(-W / 2, -D / 2 - 1.6, E - 1.9), weeds(st, np.c_[g.random(50) * W - W / 2, -D / 2 - 1.5 - .3 * g.random(50), np.zeros(50)], 5, .5)])
    return p.mv(0, .4, 0)
# ------------------------------------------------------------------ public buildings of the old town
def ngab(st, w, h, d, m, tint, y=0., z=0.):
    """triangular pediment, front at y"""
    return prism([(-w / 2, 0), (w / 2, 0), (0, h)], d, .02 * st.bev, m).tint(tint).mv(0, y + d / 2, z)
def finial(st, h=1.2, m='gilt'): k = st.pick(1, 1, 1.5); return lathe([(.16 * k, 0), (.20 * k, h * .06), (.10 * k, h * .14), (.17 * k, h * .26), (.12 * k, h * .38), (.06 * k, h * .48), (.075 * k, h * .55), (.03 * k, h * .66), (.004, h)], st.n(14, 8), m, cap=False)
@asset('ThreeKingsHall', 'City', 'หอศิลปวัฒนธรรมเมืองเชียงใหม่', plump=.04)
def kingshall(st):
    """provincial hall of 1924: white, two storeys, arcade below, shutters above, pediment in the middle, hipped tile roof"""
    g = RNG(33); S = st.k == 'S'; Hh = st.k == 'H'; o = []; W, D = 46., 13.; z0, f1, f2 = .8, 4.7, 4.3; E = z0 + f1 + f2; wh = tc(st, '#ebe6da', CREAM); tr = tc(st, '#f4f1e8', PEACH); br = tc(st, '#5f4030', PLUM); n = st.pick(13, 13, 9); bw = W / n; cw, cd = st.pick(3, 3, 3) * bw, 2.6; rt = st.pick((.84, .72, .66), (1, 1, 1), (1, 1, 1)); lw = 1
    o.append(block(st, rectp(-W / 2 - .3, -D / 2 - .3, W / 2 + .3, D / 2 + .3), 0, z0, 'limewash', wh * .90, capm='paver'))
    def front(L, k, x_open=None, veranda=True, sd=0, dr=()):                   # k bays: arcade below, window above, pilasters, bands
        b = L / k; ah = [(i * b + b * .20, 0, (i + 1) * b - b * .20, 3.7) for i in range(k)]; uh = [(i * b + b / 2 - .62 * st.pick(1, 1, 1.3), f1 + .95, i * b + b / 2 + .62 * st.pick(1, 1, 1.3), f1 + 3.2) for i in range(k)]; q = [wall(st, L, f1 + f2, ah + uh, 'limewash', .42, wh, seed=sd), arch(st, ah, None, .42, 'limewash', wh, True, .20, .07, None, tr, True)]
        if S: q.append(arch(st, uh, None, .42, 'limewash', wh, True, .18, .08, None, tr))
        q.append(wins(st, uh, .20, 2, (.7,), tint=br, m='teakdark' if not S else 'metal', seed=sd, kind='office', glow='glow', lit=([k // 2] if sd == 1 else []) if Hh else [int(g.integers(k))] if not S else [int(i) for i in g.choice(k, max(1, k // 2), False)])); q.append(shutters(st, [(a, b_, c, d - (.62 if S else 0)) for a, b_, c, d in uh], -.0, br, 'paint', seed=sd, op=.8)); q.append(sills(st, uh, 'limewash', tr, out=.12, t=.09, lintel=not S))
        X = np.arange(k + 1) * b; q.append(boxes(np.c_[X, 0 * X - .07, 0 * X + (f1 + f2) / 2], [[.42 * st.pick(1, 1, 1.3), .22, f1 + f2]], .03 * st.bev, 'limewash', wh, grain=0)); q.append(boxes(np.r_[np.c_[X, 0 * X - .10, 0 * X + f1 - .30], np.c_[X, 0 * X - .10, 0 * X + f1 + f2 - .55], np.c_[X, 0 * X - .10, 0 * X + .22]], [[.56 * st.pick(1, 1, 1.3), .30, .22]] * (2 * k + 2) + [[.56 * st.pick(1, 1, 1.3), .32, .44]] * (k + 1), .03 * st.bev, 'limewash', tr, grain=0))
        q.append(inner(st, L, f1 - .2, ah, None, 'limewash', wh * .95, .42))
        if veranda and st.k != 'S' and sd in (1, 2): q.append(quads([[(.06, .40, 0), (.06, 2.34, 0), (.06, 2.34, f1 - .2), (.06, .40, f1 - .2)], [(L - .06, 2.34, 0), (L - .06, .40, 0), (L - .06, .40, f1 - .2), (L - .06, 2.34, f1 - .2)]], 'limewash', None, wh * .9))
        if veranda:
            hd = [(i * b + b / 2 - .7, 0, i * b + b / 2 + .7, 2.7) for i in range(k)]; in_ = wall(st, L, f1 - .2, hd, 'limewash', .16, wh * .93, seed=sd + 7) + bars([(a, 0, (a + c) / 2 - .01, e) for a, _, c, e in hd] + [((a + c) / 2 + .01, 0, c, e) for a, _, c, e in hd], .06, .05, .006, st.pick('teak', 'teakdark', 'paint'), br * st.pick(1.35, 1.3, 1.3)) + bars([(a + .12 + j * .7, .25, a + .58 + j * .7, 1.2) for a, *_ in hd for j in (0, 1)] + [(a + .12 + j * .7, 1.35, a + .58 + j * .7, 2.5) for a, *_ in hd for j in (0, 1)], .035, .03, .006, st.pick('teak', 'teakdark', 'paint'), br * st.pick(1.7, .85, .85)); q.append(in_.mv(0, 2.3, 0)); q.append(quads([[(0, .4, .003), (L, .4, .003), (L, 2.4, .003), (0, 2.4, .003)]], 'cementtile' if False else 'cityterrazzo', None, tc(st, '#d9b8a0', PEACH))); q.append(quads([[(0, .3, f1 - .22), (0, 2.4, f1 - .22), (L, 2.4, f1 - .22), (L, .3, f1 - .22)]], 'paint', None, wh * .8)); q += [fluor(st, 1.0, True).mv((i + .5) * b, 1.3, f1 - .22) for i in range(0, k, 2)]
        return join(q)
    sw = (W - cw) / 2; ns = (n - 3) // 2; o.append(edge(front(sw, ns, sd=1), (-W / 2, -D / 2), (-cw / 2, -D / 2), z0)); o.append(edge(front(sw, ns, sd=2), (cw / 2, -D / 2), (W / 2, -D / 2), z0)); C = rectp(-cw / 2, -D / 2 - cd, cw / 2, -D / 2); o.append(block(st, off(C, .3), 0, z0, 'limewash', wh * .95, capm='paver')); o.append(edge(front(cw, 3, sd=5), C[0], C[1], z0)); o += [edge(front(cd, 1, sd=6 + i, veranda=False), C[i], C[i + 1], z0) for i in (1, 3) if i < 3] + [edge(front(cd, 1, sd=9, veranda=False), C[3], C[0], z0)]
    hs = [(1.5 + i * 3.0, f1 + .95, 2.7 + i * 3.0, f1 + 3.2) for i in range(4)] + [(1.5 + i * 3., .9, 2.7 + i * 3., 3.3) for i in range(4)]
    hs_ = hs
    for s in (1, 3): j_ = 4 + (s == 3) * 3; hs = hs_ if S else [h for i, h in enumerate(hs_) if i != j_]; bl = hs_[j_]; o.append(edge(bars([(bl[0], bl[1], (bl[0] + bl[2]) / 2 - .01, bl[3]), ((bl[0] + bl[2]) / 2 + .01, bl[1], bl[2], bl[3])], -.045, .05, .008, 'paint', br) + bars([(x_ + .07, z_, x_ + .53, z_ + .05) for x_ in (bl[0], (bl[0] + bl[2]) / 2 + .01) for z_ in np.arange(bl[1] + .12, bl[3] - .1, .11)], -.058, .02, 0, 'paint', br * 1.15) + sills(st, [bl], 'limewash', tr, lintel=True), *[rectp(-W / 2, -D / 2, W / 2, D / 2)[i % 4] for i in (s, s + 1)], z0)) if not S else None; a, b = rectp(-W / 2, -D / 2, W / 2, D / 2)[s], rectp(-W / 2, -D / 2, W / 2, D / 2)[(s + 1) % 4]; o.append(edge(wall(st, D, f1 + f2, hs, 'limewash', .3, wh, seed=s) + wins(st, hs, .18, 2, (.7,), tint=br, seed=s + 9) + shutters(st, hs, 0, br, 'paint', seed=s) + sills(st, hs, 'limewash', tr, lintel=True) + pipe(st, .5, 0, 8.6), a, b, z0))
    k = 15; hb = [(1.0 + i * 3.0, f1 + .95, 2.2 + i * 3., f1 + 3.2) for i in range(k)] + [(1.0 + i * 3.0, .9 if i % 5 != 2 else 0, 2.2 + i * 3., 3.2 if i % 5 != 2 else 2.6) for i in range(k)]; o.append(edge(wall(st, W, f1 + f2, hb, 'limewash', .3, wh, seed=20) + wins(st, hb, .18, 2, (.7,), tint=br, seed=21) + shutters(st, hb[:k], 0, br, 'paint', seed=22) + sills(st, hb[:k], 'limewash', tr, lintel=True) + join([pipe(st, x, 0, 8.6) for x in (.5, 15, 31, 45.5)]), (W / 2, D / 2), (-W / 2, D / 2), z0))
    B_ = ar((-W / 2, -D / 2), (-cw / 2, -D / 2), (-cw / 2, -D / 2 - cd), (cw / 2, -D / 2 - cd), (cw / 2, -D / 2), (W / 2, -D / 2), (W / 2, D / 2), (-W / 2, D / 2))
    for z, e in ((z0 + f1 - .10, .26), (E - .42, .46)): o.append(ring(st, B_, [(-.02, z), (e * .4, z + .04), (e * .4, z + .14), (e * .8, z + .22), (e, z + .26), (e, z + .38), (-.02, z + .44)], 'limewash', .012, .015, 2.4, tr, .8))
    # roofs: main hip, cross roof behind the pediment
    H = E + st.pick(4.6, 4.6, 6.2); rf = [hip(st, W / 2 + .95, D / 2 + .95, E - .05, H, tint=rt, bow=st.pick(.06, .06, .5), rl=W / 2 - D / 2 + 1.2, seed=3, eave=.20, wood='teakdark' if not S else 'paint', kick=0)]; pz = E + .12; ph = st.pick(2.9, 2.9, 4.0); rf.append(gab(st, cw / 2 + .75, -D / 2 - cd - .30, -1.0, pz + ph + .28, pz + .05, tint=rt, bow=0 if not S else .3, wood='limewash', wt=tr, fin=None, board=False, bw=.30, seed=6, face=False, soffit=False)); rf += [hip(st, 1.0, .9, z_, z_ + .8, tint=rt, rl=.15, seed=9 + i).mv(x, -D / 2 + 2.3, 0) + boxes([[x, -D / 2 + 2.5, z_ - .3]], [[1.3, 1.3, .8]], .02, 'teakdark') for i, (x, z_) in enumerate(((-13, E + 2.0), (13, E + 2.0)))]
    pd = [ngab(st, cw + .7, ph, .35, 'limewash', wh, -D / 2 - cd - .06, pz), ledge(st, [(0, pz - .10), (.35, pz), (.35, pz + .16), (0, pz + .22)], -cw / 2 - .5, cw / 2 + .5, 'limewash', tr, .02).mv(0, -D / 2 - cd, 0)]; a = math.atan2(ph, cw / 2 + .35)
    for s in (-1, 1): pd.append(beams([(s * (cw / 2 + .55), -D / 2 - cd - .20, pz + .10)], [(0, -D / 2 - cd - .20, pz + ph + .22)], .42, .24 * st.pick(1, 1, 1.5), .03 * st.bev, 'limewash', tr))
    r = st.pick(.72, .72, 1.0); pd.append(lathe([(r, 0), (r, .10), (r * .84, .13), (r * .80, .06), (.01, .06)], st.n(28), 'limewash', cap=False).tint(tr).rot('x', 90).mv(0, -D / 2 - cd - .06, pz + ph * .40)); pd.append(lathe([(r * .55, .06), (r * .40, .14), (.01, .16)], st.n(20), 'gilt', cap=False).rot('x', 90).mv(0, -D / 2 - cd - .06, pz + ph * .40)); o.append(join(pd)); o.append(sag(st, join(rf), 9.2, .25, E, H, -W / 2, 6)); o.append(flag(st, 5.0, None, 2, 1.8, 1.1).mv(0, -D / 2 - cd + 1.2, pz + ph - .4)); by = -D / 2 - cd; o.append(bars([(-cw * .43, z0 + f1 - 1.02, cw * .43, z0 + f1 - .42)], by - .26, .06, .01, 'metal', br)); o.append(text(st, 'arts', .33 * st.pick(1, 1, 1.15), .04, 'metal', tc(st, '#e8cf92', GOLD, '#8f8258')).mv(0, by - .26, z0 + f1 - .89))
    o.append(boxes([[0, by - .55, z0 + f1 + .22]], [[cw * .5, 1.1, .20]], .03 * st.bev, 'limewash', tr, grain=0)); o += [boxes([[x, by - .45, z0 + f1 - .15]], [[.28, .8, .5]], .05 * st.bev, 'limewash', tr, grain=0) for x in (-cw * .2, cw * .2)]; q = [(-cw * .25 + .1, by - .1), (-cw * .25 + .1, by - 1.0), (cw * .25 - .1, by - 1.0), (cw * .25 - .1, by - .1)]; o += [baluster(st, (*a_, z0 + f1 + .32), (*b_, z0 + f1 + .32), .85, 'limewash', tr) for a_, b_ in zip(q[:-1], q[1:])]
    o.append(stairs(st, cw * .72, z0, 1.7, 'limewash', 5, wh).mv(0, by - 2.0, 0)); o += [boxes([[s * cw * .40, by - 1.15, .45]], [[.6, 1.7, .9]], .04 * st.bev, 'limewash', wh, grain=0) + pot(st, .34, .55, 3 + s, 1.0, 'concrete').mv(s * cw * .40, by - 1.4, .9) for s in (-1, 1)]; X = [x for x in np.arange(-W / 2 + 1.4, W / 2, bw) if abs(x) > cw / 2 + .8]; o += [bush(st, bw * .82, .8, .7, i, (0, 0, 1) if not Hh else (0, 1, 3), .36, 1. if not Hh else .6, box_=not Hh).mv(x, -D / 2 - .9, 0) for i, x in enumerate(X)]
    if Hh: o += [vines(st, sw, 8, 9, 3, size=.75).mv(-W / 2, -D / 2 - .15, 0), vines(st, 8, 6, 5, 4, size=.7).mv(9, -D / 2 - .15, 0), vines(st, 9, 3, 5, 5, True, size=.6).mv(cw / 2, -D / 2 - .5, E - 2.6), weeds(st, np.c_[g.random(120) * 48 - 24, -D / 2 - .6 - g.random(120) ** 3 * 2.4, np.zeros(120)], 6, .6)]
    return join(o).mv(0, 1.6, 0)
def pyr(st, a, z, n, h, k=.62, tint=(1, 1, 1), wood='teakdark', seed=0, fin=1.8, body='limewash', bt=None):
    """tower roof of n hipped tiers that get smaller, with a finial"""
    o = []
    for i in range(n): s = k ** i; r = a * s; o.append(hip(st, r, r, z, z + h * s * (1 if i < n - 1 else 1.35), tint=tint, bow=st.pick(.34, .34, .62), rl=.04, seed=seed + i, eave=.12, wood=wood, soffit=wood)); q = r * k * .72; zb, zt = z + h * s * .39, z + h * s * (1.09 if st.k == 'S' else .86) - (0 if st.k == 'S' else .09); o.append(boxes([[0, 0, (zb + zt) / 2]], [[q * 2, q * 2, zt - zb]], .03 * st.bev, body, bt, grain=0)) if i < n - 1 else None; z += h * s * .86
    o.append(finial(st, fin).mv(0, 0, z + h * k ** (n - 1) * .40)); return join(o)
def tframe(st, w, z0, z1, tint):
    """timber framing of a gable triangle, half width w at z0, tip at z1: sill, rails, posts, slanted braces"""
    h = z1 - z0; hw = lambda z: w * (1 - (z - z0) / h); A, B = [], []; Z = [z0 + .10, z0 + h * .30, z0 + h * .56]
    for z in Z: A.append((-hw(z) + .05, -.03, z)); B.append((hw(z) - .05, -.03, z))
    for x in np.linspace(-w, w, 9)[1:-1]: A.append((x, -.03, z0)); B.append((x, -.03, z0 + h * (1 - abs(x) / w) - .05))
    X = np.linspace(-w, w, 9)
    for s in (-1, 1): A += [(s * X[7], -.025, Z[0]), (s * X[5], -.025, Z[1]), (0, -.025, Z[1])]; B += [(s * X[6], -.025, Z[1]), (s * X[6] * .98, -.025, Z[0]), (s * X[5], -.025, Z[2])]
    return beams(A, B, .11, .10, .01, 'paint', tint)
@asset('RailwayStation', 'City', 'สถานีรถไฟเชียงใหม่', plump=.03)
def station(st):
    """long low hall with a porch of arches, square clock tower with a tiered spire, steep half-timbered gable at the other end"""
    g = RNG(35); S = st.k == 'S'; Hh = st.k == 'H'; o = []; cr = tc(st, '#e6d6ae', CREAM); rd = tc(st, '#8a3a30', PLUM); tr = tc(st, '#f2ead6', PEACH); rt = st.pick((.96, .74, .64), (1, 1, 1), (1, 1, 1)); W, D, h = 34., 11., 5.0; wood = 'teakdark'
    x0, x1 = -W / 2 + 4, W / 2; L = x1 - x0; cx = (x0 + x1) / 2; o.append(block(st, rectp(-W / 2 - 4.5, -D / 2 - 3.2, W / 2 + 7.5, D / 2 + 1.), 0, .3, 'concrete', capm='cityterrazzo', cap=True)); n = st.pick(9, 9, 6); b = L / n; hs = [(i * b + .45, 0, (i + 1) * b - .45, 3.6) for i in range(n)]
    fr = wall(st, L, h, hs, 'limewash', .40, cr, seed=1) + arch(st, hs, st.pick(1.0, 1.0, None), .40, 'limewash', cr, True, .16 * st.pick(1, 1, 1.5), .06, 'paint', rd) + ledge(st, [(0, h - .7), (.10, h - .66), (.10, h - .42), (0, h - .38)], 0, L, 'paint', rd, ends=False) + boxes([[i * b, -.08, .45] for i in range(n + 1)], [[.92, .24, .9]], .03 * st.bev, 'limewash', cr * .92, grain=0) + inner(st, L, h - .28, hs, 1.0, 'limewash', cr * .95, .40); o.append(edge(fr, (x0, -D / 2 - 2.6), (x1, -D / 2 - 2.6), .3))
    hd = [(i * b + .5, 0 if i % 2 else .9, (i + 1) * b - .5, 2.9) for i in range(n)]; o.append(edge(wall(st, L, h + 1.5, hd, 'limewash', .2, cr * .97, seed=2) + wins(st, hd, .10, 3, (.72,), tint=tc(st, '#7a5a40', PLUM), m='teak' if not S else 'metal', seed=3, kind='office', lit=(1, 5) if not Hh else (3,), glow=glows(st)) + sills(st, [q for q in hd if q[1] > 0], 'limewash', tr) + sign(st, 33, 1.6, .4, .08).mv(b * 1.5, -.02, 3.4) + sign(st, 44, 3.0, .75, .10).mv(b * (n // 2 + .5), -.02, 3.6) + sign(st, 40, 1.6, .4, .08).mv(b * 3.5, -.02, 3.4), (x0, -D / 2), (x1, -D / 2), .3)); o.append(quads([[(x0, -D / 2 - 2.6, h - .3), (x0, -D / 2, h - .3), (x1, -D / 2, h - .3), (x1, -D / 2 - 2.6, h - .3)]], wood)); o += [fluor(st, 1.3, i % 3 != 2).mv(x0 + (i + .5) * b, -D / 2 - 1.3, h - .3) for i in range(n)] + [bench(st, 11 + i).mv(x0 + (i * 2 + 1.0) * b, -D / 2 - .5, .3) for i in range(n // 2)]
    hb = [(1.2 + i * 3.6, .9 if i % 3 else 0, 3.2 + i * 3.6, 2.9) for i in range(8)]; o.append(edge(wall(st, L, h, hb, 'limewash', .2, cr, seed=5) + wins(st, hb, .1, 3, (.7,), seed=6, tint=tc(st, '#7a5a40', PLUM)) + pipe(st, .4, 0, h) + pipe(st, L * .5, 0, h), (x1, D / 2), (x0, D / 2), .3))
    ry = 2.6; R = gab(st, D / 2 + ry + 1.1, x0 - .4, x1 + .4, h + st.pick(6.2, 6.2, 7.6), h - .25, 'rooftile', rt, .16, wood, None, None, board=False, seed=3, split=.62).rot('z', 90).mv(0, -ry / 2, .3); rf = [R]
    for i, x in enumerate((cx - 7.5, cx + 7.5) if not S else (cx - 6.5, cx + 6.5)): rf.append(gab(st, 1.9 * st.pick(1, 1, 1.3), -D / 2 - ry - .3, -1.5, h + st.pick(3.6, 3.6, 4.6), h + 1.35, tint=rt, bow=.25, wood=wood, seed=8 + i, face=False, soffit=False).mv(x, 0, .3)); rf.append(boxes([[x, -D / 2 - .6, h + 1.6]], [[2.9, 3.0, 1.2]], .02, 'limewash', cr) if S else boxes([[x, -D / 2 - .6, h + 1.33], [x, -D / 2 - .606, h + 1.6]], [[2.9, 3.0, .66], [1.9, 3.0, 1.2]], .02, 'limewash', cr)); rf.append(wins(st, [(-.8, h + 1.35, .8, h + 2.1)], -.02, 3, tint=rd, seed=i, lit=(0,) if S else ()).mv(x, -D / 2 - 2.1, 0))
    o.append(sag(st, join(rf), 5.0, .25, h, h + 5, x0, 4)); sg = [bars([(-5.6, 0, 5.6, 1.15)], -.14, .14, .02 * st.bev, 'metal', tc(st, '#1f5f46', ROSE)), text(st, 'station', .70, .06, 'metal', tc(st, '#f2ead0', CREAM, '#8d8a72')).mv(0, -.14, .24), beams([(x, .1, -.6) for x in (-4.6, 0, 4.6)], [(x, .1, 1.0) for x in (-4.6, 0, 4.6)], .08, .08, 0, 'metal', (.35, .35, .33))]; o.append(join(sg).rot('y', st.pick(0, 1.2, 0)).mv(cx, -D / 2 - ry - .75, h + .45))
    # clock tower
    tx, ty, tw, th = -W / 2 - .2, -D / 2 - .2, st.pick(2.5, 2.5, 2.9), st.pick(12.6, 12.6, 11.4); P = rectp(-tw, -tw, tw, tw); q = [ring(st, P, [(.25, 0), (.25, .9), (0, 1.1), (0, th - .3), (.12, th - .25), (.12, th)] if not S else [(.7, 0), (.45, 1.2), (.05, 3.4), (0, th - 2), (.35, th - .2), (.35, th)], 'limewash', .05, st.pick(.03, .03, .25), 1.6, cr, 1.3, 9)]
    for i in range(4):
        f = [bars([(-tw + .02, z, tw - .02, z + .16) for z in (4.2, 7.6, 10.9 if not S else 9.9)], -.10 if not S else -.24, .16 if not S else .4, .02 * st.bev, 'paint', rd)]; f.append(clock(st, 1.0 * st.pick(1, 1, 1.3), 10, 9, rim=rd).mv(0, -.03 if not S else -.12, 9.25 if not S else 8.5)); hw = [(-.5, 5.0, .5, 6.7)]; f += [wins(st, hw, -.06, 2, (.7,), tint=rd, seed=i, lit=(0,) if (i == 0 and not S) or S else (), glow=glows(st)), bars([(-.66, 4.86, .66, 5.0), (-.66, 6.7, .66, 6.84), (-.66, 5.0, -.5, 6.7), (.5, 5.0, .66, 6.7)], -.12, .14, .015 * st.bev, 'limewash', tr)]
        if i == 0: f += [bars([(-.75, .3, .75, 2.9)], -.04, .06, .01, 'teakdark'), bars([(-.95, .3, -.75, 3.1), (.75, .3, .95, 3.1), (-.75, 2.9, .75, 3.1)], -.14, .16, .02 * st.bev, 'limewash', tr), bars([(-.68, .4, -.02, 2.82), (.02, .4, .68, 2.82)], -.08, .05, .01, 'teak')]
        q.append(join(f).mv(0, -tw, 0).rot('z', i * 90))
    bl = off(P, st.pick(.75, .75, 1.0)); q.append(ring(st, bl, [(-.8, th), (0, th + .1), (0, th + .32), (-.3, th + .32)], 'limewash', .05, .03 * st.bev, 3., tr)); q.append(slab(off(bl, -.28), th + .32, 'concrete')); q += [baluster(st, (*a, th + .3), (*b_, th + .3), .9, 'limewash', tr) for a, b_ in zip(off(bl, -.16), np.roll(off(bl, -.16), -1, 0))]; c = 1.75 * st.pick(1, 1, 1.2)
    for i in range(4): f = wall(st, 2 * c, 2.7, [(.5, .0, 2 * c - .5, 2.1)], 'limewash', .25, cr, x0=0, seed=i) + arch(st, [(.5, 0, 2 * c - .5, 2.1)], None, .25, 'limewash', cr, True, .12, .05, 'paint', rd) + inner(st, 2 * c, 2.7, [(.5, 0, 2 * c - .5, 2.1)], None, 'limewash', cr * .9, .25); q.append(f.mv(-c, -c, th + .32).rot('z', i * 90))
    q.append(boxes([[0, 0, th + 1.2]], [[1.7, 1.7, 1.8]], .02, 'plaster', (.10, .10, .10))); q.append(balls([(0, 0, th + 2.4)], .16, (1, 1, 1), glows(st))); q.append(pyr(st, c + .95, th + 2.95, 3, st.pick(1.7, 1.7, 2.1), .66, rt, wood, 4, 2.4, 'limewash', cr)); o.append(lean(st, join(q), .5, 5).mv(tx, ty, .0))
    # gabled block at the right with timber framing
    bx, bw, bd = W / 2 + 3.2, 4.0, D + 2.4; hh = 6.2; P = rectp(bx - bw, -D / 2 - 2.9, bx + bw, D / 2 + .3)
    for i in range(4): a, b_ = P[i], P[(i + 1) % 4]; L_ = np.linalg.norm(b_ - a); k = 2 if i % 2 == 0 else 4; ws = [((j + .5) * L_ / k - .8, .9, (j + .5) * L_ / k + .8, 2.8) for j in range(k)] + [((j + .5) * L_ / k - .7, 4.0, (j + .5) * L_ / k + .7, 5.5) for j in range(k)]; o.append(edge(wall(st, L_, hh, ws, 'limewash', .22, cr, seed=30 + i) + wins(st, ws, .12, 2, (.7,), tint=tc(st, '#7a5a40', PLUM), seed=31 + i, lit=(1,) if i == 0 and st.k != 'H' else ()) + sills(st, ws, 'limewash', tr) + bars([(0, 3.35, L_, 3.55)], -.05, .08, .01 * st.bev, 'paint', rd) + pipe(st, .3, 0, hh), a, b_, .3))
    Hg, Eg, Wg = hh + st.pick(7.2, 7.2, 8.4), hh - .3, bw + 1.0; r2 = [gab(st, Wg, P[0, 1] - .55, P[2, 1] + .55, Hg, Eg, tint=rt, bow=st.pick(.10, .10, .5), wood=wood, fin='kalae', board=False, bw=.30, seed=12, split=.6)]
    for yy, rz in ((P[0, 1], 0), (P[2, 1], 180)): r2.append((prism([(-bw, Eg + .2), (bw, Eg + .2), (bw * .52, Eg + (Hg - Eg) * .50), (0, Hg - .55), (-bw * .52, Eg + (Hg - Eg) * .50)], .2, 0, 'limewash').tint(cr * 1.05).mv(0, .1, 0) + tframe(st, bw, Eg + .22, Hg - .75, rd)).rot('z', rz).mv(0, yy, 0))
    o.append(sag(st, join(r2), 7, .2, Eg, Hg, -8, 3, 1).mv(bx, 0, .3)); o += [planter(st, 4.4, 1.0, .6, i, False, kind=(0, 2) if not Hh else (0, 1, 3)).mv(x, -D / 2 - 3.8, 0) for i, x in enumerate((-7, 0, 7))]; o.append(lamp(st, 4.2, 2).mv(-11.5, -D / 2 - 3.8, 0)); o.append(lamp(st, 4.2, 2).mv(12, -D / 2 - 3.8, 0))
    if Hh: o += [vines(st, L * .6, 5.5, 9, 3, size=.7).mv(x0, -D / 2 - 2.7, .2), vines(st, 5, 9, 5, 4, size=.7).mv(tx - 2.5, ty - tw - .1, 0), weeds(st, np.c_[g.random(110) * 44 - 21, -D / 2 - 3.4 - g.random(110) ** 3 * 1.8, np.zeros(110)], 6, .6)]
    return join(o).mv(-1.6, 1.0, 0)
def panels(st, x0, x1, z0, z1, n, m, tint):
    """row of raised frames on a wall"""
    w = (x1 - x0) / n; H = [(x0 + i * w + .10, z0, x0 + (i + 1) * w - .10, z1) for i in range(n)]; t = .06; return bars([v for a, b, c, e in H for v in ((a, b, c, b + t), (a, e - t, c, e), (a, b + t, a + t, e - t), (c - t, b + t, c, e - t))], -.035, .04, .010, m, tint, grain=0)
@asset('Shophouse_Corner', 'City', 'ตึกแถวหัวมุม')
def sh_corner(st):
    """corner house: two street fronts and a cut corner that carries a round turret"""
    g = RNG(41); S = st.k == 'S'; Hh = st.k == 'H'; o = []; f1, f2, H = 3.9, 7.3, 10.6; ba = tc(st, '#d8b98a', CREAM); tr = tc(st, '#f0eadc', PEACH); gr = tc(st, '#4a6f66', PLUM); a = 5.; c = 2.9; P = ar((-a, -a), (a - c, -a), (a, -a + c), (a, a), (-a, a)); P = np.r_[P[:1], rnd(P, 0, 1)[1:]] if False else P; pt = 1.0
    for i in range(5):
        A, B = P[i], P[(i + 1) % 5]; L = np.linalg.norm(B - A); street = i < 3
        if not S: o.append(edge(wall(st, L, pt - .04, (), 'paint', tint=ba * .88, z0=H + .1, seed=60 + i).rot('z', 180).mv(L, .2, 0) + (ledge(st, [(0, H + pt - .02), (.04, H + pt), (.04, H + pt + .08), (-.2, H + pt + .08), (-.2, H + pt - .04)], 0, L, 'concrete', (.86, .85, .82), .01, ends=False) if not street else Part()), A, B))
        if not street: h = [(1.2 + j * 3.2, z + .9, 2.4 + j * 3.2, z + 2.3) for z in (0, f1, f2) for j in range(3)]; o.append(edge(wall(st, L, H + pt, h, 'paint', .15, ba * .92, seed=i) + wins(st, h, .08, 2, seed=i, tint=gr) + sills(st, h, 'concrete') + pipe(st, .6, 0, H) + join([ac(st, j).mv(3.0 + 2.6 * j, 0, f1 + .1 + j * .6) for j in range(2)]), A, B)); continue
        n = 1 if i == 1 else 2 if not S else 2; bw = L / n; S0 = [(j * bw + .28, 0, (j + 1) * bw - .28, 3.0) for j in range(n)] if i != 1 else [(.55, 0, L - .55, 3.0)]; ww = st.pick(.82, .82, 1.25); k = n * 2 if i != 1 else 1; cw = L / k; hw = [((j + .5) * cw - (ww if i != 1 else 1.4) / 2, z + (.7 if i != 1 or z > f1 + 1 else .12), (j + .5) * cw + (ww if i != 1 else 1.4) / 2, z + 2.6) for z in (f1, f2) for j in range(k)]; q = [wall(st, L, H + pt, S0 + hw, 'paint', .26, ba, seed=i)]; top = hw[k:]; q.append(arch(st, top, st.pick(.30, .30, None), .26, 'paint', ba, True, .12 * st.pick(1, 1, 1.5), .06, None, tr, True)); q.append(wins(st, hw, .17, 2, (.72,), seed=i * 7, tint=tr if not S else hexc(CREAM), lit=(1,) if not Hh else ((0,) if i == 1 else ()), glow='glow')); q.append(shutters(st, [(x, z, y, w - (.62 if S else .3) * (j >= k)) for j, (x, z, y, w) in enumerate(hw)], -.01, gr, seed=i, op=.75)); q.append(sills(st, hw, 'paint', tr))
        for z, e in ((f1 - .10, .20), (f2 - .06, .16), (H - .15, .42)): q.append(ledge(st, [(0, z), (e * .35, z + .03), (e * .35, z + .12), (e * .75, z + .18), (e, z + .24), (e, z + .36), (0, z + .42)] if not S else [(0, z - .1), (e, z), (e * 1.5, z + .24), (e, z + .45), (0, z + .5)], -e * .4 if i == 1 else 0, L + (e * .4 if i == 1 else 0), 'paint', tr, .012 if not S else .07))
        X = np.r_[.16, L - .16] if i == 1 else np.linspace(.16, L - .16, n + 1); q.append(boxes(np.c_[X, 0 * X - .05, 0 * X + (f1 + H) / 2], [[.30 * st.pick(1, 1, 1.4), .16, H - f1]], .02 * st.bev, 'paint', tr, grain=0)); q.append(crumble(st, ledge(st, [(0, H + .25), (.05, H + .25), (.05, H + pt - .08), (.12, H + pt - .04), (.12, H + pt + .08), (-.2, H + pt + .08)], 0, L, 'paint', ba, .01, st.pick(2.4, .4, 2.4), dirt=1, ends=False), H + pt + .08, .6, i))
        for j, (x0, _, x1, e) in enumerate(S0):
            sd = i * 5 + j; sp = shop(st, x1 - x0, 2.95, 1.35 if i == 1 and not S else 3.0, sd + 3, True, stock=not Hh or i == 0); sp = sp.map(lambda v, c_=(x1 - x0) / 2: np.c_[c_ + (v[:, 0] - c_) * (1 - .48 * np.clip(v[:, 1] / 1.35, 0, 1.4)), v[:, 1:]]) if i == 1 and not S else sp; q.append(sp.mv(x0, .3, .001)); q.append(at(roller(st, x1 - x0, e, st.pick(.94, (.0, .55)[sd % 2], .94), tc(st, '#a7afa9', PEACH), sd), x0, .08)); q.append(awning(st, x1 - x0 + .3, 1.6, .5, tc(st, ('#8f3f36', '#2f5f4f', '#b98a3f')[i], CORAL), stripes=st.pick(2, 2, 3), seed=sd).mv(x0 - .15, -.04, 3.14)); 
            if i != 1: q.append(sign(st, (3, 14, 0, 12, 24)[sd % 5], bw * .8, bw * .2, .09).rot('y', st.pick(0, g.normal() * 3, 0)).mv((x0 + x1) / 2, -.12, f1 - .42 + .0))
        q.append(panels(st, .5, L - .5, H + .34, H + .80, max(1, round(L / 2.0)), 'paint', tr))
        if i == 1:
            pz = H + pt; cr_ = [(-1.25, 0), (1.25, 0), (1.25, .35), (.95, .45), (.80, .85), (.42, 1.12), (0, 1.22), (-.42, 1.12), (-.80, .85), (-.95, .45), (-1.25, .35)]; q += [prism(cr_, .30, .03, 'paint').tint(ba).mv(L / 2, .08, pz), trimline(st, np.c_[ar(*cr_)[2:][:, 0], np.full(9, -.09), ar(*cr_)[2:][:, 1]], -.10, .06, 'paint', tr).mv(L / 2, 0, pz), text(st, 'year', .34, .04, 'paint', tr * .8).mv(L / 2, -.07, pz + .36), boxes([[L / 2, -.06, f2 + 2.75]], [[2.0, .14, .12]], .02, 'paint', tr), prism([(-.95, 0), (.95, 0), (0, .42)], .16, .02, 'paint').tint(tr).mv(L / 2, -.05, f1 + 2.72)]
        if i == 1: q.append(sign(st, 25, 2.6, .65, .1).mv(L / 2, -.12, f1 - .42)); bz = f1; pl = ar((.5, 0), (.5, -.55), (1.0, -.95), (L - 1.0, -.95), (L - .5, -.55), (L - .5, 0)); pl = pl if area(pl) > 0 else pl[::-1]; q.append(ring(st, pl, [(-.2, bz - .2), (0, bz - .05), (0, bz + .08), (-.1, bz + .08)], 'paint', .01, .02, tint=tr)); q.append(slab(off(pl, -.08), bz + .08, 'cityterrazzo')); q.append(slab(off(pl, -.19), bz - .2, 'paint', tr * .8, False)); r = [(.56, -.05), (.56, -.52), (1.03, -.89), (L - 1.03, -.89), (L - .56, -.52), (L - .56, -.05)]; q += [rail(st, (*u, bz + .08), (*v, bz + .08), .95, 'bar', 'metal', gr) for u, v in zip(r[:-1], r[1:])]
        o.append(edge(join(q), A, B)); o.append(edge(boxes([[L / 2, -.45, .07]], [[L + .4, .95, .14]], .02, 'concrete'), A, B))
    o.append(slab(off(P, -.05), H + .1, 'concrete', (.8, .78, .75))); o.append(tank(st, .55, 1.4).mv(-2.6, 2.6, H + .1)); o.append(hut(st, -4.4, 1.2, H + .1, 2.0, 2.8, 2.3, ba)); m = (P[1] + P[2]) / 2 + ar(-1, 1) * .95; r = st.pick(1.35, 1.35, 1.75); n = 8 if not S else 12; z = H + .1
    tq = [lathe([(r, 0), (r, 1.15), (r + .12, 1.2), (r + .12, 1.36), (r - .1, 1.4)], n if not S else 24, 'paint', cap=False).tint(ba)]; an = np.radians(np.arange(8) * 45); tq.append(boxes(np.c_[np.cos(an) * (r - .12), np.sin(an) * (r - .12), np.full(8, 2.2)], [[.20 * st.pick(1, 1, 1.5), .20 * st.pick(1, 1, 1.5), 1.7]], .02 * st.bev, 'paint', tr, rots('z', np.degrees(an)))); tq.append(lathe([(r - .1, 2.9), (r + .22, 3.05), (r + .22, 3.22), (r, 3.3)], 24, 'paint', cap=False).tint(tr)); tq.append(lathe([(r * 1.02, 3.28), (r * 1.05, 3.6), (r * .86, 4.1 + (.3 if S else 0)), (r * .5, 4.5 + (.6 if S else 0)), (r * .16, 4.75 + (.8 if S else 0)), (.02, 4.8 + (.8 if S else 0))], 24, 'tilefar' if not S else 'metal', cap=False).tint(st.pick((.7, .75, .65), (1, 1, 1), hexc(TEAL)))); tq.append(finial(st, 1.3, 'gilt').mv(0, 0, 4.7 + (.8 if S else 0))); tq.append(lathe([(r * .9, 1.4), (.02, 1.41)], 16, 'concrete', cap=False)); tq.append(lathe([(.02, 2.91), (r - .08, 2.9)], 24, 'paint', cap=False).tint(tr * .8)); tq.append(balls([(0, 0, 2.6)], .14, (1, 1, 1), 'glow')); o.append(lean(st, join(tq), 1.6, 4).mv(*m, z))
    o.append(edge(meter(st, .45, f1 - .1, 3) + cable(st, 7, f1 + .2, 5, 4, .15, -.25), P[0], P[1])); o.append(edge(at(sign(st, 1, .6, 2.4, .16, True, True), .5, -.8, f1 + 2.0, -90), P[2], P[3]))
    if Hh: o += [edge(vines(st, 7, 9, 6, 3, size=.6), P[0], P[1]), edge(vines(st, 7, 3, 6, 4, True, size=.6), P[2], P[3], H - 2)]
    if S or st.k == 'N': o += [edge(pot(st, .22, .36, i, .9).mv(x, -.55, .14), P[0], P[1]) for i, x in enumerate((.3, 3.6, 6.8))]
    return join(o)
# ------------------------------------------------------------------ newer town: cafe, brick lane, teak house, condominium
def table(st, x, y, z=0., seed=0, chairs=2, umb=False):
    """small round table with chairs, optional sunshade"""
    g = RNG(seed); w = tc(st, '#a8835c', GOLD); m = tc(st, '#2f3230', PLUM); o = [lathe([(.24, 0), (.24, .02), (.03, .04), (.03, .70)], 14, 'metal', cap=False).tint(m), lathe([(.02, .70), (.34, .70), (.35, .72), (.34, .74), (.001, .74)], st.n(20), 'teak', cap=False).tint(w)]
    for i in range(chairs):
        a = 360 / chairs * i + g.normal() * 14; c = [boxes([[0, 0, .44]], [[.40, .40, .03]], .008, 'teak', w), boxes([[sx * .17, sy * .17, .22] for sx in (-1, 1) for sy in (-1, 1)], [[.028, .028, .44]], 0, 'metal', m), boxes([[sx * .17, .19, .64] for sx in (-1, 1)], [[.028, .028, .42]], 0, 'metal', m), boxes([[0, .19, z_] for z_ in (.62, .74, .83)], [[.38, .018, .06]], .004, 'teak', w)]; q = join(c); q = q.rot('x', 90).mv(0, 0, .2) if st.k == 'H' and g.random() < .35 else q; o.append(q.rot('z', 0).mv(0, .55 + .1 * g.random(), 0).rot('z', a))
    if umb: k = 8; t = tc(st, '#e8e2d2', CREAM); an = np.arange(k) * 2 * np.pi / k; R_ = 1.25; P = [np.array([(math.cos(b) * r, math.sin(b) * r, h) for r, h in ((.03, 2.55), (R_ * .5, 2.36), (R_, 2.08), (R_, 1.96))]) for b in np.r_[an, 0]]; q = grid(np.stack(P), 'cloth'); q = q if normals(q)[1, 2] > 0 else q.flip(); o += [q.tint(t), q.mv(0, 0, -.006).flip().tint(t * .7), rods([(0, 0, .7)], [(0, 0, 2.6)], .022, 8, 'teak')]
    return join(o).mv(x, y, z)
def tree(st, h=3.4, r=1.2, seed=0):
    """small street tree in the leaf sheet; dry in the horror set"""
    g = RNG(seed); P = catmull([(0, 0, 0), (.05, .03, h * .25), (-.04, .06, h * .5), (.03, 0, h * .7)], 4); o = [tube(P, np.linspace(.07, .035, len(P)), 8, 'bark')]; e = P[-1]
    for i in range(6): a = i * 1.05 + g.random(); q = ar(math.cos(a), math.sin(a), 0) * r * (.5 + .3 * g.random()) + ar(0, 0, h * (.80 + .22 * g.random())); s = P[-1 - i % 3 * 2]; o.append(tube(catmull([s, (s + q) / 2 + ar(0, 0, -.05), q], 3), np.linspace(.028, .010, 7)[:len(catmull([s, (s + q) / 2, q], 3))], 5, 'bark')); o.append(bush(st, r * 1.05, r * 1.05, r * .8, seed + i, (0, 0, 1) if st.k != 'H' else (1, 1, 3), .42, .8 if st.k != 'H' else .22, st.k != 'H').mv(*(q - ar(0, 0, r * .35))))
    return join(o)
@asset('NimmanCafe', 'City', 'คาเฟ่ย่านนิมมาน')
def cafe(st):
    """small coffee house: white box, screen of upright timber, corner glass, pivot window with a bar, plants everywhere"""
    g = RNG(43); Hh = st.k == 'H'; o = []; W, D, h = 9., 6.6, 3.5; wh = tc(st, '#efece4', CREAM); bk = tc(st, '#26292a', PLUM); wd = tc(st, '#b48a5e', GOLD); x0, y0 = -W / 2, -D / 2; z0 = .24
    o.append(boxes([[0, -.9, z0 / 2]], [[W + 1.0, D + 2.6, z0]], .02, 'concrete')); o.append(slab(rectp(x0, y0, -x0, -y0), z0 + .004, 'cityterrazzo')); o.append(deck(st, x0 - .4, y0 - 2.1, -x0 + .4, y0 - .02, z0 + .05, .14, 'x', 'teak', 4, .05, wd * 1.1))
    gl = [(.35, 0, 4.3, 2.75), (5.0, .95, 7.3, 2.75)]; f = wall(st, W, h, gl, 'limewash', .22, wh, seed=1, z0=0); f += bars([(.35, 0, .42, 2.75), (4.23, 0, 4.3, 2.75), (.42, 2.68, 4.23, 2.75), (.42, 0, 4.23, .07), (1.64, .07, 1.71, 2.68), (2.96, .07, 3.03, 2.68), (.42, 2.10, 4.23, 2.16)], .05, .07, .006, 'metal', bk); G = [(.42, 2.16, 1.64, 2.68), (1.71, 2.16, 2.96, 2.68), (3.03, 2.16, 4.23, 2.68), (.42, .07, 1.64, 2.10), (3.03, .07, 4.23, 2.10)]
    f += quads(rq(G, .09), 'cityroom', cuv([T.cell(c) for c in ((6, 7, 6, 5, 15) if not Hh else (6, 7, 6, 7, 6))])) if not Hh else quads(rq(G[:4], .09), 'cityroom', cuv([T.cell(c) for c in (6, 7, 6, 7)])) + shards(G[4:], .09, g); dr = bars([(0, 0, .06, 2.02), (1.17, 0, 1.23, 2.02), (.06, 1.95, 1.17, 2.02), (.06, 0, 1.17, .10)], -.02, .04, .004, 'metal', bk) + quads(rq([(.06, .1, 1.17, 1.95)], 0), 'cityroom', cuv([T.cell(6)])) + rods([(1.08, -.08, .7)], [(1.08, -.08, 1.6)], .014, 8, 'teak'); f += dr.rot('z', st.pick(-52, -14, -52)).mv(1.72, .06, .07); f += Part() if Hh else quads(rq([(5., .95, 7.3, 2.75)], 1.9), 'cityroom', cuv([T.cell(T.ROOM['shop'][0])]), (1.1, 1.05, .95)) + fluor(st, 1.2).mv(6.15, 1.1, 2.7); f += rooms([(.35, 0, 4.3, 2.75), (5., .95, 7.3, 2.75)], .24, 3.6, (.42, .38, .33) if not Hh else (.13, .13, .12))
    # inside: bar with machine, shelves, lamps
    f += boxes([[2.5, 2.6, .55], [2.5, 2.6, 1.12]], [[3.0, .6, 1.1], [3.1, .7, .05]], .01, 'teak', _t(wd, 2)); f += boxes([[2.0, 2.6, 1.36], [2.9, 2.6, 1.28]], [[.75, .45, .42], [.22, .3, .28]], .03, 'steel') if not Hh else Part(); f += quads([[(1.0, 3.75, 1.3), (4.2, 3.75, 1.3), (4.2, 3.75, 2.7), (1.0, 3.75, 2.7)]], 'cityroom', cuv([T.cell(9)])); f += join([redlamp(st, .55, True).tint((.35, .35, .35) if False else (1, 1, 1)).mv(x, 1.7, 2.74) for x in (1.2, 2.5, 3.8, 5.6, 6.7)])
    wg = join([bars([(0, -1.72, .06, 0), (2.24, -1.72, 2.30, 0), (.06, -.06, 2.24, 0), (.06, -1.72, 2.24, -1.66), (1.12, -1.66, 1.18, -.06)], -.02, .05, .004, 'metal', bk), quads(rq([(.06, -1.66, 1.12, -.06), (1.18, -1.66, 2.24, -.06)], .0), 'cityroom', cuv([T.cell(6), T.cell(7)]))]).rot('x', st.pick(-76, -22, -76)).mv(5.0, .04, 2.75); f += wg; f += boxes([[6.15, -.16, .93]], [[2.5, .52, .06]], .012, 'teak', wd) + beams([(x, -.02, .55) for x in (5.3, 7.0)], [(x, -.34, .89) for x in (5.3, 7.0)], .05, .05, 0, 'metal', bk); o.append(edge(f, (x0, y0), (-x0, y0), z0))
    # other sides
    sg = [(.5, .0, 2.9, 2.75), (4.0, 1.7, 5.9, 2.5)]; o.append(edge(wall(st, D, h, sg, 'limewash', .22, wh, seed=2) + wins(st, sg, .1, 2, (.78,), tint=bk, kind='office', seed=3), (-x0, y0), (-x0, -y0), z0)); o.append(edge(wall(st, W, h, [(1, 0, 1.95, 2.05), (4, 1.6, 7, 2.4)], 'limewash', .2, wh, seed=4) + bars([(1, 0, 1.95, 2.05)], .1, .05, .01, 'metal', bk) + wins(st, [(4, 1.6, 7, 2.4)], .1, 3, tint=bk, seed=5) + ac(st, 1).mv(2.9, 0, 2.2) + ac(st, 2).mv(2.9, 0, 1.2) + pipe(st, .4, 0, h), (-x0, -y0), (x0, -y0), z0)); o.append(edge(wall(st, D, h, [(1.2, .9, 3.4, 2.5)], 'limewash', .22, wh, seed=6) + wins(st, [(1.2, .9, 3.4, 2.5)], .1, 2, tint=bk, seed=7), (x0, -y0), (x0, y0), z0)); zr = z0 + h
    o.append(ring(st, rectp(x0, y0, -x0, -y0), [(-.02, zr - .04), (.16, zr - .02), (.16, zr + .24), (-.16, zr + .24)], 'limewash', .01, .015, 3, wh, 1.)); o.append(slab(off(rectp(x0, y0, -x0, -y0), -.15), zr + .12, 'concrete')); o.append(ledge(st, [(0, zr - .72), (1.7, zr - .66), (1.7, zr - .50), (0, zr - .46)], x0 + .1, x0 + 7.6, 'limewash', wh, .01).mv(0, y0, 0))
    # upper room behind a screen of slats, roof terrace
    ux0, ux1, uy0, uy1, uh = .3, 4.3, -2.6, 2.8, 2.9; U = rectp(ux0, uy0, ux1, uy1)
    for i in range(4): a, b = U[i], U[(i + 1) % 4]; L = np.linalg.norm(b - a); hw = [(.5, .3, L - .5, 2.4)] if i in (0, 3) else [(L / 2 - .6, 1., L / 2 + .6, 2.2)]; q = wall(st, L, uh, hw, 'limewash', .15, wh, seed=10 + i) + wins(st, hw, .07, 3, tint=bk, seed=11 + i, lit=(0,) if i == 0 else (), glow='glow', broken=0 if i == 0 else None); o.append(edge(q, a, b, zr + .1))
    sx = np.arange(ux0 - .1, ux1 + .15, .125); sx = sx[g.random(len(sx)) > st.pick(0, .13, 0)]; hz = np.where(np.abs(sx - 1.5) < .0, 0, 0); o.append(boxes(np.c_[sx, np.full(len(sx), uy0 - .34), np.full(len(sx), zr + .1 + uh * .5 + .12)], [[.045, .09, uh + .30]], .004, 'teak', st.tints(len(sx), .12, .03) * wd, rots('y', g.normal(size=len(sx)) * st.pick(0, .9, 0)))); o.append(bars([(ux0 - .15, zr + z, ux1 + .15, zr + z + .05) for z in (.35, 1.6, 2.9)], uy0 - .28, .04, 0, 'metal', bk)); o.append(ring(st, U, [(0, zr + uh + .06), (.24, zr + uh + .08), (.24, zr + uh + .28), (-.1, zr + uh + .28)], 'limewash', .01, .012, tint=wh)); o.append(slab(off(U, -.05), zr + uh + .2, 'concrete')); o += [rail(st, a, b, 1.0, 'bar', 'metal', bk, gap=.11) for a, b in (((x0 + .1, y0 + .1, zr + .24), (ux0 - .2, y0 + .1, zr + .24)), ((x0 + .1, -y0 - .1, zr + .24), (x0 + .1, y0 + .1, zr + .24)))]; o += [tank(st, .45, 1.2).mv(3.4, 2.0, zr + uh + .2)]
    o += [boxes([[x, y0 + .55, zr + .38]], [[1.2, .5, .42]], .02, 'concrete') + bush(st, 1.3, .7, .7, i, (0, 1, 3), .36, st.pick(1.1, .5, 1)).mv(x, y0 + .5, zr + .5) for i, x in enumerate((-3.6, -2.1, -.7))]; o.append(vines(st, 1.0, 1.5, 4, 4, True, size=.40).mv(x0 + .05, y0 - 1.72, zr - 2.0)); o.append(vines(st, 1.5, .8, 4, 7, True, size=.36).mv(-.9, y0 - 1.72, zr - 1.3)); o.append(table(st, -2.4, .6, zr + .12, 5, 2, True)) if not Hh else None
    # signs, terrace furniture, planting
    o.append(text(st, 'cafe', .62, .05, 'metal', bk if not Hh else (.25, .24, .22), True).mv(-2.1, y0 - 1.70, zr - .44)); o.append(text(st, 'cafeen', .20, .03, 'metal', bk).mv(2.0, y0 - 1.70, zr - .40)); sb = boxes([[0, 0, .48]], [[.55, .035, .9]], .006, 'teak', wd) + quads(rq([(-.23, .12, .23, .86)], -.019), 'plaster', None, (.10, .11, .11)) + bars([(-.15, .3 + i * .11, .15 - .05 * (i % 2), .33 + i * .11) for i in range(4)], -.022, .003, 0, 'paper'); o.append(sb.rot('x', -10).rot('z', 18).mv(-.4, y0 - 1.6, z0 + .05)); o += [table(st, x, y0 - 1.15, z0 + .05, i, 2, i == 1 and not Hh) for i, x in enumerate((-3.6, 3.9))]; o += [boxes([[x, y0 - .58, z0 + .72]], [[.34, .34, .035]], .01, 'teak', wd) + rods([(x, y0 - .58, z0 + .05)], [(x, y0 - .58, z0 + .71)], .022, 7, 'metal', bk) + lathe([(.19, z0 + .05), (.19, z0 + .07), (.02, z0 + .09)], 14, 'metal', cap=False).tint(bk).mv(x, y0 - .58, 0) for x in (1.0, 1.7, 2.4)]
    o += [pot(st, .15 + .10 * g.random(), .28 + .2 * g.random(), 20 + i, .8 + .5 * g.random(), ('concrete', 'brick')[i % 2], None, (0, 1, 3, 3)).mv(x, y, z0 + .05) for i, (x, y) in enumerate(((-4.6, y0 - .3), (-4.55, y0 - .85), (-.15, y0 - .3), (4.55, y0 - .35), (4.6, y0 - .95), (3.3, y0 - .25), (-1.0, y0 - 1.95)))]; o.append(tree(st, 3.6, 1.2, 3).mv(4.35, y0 - 1.75, z0)); o.append(lathe([(.42, 0), (.45, .02), (.45, .40), (.40, .42), (.40, .34), (.02, .34)], 20, 'concrete', cap=False).mv(4.35, y0 - 1.75, z0 + .02))
    if Hh: o += [edge(vines(st, 6, 3.4, 6, 3, size=.5), (-x0, y0), (-x0, -y0), z0), weeds(st, np.c_[g.random(60) * 10 - 5, y0 - 2.2 - .3 * g.random(60), np.zeros(60)], 5, .45), boxes([[x0 + 1.0, y0 - .06, z0 + 1.4]], [[1.3, .02, 2.3]], .003, 'teak', (.8, .72, .6), rots('y', [2.5]))]
    return join(o).mv(0, .9, 0)
def flagtower(st, x, y, z, H, a=2.0, seed=0):
    """brick campanile with clocks and an open belfry"""
    B = kb(st) * st.pick(1.12, .76, 1); wh = tc(st, '#e2d6c0', CREAM); o = []; P = rectp(-a, -a, a, a); o.append(ring(st, P, [(.22, 0), (.22, 1.0), (.0, 1.15), (0, H - 1.0)], 'brickwall', .04, .02, 1.8, B, 1.2, seed))
    for z_ in (H * .33, H * .62): o.append(ring(st, P, [(-.01, z_), (.12, z_ + .06), (.12, z_ + .24), (-.01, z_ + .30)], 'limewash', .03, .02, 3, wh))
    st_ = [(.10, .0), (.20, .22), (.30, .44)]
    for e, z_ in st_: o.append(ring(st, P, [(-.02, H - 1.0 + z_), (e, H - 1.0 + z_), (e, H - 1.0 + z_ + .23), (-.02, H - 1.0 + z_ + .23)], 'brickwall', .03, .01, 3, B * .92))
    o.append(ring(st, P, [(0, H - .34), (.45, H - .26), (.45, H - .06), (-.3, H)], 'limewash', .03, .02, 3, wh)); o.append(slab(off(P, -.28), H, 'paver'))
    for i in range(4):
        q = [clock(st, a * .52, 10, 9, rim=tc(st, '#6a4a34', PLUM)).mv(0, -.05, H - 2.8), bars([(-a * .62, H - 2.8 - a * .62, a * .62, H - 2.8 + a * .62)], -.05, .08, .02, 'limewash', wh)]
        for z_ in (H * .14 + .6, H * .40, ): hw = [(-.42, z_, .42, z_ + 1.7)]; q += [wins(st, hw, -.03, 1, (.7,), tint=tc(st, '#3a332c', PLUM), seed=seed + i), bars([(-.58, z_ - .14, .58, z_), (-.58, z_, -.42, z_ + 1.7), (.42, z_, .58, z_ + 1.7), (-.58, z_ + 1.7, .58, z_ + 1.86)], -.07, .10, .015, 'limewash', wh)]
        o.append(join(q).mv(0, -a, 0).rot('z', i * 90)); bh = [(.35, 0, a - .12, 2.6), (a + .12, 0, 2 * a - .35, 2.6)]; o.append((wall(st, 2 * a, 3.2, bh, 'brickwall', .35, B, seed=seed + i) + arch(st, bh, None, .35, 'brickwall', B, True, .14, .05, 'limewash', wh)).mv(-a, -a, H).rot('z', i * 90)); o.append(rail(st, (-a + .35, -a + .2, H), (a - .35, -a + .2, H), .9, 'bar', 'metal', tc(st, '#2d3130', PLUM)).rot('z', i * 90))
    o.append(slab(P, H + 2.75, 'limewash', wh * .8, False)); o.append(ring(st, P, [(0, H + 3.0), (.35, H + 3.1), (.35, H + 3.3), (-.2, H + 3.35)], 'limewash', .03, .02, 3, wh)); o.append(hip(st, a + .55, a + .55, H + 3.3, H + 5.8, tint=st.pick((.62, .74, .60), (.8, 1, .85), (1, 1, 1)), rl=.04, bow=.16, seed=seed + 4, eave=.10, wood='teakdark')); o.append(finial(st, 1.7).mv(0, 0, H + 5.6)); o.append(lathe([(.02, H + 2.6), (.12, H + 2.55), (.22, H + 2.2), (.32, H + 1.75), (.40, H + 1.65), (.36, H + 1.62)], 18, 'gilt', cap=False)); return join(o).mv(x, y, z)
@asset('NimmanMall', 'City', 'ตรอกอิฐย่านนิมมาน')
def nimmall(st):
    """brick shopping lane: two rows with arcades, arched gate at the street, clock tower, tile roofs, lights across the lane"""
    g = RNG(47); Hh = st.k == 'H'; o = []; B = kb(st) * st.pick(1.15, .74, 1.) * st.pick(ar(1, 1, 1), ar(.94, 1.02, 1.06), ar(1, 1, 1)); wh = tc(st, '#e2d6c0', CREAM); wd = tc(st, '#7d5a3e', PLUM); bk = tc(st, '#33312d', PLUM); Y0, Y1 = -13., 13.; f1, f2 = 4.4, 3.8; H = f1 + f2; LW = 3.4; rt = st.pick((1.0, .80, .70), (1, 1, 1), (1, 1, 1)); rf = []
    o.append(boxes([[0, 0, .06]], [[27.4, 28.4, .12]], .02, 'concrete')); o.append(slab(rectp(-13.6, -14.1, 13.6, 14.1), .125, 'paver', tc(st, '#cfae98', PEACH)))
    def face(L, n, sd, shops=True, lit=()):
        b = L / n; pr = .42; gh = [(i * b + pr, 0, (i + 1) * b - pr, 3.55) for i in range(n)]; uh = [q for i in range(n) for q in ((i * b + b * .5 - 1.05, f1 + .75, i * b + b * .5 - .12, f1 + 2.75), (i * b + b * .5 + .12, f1 + .75, i * b + b * .5 + 1.05, f1 + 2.75))]; q = [wall(st, L, H, gh + uh, 'brickwall', .40, B, seed=sd, dirt=1.), arch(st, gh, .95, .40, 'brickwall', B, True, .30, .05, 'brickwall', B * .85, False), arch(st, uh, None, .40, 'brickwall', B, True, .13, .05, 'limewash', wh)]; q.append(boxes([[(a + c) / 2, -.07, e + .10] for a, _, c, e in gh], [[.26, .16, .42]], .02, 'limewash', wh, grain=0)); q.append(boxes(np.r_[[[a - .0, -.04, 2.55] for a, *_ in gh], [[c, -.04, 2.55] for _, _, c, _ in gh]], [[.34, .14, .16]], .015, 'limewash', wh, grain=0))
        q.append(wins(st, uh, .18, 1, (.68,), tint=bk, seed=sd + 3, lit=lit, glow='glow', kind='home')); q.append(sills(st, uh, 'limewash', wh))
        for i, (a, z, c, e) in enumerate(gh):                                  # shop front set back in the arch
            w = c - a; q.append(bars([(a, 0, a + .08, 2.6), (c - .08, 0, c, 2.6), (a, 2.52, c, 2.62), (a + .08, 0, c - .08, .45), (a + w * .36, .45, a + w * .36 + .06, 2.52), (a + w * .68, .0, a + w * .68 + .06, 2.52), (a + w * .5 - .03, 2.62, a + w * .5 + .03, 3.5)], .36, .07, .006, 'metal', bk)); G = [(a + .08, .45, a + w * .36, 2.52), (a + w * .36 + .06, .45, a + w * .68, 2.52), (a + w * .68 + .06, .0, c - .08, 2.52)]; q.append(quads(rq([(a, 2.6, c, 3.56)], .43), 'cityroom', cuv([T.cell(7)]))); cl = [T.cell(g.choice(T.ROOM['shop'])), T.cell(g.choice(T.ROOM['shop'])), T.cell(6)] if not Hh else [T.cell(6), T.cell(7), T.cell(6)]
            if Hh and g.random() < .5: q.append(shards(G[:2], .40, g)); q.append(rooms([(a, 0, c, 2.6)], .44, 3, (.12, .12, .11))); q.append(quads(rq(G[2:], .40), 'cityroom', cuv(cl[2:])))
            else: q.append(quads(rq(G, .40), 'cityroom', cuv(cl), ar(1, 1, 1) * st.pick(1.15, 1, 1)))
            q.append(awning(st, w * .92, 1.05, .32, tc(st, ('#3f5a48', '#8f7a5a', '#6f3f36')[i % 3], CORAL), seed=sd + i).mv(a + w * .04, -.02, 2.95)) if g.random() < .6 else None; q.append(sign(st, int(g.choice([2, 4, 18, 19, 25, 26, 16, 24])), .85, .85 / 4, .05, both=True).rot('z', -90).mv(a - .12, -.55, 2.95)); q.append(beams([(a - .15, 0, 3.12)], [(a - .15, -1.0, 3.12)], .03, .03, 0, 'metal', bk)); q.append(wall_lamp(st, on=not Hh or i == 1).mv(a - pr, -.02, 2.35))
        for z, e in ((f1 - .02, .14), (H - .35, .34)): q.append(ledge(st, [(0, z), (e * .5, z + .05), (e * .5, z + .13), (e, z + .18), (e, z + .30), (0, z + .34)], 0, L, 'limewash', wh, .012, 2.4, dirt=.8, ends=False))
        q.append(boxes([[i * .42 + .21, -.10, H - .46] for i in range(int(L / .42))], [[.20, .20, .20]], .01, 'brickwall', B * .9, grain=0)); q.append(pipe(st, .22, 0, H - .5, .05)); return join(q)
    for s in (-1, 1):
        xa, xb = (LW, 13.) if s > 0 else (-13., -LW); P = rectp(xa, Y0, xb, Y1); lane = 3 if s > 0 else 1
        for i in range(4):
            a, b = P[i], P[(i + 1) % 4]; L = np.linalg.norm(b - a)
            if i == lane: o.append(edge(face(L, 6, 20 + i + s, lit=(3, 7) if not Hh else ()), a, b, .12))
            elif i == 0: o.append(edge(face(L, 2, 30 + s, lit=(1,) if s > 0 else ()), a, b, .12))
            else: h = [(j * 4.2 + 1.2, z + 1.0, j * 4.2 + 2.6, z + 2.6) for z in (0, f1) for j in range(int(L / 4.2))]; o.append(edge(wall(st, L, H, h, 'brickwall', .2, B, seed=i) + wins(st, h, .1, 2, tint=bk, seed=i + 5) + sills(st, h, 'limewash', wh) + ledge(st, [(0, H - .3), (.3, H - .15), (.3, H - .05), (0, H)], 0, L, 'limewash', wh, ends=False) + join([pipe(st, x, 0, H) for x in (.4, L - .4)] + [ac(st, j).mv(3.4 + 4.2 * j, 0, f1 + .6) for j in range(2)]), a, b, .12))
        cx = (xa + xb) / 2; rf.append(hip(st, (Y1 - Y0) / 2 + .8, (xb - xa) / 2 + .8, H + .10, H + 3.1, tint=rt, bow=.05, seed=5 + s, eave=.16, wood='teakdark').rot('z', 90).mv(cx, 0, 0)); 
    o.append(sag(st, join(rf), 5.2, .22, H, H + 2.5, -13, 7, 1))
    # gate at the street and a bridge room over the lane further back
    for y, d, sd in ((Y0, 1.3, 1), (4.0, 3.2, 2)):
        h = [(.75, 0, 2 * LW - .75, 5.2)]; q = wall(st, 2 * LW, H + (1.4 if sd == 1 else -.2), h + ([(1.4 + i * 1.5, 5.9, 2.4 + i * 1.5, 7.4) for i in range(3)] if sd == 2 else []), 'brickwall', d, B, seed=50 + sd) + arch(st, h, None, d, 'brickwall', B, True, .36, .10, 'limewash', wh, True)
        if sd == 2: u = [(1.4 + i * 1.5, 5.9, 2.4 + i * 1.5, 7.4) for i in range(3)]; q += arch(st, u, None, .3, 'brickwall', B, True, .12, .05, 'limewash', wh) + wins(st, u, .2, 1, (.7,), tint=bk, seed=9, lit=(1,) if Hh else (0, 2), glow='glow')
        o.append(edge(q, (-LW, y), (LW, y), .12)); o.append(edge(wall(st, 2 * LW, H + (1.4 if sd == 1 else -.2), h, 'brickwall', .05, B, seed=60 + sd) + arch(st, h, None, .05, 'brickwall', B, True, .36, .08, 'limewash', wh), (LW, y + d), (-LW, y + d), .12))
        if sd == 1: nn = [(LW - 2.35 + i * 1.7, 6.35, LW - 1.05 + i * 1.7, 8.55) for i in range(3)]; o.append(edge(bars([(a - .14, z - .16, c + .14, z) for a, z, c, e in nn], -.12, .14, .02, 'limewash', wh) + arch(st, nn, None, .0 + .10, 'brickwall', B * .82, True, .16, .07, 'limewash', wh) + quads(rq([(a, z, c, e) for a, z, c, e in nn], -.004), 'brickwall', None, B * .72) + join([breeze(st, 1.0, 1.35, .25, .06, 'brickwall', B * .9, 1).mv(a + .15 + .5, -.045, z + .12) for a, z, c, e in nn]) + boxes([[.17 + i * .34, -.05, 9.15] for i in range(20)], [[.17, .12, .22]], .01, 'brickwall', B * .92, grain=0) + bars([(0, 5.84, 2 * LW, 5.98), (0, 8.92, 2 * LW, 9.02), (0, 9.28, 2 * LW, 9.40)], -.09, .11, .015, 'limewash', wh), (-LW, y), (LW, y), .12))
        if sd == 1: tp = H + 1.5; o.append(crumble(st, ring(st, rectp(-LW - .3, y - .14, LW + .3, y + d + .14), [(-.3, tp - .1), (.10, tp), (.10, tp + .22), (-.5, tp + .22)], 'limewash', .02, .02, st.pick(3, .5, 3), wh), tp + .22, .4, 3)); o.append(ngab(st, 2 * LW - .6, 1.7, d, 'brickwall', B, y, tp + .2)); o += [beams([(e * (LW - .1), y + d / 2, tp + .3)], [(0, y + d / 2, tp + 2.05)], d + .3, .18, .02, 'limewash', wh) for e in (-1, 1)]; o.append(clock(st, .55, rim=bk).mv(0, y - .0, tp + .85)); o.append(finial(st, 1.0, 'metal').tint(bk).mv(0, y + d / 2, tp + 2.05))
        else: o.append(gab(st, d / 2 + .5, -LW - .2, LW + .2, H + 1.2, H - .1, tint=rt, bow=.05, fin=None, board=False, seed=3).rot('z', 90).mv(0, y + d / 2, 0))
    o.append(flagtower(st, -8.6 + .0, 9.0, .0, 17.5, 1.95, 4)) if False else o.append(lean(st, flagtower(st, 0, 0, 0, 17.0, 1.95, 4), .5, 8).mv(-LW - 2.6, Y0 - .2, .12)) if False else o.append(lean(st, flagtower(st, 0, 0, 0, 16.5, 1.9, 4), .45, 8).mv(LW + 2.2, Y1 - 1.2, .12))
    # lane: lights on wires, planters, benches, lamps
    if not st.lod:
        for i, y in enumerate(np.arange(-10, 12.5, 2.8)):
            t = np.linspace(-1, 1, 11); q = np.c_[t * LW, np.full(11, y) + t * .7 * (1 if i % 2 else -1), 4.35 - .45 * (1 - t * t)]; o.append(sweep(q, circ(.009, 4), 'rubber', cap=False)); k = np.arange(1, 10) if not Hh else np.arange(1, 10)[g.random(9) < .6]; o.append(balls(q[k] - ar(0, 0, .07), .045, (1, 1, 1), 'glow' if not Hh or i == 5 else 'plastic'))
    o += [planter(st, 1.5, .55, .5, 70 + i, False, kind=(0, 2, 3)).rot('z', 90).mv(x, y, .125) for i, (x, y) in enumerate(((-2.6, -8.5), (2.6, -4.2), (-2.6, .2), (2.6, 8.8)))]; o += [table(st, x, y, .125, i, 2, False) for i, (x, y) in enumerate(((2.3, -8.6), (-2.2, -3.6), (2.2, .8), (-2.2, 9.5)))]; o += [lamp(st, 3.9, 1, on=True).mv(x, -13.7, .12) for x in (-4.1, 4.1)]
    if Hh: o += [edge(vines(st, 9, 7, 7, 3, size=.65), (-13, Y0), (-LW, Y0), .1), edge(vines(st, 20, 6, 9, 4, size=.6), (LW, Y1), (LW, Y0), .1), vines(st, 6, 2.5, 5, 5, True, size=.6).mv(-3, Y0 - .1, 5.6), weeds(st, np.c_[g.random(150) * 26 - 13, -13.2 - g.random(150) * .8, np.full(150, .12)], 6, .5), weeds(st, np.c_[g.random(60) * 6 - 3, g.random(60) * 24 - 12, np.full(60, .12)], 7, .35)]
    else: o += [edge(vines(st, 3.2, 7, 5, 3, size=.6), (-13, Y0), (-9.8, Y0), .1), edge(vines(st, 2.5, 7, 4, 4, size=.6, flower=True), (10.4, Y0), (13, Y0), .1)]
    return join(o)
def wall_lamp(st, on=True):
    """bracket lantern on a wall, back at y=0"""
    bk = tc(st, '#2d2b28', PLUM); return boxes([[0, -.02, 0]], [[.10, .04, .26]], .01, 'metal', bk) + beams([(0, -.02, .08)], [(0, -.22, .16)], .025, .025, 0, 'metal', bk) + lathe([(.02, .16), (.10, .10), (.085, .08), (.085, -.14), (.05, -.18), (.01, -.20)], 6, 'metal', cap=False).tint(bk).mv(0, -.22, 0) + lathe([(.088, -.13), (.088, .07)], 6, glows(st) if on else 'plastic', cap=False).tint((1, 1, 1) if on else (.5, .5, .45)).mv(0, -.22, 0)
@asset('ColonialHouse', 'City', 'เรือนไม้สักพ่อค้าไม้')
def colonial(st):
    """teak trader's house: rendered ground floor with arches, open timber verandah all round the upper floor, hipped roof with a front gable"""
    g = RNG(51); Hh = st.k == 'H'; o = []; ax, ay = 6.6, 5.2; vd = 2.2; z0, f1, f2 = .5, 3.5, 3.5; zu = z0 + f1; E = zu + f2; wh = tc(st, '#e9e2d0', CREAM); wd = tc(st, '#c79c70', PEACH, '#8a7660'); dk = tc(st, '#85603f', PLUM, '#5a4a3c'); gn = tc(st, '#6f9280', TEAL); X0, Y0 = ax + vd, ay + vd; rt = st.pick((.82, .72, .68), (1, 1, 1), (1, 1, 1)); up = []
    o.append(block(st, rectp(-X0 - .2, -Y0 - .2, X0 + .2, Y0 + .2), 0, z0, 'limewash', wh * .92, capm='paver')); P = rectp(-ax, -ay, ax, ay)
    for i in range(4):                                                         # inner walls: render below, boards above
        a, b = P[i], P[(i + 1) % 4]; L = np.linalg.norm(b - a); n = 5 if i % 2 == 0 else 4; bw = L / n; hd = [((j + .5) * bw - .62, 0 if j in (n // 2,) or (i == 0 and j % 2 == 0) else .8, (j + .5) * bw + .62, 2.6) for j in range(n)]; q = [wall(st, L, f1, hd, 'limewash', .28, wh * .97, seed=i) + arch(st, hd, .30, .28, 'limewash', wh * .97, True, .10, .04) + wins(st, hd, .20, 2, (.7,), tint=dk, m='teakdark', seed=i + 3, kind='home', lit=(3,) if i == 0 and not Hh else ()) + shutters(st, [(a_, b_, c_, d_ - .3) for a_, b_, c_, d_ in hd], -.0, gn, seed=i, op=.72)]
        uh = [((j + .5) * bw - .60, .04, (j + .5) * bw + .60, 2.45) for j in range(n)]; vh = [(a_, 2.62, c_, 3.0) for a_, _, c_, _ in uh]; u = [wall(st, L, f2, uh + vh, 'plaster', .06, (.12, .12, .12), seed=i, dirt=0).mv(0, .10, 0)]; bh = .20 * st.pick(1, 1, 1.6); B = []
        for r in range(int(f2 / bh)):
            z = r * bh; c = [(0., L)]
            for a_, b_, c_, d_ in uh + vh: c = [(p, min(e, a_ - .07)) for p, e in c if p < a_ - .07] + [(max(p, c_ + .07), e) for p, e in c if e > c_ + .07] if z + bh > b_ - .03 and z < d_ + .05 else c
            B += [(p, z, e, z + bh + .02) for p, e in c if e - p > .04 and g.random() > st.pick(0, .03, 0)]
        B = np.array(B); u.append(boxes(np.c_[(B[:, 0] + B[:, 2]) / 2, np.full(len(B), .06), (B[:, 1] + B[:, 3]) / 2], np.c_[B[:, 2] - B[:, 0], np.full(len(B), .026), B[:, 3] - B[:, 1]], 0, 'teak', wd * st.tints(len(B), st.pick(.08, .14, .05), .02), rots('x', np.full(len(B), 5.)))); u.append(bars([v for a_, b_, c_, d_ in uh + vh for v in ((a_ - .07, b_ - .04, a_, d_ + .07), (c_, b_ - .04, c_ + .07, d_ + .07), (a_, d_, c_, d_ + .07))], .01, .10, .006, 'teak', dk)); u.append(quads(rq(uh, .15), 'cityroom', cuv([T.cell(g.choice(T.ROOM['curtain'] if not Hh else T.ROOM['dark'])) for _ in uh]))); u.append(quads(rq(vh, .16), 'plaster', None, (.05, .05, .05))); u.append(shutters(st, uh, .0, gn, 'teak', 2, i, .7)); u.append(bars([(a_ + k * .15, b_, a_ + k * .15 + .05, d_) for a_, b_, c_, d_ in vh for k in range(8)], .04, .04, 0, 'teak', wd))
        if i == 0: j = n // 2 if not Hh else 1; a_, b_, c_, d_ = uh[j]; u.append(quads(rq([(a_ + .04, b_ + .1, c_ - .04, d_ - .04)], .14), 'cityroom', cuv([T.cell(14)]), (1.2, 1.1, 1.))); u.append(balls([((a_ + c_) / 2, .06, d_ - .5)], .07, (1, 1, 1), 'glow'))
        o.append(edge(join(q), a, b, z0)); o.append(edge(join(u), a, b, zu))
    # outer ring: masonry arches below, posts and fretwork above
    Q = rectp(-X0, -Y0, X0, Y0); wdk = dk
    for i in range(4):
        a, b = Q[i], Q[(i + 1) % 4]; L = np.linalg.norm(b - a); n = 5 if i % 2 == 0 else 4; bw = L / n; hh = [(j * bw + .36, 0, (j + 1) * bw - .36, 2.95) for j in range(n)]; o.append(edge(wall(st, L, f1, hh, 'limewash', .36, wh, seed=20 + i) + arch(st, hh, .85, .36, 'limewash', wh, True, .13, .04) + inner(st, L, f1 - .1, hh, .85, 'limewash', wh * .95, .36) + ledge(st, [(0, f1 - .34), (.10, f1 - .28), (.16, f1 - .12), (.16, f1 - .02), (0, f1)], 0, L, 'limewash', wh, dirt=.8) + boxes([[np.clip(j * bw, .33, L - .33), -.03, .25] for j in range(n + 1)], [[.80, .14, .5]], .02, 'limewash', wh, grain=0), a, b, z0))
        px = np.arange(n + 1) * bw; d_ = (b - a) / L; nrm = ar(d_[1], -d_[0]); A = a - nrm * .16; q = []
        for j in range(n): q.append(rail(st, (j * bw + .08, .16, .06), ((j + 1) * bw - .08, .16, .06), .95, 'bar', 'teak', dk * 1.15, gap=.12, top=(.09, .07), post=9)) if not (Hh and j == 1 and i == 0) else None; q.append(fretarch(st, bw - .16, .95, .05, 'teak').tint(dk * 1.2).mv((j + .5) * bw, .16, f2 - 1.12))
        q.append(boxes([[x, .16, f2 / 2] for x in px[:-1]], [[.17, .17, f2]], .014, 'teak', dk)); q.append(boxes([[x, .16, z] for x in px[:-1] for z in (.12, f2 - 1.12)], [[.24, .24, .10]], .014, 'teak', dk)); xx = np.linspace(0, L, 2 * n + 1); q.append(beams([(x, .16, f2 - .08) for x in xx[:-1]], [(x, .16, f2 - .08) for x in xx[1:]], .13, .18, 0, 'teak', dk)); o.append(edge(join(q), a, b, zu))
    k = [(-X0, -Y0, X0, -ay), (-X0, ay, X0, Y0)]; o += [deck(st, x0, y0, x1, y1, zu + .03, .15, 'y', 'teak', 5 + i, .05, wd) for i, (x0, y0, x1, y1) in enumerate(k)] + [deck(st, x0, -ay, x1, ay, zu + .03, .15, 'x', 'teak', 8, .05, wd) for x0, x1 in ((-X0, -ax), (ax, X0))]; o.append(quads([[(-X0, -Y0, zu - .04), (-X0, Y0, zu - .04), (X0, Y0, zu - .04), (X0, -Y0, zu - .04)]], 'teak', None, dk)); o.append(quads([[(-X0, -Y0, E - .05), (-X0, Y0, E - .05), (X0, Y0, E - .05), (X0, -Y0, E - .05)]], 'teak', None, wd * .7))
    H = E + 4.3; gw = 2.9; up.append(hip(st, X0 + .95, Y0 + .95, E - .12, H, tint=rt, bow=.16, rl=2.6, seed=4, eave=.14)); up.append(gab(st, gw, -Y0 - 1.15, -1.0, E + 3.0, E - .05, tint=rt, bow=.12, wood='teak', wt=dk, fin=None, board=True, bw=.28, seed=6, face=False, soffit=False)); up.append(finial(st, 1.0, 'teak').tint(dk).mv(0, -Y0 - 1.12, E + 2.9)); up.append(fret(st, gw * 1.0, .5, .05, 'teak', .22).tint(dk * 1.2).mv(0, -Y0 - 1.18, E + 1.6)); up += [finial(st, .9, 'teak').tint(dk).mv(s * 2.6, 0, H) for s in (-1, 1)]; r = np.arange(-X0, X0 + .1, .62); up.append(beams([(x, -Y0 - .85, E - .20) for x in r], [(x, -Y0 + .1, E - .14) for x in r], .06, .09, 0, 'teak', dk)); o.append(sag(st, join(up), 4.4, .22, E, H, -X0, 9))
    # front steps, porch lamp, pots, outside stair on the right
    o.append(stairs(st, 3.0, z0, .9, 'limewash', 3, wh).mv(0, -Y0 - 1.1, 0)); o += [boxes([[s * 1.72, -Y0 - .62, .36]], [[.42, 1.0, .72]], .03, 'limewash', wh, grain=0) + pot(st, .24, .4, 3 + s, .9).mv(s * 1.72, -Y0 - .7, .72) for s in (-1, 1)]; n = 17; t = np.arange(n); run = 5.0; ex = X0 + .85; o.append(boxes(np.c_[np.full(n, ex), Y0 - .3 - run + (t + .5) * run / n, z0 * 0 + (t + 1) * zu / n - .02], [[1.25, run / n + .04, .05]], .006, 'teak', wd * st.tints(n, .1, .02))[0:] if False else boxes(np.c_[np.full(n, ex), -Y0 + 1.0 + (t + .5) * run / n, (t + 1) * zu / n], [[1.25, run / n + .04, .05]], .006, 'teak', wd * st.tints(n, .1, .02))); o += [beams([(ex + s * .62, -Y0 + 1.0, .05)], [(ex + s * .62, -Y0 + 1.0 + run, zu - .05)], .06, .28, .006, 'teak', dk) for s in (-1, 1)] + [rail(st, (ex + .62, -Y0 + 1.1, .25), (ex + .62, -Y0 + 1.0 + run, zu + .05), .92, 'bar', 'teak', dk * 1.15, gap=.13, top=(.09, .07), post=1.6)]; o.append(boxes([[ex, -Y0 + 1.0 + run + .6, zu - .01]], [[1.3, 1.25, .06]], .006, 'teak', wd)); o += [boxes([[ex + .5, -Y0 + 1.0 + run + y, zu / 2]], [[.14, .14, zu]], .01, 'teak', dk) for y in (.1, 1.1)]; o.append(wall_lamp(st).mv(.95, -Y0 - .0, z0 + 2.4)); o.append(redlamp(st, .5, True).mv(0, -Y0 + 1.1, zu - .05))
    o += [pot(st, .2, .34, 30 + i, .9).mv(x, -Y0 + .55, zu + .05) for i, x in enumerate((-5.2, -2.2, 2.4, 6.6))]; c = lambda x, y, rz: (boxes([[0, 0, .40], [0, .28, .78]], [[.56, .56, .05], [.56, .05, .72]], .01, 'weave') + boxes([[sx * .26, sy * .26, .2] for sx in (-1, 1) for sy in (-1, 1)] + [[sx * .30, 0, .62] for sx in (-1, 1)], [[.045, .045, .40]] * 4 + [[.06, .60, .045]] * 2, .005, 'teak', dk)).rot('z', rz).mv(x, y, zu + .05); o += [c(-3.6, -Y0 + 1.2, 12), c(-4.7, -Y0 + 1.2, -20)]
    if Hh: o += [vines(st, 9, 6.5, 8, 3, size=.6).mv(-X0, -Y0 - .1, z0), vines(st, 12, 2.0, 9, 4, True, size=.6).mv(-3, -Y0 - 1.1, E - 1.9), edge(vines(st, 9, 6, 7, 5, size=.6), (X0, -Y0), (X0, Y0), z0), weeds(st, np.c_[g.random(130) * 20 - 10, -Y0 - .5 - g.random(130) ** 3 * 1.1, np.zeros(130)], 6, .6)]
    else: o += [bush(st, 1.7, .9, .8, i, (0, 0, 2), .36).mv(x, -Y0 - .75, 0) for i, x in enumerate((-7.4, -5.4, -3.4, 3.4, 5.4, 7.4))]
    return join(o).mv(-.5, .4, 0)
@asset('CondoBlock', 'City', 'คอนโดมิเนียมยุค 90')
def condo(st):
    """residential tower of the nineties for the skyline: louvred car park below, 17 floors of recessed balconies, stepped top"""
    g = RNG(61); Hh = st.k == 'H'; o = []; n, bw = 5, 4.2; W, D = n * bw, 14.; pk, nf, fh = 9.6, 17, 2.95; H = pk + nf * fh; wh = tc(st, '#dcd5c6', CREAM); c2 = tc(st, '#a9755c', CORAL); gy = tc(st, '#8f9391', PEACH); X0, Y0 = -W / 2, -D / 2; bd = 1.35
    def face(sd, lit):
        q = []; Z = pk + np.arange(nf) * fh; dh = [(j * bw + .45, z + .08, j * bw + 2.95, z + 2.35) for z in Z for j in range(n)]; wh_ = [(j * bw + 3.2, z + 1.05, j * bw + 3.85, z + 2.2) for z in Z for j in range(n)]
        q.append(wall(st, W, H - pk + .3, [(a, b, c, d) for a, b, c, d in dh + wh_], 'paint', .15, wh, 4.2, seed=sd, dirt=.8, z0=pk - .3).mv(0, bd, 0)); q.append(bars([v for a, b, c, d in dh for v in ((a, b, a + .05, d), (c - .05, b, c, d), ((a + c) / 2 - .04, b, (a + c) / 2 + .04, d), (a, d - .05, c, d), (a, b, c, b + .05))], bd + .06, .05, 0, 'metal', tc(st, '#c9cac6', CREAM)))
        ck = [T.ROOM['curtain'], T.ROOM['blind'], T.ROOM['dark']]; cl = [T.cell(g.choice(ck[i])) for i in g.choice(3, len(dh), p=(.55, .2, .25) if not Hh else (.1, .1, .8))]
        for i in lit: cl[i] = T.cell(14 + i % 2)
        t = np.full((len(dh), 3), 1.) * (.8 + .35 * g.random((len(dh), 1))); q.append(quads(rq(dh, bd + .11), 'cityroom', cuv(cl), t)); q.append(quads(rq(wh_, bd + .10), 'cityroom', cuv([T.cell(6 + i % 2) for i in range(len(wh_))]))); q.append(quads(rq([dh[i] for i in lit], bd + .13), glows(st) if not Hh else 'glow')) if False else None
        # balcony slabs, side walls, parapets that alternate
        q.append(boxes(np.c_[np.full(nf + 1, W / 2), np.full(nf + 1, bd / 2), np.r_[Z, H] - .06], [[W, bd, .20]], .015, 'paint', wh * .95, grain=0)); xs = np.arange(n + 1) * bw; q.append(boxes(np.c_[xs, np.full(n + 1, bd / 2 - .05), np.full(n + 1, (pk + H) / 2)], np.c_[np.where((np.arange(n + 1) % n) == 0, .34, .22), np.full(n + 1, bd + .1), np.full(n + 1, H - pk)], .02, 'paint', wh, grain=0))
        for j in range(n):
            solid = j in (0, 4); z = Z + .5; gone = g.random(nf) < st.pick(0, .10, 0)
            if solid: q.append(boxes(np.c_[np.full(nf, (j + .5) * bw), np.full(nf, -.02), Z + .50], [[bw - .2, .12, 1.0]], .02, 'paint', c2, grain=0)); q.append(boxes(np.c_[np.full(nf, (j + .5) * bw), np.full(nf, -.04), Z + 1.03], [[bw - .18, .20, .07]], .01, 'paint', wh, grain=0))
            else:
                R_ = Z[~gone]; m = len(R_); q.append(boxes(np.c_[np.full(m, (j + .5) * bw), np.full(m, -.02), R_ + .16], [[bw - .2, .12, .32]], .015, 'paint', wh, grain=0)); q.append(beams(np.c_[np.full(m, j * bw + .1), np.full(m, .0), R_ + 1.02], np.c_[np.full(m, (j + 1) * bw - .1), np.full(m, .0), R_ + 1.02], .05, .05, 0, 'metal', gy)); k = 19 if not st.lod else 6; bx = np.tile(j * bw + .2 + (np.arange(k) + .5) / k * (bw - .4), m); bz = np.repeat(R_, k); q.append(beams(np.c_[bx, 0 * bx, bz + .32], np.c_[bx, 0 * bx, bz + 1.0], .018, .018, 0, 'metal', gy)) if st.lod < 2 else None
        k = [(j * bw + 3.5, z + 1.55 * 0 + .10) for z in Z for j in range(n) if g.random() < .8]; q.append(boxes([[x, .36, z + .34] for x, z in k], [[.78, .30, .56]], .02, 'metal', np.outer(.7 + .25 * g.random(len(k)), wh))); q.append(boxes([[x - .1, .205, z + .34] for x, z in k], [[.42, .012, .42]], .1, 'metal', (.16, .16, .17), grain=0))
        k = [(j * bw + .6 + g.random() * .4, z) for z in Z for j in range(n) if g.random() < st.pick(.42, .16, .4)]; o_ = [];  cc = [hexc(c) for c in ('#c9c2b4', '#6f8aa0', '#a0524a', '#d9c27a', '#59705c', '#3f4452', '#e2dfd6')]
        for x, z in k: m = int(g.integers(2, 5)); xx = x + np.arange(m) * .42; hh = .5 + .4 * g.random(m); o_.append(boxes(np.c_[xx, np.full(m, .50), z + 1.95 - hh / 2], np.c_[np.full(m, .36), np.full(m, .03), hh], 0, 'cloth', [cc[int(i)] * st.pick(1, .5, 1) for i in g.integers(0, 7, m)])); o_.append(rods([(x - .3, .5, z + 1.97)], [(x + m * .42, .5, z + 1.97)], .012, 4, 'steel'))
        q += o_ if not st.lod else []; q += [pipe(st, x, pk, H, .055, bd - .1, foot=False) for x in (bw * 1 + .18, bw * 3 + .18)]
        # car park: louvres between columns, shops at the street
        lz = np.arange(3.9, pk - .3, .42 * (1 if not st.lod else 2)); lz = lz[(lz < 6.4) | (lz > 6.9)]; q.append(boxes(np.array([((j + .5) * bw, .20, z) for z in lz for j in range(n) if g.random() > st.pick(0, .12, 0)]), [[bw - .4, .24, .05]], 0, 'metal', gy, None)); q.append(boxes(np.c_[xs, np.full(n + 1, .2), np.full(n + 1, pk / 2)], [[.5, .7, pk]], .03, 'paint', wh, grain=0)); q.append(quads(rq([(0, 3.1 if sd == 1 else 0, W, pk - .1)], 1.2), 'plaster', None, (.10, .10, .10))); q.append(boxes([[W / 2, .1, 3.45], [W / 2, .1, 6.65], [W / 2, 0, pk - .12]], [[W, .9, .5], [W, .8, .36], [W + .1, .9, .34]], .03, 'paint', wh, grain=0)); return q
    lf = sorted(int(i) for i in g.choice(nf * n, 13 if not Hh else 1, False)); f = face(1, lf); sh = [(j * bw + .35, 0, (j + 1) * bw - .35, 2.9) for j in range(n)]
    for j, (a, _, c, e) in enumerate(sh):
        if j == 2: f += [rooms([(a, 0, c, e)], .3, 5, (.5, .46, .4) if not Hh else (.12, .12, .12)), bars([(a, 0, a + .06, e), (c - .06, 0, c, e), (a, e - .5, c, e - .44), ((a + c) / 2 - .03, 0, (a + c) / 2 + .03, e)], .3, .06, .004, 'metal', gy), fluor(st, 1.2).mv((a + c) / 2, 1.6, e), quads(rq([(a + .06, .02, (a + c) / 2 - .6, e - .5), ((a + c) / 2 + .6, .02, c - .06, e - .5)], .33), 'cityroom', cuv([T.cell(6), T.cell(7)])), boxes([[(a + c) / 2, -1.2, 3.30]], [[bw + .4, 2.8, .34]], .02, 'paint', c2, grain=0), boxes([[(a + c) / 2, -1.22, 3.30 + dz] for dz in (-.19, .20)], [[bw + .5, 2.86, .07]], .012, 'paint', wh, grain=0), boxes([[(a + c) / 2, -2.64, 3.30]], [[bw - 1.4, .03, .13]], .005, 'metal', wh), fluor(st, 1.2, st.pick(True, False, True)).mv((a + c) / 2, -1.3, 3.075), rods([((a + c) / 2 + s * 1.9, -2.35, 0) for s in (-1, 1)], [((a + c) / 2 + s * 1.9, -2.35, 3.2) for s in (-1, 1)], .07, 10, 'metal', gy)]
        else: f += [shop(st, c - a, e, 3.2, 60 + j, True, stock=not Hh).mv(a, .32, 0), at(roller(st, c - a, e, st.pick((.95, .9, 0, .93, .95)[j], (0, .5, 0, 0, .1)[j], .95), None, j), a, .12), sign(st, (21, 23, 0, 42, 22)[j], 2.6, .65, .1).mv((a + c) / 2, -.36, 3.42)]
    o.append(edge(join(f), (X0, Y0), (-X0, Y0))); o.append(edge(join(face(2, sorted(int(i) for i in g.choice(nf * n, 6 if not Hh else 0, False)))), (-X0, -Y0), (X0, -Y0)))
    for a, b, sd in (((-X0, Y0), (-X0, -Y0), 3), ((X0, -Y0), (X0, Y0), 4)): hh = [(x, pk + i * fh + 1.0, x + 1.0, pk + i * fh + 2.2) for i in range(nf) for x in (3.0, D - 4.0)]; hs = [(D / 2 - .5, pk + i * fh + .4, D / 2 + .5, pk + i * fh + 2.5) for i in range(nf)]; o.append(edge(wall(st, D, H, hh + hs, 'paint', .2, wh * .97, 4.2, seed=sd, dirt=.8) + quads(rq(hh, .14), 'cityroom', cuv([T.cell(6 + i % 2) for i in range(len(hh))])) + bars([v for a_, b_, c_, d_ in hh for v in ((a_, b_, a_ + .05, d_), (c_ - .05, b_, c_, d_), ((a_ + c_) / 2 - .025, b_, (a_ + c_) / 2 + .025, d_))], .08, .05, 0, 'metal', gy) + quads(rq(hs, .19), 'plaster', None, (.07, .07, .07)) + boxes([(D / 2, .10, b_ + .1 + k * .3) for _, b_, _, _ in hs for k in range(7)], [[1.0, .10, .05]], 0, 'paint', wh * .9) + sills(st, hh, 'paint', wh) + bars([(0, pk + i * fh - .10, D, pk + i * fh + .02) for i in range(0, nf, 1)], -.03, .05, 0, 'paint', wh * .92, grain=0) + bars([(D / 2 - 1.1, pk, D / 2 - .8, H), (D / 2 + .8, pk, D / 2 + 1.1, H)], -.16, .2, .02, 'paint', c2, grain=0) + pipe(st, 1.4, 0, H, .06) + pipe(st, D - 1.4, 0, H, .06), a, b))
    P = rectp(X0, Y0, -X0, -Y0); o.append(slab(P, H + .02, 'concrete', (.75, .74, .72))); o.append(crumble(st, ring(st, P, [(0, H), (.12, H + .05), (.12, H + 1.1), (-.12, H + 1.1), (-.12, H)], 'paint', .03, .015, st.pick(4, .7, 4), wh, 1.2), H + 1.1, .7, 4)); q = rectp(-5.4, -3.4, 5.4, 4.2); o.append(block(st, q, H, H + 4.4, 'paint', wh, seed=4)); o.append(ring(st, q, [(0, H + 4.3), (.35, H + 4.4), (.35, H + 4.75), (-.2, H + 4.8)], 'paint', .02, .02, tint=c2)); q2 = rectp(-3.0, -2.2, 3.0, 3.0); o.append(block(st, q2, H + 4.4, H + 7.2, 'paint', wh, seed=5)); o.append(gab(st, 2.9, -4.0, 4.6, H + 9.6, H + 7.1, tint=st.pick((.7, .82, .72), (1, 1, 1), (1, 1, 1)), bow=.05, fin=None, board=False, seed=2)); o += [tank(st, .9, 2.1).mv(x, 4.9, H + .1) for x in (-8.5, -6.5, 6.5, 8.5)] + [antenna(st, 4, 3).mv(-4, 0, H + 4.5), lathe([(1.0, 0), (.95, .1), (.6, .28), (.02, .36)], 20, 'metal', cap=False).tint((.8, .8, .78)).rot('x', 55).mv(4.0, -3.0, H + 5.6), beams([(8.6, -4.6, H)], [(8.6, -4.6, H + 6)], .08, .08, 0, 'metal', (.6, .3, .25))]; o.append(balls([(8.6, -4.6, H + 6.1)], .13, (1, 1, 1), 'glowred'))
    o.append(boxes([[0, -1.0, .07]], [[W + 2, D + 4.5, .14]], .02, 'concrete')); 
    if Hh: o += [vines(st, 16, 11, 12, 3, size=1.0).mv(X0, Y0 - .3, 0), vines(st, 9, 9, 7, 5, True, size=1.0).mv(2, Y0 - .25, H - 9), edge(vines(st, 12, 14, 8, 6, size=1.0), (-X0, Y0), (-X0, -Y0)), weeds(st, np.c_[g.random(90) * 22 - 11, Y0 - 1.6 - g.random(90) ** 3 * 1.4, np.zeros(90)], 6, .7)]
    return join(o)
def stall(st, w=2.2, seed=0, roof=None):
    """night market stall: folding table, goods, rack, bare bulbs, canvas roof"""
    g = RNG(seed + 5); Hh = st.k == 'H'; o = [counter(st, w, .95, .76, seed, not Hh, fine=True)] if g.random() < .5 else [boxes([[0, 0, .74]], [[w, .9, .04]], .01, 'teak', tc(st, '#8a6a4c', GOLD)), quads([[(-w / 2, -.46, .1), (w / 2, -.46, .1), (w / 2, -.46, .765), (-w / 2, -.46, .765)]], 'cloth', None, tc(st, ('#7c2f3a', '#31506e', '#4f6b3a')[seed % 3], CORAL))]
    if len(o) == 2 and not Hh: k = 26; C = np.c_[g.random(k) * (w - .3) - w / 2 + .15, g.random(k) * .7 - .35, np.full(k, .80)]; pal = [hexc(c) for c in ('#b8452f', '#e0b23c', '#2f6f7a', '#8a3f6b', '#e8e0cf', '#5a7a3a', '#c8823a')]; s = .10 + .14 * g.random((k, 1)) * ar(1, 1, .5); C[:, 2] = .76 + s[:, 2] / 2; o.append(boxes(C, s, .012, 'cloth', [pal[i] for i in g.integers(0, 7, k)], rots('z', g.random(k) * 360)))
    o.append(rack(st, w * .8, 1.7, seed).mv(0, .72, 0)) if g.random() < .7 and not Hh else None; Pz = 2.35; o.append(rods([(x, y, 0) for x in (-w / 2, w / 2) for y in (-.55, .95)], [(x, y, Pz + (.25 if y > 0 else 0)) for x in (-w / 2, w / 2) for y in (-.55, .95)], .022, 6, 'steel')); o.append(awning(st, w + .1, 1.7, .42, tc(st, ('#a83a32', '#2f5f8a', '#d9cfae', '#3f7a4f')[seed % 4], CORAL), stripes=0 if seed % 2 else 2, seed=seed).mv(-w / 2 - .05, 1.0, Pz + .30)); on = not Hh or seed % 7 == 3; o.append(rods([(0, .1, Pz - .25)], [(0, .1, Pz + .1)], .008, 4, 'rubber')); o.append(balls([(0, .1, Pz - .30)], .055, (1, 1, 1), 'glow' if on else 'plastic')); return join(o)
@asset('NightBazaarArcade', 'City', 'ไนท์บาซาร์ อาคารร้านค้า')
def bazaar(st):
    """two-storey market arcade of the eighties with three Lanna gables, stalls on the pavement and strings of lamps"""
    g = RNG(67); Hh = st.k == 'H'; o = []; W, D = 17.4, 8.6; n = 5; b = W / n; f1, f2 = 3.7, 3.1; H = f1 + f2; x0, y0 = -W / 2, -D / 2; ba = tc(st, '#cdb596', CREAM); br = tc(st, '#6b4530', PLUM); rt = st.pick((.95, .78, .68), (1, 1, 1), (1, 1, 1)); rf = []
    o.append(boxes([[0, -1.2, .08]], [[W + 1, D + 4.4, .16]], .02, 'concrete')); o.append(slab(rectp(x0, y0 - .4, -x0, -y0), .165, 'cityterrazzo'))
    # columns with brackets, back shops, upper gallery
    X = x0 + np.arange(n + 1) * b; o.append(lean(st, boxes(np.c_[X, np.full(n + 1, y0), np.full(n + 1, f1 / 2 + .1)], [[.36, .36, f1]], .03, 'teakdark', br * 1.5), .4, 3)); o.append(boxes(np.c_[X, np.full(n + 1, y0), np.full(n + 1, .4)], [[.52, .52, .5]], .03, 'brickwall', kb(st))); o.append(beams([(x + s * .16, y0, f1 - .95) for x in X for s in (-1, 1) if x0 - .01 < x + s < -x0 + .01], [(x + s * .85, y0, f1 - .10) for x in X for s in (-1, 1) if x0 - .01 < x + s < -x0 + .01], .10, .14, .01, 'teakdark', br * 1.5))
    o.append(boxes([[0, y0, f1 + .06]], [[W + .4, .34, .36]], .02, 'teakdark', br * 1.4)); o.append(boxes([[0, y0 + 1.1, f1 + .15]], [[W, 2.6, .14]], .01, 'concrete')); hs = [(i * b + .22, 0, (i + 1) * b - .22, 2.9) for i in range(n)]; o.append(edge(wall(st, W, f1 + .1, hs, 'paint', .15, ba, seed=1), (x0, y0 + 2.2), (-x0, y0 + 2.2), .165))
    for i, (a, _, c, e) in enumerate(hs): o.append(shop(st, c - a, e, 3.6, 70 + i, True, stock=not Hh or i == 1).mv(x0 + a, y0 + 2.36, .166)); o.append(at(roller(st, c - a, e, st.pick(.95, (0, .85, .3, 0, 0)[i], .95), None, i), x0 + a, y0 + 2.26, .165)); o.append(sign(st, (26, 27, 18, 19, 16)[i], 2.0, .5, .1, lamp=not Hh).mv(x0 + (a + c) / 2, y0 + 2.18, 3.42)); o.append(redlamp(st, .62, st.pick(True, 2 * (i == 3), True)).mv(x0 + (i + .5) * b, y0 + 1.0, f1 + .05))
    uh = [(i * b + .5, .0 if i % 2 else .8, (i + 1) * b - .5, 2.3) for i in range(n)]; o.append(edge(wall(st, W, f2 + .3, uh, 'plaster', .06, (.12, .1, .09), seed=2, dirt=0).mv(0, .12, 0) + wins(st, uh, .08, 4, (.76,), tint=br * 1.5, m='teakdark', seed=3, lit=(1, 2, 4) if not Hh else (2,), glow='glow') + boxes(np.array([(x, .06, f2 / 2 + .15) for x in np.arange(.09, W, .18) if not any(a - .02 < x < c + .02 for a, _, c, _ in uh)]), [[.165, .03, f2 + .3]], 0, 'teak', br * 1.9) + bars([v for a, z, c, e in uh for v in ((a, e, c, f2 + .3),)] + [(a, 0, c, z) for a, z, c, e in uh if z > 0], .06, .03, 0, 'teak', br * 1.8), (x0, y0 + 1.5), (-x0, y0 + 1.5), f1 + .22)); o += [rail(st, (X[i] + .1, y0, f1 + .24), (X[i + 1] - .1, y0, f1 + .24), .95, 'bar', 'teakdark', br * 1.6, gap=.12, top=(.08, .06), post=9) for i in range(n) if not (Hh and i == 3)]; o.append(boxes(np.c_[X, np.full(n + 1, y0), np.full(n + 1, f1 + f2 / 2 + .2)], [[.20, .20, f2 + .1]], .015, 'teakdark', br * 1.5))
    P = rectp(x0, y0 + 2.2, -x0, -y0); o += [edge(wall(st, np.linalg.norm(P[(i + 1) % 4] - P[i]), H + .3, [(2.0 + j * 3.4, z, 3.2 + j * 3.4, z + 1.3) for z in (1.0, f1 + .9) for j in range(1 if i != 2 else 4)], 'paint', .18, ba, seed=i + 4) + wins(st, [(2.0 + j * 3.4, z, 3.2 + j * 3.4, z + 1.3) for z in (1.0, f1 + .9) for j in range(1 if i != 2 else 4)], .1, 2, tint=br * 1.4, seed=i) + pipe(st, .4, 0, H) + ac(st, i).mv(4.2 if i == 2 else 5.0, 0, 2.6), P[i], P[(i + 1) % 4]) for i in (1, 2, 3)]
    E = H + .30; o.append(slab(rectp(x0 - .1, y0 - .1, -x0 + .1, -y0 + .1), E - .02, 'teakdark', br, False)); rf.append(gab(st, D / 2 + 1.1, x0 - .7, -x0 + .7, E + 3.6, E - .05, tint=rt, bow=.18, fin='kalae', bw=.24, seed=3, split=.6).rot('z', 90))
    for i, (x, w_) in enumerate(((-b * 1.75, 2.3), (0, 3.1), (b * 1.75, 2.3))): rf.append(gab(st, w_, y0 - 1.5, -.6, E + w_ * 1.12, E + .05, tint=rt, bow=.14, fin='kalae', bw=.26, seed=6 + i, face=False, soffit=False).mv(x, 0, 0))
    o.append(sag(st, join(rf), 4.4, .20, E, E + 3, x0, 5)); o.append(boxes([[0, y0 - .28, f1 + .10]], [[7.4, .12, .95]], .02, 'metal', tc(st, '#5e1f1f', ROSE))); o.append(text(st, 'bazaar', .46, .05, 'metal', tc(st, '#f0c766', GOLD, '#8f8258')).mv(0, y0 - .34, f1 - .20)); o.append(text(st, 'bazen', .20, .03, 'metal', tc(st, '#f0e6cf', CREAM, '#8f8b7c')).mv(0, y0 - .34, f1 + .36)) if False else None; o += [balls([(x, y0 - .40, z) for x in np.linspace(-3.6, 3.6, 25) for z in (f1 - .33, f1 + .53)], .035, (1, 1, 1), 'glow' if not Hh else 'plastic')]
    o += [stall(st, 2.3, i, None).mv(x, y0 - 2.15, .16) for i, x in enumerate((-7.2, -4.4, -1.6, 1.6, 4.4, 7.2)) if not (Hh and i in (1, 4))]
    if not st.lod:
        for i in range(n): t = np.linspace(0, 1, 13); q = np.c_[X[i] + t * b, y0 - .3 - 3.0 * t * (1 - t) * 0 - .25 - .0 * t, f1 + 1.15 - .55 * 4 * t * (1 - t)]; o.append(sweep(q, circ(.008, 4), 'rubber', cap=False)); k = np.arange(1, 12); k = k if not Hh else k[g.random(11) < .5]; o.append(balls(q[k] - ar(0, 0, .06), .04, (1, 1, 1), 'glow' if not Hh else 'plastic'))
    if Hh: o += [vines(st, 7, 6.5, 8, 3, size=.65).mv(x0, y0 - .1, .1), edge(vines(st, 6, 6, 6, 4, size=.65), P[1], P[2]), weeds(st, np.c_[g.random(90) * 17 - 8.5, y0 - .8 - g.random(90) ** 3 * 2.4, np.full(90, .16)], 6, .4), boxes([[4.6, y0 - 2.0, .5]], [[1.6, .06, .9]], .01, 'teak', None, rots('x', [62.]))]
    return join(o).mv(0, 1.0, 0)
@asset('OldCinema', 'City', 'โรงภาพยนตร์เก่า')
def cinema(st):
    """stand-alone cinema of the fifties: stepped concrete front with a tall fin, deep marquee, poster cases, ticket window, plain hall behind"""
    g = RNG(71); Hh = st.k == 'H'; o = []; W, D, H = 18., 22., 9.2; x0, y0 = -W / 2, -D / 2; cr = tc(st, '#dccfae', CREAM); gn = tc(st, '#7a9088', TEAL); rd = tc(st, '#8f3a32', CORAL); dk = tc(st, '#3a3a38', PLUM); fy = y0
    # street front in three depths
    lob = [(4.2, .0, 6.9, 2.7), (7.3, .0, 10.0, 2.7), (10.4, 0, 13.1, 2.7)]; case = [(.8, .7, 2.2, 2.7), (2.5, .7, 3.9, 2.7), (15.9, .7, 17.3, 2.7)]; tick = [(13.7, .95, 15.3, 2.3)]; f = [wall(st, W, H, lob + tick, 'paint', .35, cr, seed=1)]
    f.append(rooms([(4.2, 0, 13.1, 2.7)], .35, 4.5, (.42, .36, .28) if not Hh else (.10, .10, .09))); f.append(boxes([[(6.9 + 7.3) / 2, .2, 1.35], [(10.0 + 10.4) / 2, .2, 1.35]], [[.4, .4, 2.7]] * 2, .02, 'citytile', gn)); 
    for i, (a, _, c, e) in enumerate(lob):                                     # folding steel gates, some open
        op = st.pick((.75, .2, .75), (.05, .0, .35), (.7, .7, .7))[i]; k = 9; xx = a + .05 + np.linspace(0, 1, k) * (c - a - .1) * (1 - op); f.append(boxes(np.c_[xx, np.full(k, .16), np.full(k, e / 2)], [[.03, .03, e]], 0, 'metal', dk * 1.3)); f.append(beams([(p, .16, z) for p in xx[:-1] for z in np.arange(.1, e - .3, .5)], [(p, .16, z + .42) for p in xx[1:] for z in np.arange(.1, e - .3, .5)], .02, .008, 0, 'metal', dk * 1.3)); f.append(beams([(p, .165, z + .42) for p in xx[:-1] for z in np.arange(.1, e - .3, .5)], [(p, .165, z) for p in xx[1:] for z in np.arange(.1, e - .3, .5)], .02, .008, 0, 'metal', dk * 1.3))
    f.append(boxes([[8.6, 3.4, .55]], [[3.4, .7, 1.1]], .02, 'teak', (.7, .55, .42))); f.append(quads([[(5, 4.8, .7), (12.4, 4.8, .7), (12.4, 4.8, 2.4), (5, 4.8, 2.4)]], 'cityroom', cuv([T.cell(12)]), ar(1, 1, 1) * st.pick(1, .4, 1))); f += [fluor(st, 1.2, i != 1).mv(5.6 + i * 3.1, 1.8, 2.7) for i in range(3)]
    for i, (a, b, c, e) in enumerate(case): f += [bars([(a, b, a + .08, e), (c - .08, b, c, e), (a, b, c, b + .08), (a, e - .08, c, e)], -.12, .14, .012, 'metal', gn), quads(rq([(a + .08, b + .08, c - .08, e - .08)], -.03), 'cityroom', cuv([T.cell((12, 13, 13)[i])]), ar(1, 1, 1) * st.pick(1, .62, 1)), fluor(st, 1.0, True).mv((a + c) / 2, -.16, e + .10)]
    a, b, c, e = tick[0]; f += [bars([(a, b, a + .07, e), (c - .07, b, c, e), (a, e - .07, c, e), (a, b, c, b + .06), ((a + c) / 2 - .025, b, (a + c) / 2 + .025, e)], .05, .06, .008, 'teakdark', None), boxes([[(a + c) / 2, -.12, b - .02]], [[1.9, .42, .07]], .012, 'cityterrazzo'), sign(st, 45, 1.5, .37, .06).mv((a + c) / 2, -.02, e + .3), rooms([(a, b, c, e)], .3, 1.6, (.5, .45, .35) if not Hh else (.14, .13, .1)), balls([((a + c) / 2, .8, e - .1)], .07, (1, 1, 1), 'glow'), quads(rq([(a + .07, b + .06, (a + c) / 2 - .03, e - .07)], .09), 'cityroom', cuv([T.cell(6)]))]; f.append(bars([(0, 0, 4.1, .55), (13.2, 0, W, .55)], -.05, .06, .01, 'citytile', gn))
    # marquee with bulbs and changeable letters
    mz, md = 3.35, 2.9; P = ar((1.2, .05), (1.2, -md + .9), (2.2, -md), (W - 2.2, -md), (W - 1.2, -md + .9), (W - 1.2, .05)); P = P if area(P) > 0 else P[::-1]; f.append(ring(st, P, [(-.25, mz), (0, mz + .05), (0, mz + .22), (-.06, mz + .24), (-.06, mz + 1.02), (0, mz + 1.05), (0, mz + 1.22), (-.25, mz + 1.27)], 'paint', .02, .015, 3, cr)); f.append(ring(st, off(P, -.045), [(0, mz + .25), (0, mz + 1.01)], 'plastic', .02, 0, 3, (.92, .88, .74) if not Hh else (.34, .33, .28), 0)); f.append(slab(off(P, -.22), mz + 1.2, 'concrete')); f.append(slab(off(P, -.2), mz + .02, 'paint', cr * .85, False)); f += [text(st, 'cinema', .52, .03, 'metal', rd if not Hh else rd * .7).mv(W / 2, -md - .02 + .06, mz + .36)]
    bl = np.array([(x, y, mz - .02) for x in np.arange(2.0, W - 1.6, .62) for y in (-2.4, -1.6, -.8)]); on = g.random(len(bl)) < (.92 if not Hh else .0); f.append(balls(bl[on], .055, (1, 1, 1), 'glow')); f.append(balls(bl[~on], .055, (.6, .6, .55), 'plastic')); f.append(beams([(3, -.0, mz + 3.0), (W - 3, 0, mz + 3.)], [(3.0, -md + .4, mz + 1.2), (W - 3., -md + .4, mz + 1.2)], .05, .05, 0, 'metal', dk))
    # upper front: ribbed centre, stepped parapet, side windows, tall fin with vertical letters
    st3 = [(3.4, 14.6, H + .0, .45), (4.8, 13.2, H + 1.5, .70), (6.2, 11.8, H + 2.7, .95)]; 
    for i, (a, b, z, d) in enumerate(st3): f.append(crumble(st, block(st, rectp(a, -d, b, .6), mz + 1.25, z, 'paint', cr * (1 - .03 * i), seed=i, seg=st.pick(2.4, .6, 2.4)), z, .5, 20 + i)); f.append(ring(st, rectp(a, -d, b, .6), [(0, z - .30), (.10, z - .26), (.10, z - .05), (0, z)], 'paint', .02, .012, tint=gn))
    f.append(boxes(np.c_[np.linspace(6.6, 11.4, 9), np.full(9, -1.05), np.full(9, 7.05)], [[.16, .24, 4.7]], .03, 'paint', gn, grain=0)); f.append(boxes([[2.0, -.03, H - .5], [16.0, -.03, H - .5]], [[2.8, .2, .14]] * 2, .02, 'paint', gn)); uw = [(.9, 5.6, 2.9, 7.6), (15.1, 5.6, 17.1, 7.6)]; f += [quads(rq(uw, -.012), 'plaster', None, (.06, .06, .06)), breeze(st, 2.0, 2.0, .33, .14, 'concrete', cr).mv(.9, -.02, 5.6), breeze(st, 2.0, 2.0, .33, .14, 'concrete', cr).mv(15.1, -.02, 5.6), sills(st, uw, 'paint', gn, lintel=True)]
    fx = 14.6; q = [block(st, rectp(fx, -1.9, fx + .55, .4), mz + 1.2, H + 5.0, 'paint', rd, seed=5), bars([(fx - .06, z, fx + .61, z + .12) for z in (H + 3.9, H + 4.2, H + 4.5)], -2.05, 2.3, .02, 'paint', cr)]; w = tc(st, '#f2e2b0', CREAM, '#9a9070')
    for s_ in (-1, 1): t_ = text(st, 'cinen', .95, .07, 'metal', w).rot('y', 90 * s_ * -1).rot('z', 90 * s_); q.append(t_.mv(fx + .275 + s_ * .285, -.75 - .475 * s_ * 0 + .0, H + .5))
    q.append(boxes([[fx + .275, -1.98, z] for z in np.arange(mz + 1.9, H + 3.6, .42)], [[.30, .06, .06]], .01, 'metal', dk)); f.append(lean(st, join(q).mv(-fx, 0, -mz), .7, 2).mv(fx, 0, mz))
    f += [rods([(fx + .1, -1.98, mz + 1.6)], [(fx + .1, -1.98, H + 4.9)], .03, 6, 'glowred' if not Hh else 'glowred') if not Hh else rods([(fx + .1, -1.98, mz + 1.6)], [(fx + .1, -1.98, mz + 3.4)], .03, 6, 'glowred')]; f.append(boxes([[7.7 + .9, -.98, 9.0]], [[2.6, .10, 2.0]], .02, 'paint', cr)) if False else None; f.append(lathe([(.95, 0), (.95, .10), (.80, .14), (.74, .08), (.02, .08)], st.n(28), 'paint', cap=False).tint(cr).rot('x', 90).mv(9.0, -.95, H + 1.35)); f.append(prism([(math.sin(a) * r, math.cos(a) * r) for a, r in zip(np.arange(10) * np.pi / 5, [.62, .26] * 5)], .10, .015, 'metal').tint(tc(st, '#c9a24a', GOLD)).mv(9.0, -1.06, H + 1.35)); o.append(edge(join(f), (x0, fy), (-x0, fy), .15))
    # hall
    for i, (a, b, L) in enumerate((((-x0, y0), (-x0, -y0), D), ((-x0, -y0), (x0, -y0), W), ((x0, -y0), (x0, y0), D))):
        k = int(L // 4); h = [(4.0 * j + 1.5, 6.6, 4.0 * j + 2.9, 7.3) for j in range(k)] + ([(4.0 * j + 1.6, 0, 4.0 * j + 2.9, 2.2) for j in (1, 3)] if i != 1 else []); o.append(edge(wall(st, L, H - .4, h, 'paint', .2, cr * .93, seed=i + 6, dirt=1.3) + quads(rq(h[:k], .16), 'plaster', None, (.05, .05, .05)) + boxes([((q[0] + q[2]) / 2, .08, q[1] + .08 + m * .13) for q in h[:k] for m in range(5)], [[1.4, .12, .02]], 0, 'concrete', None, rots('x', np.full(5 * k, 30.))) + bars([v for q in h[k:] for v in ((q[0], 0, (q[0] + q[2]) / 2 - .01, q[3]), ((q[0] + q[2]) / 2 + .01, 0, q[2], q[3]))], .08, .05, .006, 'teak', gn) + boxes([[4.0 * j, -.10, (H - .4) / 2] for j in range(k + 1)], [[.34, .24, H - .4]], .02, 'paint', cr * .9, grain=0) + sills(st, h[:k], 'paint', cr) + pipe(st, 3.4, 0, H - .4) + pipe(st, L - 3.4, 0, H - .4) + join([ac(st, j).mv(5.4 + j * 1.0, 0, 3.2) for j in range(2)]), a, b, .15))
    rf = gab(st, W / 2 + .35, y0 + .8, -y0 + .4, H + 3.0, H - .35, 'metal', tc(st, '#8d8f88', ROSE), 0., 'teakdark', None, None, board=False, seed=5) if False else None; o.append(slab(rectp(x0, y0, -x0, -y0), H - .5, 'concrete', (.3, .3, .3))); a = math.degrees(math.atan2(2.6, W / 2)); L = math.hypot(2.6, W / 2) + .35; rr = [corr(st, D - .8, L, .2, .03, 'metal', tc(st, '#8a8a82', ROSE), 3 + s).rot('x', a).mv(0, -W / 2 - .35, 0).rot('z', 90 * s) for s in (1, -1)]; rr = [q.mv(0, .6, H - .42) for q in rr]; o.append(sag(st, join(rr), 5., .18, H - .4, H + 2.2, y0, 7, 1)); o.append(beams([(0, y0 + .9, H + 2.26)], [(0, -y0 + .5, H + 2.26)], .5, .05, 0, 'metal', tc(st, '#7c7c75', ROSE))); o.append(prism([(x0 + .1, 0), (-x0 - .1, 0), (0, 2.6)], .15, 0, 'paint').tint(cr * .9).mv(0, -y0 - .1, H - .5)); o += [prism([(x0 + .1, 0), (-x0 - .1, 0), (0, 2.6)], .15, 0, 'paint').tint(cr * .9).mv(0, y0 + 1.0, H - .5)]; o += [lathe([(.28, 0), (.28, .5), (.46, .55), (.50, .8), (.30, 1.05), (.02, 1.12)], 14, 'metal', cap=False).tint((.7, .7, .68)).mv(0, y, H + 2.0) for y in (-4, 2, 8)]
    o.append(block(st, rectp(x0 - .2, y0 - 2.4, -x0 + .2, y0 + .1), 0, .15, 'concrete', capm='cityterrazzo')); o.append(boxes([[0, .2, .07]], [[W + .4, D, .14]], .02, 'concrete'))
    if Hh: o += [vines(st, 6, 8.5, 7, 3, size=.7).mv(x0, y0 - .1, .1), vines(st, 9, 1.8, 7, 4, True, size=.6).mv(-4, y0 - 2.9, 2.0), edge(vines(st, 16, 8, 9, 5, size=.8), (-x0, y0), (-x0, -y0)), weeds(st, np.c_[g.random(80) * 17 - 8.5, y0 - .4 - g.random(80) ** 3 * 2, np.full(80, .15)], 6, .45)]
    return join(o).mv(0, 1.2, 0)
@asset('GasStation', 'City', 'ปั๊มน้ำมันเก่า')
def gas(st):
    """small filling station: thin canopy on four posts, two islands with old pumps, office with a wide window, price sign"""
    g = RNG(73); Hh = st.k == 'H'; o = []; wh = tc(st, '#e6e2d6', CREAM); rd = tc(st, '#a8382e', CORAL); bl = tc(st, '#2f5570', PLUM); gy = tc(st, '#8b8d8a', PLUM); o.append(boxes([[0, 0, .05]], [[18, 14, .10]], .02, 'concrete')); X0, X1, Y0, Y1 = -8.2, 4.4, -5.6, 1.6; cz = 4.5; cx, cy = (X0 + X1) / 2, (Y0 + Y1) / 2
    q = [ring(st, rectp(X0, Y0, X1, Y1), [(-.06, cz), (0, cz + .03), (0, cz + .62), (-.06, cz + .68), (-.20, cz + .68)], 'metal', .06, .02, 1.8, rd, .6), ring(st, rectp(X0, Y0, X1, Y1), [(.006, cz + .20), (.012, cz + .21), (.012, cz + .42), (.006, cz + .43)], 'metal', .06, 0, 1.8, wh, .6), slab(rectp(X0 + .05, Y0 + .05, X1 - .05, Y1 - .05), cz + .01, 'metal', wh * .92, False), slab(rectp(X0 + .1, Y0 + .1, X1 - .1, Y1 - .1), cz + .55, 'metal', gy)]; q.append(boxes([[x, cy, cz + .004] for x in np.arange(X0 + .6, X1, .6)], [[.02, Y1 - Y0 - .1, .012]], 0, 'metal', wh * .55)); q += [quads([[(x - .55, y - .55, cz - .012), (x - .55, y + .55, cz - .012), (x + .55, y + .55, cz - .012), (x + .55, y - .55, cz - .012)]], 'glowwhite' if not Hh or (i == 2) else 'plastic', None, (1, 1, 1) if not Hh else (.4, .4, .38)) for i, (x, y) in enumerate(((-5.9, -3.9), (-5.9, -.2), (2.1, -3.9), (2.1, -.2)))]
    q.append(text(st, 'fuel', .40, .03, 'metal', bl).mv(cx, Y0 - .005, cz + .72)) if False else None; o.append(join(q).rot('y', st.pick(0, 2.4, 0)).mv(0, 0, st.pick(0, -.14, 0))); C = [(-6.2, cy), (2.4, cy)]
    for i, (x, y) in enumerate(C):
        o.append(block(st, rnd(rectp(x - .62, y - 2.6, x + .62, y + 2.6), .5, 5), .1, .28, 'concrete', capm='concrete')); o += [lean(st, boxes([[x, y + s * 2.05, cz / 2 + .1]], [[.30, .30, cz - .15]], .03, 'metal', wh) + boxes([[x, y + s * 2.05, .75]], [[.34, .34, .9]], .03, 'metal', rd), .7, i * 2 + s) for s in (-1, 1)]
        for j, s in enumerate((-.62, .62)):
            p = [boxes([[0, 0, .72]], [[.62, .44, 1.38]], .035, 'metal', wh if (i + j) % 2 else rd), boxes([[0, 0, 1.62]], [[.70, .46, .40]], .05, 'metal', wh), boxes([[0, 0, .06]], [[.70, .50, .12]], .02, 'metal', (.25, .25, .25))]
            for e in (-1, 1): f = [boxes([[0, -.232, 1.20]], [[.50, .03, .34]], .01, 'metal', (.10, .10, .10)), quads(rq([(-.20, 1.22, .20, 1.33), (-.20, 1.07, .20, 1.18)], -.250), 'paper', None, (.9, .88, .8) if not Hh else (.45, .43, .36)), bars([(-.18 + k * .075, 1.235 + r * -.15, -.145 + k * .075, 1.315 + r * -.15) for k in range(5) for r in (0, 1)], -.252, .003, 0, 'plastic', (.08, .08, .08)), sign(st, 47, .58, .145, .02).mv(0, -.225, 1.62)]; p.append(join(f).rot('z', 0 if e < 0 else 180))
            hq = catmull([(.36, 0, 1.25), (.50, -.05, 1.0), (.52, -.10, .45), (.46, -.06, .30), (.40, 0, .62), (.36, .02, .95)], 5); p += [tube(hq, .018, 6, 'rubber'), boxes([[.37, 0, 1.05]], [[.07, .10, .26]], .015, 'metal', (.2, .2, .2)), beams([(.40, -.02, 1.12)], [(.40, -.18, .98)], .03, .03, .005, 'steel')]; pp = join(p); pp = pp.rot('x', 7).rot('z', 9) if Hh and i == 1 and j == 0 else pp; o.append(pp.rot('z', 90).mv(x, y + s * 1.05, .28))
        o.append(lathe([(.17, .28), (.19, .32), (.19, .9), (.15, .93), (.02, .93)], 12, 'metal', cap=False).tint(gy).mv(x + .1, y - 2.35, 0) if i else rods([(x + dx, y - 2.45, .28) for dx in (-.3, .3)], [(x + dx, y - 2.45, 1.1) for dx in (-.3, .3)], .04, 8, 'metal', rd))
    # office and workshop
    ox0, ox1, oy0, oy1, h = -1.0, 8.4, 2.6, 6.4, 3.5; L = ox1 - ox0; hh = [(.5, .75, 3.4, 2.5), (3.7, 0, 4.7, 2.5), (5.4, 0, 8.7, 2.9)]; f = wall(st, L, h, hh, 'paint', .2, wh, seed=1) + ledge(st, [(0, 2.95), (.5, 3.0), (.5, 3.14), (0, 3.2)], 0, L, 'paint', rd, ends=True) + bars([(0, 0, .5, .75), (.5, 0, 3.4, .75), (4.7, 0, 5.4, .75)], -.03, .04, .01, 'citytile', bl); f += bars([(.5, .75, .57, 2.5), (3.33, .75, 3.4, 2.5), (.5, 2.43, 3.4, 2.5), (.5, .75, 3.4, .82), (1.92, .75, 1.98, 2.5), (.5, 2.0, 3.4, 2.05), (3.7, 0, 3.77, 2.5), (4.63, 0, 4.7, 2.5), (3.7, 2.0, 4.7, 2.06), (3.77, 0, 4.63, .1), (3.77, .95, 4.63, 1.03)], .08, .06, .005, 'metal', wh * .9)
    pn = [(.57, .82, 1.92, 2.0), (1.98, .82, 3.33, 2.0), (.57, 2.05, 3.33, 2.43), (3.77, .1, 4.63, .95), (3.77, 1.03, 4.63, 2.0), (3.77, 2.06, 4.63, 2.43)]; f += (quads(rq(pn, .12), 'cityroom', cuv([T.cell(c) for c in ((14, 15, 6, 7, 6, 7))])) if not Hh else shards(pn[:3], .12, g) + quads(rq(pn[3:], .12), 'cityroom', cuv([T.cell(6)] * 3)) + rooms([(.5, .75, 3.4, 2.5)], .2, 3, (.12, .12, .11)) + beams([(.4, -.04, 1.0), (.4, -.04, 2.3)], [(3.5, -.04, 2.4), (3.5, -.04, 1.2)], .02, .2, 0, 'teak')); f += at(roller(st, 3.3, 2.9, st.pick(.9, .25, .9), None, 3), 5.4, .1) + shop(st, 3.3, 2.9, 3.4, 5, True).mv(5.4, .3, 0); f += sign(st, 47, 1.7, .42, .06).mv(1.9, -.02, 2.76) + sign(st, 30, 1.2, .3, .06).mv(4.2, -.02, 2.76); o.append(edge(f, (ox0, oy0), (ox1, oy0), .1)); P = rectp(ox0, oy0, ox1, oy1); o += [edge(wall(st, np.linalg.norm(P[(i + 1) % 4] - P[i]), h, [(1.2, 1.4, 2.4, 2.3)], 'paint', .15, wh * .95, seed=i + 2) + wins(st, [(1.2, 1.4, 2.4, 2.3)], .08, 2, seed=i, tint=gy) + pipe(st, .3, 0, h) + (ac(st, 3).mv(3.4, 0, 1.7) if i == 1 else Part()), P[i], P[(i + 1) % 4], .1) for i in (1, 2, 3)]; o.append(slab(P, h, 'concrete')); o.append(crumble(st, ring(st, P, [(0, h + .02), (.05, h + .1), (.05, h + .65), (-.12, h + .65), (-.12, h)], 'paint', .02, .015, st.pick(3, .5, 3), wh), h + .65, .4, 5)); o.append(tank(st, .5, 1.3).mv(7.2, 5.4, h + .1))
    o.append(text(st, 'fuel', .46, .05, 'metal', rd if not Hh else rd * .8).mv(6.6, oy0 - .52, h + .06) if False else text(st, 'fuel', .42, .05, 'metal', rd).mv(5.6, oy0 - .06, h + .20))
    # price sign, tyres, drums, bin, air hose
    sx, sy = 7.6, -5.4; s_ = [boxes([[0, 0, .2]], [[1.6, .6, .3]], .03, 'concrete'), boxes([[-.55, 0, 2.9], [.55, 0, 2.9]], [[.12, .12, 5.6]], .012, 'metal', gy), boxes([[0, 0, 5.0]], [[1.9, .24, 1.3]], .05, 'metal', rd), text(st, 'fuel', .34, .03, 'metal', wh).mv(0, -.12, 4.9) if False else text(st, 'open', .30, .03, 'metal', wh).mv(0, -.12, 4.85)]; s_ += [boxes([[0, 0, 4.05 - i * .52]], [[1.5, .16, .46]], .02, 'metal', wh if i else bl) for i in range(3)] + [sign(st, (47, 45, 47)[i], 1.36, .34, .02).mv(0, -.08, 4.05 - i * .52) for i in range(3)]; o.append(lean(st, join(s_), 1.8, 4).mv(sx, sy, .1)); tr = lambda r=.31, w=.2: lathe([(r * .58, -w / 2), (r * .95, -w / 2), (r, -w * .32), (r, w * .32), (r * .95, w / 2), (r * .58, w / 2), (r * .58, -w / 2)], 18, 'rubber', cap=False)
    o += [tr().mv(8.0, 2.0, .2 + i * .21) for i in range(4 if not Hh else 2)] + [tr().rot('x', 90 - 12).mv(8.0 - i * .16, 2.35, .42).rot('z', 0) for i in range(0)] + [lathe([(.28, 0), (.29, .02), (.29, .30), (.30, .32), (.29, .34), (.29, .58), (.30, .60), (.29, .62), (.29, .86), (.28, .88), (.26, .86), (.02, .86)], 16, 'metal', cap=False).tint((rd, bl)[i % 2]).mv(-1.6 - i * .62, 3.3 + .1 * i, .1) for i in range(2)] + [boxes([[4.9, 2.42, .85]], [[.36, .30, 1.0]], .03, 'metal', rd)]
    o += [boxes([[x, 0 + y, .104]], [[.12, 4.2, .006]], 0, 'plastic', (.8, .74, .5) if not Hh else (.35, .33, .26)) for x, y in ((-7.4, -2), (-4.9, -2), (1.2, -2), (3.7, -2))] if not st.lod else []
    if Hh: o += [edge(vines(st, 8, 3.8, 6, 3, size=.6), P[1], P[2]), vines(st, 4, 3.4, 6, 4, size=.55).mv(ox0 + 5.5, oy0 - .1, .1), vines(st, 5, 1.5, 6, 5, True, size=.5).mv(X0 + .2, Y0 - .05, cz - 1.0), weeds(st, np.c_[g.random(110) * 17 - 8.5, g.random(110) * 13 - 6.5, np.full(110, .1)], 6, .4)]
    else: o.append(planter(st, 2.6, .7, .45, 3, False).mv(5.4, -5.9, .1))
    return join(o)
@asset('WatergateTower', 'City', 'หอประตูระบายน้ำเหมืองฝาย')
def sluice(st):
    """irrigation gate of the fifties: concrete piers across a canal, three steel gates, walkway, hoist house with a tile roof on top"""
    g = RNG(79); Hh = st.k == 'H'; o = []; n, b, pt = 3, 2.6, .7; W = n * b + (n + 1) * pt; x0 = -W / 2; H1, H2 = 4.6, 8.6; co = tc(st, '#b9b3a4', CREAM); gn = tc(st, '#4f6e63', TEAL); rt = st.pick((.95, .78, .68), (1, 1, 1), (1, 1, 1)); wh = tc(st, '#dcd6c6', PEACH); PX = x0 + pt / 2 + np.arange(n + 1) * (b + pt)
    for i, x in enumerate(PX): P = cham(rectp(x - pt / 2, -3.2, x + pt / 2, 3.2), .28); o.append(ring(st, P, [(.12, 0), (.12, .5), (0, .6), (0, H1 - .25), (.08, H1 - .2), (.08, H1)], 'concrete', .02, .015, 1.2, co, 1.4, i)); o.append(slab(P, H1, 'concrete')); o.append(boxes([[x, .25, (H1 + H2) / 2]], [[.50, 1.7, H2 - H1]], .04, 'concrete', co, grain=0)); o.append(boxes([[x + s * (pt / 2 + .0), .25, H1 / 2] for s in (-1, 1)], [[.06, .22, H1]], .01, 'metal', gn * .8))
    o.append(boxes([[0, .2, .15]], [[W, 6.0, .3]], .04, 'concrete', co * .9)); o.append(boxes([[0, .25, H2 - .3]], [[W + .1, 2.0, .6]], .04, 'concrete', co, grain=0)); o.append(boxes([[0, .25, H1 + 1.75]], [[W, .5, .35]], .03, 'concrete', co, grain=0))
    for i in range(n):                                                         # gates with ribs, stems and wheels
        x = x0 + pt + b / 2 + i * (b + pt); up = (.55, 1.7, .35)[i]; q = [boxes([[0, 0, 1.45]], [[b - .06, .05, 2.9]], .008, 'metal', gn)]; q.append(boxes([[0, -.09, z] for z in (.1, .75, 1.4, 2.05, 2.8)], [[b - .08, .14, .09]], .008, 'metal', gn * .9)); q.append(boxes([[dx, -.07, 1.45] for dx in (-.85, 0, .85)], [[.08, .10, 2.8]], .006, 'metal', gn * .9)); q.append(balls([(dx, -.17, z) for z in (.1, .75, 1.4, 2.05, 2.8) for dx in np.linspace(-1.15, 1.15, 8)], .022, gn, 'metal', top=True).rot('x', 0)) if not st.lod else None; q.append(boxes([[dx, -.02, 2.95] for dx in (-.8, .8)], [[.2, .16, .3]], .015, 'metal', gn * .8)); q = join(q); q = q.rot('y', 3.2) if Hh and i == 1 else q; o.append(q.mv(x, .25, .3 + up)); o.append(rods([(x + dx, .25, .3 + up + 3.0) for dx in (-.8, .8)], [(x + dx, .25, H2 + .55) for dx in (-.8, .8)], .035, 8, 'steel')); hz = H2 + .0
        o.append(boxes([[x + dx, .25, hz + .22] for dx in (-.8, .8)], [[.36, .42, .42]], .03, 'metal', gn)); o.append(rods([(x - .8, .25, hz + .28)], [(x + .8, .25, hz + .28)], .03, 8, 'steel')); wl = lathe([(.30, -.02), (.33, -.02), (.33, .02), (.30, .02), (.30, -.02)], st.n(20), 'metal', cap=False).tint(tc(st, '#a03a2e', CORAL)) + beams([(-.3, 0, 0), (0, -.3, 0)], [(.3, 0, 0), (0, .3, 0)], .03, .02, 0, 'metal', tc(st, '#a03a2e', CORAL)); o.append(wl.rot('x', 90).mv(x, -.10, hz + .45)); o.append(rods([(x, .0, hz + .28), ], [(x, -.12, hz + .45)], .025, 6, 'steel'))
        pw = 1.6 if not Hh else 1.6; pl = np.linspace(-.5, .5, 7); 
    # stop logs and walkways: low deck before the gates, high deck beside the hoists
    o.append(boxes([[0, -2.3, H1 + .09]], [[W + 1.6, 1.5, .18]], .02, 'concrete', co, grain=0)); L0, L1 = x0 - .8, -x0 + .8
    for y in (-2.98, -1.62): o.append(rail(st, (L0, y, H1 + .18), (L1, y, H1 + .18), 1.0, 'pipe', 'metal', gn if not Hh else gn * .9))
    hd = .25; dk = [(-1.95, -.80), (1.30, 2.45)]; o += [boxes([[0, (a + c) / 2, H2 - .06]], [[W + .4, c - a + .1, .12]], .01, 'concrete', co, grain=0) for a, c in dk]; o.append(rail(st, (x0 - .1, -1.9, H2), (-x0 + .1, -1.9, H2), 1.0, 'pipe', 'metal', gn)); o.append(beams([(x, -.7, H2 - 1.1) for x in PX], [(x, -1.85, H2 - .16) for x in PX], .14, .18, .01, 'concrete', co))
    # hoist house
    zt = H2 + 2.5; Q = rectp(x0 + .1, -.80, -x0 - .1, 2.45); hw = [(pt + i * (b + pt) - .1, .0, pt + i * (b + pt) + b - .1, 2.05) for i in range(n)]; 
    for i in range(4): a, c = Q[i], Q[(i + 1) % 4]; L = np.linalg.norm(c - a); h = hw if i == 0 else [(j * 3.3 + 1.0, .8, j * 3.3 + 2.4, 2.0) for j in range(1 if i != 2 else 3)]; o.append(edge(wall(st, L, 2.5, h, 'limewash', .18, wh, seed=i) + (sills(st, h, 'limewash', wh) + wins(st, h, .1, 3, tint=gn, seed=i, m='teak') if i else ledge(st, [(0, 2.12), (.1, 2.14), (.1, 2.26), (0, 2.28)], 0, L, 'limewash', wh)), a, c, H2))
    o.append(slab(off(Q, -.1), H2 + .01, 'concrete')); o.append(balls([(0, .9, zt - .45)], .10, (1, 1, 1), 'glow')); o.append(boxes([[0, .9, zt - .2]], [[.04, .04, .4]], 0, 'metal')); o.append(sag(st, hip(st, W / 2 + .75, 2.5, zt - .08, zt + 2.3, tint=rt, bow=.16, rl=W / 2 - 1.6, seed=4, eave=.14).mv(0, .82, 0), 3.4, .16, zt, zt + 2.2, x0, 3)); o.append(text(st, 'gate', .36, .05, 'metal', tc(st, '#3a5a50', PLUM, '#1f2421')).mv(0, .25 - 1.0, H2 - .47)); o.append(sign(st, 39, 1.1, .28, .03).mv(x0 + 1.2, -3.03, H1 + .72)) if False else None
    # ladder with cage, staff gauge, upstream steps
    lx = -x0 + .25; o.append(rods([(lx, y, H1 + .1) for y in (.05, .50)], [(lx, y, H2 + 1.0) for y in (.05, .50)], .022, 6, 'metal', gn)); z = np.arange(H1 + .35, H2 + .2, .30); o.append(rods(np.c_[np.full(len(z), lx), np.full(len(z), .05), z], np.c_[np.full(len(z), lx), np.full(len(z), .50), z], .014, 5, 'metal', gn)); o.append(boxes([[PX[1] - .0, -3.23, 1.9]], [[.22, .03, 2.8]], .004, 'metal', (.92, .92, .88) if not Hh else (.45, .45, .4))); o.append(boxes([[PX[1] - .04 + .05 * (i % 2), -3.25, .6 + i * .1] for i in range(26)], [[.10, .008, .05]], 0, 'metal', (.1, .1, .1))) if not st.lod else None; o.append(lathe([(.16, 0), (.2, .02), (.2, .1), (.05, .2)], 10, 'metal', cap=False).tint(gn).mv(PX[0], -2.3, H1 + .18)); o.append(lamp(st, 2.9, 1, on=st.pick(True, 2, True)).mv(PX[-1] + .1, -2.85, H1 + .18))
    for s in (-1, 1): P = [(s * (W / 2 + .0), -3.2), (s * (W / 2 + 1.7), -4.6), (s * (W / 2 + 1.7), 4.4), (s * (W / 2 + .0), 3.2)]; P = ar(*P); P = P if area(P) > 0 else P[::-1]; o.append(block(st, P, 0, H1 - .02, 'concrete', co * .96, seed=3 + s, seg=1.2, capm='paver'))
    if Hh: o += [vines(st, 5, 4.4, 5, 3, size=.55).mv(-x0 - 3.2, -3.4, .05), vines(st, 4.5, 3.4, 6, 4, True, size=.6).mv(x0, -3.1, H1 - 3.2), vines(st, 6, 2.6, 6, 5, True, size=.5).mv(-2.6, -.9, H2 - 2.8), weeds(st, np.c_[np.r_[g.random(40) * 1.5 + W / 2, -g.random(40) * 1.5 - W / 2], g.random(80) * 7 - 3.6, np.full(80, H1)], 6, .45)]
    else: o += [vines(st, 1.8, 2.8, 5, 4, True, size=.45).mv(x0 - .6, -3.45, H1 - 2.8)]
    return join(o)
# ------------------------------------------------------------------ bridges: all run along x, water level at z = 0
def laced(st, A, B, up, w=.24, d=.16, t=.05, tint=None, pitch=.34):
    """riveted built-up member: two channels w apart (along `up`), tied by zigzag lacing bars on both faces"""
    A, B = ar(*A), ar(*B); L = np.linalg.norm(B - A); T_ = (B - A) / L; X = nz(np.cross(T_, ar(*up))); U = np.cross(X, T_); o = [beams([A + U * s * (w / 2 - t / 2) for s in (-1, 1)], [B + U * s * (w / 2 - t / 2) for s in (-1, 1)], d, t, .006, 'metal', tint, up)]
    o.append(beams([A + U * s * (w / 2 - t - .02) + X * e * (d / 2 - .008) for s in (-1, 1) for e in (-1, 1)], [B + U * s * (w / 2 - t - .02) + X * e * (d / 2 - .008) for s in (-1, 1) for e in (-1, 1)], .016, .05, 0, 'metal', tint, up))
    if st.lod < 2:
        n = max(2, int(L / (pitch * (1 if not st.lod else 2)))); s = np.linspace(.06, 1 - .06, n + 1); k = np.arange(n); e = np.where(k % 2, 1, -1)[:, None]; h = w / 2 - t - .01
        for f in (-1, 1): P = A + (B - A) * s[:-1, None] + U * h * e + X * f * (d / 2 + .004); Q = A + (B - A) * s[1:, None] - U * h * e + X * f * (d / 2 + .004); o.append(beams(P, Q, .010, .042, 0, 'metal', None if tint is None else tint * .92, up))
    return join(o)
def rivets(st, P, n, r=.017, tint=None):
    """domed heads at P with outward direction n (one for all)"""
    if st.lod or not len(P): return Part()
    q = balls(np.zeros((len(P), 3)), r, (1, 1, 1), 'metal', .6, True); k = len(q.v) // len(P); q = q if abs(n[2]) > .5 else q.rot('x', 90 if n[1] < 0 else -90); q = q.cp(v=q.v + np.repeat(np.asarray(P, float), k, 0)); return q.tint(tint) if tint is not None else q
def cutwater(st, x0, x1, hw, z0, z1, m='concrete', tint=None, bat=.12, seed=0):
    """bridge pier between x0 and x1, long in y with rounded ends"""
    t = np.linspace(0, np.pi, st.n(10, 5)); r = (x1 - x0) / 2; P = np.r_[np.c_[(x0 + x1) / 2 + r * np.cos(t + np.pi), -hw + r * 1.5 * np.sin(t + np.pi)], np.c_[(x0 + x1) / 2 + r * np.cos(t), hw + r * 1.5 * np.sin(t)]]; h = z1 - z0
    return join([ring(st, P, [(bat + .15, z0), (bat + .15, z0 + .7), (bat, z0 + .85), (0, z1 - .55), (0, z1 - .5), (.14, z1 - .42), (.14, z1 - .06), (.08, z1)], m, .0, .02, 1.6, tint, 1.3, seed), slab(off(P, .08), z1, m, tint)])
@asset('IronBridge', 'Bridges', 'ขัวเหล็ก')
def ironbridge(st):
    """riveted through truss, one 20 m span with half a pier at each end; copies stand side by side along x"""
    g = RNG(83); Hh = st.k == 'H'; o = []; n, p = 8, 2.5; L = n * p; zd = 5.0; hT = 5.3; zb, zt = zd - .32, zd + hT; yT = 2.75; t = tc(st, '#3f5049', TEAL, '#2c322e'); t2 = t * .88; co = tc(st, '#b5afa1', CREAM); x = np.linspace(-L / 2 + .28, L / 2 - .28, n + 1)
    for s in (-1, 1):
        y = s * yT; q = []
        q.append(beams([(x[1] - .1, y, zt)], [(x[-2] + .1, y, zt)], .30, .26, .012, 'metal', t)); q.append(beams([(x[1] - .16, y, zt + .145)], [(x[-2] + .16, y, zt + .145)], .40, .025, .004, 'metal', t * 1.05))
        for a, b in ((0, 1), (-1, -2)): q.append(beams([(x[a], y, zb)], [(x[b], y, zt)], .30, .26, .012, 'metal', t)); d = nz(ar(x[b] - x[a], 0, zt - zb)); nn = ar(-d[2], 0, d[0]) * (1 if a == 0 else -1); q.append(beams([ar(x[a], y, zb) + nn * .145], [ar(x[b], y, zt) + nn * .145], .40, .025, .004, 'metal', t * 1.05, up=nn))
        q.append(beams([(x[0] - .1, y + e * .13, zb) for e in (-1, 1)], [(x[-1] + .1, y + e * .13, zb) for e in (-1, 1)], .05, .30, .008, 'metal', t)); q.append(beams([(x[0], y + e * .13 + e * .035, zb + f * .13) for e in (-1, 1) for f in (-1, 1)], [(x[-1], y + e * .13 + e * .035, zb + f * .13) for e in (-1, 1) for f in (-1, 1)], .08, .025, 0, 'metal', t2))
        for i in range(1, n): q.append(laced(st, (x[i], y, zb + .1), (x[i], y, zt - .1), (1, 0, 0), .26, .17, .05, t2))
        D = [((i, zt), (i + 1, zb)) for i in range(1, n // 2)] + [((i + 1, zt), (i, zb)) for i in range(n // 2, n - 1)]
        for j, ((a, za), (b, zc)) in enumerate(D):
            if Hh and s < 0 and j == 1: q.append(beams([(x[a], y - .09, za)], [(x[a] + .75, y - .30, za - 2.6)], .02, .13, 0, 'metal', t2)); q.append(beams([(x[a], y + .09, za)], [(x[b], y + .09, zc)], .02, .13, 0, 'metal', t2)); continue
            q.append(beams([(x[a], y + e * .09, za) for e in (-1, 1)], [(x[b], y + e * .09, zc) for e in (-1, 1)], .022, .13, 0, 'metal', t2))
        for i in (n // 2 - 1, n // 2): a, b = (i + 1, i) if i < n // 2 else (i, i + 1); q.append(rods([(x[a], y, zt)], [(x[b], y, zb)], .022, 7, 'steel', t)); q.append(boxes([[(x[a] + x[b]) / 2, y, (zt + zb) / 2]], [[.06, .06, .34]], .01, 'metal', t2, rots('y', [math.degrees(math.atan2(x[a] - x[b], zt - zb))])))
        for z, lo in ((zt, False), (zb, True)):                                # gusset plates with rivets
            for i in range(0 if lo else 1, n + 1 if lo else n):
                sg = 1 if lo else -1; w_, h_ = (.46, .62) if 0 < i < n else (.27, .5); pl = ar((-w_, -.17 * sg), (w_, -.17 * sg), (w_, .16 * sg), (w_ * .45, h_ * sg), (-w_ * .45, h_ * sg), (-w_, .16 * sg))
                for e in (-1, 1): q.append(prism(pl, .022, .003, 'metal').tint(t * 1.02).mv(x[i], y + e * .172, z)); rv = [(x[i] + dx, y + e * .184, z + dz * sg) for dx in np.linspace(-w_ + .06, w_ - .06, 6) for dz in (-.10, .09)] + [(x[i] + dx, y + e * .184, z + dz * sg) for dx in (-.13, .13) for dz in (.24, .36, .48)]; q.append(rivets(st, rv, (0, e, 0), .018, t * 1.05))
        if not st.lod: X_ = np.arange(x[1], x[-2], .20); q.append(rivets(st, [(a, y + e * .165, zt + .158) for a in X_ for e in (-1, 1)], (0, 0, 1), .016, t)); q.append(rivets(st, [(a, y + s * .198, zb + f * .13 + .0125) for a in np.arange(x[0], x[-1], .22) for f in (1,)], (0, 0, 1), .014, t))
        o.append(sag(st, join(q), 10., .12, zd, zt, -10, 3 + (s > 0)))
    # cross frames: struts, portals, wind bracing
    for i in range(1, n): o.append(laced(st, (x[i], -yT, zt - .16), (x[i], yT, zt - .16), (0, 0, 1), .32, .14, .045, t2, .4)); o.append(prism([(0, 0), (.75, 0), (0, -.85)], .03, .004, 'metal').rot('z', 90).tint(t2).mv(x[i], -yT + .12, zt - .33) + prism([(0, 0), (-.75, 0), (0, -.85)], .03, .004, 'metal').rot('z', 90).tint(t2).mv(x[i], yT - .12, zt - .33))
    dg = [((x[i], -yT, zt - .05), (x[i + 1], yT, zt - .05)) for i in range(1, n - 1)] + [((x[i], yT, zt - .07), (x[i + 1], -yT, zt - .07)) for i in range(1, n - 1)]; o.append(beams([a for a, _ in dg], [b for _, b in dg], .07, .05, 0, 'metal', t2))
    for a, b, e in ((0, 1, -1), (-1, -2, 1)):                                  # portal: lattice girder on the sloping end posts, with the name plate
        d = ar(x[b] - x[a], 0, zt - zb); P0 = ar(x[a], 0, zb) + d * .80; P1 = ar(x[a], 0, zb) + d * .965; o += [beams([P + ar(0, -yT, 0)], [P + ar(0, yT, 0)], .10, .12, .006, 'metal', t) for P in (P0, P1)]; m = 9; yy = np.linspace(-yT + .15, yT - .15, m + 1); o.append(beams([P0 + ar(0, v, 0) for v in yy[:-1]] + [P1 + ar(0, v, 0) for v in yy[:-1]], [P1 + ar(0, v, 0) for v in yy[1:]] + [P0 + ar(0, v, 0) for v in yy[1:]], .014, .06, 0, 'metal', t2)); K_ = [ar(x[a], 0, zb) + d * .58 + ar(0, u * (yT - .13), 0) for u in (-1, 1)]; o.append(beams(K_, [P0 + ar(0, u * (yT - 1.2), 0) for u in (-1, 1)], .08, .08, .004, 'metal', t2))
    # floor: cross girders, stringers, timber deck, footway rails
    o.append(beams([(v, -yT - .1, zb - .02) for v in x], [(v, yT + .1, zb - .02) for v in x], .03, .52, 0, 'metal', t2)); o.append(beams([(v, -yT - .1, zb - .02 + f * .26) for v in x for f in (-1, 1)], [(v, yT + .1, zb - .02 + f * .26) for v in x for f in (-1, 1)], .22, .03, 0, 'metal', t2)); o.append(beams([(-L / 2, v, zd - .20) for v in np.linspace(-2, 2, 6)], [(L / 2, v, zd - .20) for v in np.linspace(-2, 2, 6)], .12, .26, 0, 'metal', t2)); bw = .22; bx = np.arange(-L / 2 + bw / 2, L / 2, bw * (1 if not st.lod else 3)); k = g.random(len(bx)) > st.pick(0, .07, 0); bx = bx[k]; j = g.normal(size=(len(bx), 3)); o.append(boxes(np.c_[bx, j[:, 0] * st.pick(.01, .03, 0), np.full(len(bx), zd - .035) + j[:, 1] * st.pick(.002, .006, 0)], [[bw * (1 if not st.lod else 3) - .012, 5.0, .07]], .006, 'teak', st.tints(len(bx), .14, .03) * tc(st, '#a59684', PEACH), rots('z', j[:, 2] * st.pick(.05, .5, 0)))); o.append(boxes([[0, s * u, zd + .015] for s in (-1, 1) for u in (.62, 1.18)], [[L, .24, .03]], .004, 'steel', (.62, .6, .57))); o.append(boxes([[0, s * 2.42, zd + .06] for s in (-1, 1)], [[L, .14, .14]], .01, 'metal', t))
    for s in (-1, 1): o.append(rail(st, (-L / 2, s * 2.50, zd), (L / 2, s * 2.50, zd), 1.05, 'mesh', 'metal', t * 1.05, post=1.25))
    for e in (-1, 1): a, b = sorted((e * L / 2, e * (L / 2 - .62))); q = cutwater(st, e * L / 2 - .62, e * L / 2 + .62, 3.0, 0, zb - .30, 'concrete', co, .22, 5); v = q.v.copy(); v[:, 0] = np.clip(v[:, 0], *((-99, L / 2) if e > 0 else (-L / 2, 99))); o.append(q.cp(v=v)); o.append(boxes([[e * (L / 2 - .25), s * yT, zb - .22] for s in (-1, 1)], [[.44, .60, .16]], .015, 'steel', (.5, .48, .45)))
    if not Hh: o += [wall_lamp(st).mv(x[i], -yT + .42, zd + 3.2).rot('z', 0) for i in (2, 6)]
    else: o += [wall_lamp(st, i == 2).mv(x[i], -yT + .42, zd + 3.2) for i in (2, 6)]; o += [vines(st, 6, 4.2, 6, 3, True, size=.55).mv(-10, -yT - .16, zd - 2.2), vines(st, 2.4, 4.6, 6, 4, size=.50).mv(7.2, -yT - .16, zd - .2), vines(st, 1.1, 4.2, 5, 5, size=.45).mv(-10.3 + .3, -3.95, .05)]
    return join(o)
@asset('IronBridge_End', 'Bridges', 'ขัวเหล็ก (คอสะพาน)')
def iron_end(st):
    """approach of the iron bridge, 6 m: abutment with wing walls, ramp, lamps, steps to the river path; joins the span at x = 0"""
    g = RNG(89); Hh = st.k == 'H'; o = []; zd = 5.0; co = tc(st, '#b5afa1', CREAM); t = tc(st, '#3f5049', TEAL, '#2c322e'); L = 6.4
    P = ar((0, -3.0), (0, 3.0), (-1.1, 3.6), (-L, 3.6), (-L, -3.6), (-1.1, -3.6))[::-1]; P = P if area(P) > 0 else P[::-1]; o.append(ring(st, P, [(.35, 0), (.35, .7), (.20, .8), (0, zd - .7), (0, zd - .5), (.10, zd - .46), (.10, zd - .20), (0, zd - .16), (0, zd + .02)], 'concrete', .02, .02, 1.2, co, 1.5, 4)); o.append(slab(P, zd + .02, 'asphalt')); o.append(boxes([[-.10, 0, zd - .42]], [[.5, 6.2, .6]], .02, 'concrete', co, grain=0))
    for s in (-1, 1):
        o.append(boxes([[-L / 2, s * 2.95, zd + .09]], [[L, 1.2, .16]], .02, 'concrete', co, grain=0)); q = [boxes([[v, s * 3.42, zd + .62]], [[.42, .42, 1.2]], .03, 'concrete', co, grain=0) for v in (-.35, -L + .35)] + [boxes([[v, s * 3.42, zd + 1.26]], [[.54, .54, .12]], .03, 'concrete', co, grain=0) for v in (-.35, -L + .35)]; o.append(join(q)); o.append(rail(st, (-.6, s * 3.42, zd + .16), (-L + .6, s * 3.42, zd + .16), .95, 'mesh', 'metal', t, post=1.3)); o.append(lamp(st, 3.2, 1, st.pick(True, 2 if s < 0 else False, True), t).mv(-.35, s * 3.42, zd + 1.32))
    n = 16; run = 5.2; k = np.arange(n); o.append(boxes(np.c_[-L + .4 + (k + .5) * run / n, np.full(n, -4.45), (k + 1) * (0) + zd * (1 - (k + .5) / n) / 2], np.c_[np.full(n, run / n + .005), np.full(n, 1.5), zd * (1 - (k + .5) / n)], .008, 'concrete', co, grain=0, rnd=0)); o.append(rail(st, (-L + .5, -5.12, zd - .1), (-L + .4 + run, -5.12, .10), .95, 'pipe', 'metal', t)); o.append(boxes([[-L + .1, -4.4, zd / 2]], [[.62, 1.6, zd]], .02, 'concrete', co, grain=0)); o.append(boxes([[-L + .1, -4.4, zd + .05]], [[.66, 1.7, .10]], .01, 'concrete', co)); o.append(sign(st, 28, .01, .01, .01)) if False else None
    o.append(boxes([[-1.35, -3.62, 3.4]], [[1.7, .06, .5]], .01, 'metal', tc(st, '#2f4a42', TEAL))) if False else None
    if Hh: o += [vines(st, 4.5, 4.2, 7, 3, True, size=.55).mv(-5.4, -3.7, .8), weeds(st, np.c_[-g.random(50) * 6, np.where(g.random(50) < .5, -2.4, 2.4), np.full(50, zd + .02)], 5, .4), boxes([[-3.2, 0, zd + .55]], [[.14, 4.6, .18]], .01, 'teak', None, rots('x', [4.])), boxes([[-3.2, s * 1.6, zd + .4] for s in (-1, 1)], [[.4, .08, .85]], .01, 'teak')]
    return join(o).mv(L / 2, .8, 0)
@asset('NawaratBridge', 'Bridges', 'สะพานนวรัฐ')
def nawarat(st):
    """concrete girder bridge with haunches that read as flat arches; 20 m span, half a pier at each end, balustrade and globe lamps"""
    g = RNG(97); Hh = st.k == 'H'; o = []; L = 20.; B = 6.4; zr = 6.4; co = tc(st, '#cfc8b8', CREAM); c2 = tc(st, '#e0dbcc', PEACH); xs = np.linspace(-L / 2, L / 2, st.n(33, 13)); u = np.abs(xs) / (L / 2); low = zr - .55 - .75 - 1.55 * u ** 2.3
    for i, y in enumerate(np.linspace(-B + .75, B - .75, 6)): pl = np.r_[np.c_[xs, low], np.c_[xs[::-1], np.full(len(xs), zr - .30)]]; o.append(prism(pl, .55, .025, 'concrete').tint(co * (1 if i in (0, 5) else .8)).mv(0, y, 0))
    o += [boxes([[x, 0, zr - .95]], [[.3, 2 * B - 2, .8]], .02, 'concrete', co * .8, grain=0) for x in (-5, 0, 5)]; o.append(boxes([[0, 0, zr - .22]], [[L, 2 * B - .7, .24]], .02, 'concrete', co, grain=0))
    for s in (-1, 1):                                                          # cantilevered footways, brackets, cornice
        o.append(ledge(st, [(-.7, zr - .40), (0, zr - .32), (.34, zr - .22), (.34, zr - .04), (.42, zr - .02), (.42, zr + .16), (-.7, zr + .18)], -L / 2, L / 2, 'concrete', c2, .015, 1.6, dirt=1., ends=False).mv(0, 0, 0).rot('z', 0 if s < 0 else 180).mv(0, s * B, 0)); xb = np.arange(-L / 2 + 1.0, L / 2, 2.0); o.append(prism([(0, 0), (.62, 0), (.62, -.16), (0, -.72)], .22, .02, 'concrete').tint(co).rot('z', -90).mv(0, 0, 0).cp() if False else join([prism([(0, 0), (.44, 0), (.44, -.14), (0, -.62)], .22, .015, 'concrete').tint(co).rot('z', s * 90).mv(x, s * (B - .10), zr - .30) for x in xb])); o.append(boxes([[0, s * (B - 1.0), zr + .09]], [[L, 1.9, .20]], .02, 'concrete', co, grain=0)); o.append(quads([[(-L / 2, s * (B - 1.0) - .93, zr + .194), (L / 2, s * (B - 1.0) - .93, zr + .194), (L / 2, s * (B - 1.0) + .75, zr + .194), (-L / 2, s * (B - 1.0) + .75, zr + .194)]], 'paver')); o.append(boxes([[x, s * (B - 1.96), zr + .10] for x in np.arange(-L / 2 + .5, L / 2, 1.)], [[.99, .16, .24]], .02, 'concrete', c2, grain=0))
        X = np.linspace(-L / 2, L / 2, 5); yb = s * (B + .08); zf = zr + .18
        for i, x in enumerate(X): w_ = .56 if 0 < i < 4 else .30; cx = x + (0 if 0 < i < 4 else (.15 if i == 0 else -.15)); o.append(boxes([[cx, yb, zf + .56]], [[w_, .46, 1.12]], .03, 'concrete', c2, grain=0)); o.append(boxes([[cx, yb, zf + 1.17]], [[w_ + .10, .58, .12]], .03, 'concrete', c2, grain=0))
        q = join([baluster(st, (a + .30, yb, zf), (b - (.30 if not (Hh and s < 0 and i_ == 2) else 2.9), yb, zf), .98, 'concrete', c2, .24) for i_, (a, b) in enumerate(zip(X[:-1], X[1:]))]); o.append(crumble(st, q, zf + 1.05, .5, 4 + s, .25) if False else q)
        for i in (1, 3): o.append(lean(st, lamp(st, 4.4, 2, st.pick(True, 2 if i == 1 and s < 0 else False, True), tc(st, '#3c4a44', PLUM)), 1.2, i * 2 + s).mv(X[i], yb, zf + 1.23))
        o.append(boxes([[0, s * (B + .30), zf + .55]], [[2.5 if False else .46, .03, .70]], .01, 'gilt') if False else Part())
    o.append(quads([[(-L / 2, -B + 1.9, zr + .01), (L / 2, -B + 1.9, zr + .01), (L / 2, B - 1.9, zr + .01), (-L / 2, B - 1.9, zr + .01)]], 'asphalt')); o.append(boxes([[x, 0, zr + .012] for x in np.arange(-9, 10, 2.)], [[1.1, .11, .008]], 0, 'plastic', (.86, .84, .76) if not Hh else (.26, .25, .22))); o.append(boxes([[0, s * (B - 2.25), zr + .012] for s in (-1, 1)], [[L, .10, .008]], 0, 'plastic', (.86, .84, .76) if not Hh else (.24, .23, .20))); pp = boxes([[0, 0, 0]], [[2.7, .10, .62]], .02, 'concrete', c2, grain=0) + text(st, 'bridge', .30, .03, 'metal', tc(st, '#6a4a2e', PLUM, '#2f2820')).mv(0, -.05, -.10); o.append(pp.mv(0, -B - .44, zr - .02 + .0) if False else pp.mv(0, -B - .36, zr + .0).mv(0, -.07, -.0))
    if Hh:                                                                     # a car once went through the balustrade: bent bars, lumps of concrete, a plank and a string of plastic flags in the gap
        y_ = -B - .08; zf = zr + .18; h_ = RNG(5); xb = 2.35 + np.arange(9) * .27; o.append(tube(np.array([(2.1, y_, zf + .92), (2.6, y_ - .05, zf + .90), (3.1, y_ - .22, zf + .66), (3.5, y_ - .50, zf + .28)]), .011, 6, 'steel')); o.append(rods(np.c_[xb, np.full(9, y_), np.full(9, zf - .02)], np.c_[xb + h_.normal(size=9) * .07, y_ - .25 * h_.random(9), zf + .15 + .40 * h_.random(9)], .009, 6, 'steel')); n = 16; sz = .07 + .16 * h_.random((n, 3)); c = np.c_[2.2 + h_.random(n) * 2.6, y_ + .45 + h_.random(n) * 1.0, zf + .10 + sz[:, 2] * .30]; o.append(boxes(c, sz, .014, 'concrete', co * st.tints(n, .2, .03), rots('z', h_.random(n) * 180) @ rots('x', h_.normal(size=n) * 22)))
        P_ = np.array([(2.0, y_ + .06, zf + 1.0), (2.8, y_ + .05, zf + .84), (3.6, y_ + .05, zf + .84), (4.55, y_ + .06, zf + 1.04)]); o.append(tube(catmull(P_, 5), .006, 5, 'rubber')); q_ = catmull(P_, 5)[1:-1:2]; o += [quads([[(x - .05, y - .004, z), (x, y - .004, z - .15), (x + .05, y - .004, z), (x, y - .004, z)]], 'cloth', None, (.62, .16, .12) if i % 2 else (.70, .66, .58)) + quads([[(x + .05, y + .004, z), (x, y + .004, z - .15), (x - .05, y + .004, z), (x, y + .004, z)]], 'cloth', None, (.5, .13, .10) if i % 2 else (.58, .54, .48)) for i, (x, y, z) in enumerate(q_)]
    for e in (-1, 1): q = cutwater(st, e * L / 2 - .75, e * L / 2 + .75, B - .9, 0, zr - 2.55, 'concrete', co, .22, 5 + e); v = q.v.copy(); v[:, 0] = np.clip(v[:, 0], *((-99, L / 2) if e > 0 else (-L / 2, 99))); o.append(q.cp(v=v)); o.append(boxes([[e * (L / 2 - .3), y, zr - 2.62 + .12] for y in np.linspace(-B + .75, B - .75, 6)], [[.6, .5, .35]], .02, 'concrete', co * .9, grain=0))
    o += [rods([(x, s * (B - .35), zr - .2)], [(x, s * (B + .10) + s * .3, zr - 1.0)], .05, 8, 'metal', (.4, .4, .38)) for x in (-7, 7) for s in (-1, 1)]
    if Hh: o += [vines(st, 7, 4.5, 8, 3, True, size=.6).mv(-9.6, -B - .5, zr - 3.6), vines(st, 5, 3, 6, 4, True, size=.6).mv(4.6, -B - .5, zr - 1.9), weeds(st, np.c_[g.random(120) * 20 - 10, np.where(g.random(120) < .6, -B + 1.8, B - 1.8), np.full(120, zr + .01)], 6, .4)]
    return join(o)
def bam(st, A, B, r=.045, seed=0, tint=None, n=7):
    """bamboo poles from A to B with nodes and a slight bend; ends open"""
    g = RNG(seed); A, B = np.broadcast_arrays(np.asarray(A, float).reshape(-1, 3), np.asarray(B, float).reshape(-1, 3)); o = []
    for a, b in zip(A, B):
        L = np.linalg.norm(b - a); k = max(2, int(L / .34)) if not st.lod else 2; s = np.linspace(0, 1, k + 1); bd = g.normal(size=3) * .008 * L; r_ = r * (.9 + .25 * g.random()); P, R = [], []
        for i in range(k):
            P += [s[i] + (.004 / L if i else 0), s[i + 1] - .02 / L] if not st.lod else [s[i], s[i + 1]]; R += [r_ * (1 - .16 * s[i]), r_ * (1 - .16 * s[i + 1])]
            if not st.lod and i < k - 1: P += [s[i + 1] - .008 / L]; R += [r_ * 1.16 * (1 - .16 * s[i + 1])]
        P = np.array(P); q = a + (b - a) * P[:, None] + bd * (4 * P * (1 - P))[:, None]; w = tube(q, np.array(R), n, 'bamboo'); o.append(w.tint((.82 + .26 * g.random()) * (_t(tint, 1)[0])))
    return join(o)
def lash(st, P, r=.075, ax='z', w=.07):
    """cord bindings"""
    if st.lod or not len(P): return Part()
    q = lathe([(r * .9, -w / 2), (r * 1.1, -w * .25), (r * .98, 0), (r * 1.1, w * .25), (r * .9, w / 2)], 9, 'cloth', cap=False).tint((.50, .42, .30)); q = q if ax == 'z' else q.rot(ax, 90); return join([q.mv(*p) for p in P])
@asset('BambooBridge', 'Bridges', 'ขัวแตะ สะพานไม้ไผ่สาน')
def bamboobridge(st):
    """8 m of foot bridge over a stream: bamboo trestles, poles, woven bamboo mats as the deck, one hand rail each side"""
    g = RNG(101); Hh = st.k == 'H'; o = []; L = 8.; zd = 1.55; ty = tc(st, '#e6cf9a', GOLD); hw = .72; xs = np.linspace(-3.6, 3.6, 5); dz = lambda x: -.05 * (1 - np.cos((np.asarray(x) + 3.6) / 1.8 * 2 * np.pi)) / 2 + g.normal() * 0
    for i, x in enumerate(xs):
        j = g.normal(size=4) * st.pick(.02, .06, 0); o.append(bam(st, [(x + j[0], -hw - .32, 0), (x + j[1], hw + .32, 0)], [(x + j[2] * .5, -hw - .04, zd + 1.02), (x + j[3] * .5, hw + .04, zd + 1.02)], .052, i, ty)); o.append(bam(st, [(x + .06, -hw - .24, .30)], [(x + .06, hw + .14, zd - .22)], .036, i + 9, ty * .9)); o.append(bam(st, [(x - .06, hw + .24, .30)], [(x - .06, -hw - .14, zd - .22)], .036, i + 19, ty * .9)) if i % 2 == 0 or not Hh else None; o.append(bam(st, [(x + .09, -hw - .35, zd - .17)], [(x + .09, hw + .35, zd - .17)], .048, i + 29, ty)); o.append(lash(st, [(x, s * (hw + .06), zd - .16) for s in (-1, 1)] + [(x, s * (hw + .035), zd + .98) for s in (-1, 1)], .085))
    o.append(bam(st, [(-L / 2, y, zd - .085) for y in (-.62, -.31, 0, .31, .62)], [(L / 2, y + g.normal() * .03, zd - .085) for y in (-.62, -.31, 0, .31, .62)], .042, 50, ty * .95)); cx = np.arange(-L / 2 + .06, L / 2, .125); cx = cx[g.random(len(cx)) > st.pick(0, .10, 0)]; o.append(bam(st, [(x, -hw - .10 - .06 * g.random(), zd - .03) for x in cx], [(x + g.normal() * .02, hw + .10 + .06 * g.random(), zd - .03) for x in cx], .022, 60, ty * .92, 6))
    m = 5; w = L / m
    for i in range(m):                                                         # mats that overlap a little; edges curl
        if Hh and i == 3: continue
        X, Y = np.linspace(-w / 2 - .07, w / 2 + .07, st.n(18, 5)), np.linspace(-hw - .02, hw + .02, 13); xx, yy = np.meshgrid(X, Y, indexing='ij'); c = .05 * (np.abs(yy) / hw) ** 6 * g.random() + st.pick(.012, .03, 0) * np.sin(xx * 5 + i * 2.) * np.cos(yy * 4); a = math.radians(g.normal() * st.pick(.6, 3, 0)); P = np.stack([(i + .5) * w - L / 2 + xx * math.cos(a) - yy * math.sin(a), xx * math.sin(a) + yy * math.cos(a), zd + .002 + .010 * (i % 2) + c + np.zeros_like(xx)], -1); q = grid(P, 'weave'); q = q if normals(q)[:, 2].sum() > 0 else q.flip(); q = wuv(q); tt = ty * (.88 + .2 * g.random()); o += [q.tint(tt), q.mv(0, 0, -.012).flip().tint(tt * .7)]
    for s in (-1, 1):
        for z, r in ((zd + 1.0, .040), (zd + .52, .030)):
            if Hh and s < 0 and z > zd + .9: o.append(bam(st, [(-L / 2, s * (hw + .09), z)], [(.4, s * (hw + .09), z - .05)], r, 80, ty)); o.append(bam(st, [(1.2, s * (hw + .1), z - .30)], [(L / 2, s * (hw + .09), z)], r, 81, ty)); continue
            o.append(bam(st, [(-L / 2, s * (hw + .09), z)], [(L / 2, s * (hw + .09), z + .02)], r, 82 + s, ty))
    q = redlamp(st, .30, 2).mv(xs[1], -hw - .16, zd + 1.0) if Hh else Part(); o.append(q)
    if Hh: o += [vines(st, 3, 1.4, 6, 3, True, size=.35).mv(-3.8, -hw - .2, .25), weeds(st, np.c_[g.random(30) * 8 - 4, g.random(30) * 2 - 1, np.zeros(30)], 5, .5)]
    return join(o)
@asset('CoveredBridge', 'Bridges', 'ขัวแขก (ขัวไม้มีหลังคา)')
def coveredbridge(st):
    """timber foot bridge with a tiled roof, benches along both sides and a raised pavilion in the middle; 14.4 m"""
    g = RNG(103); Hh = st.k == 'H'; o = []; L = 14.4; n = 6; p = L / n; hw = 1.55; zd = 3.0; H = 2.65; wd = tc(st, '#8a6848', PEACH); dk = tc(st, '#5d4230', PLUM); co = tc(st, '#b3ac9c', CREAM); rt = st.pick((.86, .72, .64), (1, 1, 1), (1, 1, 1)); x = -L / 2 + np.arange(n + 1) * p; x[0] += .1; x[-1] -= .1
    for i in (0, 2, 4, 6) if not False else ():                                # trestles on concrete feet
        q = [boxes([[x[i], s * (hw + .02), .45] for s in (-1, 1)], [[.62, .62, .9]], .05, 'concrete', co, grain=0), beams([(x[i], s * (hw + .02), .85) for s in (-1, 1)], [(x[i], s * hw, zd - .3) for s in (-1, 1)], .26, .26, .02, 'teak', dk), beams([(x[i] + .15, -hw, 1.0), (x[i] - .15, hw, 1.0)], [(x[i] + .15, hw, zd - .55), (x[i] - .15, -hw, zd - .55)], .06, .18, .008, 'teak', dk), boxes([[x[i], 0, zd - .34]], [[.28, 2 * hw + 1.0, .28]], .02, 'teak', dk)]; o.append(join(q))
    for i in (0, 2, 4): o.append(beams([(x[i], s * hw, 1.35) for s in (-1, 1)] + [(x[i + 2], s * hw, 1.35) for s in (-1, 1)], [(x[i] + p * .86, s * hw, zd - .28) for s in (-1, 1)] + [(x[i + 2] - p * .86, s * hw, zd - .28) for s in (-1, 1)], .16, .18, .012, 'teak', dk))
    o.append(beams([(-L / 2, y, zd - .13) for y in (-hw, -.5, .5, hw)], [(L / 2, y, zd - .13) for y in (-hw, -.5, .5, hw)], .16, .20, .01, 'teak', dk)); o.append(deck(st, -L / 2, -hw - .12, L / 2, hw + .12, zd + .03, .17, 'y', 'teak', 4, .05, wd)) if False else o.append(deck(st, -L / 2, -hw - .12, L / 2, hw + .12, zd + .03, .17, 'x', 'teak', 4, .05, wd))
    P = [(v, s * hw) for v in x for s in (-1, 1)]; mid_ = (2, 3, 4); 
    for i, v in enumerate(x):
        hh = H + (1.0 if i in mid_ else 0)
        for s in (-1, 1): q = boxes([[v, s * hw, zd + hh / 2]], [[.17, .17, hh]], .014, 'teak', dk) + boxes([[v, s * hw, zd + .16], [v, s * hw, zd + hh - .28]], [[.24, .24, .10]] * 2, .012, 'teak', dk) + beams([(v, s * (hw + .06), zd + hh - .75)], [(v, s * (hw + .72), zd + hh - .16)], .07, .13, .01, 'teak', dk); o.append(lean(st, q.mv(-v, -s * hw, -zd), 1.0, i * 3 + s).mv(v, s * hw, zd))
        o.append(boxes([[v, 0, zd + hh - .10]], [[.13, 2 * hw + (1.5 if i in mid_ else .7), .18]], .012, 'teak', dk))
    for s in (-1, 1):
        for a, b, hh in ((0, 2, H), (4, 6, H), (2, 4, H + 1.0)): o.append(beams([(x[a] - (.6 if a == 0 else .3 if hh > H else 0), s * hw, zd + hh + .03)], [(x[b] + (.6 if b == 6 else .3 if hh > H else 0), s * hw, zd + hh + .03)], .12, .16, .01, 'teak', dk))
        for i in range(n):
            a, b = x[i] + .1, x[i + 1] - .1; o.append(boxes([[(a + b) / 2, s * (hw - .28), zd + .46]], [[b - a, .44, .05]], .008, 'teak', wd * 1.05)) if not (Hh and i == 1) else None; o.append(beams([(u, s * (hw - .28), zd + .03) for u in (a + .3, b - .3)], [(u, s * (hw - .28), zd + .44) for u in (a + .3, b - .3)], .06, .30, .006, 'teak', dk)); k = np.arange(a + .06, b, .125); k = k[g.random(len(k)) > st.pick(0, .13, 0)]; o.append(beams(np.c_[k, np.full(len(k), s * (hw - .0)), np.full(len(k), zd + .12)], np.c_[k, np.full(len(k), s * (hw + .12)), np.full(len(k), zd + 1.0)], .045, .03, 0, 'teak', wd)); o.append(beams([(a - .05, s * (hw + .12), zd + 1.02), (a - .05, s * hw, zd + .10)], [(b + .05, s * (hw + .12), zd + 1.02), (b + .05, s * hw, zd + .10)], .10, .07, .008, 'teak', dk)); hh = H + (1.0 if i in (2, 3) else 0); o.append(fret(st, b - a, .34, .04, 'teak', .20).tint(wd * .9).mv((a + b) / 2, s * hw, zd + hh - .42)); o.append(boxes([[(a + b) / 2, s * hw, zd + hh - .46]], [[b - a, .07, .06]], 0, 'teak', dk))
    E = zd + H + .10; rf = [gab(st, hw + .95, -L / 2 - .85, -p - .16, E + 2.0, E - .22, tint=rt, bow=.16, fin='kalae', bw=.20, seed=3, split=.6, soffit=True).rot('z', 90), gab(st, hw + .95, p + .16, L / 2 + .85, E + 2.0, E - .22, tint=rt, bow=.16, fin='kalae', bw=.20, seed=4, split=.6).rot('z', 90), gab(st, hw + 1.15, -p - .75, p + .75, E + 3.35, E + .78, tint=rt, bow=.18, fin='kalae', bw=.22, seed=5, split=.6).rot('z', 90)]; o.append(sag(st, join(rf), 4.8, .20, E, E + 2.4, -L / 2, 5)); o += [redlamp(st, .5, st.pick(True, 2 * (i == 0), True)).mv(v, 0, zd + H - .10 + (1.0 if abs(v) < 1 else 0)) for i, v in enumerate((0, -4.8, 4.8))]; o.append(boxes([[s * (L / 2 + .02), 0, zd + H - .55] for s in (-1, 1)], [[.06, 1.9, .42]], .01, 'teak', dk)); o.append(cloths(st, 0, g) if False else Part())
    if Hh: o += [vines(st, 5, 4.8, 7, 3, size=.5).mv(-7.2, -hw - .75, .8), vines(st, 6, 1.6, 7, 4, True, size=.5).mv(1.2, -hw - 1.15, zd + H - 1.3), weeds(st, np.c_[g.random(30) * 14 - 7, g.normal(size=30) * .3 + 1.4, np.full(30, zd + .05)], 5, .3)]
    else: o += [pot(st, .16, .26, i, .8, 'brick').mv(v, -hw + .28, zd + .49) for i, v in enumerate((-5.6, 5.3))]
    return join(o)
