"""white water with soft edges, built from cards of the blended sheet `mistveil` (cm/t_water.py). All sizes in metres.
fall(st, P, w, side, seed)      water that drops or slides along the line P (k,3), top first, w = width (number or k values), side = direction across the water
splash(st, c, r, h, seed)       where it lands: standing puffs round c, h high, and drifting foam on the water, r wide
drift(st, c, rx, ry, rz, seed)  one patch of foam lying on the water, long side turned by rz degrees
plume(st, h, r0, r1, seed)      jet of a fountain with its falling veils, h high, r0 = radius of the head, r1 = radius at the foot
All of it goes into the _Clear mesh on export: keep an opaque water surface or rock behind it."""
import numpy as np, math
from cm.geo import grid, join
A_ = lambda i, s, t: ((np.clip(s, .02, .98) + i) * .25, np.clip(t, .004, .996))                              # strip i, s across, t up
def _rs(P, m):
    """the line P with m points, evenly spaced"""
    P = np.asarray(P, float); d = np.r_[0, np.cumsum(np.linalg.norm(np.diff(P, axis=0), axis=1))]; q = np.linspace(0, d[-1], m); return np.stack([np.interp(q, d, P[:, k]) for k in range(3)], 1), q / d[-1], d[-1]
def _tint(st): return st.pick((1.12, 1.13, 1.14), (.95, 1., .98), (1., 1.05, 1.08))
def fall(st, P, w, side, seed, dense=1., out=None):
    """dense: 1 = closed white in the middle, .5 = thin; out: direction in which the layers stand apart (default: away from the rock, across the flow)"""
    g = np.random.default_rng(seed); L = st.lod; m = (12, 7, 4)[L]; Q, t, ln = _rs(P, m); w = np.interp(t, np.linspace(0, 1, np.size(w)), np.atleast_1d(np.asarray(w, float))); e = np.asarray(side, float); e = e / np.linalg.norm(e); T = np.gradient(Q, axis=0); T /= np.linalg.norm(T, axis=1)[:, None]
    n = np.cross(e, T); n /= np.linalg.norm(n, axis=1)[:, None] + 1e-9
    if out is None: n = n * np.sign(n[:, 2].sum() + 1e-6 if abs(n[:, 2].sum()) > .3 * m else 1)
    else: n = n * np.sign((n @ np.asarray(out, float)).sum() + 1e-9)
    o = []; k = np.linspace(-1, 1, (5, 3, 2)[L]); N = max(1, int(round((5, 3, 1)[L] * dense)))
    for i in range(N):
        first = dense >= .35 and i == 0; ww = w * (1.04 if i == 0 else g.uniform(.45, .85)); off = 0 if i == 0 else g.uniform(-.28, .28); lift = .012 + .022 * i * (.4 + t) * min(1., ln); a, b = (0., 1.) if i == 0 else (g.uniform(0, .22), g.uniform(.80, 1.)); u = np.interp(np.linspace(0, 1, m), [0, 1], [a, b])
        q = np.stack([np.interp(u, t, Q[:, c]) for c in range(3)], 1); nn = np.stack([np.interp(u, t, n[:, c]) for c in range(3)], 1); wv = np.interp(u, t, ww); sw = .05 * wv * np.sin(u * 7 + seed + i * 2.1)
        X = q[:, None] + (k[None, :, None] * wv[:, None, None] * .5 + (off * wv + sw)[:, None, None]) * e + (lift[:, None] + .10 * wv[:, None] * (1 - k ** 2)[None])[..., None] * nn[:, None]
        reps = max(1, round(ln / (max(.2, w.mean()) * 3.4))); s = (k + 1) / 2; s = 1 - s if g.random() < .5 else s; tv = 1 - np.linspace(0, 1, m); o.append(grid(X, 'mistveil', np.stack(np.broadcast_arrays(*A_(0 if first else 1, s[None], tv[:, None])), -1)).tint(_tint(st)))
    return join(o)
def drift(st, c, rx, ry, rz, seed, flip=False):
    a = math.radians(rz); k = np.linspace(-1, 1, 2 if st.lod else 3); X, Y = np.meshgrid(k * rx, k * ry, indexing='ij'); P = np.stack([c[0] + X * math.cos(a) - Y * math.sin(a), c[1] + X * math.sin(a) + Y * math.cos(a), np.full_like(X, c[2])], -1); s = (k + 1) / 2; s = 1 - s if flip else s
    p = grid(P, 'mistveil', np.stack(np.broadcast_arrays(*A_(3, s[None], (s * .5)[:, None])), -1)); from cm.geo import normals; p = p if normals(p)[:, 2].sum() > 0 else p.flip(); return p.tint(_tint(st))
def splash(st, c, r, h, seed, n=None):
    g = np.random.default_rng(seed); o = []; c = np.asarray(c, float); n = n or (7, 4, 2)[st.lod]
    for i in range(n):
        a = i * math.pi / n + g.uniform(-.15, .15); q = g.uniform(-.45, .45, 2) * r; w = r * g.uniform(.75, 1.15); hh = h * g.uniform(.6, 1.15); k = np.linspace(-1, 1, 3); z = np.array([0, .5, 1.]); s = (k + 1) / 2; s = 1 - s if i % 2 else s
        X = np.stack([np.broadcast_to(c[0] + q[0] + k[:, None] * w * math.cos(a), (3, 3)), np.broadcast_to(c[1] + q[1] + k[:, None] * w * math.sin(a), (3, 3)), np.broadcast_to(c[2] - .02 + z[None] * hh, (3, 3))], -1); o.append(grid(X, 'mistveil', np.stack(np.broadcast_arrays(*A_(3, s[:, None], (.505 + .49 * z)[None])), -1)).tint(_tint(st)))
    for i in range((4, 2, 1)[st.lod]): q = g.uniform(-.35, .35, 2) * r * min(i, 1); o.append(drift(st, (c[0] + q[0], c[1] + q[1], c[2] + .008 + .005 * i), r * g.uniform(1.0, 1.5), r * g.uniform(.8, 1.2), g.uniform(0, 360), seed, i % 2))
    return join(o)
def plume(st, h, r0, r1, seed):
    g = np.random.default_rng(seed); L = st.lod; o = []; n = (6, 3, 2)[L]; k = np.linspace(-1, 1, 3); z = np.linspace(0, 1, (7, 4, 3)[L])
    for i in range(n):                                                         # the jet: crossing cards through the axis
        a = i * math.pi / n + g.uniform(-.1, .1); hh = h * (1 if i == 0 else g.uniform(.80, 1.)); w = r1 * (.34 if i < 2 else .22) * g.uniform(.85, 1.15); s = (k + 1) / 2; s = 1 - s if i % 2 else s; b = .03 * h * np.sin(z * 3 + i * 2) * z
        X = np.stack([k[:, None] * w * math.cos(a) + b[None], k[:, None] * w * math.sin(a) + b[None] * .6, np.broadcast_to(z * hh, (3, len(z)))], -1); o.append(grid(X, 'mistveil', np.stack(np.broadcast_arrays(*A_(2, s[:, None], z[None])), -1)).tint(_tint(st)))
    for i in range((11, 6, 3)[L]):                                              # what falls back outside it
        a = i * 2 * math.pi / (11, 6, 3)[L] + g.uniform(-.25, .25); k_ = (.9, -.9)[i % 2]; top = h * g.uniform(.62, .98); R = g.uniform(.55, 1.) * r1; q = np.linspace(0, 1, 7); d = np.array([math.cos(a), math.sin(a)]); P = np.c_[d[0] * (r0 * .3 + (R - r0 * .3) * q ** .62), d[1] * (r0 * .3 + (R - r0 * .3) * q ** .62), top * (1 - q ** 1.7) + .02]
        o.append(fall(_L(st, max(1, L)), P, np.linspace(.30, 1., 5) * r1 * g.uniform(.38, .66), (d[0] * k_ - d[1], d[1] * k_ + d[0], 0), seed * 31 + i, dense=.20, out=(d[0] + d[1] * k_, d[1] - d[0] * k_, 0)))
    return join(o + [splash(st, (0, 0, .01), r1 * 1.05, h * .10, seed + 7)])
class _L:
    """the same style at another level of detail"""
    def __init__(s, st, lod): s.__dict__.update(st.__dict__); s.lod = lod; s.pick = st.pick
