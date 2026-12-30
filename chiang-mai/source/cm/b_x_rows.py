"""field rows for steep ground: every bed gets a skirt of heaped earth that goes 35 cm deeper on all four sides and leans outwards, so that no edge and no underside shows where the hill falls away. Above the ground nothing changes. Normal and horror"""
import numpy as np, math
from .geo import *
from .assets import asset, REG
from .a_ground import GR
from .a_nature import ico
L3 = lambda st, a, b, c: (a, b, c)[st.lod]
def skirt(st, w, z0, tint, seed, deep=.35, out=.24, L=2., cap=None, clods=(34, 34)):
    """w: half width of the bed where the skirt begins, z0: height there. Closed ring round the bed, a little uneven, with clods; relief built from the ground position so that both flanks differ"""
    nx, ny, m = L3(st, (26, 9, 6), (12, 5, 4), (5, 2, 3)); hx, hy = L / 2 - .015, w; r = .10; g = np.random.default_rng(seed)
    side = lambda a, b, n: np.linspace(a, b, n, endpoint=False); X = np.r_[side(-hx, hx, nx), np.full(ny, hx), side(hx, -hx, nx), np.full(ny, -hx)]; Y = np.r_[np.full(nx, -hy), side(-hy, hy, ny), np.full(nx, hy), side(hy, -hy, ny)]
    X, Y = np.r_[X, X[0]], np.r_[Y, Y[0]]; ex, ey = np.clip((np.abs(X) - (hx - r)) / r, 0, 1) * np.sign(X), np.clip((np.abs(Y) - (hy - r)) / r, 0, 1) * np.sign(Y); N = nz(np.stack([ex, ey], -1) + 1e-9)
    t = np.linspace(0, 1, m); prof = np.array([0, .30, .52, .72, .88, 1.])[:: 1] if m == 6 else t ** .8; T = t[None]; q = np.stack([np.broadcast_to(X[:, None], (len(X), m)), np.broadcast_to(Y[:, None], (len(X), m)), np.broadcast_to(T * .5, (len(X), m))], -1).reshape(-1, 3)
    a, b = vnoise(q, 2.1, seed, 3).reshape(-1, m), vnoise(q, 8., seed + 1, 2).reshape(-1, m) * (st.lod < 2); o_ = out * prof[None] * (1 + .45 * a) + .018 * b * np.sin(np.pi * np.clip(T * 1.1, 0, 1)) + .030 * a * (T > 0); ends = .45 * np.abs(N[:, 0]) ** 2; o_ = o_ * (1 - ends[:, None])          # the ends lean out less: the next bed of the row stands there
    P = np.stack([X[:, None] + N[:, :1] * o_, Y[:, None] + N[:, 1:] * o_, z0 - (z0 + deep) * T ** 1.15 + .020 * b * np.sin(np.pi * T) + .012 * a * np.sin(np.pi * T)], -1); P[-1] = P[0]
    u = np.r_[0, np.cumsum(np.hypot(np.diff(X), np.diff(Y)))]; p = grid(P, 'soil', np.stack([np.broadcast_to(u[:, None], (len(X), m)), .4 * T + 0 * u[:, None]], -1)); n = normals(p); d = p.v * [1, 1, 0]; p = p if (n * d).sum() > 0 else p.flip(); lo = np.array(st.pick((.98, .86, .78), (.80, .70, .64), 1)); tt = np.broadcast_to(np.clip(T * 1.6, 0, 1), (len(X), m)).reshape(-1, 1); p.c = np.clip((np.asarray(tint) * (1 - tt) + lo * tt) * (1 + .22 * a.reshape(-1, 1) + .14 * b.reshape(-1, 1)), 0, 1.3); o = [p]          # from the tone of the bed to the red earth of the hill
    if cap:                                                                   # the two open ends of the bed are closed with earth
        cw, ch, cz, ce = cap; v = np.linspace(-1, 1, L3(st, 15, 9, 5)); pf = np.clip(np.cos(np.pi / 2 * np.abs(v) ** 1.5), 0, 1) ** 1.15 if ce == 0 else np.clip(1 - np.abs(v) ** 2.6, 0, 1) ** .8
        for sg in (-1, 1): q = np.stack([np.stack([0 * v + sg * (L / 2 - .004), v * cw, cz + (ch - cz) * pf + .002], 1), np.stack([0 * v + sg * (L / 2 + .012), v * cw * 1.02, 0 * v + cz - .06], 1)], 1); e = grid(q, 'soil', q[..., 1:]); e = e if normals(e)[:, 0].sum() * sg > 0 else e.flip(); o.append(e.tint(np.asarray(tint) * .92))
    k = L3(st, clods[st.k == 'H'], clods[st.k == 'H'] // 4, 0)
    if k:                                                                     # clods that have rolled down the slope
        v_, f_ = ico(0); c = boxuv(Part(v_ * (1 + .22 * vnoise(v_ * 1.7, 1., seed, 2))[:, None] * [1, .85, .62], f_, m=mid('soil'))); i, j = g.integers(0, len(X) - 1, k), g.integers(0, m - 1, k); s = g.uniform(.012, .034, k) * L3(st, 1, 1.3, 1); o.append(arr(c, rots('z', g.uniform(0, 360, k)), P[i, j] * .5 + P[i + 1, j + 1] * .5, s[:, None], np.asarray(tint) * g.uniform(.75, 1.15, (k, 1))))
    return join(o)
def deeper(name, w, z0, tint, seed, out, **kw):
    f = REG[name]['fn']
    def new(st): return f(st) if st.k == 'S' else join([f(st), skirt(st, w, z0, st.pick(*tint, 1), seed, out=out, **kw)])
    new.__doc__ = f.__doc__; return new
_n = 'แถวกะหล่ำปลี 2 เมตร', 'แถวผักกาดหอม 2 เมตร', 'แถวสตรอว์เบอร์รี สะเมิง 2 เมตร'
_b = (.80, .82, .84), (.80, .82, .84)
asset('CabbageRow', GR, _n[0])(deeper('CabbageRow', .405, -.032, _b, 61, .25, cap=(.41, .13, -.035, 0)))
asset('LettuceRow', GR, _n[1])(deeper('LettuceRow', .358, -.032, _b, 63, .25, cap=(.363, .11, -.035, 0)))
asset('StrawberryRow', GR, _n[2])(deeper('StrawberryRow', .495, -.003, ((.80, .60, .46), (.7, .68, .66)), 65, .19, cap=(.33, .135, -.03, 1), clods=(30, 1)))
